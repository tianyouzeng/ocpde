"""Semilinear elliptic distributed control with an upper state bound.

    min  1/2 ||y - y_d||^2_L2 + alpha/2 ||u||^2_L2
    s.t. -Delta y + y^3 = u  on (0,1)^2,  y = 0 on the boundary,
         y <= 0.05,

with alpha = 1e-2 and y_d = 0.8 sin(pi x_1) sin(pi x_2).
"""

import importlib.util
import sys
from pathlib import Path
from timeit import default_timer as timer

_REPO_ROOT = Path(__file__).resolve().parents[2]
if importlib.util.find_spec("ocpde") is None:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np
import scipy.sparse as sp

from ocpde.fem.utils.unit_square_tri_mesh_p1 import UnitSquareTriMeshP1
from ocpde.preconditioners.multigrid import TriangleP1ChebyshevMultigrid
from ocpde.problems import (
    ControlQuadTerm,
    OCProblem,
    PDENonlinear,
    QuadObjective,
    StateConstraint,
    StateQuadTerm,
)
from ocpde.solvers.alm import ALM


LEVEL = 7
BETA = 1e-2
STATE_UPPER = 0.05
N_VCYCLES = 2
CHEBY_DEGREE = 10


def main() -> None:
    print(
        f"[setup] semilinear elliptic ALM: level={LEVEL}, "
        f"upper={STATE_UPPER:g}",
        flush=True,
    )
    fem = UnitSquareTriMeshP1(discret_level=LEVEL)
    stiffness = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
    mass_lump = np.asarray(
        fem.mass_lumped_free().diagonal(), dtype=np.float64
    )
    mass = sp.diags(mass_lump).tocsr()
    nodes = fem.node[fem.free_dof, :]
    desired = 0.8 * np.sin(np.pi * nodes[:, 0]) * np.sin(
        np.pi * nodes[:, 1]
    )
    n = mass_lump.size

    multigrid = TriangleP1ChebyshevMultigrid(
        fem.mesh_list,
        fem.fe_space_list,
        cheby_degree=CHEBY_DEGREE,
        n_cycles=N_VCYCLES,
    )
    multigrid.construct_res_list()

    pde = PDENonlinear(
        num_state_dof=n,
        residual=lambda y, u: stiffness @ y + mass_lump * y**3 - mass @ u,
        jac_state=lambda y, u: (
            stiffness + sp.diags(3.0 * mass_lump * y**2)
        ).tocsr(),
        jac_control=lambda y, u: [(-mass).tocsr()],
        control_block_sizes=[n],
        state_lump_diag=mass_lump,
        control_lump_diags=[mass_lump],
        control_mass_mat=[mass],
        hess_state_state=lambda y, u, p: sp.diags(
            6.0 * mass_lump * y * p
        ).tocsr(),
        hess_state_state_lump=lambda y, u, p: 6.0 * mass_lump * y * p,
        linearized_state_precond=multigrid,
    )
    objective = QuadObjective(
        state_terms=[StateQuadTerm(1.0, mass, desired, mass_lump)],
        control_terms=[ControlQuadTerm(BETA, mass, mass_lump)],
    )
    state_constraint = StateConstraint(
        np.full(n, -np.inf), np.full(n, STATE_UPPER)
    )
    problem = OCProblem(
        pde=pde, obj=objective, state_constraint=state_constraint
    )

    solver = ALM(
        problem,
        sigma="geometric",
        sigma_update_param={"init": 1.0, "growth": 10.0, "max": 1e6},
        max_iter=30,
        rtol=1e-6,
        atol=1e-10,
        verbose=True,
        record_history=True,
        subproblem_solver_opts={
            "verbose": True,
        },
    )
    start = timer()
    iterate = solver.solve()
    elapsed = timer() - start

    print("\n  stage      sigma  Newton relPrimal   relfeas     relPD")
    assert solver.history is not None
    records = solver.history.records
    for record in records:
        aux = record.aux
        print(
            f"  {record.iter + 1:5d}  {aux['sigma']:9.1e}  "
            f"{int(aux['num_subproblem_iters']):6d}  "
            f"{aux['primal_relative_residual']:9.2e} "
            f"{aux['feasibility_relative']:9.2e} "
            f"{aux['relative_residual']:9.2e}"
        )

    state = iterate[:n]
    control = iterate[n:2 * n]
    final = records[-1].aux
    state_residual = pde.residual(state, control)
    print(
        f"\n[result] converged={solver.converged}, reason={solver.stop_reason}, "
        f"ALM stages={len(records)}, "
        f"SSN iterations={solver.total_subproblem_iters}, "
        f"wall={elapsed:.2f}s"
    )
    print(
        f"         ||E(y,u)||_inf={np.linalg.norm(state_residual, np.inf):.3e}, "
        f"relPD={final['relative_residual']:.3e}"
    )
    if not solver.converged:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
