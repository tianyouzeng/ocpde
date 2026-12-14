"""Elliptic distributed control with an upper state bound.

    min  1/2 ||y - y_d||^2_L2 + alpha/2 ||u||^2_L2
    s.t. -Delta y = u  on (0,1)^2,  y = 0 on the boundary,
         y <= 0.1,

with alpha = 1e-2 and y_d = sin(2 pi x_1 x_2).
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
    PDELinear,
    QuadObjective,
    StateConstraint,
    StateQuadTerm,
)
from ocpde.solvers.alm import ALM


BETA = 1e-2
STATE_UPPER = 0.1
LEVEL = 7
N_VCYCLES = 2
CHEBY_DEGREE = 10


def main() -> None:
    print(
        f"[setup] linear elliptic ALM: level={LEVEL}, "
        f"upper={STATE_UPPER:g}",
        flush=True,
    )
    fem = UnitSquareTriMeshP1(discret_level=LEVEL)
    stiffness = sp.csr_matrix(
        fem.stiffness_free(lambda x: np.eye(2))
    )
    mass_lump = np.asarray(
        fem.mass_lumped_free().diagonal(), dtype=np.float64
    )
    mass = sp.diags(mass_lump).tocsr()
    free_nodes = fem.node[fem.free_dof, :]
    desired = np.sin(
        2.0 * np.pi * free_nodes[:, 0] * free_nodes[:, 1]
    )
    n = fem.num_free_dof
    print(f"[setup] state dof={n}", flush=True)

    multigrid = TriangleP1ChebyshevMultigrid(
        fem.mesh_list,
        fem.fe_space_list,
        cheby_degree=CHEBY_DEGREE,
        n_cycles=N_VCYCLES,
    )
    multigrid.construct_res_list()

    objective = QuadObjective(
        state_terms=[StateQuadTerm(1.0, mass, desired, mass_lump)],
        control_terms=[ControlQuadTerm(BETA, mass, mass_lump)],
    )
    pde = PDELinear(
        num_state_dof=n,
        lhs_mat=stiffness,
        control_ops=[mass],
        rhs_vec=np.zeros(n),
        state_lump_diag=mass_lump,
        control_lump_diags=[mass_lump],
        control_mass_mat=[mass],
        precond=multigrid,
    )
    assert pde.precond is multigrid
    state_constraint = StateConstraint(
        np.full(n, -np.inf), np.full(n, STATE_UPPER)
    )
    problem = OCProblem(
        pde=pde,
        obj=objective,
        state_constraint=state_constraint,
    )

    solver = ALM(
        problem,
        sigma="geometric",
        sigma_update_param={"init": 1.0, "growth": 5.0},
        max_iter=50,
        rtol=1e-6,
        atol=1e-10,
        verbose=True,
        record_history=True,
        subproblem_solver_opts={
            "verbose": True,
            "linear_solver": "minres",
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
    pde_residual = pde.lhs_mat @ state - pde.control_ops[0] @ control
    print(
        f"\n[result] converged={solver.converged}, "
        f"reason={solver.stop_reason}, ALM stages={len(records)}, "
        f"SSN iterations={solver.total_subproblem_iters}, "
        f"wall={elapsed:.2f}s"
    )
    print(
        f"         ||Ky-Mu||_inf={np.linalg.norm(pde_residual, np.inf):.3e}, "
        f"relPD={final['relative_residual']:.3e}"
    )

    if not solver.converged:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
