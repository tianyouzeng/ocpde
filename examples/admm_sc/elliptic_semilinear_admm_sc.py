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
from ocpde.solvers.admm_sc import ADMMSC


LEVEL = 7
ALPHA = 1e-2
STATE_UPPER = 0.05
INNER_ATOL = 1e-8
INNER_MAX_ITER = 2000
N_VCYCLES = 2
CHEBY_DEGREE = 10


def main() -> None:
    print(
        f"[setup] semilinear elliptic ADMMSC: level={LEVEL}, "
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
    desired = 0.8 * np.sin(np.pi * nodes[:, 0]) * np.sin(np.pi * nodes[:, 1])
    n = mass_lump.size
    print(f"[setup] state dof={n}", flush=True)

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
        control_terms=[ControlQuadTerm(ALPHA, mass, mass_lump)],
    )
    state_constraint = StateConstraint(
        np.full(n, -np.inf), np.full(n, STATE_UPPER)
    )
    problem = OCProblem(
        pde=pde, obj=objective, state_constraint=state_constraint
    )

    solver = ADMMSC(
        problem,
        beta="adaptive",
        max_iter=500,
        rtol=0,
        atol=1e-4,
        subproblem_solver="gd",
        subproblem_solver_opts={
            "rtol": 0.0,
            "atol": INNER_ATOL,
            "stepsize_rule": "bb1",
            "max_iter": INNER_MAX_ITER,
        },
        verbose=True,
        record_history=True,
    )
    print(f"[setup] initial beta={solver.beta:g}, "
          f"inner solver={solver.subproblem_solver!r}", flush=True)
    start = timer()
    iterate = solver.solve()
    elapsed = timer() - start

    print("\n     it       beta     inner    r_prim     r_dual          E")
    assert solver.history is not None
    records = solver.history.records
    for record in records:
        aux = record.aux
        print(
            f"  {record.iter + 1:5d}  {aux['beta']:9.1e}  "
            f"{int(aux['num_subproblem_iters']):6d}  "
            f"{aux['feasibility_wnorm']:9.2e}  {aux['dual_wnorm']:9.2e}  "
            f"{aux['merit_e']:9.2e}"
        )

    state, control = iterate[:n], iterate[n:2 * n]
    state_residual = pde.residual(state, control)
    print(
        f"\n[result] converged={solver.converged}, "
        f"reason={solver.stop_reason}, iterations={solver.num_iters}, "
        f"inner={solver.total_subproblem_iters}, "
        f"PDE solves={solver.total_pde_solves}, wall={elapsed:.2f}s"
    )
    print(
        f"         ||E(y,u)||_inf={np.linalg.norm(state_residual, np.inf):.3e}, "
        f"relPD={solver.relative_residual:.3e}, "
        f"max(y-ub)={np.max(state - STATE_UPPER):.3e}"
    )
    if not solver.converged:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
