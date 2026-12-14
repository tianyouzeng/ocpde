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
from ocpde.problems import (
    ControlQuadTerm,
    OCProblem,
    PDELinear,
    QuadObjective,
    StateConstraint,
    StateQuadTerm,
)
from ocpde.solvers.admm_sc import ADMMSC


ALPHA = 1e-2
STATE_UPPER = 0.1
LEVEL = 7
INNER_ATOL = 1e-8
INNER_MAX_ITER = 2000


def main() -> None:
    print(
        f"[setup] linear elliptic ADMMSC: level={LEVEL}, "
        f"upper={STATE_UPPER:g}, alpha={ALPHA:g}",
        flush=True,
    )
    fem = UnitSquareTriMeshP1(discret_level=LEVEL)
    stiffness = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
    mass_lump = np.asarray(
        fem.mass_lumped_free().diagonal(), dtype=np.float64
    )
    mass = sp.diags(mass_lump).tocsr()
    free_nodes = fem.node[fem.free_dof, :]
    desired = np.sin(2.0 * np.pi * free_nodes[:, 0] * free_nodes[:, 1])
    n = fem.num_free_dof
    print(f"[setup] state dof={n}", flush=True)

    objective = QuadObjective(
        state_terms=[StateQuadTerm(1.0, mass, desired, mass_lump)],
        control_terms=[ControlQuadTerm(ALPHA, mass, mass_lump)],
    )
    pde = PDELinear(
        num_state_dof=n,
        lhs_mat=stiffness,
        control_ops=[mass],
        rhs_vec=np.zeros(n),
        state_lump_diag=mass_lump,
        control_lump_diags=[mass_lump],
        control_mass_mat=[mass],
        default_solver="cholmod",
    )
    assert pde.precond is None
    state_constraint = StateConstraint(
        np.full(n, -np.inf), np.full(n, STATE_UPPER)
    )
    problem = OCProblem(
        pde=pde,
        obj=objective,
        state_constraint=state_constraint,
    )

    solver = ADMMSC(
        problem,
        beta="adaptive",
        max_iter=5000,
        rtol=1e-4,
        atol=0,
        subproblem_solver="cg",
        subproblem_solver_opts={
            "rtol": 0.0,
            "atol": INNER_ATOL,
            "max_iter": INNER_MAX_ITER,
        },
        verbose=True,
        record_history=True,
    )
    print(f"[setup] initial beta={solver.beta:g}, "
          f"inner solver={solver.subproblem_solver!r}, "
          f"subproblem_tol={solver.sigma:g}", flush=True)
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
    residual = (
        np.asarray(pde.lhs_mat @ state).reshape(-1)
        - np.asarray(pde.control_op_stacked @ control).reshape(-1)
    )
    print(
        f"\n[result] converged={solver.converged}, "
        f"reason={solver.stop_reason}, iterations={solver.num_iters}, "
        f"inner={solver.total_subproblem_iters}, "
        f"PDE solves={solver.total_pde_solves}, wall={elapsed:.2f}s"
    )
    print(
        f"         ||Ky-Mu||_inf={np.linalg.norm(residual, np.inf):.3e}, "
        f"relPD={solver.relative_residual:.3e}"
    )
    # y satisfies the PDE exactly and the box only up to the primal residual;
    # z satisfies the box exactly.
    assert solver.z_opt is not None and solver.state_multiplier_opt is not None
    print(
        f"         max(y-ub)={np.max(state - STATE_UPPER):.3e}, "
        f"max(z-ub)={np.max(solver.z_opt - STATE_UPPER):.3e}, "
        f"max lam={np.max(solver.state_multiplier_opt):.3e}",
        flush=True,
    )
    if not solver.converged:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
