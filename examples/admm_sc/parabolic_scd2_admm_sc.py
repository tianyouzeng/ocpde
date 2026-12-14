"""Parabolic distributed control with a two-sided state box.

    min  1/2 ||y - y_d||^2_L2(Q) + gamma/2 ||u||^2_L2(Q)
    s.t. y_t - Delta y + y = u       in Q = (0,1)^2 x (0,1),
         y = 0                       on the spatial boundary,
         y(0) = sin(2 pi x_1) sin(2 pi x_2),
         -2 <= y <= 2                in Q,

with gamma = 1e-7 and y_d = exp(t) sin(2 pi x_1) sin(2 pi x_2).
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
    QuadObjective,
    StateConstraint,
    StateQuadTerm,
)
from ocpde.solvers.admm_sc import ADMMSC
from ocpde.spacetime import BackwardEuler, TDPDELinear


T_FINAL = 1.0
GAMMA = 1e-7
STATE_BOUND = 2.0
LEVEL = 5
N_T = 128
INNER_ATOL = 1e-8
INNER_MAX_ITER = 2000
PAPER_REL_DIST = 5.097e-2
PAPER_J = 1.337e-3
PAPER_U_NORM = 7.556e1
PAPER_N1 = 11
PAPER_N2 = 110.73


def main() -> None:
    print(
        f"[setup] SCD2: level={LEVEL}, n_t={N_T}, "
        f"tau={T_FINAL / N_T:.3e}",
        flush=True,
    )
    fem = UnitSquareTriMeshP1(discret_level=LEVEL)
    stiffness = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
    spatial_lump = np.asarray(
        fem.mass_lumped_free().diagonal(), dtype=np.float64
    )
    mass = sp.diags(spatial_lump).tocsr()
    reaction_diffusion = (stiffness + mass).tocsr()
    free_nodes = fem.node[fem.free_dof, :]
    phi = np.sin(2.0 * np.pi * free_nodes[:, 0]) * np.sin(
        2.0 * np.pi * free_nodes[:, 1]
    )

    time_pde = TDPDELinear(
        lhs_mat_1=mass,
        lhs_mat_0=reaction_diffusion,
        control_ops=[mass],
        initial=phi,
    )
    start = timer()
    pde, layout = time_pde.discretize(
        BackwardEuler(n_t=N_T, t_final=T_FINAL),
        spatial_default_solver="cholmod",
        install_as="solver",
        adjoint_precond=True,
    )
    n = layout.num_state_dof
    print(f"[setup] n_space={fem.num_free_dof}, state dof={n}, "
          f"lowered + factored D in {timer() - start:.3f}s", flush=True)

    # L2(Q) weights: pde.state_lump_diag is tiled in time without the factor tau.
    weights = layout.tau * np.asarray(pde.state_lump_diag, dtype=np.float64)
    mass_st = sp.diags(weights).tocsr()
    desired = np.concatenate(
        [np.exp(time_value) * phi for time_value in layout.time_grid]
    )
    objective = QuadObjective(
        state_terms=[StateQuadTerm(1.0, mass_st, desired, weights)],
        control_terms=[ControlQuadTerm(GAMMA, mass_st, weights)],
    )
    state_constraint = StateConstraint(
        np.full(n, -STATE_BOUND), np.full(n, STATE_BOUND)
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
        rtol=1e-5,
        atol=0,
        penalty_weights=weights,
        subproblem_solver="cg",
        subproblem_solver_opts={
            "rtol": 0,
            "atol": INNER_ATOL,
            "max_iter": INNER_MAX_ITER,
        },
        verbose=True,
        record_history=True,
        stop_criterion="kkt",
    )
    auto_beta = ADMMSC(
        problem, penalty_weights=weights, verbose=False
    ).beta
    print(f"[setup] beta={solver.beta:g} (auto default {auto_beta:g})",
          flush=True)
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
    inner = [record.aux["num_subproblem_iters"] for record in records]
    print(
        f"\n[result] converged={solver.converged}, "
        f"reason={solver.stop_reason}, N1={solver.num_iters}, "
        f"N2={np.mean(inner):.2f}, PDE solves={solver.total_pde_solves}, "
        f"wall={elapsed:.2f}s"
    )
    print(
        f"         relPD={solver.relative_residual:.3e}, "
        f"max|y|={np.max(np.abs(state)):.6f} (bound {STATE_BOUND:g})"
    )

    def wnorm(v):
        return float(np.sqrt(np.dot(weights * v, v)))

    rel_dist = wnorm(state - desired) / wnorm(desired)
    u_norm = wnorm(control)
    j_val = 0.5 * wnorm(state - desired) ** 2 + 0.5 * GAMMA * u_norm**2
    print(f"[vs GSY20]  rel. distance  {rel_dist:.4e}   "
          f"(paper {PAPER_REL_DIST:.3e})")
    print(f"            J(u)           {j_val:.4e}   (paper {PAPER_J:.3e})")
    print(f"            ||u||_L2(Q)    {u_norm:.4e}   "
          f"(paper {PAPER_U_NORM:.3e})")
    print(f"            N1 / N2        {solver.num_iters} / "
          f"{np.mean(inner):.1f}   (paper {PAPER_N1} / {PAPER_N2:.1f})",
          flush=True)

    if not solver.converged:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
