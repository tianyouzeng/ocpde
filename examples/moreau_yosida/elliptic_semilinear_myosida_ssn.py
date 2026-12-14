"""Semilinear elliptic distributed control with an upper state bound.

    min  1/2 ||y - y_d||_M^2 + alpha/2 ||u||_M^2
    s.t. -Delta y + y^3 = u + f  in Omega = (0,1)^2,   y = 0 on the boundary,
         y <= 0.8                in Omega,

with alpha = 1e-3, s(x) = sin(pi x_1) sin(pi x_2) and::

    f   = 2 pi^2 s + s^3 - 2 s,
    y_d = (1 + 4 pi^2 alpha) s + 6 alpha s^3.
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
    OCProblem, PDENonlinear, QuadObjective,
    StateConstraint, StateQuadTerm, ControlQuadTerm,
)
from ocpde.solvers.moreau_yosida import MoreauYosida

ALPHA = 1e-3
Y_UB = 0.8
EPS_PATH = (1e-2, 1e-3, 1e-4, 1e-5)
LEVEL = 7
N_VCYCLES = 2
CHEBY_DEGREE = 10
GMRES_SIGMA = 1e-6


def build_problem():
    fem = UnitSquareTriMeshP1(discret_level=LEVEL)
    N = fem.num_free_dof
    K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
    m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
    M_lump = sp.csr_matrix(sp.diags(m))
    node_free = fem.node[fem.free_dof, :]

    s = lambda x: np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])
    s_free = s(node_free).reshape(-1)
    # Unconstrained manufactured optimum: y* = s, u* = 2 s, p* = 2 alpha s.
    u_star = 2.0 * s_free
    f = 2.0 * np.pi**2 * s_free + s_free**3 - u_star
    yd = (1.0 + 4.0 * np.pi**2 * ALPHA) * s_free + 6.0 * ALPHA * s_free**3
    rhs = m * f

    mg = TriangleP1ChebyshevMultigrid(fem.mesh_list, fem.fe_space_list,
                                      cheby_degree=CHEBY_DEGREE,
                                      n_cycles=N_VCYCLES)
    mg.construct_res_list()

    objective = QuadObjective(
        state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_lump,
                                   target_vec=yd, mass_lump_diag=m)],
        control_terms=[ControlQuadTerm(weight=ALPHA, mass_mat=M_lump,
                                       mass_lump_diag=m)])
    pde = PDENonlinear(
        num_state_dof=N,
        residual=lambda y, u: K @ y + m * (y**3) - M_lump @ u - rhs,
        jac_state=lambda y, u: (K + sp.diags(3.0 * m * y**2)).tocsr(),
        jac_control=lambda y, u: [(-M_lump).tocsr()],
        control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
        control_mass_mat=[M_lump],
        hess_state_state=lambda y, u, p: sp.diags(6.0 * m * y * p).tocsr(),
        hess_state_state_lump=lambda y, u, p: 6.0 * m * y * p,
        linearized_state_precond=mg, default_solver="direct")
    sc = StateConstraint(np.full(N, -np.inf), np.full(N, Y_UB))
    return OCProblem(pde=pde, obj=objective,
                     state_constraint=sc), N


def main() -> None:
    problem, N = build_problem()
    print(f"[setup] N free dof = {N}", flush=True)

    print("[solve] MoreauYosida eps-path (SSNNonlinear backend) ...",
          flush=True)
    t0 = timer()
    driver = MoreauYosida(
        problem, EPS_PATH, rtol=1e-8, atol=1e-10,
        kkt_residual_mode="hilbert", verbose=False, stop_criterion="path",
        subproblem_solver_opts={"init_state_solve": True,
                                "curvature_floor_eps": 1e-10,
                                "linear_solver": "auto",
                                "gmres_sigma": GMRES_SIGMA})
    w = driver.solve()
    elapsed = timer() - t0

    print(f"[result] converged = {driver.converged}   "
          f"wall time = {elapsed:.2f} s", flush=True)
    print("  eps        newton  |A+|    viol_inf     J_base        penalty")
    for rec in driver.history:
        print(f"  {rec.epsilon:9.1e}  {rec.num_newton_iters:5d}  "
              f"{rec.n_active_upper:5d}  {rec.violation_linf:.3e}  "
              f"{rec.j_base:.6e}  {rec.penalty:.3e}", flush=True)

    print("[check] final stage vs linear_solver='direct' rerun ...",
          flush=True)
    direct = MoreauYosida(
        problem, EPS_PATH, rtol=1e-8, atol=1e-10,
        kkt_residual_mode="hilbert", verbose=True, stop_criterion="path",
        subproblem_solver_opts={"init_state_solve": True,
                                "curvature_floor_eps": 1e-10,
                                "linear_solver": "direct"})
    w_direct = direct.solve()
    diff = float(np.linalg.norm(w - w_direct, np.inf))
    print(f"[check] ||w_krylov - w_direct||_inf = {diff:.3e}", flush=True)
    print(f"[check] max state = {w[:N].max():.4f} (bound {Y_UB}; "
          f"unconstrained peak 1.0)", flush=True)
    if not (driver.converged and direct.converged):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
