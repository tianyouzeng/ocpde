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
from ocpde.preconditioners.multigrid import TriangleP1ChebyshevMultigrid
from ocpde.problems import (
    OCProblem, QuadObjective,
    StateConstraint, StateQuadTerm, ControlQuadTerm,
)
from ocpde.solvers.moreau_yosida import MoreauYosida
from ocpde.spacetime import BackwardEuler, TDPDELinear

T_FINAL = 1.0
GAMMA = 1e-7
Y_BOUND = 2.0
LEVEL = 5
N_T = 128
EPS_PATH = (1e-7,)
GMRES_SIGMA = 1e-12
ATOL = 1e-10
N_VCYCLES = 2
CHEBY_DEGREE = 10


def main() -> None:
    level, n_t = LEVEL, N_T
    print(f"[setup] mesh level {level} (h = 1/{2**level}), "
          f"n_t = {n_t} (tau = {T_FINAL / n_t:g})", flush=True)
    fem = UnitSquareTriMeshP1(discret_level=level)
    n_space = fem.num_free_dof
    K_x = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
    m_x = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
    M_x = sp.csr_matrix(sp.diags(m_x))
    lhs0 = sp.csr_matrix(K_x + sp.diags(m_x))
    node_free = fem.node[fem.free_dof, :]
    phi = (np.sin(2.0 * np.pi * node_free[:, 0])
           * np.sin(2.0 * np.pi * node_free[:, 1]))
    print(f"[setup] n_space = {n_space}, state dof = {n_space * n_t}",
          flush=True)

    mg = TriangleP1ChebyshevMultigrid(fem.mesh_list, fem.fe_space_list,
                                      cheby_degree=CHEBY_DEGREE,
                                      n_cycles=N_VCYCLES)
    mg.construct_res_list()

    tdpde = TDPDELinear(
        lhs_mat_1=M_x, lhs_mat_0=lhs0, control_ops=[M_x], initial=phi)
    scheme = BackwardEuler(n_t=n_t, t_final=T_FINAL)
    pde, layout = tdpde.discretize(
        scheme, spatial_precond=mg, install_as="precond")
    assert pde.adjoint_precond is not None

    tau = layout.tau
    n = layout.num_state_dof
    # L2(Q) weights: pde.state_lump_diag is tiled in time without the factor tau.
    w_st = tau * np.asarray(pde.state_lump_diag, dtype=np.float64)
    M_st = sp.csr_matrix(sp.diags(w_st))
    yd_st = np.concatenate([np.exp(t_n) * phi for t_n in layout.time_grid])

    obj = QuadObjective(
        state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_st,
                                   target_vec=yd_st, mass_lump_diag=w_st)],
        control_terms=[ControlQuadTerm(weight=GAMMA, mass_mat=M_st,
                                       mass_lump_diag=w_st)])
    sc = StateConstraint(np.full(n, -Y_BOUND), np.full(n, Y_BOUND))
    problem = OCProblem(pde=pde, obj=obj, state_constraint=sc)

    driver = MoreauYosida(
        problem, EPS_PATH, rtol=1e-5, atol=ATOL,
        kkt_residual_mode="hilbert", stop_criterion="kkt",
        penalty_weights=w_st, verbose=True,
        subproblem_solver_opts={"rtol": 1e-8,
                                "gmres_sigma": GMRES_SIGMA, "prox_param": 1.0})
    t0 = timer()
    w = driver.solve()
    elapsed = timer() - t0

    total_newton = sum(rec.num_newton_iters for rec in driver.history)
    print(f"[result] converged = {driver.converged}   "
          f"wall time = {elapsed:.2f} s   "
          f"avg block solves / Newton step = "
          f"{mg.num_solve_calls / max(total_newton, 1):.0f} "
          f"(x {mg.n_cycles} V-cycles, {n_t} slabs/sweep)", flush=True)
    print("  eps        newton  |A-|   |A+|    viol_inf     J")
    for rec in driver.history:
        print(f"  {rec.epsilon:9.1e}  {rec.num_newton_iters:5d}  "
              f"{rec.n_active_lower:5d} {rec.n_active_upper:5d}  "
              f"{rec.violation_linf:.3e}  {rec.j_base:.6e}", flush=True)

    # ------ L^2(Q) diagnostics at the returned iterate -------------------
    y, u = w[:n], w[n:2 * n]
    def wnorm(v):
        return float(np.sqrt(np.dot(w_st * v, v)))
    rel_dist = wnorm(y - yd_st) / wnorm(yd_st)
    u_norm = wnorm(u)
    j_val = 0.5 * wnorm(y - yd_st) ** 2 + 0.5 * GAMMA * u_norm ** 2
    print(f"[L2(Q)]     rel. distance  {rel_dist:.4e}")
    print(f"            J(u)           {j_val:.4e}")
    print(f"            ||u||_L2(Q)    {u_norm:.4e}", flush=True)
    if not driver.converged:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
