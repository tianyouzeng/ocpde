"""Unconstrained semilinear parabolic distributed control.

    min  J(y, u) = 1/2 \\int_Q (y - y_d)^2 + alpha/2 \\int_Q u^2
    s.t. y_t - Delta y + R(y) = u + f   in  Q = Omega x (0, T),
              y = 0                     on  partial Omega x (0, T),
              y(., 0) = 0               in  Omega,

with R(y) = y (y - 0.25)(y + 1), Omega = (0, 1)^2, T = 1, alpha = 1e-4,
s(x) = sin(pi x_1) sin(pi x_2), a = -(2 pi^2 + 1)/(2 pi^2 + 2), b = 1,
theta(t) = a t^2 + b t, q(t) = theta'(t) + 2 pi^2 theta(t) and::

    y*(x,t)  = s theta(t)
    u*(x,t)  = s q(t)
    p*(x,t)  = alpha s q(t)
    f(x,t)   = R(y*)
    y_d(x,t) = (1 + 4 pi^4 alpha) y* - 2 a alpha s + alpha s q(t) R'(y*)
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
from ocpde.problems import OCProblem, PDENonlinear
from ocpde.spacetime import (
    SemiImplicitEuler, TDPDENonlinear, TimeHomoQuadObjective,
)
from ocpde.solvers.linesearch import NCG


ALPHA = 1e-4
LEVEL = 6
N_T = 256
T_FINAL = 1.0
FORMULA = "PR+"

A_COEF = -(2.0 * np.pi**2 + 1.0) / (2.0 * np.pi**2 + 2.0)
B_COEF = 1.0
J_STAR = 1.98837e-4          # J(y*, u*)


def build():
    """Build the unconstrained discrete OCP with the IMEX marching closures."""
    fem = UnitSquareTriMeshP1(discret_level=LEVEL)
    K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
    m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
    M_lump = sp.csr_matrix(sp.diags(m))
    free_coords = fem.node[fem.free_dof, :]

    s = lambda x: np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])
    theta = lambda t: A_COEF * t**2 + B_COEF * t
    q_poly = lambda t: (2.0 * A_COEF * t + B_COEF) + 2.0 * np.pi**2 * theta(t)
    R_fn = lambda y: y * (y - 0.25) * (y + 1.0)
    Rp_fn = lambda y: 3.0 * y**2 + 1.5 * y - 0.25

    y_star_fn = lambda x, t: s(x) * theta(t)
    u_star_fn = lambda x, t: s(x) * q_poly(t)
    p_star_fn = lambda x, t: ALPHA * s(x) * q_poly(t)    # KKT sign: e_y^T p = -J_y
    f_fn = lambda x, t: R_fn(y_star_fn(x, t))
    yd_fn = lambda x, t: ((1.0 + 4.0 * np.pi**4 * ALPHA) * y_star_fn(x, t)
                          - 2.0 * A_COEF * ALPHA * s(x)
                          + ALPHA * s(x) * q_poly(t) * Rp_fn(y_star_fn(x, t)))
    y0_vec = np.zeros(free_coords.shape[0])
    load = lambda t: m * np.asarray(f_fn(free_coords, t)).reshape(-1)

    # SemiImplicitEuler requires the split K y - M u + e(y); remainder e(y) = m R(y).
    n_sp = m.shape[0]
    spatial_pde = PDENonlinear(
        num_state_dof=n_sp,
        residual=lambda y, u: m * R_fn(y),
        jac_state=lambda y, u: sp.diags(m * Rp_fn(y)).tocsr(),
        jac_control=None,  # reaction is control-free
        control_block_sizes=[n_sp], state_lump_diag=m,
        control_lump_diags=[m], control_mass_mat=[M_lump],
        lhs_mat=K, control_ops=[M_lump],
        hess_state_state=lambda y, u, p: sp.diags(m * (6.0 * y + 1.5) * p).tocsr())
    tdpde = TDPDENonlinear(
        M_lump, spatial_pde, rhs_vec=load, initial=y0_vec,
        free_coords=free_coords)
    scheme = SemiImplicitEuler(n_t=N_T, t_final=T_FINAL)
    pde, layout = tdpde.discretize(
        scheme, install_as="solver", spatial_default_solver="direct")
    N_st = layout.num_state_dof
    M_st = sp.block_diag([M_lump] * N_T, format="csr")
    obj = TimeHomoQuadObjective(
        layout, state_hess=M_lump, control_hess=M_lump, state_target=yd_fn,
        state_weight=1.0, control_weight=ALPHA, state_hess_lump=m,
        control_hess_lump=m)
    problem = OCProblem(pde=pde, obj=obj)
    u_star = layout.nodal_interpolation(u_star_fn)
    y_star = layout.nodal_interpolation(y_star_fn)
    p_star = layout.nodal_interpolation(p_star_fn)
    return problem, u_star, y_star, p_star, M_st, layout.tau, N_st


def main() -> None:
    print(f"[setup] level={LEVEL}, n_t={N_T}, alpha={ALPHA} "
          f"(SemiImplicitEuler / IMEX)", flush=True)
    problem, u_star, y_star, p_star, M_st, tau, N_st = build()
    print(f"[setup] N_st = {N_st}", flush=True)

    print(f"[solve] NCG (formula={FORMULA}, armijo rho_init=1e3) ...",
          flush=True)
    t0 = timer()
    ncg = NCG(problem=problem, max_iter=300, rtol=0.0, atol=1e-6,
                     stepsize_rule="armijo",
                     stepsize_rule_opts={"rho_init": 1000.0},
                     formula=FORMULA, verbose=True)
    sol = ncg.solve()
    elapsed = timer() - t0
    y_h, u_h, p_h = sol[:N_st], sol[N_st:2 * N_st], sol[2 * N_st:]

    def L2L2(v):
        return float(np.sqrt(tau * (v.reshape(1, -1) @ (M_st @ v.reshape(-1, 1)))[0, 0]))

    e_res = problem.pde.residual(y_h, u_h)
    err_u = L2L2(u_h - u_star) / L2L2(u_star)
    err_y = L2L2(y_h - y_star) / L2L2(y_star)
    err_p = L2L2(p_h - p_star) / L2L2(p_star)
    J_h = tau * problem.obj.obj(y_h, u_h)   # objective misses the tau weight
    print(f"\n[result] converged               = {ncg.converged} "
          f"({ncg.num_iter} iters)", flush=True)
    print(f"[result] wall time               = {elapsed:.2f} s", flush=True)
    print(f"[result] state solves / adjoints = "
          f"{ncg.reduced.n_state_solves} / {ncg.reduced.n_adjoint_solves}",
          flush=True)
    print(f"[result] L2L2 rel err  u         = {err_u:.3e}", flush=True)
    print(f"[result] L2L2 rel err  y         = {err_y:.3e}", flush=True)
    print(f"[result] L2L2 rel err  p         = {err_p:.3e}   "
          f"(O(tau) IMEX grid offset; not asserted)", flush=True)
    print(f"[result] J(y_h,u_h)              = {J_h:.6e}  "
          f"(J* = {J_STAR:.6e})", flush=True)
    print(f"[result] ||e(y_h,u_h)||_inf      = "
          f"{np.linalg.norm(e_res, np.inf):.3e}", flush=True)

    assert ncg.converged, "NCG did not converge"
    assert err_u < 5e-2, "control error too large"
    assert err_y < 5e-2, "state error too large"


if __name__ == "__main__":
    main()
