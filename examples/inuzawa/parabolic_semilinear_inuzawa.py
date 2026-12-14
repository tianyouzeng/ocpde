"""Semilinear parabolic distributed control with a control box.

    min  J(y, u) = 1/2 \\int_Q (y - y_d)^2 + alpha/2 \\int_Q u^2 + \\int_Q e_z u
    s.t. y_t - Delta y + R(y) = u + f   in  Q = Omega x (0, T),
              y = 0                     on  partial Omega x (0, T),
              y(., 0) = 0               in  Omega,
              -1 <= u <= 1              a.e. in Q,

with R(y) = y (y - 0.25)(y + 1), Omega = (0, 1)^2, T = 1, alpha = 1e-3,
s(x) = sin(pi x_1) sin(pi x_2), a = -(2 pi^2 + 1)/(2 pi^2 + 2), b = 1,
theta(t) = a t^2 + b t, q(t) = theta'(t) + 2 pi^2 theta(t),
w(x) = 2(x_1 + x_2) - 2 and::

    y*(x,t)  = s theta(t)
    u*(x,t)  = clip(w, -1, 1)
    p*(x,t)  = alpha s q(t)
    f(x,t)   = R(y*) + s q(t) - u*
    y_d(x,t) = (1 + 4 pi^4 alpha) y* - 2 a alpha s + alpha s q(t) R'(y*)
    e_z(x,t) = alpha max(0, 1 + s q)     on  {w <= -1},
               alpha (s q - w)           on  {-1 < w < 1},
               -alpha max(0, 1 - s q)    on  {w >= 1}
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
from ocpde.preconditioners.multigrid import TriangleP1Multigrid
from ocpde.problems import (
    OCProblem, Objective, PDENonlinear,
    ControlConstraint,
)
from ocpde.spacetime import (
    BackwardEuler, TDPDENonlinear, TimeIntObjective,
)
from ocpde.solvers.inuzawa_nonlinear import InexactUzawaNonlinear


ALPHA = 1e-3
LOWER = -1.0
UPPER = 1.0
LEVEL = 6
N_T = 256
T_FINAL = 1.0

A_COEF = -(2.0 * np.pi**2 + 1.0) / (2.0 * np.pi**2 + 2.0)
B_COEF = 1.0
J_STAR = 5.2451e-4           # J(y*, u*)


def build():
    """Build the discrete OCP with the block-bidiagonal V-cycle wired."""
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
    w_plane = lambda x: 2.0 * (x[:, [0]] + x[:, [1]]) - 2.0

    y_star_fn = lambda x, t: s(x) * theta(t)
    u_star_fn = lambda x, t: np.clip(w_plane(x), LOWER, UPPER) + 0.0 * t
    p_star_fn = lambda x, t: ALPHA * s(x) * q_poly(t)    # KKT sign: e_y^T p = -J_y
    f_fn = lambda x, t: (R_fn(y_star_fn(x, t)) + s(x) * q_poly(t)
                         - u_star_fn(x, t))
    yd_fn = lambda x, t: ((1.0 + 4.0 * np.pi**4 * ALPHA) * y_star_fn(x, t)
                          - 2.0 * A_COEF * ALPHA * s(x)
                          + ALPHA * s(x) * q_poly(t) * Rp_fn(y_star_fn(x, t)))

    def e_z_fn(x, t):
        w = w_plane(x)
        sq = s(x) * q_poly(t)
        lower = ALPHA * np.maximum(0.0, 1.0 + sq)        # (p* + alpha)_+
        inner = ALPHA * (sq - w)                         # p* - alpha u*
        upper = -ALPHA * np.maximum(0.0, 1.0 - sq)       # -(alpha - p*)_+
        return np.where(w <= LOWER, lower,
                        np.where(w >= UPPER, upper, inner))

    y0_vec = np.zeros(free_coords.shape[0])
    load = lambda t: m * np.asarray(f_fn(free_coords, t)).reshape(-1)

    # Split slab residual K y - M u + m R(y): only the remainder m R(y) is a callable.
    n_sp = m.shape[0]
    spatial_pde = PDENonlinear(
        num_state_dof=n_sp,
        residual=lambda y, u: m * R_fn(y),
        jac_state=lambda y, u: sp.diags(m * Rp_fn(y)).tocsr(),
        jac_control=None,                        # control enters linearly
        control_block_sizes=[n_sp], state_lump_diag=m,
        control_lump_diags=[m], control_mass_mat=[M_lump],
        hess_state_state=lambda y, u, p: sp.diags(
            m * (6.0 * y + 1.5) * p).tocsr(),
        hess_state_state_lump=lambda y, u, p: m * (6.0 * y + 1.5) * p,
        lhs_mat=K, control_ops=[M_lump])
    tdpde = TDPDENonlinear(
        M_lump, spatial_pde, rhs_vec=load, initial=y0_vec,
        free_coords=free_coords)
    scheme = BackwardEuler(n_t=N_T, t_final=T_FINAL)
    mg = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
    mg.construct_res_list()
    pde, layout = tdpde.discretize(
        scheme, spatial_precond=mg, install_as="precond",
        adjoint_precond=True, default_solver="direct")
    N_st = layout.num_state_dof
    M_st = sp.block_diag([M_lump] * N_T, format="csr")

    alpha_m = ALPHA * m
    hess_y = M_lump.tocsr()
    hess_u = sp.csr_matrix(sp.diags(alpha_m))
    zero_yu = sp.csr_array((n_sp, n_sp))

    def slab_objective(t: float) -> Objective:
        """Return 1/2||y - yd(t)||_M^2 + alpha/2||u||_M^2 + (M e_z(t), u)."""
        yd_vec = np.asarray(yd_fn(free_coords, t)).reshape(-1)
        wyd = m * yd_vec                                   # M yd (covector)
        ez_cov = m * np.asarray(e_z_fn(free_coords, t)).reshape(-1)
        offset = 0.5 * float(yd_vec @ wyd)
        return Objective(
            obj=lambda y, u: (0.5 * float(y @ (m * y)) - float(y @ wyd)
                              + offset + 0.5 * float(u @ (alpha_m * u))
                              + float(u @ ez_cov)),
            obj_grad_state=lambda y, u: m * y - wyd,
            obj_grad_control=lambda y, u: alpha_m * u + ez_cov,
            obj_hess_state_state=lambda y, u: hess_y,
            obj_hess_control_control=lambda y, u: hess_u,
            obj_hess_state_control=lambda y, u: zero_yu,
            is_obj_hess_const=True, is_obj_hess_block_diagonal=True,
            obj_hess_precond=lambda y, u: lambda r: np.concatenate(
                [r[:n_sp] / m, r[n_sp:] / alpha_m]),
            obj_hess_control_control_lump=lambda y, u: alpha_m,
            obj_hess_state_state_lump=lambda y, u: m)

    obj = TimeIntObjective(layout, slab_objective)
    constraint = ControlConstraint(
        lower_bounds=[np.full((N_st,), LOWER)],
        upper_bounds=[np.full((N_st,), UPPER)])
    problem = OCProblem(pde=pde, obj=obj, control_constraint=constraint)
    u_star = layout.nodal_interpolation(u_star_fn)
    y_star = layout.nodal_interpolation(y_star_fn)
    p_star = layout.nodal_interpolation(p_star_fn)
    return problem, u_star, y_star, p_star, M_st, layout.tau, N_st


def report(label, problem, sol, u_star, y_star, p_star, M_st, tau, N_st,
           elapsed, solver):
    y_h, u_h = sol[:N_st], sol[N_st:2 * N_st]
    p_h = sol[2 * N_st:3 * N_st]

    def L2L2(v):
        return float(np.sqrt(tau * (v.reshape(1, -1) @ (M_st @ v.reshape(-1, 1)))[0, 0]))

    e = problem.pde.residual(y_h, u_h)
    J_h = tau * problem.obj.obj(y_h, u_h)   # objective misses the tau weight
    at_lo = float(np.mean(u_h <= LOWER + 1e-10))
    at_up = float(np.mean(u_h >= UPPER - 1e-10))
    print(f"\n[{label}] preconds (W, D, Q_B) = "
          f"({solver._control_precond_source}, "
          f"{solver._state_precond_source}, "
          f"{solver._schur_precond_source})", flush=True)
    print(f"[{label}] converged = {solver.converged}  "
          f"iterations = {solver.last_iter}  wall = {elapsed:.2f} s", flush=True)
    print(f"[{label}] L2L2 err u = {L2L2(u_h - u_star) / L2L2(u_star):.3e}  "
          f"y = {L2L2(y_h - y_star) / L2L2(y_star):.3e}  "
          f"p = {L2L2(p_h - p_star) / L2L2(p_star):.3e}", flush=True)
    print(f"[{label}] J(y_h,u_h) = {J_h:.6e}  "
          f"(J* = {J_STAR:.6e}, |J_h - J*| = {abs(J_h - J_STAR):.3e})",
          flush=True)
    print(f"[{label}] ||e(y_h,u_h)||_inf = {np.linalg.norm(e, np.inf):.3e}  "
          f"u in [{u_h.min():.4f}, {u_h.max():.4f}]  "
          f"at-bound lo/up = {at_lo:.1%}/{at_up:.1%}", flush=True)
    print(f"[{label}] (u* touches each bound on 12.5% of Q, but the lower "
          f"set is fully degenerate (mu=0): the discrete u_h hovers near -1 "
          f"within O(err(p)/alpha) instead of resting on it)", flush=True)
    return u_h


def main() -> None:
    print(f"[setup] level={LEVEL}, n_t={N_T}, alpha={ALPHA}", flush=True)
    prob, u_star, y_star, p_star, M_st, tau, N_st = build()
    print(f"[setup] N_st = {N_st}", flush=True)

    print("[solve] InexactUzawaNonlinear (frozen matched-Schur Q_B) ...",
          flush=True)
    t0 = timer()
    solver = InexactUzawaNonlinear(
        problem=prob, max_iter=1500, rtol=1e-6, verbose=True)
    sol = solver.solve()
    report("result", prob, sol, u_star, y_star, p_star, M_st, tau, N_st,
           timer() - t0, solver)


if __name__ == "__main__":
    main()
