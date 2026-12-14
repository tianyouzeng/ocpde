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

from __future__ import annotations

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
    ControlConstraint,
    Objective,
    OCProblem,
    PDENonlinear,
)
from ocpde.solvers.admm_nonlinear import ADMMNonlinear
from ocpde.spacetime import (
    SemiImplicitEuler,
    TDPDENonlinear,
    TimeIntObjective,
)


ALPHA = 1e-3
LOWER, UPPER = -1.0, 1.0
T_FINAL = 1.0
J_STAR = 5.2451e-4
LEVEL = 6
N_T = 256
MAX_ITER = 100
INNER_MAX_ITER = 300
A_COEF = -(2.0 * np.pi**2 + 1.0) / (2.0 * np.pi**2 + 2.0)
B_COEF = 1.0


def build_problem(level: int, n_t: int):
    """Build and lower the semilinear space-time problem."""
    fem = UnitSquareTriMeshP1(discret_level=level)
    K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
    m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
    M_lump = sp.diags(m, format="csr")
    free_coords = fem.node[fem.free_dof, :]
    n_sp = m.size

    s = lambda x: np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])
    theta = lambda t: A_COEF * t**2 + B_COEF * t
    q_poly = lambda t: 2.0 * A_COEF * t + B_COEF + 2.0 * np.pi**2 * theta(t)
    reaction = lambda y: y * (y - 0.25) * (y + 1.0)
    reaction_prime = lambda y: 3.0 * y**2 + 1.5 * y - 0.25
    plane = lambda x: 2.0 * (x[:, [0]] + x[:, [1]]) - 2.0

    y_star_fn = lambda x, t: s(x) * theta(t)
    u_star_fn = lambda x, t: np.clip(plane(x), LOWER, UPPER) + 0.0 * t
    p_star_fn = lambda x, t: ALPHA * s(x) * q_poly(t)
    source_fn = lambda x, t: (
        reaction(y_star_fn(x, t)) + s(x) * q_poly(t) - u_star_fn(x, t)
    )
    yd_fn = lambda x, t: (
        (1.0 + 4.0 * np.pi**4 * ALPHA) * y_star_fn(x, t)
        - 2.0 * A_COEF * ALPHA * s(x)
        + ALPHA * s(x) * q_poly(t) * reaction_prime(y_star_fn(x, t))
    )

    def e_z_fn(x, t):
        w = plane(x)
        sq = s(x) * q_poly(t)
        lower = ALPHA * np.maximum(0.0, 1.0 + sq)
        inner = ALPHA * (sq - w)
        upper = -ALPHA * np.maximum(0.0, 1.0 - sq)
        return np.where(w <= LOWER, lower, np.where(w >= UPPER, upper, inner))

    load = lambda t: m * np.asarray(source_fn(free_coords, t)).reshape(-1)
    spatial_pde = PDENonlinear(
        num_state_dof=n_sp,
        residual=lambda y, u: m * reaction(y),
        jac_state=lambda y, u: sp.diags(m * reaction_prime(y)).tocsr(),
        jac_control=None,
        control_block_sizes=[n_sp],
        state_lump_diag=m,
        control_lump_diags=[m],
        control_mass_mat=[M_lump],
        hess_state_state=lambda y, u, p: sp.diags(
            m * (6.0 * y + 1.5) * p
        ).tocsr(),
        hess_state_state_lump=lambda y, u, p: m * (6.0 * y + 1.5) * p,
        lhs_mat=K,
        control_ops=[M_lump],
    )
    time_pde = TDPDENonlinear(
        M_lump,
        spatial_pde,
        rhs_vec=load,
        initial=np.zeros(n_sp),
        free_coords=free_coords,
    )
    scheme = SemiImplicitEuler(n_t=n_t, t_final=T_FINAL)
    pde, layout = time_pde.discretize(
        scheme,
        install_as="solver",
        spatial_default_solver="direct",
    )
    n_st = layout.num_state_dof
    M_st = sp.block_diag([M_lump] * n_t, format="csr")

    alpha_m = ALPHA * m
    hess_y = M_lump.tocsr()
    hess_u = sp.diags(alpha_m, format="csr")
    zero_yu = sp.csr_matrix((n_sp, n_sp))

    def slab_objective(t: float) -> Objective:
        yd = np.asarray(yd_fn(free_coords, t)).reshape(-1)
        weighted_yd = m * yd
        ez_covector = m * np.asarray(e_z_fn(free_coords, t)).reshape(-1)
        offset = 0.5 * float(yd @ weighted_yd)
        return Objective(
            obj=lambda y, u: (
                0.5 * float(y @ (m * y))
                - float(y @ weighted_yd)
                + offset
                + 0.5 * float(u @ (alpha_m * u))
                + float(u @ ez_covector)
            ),
            obj_grad_state=lambda y, u: m * y - weighted_yd,
            obj_grad_control=lambda y, u: alpha_m * u + ez_covector,
            obj_hess_state_state=lambda y, u: hess_y,
            obj_hess_control_control=lambda y, u: hess_u,
            obj_hess_state_control=lambda y, u: zero_yu,
            is_obj_hess_const=True,
            is_obj_hess_block_diagonal=True,
            obj_hess_precond=lambda y, u: lambda r: np.concatenate(
                [r[:n_sp] / m, r[n_sp:] / alpha_m]
            ),
            obj_hess_control_control_lump=lambda y, u: alpha_m,
            obj_hess_state_state_lump=lambda y, u: m,
        )

    objective = TimeIntObjective(layout, slab_objective)
    constraint = ControlConstraint(
        lower_bounds=[np.full(n_st, LOWER)],
        upper_bounds=[np.full(n_st, UPPER)],
    )
    problem = OCProblem(
        pde=pde, obj=objective, control_constraint=constraint
    )
    references = (
        layout.nodal_interpolation(u_star_fn),
        layout.nodal_interpolation(y_star_fn),
        layout.nodal_interpolation(p_star_fn),
    )
    return problem, references, M_st, layout.tau, n_sp, n_st


def _l2_l2_norm(v, mass, tau: float) -> float:
    v = np.asarray(v).reshape(-1)
    return float(np.sqrt(tau * (v @ (mass @ v))))


def main() -> None:
    print(f"[setup] level={LEVEL}, n_t={N_T}, alpha={ALPHA} "
          f"(SemiImplicitEuler / IMEX)",
          flush=True)
    problem, refs, M_st, tau, n_sp, n_st = build_problem(LEVEL, N_T)
    u_star, y_star, p_star = refs
    print(f"[setup] spatial DOFs={n_sp}, stacked state/control DOFs={n_st}/{n_st}",
          flush=True)
    print("[solve] ADMMNonlinear (gradient descent u-subproblems) ...", flush=True)

    inner_tolerance = lambda k: max(1e-4 * 0.3**k, 1e-8)
    solver = ADMMNonlinear(
        problem=problem,
        max_iter=MAX_ITER,
        rtol=1e-6,
        atol=0,
        subproblem_tol=inner_tolerance,
        subproblem_solver="gd",
        subproblem_solver_opts={"max_iter": INNER_MAX_ITER},
        verbose=True,
    )
    t0 = timer()
    sol = solver.solve()
    elapsed = timer() - t0

    y_h = sol[:n_st]
    u_h = sol[n_st:2 * n_st]
    p_h = sol[2 * n_st:3 * n_st]
    e_res = problem.pde.residual(y_h, u_h)
    kkt = solver.kkt_residual()

    norm = lambda v: _l2_l2_norm(v, M_st, tau)
    rel_u = norm(u_h - u_star) / norm(u_star)
    rel_y = norm(y_h - y_star) / norm(y_star)
    rel_p = norm(p_h - p_star) / norm(p_star)
    objective = tau * problem.obj.obj(y_h, u_h)
    active_lower = float(np.mean(u_h <= LOWER + 1e-10))
    active_upper = float(np.mean(u_h >= UPPER - 1e-10))
    split_gap = norm(solver.unprojected_control - solver.z)
    outer_iters = 0 if solver.last_iter is None else solver.last_iter + 1

    print(f"\n[result] converged = {solver.converged}  "
          f"outer iterations = {outer_iters}  "
          f"inner iterations = {solver.total_inner_iter}", flush=True)
    print(f"[result] beta = {solver.beta:.3e}  wall = {elapsed:.2f} s",
          flush=True)
    print(f"[result] last inner ||grad F_k||_U* = "
          f"{solver.last_inner_grad_norm:.3e}  "
          f"inner failures = {solver.n_inner_failures}  "
          f"worst ratio = {solver.worst_inner_grad_ratio:.3e}", flush=True)
    print(f"[result] PDE solves = {solver.total_pde_solves} "
          f"(final state/adjoint = {solver.n_final_state_solves}/"
          f"{solver.n_final_adjoint_solves})", flush=True)
    print(f"[result] relative L2(Q) errors: u={rel_u:.3e}, y={rel_y:.3e}, "
          f"p={rel_p:.3e}", flush=True)
    print(f"[result] J(y,u) = {objective:.6e} "
          f"(reference {J_STAR:.6e}, absolute error "
          f"{abs(objective - J_STAR):.3e})", flush=True)
    print(f"[result] ||e(y,u)||_inf = {np.linalg.norm(e_res, np.inf):.3e}  "
          f"||u_unprojected-z||_L2(Q) = {split_gap:.3e}", flush=True)
    print(f"[result] relative Hilbert KKT = {kkt.relative_residual:.3e} "
          f"(r_y={kkt.r_y_norm:.2e}, r_p={kkt.r_p_norm:.2e}, "
          f"r_c={kkt.r_c_norm:.2e})", flush=True)
    print(f"[result] returned u in [{u_h.min():.6f}, {u_h.max():.6f}], "
          f"active lower/upper = {active_lower:.1%}/{active_upper:.1%}, "
          f"||u-z||_inf = {np.linalg.norm(u_h - solver.z, np.inf):.3e}",
          flush=True)


if __name__ == "__main__":
    main()
