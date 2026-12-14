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
from ocpde.solvers.cp_nonlinear import CPNonlinear
from ocpde.spacetime import (
    SemiImplicitEuler,
    TDPDENonlinear,
    TimeIntObjective,
)


ALPHA = 1e-3
LOWER, UPPER = -1.0, 1.0
T_FINAL = 1.0
LEVEL = 6
N_T = 256
MAX_ITER = 100
SOLUTION_DERIVATIVE_BOUND = 0.06
A_COEF = -(2.0 * np.pi**2 + 1.0) / (2.0 * np.pi**2 + 2.0)
B_COEF = 1.0

USE_LUMPED_MASS = True


def build_problem(level: int, n_t: int, use_lumped_mass: bool = True):
    """Build and lower the semilinear space-time problem."""
    fem = UnitSquareTriMeshP1(discret_level=level)
    K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
    m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
    M_lump = sp.diags(m, format="csr")
    M_cons = sp.csr_matrix(fem.mass_free())
    M_op = M_lump if use_lumped_mass else M_cons
    free_coords = fem.node[fem.free_dof, :]
    n_sp = m.size

    s = lambda x: np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])
    theta = lambda t: A_COEF * t**2 + B_COEF * t
    q_poly = lambda t: (
        2.0 * A_COEF * t + B_COEF + 2.0 * np.pi**2 * theta(t)
    )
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
        + ALPHA
        * s(x)
        * q_poly(t)
        * reaction_prime(y_star_fn(x, t))
    )

    def e_z_fn(x, t):
        w = plane(x)
        sq = s(x) * q_poly(t)
        lower = ALPHA * np.maximum(0.0, 1.0 + sq)
        inner = ALPHA * (sq - w)
        upper = -ALPHA * np.maximum(0.0, 1.0 - sq)
        return np.where(
            w <= LOWER, lower, np.where(w >= UPPER, upper, inner)
        )

    load = lambda t: np.asarray(
        M_op @ np.asarray(source_fn(free_coords, t)).reshape(-1)
    ).reshape(-1)

    def reaction_residual(y):
        return np.asarray(M_op @ reaction(y)).reshape(-1)

    def reaction_jacobian(y):
        return (M_op @ sp.diags(reaction_prime(y), format="csr")).tocsr()

    def reaction_adjoint_hessian(y, p):
        # For r(y)=M R(y), Hess_y[p^T r(y)] is diagonal with entries
        # R''(y) * (M^T p); it is not M*diag(R''(y)*p) when M is consistent.
        diagonal = (6.0 * y + 1.5) * np.asarray(M_op.T @ p).reshape(-1)
        return sp.diags(diagonal, format="csr")

    spatial_pde = PDENonlinear(
        num_state_dof=n_sp,
        residual=lambda y, u: reaction_residual(y),
        jac_state=lambda y, u: reaction_jacobian(y),
        jac_control=None,
        control_block_sizes=[n_sp],
        state_lump_diag=m,
        control_lump_diags=[m],
        control_mass_mat=[M_op],
        hess_state_state=lambda y, u, p: reaction_adjoint_hessian(y, p),
        hess_state_state_lump=lambda y, u, p: (
            (6.0 * y + 1.5) * np.asarray(M_op.T @ p).reshape(-1)
        ),
        lhs_mat=K,
        control_ops=[M_op],
    )
    time_pde = TDPDENonlinear(
        M_op,
        spatial_pde,
        rhs_vec=load,
        initial=np.zeros(n_sp),
        state_mass_lump=m,
        free_coords=free_coords,
    )
    scheme = SemiImplicitEuler(n_t=n_t, t_final=T_FINAL)
    pde, layout = time_pde.discretize(
        scheme,
        install_as="solver",
        spatial_default_solver="direct",
    )
    n_st = layout.num_state_dof
    M_st = sp.block_diag([M_op] * n_t, format="csr")

    hess_y = M_op.tocsr()
    hess_u = (ALPHA * M_op).tocsr()
    zero_yu = sp.csr_matrix((n_sp, n_sp))

    def slab_objective(t: float) -> Objective:
        yd = np.asarray(yd_fn(free_coords, t)).reshape(-1)
        weighted_yd = np.asarray(M_op @ yd).reshape(-1)
        ez = np.asarray(e_z_fn(free_coords, t)).reshape(-1)
        ez_covector = np.asarray(M_op @ ez).reshape(-1)
        offset = 0.5 * float(yd @ weighted_yd)
        return Objective(
            obj=lambda y, u: (
                0.5 * float(y @ (M_op @ y))
                - float(y @ weighted_yd)
                + offset
                + 0.5 * ALPHA * float(u @ (M_op @ u))
                + float(u @ ez_covector)
            ),
            obj_grad_state=lambda y, u: (
                np.asarray(M_op @ y).reshape(-1) - weighted_yd
            ),
            obj_grad_control=lambda y, u: (
                ALPHA * np.asarray(M_op @ u).reshape(-1) + ez_covector
            ),
            obj_hess_state_state=lambda y, u: hess_y,
            obj_hess_control_control=lambda y, u: hess_u,
            obj_hess_state_control=lambda y, u: zero_yu,
            is_obj_hess_const=True,
            is_obj_hess_block_diagonal=True,
            obj_hess_precond=lambda y, u: lambda r: np.concatenate(
                [r[:n_sp] / m, r[n_sp:] / (ALPHA * m)]
            ),
            obj_hess_control_control_lump=lambda y, u: ALPHA * m,
            obj_hess_state_state_lump=lambda y, u: m,
        )

    objective = TimeIntObjective(layout, slab_objective)
    constraint = ControlConstraint(
        [np.full(n_st, LOWER)], [np.full(n_st, UPPER)]
    )
    problem = OCProblem(pde, objective, constraint)
    references = (
        layout.nodal_interpolation(u_star_fn),
        layout.nodal_interpolation(y_star_fn),
        layout.nodal_interpolation(p_star_fn),
    )
    return problem, references, M_st, layout.tau, n_sp, n_st


def _l2_l2_norm(value, mass, tau: float) -> float:
    value = np.asarray(value).reshape(-1)
    return float(np.sqrt(tau * (value @ (mass @ value))))


def main() -> None:
    mass_kind = "lumped" if USE_LUMPED_MASS else "consistent"
    print(
        f"[setup] level={LEVEL}, n_t={N_T}, alpha={ALPHA} "
        f"(semi-implicit Euler, {mass_kind} mass)",
        flush=True,
    )
    problem, refs, mass, tau, n_sp, n_st = build_problem(
        LEVEL, N_T, use_lumped_mass=USE_LUMPED_MASS
    )
    u_star, y_star, p_star = refs
    print(
        f"[setup] spatial DOFs={n_sp}, stacked state/control DOFs="
        f"{n_st}/{n_st}",
        flush=True,
    )
    print("[solve] CPNonlinear (full dual-state solve) ...", flush=True)

    solver = CPNonlinear(
        problem,
        max_iter=MAX_ITER,
        rtol=1e-6,
        atol=0,
        stepsize="classical",
        pdesol_op_norm=SOLUTION_DERIVATIVE_BOUND,
        dual_state_mode="full",
        pde_tol=1e-9,
        stop_criterion="both",
        verbose=True,
    )
    t0 = timer()
    sol = solver.solve()
    elapsed = timer() - t0

    y_h = sol[:n_st]
    u_h = sol[n_st:2 * n_st]
    p_h = sol[2 * n_st:3 * n_st]
    residual = problem.pde.residual(y_h, u_h)
    kkt = solver.kkt_residual()
    norm = lambda value: _l2_l2_norm(value, mass, tau)
    rel_u = norm(u_h - u_star) / norm(u_star)
    rel_y = norm(y_h - y_star) / norm(y_star)
    rel_p = norm(p_h - p_star) / norm(p_star)
    iterations = 0 if solver.last_iter is None else solver.last_iter + 1

    print(
        f"\n[result] converged = {solver.converged}  iterations = {iterations}  "
        f"wall = {elapsed:.2f} s",
        flush=True,
    )
    print(
        f"[result] tau/sigma = {solver.tau:.3e}/{solver.sigma:.3e}  "
        f"L bound = {SOLUTION_DERIVATIVE_BOUND:.3e}",
        flush=True,
    )
    print(
        f"[result] nonlinear state / tangent / adjoint solves = "
        f"{solver.n_state_solves}/{solver.n_linearized_state_solves}/"
        f"{solver.n_adjoint_solves}",
        flush=True,
    )
    print(
        f"[result] relative L2(Q) errors: u={rel_u:.3e}, y={rel_y:.3e}, "
        f"p={rel_p:.3e}",
        flush=True,
    )
    print(
        f"[result] ||E(y,u)||_inf = {np.linalg.norm(residual, np.inf):.3e}  "
        f"relative Hilbert KKT = {kkt.relative_residual:.3e}",
        flush=True,
    )
    print(
        f"[result] u in [{u_h.min():.6f}, {u_h.max():.6f}]",
        flush=True,
    )


if __name__ == "__main__":
    main()
