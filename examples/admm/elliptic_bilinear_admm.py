"""Elliptic bilinear control with a control box.

    min  J(y, u) = 1/2 ||y - y_d||_M^2 + alpha/2 ||u||_M^2
    s.t. -Delta y + y * u = f   in  Omega = (0, 1)^2,
              y = 0             on  partial Omega,
              a <= u <= b       in  Omega,

with alpha = 1e-2, a = 0.3, b = 1, s(x) = sin(pi x_1) sin(pi x_2) and::

    y*(x)  = s
    u*(x)  = clip(s^2, a, b)
    p*(x)  = -alpha s
    f(x)   = 2 pi^2 s + s u*
    y_d(x) = (1 - 2 pi^2 alpha) s - alpha s u*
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
    ControlQuadTerm,
    OCProblem,
    PDENonlinear,
    QuadObjective,
    StateQuadTerm,
)
from ocpde.solvers.admm_nonlinear import ADMMNonlinear


ALPHA = 1e-2
LOWER, UPPER = 0.3, 1.0
LEVEL = 7
MAX_ITER = 100
INNER_MAX_ITER = 300


def build_problem(level: int):
    """Build the discretized bilinear OCP and its nodal reference fields."""
    fem = UnitSquareTriMeshP1(discret_level=level)
    n = fem.num_free_dof
    K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
    m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
    M_lump = sp.diags(m, format="csr")
    free_coords = fem.node[fem.free_dof, :]

    s = lambda x: np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])
    s_free = np.asarray(s(free_coords)).reshape(-1)
    y_star = s_free.copy()
    p_star = -ALPHA * s_free
    u_star = np.clip(s_free**2, LOWER, UPPER)
    f = 2.0 * np.pi**2 * s_free + s_free * u_star
    yd = (1.0 - 2.0 * np.pi**2 * ALPHA) * s_free - ALPHA * s_free * u_star
    rhs = m * f

    objective = QuadObjective(
        state_terms=[
            StateQuadTerm(
                weight=1.0,
                mass_mat=M_lump,
                target_vec=yd,
                mass_lump_diag=m,
            )
        ],
        control_terms=[
            ControlQuadTerm(
                weight=ALPHA, mass_mat=M_lump, mass_lump_diag=m
            )
        ],
    )
    # Partial-linear split of K y + m (y u) - m f: K is lhs_mat, m f is rhs_vec.
    pde = PDENonlinear(
        num_state_dof=n,
        residual=lambda y, u: m * (y * u),
        jac_state=lambda y, u: sp.diags(m * u).tocsr(),
        jac_control=lambda y, u: [sp.diags(m * y).tocsr()],
        control_block_sizes=[n],
        state_lump_diag=m,
        control_lump_diags=[m],
        control_mass_mat=[M_lump],
        hess_state_control=lambda y, u, p: sp.diags(m * p).tocsr(),
        hess_state_control_lump=lambda y, u, p: m * p,
        lhs_mat=K,
        rhs_vec=rhs,
        default_solver="direct",
    )
    constraint = ControlConstraint(
        lower_bounds=[np.full(n, LOWER)],
        upper_bounds=[np.full(n, UPPER)],
    )
    problem = OCProblem(
        pde=pde, obj=objective, control_constraint=constraint
    )
    references = (u_star, y_star, p_star)
    return problem, references, M_lump, n


def _mass_norm(v, mass) -> float:
    v = np.asarray(v).reshape(-1)
    return float(np.sqrt(v @ (mass @ v)))


def main() -> None:
    print(f"[setup] level={LEVEL}, alpha={ALPHA}", flush=True)
    problem, refs, mass, n = build_problem(LEVEL)
    u_star, y_star, p_star = refs
    print(f"[setup] free state/control DOFs = {n}/{n}", flush=True)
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

    y_h = sol[:n]
    u_h = sol[n:2 * n]
    p_h = sol[2 * n:3 * n]
    e_res = problem.pde.residual(y_h, u_h)
    kkt = solver.kkt_residual()

    norm = lambda v: _mass_norm(v, mass)
    rel_u = norm(u_h - u_star) / norm(u_star)
    rel_y = norm(y_h - y_star) / norm(y_star)
    rel_p = norm(p_h - p_star) / norm(p_star)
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
    print(f"[result] relative M errors: u={rel_u:.3e}, y={rel_y:.3e}, "
          f"p={rel_p:.3e}", flush=True)
    print(f"[result] ||e(y,u)||_inf = {np.linalg.norm(e_res, np.inf):.3e}  "
          f"||u_unprojected-z||_M = {split_gap:.3e}", flush=True)
    print(f"[result] relative Hilbert KKT = {kkt.relative_residual:.3e} "
          f"(r_y={kkt.r_y_norm:.2e}, r_p={kkt.r_p_norm:.2e}, "
          f"r_c={kkt.r_c_norm:.2e})", flush=True)
    print(f"[result] returned u in [{u_h.min():.6f}, {u_h.max():.6f}], "
          f"active lower/upper = {active_lower:.1%}/{active_upper:.1%}, "
          f"||u-z||_inf = {np.linalg.norm(u_h - solver.z, np.inf):.3e}",
          flush=True)


if __name__ == "__main__":
    main()
