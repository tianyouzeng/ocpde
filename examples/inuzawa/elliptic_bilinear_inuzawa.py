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
    OCProblem, PDENonlinear, ControlConstraint,
    QuadObjective, StateQuadTerm, ControlQuadTerm,
)
from ocpde.solvers.inuzawa_nonlinear import InexactUzawaNonlinear


ALPHA = 1e-2
LOWER, UPPER = 0.3, 1.0
LEVEL = 7


def build_problem():
    fem = UnitSquareTriMeshP1(discret_level=LEVEL)
    N = fem.num_free_dof
    K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
    m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
    M_lump = sp.csr_matrix(sp.diags(m))
    node_free = fem.node[fem.free_dof, :]

    s = lambda x: np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])
    s_free = s(node_free).reshape(-1)
    y_star = s_free.copy()
    u_star = np.clip(s_free**2, LOWER, UPPER)
    f = 2.0 * np.pi**2 * s_free + s_free * u_star
    yd = s_free * (1.0 - 2.0 * np.pi**2 * ALPHA) - ALPHA * s_free * u_star
    rhs = m * f

    objective = QuadObjective(
        state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_lump,
                                   target_vec=yd, mass_lump_diag=m)],
        control_terms=[ControlQuadTerm(weight=ALPHA, mass_mat=M_lump,
                                       mass_lump_diag=m)])
    mg = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
    mg.construct_res_list()
    pde = PDENonlinear(
        num_state_dof=N,
        residual=lambda y, u: K @ y + m * (y * u) - rhs,
        jac_state=lambda y, u: (K + sp.diags(m * u)).tocsr(),
        jac_control=lambda y, u: [sp.diags(m * y).tocsr()],
        control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
        control_mass_mat=[M_lump],
        hess_state_control=lambda y, u, p: sp.diags(m * p).tocsr(),
        hess_state_control_lump=lambda y, u, p: m * p,
        linearized_state_precond=mg,
        default_solver="direct")
    constraint = ControlConstraint(
        lower_bounds=[np.full((N,), LOWER)], upper_bounds=[np.full((N,), UPPER)])
    problem = OCProblem(pde=pde, obj=objective,
                        control_constraint=constraint)
    return problem, u_star, y_star, N


def run(label, problem, u_star, y_star, N, **solver_kwargs):
    rel = lambda a, b: np.linalg.norm(a - b, np.inf) / np.linalg.norm(b, np.inf)
    print(f"\n[solve:{label}] InexactUzawaNonlinear ...", flush=True)
    t0 = timer()
    solver = InexactUzawaNonlinear(
        problem=problem, max_iter=1500, atol=1e-5, init_state_solve=True,
        verbose=False, **solver_kwargs)
    sol = solver.solve()
    elapsed = timer() - t0
    y_h, u_h = sol[:N], sol[N:2 * N]
    e_res = problem.pde.residual(y_h, u_h)

    print(f"[{label}] preconds (W, D, Q_B) = "
          f"({solver._control_precond_source}, "
          f"{solver._state_precond_source}, "
          f"{solver._schur_precond_source})", flush=True)
    print(f"[{label}] converged = {solver.converged}  "
          f"iterations = {solver.last_iter}  wall = {elapsed:.2f} s", flush=True)
    print(f"[{label}] rel Linf err  u    = {rel(u_h, u_star):.3e}", flush=True)
    print(f"[{label}] rel Linf err  y    = {rel(y_h, y_star):.3e}", flush=True)
    print(f"[{label}] ||e(y_h,u_h)||_inf = {np.linalg.norm(e_res, np.inf):.3e}",
          flush=True)
    print(f"[{label}] u in [{u_h.min():.4f}, {u_h.max():.4f}]  "
          f"(bounds [{LOWER}, {UPPER}])", flush=True)
    return u_h


def main() -> None:
    print(f"[setup] level={LEVEL}, alpha={ALPHA}", flush=True)
    problem, u_star, y_star, N = build_problem()
    print(f"[setup] N free dof = {N}", flush=True)

    u_frozen = run("frozen", problem, u_star, y_star, N)
    problem2, *_ = build_problem()
    u_refresh = run("refresh-25", problem2, u_star, y_star, N,
                    precond_refresh_period=25)

    rel = lambda a, b: np.linalg.norm(a - b, np.inf) / np.linalg.norm(b, np.inf)
    print(f"\n[compare] rel Linf diff u (frozen vs refresh) = "
          f"{rel(u_refresh, u_frozen):.3e}", flush=True)


if __name__ == "__main__":
    main()
