"""Unconstrained elliptic distributed control.

    min  J(y, u) = 1/2 ||y - y_d||_M^2 + alpha/2 ||u||_M^2
    s.t. -Delta y = u + f  in  Omega = (0, 1)^2,
              y = 0        on  partial Omega,

with alpha = 1e-3, s(x) = sin(pi x_1) sin(pi x_2) and::

    y*(x)  = pi^2 alpha s(x)
    u*(x)  = 2 s(x)
    p*(x)  = 2 alpha s(x)
    f(x)   = (2 pi^4 alpha - 2) s(x)
    y_d(x) = 5 pi^2 alpha s(x)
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

from ocpde.fem.utils.unit_square_tri_mesh_p1 import UnitSquareTriMeshP1
from ocpde.problems import (
    OCProblem,
    PDELinear,
    QuadObjective,
    StateQuadTerm,
    ControlQuadTerm,
)
from ocpde.solvers.linesearch import GradientDescent


ALPHA = 1e-3
DISCRET_LEVEL = 5
STEPSIZE_RULE = "wolfe"   # one of "fixed", "armijo", "wolfe", "bb1", "bb2"


def _sin_mode(node):
    return np.sin(np.pi * node[:, 0]) * np.sin(np.pi * node[:, 1])


def rhs_f_expr(node):
    return ((2.0 * np.pi**4 * ALPHA - 2.0) * _sin_mode(node)).reshape(-1, 1)


def target_state_expr(node):
    return (5.0 * np.pi**2 * ALPHA * _sin_mode(node)).reshape(-1, 1)


def exact_control_expr(node):
    return 2.0 * _sin_mode(node)


def exact_state_expr(node):
    return np.pi**2 * ALPHA * _sin_mode(node)


def exact_adjoint_expr(node):
    return 2.0 * ALPHA * _sin_mode(node)


print(f"[demo:GD-reduced:direct] Building UnitSquareTriMeshP1 hierarchy "
      f"(discret_level={DISCRET_LEVEL})...")
t0 = timer()
fem = UnitSquareTriMeshP1(discret_level=DISCRET_LEVEL)
N = fem.num_free_dof
print(f"[demo:GD-reduced:direct] Free DOFs on finest level: {N}")

K = fem.stiffness_free()
M_lump = fem.mass_lumped_free()
M_lump_diag = np.asarray(M_lump.diagonal()).reshape(-1)
rhs_vec = fem.rhs_vec_free(rhs_f_expr)
yd_free = fem.nodal_interpolation_free(target_state_expr).reshape(-1, 1)
print(f"[demo:GD-reduced:direct] FEM assembly time: {timer() - t0:.2f}s")

objective = QuadObjective(
    state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_lump,
                               target_vec=yd_free, mass_lump_diag=M_lump_diag)],
    control_terms=[ControlQuadTerm(weight=ALPHA, mass_mat=M_lump,
                                   mass_lump_diag=M_lump_diag)],
)
pde = PDELinear(
    num_state_dof=N, lhs_mat=K, control_ops=[M_lump], rhs_vec=rhs_vec,
    state_lump_diag=M_lump_diag, control_lump_diags=[M_lump_diag],
    control_mass_mat=[M_lump], default_solver="cholmod",
)
problem = OCProblem(pde=pde, obj=objective)

print(f"[demo:GD-reduced:direct] Running GradientDescent.solve() "
      f"(stepsize_rule={STEPSIZE_RULE!r}) ...")
solver = GradientDescent(
    problem=problem, max_iter=500, rtol=1e-10,
    stepsize_rule=STEPSIZE_RULE, verbose=True,
)
t0 = timer()
sol = solver.solve()
t_solve = timer() - t0
print(
    f"[demo:GD-reduced:direct] solve() completed in {t_solve:.2f}s "
    f"(iters={solver.num_iter}, converged={solver.converged})"
)
y_h = sol[:N]
u_h = sol[N:2 * N]
p_h = sol[2 * N:]


free_nodes = fem.node[fem.free_dof, :]
u_star = exact_control_expr(free_nodes)
y_star = exact_state_expr(free_nodes)
p_star = exact_adjoint_expr(free_nodes)


def M_norm(v):
    val = v.reshape(1, -1) @ (M_lump @ v.reshape(-1, 1))
    return float(np.sqrt(np.asarray(val).reshape(())))


def _safe_rel(num, den):
    return num / den if den > 0.0 else float("nan")


rel_u_inf = _safe_rel(np.linalg.norm(u_h - u_star, np.inf), np.linalg.norm(u_star, np.inf))
rel_y_inf = _safe_rel(np.linalg.norm(y_h - y_star, np.inf), np.linalg.norm(y_star, np.inf))
rel_p_inf = _safe_rel(np.linalg.norm(p_h - p_star, np.inf), np.linalg.norm(p_star, np.inf))
rel_u_M = _safe_rel(M_norm(u_h - u_star), M_norm(u_star))
rel_y_M = _safe_rel(M_norm(y_h - y_star), M_norm(y_star))
rel_p_M = _safe_rel(M_norm(p_h - p_star), M_norm(p_star))

pde_res = K @ y_h - M_lump @ u_h - rhs_vec
adj_res = K.T @ p_h + (M_lump @ y_h - M_lump @ yd_free.reshape(-1))
opt_res = ALPHA * (M_lump @ u_h) - M_lump.T @ p_h
rel_pde = _safe_rel(np.linalg.norm(pde_res, np.inf), np.linalg.norm(M_lump @ u_h + rhs_vec, np.inf))
rel_adj = _safe_rel(np.linalg.norm(adj_res, np.inf), np.linalg.norm(M_lump @ y_h - M_lump @ yd_free.reshape(-1), np.inf))
rel_opt = _safe_rel(np.linalg.norm(opt_res, np.inf), np.linalg.norm(M_lump.T @ p_h, np.inf))

print()
print(f"[demo:GD-reduced:direct] stepsize_rule={STEPSIZE_RULE}  -- relative errors")
print(f"||u_h - u*||_inf / ||u*||_inf = {rel_u_inf:.3e}")
print(f"||y_h - y*||_inf / ||y*||_inf = {rel_y_inf:.3e}")
print(f"||p_h - p*||_inf / ||p*||_inf = {rel_p_inf:.3e}")
print(f"||u_h - u*||_M   / ||u*||_M   = {rel_u_M:.3e}")
print(f"||y_h - y*||_M   / ||y*||_M   = {rel_y_M:.3e}")
print(f"||p_h - p*||_M   / ||p*||_M   = {rel_p_M:.3e}")
print(f"||K y_h - M u_h - f||_inf / ||M u_h + f||_inf       = {rel_pde:.3e}")
print(f"||K^T p_h + M(y_h - y_d)||_inf / ||M(y_h - y_d)||_inf = {rel_adj:.3e}")
print(f"||alpha M u_h - M^T p_h||_inf / ||M^T p_h||_inf      = {rel_opt:.3e}")

assert rel_pde < 1e-9, f"forward PDE residual {rel_pde:.3e} not at direct-solve accuracy"
assert rel_adj < 1e-9, f"adjoint PDE residual {rel_adj:.3e} not at direct-solve accuracy"
print("PDE / adjoint residuals at direct-solve accuracy.")
