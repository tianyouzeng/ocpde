"""Elliptic distributed control with a control box.

    min  J(y, u) = 1/2 ||y - y_d||_M^2 + alpha/2 ||u||_M^2
    s.t. -Delta y = u + f  in  Omega = (0, 1)^2,
              y = 0        on  partial Omega,
              a <= u <= b  in  Omega,

with alpha = 1e-3, a = 0.3, b = 1, s(x) = sin(pi x_1) sin(pi x_2) and::

    y*(x)  = pi^2 alpha s(x)
    u*(x)  = clip(2 s(x), a, b)
    f(x)   = 2 pi^4 alpha s(x) - u*(x)
    y_d(x) = 5 pi^2 alpha s(x)
"""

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
    ControlConstraint,
    QuadObjective,
    StateQuadTerm,
    ControlQuadTerm,
)
from ocpde.solvers.cp import CPLinear


# ---------------------------------------------------------------------------
# Problem data
# ---------------------------------------------------------------------------
ALPHA = 1e-3
LOWER_BOUND = 0.3
UPPER_BOUND = 1.0
DISCRET_LEVEL = 7

USE_LUMPED_MASS = True


sin_mode      = lambda x: np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])
coeff_a       = lambda x: np.eye(2)
rhs_f         = lambda x: 2.0 * np.pi**4 * ALPHA * sin_mode(x) - np.clip(2.0 * sin_mode(x), LOWER_BOUND, UPPER_BOUND)
target_state  = lambda x: 5.0 * np.pi**2 * ALPHA * sin_mode(x)
exact_control = lambda x: np.clip(2.0 * sin_mode(x), LOWER_BOUND, UPPER_BOUND)
exact_state   = lambda x: np.pi**2 * ALPHA * sin_mode(x)


# ---------------------------------------------------------------------------
# FEM discretization
# ---------------------------------------------------------------------------
print(f"[demo:direct] Building in-repo FEM hierarchy (discret_level={DISCRET_LEVEL})...")
fem = UnitSquareTriMeshP1(discret_level=DISCRET_LEVEL)
N = fem.num_free_dof
free_dof = fem.free_dof
node = fem.node
print(f"[demo:direct] Free DOFs on finest level: {N}")

K        = fem.stiffness_free(coeff_a)
M        = fem.mass_free()
M_lump   = fem.mass_lumped_free()
M_lump_diag = np.asarray(M_lump.diagonal(), dtype=np.float64)

M_op = M_lump if USE_LUMPED_MASS else M
print(f"[demo:direct] Mass formulation: {'lumped' if USE_LUMPED_MASS else 'consistent'}")

ydh_free = fem.nodal_interpolation_free(target_state)
rhs_vec  = fem.rhs_vec_free(rhs_f)


# ---------------------------------------------------------------------------
# Discretized objective / PDE / control constraint
# ---------------------------------------------------------------------------
objective = QuadObjective(
    state_terms=[
        StateQuadTerm(weight=1.0, mass_mat=M_op, target_vec=ydh_free,
                      mass_lump_diag=M_lump_diag),
    ],
    control_terms=[
        ControlQuadTerm(weight=ALPHA, mass_mat=M_op, mass_lump_diag=M_lump_diag),
    ],
)

pde = PDELinear(
    num_state_dof=N,
    lhs_mat=K,
    control_ops=[M_op],
    rhs_vec=rhs_vec,
    state_lump_diag=M_lump_diag,
    control_lump_diags=[M_lump_diag],
    control_mass_mat=[M_op],
    default_solver="cholmod",
)

control_constraint = ControlConstraint(
    lower_bounds=[np.full((N,), LOWER_BOUND)],
    upper_bounds=[np.full((N,), UPPER_BOUND)],
)

problem = OCProblem(
    pde=pde,
    obj=objective,
    control_constraint=control_constraint,
)


# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------
print("[demo:direct] Running CPLinear.solve() (stepsize='classical', auto ||S||) ...")
cp = CPLinear(
    problem=problem,
    stepsize="classical",
    rtol=1e-5,
    max_iter=500,
    verbose=True,
)
time_start = timer()
sol = cp.solve()
time_end = timer()
print(f"[demo:direct] CPLinear.solve() completed in {time_end - time_start:.2f} seconds "
      f"(tau={cp.tau:.3e}, sigma={cp.sigma:.3e}, ||S||~{cp.pdesol_op_norm_used:.3e}).")
print(f"[demo:direct] outer iters = {(cp.last_iter or 0) + 1}, converged = {cp.converged}, "
      f"PDE solves: {cp.n_state_solves} forward / {cp.n_adjoint_solves} adjoint.")
y_h  = sol[:N]
u_h  = sol[N : 2 * N]


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------
node_free = node[free_dof, :]
u_star = exact_control(node_free).reshape(-1)
y_star = exact_state(node_free).reshape(-1)

M_norm = lambda v: float(np.sqrt((v.reshape(1, -1) @ (M_op @ v.reshape(-1, 1)))[0, 0]))

rel_u_inf = np.linalg.norm(u_h - u_star, np.inf) / np.linalg.norm(u_star, np.inf)
rel_y_inf = np.linalg.norm(y_h - y_star, np.inf) / np.linalg.norm(y_star, np.inf)
rel_u_M = M_norm(u_h - u_star) / M_norm(u_star)
rel_y_M = M_norm(y_h - y_star) / M_norm(y_star)

pde_res = K @ y_h - M_op @ u_h - rhs_vec
rhs_norm = max(np.linalg.norm(rhs_vec, np.inf), 1.0)
fwd_res = np.linalg.norm(pde_res, np.inf) / rhs_norm
print()
print(f"[demo:direct] Mass formulation: {'lumped' if USE_LUMPED_MASS else 'consistent'}")
print(f"||u_h - u*||_inf / ||u*||_inf = {rel_u_inf:.3e}")
print(f"||y_h - y*||_inf / ||y*||_inf = {rel_y_inf:.3e}")
print(f"||u_h - u*||_M   / ||u*||_M   = {rel_u_M:.3e}")
print(f"||y_h - y*||_M   / ||y*||_M   = {rel_y_M:.3e}")
print(f"||K y_h - M u_h - f||_inf / ||f||_inf = {fwd_res:.3e}")
kkt_result = cp.kkt_residual()
print(f"rel KKT (Hilbert) = {kkt_result.relative_residual:.3e}  "
      f"(r_y={kkt_result.r_y_norm:.2e}, r_p={kkt_result.r_p_norm:.2e}, r_c={kkt_result.r_c_norm:.2e})")
print(f"u_h range: [{u_h.min():.4f}, {u_h.max():.4f}]")

assert np.all(u_h >= LOWER_BOUND - 1e-3), "Lower bound violated!"
assert np.all(u_h <= UPPER_BOUND + 1e-3), "Upper bound violated!"
assert fwd_res < 1e-9, f"forward PDE residual {fwd_res:.3e} not at direct-solve accuracy"
print("Box constraints satisfied; forward residual at direct-solve accuracy.")
