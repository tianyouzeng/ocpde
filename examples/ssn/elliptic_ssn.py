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
from ocpde.preconditioners.multigrid import TriangleP1Multigrid
from ocpde.problems import (
    OCProblem,
    PDELinear,
    ControlConstraint,
    QuadObjective,
    StateQuadTerm,
    ControlQuadTerm,
)
from ocpde.solvers.ssn.solver import SSNLinear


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
# FEM discretization + multigrid
# ---------------------------------------------------------------------------
print(f"[demo] Building FEM/MG hierarchy (discret_level={DISCRET_LEVEL})...")
fem = UnitSquareTriMeshP1(discret_level=DISCRET_LEVEL)
N = fem.num_free_dof
free_dof = fem.free_dof
node = fem.node
print(f"[demo] Free DOFs on finest level: {N}")

K        = fem.stiffness_free(coeff_a)
M        = fem.mass_free()
M_lump   = fem.mass_lumped_free()
M_lump_diag     = np.asarray(M_lump.diagonal(), dtype=np.float64)   # (N,)

# The Schur preconditioner always uses the lumped diagonal.
M_op = M_lump if USE_LUMPED_MASS else M
print(f"[demo] Mass formulation: {'lumped' if USE_LUMPED_MASS else 'consistent'}")

ydh_free = fem.nodal_interpolation_free(target_state)   # (N, 1)
rhs_vec  = fem.rhs_vec_free(rhs_f)                      # (N,)

multigrid = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
multigrid.construct_res_list()


# ---------------------------------------------------------------------------
# Discretized objective
# ---------------------------------------------------------------------------
# J(y, u) = 1/2 (y - y_d)^T M_op (y - y_d) + alpha/2 u^T M_op u.

objective = QuadObjective(
    state_terms=[
        StateQuadTerm(
            weight=1.0,
            mass_mat=M_op,
            target_vec=ydh_free,
            mass_lump_diag=M_lump_diag,
        ),
    ],
    control_terms=[
        ControlQuadTerm(
            weight=ALPHA,
            mass_mat=M_op,
            mass_lump_diag=M_lump_diag,
        ),
    ],
)


# ---------------------------------------------------------------------------
# Discretized PDE & control constraint
# ---------------------------------------------------------------------------
pde = PDELinear(
    num_state_dof=N,
    lhs_mat=K,
    control_ops=[M_op],
    rhs_vec=rhs_vec,
    state_lump_diag=M_lump_diag,
    control_lump_diags=[M_lump_diag],
    control_mass_mat=[M_op],
    precond=multigrid,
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
print("[demo] Running SSNLinear.solve() ...")
ssn = SSNLinear(problem=problem, prox_param=ALPHA, rtol=1e-8, gmres_sigma=1e-1, clip_control=True)
time_start = timer()
sol = ssn.solve()
time_end = timer()
print(f"[demo] SSNLinear.solve() completed in {time_end - time_start:.2f} seconds.")
y_h = sol[:N]
u_h = sol[N : 2 * N]


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------
node_free = node[free_dof, :]
u_star = exact_control(node_free).reshape(-1)
y_star = exact_state(node_free).reshape(-1)

err_u_inf = np.linalg.norm(u_h - u_star, ord=np.inf)
err_y_inf = np.linalg.norm(y_h - y_star, ord=np.inf)
err_u_M = float(np.sqrt(((u_h - u_star).reshape(-1, 1).T @ (M_op @ (u_h - u_star).reshape(-1, 1)))[0, 0]))
err_y_M = float(np.sqrt(((y_h - y_star).reshape(-1, 1).T @ (M_op @ (y_h - y_star).reshape(-1, 1)))[0, 0]))

pde_res = K @ y_h - M_op @ u_h - rhs_vec
print()
print(f"[demo] Mass formulation: {'lumped' if USE_LUMPED_MASS else 'consistent'}")
print(f"||u_h - u*||_inf = {err_u_inf:.3e}")
print(f"||y_h - y*||_inf = {err_y_inf:.3e}")
print(f"||u_h - u*||_M   = {err_u_M:.3e}")
print(f"||y_h - y*||_M   = {err_y_M:.3e}")
print(f"||K y_h - M u_h - M f||_inf = {np.linalg.norm(pde_res, ord=np.inf):.3e}")
print(f"u_h range: [{u_h.min():.4f}, {u_h.max():.4f}]")

assert np.all(u_h >= LOWER_BOUND - 1e-3), "Lower bound violated!"
assert np.all(u_h <= UPPER_BOUND + 1e-3), "Upper bound violated!"
print("Box constraints satisfied.")
