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

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from timeit import default_timer as timer

_REPO_ROOT = Path(__file__).resolve().parents[2]
if importlib.util.find_spec("ocpde") is None:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np
import ufl
from dolfinx import fem as dfem
from dolfinx import mesh as dmesh
from mpi4py import MPI

from ocpde.fem.utils.fenicsx import FenicsxLinearPDE
from ocpde.preconditioners.fenics_amg import HypreAMG
from ocpde.problems import (
    OCProblem,
    PDELinear,
    QuadObjective,
    StateQuadTerm,
    ControlQuadTerm,
    ControlConstraint,
)
from ocpde.solvers.admm import ADMMLinear


# ---------------------------------------------------------------------------
# Problem data
# ---------------------------------------------------------------------------
ALPHA = 1e-3
LOWER_BOUND = 0.3
UPPER_BOUND = 1.0
N_CELLS = 128
USE_LUMPED_MASS = True


def _sin_mode(x):
    return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1])


def rhs_f_expr(x):
    return 2.0 * np.pi**4 * ALPHA * _sin_mode(x) - np.clip(
        2.0 * _sin_mode(x), LOWER_BOUND, UPPER_BOUND
    )


def target_state_expr(x):
    return 5.0 * np.pi**2 * ALPHA * _sin_mode(x)


def exact_control_expr(x):
    return np.clip(2.0 * _sin_mode(x), LOWER_BOUND, UPPER_BOUND)


def exact_state_expr(x):
    return np.pi**2 * ALPHA * _sin_mode(x)


def bcs_factory(V):
    msh = V.mesh
    msh.topology.create_connectivity(msh.topology.dim - 1, msh.topology.dim)
    bdry_facets = dmesh.exterior_facet_indices(msh.topology)
    bdry_dofs = dfem.locate_dofs_topological(V, msh.topology.dim - 1, bdry_facets)
    return [dfem.dirichletbc(0.0, bdry_dofs, V)]


def a_form(y, v):
    return ufl.inner(ufl.grad(y), ufl.grad(v)) * ufl.dx


def b_form(u, v):
    return u * v * ufl.dx


def L_form(v, ctx):
    f = dfem.Function(ctx.V)
    f.interpolate(rhs_f_expr)
    return f * v * ufl.dx


# ---------------------------------------------------------------------------
# FEM stack
# ---------------------------------------------------------------------------
fine_mesh = dmesh.create_unit_square(
    MPI.COMM_SELF, N_CELLS, N_CELLS, dmesh.CellType.triangle
)
print(f"[demo:ADMM-AMG] Building FEniCSx FEM stack (N_cells={N_CELLS}x{N_CELLS}) ...")
t0 = timer()
pde_data = FenicsxLinearPDE(
    element=("Lagrange", 1),
    a_form=a_form,
    b_form=b_form,
    L_form=L_form,
    bcs_factory=bcs_factory,
    mesh_list=[fine_mesh],
)
print(f"[demo:ADMM-AMG] FEM assembly time: {timer() - t0:.2f}s")
print(f"[demo:ADMM-AMG] Free DOFs: {pde_data.num_free_dof}")

K = pde_data.K_free
B = pde_data.B_free
M_cons = pde_data.M_free
M_lump = pde_data.M_lump_free
M_lump_diag = pde_data.M_lump_free_diag
rhs_vec = pde_data.rhs_free
M_op = M_lump if USE_LUMPED_MASS else M_cons
B_op = M_lump if USE_LUMPED_MASS else B
N = pde_data.num_free_dof


amg = HypreAMG(
    pc_hypre_boomeramg_strong_threshold=0.5,
    pc_hypre_boomeramg_coarsen_type="HMIS",
    pc_hypre_boomeramg_interp_type="ext+i",
)


yd_free = pde_data.nodal_interpolation_free(target_state_expr).reshape(-1, 1)

objective = QuadObjective(
    state_terms=[
        StateQuadTerm(weight=1.0, mass_mat=M_op, target_vec=yd_free,
                      mass_lump_diag=M_lump_diag),
    ],
    control_terms=[
        ControlQuadTerm(weight=ALPHA, mass_mat=M_op, mass_lump_diag=M_lump_diag),
    ],
)

pde = PDELinear(
    num_state_dof=N,
    lhs_mat=K,
    control_ops=[B_op],
    rhs_vec=rhs_vec,
    state_lump_diag=M_lump_diag,
    control_lump_diags=[M_lump_diag],
    control_mass_mat=[M_op],
    precond=amg,
)

control_constraint = ControlConstraint(
    lower_bounds=[np.full((N,), LOWER_BOUND)],
    upper_bounds=[np.full((N,), UPPER_BOUND)],
)

problem = OCProblem(pde=pde, obj=objective, control_constraint=control_constraint)


# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------
print("[demo:ADMM-AMG] Running ADMMLinear.solve() (subproblem_solver='cg') ...")
admm = ADMMLinear(
    problem=problem,
    subproblem_solver="cg",
    beta=None,
    rtol=1e-7,
    max_iter=200,
    verbose=False,
)
t0 = timer()
sol = admm.solve()
print(f"[demo:ADMM-AMG] ADMMLinear.solve() completed in {timer() - t0:.2f} seconds "
      f"(beta={admm.beta:.3e}, sigma={admm.sigma:.3f}).")
print(f"[demo:ADMM-AMG] outer iters = {(admm.last_iter or 0) + 1}, "
      f"total inner CG iters = {admm.total_subproblem_iters}, "
      f"converged = {admm.converged}.")
y_h = sol[:N]
u_h = sol[N : 2 * N]


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------
free_coords = pde_data.free_dof_coordinates.T
u_star = exact_control_expr(free_coords)
y_star = exact_state_expr(free_coords)

M_norm = lambda v: float(np.sqrt((v.reshape(1, -1) @ (M_op @ v.reshape(-1, 1)))[0, 0]))

rel_u_inf = np.linalg.norm(u_h - u_star, np.inf) / np.linalg.norm(u_star, np.inf)
rel_y_inf = np.linalg.norm(y_h - y_star, np.inf) / np.linalg.norm(y_star, np.inf)
rel_u_M = M_norm(u_h - u_star) / M_norm(u_star)
rel_y_M = M_norm(y_h - y_star) / M_norm(y_star)
pde_res = K @ y_h - B_op @ u_h - rhs_vec
rhs_norm = max(np.linalg.norm(rhs_vec, np.inf), 1.0)

print()
print(f"[demo:ADMM-AMG] Mass formulation: {'lumped' if USE_LUMPED_MASS else 'consistent'}")
print(f"||u_h - u*||_inf / ||u*||_inf = {rel_u_inf:.3e}")
print(f"||y_h - y*||_inf / ||y*||_inf = {rel_y_inf:.3e}")
print(f"||u_h - u*||_M   / ||u*||_M   = {rel_u_M:.3e}")
print(f"||y_h - y*||_M   / ||y*||_M   = {rel_y_M:.3e}")
print(f"||K y_h - M u_h - rhs||_inf / ||rhs||_inf = {np.linalg.norm(pde_res, np.inf) / rhs_norm:.3e}")
kkt_result = admm.kkt_residual()
print(f"rel KKT (Hilbert) = {kkt_result.relative_residual:.3e}  "
      f"(r_y={kkt_result.r_y_norm:.2e}, r_p={kkt_result.r_p_norm:.2e}, r_c={kkt_result.r_c_norm:.2e})")
print(f"u_h range: [{u_h.min():.4f}, {u_h.max():.4f}]")

assert np.all(u_h >= LOWER_BOUND - 1e-3), "Lower bound violated!"
assert np.all(u_h <= UPPER_BOUND + 1e-3), "Upper bound violated!"
print("Box constraints satisfied.")
