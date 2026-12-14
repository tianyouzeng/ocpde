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
)
from ocpde.solvers.inuzawa.solver import InexactUzawaLinear


# ---------------------------------------------------------------------------
# Problem data
# ---------------------------------------------------------------------------
ALPHA = 1e-3
N_CELLS = 128
USE_LUMPED_MASS = True


def _sin_mode(x):
    return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1])


def rhs_f_expr(x):
    return (2.0 * np.pi**4 * ALPHA - 2.0) * _sin_mode(x)


def target_state_expr(x):
    return 5.0 * np.pi**2 * ALPHA * _sin_mode(x)


def exact_control_expr(x):
    return 2.0 * _sin_mode(x)


def exact_state_expr(x):
    return np.pi**2 * ALPHA * _sin_mode(x)


def exact_adjoint_expr(x):
    return 2.0 * ALPHA * _sin_mode(x)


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
print(f"[demo:InUzawa-AMG] Building FEM stack (N_cells={N_CELLS}x{N_CELLS}) ...")
t0 = timer()
pde_data = FenicsxLinearPDE(
    element=("Lagrange", 1),
    a_form=a_form,
    b_form=b_form,
    L_form=L_form,
    bcs_factory=bcs_factory,
    mesh_list=[fine_mesh],
)
print(f"[demo:InUzawa-AMG] FEM assembly time: {timer() - t0:.2f}s")
print(f"[demo:InUzawa-AMG] Free DOFs: {pde_data.num_free_dof}")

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
        StateQuadTerm(
            weight=1.0,
            mass_mat=M_op,
            target_vec=yd_free,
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

problem = OCProblem(pde=pde, obj=objective)


# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------
print("[demo:InUzawa-AMG] Running InexactUzawaLinear.solve() ...")
solver = InexactUzawaLinear(
    problem=problem,
    max_iter=200,
    atol=1e-6,
    state_step_size=0.5,
    adjoint_step_size=0.5,
    verbose=False,
)
t0 = timer()
sol = solver.solve()
t_solve = timer() - t0
print(f"[demo:InUzawa-AMG] InexactUzawaLinear.solve() completed in {t_solve:.2f}s")
y_h = sol[:N]
u_h = sol[N : 2 * N]
p_h = sol[2 * N :]


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------
free_coords = pde_data.free_dof_coordinates.T
u_star = exact_control_expr(free_coords)
y_star = exact_state_expr(free_coords)
p_star = exact_adjoint_expr(free_coords)

err_u_inf = np.linalg.norm(u_h - u_star, ord=np.inf)
err_y_inf = np.linalg.norm(y_h - y_star, ord=np.inf)
err_p_inf = np.linalg.norm(p_h - p_star, ord=np.inf)
diff_u = (u_h - u_star).reshape(-1, 1)
diff_y = (y_h - y_star).reshape(-1, 1)
diff_p = (p_h - p_star).reshape(-1, 1)
err_u_M = float(np.sqrt((diff_u.T @ (M_op @ diff_u))[0, 0]))
err_y_M = float(np.sqrt((diff_y.T @ (M_op @ diff_y))[0, 0]))
err_p_M = float(np.sqrt((diff_p.T @ (M_op @ diff_p))[0, 0]))
u_M_norm = float(np.sqrt((u_star.reshape(1, -1) @ (M_op @ u_star.reshape(-1, 1)))[0, 0]))

pde_res = K @ y_h - B_op @ u_h - rhs_vec
adj_res = K.T @ p_h + (M_op @ y_h - M_op @ yd_free.reshape(-1))
opt_res = ALPHA * (M_op @ u_h) - B_op.T @ p_h

print()
print(f"[demo:InUzawa-AMG] Mass formulation: {'lumped' if USE_LUMPED_MASS else 'consistent'}")
print(f"||u_h - u*||_inf = {err_u_inf:.3e}")
print(f"||y_h - y*||_inf = {err_y_inf:.3e}")
print(f"||p_h - p*||_inf = {err_p_inf:.3e}")
print(f"||u_h - u*||_M   = {err_u_M:.3e}  (||u*||_M = {u_M_norm:.3e})")
print(f"||y_h - y*||_M   = {err_y_M:.3e}")
print(f"||p_h - p*||_M   = {err_p_M:.3e}")
print(f"||K y_h - M u_h - f||_inf       = {np.linalg.norm(pde_res, ord=np.inf):.3e}")
print(f"||K^T p_h + M(y_h - y_d)||_inf  = {np.linalg.norm(adj_res, ord=np.inf):.3e}")
print(f"||alpha M u_h - M^T p_h||_inf   = {np.linalg.norm(opt_res, ord=np.inf):.3e}")
print(f"u_h range: [{u_h.min():.4f}, {u_h.max():.4f}]")
