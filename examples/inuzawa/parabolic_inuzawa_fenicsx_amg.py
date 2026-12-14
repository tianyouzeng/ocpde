"""Unconstrained parabolic distributed control.

    min  1/2 ||y - y_d||^2_L2(Q) + alpha/2 ||u||^2_L2(Q)
    s.t. y_t - Delta y = u           in Q = (-1,1)^2 x (0,T),
         y = 0                       on the spatial boundary,
         y(0) = y_0,

with T = 1, alpha = 0.05, d = 2, c(x) = cos(pi x_1/2) cos(pi x_2/2) and::

    y*(x,t)  = (A e^T - B e^t) c(x),
    u*(x,t)  = (1/alpha) (e^T - e^t) c(x),
    p*(x,t)  = (e^T - e^t) c(x),
    y_d(x,t) = (C_1 e^T + C_2 e^t) c(x),
    y_0(x)   = y*(x,0),

    A   = 4/(d pi^2 alpha),         B   = 4/((4 + d pi^2) alpha),
    C_1 = d pi^2/4 + A,             C_2 = 1 - d pi^2/4 - B.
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
import scipy.sparse
import ufl
from dolfinx import fem as dfem
from dolfinx import mesh as dmesh
from mpi4py import MPI

from ocpde.fem.utils.fenicsx import FenicsxLinearPDE
from ocpde.preconditioners.fenics_amg import HypreAMG
from ocpde.problems import OCProblem
from ocpde.spacetime import (
    BackwardEuler,
    TDPDELinear,
    TimeHomoQuadObjective,
)
from ocpde.solvers.inuzawa.solver import InexactUzawaLinear


# ---------------------------------------------------------------------------
# Problem data
# ---------------------------------------------------------------------------
DIM, T_FINAL, ALPHA = 2, 1.0, 0.05
N_CELLS, N_T = 64, 32

A_COEF = 4.0 / (DIM * np.pi**2 * ALPHA)
B_COEF = 4.0 / ((4.0 + DIM * np.pi**2) * ALPHA)
C1 = (DIM * np.pi**2 / 4.0) + 4.0 / (DIM * np.pi**2 * ALPHA)
C2 = 1.0 - (DIM * np.pi**2 / 4.0) - 4.0 / ((4.0 + DIM * np.pi**2) * ALPHA)


def _cosprod_rows(x):
    return np.prod(np.cos(0.5 * np.pi * x), axis=-1, keepdims=True)


def exact_state(x, t):
    return (A_COEF * np.exp(T_FINAL) - B_COEF * np.exp(t)) * _cosprod_rows(x)


def exact_control(x, t):
    return (1.0 / ALPHA) * (np.exp(T_FINAL) - np.exp(t)) * _cosprod_rows(x)


def exact_adjoint(x, t):
    return ALPHA * exact_control(x, t)


def target_yd(x, t):
    return (C1 * np.exp(T_FINAL) + C2 * np.exp(t)) * _cosprod_rows(x)


def initial_y0(x):
    return exact_state(x, 0.0)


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
    f0 = dfem.Constant(ctx.mesh, 0.0)
    return f0 * v * ufl.dx


# ---------------------------------------------------------------------------
# FEM stack + semi-discrete PDE + backward-Euler lowering
# ---------------------------------------------------------------------------
fine_mesh = dmesh.create_rectangle(
    MPI.COMM_SELF,
    [np.array([-1.0, -1.0]), np.array([1.0, 1.0])],
    [N_CELLS, N_CELLS],
    dmesh.CellType.triangle,
)
print(f"[demo:parabolic-InUzawa-AMG] Building FEniCSx FEM + semi-discrete hierarchy "
      f"(N_cells={N_CELLS}x{N_CELLS}, N_t={N_T})...")
t0 = timer()
pde_data = FenicsxLinearPDE(
    element=("Lagrange", 1),
    a_form=a_form, b_form=b_form, L_form=L_form,
    bcs_factory=bcs_factory,
    mesh_list=[fine_mesh],
)
print(f"[demo:parabolic-InUzawa-AMG] FEM assembly time: {timer() - t0:.2f}s; "
      f"free DOFs/slab: {pde_data.num_free_dof}")

mass_lump_diag = np.asarray(pde_data.M_lump_free_diag, dtype=np.float64)
M_lump_op = scipy.sparse.diags(mass_lump_diag, format="csr")
free_coords = pde_data.free_dof_coordinates
y0_vec = np.asarray(initial_y0(free_coords), dtype=np.float64).reshape(-1)

tdpde = TDPDELinear(
    lhs_mat_1=M_lump_op, lhs_mat_0=pde_data.K_free, control_ops=[M_lump_op],
    rhs_vec=None, initial=y0_vec, free_coords=free_coords,
)
amg = HypreAMG(
    pc_hypre_boomeramg_strong_threshold=0.5,
    pc_hypre_boomeramg_coarsen_type="HMIS",
    pc_hypre_boomeramg_interp_type="ext+i",
)
scheme = BackwardEuler(n_t=N_T, t_final=T_FINAL)
pde, layout = tdpde.discretize(
    scheme,
    spatial_precond=amg,
    install_as="precond",
)
N_total = layout.num_state_dof
print(f"[demo:parabolic-InUzawa-AMG] tau = T/N_t = {layout.tau:.4f}  N_total = {N_total}")


# ---------------------------------------------------------------------------
# Objective + problem
# ---------------------------------------------------------------------------
objective = TimeHomoQuadObjective(
    layout,
    state_hess=M_lump_op, control_hess=M_lump_op,
    state_target=target_yd,
    state_weight=1.0, control_weight=ALPHA,
    state_hess_lump=mass_lump_diag, control_hess_lump=mass_lump_diag,
)
problem = OCProblem(pde=pde, obj=objective)


# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------
print("[demo:parabolic-InUzawa-AMG] Running InexactUzawaLinear.solve() ...")
solver = InexactUzawaLinear(
    problem=problem,
    max_iter=400,
    rtol=1e-8,
    state_step_size=0.85,
    adjoint_step_size=0.5,
    verbose=False,
)
t0 = timer()
sol = solver.solve()
t_solve = timer() - t0
print(f"[demo:parabolic-InUzawa-AMG] InexactUzawaLinear.solve() completed in {t_solve:.2f}s")
y_h = sol[:N_total]
u_h = sol[N_total : 2 * N_total]
p_h = sol[2 * N_total :]


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------
K_stacked = pde.lhs_mat
M_stacked = pde.control_op_stacked
rhs_stacked = pde.rhs_vec
yd_stacked = layout.nodal_interpolation(target_yd)
u_star = layout.nodal_interpolation(exact_control)
y_star = layout.nodal_interpolation(exact_state)
p_star = layout.nodal_interpolation(exact_adjoint)


def M_norm(v):
    return float(np.sqrt((v.reshape(1, -1) @ (M_stacked @ v.reshape(-1, 1)))[0, 0]))


def L2L2_norm(v):
    return np.sqrt(layout.tau) * M_norm(v)


pde_res = K_stacked @ y_h - M_stacked @ u_h - rhs_stacked
adj_res = K_stacked.T @ p_h + M_stacked @ (y_h - yd_stacked)
opt_res = ALPHA * (M_stacked @ u_h) - M_stacked.T @ p_h

print()
print(f"||u_h - u*||_inf / ||u*||_inf   = "
      f"{np.linalg.norm(u_h - u_star, np.inf) / np.linalg.norm(u_star, np.inf):.3e}")
print(f"||y_h - y*||_inf / ||y*||_inf   = "
      f"{np.linalg.norm(y_h - y_star, np.inf) / np.linalg.norm(y_star, np.inf):.3e}")
print(f"||p_h - p*||_inf / ||p*||_inf   = "
      f"{np.linalg.norm(p_h - p_star, np.inf) / np.linalg.norm(p_star, np.inf):.3e}")
print(f"||u_h - u*||_L2L2 / ||u*||_L2L2 = "
      f"{L2L2_norm(u_h - u_star) / L2L2_norm(u_star):.3e}")
print(f"||y_h - y*||_L2L2 / ||y*||_L2L2 = "
      f"{L2L2_norm(y_h - y_star) / L2L2_norm(y_star):.3e}")
print(f"||p_h - p*||_L2L2 / ||p*||_L2L2 = "
      f"{L2L2_norm(p_h - p_star) / L2L2_norm(p_star):.3e}")
print(f"||K y - M u - rhs||_inf         = {np.linalg.norm(pde_res, np.inf):.3e}")
print(f"||K^T p + M(y - y_d)||_inf      = {np.linalg.norm(adj_res, np.inf):.3e}")
print(f"||alpha M u - M^T p||_inf       = {np.linalg.norm(opt_res, np.inf):.3e}")
print(f"u_h range:        [{u_h.min():.4f}, {u_h.max():.4f}]")
print(f"u_star range:     [{u_star.min():.4f}, {u_star.max():.4f}]")
