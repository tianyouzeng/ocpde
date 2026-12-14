"""Parabolic distributed control with an upper control bound.

    min  1/2 ||y - y_d||^2_L2(Q) + alpha/2 ||u||^2_L2(Q)
    s.t. y_t - Delta y = u + f       in Q = (-1,1)^2 x (0,T),
         y = 0                       on the spatial boundary,
         y(0) = y_0,
         u <= 20                     in Q,

with T = 1, alpha = 0.05, d = 2, c(x) = cos(pi x_1/2) cos(pi x_2/2) and::

    y*(x,t)  = (A e^T - B e^t) c(x),
    u*(x,t)  = min((1/alpha) (e^T - e^t) c(x), 20),
    f(x,t)   = (1/alpha) (e^T - e^t) c(x) - u*(x,t),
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
from ocpde.problems import OCProblem, ControlConstraint
from ocpde.spacetime import (
    BackwardEuler,
    TDPDELinear,
    TimeHomoQuadObjective,
)
from ocpde.solvers.cp import CPLinear


# ---------------------------------------------------------------------------
# Problem data
# ---------------------------------------------------------------------------
DIM, T_FINAL, ALPHA = 2, 1.0, 0.05
LOWER_BOUND, UPPER_BOUND = -1.0e6, 20.0   # one-sided => -inf
N_CELLS, N_T = 32, 256

A = 4.0 / (DIM * np.pi**2 * ALPHA)
B = 4.0 / ((4.0 + DIM * np.pi**2) * ALPHA)
C1 = (DIM * np.pi**2 / 4.0) + 4.0 / (DIM * np.pi**2 * ALPHA)
C2 = 1.0 - (DIM * np.pi**2 / 4.0) - 4.0 / ((4.0 + DIM * np.pi**2) * ALPHA)


def _cosprod_rows(x):
    return np.prod(np.cos(0.5 * np.pi * x), axis=-1, keepdims=True)


def exact_state(x, t):
    return (A * np.exp(T_FINAL) - B * np.exp(t)) * _cosprod_rows(x)


def exact_control(x, t):
    return np.minimum((1.0 / ALPHA) * (np.exp(T_FINAL) - np.exp(t)) * _cosprod_rows(x), UPPER_BOUND)


def source_f(x, t):
    return (1.0 / ALPHA) * (np.exp(T_FINAL) - np.exp(t)) * _cosprod_rows(x) - exact_control(x, t)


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
print(f"[demo:CP-AMG] Building FEniCSx FEM + semi-discrete hierarchy "
      f"(N_cells={N_CELLS}x{N_CELLS}, N_t={N_T})...")
t0 = timer()
pde_data = FenicsxLinearPDE(
    element=("Lagrange", 1),
    a_form=a_form, b_form=b_form, L_form=L_form,
    bcs_factory=bcs_factory,
    mesh_list=[fine_mesh],
)
print(f"[demo:CP-AMG] FEM assembly time: {timer() - t0:.2f}s; "
      f"free DOFs/slab: {pde_data.num_free_dof}")

mass_lump_diag = np.asarray(pde_data.M_lump_free_diag, dtype=np.float64)
M_lump_op = scipy.sparse.diags(mass_lump_diag, format="csr")
free_coords = pde_data.free_dof_coordinates
y0_vec = np.asarray(initial_y0(free_coords), dtype=np.float64).reshape(-1)
load = lambda t: mass_lump_diag * np.asarray(source_f(free_coords, t)).reshape(-1)

tdpde = TDPDELinear(
    lhs_mat_1=M_lump_op, lhs_mat_0=pde_data.K_free, control_ops=[M_lump_op],
    state_mass_lump=mass_lump_diag,
    rhs_vec=load, initial=y0_vec, free_coords=free_coords,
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
    adjoint_precond=True,  # pde.adjoint_precond must approximate pde.lhs_mat^{-T}
)
N_total = layout.num_state_dof
print(f"[demo:CP-AMG] Total stacked DOFs: {N_total}")


# ---------------------------------------------------------------------------
# Discretized objective and control constraint
# ---------------------------------------------------------------------------
objective = TimeHomoQuadObjective(
    layout,
    state_hess=M_lump_op, control_hess=M_lump_op,
    state_target=target_yd,
    state_weight=1.0, control_weight=ALPHA,
    state_hess_lump=mass_lump_diag, control_hess_lump=mass_lump_diag,
)

control_constraint = ControlConstraint(
    lower_bounds=[np.full((N_total,), LOWER_BOUND)],
    upper_bounds=[np.full((N_total,), UPPER_BOUND)],
)

problem = OCProblem(pde=pde, obj=objective, control_constraint=control_constraint)


# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------
print("[demo:CP-AMG] Running CPLinear.solve() (stepsize='classical', auto ||S||) ...")
cp = CPLinear(
    problem=problem,
    stepsize="classical",
    rtol=1e-5,
    max_iter=500,
    verbose=True,
)
t0 = timer()
sol = cp.solve()
print(f"[demo:CP-AMG] CPLinear.solve() completed in {timer() - t0:.2f} seconds "
      f"(tau={cp.tau:.3e}, sigma={cp.sigma:.3e}, ||S||~{cp.pdesol_op_norm_used:.3e}).")
print(f"[demo:CP-AMG] outer iters = {(cp.last_iter or 0) + 1}, converged = {cp.converged}, "
      f"PDE solves: {cp.n_state_solves} forward / {cp.n_adjoint_solves} adjoint.")
y_h, u_h = sol[:N_total], sol[N_total : 2 * N_total]


# ---------------------------------------------------------------------------
# Verification against the analytical (u*, y*)
# ---------------------------------------------------------------------------
K_stacked = pde.lhs_mat
M_stacked = pde.control_op_stacked
rhs_vec_stacked = pde.rhs_vec
u_star = layout.nodal_interpolation(exact_control)
y_star = layout.nodal_interpolation(exact_state)

M_norm    = lambda v: float(np.sqrt((v.reshape(1, -1) @ (M_stacked @ v.reshape(-1, 1)))[0, 0]))
L2L2_norm = lambda v: np.sqrt(layout.tau) * M_norm(v)

pde_res = K_stacked @ y_h - M_stacked @ u_h - rhs_vec_stacked
print()
print(f"||u_h - u*||_inf / ||u*||_inf          = {np.linalg.norm(u_h - u_star, np.inf) / np.linalg.norm(u_star, np.inf):.3e}")
print(f"||y_h - y*||_inf / ||y*||_inf          = {np.linalg.norm(y_h - y_star, np.inf) / np.linalg.norm(y_star, np.inf):.3e}")
print(f"||u_h - u*||_L2L2 / ||u*||_L2L2        = {L2L2_norm(u_h - u_star) / L2L2_norm(u_star):.3e}")
print(f"||y_h - y*||_L2L2 / ||y*||_L2L2        = {L2L2_norm(y_h - y_star) / L2L2_norm(y_star):.3e}")
print(f"||K_stacked y_h - M_stacked u_h - rhs||_inf    = {np.linalg.norm(pde_res, np.inf):.3e}")
print(f"u_h range: [{u_h.min():.4f}, {u_h.max():.4f}]")

assert np.all(u_h <= UPPER_BOUND + 1e-4), "Upper bound violated!"
print("Box constraints satisfied.")
