"""Unconstrained elliptic distributed control with a quartic tracking term.

    min  J(y, u) = (1/2) ||y - y_d||_M^2 + (gamma/4) ||y - y_d||_M^4
                   + (alpha/2) ||u||_M^2
    s.t. -Delta y = u + f  in  Omega = (0, 1)^2,
              y = 0        on  partial Omega,

with alpha = 1e-3, gamma = 1e-2, s(x) = sin(pi x_1) sin(pi x_2) and::

    f(x)   = (2 pi^4 alpha - 2) s
    y_d(x) = 5 pi^2 alpha s
"""

from __future__ import annotations

import importlib.util
import sys
import warnings
from pathlib import Path
from timeit import default_timer as timer

_REPO_ROOT = Path(__file__).resolve().parents[2]
if importlib.util.find_spec("ocpde") is None:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np
import scipy.sparse as sp
import ufl
from dolfinx import fem as dfem
from dolfinx import mesh as dmesh
from mpi4py import MPI

from ocpde.fem.utils.fenicsx import FenicsxLinearPDE
from ocpde.preconditioners.fenics_amg import HypreAMG
from ocpde.problems import (
    OCProblem,
    PDELinear,
    Objective,
)
from ocpde.solvers.inuzawa.solver import InexactUzawaLinear
from ocpde.solvers.minres import NewtonLinear


# ---------------------------------------------------------------------------
# Problem data
# ---------------------------------------------------------------------------
ALPHA = 1e-3
GAMMA = 1e-2
N_CELLS = 16

INUZAWA_STEP_CONTROL = 100.0
INUZAWA_STEP_STATE   = 0.13
INUZAWA_STEP_ADJOINT = 0.06
INUZAWA_MAX_ITER = 200000
INUZAWA_TOL = 1e-8

CACHE_DIR = Path(__file__).resolve().parent / ".cache"
SAVE_PATH = CACHE_DIR / "elliptic_inuzawa_nonlinear.npz"


def _sin_mode(x):
    return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1])


def rhs_f_expr(x):
    return (2.0 * np.pi**4 * ALPHA - 2.0) * _sin_mode(x)


def target_state_expr(x):
    return 5.0 * np.pi**2 * ALPHA * _sin_mode(x)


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
pde_data = FenicsxLinearPDE(
    element=("Lagrange", 1),
    a_form=a_form,
    b_form=b_form,
    L_form=L_form,
    bcs_factory=bcs_factory,
    mesh_list=[fine_mesh],
)
K = pde_data.K_free
M_lump = pde_data.M_lump_free
M_lump_diag = pde_data.M_lump_free_diag
rhs_vec = pde_data.rhs_free
M_op = M_lump
B_op = M_lump
N = pde_data.num_free_dof
state_lump_const = np.asarray(M_lump_diag).reshape(-1)
yd_free = pde_data.nodal_interpolation_free(target_state_expr).reshape(-1)

print(f"[demo:InUzawa-nonlin] N_CELLS={N_CELLS}  DOFs={N}  alpha={ALPHA}  gamma={GAMMA}")


# ---------------------------------------------------------------------------
# Non-quadratic objective
# ---------------------------------------------------------------------------
def obj(y, u):
    d = np.asarray(y).reshape(-1) - yd_free
    s = M_op @ d
    state = 0.5 * float(d @ s) + 0.25 * GAMMA * float(d @ s) ** 2
    ctrl = 0.5 * ALPHA * float(np.asarray(u) @ (M_op @ np.asarray(u)))
    return state + ctrl


def obj_grad_state(y, u):
    d = np.asarray(y).reshape(-1) - yd_free
    s = np.asarray(M_op @ d).reshape(-1)
    return (1.0 + GAMMA * float(d @ s)) * s


def obj_grad_control(y, u):
    return np.asarray(ALPHA * (M_op @ np.asarray(u))).reshape(-1)


def obj_hess_state_state(y, u):
    d = np.asarray(y).reshape(-1) - yd_free
    s = np.asarray(M_op @ d).reshape(-1)
    scale = 1.0 + GAMMA * float(d @ s)
    return scale * sp.csr_matrix(M_op)


def obj_hess_control_control(y, u):
    return ALPHA * sp.csr_matrix(M_op)


def obj_hess_state_control(y, u):
    return sp.csr_matrix((N, N))


def obj_hess_state_state_lump(y, u):
    d = np.asarray(y).reshape(-1) - yd_free
    s = np.asarray(M_op @ d).reshape(-1)
    scale = 1.0 + GAMMA * float(d @ s)
    return scale * state_lump_const


def obj_hess_control_control_lump(y, u):
    return ALPHA * state_lump_const


objective = Objective(
    obj=obj,
    obj_grad_state=obj_grad_state,
    obj_grad_control=obj_grad_control,
    obj_hess_state_state=obj_hess_state_state,
    obj_hess_control_control=obj_hess_control_control,
    obj_hess_state_control=obj_hess_state_control,
    is_obj_hess_const=False,
    is_obj_hess_block_diagonal=True,
    obj_hess_precond=None,
    obj_hess_state_state_lump=obj_hess_state_state_lump,
    obj_hess_control_control_lump=obj_hess_control_control_lump,
)


# ---------------------------------------------------------------------------
# PDE container
# ---------------------------------------------------------------------------
amg = HypreAMG(
    pc_hypre_boomeramg_strong_threshold=0.5,
    pc_hypre_boomeramg_coarsen_type="HMIS",
    pc_hypre_boomeramg_interp_type="ext+i",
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
# NewtonLinear reference solve
# ---------------------------------------------------------------------------
print()
print("[demo:InUzawa-nonlin] NewtonLinear reference solve")
t0 = timer()
newton = NewtonLinear(
    problem=problem,
    newton_max_iter=15,
    rtol=1e-10,
    minres_max_iter=200,
    minres_rtol=1e-12,
    verbose=False,
)
sol_newton = newton.solve()
print(f"  total newton time: {timer() - t0:.3f}s   "
      f"final ||r_KKT||_inf = "
      f"{newton._compute_optimality_residual(sol_newton):.3e}")
y_newton = sol_newton[:N]
u_newton = sol_newton[N: 2 * N]
p_newton = sol_newton[2 * N:]


# ---------------------------------------------------------------------------
# InexactUzawaLinear solve
# ---------------------------------------------------------------------------
print()
print(f"[demo:InUzawa-nonlin] InexactUzawaLinear identity-precond solve  "
      f"(max_iter={INUZAWA_MAX_ITER})")
with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=UserWarning)
    inuzawa = InexactUzawaLinear(
        problem=problem,
        max_iter=INUZAWA_MAX_ITER,
        rtol=INUZAWA_TOL,
        control_step_size=INUZAWA_STEP_CONTROL,
        state_step_size=INUZAWA_STEP_STATE,
        adjoint_step_size=INUZAWA_STEP_ADJOINT,
        stop_criterion="kkt",
        verbose=False,
    )
print(f"  precond sources:  control={inuzawa._control_precond_source}  "
      f"state={inuzawa._state_precond_source}  "
      f"schur={inuzawa._schur_precond_source}")
t0 = timer()
sol_inuzawa = inuzawa.solve()
print(f"  total inuzawa time: {timer() - t0:.3f}s   "
      f"iters = {(inuzawa.last_iter or 0) + 1}   "
      f"converged = {inuzawa.converged}   "
      f"final ||r_KKT||_inf = "
      f"{inuzawa._compute_kkt_residual(sol_inuzawa):.3e}")
y_inuzawa = sol_inuzawa[:N]
u_inuzawa = sol_inuzawa[N: 2 * N]
p_inuzawa = sol_inuzawa[2 * N:]


# ---------------------------------------------------------------------------
# Component-wise comparison against NewtonLinear
# ---------------------------------------------------------------------------
def _rel(a, b):
    return float(np.linalg.norm(a - b, np.inf)
                 / max(float(np.linalg.norm(b, np.inf)), 1e-30))


def _M_rel(a, b):
    diff = (a - b).reshape(-1, 1)
    ref = b.reshape(-1, 1)
    num = float(np.sqrt((diff.T @ (M_op @ diff))[0, 0]))
    den = float(np.sqrt((ref.T @ (M_op @ ref))[0, 0]))
    return num / max(den, 1e-30)


print()
print("[demo:InUzawa-nonlin] InUzawa vs NewtonLinear component-wise")
print(f"  ||y_uz - y_nt||_inf / ||y_nt||_inf = {_rel(y_inuzawa, y_newton):.3e}"
      f"   M-rel = {_M_rel(y_inuzawa, y_newton):.3e}")
print(f"  ||u_uz - u_nt||_inf / ||u_nt||_inf = {_rel(u_inuzawa, u_newton):.3e}"
      f"   M-rel = {_M_rel(u_inuzawa, u_newton):.3e}")
print(f"  ||p_uz - p_nt||_inf / ||p_nt||_inf = {_rel(p_inuzawa, p_newton):.3e}"
      f"   M-rel = {_M_rel(p_inuzawa, p_newton):.3e}")


# ---------------------------------------------------------------------------
# Persist both solutions
# ---------------------------------------------------------------------------
CACHE_DIR.mkdir(exist_ok=True)
np.savez(
    SAVE_PATH,
    y_inuzawa=y_inuzawa, u_inuzawa=u_inuzawa, p_inuzawa=p_inuzawa,
    y_newton=y_newton,   u_newton=u_newton,   p_newton=p_newton,
    N_cells=N_CELLS, alpha=ALPHA, gamma=GAMMA,
    inuzawa_step_control=INUZAWA_STEP_CONTROL,
    inuzawa_step_state=INUZAWA_STEP_STATE,
    inuzawa_step_adjoint=INUZAWA_STEP_ADJOINT,
)
print()
print(f"[demo:InUzawa-nonlin] saved both solutions -> {SAVE_PATH}")
