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
from ocpde.solvers.minres import NewtonLinear


ALPHA = 1e-3
GAMMA = 1e-2
N_CELLS = 64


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
B_op = M_lump
M_op = M_lump
N = pde_data.num_free_dof

amg = HypreAMG(
    pc_hypre_boomeramg_strong_threshold=0.5,
    pc_hypre_boomeramg_coarsen_type="HMIS",
    pc_hypre_boomeramg_interp_type="ext+i",
)

yd_free = pde_data.nodal_interpolation_free(target_state_expr).reshape(-1)

# ---------------------------------------------------------------------------
# Non-quadratic objective.  With s = M (y-y_d):
#     J_y    = (1 + gamma * (y-y_d)^T s) * s
#     J_yy   = (1 + gamma * (y-y_d)^T s) * M  +  2 gamma * s s^T.
# ---------------------------------------------------------------------------
state_lump = np.asarray(M_lump_diag).reshape(-1)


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
    # Omits the rank-1 term 2 gamma * s s^T of J_yy.
    return scale * sp.csr_matrix(M_op)


def obj_hess_control_control(y, u):
    return ALPHA * sp.csr_matrix(M_op)


def obj_hess_state_control(y, u):
    return sp.csr_matrix((N, N))


def obj_hess_state_state_lump(y, u):
    d = np.asarray(y).reshape(-1) - yd_free
    s = np.asarray(M_op @ d).reshape(-1)
    scale = 1.0 + GAMMA * float(d @ s)
    return scale * state_lump


def obj_hess_control_control_lump(y, u):
    return ALPHA * state_lump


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
# Newton solve
# ---------------------------------------------------------------------------
print(f"[demo:Newton-nonlin] DOFs={N}, alpha={ALPHA}, gamma={GAMMA}")
t0 = timer()
solver = NewtonLinear(
    problem=problem,
    newton_max_iter=15,
    rtol=1e-8,
    minres_max_iter=200,
    minres_rtol=1e-10,
    verbose=True,
)
sol = solver.solve()
print(f"[demo:Newton-nonlin] total solve time {timer() - t0:.3f}s")

y_h = sol[:N]
u_h = sol[N : 2 * N]
p_h = sol[2 * N :]

print(f"||y_h||={np.linalg.norm(y_h):.3e}  ||u_h||={np.linalg.norm(u_h):.3e}  "
      f"||p_h||={np.linalg.norm(p_h):.3e}")
