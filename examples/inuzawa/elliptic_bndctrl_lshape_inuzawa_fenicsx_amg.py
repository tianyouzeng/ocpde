"""Neumann boundary control on an L-shaped domain.

    min  J(y, u) = 1/2 ||y - y_d||^2_L2(Omega) + alpha/2 ||u||^2_L2(Gamma)
                   + int_Gamma g_1 y ds
    s.t. -Delta y + y = 0      in Omega,
         d_n y = u + g_2       on Gamma,

with Omega = (-1, 1)^2 minus {(x1, x2) : x1 > 0, x2 < 0}, Gamma = boundary(Omega),
alpha = 1, omega = 3 pi / 2, lambda = pi / omega, polar coordinates (r, phi),
0 <= phi <= omega, the data::

    y_d(r, phi) = - r^lambda cos(lambda phi),
    g_1         = - d_n y_d,
    g_2         = - y_d,

and the exact optimum (adjoint sign K^T p = -J_y)::

    y* = 0,  p* = y_d,  u* = y_d|_Gamma.
"""

from __future__ import annotations

import importlib.util
import os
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
import dolfinx.fem.petsc as fpetsc
from mpi4py import MPI
from petsc4py import PETSc

from ocpde.fem.utils.fenicsx import FenicsxLinearPDE
from ocpde.preconditioners.fenics_amg import HypreAMG
from ocpde.problems import (
    Objective,
    OCProblem,
    PDELinear,
)
from ocpde.solvers.inuzawa.solver import InexactUzawaLinear


OMEGA_ANGLE = 1.5 * np.pi
LAM = float(np.pi / OMEGA_ANGLE)
ALPHA = 1.0
FINE_H = float(os.environ.get("OCPDE_FINE_H", "0.05"))


# ---------------------------------------------------------------------------
# Mesh: L-shape via OCC boolean difference
# ---------------------------------------------------------------------------
def gmsh_lshape(h: float):
    import gmsh
    from dolfinx.io.gmsh import model_to_mesh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Mesh.MeshSizeMin", h)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.model.add("lshape")
        outer = gmsh.model.occ.addRectangle(-1.0, -1.0, 0.0, 2.0, 2.0)
        notch = gmsh.model.occ.addRectangle(0.0, -1.0, 0.0, 1.0, 1.0)
        gmsh.model.occ.cut([(2, outer)], [(2, notch)])
        gmsh.model.occ.synchronize()
        surfs = gmsh.model.getEntities(dim=2)
        gmsh.model.addPhysicalGroup(2, [s[1] for s in surfs], tag=1)
        gmsh.model.mesh.generate(2)
        data = model_to_mesh(gmsh.model, MPI.COMM_SELF, rank=0, gdim=2)
    finally:
        gmsh.finalize()
    return data.mesh


# ---------------------------------------------------------------------------
# UFL building blocks
# ---------------------------------------------------------------------------
_R_EPS = 1e-30


def _phi_ufl(x):
    a = ufl.atan2(x[1], x[0])
    return ufl.conditional(x[1] >= 0, a, a + 2.0 * ufl.pi)


def _yd_ufl(x):
    r = ufl.sqrt(x[0] ** 2 + x[1] ** 2 + _R_EPS)
    return -(r ** LAM) * ufl.cos(LAM * _phi_ufl(x))


def _phi_np(x):
    a = np.arctan2(x[1], x[0])
    return np.where(x[1] >= 0, a, a + 2.0 * np.pi)


def _yd_np(x):
    r = np.sqrt(x[0] ** 2 + x[1] ** 2 + _R_EPS)
    return -(r ** LAM) * np.cos(LAM * _phi_np(x))


def target_yd_expr(x):
    return _yd_np(x)


# ---------------------------------------------------------------------------
# FenicsxLinearPDE forms (pure Neumann, K = -Delta + I keeps K SPD)
# ---------------------------------------------------------------------------
def bcs_factory(V):
    return []


def a_form(y, v):
    return ufl.inner(ufl.grad(y), ufl.grad(v)) * ufl.dx + y * v * ufl.dx


def b_form(u, v):
    return u * v * ufl.dx


def L_form(v, ctx):
    msh = ctx.mesh
    x = ufl.SpatialCoordinate(msh)
    g2 = -_yd_ufl(x)
    return g2 * v * ufl.ds


# ---------------------------------------------------------------------------
# Build mesh + FEM stack
# ---------------------------------------------------------------------------
print(f"[demo:bnd:InUzawa] gmsh L-shape, target_h = {FINE_H}")
t_g = timer()
fine_mesh = gmsh_lshape(FINE_H)
print(
    f"[demo:bnd:InUzawa] gmsh time: {timer() - t_g:.2f}s "
    f"cells = {fine_mesh.topology.index_map(2).size_local}"
)

t0 = timer()
pde_data = FenicsxLinearPDE(
    element=("Lagrange", 1),
    a_form=a_form,
    b_form=b_form,
    L_form=L_form,
    bcs_factory=bcs_factory,
    mesh_list=[fine_mesh],
)
print(f"[demo:bnd:InUzawa] FEM assembly time: {timer() - t0:.2f}s")
N = pde_data.num_free_dof
print(f"[demo:bnd:InUzawa] Volume DOFs: {N}")

K = pde_data.K_free
M_vol_cons = pde_data.M_free
M_vol_lump_diag = pde_data.M_lump_free_diag
rhs_g2 = pde_data.rhs_free


# ---------------------------------------------------------------------------
# Boundary mass and boundary DOF selector
# ---------------------------------------------------------------------------
def _scipy_csr_from_petsc(A) -> sp.csr_array:
    A.assemble()
    ai, aj, av = A.getValuesCSR()
    return sp.csr_array((av, aj, ai), shape=A.size)


V = pde_data.V
msh = pde_data.mesh
y_tr = ufl.TrialFunction(V)
v_te = ufl.TestFunction(V)
M_bdry_form = dfem.form(y_tr * v_te * ufl.ds)
M_bdry_full = _scipy_csr_from_petsc(fpetsc.assemble_matrix(M_bdry_form))

msh.topology.create_connectivity(msh.topology.dim - 1, msh.topology.dim)
bdry_facets = dmesh.exterior_facet_indices(msh.topology)
bdry_dofs = np.sort(
    np.asarray(
        dfem.locate_dofs_topological(V, msh.topology.dim - 1, bdry_facets),
        dtype=np.int64,
    )
)
n_b = int(bdry_dofs.size)
print(f"[demo:bnd:InUzawa] Boundary control DOFs: {n_b}")

B_bdry = (M_bdry_full[:, bdry_dofs]).tocsr()
M_bdry_lump_full = np.asarray(M_bdry_full.sum(axis=1)).reshape(-1)
M_bdry_lump_diag = M_bdry_lump_full[bdry_dofs].copy()
if not np.all(M_bdry_lump_diag > 0):
    raise RuntimeError("Lumped boundary mass has non-positive entries on bdry DOFs.")
M_bdry_lump = sp.diags_array(M_bdry_lump_diag, format="csr")


# ---------------------------------------------------------------------------
# Boundary linear functional b_g[i] = int_Gamma g_1 phi_i ds
# ---------------------------------------------------------------------------
n_facet = ufl.FacetNormal(msh)
x_sym = ufl.SpatialCoordinate(msh)
g1_ufl = -ufl.inner(ufl.grad(_yd_ufl(x_sym)), n_facet)
b_g_petsc = fpetsc.assemble_vector(dfem.form(g1_ufl * v_te * ufl.ds))
b_g_petsc.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
b_g = np.asarray(b_g_petsc.array, dtype=np.float64).copy()

yd_nodal = pde_data.nodal_interpolation_free(target_yd_expr)


# ---------------------------------------------------------------------------
# Objective with boundary linear patch
#
#     J_h(y, u) = (1/2)(y - y_d)^T M_O (y - y_d) + b_g^T y
#               + (alpha/2) u^T M_b u
# ---------------------------------------------------------------------------
H_yy = M_vol_cons.tocsr()
H_uu = (ALPHA * M_bdry_lump).tocsr()
H_yu = sp.csr_array((N, n_b))
H_yy_lump_diag = np.asarray(M_vol_lump_diag, dtype=np.float64).reshape(-1).copy()
H_uu_lump_diag = (ALPHA * np.asarray(M_bdry_lump_diag, dtype=np.float64)
                  .reshape(-1)).copy()
_b_g_const = b_g.copy()
_yd_const = yd_nodal.copy()


def _obj(y, u):
    y_vec = np.asarray(y, dtype=np.float64).reshape(-1)
    u_vec = np.asarray(u, dtype=np.float64).reshape(-1)
    dy = y_vec - _yd_const
    return (
        0.5 * float(dy @ (H_yy @ dy))
        + float(y_vec @ _b_g_const)
        + 0.5 * float(u_vec @ (H_uu @ u_vec))
    )


def _obj_grad_state(y, u):
    _ = u
    y_vec = np.asarray(y, dtype=np.float64).reshape(-1)
    return np.asarray(H_yy @ (y_vec - _yd_const)).reshape(-1) + _b_g_const


def _obj_grad_control(y, u):
    _ = y
    u_vec = np.asarray(u, dtype=np.float64).reshape(-1)
    return np.asarray(H_uu @ u_vec).reshape(-1)


def _obj_hess_state_state(y, u):
    _ = y, u
    return H_yy


def _obj_hess_control_control(y, u):
    _ = y, u
    return H_uu


def _obj_hess_state_control(y, u):
    _ = y, u
    return H_yu


def _obj_hess_precond(y, u):
    _ = y, u
    inv_state = 1.0 / H_yy_lump_diag
    inv_ctrl = 1.0 / H_uu_lump_diag

    def _solve(r):
        r_vec = np.asarray(r, dtype=np.float64).reshape(-1)
        return np.concatenate(
            [r_vec[:N] * inv_state, r_vec[N : N + n_b] * inv_ctrl]
        )
    return _solve


objective = Objective(
    obj=_obj,
    obj_grad_state=_obj_grad_state,
    obj_grad_control=_obj_grad_control,
    obj_hess_state_state=_obj_hess_state_state,
    obj_hess_control_control=_obj_hess_control_control,
    obj_hess_state_control=_obj_hess_state_control,
    is_obj_hess_const=True,
    is_obj_hess_block_diagonal=True,
    obj_hess_precond=_obj_hess_precond,
    obj_hess_state_state_lump=lambda y, u: H_yy_lump_diag.copy(),
    obj_hess_control_control_lump=lambda y, u: H_uu_lump_diag.copy(),
)

amg = HypreAMG(
    pc_hypre_boomeramg_strong_threshold=0.5,
    pc_hypre_boomeramg_coarsen_type="HMIS",
    pc_hypre_boomeramg_interp_type="ext+i",
)

pde = PDELinear(
    num_state_dof=N,
    lhs_mat=K,
    control_ops=[B_bdry],
    rhs_vec=rhs_g2,
    state_lump_diag=M_vol_lump_diag,
    control_lump_diags=[M_bdry_lump_diag],
    control_mass_mat=[M_bdry_lump],
    precond=amg,
)

problem = OCProblem(pde=pde, obj=objective)


# ---------------------------------------------------------------------------
# Solve with InexactUzawaLinear
# ---------------------------------------------------------------------------
print("[demo:bnd:InUzawa] InexactUzawaLinear.solve()")
solver = InexactUzawaLinear(
    problem=problem,
    max_iter=400,
    atol=1e-6,
    state_step_size=0.5,
    adjoint_step_size=0.5,
    verbose=False,
)
t0 = timer()
sol = solver.solve()
t_solve = timer() - t0
print(
    f"[demo:bnd:InUzawa] InexactUzawaLinear.solve() completed in {t_solve:.2f}s "
)

y_h = sol[:N]
u_h = sol[N : N + n_b]
p_h = sol[N + n_b :]


# ---------------------------------------------------------------------------
# KKT residual check
# ---------------------------------------------------------------------------
adj_res = K.T @ p_h + (H_yy @ y_h - H_yy @ _yd_const) + _b_g_const
opt_res = (H_uu @ u_h) - (B_bdry.T @ p_h)
pde_res = K @ y_h - B_bdry @ u_h - rhs_g2

print()
print("[demo:bnd:InUzawa] KKT residuals")
print(f"  ||K y - B u - f||_inf            = {np.linalg.norm(pde_res, ord=np.inf):.3e}")
print(f"  ||K^T p + grad_y J||_inf         = {np.linalg.norm(adj_res, ord=np.inf):.3e}")
print(f"  ||alpha M_b u - B^T p||_inf      = {np.linalg.norm(opt_res, ord=np.inf):.3e}")
print(f"  u_h range                        = [{u_h.min():.4f}, {u_h.max():.4f}]")
print(f"  ||y_h|| / ||p_h||                = {np.linalg.norm(y_h):.3e} / "
      f"{np.linalg.norm(p_h):.3e}")
