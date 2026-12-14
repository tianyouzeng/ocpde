"""Neumann boundary control on an L-shaped domain with a control box.

    min  J(y, u) = 1/2 ||y - y_d||^2_L2(Omega) + alpha/2 ||u||^2_L2(Gamma)
                   + int_Gamma g_1 y ds
    s.t. -Delta y + y = 0      in Omega,
         d_n y = u + g_2       on Gamma,
         -0.5 <= u <= 0.5      on Gamma,

with Omega = (-1, 1)^2 minus {(x1, x2) : x1 > 0, x2 < 0}, Gamma = boundary(Omega),
alpha = 1, omega = 3 pi / 2, lambda = pi / omega, polar coordinates (r, phi),
0 <= phi <= omega, the data::

    y_d(r, phi) = - r^lambda cos(lambda phi),
    g_1         = - d_n y_d,
    g_2         = - proj_[-0.5, 0.5](y_d),

and the exact optimum (adjoint sign K^T p = -J_y)::

    y* = 0,  p* = y_d,  u* = proj_[-0.5, 0.5](y_d|_Gamma).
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
    ControlConstraint,
    Objective,
    OCProblem,
    PDELinear,
)
from ocpde.solvers.ssn.solver import SSNLinear


# ---------------------------------------------------------------------------
# Problem parameters
# ---------------------------------------------------------------------------
OMEGA_ANGLE = 1.5 * np.pi
LAM = float(np.pi / OMEGA_ANGLE)
LOWER_BOUND = -0.5
UPPER_BOUND = 0.5
ALPHA = 1.0

FINE_H = float(os.environ.get("OCPDE_FINE_H", "0.025"))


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
    # atan2 returns (-pi, pi]; shift the lower half-plane so phi lies in [0, 2 pi).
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


def exact_state_expr(x):
    return np.zeros(x.shape[1], dtype=np.float64)


def exact_adjoint_expr(x):
    return _yd_np(x)


def target_yd_expr(x):
    return _yd_np(x)


# ---------------------------------------------------------------------------
# FenicsxLinearPDE forms
# ---------------------------------------------------------------------------
def bcs_factory(V):
    return []   # pure Neumann -- reaction +y keeps K SPD


def a_form(y, v):
    return ufl.inner(ufl.grad(y), ufl.grad(v)) * ufl.dx + y * v * ufl.dx


def b_form(u, v):
    # Placeholder; replaced by the boundary coupling B_bdry after assembly.
    return u * v * ufl.dx


def L_form(v, ctx):
    msh = ctx.mesh
    x = ufl.SpatialCoordinate(msh)
    yd = _yd_ufl(x)
    g2 = -ufl.min_value(ufl.max_value(yd, LOWER_BOUND), UPPER_BOUND)
    return g2 * v * ufl.ds


# ---------------------------------------------------------------------------
# Build mesh + FEM stack
# ---------------------------------------------------------------------------
print(f"[demo:bnd] gmsh L-shape, target_h = {FINE_H}")
t_g = timer()
fine_mesh = gmsh_lshape(FINE_H)
print(
    f"[demo:bnd] gmsh time: {timer() - t_g:.2f}s "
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
print(f"[demo:bnd] FEM assembly time: {timer() - t0:.2f}s")
N = pde_data.num_free_dof
print(f"[demo:bnd] Volume DOFs: {N}")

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
print(f"[demo:bnd] Boundary control DOFs: {n_b}")

# Control coupling: M_Gamma restricted to bdry-DOF columns (N x n_b).
B_bdry = (M_bdry_full[:, bdry_dofs]).tocsr()
# Control-space Gram: full restriction (n_b x n_b).
M_bdry = (M_bdry_full[bdry_dofs, :][:, bdry_dofs]).tocsr()
# Lumped boundary mass diagonal on control DOFs (row-sum, restricted).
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
# Objective, PDE, control constraint, problem
#
# Discrete decomposition (state-DOF dim N, control-DOF dim n_b):
#     J_h(y, u)  = (1/2) (y - y_d)^T M_O (y - y_d)  +  b_g^T y
#                + (alpha/2) u^T M_b u
#     grad_y J_h = M_O (y - y_d) + b_g
#     grad_u J_h = alpha M_b u
#     H_yy = M_O                     (constant)
#     H_uu = alpha M_b               (constant)
#     H_yu = 0
# with the consistent volume mass M_O = M_vol_cons and the lumped boundary
# mass M_b = M_bdry_lump.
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
    state_quad = 0.5 * float(dy @ (H_yy @ dy))
    state_lin = float(y_vec @ _b_g_const)
    ctrl_quad = 0.5 * float(u_vec @ (H_uu @ u_vec))
    return state_quad + state_lin + ctrl_quad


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

control_constraint = ControlConstraint(
    lower_bounds=[np.full((n_b,), LOWER_BOUND)],
    upper_bounds=[np.full((n_b,), UPPER_BOUND)],
)

problem = OCProblem(
    pde=pde, obj=objective, control_constraint=control_constraint
)


# ---------------------------------------------------------------------------
# Newton-system preconditioner
#
#     newton_system_precond(residual, iter_current) -> step
#
# with iter_current the SSN iterate the Newton step starts from; the active
# set (where_active) is recomputed from it.  Block approximation:
#
#   * du  ~  r_u  / diag(J_uu)
#   * dnu ~  r_nu / diag(M_c_lump)[active]
#   * (dy, dp) approximate solve of  [[J_yy, K^T], [K, 0]] (dy, dp)^T = (r_y, r_p)
#       using the matched Schur ``S = K diag(J_yy)^{-1} K^T``:
#           dp = K^{-T} diag(J_yy) K^{-1} r_p          (two AMG V-cycles)
#           dy = diag(J_yy)^{-1} (r_y - K^T dp)
# ---------------------------------------------------------------------------
def build_amg_newton_precond_strategy(
    problem,
    prox_param,
    K_csr,
    J_yy_diag,
    J_uu_diag,
    M_c_lump_diag,
):
    N_y = problem.pde.num_state_dof
    N_u = problem.pde.num_control_dof
    lb = np.asarray(problem.control_constraint.lower_bound).reshape(-1)
    ub = np.asarray(problem.control_constraint.upper_bound).reshape(-1)

    amg = HypreAMG(
        pc_hypre_boomeramg_strong_threshold=0.5,
        pc_hypre_boomeramg_coarsen_type="HMIS",
        pc_hypre_boomeramg_interp_type="ext+i",
    )
    amg.set_matrix(K_csr)
    K_T = K_csr.T.tocsr()

    def _amg_apply(rhs):
        return amg.solve(np.asarray(rhs).reshape(-1, 1)).reshape(-1)

    def _where_active_from_iter(iter_current):
        # Must match the active set SSNLinear.get_active_set returns.
        u = iter_current[N_y : N_y + N_u]
        mu = iter_current[2 * N_y + N_u :]
        c_a = mu + prox_param * (u - lb)
        c_b = mu + prox_param * (u - ub)
        is_active = (c_a < 0).astype(int) + (c_b > 0).astype(int)
        return np.where(is_active == 1)[0]

    def newton_system_precond(residual, iter_current):
        residual = np.asarray(residual, dtype=np.float64).reshape(-1)
        iter_current = np.asarray(iter_current, dtype=np.float64).reshape(-1)
        N_active = residual.shape[0] - (2 * N_y + N_u)

        r_y = residual[:N_y]
        r_u = residual[N_y : N_y + N_u]
        r_p = residual[N_y + N_u : 2 * N_y + N_u]
        r_nu = residual[2 * N_y + N_u :]

        du = r_u / J_uu_diag
        if N_active > 0:
            where_active = _where_active_from_iter(iter_current)
            dnu = r_nu / M_c_lump_diag[where_active]
        else:
            dnu = np.zeros(0, dtype=np.float64)

        tmp = _amg_apply(r_p)
        tmp = J_yy_diag * tmp
        dp = _amg_apply(tmp)
        dy = (r_y - K_T @ dp) / J_yy_diag

        return np.concatenate([dy, du, dp, dnu])

    return newton_system_precond


print("[demo:bnd] building AMG-based block-Schur Newton preconditioner "
      "strategy (matched-Schur on (y,p); diag on (u, nu))")
newton_precond = build_amg_newton_precond_strategy(
    problem=problem,
    prox_param=ALPHA,
    K_csr=K,
    J_yy_diag=H_yy_lump_diag,
    J_uu_diag=H_uu_lump_diag,
    M_c_lump_diag=np.asarray(M_bdry_lump_diag, dtype=np.float64).reshape(-1),
)


# ---------------------------------------------------------------------------
# Solve with SSNLinear
# ---------------------------------------------------------------------------
ssn = SSNLinear(
    problem=problem,
    prox_param=ALPHA,
    rtol=1e-8,
    gmres_sigma=1e-1,
    newton_precond=newton_precond,
    clip_control=True,
)


print("[demo:bnd] SSNLinear.solve()")
t0 = timer()
sol = ssn.solve()
print(f"[demo:bnd] SSNLinear.solve() completed in {timer() - t0:.2f}s")


# ---------------------------------------------------------------------------
# Verification against the analytic optimum
# ---------------------------------------------------------------------------
y_h = sol[:N]
u_h = sol[N : N + n_b]
p_h = sol[N + n_b : 2 * N + n_b]

vol_coords = pde_data.free_dof_coordinates.T            # (gdim, N)
bdry_coords = pde_data.dof_coordinates[bdry_dofs, :].T  # (gdim, n_b)

y_star = exact_state_expr(vol_coords)
p_star = exact_adjoint_expr(vol_coords)
u_star = np.clip(_yd_np(bdry_coords), LOWER_BOUND, UPPER_BOUND)

M_norm    = lambda v, mass: float(np.sqrt((v.reshape(1, -1) @ (mass @ v.reshape(-1, 1)))[0, 0]))

# Relative errors; y* = 0, so the state error is relative to ||y_d||_M.
rel_y_M = M_norm(y_h - y_star, M_vol_cons) / M_norm(yd_nodal, M_vol_cons)
rel_u_M = M_norm(u_h - u_star, M_bdry) / M_norm(u_star, M_bdry)
rel_p_M = M_norm(p_h - p_star, M_vol_cons) / M_norm(p_star, M_vol_cons)

pde_res = K @ y_h - B_bdry @ u_h - rhs_g2
ncells = msh.topology.index_map(2).size_local

print()
print("[demo:bnd] verification (relative errors)")
print(f"  h = {FINE_H:.4f}  cells = {ncells}  N = {N}  n_b = {n_b}")
print(f"  ||y_h - y*||_M / ||y_d||_M = {rel_y_M:.3e}")
print(f"  ||u_h - u*||_M / ||u*||_M  = {rel_u_M:.3e}")
print(f"  ||p_h - p*||_M / ||p*||_M  = {rel_p_M:.3e}")
print(f"  ||K y - B u - rhs||_inf       = "
      f"{float(np.linalg.norm(pde_res, ord=np.inf)):.3e}")
print(f"  u_h range = [{u_h.min():.4f}, {u_h.max():.4f}]   "
      f"box = [{LOWER_BOUND:.2f}, {UPPER_BOUND:.2f}]")

assert np.all(u_h >= LOWER_BOUND - 1e-3), "Lower bound violated!"
assert np.all(u_h <= UPPER_BOUND + 1e-3), "Upper bound violated!"


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def _save_visualization(path: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
        from matplotlib.tri import Triangulation
    except Exception as exc:
        print(f"[demo:bnd] matplotlib not available, skip visualization: {exc}")
        return

    # Triangulation in DOF numbering: the three P1 vertex DOFs of each local cell.
    dof_xy = pde_data.dof_coordinates[:, :2]
    n_cells = msh.topology.index_map(2).size_local
    cell_dofs = np.stack(
        [V.dofmap.cell_dofs(c) for c in range(n_cells)], axis=0
    )
    tri = Triangulation(dof_xy[:, 0], dof_xy[:, 1], triangles=cell_dofs)

    cx, cy = bdry_coords[0].mean(), bdry_coords[1].mean()
    ang = np.arctan2(bdry_coords[1] - cy, bdry_coords[0] - cx)
    order = np.argsort(ang)
    s = ang[order]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.5))

    ax = axes[0, 0]
    tpc = ax.tripcolor(tri, y_h, shading="gouraud", cmap="viridis")
    fig.colorbar(tpc, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(r"state $y_h$")
    ax.set_aspect("equal")

    ax = axes[0, 1]
    tpc = ax.tripcolor(tri, p_h, shading="gouraud", cmap="RdBu_r",
                       vmin=-np.max(np.abs(p_h)), vmax=np.max(np.abs(p_h)))
    fig.colorbar(tpc, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(r"adjoint $p_h$")
    ax.set_aspect("equal")

    ax = axes[1, 0]
    tpc = ax.tripcolor(tri, p_star, shading="gouraud", cmap="RdBu_r",
                       vmin=-np.max(np.abs(p_star)), vmax=np.max(np.abs(p_star)))
    fig.colorbar(tpc, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(r"analytic $p^\star = y_d$")
    ax.set_aspect("equal")

    ax = axes[1, 1]
    ax.plot(s, u_star[order], "k-", lw=1.2, label=r"$u^\star = \mathrm{proj}_{[a,b]}(y_d)$")
    ax.plot(s, u_h[order], "C3o", ms=2.5, label=r"$u_h$")
    ax.axhline(LOWER_BOUND, color="gray", lw=0.5, ls="--")
    ax.axhline(UPPER_BOUND, color="gray", lw=0.5, ls="--")
    ax.set_xlabel(r"boundary polar angle $\arctan2(y-c_y,\,x-c_x)$")
    ax.set_ylabel("control value")
    ax.set_title("boundary control on $\\Gamma$")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.suptitle(
        f"L-shape Neumann bdry control  (h = {FINE_H:.3f}, N = {N}, "
        f"n_b = {n_b})",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"[demo:bnd] saved visualization to {path}")


_save_visualization(
    str(_REPO_ROOT / "examples" / "ssn" / "elliptic_bndctrl_lshape_ssn_fenicsx_precond.png")
)
