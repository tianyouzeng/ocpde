"""Convection-diffusion distributed control on the unit disk with a control box.

    min  1/2 ||y - y_d||_M^2 + alpha/2 ||u||_M^2
    s.t. -Delta y + v . grad y + y = u + f   in   Omega = { |x| < 1 },
                              dn y = g        on   partial Omega,
                          u_a <= u <= u_b,

with alpha = 1e-2, u_a = -0.2, u_b = 0.2, v = (-2 x2, 2 x1), r = |x|, n = (n1, n2)
the outward unit normal and::

    f   = -2 - 4 x1 x2 + x1^2 - u*,
    g   = 2 x1 n1,
    y_d = x1^2 + alpha ((16 - 24 r^2) x1 + (x1 + 2 x2) (1 - r^2)^2),

and the exact solution::

    y* = x1^2,   p* = alpha (1 - r^2)^2 x1,   u* = clip((1 - r^2)^2 x1, u_a, u_b).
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
import ufl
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
from ocpde.solvers.cp import CPLinear


FINE_H = float(os.environ.get("OCPDE_FINE_H", "0.01"))


# ---------------------------------------------------------------------------
# Problem data
# ---------------------------------------------------------------------------
ALPHA = 1e-2
LOWER_BOUND = -0.2
UPPER_BOUND = 0.2


def _r2_np(x):
    return x[0] ** 2 + x[1] ** 2


def exact_state_expr(x):
    return x[0] ** 2


def exact_adjoint_expr(x):
    return ALPHA * (1.0 - _r2_np(x)) ** 2 * x[0]


def exact_control_unclipped_expr(x):
    return (1.0 - _r2_np(x)) ** 2 * x[0]


def exact_control_expr(x):
    return np.clip(exact_control_unclipped_expr(x), LOWER_BOUND, UPPER_BOUND)


def target_yd_expr(x):
    r2 = _r2_np(x)
    one_minus_r2 = 1.0 - r2
    minus_lap_p = ALPHA * (16.0 * x[0] - 24.0 * x[0] * r2)
    minus_v_dot_grad_p = ALPHA * 2.0 * x[1] * one_minus_r2 ** 2
    p_star = ALPHA * one_minus_r2 ** 2 * x[0]
    return exact_state_expr(x) + (minus_lap_p + minus_v_dot_grad_p + p_star)


def _convection_field_ufl(x):
    return ufl.as_vector([-2.0 * x[1], 2.0 * x[0]])


def bcs_factory(V):
    return []  # pure Neumann; +y reaction keeps K coercive


def a_form(y, w):
    x = ufl.SpatialCoordinate(y.ufl_function_space().mesh)
    vfield = _convection_field_ufl(x)
    return (
        ufl.inner(ufl.grad(y), ufl.grad(w)) * ufl.dx
        + ufl.inner(vfield, ufl.grad(y)) * w * ufl.dx
        + y * w * ufl.dx
    )


def b_form(u, w):
    return u * w * ufl.dx


def L_form(w, ctx):
    msh = ctx.mesh
    x = ufl.SpatialCoordinate(msh)
    n = ufl.FacetNormal(msh)
    r2 = x[0] ** 2 + x[1] ** 2
    u_star_unclipped = (1.0 - r2) ** 2 * x[0]
    u_star = ufl.min_value(ufl.max_value(u_star_unclipped, LOWER_BOUND), UPPER_BOUND)
    vfield = _convection_field_ufl(x)
    grad_y_star = ufl.as_vector([2.0 * x[0], 0.0])
    f = -2.0 + ufl.inner(vfield, grad_y_star) + x[0] ** 2 - u_star
    g = ufl.inner(grad_y_star, n)
    return f * w * ufl.dx + g * w * ufl.ds


def gmsh_disk(h: float):
    """Generate a triangular mesh of the unit disk with target size ``h``."""
    import gmsh
    from dolfinx.io.gmsh import model_to_mesh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Mesh.MeshSizeMin", h)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.model.add(f"disk_h{h}")
        gmsh.model.occ.addDisk(0.0, 0.0, 0.0, 1.0, 1.0)
        gmsh.model.occ.synchronize()
        surfs = gmsh.model.getEntities(dim=2)
        gmsh.model.addPhysicalGroup(2, [s[1] for s in surfs], tag=1)
        gmsh.model.mesh.generate(2)
        data = model_to_mesh(gmsh.model, MPI.COMM_SELF, rank=0, gdim=2)
    finally:
        gmsh.finalize()
    return data.mesh


# ---------------------------------------------------------------------------
# Build a fine mesh and the discrete forms.
# ---------------------------------------------------------------------------
print(f"[demo:CP-convdiff] one-shot gmsh disk, target_h={FINE_H}")
t_g = timer()
fine_mesh = gmsh_disk(FINE_H)
print(f"[demo:CP-convdiff] gmsh generation time: {timer() - t_g:.2f}s  "
      f"cells={fine_mesh.topology.index_map(2).size_local}")

t0 = timer()
pde_data = FenicsxLinearPDE(
    element=("Lagrange", 1),
    a_form=a_form,
    b_form=b_form,
    L_form=L_form,
    bcs_factory=bcs_factory,
    mesh_list=[fine_mesh],
)
print(f"[demo:CP-convdiff] FEM assembly time: {timer() - t0:.2f}s")
print(f"[demo:CP-convdiff] Free DOFs: {pde_data.num_free_dof}")

K = pde_data.K_free
M_lump = pde_data.M_lump_free
M_lump_diag = pde_data.M_lump_free_diag
rhs_vec = pde_data.rhs_free
M_op = M_lump
B_op = M_lump
N = pde_data.num_free_dof

# ---------------------------------------------------------------------------
# Cached AMG state/adjoint solvers.
# ---------------------------------------------------------------------------
import scipy.sparse.linalg as spla

amg = HypreAMG(
    pc_hypre_boomeramg_strong_threshold=0.5,
    pc_hypre_boomeramg_coarsen_type="HMIS",
    pc_hypre_boomeramg_interp_type="ext+i",
)
amg_adjoint = HypreAMG(
    pc_hypre_boomeramg_strong_threshold=0.5,
    pc_hypre_boomeramg_coarsen_type="HMIS",
    pc_hypre_boomeramg_interp_type="ext+i",
)


def _make_cached_gmres_solver(A, amg_inst, tol=1e-10, sanity_tol=1e-8):
    """Return a GMRES solver ``rhs -> A^{-1} rhs`` preconditioned by ``amg_inst``."""
    amg_inst.set_matrix(A)

    def _apply(v):
        return amg_inst.solve(np.asarray(v).reshape(-1, 1)).reshape(-1)

    M = spla.LinearOperator(A.shape, matvec=_apply, dtype=np.float64)

    def _solve(rhs):
        b = np.asarray(rhs, dtype=np.float64).reshape(-1)
        x, _info = spla.gmres(A, b, M=M, rtol=tol, atol=0.0,
                              restart=50, maxiter=40)
        b_norm = float(np.linalg.norm(b))
        if b_norm > 0.0:
            rel_res = float(np.linalg.norm(b - A @ x)) / b_norm
            if rel_res > sanity_tol:
                raise RuntimeError(
                    f"cached GMRES solver stagnated at rel_res={rel_res:.3e}."
                )
        return x

    return _solve

yd_free = pde_data.nodal_interpolation_free(target_yd_expr).reshape(-1, 1)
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
K_T = K.T.tocsr()
state_solver = _make_cached_gmres_solver(K, amg)
adjoint_solver = _make_cached_gmres_solver(K_T, amg_adjoint)

pde = PDELinear(
    num_state_dof=N, lhs_mat=K, control_ops=[B_op], rhs_vec=rhs_vec,
    state_lump_diag=M_lump_diag, control_lump_diags=[M_lump_diag],
    control_mass_mat=[M_op], precond=amg,
    adjoint_lhs_mat=K_T,
    state_solver=state_solver, adjoint_solver=adjoint_solver,
)
control_constraint = ControlConstraint(
    lower_bounds=[np.full((N,), LOWER_BOUND)],
    upper_bounds=[np.full((N,), UPPER_BOUND)],
)
problem = OCProblem(pde=pde, obj=objective, control_constraint=control_constraint)

print("[demo:CP-convdiff] CPLinear.solve() (stepsize='classical', auto ||S||) ...")
cp = CPLinear(
    problem=problem,
    stepsize="classical",
    rtol=1e-6,
    max_iter=500,
    verbose=False,
)
t0 = timer()
sol = cp.solve()
print(f"[demo:CP-convdiff] CPLinear.solve() completed in {timer() - t0:.2f} s "
      f"(tau={cp.tau:.3e}, sigma={cp.sigma:.3e}, ||S||~{cp.pdesol_op_norm_used:.3e}).")
print(f"[demo:CP-convdiff] outer iters = {(cp.last_iter or 0) + 1}, "
      f"converged = {cp.converged}, "
      f"PDE solves: {cp.n_state_solves} forward / {cp.n_adjoint_solves} adjoint.")


def report_errors(pde_data, sol, M_op, B_op, K, rhs_vec, label: str = ""):
    N = pde_data.num_free_dof
    y_h = sol[:N]
    u_h = sol[N : 2 * N]
    p_h = sol[2 * N : 3 * N]

    free_coords = pde_data.free_dof_coordinates.T
    u_star = exact_control_expr(free_coords)
    y_star = exact_state_expr(free_coords)
    p_star = exact_adjoint_expr(free_coords)

    err_u_inf = float(np.linalg.norm(u_h - u_star, ord=np.inf))
    err_y_inf = float(np.linalg.norm(y_h - y_star, ord=np.inf))
    err_p_inf = float(np.linalg.norm(p_h - p_star, ord=np.inf))
    diff_u = (u_h - u_star).reshape(-1, 1)
    diff_y = (y_h - y_star).reshape(-1, 1)
    err_u_M = float(np.sqrt((diff_u.T @ (M_op @ diff_u))[0, 0]))
    err_y_M = float(np.sqrt((diff_y.T @ (M_op @ diff_y))[0, 0]))
    pde_res = K @ y_h - B_op @ u_h - rhs_vec

    tag = f"[demo:{label}] " if label else ""
    print(f"\n{tag}verification")
    print(f"  N free DOFs                  = {N}")
    print(f"  ||u_h - u*||_inf             = {err_u_inf:.3e}")
    print(f"  ||y_h - y*||_inf             = {err_y_inf:.3e}")
    print(f"  ||p_h - p*||_inf             = {err_p_inf:.3e}")
    print(f"  ||u_h - u*||_M               = {err_u_M:.3e}")
    print(f"  ||y_h - y*||_M               = {err_y_M:.3e}")
    print(f"  ||K y_h - B u_h - rhs||_inf  = {float(np.linalg.norm(pde_res, ord=np.inf)):.3e}")
    kkt_result = cp.kkt_residual()
    print(f"  rel KKT (Hilbert)            = {kkt_result.relative_residual:.3e}"
          f"   (r_y={kkt_result.r_y_norm:.2e}, r_p={kkt_result.r_p_norm:.2e}, "
          f"r_c={kkt_result.r_c_norm:.2e})")
    print(f"  u_h range                    = [{u_h.min():.4f}, {u_h.max():.4f}]")
    assert np.all(u_h >= LOWER_BOUND - 1e-3), "Lower bound violated!"
    assert np.all(u_h <= UPPER_BOUND + 1e-3), "Upper bound violated!"
    print("  Box constraints satisfied.")
    return dict(
        err_u_inf=err_u_inf, err_y_inf=err_y_inf, err_p_inf=err_p_inf,
        err_u_M=err_u_M, err_y_M=err_y_M,
        pde_res=float(np.linalg.norm(pde_res, ord=np.inf)),
    )


report_errors(pde_data, sol, M_op, B_op, K, rhs_vec, label="CP-convdiff")
