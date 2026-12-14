"""Unconstrained parabolic distributed control.

    min  1/2 ||y - y_d||^2_L2(Q) + alpha/2 ||u||^2_L2(Q)
    s.t. y_t - Delta y = u           in Q = (-1,1)^2 x (0,T),
         y = 0                       on the spatial boundary,
         y(0) = y_0,

with T = 1, alpha = 1e-4, d = 2, c(x) = cos(pi x_1/2) cos(pi x_2/2) and::

    y*(x,t)  = (A e^T - B e^t) c(x),
    u*(x,t)  = (1/alpha) (e^T - e^t) c(x),
    p*(x,t)  = (e^T - e^t) c(x),
    y_d(x,t) = (C_1 e^T + C_2 e^t) c(x),
    y_0(x)   = y*(x,0),

    A   = 4/(d pi^2 alpha),         B   = 4/((4 + d pi^2) alpha),
    C_1 = d pi^2/4 + A,             C_2 = 1 - d pi^2/4 - B.
"""

import importlib.util
import sys
from pathlib import Path
from timeit import default_timer as timer

_REPO_ROOT = Path(__file__).resolve().parents[2]
if importlib.util.find_spec("ocpde") is None:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np
import scipy.sparse

from ocpde.fem.domain.unit_square import UnitSquareTriPartitionDirichlet
from ocpde.fem.utils.unit_square_tri_mesh_p1 import UnitSquareTriMeshP1
from ocpde.preconditioners.multigrid import TriangleP1Multigrid
from ocpde.problems import OCProblem
from ocpde.spacetime import (
    BackwardEuler,
    TDPDELinear,
    TimeHomoQuadObjective,
)
from ocpde.solvers.minres import MINRES


# ---------------------------------------------------------------------------
# Problem data
# ---------------------------------------------------------------------------
DIM, T_FINAL, ALPHA = 2, 1.0, 0.0001
DISCRET_LEVEL, N_T = 5, 512

A_COEF = 4.0 / (DIM * np.pi**2 * ALPHA)
B_COEF = 4.0 / ((4.0 + DIM * np.pi**2) * ALPHA)
C1 = (DIM * np.pi**2 / 4.0) + 4.0 / (DIM * np.pi**2 * ALPHA)
C2 = 1.0 - (DIM * np.pi**2 / 4.0) - 4.0 / ((4.0 + DIM * np.pi**2) * ALPHA)


def cosprod(x):
    return np.prod(np.cos(0.5 * np.pi * x), axis=-1, keepdims=True)


def coeff_a(x):
    return np.eye(DIM)


def exact_state(x, t):
    return (A_COEF * np.exp(T_FINAL) - B_COEF * np.exp(t)) * cosprod(x)


def exact_control(x, t):
    return (1.0 / ALPHA) * (np.exp(T_FINAL) - np.exp(t)) * cosprod(x)


def exact_adjoint(x, t):
    # Sign convention: u* = p* / alpha.
    return ALPHA * exact_control(x, t)


def target_yd(x, t):
    return (C1 * np.exp(T_FINAL) + C2 * np.exp(t)) * cosprod(x)


def initial_y0(x):
    return exact_state(x, 0.0)


# ---------------------------------------------------------------------------
# FEM + semi-discrete PDE + backward-Euler lowering + geometric multigrid
# ---------------------------------------------------------------------------
class MinusOneOneSquareDirichlet(UnitSquareTriPartitionDirichlet):
    node = np.array(([-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]),
                    dtype="float")


print(f"[demo:parabolic-GMG] Building FEM/semi-discrete/MG hierarchy "
      f"(discret_level={DISCRET_LEVEL}, N_t={N_T})...")
t0 = timer()
fem = UnitSquareTriMeshP1(
    discret_level=DISCRET_LEVEL,
    coarse_partition=MinusOneOneSquareDirichlet(),
)
K = fem.stiffness_free(coeff_a)
mass_lump_diag = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
M_lump_op = scipy.sparse.diags(mass_lump_diag, format="csr")
free_coords = fem.node[fem.free_dof, :]
y0_vec = np.asarray(initial_y0(free_coords), dtype=np.float64).reshape(-1)

# Distributed control: B = R = lumped state mass; source f = 0 (rhs_vec=None).
tdpde = TDPDELinear(
    lhs_mat_1=M_lump_op, lhs_mat_0=K, control_ops=[M_lump_op],
    rhs_vec=None, initial=y0_vec, free_coords=free_coords,
)
print(f"[demo:parabolic-GMG] FEM time {timer() - t0:.2f}s; "
      f"free DOFs/slab: {tdpde.n_space}")

t0 = timer()
multigrid = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
multigrid.construct_res_list()
# pde.lhs_mat is non-symmetric: pde.adjoint_precond must approximate pde.lhs_mat^{-T}.
scheme = BackwardEuler(n_t=N_T, t_final=T_FINAL)
pde, layout = tdpde.discretize(
    scheme,
    spatial_precond=multigrid,
    install_as="precond",
)
N_total = layout.num_state_dof
print(f"[demo:parabolic-GMG] tau = T/N_t = {layout.tau:.4f}  "
      f"N_total = {N_total}  (MG setup {timer() - t0:.2f}s, "
      f"V-cycle levels: {multigrid.level})")


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------
# Same Hessian block M_lump in every slab; only the target y_d(., t) varies in time.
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
print("[demo:parabolic-GMG] Running MINRES.solve() ...")
solver = MINRES(
    problem=problem,
    max_iter=400,
    rtol=1e-10,
    verbose=False,
)
t0 = timer()
sol = solver.solve()
t_solve = timer() - t0
print(f"[demo:parabolic-GMG] MINRES.solve() completed in {t_solve:.2f}s "
      f"(scipy MINRES info={solver.info})")
y_h = sol[:N_total]
u_h = sol[N_total : 2 * N_total]
p_h = sol[2 * N_total :]


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------
K_stacked = pde.lhs_mat
M_stacked = pde.control_op_stacked          # distributed coupling == M_stacked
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

# Structured (time x space) view from the layout.
ctrl_grid = layout.control(u_h, 0)          # (N_t, n_space)
print(f"control grid shape: {ctrl_grid.shape}")
