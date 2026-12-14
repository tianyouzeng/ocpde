"""1D parabolic Robin boundary control with a control box.

    min   (1/2) ||y(T,·) - y_d||^2_{L^2(Ω)}  +  (α/2) ||u||^2_{L^2(0,T)}
    s.t.  ∂_t y - ∂_xx y = 0                in  (0,T) × (0,1),
          y(0,·) = 0,
          ∂_x y(t,0) = 0,
          ∂_x y(t,1) = b · (u(t) - y(t,1)),
          u(t) ∈ [-1, 1],

with ``Ω = (0,1)``, ``T = 1.58``, ``b = 1``, ``α = 1e-2`` and
``y_d(x) = (1 - x^2)/2``.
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
from mpi4py import MPI

from ocpde.fem.utils.fenicsx import FenicsxLinearPDE
from ocpde.preconditioners.fenics_amg import HypreAMG
from ocpde.problems import (
    OCProblem,
    ControlConstraint,
    QuadObjective,
    StateQuadTerm,
    ControlQuadTerm,
)
from ocpde.spacetime import (
    BackwardEuler,
    TDPDELinear,
)
from ocpde.solvers.ssn.solver import SSNLinear


# ---------------------------------------------------------------------------
# Problem parameters
# ---------------------------------------------------------------------------
T_FINAL = 1.58
B_HEAT = 1.0
LOWER_BOUND = -1.0
UPPER_BOUND = 1.0
ALPHA = float(os.environ.get("OCPDE_ALPHA", "1.0e-2"))

N_CELLS = int(os.environ.get("OCPDE_N_CELLS", "100"))
N_T = int(os.environ.get("OCPDE_N_T", "64"))

# State tracking weight on every time slab; the terminal slab gets 1 + EPS_TRACK.
EPS_TRACK = float(os.environ.get("OCPDE_EPS_TRACK", "1.0e-6"))


def yd_expr(x):
    """Return the terminal target y_d(x) = (1 - x^2)/2; x has shape (gdim, N)."""
    return 0.5 * (1.0 - x[0] ** 2)


# ---------------------------------------------------------------------------
# FEniCSx spatial FEM (1-D, no Dirichlet BCs -- pure Neumann/Robin)
# ---------------------------------------------------------------------------
def bcs_factory(V):
    _ = V
    return []


def a_form(y, v):
    # Stiffness only; the Robin term b·y(1)·v(1) is added below as a rank-1 update.
    return ufl.inner(ufl.grad(y), ufl.grad(v)) * ufl.dx


def b_form(u, v):
    return u * v * ufl.dx          # placeholder; control coupling built below


def L_form(v, ctx):
    f0 = dfem.Constant(ctx.mesh, 0.0)
    return f0 * v * ufl.dx


print(f"[demo:parabnd1d] CCPARBND1  N_cells={N_CELLS}  N_t={N_T}  α={ALPHA:.2e}  "
      f"ε_track={EPS_TRACK:.0e}")

t0 = timer()
fine_mesh = dmesh.create_interval(MPI.COMM_SELF, N_CELLS, [0.0, 1.0])
pde_data = FenicsxLinearPDE(
    element=("Lagrange", 1),
    a_form=a_form,
    b_form=b_form,
    L_form=L_form,
    bcs_factory=bcs_factory,
    mesh_list=[fine_mesh],
)
N_x = pde_data.num_free_dof
print(f"[demo:parabnd1d] FEM assembly: {timer() - t0:.2f}s  spatial DOFs={N_x}")


# ---------------------------------------------------------------------------
# Inject Robin term b · e_R e_R^T into the spatial stiffness K (single right DOF).
# ---------------------------------------------------------------------------
free_coords = pde_data.free_dof_coordinates                  # shape (N_x, 1)
i_R = int(np.argmin(np.abs(free_coords[:, 0] - 1.0)))
assert abs(free_coords[i_R, 0] - 1.0) < 1e-12, (
    f"Right boundary DOF not at x=1: x={free_coords[i_R, 0]}"
)

K_no_robin = sp.csr_array(pde_data.K_free)
robin_update = sp.csr_array(([B_HEAT], ([i_R], [i_R])), shape=(N_x, N_x))
pde_data.K_free = (K_no_robin + robin_update).tocsr()


# ---------------------------------------------------------------------------
# Semi-discrete PDE + backward-Euler lowering.  y(0,·)=0 and no source ⇒ rhs=0.
# ---------------------------------------------------------------------------
scheme = BackwardEuler(n_t=N_T, t_final=T_FINAL)
tau = scheme.tau

mass_lump_diag = np.asarray(pde_data.M_lump_free_diag, dtype=np.float64)
M_lump_op = sp.diags(mass_lump_diag, format="csr")

# Per-slab control B^spatial = b·e_{i_R} (N_x x 1); Gram R = tau*I.
B_spatial = sp.csr_matrix(([B_HEAT], ([i_R], [0])), shape=(N_x, 1))
tdpde = TDPDELinear(
    lhs_mat_1=M_lump_op, lhs_mat_0=pde_data.K_free,
    control_ops=[B_spatial],
    control_grams=[sp.eye(1, format="csr")],
    control_gram_lumps=[np.array([1.0])],
    control_time_weights=[scheme.time_quadrature_weights()],   # tau * ones
    rhs_vec=None, initial=None,
    free_coords=pde_data.free_dof_coordinates,
)

amg = HypreAMG(
    pc_hypre_boomeramg_strong_threshold=0.5,
    pc_hypre_boomeramg_coarsen_type="HMIS",
    pc_hypre_boomeramg_interp_type="ext+i",
)
pde, layout = tdpde.discretize(
    scheme,
    spatial_precond=amg,
    install_as="precond",
    adjoint_precond=True,
)
N_total = layout.num_state_dof
print(f"[demo:parabnd1d] stacked DOFs={N_total}   τ={tau:.4e}")


# ---------------------------------------------------------------------------
# Objective: terminal tracking (+ tiny full-time L² regularization) + control reg.
#   H_yy = blockdiag(ε M_Ω, …, ε M_Ω, (1+ε) M_Ω) = kron(diag(w), M_Ω),
#   w = (ε, …, ε, 1+ε);   target = terminal-only y_d.
# ---------------------------------------------------------------------------
M_omega_cons = sp.csr_array(pde_data.M_free)
M_omega_lump = np.asarray(pde_data.M_lump_free_diag, dtype=np.float64).reshape(-1)
yd_spatial = pde_data.nodal_interpolation_free(yd_expr)

w_track = np.array([EPS_TRACK] * (N_T - 1) + [1.0 + EPS_TRACK], dtype=np.float64)
state_mass_stacked = sp.kron(sp.diags(w_track), M_omega_cons, format="csr")
state_lump_stacked = (w_track[:, None] * M_omega_lump[None, :]).reshape(-1)
target_stacked = layout.terminal_nodal(yd_spatial)

#   R_stacked = kron(diag(tau*ones), eye(1)) = tau * I_{N_t}   (L²(0,T) scaling).
R_stacked = tau * sp.identity(N_T, format="csr")
R_lump_stacked = tau * np.ones(N_T, dtype=np.float64)

objective = QuadObjective(
    state_terms=[
        StateQuadTerm(weight=1.0, mass_mat=state_mass_stacked,
                      target_vec=target_stacked, mass_lump_diag=state_lump_stacked),
    ],
    control_terms=[
        ControlQuadTerm(weight=ALPHA, mass_mat=R_stacked,
                        mass_lump_diag=R_lump_stacked),
    ],
)

control_constraint = ControlConstraint(
    lower_bounds=[np.full((N_T,), LOWER_BOUND)],
    upper_bounds=[np.full((N_T,), UPPER_BOUND)],
)

problem = OCProblem(
    pde=pde, obj=objective, control_constraint=control_constraint
)


# ---------------------------------------------------------------------------
# Solve with SSN.
# ---------------------------------------------------------------------------
prox_param = max(ALPHA, 1.0e-6)
ssn = SSNLinear(
    problem=problem,
    prox_param=prox_param,
    rtol=1.0e-8,
    gmres_sigma=1.0e-2,
    max_iter=40,
    clip_control=True,
)

print("[demo:parabnd1d] SSNLinear.solve() ...")
t0 = timer()
sol = ssn.solve()
print(f"[demo:parabnd1d] solved in {timer() - t0:.2f}s")

y_h = sol[:N_total]
u_h = sol[N_total : N_total + N_T]
p_h = sol[N_total + N_T : 2 * N_total + N_T]


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------
K_stacked = pde.lhs_mat
B_ctrl = pde.control_op_stacked
rhs_stacked = pde.rhs_vec
pde_res = K_stacked @ y_h - B_ctrl @ u_h - rhs_stacked
pde_res_inf = float(np.linalg.norm(pde_res, ord=np.inf))

y_T = y_h[(N_T - 1) * N_x:]
err_T = y_T - yd_spatial
err_T_M = float(np.sqrt(err_T @ (M_omega_cons @ err_T)))
yd_M = float(np.sqrt(yd_spatial @ (M_omega_cons @ yd_spatial)))

ctrl_L2T = float(np.sqrt(tau * float(u_h @ u_h)))
n_lo = int(np.sum(u_h <= LOWER_BOUND + 1.0e-6))
n_hi = int(np.sum(u_h >= UPPER_BOUND - 1.0e-6))

# KKT convention: in the inactive set α R u - B^T p = 0, hence u_n = b p_R^n/(α τ).
p_R_t = p_h[i_R + N_x * np.arange(N_T)]
u_proj = np.clip(B_HEAT * p_R_t / (ALPHA * tau), LOWER_BOUND, UPPER_BOUND)
proj_err = float(np.linalg.norm(u_proj - u_h, ord=np.inf))

J_val = (0.5 * float(err_T @ (M_omega_cons @ err_T))
         + 0.5 * ALPHA * tau * float(u_h @ u_h))

print()
print("[demo:parabnd1d] verification")
print(f"  ||K y - B u - rhs||_inf            = {pde_res_inf:.3e}")
print(f"  ||y(T) - y_d||_{{L²(Ω)}}              = {err_T_M:.3e}")
print(f"  ||y_d||_{{L²(Ω)}}                     = {yd_M:.3e}")
print(f"  ||u||_{{L²(0,T)}}                      = {ctrl_L2T:.3e}")
print(f"  u_h range                           = [{u_h.min():.6f}, {u_h.max():.6f}]")
print(f"  active@lower (u≈-1): {n_lo}/{N_T} = {n_lo/N_T:.2%}")
print(f"  active@upper (u≈+1): {n_hi}/{N_T} = {n_hi/N_T:.2%}")
print(f"  ||u - proj(b·p_R/(ατ))||_inf       = {proj_err:.3e}")
print(f"  J(y,u)                              = {J_val:.6e}")

assert pde_res_inf < 1.0e-6, "PDE residual too large"
assert np.all(u_h >= LOWER_BOUND - 1.0e-6), "lower bound violated"
assert np.all(u_h <= UPPER_BOUND + 1.0e-6), "upper bound violated"
assert proj_err < 1.0e-4, f"projection identity violated: {proj_err:.3e}"


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def _save_visualization(path: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[demo:parabnd1d] matplotlib unavailable, skip viz: {exc}")
        return

    t_grid = layout.time_grid                                   # length N_t
    x_nodes = free_coords[:, 0]
    sort_idx = np.argsort(x_nodes)
    x_sorted = x_nodes[sort_idx]
    yT_sorted = y_T[sort_idx]
    yd_sorted = yd_spatial[sort_idx]
    y_right_t = y_h[i_R + N_x * np.arange(N_T)]
    switching = B_HEAT * p_R_t / (ALPHA * tau)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.0))

    ax = axes[0, 0]
    ax.plot(t_grid, u_h, "C0-", lw=1.5, label=r"$u_h(t)$")
    ax.plot(t_grid, np.clip(switching, LOWER_BOUND, UPPER_BOUND),
            "C3--", lw=1.0, alpha=0.7,
            label=r"$\mathrm{proj}_{[-1,1]}(b\,p_R / (\alpha\tau))$")
    ax.axhline(LOWER_BOUND, color="gray", lw=0.5, ls=":")
    ax.axhline(UPPER_BOUND, color="gray", lw=0.5, ls=":")
    ax.set_xlabel("t"); ax.set_ylabel("u"); ax.set_title("control")
    ax.legend(loc="best", fontsize=8); ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(t_grid, y_right_t, "C2-", lw=1.5, label=r"$y_h(t, 1)$")
    ax.set_xlabel("t"); ax.set_ylabel("y(·,1)")
    ax.set_title("trace of state at x = 1")
    ax.legend(loc="best", fontsize=8); ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.plot(x_sorted, yT_sorted, "C0-", lw=1.5, label=r"$y_h(T, x)$")
    ax.plot(x_sorted, yd_sorted, "C3--", lw=1.0,
            label=r"$y_d(x) = (1 - x^2)/2$")
    ax.set_xlabel("x"); ax.set_ylabel("y(T, x) / y_d")
    ax.set_title("terminal state vs. target")
    ax.legend(loc="best", fontsize=8); ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(t_grid, switching, "C4-", lw=1.2,
            label=r"$b\,p_R(t) / (\alpha\tau)$")
    ax.axhline(LOWER_BOUND, color="gray", lw=0.5, ls=":")
    ax.axhline(UPPER_BOUND, color="gray", lw=0.5, ls=":")
    ax.set_xlabel("t"); ax.set_ylabel("switching function")
    ax.set_title("unprojected control law")
    ax.legend(loc="best", fontsize=8); ax.grid(True, alpha=0.3)

    fig.suptitle(
        f"CCPARBND1  (N_x = {N_x}, N_t = {N_T}, α = {ALPHA:.1e})  "
        f"||y(T) - y_d||_{{L²}} = {err_T_M:.2e}",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"[demo:parabnd1d] saved visualization to {path}")


_save_visualization(
    str(_REPO_ROOT / "examples" / "ssn" / "parabolic_bndctrl_1d_ssn_fenicsx.png")
)
