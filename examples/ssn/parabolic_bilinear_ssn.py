"""Parabolic bilinear control with a control box.

    min  J(y, u) = 1/2 \\int_0^T ||y - y_d||_M^2 + alpha/2 \\int_0^T ||u||_M^2
    s.t. y_t - Delta y + y * u = f   in  Omega x (0, T),
              y = 0                  on  partial Omega,
              y(.,0) = y_0           in  Omega,
              a <= u <= b            in  Omega x (0, T),

with Omega = (0, 1)^2, T = 1, alpha = 1e-2, a = -0.5, b = 1e6,
s(x) = sin(pi x_1) sin(pi x_2) and::

    y*(x,t)  = s
    u*(x,t)  = clip(-s^2 (T - t), a, b)
    p*(x,t)  = alpha s (T - t)
    y_0(x)   = s
    f(x,t)   = 2 pi^2 s + s u*
    y_d(x,t) = s (1 + alpha + 2 pi^2 alpha (T - t)) + alpha s (T - t) u*
"""

import importlib.util
import sys
from pathlib import Path
from timeit import default_timer as timer

_REPO_ROOT = Path(__file__).resolve().parents[2]
if importlib.util.find_spec("ocpde") is None:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np
import scipy.sparse as sp

from ocpde.fem.utils.unit_square_tri_mesh_p1 import UnitSquareTriMeshP1
from ocpde.preconditioners.multigrid import TriangleP1Multigrid
from ocpde.problems import (
    OCProblem, PDENonlinear, ControlConstraint,
)
from ocpde.spacetime import BackwardEuler, TDPDENonlinear, TimeHomoQuadObjective
from ocpde.solvers.ssn_nonlinear import SSNNonlinear


ALPHA = 1e-2
LOWER, UPPER = -0.5, 1.0e6
LEVEL = 6
N_T = 256
T_FINAL = 1.0


def build(alpha: float):
    """Build the discrete bilinear-parabolic OCP with the V-cycle preconditioner."""
    fem = UnitSquareTriMeshP1(discret_level=LEVEL)
    K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
    m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
    M_lump = sp.csr_matrix(sp.diags(m))
    free_coords = fem.node[fem.free_dof, :]

    s = lambda x: np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])
    u_star_fn = lambda x, t: np.clip(-s(x) ** 2 * (T_FINAL - t), LOWER, UPPER)
    f_fn = lambda x, t: 2.0 * np.pi**2 * s(x) + s(x) * u_star_fn(x, t)
    yd_fn = lambda x, t: (
        s(x) * (1.0 + alpha + 2.0 * np.pi**2 * alpha * (T_FINAL - t))
        + alpha * s(x) * (T_FINAL - t) * u_star_fn(x, t))
    y0_vec = s(free_coords).reshape(-1)
    load = lambda t: m * np.asarray(f_fn(free_coords, t)).reshape(-1)

    # Split spatial residual K y + m (y u): only the remainder m (y u) is a callable.
    n_sp = m.shape[0]
    spatial_pde = PDENonlinear(
        num_state_dof=n_sp,
        residual=lambda y, u: m * (y * u),
        jac_state=lambda y, u: sp.diags(m * u).tocsr(),
        jac_control=lambda y, u: [sp.diags(m * y).tocsr()],
        control_block_sizes=[n_sp], state_lump_diag=m,
        control_lump_diags=[m], control_mass_mat=[M_lump],
        hess_state_control=lambda y, u, p: sp.diags(m * p).tocsr(),
        hess_state_control_lump=lambda y, u, p: m * p,
        lhs_mat=K)
    tdpde = TDPDENonlinear(
        M_lump, spatial_pde, rhs_vec=load, initial=y0_vec,
        free_coords=free_coords)
    scheme = BackwardEuler(n_t=N_T, t_final=T_FINAL)
    mg = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
    mg.construct_res_list()
    pde, layout = tdpde.discretize(
        scheme, spatial_precond=mg, install_as="precond",
        adjoint_precond=True, default_solver="direct")
    N_st = layout.num_state_dof
    obj = TimeHomoQuadObjective(
        layout, state_hess=M_lump, control_hess=M_lump, state_target=yd_fn,
        state_weight=1.0, control_weight=alpha, state_hess_lump=m,
        control_hess_lump=m)
    constraint = ControlConstraint(
        lower_bounds=[np.full((N_st,), LOWER)],
        upper_bounds=[np.full((N_st,), UPPER)])
    problem = OCProblem(pde=pde, obj=obj, control_constraint=constraint)
    u_star = layout.nodal_interpolation(u_star_fn)
    y_star = layout.nodal_interpolation(lambda x, t: s(x))
    return problem, u_star, y_star, sp.block_diag([M_lump] * N_T, format="csr"), \
        layout.tau, N_st


def report(label, problem, sol, u_star, y_star, M_st, tau, N_st, elapsed, solver):
    y_h, u_h = sol[:N_st], sol[N_st:2 * N_st]

    def L2L2(v):
        return float(np.sqrt(tau * (v.reshape(1, -1) @ (M_st @ v.reshape(-1, 1)))[0, 0]))

    e = problem.pde.residual(y_h, u_h)
    n_active = int(np.sum(u_h <= LOWER + 1e-7))
    print(f"\n[{label}] resolved solver = {solver}  wall = {elapsed:.2f} s", flush=True)
    print(f"[{label}] L2L2 rel err  u = {L2L2(u_h - u_star) / L2L2(u_star):.3e}   "
          f"y = {L2L2(y_h - y_star) / L2L2(y_star):.3e}", flush=True)
    print(f"[{label}] ||e(y_h,u_h)||_inf = {np.linalg.norm(e, np.inf):.3e}   "
          f"u in [{u_h.min():.4f}, {u_h.max():.4f}] (a={LOWER})   "
          f"active@lower = {n_active}/{N_st}", flush=True)
    return u_h


def main() -> None:
    print(f"[setup] level={LEVEL}, n_t={N_T}, alpha={ALPHA}", flush=True)

    prob, u_star, y_star, M_st, tau, N_st = build(ALPHA)
    print(f"[setup] N_st = {N_st}, saddle size ~ {3 * N_st}", flush=True)
    print("[solve] SSNNonlinear (linear_solver=gmres) ...", flush=True)
    t0 = timer()
    ssn = SSNNonlinear(
        problem=prob, prox_param=max(ALPHA, 1e-2), atol=1e-7, gmres_sigma=1e-3,
        linear_solver="gmres", linear_max_iter=4000, clip_control=True,
        max_iter=30, verbose=True)
    sol = ssn.solve()
    report("gmres", prob, sol, u_star, y_star, M_st, tau, N_st,
           timer() - t0, ssn.linear_solver)


if __name__ == "__main__":
    main()
