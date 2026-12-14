"""Unconstrained parabolic bilinear control.

    min  J(y, u) = 1/2 \\int_0^T ||y - y_d||_M^2 + alpha/2 \\int_0^T ||u||_M^2
    s.t. y_t - Delta y + y * u = f   in  Omega x (0, T),
              y = 0                  on  partial Omega,
              y(.,0) = y_0           in  Omega,

with Omega = (0, 1)^2, T = 1, alpha = 1e-2, s(x) = sin(pi x_1) sin(pi x_2) and::

    y*(x,t)  = s
    u*(x,t)  = -s^2 (T - t)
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
from ocpde.problems import OCProblem, PDENonlinear
from ocpde.spacetime import BackwardEuler, TDPDENonlinear, TimeHomoQuadObjective
from ocpde.solvers.linesearch import GradientDescent


ALPHA = 1e-2
LEVEL = 5
N_T = 64
T_FINAL = 1.0


def build():
    """Build the unconstrained discrete OCP with the V-cycle preconds wired."""
    fem = UnitSquareTriMeshP1(discret_level=LEVEL)
    K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
    m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
    M_lump = sp.csr_matrix(sp.diags(m))
    free_coords = fem.node[fem.free_dof, :]

    s = lambda x: np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])
    u_star_fn = lambda x, t: -s(x) ** 2 * (T_FINAL - t)
    p_star_fn = lambda x, t: ALPHA * s(x) * (T_FINAL - t)  # KKT adjoint
    f_fn = lambda x, t: 2.0 * np.pi**2 * s(x) + s(x) * u_star_fn(x, t)
    yd_fn = lambda x, t: (
        s(x) * (1.0 + ALPHA + 2.0 * np.pi**2 * ALPHA * (T_FINAL - t))
        + ALPHA * s(x) * (T_FINAL - t) * u_star_fn(x, t))
    y0_vec = s(free_coords).reshape(-1)
    load = lambda t: m * np.asarray(f_fn(free_coords, t)).reshape(-1)

    # Spatial residual e(y, u) = K y + m (y u); the load m f is passed as rhs_vec.
    n_sp = m.shape[0]
    spatial_pde = PDENonlinear(
        num_state_dof=n_sp,
        residual=lambda y, u: K @ y + m * (y * u),
        jac_state=lambda y, u: (K + sp.diags(m * u)).tocsr(),
        jac_control=lambda y, u: [sp.diags(m * y).tocsr()],
        control_block_sizes=[n_sp], state_lump_diag=m,
        control_lump_diags=[m], control_mass_mat=[M_lump])
    tdpde = TDPDENonlinear(
        M_lump, spatial_pde, rhs_vec=load, initial=y0_vec,
        free_coords=free_coords)
    scheme = BackwardEuler(n_t=N_T, t_final=T_FINAL)
    mg = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
    mg.construct_res_list()
    pde, layout = tdpde.discretize(
        scheme, spatial_precond=mg, install_as="both", adjoint_precond=True)
    N_st = layout.num_state_dof
    obj = TimeHomoQuadObjective(
        layout, state_hess=M_lump, control_hess=M_lump, state_target=yd_fn,
        state_weight=1.0, control_weight=ALPHA, state_hess_lump=m,
        control_hess_lump=m)
    problem = OCProblem(pde=pde, obj=obj)
    u_star = layout.nodal_interpolation(u_star_fn)
    y_star = layout.nodal_interpolation(lambda x, t: s(x))
    p_star = layout.nodal_interpolation(p_star_fn)
    M_st = sp.block_diag([M_lump] * N_T, format="csr")
    return problem, u_star, y_star, p_star, M_st, layout.tau, N_st


def main() -> None:
    print(f"[setup] level={LEVEL}, n_t={N_T}, alpha={ALPHA}", flush=True)
    problem, u_star, y_star, p_star, M_st, tau, N_st = build()
    print(f"[setup] N_st = {N_st}", flush=True)

    print("[solve] GradientDescent (bb1) ...", flush=True)
    t0 = timer()
    gd = GradientDescent(problem=problem, max_iter=500, rtol=0,
                                atol=1e-6, stepsize_rule="bb1",
                                verbose=True)
    sol = gd.solve()
    elapsed = timer() - t0
    y_h, u_h, p_h = sol[:N_st], sol[N_st:2 * N_st], sol[2 * N_st:]

    def L2L2(v):
        return float(np.sqrt(tau * (v.reshape(1, -1) @ (M_st @ v.reshape(-1, 1)))[0, 0]))

    e_res = problem.pde.residual(y_h, u_h)
    err_u = L2L2(u_h - u_star) / L2L2(u_star)
    err_y = L2L2(y_h - y_star) / L2L2(y_star)
    err_p = L2L2(p_h - p_star) / L2L2(p_star)
    print(f"\n[result] converged              = {gd.converged} "
          f"({gd.num_iter} iters)", flush=True)
    print(f"[result] wall time              = {elapsed:.2f} s", flush=True)
    print(f"[result] state solves / adjoints = "
          f"{gd.reduced.n_state_solves} / {gd.reduced.n_adjoint_solves}",
          flush=True)
    print(f"[result] L2L2 rel err  u        = {err_u:.3e}", flush=True)
    print(f"[result] L2L2 rel err  y        = {err_y:.3e}", flush=True)
    print(f"[result] L2L2 rel err  p        = {err_p:.3e}   "
          f"(O(tau) BE grid offset; not asserted)", flush=True)
    print(f"[result] ||e(y_h,u_h)||_inf     = {np.linalg.norm(e_res, np.inf):.3e}",
          flush=True)

    assert gd.converged, "GD did not converge"
    assert err_u < 8e-2, "control error too large"
    assert err_y < 5e-2, "state error too large"


if __name__ == "__main__":
    main()
