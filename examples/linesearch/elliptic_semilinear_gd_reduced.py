"""Unconstrained semilinear elliptic distributed control.

    min  J(y, u) = 1/2 ||y - y_d||_M^2 + alpha/2 ||u||_M^2
    s.t. -Delta y + y^3 = u + f   in  Omega = (0, 1)^2,
              y = 0               on  partial Omega,

with alpha = 1e-3, s(x) = sin(pi x_1) sin(pi x_2) and::

    y*(x)  = s
    u*(x)  = 2 s
    p*(x)  = 2 alpha s
    f(x)   = 2 pi^2 s + s^3 - u*
    y_d(x) = (1 + 4 pi^2 alpha) s + 6 alpha s^3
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
    OCProblem, PDENonlinear,
    QuadObjective, StateQuadTerm, ControlQuadTerm,
)
from ocpde.solvers.linesearch import GradientDescent


ALPHA = 1e-3
LEVEL = 7


def main() -> None:
    print(f"[setup] building FEM mesh (level {LEVEL}) ...", flush=True)
    fem = UnitSquareTriMeshP1(discret_level=LEVEL)
    N = fem.num_free_dof
    K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
    m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
    M_lump = sp.csr_matrix(sp.diags(m))
    node_free = fem.node[fem.free_dof, :]
    print(f"[setup] N free dof = {N}", flush=True)

    s = lambda x: np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])
    s_free = s(node_free).reshape(-1)
    u_star = 2.0 * s_free
    y_star = s_free.copy()
    p_star = 2.0 * ALPHA * s_free         # KKT sign: e_y^T p = -J_y
    f = 2.0 * np.pi**2 * s_free + s_free**3 - u_star
    yd = (1.0 + 4.0 * np.pi**2 * ALPHA) * s_free + 6.0 * ALPHA * s_free**3
    rhs = m * f

    print("[setup] building multigrid V-cycle ...", flush=True)
    mg = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
    mg.construct_res_list()

    objective = QuadObjective(
        state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_lump,
                                   target_vec=yd, mass_lump_diag=m)],
        control_terms=[ControlQuadTerm(weight=ALPHA, mass_mat=M_lump,
                                       mass_lump_diag=m)])
    pde = PDENonlinear(
        num_state_dof=N,
        residual=lambda y, u: K @ y + m * (y**3) - M_lump @ u - rhs,
        jac_state=lambda y, u: (K + sp.diags(3.0 * m * y**2)).tocsr(),
        jac_control=lambda y, u: [-M_lump],
        control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
        control_mass_mat=[M_lump],
        linearized_state_precond=mg, default_solver="iterative")
    problem = OCProblem(pde=pde, obj=objective)

    print("[solve] GradientDescent (bb1) ...", flush=True)
    t0 = timer()
    gd = GradientDescent(problem=problem, max_iter=500, rtol=0.0,
                                atol=1e-6, stepsize_rule="bb1",
                                verbose=True)
    sol = gd.solve()
    elapsed = timer() - t0
    y_h, u_h, p_h = sol[:N], sol[N:2 * N], sol[2 * N:]

    rel = lambda a, b: np.linalg.norm(a - b, np.inf) / np.linalg.norm(b, np.inf)
    e_res = pde.residual(y_h, u_h)
    print(f"\n[result] converged              = {gd.converged} "
          f"({gd.num_iter} iters)", flush=True)
    print(f"[result] wall time              = {elapsed:.2f} s", flush=True)
    print(f"[result] state solves / adjoints = "
          f"{gd.reduced.n_state_solves} / {gd.reduced.n_adjoint_solves}",
          flush=True)
    print(f"[result] rel Linf err  u        = {rel(u_h, u_star):.3e}", flush=True)
    print(f"[result] rel Linf err  y        = {rel(y_h, y_star):.3e}", flush=True)
    print(f"[result] rel Linf err  p        = {rel(p_h, p_star):.3e}", flush=True)
    print(f"[result] ||e(y_h,u_h)||_inf     = {np.linalg.norm(e_res, np.inf):.3e}",
          flush=True)

    assert gd.converged, "GD did not converge"
    assert rel(u_h, u_star) < 5e-2, "control error too large"
    assert rel(y_h, y_star) < 5e-2, "state error too large"


if __name__ == "__main__":
    main()
