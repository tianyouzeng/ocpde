"""Elliptic distributed control with an upper state bound.

    min  1/2 ||y - y_d||^2_L2 + alpha/2 ||u||^2_L2
    s.t. -Delta y = u  on (0,1)^2,  y = 0 on the boundary,
         y <= 0.1,

with alpha = 1e-2 and y_d = sin(2 pi x_1 x_2).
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
from ocpde.preconditioners.multigrid import TriangleP1ChebyshevMultigrid
from ocpde.problems import (
    OCProblem, PDELinear, QuadObjective,
    StateConstraint, StateQuadTerm, ControlQuadTerm,
)
from ocpde.solvers.moreau_yosida import MoreauYosida

BETA = 1e-2
Y_UB = 0.1
LEVEL = 7
EPS_PATH = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10)
N_VCYCLES = 2
CHEBY_DEGREE = 10


def main() -> None:
    fem = UnitSquareTriMeshP1(discret_level=LEVEL)
    N = fem.num_free_dof
    K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
    m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
    M_lump = sp.csr_matrix(sp.diags(m))
    node_free = fem.node[fem.free_dof, :]
    yd = np.sin(2.0 * np.pi * node_free[:, 0] * node_free[:, 1])
    print(f"[setup] mesh level {LEVEL}   N free dof = {N}", flush=True)

    mg = TriangleP1ChebyshevMultigrid(fem.mesh_list, fem.fe_space_list,
                                      cheby_degree=CHEBY_DEGREE,
                                      n_cycles=N_VCYCLES)
    mg.construct_res_list()

    objective = QuadObjective(
        state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_lump,
                                   target_vec=yd, mass_lump_diag=m)],
        control_terms=[ControlQuadTerm(weight=BETA, mass_mat=M_lump,
                                       mass_lump_diag=m)])
    pde = PDELinear(
        num_state_dof=N, lhs_mat=K, control_ops=[M_lump],
        rhs_vec=np.zeros(N), state_lump_diag=m, control_lump_diags=[m],
        control_mass_mat=[M_lump], precond=mg)
    sc = StateConstraint(np.full(N, -np.inf), np.full(N, Y_UB))
    problem = OCProblem(pde=pde, obj=objective,
                        state_constraint=sc)

    driver = MoreauYosida(
        problem, EPS_PATH, max_iter=len(EPS_PATH), rtol=1e-6, atol=0,
        kkt_residual_mode="hilbert", stop_criterion="path", verbose=True,
        subproblem_solver_opts={"gmres_sigma": 1e-9})
    t0 = timer()
    driver.solve()
    elapsed = timer() - t0

    total_newton = sum(rec.num_newton_iters for rec in driver.history)
    print(f"[result] converged = {driver.converged}   "
          f"wall time = {elapsed:.2f} s   "
          f"avg factor applies / Newton step = "
          f"{mg.num_solve_calls / max(total_newton, 1):.1f} "
          f"(x {mg.n_cycles} V-cycles each)", flush=True)
    print("  eps        newton  |A+|    viol_inf     J_base")
    for rec in driver.history:
        print(f"  {rec.epsilon:9.1e}  {rec.num_newton_iters:5d}  "
              f"{rec.n_active_upper:5d}  {rec.violation_linf:.3e}  "
              f"{rec.j_base:.6e}", flush=True)
    if not driver.converged:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
