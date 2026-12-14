"""Semilinear elliptic distributed control with control and state bounds.

    min  1/2 ||y - y_d||_M^2 + alpha/2 ||u||_M^2
    s.t. -Delta y + y^3 = u + f  in Omega = (0,1)^2,   y = 0 on the boundary,
         -5 <= u <= 0.5,         y <= 0.8              in Omega,

with alpha = 1e-3, s(x) = sin(pi x_1) sin(pi x_2) and::

    f   = 2 pi^2 s + s^3 - 2 s,
    y_d = (1 + 4 pi^2 alpha) s + 6 alpha s^3.
"""

import importlib.util
import sys
from pathlib import Path
from timeit import default_timer as timer

_REPO_ROOT = Path(__file__).resolve().parents[2]
if importlib.util.find_spec("ocpde") is None:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np

from elliptic_semilinear_myosida_ssn import build_problem, EPS_PATH, Y_UB
from ocpde.problems import ControlConstraint, OCProblem
from ocpde.solvers.moreau_yosida import MoreauYosida

U_LB, U_UB = -5.0, 0.5


def main() -> None:
    base_problem, N = build_problem()
    base_problem.pde.linearized_state_precond.n_cycles = 4
    box = ControlConstraint(
        lower_bounds=[np.full(N, U_LB)], upper_bounds=[np.full(N, U_UB)])
    problem = OCProblem(
        pde=base_problem.pde, obj=base_problem.obj,
        control_constraint=box,
        state_constraint=base_problem.state_constraint)
    print(f"[setup] N free dof = {N}   control box [{U_LB}, {U_UB}]   "
          f"state bound {Y_UB}", flush=True)

    t0 = timer()
    driver = MoreauYosida(
        problem, EPS_PATH, rtol=1e-8, atol=1e-10,
        kkt_residual_mode="hilbert", verbose=False, stop_criterion="path",
        subproblem_solver_opts={"prox_param": 1.0, "init_state_solve": True,
                                "curvature_floor_eps": 1e-10,
                                "linear_solver": "auto", "gmres_sigma": 1e-4,
                                "clip_control": True})
    w = driver.solve()
    elapsed = timer() - t0

    y, u = w[:N], w[N:2 * N]
    print(f"[result] converged = {driver.converged}   "
          f"wall time = {elapsed:.2f} s", flush=True)
    print("  eps        newton  |A+_state|  viol_inf     J_base")
    for rec in driver.history:
        print(f"  {rec.epsilon:9.1e}  {rec.num_newton_iters:5d}  "
              f"{rec.n_active_upper:9d}  {rec.violation_linf:.3e}  "
              f"{rec.j_base:.6e}", flush=True)
    n_box_active = int(np.sum(np.isclose(u, U_UB, atol=1e-8))
                       + np.sum(np.isclose(u, U_LB, atol=1e-8)))
    print(f"[result] control-box active DOFs = {n_box_active}   "
          f"u in [{u.min():.4f}, {u.max():.4f}]", flush=True)
    print(f"[result] max state = {y.max():.4f} (bound {Y_UB})", flush=True)
    print(f"[result] state multiplier max = "
          f"{driver.history[-1].multiplier_upper_max:.3e}", flush=True)
    if not driver.converged:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
