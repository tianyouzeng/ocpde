"""Neumann elliptic distributed control with a lower state bound.

    min  1/2 ||y - y_d||^2_L2 + 1/2 ||u||^2_L2
    s.t. -Delta y + y = u  on (0,1)^2,  dy/dn = 0 on the boundary,
         y >= y_c,

with the data and the exact solution::

    g    = -20 (x1-0.5)^2 - 20 (x2-0.5)^2 + 3
    y_c  = min(g, 2),      mu*  = max(g, 2) - 2,      y_d = 4 - mu*
    y*   = 2,   u* = 2,   p* = 2.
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

from ocpde.fem.domain.unit_square import UnitSquareTriPartitionNeumann
from ocpde.fem.utils.unit_square_tri_mesh_p1 import UnitSquareTriMeshP1
from ocpde.preconditioners.multigrid import TriangleP1ChebyshevMultigrid
from ocpde.problems import (
    ControlQuadTerm,
    OCProblem,
    PDELinear,
    QuadObjective,
    StateConstraint,
    StateQuadTerm,
)
from ocpde.solvers.lavrentiev import Lavrentiev


KAPPA = 1.0
LEVEL = 6
EPS_PATH = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
N_VCYCLES = 2
CHEBY_DEGREE = 10


def bump(x):
    """Return ``g = -20 |x - (0.5, 0.5)|^2 + 3``."""
    return -20.0 * (x[:, 0] - 0.5) ** 2 - 20.0 * (x[:, 1] - 0.5) ** 2 + 3.0


def main() -> None:
    print(f"[setup] Meyer Ex.1 elliptic Lavrentiev: level={LEVEL}, "
          f"kappa={KAPPA:g}", flush=True)
    fem = UnitSquareTriMeshP1(LEVEL, UnitSquareTriPartitionNeumann())
    nodes = fem.node                       # pure Neumann: every node is free
    n = fem.num_free_dof
    mass_lump = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
    mass = sp.diags(mass_lump).tocsr()
    state_op = sp.csr_matrix(fem.stiffness_free()) + mass

    g = bump(nodes)
    state_lower = np.minimum(g, 2.0)
    multiplier_exact = np.maximum(g, 2.0) - 2.0          # mu* >= 0
    desired = 4.0 - multiplier_exact
    state_exact = np.full(n, 2.0)
    control_exact = np.full(n, 2.0)
    print(f"[setup] state dof={n}, nodes active at eps=0: "
          f"{int(np.sum(multiplier_exact > 0))}", flush=True)

    multigrid = TriangleP1ChebyshevMultigrid(
        fem.mesh_list,
        fem.fe_space_list,
        cheby_degree=CHEBY_DEGREE,
        n_cycles=N_VCYCLES,
    )
    multigrid.construct_res_list()

    pde = PDELinear(
        num_state_dof=n,
        lhs_mat=state_op,
        control_ops=[mass],
        rhs_vec=np.zeros(n),
        state_lump_diag=mass_lump,
        control_lump_diags=[mass_lump],
        control_mass_mat=[mass],
        precond=multigrid,
    )
    objective = QuadObjective(
        state_terms=[StateQuadTerm(1.0, mass, desired, mass_lump)],
        control_terms=[ControlQuadTerm(KAPPA, mass, mass_lump)],
    )
    problem = OCProblem(
        pde=pde,
        obj=objective,
        state_constraint=StateConstraint(state_lower, np.full(n, np.inf)),
    )

    def rel_err(computed, exact):
        """Return the relative error in the discrete L2 (lumped-mass) norm."""
        return float(np.sqrt(mass_lump @ (computed - exact) ** 2)
                     / np.sqrt(mass_lump @ np.asarray(exact) ** 2))

    print("\n      eps  Newton     |A|    relKKT   relviol"
          "     rel y     rel u    rel mu")
    warm_start = None
    total_newton = 0
    start = timer()
    for eps in EPS_PATH:
        solver = Lavrentiev(
            problem,
            eps=eps,
            iter_init=warm_start,
            rtol=1e-8,
            atol=1e-12,
            verbose=False,
            subproblem_solver_opts={"max_iter": 60},
            stop_criterion="path",
        )
        solver.solve()
        assert solver.state_multiplier_opt is not None
        total_newton += solver.total_subproblem_iters
        warm_start = {
            "y": solver.y_opt,
            "u": solver.u_opt,
            "p": solver.p_opt,
            "state_multiplier": solver.state_multiplier_opt,
        }
        assert solver.last_backend is not None
        print(
            f"  {eps:.1e}  {solver.total_subproblem_iters:6d}  "
            f"{solver.last_backend.active_set.size:6d} "
            f"{solver.relative_residual:9.2e} "
            f"{solver.metrics['kkt_rel_feas']:9.2e} "
            f"{rel_err(solver.y_opt, state_exact):9.2e} "
            f"{rel_err(solver.u_opt, control_exact):9.2e} "
            f"{rel_err(-solver.state_multiplier_opt, multiplier_exact):9.2e}",
            flush=True,
        )
        if not solver.converged:
            raise SystemExit(1)
    path_elapsed = timer() - start

    print("\n[check] the identical path through the built-in geometric rule")
    driver = Lavrentiev(
        problem,
        eps="geometric",
        eps_update_param={
            "init": EPS_PATH[0], "decay": 10.0, "min": EPS_PATH[-1],
        },
        max_iter=len(EPS_PATH),
        rtol=1e-8,
        atol=1e-12,
        verbose=False,
        stop_criterion="path",
        record_history=True,
        subproblem_solver_opts={"max_iter": 60},
    )
    start = timer()
    iterate = driver.solve()
    elapsed = timer() - start
    assert driver.history is not None
    newton_per_stage = [
        int(record.aux["num_subproblem_iters"])
        for record in driver.history.records
    ]

    state, control = iterate[:n], iterate[n:2 * n]
    adjoint = iterate[2 * n:3 * n]
    pde_residual = (pde.lhs_mat @ state - pde.control_ops[0] @ control
                    - pde.rhs_vec)
    assert driver.state_multiplier_opt is not None
    multiplier = -driver.state_multiplier_opt          # mu = -sigma

    print(
        f"\n[result] converged={driver.converged}, "
        f"reason={driver.stop_reason}, eps stages={driver.num_iters}, "
        f"Newton per stage={newton_per_stage} "
        f"(external loop total {total_newton}), "
        f"wall={elapsed:.2f}s (external {path_elapsed:.2f}s)"
    )
    print(
        f"         ||Ky-Mu-f||_inf={np.linalg.norm(pde_residual, np.inf):.3e}, "
        f"relKKT={driver.relative_residual:.3e}, "
        f"relviol={driver.metrics['kkt_rel_feas']:.3e}, "
        f"max(y_c-y)={np.max(state_lower - state):.3e}"
    )
    print(
        f"[error]  rel y={rel_err(state, state_exact):.4e}  "
        f"rel u={rel_err(control, control_exact):.4e}  "
        f"rel p={rel_err(adjoint, np.full(n, 2.0)):.4e}  "
        f"rel mu={rel_err(multiplier, multiplier_exact):.4e}"
    )
    if not driver.converged:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
