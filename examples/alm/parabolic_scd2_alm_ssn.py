"""Parabolic distributed control with a two-sided state box.

    min  1/2 ||y - y_d||^2_L2(Q) + gamma/2 ||u||^2_L2(Q)
    s.t. y_t - Delta y + y = u       in Q = (0,1)^2 x (0,1),
         y = 0                       on the spatial boundary,
         y(0) = sin(2 pi x_1) sin(2 pi x_2),
         -2 <= y <= 2                in Q,

with gamma = 1e-7 and y_d = exp(t) sin(2 pi x_1) sin(2 pi x_2).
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
    ControlQuadTerm,
    OCProblem,
    QuadObjective,
    StateConstraint,
    StateQuadTerm,
)
from ocpde.solvers.alm import ALM
from ocpde.spacetime import BackwardEuler, TDPDELinear


T_FINAL = 1.0
GAMMA = 1e-7
STATE_BOUND = 2.0
LEVEL = 5
N_T = 128
N_VCYCLES = 2
CHEBY_DEGREE = 10

def main() -> None:
    print(
        f"[setup] SCD2: level={LEVEL}, n_t={N_T}, "
        f"tau={T_FINAL / N_T:.3e}",
        flush=True,
    )
    fem = UnitSquareTriMeshP1(discret_level=LEVEL)
    stiffness = sp.csr_matrix(
        fem.stiffness_free(lambda x: np.eye(2))
    )
    spatial_lump = np.asarray(
        fem.mass_lumped_free().diagonal(), dtype=np.float64
    )
    mass = sp.diags(spatial_lump).tocsr()
    reaction_diffusion = (stiffness + mass).tocsr()
    free_nodes = fem.node[fem.free_dof, :]
    phi = np.sin(2.0 * np.pi * free_nodes[:, 0]) * np.sin(
        2.0 * np.pi * free_nodes[:, 1]
    )

    multigrid = TriangleP1ChebyshevMultigrid(
        fem.mesh_list,
        fem.fe_space_list,
        cheby_degree=CHEBY_DEGREE,
        n_cycles=N_VCYCLES,
    )
    multigrid.construct_res_list()

    time_pde = TDPDELinear(
        lhs_mat_1=mass,
        lhs_mat_0=reaction_diffusion,
        control_ops=[mass],
        initial=phi,
    )
    pde, layout = time_pde.discretize(
        BackwardEuler(n_t=N_T, t_final=T_FINAL),
        spatial_precond=multigrid,
        install_as="precond",
    )
    assert pde.precond is not None and pde.adjoint_precond is not None
    print(
        f"[setup] n_space={fem.num_free_dof}, "
        f"state dof={layout.num_state_dof}",
        flush=True,
    )

    # L2(Q) weights: pde.state_lump_diag is tiled in time without the factor tau.
    weights = layout.tau * np.asarray(
        pde.state_lump_diag, dtype=np.float64
    )
    mass_st = sp.diags(weights).tocsr()
    desired = np.concatenate(
        [np.exp(time_value) * phi for time_value in layout.time_grid]
    )
    objective = QuadObjective(
        state_terms=[StateQuadTerm(1.0, mass_st, desired, weights)],
        control_terms=[ControlQuadTerm(GAMMA, mass_st, weights)],
    )
    state_constraint = StateConstraint(
        np.full(layout.num_state_dof, -STATE_BOUND),
        np.full(layout.num_state_dof, STATE_BOUND),
    )
    problem = OCProblem(
        pde=pde,
        obj=objective,
        state_constraint=state_constraint,
    )

    solver = ALM(
        problem,
        sigma="adaptive",
        sigma_update_param={"init": 1.0, "growth": 5.0},
        max_iter=50,
        rtol=1e-5,
        atol=0,
        penalty_weights=weights,
        verbose=True,
        record_history=True,
        subproblem_solver_opts={
            "verbose": True,
            "rtol": 1e-6,
            "atol": 0,
        },
        stop_criterion="kkt",
    )
    start = timer()
    solver.solve()
    elapsed = timer() - start

    print("\n  stage      sigma  Newton relPrimal   relfeas     relPD")
    assert solver.history is not None
    records = solver.history.records
    for record in records:
        aux = record.aux
        print(
            f"  {record.iter + 1:5d}  {aux['sigma']:9.1e}  "
            f"{int(aux['num_subproblem_iters']):6d}  "
            f"{aux['primal_relative_residual']:9.2e} "
            f"{aux['feasibility_relative']:9.2e} "
            f"{aux['relative_residual']:9.2e}"
        )

    final = records[-1].aux
    print(
        f"\n[result] converged={solver.converged}, "
        f"reason={solver.stop_reason}, ALM stages={len(records)}, "
        f"SSN iterations={solver.total_subproblem_iters}, "
        f"wall={elapsed:.2f}s"
    )
    print(f"         relPD={final['relative_residual']:.3e}")
    if not solver.converged:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
