"""Small parabolic ALM integration through the public space-time facade.

The solver itself remains unaware of ``ocpde.spacetime``.  This test lowers a
backward-Euler model first, supplies explicit tau-weighted ALM coefficients,
and uses forward/transpose block-bidiagonal preconditioners whose spatial
diagonal blocks are solved without factorization.
"""

import numpy as np
import scipy.sparse as sp

from ocpde.preconditioners.base import Preconditioner
from ocpde.problems import (
    ControlQuadTerm,
    OCProblem,
    QuadObjective,
    StateConstraint,
    StateQuadTerm,
)
from ocpde.solvers.alm import ALM
from ocpde.spacetime import BackwardEuler, TDPDELinear


N_SPACE = 5
N_T = 4
T_FINAL = 0.4
BETA = 1e-2
TERMINAL_UPPER = 0.2


class SpatialDiagonalCycle(Preconditioner):
    """Per-block diagonal inverse with opaque factor state and counters."""

    def __init__(self):
        self.set_calls = 0
        self.solve_calls = 0

    def set_matrix(self, matrix, *args, **kwargs):
        matrix = sp.csr_matrix(matrix)
        offdiag = matrix - sp.diags(matrix.diagonal())
        assert offdiag.nnz == 0 or np.allclose(offdiag.data, 0.0)
        diagonal = np.asarray(matrix.diagonal()).reshape(-1)
        assert np.all(np.isfinite(diagonal)) and np.all(diagonal > 0.0)
        self.set_calls += 1
        return (diagonal.copy(),)

    def solve(self, rhs, diagonal, *args, **kwargs):
        self.solve_calls += 1
        return np.asarray(rhs).reshape(-1) / diagonal


def _build_problem():
    spatial_lump = np.linspace(0.8, 1.2, N_SPACE)
    mass = sp.diags(spatial_lump).tocsr()
    reaction = (0.5 * mass).tocsr()
    initial = np.zeros(N_SPACE)
    spatial_cycle = SpatialDiagonalCycle()

    time_pde = TDPDELinear(
        lhs_mat_1=mass,
        lhs_mat_0=reaction,
        control_ops=[mass],
        initial=initial,
        state_mass_lump=spatial_lump,
    )
    scheme = BackwardEuler(n_t=N_T, t_final=T_FINAL)
    pde, layout = time_pde.discretize(
        scheme, spatial_precond=spatial_cycle, install_as="precond"
    )
    assert pde.precond is not None and pde.adjoint_precond is not None

    weights = layout.tau * np.asarray(pde.state_lump_diag, dtype=float)
    mass_st = sp.diags(weights).tocsr()
    target = np.ones(layout.num_state_dof)
    objective = QuadObjective(
        state_terms=[StateQuadTerm(1.0, mass_st, target, weights)],
        control_terms=[ControlQuadTerm(BETA, mass_st, weights)],
    )

    upper = np.full(layout.num_state_dof, np.inf)
    terminal = slice((N_T - 1) * N_SPACE, N_T * N_SPACE)
    upper[terminal] = TERMINAL_UPPER
    state_constraint = StateConstraint(
        np.full(layout.num_state_dof, -np.inf), upper
    )
    problem = OCProblem(
        pde=pde, obj=objective, state_constraint=state_constraint
    )
    return problem, layout, weights, spatial_cycle


def test_backward_euler_terminal_bound_with_explicit_time_weights():
    problem, layout, weights, spatial_cycle = _build_problem()
    driver = ALM(
        problem,
        sigma="geometric",
        sigma_update_param={"init": 1.0, "growth": 10.0},
        max_iter=10,
        rtol=1e-6,
        atol=1e-10,
        penalty_weights=weights,
        verbose=False,
        record_history=True,
        subproblem_solver_opts={
            "max_iter": 30,
            "rtol": 0.0,
            "atol": 1e-10,
            "verbose": False,
            "linear_solver": "gmres",
            "gmres_sigma": 1e-10,
            "linear_max_iter": 100,
            "kkt_residual_mode": "native",
        },
    )
    result = driver.solve()
    n = layout.num_state_dof
    assert result.shape == (4 * n,)
    assert driver.converged
    assert driver.history is not None
    records = driver.history.records
    assert records[-1].meta["feasibility_converged"]
    np.testing.assert_allclose(driver.penalty_weights, weights)
    assert not np.array_equal(weights, problem.pde.state_lump_diag)

    assert {
        "violation_linf",
        "violation_wnorm",
        "n_active_lower",
        "n_active_upper",
        "n_equality",
    }.isdisjoint(records[-1].aux)

    # Both the factor rebuild and its forward/transpose applications reached
    # the spatial backend; no direct Newton-system branch was selected.
    assert spatial_cycle.set_calls > 0
    assert spatial_cycle.solve_calls > 0
    assert driver.last_backend.linear_solver != "direct"

    y, u, p = driver.y_opt, driver.u_opt, driver.p_opt
    state_residual = (
        np.asarray(problem.pde.lhs_mat @ y).reshape(-1)
        - np.asarray(problem.pde.control_op_stacked @ u).reshape(-1)
        - problem.pde.rhs_vec
    )
    adjoint_residual = (
        problem.obj.obj_grad_state(y, u)
        + np.asarray(problem.pde.adjoint_lhs_mat @ p).reshape(-1)
        + driver.state_multiplier_covector_opt
    )
    assert np.linalg.norm(state_residual, np.inf) < 2e-8
    assert np.linalg.norm(adjoint_residual, np.inf) < 2e-7
