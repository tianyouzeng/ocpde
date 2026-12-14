"""Small parabolic ADMMSC integration through the public space-time facade.

The solver itself remains unaware of ``ocpde.spacetime``.  This test lowers a
backward-Euler model first, supplies explicit tau-weighted penalty
coefficients, and installs the block-bidiagonal sweeps as accurate state and
adjoint solves -- the inner solver needs solves, not V-cycles --
whose spatial diagonal blocks are handled without factorization.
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
from ocpde.solvers.admm_sc import ADMMSC
from ocpde.spacetime import BackwardEuler, TDPDELinear


N_SPACE = 5
N_T = 4
T_FINAL = 0.4
ALPHA = 1e-4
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
    spatial_cycle = SpatialDiagonalCycle()

    time_pde = TDPDELinear(
        lhs_mat_1=mass,
        lhs_mat_0=reaction,
        control_ops=[mass],
        initial=np.zeros(N_SPACE),
        state_mass_lump=spatial_lump,
    )
    pde, layout = time_pde.discretize(
        BackwardEuler(n_t=N_T, t_final=T_FINAL),
        spatial_precond=spatial_cycle,
        install_as="both",
    )
    assert pde.precond is not None and pde.adjoint_precond is not None

    weights = layout.tau * np.asarray(pde.state_lump_diag, dtype=float)
    mass_st = sp.diags(weights).tocsr()
    target = np.ones(layout.num_state_dof)
    objective = QuadObjective(
        state_terms=[StateQuadTerm(1.0, mass_st, target, weights)],
        control_terms=[ControlQuadTerm(ALPHA, mass_st, weights)],
    )

    upper = np.full(layout.num_state_dof, np.inf)
    upper[(N_T - 1) * N_SPACE:N_T * N_SPACE] = TERMINAL_UPPER
    state_constraint = StateConstraint(
        np.full(layout.num_state_dof, -np.inf), upper
    )
    problem = OCProblem(
        pde=pde, obj=objective, state_constraint=state_constraint
    )
    return problem, layout, weights, spatial_cycle


def test_backward_euler_terminal_bound_with_explicit_time_weights():
    problem, layout, weights, spatial_cycle = _build_problem()
    solver = ADMMSC(
        problem,
        beta="adaptive",
        max_iter=200,
        rtol=1e-8,
        atol=1e-12,
        penalty_weights=weights,
        verbose=False,
        record_history=True,
    )
    result = solver.solve()
    n = layout.num_state_dof

    assert solver.converged and solver.stop_reason == "converged"
    assert result.shape == (4 * n,)
    assert solver.subproblem_solver == "cg"
    np.testing.assert_allclose(solver.penalty_weights, weights)
    # The facade's own state lump omits the time-step weight, so the physical
    # L2(Q) metric has to be passed explicitly.
    assert not np.array_equal(weights, problem.pde.state_lump_diag)

    # The bound is one-sided and only on the terminal slab.  On the unbounded
    # slabs the dual update collapses to lam = beta * (y - y_prev), so the
    # multiplier there is the dual residual and vanishes with it.
    assert np.max(solver.y_opt[(N_T - 1) * N_SPACE:] - TERMINAL_UPPER) < 1e-7
    unbounded = solver.state_multiplier_opt[:(N_T - 1) * N_SPACE]
    assert np.max(np.abs(unbounded)) < 1e-7
    assert np.max(solver.state_multiplier_opt[(N_T - 1) * N_SPACE:]) > 1e-3

    # The block sweeps served both the forward and the transpose solves; no
    # direct space-time factorization was built.
    assert spatial_cycle.set_calls > 0
    assert spatial_cycle.solve_calls > 0
    assert solver.n_state_solves > 0 and solver.n_adjoint_solves > 0

    y, u, p = solver.y_opt, solver.u_opt, solver.p_opt
    state_residual = (
        np.asarray(problem.pde.lhs_mat @ y).reshape(-1)
        - np.asarray(problem.pde.control_op_stacked @ u).reshape(-1)
        - problem.pde.rhs_vec
    )
    adjoint_residual = (
        problem.obj.obj_grad_state(y, u)
        + np.asarray(problem.pde.adjoint_lhs_mat @ p).reshape(-1)
        + solver.state_multiplier_covector_opt
    )
    assert np.linalg.norm(state_residual, np.inf) < 2e-8
    assert np.linalg.norm(adjoint_residual, np.inf) < 2e-7
