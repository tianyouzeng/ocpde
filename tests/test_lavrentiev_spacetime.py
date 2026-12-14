"""Small parabolic Lavrentiev integration through the public space-time facade.

The backward-Euler model is lowered first, with explicit tau-weighted state metric
coefficients and forward/transpose block-bidiagonal preconditioners whose spatial
diagonal blocks are solved without factorization: the mixed Schur shift of the
shifted matched factor is diagonal, so the stacked operator stays block bidiagonal.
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
from ocpde.solvers.lavrentiev import Lavrentiev
from ocpde.spacetime import BackwardEuler, TDPDELinear


N_SPACE = 5
N_T = 4
T_FINAL = 0.4
BETA = 1e-2
TERMINAL_UPPER = 0.2
EPS_PATH = (1e-2, 1e-3)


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
        install_as="precond",
    )
    assert pde.precond is not None and pde.adjoint_precond is not None

    weights = layout.tau * np.asarray(pde.state_lump_diag, dtype=float)
    mass_st = sp.diags(weights).tocsr()
    objective = QuadObjective(
        state_terms=[StateQuadTerm(
            1.0, mass_st, np.ones(layout.num_state_dof), weights
        )],
        control_terms=[ControlQuadTerm(BETA, mass_st, weights)],
    )
    upper = np.full(layout.num_state_dof, np.inf)
    upper[(N_T - 1) * N_SPACE:N_T * N_SPACE] = TERMINAL_UPPER
    problem = OCProblem(
        pde=pde,
        obj=objective,
        state_constraint=StateConstraint(
            np.full(layout.num_state_dof, -np.inf), upper
        ),
    )
    return problem, layout, weights, spatial_cycle


def test_backward_euler_terminal_bound_with_explicit_time_weights():
    problem, layout, weights, spatial_cycle = _build_problem()
    driver = Lavrentiev(
        problem,
        eps=EPS_PATH,
        max_iter=len(EPS_PATH),
        rtol=1e-8,
        atol=1e-12,
        penalty_weights=weights,
        verbose=False,
        record_history=True,
        stop_criterion="path",
        subproblem_solver_opts={
            "max_iter": 30,
            "linear_solver": "gmres",
            "gmres_sigma": 1e-10,
            "linear_max_iter": 200,
        },
    )
    result = driver.solve()
    n = layout.num_state_dof
    assert result.shape == (4 * n,)
    assert driver.converged
    assert driver.stop_reason == "converged"
    np.testing.assert_allclose(driver.penalty_weights, weights)
    assert not np.array_equal(weights, problem.pde.state_lump_diag)

    # Both the factor rebuild and its forward/transpose applications reached
    # the spatial backend; no direct Newton-system branch was selected.
    assert spatial_cycle.set_calls > 0
    assert spatial_cycle.solve_calls > 0
    assert driver.last_backend.linear_solver != "direct"

    y, u, p = driver.y_opt, driver.u_opt, driver.p_opt
    state_residual = (
        problem.pde.lhs_mat @ y
        - problem.pde.apply_control(u)
        - problem.pde.rhs_vec
    )
    assert np.max(np.abs(state_residual)) < 1e-8

    # Mixed feasibility is exact; the true box violation is O(eps).
    terminal = slice((N_T - 1) * N_SPACE, N_T * N_SPACE)
    mixed = y + EPS_PATH[-1] * u
    assert np.max(mixed[terminal]) <= TERMINAL_UPPER + 1e-9
    assert driver.metrics["kkt_rel_feas"] < 1e-2

    stationarity = (
        problem.obj.obj_grad_state(y, u)
        + problem.pde.adjoint_lhs_mat @ p
        + driver.state_multiplier_covector_opt
    )
    assert np.max(np.abs(stationarity)) < 1e-8

    records = driver.history.records
    assert len(records) == len(EPS_PATH)
    assert records[-1].meta["terminal"]


def test_shifted_factor_keeps_the_spacetime_operator_block_bidiagonal():
    """The mixed Schur shift is diagonal, so the factor stays sweepable."""
    problem, layout, weights, spatial_cycle = _build_problem()
    driver = Lavrentiev(
        problem,
        eps=1e-2,
        rtol=1e-8,
        atol=1e-12,
        penalty_weights=weights,
        verbose=False,
        stop_criterion="path",
        subproblem_solver_opts={
            "linear_solver": "gmres", "gmres_sigma": 1e-10,
        },
    )
    driver.solve()
    backend = driver.last_backend
    assert backend.schur_factor_form == "shifted"
    factor = backend.l1_mat_cache["mat"]
    difference = sp.csr_matrix(factor) - sp.csr_matrix(problem.pde.lhs_mat)
    offdiag = difference - sp.diags(difference.diagonal())
    offdiag.eliminate_zeros()
    assert offdiag.nnz == 0
    assert np.all(np.asarray(difference.diagonal()) >= -1e-14)
