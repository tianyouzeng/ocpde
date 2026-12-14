"""Calculus and contract tests for the closure-based ALM objective."""

import numpy as np
import pytest
import scipy.sparse as sp

from ocpde.problems import (
    ControlQuadTerm,
    Objective,
    QuadObjective,
    StateConstraint,
    StateQuadTerm,
)
from ocpde.solvers.alm.subproblem import (
    ALMShiftState,
    make_subproblem_objective,
)


N = 6
SIGMA = 7.0
RNG = np.random.default_rng(19)


def _weights():
    return np.linspace(0.5, 1.5, N)


def _quad_base():
    weights = _weights()
    mass = sp.diags(weights).tocsr()
    target = np.linspace(-0.8, 0.9, N)
    return QuadObjective(
        state_terms=[StateQuadTerm(1.0, mass, target, weights)],
        control_terms=[ControlQuadTerm(1e-2, mass, weights)],
    )


def _make_objective(
    state_constraint,
    *,
    base=None,
    sigma=SIGMA,
    multiplier=None,
    weights=None,
):
    base = _quad_base() if base is None else base
    multiplier = (
        np.zeros(N) if multiplier is None else multiplier
    )
    weights = _weights() if weights is None else weights
    shift = ALMShiftState(sigma=sigma, state_multiplier=multiplier)
    objective = make_subproblem_objective(
        base,
        state_constraint,
        shift,
        weights,
        num_control_dof=N,
    )
    return objective, shift


def _fd_value(fn, y, direction, h=1e-6):
    return (fn(y + h * direction) - fn(y - h * direction)) / (2.0 * h)


def _fd_grad(fn, y, direction, h=1e-6):
    return (fn(y + h * direction) - fn(y - h * direction)) / (2.0 * h)


@pytest.mark.parametrize(
    "lower,upper",
    [
        (np.full(N, -0.4), np.full(N, 0.4)),
        (np.full(N, -np.inf), np.full(N, 0.2)),
        (np.full(N, -0.2), np.full(N, np.inf)),
        (
            np.array([-np.inf, -0.5, -np.inf, -0.3, -1.0, -np.inf]),
            np.array([0.5, np.inf, 0.1, np.inf, 1.0, 0.4]),
        ),
    ],
)
def test_value_gradient_and_generalized_hessian_fd(lower, upper):
    """Check the exact shifted-projection calculus away from its kinks."""
    constraint = StateConstraint(lower, upper)
    multiplier = np.linspace(-0.3, 0.4, N)
    objective, _ = _make_objective(
        constraint, multiplier=multiplier
    )
    control = RNG.standard_normal(N)

    q = RNG.standard_normal(N)
    for i in range(N):
        if np.isfinite(lower[i]) and abs(q[i] - lower[i]) < 0.3:
            q[i] = lower[i] - 0.45
        if np.isfinite(upper[i]) and abs(q[i] - upper[i]) < 0.3:
            q[i] = upper[i] + 0.45
    state = q - multiplier / SIGMA

    value = lambda y: objective.obj(y, control)
    gradient = lambda y: objective.obj_grad_state(y, control)
    for _ in range(3):
        direction = RNG.standard_normal(N)
        fd_value = _fd_value(value, state, direction)
        exact_value = float(gradient(state) @ direction)
        assert abs(fd_value - exact_value) <= 2e-6 * max(
            1.0, abs(exact_value)
        )

        fd_hessian = _fd_grad(gradient, state, direction)
        exact_hessian = np.asarray(
            objective.obj_hess_state_state(state, control) @ direction
        ).reshape(-1)
        np.testing.assert_allclose(
            fd_hessian, exact_hessian, rtol=2e-6, atol=2e-8
        )


def test_projection_value_multiplier_update_and_normal_cone_signs():
    weights = _weights()
    constraint = StateConstraint(
        np.full(N, -0.5), np.full(N, 0.5)
    )
    multiplier = np.array([-0.2, 0.1, 0.0, -0.4, 0.3, 0.0])
    base = _quad_base()
    objective, _ = _make_objective(
        constraint,
        base=base,
        multiplier=multiplier,
        weights=weights,
    )
    q = np.array([-0.9, 0.8, 0.0, -0.5, 0.5, 0.2])
    state = q - multiplier / SIGMA
    projected = np.clip(q, -0.5, 0.5)
    distance = q - projected
    next_multiplier = SIGMA * distance

    aug_gradient = (
        objective.obj_grad_state(state, np.zeros(N))
        - base.obj_grad_state(state, np.zeros(N))
    )
    np.testing.assert_allclose(aug_gradient, weights * next_multiplier)
    expected_value = (
        0.5 * SIGMA * np.sum(weights * distance**2)
        - 0.5 / SIGMA * np.sum(weights * multiplier**2)
    )
    actual_value = (
        objective.obj(state, np.zeros(N))
        - base.obj(state, np.zeros(N))
    )
    assert actual_value == pytest.approx(expected_value)

    assert next_multiplier[0] < 0.0
    assert next_multiplier[1] > 0.0
    assert np.all(next_multiplier[2:] == 0.0)


def test_partially_unbounded_projection_avoids_nan():
    lower = np.array([-np.inf, -0.2, -np.inf, -0.1, -np.inf, -0.4])
    upper = np.array([0.3, np.inf, np.inf, 0.8, 0.5, np.inf])
    constraint = StateConstraint(lower, upper)
    objective, _ = _make_objective(
        constraint, multiplier=np.linspace(-1.0, 1.0, N)
    )
    state = np.linspace(-10.0, 10.0, N)
    control = np.zeros(N)

    assert np.isfinite(objective.obj(state, control))
    assert np.all(np.isfinite(objective.obj_grad_state(state, control)))
    assert np.all(
        np.isfinite(objective.obj_hess_state_state(state, control).data)
    )


def test_kink_choice_and_coincident_bound_curvature():
    weights = _weights()
    lower = np.full(N, -1.0)
    upper = np.full(N, 1.0)
    lower[2] = upper[2] = 0.25
    constraint = StateConstraint(lower, upper)
    base = _quad_base()
    objective, _ = _make_objective(
        constraint, base=base, weights=weights
    )
    state = np.ones(N)
    state[2] = 0.25
    base_lump = base.obj_hess_state_state_lump(state, np.zeros(N))
    lump = objective.obj_hess_state_state_lump(state, np.zeros(N))
    expected = base_lump.copy()
    expected[2] += SIGMA * weights[2]
    np.testing.assert_allclose(lump, expected)

    direction = np.eye(N)[2]
    fd = _fd_grad(
        lambda y: objective.obj_grad_state(y, np.zeros(N)),
        state,
        direction,
    )
    exact = np.asarray(
        objective.obj_hess_state_state(state, np.zeros(N)) @ direction
    ).reshape(-1)
    np.testing.assert_allclose(fd, exact, rtol=2e-6, atol=1e-8)


def test_plain_objective_reads_mutable_shift_state():
    constraint = StateConstraint(
        np.full(N, -np.inf), np.full(N, 0.0)
    )
    multiplier = np.ones(N)
    objective, shift = _make_objective(
        constraint, sigma=2.0, multiplier=multiplier
    )

    old_gradient = objective.obj_grad_state(
        np.ones(N), np.zeros(N)
    )
    new_multiplier = np.full(N, -0.5)
    shift.sigma = 11.0
    shift.state_multiplier = new_multiplier
    new_gradient = objective.obj_grad_state(
        np.ones(N), np.zeros(N)
    )

    assert type(objective) is Objective
    assert objective.is_obj_hess_const is False
    assert shift.sigma == 11.0
    np.testing.assert_allclose(shift.state_multiplier, -0.5)
    assert not np.allclose(old_gradient, new_gradient)


def test_constant_hessian_flag_distinguishes_equalities_from_inequalities():
    inequality, _ = _make_objective(
        StateConstraint(
            np.full(N, -np.inf), np.full(N, 0.2)
        )
    )
    equality, _ = _make_objective(
        StateConstraint(
            np.full(N, 0.2), np.full(N, 0.2)
        )
    )
    mixed_lower = np.full(N, -np.inf)
    mixed_upper = np.full(N, np.inf)
    mixed_lower[0] = mixed_upper[0] = 0.2
    unconstrained, _ = _make_objective(
        StateConstraint(mixed_lower, mixed_upper)
    )

    assert inequality.is_obj_hess_const is False
    assert equality.is_obj_hess_const is True
    assert unconstrained.is_obj_hess_const is True


def test_constant_base_cache_and_augmented_diagonal_preconditioner():
    constraint = StateConstraint(
        np.full(N, -np.inf), np.full(N, 0.0)
    )
    base = _quad_base()
    calls = {"yy": 0}
    original = base.obj_hess_state_state

    def counting_hessian(y, u):
        calls["yy"] += 1
        return original(y, u)

    base.obj_hess_state_state = counting_hessian
    objective, _ = _make_objective(constraint, base=base)
    control = np.zeros(N)
    objective.obj_hess_state_state(np.ones(N), control)
    objective.obj_hess_state_state(-np.ones(N), control)
    objective.obj_hess_state_state(np.ones(N), control)
    assert calls["yy"] == 1

    state = np.ones(N)
    solve = objective.obj_hess_precond(state, control)
    residual = RNG.standard_normal(2 * N)
    result = solve(residual)
    np.testing.assert_allclose(
        result[:N],
        residual[:N]
        / objective.obj_hess_state_state_lump(state, control),
    )
    np.testing.assert_allclose(
        result[N:],
        residual[N:]
        / objective.obj_hess_control_control_lump(state, control),
    )


def test_no_lump_base_has_honest_preconditioner_fallback():
    weights = _weights()
    mass = sp.diags(weights).tocsr()
    base = Objective(
        obj=lambda y, u: 0.5 * float(
            y @ (mass @ y) + u @ (mass @ u)
        ),
        obj_grad_state=lambda y, u: np.asarray(mass @ y).reshape(-1),
        obj_grad_control=lambda y, u: np.asarray(mass @ u).reshape(-1),
        obj_hess_state_state=lambda y, u: mass,
        obj_hess_state_control=lambda y, u: sp.csr_matrix((N, N)),
        obj_hess_control_control=lambda y, u: mass,
        is_obj_hess_const=True,
        is_obj_hess_block_diagonal=True,
    )
    constraint = StateConstraint(
        np.full(N, -np.inf), np.full(N, 0.0)
    )
    objective, _ = _make_objective(
        constraint, base=base, weights=weights
    )
    assert objective.obj_hess_state_state_lump is None
    assert objective.obj_hess_control_control_lump is None
    assert objective.obj_hess_precond is None
    hessian = objective.obj_hess_state_state(
        np.ones(N), np.zeros(N)
    ).toarray()
    np.testing.assert_allclose(np.diag(hessian), weights * (1.0 + SIGMA))
