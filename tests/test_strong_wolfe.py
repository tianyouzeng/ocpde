"""Strong Wolfe search: first trial, trial points and failed searches.

``phi(u) = a/2 (u - c)^2`` from ``u = 0`` along ``d = 1`` has its exact line
minimizer at ``rho = c``; a search whose first trial sits close enough to it
accepts that trial with one ``phi`` and one gradient evaluation.
"""

import numpy as np
import pytest

from ocpde.solvers.line_search import StepsizeHistory, StrongWolfe
from ocpde.solvers.linesearch import LBFGS, NCG

from tests.test_gd_reduced import _build_problem


class _Quadratic:
    """Reduced-functional stand-in: ``phi`` and the covector gradient."""

    def __init__(self, a: float, c: float) -> None:
        self.a, self.c = a, c

    def phi(self, u):
        return 0.5 * self.a * float((u[0] - self.c) ** 2)

    def grad(self, u):
        return np.array([self.a * (u[0] - self.c)]), None, None


def _search(rule, quad, history):
    u = np.zeros(1)
    g, _, _ = quad.grad(u)
    return rule(u, g, np.ones(1), quad.phi(u), quad, None, history)


def test_default_starts_at_one_before_any_step():
    res = _search(StrongWolfe(), _Quadratic(a=1.0, c=1.0), StepsizeHistory(k=0))
    assert res.accepted
    assert res.rho == pytest.approx(1.0)
    assert (res.num_phi_evals, res.num_grad_evals) == (1, 1)


def test_default_starts_from_the_previous_step():
    res = _search(StrongWolfe(), _Quadratic(a=1e-3, c=500.0),
                  StepsizeHistory(rho_prev=512.0, k=1))
    assert res.accepted
    assert res.rho == pytest.approx(512.0)
    assert (res.num_phi_evals, res.num_grad_evals) == (1, 1)


def test_float_rho_init_ignores_the_previous_step():
    # From rho_init = 1 the search doubles towards c; it never tries rho_prev.
    res = _search(StrongWolfe(rho_init=1.0), _Quadratic(a=1e-3, c=500.0),
                  StepsizeHistory(rho_prev=512.0, k=1))
    assert res.accepted
    assert res.num_grad_evals > 1
    assert res.rho != pytest.approx(512.0)


def test_amax_caps_the_first_trial():
    res = _search(StrongWolfe(amax=100.0), _Quadratic(a=1e-3, c=500.0),
                  StepsizeHistory(rho_prev=512.0, k=1))
    assert res.accepted
    assert res.rho == pytest.approx(100.0)


@pytest.mark.parametrize("rho_init",
                         ["last", 0.0, -1.0, float("nan"), float("inf")])
def test_invalid_rho_init_is_rejected(rho_init):
    with pytest.raises(ValueError, match="rho_init"):
        StrongWolfe(rho_init=rho_init)


class _Ball:
    """``phi(u) = |u - c|^2 / 2``; records each gradient point."""

    def __init__(self, c):
        self.c, self.points = c, []

    def phi(self, u):
        return 0.5 * float((u - self.c) @ (u - self.c))

    def grad(self, u):
        self.points.append(u.copy())
        return u - self.c, None, None


def test_accepted_gradient_is_taken_at_the_step():
    # The first trial 10 overshoots the minimizer 1/0.3, so the step comes from
    # SciPy's interpolation; new_grad must belong to u + rho*d exactly.
    c = np.random.default_rng(0).standard_normal(40)
    ball, u, d = _Ball(c), np.zeros(40), 0.3 * c
    res = StrongWolfe()(u, u - c, d, ball.phi(u), ball, None,
                        StepsizeHistory(rho_prev=10.0, k=1))
    assert res.accepted and res.new_grad is not None
    assert np.array_equal(ball.points[-1], u + res.rho * d)


@pytest.mark.filterwarnings("ignore:The line search algorithm did not converge")
def test_exhausted_trials_are_rejected():
    # One trial: 1 passes the decrease test but not the curvature test, and
    # SciPy returns the doubled trial 2 without testing it.
    res = _search(StrongWolfe(max_trials=1), _Quadratic(a=1e-3, c=500.0),
                  StepsizeHistory(k=0))
    assert not res.accepted


def test_type_error_in_the_functional_propagates():
    class _Raises(_Quadratic):
        def grad(self, u):
            if u[0] != 0.0:
                raise TypeError("raised by grad")
            return super().grad(u)

    with pytest.raises(TypeError, match="raised by grad"):
        _search(StrongWolfe(), _Raises(a=1e-3, c=500.0), StepsizeHistory(k=0))


def test_scipy_without_maxiter(monkeypatch):
    from scipy.optimize._linesearch import scalar_search_wolfe2

    def no_maxiter(phi, derphi, phi0=None, old_phi0=None, derphi0=None,
                   c1=1e-4, c2=0.9, amax=None):
        return scalar_search_wolfe2(phi, derphi, phi0=phi0, old_phi0=old_phi0,
                                    derphi0=derphi0, c1=c1, c2=c2, amax=amax)

    monkeypatch.setattr(StrongWolfe, "_import_scalar_search_wolfe2",
                        staticmethod(lambda: no_maxiter))
    res = _search(StrongWolfe(), _Quadratic(a=1.0, c=1.0), StepsizeHistory(k=0))
    assert res.accepted
    assert res.rho == pytest.approx(1.0)


def test_ncg_and_lbfgs_wolfe_starts():
    problem = _build_problem(level=3)[0]
    assert NCG(problem=problem).stepsize_rule.rho_init == "previous"
    assert LBFGS(problem=problem).stepsize_rule.rho_init == 1.0
    lbfgs = LBFGS(problem=problem, stepsize_rule_opts={"c2": 0.5})
    assert (lbfgs.stepsize_rule.c2, lbfgs.stepsize_rule.rho_init) == (0.5, 1.0)
    rule = StrongWolfe(c2=0.5)
    lbfgs = LBFGS(problem=problem, stepsize_rule=rule)
    assert (lbfgs.stepsize_rule.c2, lbfgs.stepsize_rule.rho_init) == (0.5, 1.0)
    assert rule.rho_init == "previous"
    lbfgs = LBFGS(problem=problem, stepsize_rule=StrongWolfe(rho_init=2.0))
    assert lbfgs.stepsize_rule.rho_init == 2.0
