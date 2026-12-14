"""Tests for MYObjective + build_regularized_problem.

Finite-difference checks use central differences with a kink margin: test
points are chosen with |y_i - bound_i| well above the FD step, where the
penalty is smooth and the generalized Hessian is the classical one.
"""

import numpy as np
import pytest
import scipy.sparse as sp

from ocpde.problems import (
    ControlQuadTerm,
    Objective,
    OCProblem,
    PDELinear,
    QuadObjective,
    StateConstraint,
    StateQuadTerm,
)
from ocpde.solvers.moreau_yosida import (
    MYObjective,
    build_regularized_problem,
)

N = 6
EPS = 1e-2
RNG = np.random.default_rng(7)


def _weights():
    return np.linspace(0.5, 1.5, N)


def _quad_base():
    m = _weights()
    M = sp.csr_matrix(sp.diags(m))
    yd = np.linspace(-1.0, 1.0, N)
    return QuadObjective(
        state_terms=[StateQuadTerm(weight=1.0, mass_mat=M,
                                   target_vec=yd, mass_lump_diag=m)],
        control_terms=[ControlQuadTerm(weight=1e-2, mass_mat=M,
                                       mass_lump_diag=m)],
    )


def _fd_dir_value(fn, y, d, h=1e-6):
    return (fn(y + h * d) - fn(y - h * d)) / (2.0 * h)


def _fd_dir_grad(gfn, y, d, h=1e-6):
    return (gfn(y + h * d) - gfn(y - h * d)) / (2.0 * h)


def _margin_point(sc, scale=0.3):
    """A state with every finite-bounded DOF well away from its bound."""
    y = RNG.standard_normal(N)
    # Push some DOFs strictly beyond bounds, others strictly inside,
    # all with margin >= scale.
    lb, ub = sc.lower_bound, sc.upper_bound
    for i in range(N):
        if np.isfinite(ub[i]) and abs(y[i] - ub[i]) < scale:
            y[i] = ub[i] + scale * (1 if i % 2 == 0 else -1)
        if np.isfinite(lb[i]) and abs(y[i] - lb[i]) < scale:
            y[i] = lb[i] + scale * (1 if i % 2 == 1 else -1)
    return y


class TestPenaltyCalculus:
    @pytest.mark.parametrize("bounds", [
        # two-sided
        (np.full(N, -0.4), np.full(N, 0.4)),
        # upper-only
        (np.full(N, -np.inf), np.full(N, 0.2)),
        # lower-only
        (np.full(N, -0.2), np.full(N, np.inf)),
        # partially infinite / mixed
        (np.array([-np.inf, -0.5, -np.inf, -0.3, -1.0, -np.inf]),
         np.array([0.5, np.inf, 0.1, np.inf, 1.0, 0.4])),
    ])
    def test_fd_grad_and_hess(self, bounds):
        sc = StateConstraint(*bounds)
        obj = MYObjective(_quad_base(), sc, EPS,
                          penalty_weights=_weights())
        u = RNG.standard_normal(N)
        y = _margin_point(sc)

        value = lambda yv: obj.obj(yv, u)
        grad = lambda yv: obj.obj_grad_state(yv, u)

        for _ in range(3):
            d = RNG.standard_normal(N)
            fd = _fd_dir_value(value, y, d)
            an = float(grad(y) @ d)
            assert abs(fd - an) <= 1e-6 * max(1.0, abs(an))
            fd_h = _fd_dir_grad(grad, y, d)
            an_h = np.asarray(
                obj.obj_hess_state_state(y, u) @ d).reshape(-1)
            np.testing.assert_allclose(fd_h, an_h, rtol=1e-6, atol=1e-8)

    def test_masked_infinity_no_nan(self):
        sc = StateConstraint(np.full(N, -np.inf), np.full(N, 0.0))
        obj = MYObjective(_quad_base(), sc, EPS,
                          penalty_weights=_weights())
        y = np.full(N, 5.0)
        u = np.zeros(N)
        assert np.isfinite(obj.obj(y, u))
        assert np.all(np.isfinite(obj.obj_grad_state(y, u)))
        H = obj.obj_hess_state_state(y, u)
        assert np.all(np.isfinite(H.data))

    def test_exact_at_kink_inactive(self):
        # lb < ub: a DOF exactly at the bound is inactive (Hessian mask 0).
        sc = StateConstraint(np.full(N, -1.0), np.full(N, 1.0))
        obj = MYObjective(_quad_base(), sc, EPS,
                          penalty_weights=_weights())
        y = np.full(N, 1.0)     # exactly at the upper bound
        u = np.zeros(N)
        lump = obj.obj_hess_state_state_lump(y, u)
        base_lump = _quad_base().obj_hess_state_state_lump(y, u)
        np.testing.assert_allclose(lump, base_lump)

    def test_coincident_bounds_always_active(self):
        # lb == ub at DOF 2: penalty is the smooth quadratic
        # m/(2 eps)(y-b)^2, curvature m/eps everywhere including at y = b.
        lb = np.full(N, -np.inf)
        ub = np.full(N, np.inf)
        b = 0.7
        lb[2] = ub[2] = b
        sc = StateConstraint(lb, ub)
        w = _weights()
        obj = MYObjective(_quad_base(), sc, EPS, penalty_weights=w)
        base = _quad_base()
        u = np.zeros(N)
        for y2 in (b, b + 0.5, b - 0.5):
            y = np.zeros(N)
            y[2] = y2
            lump = obj.obj_hess_state_state_lump(y, u)
            expected = base.obj_hess_state_state_lump(y, u).copy()
            expected[2] += w[2] / EPS
            np.testing.assert_allclose(lump, expected)
            # gradient of the penalty is m/eps (y2 - b) on both branches
            g_pen = (obj.obj_grad_state(y, u)
                     - base.obj_grad_state(y, u))
            expected_g = np.zeros(N)
            expected_g[2] = w[2] / EPS * (y2 - b)
            np.testing.assert_allclose(g_pen, expected_g, atol=1e-14)
        # FD across the (smooth) coincident bound matches the curvature
        grad = lambda yv: obj.obj_grad_state(yv, u)
        y = np.zeros(N)
        y[2] = b
        d = np.eye(N)[2]
        fd_h = _fd_dir_grad(grad, y, d)
        an_h = np.asarray(obj.obj_hess_state_state(y, u) @ d).reshape(-1)
        np.testing.assert_allclose(fd_h, an_h, rtol=1e-6)

    def test_diagnostics(self):
        sc = StateConstraint(np.full(N, -0.5), np.full(N, 0.5))
        w = _weights()
        obj = MYObjective(_quad_base(), sc, EPS, penalty_weights=w)
        y = np.zeros(N)
        y[0] = 1.0    # upper-active, violation 0.5
        y[1] = -0.8   # lower-active, violation 0.3
        assert obj.violation_linf(y) == pytest.approx(0.5)
        idx_lower, idx_upper, idx_eq = obj.active_sets(y)
        np.testing.assert_array_equal(idx_lower, [1])
        np.testing.assert_array_equal(idx_upper, [0])
        assert idx_eq.size == 0
        np.testing.assert_allclose(obj.multiplier_upper(y)[0], 0.5 / EPS)
        np.testing.assert_allclose(obj.multiplier_lower(y)[1], 0.3 / EPS)
        mu = obj.multiplier_covector(y)
        np.testing.assert_allclose(mu[0], w[0] * 0.5 / EPS)
        np.testing.assert_allclose(mu[1], -w[1] * 0.3 / EPS)
        assert obj.penalty_value(y) == pytest.approx(
            0.5 / EPS * (w[0] * 0.25 + w[1] * 0.09))
        assert obj.violation_wnorm(y) == pytest.approx(
            np.sqrt(w[0] * 0.25 + w[1] * 0.09))


class TestWrapperContracts:
    def test_validation_errors(self):
        sc = StateConstraint(np.full(N, -1.0), np.full(N, 1.0))
        base = _quad_base()
        with pytest.raises(ValueError, match="epsilon"):
            MYObjective(base, sc, 0.0, penalty_weights=_weights())
        with pytest.raises(ValueError, match="epsilon"):
            MYObjective(base, sc, np.nan,
                        penalty_weights=_weights())
        with pytest.raises(ValueError, match="strictly positive"):
            MYObjective(base, sc, EPS,
                        penalty_weights=np.zeros(N))
        with pytest.raises(ValueError, match="length"):
            MYObjective(base, sc, EPS,
                        penalty_weights=np.ones(N + 1))
        with pytest.raises(ValueError, match="state_lump"):
            MYObjective(base, sc, EPS, penalty_weights="foo")
        with pytest.raises(ValueError, match="requires the pde"):
            MYObjective(base, sc, EPS)  # state_lump without pde
        with pytest.raises(TypeError, match="StateConstraint"):
            MYObjective(base, np.zeros(N), EPS,
                        penalty_weights=_weights())

    def test_metadata_and_flags(self):
        sc = StateConstraint(np.full(N, -1.0), np.full(N, 1.0))
        obj = MYObjective(_quad_base(), sc, EPS,
                          penalty_weights=_weights())
        assert obj.num_state_dof == N
        assert obj.num_control_dof == N
        assert obj.control_block_sizes == (N,)
        assert obj.is_obj_hess_const is False
        assert obj.is_obj_hess_block_diagonal is True

    def test_control_side_delegation(self):
        sc = StateConstraint(np.full(N, -1.0), np.full(N, 1.0))
        base = _quad_base()
        obj = MYObjective(base, sc, EPS, penalty_weights=_weights())
        y = RNG.standard_normal(N)
        u = RNG.standard_normal(N)
        np.testing.assert_allclose(obj.obj_grad_control(y, u),
                                   base.obj_grad_control(y, u))
        np.testing.assert_allclose(
            obj.obj_hess_control_control(y, u).toarray(),
            base.obj_hess_control_control(y, u).toarray())
        np.testing.assert_allclose(
            obj.obj_hess_control_control_lump(y, u),
            base.obj_hess_control_control_lump(y, u))

    def test_constant_base_hessian_cached(self):
        sc = StateConstraint(np.full(N, -1.0), np.full(N, 1.0))
        base = _quad_base()
        calls = {"yy": 0}
        orig_yy = base.obj_hess_state_state

        def counting_yy(y, u):
            calls["yy"] += 1
            return orig_yy(y, u)

        base.obj_hess_state_state = counting_yy
        obj = MYObjective(base, sc, EPS, penalty_weights=_weights())
        y = np.zeros(N)
        u = np.zeros(N)
        obj.obj_hess_state_state(y, u)
        obj.obj_hess_state_state(y + 2.0, u)
        obj.obj_hess_state_state(y - 2.0, u)
        assert calls["yy"] == 1   # base evaluated once (is_obj_hess_const)

    def test_penalized_hess_precond(self):
        sc = StateConstraint(np.full(N, -np.inf), np.full(N, 0.5))
        base = _quad_base()
        obj = MYObjective(base, sc, EPS, penalty_weights=_weights())
        y = np.zeros(N)
        y[0] = 2.0    # DOF 0 upper-active
        u = np.zeros(N)
        solve = obj.obj_hess_precond(y, u)
        r = RNG.standard_normal(2 * N)
        z = solve(r)
        s_lump = obj.obj_hess_state_state_lump(y, u)
        c_lump = obj.obj_hess_control_control_lump(y, u)
        np.testing.assert_allclose(z[:N], r[:N] / s_lump)
        np.testing.assert_allclose(z[N:], r[N:] / c_lump)
        # The penalty must be in the state lump at the active DOF.
        assert s_lump[0] > 1.0 / EPS * 0.4

    def test_no_lump_fallback(self):
        # A base without lumps: wrapper propagates None and builds no
        # precond; the assembled Hessian still carries the penalty diagonal.
        m = _weights()
        M = sp.csr_matrix(sp.diags(m))
        base = Objective(
            obj=lambda y, u: 0.5 * float(y @ (M @ y)) + 0.5 * float(u @ (M @ u)),
            obj_grad_state=lambda y, u: np.asarray(M @ y).reshape(-1),
            obj_grad_control=lambda y, u: np.asarray(M @ u).reshape(-1),
            obj_hess_state_state=lambda y, u: M,
            obj_hess_control_control=lambda y, u: M,
            obj_hess_state_control=lambda y, u: sp.csr_matrix((N, N)),
            is_obj_hess_const=True,
            is_obj_hess_block_diagonal=True,
        )
        sc = StateConstraint(np.full(N, -np.inf), np.full(N, 0.0))
        obj = MYObjective(base, sc, EPS, penalty_weights=m)
        assert obj.obj_hess_state_state_lump is None
        assert obj.obj_hess_control_control_lump is None
        assert obj.obj_hess_precond is None
        y = np.full(N, 1.0)   # all upper-active
        H = obj.obj_hess_state_state(y, np.zeros(N)).toarray()
        np.testing.assert_allclose(np.diag(H), m + m / EPS)


# ---------------------------------------------------------------------------
# build_regularized_problem
# ---------------------------------------------------------------------------
class TestBuilder:
    def _problem(self, with_sc=True):
        m = _weights()
        M = sp.csr_matrix(sp.diags(m))
        K = sp.csr_matrix(
            sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(N, N)))
        pde = PDELinear(
            num_state_dof=N, lhs_mat=K, control_ops=[M],
            rhs_vec=np.zeros(N), state_lump_diag=m,
            control_lump_diags=[m], control_mass_mat=[M])
        sc = (StateConstraint(np.full(N, -np.inf), np.full(N, 0.1))
              if with_sc else None)
        return OCProblem(pde=pde, obj=_quad_base(),
                         state_constraint=sc)

    def test_builder(self):
        problem = self._problem()
        reg = build_regularized_problem(problem, EPS)
        assert reg.state_constraint is None
        assert reg.pde is problem.pde
        assert reg.control_constraint is problem.control_constraint
        assert isinstance(reg.obj, MYObjective)
        # Default weights = pde.state_lump_diag
        np.testing.assert_allclose(reg.obj.penalty_weight_diag,
                                   problem.pde.state_lump_diag)

    def test_builder_requires_state_constraint(self):
        with pytest.raises(ValueError, match="state_constraint"):
            build_regularized_problem(self._problem(with_sc=False), EPS)
