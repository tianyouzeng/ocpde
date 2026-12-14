"""Tests for the ADMMSC state-constrained ADMM solver."""

import ast
import inspect
import json

import numpy as np
import pytest
import scipy.sparse as sp

from ocpde.fem.utils.unit_square_tri_mesh_p1 import UnitSquareTriMeshP1
from ocpde.preconditioners.base import Preconditioner
from ocpde.preconditioners.multigrid import TriangleP1Multigrid
from ocpde.problems import (
    ControlConstraint,
    ControlQuadTerm,
    OCProblem,
    Objective,
    PDELinear,
    PDENonlinear,
    QuadObjective,
    StateConstraint,
    StateQuadTerm,
)
from ocpde.solvers.admm_sc import ADMMSC
from ocpde.solvers.admm_sc.subproblem import (
    ADMMSCShiftState,
    make_inner_solver,
    make_subproblem_objective,
)
from ocpde.solvers.alm import ALM
from ocpde.solvers.cg import CG
from ocpde.solvers.moreau_yosida import MoreauYosida


N_TINY = 12
ALPHA_TINY = 1e-2
UPPER_TINY = 0.2


class _DiagPrecond(Preconditioner):
    """Exact inverse of a diagonal operator; proves no direct factorization."""

    def __init__(self):
        self.set_calls = 0
        self.solve_calls = 0
        self._diag = None

    def set_matrix(self, matrix):
        self.set_calls += 1
        self._diag = np.asarray(matrix.diagonal(), dtype=np.float64)

    def solve(self, rhs):
        self.solve_calls += 1
        return np.asarray(rhs, dtype=np.float64).reshape(-1) / self._diag


# ---------------------------------------------------------------------------
# Shared problem builders
# ---------------------------------------------------------------------------
def _tiny_data(upper=UPPER_TINY):
    weights = np.linspace(0.75, 1.25, N_TINY)
    mass = sp.diags(weights).tocsr()
    objective = QuadObjective(
        state_terms=[StateQuadTerm(1.0, mass, np.ones(N_TINY), weights)],
        control_terms=[ControlQuadTerm(ALPHA_TINY, mass, weights)],
    )
    constraint = StateConstraint(
        np.full(N_TINY, -np.inf), np.full(N_TINY, upper)
    )
    return weights, mass, objective, constraint


def _tiny_linear(upper=UPPER_TINY, control_box=None, state_constraint=True):
    weights, mass, objective, constraint = _tiny_data(upper)
    pde = PDELinear(
        num_state_dof=N_TINY,
        lhs_mat=mass,
        control_ops=[mass],
        rhs_vec=np.zeros(N_TINY),
        state_lump_diag=weights,
        control_lump_diags=[weights],
        control_mass_mat=[mass],
        precond=_DiagPrecond(),
        default_solver="direct",
    )
    return OCProblem(
        pde=pde,
        obj=objective,
        control_constraint=control_box,
        state_constraint=constraint if state_constraint else None,
    )


def _tiny_nonlinear():
    weights, mass, objective, constraint = _tiny_data()
    pde = PDENonlinear(
        num_state_dof=N_TINY,
        residual=lambda y, u: weights * (y + y**3 - u),
        jac_state=lambda y, u: sp.diags(weights * (1.0 + 3.0 * y**2)).tocsr(),
        jac_control=lambda y, u: [(-mass).tocsr()],
        control_block_sizes=[N_TINY],
        state_lump_diag=weights,
        control_lump_diags=[weights],
        control_mass_mat=[mass],
        hess_state_state=lambda y, u, p: sp.diags(6.0 * weights * y * p).tocsr(),
        hess_state_state_lump=lambda y, u, p: 6.0 * weights * y * p,
    )
    return OCProblem(
        pde=pde, obj=objective, state_constraint=constraint
    )


def _build_elliptic(alpha, upper, discret_level=3):
    """``-Delta y = u`` on (0,1)^2 with an upper state bound.

    The model problem of ``examples/alm/elliptic_alm_ssn.py``, so ALM and
    Moreau--Yosida solve it as references.
    """
    fem = UnitSquareTriMeshP1(discret_level=discret_level)
    n = fem.num_free_dof
    stiffness = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
    mass_lump_diag = np.asarray(
        fem.mass_lumped_free().diagonal(), dtype=np.float64
    )
    mass = sp.diags(mass_lump_diag).tocsr()
    nodes = fem.node[fem.free_dof, :]
    desired = np.sin(2.0 * np.pi * nodes[:, 0] * nodes[:, 1])
    multigrid = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
    multigrid.construct_res_list()

    objective = QuadObjective(
        state_terms=[StateQuadTerm(1.0, mass, desired, mass_lump_diag)],
        control_terms=[ControlQuadTerm(alpha, mass, mass_lump_diag)],
    )
    pde = PDELinear(
        num_state_dof=n, lhs_mat=stiffness, control_ops=[mass],
        rhs_vec=np.zeros(n), state_lump_diag=mass_lump_diag,
        control_lump_diags=[mass_lump_diag], control_mass_mat=[mass],
        precond=multigrid, default_solver="direct",
    )
    constraint = StateConstraint(np.full(n, -np.inf), np.full(n, upper))
    problem = OCProblem(
        pde=pde, obj=objective, state_constraint=constraint
    )
    return problem, mass_lump_diag


def _weighted_norm(weights, v):
    return float(np.sqrt(np.sum(weights * np.asarray(v) ** 2)))


def _assert_stationarity(solver, atol_state=2e-8, atol_adjoint=2e-7):
    """The state-constrained KKT invariant ``J_y + E_y^T p + W lam = 0``."""
    problem = solver.problem
    y, u, p = solver.y_opt, solver.u_opt, solver.p_opt
    covector = solver.state_multiplier_covector_opt
    if isinstance(problem.pde, PDELinear):
        adjoint = np.asarray(problem.pde.adjoint_lhs_mat @ p).reshape(-1)
        residual = (
            np.asarray(problem.pde.lhs_mat @ y).reshape(-1)
            - np.asarray(problem.pde.control_op_stacked @ u).reshape(-1)
            - problem.pde.rhs_vec
        )
    else:
        adjoint = problem.pde.apply_jac_state_T(y, u, p)
        residual = problem.pde.residual(y, u)
    stationarity = problem.obj.obj_grad_state(y, u) + adjoint + covector
    assert np.linalg.norm(residual, np.inf) < atol_state
    assert np.linalg.norm(stationarity, np.inf) < atol_adjoint


# ---------------------------------------------------------------------------
class TestADMMSCObjective:
    """The state shift ``Jhat = J + <lam, y-z>_W + beta/2 ||y-z||_W^2``."""

    @staticmethod
    def _wrapped(beta=1.7):
        weights, _, objective, _ = _tiny_data()
        rng = np.random.default_rng(19)
        shift = ADMMSCShiftState(
            z=rng.normal(size=N_TINY), lam=rng.normal(size=N_TINY), beta=beta
        )
        wrapped = make_subproblem_objective(objective, weights, shift)
        return weights, objective, shift, wrapped

    def test_gradients_match_finite_differences(self):
        weights, _, _, wrapped = self._wrapped()
        rng = np.random.default_rng(3)
        y = rng.normal(size=N_TINY)
        u = rng.normal(size=N_TINY)
        h = 1e-6
        for index in range(N_TINY):
            e = np.zeros(N_TINY)
            e[index] = h
            fd_y = (wrapped.obj(y + e, u) - wrapped.obj(y - e, u)) / (2 * h)
            fd_u = (wrapped.obj(y, u + e) - wrapped.obj(y, u - e)) / (2 * h)
            assert wrapped.obj_grad_state(y, u)[index] == pytest.approx(
                fd_y, rel=1e-6, abs=1e-9
            )
            assert wrapped.obj_grad_control(y, u)[index] == pytest.approx(
                fd_u, rel=1e-6, abs=1e-9
            )

    def test_blocks_are_the_expected_shift(self):
        weights, base, shift, wrapped = self._wrapped()
        rng = np.random.default_rng(5)
        y = rng.normal(size=N_TINY)
        u = rng.normal(size=N_TINY)

        expected_grad = base.obj_grad_state(y, u) + weights * (
            shift.lam + shift.beta * (y - shift.z)
        )
        np.testing.assert_allclose(wrapped.obj_grad_state(y, u), expected_grad)
        np.testing.assert_allclose(
            wrapped.obj_hess_state_state(y, u).toarray(),
            base.obj_hess_state_state(y, u).toarray()
            + shift.beta * np.diag(weights),
            atol=1e-14,
        )
        np.testing.assert_allclose(
            wrapped.obj_hess_state_state_lump(y, u),
            base.obj_hess_state_state_lump(y, u) + shift.beta * weights,
        )
        # The control and mixed blocks pass through untouched.
        np.testing.assert_allclose(
            wrapped.obj_grad_control(y, u), base.obj_grad_control(y, u)
        )
        np.testing.assert_allclose(
            wrapped.obj_hess_control_control(y, u).toarray(),
            base.obj_hess_control_control(y, u).toarray(),
        )
        assert wrapped.obj_hess_precond is None

    def test_constant_hessian_survives_a_genuine_inequality_bound(self):
        """``z`` is frozen, so the projection is never differentiated here."""
        weights, mass, objective, _ = _tiny_data()
        two_sided = StateConstraint(
            np.full(N_TINY, -0.5), np.full(N_TINY, 0.5)
        )
        shift = ADMMSCShiftState(
            z=np.zeros(N_TINY), lam=np.zeros(N_TINY), beta=1.0
        )
        assert make_subproblem_objective(
            objective, weights, shift
        ).is_obj_hess_const

        from ocpde.solvers.alm.subproblem import ALMShiftState
        from ocpde.solvers.alm.subproblem import (
            make_subproblem_objective as alm_objective,
        )
        alm_shift = ALMShiftState(sigma=1.0, state_multiplier=np.zeros(N_TINY))
        assert not alm_objective(
            objective, two_sided, alm_shift, weights,
            num_control_dof=N_TINY,
        ).is_obj_hess_const

    def test_shift_is_read_live(self):
        _, _, shift, wrapped = self._wrapped()
        y = np.full(N_TINY, 0.3)
        u = np.zeros(N_TINY)
        before = wrapped.obj_grad_state(y, u).copy()
        shift.beta = 5.0
        shift.z = np.full(N_TINY, -1.0)
        assert not np.allclose(before, wrapped.obj_grad_state(y, u))

    def test_constant_base_hessian_is_probed_once(self):
        weights, base, shift, _ = self._wrapped()
        calls = {"n": 0}

        def counting_hess(y, u):
            calls["n"] += 1
            return base.obj_hess_state_state(y, u)

        counted = Objective(
            obj=base.obj,
            obj_grad_state=base.obj_grad_state,
            obj_grad_control=base.obj_grad_control,
            obj_hess_state_state=counting_hess,
            obj_hess_control_control=base.obj_hess_control_control,
            obj_hess_state_control=base.obj_hess_state_control,
            is_obj_hess_const=True,
        )
        wrapped = make_subproblem_objective(counted, weights, shift)
        for _ in range(4):
            wrapped.obj_hess_state_state(np.zeros(N_TINY), np.zeros(N_TINY))
        assert calls["n"] == 1

    def test_projection_ignores_the_metric_and_honours_bounds(self):
        problem = _tiny_linear()
        y = np.linspace(-1.0, 1.0, N_TINY)
        lam = np.linspace(0.5, -0.5, N_TINY)
        base = ADMMSC(problem, beta=2.0, verbose=False)
        scaled = ADMMSC(
            problem, beta=2.0, verbose=False,
            penalty_weights=7.0 * problem.pde.state_lump_diag,
        )
        np.testing.assert_allclose(
            base._update_z(y, lam), scaled._update_z(y, lam)
        )
        assert np.all(base._update_z(y, lam) <= UPPER_TINY + 1e-15)


# ---------------------------------------------------------------------------
class TestADMMSCElliptic:
    """FEM elliptic OCP with an upper state bound."""

    ALPHA = 1e-6
    UPPER = 0.1
    LEVEL = 3

    @classmethod
    def _solve(cls, level=None, **kwargs):
        problem, weights = _build_elliptic(
            cls.ALPHA, cls.UPPER, level or cls.LEVEL
        )
        options = dict(
            max_iter=200, rtol=1e-5, atol=1e-12, verbose=False,
            record_history=True,
        )
        options.update(kwargs)
        solver = ADMMSC(problem, **options)
        solver.solve()
        return solver, weights

    def test_converges_with_a_feasible_stationary_point(self):
        solver, _ = self._solve()
        assert solver.converged and solver.stop_reason == "converged"
        assert solver.iter.shape == (
            3 * solver.num_state_dof + solver.num_control_dof,
        )
        # No control box: the trailing multiplier block is identically zero.
        np.testing.assert_array_equal(
            solver.iter[2 * solver.num_state_dof + solver.num_control_dof:],
            np.zeros(solver.num_control_dof),
        )
        assert solver.lam_opt is None
        assert solver.last_kkt is None
        _assert_stationarity(solver)
        # y is feasible only asymptotically -- the violation is bounded by the
        # primal residual -- while z is feasible by construction.
        assert np.max(solver.y_opt - self.UPPER) < 1e-5
        assert np.max(solver.z_opt - self.UPPER) <= 0.0
        # The multiplier is supported where the bound is active.
        assert np.max(solver.state_multiplier_opt) > 1e-3

    def test_auto_beta_is_the_state_curvature_scale(self):
        problem, weights = _build_elliptic(self.ALPHA, self.UPPER, self.LEVEL)
        solver = ADMMSC(problem, verbose=False)
        # J_yy = M_lump and W = M_lump for the default penalty weights.
        assert solver.beta == pytest.approx(1.0, rel=1e-12)

    def test_merit_is_nonincreasing_at_fixed_beta(self):
        """``E_k`` decreases monotonically."""
        solver, _ = self._solve(beta=1.0, subproblem_tol=1e-12, max_iter=25,
                                rtol=0.0, atol=0.0)
        merit = [record.aux["merit_e"] for record in solver.history.records]
        assert len(merit) == 25
        for previous, current in zip(merit, merit[1:]):
            assert current <= previous * (1.0 + 1e-9) + 1e-14

    def test_iteration_count_grows_slowly_under_refinement(self):
        """One refinement must not multiply the outer count."""
        coarse, _ = self._solve(level=3)
        fine, _ = self._solve(level=4)
        assert coarse.converged and fine.converged
        assert fine.num_iters <= 2 * coarse.num_iters

    def test_agrees_with_alm_and_moreau_yosida(self):
        solver, weights = self._solve()
        problem, _ = _build_elliptic(self.ALPHA, self.UPPER, self.LEVEL)
        alm = ALM(problem, sigma="geometric",
                  sigma_update_param={"init": 1.0, "growth": 5.0},
                  max_iter=30, rtol=1e-8, atol=1e-12, verbose=False,
                  subproblem_solver_opts={"verbose": False})
        alm.solve()
        assert alm.converged

        problem_my, _ = _build_elliptic(self.ALPHA, self.UPPER, self.LEVEL)
        myosida = MoreauYosida(problem_my, [1e-2, 1e-4, 1e-6, 1e-8],
                                  verbose=False)
        my_iterate = myosida.solve()

        n_y, n_u = solver.num_state_dof, solver.num_control_dof
        norm = lambda v: _weighted_norm(weights, v)
        for reference in (alm.y_opt, my_iterate[:n_y]):
            assert norm(solver.y_opt - reference) / norm(reference) < 1e-3
        for reference in (alm.u_opt, my_iterate[n_y:n_y + n_u]):
            assert norm(solver.u_opt - reference) / norm(reference) < 1e-3
        assert (
            norm(solver.state_multiplier_opt - alm.state_multiplier_opt)
            / norm(alm.state_multiplier_opt) < 1e-3
        )

    def test_inactive_box_reproduces_the_unconstrained_optimum(self):
        """Large finite bounds: the box never binds and ``lam`` stays at zero."""
        problem, weights = _build_elliptic(self.ALPHA, 1e3, self.LEVEL)
        solver = ADMMSC(problem, max_iter=50, rtol=1e-12, atol=1e-14,
                        verbose=False)
        solver.solve()
        assert solver.converged
        assert np.max(np.abs(solver.state_multiplier_opt)) < 1e-10

        unconstrained = OCProblem(
            pde=problem.pde, obj=problem.obj, state_constraint=None
        )
        reference = CG(unconstrained, rtol=1e-12, atol=0.0, verbose=False)
        reference.solve()
        n_y = solver.num_state_dof
        assert (
            _weighted_norm(weights, solver.y_opt - reference.iter[:n_y])
            / _weighted_norm(weights, reference.iter[:n_y]) < 1e-8
        )

    def test_penalty_weight_scaling_only_rescales_the_multiplier(self):
        """Auto ``beta`` makes ``betaW``, ``lam/beta`` and ``beta(y-z)`` invariant."""
        problem, weights = _build_elliptic(self.ALPHA, self.UPPER, self.LEVEL)
        base = ADMMSC(problem, max_iter=15, rtol=0.0, atol=0.0, verbose=False)
        base.solve()
        problem_scaled, _ = _build_elliptic(self.ALPHA, self.UPPER, self.LEVEL)
        scaled = ADMMSC(problem_scaled, max_iter=15, rtol=0.0, atol=0.0,
                        verbose=False, penalty_weights=10.0 * weights)
        scaled.solve()
        # Exact in exact arithmetic; the inner Krylov solves see differently
        # scaled operands, hence the finite tolerance.  Compared in the norm:
        # an entrywise relative test would be dominated by the control's
        # smallest entries.
        norm = lambda v: _weighted_norm(weights, v)
        for scaled_block, base_block in (
            (scaled.y_opt, base.y_opt),
            (scaled.u_opt, base.u_opt),
            (scaled.z_opt, base.z_opt),
            (scaled.state_multiplier_opt, base.state_multiplier_opt / 10.0),
        ):
            assert norm(scaled_block - base_block) / norm(base_block) < 1e-8

    def test_preconditioner_is_exercised_without_a_direct_newton_solve(self):
        problem, _ = _build_elliptic(self.ALPHA, self.UPPER, self.LEVEL)
        solver = ADMMSC(problem, max_iter=5, rtol=0.0, atol=0.0, verbose=False)
        solver.solve()
        # One leading forward solve plus the inner solver's own work.
        assert solver.n_state_solves >= 1
        assert solver.n_adjoint_solves >= 1
        assert solver.total_pde_solves == (
            solver.n_state_solves + solver.n_adjoint_solves
            + solver.n_kkt_extra_solves
        )


# ---------------------------------------------------------------------------
class TestADMMSCInnerSolvers:
    """All four inner solvers reach the same optimum."""

    @pytest.mark.parametrize("name", ["cg", "gd", "ncg", "lbfgs"])
    def test_inner_solver_agreement(self, name):
        problem = _tiny_linear()
        weights = problem.pde.state_lump_diag
        reference = ADMMSC(problem, subproblem_solver="cg", max_iter=400,
                           rtol=1e-9, atol=1e-13, verbose=False)
        reference.solve()
        assert reference.converged

        solver = ADMMSC(
            problem, subproblem_solver=name, max_iter=400, rtol=1e-9,
            atol=1e-13, verbose=False,
            subproblem_solver_opts={"max_iter": 500},
        )
        solver.solve()
        assert solver.converged
        assert solver.subproblem_solver == name
        tol = 1e-10 if name == "cg" else 1e-6
        assert (
            _weighted_norm(weights, solver.y_opt - reference.y_opt)
            / _weighted_norm(weights, reference.y_opt) < tol
        )
        _assert_stationarity(solver)

    def test_default_inner_solver_follows_the_problem_structure(self):
        assert ADMMSC(_tiny_linear(), verbose=False).subproblem_solver == "cg"
        assert ADMMSC(_tiny_nonlinear(), verbose=False).subproblem_solver == "gd"


# ---------------------------------------------------------------------------
class TestADMMSCNonlinear:
    """The same class covers ``e(y, u) = 0``."""

    def test_semilinear_pde_converges(self):
        problem = _tiny_nonlinear()
        solver = ADMMSC(
            problem, subproblem_solver="lbfgs", max_iter=400, rtol=1e-8,
            atol=1e-12, verbose=False,
            subproblem_solver_opts={"max_iter": 500},
        )
        solver.solve()
        assert solver.converged
        _assert_stationarity(solver, atol_state=2e-8, atol_adjoint=2e-6)
        assert np.max(solver.y_opt - UPPER_TINY) < 1e-6


# ---------------------------------------------------------------------------
class TestADMMSCBeta:
    """Penalty parameter, adaptation rule, and validation."""

    def test_fixed_and_callable_rules(self):
        problem = _tiny_linear()
        assert ADMMSC(problem, beta=3.0, verbose=False).beta == 3.0

        seen = []

        def rule(beta, r_prim, r_dual, k):
            seen.append((beta, k))
            return beta * 1.5

        solver = ADMMSC(problem, beta=rule, max_iter=3, rtol=0.0, atol=0.0,
                        verbose=False)
        solver.solve()
        assert [k for _, k in seen] == [0, 1, 2]
        assert solver.beta == pytest.approx(1.0 * 1.5**3)

    def test_adaptive_rule_balances_the_residuals(self):
        problem = _tiny_linear()
        # mu = 1 makes every imbalance actionable, so the rule provably moves.
        solver = ADMMSC(
            problem, beta="adaptive",
            beta_update_param={"init": 1.0, "tau": 2.0, "mu": 1.0},
            max_iter=60, rtol=1e-8, atol=1e-12, verbose=False,
            record_history=True,
        )
        solver.solve()
        assert solver.converged
        assert len({record.aux["beta"] for record in solver.history.records}) > 1
        _assert_stationarity(solver)

    def test_balanced_residuals_leave_the_penalty_alone(self):
        solver = ADMMSC(
            _tiny_linear(), beta="adaptive",
            beta_update_param={"init": 1.0, "mu": 1e3},
            max_iter=20, rtol=0.0, atol=0.0, verbose=False,
        )
        solver.solve()
        assert solver.beta == 1.0

    def test_clamp_defaults_scale_with_the_curvature(self):
        """A rescaled objective must not push the auto init outside the clamps."""
        weights = np.linspace(0.75, 1.25, N_TINY)
        mass = sp.diags(weights).tocsr()
        objective = QuadObjective(
            state_terms=[StateQuadTerm(1e-9, mass, np.ones(N_TINY), weights)],
            control_terms=[ControlQuadTerm(ALPHA_TINY, mass, weights)],
        )
        pde = PDELinear(
            num_state_dof=N_TINY, lhs_mat=mass, control_ops=[mass],
            rhs_vec=np.zeros(N_TINY), state_lump_diag=weights,
            control_lump_diags=[weights], control_mass_mat=[mass],
        )
        problem = OCProblem(
            pde=pde, obj=objective,
            state_constraint=StateConstraint(
                np.full(N_TINY, -np.inf), np.full(N_TINY, UPPER_TINY)
            ),
        )
        solver = ADMMSC(problem, beta="adaptive", verbose=False)
        assert solver.beta == pytest.approx(1e-9, rel=1e-9)

    def test_validation(self):
        problem = _tiny_linear()
        with pytest.raises(ValueError, match="adaptive"):
            ADMMSC(problem, beta="geometric", verbose=False)
        with pytest.raises(ValueError, match="not accepted"):
            ADMMSC(problem, beta="adaptive",
                   beta_update_param={"growth": 2.0}, verbose=False)
        with pytest.raises(ValueError, match="tau"):
            ADMMSC(problem, beta="adaptive",
                   beta_update_param={"tau": 0.5}, verbose=False)
        with pytest.raises(ValueError, match="clamp interval"):
            ADMMSC(problem, beta="adaptive",
                   beta_update_param={"init": 1.0, "max": 0.5}, verbose=False)
        with pytest.warns(UserWarning, match="beta_update_param is ignored"):
            ADMMSC(problem, beta=1.0, beta_update_param={"tau": 2.0},
                   verbose=False)

    def test_invalid_beta_update_aborts(self):
        problem = _tiny_linear()
        solver = ADMMSC(problem, beta=lambda b, rp, rd, k: -1.0, max_iter=5,
                        rtol=0.0, atol=0.0, verbose=False)
        with pytest.warns(RuntimeWarning, match="invalid penalty"):
            solver.solve()
        assert solver.stop_reason == "invalid_beta_update"
        assert not solver.converged
        assert np.all(np.isfinite(solver.iter))


# ---------------------------------------------------------------------------
class TestADMMSCContract:
    """Iterate/output contract, diagnostics, guards, import boundary."""

    def test_iter_init_forms(self):
        problem = _tiny_linear()
        n_y, n_u = N_TINY, N_TINY
        reference = ADMMSC(problem, max_iter=6, rtol=0.0, atol=0.0,
                           verbose=False)
        reference.solve()

        # Dict form is the only one carrying the state multiplier.
        warm = ADMMSC(
            problem, verbose=False,
            iter_init={
                "y": reference.y_opt, "u": reference.u_opt,
                "p": reference.p_opt, "z": reference.z_opt,
                "state_multiplier": reference.state_multiplier_opt,
            },
        )
        np.testing.assert_allclose(warm._lam, reference.state_multiplier_opt)
        np.testing.assert_allclose(warm._z, reference.z_opt)

        # Flat forms follow the SolverResult layout.
        flat = ADMMSC(problem, verbose=False, iter_init=reference.iter)
        np.testing.assert_allclose(flat._u, reference.u_opt)
        np.testing.assert_allclose(flat._y, reference.y_opt)
        np.testing.assert_allclose(flat._lam, np.zeros(n_y))
        assert ADMMSC(
            problem, verbose=False, iter_init=reference.iter[:2 * n_y + n_u]
        )._u.shape == (n_u,)
        assert ADMMSC(
            problem, verbose=False, iter_init=reference.u_opt
        )._u.shape == (n_u,)

        with pytest.raises(ValueError, match="unknown keys"):
            ADMMSC(problem, verbose=False, iter_init={"lam": np.zeros(n_y)})
        with pytest.raises(ValueError, match="length"):
            ADMMSC(problem, verbose=False,
                   iter_init={"state_multiplier": np.zeros(3)})
        with pytest.raises(ValueError, match="iter_init array length"):
            ADMMSC(problem, verbose=False, iter_init=np.zeros(5))

        # The caller's arrays are copied, never aliased.
        u0 = np.ones(n_u)
        solver = ADMMSC(problem, verbose=False, iter_init={"u": u0})
        solver._u[0] = 99.0
        assert u0[0] == 1.0

    def test_solve_resumes_from_the_previous_iterate(self):
        problem = _tiny_linear()
        split = ADMMSC(problem, max_iter=5, rtol=0.0, atol=0.0, verbose=False)
        split.solve()
        split.max_iter = 7
        split.solve()
        whole = ADMMSC(problem, max_iter=12, rtol=0.0, atol=0.0, verbose=False)
        whole.solve()
        np.testing.assert_allclose(split.y_opt, whole.y_opt, rtol=1e-10)
        np.testing.assert_allclose(
            split.state_multiplier_opt, whole.state_multiplier_opt, rtol=1e-10
        )

    def test_residual_stop_solves_the_returned_adjoint_once(self):
        """The residual stop solves the returned ``p`` once, to the same bits."""
        residual = ADMMSC(_tiny_linear(), max_iter=6, rtol=0.0, atol=0.0,
                          verbose=False)
        residual.solve()
        with pytest.warns(UserWarning, match="r_c bottoms out"):
            gated = ADMMSC(_tiny_linear(), max_iter=6, rtol=0.0, atol=0.0,
                           stop_criterion="kkt", verbose=False)
        gated.solve()
        for attribute in ("y_opt", "u_opt", "p_opt", "z_opt",
                          "state_multiplier_opt"):
            np.testing.assert_array_equal(
                getattr(residual, attribute), getattr(gated, attribute)
            )
        assert gated.n_kkt_extra_solves == 2 * 6
        assert residual.n_kkt_extra_solves == 6 + 1

    def test_subproblem_tol_forms(self):
        problem = _tiny_linear()
        assert ADMMSC(problem, verbose=False).sigma == 1e-6
        assert ADMMSC(problem, subproblem_tol=1e-3, verbose=False).sigma == 1e-3
        schedule = ADMMSC(problem, subproblem_tol=lambda k: 0.1 / (k + 1),
                          max_iter=3, rtol=0.0, atol=0.0, verbose=False)
        assert schedule.sigma is None
        schedule.solve()
        assert schedule.sigma == pytest.approx(0.1 / 3)
        with pytest.raises(ValueError, match="subproblem_tol"):
            ADMMSC(problem, subproblem_tol=-1.0, verbose=False)
        with pytest.raises(ValueError, match="outer iteration 0"):
            ADMMSC(problem, subproblem_tol=lambda k: 0.0, max_iter=1,
                   verbose=False).solve()

    def test_penalty_weights_forms(self):
        problem = _tiny_linear()
        np.testing.assert_allclose(
            ADMMSC(problem, verbose=False).penalty_weights,
            problem.pde.state_lump_diag,
        )
        explicit = np.full(N_TINY, 0.25)
        np.testing.assert_allclose(
            ADMMSC(problem, penalty_weights=explicit,
                   verbose=False).penalty_weights,
            explicit,
        )
        with pytest.raises(ValueError, match="state_lump"):
            ADMMSC(problem, penalty_weights="lumped", verbose=False)
        with pytest.raises(ValueError, match="length"):
            ADMMSC(problem, penalty_weights=np.ones(3), verbose=False)
        with pytest.raises(ValueError, match="strictly positive"):
            ADMMSC(problem, penalty_weights=np.zeros(N_TINY), verbose=False)

    def test_string_options_accept_any_case(self):
        solver = ADMMSC(_tiny_linear(), beta="Adaptive", subproblem_solver="CG",
                        inner_product="Mass", penalty_weights="State_Lump",
                        stop_criterion="KKT", kkt_residual_mode="Hilbert",
                        verbose=False)
        assert solver.stop_criterion == "kkt"
        assert solver.kkt_residual_mode == "hilbert"
        assert solver.subproblem_solver == "cg"
        assert solver._outer_criterion is not None

    def test_nonfinite_subproblem_aborts_before_the_z_commit(self):
        problem = _tiny_linear()
        solver = ADMMSC(problem, max_iter=4, rtol=0.0, atol=0.0, verbose=False)
        original = solver._solve_u_subproblem
        calls = {"n": 0}

        def failing(*args, **kwargs):
            outcome = original(*args, **kwargs)
            calls["n"] += 1
            if calls["n"] == 2:
                outcome.u = np.full(N_TINY, np.nan)
            return outcome

        solver._solve_u_subproblem = failing
        with pytest.warns(RuntimeWarning, match="non-finite"):
            solver.solve()
        assert solver.stop_reason == "nonfinite_subproblem"
        assert not solver.converged
        assert solver.num_iters == 2
        assert np.all(np.isfinite(solver.iter))
        assert np.max(solver.z_opt - UPPER_TINY) <= 0.0
        # The aborted iteration's z was never committed, so the whole reported
        # state is exactly that of one clean iteration.
        clean = ADMMSC(problem, max_iter=1, rtol=0.0, atol=0.0, verbose=False)
        clean.solve()
        for attribute in ("y_opt", "u_opt", "p_opt", "z_opt",
                          "state_multiplier_opt"):
            np.testing.assert_allclose(
                getattr(solver, attribute), getattr(clean, attribute)
            )

    def test_history_schema(self):
        problem = _tiny_linear()
        solver = ADMMSC(problem, max_iter=6, rtol=0.0, atol=0.0, verbose=False,
                        record_history=True)
        solver.solve()
        records = solver.history.records
        assert len(records) == 6
        last = records[-1]
        assert last.merit == pytest.approx(last.aux["relative_residual"])
        assert last.aux["relative_residual"] == pytest.approx(
            max(last.aux["feasibility_relative"], last.aux["dual_relative"])
        )
        assert last.aux["merit_e"] == pytest.approx(
            last.aux["beta"] * last.aux["feasibility_wnorm"] ** 2
            + last.aux["dual_wnorm"] ** 2 / last.aux["beta"]
        )
        assert last.aux["j_augmented"] == pytest.approx(
            last.aux["j_base"] + last.aux["augmented_term"]
        )
        assert last.meta["subproblem_solver"] == "cg"
        assert solver.total_subproblem_iters == sum(
            int(r.aux["num_subproblem_iters"]) for r in records
        )
        assert solver.history.n_state_solves >= 1
        assert solver.history.stop_reason == "max_iter"
        json.dumps(solver.history.to_dict())
        for key in ("violation_linf", "n_active_lower", "n_active_upper"):
            assert key not in last.aux

    def test_history_is_opt_in(self):
        solver = ADMMSC(_tiny_linear(), max_iter=2, rtol=0.0, atol=0.0,
                        verbose=False)
        solver.solve()
        assert solver.history is None

    def test_metrics_are_floats_and_match_the_reported_residual(self):
        solver = ADMMSC(_tiny_linear(), max_iter=4, rtol=0.0, atol=0.0,
                        verbose=False)
        solver.solve()
        assert all(isinstance(v, float) for v in solver.metrics.values())
        assert solver.relative_residual == pytest.approx(
            solver.metrics["relative_residual"]
        )
        assert solver.metrics["primal_residual"] == pytest.approx(
            _weighted_norm(solver.penalty_weights, solver.y_opt - solver.z_opt)
        )

    def test_guards(self):
        with pytest.raises(ValueError, match="state_constraint"):
            ADMMSC(_tiny_linear(state_constraint=False), verbose=False)

        box = ControlConstraint(
            lower_bounds=[np.full(N_TINY, -1.0)],
            upper_bounds=[np.full(N_TINY, 1.0)],
        )
        with pytest.raises(ValueError, match="ALM"):
            ADMMSC(_tiny_linear(control_box=box), verbose=False)

        with pytest.raises(ValueError, match="subproblem_solver"):
            ADMMSC(_tiny_linear(), subproblem_solver="minres", verbose=False)
        with pytest.raises(ValueError, match="linear-quadratic"):
            ADMMSC(_tiny_nonlinear(), subproblem_solver="cg", verbose=False)

    def test_max_iter_warns_and_does_not_claim_convergence(self):
        solver = ADMMSC(_tiny_linear(), max_iter=1, rtol=1e-14, atol=0.0,
                        verbose=True)
        with pytest.warns(UserWarning, match="did not converge"):
            solver.solve()
        assert solver.stop_reason == "max_iter"
        assert not solver.converged

    def test_signature_omits_criteria_that_do_not_apply(self):
        parameters = inspect.signature(ADMMSC).parameters
        assert "clip_control" not in parameters
        assert not hasattr(ADMMSC, "kkt_residual")
        assert make_inner_solver.__module__.endswith(".subproblem")

    def test_import_boundary(self):
        """No spacetime dependency, and no coupling to the sibling solvers."""
        import ocpde.solvers.admm_sc.solver as solver_module
        import ocpde.solvers.admm_sc.subproblem as subproblem_module

        for module in (solver_module, subproblem_module):
            tree = ast.parse(inspect.getsource(module))
            names = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names += [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names.append(node.module or "")
            joined = " ".join(names)
            assert "spacetime" not in joined
            assert "alm" not in joined.split(".")
            assert not any(part.endswith("admm") for part in names)

    def test_subproblem_carries_no_constraint(self):
        solver = ADMMSC(_tiny_linear(), verbose=False)
        assert solver._u_subprob.state_constraint is None
        assert solver._u_subprob.control_constraint is None
        assert solver._u_subprob.pde is solver.problem.pde
