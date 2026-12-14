"""KKTStopCritSC{,Linear} and the drivers' ``stop_criterion="kkt"`` mode."""

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ocpde.preconditioners.base import Preconditioner
from ocpde.problems import (
    ControlQuadTerm,
    OCProblem,
    PDELinear,
    PDENonlinear,
    QuadObjective,
    StateConstraint,
    StateQuadTerm,
)
from ocpde.solvers.admm_sc import ADMMSC
from ocpde.solvers.alm import ALM
from ocpde.solvers.kkt_hilbert import (
    KKTStopCritSC,
    KKTStopCritSCLinear,
    make_state_kkt_criterion,
)
from ocpde.solvers.lavrentiev import Lavrentiev
from ocpde.solvers.moreau_yosida import MoreauYosida


N = 12
ALPHA = 1e-2
UPPER = 0.2


class ExactFactorPrecond(Preconditioner):
    """Sparse-LU of whatever matched factor it is handed (test double)."""

    def __init__(self, transpose: bool = False):
        self.transpose = bool(transpose)
        self._lu = None

    def set_matrix(self, matrix, *args, **kwargs):
        mat = sp.csc_matrix(matrix)
        if self.transpose:
            mat = mat.T.tocsc()
        self._lu = spla.splu(mat)

    def solve(self, rhs, *args, **kwargs):
        assert self._lu is not None
        return self._lu.solve(np.asarray(rhs).reshape(-1))


def _pieces():
    weights = np.linspace(0.75, 1.25, N)
    mass = sp.diags(weights).tocsr()
    laplace = sp.diags(
        [-np.ones(N - 1), 2.0 * np.ones(N), -np.ones(N - 1)], [-1, 0, 1]
    ).tocsr()
    state_op = (laplace + mass).tocsr()
    target = np.linspace(-0.5, 1.5, N)
    return weights, mass, state_op, target


def _problem(lower=-np.inf, upper=UPPER):
    weights, mass, state_op, target = _pieces()
    objective = QuadObjective(
        state_terms=[StateQuadTerm(1.0, mass, target, weights)],
        control_terms=[ControlQuadTerm(ALPHA, mass, weights)],
    )
    pde = PDELinear(
        num_state_dof=N,
        lhs_mat=state_op,
        control_ops=[mass],
        rhs_vec=np.zeros(N),
        state_lump_diag=weights,
        control_lump_diags=[weights],
        control_mass_mat=[mass],
        precond=ExactFactorPrecond(),
        adjoint_precond=ExactFactorPrecond(transpose=True),
    )
    problem = OCProblem(
        pde=pde,
        obj=objective,
        state_constraint=StateConstraint(
            np.full(N, lower), np.full(N, upper)
        ),
    )
    return problem, weights


def _diag_problem(default_solver="direct"):
    """Diagonal-operator twin of :func:`_problem` for the ADMMSC drivers."""
    weights = np.linspace(0.75, 1.25, N)
    mass = sp.diags(weights).tocsr()
    objective = QuadObjective(
        state_terms=[StateQuadTerm(1.0, mass, np.ones(N), weights)],
        control_terms=[ControlQuadTerm(ALPHA, mass, weights)],
    )
    pde = PDELinear(
        num_state_dof=N,
        lhs_mat=mass,
        control_ops=[mass],
        rhs_vec=np.zeros(N),
        state_lump_diag=weights,
        control_lump_diags=[weights],
        control_mass_mat=[mass],
        default_solver=default_solver,
    )
    return OCProblem(
        pde=pde,
        obj=objective,
        state_constraint=StateConstraint(
            np.full(N, -np.inf), np.full(N, UPPER)
        ),
    )


def _nonlinear_problem():
    """Semilinear ``y + y^3 = u`` twin, shared by the ALM and ADMMSC tests."""
    weights = np.linspace(0.75, 1.25, N)
    mass = sp.diags(weights).tocsr()
    objective = QuadObjective(
        state_terms=[StateQuadTerm(1.0, mass, np.ones(N), weights)],
        control_terms=[ControlQuadTerm(ALPHA, mass, weights)],
    )
    pde = PDENonlinear(
        num_state_dof=N,
        residual=lambda y, u: weights * (y + y**3 - u),
        jac_state=lambda y, u: sp.diags(weights * (1.0 + 3.0 * y**2)).tocsr(),
        jac_control=lambda y, u: [(-mass).tocsr()],
        control_block_sizes=[N],
        state_lump_diag=weights,
        control_lump_diags=[weights],
        control_mass_mat=[mass],
        hess_state_state=lambda y, u, p: sp.diags(6.0 * weights * y * p).tocsr(),
        hess_state_state_lump=lambda y, u, p: 6.0 * weights * y * p,
        linearized_state_precond=ExactFactorPrecond(),
    )
    return OCProblem(
        pde=pde,
        obj=objective,
        state_constraint=StateConstraint(
            np.full(N, -np.inf), np.full(N, UPPER)
        ),
    )


def _unconstrained_kkt_solution():
    """Direct solve of the unconstrained 3x3 KKT system (spsolve)."""
    weights, mass, state_op, target = _pieces()
    system = sp.bmat(
        [
            [mass, None, state_op.T],
            [None, ALPHA * mass, -mass.T],
            [state_op, -mass, None],
        ]
    ).tocsc()
    rhs = np.concatenate([mass @ target, np.zeros(N), np.zeros(N)])
    sol = spla.spsolve(system, rhs)
    return sol[:N], sol[N:2 * N], sol[2 * N:]


# ---------------------------------------------------------------------------
# Driver defaults
# ---------------------------------------------------------------------------
class TestDriverDefaults:
    def test_both_drivers_default_to_the_kkt_stop(self):
        problem, _ = _problem()
        my = MoreauYosida(problem, 1e-2, verbose=False)
        assert (my.rtol, my.atol, my.max_iter) == (1e-5, 0.0, 8)
        assert my.stop_criterion == "kkt"
        lav = Lavrentiev(problem, verbose=False)
        assert (lav.rtol, lav.atol, lav.max_iter) == (1e-5, 0.0, 8)
        assert lav.stop_criterion == "kkt"

    def test_default_run_certifies_or_reports(self):
        """Under the defaults a solve ends in a definite kkt outcome."""
        problem, _ = _problem()
        driver = Lavrentiev(problem, verbose=False)
        driver.solve()
        assert driver.stop_reason in ("kkt_converged", "kkt_not_reached")
        assert driver.converged == (driver.stop_reason == "kkt_converged")
        assert driver.outer_kkt is not None


# ---------------------------------------------------------------------------
# MoreauYosida driver
# ---------------------------------------------------------------------------
class TestMoreauYosidaStop:
    def test_path_mode_unchanged_and_reports_outer_kkt(self):
        problem, _ = _problem()
        driver = MoreauYosida(
            problem, [1e-2, 1e-4], rtol=1e-10, atol=1e-13, verbose=False,
            stop_criterion="path")
        driver.solve()
        assert driver.converged
        assert driver.stop_reason == "converged"
        assert len(driver.history) == 2              # never stops early
        assert isinstance(driver.relative_residual, float)
        assert "kkt_relative" in driver.metrics
        outer = [record.outer_kkt for record in driver.history]
        assert all(result is not None for result in outer)
        assert driver.outer_kkt is outer[-1]
        # The outer residual is O(eps): it must fall along the path.
        assert (outer[1].relative_residual
                < 0.5 * outer[0].relative_residual)

    def test_kkt_mode_stops_early(self):
        problem, _ = _problem()
        path = [10.0 ** -k for k in range(1, 10)]    # 1e-1 .. 1e-9
        driver = MoreauYosida(
            problem, path, rtol=1e-4, atol=1e-12, verbose=False,
            stop_criterion="kkt")
        driver.solve()
        assert driver.converged
        assert driver.stop_reason == "kkt_converged"
        assert len(driver.history) < len(path)
        assert driver.outer_kkt is not None and driver.outer_kkt.converged
        # Recovery makes the adjoint block vanish identically.
        assert driver.outer_kkt.r_y_norm == 0.0

    def test_native_mode_gates_on_the_penalty_gradient(self):
        problem, weights = _problem()
        driver = MoreauYosida(
            problem, [10.0 ** -k for k in range(1, 10)], rtol=1e-4,
            atol=1e-12, verbose=False, stop_criterion="native")
        driver.solve()
        assert driver.converged
        assert driver.stop_reason == "kkt_converged"
        by_hand = make_state_kkt_criterion("hilbert", problem, weights).evaluate(
            driver.y_opt, driver.u_opt, driver.p_opt,
            driver.regularized_problem.obj.multiplier_covector(driver.y_opt),
            driver.rtol, driver.atol)
        assert (by_hand.relative_residual
                == pytest.approx(driver.outer_kkt.relative_residual))
        assert by_hand.r_y_norm == pytest.approx(driver.outer_kkt.r_y_norm)

    def test_kkt_mode_reports_failure_honestly(self):
        problem, _ = _problem()
        driver = MoreauYosida(
            problem, 1e-1, rtol=1e-10, atol=1e-13, verbose=False,
            stop_criterion="kkt")
        driver.solve()
        assert not driver.converged
        assert driver.stop_reason == "kkt_not_reached"
        assert driver.history[-1].converged          # the stage itself is fine

    def test_invalid_stop_criterion_raises(self):
        problem, _ = _problem()
        with pytest.raises(ValueError, match="stop_criterion"):
            MoreauYosida(problem, 1e-2, stop_criterion="bogus")


# ---------------------------------------------------------------------------
# Lavrentiev driver
# ---------------------------------------------------------------------------
class TestLavrentievStop:
    def test_path_mode_unchanged_and_reports_outer_kkt(self):
        problem, _ = _problem()
        driver = Lavrentiev(
            problem, eps=(1e-2, 1e-3), rtol=1e-10, atol=1e-13, verbose=False,
            stop_criterion="path")
        driver.solve()
        assert driver.converged
        assert driver.stop_reason == "converged"
        # Headline stays the subproblem's mixed-KKT residual in path mode.
        assert driver.relative_residual <= driver.rtol
        assert driver.metrics["relative_residual"] == driver.relative_residual
        assert "kkt_relative" in driver.metrics
        assert driver.outer_kkt is not None

    def test_kkt_mode_stops_early(self):
        problem, _ = _problem()
        driver = Lavrentiev(
            problem, eps="geometric",
            eps_update_param={"init": 1e-2, "decay": 10.0, "min": 1e-10},
            max_iter=12, rtol=1e-4, atol=1e-12, verbose=False,
            stop_criterion="kkt")
        driver.solve()
        assert driver.converged
        assert driver.stop_reason == "kkt_converged"
        assert driver.eps > 1.5e-10                  # stopped above the floor
        assert driver.num_iters < 9
        assert driver.outer_kkt is not None and driver.outer_kkt.converged
        assert (driver.relative_residual
                == driver.outer_kkt.relative_residual)
        # Recovery makes the adjoint block vanish identically.
        assert driver.outer_kkt.r_y_norm == 0.0

    def test_native_mode_gates_on_the_mixed_multiplier(self):
        problem, weights = _problem()
        driver = Lavrentiev(
            problem, eps="geometric",
            eps_update_param={"init": 1e-2, "decay": 10.0, "min": 1e-10},
            max_iter=12, rtol=1e-4, atol=1e-12, verbose=False,
            stop_criterion="native")
        driver.solve()
        assert driver.converged
        assert driver.stop_reason == "kkt_converged"
        by_hand = make_state_kkt_criterion("hilbert", problem, weights).evaluate(
            driver.y_opt, driver.u_opt, driver.p_opt,
            driver.state_multiplier_covector_opt, driver.rtol, driver.atol)
        assert (by_hand.relative_residual
                == pytest.approx(driver.outer_kkt.relative_residual))
        assert by_hand.r_y_norm == pytest.approx(driver.outer_kkt.r_y_norm)

    def test_kkt_mode_reports_failure_honestly(self):
        problem, _ = _problem()
        driver = Lavrentiev(
            problem, eps=1e-1, rtol=1e-9, atol=1e-13, verbose=False,
            stop_criterion="kkt")
        driver.solve()
        assert not driver.converged
        assert driver.stop_reason == "kkt_not_reached"
        assert driver.last_backend.converged         # the stage itself is fine

    def test_invalid_stop_criterion_raises(self):
        problem, _ = _problem()
        with pytest.raises(ValueError, match="stop_criterion"):
            Lavrentiev(problem, eps=1e-2, stop_criterion="bogus")


# ---------------------------------------------------------------------------
# ALM driver
# ---------------------------------------------------------------------------
def _alm(problem, **kwargs):
    options = {
        "sigma": "geometric",
        "sigma_update_param": {"init": 1.0, "growth": 10.0},
        "max_iter": 12,
        "rtol": 1e-4,
        "atol": 1e-12,
        "verbose": False,
    }
    options.update(kwargs)
    return ALM(problem, **options)


class TestALMStop:
    def test_default_residual_mode_reports_no_outer_kkt(self):
        problem, _ = _problem()
        driver = _alm(problem)
        driver.solve()
        assert driver.stop_criterion == "residual"
        assert driver.converged
        assert driver.stop_reason == "converged"
        assert driver.outer_kkt is None
        assert "kkt_relative" not in driver.metrics

    def test_kkt_mode_stops_and_reports(self):
        problem, _ = _problem()
        driver = _alm(problem, stop_criterion="kkt")
        driver.solve()
        assert driver.converged
        assert driver.stop_reason == "kkt_converged"
        assert driver.outer_kkt is not None and driver.outer_kkt.converged
        assert (driver.relative_residual
                == driver.outer_kkt.relative_residual)
        assert "kkt_rel_comp" in driver.metrics
        # The clip-based dual update is sign-exact: with only an upper bound
        # the candidate covector carries no negative (orphan) mass.
        assert np.all(driver.state_multiplier_covector_opt >= 0.0)

    def test_kkt_mode_reports_failure_honestly(self):
        problem, _ = _problem()
        driver = _alm(problem, stop_criterion="kkt", max_iter=1,
                      rtol=1e-12, atol=0.0)
        driver.solve()
        assert not driver.converged
        assert driver.stop_reason == "max_iter"
        assert driver.outer_kkt is not None

    def test_both_mode_stops(self):
        problem, _ = _problem()
        driver = _alm(problem, stop_criterion="both")
        driver.solve()
        assert driver.converged
        assert driver.outer_kkt is not None
        # The label names whichever test certified the stop.
        assert driver.stop_reason == (
            "kkt_converged" if driver.outer_kkt.converged else "converged"
        )

    def test_nonlinear_kkt_mode_converges(self):
        driver = _alm(_nonlinear_problem(), stop_criterion="kkt")
        driver.solve()
        assert driver.converged
        assert driver.stop_reason == "kkt_converged"
        assert driver.outer_kkt is not None and driver.outer_kkt.converged

    def test_invalid_stop_criterion_raises(self):
        problem, _ = _problem()
        with pytest.raises(ValueError, match="stop_criterion"):
            _alm(problem, stop_criterion="bogus")


# ---------------------------------------------------------------------------
# ADMMSC driver
# ---------------------------------------------------------------------------
def _admm_sc(problem, **kwargs):
    options = {
        "max_iter": 400,
        "rtol": 1e-3,
        "atol": 1e-12,
        "verbose": False,
    }
    options.update(kwargs)
    return ADMMSC(problem, **options)


class TestADMMSCStop:
    def test_default_residual_mode_reports_no_outer_kkt(self):
        driver = _admm_sc(_diag_problem())
        driver.solve()
        assert driver.stop_criterion == "residual"
        assert driver.converged
        assert driver.outer_kkt is None
        assert "kkt_relative" not in driver.metrics

    def test_kkt_mode_stops_and_reports(self):
        driver = _admm_sc(_diag_problem(), stop_criterion="kkt")
        driver.solve()
        assert driver.converged
        assert driver.stop_reason == "kkt_converged"
        assert driver.outer_kkt is not None and driver.outer_kkt.converged
        assert driver.last_kkt is None
        assert (driver.relative_residual
                == driver.outer_kkt.relative_residual)
        assert "kkt_rel_comp" in driver.metrics

    def test_loose_subproblem_tol_warns(self):
        with pytest.warns(UserWarning, match="subproblem_tol"):
            _admm_sc(_diag_problem(), stop_criterion="kkt", rtol=1e-8)

    def test_kkt_gate_uses_the_recovered_multiplier(self):
        """The gate reads the recovered mu, so r_y vanishes."""
        driver = _admm_sc(_diag_problem(), stop_criterion="kkt", beta=10.0)
        driver.solve()
        assert driver.outer_kkt is not None
        assert driver.metrics["kkt_y"] == 0.0
        assert driver.state_multiplier_opt is not None

    def test_both_mode_stops(self):
        driver = _admm_sc(_diag_problem(), stop_criterion="both")
        driver.solve()
        assert driver.converged
        assert driver.outer_kkt is not None
        # The label names whichever test certified the stop.
        assert driver.stop_reason == (
            "kkt_converged" if driver.outer_kkt.converged else "converged"
        )

    def test_nonlinear_kkt_mode_converges(self):
        driver = _admm_sc(_nonlinear_problem(), stop_criterion="kkt")
        driver.solve()
        assert driver.converged
        assert driver.stop_reason == "kkt_converged"
        assert driver.outer_kkt is not None and driver.outer_kkt.converged
        assert driver.last_kkt is None

    def test_invalid_stop_criterion_raises(self):
        with pytest.raises(ValueError, match="stop_criterion"):
            _admm_sc(_diag_problem(), stop_criterion="bogus")


# ---------------------------------------------------------------------------
# kkt_hilbert's state-constrained criterion pair
# ---------------------------------------------------------------------------
class TestStateBoxCriteriaPair:
    """``KKTStopCritSC{,Linear}`` in :mod:`ocpde.solvers.kkt_hilbert`."""

    def test_factory_selects_like_make_kkt_criterion(self):
        problem, weights = _problem()
        assert isinstance(
            make_state_kkt_criterion("hilbert", problem, weights),
            KKTStopCritSC,
        )
        assert isinstance(
            make_state_kkt_criterion("linear", problem, weights),
            KKTStopCritSCLinear,
        )
        with pytest.raises(ValueError, match="mode"):
            make_state_kkt_criterion("native", problem, weights)

    def test_linear_inherits_the_linear_references(self):
        problem, weights = _problem(upper=1e3)      # bound inactive
        y, u, p = _unconstrained_kkt_solution()
        hilbert = KKTStopCritSC(problem, weights).evaluate(
            y, u, p, np.zeros(N), 1e-8, 0.0)
        linear = KKTStopCritSCLinear(problem, weights).evaluate(
            y, u, p, np.zeros(N), 1e-8, 0.0)
        assert hilbert.ref_p == 1.0
        assert linear.ref_p > 1.0          # ||Ky|| + ||Mu|| + ||f||
        assert hilbert.converged and linear.converged

    def test_linear_rejects_a_nonlinear_pde(self):
        weights = np.linspace(0.75, 1.25, N)
        with pytest.raises(ValueError, match="linear PDEs only"):
            KKTStopCritSCLinear(_nonlinear_problem(), weights)

    def test_missing_state_constraint_and_bad_weights_raise(self):
        problem, weights = _problem()
        unconstrained = OCProblem(
            pde=problem.pde, obj=problem.obj, state_constraint=None)
        with pytest.raises(ValueError, match="state_constraint"):
            KKTStopCritSC(unconstrained, weights)
        with pytest.raises(ValueError, match="strictly positive"):
            KKTStopCritSC(problem, np.zeros(N))

    def test_recovered_candidate_zeroes_r_y_in_both_classes(self):
        problem, weights = _problem()
        rng = np.random.default_rng(21)
        y, u, p = rng.standard_normal((3, N))
        for criterion in (
            KKTStopCritSC(problem, weights),
            KKTStopCritSCLinear(problem, weights),
        ):
            assert criterion.evaluate(y, u, p, None, 1e-8, 0.0).r_y_norm == 0.0

    def test_mass_scale_forks_between_the_two_classes(self):
        problem, weights = _problem()
        rng = np.random.default_rng(23)
        y, u, p = rng.standard_normal((3, N))
        obj, pde = problem.obj, problem.pde
        j_y = np.asarray(obj.obj_grad_state(y, u))
        k_t_p = pde.adjoint_lhs_mat @ p
        jy00 = np.asarray(obj.obj_grad_state(np.zeros(N), np.zeros(N)))
        a_y = np.asarray(obj.obj_grad_state(y, np.zeros(N))) - jy00
        b_u = np.asarray(obj.obj_grad_state(np.zeros(N), u)) - jy00

        def tv(v):
            return np.sum(np.abs(v))

        y_sup = np.max(np.abs(y))
        hilbert = KKTStopCritSC(problem, weights).evaluate(
            y, u, p, None, 1e-8, 0.0)
        linear = KKTStopCritSCLinear(problem, weights).evaluate(
            y, u, p, None, 1e-8, 0.0)
        assert hilbert.ref_comp == pytest.approx(
            (tv(j_y) + tv(k_t_p)) * y_sup)
        assert hilbert.ref_dual == pytest.approx(tv(j_y) + tv(k_t_p))
        assert linear.ref_comp == pytest.approx(
            (tv(jy00) + tv(a_y) + tv(b_u) + tv(k_t_p)) * y_sup)
        assert linear.ref_dual == pytest.approx(
            tv(jy00) + tv(a_y) + tv(b_u) + tv(k_t_p))
        # Same pairing and dual mass, only the references differ.
        assert linear.r_comp_norm == pytest.approx(hilbert.r_comp_norm)
        assert linear.r_dual_norm == pytest.approx(hilbert.r_dual_norm)

    def test_non_affine_objective_falls_back_to_the_two_term_form(self):
        problem, weights = _problem()
        problem.obj.is_obj_hess_const = False
        rng = np.random.default_rng(29)
        y, u, p = rng.standard_normal((3, N))
        linear = KKTStopCritSCLinear(problem, weights).evaluate(
            y, u, p, None, 1e-8, 0.0)
        hilbert = KKTStopCritSC(problem, weights).evaluate(
            y, u, p, None, 1e-8, 0.0)
        assert linear.ref_comp == pytest.approx(hilbert.ref_comp)

    def test_supplied_candidate_scales_by_its_own_mass(self):
        problem, weights = _problem(upper=1.0)
        y = np.full(N, 0.5)
        mu = np.zeros(N)
        mu[3] = 2.0
        for criterion in (
            KKTStopCritSC(problem, weights),
            KKTStopCritSCLinear(problem, weights),
        ):
            result = criterion.evaluate(
                y, np.zeros(N), np.zeros(N), mu, 1e-8, 0.0)
            assert result.ref_comp == pytest.approx(2.0 * 0.5)
            assert result.r_comp_norm == pytest.approx(2.0 * 0.5)
            assert result.ref_dual == pytest.approx(2.0)
            assert result.r_dual_norm == 0.0

    def test_comp_pairing_and_dual_mass_split(self):
        """Finite-bound mass pairs with its slack; absent-bound mass is r_dual."""
        problem, weights = _problem(upper=1.0)       # upper-only box
        criterion = KKTStopCritSC(problem, weights)
        y = np.full(N, 0.5)                          # strictly feasible
        mu = np.zeros(N)
        mu[3] = 2.0        # positive: pairs with the (finite) upper bound
        mu[5] = -1.5       # negative: points at the absent lower bound
        result = criterion.evaluate(y, np.zeros(N), np.zeros(N), mu, 1e-8, 0.0)
        assert result.r_comp_norm == pytest.approx(2.0 * 0.5)   # mass * slack
        assert result.ref_comp == pytest.approx(3.5 * 0.5)      # TV * ||y||_inf
        assert result.r_dual_norm == pytest.approx(1.5)
        assert result.ref_dual == pytest.approx(3.5)
        assert result.r_feas_norm == 0.0
        assert not result.converged

    def test_wholly_dual_infeasible_multiplier_saturates(self):
        problem, weights = _problem(upper=1.0)
        criterion = KKTStopCritSC(problem, weights)
        y = np.full(N, 0.5)
        mu = np.zeros(N)
        mu[7] = -3.0       # all mass points at the absent lower bound
        result = criterion.evaluate(y, np.zeros(N), np.zeros(N), mu, 1e-8, 0.0)
        assert result.relres_dual == pytest.approx(1.0)
        assert result.r_comp_norm == 0.0
        assert not result.converged

    def test_feasibility_is_the_sup_norm_violation(self):
        problem, weights = _problem(upper=UPPER)
        criterion = KKTStopCritSC(problem, weights)
        y = np.linspace(0.0, 0.5, N)                 # max violation 0.5 - 0.2
        result = criterion.evaluate(
            y, np.zeros(N), np.zeros(N), np.zeros(N), 1e-8, 0.0)
        assert result.r_feas_norm == pytest.approx(0.5 - UPPER)
        assert result.ref_feas == pytest.approx(0.5)  # ||y||_inf

    def test_nonlinear_pde_uses_the_two_term_mass_scale(self):
        problem = _nonlinear_problem()
        weights = np.linspace(0.75, 1.25, N)
        rng = np.random.default_rng(31)
        y, u, p = rng.standard_normal((3, N))
        result = KKTStopCritSC(problem, weights).evaluate(
            y, u, p, None, 1e-8, 0.0)
        j_y = np.asarray(problem.obj.obj_grad_state(y, u))
        e_yt_p = np.asarray(problem.pde.apply_jac_state_T(y, u, p))
        assert result.ref_comp == pytest.approx(
            (np.sum(np.abs(j_y)) + np.sum(np.abs(e_yt_p)))
            * np.max(np.abs(y)))

    def test_result_contract(self):
        problem, weights = _problem(upper=1e3)      # bound inactive
        y, u, p = _unconstrained_kkt_solution()
        criterion = KKTStopCritSC(problem, weights)
        result = criterion.evaluate(y, u, p, np.zeros(N), 1e-8, 0.0)
        assert result.converged
        assert result.relative_residual < 1e-8
        assert result.residual == max(
            result.r_y_norm, result.r_p_norm, result.r_c_norm,
            result.r_feas_norm, result.r_comp_norm, result.r_dual_norm)
        for suffix in ("y", "p", "c", "feas", "comp", "dual"):
            assert f"kkt_rel_{suffix}" in result.metrics
        assert all(isinstance(v, float) for v in result.metrics.values())
        assert criterion.is_converged(y, u, p, np.zeros(N), 1e-8, 0.0)

    def test_all_blocks_gate_at_the_single_rtol(self):
        problem, weights = _problem(upper=1.0)
        y = np.full(N, 0.5)
        mu = np.zeros(N)
        mu[3] = 2.0
        result = KKTStopCritSC(problem, weights).evaluate(
            y, np.zeros(N), np.zeros(N), mu, 1e-2, 0.0)
        assert result.tol_comp == pytest.approx(1e-2 * result.ref_comp)
        assert result.tol_dual == pytest.approx(1e-2 * result.ref_dual)


class TestDriversSelectTheCriterion:
    """All four state drivers judge the criterion via ``kkt_residual_mode``."""

    def _drivers(self, problem, **kwargs):
        return (
            MoreauYosida(problem, 1e-2, verbose=False, **kwargs),
            Lavrentiev(problem, verbose=False, **kwargs),
            _alm(problem, stop_criterion="kkt", **kwargs),
            _admm_sc(problem, stop_criterion="kkt", **kwargs),
        )

    def test_default_mode_builds_the_general_criterion(self):
        problem, _ = _problem()
        for driver in self._drivers(problem):
            assert driver.kkt_residual_mode == "hilbert"
        for driver in (Lavrentiev(problem, verbose=False),
                       _alm(problem, stop_criterion="kkt"),
                       _admm_sc(_diag_problem(), stop_criterion="kkt")):
            assert isinstance(
                driver._outer_criterion, KKTStopCritSC)
            assert not isinstance(
                driver._outer_criterion, KKTStopCritSCLinear)

    def test_linear_mode_builds_the_linear_criterion(self):
        problem, _ = _problem()
        for driver in (Lavrentiev(problem, verbose=False,
                                  kkt_residual_mode="linear"),
                       _alm(problem, stop_criterion="kkt",
                            kkt_residual_mode="linear"),
                       _admm_sc(_diag_problem(), stop_criterion="kkt",
                                kkt_residual_mode="linear")):
            assert isinstance(
                driver._outer_criterion, KKTStopCritSCLinear)

    def test_moreau_yosida_selects_on_its_shared_mode(self):
        problem, _ = _problem()
        for mode, expected in (
            ("hilbert", KKTStopCritSC),
            ("native", KKTStopCritSC),   # no state analogue
            ("linear", KKTStopCritSCLinear),
        ):
            driver = MoreauYosida(
                problem, 1e-2, verbose=False, kkt_residual_mode=mode)
            driver.solve()
            assert isinstance(driver._outer_criterion, expected), mode

    def test_linear_mode_rejected_on_a_nonlinear_pde(self):
        problem = _nonlinear_problem()
        with pytest.raises(ValueError, match="linear PDEs only"):
            _alm(problem, stop_criterion="kkt", kkt_residual_mode="linear")
        with pytest.raises(ValueError, match="linear PDEs only"):
            _admm_sc(problem, stop_criterion="kkt",
                     kkt_residual_mode="linear")

    def test_unknown_mode_is_rejected(self):
        problem, _ = _problem()
        with pytest.raises(ValueError, match="mode"):
            _alm(problem, stop_criterion="kkt", kkt_residual_mode="bogus")
        with pytest.raises(ValueError, match="mode"):
            _admm_sc(_diag_problem(), stop_criterion="kkt",
                     kkt_residual_mode="bogus")

    def test_residual_mode_builds_no_criterion(self):
        driver = _admm_sc(_diag_problem())
        assert driver.stop_criterion == "residual"
        assert driver._outer_criterion is None

    def test_linear_mode_runs_end_to_end(self):
        driver = _admm_sc(_diag_problem(), stop_criterion="kkt",
                          kkt_residual_mode="linear")
        driver.solve()
        assert driver.converged
        assert driver.outer_kkt is not None and driver.outer_kkt.converged
