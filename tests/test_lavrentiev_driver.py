"""Driver contract, eps schedules and guards for the Lavrentiev continuation."""

import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ocpde.preconditioners.base import Preconditioner
from ocpde.problems import (
    ControlConstraint,
    ControlQuadTerm,
    OCProblem,
    PDELinear,
    QuadObjective,
    StateConstraint,
    StateQuadTerm,
)
from ocpde.solvers.lavrentiev import Lavrentiev
from ocpde.solvers.lavrentiev.solver import DEFAULT_EPS_INIT
from ocpde.solvers.lavrentiev.subproblem import default_gmres_sigma


N = 12
ALPHA = 1e-2
UPPER = 0.2


class ExactFactorPrecond(Preconditioner):
    """Sparse-LU of whatever matched factor it is handed (test double)."""

    def __init__(self, transpose: bool = False):
        self.set_calls = 0
        self.solve_calls = 0
        self.transpose = bool(transpose)
        self._lu = None

    def set_matrix(self, matrix, *args, **kwargs):
        mat = sp.csc_matrix(matrix)
        if self.transpose:
            mat = mat.T.tocsc()
        self._lu = spla.splu(mat)
        self.set_calls += 1

    def solve(self, rhs, *args, **kwargs):
        assert self._lu is not None
        self.solve_calls += 1
        return self._lu.solve(np.asarray(rhs).reshape(-1))


def _problem(precond=True, control_box=False, lower=-np.inf, upper=UPPER):
    weights = np.linspace(0.75, 1.25, N)
    mass = sp.diags(weights).tocsr()
    laplace = sp.diags(
        [-np.ones(N - 1), 2.0 * np.ones(N), -np.ones(N - 1)], [-1, 0, 1]
    ).tocsr()
    state_op = (laplace + mass).tocsr()
    target = np.linspace(-0.5, 1.5, N)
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
        precond=ExactFactorPrecond() if precond else None,
        adjoint_precond=(
            ExactFactorPrecond(transpose=True) if precond else None
        ),
    )
    problem = OCProblem(
        pde=pde,
        obj=objective,
        control_constraint=(
            ControlConstraint([np.full(N, -1.0)], [np.full(N, 1.0)])
            if control_box else None
        ),
        state_constraint=StateConstraint(
            np.full(N, lower), np.full(N, upper)
        ),
    )
    return problem, weights


def _driver(**kwargs):
    problem, weights = _problem()
    options = {
        "rtol": 1e-10,
        "atol": 1e-13,
        "verbose": False,
        "record_history": True,
        # These tests exercise the schedule/path semantics.
        "stop_criterion": "path",
    }
    options.update(kwargs)
    return Lavrentiev(problem, **options), problem, weights


class TestSchedules:
    def test_fixed_eps_runs_exactly_one_stage(self):
        driver, _, _ = _driver(eps=1e-2)
        driver.solve()
        assert driver.converged
        assert driver.num_iters == 1
        assert driver.stop_reason == "converged"
        assert driver.eps == pytest.approx(1e-2)

    def test_geometric_rule_walks_down_to_the_floor(self):
        driver, _, _ = _driver(
            eps="geometric",
            eps_update_param={"init": 1e-2, "decay": 10.0, "min": 1e-5},
            max_iter=10,
        )
        driver.solve()
        assert driver.converged
        assert driver.num_iters == 4          # 1e-2, 1e-3, 1e-4, 1e-5
        recorded = [record.aux["eps"] for record in driver.history.records]
        np.testing.assert_allclose(recorded, [1e-2, 1e-3, 1e-4, 1e-5])
        assert driver.eps == pytest.approx(1e-5)

    def test_explicit_sequence_is_followed(self):
        path = (5e-2, 7e-3, 4e-4)
        driver, _, _ = _driver(eps=path, max_iter=10)
        driver.solve()
        assert driver.converged
        recorded = [record.aux["eps"] for record in driver.history.records]
        np.testing.assert_allclose(recorded, path)

    def test_sequence_must_be_strictly_decreasing(self):
        problem, _ = _problem()
        with pytest.raises(ValueError, match="strictly decreasing"):
            Lavrentiev(problem, eps=(1e-3, 1e-2))

    def test_callable_rule_drives_the_schedule(self):
        seen = []

        def rule(eps, violation, residual, stage):
            seen.append((eps, stage))
            assert np.isfinite(violation) and np.isfinite(residual)
            return eps if stage >= 1 else eps / 100.0

        driver, _, _ = _driver(eps=rule, max_iter=10)
        driver.solve()
        assert [stage for _, stage in seen] == [0, 1]
        assert seen[0][0] == pytest.approx(DEFAULT_EPS_INIT)
        assert seen[1][0] == pytest.approx(DEFAULT_EPS_INIT / 100.0)
        assert driver.num_iters == 2
        assert driver.converged

    def test_invalid_eps_update_stops_and_warns(self):
        driver, _, _ = _driver(eps=lambda e, v, r, k: -1.0, max_iter=5)
        with pytest.warns(RuntimeWarning, match="invalid"):
            driver.solve()
        assert driver.stop_reason == "invalid_eps_update"
        assert not driver.converged
        assert driver.num_iters == 1

    def test_max_iter_caps_an_unfinished_path(self):
        driver, _, _ = _driver(
            eps="geometric",
            eps_update_param={"init": 1e-1, "decay": 10.0, "min": 1e-8},
            max_iter=2,
        )
        driver.solve()
        assert driver.num_iters == 2
        assert driver.stop_reason == "max_iter"
        assert not driver.converged

    def test_eps_update_param_is_ignored_outside_the_builtin_rule(self):
        problem, _ = _problem()
        with pytest.warns(UserWarning, match="eps_update_param is ignored"):
            Lavrentiev(problem, eps=1e-2, eps_update_param={"init": 1e-3})

    def test_geometric_parameter_validation(self):
        problem, _ = _problem()
        with pytest.raises(ValueError, match="decay"):
            Lavrentiev(problem, eps="geometric",
                       eps_update_param={"decay": 0.5})
        with pytest.raises(ValueError, match="at most"):
            Lavrentiev(problem, eps="geometric",
                       eps_update_param={"init": 1e-6, "min": 1e-3})
        with pytest.raises(ValueError, match="not accepted"):
            Lavrentiev(problem, eps="geometric",
                       eps_update_param={"growth": 2.0})


class TestResultContract:
    def test_output_layout_and_state_multiplier(self):
        driver, problem, weights = _driver(eps=1e-2)
        solution = driver.solve()
        assert solution.shape == (4 * N,)
        y, u, p, lam = (
            solution[:N], solution[N:2 * N],
            solution[2 * N:3 * N], solution[3 * N:],
        )
        # The trailing block is the *control*-box multiplier: identically zero.
        np.testing.assert_allclose(lam, np.zeros(N))
        np.testing.assert_allclose(driver.lam_opt, np.zeros(N))
        np.testing.assert_allclose(driver.y_opt, y)
        np.testing.assert_allclose(driver.u_opt, u)
        np.testing.assert_allclose(driver.p_opt, p)
        assert driver.state_multiplier_opt.shape == (N,)
        np.testing.assert_allclose(
            driver.state_multiplier_covector_opt,
            weights * driver.state_multiplier_opt,
        )
        # Sign convention: J_y + E_y^T p + W sigma = 0.
        residual = (
            problem.obj.obj_grad_state(y, u)
            + problem.pde.adjoint_lhs_mat @ p
            + driver.state_multiplier_covector_opt
        )
        assert np.max(np.abs(residual)) < 1e-8

    def test_reported_scalars(self):
        driver, _, _ = _driver(eps=(1e-2, 1e-3))
        driver.solve()
        assert driver.converged is True
        assert driver.stop_reason == "converged"
        assert driver.last_iter == 1
        assert driver.total_subproblem_iters >= 2
        assert driver.last_backend is not None
        assert isinstance(driver.relative_residual, float)
        assert driver.relative_residual <= driver.rtol
        assert driver.metrics["eps"] == pytest.approx(1e-3)
        assert driver.metrics["relative_residual"] == driver.relative_residual

    def test_violation_is_reported_and_scales_with_eps(self):
        """The true box violation is O(eps) and never gates convergence."""
        problem, _ = _problem(lower=0.5, upper=np.inf)
        violations = {}
        for eps in (1e-2, 1e-3):
            driver = Lavrentiev(
                problem, eps=eps, rtol=1e-10, atol=1e-13, verbose=False,
                stop_criterion="path",
            )
            driver.solve()
            assert driver.converged                      # despite a violation
            violations[eps] = driver.metrics["kkt_rel_feas"]
        assert violations[1e-2] > 1e-4                   # nonzero
        assert violations[1e-3] < 0.25 * violations[1e-2]

    def test_violation_can_vanish_when_the_control_sign_helps(self):
        """``y = q - eps*u`` is strictly feasible where the control pushes in."""
        driver, _, _ = _driver(eps=1e-2)
        driver.solve()
        assert driver.converged
        assert driver.metrics["kkt_rel_feas"] == 0.0

    def test_history_records_one_entry_per_stage(self):
        driver, _, _ = _driver(eps=(1e-2, 1e-3, 1e-4))
        driver.solve()
        records = driver.history.records
        assert len(records) == 3
        assert [record.iter for record in records] == [0, 1, 2]
        for record in records:
            assert record.merit == record.aux["relative_residual"]
            assert {
                "eps", "num_subproblem_iters", "num_active",
                "kkt_rel_feas", "kkt_feas",
            } <= set(record.aux)
            assert record.meta["finite"]
        assert records[-1].meta["terminal"]
        assert driver.history.stop_reason == "converged"

    def test_warm_start_carries_across_stages(self):
        cold = Lavrentiev(
            _problem()[0], eps=1e-4, rtol=1e-10, atol=1e-13, verbose=False,
            stop_criterion="path",
        )
        cold.solve()
        warm = Lavrentiev(
            _problem()[0], eps=(1e-2, 1e-3, 1e-4), max_iter=5,
            rtol=1e-10, atol=1e-13, verbose=False, record_history=True,
            stop_criterion="path",
        )
        warm.solve()
        assert cold.converged and warm.converged
        np.testing.assert_allclose(warm.u_opt, cold.u_opt, atol=1e-8)
        labels = [
            record.meta["warm_start"] for record in warm.history.records
        ]
        assert labels == ["cold", "previous_stage", "previous_stage"]

    def test_outer_iter_init_seeds_the_first_stage(self):
        reference = Lavrentiev(
            _problem()[0], eps=1e-3, rtol=1e-10, atol=1e-13, verbose=False,
            stop_criterion="path",
        )
        reference.solve()
        seeded = Lavrentiev(
            _problem()[0], eps=1e-3, rtol=1e-10, atol=1e-13, verbose=False,
            record_history=True, stop_criterion="path",
            iter_init={
                "y": reference.y_opt, "u": reference.u_opt,
                "p": reference.p_opt,
                "state_multiplier": reference.state_multiplier_opt,
            },
        )
        seeded.solve()
        assert seeded.converged
        assert seeded.total_subproblem_iters < reference.total_subproblem_iters
        assert seeded.history.records[0].meta["warm_start"] == "outer_iter"
        np.testing.assert_allclose(
            seeded.u_opt, reference.u_opt, atol=1e-8
        )

    def test_flat_iter_init_array_matches_the_dict_form(self):
        problem, _ = _problem()
        seed = np.random.default_rng(0).standard_normal(4 * N)
        by_array = Lavrentiev(problem, eps=1e-2, iter_init=seed, verbose=False)
        by_dict = Lavrentiev(
            problem, eps=1e-2, verbose=False,
            iter_init={
                "y": seed[:N], "u": seed[N:2 * N], "p": seed[2 * N:3 * N],
                "state_multiplier": seed[3 * N:],
            },
        )
        for key in ("y", "u", "p", "state_multiplier"):
            np.testing.assert_allclose(
                by_array.iter_init[key], by_dict.iter_init[key]
            )


class TestGuards:
    def test_state_constraint_required_and_control_box_rejected(self):
        problem, _ = _problem(control_box=True)
        with pytest.raises(ValueError, match="control_constraint"):
            Lavrentiev(problem, eps=1e-2)

    def test_spatial_preconditioner_is_required(self):
        problem, _ = _problem(precond=False)
        with pytest.raises(ValueError, match="pde.precond"):
            Lavrentiev(problem, eps=1e-2)

    @pytest.mark.parametrize(
        "reserved", ["problem", "eps", "iter_init", "penalty_weights"]
    )
    def test_driver_controlled_options_are_rejected(self, reserved):
        problem, _ = _problem()
        with pytest.raises(ValueError, match=reserved):
            Lavrentiev(
                problem, eps=1e-2, subproblem_solver_opts={reserved: None}
            )

    def test_inner_forcing_term_is_scheduled_with_eps(self):
        assert default_gmres_sigma(1.0) == pytest.approx(1e-6)      # capped
        assert default_gmres_sigma(1e-3) == pytest.approx(1e-8)
        assert default_gmres_sigma(1e-9) == pytest.approx(1e-10)    # floored
        driver, _, _ = _driver(eps=(1e-2, 1e-4))
        driver.solve()
        assert driver.last_backend.gmres_sigma == pytest.approx(1e-9)

    def test_explicit_gmres_sigma_overrides_the_schedule(self):
        driver, _, _ = _driver(
            eps=1e-4, subproblem_solver_opts={"gmres_sigma": 1e-7}
        )
        driver.solve()
        assert driver.last_backend.gmres_sigma == pytest.approx(1e-7)

    def test_subproblem_opts_reach_the_backend(self):
        driver, _, _ = _driver(
            eps=1e-2,
            subproblem_solver_opts={
                "prox_param": 2.5, "kkt_residual_mode": "hilbert",
            },
        )
        driver.solve()
        assert driver.last_backend.prox_param == pytest.approx(2.5)
        assert driver.last_backend.kkt_residual_mode == "hilbert"

    def test_unconverged_stage_warns_but_returns_a_finite_iterate(self):
        driver, _, _ = _driver(
            eps=1e-3, subproblem_solver_opts={"max_iter": 1}
        )
        with pytest.warns(RuntimeWarning, match="did not converge"):
            solution = driver.solve()
        assert not driver.converged
        assert driver.stop_reason == "subproblem_not_converged"
        assert np.all(np.isfinite(solution))

    def test_no_warning_on_a_clean_path(self):
        driver, _, _ = _driver(eps=(1e-2, 1e-3))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            driver.solve()
        assert driver.converged
