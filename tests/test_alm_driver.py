"""Driver, dispatch, preconditioning, and failure-policy tests for ALM."""

import ast
import inspect
import json
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from ocpde.preconditioners.base import Preconditioner
from ocpde.problems import (
    ControlConstraint,
    ControlQuadTerm,
    OCProblem,
    PDELinear,
    PDENonlinear,
    QuadObjective,
    StateConstraint,
    StateQuadTerm,
)
from ocpde.solvers.alm import ALM
from ocpde.solvers.alm.subproblem import make_inner_solver


N = 12
BETA = 1e-2
UPPER = 0.2


def _construct_inner_solver(driver, iter_init, stage_index):
    return make_inner_solver(
        driver.subproblem_solver,
        driver.augmented_problem,
        iter_init,
        stage_index=stage_index,
        opts=driver.subproblem_solver_opts,
    )


def _replace_inner_solver_factory(monkeypatch, driver, factory):
    def replacement(name, problem, iter_init, *, stage_index, opts,
                    callbacks=()):
        assert name == driver.subproblem_solver
        assert problem is driver.augmented_problem
        assert opts is driver.subproblem_solver_opts
        return factory(iter_init, stage_index)

    monkeypatch.setattr(
        "ocpde.solvers.alm.solver.make_inner_solver",
        replacement,
    )


class CountingDiagonalPrecond(Preconditioner):
    """Exact for the diagonal test factors, without any factorization."""

    def __init__(self):
        self.set_calls = 0
        self.solve_calls = 0
        self.diagonal = None

    def set_matrix(self, matrix, *args, **kwargs):
        matrix = sp.csr_matrix(matrix)
        offdiag = matrix - sp.diags(matrix.diagonal())
        assert offdiag.nnz == 0 or np.allclose(offdiag.data, 0.0)
        diagonal = np.asarray(matrix.diagonal()).reshape(-1)
        assert np.all(np.isfinite(diagonal)) and np.all(diagonal != 0.0)
        self.diagonal = diagonal.copy()
        self.set_calls += 1

    def solve(self, rhs, *args, **kwargs):
        assert self.diagonal is not None
        self.solve_calls += 1
        return np.asarray(rhs).reshape(-1) / self.diagonal


def _data():
    weights = np.linspace(0.75, 1.25, N)
    mass = sp.diags(weights).tocsr()
    target = np.ones(N)
    objective = QuadObjective(
        state_terms=[StateQuadTerm(1.0, mass, target, weights)],
        control_terms=[ControlQuadTerm(BETA, mass, weights)],
    )
    state_constraint = StateConstraint(
        np.full(N, -np.inf), np.full(N, UPPER)
    )
    return weights, mass, objective, state_constraint


def _linear_problem(*, preconditioner=True, control_box=None):
    weights, mass, objective, state_constraint = _data()
    precond = CountingDiagonalPrecond() if preconditioner else None
    pde = PDELinear(
        num_state_dof=N,
        lhs_mat=mass,
        control_ops=[mass],
        rhs_vec=np.zeros(N),
        state_lump_diag=weights,
        control_lump_diags=[weights],
        control_mass_mat=[mass],
        precond=precond,
    )
    problem = OCProblem(
        pde=pde,
        obj=objective,
        control_constraint=control_box,
        state_constraint=state_constraint,
    )
    return problem, precond


def _nonlinear_problem(*, preconditioner=True, control_box=None):
    weights, mass, objective, state_constraint = _data()
    precond = CountingDiagonalPrecond() if preconditioner else None
    pde = PDENonlinear(
        num_state_dof=N,
        residual=lambda y, u: weights * (y + y**3 - u),
        jac_state=lambda y, u: sp.diags(
            weights * (1.0 + 3.0 * y**2)
        ).tocsr(),
        jac_control=lambda y, u: [(-mass).tocsr()],
        control_block_sizes=[N],
        state_lump_diag=weights,
        control_lump_diags=[weights],
        control_mass_mat=[mass],
        hess_state_state=lambda y, u, p: sp.diags(
            6.0 * weights * y * p
        ).tocsr(),
        hess_state_state_lump=lambda y, u, p: 6.0 * weights * y * p,
        linearized_state_precond=precond,
    )
    problem = OCProblem(
        pde=pde,
        obj=objective,
        control_constraint=control_box,
        state_constraint=state_constraint,
    )
    return problem, precond


def _solve(problem, **kwargs):
    options = {
        "max_iter": 30,
        "rtol": 0.0,
        "atol": 1e-10,
        "verbose": False,
        "linear_solver": "gmres",
        "gmres_sigma": 1e-10,
        "linear_max_iter": 100,
    }
    options.update(kwargs.pop("subproblem_solver_opts", {}))
    options.setdefault(
        "kkt_residual_mode",
        kwargs.pop("kkt_residual_mode", "native"),
    )
    driver = ALM(
        problem,
        sigma="geometric",
        sigma_update_param={"init": 1.0, "growth": 10.0},
        max_iter=10,
        rtol=1e-6,
        atol=1e-9,
        subproblem_solver_opts=options,
        verbose=False,
        record_history=True,
        **kwargs,
    )
    result = driver.solve()
    return driver, result


def _assert_final_kkt(driver):
    problem = driver.problem
    y = driver.y_opt
    u = driver.u_opt
    p = driver.p_opt
    state_covector = driver.state_multiplier_covector_opt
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
    stationarity_y = problem.obj.obj_grad_state(y, u) + adjoint + state_covector
    assert np.linalg.norm(residual, np.inf) < 2e-8
    assert np.linalg.norm(stationarity_y, np.inf) < 2e-7


def test_linear_dispatch_converges_with_iterative_preconditioner():
    problem, precond = _linear_problem()
    driver, result = _solve(problem)
    assert driver.subproblem_solver == "ssn_linear"
    assert driver.converged and driver.stop_reason == "converged"
    assert result.shape == (4 * N,)
    assert driver.lam_opt is None
    assert driver.history is not None
    records = driver.history.records
    assert records[-1].meta["subproblem_converged"]
    assert records[-1].meta["feasibility_converged"]
    assert {
        "violation_linf",
        "violation_wnorm",
        "n_active_lower",
        "n_active_upper",
        "n_equality",
    }.isdisjoint(records[-1].aux)
    assert records[-1].meta["optimality_converged"]
    assert records[-1].merit == records[-1].aux["relative_residual"]
    assert records[-1].merit == max(
        records[-1].aux["primal_relative_residual"],
        records[-1].aux["feasibility_relative"],
    )
    assert driver.relative_residual == records[-1].merit
    assert (
        driver.primal_relative_residual
        == records[-1].aux["primal_relative_residual"]
    )
    assert (
        driver.feasibility_relative_residual
        == records[-1].aux["feasibility_relative"]
    )
    assert records[-1].meta["subproblem_solver"] == "ssn_linear"
    assert records[-1].meta["stop_criterion"] == "kkt"
    assert "subproblem_kkt_residual" in records[-1].aux
    assert {
        f"subproblem_kkt_{quantity}_{suffix}"
        for quantity in ("ref", "relres", "tol")
        for suffix in ("y", "u", "p", "c")
    } <= set(records[-1].aux)
    for suffix in ("y", "u", "p", "c"):
        residual = records[-1].aux[f"subproblem_kkt_res_{suffix}"]
        reference = records[-1].aux[f"subproblem_kkt_ref_{suffix}"]
        target = records[-1].aux[f"subproblem_kkt_tol_{suffix}"]
        assert records[-1].aux[f"subproblem_kkt_relres_{suffix}"] == (
            pytest.approx(
                residual / reference if reference > 0.0 else residual
            )
        )
        assert target == pytest.approx(
            max(
                driver.last_backend.rtol * reference,
                driver.last_backend.atol,
            )
        )
        assert residual <= target
    assert driver.history.stop_reason == "converged"
    assert driver.history.t_solve_s >= records[-1].t_s
    assert records[-1].t_s >= records[-1].aux["stage_time_s"]
    assert driver.total_subproblem_iters == sum(
        int(record.aux["num_subproblem_iters"]) for record in records
    )
    json.dumps(driver.history.to_dict())
    assert precond.set_calls > 0 and precond.solve_calls > 0
    assert driver.last_backend.linear_solver != "direct"
    _assert_final_kkt(driver)


def test_nonlinear_dispatch_converges_for_generic_residual():
    problem, precond = _nonlinear_problem()
    driver, _ = _solve(
        problem,
        subproblem_solver_opts={"init_state_solve": False},
    )
    assert driver.subproblem_solver == "ssn_nonlinear"
    assert driver.converged and driver.stop_reason == "converged"
    assert driver.history is not None
    assert precond.set_calls > 0 and precond.solve_calls > 0
    assert driver.last_backend.linear_solver != "direct"
    _assert_final_kkt(driver)


def test_nonlinear_state_seed_option_applies_only_to_first_stage():
    problem, _ = _nonlinear_problem()
    driver = ALM(
        problem,
        subproblem_solver_opts={"init_state_solve": True},
        verbose=False,
    )
    first = _construct_inner_solver(driver, None, 0)
    later = _construct_inner_solver(driver, None, 1)
    assert first.init_state_solve is True
    assert later.init_state_solve is False
    assert driver.subproblem_solver_opts["init_state_solve"] is True


def test_hilbert_relative_primal_dual_metric_controls_outer_stop():
    problem, _ = _linear_problem()
    driver, _ = _solve(problem, kkt_residual_mode="hilbert")
    assert driver.converged
    assert driver.last_kkt is not None
    assert driver.history is not None
    last = driver.history.records[-1]
    assert last.meta["optimality_converged"]
    assert last.meta["kkt_residual_mode"] == "hilbert"
    assert last.aux["subproblem_kkt_relative"] == (
        driver.last_kkt.relative_residual
    )
    assert last.aux["relative_residual"] == max(
        last.aux["primal_relative_residual"],
        last.aux["feasibility_relative"],
    )
    assert {
        f"subproblem_kkt_{quantity}_{suffix}"
        for quantity in ("ref", "relres", "tol")
        for suffix in ("y", "p", "u")
    } <= set(last.aux)
    for suffix in ("y", "p", "u"):
        residual = last.aux[f"subproblem_kkt_res_{suffix}"]
        reference = last.aux[f"subproblem_kkt_ref_{suffix}"]
        target = last.aux[f"subproblem_kkt_tol_{suffix}"]
        assert last.aux[f"subproblem_kkt_relres_{suffix}"] == pytest.approx(
            residual / reference if reference > 0.0 else residual
        )
        assert target == pytest.approx(
            max(
                driver.last_backend.rtol * reference,
                driver.last_backend.atol,
            )
        )
        assert residual <= target


def test_optional_control_box_uses_separate_multiplier_block():
    box = ControlConstraint(
        lower_bounds=[np.zeros(N)], upper_bounds=[np.full(N, 2.0)]
    )
    problem, precond = _linear_problem(control_box=box)
    driver, _ = _solve(
        problem,
        subproblem_solver_opts={"prox_param": 1.0},
    )
    assert driver.converged
    assert driver.lam_opt is not None and driver.lam_opt.shape == (N,)
    assert np.min(driver.u_opt) >= -1e-9
    assert np.max(driver.u_opt) <= 2.0 + 1e-9
    assert driver.state_multiplier_opt.shape == (N,)
    assert precond.solve_calls > 0


def test_multiblock_rectangular_control_layout():
    weights, mass, _, state_constraint = _data()
    half = N // 2
    select_left = sp.csr_matrix(
        (np.ones(half), (np.arange(half), np.arange(half))),
        shape=(N, half),
    )
    select_right = sp.csr_matrix(
        (
            np.ones(N - half),
            (np.arange(half, N), np.arange(N - half)),
        ),
        shape=(N, N - half),
    )
    control_left = (mass @ select_left).tocsr()
    control_right = (mass @ select_right).tocsr()
    mass_left = sp.diags(weights[:half]).tocsr()
    mass_right = sp.diags(weights[half:]).tocsr()
    objective = QuadObjective(
        state_terms=[StateQuadTerm(1.0, mass, np.ones(N), weights)],
        control_terms=[
            ControlQuadTerm(BETA, mass_left, weights[:half]),
            ControlQuadTerm(BETA, mass_right, weights[half:]),
        ],
    )
    precond = CountingDiagonalPrecond()
    pde = PDELinear(
        num_state_dof=N,
        lhs_mat=mass,
        control_ops=[control_left, control_right],
        rhs_vec=np.zeros(N),
        state_lump_diag=weights,
        control_lump_diags=[weights[:half], weights[half:]],
        control_mass_mat=[mass_left, mass_right],
        precond=precond,
    )
    problem = OCProblem(
        pde=pde, obj=objective, state_constraint=state_constraint
    )
    driver, result = _solve(problem)
    assert driver.converged
    assert result.shape == (4 * N,)
    assert pde.control_block_sizes == (half, N - half)
    assert precond.solve_calls > 0


class _FakeInnerSolver:
    def __init__(
        self,
        result,
        *,
        converged,
        num_iters=2,
        last_kkt=None,
        iter_init=None,
    ):
        self._result = np.asarray(result, dtype=float)
        if iter_init is None:
            iter_init = np.zeros_like(self._result)
        self.iter = np.asarray(iter_init, dtype=float).copy()
        self.converged = converged
        self.num_iters = num_iters
        self.last_kkt = (
            (converged, 0.0, (0.0, 0.0, 0.0, 0.0))
            if last_kkt is None
            else last_kkt
        )
        blocks = tuple(float(value) for value in self.last_kkt[2])
        self.relative_residual = max(blocks)
        self.metrics = {
            "kkt_relative": self.relative_residual,
            "kkt_residual": float(self.last_kkt[1]),
            **{
                f"kkt_res_{suffix}": value
                for suffix, value in zip(("y", "u", "p", "c"), blocks)
            },
        }

    def solve(self):
        self.iter = self._result.copy()
        return self.iter.copy()


def _flat_with_state(state):
    return np.concatenate([np.full(N, state), np.zeros(3 * N)])


def test_history_is_opt_in_and_skips_history_helper(monkeypatch):
    problem, _ = _linear_problem()
    driver = ALM(
        problem,
        max_iter=1,
        verbose=False,
    )
    _replace_inner_solver_factory(
        monkeypatch,
        driver,
        lambda stage_init, stage_index: _FakeInnerSolver(
            _flat_with_state(0.0), converged=True
        ),
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("history helper must not run when recording is off")

    monkeypatch.setattr(driver, "_record_stage_history", forbidden)
    driver.solve()
    assert driver.converged
    assert driver.history is None


def test_backend_status_and_alm_feasibility_control_convergence(
    monkeypatch,
):
    problem, _ = _linear_problem()
    driver = ALM(
        problem,
        sigma="geometric",
        sigma_update_param={"init": 2.0, "growth": 3.0},
        max_iter=3,
        rtol=0.0,
        atol=1e-12,
        subproblem_solver_opts={"kkt_residual_mode": "native"},
        verbose=False,
        record_history=True,
    )
    final_kkt = (True, 0.0, (0.0, 0.0, 0.0, 0.0))
    solvers = [
        _FakeInnerSolver(
            _flat_with_state(0.0),
            converged=False,
            last_kkt=(False, 1.0, (1.0, 0.0, 0.0, 0.0)),
        ),
        _FakeInnerSolver(
            _flat_with_state(0.0),
            converged=True,
            last_kkt=final_kkt,
        ),
    ]
    _replace_inner_solver_factory(
        monkeypatch,
        driver,
        lambda stage_init, stage_index: solvers[stage_index],
    )
    with pytest.warns(RuntimeWarning, match="did not converge"):
        driver.solve()
    assert driver.converged
    assert driver.history is not None
    records = driver.history.records
    assert [record.aux["sigma"] for record in records] == [2.0, 6.0]
    assert not records[0].meta["subproblem_converged"]
    assert not records[0].meta["optimality_converged"]
    assert records[0].meta["feasibility_converged"]
    assert records[1].meta["converged"]
    assert records[1].meta["warm_start"] == "previous_stage"
    assert driver.last_kkt is final_kkt
    np.testing.assert_allclose(driver.state_multiplier_opt, 0.0)


class _UncertifiedBackend:
    """Real backend that always reports an uncertified stopping flag."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    @property
    def converged(self):
        return False

    def solve(self):
        return self._inner.solve()


def test_kkt_stage_certified_over_uncertified_backend_does_not_warn(
    monkeypatch,
):
    problem, _ = _linear_problem()
    driver = ALM(
        problem,
        stop_criterion="kkt",
        sigma="geometric",
        sigma_update_param={"init": 1.0, "growth": 10.0},
        max_iter=10,
        rtol=1e-6,
        atol=1e-9,
        subproblem_solver_opts={
            "max_iter": 30,
            "rtol": 0.0,
            "atol": 1e-10,
            "linear_solver": "gmres",
            "gmres_sigma": 1e-10,
            "linear_max_iter": 100,
            "kkt_residual_mode": "native",
        },
        verbose=False,
        record_history=True,
    )
    _replace_inner_solver_factory(
        monkeypatch,
        driver,
        lambda stage_init, stage_index: _UncertifiedBackend(
            _construct_inner_solver(driver, stage_init, stage_index)
        ),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        driver.solve()

    assert driver.converged
    assert driver.stop_reason == "kkt_converged"
    final = driver.history.records[-1]
    assert not final.meta["subproblem_converged"]
    assert final.meta["converged"]
    assert final.meta["warning_reason"] is None
    # Every stage that really continued from the uncertified iterate warns;
    # the certified one that stopped the loop does not.
    assert len(caught) == driver.num_iters - 1
    assert all(
        "did not converge" in str(record.message) for record in caught
    )


def test_outer_and_inner_iter_init_are_separate_and_next_stage_is_warm(
    monkeypatch,
):
    problem, _ = _linear_problem()
    outer_iter_init = {
        "y": np.full(N, 0.1),
        "u": np.full(N, 0.125),
        "state_multiplier": np.full(N, 0.05),
    }
    inner_iter_init = {
        "y": np.full(N, 0.8),
        "p": np.full(N, -0.2),
    }
    subproblem_options = {
        "iter_init": inner_iter_init,
        "kkt_residual_mode": "native",
    }
    driver = ALM(
        problem,
        iter_init=outer_iter_init,
        subproblem_solver_opts=subproblem_options,
        max_iter=2,
        rtol=0.0,
        atol=1e-12,
        verbose=False,
    )
    solvers = [
        _FakeInnerSolver(
            _flat_with_state(1.0),
            converged=True,
        ),
        _FakeInnerSolver(_flat_with_state(UPPER), converged=True),
    ]
    stage_inits = []
    stage_multipliers = []

    def make_solver(stage_init, stage_index):
        stage_inits.append(stage_init)
        stage_multipliers.append(
            driver._alm_shift.state_multiplier.copy()
        )
        return solvers[stage_index]

    _replace_inner_solver_factory(monkeypatch, driver, make_solver)
    driver.solve()

    assert driver.converged
    assert not np.shares_memory(
        driver.iter_init["y"], outer_iter_init["y"]
    )
    assert not np.shares_memory(
        driver.iter_init["state_multiplier"],
        outer_iter_init["state_multiplier"],
    )
    assert stage_inits[0] is inner_iter_init
    np.testing.assert_allclose(stage_multipliers[0], 0.05)
    np.testing.assert_allclose(stage_inits[1], solvers[0].iter)
    assert stage_inits[1] is not solvers[0].iter
    assert not np.shares_memory(stage_inits[1], solvers[0].iter)
    assert subproblem_options["iter_init"] is inner_iter_init


def test_outer_iter_init_normalizes_none_mapping_and_flat_array():
    problem, _ = _linear_problem()

    cold = ALM(problem, verbose=False)
    for value in cold.iter_init.values():
        np.testing.assert_allclose(value, 0.0)

    initial_u = np.full(N, 0.125)
    partial = ALM(
        problem,
        iter_init={"u": initial_u},
        verbose=False,
    )
    np.testing.assert_allclose(partial.iter_init["y"], 0.0)
    np.testing.assert_allclose(partial.iter_init["u"], initial_u)
    np.testing.assert_allclose(
        partial.iter_init["state_multiplier"], 0.0
    )
    assert not np.shares_memory(partial.iter_init["u"], initial_u)

    y = np.full(N, 0.1)
    u = np.full(N, 0.2)
    state_multiplier = np.full(N, 0.3)
    flat = np.concatenate([y, u, state_multiplier])
    flattened = ALM(
        problem,
        iter_init=flat,
        verbose=False,
    )
    np.testing.assert_allclose(flattened.iter_init["y"], y)
    np.testing.assert_allclose(flattened.iter_init["u"], u)
    np.testing.assert_allclose(
        flattened.iter_init["state_multiplier"], state_multiplier
    )
    for value in flattened.iter_init.values():
        assert not np.shares_memory(value, flat)


def test_outer_iter_init_derives_first_ssn_seed_when_inner_init_is_absent(
    monkeypatch,
):
    problem, _ = _linear_problem()
    outer_iter_init = {
        "y": np.full(N, 0.1),
        "u": np.full(N, 0.125),
        "state_multiplier": np.full(N, 0.05),
    }
    driver = ALM(
        problem,
        iter_init=outer_iter_init,
        max_iter=1,
        rtol=0.0,
        atol=1e-12,
        subproblem_solver_opts={"kkt_residual_mode": "native"},
        verbose=False,
    )
    stage_inits = []

    def make_solver(stage_init, stage_index):
        stage_inits.append(stage_init)
        return _FakeInnerSolver(_flat_with_state(UPPER), converged=True)

    _replace_inner_solver_factory(monkeypatch, driver, make_solver)
    driver.solve()

    assert driver.converged
    assert set(stage_inits[0]) == {"y", "u"}
    np.testing.assert_allclose(stage_inits[0]["y"], outer_iter_init["y"])
    np.testing.assert_allclose(stage_inits[0]["u"], outer_iter_init["u"])
    assert not np.shares_memory(
        stage_inits[0]["y"], driver.iter_init["y"]
    )
    assert not np.shares_memory(
        stage_inits[0]["u"], driver.iter_init["u"]
    )


def test_ssn_records_final_iter_for_next_stage_warm_start():
    problem, _ = _linear_problem()
    driver = ALM(
        problem,
        subproblem_solver_opts={
            "max_iter": 1,
            "linear_solver": "gmres",
            "linear_max_iter": 100,
            "kkt_residual_mode": "native",
        },
        verbose=False,
    )
    inner_solver = _construct_inner_solver(
        driver, {"u": np.zeros(N)}, 0
    )
    result = inner_solver.solve()

    np.testing.assert_allclose(result, inner_solver.iter)
    assert not np.shares_memory(result, inner_solver.iter)
    assert inner_solver.last_kkt is not None
    assert inner_solver.relative_residual is not None
    assert "kkt_relative" in inner_solver.metrics


def test_uncertified_finite_stage_advances_but_cannot_converge(monkeypatch):
    problem, _ = _linear_problem()
    driver = ALM(
        problem,
        max_iter=1,
        rtol=0.0,
        atol=1e-6,
        subproblem_solver_opts={"kkt_residual_mode": "native"},
        verbose=False,
        record_history=True,
    )
    _replace_inner_solver_factory(
        monkeypatch,
        driver,
        lambda stage_init, stage_index: _FakeInnerSolver(
            _flat_with_state(0.0),
            converged=False,
            last_kkt=(False, 5e-7, (5e-7, 0.0, 0.0, 0.0)),
        ),
    )
    with pytest.warns(RuntimeWarning, match="did not converge"):
        driver.solve()
    assert not driver.converged
    assert driver.stop_reason == "max_iter"
    assert driver.history is not None
    record = driver.history.records[0]
    assert not record.meta["subproblem_converged"]
    assert not record.meta["optimality_converged"]
    assert record.meta["feasibility_converged"]
    assert not record.meta["converged"]
    assert record.aux["subproblem_kkt_res_y"] == pytest.approx(5e-7)
    assert record.aux["relative_residual"] == pytest.approx(5e-7)
    np.testing.assert_allclose(driver.y_opt, 0.0)
    np.testing.assert_allclose(driver.state_multiplier_opt, 0.0)


def test_missing_stopping_metric_cannot_certify_outer_optimality(
    monkeypatch,
):
    problem, _ = _linear_problem()
    driver = ALM(
        problem,
        max_iter=1,
        verbose=False,
    )
    inner_solver = _FakeInnerSolver(_flat_with_state(0.0), converged=False)
    inner_solver.last_kkt = None
    inner_solver.relative_residual = None
    _replace_inner_solver_factory(
        monkeypatch,
        driver,
        lambda stage_init, stage_index: inner_solver,
    )
    with pytest.raises(RuntimeError, match="relative stopping residual"):
        driver.solve()


def test_nonfinite_stage_stops_before_projection_or_multiplier_update(
    monkeypatch,
):
    problem, _ = _linear_problem()
    initial = {
        "y": np.full(N, 0.1),
        "u": np.full(N, 0.1),
        "state_multiplier": np.full(N, 0.05),
    }
    inner_initial = np.concatenate(
        [
            np.full(N, 0.8),
            np.full(N, -0.4),
            np.full(N, -0.2),
            np.full(N, 0.3),
        ]
    )
    driver = ALM(
        problem,
        iter_init=initial,
        subproblem_solver_opts={"iter_init": inner_initial},
        max_iter=2,
        verbose=False,
        record_history=True,
    )
    bad = _flat_with_state(0.0)
    bad[0] = np.nan
    expected = np.concatenate(
        [initial["y"], initial["u"], np.zeros(2 * N)]
    )
    _replace_inner_solver_factory(
        monkeypatch,
        driver,
        lambda stage_init, stage_index: _FakeInnerSolver(
            bad, converged=False, iter_init=inner_initial
        ),
    )
    with pytest.warns(RuntimeWarning, match="non-finite"):
        result = driver.solve()
    assert not driver.converged
    assert driver.stop_reason == "nonfinite_subproblem"
    np.testing.assert_allclose(result, expected)
    np.testing.assert_allclose(driver.state_multiplier_opt, 0.05)
    np.testing.assert_allclose(driver.z_opt, 0.15)
    assert driver.history is not None and driver.history.n_records == 1
    assert not driver.history.records[0].meta["finite"]


def test_geometric_schedule_and_cap_are_recorded_exactly(monkeypatch):
    problem, _ = _linear_problem()
    driver = ALM(
        problem,
        sigma="geometric",
        sigma_update_param={"init": 2.0, "growth": 3.0, "max": 9.0},
        max_iter=4,
        rtol=0.0,
        atol=0.0,
        verbose=False,
        record_history=True,
    )
    _replace_inner_solver_factory(
        monkeypatch,
        driver,
        lambda stage_init, stage_index: _FakeInnerSolver(
            _flat_with_state(1.0), converged=True
        ),
    )
    driver.solve()
    assert not driver.converged and driver.stop_reason == "max_iter"
    assert driver.history is not None
    records = driver.history.records
    assert [record.aux["sigma"] for record in records] == [
        2.0, 6.0, 9.0, 9.0
    ]
    # y == 1, z == UPPER and the fake KKT residual vanishes:
    # ||y-z||_W / max(||y||_W, ||z||_W) = 1 - UPPER.
    for record in records:
        assert np.isclose(record.aux["feasibility_relative"], 1.0 - UPPER)
        assert np.isclose(record.merit, 1.0 - UPPER)


@pytest.mark.parametrize(
    "sigma, sigma_update_param, states, expected",
    [
        # A bare float is a fixed penalty, not an initial one.
        (2.0, None, [1.0] * 4, [2.0, 2.0, 2.0, 2.0]),
        # 'period' holds sigma over consecutive multiplier-only stages.
        (
            "geometric",
            {"init": 2.0, "growth": 3.0, "period": 2},
            [1.0] * 4,
            [2.0, 2.0, 6.0, 6.0],
        ),
        # Adaptive: y-UPPER is the violation, so the stage-1 -> stage-2 drop
        # 0.8 -> 0.3 clears the 0.5 ratio and 0.3 -> 0.25 does not.  The
        # first stage has no predecessor and never grows sigma.
        (
            "adaptive",
            {"init": 2.0, "growth": 3.0},
            [1.0, 0.5, 0.45, 0.45],
            [2.0, 2.0, 2.0, 6.0],
        ),
        # sigma=None is the adaptive rule with init=1, growth=10.
        (None, None, [1.0, 0.5, 0.45, 0.45], [1.0, 1.0, 1.0, 10.0]),
        # A user rule owns the schedule and starts from sigma = 1.
        (
            lambda s, f, r, k: s + 1.0,
            None,
            [1.0] * 4,
            [1.0, 2.0, 3.0, 4.0],
        ),
    ],
    ids=["fixed", "geometric_period", "adaptive", "default", "callable"],
)
def test_sigma_rules_are_recorded_exactly(
    monkeypatch, sigma, sigma_update_param, states, expected
):
    problem, _ = _linear_problem()
    driver = ALM(
        problem,
        sigma=sigma,
        sigma_update_param=sigma_update_param,
        max_iter=4,
        rtol=0.0,
        atol=0.0,
        verbose=False,
        record_history=True,
    )
    _replace_inner_solver_factory(
        monkeypatch,
        driver,
        lambda stage_init, stage_index: _FakeInnerSolver(
            _flat_with_state(states[stage_index]), converged=True
        ),
    )
    driver.solve()
    assert not driver.converged and driver.stop_reason == "max_iter"
    assert driver.history is not None
    assert [
        record.aux["sigma"] for record in driver.history.records
    ] == expected


def test_invalid_sigma_from_user_rule_stops_with_last_finite_stage(monkeypatch):
    problem, _ = _linear_problem()
    driver = ALM(
        problem,
        sigma=lambda s, f, r, k: 0.0,
        max_iter=4,
        rtol=0.0,
        atol=0.0,
        verbose=False,
        record_history=True,
    )
    _replace_inner_solver_factory(
        monkeypatch,
        driver,
        lambda stage_init, stage_index: _FakeInnerSolver(
            _flat_with_state(1.0), converged=True
        ),
    )
    with pytest.warns(RuntimeWarning, match="invalid penalty"):
        driver.solve()
    assert not driver.converged
    assert driver.stop_reason == "invalid_sigma_update"
    assert driver.num_iters == 1
    assert driver.history is not None and driver.history.n_records == 1


def test_iterative_only_validation_and_custom_full_preconditioner_exception():
    problem, _ = _linear_problem(preconditioner=False)
    with pytest.raises(ValueError, match="pde.precond"):
        ALM(problem, verbose=False)
    with pytest.raises(ValueError, match="forbids"):
        ALM(
            problem,
            subproblem_solver_opts={
                "linear_solver": "direct",
                "newton_precond": lambda residual, iterate: residual,
            },
            verbose=False,
        )
    with pytest.raises(ValueError, match="clip_control=False"):
        ALM(
            problem,
            subproblem_solver_opts={
                "linear_solver": "gmres",
                "newton_precond": lambda residual, iterate: residual,
                "clip_control": True,
            },
            verbose=False,
        )

    # A full user preconditioner makes the spatial matched factor unnecessary.
    driver = ALM(
        problem,
        subproblem_solver_opts={
            "linear_solver": "gmres",
            "newton_precond": lambda residual, iterate: residual,
        },
        verbose=False,
    )
    inner_solver = _construct_inner_solver(driver, None, 0)
    assert inner_solver._uses_default_newton_precond is False
    assert inner_solver.linear_solver == "gmres"


def test_validation_and_import_boundary():
    problem, _ = _linear_problem()
    parameters = inspect.signature(ALM).parameters
    assert make_inner_solver.__module__.endswith(".subproblem")
    assert parameters["iter_init"].default is None
    assert parameters["subproblem_solver_opts"].default is None

    user_options = {"max_iter": 7}
    configured = ALM(
        problem,
        subproblem_solver_opts=user_options,
        verbose=False,
    )
    assert user_options == {"max_iter": 7}
    assert configured.subproblem_solver == "ssn_linear"
    assert configured.subproblem_solver_opts == {"max_iter": 7}
    assert configured.augmented_problem.pde is problem.pde
    assert configured.augmented_problem.obj is configured.augmented_objective
    assert configured.augmented_problem.control_constraint is (
        problem.control_constraint
    )
    assert configured.augmented_problem.state_constraint is None
    assert problem.state_constraint is not None
    inner_solver = _construct_inner_solver(configured, None, 0)
    ssn_defaults = inspect.signature(type(inner_solver)).parameters
    assert inner_solver.max_iter == 7
    assert inner_solver.rtol == ssn_defaults["rtol"].default
    assert inner_solver.atol == ssn_defaults["atol"].default
    assert inner_solver.gmres_sigma == ssn_defaults["gmres_sigma"].default
    assert inner_solver.verbose is False
    assert inner_solver.prox_param == 1.0
    # ``schur_factor_form`` is the one numerical default the factory
    # overrides, and a caller can still ask for "scaled" explicitly.
    assert ssn_defaults["schur_factor_form"].default == "scaled"
    assert inner_solver.schur_factor_form == "shifted"
    assert _solve(
        problem, subproblem_solver_opts={"schur_factor_form": "scaled"}
    )[0].last_backend.schur_factor_form == "scaled"

    inner_init = np.full(4 * N, 0.25)
    inner_options = {"iter_init": inner_init}
    configured_with_inner_init = ALM(
        problem,
        subproblem_solver_opts=inner_options,
    )
    assert configured_with_inner_init.subproblem_solver_opts is not inner_options
    assert (
        configured_with_inner_init.subproblem_solver_opts["iter_init"]
        is inner_init
    )
    np.testing.assert_allclose(
        _construct_inner_solver(
            configured_with_inner_init, inner_init, 0
        ).iter,
        inner_init,
    )
    with pytest.raises(ValueError, match="iter_init array length"):
        ALM(problem, iter_init=np.zeros(3 * N - 1))
    with pytest.raises(ValueError, match="unknown keys"):
        ALM(
            problem, iter_init={"p": np.zeros(N)}
        )
    with pytest.raises(ValueError, match="must have length"):
        ALM(
            problem, iter_init={"state_multiplier": np.zeros(N + 1)}
        )
    nonfinite_init = np.zeros(N)
    nonfinite_init[0] = np.nan
    with pytest.raises(ValueError, match="must be finite"):
        ALM(
            problem, iter_init={"y": nonfinite_init}
        )
    invalid_inner_option = ALM(
        problem,
        subproblem_solver_opts={"curvature_floor_eps": 1e-8},
    )
    with pytest.raises(TypeError, match="curvature_floor_eps"):
        _construct_inner_solver(invalid_inner_option, None, 0)
    with pytest.raises(ValueError, match="sigma must be finite and positive"):
        ALM(problem, sigma=0.0)
    with pytest.raises(ValueError, match="sigma must be a positive float"):
        ALM(problem, sigma="exponential")
    for param, message in (
        ({"init": 0.0}, r"sigma_update_param\['init'\]"),
        ({"growth": 0.5}, r"sigma_update_param\['growth'\]"),
        ({"period": 0}, r"sigma_update_param\['period'\]"),
        ({"init": 2.0, "max": 1.0}, r"sigma_update_param\['max'\]"),
    ):
        with pytest.raises(ValueError, match=message):
            ALM(problem, sigma="geometric", sigma_update_param=param)
    # 'init' is checked against the effective cap, default 1e8 included.
    with pytest.raises(ValueError, match=r"sigma_update_param\['max'\]"):
        ALM(problem, sigma="adaptive", sigma_update_param={"init": 1e9})
    ALM(
        problem,
        sigma="adaptive",
        sigma_update_param={"init": 1e9, "max": None},
    )
    with pytest.raises(
        ValueError, match=r"sigma_update_param\['violation_ratio'\]"
    ):
        ALM(
            problem,
            sigma="adaptive",
            sigma_update_param={"violation_ratio": 1.0},
        )
    # Each built-in rule reads only its own keys.
    with pytest.raises(ValueError, match="are not accepted"):
        ALM(problem, sigma="adaptive", sigma_update_param={"period": 2})
    with pytest.raises(ValueError, match="are not accepted"):
        ALM(
            problem,
            sigma="geometric",
            sigma_update_param={"violation_ratio": 0.5},
        )
    # A fixed or user-supplied sigma leaves the mapping with nothing to do.
    for ignored_sigma in (2.0, lambda s, f, r, k: s):
        with pytest.warns(UserWarning, match="sigma_update_param is ignored"):
            ALM(
                problem,
                sigma=ignored_sigma,
                sigma_update_param={"growth": 2.0},
            )
    with pytest.raises(ValueError, match="penalty_weights"):
        ALM(problem, penalty_weights="invalid")
    with pytest.raises(ValueError, match="strictly positive"):
        ALM(problem, penalty_weights=np.zeros(N))
    with pytest.raises(ValueError, match="length"):
        ALM(problem, penalty_weights=np.ones(N + 1))
    box = ControlConstraint(
        lower_bounds=[np.zeros(N)], upper_bounds=[np.ones(N)]
    )
    boxed, _ = _linear_problem(control_box=box)
    boxed_driver = ALM(boxed)
    assert _construct_inner_solver(
        boxed_driver, None, 0
    ).prox_param == 1.0

    import ocpde.solvers.alm.solver as solver_module
    import ocpde.solvers.alm.subproblem as subproblem_module

    for module in (solver_module, subproblem_module):
        tree = ast.parse(inspect.getsource(module))
        imports = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))
        ]
        assert all("spacetime" not in ast.unparse(node) for node in imports)
