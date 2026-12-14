"""Inner-backend integration tests for the augmented Lagrangian solver."""

import inspect

import numpy as np
import pytest
import scipy.sparse as sp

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
from ocpde.solvers.admm import ADMMLinear
from ocpde.solvers.alm import ALM
from ocpde.solvers.alm.subproblem import make_inner_solver
from ocpde.solvers.cp import CPLinear
from ocpde.solvers.inuzawa import InexactUzawaLinear
from ocpde.solvers.inuzawa_nonlinear import InexactUzawaNonlinear


N = 6
BETA = 1e-2


def _assert_constructor_defaults(instance, solver_type, names):
    parameters = inspect.signature(solver_type).parameters
    for name in names:
        assert getattr(instance, name) == parameters[name].default


def _problem(
    *,
    equality: bool,
    control_upper: float = 2.0,
    control_gram=None,
) -> OCProblem:
    """``control_gram`` overrides the (diagonal) control Gram matrix, so a
    caller can exercise the consistent-mass path where lump != Gram."""
    weights = np.linspace(0.8, 1.2, N)
    mass = sp.diags(weights).tocsr()
    gram = mass if control_gram is None else control_gram
    lump = (
        weights
        if control_gram is None
        else np.asarray(gram.sum(axis=1)).reshape(-1)
    )
    objective = QuadObjective(
        state_terms=[
            StateQuadTerm(1.0, mass, np.ones(N), weights)
        ],
        control_terms=[ControlQuadTerm(BETA, gram, lump)],
    )
    pde = PDELinear(
        num_state_dof=N,
        lhs_mat=mass,
        control_ops=[mass],
        rhs_vec=np.zeros(N),
        state_lump_diag=weights,
        control_lump_diags=[lump],
        control_mass_mat=[gram],
    )
    upper = np.full(N, 0.2)
    lower = upper.copy() if equality else np.full(N, -np.inf)
    return OCProblem(
        pde=pde,
        obj=objective,
        control_constraint=ControlConstraint(
            lower_bounds=[np.full(N, -2.0)],
            upper_bounds=[np.full(N, control_upper)],
        ),
        state_constraint=StateConstraint(lower, upper),
    )


def _nonlinear_zero_problem() -> OCProblem:
    weights = np.ones(N)
    mass = sp.eye(N, format="csr")
    objective = QuadObjective(
        state_terms=[
            StateQuadTerm(1.0, mass, np.zeros(N), weights)
        ],
        control_terms=[ControlQuadTerm(BETA, mass, weights)],
    )
    pde = PDENonlinear(
        num_state_dof=N,
        residual=lambda y, u: y + y**3 - u,
        jac_state=lambda y, u: sp.diags(
            1.0 + 3.0 * y**2
        ).tocsr(),
        jac_control=lambda y, u: [-mass],
        control_block_sizes=[N],
        state_lump_diag=weights,
        control_lump_diags=[weights],
        control_mass_mat=[mass],
        hess_state_state=lambda y, u, p: sp.diags(
            6.0 * y * p
        ).tocsr(),
        hess_state_state_lump=lambda y, u, p: 6.0 * y * p,
    )
    return OCProblem(
        pde=pde,
        obj=objective,
        state_constraint=StateConstraint(
            np.zeros(N), np.zeros(N)
        ),
    )


def _solve(
    backend: str,
    options: dict,
    *,
    equality: bool,
    control_upper: float = 2.0,
    configure=None,
) -> ALM:
    solver = ALM(
        _problem(equality=equality, control_upper=control_upper),
        sigma="geometric",
        sigma_update_param={"init": 1.0, "growth": 10.0},
        max_iter=10,
        rtol=1e-6,
        atol=1e-9,
        subproblem_solver=backend,
        subproblem_solver_opts=options,
        verbose=False,
        record_history=True,
    )
    if configure is not None:
        configure(solver)
    result = solver.solve()
    assert result.shape == (4 * N,)
    assert solver.converged
    assert solver.history is not None
    assert solver.primal_relative_residual == pytest.approx(
        solver.last_backend.relative_residual
    )
    assert solver.history.records[-1].aux[
        "primal_relative_residual"
    ] == pytest.approx(solver.primal_relative_residual)
    return solver


def test_inuzawa_keeps_native_three_block_warm_start():
    weights = np.linspace(0.8, 1.2, N)

    def install_preconditioners(solver):
        def control_precond(residual):
            return residual / (BETA * weights)

        def state_precond(residual):
            curvature = 1.0 + solver._alm_shift.sigma
            return residual / (curvature * weights)

        def schur_precond(residual):
            curvature = 1.0 + solver._alm_shift.sigma
            schur_diag = weights * (1.0 / BETA + 1.0 / curvature)
            return residual / schur_diag

        solver.subproblem_solver_opts.update(
            control_precond=control_precond,
            state_precond=state_precond,
            schur_precond=schur_precond,
        )

    solver = _solve(
        "inexact-uzawa",
        {
            "max_iter": 2000,
            "rtol": 1e-7,
            "atol": 1e-9,
            "verbose": False,
        },
        equality=False,
        configure=install_preconditioners,
    )
    assert solver.subproblem_solver == "inuzawa_linear"
    assert isinstance(solver.last_backend, InexactUzawaLinear)
    assert solver.last_backend.iter.shape == (3 * N,)
    assert solver.iter.shape == (4 * N,)
    assert solver.history.n_records > 1
    assert solver.history.records[-1].meta["stop_criterion"] == "kkt"


def test_nonlinear_inuzawa_dispatch_uses_the_same_result_contract():
    identity = lambda residual: residual
    solver = ALM(
        _nonlinear_zero_problem(),
        max_iter=2,
        subproblem_solver="inuzawa",
        subproblem_solver_opts={
            "max_iter": 5,
            "rtol": 0.0,
            "atol": 1e-10,
            "init_state_solve": False,
            "control_precond": identity,
            "state_precond": identity,
            "schur_precond": identity,
            "verbose": False,
        },
        verbose=False,
    )
    result = solver.solve()
    assert solver.converged
    assert solver.subproblem_solver == "inuzawa_nonlinear"
    assert isinstance(solver.last_backend, InexactUzawaNonlinear)
    assert solver.last_backend.iter.shape == (3 * N,)
    assert result.shape == (4 * N,)


def test_factory_inherits_inuzawa_and_cp_native_defaults():
    identity = lambda residual: residual
    common_preconditioners = {
        "control_precond": identity,
        "state_precond": identity,
        "schur_precond": identity,
    }

    linear_driver = ALM(
        _problem(equality=True),
        subproblem_solver="inuzawa",
        verbose=False,
    )
    linear_uzawa = make_inner_solver(
        linear_driver.subproblem_solver,
        linear_driver.augmented_problem,
        None,
        stage_index=0,
        opts=common_preconditioners,
    )
    _assert_constructor_defaults(
        linear_uzawa,
        InexactUzawaLinear,
        ("max_iter", "rtol", "atol", "stop_criterion"),
    )

    cp = make_inner_solver(
        "cp",
        linear_driver.augmented_problem,
        None,
        stage_index=0,
        opts={"pdesol_op_norm": 1.0},
    )
    _assert_constructor_defaults(
        cp, CPLinear, ("max_iter", "rtol", "atol", "stop_criterion")
    )

    nonlinear_driver = ALM(
        _nonlinear_zero_problem(),
        subproblem_solver="inuzawa",
        verbose=False,
    )
    nonlinear_uzawa = make_inner_solver(
        nonlinear_driver.subproblem_solver,
        nonlinear_driver.augmented_problem,
        None,
        stage_index=0,
        opts=common_preconditioners,
    )
    _assert_constructor_defaults(
        nonlinear_uzawa,
        InexactUzawaNonlinear,
        ("max_iter", "rtol", "atol", "stop_criterion"),
    )


def test_admm_ncg_solves_genuine_inequality_stage_objectives():
    solver = _solve(
        "admm",
        {
            "max_iter": 100,
            "rtol": 1e-5,
            "atol": 1e-8,
            "beta": 1.0,
            "subproblem_solver": "ncg",
            "subproblem_solver_opts": {"max_iter": 100},
            "stop_criterion": "residual",
            "verbose": False,
        },
        equality=False,
        control_upper=0.1,
    )
    assert isinstance(solver.last_backend, ADMMLinear)
    assert solver.last_backend.subproblem_solver == "ncg"
    assert solver.history.records[-1].meta["stop_criterion"] == "residual"
    native_multiplier = solver.last_backend.iter[-N:]
    assert np.linalg.norm(native_multiplier) > 0.0
    np.testing.assert_allclose(
        solver.lam_opt, -native_multiplier, atol=1e-8
    )


def test_uzawa_multiplier_recovery_uses_the_consistent_control_gram():
    """``lam`` solves ``J_u - M^T p + R lam = 0`` with the consistent Gram
    ``R = pde.mass_mat_control_space[0]``."""
    gram = sp.diags(
        [np.full(N - 1, 1.0), np.full(N, 4.0), np.full(N - 1, 1.0)],
        offsets=[-1, 0, 1],
        format="csr",
    )
    problem = _problem(equality=False, control_gram=gram)
    lump = np.asarray(problem.pde.control_lump_concat)
    assert not np.allclose(lump, gram.diagonal())
    driver = ALM(
        problem, subproblem_solver="inexact-uzawa", verbose=False
    )

    rng = np.random.default_rng(0)
    y, u, p = rng.normal(size=N), rng.normal(size=N), rng.normal(size=N)
    lam = driver._recover_control_multiplier(y, u, p)

    covector = np.asarray(
        driver.augmented_objective.obj_grad_control(y, u)
    ).reshape(-1) - np.asarray(problem.pde.apply_control_T(p)).reshape(-1)
    np.testing.assert_allclose(covector + gram @ lam, 0.0, atol=1e-9)
    # The lumped shortcut solves a different equation on this problem.
    assert not np.allclose(lam, -covector / lump, atol=1e-6)


def test_admm_factory_defaults_to_gd_bb1_only_for_gd():
    driver = ALM(
        _problem(equality=False),
        subproblem_solver="admm",
        verbose=False,
    )
    backend = make_inner_solver(
        driver.subproblem_solver,
        driver.augmented_problem,
        None,
        stage_index=0,
        opts=driver.subproblem_solver_opts,
    )
    assert backend.subproblem_solver == "gd"
    assert backend.subproblem_solver_opts == {"stepsize_rule": "bb1"}
    _assert_constructor_defaults(
        backend, ADMMLinear, ("max_iter", "rtol", "atol", "stop_criterion")
    )

    ncg_backend = make_inner_solver(
        driver.subproblem_solver,
        driver.augmented_problem,
        None,
        stage_index=0,
        opts={"subproblem_solver": "ncg"},
    )
    assert ncg_backend.subproblem_solver == "ncg"
    assert ncg_backend.subproblem_solver_opts == {}


def test_admm_default_gd_bb1_solves_genuine_inequality():
    solver = _solve(
        "admm",
        {
            "max_iter": 200,
            "rtol": 1e-5,
            "atol": 1e-8,
            "beta": 1.0,
            "subproblem_solver_opts": {"max_iter": 200},
        },
        equality=False,
        control_upper=0.1,
    )
    assert solver.last_backend.subproblem_solver == "gd"
    assert (
        solver.last_backend.subproblem_solver_opts["stepsize_rule"]
        == "bb1"
    )


@pytest.mark.parametrize("backend", ["admm", "admm-cg"])
def test_admm_cg_rejects_active_set_dependent_hessian(backend):
    options = (
        {"subproblem_solver": "cg"} if backend == "admm" else {}
    )
    with pytest.raises(ValueError, match="constant-Hessian"):
        ALM(
            _problem(equality=False),
            subproblem_solver=backend,
            subproblem_solver_opts=options,
            verbose=False,
        )


def test_admm_cg_alias_rejects_a_conflicting_nested_solver():
    with pytest.raises(ValueError, match="conflicting nested"):
        ALM(
            _problem(equality=True),
            subproblem_solver="admm-cg",
            subproblem_solver_opts={"subproblem_solver": "ncg"},
            verbose=False,
        )


def test_admm_rejects_incoherent_postsolve_clipping():
    with pytest.raises(ValueError, match="clip_control=False"):
        ALM(
            _problem(equality=True),
            subproblem_solver="admm",
            subproblem_solver_opts={"clip_control": True},
            verbose=False,
        )


def test_admm_cg_uses_admm_native_residual_stop():
    solver = _solve(
        "admm-cg",
        {
            "max_iter": 200,
            "rtol": 1e-6,
            "atol": 1e-9,
            "subproblem_solver_opts": {"max_iter": 100},
            "verbose": False,
        },
        equality=True,
    )
    assert isinstance(solver.last_backend, ADMMLinear)
    assert solver.last_backend.subproblem_solver == "cg"
    assert solver.last_backend.stop_criterion == "residual"
    assert solver.history.records[-1].meta["stop_criterion"] == "residual"
    assert "subproblem_primal_relative" in (
        solver.history.records[-1].aux
    )
    assert "subproblem_dual_relative" in (
        solver.history.records[-1].aux
    )


def test_cp_rejects_nonquadratic_stage_without_custom_prox_pair():
    with pytest.raises(ValueError, match="prox_control and prox_state"):
        ALM(
            _problem(equality=False),
            subproblem_solver="chambolle-pock",
            verbose=False,
        )


def test_cp_constant_hessian_case_uses_iterate_stop():
    solver = _solve(
        "chambolle-pock",
        {
            "max_iter": 1000,
            "rtol": 1e-6,
            "atol": 1e-9,
            "pdesol_op_norm": 1.0,
            "verbose": False,
        },
        equality=True,
    )
    assert isinstance(solver.last_backend, CPLinear)
    assert solver.last_backend.stop_criterion == "iterate"
    assert solver.history.records[-1].meta["stop_criterion"] == "iterate"
    assert "subproblem_iterate_relative" in (
        solver.history.records[-1].aux
    )
