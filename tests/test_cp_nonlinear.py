"""Focused tests for Chambolle--Pock on general nonlinear PDE constraints."""

import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from ocpde.problems import (
    ControlConstraint,
    ControlQuadTerm,
    OCProblem,
    Objective,
    PDELinear,
    PDENonlinear,
    QuadObjective,
    StateQuadTerm,
)
from ocpde.solvers import CPNonlinear
from ocpde.solvers.cp import CPLinear


def _quad_objective(target, block_sizes, alphas):
    target = np.asarray(target, dtype=float)
    return QuadObjective(
        state_terms=[
            StateQuadTerm(
                1.0,
                sp.identity(target.size, format="csr"),
                target,
                np.ones(target.size),
            )
        ],
        control_terms=[
            ControlQuadTerm(
                alpha, sp.identity(size, format="csr"), np.ones(size)
            )
            for size, alpha in zip(block_sizes, alphas)
        ],
    )


def _linear_embedding_problem(*, constrained=True):
    """Same rectangular linear PDE through the linear and nonlinear APIs."""
    n_y, n_u = 3, 2
    A = sp.diags([2.0, 2.5, 3.0], format="csr")
    B = sp.csr_matrix([[1.0, 0.0], [0.5, -0.5], [0.0, 1.0]])
    rhs = np.array([0.10, -0.20, 0.05])
    target = np.array([0.60, -0.25, 0.40])
    R = sp.identity(n_u, format="csr")
    common = dict(
        num_state_dof=n_y,
        state_lump_diag=np.ones(n_y),
        control_lump_diags=[np.ones(n_u)],
        control_mass_mat=[R],
    )
    linear = PDELinear(
        lhs_mat=A,
        control_ops=[B],
        rhs_vec=rhs,
        default_solver="direct",
        **common,
    )
    nonlinear = PDENonlinear(
        residual=lambda y, u: np.zeros(n_y),
        jac_state=None,
        jac_control=None,
        control_block_sizes=[n_u],
        lhs_mat=A,
        control_ops=[B],
        rhs_vec=rhs,
        default_solver="direct",
        **common,
    )
    constraint = None
    if constrained:
        constraint = ControlConstraint(
            [np.array([-0.20, -0.30])], [np.array([0.35, 0.25])]
        )
    obj = _quad_objective(target, [n_u], [0.25])
    return (
        OCProblem(linear, obj, constraint),
        OCProblem(nonlinear, obj, constraint),
    )


def _scalar_linear_problem(
    *, state_weight=1.0, control_weight=1.0, control_mass=1.0
):
    """One-DOF linear residual exposed through the nonlinear PDE API."""
    I = sp.identity(1, format="csr")
    R = sp.csr_matrix([[control_mass]])
    pde = PDENonlinear(
        num_state_dof=1,
        residual=lambda y, u: y - u,
        jac_state=lambda y, u: I,
        jac_control=lambda y, u: [-I],
        control_block_sizes=[1],
        state_lump_diag=np.ones(1),
        control_lump_diags=[np.array([control_mass])],
        control_mass_mat=[R],
        default_solver="direct",
    )
    objective = QuadObjective(
        state_terms=[
            StateQuadTerm(
                state_weight, I, np.ones(1), mass_lump_diag=np.ones(1)
            )
        ],
        control_terms=[
            ControlQuadTerm(
                control_weight, R, mass_lump_diag=np.array([control_mass])
            )
        ],
    )
    return OCProblem(pde, objective, None)


def _quartic_objective():
    """Separable convex nonquadratic objective on one state/control DOF."""
    return Objective(
        obj=lambda y, u: 0.25 * float((y[0] - 1.0) ** 4 + u[0] ** 4),
        obj_grad_state=lambda y, u: np.array([(y[0] - 1.0) ** 3]),
        obj_grad_control=lambda y, u: np.array([u[0] ** 3]),
        obj_hess_state_state=lambda y, u: sp.csr_array(
            [[3.0 * (y[0] - 1.0) ** 2]]
        ),
        obj_hess_control_control=lambda y, u: sp.csr_array(
            [[3.0 * u[0] ** 2]]
        ),
        obj_hess_state_control=lambda y, u: sp.csr_array((1, 1)),
        is_obj_hess_const=False,
        is_obj_hess_block_diagonal=True,
    )


def _quartic_prox(value, step, target=0.0):
    """Prox of ``(x-target)^4/4`` by scalar Newton iterations."""
    value = np.asarray(value, dtype=float).reshape(-1)
    x = value.copy()
    for _ in range(30):
        delta = x - target
        update = (x - value + step * delta**3) / (
            1.0 + 3.0 * step * delta**2
        )
        x -= update
        if np.linalg.norm(update, np.inf) <= 1e-14:
            break
    return x


def _semilinear_problem(*, constrained=True):
    """Manufactured ``y+c*y^3-u-rhs=0`` problem."""
    n = 3
    c = 0.15
    alpha = 0.2
    y_star = np.array([0.20, -0.10, 0.30])
    if constrained:
        lower = np.full(n, -0.30)
        upper = np.full(n, 0.40)
        u_star = np.array([lower[0], 0.10, upper[2]])
        reduced_grad = np.array([0.08, 0.0, -0.08])
    else:
        lower = upper = None
        u_star = np.array([-0.20, 0.10, 0.30])
        reduced_grad = np.zeros(n)
    p_star = alpha * u_star - reduced_grad
    ey_diag = 1.0 + 3.0 * c * y_star**2
    target = y_star + ey_diag * p_star
    rhs = y_star + c * y_star**3 - u_star
    I = sp.identity(n, format="csr")
    pde = PDENonlinear(
        num_state_dof=n,
        residual=lambda y, u: y + c * y**3 - u - rhs,
        jac_state=lambda y, u: sp.diags(
            1.0 + 3.0 * c * y**2, format="csr"
        ),
        jac_control=lambda y, u: [-I],
        control_block_sizes=[n],
        state_lump_diag=np.ones(n),
        control_lump_diags=[np.ones(n)],
        control_mass_mat=[I],
        hess_state_state=lambda y, u, p: sp.diags(
            6.0 * c * y * p, format="csr"
        ),
        default_solver="direct",
    )
    constraint = None
    if constrained:
        constraint = ControlConstraint([lower], [upper])
    problem = OCProblem(
        pde,
        _quad_objective(target, [n], [alpha]),
        constraint,
    )
    return problem, y_star, u_star, p_star


def _two_block_problem():
    n = 2
    c = 0.1
    B1 = sp.identity(n, format="csr")
    B2 = 0.5 * sp.identity(n, format="csr")
    rhs = np.array([0.1, -0.2])
    I = sp.identity(n, format="csr")
    pde = PDENonlinear(
        num_state_dof=n,
        residual=lambda y, u: (
            y + c * y**3 - B1 @ u[:n] - B2 @ u[n:] - rhs
        ),
        jac_state=lambda y, u: sp.diags(
            1.0 + 3.0 * c * y**2, format="csr"
        ),
        jac_control=lambda y, u: [-B1, -B2],
        control_block_sizes=[n, n],
        state_lump_diag=np.ones(n),
        control_lump_diags=[np.ones(n), np.ones(n)],
        control_mass_mat=[I, I],
        default_solver="direct",
    )
    lower = [np.array([-0.15, -0.10]), np.array([-0.40, -0.30])]
    upper = [np.array([0.25, 0.20]), np.array([0.50, 0.35])]
    problem = OCProblem(
        pde,
        _quad_objective(np.array([0.7, -0.4]), [n, n], [0.2, 0.4]),
        ControlConstraint(lower, upper),
    )
    return problem, np.concatenate(lower), np.concatenate(upper)


def _make_solver(problem, **kwargs):
    defaults = dict(
        stepsize="classical",
        pdesol_op_norm=1.2,
        max_iter=1500,
        rtol=0.0,
        atol=2e-9,
        pde_tol=1e-11,
        verbose=False,
    )
    defaults.update(kwargs)
    return CPNonlinear(problem, **defaults)


class TestCPNonlinearAccuracy:
    @pytest.mark.parametrize("mode", ["full", "linearized"])
    def test_manufactured_semilinear_solution(self, mode):
        problem, y_star, u_star, p_star = _semilinear_problem()
        cp = _make_solver(problem, dual_state_mode=mode)
        sol = cp.solve()
        n = problem.pde.num_state_dof
        y, u, p = sol[:n], sol[n:2 * n], sol[2 * n:3 * n]

        assert cp.converged
        assert np.linalg.norm(y - y_star, np.inf) < 2e-7
        assert np.linalg.norm(u - u_star, np.inf) < 2e-7
        assert np.linalg.norm(p - p_star, np.inf) < 3e-7
        assert np.linalg.norm(problem.pde.residual(y, u)) < cp.pde_tol
        assert np.all(u >= -0.30 - 1e-12)
        assert np.all(u <= 0.40 + 1e-12)
        assert cp.kkt_residual().relative_residual < 2e-6

    @pytest.mark.parametrize("mode", ["full", "linearized"])
    def test_linear_embedding_matches_linear_cp(self, mode):
        linear_problem, nonlinear_problem = _linear_embedding_problem()
        kwargs = dict(
            stepsize=(0.8, 0.5),
            max_iter=1000,
            rtol=0.0,
            atol=1e-10,
            pde_tol=1e-12,
            verbose=False,
        )
        linear_cp = CPLinear(linear_problem, **kwargs)
        nonlinear_cp = CPNonlinear(
            nonlinear_problem, dual_state_mode=mode, **kwargs
        )
        sol_linear = linear_cp.solve()
        sol_nonlinear = nonlinear_cp.solve()

        assert linear_cp.converged and nonlinear_cp.converged
        assert np.allclose(sol_nonlinear, sol_linear, rtol=2e-9, atol=2e-9)

    def test_unconstrained_and_two_control_blocks(self):
        unconstrained, _, _, _ = _semilinear_problem(constrained=False)
        cp_free = _make_solver(unconstrained)
        sol_free = cp_free.solve()
        assert cp_free.converged
        assert cp_free.multiplier is not None
        assert np.linalg.norm(cp_free.multiplier, np.inf) < 2e-7

        problem, lower, upper = _two_block_problem()
        cp_blocks = _make_solver(problem, pdesol_op_norm=1.5, atol=1e-8)
        sol_blocks = cp_blocks.solve()
        n_y = problem.pde.num_state_dof
        n_u = problem.pde.num_control_dof
        control = sol_blocks[n_y:n_y + n_u]
        assert cp_blocks.converged
        assert np.all(control >= lower - 1e-12)
        assert np.all(control <= upper + 1e-12)
        assert np.linalg.norm(
            problem.pde.residual(sol_blocks[:n_y], control)
        ) < cp_blocks.pde_tol


class TestCPNonlinearDerivatives:
    def test_solution_derivative_adjoint_identity_and_tangent_accuracy(self):
        problem, _, _, _ = _semilinear_problem()
        cp = _make_solver(problem, max_iter=2)
        u = np.array([-0.12, 0.06, 0.22])
        y = cp._forward_solve(u)
        direction = np.array([0.30, -0.20, 0.15])
        mu = np.array([-0.40, 0.25, 0.10])

        delta_y = cp._linearized_state_solve(y, u, direction)
        _, adjoint_action = cp._apply_solution_derivative_adjoint(y, u, mu)
        assert np.isclose(
            mu @ delta_y,
            cp._control_space.inner(adjoint_action, direction),
            rtol=1e-11,
            atol=1e-12,
        )

        errors = []
        for eps in (1e-3, 5e-4):
            y_eps = cp._forward_solve(u + eps * direction, y0=y)
            errors.append(np.linalg.norm(y_eps - y - eps * delta_y))
        assert errors[1] < 0.3 * errors[0]

    def test_full_and_linearized_dual_states_differ_but_carried_state_is_exact(self):
        problem, _, _, _ = _semilinear_problem()
        solvers = {}
        for mode in ("full", "linearized"):
            cp = _make_solver(
                problem,
                dual_state_mode=mode,
                iter_init={
                    "u": np.array([-0.08, 0.04, 0.12]),
                    "mu": np.array([0.15, -0.10, 0.08]),
                },
                max_iter=1,
                atol=0.0,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                sol = cp.solve()
            n = problem.pde.num_state_dof
            assert np.linalg.norm(problem.pde.residual(sol[:n], sol[n:2 * n])) < 1e-11
            solvers[mode] = cp

        assert not np.allclose(solvers["full"].dual, solvers["linearized"].dual)
        assert solvers["full"].n_state_solves == 3
        assert solvers["full"].n_linearized_state_solves == 0
        assert solvers["linearized"].n_state_solves == 2
        assert solvers["linearized"].n_linearized_state_solves == 1
        # One iteration adjoint plus coherent output reconstruction.
        assert solvers["full"].n_adjoint_solves == 2
        assert solvers["linearized"].n_adjoint_solves == 2

    def test_full_mode_reuses_exact_dual_state_when_theta_is_zero(self):
        problem, _, _, _ = _semilinear_problem()
        cp = _make_solver(
            problem,
            dual_state_mode="full",
            theta=0.0,
            max_iter=1,
            atol=0.0,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            sol = cp.solve()

        n = problem.pde.num_state_dof
        assert cp.n_state_solves == 2
        assert np.linalg.norm(problem.pde.residual(sol[:n], sol[n:2 * n])) < 1e-11


class TestCPNonlinearInitializationAndStopping:
    def test_state_warm_start_and_p_to_mu_conversion(self, monkeypatch):
        _, problem = _linear_embedding_problem()
        pde = problem.pde
        A = pde.linear_state_op
        B = pde.linear_control_ops[0]
        rhs = pde.rhs_vec
        seen_y0 = []

        def state_solver(u, y0=None, **kwargs):
            seen_y0.append(None if y0 is None else np.asarray(y0).copy())
            return np.linalg.solve(A.toarray(), B @ u + rhs)

        pde.state_solver = state_solver
        pde._state_solver_fwd_kwargs = frozenset({"y0", "tol", "max_iter"})
        y_warm = np.array([7.0, 8.0, 9.0])
        u0 = np.array([0.1, -0.05])
        p0 = np.array([0.2, -0.3, 0.4])
        cp = _make_solver(
            problem,
            iter_init={"y": y_warm, "u": u0, "p": p0},
            stepsize=(0.1, 0.1),
            max_iter=1,
            atol=0.0,
        )
        first_mu = []
        original = cp._apply_solution_derivative_adjoint

        def record(y, u, mu, w=None):
            first_mu.append(mu.copy())
            return original(y, u, mu, w=w)

        monkeypatch.setattr(cp, "_apply_solution_derivative_adjoint", record)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            cp.solve()
        assert np.array_equal(seen_y0[0], y_warm)
        y_feasible = np.linalg.solve(A.toarray(), B @ u0 + rhs)
        expected_mu = -problem.pde.apply_jac_state_T(y_feasible, u0, p0)
        assert np.allclose(first_mu[0], expected_mu)

    def test_explicit_mu_precedes_p(self, monkeypatch):
        problem, _, _, _ = _semilinear_problem()
        p0 = np.array([1.0, 2.0, 3.0])
        mu0 = np.array([-0.3, 0.2, 0.4])
        cp = _make_solver(
            problem,
            iter_init={"p": p0, "mu": mu0},
            max_iter=1,
            atol=0.0,
        )
        observed = []
        original = cp._apply_solution_derivative_adjoint

        def record(y, u, mu, w=None):
            observed.append(mu.copy())
            return original(y, u, mu, w=w)

        monkeypatch.setattr(cp, "_apply_solution_derivative_adjoint", record)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            cp.solve()
        assert np.array_equal(observed[0], mu0)

    def test_inexact_state_hook_cannot_trigger_iterate_convergence(self):
        I = sp.identity(1, format="csr")
        Z = sp.csr_matrix((1, 1))
        pde = PDENonlinear(
            num_state_dof=1,
            residual=lambda y, u: y - 1.0,
            jac_state=lambda y, u: I,
            jac_control=lambda y, u: [Z],
            control_block_sizes=[1],
            state_lump_diag=np.ones(1),
            control_lump_diags=[np.ones(1)],
            control_mass_mat=[I],
            state_solver=lambda u, **kwargs: np.zeros(1),
            default_solver="direct",
        )
        problem = OCProblem(
            pde, _quad_objective(np.zeros(1), [1], [1.0]), None
        )
        cp = CPNonlinear(
            problem,
            stepsize=(0.5, 0.5),
            max_iter=1,
            rtol=1e-6,
            atol=1e-8,
            pde_tol=1e-10,
            verbose=False,
        )
        cp.solve()
        assert not cp.converged

    @pytest.mark.parametrize("criterion", ["kkt", "both"])
    def test_kkt_stopping_uses_coherent_adjoint(self, criterion):
        problem, _, _, _ = _semilinear_problem()
        cp = _make_solver(
            problem,
            stop_criterion=criterion,
            rtol=2e-6,
            atol=1e-9,
        )
        sol = cp.solve()
        assert cp.converged
        n = problem.pde.num_state_dof
        y, u, p = sol[:n], sol[n:2 * n], sol[2 * n:3 * n]
        assert np.linalg.norm(
            problem.pde.apply_jac_state_T(y, u, p) + cp.dual
        ) < 1e-11
        if criterion == "kkt":
            assert cp.kkt_residual().converged
        assert cp.n_kkt_extra_solves == cp.last_iter + 1


class TestCPNonlinearHistoryAndGuardrails:
    def test_history_payload_and_disabled_helper(self, monkeypatch):
        problem, _, _, _ = _semilinear_problem()
        cp = _make_solver(problem, max_iter=2, atol=0.0)

        def fail(*args, **kwargs):
            raise AssertionError("history helper should not be called")

        monkeypatch.setattr(cp, "_record_iteration_history", fail)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            cp.solve()

        cp_hist = _make_solver(
            problem,
            dual_state_mode="linearized",
            max_iter=2,
            atol=0.0,
            record_history=True,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            cp_hist.solve()
        first = cp_hist.history.records[0]
        assert np.isinf(first.aux["relchg_u"])
        assert np.isinf(first.aux["relchg_mu"])
        last = cp_hist.history.records[-1]
        assert last.aux["n_state_solves"] == cp_hist.n_state_solves
        assert (
            last.aux["n_linearized_state_solves"]
            == cp_hist.n_linearized_state_solves
        )
        assert last.aux["n_adjoint_solves"] == cp_hist.n_adjoint_solves - 1

    def test_stepsize_contract(self):
        problem, _, _, _ = _semilinear_problem()
        explicit = CPNonlinear(
            problem, stepsize=(0.3, 0.7), verbose=False
        )
        assert explicit.tau == 0.3 and explicit.sigma == 0.7
        assert explicit.pdesol_op_norm_used is None

        bounded = CPNonlinear(
            problem,
            stepsize=None,
            pdesol_op_norm=1.4,
            verbose=False,
        )
        assert np.isclose(bounded.tau * bounded.sigma * 1.4**2, 0.9)
        assert np.isclose(bounded.tau / bounded.sigma, 1.0 / 0.2)

        with pytest.raises(ValueError, match="cannot infer"):
            CPNonlinear(problem, stepsize="classical", verbose=False)
        with pytest.raises(ValueError, match="linear CP"):
            CPNonlinear(
                problem,
                stepsize="enlarged",
                pdesol_op_norm=1.0,
                verbose=False,
            )
        for bad in ((0.0, 1.0), (1.0, np.inf), (-1.0, 1.0)):
            with pytest.raises(ValueError, match="positive and finite"):
                CPNonlinear(problem, stepsize=bad, verbose=False)

    def test_lumped_mass_controls_prox_with_euclidean_explicit_step(self):
        # The explicit solution-derivative step remains Euclidean, while the
        # built-in quadratic prox deliberately uses the supplied control lump.
        problem = _scalar_linear_problem(control_mass=4.0)
        cp = CPNonlinear(
            problem,
            stepsize=(0.1, 0.1),
            inner_product="euclidean",
            max_iter=2000,
            rtol=0.0,
            atol=1e-11,
            pde_tol=1e-12,
            verbose=False,
        )
        sol = cp.solve()

        assert cp.converged
        assert cp._control_space.is_euclidean
        assert np.allclose(cp._lam_u, 1.0)
        assert np.isclose(sol[1], 0.5, atol=1e-9)

    def test_affine_prox_uses_lump_but_explicit_step_uses_mass(self):
        I = sp.identity(2, format="csr")
        R = sp.csr_matrix([[2.0, 1.0], [1.0, 2.0]])
        lump = np.array([3.0, 3.0])
        alpha = 0.4
        c = np.array([4.0, 5.0])
        pde = PDENonlinear(
            num_state_dof=2,
            residual=lambda y, u: np.zeros(2),
            jac_state=None,
            jac_control=None,
            control_block_sizes=[2],
            state_lump_diag=np.ones(2),
            control_lump_diags=[lump],
            control_mass_mat=[R],
            lhs_mat=I,
            control_ops=[I],
            default_solver="direct",
        )
        objective = Objective(
            obj=lambda y, u: 0.5 * float(y @ y) + (
                0.5 * alpha * float(u @ (R @ u)) - float(c @ u)
            ),
            obj_grad_state=lambda y, u: y,
            obj_grad_control=lambda y, u: alpha * (R @ u) - c,
            obj_hess_state_state=lambda y, u: I,
            obj_hess_control_control=lambda y, u: alpha * R,
            obj_hess_state_control=lambda y, u: sp.csr_matrix((2, 2)),
            is_obj_hess_const=True,
            is_obj_hess_block_diagonal=True,
            obj_hess_state_state_lump=lambda y, u: np.ones(2),
            obj_hess_control_control_lump=lambda y, u: alpha * lump,
        )
        cp = CPNonlinear(
            OCProblem(pde, objective, None),
            stepsize=(0.1, 0.1),
            verbose=False,
        )

        assert np.allclose(cp._lam_u, alpha)
        assert np.allclose(cp._c_tilde, c / lump)
        _, explicit = cp._apply_solution_derivative_adjoint(
            np.zeros(2), np.zeros(2), c
        )
        expected_explicit = np.linalg.solve(R.toarray(), c)
        assert np.allclose(explicit, expected_explicit)
        assert not np.allclose(cp._c_tilde, expected_explicit)

    @pytest.mark.parametrize(
        ("state_weight", "control_weight", "block"),
        [(-1.0, 1.0, "state"), (1.0, -1.0, "control")],
    )
    def test_negative_quadratic_curvature_is_rejected(
        self, state_weight, control_weight, block
    ):
        problem = _scalar_linear_problem(
            state_weight=state_weight, control_weight=control_weight
        )
        with pytest.raises(ValueError, match=f"non-negative {block} curvature"):
            CPNonlinear(problem, stepsize=(0.2, 0.2), verbose=False)

    def test_type_mode_and_objective_guardrails(self):
        linear, nonlinear = _linear_embedding_problem()
        with pytest.raises(TypeError, match="PDENonlinear"):
            CPNonlinear(linear, stepsize=(0.2, 0.2), verbose=False)
        with pytest.raises(ValueError, match="dual_state_mode"):
            CPNonlinear(
                nonlinear,
                stepsize=(0.2, 0.2),
                dual_state_mode="tangent",
                verbose=False,
            )
        with pytest.raises(ValueError, match="linear PDEs only"):
            CPNonlinear(
                nonlinear,
                stepsize=(0.2, 0.2),
                kkt_residual_mode="linear",
                verbose=False,
            )

        _, nonquad = _linear_embedding_problem()
        nonquad.obj.is_obj_hess_const = False
        with pytest.raises(ValueError, match="quadratic"):
            CPNonlinear(nonquad, stepsize=(0.2, 0.2), verbose=False)

        _, coupled = _linear_embedding_problem()
        coupled.obj.is_obj_hess_block_diagonal = False
        with pytest.raises(ValueError, match="separable"):
            CPNonlinear(coupled, stepsize=(0.2, 0.2), verbose=False)

    @pytest.mark.parametrize("dual_state_mode", ["full", "linearized"])
    def test_general_convex_objective_with_user_proximal_maps(
        self, dual_state_mode
    ):
        problem = _scalar_linear_problem()
        problem.obj = _quartic_objective()
        problem.control_constraint = ControlConstraint(
            [np.array([-0.25])], [np.array([0.40])]
        )
        control_steps = []
        state_steps = []

        def prox_control(value, step):
            control_steps.append(step)
            return np.clip(_quartic_prox(value, step), -0.25, 0.40)

        def prox_state(value, step):
            state_steps.append(step)
            return _quartic_prox(value, step, target=1.0)

        cp = CPNonlinear(
            problem,
            stepsize=(0.4, 0.4),
            prox_control=prox_control,
            prox_state=prox_state,
            dual_state_mode=dual_state_mode,
            max_iter=2000,
            rtol=0.0,
            atol=1e-10,
            pde_tol=1e-12,
            verbose=False,
        )
        sol = cp.solve()

        assert cp.converged
        assert np.allclose(sol[:2], [0.40, 0.40], atol=2e-9)
        assert len(control_steps) == cp.last_iter + 1
        assert len(state_steps) == cp.last_iter + 1
        assert np.allclose(control_steps, cp.tau)
        assert np.allclose(state_steps, 1.0 / cp.sigma)

    def test_nonquadratic_objective_requires_both_proximal_maps(self):
        problem = _scalar_linear_problem()
        problem.obj = _quartic_objective()
        with pytest.raises(ValueError, match="both prox_control and prox_state"):
            CPNonlinear(
                problem,
                stepsize=(0.2, 0.2),
                prox_state=lambda value, step: value,
                verbose=False,
            )
        with pytest.raises(TypeError, match="prox_control"):
            CPNonlinear(
                _scalar_linear_problem(),
                stepsize=(0.2, 0.2),
                prox_control=1,
                verbose=False,
            )

    @pytest.mark.parametrize("name", ["prox_control", "prox_state"])
    def test_proximal_map_output_dimension_is_validated(self, name):
        cp = CPNonlinear(
            _scalar_linear_problem(),
            stepsize=(0.2, 0.2),
            verbose=False,
            **{name: lambda value, step: np.zeros(2)},
        )
        with pytest.raises(ValueError, match=rf"{name}.*length 1"):
            cp.solve()

    def test_public_lazy_export(self):
        from ocpde.solvers import CPNonlinear as PublicCPNonlinear

        assert PublicCPNonlinear is CPNonlinear
