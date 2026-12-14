"""Focused tests for ADMM on general nonlinear PDE constraints.

The problems are tiny, FEniCS-free algebraic discretisations with the
derivative structure of the elliptic benchmarks.
"""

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
    StateQuadTerm,
)
from ocpde.solvers.admm_nonlinear import ADMMNonlinear
from ocpde.solvers.admm_nonlinear.subproblem import (
    ADMMShiftState,
    make_subproblem_objective,
)
from ocpde.solvers.kkt_hilbert import KKTResult


def _quad_objective(target, block_sizes, alphas):
    """Identity-mass tracking/control objective for small algebraic tests."""
    target = np.asarray(target, dtype=float)
    I_y = sp.identity(target.size, format="csr")
    return QuadObjective(
        state_terms=[StateQuadTerm(1.0, I_y, target, np.ones(target.size))],
        control_terms=[
            ControlQuadTerm(
                alpha, sp.identity(n, format="csr"), np.ones(n)
            )
            for n, alpha in zip(block_sizes, alphas)
        ],
    )


def _semilinear_problem(*, constrained=True, control_metric=None):
    """Manufactured ``y + c*y**3 - u - f = 0`` optimal control problem."""
    n = 3
    c = 0.15
    alpha = 0.2
    y_star = np.array([0.20, -0.10, 0.30])
    if constrained:
        lower = np.full(n, -0.30)
        upper = np.full(n, 0.40)
        u_star = np.array([lower[0], 0.10, upper[2]])
        # Reduced-gradient signs appropriate at lower/interior/upper bounds.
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
    control_metric = (
        np.ones(n)
        if control_metric is None
        else np.asarray(control_metric, dtype=float)
    )
    R = sp.diags(control_metric, format="csr")
    pde = PDENonlinear(
        num_state_dof=n,
        residual=lambda y, u: y + c * y**3 - u - rhs,
        jac_state=lambda y, u: sp.diags(1.0 + 3.0 * c * y**2, format="csr"),
        jac_control=lambda y, u: [-I],
        control_block_sizes=[n],
        state_lump_diag=np.ones(n),
        control_lump_diags=[control_metric],
        control_mass_mat=[R],
        hess_state_state=lambda y, u, p: sp.diags(
            6.0 * c * y * p, format="csr"
        ),
        hess_state_state_lump=lambda y, u, p: 6.0 * c * y * p,
        default_solver="direct",
    )
    constraint = None
    if constrained:
        constraint = ControlConstraint([lower], [upper])
    problem = OCProblem(
        pde=pde,
        obj=_quad_objective(target, [n], [alpha]),
        control_constraint=constraint,
    )
    return problem, y_star, u_star, p_star


def _bilinear_problem():
    """Manufactured ``A*y + y*u - f = 0`` problem (state-dependent E_u)."""
    n = 3
    alpha = 0.15
    A_diag = np.array([2.0, 2.5, 3.0])
    y_star = np.array([0.50, 0.40, 0.30])
    lower = np.full(n, -0.20)
    upper = np.full(n, 0.45)
    u_star = np.array([lower[0], 0.10, upper[2]])
    reduced_grad = np.array([0.05, 0.0, -0.05])
    p_star = (reduced_grad - alpha * u_star) / y_star
    target = y_star + (A_diag + u_star) * p_star
    rhs = A_diag * y_star + y_star * u_star
    I = sp.identity(n, format="csr")
    pde = PDENonlinear(
        num_state_dof=n,
        residual=lambda y, u: A_diag * y + y * u - rhs,
        jac_state=lambda y, u: sp.diags(A_diag + u, format="csr"),
        jac_control=lambda y, u: [sp.diags(y, format="csr")],
        control_block_sizes=[n],
        state_lump_diag=np.ones(n),
        control_lump_diags=[np.ones(n)],
        control_mass_mat=[I],
        hess_state_control=lambda y, u, p: sp.diags(p, format="csr"),
        hess_state_control_lump=lambda y, u, p: p.copy(),
        default_solver="direct",
    )
    problem = OCProblem(
        pde=pde,
        obj=_quad_objective(target, [n], [alpha]),
        control_constraint=ControlConstraint([lower], [upper]),
    )
    return problem, y_star, u_star


def _two_block_problem():
    """Two independently bounded controls coupled by distinct operators."""
    n = 2
    c = 0.1
    B1 = sp.identity(n, format="csr")
    B2 = 0.5 * sp.identity(n, format="csr")
    target = np.array([0.7, -0.4])
    rhs = np.array([0.1, -0.2])
    I = sp.identity(n, format="csr")
    pde = PDENonlinear(
        num_state_dof=n,
        residual=lambda y, u: (
            y + c * y**3 - B1 @ u[:n] - B2 @ u[n:] - rhs
        ),
        jac_state=lambda y, u: sp.diags(1.0 + 3.0 * c * y**2, format="csr"),
        jac_control=lambda y, u: [-B1, -B2],
        control_block_sizes=[n, n],
        state_lump_diag=np.ones(n),
        control_lump_diags=[np.ones(n), np.ones(n)],
        control_mass_mat=[I, I],
        hess_state_state=lambda y, u, p: sp.diags(
            6.0 * c * y * p, format="csr"
        ),
        default_solver="direct",
    )
    lower = [np.array([-0.15, -0.10]), np.array([-0.40, -0.30])]
    upper = [np.array([0.25, 0.20]), np.array([0.50, 0.35])]
    problem = OCProblem(
        pde=pde,
        obj=_quad_objective(target, [n, n], [0.2, 0.4]),
        control_constraint=ControlConstraint(lower, upper),
    )
    return problem, np.concatenate(lower), np.concatenate(upper)


def _control_only_problem(*, constrained):
    """One-DOF problem whose state is independent of the control."""
    I = sp.identity(1, format="csr")
    Z = sp.csr_matrix((1, 1))
    pde = PDENonlinear(
        num_state_dof=1,
        residual=lambda y, u: np.asarray(y),
        jac_state=lambda y, u: I,
        jac_control=lambda y, u: [Z],
        control_block_sizes=[1],
        state_lump_diag=np.ones(1),
        control_lump_diags=[np.ones(1)],
        control_mass_mat=[I],
        default_solver="direct",
    )
    constraint = (
        ControlConstraint([np.array([-1.0])], [np.array([1.0])])
        if constrained
        else None
    )
    return OCProblem(
        pde=pde,
        obj=_quad_objective(np.zeros(1), [1], [1.0]),
        control_constraint=constraint,
    )


def _solve(problem, solver="gd", **kwargs):
    opts = {"max_iter": 250}
    opts.update(kwargs.pop("subproblem_solver_opts", {}))
    solver_kwargs = dict(
        max_iter=150,
        rtol=0.0,
        atol=2e-7,
        beta=0.5,
        subproblem_tol=1e-5,
        subproblem_solver=solver,
        subproblem_solver_opts=opts,
        verbose=False,
    )
    solver_kwargs.update(kwargs)
    admm = ADMMNonlinear(problem, **solver_kwargs)
    return admm.solve(), admm


class TestShiftedReducedGradient:
    @pytest.mark.parametrize("builder", [_semilinear_problem, _bilinear_problem])
    def test_finite_difference_and_kkt_sign(self, builder):
        problem = builder()[0]
        n_u = problem.pde.num_control_dof
        u = np.linspace(-0.08, 0.12, n_u)
        z = np.linspace(0.05, -0.03, n_u)
        lam = np.linspace(-0.04, 0.02, n_u)
        shift = ADMMShiftState(z=z, lam=lam, beta=0.7)
        shifted = make_subproblem_objective(
            problem.obj, problem.pde.control_lump_concat, shift
        )

        y = problem.pde.state_solve(u)
        p = problem.pde.adjoint_solve(
            y, u, -shifted.obj_grad_state(y, u)
        )
        grad = (
            shifted.obj_grad_control(y, u)
            + problem.pde.apply_jac_control_T(y, u, p)
        )
        direction = np.linspace(0.3, -0.2, n_u)
        h = 1e-6

        def reduced_value(control):
            state = problem.pde.state_solve(control, y0=y)
            return shifted.obj(state, control)

        fd = (reduced_value(u + h * direction)
              - reduced_value(u - h * direction)) / (2.0 * h)
        assert fd == pytest.approx(float(grad @ direction), rel=2e-6, abs=1e-9)


class TestADMMNonlinearSemilinear:
    def test_default_accuracy_and_coherent_projected_output(self):
        problem, y_star, u_star, _ = _semilinear_problem()
        admm = ADMMNonlinear(
            problem,
            max_iter=150,
            rtol=0.0,
            atol=2e-7,
            beta=0.5,
            subproblem_solver_opts={"max_iter": 300},
            verbose=False,
        )
        sol = admm.solve()
        n = problem.pde.num_state_dof
        y, u, p = sol[:n], sol[n:2 * n], sol[2 * n:3 * n]

        assert admm.converged
        assert admm.inner_converged_all
        np.testing.assert_allclose(u, admm.z, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(u, u_star, atol=2e-5)
        np.testing.assert_allclose(y, y_star, atol=2e-5)
        assert np.linalg.norm(problem.pde.residual(y, u), np.inf) < 1e-10
        adj = (
            problem.obj.obj_grad_state(y, u)
            + problem.pde.jac_state(y, u).T @ p
        )
        assert np.linalg.norm(adj, np.inf) < 1e-10
        assert admm.total_pde_solves > 0

    @pytest.mark.parametrize("inner_solver", ["gd", "ncg", "lbfgs"])
    def test_all_first_order_inner_solvers(self, inner_solver):
        problem, _, u_star, _ = _semilinear_problem()
        sol, admm = _solve(
            problem, inner_solver, atol=5e-6, subproblem_tol=1e-5
        )
        n = problem.pde.num_state_dof
        assert admm.converged
        assert admm.last_inner_grad_norm <= 1e-5
        np.testing.assert_allclose(sol[n:2 * n], u_star, atol=3e-5)


class TestADMMNonlinearAdditionalStructures:
    def test_bilinear_state_dependent_control_jacobian(self):
        problem, y_star, u_star = _bilinear_problem()
        sol, admm = _solve(problem, "lbfgs")
        n = problem.pde.num_state_dof
        assert admm.converged
        np.testing.assert_allclose(sol[n:2 * n], u_star, atol=4e-5)
        np.testing.assert_allclose(sol[:n], y_star, atol=4e-5)

    def test_two_control_blocks_and_per_block_projection(self):
        problem, lower, upper = _two_block_problem()
        sol, admm = _solve(
            problem,
            "lbfgs",
            atol=1e-6,
        )
        n_y = problem.pde.num_state_dof
        n_u = problem.pde.num_control_dof
        y = sol[:n_y]
        u = sol[n_y:n_y + n_u]
        assert admm.converged
        assert problem.pde.control_block_sizes == (2, 2)
        assert np.all(u >= lower - 1e-12)
        assert np.all(u <= upper + 1e-12)
        np.testing.assert_allclose(u, admm.z, atol=0.0, rtol=0.0)
        assert np.linalg.norm(problem.pde.residual(y, u), np.inf) < 1e-10


class TestADMMNonlinearInnerCertification:
    def test_certificate_uses_the_selected_control_dual_norm(self):
        metric = np.array([2.0, 3.0, 5.0])
        problem, _, _, _ = _semilinear_problem(control_metric=metric)
        admm = ADMMNonlinear(
            problem,
            max_iter=1,
            rtol=0.0,
            atol=1e-20,
            beta=0.5,
            subproblem_tol=1e-5,
            subproblem_solver="lbfgs",
            subproblem_solver_opts={"max_iter": 200},
            clip_control=False,
            record_history=True,
            verbose=False,
        )
        sol = admm.solve()
        n = problem.pde.num_state_dof
        y, u, p = sol[:n], sol[n:2 * n], sol[2 * n:3 * n]

        # The first subproblem starts from z=lambda=0.  Its gradient includes
        # the lumped penalty, while its norm uses the selected consistent
        # control Gram (diag(metric) in this test).
        grad = (
            problem.obj.obj_grad_control(y, u)
            + problem.pde.apply_jac_control_T(y, u, p)
            + 0.5 * metric * u
        )
        expected = float(np.sqrt(np.sum(grad**2 / metric)))
        recorded = admm.history.records[0].aux["inner_grad_norm"]
        assert recorded == pytest.approx(expected, rel=1e-12, abs=1e-14)

    def test_tolerance_schedule_is_zero_based_and_recorded(self):
        problem, _, _, _ = _semilinear_problem()
        seen = []

        def schedule(k):
            seen.append(k)
            return 1e-6 * 0.5**k

        admm = ADMMNonlinear(
            problem,
            max_iter=3,
            rtol=0.0,
            atol=1e-15,
            beta=0.5,
            subproblem_tol=schedule,
            subproblem_solver_opts={
                "max_iter": 100,
                # These reserved values must be overwritten by ADMM.
                "rtol": 0.9,
                "atol": 1.0,
                "inner_product": "euclidean",
                "iter_init": {"u": np.full(3, 99.0)},
            },
            record_history=True,
            verbose=False,
        )
        admm.solve()
        assert seen == list(range((admm.last_iter or 0) + 1))
        assert admm.history is not None
        for k, rec in enumerate(admm.history.records):
            assert rec.aux["inner_tol"] == pytest.approx(1e-6 * 0.5**k)
            assert rec.aux["inner_grad_norm"] <= rec.aux["inner_tol"]
            assert rec.aux["inner_converged"] == 1.0

    def test_gd_recognizes_already_converged_warm_start(self):
        problem, y_star, u_star, _ = _semilinear_problem(constrained=False)
        admm = ADMMNonlinear(
            problem,
            iter_init={"y": y_star, "u": u_star, "z": u_star},
            max_iter=1,
            rtol=0.0,
            atol=1e-8,
            beta=0.5,
            subproblem_tol=1e-8,
            subproblem_solver_opts={"max_iter": 0},
            record_history=True,
            verbose=False,
        )
        admm.solve()
        rec = admm.history.records[0]
        assert rec.aux["inner_iter"] == 0.0
        assert rec.aux["inner_solver_converged"] == 1.0
        assert rec.aux["inner_converged"] == 1.0
        assert admm.converged
        assert admm.n_inner_failures == 0

    def test_independent_certificate_overrides_false_inner_flag(self, monkeypatch):
        import ocpde.solvers.admm_nonlinear.solver as solver_module

        real_factory = solver_module.make_inner_solver

        def falsely_reporting_factory(*args, **kwargs):
            inner = real_factory(*args, **kwargs)
            real_solve = inner.solve

            def solve_and_report_failure():
                result = real_solve()
                inner.converged = False
                return result

            inner.solve = solve_and_report_failure
            return inner

        monkeypatch.setattr(
            solver_module, "make_inner_solver", falsely_reporting_factory
        )
        problem, y_star, u_star, _ = _semilinear_problem(constrained=False)
        admm = ADMMNonlinear(
            problem,
            iter_init={"y": y_star, "u": u_star, "z": u_star},
            max_iter=1,
            rtol=0.0,
            atol=1e-8,
            beta=0.5,
            subproblem_tol=1e-8,
            subproblem_solver_opts={"max_iter": 2},
            record_history=True,
            verbose=False,
        )
        admm.solve()
        rec = admm.history.records[0]
        assert rec.aux["inner_solver_converged"] == 0.0
        assert rec.aux["inner_converged"] == 1.0
        assert admm.converged
        assert admm.n_inner_failures == 0

    def test_failed_inner_solve_warns_continues_and_gates_outer_stop(self):
        problem, _, _, _ = _semilinear_problem()
        admm = ADMMNonlinear(
            problem,
            max_iter=2,
            rtol=0.0,
            # u=z does satisfy the residual test when max_iter=0 inside.
            atol=1e-12,
            beta=0.5,
            subproblem_tol=1e-14,
            subproblem_solver_opts={"max_iter": 0},
            record_history=True,
            verbose=False,
        )
        with pytest.warns(UserWarning, match="subproblem") as caught:
            admm.solve()
        assert len(caught) == 1
        assert not admm.converged
        assert admm.last_iter == 1
        assert admm.n_inner_failures == 2
        assert admm.inner_converged_all is False
        assert admm.worst_inner_grad_ratio > 1.0
        assert all(
            rec.aux["inner_converged"] == 0.0
            for rec in admm.history.records
        )


class TestADMMNonlinearOutputAndGuardrails:
    def test_history_helper_is_not_called_when_recording_is_disabled(
        self, monkeypatch
    ):
        problem, _, _, _ = _semilinear_problem()
        admm = ADMMNonlinear(
            problem,
            max_iter=1,
            rtol=0.0,
            atol=1e-8,
            beta=0.5,
            subproblem_tol=1e-5,
            subproblem_solver_opts={"max_iter": 200},
            record_history=False,
            verbose=False,
        )

        def forbidden(*args, **kwargs):
            pytest.fail("history helper called while recording was disabled")

        monkeypatch.setattr(admm, "_record_iteration_history", forbidden)
        admm.solve()
        assert admm.history is None

    @pytest.mark.parametrize("stop_criterion", ["residual", "kkt", "both"])
    def test_all_stopping_modes_confirm_a_coherent_solution(
        self, stop_criterion
    ):
        problem, y_star, u_star, _ = _semilinear_problem()
        admm = ADMMNonlinear(
            problem,
            max_iter=150,
            rtol=0.0,
            atol=2e-7,
            beta=0.5,
            subproblem_tol=2e-8,
            subproblem_solver_opts={"max_iter": 300},
            stop_criterion=stop_criterion,
            record_history=True,
            verbose=False,
        )
        sol = admm.solve()
        n = problem.pde.num_state_dof

        assert admm.converged
        np.testing.assert_allclose(sol[n:2 * n], u_star, atol=2e-5)
        np.testing.assert_allclose(sol[:n], y_star, atol=2e-5)
        final_kkt = admm.kkt_residual()
        assert final_kkt.converged
        rec = admm.history.records[-1]
        assert {"r_prim", "r_dual", "ref_p", "ref_d", "tol_p", "tol_d",
                "relres_p", "relres_d"} <= set(rec.aux)
        expected_p = (
            rec.aux["r_prim"] / rec.aux["ref_p"]
            if rec.aux["ref_p"] > 0.0 else float("inf")
        )
        expected_d = (
            rec.aux["r_dual"] / rec.aux["ref_d"]
            if rec.aux["ref_d"] > 0.0 else float("inf")
        )
        assert rec.aux["relres_p"] == expected_p
        assert rec.aux["relres_d"] == expected_d
        if stop_criterion in ("kkt", "both"):
            assert {
                f"kkt_{quantity}_{suffix}"
                for quantity in ("res", "ref", "tol", "relres")
                for suffix in ("y", "p", "u")
            } <= set(rec.aux)
        if stop_criterion == "kkt":
            assert rec.merit == final_kkt.residual
            assert rec.aux["kkt_res_y"] == final_kkt.r_y_norm
            assert rec.aux["kkt_res_p"] == final_kkt.r_p_norm
            assert rec.aux["kkt_res_u"] == final_kkt.r_c_norm
            assert rec.aux["kkt_ref_y"] == final_kkt.ref_y
            assert rec.aux["kkt_ref_p"] == final_kkt.ref_p
            assert rec.aux["kkt_ref_u"] == final_kkt.ref_c
            for suffix in ("y", "p", "u"):
                res = rec.aux[f"kkt_res_{suffix}"]
                ref = rec.aux[f"kkt_ref_{suffix}"]
                assert rec.aux[f"kkt_tol_{suffix}"] == max(
                    admm.rtol * ref, admm.atol
                )
                assert rec.aux[f"kkt_relres_{suffix}"] == (
                    res / ref if ref > 0.0 else float("inf")
                )

    @pytest.mark.parametrize(
        "constrained, clip_control",
        [(False, True), (True, False)],
    )
    def test_kkt_stopping_checks_the_raw_output_control(
        self, constrained, clip_control
    ):
        problem = _control_only_problem(constrained=constrained)
        admm = ADMMNonlinear(
            problem,
            iter_init={"z": np.array([0.5]), "lam": np.array([0.5])},
            max_iter=2,
            rtol=0.0,
            atol=1e-10,
            beta=1.0,
            subproblem_tol=1e-12,
            subproblem_solver="lbfgs",
            subproblem_solver_opts={"max_iter": 20},
            stop_criterion="kkt",
            clip_control=clip_control,
            verbose=False,
        )

        admm.solve()

        # The first sweep has z=0 (KKT) but raw u=0.5 (not KKT), so raw-output
        # modes must continue until the second sweep makes u itself optimal.
        assert admm.converged
        assert admm.last_iter == 1
        assert admm.kkt_residual().converged

    def test_one_sweep_reconstructs_state_and_adjoint_at_z(self):
        problem, _, _, _ = _semilinear_problem()
        admm = ADMMNonlinear(
            problem,
            max_iter=1,
            rtol=0.0,
            atol=1e-20,
            beta=0.05,
            subproblem_tol=1e-9,
            subproblem_solver="lbfgs",
            subproblem_solver_opts={"max_iter": 200},
            clip_control=True,
            verbose=False,
        )
        sol = admm.solve()
        n = problem.pde.num_state_dof
        y, u, p = sol[:n], sol[n:2 * n], sol[2 * n:3 * n]
        np.testing.assert_array_equal(u, admm.z)
        assert np.linalg.norm(admm.unprojected_control - admm.z) > 1e-3
        assert np.linalg.norm(problem.pde.residual(y, u), np.inf) < 1e-10
        adj = problem.obj.obj_grad_state(y, u) + problem.pde.jac_state(y, u).T @ p
        assert np.linalg.norm(adj, np.inf) < 1e-10
        assert admm.n_final_state_solves == 1
        assert admm.n_final_adjoint_solves == 1

    def test_clip_control_false_reports_the_consistent_raw_tuple(self):
        problem, _, _, _ = _semilinear_problem()
        admm = ADMMNonlinear(
            problem,
            max_iter=1,
            rtol=0.0,
            atol=1e-20,
            beta=0.05,
            subproblem_tol=1e-5,
            subproblem_solver="lbfgs",
            subproblem_solver_opts={"max_iter": 200},
            clip_control=False,
            verbose=False,
        )
        sol = admm.solve()
        n = problem.pde.num_state_dof
        y, u = sol[:n], sol[n:2 * n]

        np.testing.assert_array_equal(u, admm.unprojected_control)
        assert np.linalg.norm(u - admm.z) > 1e-3
        assert np.linalg.norm(problem.pde.residual(y, u), np.inf) < 1e-10
        assert admm.n_final_state_solves == 0
        assert admm.n_final_adjoint_solves == 0

    def test_failed_coherent_kkt_candidate_is_not_reused(self, monkeypatch):
        problem, _, _, _ = _semilinear_problem()
        fixed = np.full(problem.pde.num_control_dof, 0.1)
        problem.control_constraint = ControlConstraint([fixed], [fixed])
        admm = ADMMNonlinear(
            problem,
            max_iter=2,
            rtol=0.0,
            atol=1e-8,
            beta=0.5,
            subproblem_tol=1e-5,
            subproblem_solver="lbfgs",
            subproblem_solver_opts={"max_iter": 200},
            stop_criterion="both",
            verbose=False,
        )

        def result(converged):
            value = 0.0 if converged else 1.0
            return KKTResult(
                converged=converged,
                residual=value,
                r_y_norm=value,
                r_p_norm=value,
                r_c_norm=value,
                ref_y=1.0,
                ref_p=1.0,
                ref_c=1.0,
            )

        class MixedCriterion:
            def evaluate(self, *args, **kwargs):
                return result(True)

        residual_checks = iter([False, True])
        monkeypatch.setattr(admm, "_criterion", lambda: MixedCriterion())
        monkeypatch.setattr(admm, "_report_kkt", lambda report: result(False))
        monkeypatch.setattr(
            admm, "_residual_converged", lambda *args: next(residual_checks)
        )
        monkeypatch.setattr(admm, "_is_converged", lambda *args: True)

        sol = admm.solve()
        n_y = problem.pde.num_state_dof
        n_u = problem.pde.num_control_dof
        lam_out = sol[2 * n_y + n_u:]

        np.testing.assert_array_equal(sol[n_y:n_y + n_u], fixed)
        np.testing.assert_allclose(lam_out, admm.multiplier)
        assert admm.n_final_state_solves == 1
        assert admm.n_final_adjoint_solves == 1

    def test_unconstrained_output_needs_no_final_projection_solve(self):
        problem, _, u_star, _ = _semilinear_problem(constrained=False)
        sol, admm = _solve(problem, "lbfgs", record_history=True)
        n = problem.pde.num_state_dof
        assert admm.converged
        np.testing.assert_allclose(sol[n:2 * n], u_star, atol=2e-5)
        np.testing.assert_allclose(sol[n:2 * n], admm.unprojected_control)
        assert admm.n_final_state_solves == 0
        assert admm.n_final_adjoint_solves == 0
        assert all(rec.aux["ref_d"] == 0.0 for rec in admm.history.records)
        assert all(np.isinf(rec.aux["relres_d"]) for rec in admm.history.records)

    @pytest.mark.parametrize("bad_tol", [0.0, -1.0, np.inf, np.nan])
    def test_invalid_scalar_subproblem_tolerance(self, bad_tol):
        problem, _, _, _ = _semilinear_problem()
        with pytest.raises(ValueError, match="subproblem_tol"):
            ADMMNonlinear(problem, subproblem_tol=bad_tol, verbose=False)

    @pytest.mark.parametrize("bad_solver", ["cg", "newton", "bogus"])
    def test_invalid_inner_solver(self, bad_solver):
        problem, _, _, _ = _semilinear_problem()
        with pytest.raises((TypeError, ValueError), match="solver|linear PDE"):
            ADMMNonlinear(problem, subproblem_solver=bad_solver, verbose=False)

    def test_rejects_linear_pde_and_linear_kkt_mode(self):
        problem, _, _, _ = _semilinear_problem()
        n = problem.pde.num_state_dof
        I = sp.identity(n, format="csr")
        linear = OCProblem(
            pde=PDELinear(
                num_state_dof=n,
                lhs_mat=I,
                control_ops=[I],
                rhs_vec=np.zeros(n),
                state_lump_diag=np.ones(n),
                control_lump_diags=[np.ones(n)],
                control_mass_mat=[I],
            ),
            obj=_quad_objective(np.zeros(n), [n], [0.2]),
        )
        with pytest.raises(TypeError, match="PDENonlinear"):
            ADMMNonlinear(linear, verbose=False)
        with pytest.raises(ValueError, match="hilbert"):
            ADMMNonlinear(problem, kkt_residual_mode="linear", verbose=False)

    def test_callable_tolerance_and_beta_outputs_are_validated(self):
        problem, _, _, _ = _semilinear_problem()
        bad_tol = ADMMNonlinear(
            problem,
            max_iter=1,
            subproblem_tol=lambda k: 0.0,
            verbose=False,
        )
        with pytest.raises(ValueError, match="subproblem_tol"):
            bad_tol.solve()

        bad_beta = ADMMNonlinear(
            problem,
            max_iter=1,
            beta=lambda beta, r_prim, r_dual, k: np.nan,
            subproblem_tol=1e-5,
            verbose=False,
        )
        with pytest.raises(ValueError, match="beta"):
            bad_beta.solve()

    def test_adaptive_and_callback_beta_rules(self):
        problem, _, _, _ = _semilinear_problem()
        adaptive = ADMMNonlinear(
            problem,
            max_iter=150,
            rtol=0.0,
            atol=5e-6,
            beta="adaptive",
            subproblem_tol=1e-5,
            subproblem_solver="lbfgs",
            subproblem_solver_opts={"max_iter": 250},
            verbose=False,
        )
        beta_initial = adaptive.beta
        adaptive.solve()
        assert adaptive.converged
        assert adaptive.beta > 0.0
        assert adaptive.beta != beta_initial

        seen = []

        def beta_rule(beta, r_prim, r_dual, iteration):
            seen.append((iteration, r_prim, r_dual))
            return 1.25 * beta

        callback = ADMMNonlinear(
            problem,
            max_iter=2,
            rtol=0.0,
            atol=1e-20,
            beta=beta_rule,
            subproblem_tol=1e-5,
            subproblem_solver="lbfgs",
            subproblem_solver_opts={"max_iter": 200},
            verbose=False,
        )
        callback.solve()
        assert [entry[0] for entry in seen] == [0, 1]
        assert callback.beta > 0.0
        assert all(np.isfinite(entry[1:]).all() for entry in seen)

    def test_repeated_solve_resets_diagnostics_and_continues_raw_iterate(self):
        problem, _, _, _ = _semilinear_problem()
        admm = ADMMNonlinear(
            problem,
            max_iter=1,
            rtol=0.0,
            atol=1e-20,
            beta=0.05,
            subproblem_tol=1e-5,
            subproblem_solver="lbfgs",
            subproblem_solver_opts={"max_iter": 200},
            record_history=True,
            verbose=False,
        )
        first = admm.solve().copy()
        assert admm.n_final_state_solves == 1
        assert admm.n_final_adjoint_solves == 1
        assert len(admm.history.records) == 1

        second = admm.solve()
        assert admm.n_final_state_solves == 1
        assert admm.n_final_adjoint_solves == 1
        assert admm.n_inner_failures == 0
        assert len(admm.history.records) == 1
        assert np.linalg.norm(second - first) > 0.0
