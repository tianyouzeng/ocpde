"""Tests for GradientDescent (no FEniCSx dependencies)."""

import dataclasses

import numpy as np

from ocpde.fem.utils.unit_square_tri_mesh_p1 import UnitSquareTriMeshP1
from ocpde.preconditioners.multigrid import TriangleP1Multigrid
from ocpde.problems import (
    OCProblem,
    PDELinear,
    QuadObjective,
    StateQuadTerm,
    ControlQuadTerm,
)
from ocpde.solvers.line_search.wolfe import StrongWolfe
from ocpde.solvers.linesearch import GradientDescent


ALPHA = 1e-3
DISCRET_LEVEL = 4


def _sin_mode(node):
    return np.sin(np.pi * node[:, 0]) * np.sin(np.pi * node[:, 1])


def _build_problem(alpha=ALPHA, level=DISCRET_LEVEL):
    def rhs_f_expr(node):
        return ((2.0 * np.pi**4 * alpha - 2.0) * _sin_mode(node)).reshape(-1, 1)

    def target_state_expr(node):
        return (5.0 * np.pi**2 * alpha * _sin_mode(node)).reshape(-1, 1)

    fem = UnitSquareTriMeshP1(discret_level=level)
    N = fem.num_free_dof
    K = fem.stiffness_free()
    M_lump = fem.mass_lumped_free()
    M_lump_diag = np.asarray(M_lump.diagonal()).reshape(-1)
    rhs_vec = fem.rhs_vec_free(rhs_f_expr)
    yd_free = fem.nodal_interpolation_free(target_state_expr).reshape(-1, 1)
    multigrid = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
    multigrid.construct_res_list()
    objective = QuadObjective(
        state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_lump,
                                   target_vec=yd_free, mass_lump_diag=M_lump_diag)],
        control_terms=[ControlQuadTerm(weight=alpha, mass_mat=M_lump,
                                       mass_lump_diag=M_lump_diag)],
    )
    pde = PDELinear(
        num_state_dof=N, lhs_mat=K, control_ops=[M_lump], rhs_vec=rhs_vec,
        state_lump_diag=M_lump_diag, control_lump_diags=[M_lump_diag],
        control_mass_mat=[M_lump], precond=multigrid,
    )
    return OCProblem(pde=pde, obj=objective), M_lump, K


def _check_kkt(sol, problem, M_op, alpha, tol):
    N = problem.pde.num_state_dof
    K = problem.pde.lhs_mat
    B = problem.pde.control_op_stacked
    f = problem.pde.rhs_vec
    yd = problem.obj.state_terms[0].target_vec.reshape(-1)
    y_h, u_h, p_h = sol[:N], sol[N:2*N], sol[2*N:]
    pde_res = K @ y_h - B @ u_h - f
    adj_res = K.T @ p_h + (M_op @ y_h - M_op @ yd)
    opt_res = alpha * (M_op @ u_h) - B.T @ p_h
    sol_norm = max(np.linalg.norm(y_h, np.inf), 1.0)
    assert np.linalg.norm(pde_res, np.inf) / sol_norm < tol
    assert np.linalg.norm(adj_res, np.inf) / sol_norm < tol
    assert np.linalg.norm(opt_res, np.inf) / sol_norm < tol


class TestGDArmijo:
    def test_kkt_residuals(self):
        problem, M_op, _ = _build_problem()
        solver = GradientDescent(
            problem=problem, max_iter=5000, atol=1e-6,
            stepsize_rule="armijo",
            stepsize_rule_opts={"rho_init": 32.0, "c1": 1e-4, "shrink": 0.5},
            verbose=False,
        )
        sol = solver.solve()
        assert solver.converged, f"GD-Armijo did not converge: info={solver.info}"
        _check_kkt(sol, problem, M_op, ALPHA, tol=2e-3)


class TestGDWolfe:
    def test_kkt_residuals(self):
        problem, M_op, _ = _build_problem()
        gd = GradientDescent(
            problem=problem, max_iter=2000, atol=1e-6,
            stepsize_rule="wolfe", verbose=False,
        )
        sol = gd.solve()
        assert gd.converged, f"GD-Wolfe did not converge: info={gd.info}"
        _check_kkt(sol, problem, M_op, ALPHA, tol=2e-3)

    def test_reuses_the_trial_gradient(self):
        """The accepted step's gradient comes from the search, not a re-solve."""

        class ForgetfulWolfe(StrongWolfe):
            def __call__(self, *args, **kwargs):
                return dataclasses.replace(super().__call__(*args, **kwargs),
                                           new_phi=None, new_grad=None)

        runs = {}
        for name, rule in (("reuse", StrongWolfe()),
                           ("resolve", ForgetfulWolfe())):
            gd = GradientDescent(problem=_build_problem()[0], max_iter=40,
                                 atol=0.0, stepsize_rule=rule, verbose=False)
            gd.solve()
            runs[name] = gd
        reuse, resolve = runs["reuse"], runs["resolve"]
        assert reuse.num_iter == resolve.num_iter == 40
        np.testing.assert_array_equal(reuse.iter, resolve.iter)
        # Linear PDE: each re-evaluated gradient is one forward and one adjoint.
        for counter in ("n_state_solves", "n_adjoint_solves"):
            assert (getattr(resolve.reduced, counter)
                    - getattr(reuse.reduced, counter)) == 40


class TestGDBB1:
    def test_kkt_residuals(self):
        problem, M_op, _ = _build_problem()
        gd = GradientDescent(
            problem=problem, max_iter=400, atol=1e-10,
            stepsize_rule="bb1", verbose=False,
        )
        sol = gd.solve()
        assert gd.converged, f"GD-BB1 did not converge: info={gd.info}"
        _check_kkt(sol, problem, M_op, ALPHA, tol=2e-3)


class TestGDStagnation:
    def test_rejected_first_step_stops_as_stagnated(self):
        # No step has been accepted yet, so there is no stepsize to report.
        from ocpde.solvers.line_search import LineSearchResult, StepsizeRule

        class Reject(StepsizeRule):
            def __call__(self, u_k, g_k, d_k, phi_k, reduced, space, history):
                return LineSearchResult(rho=0.0, accepted=False)

        gd = GradientDescent(problem=_build_problem()[0], max_iter=10,
                             atol=0.0, stepsize_rule=Reject(), verbose=True,
                             record_history=True)
        gd.solve()
        assert gd.stop_reason == "stagnated"
        assert not gd.converged
        assert gd.num_iter == 1
        assert "rho" not in gd.history.records[-1].aux


class TestGDBB2:
    def test_kkt_residuals(self):
        problem, M_op, _ = _build_problem()
        gd = GradientDescent(
            problem=problem, max_iter=400, atol=1e-10,
            stepsize_rule="bb2", verbose=False,
        )
        sol = gd.solve()
        assert gd.converged, f"GD-BB2 did not converge: info={gd.info}"
        _check_kkt(sol, problem, M_op, ALPHA, tol=2e-3)


class TestGDMultiBlock:
    def test_runs_on_two_blocks(self):
        import scipy.sparse as sp

        def rhs_f_expr(node):
            return ((2.0 * np.pi**4 * ALPHA - 2.0) * _sin_mode(node)).reshape(-1, 1)

        def target_state_expr(node):
            return (5.0 * np.pi**2 * ALPHA * _sin_mode(node)).reshape(-1, 1)

        fem = UnitSquareTriMeshP1(discret_level=3)
        N = fem.num_free_dof
        n_half = N // 2
        K = fem.stiffness_free()
        M_lump = fem.mass_lumped_free()
        M_lump_diag = np.asarray(M_lump.diagonal()).reshape(-1)
        rhs_vec = fem.rhs_vec_free(rhs_f_expr)
        yd_free = fem.nodal_interpolation_free(target_state_expr).reshape(-1, 1)

        M1 = sp.csr_matrix(M_lump[:, :n_half])
        M2 = sp.csr_matrix(M_lump[:, n_half:])
        R1 = sp.diags(M_lump_diag[:n_half])
        R2 = sp.diags(M_lump_diag[n_half:])
        lump1 = M_lump_diag[:n_half]
        lump2 = M_lump_diag[n_half:]

        multigrid = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
        multigrid.construct_res_list()

        objective = QuadObjective(
            state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_lump,
                                       target_vec=yd_free, mass_lump_diag=M_lump_diag)],
            control_terms=[
                ControlQuadTerm(weight=ALPHA, mass_mat=R1, mass_lump_diag=lump1),
                ControlQuadTerm(weight=ALPHA, mass_mat=R2, mass_lump_diag=lump2),
            ],
        )
        pde = PDELinear(
            num_state_dof=N, lhs_mat=K, control_ops=[M1, M2],
            rhs_vec=rhs_vec, state_lump_diag=M_lump_diag,
            control_lump_diags=[lump1, lump2],
            control_mass_mat=[R1, R2], precond=multigrid,
        )
        problem = OCProblem(pde=pde, obj=objective)
        gd = GradientDescent(
            problem=problem, max_iter=2000, atol=1e-10,
            stepsize_rule="bb1", verbose=False,
        )
        sol = gd.solve()
        assert gd.converged, f"GD-BB1 (2-block) did not converge: info={gd.info}"
        N_u = problem.pde.num_control_dof
        y_h = sol[:N]
        u_h = sol[N:N+N_u]
        p_h = sol[N+N_u:]
        B = problem.pde.control_op_stacked
        f = problem.pde.rhs_vec
        pde_res = K @ y_h - B @ u_h - f
        adj_res = K.T @ p_h + (M_lump @ y_h - M_lump @ yd_free.reshape(-1))
        sol_norm = max(np.linalg.norm(y_h, np.inf), 1.0)
        assert np.linalg.norm(pde_res, np.inf) / sol_norm < 5e-3
        assert np.linalg.norm(adj_res, np.inf) / sol_norm < 5e-3
