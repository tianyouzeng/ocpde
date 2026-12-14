"""Tests for NCG (no FEniCSx dependencies).

On the LQ benchmark the tests verify (a) convergence to an absolute tolerance
(1e-7) and (b) that the converged iterate matches CG's in the M-norm.
"""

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
from ocpde.solvers.cg import CG
from ocpde.solvers.linesearch import NCG


ALPHA = 1e-3
DISCRET_LEVEL = 5
NCG_TOL = 1e-7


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


def _matches_cg(sol_ls, sol_cg, M_op, N, tol):
    u_ls = sol_ls[N:2*N]
    u_cg = sol_cg[N:2*N]

    def M_norm(v):
        return float(np.sqrt(v @ (M_op @ v)))

    err = M_norm(u_ls - u_cg) / max(M_norm(u_cg), 1e-12)
    assert err < tol, f"NCG iterate vs CG: rel M-error {err:.3e} >= tol {tol:.3e}"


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


class TestNCGFletcherReeves:
    def test_converges(self):
        problem, M_op, _ = _build_problem()
        ncg = NCG(problem=problem, max_iter=100, atol=NCG_TOL,
                         formula="FR", verbose=False)
        sol = ncg.solve()
        assert ncg.converged, f"NCG-FR did not converge: info={ncg.info}"
        _check_kkt(sol, problem, M_op, ALPHA, tol=1e-3)


class TestNCGPolakRibierePlus:
    def test_converges(self):
        problem, M_op, _ = _build_problem()
        ncg = NCG(problem=problem, max_iter=100, atol=NCG_TOL,
                         formula="PR+", verbose=False)
        sol = ncg.solve()
        assert ncg.converged, f"NCG-PR+ did not converge: info={ncg.info}"
        _check_kkt(sol, problem, M_op, ALPHA, tol=1e-3)


class TestNCGPolakRibiere:
    def test_converges(self):
        problem, M_op, _ = _build_problem()
        ncg = NCG(problem=problem, max_iter=100, atol=NCG_TOL,
                         formula="PR", verbose=False)
        sol = ncg.solve()
        assert ncg.converged, f"NCG-PR did not converge: info={ncg.info}"
        _check_kkt(sol, problem, M_op, ALPHA, tol=1e-3)


class TestNCGHestenesStiefel:
    def test_converges(self):
        problem, M_op, _ = _build_problem()
        ncg = NCG(problem=problem, max_iter=100, atol=NCG_TOL,
                         formula="HS", verbose=False)
        sol = ncg.solve()
        assert ncg.converged, f"NCG-HS did not converge: info={ncg.info}"
        _check_kkt(sol, problem, M_op, ALPHA, tol=1e-3)


class TestNCGMatchesCG:
    """Final iterate should agree with CG (loose M-norm tolerance)."""

    def test_pr_plus_matches_cg(self):
        problem, M_op, _ = _build_problem()
        ncg = NCG(problem=problem, max_iter=100, atol=1e-7,
                         formula="PR+", verbose=False)
        sol_ncg = ncg.solve()
        assert ncg.converged

        problem2, _, _ = _build_problem()
        sol_cg = CG(problem=problem2, max_iter=200, rtol=1e-10,
                           verbose=False).solve()
        _matches_cg(sol_ncg, sol_cg, M_op, problem.pde.num_state_dof, tol=2e-2)


class TestNCGStagnationGuard:
    """Consecutive steepest-descent rescues must end the run as "stagnated".

    At the inexact-inner-solve gradient floor the NCG direction's line search
    fails every iteration and only a tiny steepest-descent reset step is
    accepted; a mock rule reproduces that pattern, and ``stagnation_resets``
    must stop the run after that many consecutive rescues.
    """

    def test_consecutive_resets_trigger_stagnated_stop(self):
        import warnings

        from ocpde.solvers.line_search import LineSearchResult, StepsizeRule

        class FailPrimaryAcceptReset(StepsizeRule):
            """Reject every NCG direction; accept the steepest-descent retry."""

            requires_phi_value = False
            requires_grad_at_trial = False

            def __init__(self):
                self.calls = 0

            def __call__(self, u_k, g_k, d_k, phi_k, reduced, space, history):
                self.calls += 1
                if self.calls % 2 == 1:   # primary NCG direction
                    return LineSearchResult(rho=0.0, accepted=False)
                return LineSearchResult(rho=0.5, accepted=True)

        problem, _, _ = _build_problem()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ncg = NCG(problem=problem, max_iter=100, rtol=0.0,
                             atol=0.0, formula="PR+",
                             stepsize_rule=FailPrimaryAcceptReset(),
                             stagnation_resets=5, verbose=False,
                             record_history=True)
        ncg.solve()
        assert not ncg.converged
        assert ncg.num_iter == 5, (
            f"expected stop after stagnation_resets=5 consecutive rescues; "
            f"ran {ncg.num_iter} iterations"
        )
        assert ncg.history.stop_reason == "stagnated"

    def test_small_accepted_step_is_not_stagnation(self):
        # Only an unmoved iterate is stagnation; a tiny real step is progress.
        from ocpde.solvers.line_search import LineSearchResult, StepsizeRule

        class TinyStep(StepsizeRule):
            def __call__(self, u_k, g_k, d_k, phi_k, reduced, space, history):
                return LineSearchResult(rho=1e-12, accepted=True)

        problem, _, _ = _build_problem()
        ncg = NCG(problem=problem, max_iter=4, rtol=0.0, atol=0.0,
                  stepsize_rule=TinyStep(), verbose=False)
        ncg.solve()
        assert ncg.num_iter == 4
        assert ncg.stop_reason == "max_iter"
