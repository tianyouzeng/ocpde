"""Tests for LBFGS (no FEniCSx dependencies)."""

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
from ocpde.solvers.line_search import StrongWolfe
from ocpde.solvers.linesearch import LBFGS


ALPHA = 1e-3
DISCRET_LEVEL = 5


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
    N_u = problem.pde.num_control_dof
    K = problem.pde.lhs_mat
    B = problem.pde.control_op_stacked
    f = problem.pde.rhs_vec
    yd = problem.obj.state_terms[0].target_vec.reshape(-1)
    y_h = sol[:N]
    u_h = sol[N:N+N_u]
    p_h = sol[N+N_u:]
    pde_res = K @ y_h - B @ u_h - f
    adj_res = K.T @ p_h + (M_op @ y_h - M_op @ yd)
    opt_res = alpha * (M_op @ u_h) - B.T @ p_h
    sol_norm = max(np.linalg.norm(y_h, np.inf), 1.0)
    assert np.linalg.norm(pde_res, np.inf) / sol_norm < tol
    assert np.linalg.norm(adj_res, np.inf) / sol_norm < tol
    assert np.linalg.norm(opt_res, np.inf) / sol_norm < tol


class TestLBFGSCurvaturePairs:
    def test_non_wolfe_filter_is_relative_and_uses_dual_norm(self):
        problem, _, _ = _build_problem(level=2)
        lbfgs = LBFGS(
            problem=problem,
            stepsize_rule="fixed",
            curvature_eps=0.5,
        )

        class AnisotropicSpace:
            @staticmethod
            def norm(v):
                return float(np.sqrt(100.0 * v[0] ** 2 + v[1] ** 2))

            @staticmethod
            def dual_norm(v):
                return float(np.sqrt(0.01 * v[0] ** 2 + v[1] ** 2))

            @staticmethod
            def riesz_and_dual_norm(v):
                return np.array([0.01 * v[0], v[1]]), AnisotropicSpace.dual_norm(v)

        lbfgs.space = AnisotropicSpace()
        s = 1e-8 * np.array([0.0, 1.0])
        y = 1e-8 * np.array([1.0, 1.0])

        assert lbfgs._maybe_record_pair(s, y)

    def test_strong_wolfe_skips_curvature_filter(self):
        problem, _, _ = _build_problem(level=2)
        lbfgs = LBFGS(problem=problem, curvature_eps=1e100)
        assert isinstance(lbfgs.stepsize_rule, StrongWolfe)

        class NormsMustNotBeCalled:
            @staticmethod
            def norm(_):
                raise AssertionError("strong Wolfe pair was filtered")

            @staticmethod
            def dual_norm(_):
                raise AssertionError("strong Wolfe pair was filtered")

        lbfgs.space = NormsMustNotBeCalled()
        assert lbfgs._maybe_record_pair(
            np.array([1.0]), np.array([1e-20])
        )


class TestLBFGSDefault:
    def test_converges_and_matches_cg(self):
        problem, M_op, _ = _build_problem()
        lbfgs = LBFGS(problem=problem, max_iter=200, atol=1e-7,
                             memory=10, verbose=False)
        sol_lbfgs = lbfgs.solve()
        assert lbfgs.converged, f"L-BFGS did not converge: info={lbfgs.info}"

        problem2, _, _ = _build_problem()
        sol_cg = CG(problem=problem2, max_iter=200, rtol=1e-10,
                           verbose=False).solve()

        N = problem.pde.num_state_dof
        u_lbfgs = sol_lbfgs[N:2*N]
        u_cg = sol_cg[N:2*N]

        def M_norm(v):
            return float(np.sqrt(v @ (M_op @ v)))

        rel_err = M_norm(u_lbfgs - u_cg) / max(M_norm(u_cg), 1e-12)
        assert rel_err < 5e-3, f"L-BFGS iterate vs CG M-error {rel_err:.3e}"


class TestLBFGSSmallMemory:
    def test_memory_one(self):
        problem, M_op, _ = _build_problem()
        lbfgs = LBFGS(problem=problem, max_iter=500, atol=1e-7,
                             memory=1, verbose=False)
        sol = lbfgs.solve()
        assert lbfgs.converged, f"L-BFGS(m=1) did not converge: info={lbfgs.info}"
        _check_kkt(sol, problem, M_op, ALPHA, tol=1e-3)


class TestLBFGSEuclidean:
    def test_euclidean_inner_product(self):
        """Euclidean inner product also converges on the LQ problem."""
        problem, M_op, _ = _build_problem()
        lbfgs = LBFGS(problem=problem, max_iter=500, atol=1e-7,
                             memory=10, inner_product="euclidean", verbose=False)
        sol = lbfgs.solve()
        # Mesh-dependent convergence.
        assert lbfgs.num_iter <= 500
        _check_kkt(sol, problem, M_op, ALPHA, tol=1e-2)


class TestLBFGSMultiBlock:
    def test_two_blocks(self):
        import scipy.sparse as sp

        def rhs_f_expr(node):
            return ((2.0 * np.pi**4 * ALPHA - 2.0) * _sin_mode(node)).reshape(-1, 1)

        def target_state_expr(node):
            return (5.0 * np.pi**2 * ALPHA * _sin_mode(node)).reshape(-1, 1)

        fem = UnitSquareTriMeshP1(discret_level=4)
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
        lbfgs = LBFGS(problem=problem, max_iter=300, atol=1e-7,
                             memory=10, verbose=False)
        sol = lbfgs.solve()
        assert lbfgs.converged, f"L-BFGS multi-block: info={lbfgs.info}"
        _check_kkt(sol, problem, M_lump, ALPHA, tol=2e-3)
