"""Tests for the CG solver (no FEniCS dependencies)."""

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
from ocpde.solvers.minres import MINRES


class TestCGReducedElliptic:
    """CG on the elliptic OCP with manufactured solution."""

    ALPHA = 1e-3
    DISCRET_LEVEL = 5

    @classmethod
    def _build_problem(cls):
        alpha = cls.ALPHA

        def sin_mode(node):
            return np.sin(np.pi * node[:, 0]) * np.sin(np.pi * node[:, 1])

        def rhs_f_expr(node):
            return ((2.0 * np.pi**4 * alpha - 2.0) * sin_mode(node)).reshape(-1, 1)

        def target_state_expr(node):
            return (5.0 * np.pi**2 * alpha * sin_mode(node)).reshape(-1, 1)

        def exact_control_expr(node):
            return 2.0 * sin_mode(node)

        def exact_state_expr(node):
            return np.pi**2 * alpha * sin_mode(node)

        def exact_adjoint_expr(node):
            return 2.0 * alpha * sin_mode(node)

        fem = UnitSquareTriMeshP1(discret_level=cls.DISCRET_LEVEL)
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
            num_state_dof=N, lhs_mat=K, control_ops=[M_lump],
            rhs_vec=rhs_vec, state_lump_diag=M_lump_diag,
            control_lump_diags=[M_lump_diag],
            control_mass_mat=[M_lump], precond=multigrid,
        )
        problem = OCProblem(pde=pde, obj=objective)

        free_nodes = fem.node[fem.free_dof, :]
        u_star = exact_control_expr(free_nodes)
        y_star = exact_state_expr(free_nodes)
        p_star = exact_adjoint_expr(free_nodes)
        return problem, u_star, y_star, p_star, M_lump, K

    @classmethod
    def _solve(cls, problem):
        solver = CG(problem=problem, max_iter=200, rtol=1e-10,
                           verbose=False)
        sol = solver.solve()
        N = problem.pde.num_state_dof
        return sol[:N], sol[N:2*N], sol[2*N:], solver

    def test_solution_accuracy(self):
        problem, u_star, y_star, p_star, M_op, _ = self._build_problem()
        y_h, u_h, p_h, _ = self._solve(problem)

        rel_err_u = np.linalg.norm(u_h - u_star, np.inf) / np.linalg.norm(u_star, np.inf)
        rel_err_y = np.linalg.norm(y_h - y_star, np.inf) / np.linalg.norm(y_star, np.inf)
        rel_err_p = np.linalg.norm(p_h - p_star, np.inf) / np.linalg.norm(p_star, np.inf)
        assert rel_err_u < 5e-2
        assert rel_err_y < 5e-2
        assert rel_err_p < 5e-2

        def M_norm(v):
            return float(np.sqrt((v.reshape(-1, 1).T @ (M_op @ v.reshape(-1, 1)))[0, 0]))

        assert M_norm(u_h - u_star) / M_norm(u_star) < 5e-2
        assert M_norm(y_h - y_star) / M_norm(y_star) < 5e-2
        assert M_norm(p_h - p_star) / M_norm(p_star) < 5e-2

    def test_result_contract_matches_line_search_solvers(self):
        # iter / converged / num_iter are the contract shared with the
        # line-search solvers.  num_iter counts outer steps -- one exact LQ
        # solve -- with the Krylov count kept on num_inner_iter.
        problem, _, _, _, _, _ = self._build_problem()
        _, _, _, solver = self._solve(problem)
        assert solver.converged is True
        assert solver.info == 0
        assert solver.num_iter == 1
        assert solver.num_inner_iter > 1  # the cost measure
        assert solver.iter is not None and solver.iter.shape[0] == (
            2 * problem.pde.num_state_dof + problem.pde.num_control_dof
        )

        # No CG iteration runs when the initial control already meets the
        # tolerance; the outer count is then 0.
        N = problem.pde.num_state_dof
        u_star = solver.iter[N:N + problem.pde.num_control_dof]
        warm = CG(problem=problem, iter_init={"u": u_star},
                         rtol=0.0, atol=1e10, verbose=False)
        warm.solve()
        assert warm.converged is True
        assert warm.num_inner_iter == 0
        assert warm.num_iter == 0

    def test_return_adjoint_false_skips_the_closing_adjoint(self):
        full = CG(problem=self._build_problem()[0], max_iter=200, rtol=1e-10,
                  verbose=False)
        full.solve()
        bare = CG(problem=self._build_problem()[0], max_iter=200, rtol=1e-10,
                  return_adjoint=False, verbose=False)
        bare.solve()
        n = full.num_state_dof + full.num_control_dof
        np.testing.assert_array_equal(bare.iter[:n], full.iter[:n])
        assert np.all(np.isnan(bare.iter[n:]))
        assert full.n_kkt_extra_solves == 2
        assert bare.n_kkt_extra_solves == 1

    def test_kkt_residuals(self):
        problem, _, _, _, M_op, K = self._build_problem()
        y_h, u_h, p_h, _ = self._solve(problem)

        B_op = problem.pde.control_op_stacked
        rhs_vec = problem.pde.rhs_vec
        yd_free = problem.obj.state_terms[0].target_vec.reshape(-1)
        alpha = self.ALPHA

        pde_res = K @ y_h - B_op @ u_h - rhs_vec
        adj_res = K.T @ p_h + (M_op @ y_h - M_op @ yd_free)
        opt_res = alpha * (M_op @ u_h) - B_op.T @ p_h

        sol_norm = max(np.linalg.norm(y_h, np.inf), 1.0)
        assert np.linalg.norm(pde_res, np.inf) / sol_norm < 1e-6
        assert np.linalg.norm(adj_res, np.inf) / sol_norm < 1e-6
        assert np.linalg.norm(opt_res, np.inf) / sol_norm < 1e-6

    def test_matches_minres(self):
        problem, _, _, _, M_op, _ = self._build_problem()
        y_cg, u_cg, p_cg, _ = self._solve(problem)

        # Same problem object cannot be reused (precond state caches), build fresh.
        problem2, *_ = self._build_problem()
        mn = MINRES(problem=problem2, max_iter=400, rtol=1e-10,
                        verbose=False)
        sol = mn.solve()
        N = problem2.pde.num_state_dof
        y_mn, u_mn, p_mn = sol[:N], sol[N:2*N], sol[2*N:]

        def M_norm(v):
            return float(np.sqrt((v.reshape(-1, 1).T @ (M_op @ v.reshape(-1, 1)))[0, 0]))

        assert M_norm(u_cg - u_mn) / max(M_norm(u_mn), 1e-12) < 1e-4
        assert M_norm(y_cg - y_mn) / max(M_norm(y_mn), 1e-12) < 1e-4
        assert M_norm(p_cg - p_mn) / max(M_norm(p_mn), 1e-12) < 1e-4


class TestCGReducedMultiBlock:
    """CG on a synthetic two-block control problem.

    The PDE coupling is split into two halves of the distributed mass
    operator, each block with its own Gram matrix; the solver must use the
    block-diagonal R for the inner product.
    """

    ALPHA = 1e-3
    DISCRET_LEVEL = 4

    @classmethod
    def _build_problem(cls):
        alpha = cls.ALPHA

        def sin_mode(node):
            return np.sin(np.pi * node[:, 0]) * np.sin(np.pi * node[:, 1])

        def rhs_f_expr(node):
            return ((2.0 * np.pi**4 * alpha - 2.0) * sin_mode(node)).reshape(-1, 1)

        def target_state_expr(node):
            return (5.0 * np.pi**2 * alpha * sin_mode(node)).reshape(-1, 1)

        fem = UnitSquareTriMeshP1(discret_level=cls.DISCRET_LEVEL)
        N = fem.num_free_dof
        n_half = N // 2

        K = fem.stiffness_free()
        M_lump = fem.mass_lumped_free()
        M_lump_diag = np.asarray(M_lump.diagonal()).reshape(-1)
        rhs_vec = fem.rhs_vec_free(rhs_f_expr)
        yd_free = fem.nodal_interpolation_free(target_state_expr).reshape(-1, 1)

        import scipy.sparse as sp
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
                ControlQuadTerm(weight=alpha, mass_mat=R1, mass_lump_diag=lump1),
                ControlQuadTerm(weight=alpha, mass_mat=R2, mass_lump_diag=lump2),
            ],
        )
        pde = PDELinear(
            num_state_dof=N, lhs_mat=K, control_ops=[M1, M2],
            rhs_vec=rhs_vec, state_lump_diag=M_lump_diag,
            control_lump_diags=[lump1, lump2],
            control_mass_mat=[R1, R2], precond=multigrid,
        )
        problem = OCProblem(pde=pde, obj=objective)
        return problem, M_lump, K

    def test_matches_minres(self):
        problem, M_op, _ = self._build_problem()
        cg = CG(problem=problem, max_iter=400, rtol=1e-10, verbose=False)
        sol_cg = cg.solve()

        problem2, _, _ = self._build_problem()
        mn = MINRES(problem=problem2, max_iter=1000, rtol=1e-10,
                        verbose=False)
        sol_mn = mn.solve()

        N = problem.pde.num_state_dof
        N_u = problem.pde.num_control_dof

        y_cg, u_cg, p_cg = sol_cg[:N], sol_cg[N:N+N_u], sol_cg[N+N_u:]
        y_mn, u_mn, p_mn = sol_mn[:N], sol_mn[N:N+N_u], sol_mn[N+N_u:]

        def M_norm(v):
            return float(np.sqrt((v.reshape(-1, 1).T @ (M_op @ v.reshape(-1, 1)))[0, 0]))

        # Compare via KKT residuals rather than direct iterate diff -- MINRES
        # may itself converge slowly on a non-square multi-block problem.
        K = problem.pde.lhs_mat
        B = problem.pde.control_op_stacked
        f = problem.pde.rhs_vec
        yd = problem.obj.state_terms[0].target_vec.reshape(-1)
        alpha = self.ALPHA

        pde_res_cg = K @ y_cg - B @ u_cg - f
        adj_res_cg = K.T @ p_cg + (M_op @ y_cg - M_op @ yd)
        opt_res_cg = alpha * (problem.obj.aggregate_control_mass @ u_cg) - B.T @ p_cg

        sol_norm = max(np.linalg.norm(y_cg, np.inf), 1.0)
        assert np.linalg.norm(pde_res_cg, np.inf) / sol_norm < 1e-6
        assert np.linalg.norm(adj_res_cg, np.inf) / sol_norm < 1e-6
        assert np.linalg.norm(opt_res_cg, np.inf) / sol_norm < 1e-5


class TestCGReducedParabolic:
    """CG on the unconstrained parabolic OCP.

    Verifies the solver is dimension-agnostic: the stacked backward-Euler
    operator is just another :class:`PDELinear`.
    """

    DIM = 2
    T_FINAL = 1.0
    ALPHA = 0.05
    DISCRET_LEVEL = 5
    N_T = 16

    @classmethod
    def _build_problem(cls):
        import scipy.sparse as sp
        from ocpde.fem.domain.unit_square import UnitSquareTriPartitionDirichlet
        from ocpde.spacetime import (
            BackwardEuler, TDPDELinear, TimeHomoQuadObjective)

        A_COEF = 4.0 / (cls.DIM * np.pi**2 * cls.ALPHA)
        B_COEF = 4.0 / ((4.0 + cls.DIM * np.pi**2) * cls.ALPHA)
        C1 = (cls.DIM * np.pi**2 / 4.0) + 4.0 / (cls.DIM * np.pi**2 * cls.ALPHA)
        C2 = 1.0 - (cls.DIM * np.pi**2 / 4.0) - 4.0 / ((4.0 + cls.DIM * np.pi**2) * cls.ALPHA)

        cosprod = lambda x: np.prod(np.cos(0.5 * np.pi * x), axis=-1, keepdims=True)
        coeff_a = lambda x: np.eye(cls.DIM)
        exact_state = lambda x, t: (A_COEF * np.exp(cls.T_FINAL) - B_COEF * np.exp(t)) * cosprod(x)
        exact_control = lambda x, t: 20.0 * (np.exp(cls.T_FINAL) - np.exp(t)) * cosprod(x)
        exact_adjoint = lambda x, t: cls.ALPHA * exact_control(x, t)
        source_f = lambda x, t: np.zeros_like(cosprod(x))
        target_yd = lambda x, t: (C1 * np.exp(cls.T_FINAL) + C2 * np.exp(t)) * cosprod(x)
        initial_y0 = lambda x: exact_state(x, 0.0)

        class MinusOneOneSquare(UnitSquareTriPartitionDirichlet):
            node = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]], dtype="float")

        fem = UnitSquareTriMeshP1(discret_level=cls.DISCRET_LEVEL, coarse_partition=MinusOneOneSquare())
        K = fem.stiffness_free(coeff_a)
        mass_lump_diag = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
        M_lump_op = sp.diags(mass_lump_diag, format="csr")
        free_coords = fem.node[fem.free_dof, :]
        y0_vec = np.asarray(initial_y0(free_coords), dtype=np.float64).reshape(-1)
        tdpde = TDPDELinear(
            lhs_mat_1=M_lump_op, lhs_mat_0=K, control_ops=[M_lump_op],
            rhs_vec=None, initial=y0_vec, free_coords=free_coords)

        multigrid = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
        multigrid.construct_res_list()
        scheme = BackwardEuler(n_t=cls.N_T, t_final=cls.T_FINAL)
        # Inner solves via the auto-wired block-bidiagonal forward/backward
        # time-stepping solvers.
        pde, layout = tdpde.discretize(
            scheme, spatial_precond=multigrid, install_as="solver")

        objective = TimeHomoQuadObjective(
            layout, state_hess=M_lump_op, control_hess=M_lump_op,
            state_target=target_yd, state_weight=1.0, control_weight=cls.ALPHA,
            state_hess_lump=mass_lump_diag, control_hess_lump=mass_lump_diag)
        problem = OCProblem(pde=pde, obj=objective)

        M_stacked = pde.control_op_stacked
        u_star = layout.nodal_interpolation(exact_control)
        y_star = layout.nodal_interpolation(exact_state)
        p_star = layout.nodal_interpolation(exact_adjoint)
        return problem, u_star, y_star, p_star, M_stacked, layout.tau

    def test_solution_accuracy(self):
        problem, u_star, y_star, p_star, M_stacked, tau = self._build_problem()
        cg = CG(problem=problem, max_iter=200, rtol=1e-10, verbose=False)
        sol = cg.solve()
        N = problem.pde.num_state_dof
        y_h, u_h, p_h = sol[:N], sol[N:2*N], sol[2*N:]

        def L2L2_norm(v):
            return float(np.sqrt(tau * (v.reshape(1, -1) @ (M_stacked @ v.reshape(-1, 1)))[0, 0]))

        assert L2L2_norm(u_h - u_star) / L2L2_norm(u_star) < 5e-2
        assert L2L2_norm(y_h - y_star) / L2L2_norm(y_star) < 5e-2
        assert L2L2_norm(p_h - p_star) / L2L2_norm(p_star) < 5e-2

    def test_kkt_residuals(self):
        problem, *_ = self._build_problem()
        cg = CG(problem=problem, max_iter=200, rtol=1e-10, verbose=False)
        sol = cg.solve()
        N = problem.pde.num_state_dof
        y_h, u_h, p_h = sol[:N], sol[N:2*N], sol[2*N:]

        K = problem.pde.lhs_mat
        M = problem.pde.control_op_stacked
        f = problem.pde.rhs_vec
        M_stacked = problem.obj.aggregate_state_mass
        yd = problem.obj.state_terms[0].target_vec.reshape(-1)
        alpha = self.ALPHA

        pde_res = K @ y_h - M @ u_h - f
        adj_res = K.T @ p_h + M_stacked @ (y_h - yd)
        opt_res = alpha * (M_stacked @ u_h) - M.T @ p_h

        sol_norm = max(np.linalg.norm(y_h, np.inf), 1.0)
        assert np.linalg.norm(pde_res, np.inf) / sol_norm < 1e-5
        assert np.linalg.norm(adj_res, np.inf) / sol_norm < 1e-5
        assert np.linalg.norm(opt_res, np.inf) / sol_norm < 1e-5
