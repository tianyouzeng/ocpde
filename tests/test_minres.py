"""Tests for the MINRES solver without FEniCS dependencies.

Unconstrained elliptic OCP on (0,1)^2 and unconstrained parabolic OCP on (-1,1)^2.
"""

import numpy as np
import pytest

from ocpde.fem.utils.unit_square_tri_mesh_p1 import UnitSquareTriMeshP1
from ocpde.preconditioners.multigrid import TriangleP1Multigrid
from ocpde.problems import (
    OCProblem,
    PDELinear,
    QuadObjective,
    StateQuadTerm,
    ControlQuadTerm,
)
from ocpde.solvers.minres import MINRES


class TestMINRESElliptic:
    """MINRES on the unconstrained elliptic OCP.

    min  1/2 ||y - y_d||_M^2 + alpha/2 ||u||_M^2
    s.t. -Delta y = u + f in (0,1)^2,  y=0 on boundary.

    Manufactured solution:
        y* = pi^2 alpha sin(pi x) sin(pi y)
        u* = 2 sin(pi x) sin(pi y)
        p* = 2 alpha sin(pi x) sin(pi y)
        f  = (2 pi^4 alpha - 2) sin(pi x) sin(pi y)
        y_d = 5 pi^2 alpha sin(pi x) sin(pi y)
    """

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
        solver = MINRES(problem=problem, max_iter=200, rtol=1e-10,
                            verbose=False)
        sol = solver.solve()
        N = problem.pde.num_state_dof
        return sol[:N], sol[N:2*N], sol[2*N:]

    def test_solution_accuracy(self):
        problem, u_star, y_star, p_star, M_op, _ = self._build_problem()
        y_h, u_h, p_h = self._solve(problem)

        rel_err_u = np.linalg.norm(u_h - u_star, np.inf) / np.linalg.norm(u_star, np.inf)
        rel_err_y = np.linalg.norm(y_h - y_star, np.inf) / np.linalg.norm(y_star, np.inf)
        rel_err_p = np.linalg.norm(p_h - p_star, np.inf) / np.linalg.norm(p_star, np.inf)
        assert rel_err_u < 5e-2
        assert rel_err_y < 5e-2
        assert rel_err_p < 5e-2

        def M_norm(v):
            return float(np.sqrt((v.reshape(-1, 1).T @ (M_op @ v.reshape(-1, 1)))[0, 0]))

        rel_M_u = M_norm(u_h - u_star) / M_norm(u_star)
        rel_M_y = M_norm(y_h - y_star) / M_norm(y_star)
        rel_M_p = M_norm(p_h - p_star) / M_norm(p_star)
        assert rel_M_u < 5e-2
        assert rel_M_y < 5e-2
        assert rel_M_p < 5e-2

    def test_kkt_residuals(self):
        problem, _, _, _, M_op, K = self._build_problem()
        y_h, u_h, p_h = self._solve(problem)

        B_op = problem.pde.control_op_stacked
        rhs_vec = problem.pde.rhs_vec
        yd_free = problem.obj.state_terms[0].target_vec.reshape(-1)
        alpha = self.ALPHA

        pde_res = K @ y_h - B_op @ u_h - rhs_vec
        adj_res = K.T @ p_h + (M_op @ y_h - M_op @ yd_free)
        opt_res = alpha * (M_op @ u_h) - B_op.T @ p_h

        sol_norm = max(np.linalg.norm(y_h, np.inf), 1.0)
        assert np.linalg.norm(pde_res, np.inf) / sol_norm < 1e-7
        assert np.linalg.norm(adj_res, np.inf) / sol_norm < 1e-7
        assert np.linalg.norm(opt_res, np.inf) / sol_norm < 1e-7


class TestMINRESParabolic:
    """MINRES on the unconstrained parabolic OCP.

    min  1/2 int_0^T ||y - y_d||^2 + alpha/2 int_0^T ||u||^2
    s.t. y_t - Delta y = u + f,  y|_dOmega=0,  y(.,0)=y_0.

    Manufactured solution:
        y*(x,t) = (A e^T - B e^t) c(x)
        u*(x,t) = 20 (e^T - e^t) c(x)
        p*(x,t) = alpha * u*(x,t)
        f = 0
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
        pde, layout = tdpde.discretize(
            scheme, spatial_precond=multigrid, install_as="precond",
            adjoint_precond=True)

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

    @classmethod
    def _solve(cls, problem):
        solver = MINRES(problem=problem, max_iter=400, rtol=1e-10,
                            verbose=False)
        sol = solver.solve()
        N = problem.pde.num_state_dof
        return sol[:N], sol[N:2*N], sol[2*N:]

    def test_solution_accuracy(self):
        problem, u_star, y_star, p_star, M_stacked, tau = self._build_problem()
        y_h, u_h, p_h = self._solve(problem)

        def L2L2_norm(v):
            return float(np.sqrt(tau * (v.reshape(1, -1) @ (M_stacked @ v.reshape(-1, 1)))[0, 0]))

        rel_err_u = L2L2_norm(u_h - u_star) / L2L2_norm(u_star)
        rel_err_y = L2L2_norm(y_h - y_star) / L2L2_norm(y_star)
        rel_err_p = L2L2_norm(p_h - p_star) / L2L2_norm(p_star)
        assert rel_err_u < 5e-2
        assert rel_err_y < 5e-2
        assert rel_err_p < 5e-2

        rel_err_u_inf = np.linalg.norm(u_h - u_star, np.inf) / np.linalg.norm(u_star, np.inf)
        rel_err_y_inf = np.linalg.norm(y_h - y_star, np.inf) / np.linalg.norm(y_star, np.inf)
        rel_err_p_inf = np.linalg.norm(p_h - p_star, np.inf) / np.linalg.norm(p_star, np.inf)
        assert rel_err_u_inf < 0.1
        assert rel_err_y_inf < 0.1
        assert rel_err_p_inf < 0.1

    def test_kkt_residuals(self):
        problem, _, _, _, M_stacked, _ = self._build_problem()
        y_h, u_h, p_h = self._solve(problem)

        K = problem.pde.lhs_mat
        M = problem.pde.control_op_stacked
        f = problem.pde.rhs_vec
        yd = problem.obj.state_terms[0].target_vec.reshape(-1)
        alpha = self.ALPHA

        pde_res = K @ y_h - M @ u_h - f
        adj_res = K.T @ p_h + M_stacked @ (y_h - yd)
        opt_res = alpha * (M_stacked @ u_h) - M_stacked.T @ p_h

        sol_norm = max(np.linalg.norm(y_h, np.inf), 1.0)
        assert np.linalg.norm(pde_res, np.inf) / sol_norm < 1e-5
        assert np.linalg.norm(adj_res, np.inf) / sol_norm < 1e-5
        assert np.linalg.norm(opt_res, np.inf) / sol_norm < 1e-5


class TestMINRESHilbertBreakdown:
    """Lucky (exact) Lanczos breakdown on the abstract-Hilbert MINRES path.

    ``beta_{k+1} = 0`` means the Krylov space is invariant and the current
    iterate update is exact; the kernel must return it converged instead of
    dividing by zero.
    """

    def test_scalar_identity_one_step(self):
        from ocpde.linalg.fem_hilbert_translater import FEMSpaceHilbertOp
        from ocpde.linalg.minres import MINRES as MINRESKernel

        space = FEMSpaceHilbertOp(gram=None, size=1)
        solver = MINRESKernel(A=lambda v: v.copy(), b=np.array([2.0]),
                        space=space, rtol=1e-10, max_iter=10)
        x = solver.solve()
        assert solver.info == 0
        assert solver.num_iter == 1
        assert abs(float(x[0]) - 2.0) < 1e-14

    def test_eigenvector_rhs_breakdown(self):
        from ocpde.linalg.fem_hilbert_translater import FEMSpaceHilbertOp
        from ocpde.linalg.minres import MINRES as MINRESKernel

        d = np.array([1.0, 3.0, 5.0])
        b = np.array([0.0, 4.0, 0.0])       # eigenvector of diag(d)
        space = FEMSpaceHilbertOp(gram=None, size=3)
        solver = MINRESKernel(A=lambda v: d * v, b=b, space=space,
                        rtol=1e-12, max_iter=10)
        x = solver.solve()
        assert solver.info == 0
        assert np.allclose(x, b / 3.0, atol=1e-14)
