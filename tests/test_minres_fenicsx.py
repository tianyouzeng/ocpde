"""Tests for the MINRES and NewtonLinear solvers with FEniCSx + AMG dependencies."""

import numpy as np
import pytest
import scipy.sparse as sp

dolfinx = pytest.importorskip("dolfinx")
ufl = pytest.importorskip("ufl")

from dolfinx import fem as dfem
from dolfinx import mesh as dmesh
from mpi4py import MPI

from ocpde.fem.utils.fenicsx import FenicsxLinearPDE
from ocpde.preconditioners.fenics_amg import HypreAMG
from ocpde.problems import (
    OCProblem,
    PDELinear,
    QuadObjective,
    Objective,
    StateQuadTerm,
    ControlQuadTerm,
)
from ocpde.solvers.minres import MINRES, NewtonLinear


class TestMINRESEllipticAMG:
    """MINRES on the unconstrained elliptic OCP with FEniCSx + AMG.

    min  1/2 ||y - y_d||_M^2 + alpha/2 ||u||_M^2
    s.t. -Delta y = u + f in (0,1)^2,  y=0 on boundary.
    """

    ALPHA = 1e-3
    N_CELLS = 64

    @classmethod
    def _build_problem(cls):
        alpha = cls.ALPHA

        def _sin_mode(x):
            return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1])

        def rhs_f_expr(x):
            return (2.0 * np.pi**4 * alpha - 2.0) * _sin_mode(x)

        def target_state_expr(x):
            return 5.0 * np.pi**2 * alpha * _sin_mode(x)

        def exact_control_expr(x):
            return 2.0 * _sin_mode(x)

        def exact_state_expr(x):
            return np.pi**2 * alpha * _sin_mode(x)

        def exact_adjoint_expr(x):
            return 2.0 * alpha * _sin_mode(x)

        def bcs_factory(V):
            msh = V.mesh
            msh.topology.create_connectivity(msh.topology.dim - 1, msh.topology.dim)
            bdry_facets = dmesh.exterior_facet_indices(msh.topology)
            bdry_dofs = dfem.locate_dofs_topological(V, msh.topology.dim - 1, bdry_facets)
            return [dfem.dirichletbc(0.0, bdry_dofs, V)]

        def a_form(y, v):
            return ufl.inner(ufl.grad(y), ufl.grad(v)) * ufl.dx

        def b_form(u, v):
            return u * v * ufl.dx

        def L_form(v, ctx):
            f = dfem.Function(ctx.V)
            f.interpolate(rhs_f_expr)
            return f * v * ufl.dx

        fine_mesh = dmesh.create_unit_square(
            MPI.COMM_SELF, cls.N_CELLS, cls.N_CELLS, dmesh.CellType.triangle)
        pde_data = FenicsxLinearPDE(
            element=("Lagrange", 1), a_form=a_form, b_form=b_form,
            L_form=L_form, bcs_factory=bcs_factory, mesh_list=[fine_mesh])

        K = pde_data.K_free
        M_lump = pde_data.M_lump_free
        M_lump_diag = pde_data.M_lump_free_diag
        rhs_vec = pde_data.rhs_free
        N = pde_data.num_free_dof

        amg = HypreAMG(
            pc_hypre_boomeramg_strong_threshold=0.5,
            pc_hypre_boomeramg_coarsen_type="HMIS",
            pc_hypre_boomeramg_interp_type="ext+i",
        )

        yd_free = pde_data.nodal_interpolation_free(target_state_expr).reshape(-1, 1)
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
            control_mass_mat=[M_lump], precond=amg,
        )
        problem = OCProblem(pde=pde, obj=objective)

        free_coords = pde_data.free_dof_coordinates.T
        u_star = exact_control_expr(free_coords)
        y_star = exact_state_expr(free_coords)
        p_star = exact_adjoint_expr(free_coords)
        return problem, u_star, y_star, p_star, M_lump

    @classmethod
    def _solve(cls, problem):
        solver = MINRES(problem=problem, max_iter=200, rtol=1e-10,
                            verbose=False)
        sol = solver.solve()
        N = problem.pde.num_state_dof
        return sol[:N], sol[N:2*N], sol[2*N:]

    def test_solution_accuracy(self):
        problem, u_star, y_star, p_star, M_op = self._build_problem()
        y_h, u_h, p_h = self._solve(problem)

        rel_err_u = np.linalg.norm(u_h - u_star, np.inf) / np.linalg.norm(u_star, np.inf)
        rel_err_y = np.linalg.norm(y_h - y_star, np.inf) / np.linalg.norm(y_star, np.inf)
        rel_err_p = np.linalg.norm(p_h - p_star, np.inf) / np.linalg.norm(p_star, np.inf)
        assert rel_err_u < 5e-2
        assert rel_err_y < 5e-2
        assert rel_err_p < 5e-2

    def test_kkt_residuals(self):
        problem, _, _, _, M_op = self._build_problem()
        y_h, u_h, p_h = self._solve(problem)

        K = problem.pde.lhs_mat
        B_op = problem.pde.control_op_stacked
        f = problem.pde.rhs_vec
        yd = problem.obj.state_terms[0].target_vec.reshape(-1)
        alpha = self.ALPHA

        pde_res = K @ y_h - B_op @ u_h - f
        adj_res = K.T @ p_h + (M_op @ y_h - M_op @ yd)
        opt_res = alpha * (M_op @ u_h) - B_op.T @ p_h

        sol_norm = max(np.linalg.norm(y_h, np.inf), 1.0)
        assert np.linalg.norm(pde_res, np.inf) / sol_norm < 1e-7
        assert np.linalg.norm(adj_res, np.inf) / sol_norm < 1e-7
        assert np.linalg.norm(opt_res, np.inf) / sol_norm < 1e-7


class TestMINRESParabolicAMG:
    """MINRES on the unconstrained parabolic OCP with AMG.

    min  1/2 int_0^T ||y - y_d||^2 + alpha/2 int_0^T ||u||^2
    s.t. y_t - Delta y = u + f,  y|_dOmega=0,  y(.,0)=y_0.
    """

    DIM = 2
    T_FINAL = 1.0
    ALPHA = 0.05
    N_CELLS = 32
    N_T = 16

    @classmethod
    def _build_problem(cls):
        A_COEF = 4.0 / (cls.DIM * np.pi**2 * cls.ALPHA)
        B_COEF = 4.0 / ((4.0 + cls.DIM * np.pi**2) * cls.ALPHA)
        C1 = (cls.DIM * np.pi**2 / 4.0) + 4.0 / (cls.DIM * np.pi**2 * cls.ALPHA)
        C2 = 1.0 - (cls.DIM * np.pi**2 / 4.0) - 4.0 / ((4.0 + cls.DIM * np.pi**2) * cls.ALPHA)

        def _cosprod(x):
            return np.prod(np.cos(0.5 * np.pi * x), axis=-1, keepdims=True)

        def exact_state(x, t):
            return (A_COEF * np.exp(cls.T_FINAL) - B_COEF * np.exp(t)) * _cosprod(x)

        def exact_control(x, t):
            return 20.0 * (np.exp(cls.T_FINAL) - np.exp(t)) * _cosprod(x)

        def exact_adjoint(x, t):
            return cls.ALPHA * exact_control(x, t)

        def source_f(x, t):
            return np.zeros_like(_cosprod(x))

        def target_yd(x, t):
            return (C1 * np.exp(cls.T_FINAL) + C2 * np.exp(t)) * _cosprod(x)

        def initial_y0(x):
            return exact_state(x, 0.0)

        def bcs_factory(V):
            msh = V.mesh
            msh.topology.create_connectivity(msh.topology.dim - 1, msh.topology.dim)
            bdry_facets = dmesh.exterior_facet_indices(msh.topology)
            bdry_dofs = dfem.locate_dofs_topological(V, msh.topology.dim - 1, bdry_facets)
            return [dfem.dirichletbc(0.0, bdry_dofs, V)]

        def a_form(y, v):
            return ufl.inner(ufl.grad(y), ufl.grad(v)) * ufl.dx

        def b_form(u, v):
            return u * v * ufl.dx

        def L_form(v, ctx):
            f0 = dfem.Constant(ctx.mesh, 0.0)
            return f0 * v * ufl.dx

        fine_mesh = dmesh.create_rectangle(
            MPI.COMM_SELF,
            [np.array([-1.0, -1.0]), np.array([1.0, 1.0])],
            [cls.N_CELLS, cls.N_CELLS], dmesh.CellType.triangle)

        import scipy.sparse as sp
        from ocpde.spacetime import (
            BackwardEuler, TDPDELinear, TimeHomoQuadObjective)

        pde_data = FenicsxLinearPDE(
            element=("Lagrange", 1), a_form=a_form, b_form=b_form,
            L_form=L_form, bcs_factory=bcs_factory, mesh_list=[fine_mesh])

        mass_lump_diag = np.asarray(pde_data.M_lump_free_diag, dtype=np.float64)
        M_lump_op = sp.diags(mass_lump_diag, format="csr")
        free_coords = pde_data.free_dof_coordinates
        y0_vec = np.asarray(initial_y0(free_coords), dtype=np.float64).reshape(-1)
        tdpde = TDPDELinear(
            lhs_mat_1=M_lump_op, lhs_mat_0=pde_data.K_free, control_ops=[M_lump_op],
            rhs_vec=None, initial=y0_vec, free_coords=free_coords)
        amg = HypreAMG(
            pc_hypre_boomeramg_strong_threshold=0.5,
            pc_hypre_boomeramg_coarsen_type="HMIS",
            pc_hypre_boomeramg_interp_type="ext+i",
        )
        scheme = BackwardEuler(n_t=cls.N_T, t_final=cls.T_FINAL)
        pde, layout = tdpde.discretize(
            scheme, spatial_precond=amg, install_as="precond",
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
        assert np.linalg.norm(pde_res, np.inf) / sol_norm < 1e-6
        assert np.linalg.norm(adj_res, np.inf) / sol_norm < 1e-6
        assert np.linalg.norm(opt_res, np.inf) / sol_norm < 1e-6


class TestMINRESNewtonConsistency:
    """NewtonLinear must agree with MINRES on a linear-quadratic problem.

    One Newton step from zero on an LQ problem produces the exact LQ solution;
    both iterates should agree up to MINRES tolerance.
    """

    ALPHA = 1e-3
    N_CELLS = 32

    @classmethod
    def _build_problem(cls):
        alpha = cls.ALPHA

        def _sin_mode(x):
            return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1])

        def rhs_f_expr(x):
            return (2.0 * np.pi**4 * alpha - 2.0) * _sin_mode(x)

        def target_state_expr(x):
            return 5.0 * np.pi**2 * alpha * _sin_mode(x)

        def bcs_factory(V):
            msh = V.mesh
            msh.topology.create_connectivity(msh.topology.dim - 1, msh.topology.dim)
            bdry_facets = dmesh.exterior_facet_indices(msh.topology)
            bdry_dofs = dfem.locate_dofs_topological(V, msh.topology.dim - 1, bdry_facets)
            return [dfem.dirichletbc(0.0, bdry_dofs, V)]

        def a_form(y, v):
            return ufl.inner(ufl.grad(y), ufl.grad(v)) * ufl.dx

        def b_form(u, v):
            return u * v * ufl.dx

        def L_form(v, ctx):
            f = dfem.Function(ctx.V)
            f.interpolate(rhs_f_expr)
            return f * v * ufl.dx

        fine_mesh = dmesh.create_unit_square(
            MPI.COMM_SELF, cls.N_CELLS, cls.N_CELLS, dmesh.CellType.triangle)
        pde_data = FenicsxLinearPDE(
            element=("Lagrange", 1), a_form=a_form, b_form=b_form,
            L_form=L_form, bcs_factory=bcs_factory, mesh_list=[fine_mesh])

        K = pde_data.K_free
        M_lump = pde_data.M_lump_free
        M_lump_diag = pde_data.M_lump_free_diag
        rhs_vec = pde_data.rhs_free
        N = pde_data.num_free_dof

        amg = HypreAMG(
            pc_hypre_boomeramg_strong_threshold=0.5,
            pc_hypre_boomeramg_coarsen_type="HMIS",
            pc_hypre_boomeramg_interp_type="ext+i",
        )

        yd_free = pde_data.nodal_interpolation_free(target_state_expr).reshape(-1, 1)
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
            control_mass_mat=[M_lump], precond=amg,
        )
        return OCProblem(pde=pde, obj=objective)

    def test_newton_matches_full(self):
        problem = self._build_problem()

        sol_full = MINRES(problem=problem, max_iter=200,
                              rtol=1e-10, verbose=False).solve()
        sol_newton = NewtonLinear(
            problem=problem, newton_max_iter=3, atol=1e-8,
            minres_max_iter=200, minres_rtol=1e-10, verbose=False).solve()

        rel_diff = (np.linalg.norm(sol_full - sol_newton, np.inf)
                    / max(np.linalg.norm(sol_full, np.inf), 1.0))
        assert rel_diff < 1e-6


class TestMINRESNewtonNonlinear:
    """NewtonLinear converges on a non-quadratic objective.

    J(y,u) = 1/2 ||y-y_d||_M^2 + gamma/4 ||y-y_d||_M^4 + alpha/2 ||u||_M^2

    The quartic term makes J non-quadratic but keeps the Hessian SPD.
    """

    ALPHA = 1e-3
    GAMMA = 1e-2
    N_CELLS = 32

    @classmethod
    def _build_problem(cls):
        alpha, gamma = cls.ALPHA, cls.GAMMA

        def _sin_mode(x):
            return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1])

        def rhs_f_expr(x):
            return (2.0 * np.pi**4 * alpha - 2.0) * _sin_mode(x)

        def target_state_expr(x):
            return 5.0 * np.pi**2 * alpha * _sin_mode(x)

        def bcs_factory(V):
            msh = V.mesh
            msh.topology.create_connectivity(msh.topology.dim - 1, msh.topology.dim)
            bdry_facets = dmesh.exterior_facet_indices(msh.topology)
            bdry_dofs = dfem.locate_dofs_topological(V, msh.topology.dim - 1, bdry_facets)
            return [dfem.dirichletbc(0.0, bdry_dofs, V)]

        def a_form(y, v):
            return ufl.inner(ufl.grad(y), ufl.grad(v)) * ufl.dx

        def b_form(u, v):
            return u * v * ufl.dx

        def L_form(v, ctx):
            f = dfem.Function(ctx.V)
            f.interpolate(rhs_f_expr)
            return f * v * ufl.dx

        fine_mesh = dmesh.create_unit_square(
            MPI.COMM_SELF, cls.N_CELLS, cls.N_CELLS, dmesh.CellType.triangle)
        pde_data = FenicsxLinearPDE(
            element=("Lagrange", 1), a_form=a_form, b_form=b_form,
            L_form=L_form, bcs_factory=bcs_factory, mesh_list=[fine_mesh])

        K = pde_data.K_free
        M_lump = pde_data.M_lump_free
        M_lump_diag = pde_data.M_lump_free_diag
        rhs_vec = pde_data.rhs_free
        N = pde_data.num_free_dof
        M_op = M_lump
        B_op = M_lump

        amg = HypreAMG(
            pc_hypre_boomeramg_strong_threshold=0.5,
            pc_hypre_boomeramg_coarsen_type="HMIS",
            pc_hypre_boomeramg_interp_type="ext+i",
        )

        yd_free = pde_data.nodal_interpolation_free(target_state_expr).reshape(-1)
        state_lump = np.asarray(M_lump_diag).reshape(-1)

        def obj_grad_state(y, u):
            d = np.asarray(y).reshape(-1) - yd_free
            s = np.asarray(M_op @ d).reshape(-1)
            return (1.0 + gamma * float(d @ s)) * s

        def obj_grad_control(y, u):
            return np.asarray(alpha * (M_op @ np.asarray(u))).reshape(-1)

        def obj_hess_state_state(y, u):
            d = np.asarray(y).reshape(-1) - yd_free
            s = np.asarray(M_op @ d).reshape(-1)
            scale = 1.0 + gamma * float(d @ s)
            return scale * sp.csr_matrix(M_op)

        def obj_hess_control_control(y, u):
            return alpha * sp.csr_matrix(M_op)

        def obj_hess_state_control(y, u):
            return sp.csr_matrix((N, N))

        def obj_hess_state_state_lump(y, u):
            d = np.asarray(y).reshape(-1) - yd_free
            s = np.asarray(M_op @ d).reshape(-1)
            scale = 1.0 + gamma * float(d @ s)
            return scale * state_lump

        def obj_hess_control_control_lump(y, u):
            return alpha * state_lump

        objective = Objective(
            obj=lambda y, u: None,
            obj_grad_state=obj_grad_state,
            obj_grad_control=obj_grad_control,
            obj_hess_state_state=obj_hess_state_state,
            obj_hess_control_control=obj_hess_control_control,
            obj_hess_state_control=obj_hess_state_control,
            is_obj_hess_const=False,
            is_obj_hess_block_diagonal=True,
            obj_hess_precond=None,
            obj_hess_state_state_lump=obj_hess_state_state_lump,
            obj_hess_control_control_lump=obj_hess_control_control_lump,
        )
        pde = PDELinear(
            num_state_dof=N, lhs_mat=K, control_ops=[B_op],
            rhs_vec=rhs_vec, state_lump_diag=M_lump_diag,
            control_lump_diags=[M_lump_diag],
            control_mass_mat=[M_op], precond=amg,
        )
        return OCProblem(pde=pde, obj=objective)

    def test_newton_converges(self):
        problem = self._build_problem()
        solver = NewtonLinear(
            problem=problem, newton_max_iter=15, atol=1e-8,
            minres_max_iter=200, minres_rtol=1e-10, verbose=False)
        sol = solver.solve()

        N = problem.pde.num_state_dof
        y_h, u_h, p_h = sol[:N], sol[N:2*N], sol[2*N:]
        assert np.all(np.isfinite(sol))

        kkt_res = solver._compute_optimality_residual(sol)
        assert kkt_res < 1e-7
