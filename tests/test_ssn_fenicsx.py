"""Tests for the SSN solver with FEniCSx + AMG dependencies."""

import numpy as np
import pytest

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
    StateQuadTerm,
    ControlQuadTerm,
    ControlConstraint,
)
from ocpde.solvers.ssn.solver import SSNLinear


class TestSSNEllipticAMG:
    """SSN on the elliptic OCP with FEniCSx mesh + BoomerAMG.

    min  1/2 ||y - y_d||_M^2 + alpha/2 ||u||_M^2
    s.t. -Delta y = u + f in (0,1)^2,  y=0 on boundary,  0.3 <= u <= 1.0.
    """

    ALPHA = 1e-3
    LOWER_BOUND = 0.3
    UPPER_BOUND = 1.0
    N_CELLS = 64

    @classmethod
    def _build_problem(cls):
        alpha = cls.ALPHA
        lower, upper = cls.LOWER_BOUND, cls.UPPER_BOUND

        def _sin_mode(x):
            return np.sin(np.pi * x[0]) * np.sin(np.pi * x[1])

        def rhs_f_expr(x):
            return 2.0 * np.pi**4 * alpha * _sin_mode(x) - np.clip(
                2.0 * _sin_mode(x), lower, upper)

        def target_state_expr(x):
            return 5.0 * np.pi**2 * alpha * _sin_mode(x)

        def exact_control_expr(x):
            return np.clip(2.0 * _sin_mode(x), lower, upper)

        def exact_state_expr(x):
            return np.pi**2 * alpha * _sin_mode(x)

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
        control_constraint = ControlConstraint(
            lower_bounds=[np.full((N,), lower)],
            upper_bounds=[np.full((N,), upper)],
        )
        problem = OCProblem(pde=pde, obj=objective,
                            control_constraint=control_constraint)

        free_coords = pde_data.free_dof_coordinates.T
        u_star = exact_control_expr(free_coords)
        y_star = exact_state_expr(free_coords)
        return problem, u_star, y_star, M_lump

    @classmethod
    def _solve(cls, problem):
        ssn = SSNLinear(problem=problem, prox_param=cls.ALPHA, atol=1e-8,
                      gmres_sigma=1e-1, clip_control=True)
        sol = ssn.solve()
        N = problem.pde.num_state_dof
        return sol[:N], sol[N:2*N]

    def test_solution_accuracy(self):
        problem, u_star, y_star, M_op = self._build_problem()
        y_h, u_h = self._solve(problem)

        rel_err_u = np.linalg.norm(u_h - u_star, np.inf) / np.linalg.norm(u_star, np.inf)
        rel_err_y = np.linalg.norm(y_h - y_star, np.inf) / np.linalg.norm(y_star, np.inf)
        assert rel_err_u < 5e-2
        assert rel_err_y < 5e-2

    def test_pde_residual(self):
        problem, _, _, _ = self._build_problem()
        y_h, u_h = self._solve(problem)

        K = problem.pde.lhs_mat
        M = problem.pde.control_op_stacked
        f = problem.pde.rhs_vec
        pde_res = K @ y_h - M @ u_h - f
        rhs_norm = np.linalg.norm(f, np.inf)
        # SSN's native r_p block, which the stop drives to rtol * Ref_p = 1e-6 * 1.
        assert np.linalg.norm(pde_res, np.inf) / max(rhs_norm, 1.0) < 1e-6

    def test_box_constraints(self):
        problem, _, _, _ = self._build_problem()
        _, u_h = self._solve(problem)
        assert np.all(u_h >= self.LOWER_BOUND - 1e-6)
        assert np.all(u_h <= self.UPPER_BOUND + 1e-6)


class TestSSNParabolicAMG:
    """SSN on the parabolic OCP with FEniCSx + BoomerAMG.

    min  1/2 int_0^T ||y - y_d||^2 + alpha/2 int_0^T ||u||^2
    s.t. y_t - Delta y = u + f,  y|_dOmega=0,  y(.,0)=y_0,  u<=20.
    """

    DIM = 2
    T_FINAL = 1.0
    ALPHA = 0.05
    LOWER_BOUND = -1.0e6
    UPPER_BOUND = 20.0
    N_CELLS = 32
    N_T = 16

    @classmethod
    def _build_problem(cls):
        A = 4.0 / (cls.DIM * np.pi**2 * cls.ALPHA)
        B = 4.0 / ((4.0 + cls.DIM * np.pi**2) * cls.ALPHA)
        C1 = (cls.DIM * np.pi**2 / 4.0) + 4.0 / (cls.DIM * np.pi**2 * cls.ALPHA)
        C2 = 1.0 - (cls.DIM * np.pi**2 / 4.0) - 4.0 / ((4.0 + cls.DIM * np.pi**2) * cls.ALPHA)

        def _cosprod(x):
            return np.prod(np.cos(0.5 * np.pi * x), axis=-1, keepdims=True)

        def exact_state(x, t):
            return (A * np.exp(cls.T_FINAL) - B * np.exp(t)) * _cosprod(x)

        def exact_control(x, t):
            return np.minimum(20.0 * (np.exp(cls.T_FINAL) - np.exp(t)) * _cosprod(x),
                              cls.UPPER_BOUND)

        def source_f(x, t):
            return 20.0 * (np.exp(cls.T_FINAL) - np.exp(t)) * _cosprod(x) - exact_control(x, t)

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
        load = lambda t: mass_lump_diag * np.asarray(source_f(free_coords, t)).reshape(-1)
        tdpde = TDPDELinear(
            lhs_mat_1=M_lump_op, lhs_mat_0=pde_data.K_free, control_ops=[M_lump_op],
            rhs_vec=load, initial=y0_vec, free_coords=free_coords)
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
        N_total = layout.num_state_dof
        control_constraint = ControlConstraint(
            lower_bounds=[np.full((N_total,), cls.LOWER_BOUND)],
            upper_bounds=[np.full((N_total,), cls.UPPER_BOUND)],
        )
        problem = OCProblem(pde=pde, obj=objective,
                            control_constraint=control_constraint)

        M_stacked = pde.control_op_stacked
        u_star = layout.nodal_interpolation(exact_control)
        y_star = layout.nodal_interpolation(exact_state)
        return problem, u_star, y_star, M_stacked, layout.tau

    @classmethod
    def _solve(cls, problem):
        ssn = SSNLinear(problem=problem, prox_param=cls.ALPHA, atol=1e-8,
                      gmres_sigma=1e-3, max_iter=30, clip_control=True)
        sol = ssn.solve()
        N = problem.pde.num_state_dof
        return sol[:N], sol[N:2*N]

    def test_solution_accuracy(self):
        problem, u_star, y_star, M_stacked, tau = self._build_problem()
        y_h, u_h = self._solve(problem)

        def L2L2_norm(v):
            return float(np.sqrt(tau * (v.reshape(1, -1) @ (M_stacked @ v.reshape(-1, 1)))[0, 0]))

        rel_err_u = L2L2_norm(u_h - u_star) / L2L2_norm(u_star)
        rel_err_y = L2L2_norm(y_h - y_star) / L2L2_norm(y_star)
        assert rel_err_u < 5e-2
        assert rel_err_y < 5e-2

    def test_pde_residual(self):
        problem, _, _, _, _ = self._build_problem()
        y_h, u_h = self._solve(problem)

        K = problem.pde.lhs_mat
        M = problem.pde.control_op_stacked
        f = problem.pde.rhs_vec
        pde_res = K @ y_h - M @ u_h - f
        rhs_norm = np.linalg.norm(f, np.inf)
        assert np.linalg.norm(pde_res, np.inf) / max(rhs_norm, 1.0) < 1e-6

    def test_box_constraints(self):
        problem, _, _, _, _ = self._build_problem()
        _, u_h = self._solve(problem)
        assert np.all(u_h <= self.UPPER_BOUND + 1e-4)
