"""Tests for the InexactUzawaLinear solver without FEniCS dependencies."""

import numpy as np

from ocpde.fem.utils.unit_square_tri_mesh_p1 import UnitSquareTriMeshP1
from ocpde.preconditioners.multigrid import TriangleP1Multigrid
from ocpde.problems import (
    OCProblem,
    PDELinear,
    ControlConstraint,
    QuadObjective,
    StateQuadTerm,
    ControlQuadTerm,
)
from ocpde.solvers.inuzawa.solver import InexactUzawaLinear


class TestInUzawaEllipticDirichlet:
    """InexactUzawaLinear on the elliptic OCP with Dirichlet BCs.

    min  1/2 ||y - y_d||_M^2 + alpha/2 ||u||_M^2
    s.t. -Delta y = u + f in (0,1)^2,  y=0 on boundary,  a <= u <= b.
    """

    ALPHA = 1e-2
    LOWER_BOUND = 0.3
    UPPER_BOUND = 1.0
    DISCRET_LEVEL = 5

    @classmethod
    def _build_problem(cls):
        alpha = cls.ALPHA
        lower, upper = cls.LOWER_BOUND, cls.UPPER_BOUND

        sin_mode = lambda x: np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])
        exact_control = lambda x: np.clip(2.0 * sin_mode(x), lower, upper)
        exact_state = lambda x: np.pi**2 * alpha * sin_mode(x)
        rhs_f = lambda x: 2.0 * np.pi**4 * alpha * sin_mode(x) - exact_control(x)
        target_state = lambda x: 5.0 * np.pi**2 * alpha * sin_mode(x)

        fem = UnitSquareTriMeshP1(discret_level=cls.DISCRET_LEVEL)
        N = fem.num_free_dof

        K = fem.stiffness_free(lambda x: np.eye(2))
        M_lump = fem.mass_lumped_free()
        M_lump_diag = np.asarray(M_lump.diagonal(), dtype=np.float64)

        ydh_free = fem.nodal_interpolation_free(target_state)
        rhs_vec = fem.rhs_vec_free(rhs_f)

        multigrid = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
        multigrid.construct_res_list()

        objective = QuadObjective(
            state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_lump,
                                       target_vec=ydh_free, mass_lump_diag=M_lump_diag)],
            control_terms=[ControlQuadTerm(weight=alpha, mass_mat=M_lump,
                                           mass_lump_diag=M_lump_diag)],
        )
        pde = PDELinear(
            num_state_dof=N, lhs_mat=K, control_ops=[M_lump],
            rhs_vec=rhs_vec, state_lump_diag=M_lump_diag,
            control_lump_diags=[M_lump_diag],
            control_mass_mat=[M_lump], precond=multigrid,
        )
        control_constraint = ControlConstraint(
            lower_bounds=[np.full((N,), lower)],
            upper_bounds=[np.full((N,), upper)],
        )
        problem = OCProblem(pde=pde, obj=objective,
                            control_constraint=control_constraint)

        node_free = fem.node[fem.free_dof, :]
        u_star = exact_control(node_free).reshape(-1)
        y_star = exact_state(node_free).reshape(-1)
        return problem, u_star, y_star, M_lump

    @classmethod
    def _solve(cls, problem):
        solver = InexactUzawaLinear(
            problem=problem, max_iter=200, atol=1e-5,
            state_step_size=0.5, verbose=False,
        )
        sol = solver.solve()
        N = problem.pde.num_state_dof
        y_h = sol[:N]
        u_h = sol[N:2 * N]
        return y_h, u_h

    def test_solution_accuracy(self):
        problem, u_star, y_star, M_op = self._build_problem()
        y_h, u_h = self._solve(problem)

        rel_err_u = np.linalg.norm(u_h - u_star, np.inf) / np.linalg.norm(u_star, np.inf)
        rel_err_y = np.linalg.norm(y_h - y_star, np.inf) / np.linalg.norm(y_star, np.inf)
        assert rel_err_u < 5e-2
        assert rel_err_y < 5e-2

        diff_u = (u_h - u_star).reshape(-1, 1)
        diff_y = (y_h - y_star).reshape(-1, 1)
        M_norm_u = float(np.sqrt((diff_u.T @ (M_op @ diff_u))[0, 0]))
        M_norm_y = float(np.sqrt((diff_y.T @ (M_op @ diff_y))[0, 0]))
        M_norm_u_star = float(np.sqrt((u_star.reshape(-1, 1).T @ (M_op @ u_star.reshape(-1, 1)))[0, 0]))
        M_norm_y_star = float(np.sqrt((y_star.reshape(-1, 1).T @ (M_op @ y_star.reshape(-1, 1)))[0, 0]))
        assert M_norm_u / M_norm_u_star < 5e-2
        assert M_norm_y / M_norm_y_star < 5e-2

    def test_pde_residual(self):
        problem, _, _, _ = self._build_problem()
        y_h, u_h = self._solve(problem)

        K = problem.pde.lhs_mat
        M = problem.pde.control_op_stacked
        f = problem.pde.rhs_vec
        pde_res = K @ y_h - M @ u_h - f

        rhs_norm = np.linalg.norm(f, np.inf)
        rel_pde_res = np.linalg.norm(pde_res, np.inf) / max(rhs_norm, 1.0)
        assert rel_pde_res < 1e-3

    def test_box_constraints(self):
        problem, _, _, _ = self._build_problem()
        _, u_h = self._solve(problem)
        assert np.all(u_h >= self.LOWER_BOUND - 1e-6)
        assert np.all(u_h <= self.UPPER_BOUND + 1e-6)


class TestInUzawaEllipticUnconstrained:
    """InexactUzawaLinear on the same elliptic OCP without box constraints.

    Same manufactured solution but u* = 2 sin(pi x1) sin(pi x2) (no clip).
    """

    ALPHA = 1e-2
    DISCRET_LEVEL = 5

    @classmethod
    def _build_problem(cls):
        alpha = cls.ALPHA

        sin_mode = lambda x: np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])
        exact_control = lambda x: 2.0 * sin_mode(x)
        exact_state = lambda x: np.pi**2 * alpha * sin_mode(x)
        rhs_f = lambda x: 2.0 * np.pi**4 * alpha * sin_mode(x) - 2.0 * sin_mode(x)
        target_state = lambda x: 5.0 * np.pi**2 * alpha * sin_mode(x)

        fem = UnitSquareTriMeshP1(discret_level=cls.DISCRET_LEVEL)
        N = fem.num_free_dof

        K = fem.stiffness_free(lambda x: np.eye(2))
        M_lump = fem.mass_lumped_free()
        M_lump_diag = np.asarray(M_lump.diagonal(), dtype=np.float64)

        ydh_free = fem.nodal_interpolation_free(target_state)
        rhs_vec = fem.rhs_vec_free(rhs_f)

        multigrid = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
        multigrid.construct_res_list()

        objective = QuadObjective(
            state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_lump,
                                       target_vec=ydh_free, mass_lump_diag=M_lump_diag)],
            control_terms=[ControlQuadTerm(weight=alpha, mass_mat=M_lump,
                                           mass_lump_diag=M_lump_diag)],
        )
        pde = PDELinear(
            num_state_dof=N, lhs_mat=K, control_ops=[M_lump],
            rhs_vec=rhs_vec, state_lump_diag=M_lump_diag,
            control_lump_diags=[M_lump_diag],
            control_mass_mat=[M_lump], precond=multigrid,
        )
        problem = OCProblem(pde=pde, obj=objective,
                            control_constraint=None)

        node_free = fem.node[fem.free_dof, :]
        u_star = exact_control(node_free).reshape(-1)
        y_star = exact_state(node_free).reshape(-1)
        return problem, u_star, y_star, M_lump

    @classmethod
    def _solve(cls, problem):
        solver = InexactUzawaLinear(
            problem=problem, max_iter=200, atol=1e-5,
            state_step_size=0.5, verbose=False,
        )
        sol = solver.solve()
        N = problem.pde.num_state_dof
        y_h = sol[:N]
        u_h = sol[N:2 * N]
        return y_h, u_h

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
        rel_pde_res = np.linalg.norm(pde_res, np.inf) / max(rhs_norm, 1.0)
        assert rel_pde_res < 1e-3
