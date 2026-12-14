"""Tests for the ADMM solver without FEniCS dependencies."""

import warnings

import numpy as np
import pytest

from ocpde.fem.utils.unit_square_tri_mesh_p1 import UnitSquareTriMeshP1
from ocpde.preconditioners.multigrid import TriangleP1Multigrid
from ocpde.problems import (
    OCProblem,
    PDELinear,
    Objective,
    ControlConstraint,
    QuadObjective,
    StateQuadTerm,
    ControlQuadTerm,
)
from ocpde.solvers.admm import ADMMLinear
from ocpde.solvers.kkt_hilbert import KKTStopCrit
from ocpde.solvers.ssn.solver import SSNLinear


def _build_elliptic(alpha, lower, upper, discret_level=5, clip_exact=True):
    """Elliptic OCP on (0,1)^2.  Returns (problem, u*, y*, M_lump)."""
    sin_mode = lambda x: np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])
    if clip_exact:
        exact_control = lambda x: np.clip(2.0 * sin_mode(x), lower, upper)
    else:
        exact_control = lambda x: 2.0 * sin_mode(x)
    exact_state = lambda x: np.pi**2 * alpha * sin_mode(x)
    rhs_f = lambda x: 2.0 * np.pi**4 * alpha * sin_mode(x) - exact_control(x)
    target_state = lambda x: 5.0 * np.pi**2 * alpha * sin_mode(x)

    fem = UnitSquareTriMeshP1(discret_level=discret_level)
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
    cc = None
    if clip_exact:
        cc = ControlConstraint(
            lower_bounds=[np.full((N,), lower)],
            upper_bounds=[np.full((N,), upper)],
        )
    problem = OCProblem(pde=pde, obj=objective, control_constraint=cc)

    node_free = fem.node[fem.free_dof, :]
    u_star = exact_control(node_free).reshape(-1)
    y_star = exact_state(node_free).reshape(-1)
    return problem, u_star, y_star, M_lump


class TestADMMEllipticDirichlet:
    """ADMM (default CG inner solver) on the box-constrained elliptic OCP."""

    ALPHA = 1e-2
    LOWER_BOUND = 0.3
    UPPER_BOUND = 1.0
    DISCRET_LEVEL = 5

    @classmethod
    def _build_problem(cls):
        return _build_elliptic(cls.ALPHA, cls.LOWER_BOUND, cls.UPPER_BOUND,
                               cls.DISCRET_LEVEL)

    @classmethod
    def _solve(cls, problem):
        admm = ADMMLinear(problem=problem, rtol=0.0, atol=1e-7, max_iter=200, verbose=False)
        sol = admm.solve()
        N = problem.pde.num_state_dof
        return sol[:N], sol[N:2 * N], admm

    def test_solution_accuracy(self):
        problem, u_star, y_star, M_op = self._build_problem()
        y_h, u_h, admm = self._solve(problem)
        assert admm.converged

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

    def test_matches_ssn(self):
        problem, _, _, _ = self._build_problem()
        y_h, u_h, _ = self._solve(problem)
        ssn = SSNLinear(problem=problem, prox_param=self.ALPHA, atol=1e-10,
                      gmres_sigma=1e-2, clip_control=True, )
        N = problem.pde.num_state_dof
        import io, contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            sol_s = ssn.solve()
        u_s = sol_s[N:2 * N]
        assert np.linalg.norm(u_h - u_s, np.inf) < 1e-4

    def test_pde_residual(self):
        problem, _, _, _ = self._build_problem()
        y_h, u_h, _ = self._solve(problem)
        K = problem.pde.lhs_mat
        M = problem.pde.control_op_stacked
        f = problem.pde.rhs_vec
        pde_res = K @ y_h - M @ u_h - f
        rel_pde_res = np.linalg.norm(pde_res, np.inf) / max(np.linalg.norm(f, np.inf), 1.0)
        assert rel_pde_res < 1e-3

    def test_box_constraints(self):
        problem, _, _, _ = self._build_problem()
        _, u_h, _ = self._solve(problem)
        assert np.all(u_h >= self.LOWER_BOUND - 1e-6)
        assert np.all(u_h <= self.UPPER_BOUND + 1e-6)

    def test_auto_beta_is_alpha(self):
        problem, _, _, _ = self._build_problem()
        admm = ADMMLinear(problem=problem, verbose=False)
        # beta=None (default) recovers ~alpha for the standard quadratic objective.
        assert np.isclose(admm.beta, self.ALPHA, rtol=1e-6)


class TestADMMEllipticUnconstrained:
    """ADMM on the elliptic OCP without box constraints (proximal-point limit)."""

    ALPHA = 1e-2
    DISCRET_LEVEL = 5

    @classmethod
    def _build_problem(cls):
        return _build_elliptic(cls.ALPHA, 0.0, 1.0, cls.DISCRET_LEVEL,
                               clip_exact=False)

    def test_matches_cg_reduced(self):
        from ocpde.solvers.cg import CG
        problem, u_star, y_star, M_op = self._build_problem()
        N = problem.pde.num_state_dof

        admm = ADMMLinear(
            problem=problem,
            rtol=0.0,
            atol=1e-10,
            max_iter=400,
            record_history=True,
            verbose=False,
        )
        sol = admm.solve()
        u_admm = sol[N:2 * N]
        assert admm.converged
        # Without a box, z == u identically and the dual reference collapses;
        # a zero reference passes the absolute residual through unchanged.
        assert all(rec.aux["ref_d"] == 0.0 for rec in admm.history.records)
        assert all(
            rec.aux["relres_d"] == rec.aux["r_dual"]
            for rec in admm.history.records
        )
        assert admm.metrics["dual_relative"] == pytest.approx(
            admm.history.records[-1].aux["r_dual"]
        )

        cg = CG(problem=problem, rtol=1e-10, max_iter=500)
        sol_cg = cg.solve()
        u_cg = sol_cg[N:2 * N]
        # Unconstrained ADMM is a proximal-point iteration on the same problem
        # CG solves directly; they agree up to the stopping tolerance.
        rel = np.linalg.norm(u_admm - u_cg, np.inf) / np.linalg.norm(u_cg, np.inf)
        assert rel < 1e-3

        rel_err_u = np.linalg.norm(u_admm - u_star, np.inf) / np.linalg.norm(u_star, np.inf)
        assert rel_err_u < 5e-2


class TestADMMInnerSolvers:
    """All inner solvers (cg / gd / ncg / lbfgs) reach the same optimum.

    The first-order line-search solvers only solve the subproblem inexactly
    (per the sigma-criterion), so they are held to a moderate accuracy.
    """

    ALPHA = 1e-2
    LOWER_BOUND = 0.3
    UPPER_BOUND = 1.0
    DISCRET_LEVEL = 4

    @classmethod
    def _ref(cls):
        import io, contextlib
        problem, u_star, y_star, M_op = _build_elliptic(
            cls.ALPHA, cls.LOWER_BOUND, cls.UPPER_BOUND, cls.DISCRET_LEVEL)
        N = problem.pde.num_state_dof
        ssn = SSNLinear(problem=problem, prox_param=cls.ALPHA, atol=1e-10,
                      gmres_sigma=1e-2, clip_control=True)
        with contextlib.redirect_stdout(io.StringIO()):
            u_s = ssn.solve()[N:2 * N]
        return problem, N, u_s

    def test_cg_matches_ssn(self):
        problem, N, u_s = self._ref()
        admm = ADMMLinear(problem=problem, subproblem_solver="cg", subproblem_tol=0.1,
                          rtol=0.0, atol=1e-7, max_iter=200, verbose=False)
        sol = admm.solve()
        assert admm.converged
        assert np.linalg.norm(sol[N:2 * N] - u_s, np.inf) < 1e-4

    @pytest.mark.parametrize("name", ["gd", "ncg", "lbfgs"])
    def test_first_order_reach_moderate_accuracy(self, name):
        problem, N, u_s = self._ref()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            admm = ADMMLinear(problem=problem, subproblem_solver=name, subproblem_tol=0.1,
                              rtol=0.0, atol=1e-6, max_iter=800,
                              subproblem_solver_opts={"max_iter": 200},
                              verbose=False)
            sol = admm.solve()
        u_h = sol[N:2 * N]
        rel_err = np.linalg.norm(u_h - u_s, np.inf) / np.linalg.norm(u_s, np.inf)
        assert rel_err < 5e-2
        assert np.all(u_h >= self.LOWER_BOUND - 1e-5)
        assert np.all(u_h <= self.UPPER_BOUND + 1e-5)


class TestADMMMultiBlock:
    """ADMM on a two-control-block elliptic OCP, compared against SSN."""

    ALPHA = 1e-2
    LOWER_BOUND = 0.3
    UPPER_BOUND = 1.0
    DISCRET_LEVEL = 4

    @classmethod
    def _build_problem(cls):
        alpha = cls.ALPHA
        sin_mode = lambda x: np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])
        rhs_f = lambda x: 0.5 * sin_mode(x)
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

        M1 = 0.5 * M_lump
        M2 = 1.0 * M_lump
        objective = QuadObjective(
            state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_lump,
                                       target_vec=ydh_free, mass_lump_diag=M_lump_diag)],
            control_terms=[
                ControlQuadTerm(weight=alpha, mass_mat=M_lump, mass_lump_diag=M_lump_diag),
                ControlQuadTerm(weight=2.0 * alpha, mass_mat=M_lump, mass_lump_diag=M_lump_diag),
            ],
        )
        pde = PDELinear(
            num_state_dof=N, lhs_mat=K, control_ops=[M1, M2],
            rhs_vec=rhs_vec, state_lump_diag=M_lump_diag,
            control_lump_diags=[M_lump_diag, M_lump_diag],
            control_mass_mat=[M_lump, M_lump], precond=multigrid,
        )
        cc = ControlConstraint(
            lower_bounds=[np.full((N,), cls.LOWER_BOUND), np.full((N,), -0.5)],
            upper_bounds=[np.full((N,), cls.UPPER_BOUND), np.full((N,), 0.5)],
        )
        problem = OCProblem(pde=pde, obj=objective, control_constraint=cc)
        return problem, N

    def test_matches_ssn_multiblock(self):
        import io, contextlib
        problem, N = self._build_problem()
        admm = ADMMLinear(problem=problem, rtol=0.0, atol=1e-8, max_iter=400, verbose=False)
        sol = admm.solve()
        Nu = problem.pde.num_control_dof
        u_admm = sol[N:N + Nu]
        assert admm.converged

        ssn = SSNLinear(problem=problem, prox_param=self.ALPHA, atol=1e-10,
                      gmres_sigma=1e-2, clip_control=True)
        with contextlib.redirect_stdout(io.StringIO()):
            sol_s = ssn.solve()
        u_s = sol_s[N:N + Nu]
        assert np.linalg.norm(u_admm - u_s, np.inf) < 1e-4

    def test_box_constraints_per_block(self):
        problem, N = self._build_problem()
        Nu = problem.pde.num_control_dof
        admm = ADMMLinear(problem=problem, rtol=0.0, atol=1e-8, max_iter=400, verbose=False)
        sol = admm.solve()
        u = sol[N:N + Nu]
        lb = problem.control_constraint.lower_bound
        ub = problem.control_constraint.upper_bound
        assert np.all(u >= lb - 1e-6)
        assert np.all(u <= ub + 1e-6)


class TestADMMRectangularControl:
    """Rectangular (boundary-control-like) control coupling.

    The control acts through a non-square operator; exercises the general
    (non-square) coupling branch of the inner solvers and of the SSN
    reference.
    """

    ALPHA = 1e-2
    LOWER_BOUND = 0.3
    UPPER_BOUND = 1.0
    DISCRET_LEVEL = 4

    @classmethod
    def _build_rectangular_control(cls):
        """Elliptic OCP with the control restricted to a sub-region.

        The coupling ``M_ctrl = M_lump[:, idx]`` is rectangular
        (``N x n_c`` with ``n_c < N``).
        """
        import scipy.sparse as sp
        alpha = cls.ALPHA
        sin_mode = lambda x: np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])
        rhs_f = lambda x: 0.5 * sin_mode(x)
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

        # Control acts only on the left half of the domain.
        node_free = fem.node[fem.free_dof, :]
        idx = np.where(node_free[:, 0] < 0.5)[0]
        n_c = int(idx.size)
        M_ctrl = M_lump.tocsc()[:, idx].tocsr()           # (N, n_c)
        ctrl_lump = M_lump_diag[idx].copy()
        R_ctrl = sp.diags(ctrl_lump, format="csr")        # control Gram

        objective = QuadObjective(
            state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_lump,
                                       target_vec=ydh_free,
                                       mass_lump_diag=M_lump_diag)],
            control_terms=[ControlQuadTerm(weight=alpha, mass_mat=R_ctrl,
                                           mass_lump_diag=ctrl_lump)],
        )
        pde = PDELinear(
            num_state_dof=N, lhs_mat=K, control_ops=[M_ctrl],
            rhs_vec=rhs_vec, state_lump_diag=M_lump_diag,
            control_lump_diags=[ctrl_lump],
            control_mass_mat=[R_ctrl], precond=multigrid,
        )
        cc = ControlConstraint(
            lower_bounds=[np.full((n_c,), -0.5)],
            upper_bounds=[np.full((n_c,), 0.5)],
        )
        problem = OCProblem(pde=pde, obj=objective,
                            control_constraint=cc)
        return problem, N, n_c

    def test_rectangular_control_matches_ssn(self):
        import io, contextlib
        problem, N, n_c = self._build_rectangular_control()
        admm = ADMMLinear(problem=problem, subproblem_solver="cg",
                          rtol=0.0, atol=1e-8, max_iter=400, verbose=False)
        sol = admm.solve()
        assert admm.converged
        ssn = SSNLinear(problem=problem, prox_param=self.ALPHA, atol=1e-10,
                      gmres_sigma=1e-2, clip_control=True)
        with contextlib.redirect_stdout(io.StringIO()):
            sol_s = ssn.solve()
        assert np.linalg.norm(sol[N:N + n_c] - sol_s[N:N + n_c], np.inf) < 1e-4


class TestADMMParabolic:
    """ADMM on the parabolic OCP with backward Euler."""

    DIM = 2
    T_FINAL = 1.0
    ALPHA = 0.05
    LOWER_BOUND = -1.0e6
    UPPER_BOUND = 20.0
    DISCRET_LEVEL = 5
    N_T = 16

    @classmethod
    def _build_problem(cls):
        import scipy.sparse as sp
        from ocpde.fem.domain.unit_square import UnitSquareTriPartitionDirichlet
        from ocpde.spacetime import (
            BackwardEuler, TDPDELinear, TimeHomoQuadObjective)

        A = 4.0 / (cls.DIM * np.pi**2 * cls.ALPHA)
        B = 4.0 / ((4.0 + cls.DIM * np.pi**2) * cls.ALPHA)
        C1 = (cls.DIM * np.pi**2 / 4.0) + 4.0 / (cls.DIM * np.pi**2 * cls.ALPHA)
        C2 = 1.0 - (cls.DIM * np.pi**2 / 4.0) - 4.0 / ((4.0 + cls.DIM * np.pi**2) * cls.ALPHA)

        cosprod = lambda x: np.prod(np.cos(0.5 * np.pi * x), axis=-1, keepdims=True)
        coeff_a = lambda x: np.eye(cls.DIM)
        exact_state = lambda x, t: (A * np.exp(cls.T_FINAL) - B * np.exp(t)) * cosprod(x)
        exact_control = lambda x, t: np.minimum(
            20.0 * (np.exp(cls.T_FINAL) - np.exp(t)) * cosprod(x), cls.UPPER_BOUND)
        source_f = lambda x, t: 20.0 * (np.exp(cls.T_FINAL) - np.exp(t)) * cosprod(x) - exact_control(x, t)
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
        load = lambda t: mass_lump_diag * np.asarray(source_f(free_coords, t)).reshape(-1)
        tdpde = TDPDELinear(
            lhs_mat_1=M_lump_op, lhs_mat_0=K, control_ops=[M_lump_op],
            state_mass_lump=mass_lump_diag,
            rhs_vec=load, initial=y0_vec, free_coords=free_coords)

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
        admm = ADMMLinear(problem=problem, rtol=0.0, atol=1e-6, max_iter=200, verbose=False)
        sol = admm.solve()
        N = problem.pde.num_state_dof
        return sol[:N], sol[N:2 * N], admm

    def test_solution_accuracy(self):
        problem, u_star, y_star, M_stacked, tau = self._build_problem()
        y_h, u_h, admm = self._solve(problem)
        assert admm.converged

        def L2L2_norm(v):
            return float(np.sqrt(tau * (v.reshape(1, -1) @ (M_stacked @ v.reshape(-1, 1)))[0, 0]))

        assert L2L2_norm(u_h - u_star) / L2L2_norm(u_star) < 5e-2
        assert L2L2_norm(y_h - y_star) / L2L2_norm(y_star) < 5e-2
        assert np.linalg.norm(u_h - u_star, np.inf) / np.linalg.norm(u_star, np.inf) < 0.15

    def test_pde_residual(self):
        problem, _, _, _, _ = self._build_problem()
        y_h, u_h, _ = self._solve(problem)
        K = problem.pde.lhs_mat
        M = problem.pde.control_op_stacked
        f = problem.pde.rhs_vec
        pde_res = K @ y_h - M @ u_h - f
        rel_pde_res = np.linalg.norm(pde_res, np.inf) / max(np.linalg.norm(f, np.inf), 1.0)
        assert rel_pde_res < 1e-5

    def test_box_constraints(self):
        problem, _, _, _, _ = self._build_problem()
        _, u_h, _ = self._solve(problem)
        assert np.all(u_h <= self.UPPER_BOUND + 1e-4)


class TestADMMOptions:
    """Adaptive-beta, history-recording and abort code paths."""

    ALPHA = 1e-2
    LOWER_BOUND = 0.3
    UPPER_BOUND = 1.0
    DISCRET_LEVEL = 4

    @classmethod
    def _build(cls):
        return _build_elliptic(cls.ALPHA, cls.LOWER_BOUND, cls.UPPER_BOUND,
                               cls.DISCRET_LEVEL)

    def test_adaptive_beta_converges(self):
        # beta="adaptive" -> the built-in residual-balancing rule.
        problem, u_star, _, _ = self._build()
        N = problem.pde.num_state_dof
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            admm = ADMMLinear(problem=problem, beta="adaptive",
                              rtol=0.0, atol=1e-7, max_iter=400, verbose=False)
            sol = admm.solve()
        assert admm.converged
        u_h = sol[N:2 * N]
        rel_err = np.linalg.norm(u_h - u_star, np.inf) / np.linalg.norm(u_star, np.inf)
        assert rel_err < 5e-2

    def test_custom_beta_rule_callback(self):
        # A callable beta is invoked each iteration and drives the penalty; a
        # constant rule keeps the auto-estimated initial value.
        problem, u_star, _, _ = self._build()
        N = problem.pde.num_state_dof
        calls = []

        def my_rule(beta, r_prim, r_dual, iteration):
            calls.append((beta, r_prim, r_dual, iteration))
            return beta

        admm = ADMMLinear(problem=problem, beta=my_rule,
                          rtol=0.0, atol=1e-7, max_iter=200, verbose=False)
        beta0 = admm.beta
        sol = admm.solve()
        assert np.isclose(admm.beta, beta0)
        assert len(calls) >= 1
        assert admm.converged
        u_h = sol[N:2 * N]
        rel_err = np.linalg.norm(u_h - u_star, np.inf) / np.linalg.norm(u_star, np.inf)
        assert rel_err < 5e-2

    def test_record_history(self):
        problem, _, _, _ = self._build()
        admm = ADMMLinear(problem=problem, rtol=0.0, atol=1e-7, max_iter=200,
                          record_history=True, verbose=False)
        admm.solve()
        assert admm.history is not None
        assert admm.history.n_records == (admm.last_iter or 0) + 1
        rec = admm.history.records[0]
        assert {"r_prim", "r_dual", "ref_p", "ref_d", "tol_p", "tol_d",
                "relres_p", "relres_d", "inner_iter", "beta"} <= set(rec.aux)
        if rec.aux["ref_p"] == 0.0:
            assert np.isinf(rec.aux["relres_p"])
        else:
            assert rec.aux["relres_p"] == rec.aux["r_prim"] / rec.aux["ref_p"]
        if rec.aux["ref_d"] == 0.0:
            assert np.isinf(rec.aux["relres_d"])
        else:
            assert rec.aux["relres_d"] == rec.aux["r_dual"] / rec.aux["ref_d"]
        assert rec.aux["tol_p"] == max(admm.rtol * rec.aux["ref_p"], admm.atol)
        assert rec.aux["tol_d"] == max(admm.rtol * rec.aux["ref_d"], admm.atol)

    def test_fixed_beta_override(self):
        problem, _, _, _ = self._build()
        admm = ADMMLinear(problem=problem, beta=0.02, verbose=False)
        assert np.isclose(admm.beta, 0.02)

    def test_beta_update_param_init_preferred(self):
        # An explicit 'init' wins over the auto curvature estimate, which
        # remains the strong-convexity modulus of the sigma default.
        problem, _, _, _ = self._build()
        admm = ADMMLinear(problem=problem, beta="adaptive",
                          beta_update_param={"init": 0.05}, verbose=False)
        assert np.isclose(admm.beta, 0.05)
        assert np.isclose(admm._curvature_m, self.ALPHA, rtol=1e-6)
        # 'max' = None lifts the default 1e6 cap on the initial value too.
        admm = ADMMLinear(problem=problem, beta="adaptive",
                          beta_update_param={"init": 1e8, "max": None}, verbose=False)
        assert np.isclose(admm.beta, 1e8)

    def test_beta_update_param_drives_the_rule(self):
        # grow / cap / shrink / floor / hold, with custom tau, mu and clamps.
        problem, _, _, _ = self._build()
        admm = ADMMLinear(problem=problem, beta="adaptive", verbose=False,
                          beta_update_param={"init": 1.0, "tau": 3.0, "mu": 4.0,
                                             "min": 0.5, "max": 2.0})
        assert np.isclose(admm.beta, 1.0)
        beta = admm._beta_rule(admm.beta, 10.0, 1.0, 0)  # primal dominates:
        assert np.isclose(beta, 2.0)                     # grow, clamped by 'max'
        beta = admm._beta_rule(beta, 1.0, 10.0, 1)       # dual dominates: shrink
        assert np.isclose(beta, 2.0 / 3.0)
        beta = admm._beta_rule(beta, 1.0, 10.0, 2)       # clamped by 'min'
        assert np.isclose(beta, 0.5)
        beta = admm._beta_rule(beta, 1.0, 1.0, 3)        # balanced: hold
        assert np.isclose(beta, 0.5)

    def test_beta_update_param_rejected(self):
        problem, _, _, _ = self._build()
        with pytest.raises(ValueError, match="not accepted"):
            ADMMLinear(problem=problem, beta="adaptive",
                       beta_update_param={"growth": 2.0}, verbose=False)
        with pytest.raises(ValueError, match="at least 1"):
            ADMMLinear(problem=problem, beta="adaptive",
                       beta_update_param={"tau": 0.5}, verbose=False)
        with pytest.raises(ValueError, match="clamp interval"):
            ADMMLinear(problem=problem, beta="adaptive",
                       beta_update_param={"init": 1e8}, verbose=False)

    def test_string_options_accept_any_case(self):
        problem, _, _, _ = self._build()
        admm = ADMMLinear(problem=problem, beta="Adaptive", subproblem_solver="CG",
                          inner_product="Mass", stop_criterion="KKT",
                          kkt_residual_mode="Hilbert", verbose=False)
        assert admm.stop_criterion == "kkt"
        assert admm.kkt_residual_mode == "hilbert"
        assert admm.subproblem_solver == "cg"

    def test_solve_clears_reported_state_up_front(self):
        # A second solve() must not expose the first run's verdict while it
        # is still in flight -- the reset happens before the first sweep.
        problem, _, _, _ = self._build()
        admm = ADMMLinear(problem=problem, max_iter=400, verbose=False)
        admm.solve()
        assert admm.converged and admm.metrics and admm.num_iters > 0

        seen, real = {}, admm._solve_u_subproblem

        def peek(*args, **kwargs):
            seen.setdefault("converged", admm.converged)
            seen.setdefault("metrics", dict(admm.metrics))
            seen.setdefault("num_iters", admm.num_iters)
            seen.setdefault("last_iter", admm.last_iter)
            seen.setdefault("relative_residual", admm.relative_residual)
            return real(*args, **kwargs)

        admm._solve_u_subproblem = peek
        admm.solve()
        assert seen == {"converged": False, "metrics": {}, "num_iters": 0,
                        "last_iter": None, "relative_residual": None}

    def test_invalid_beta_update_stops_on_last_finite_iterate(self):
        # A user rule returning garbage must not discard a usable iterate.
        problem, _, _, _ = self._build()
        admm = ADMMLinear(problem=problem, beta=lambda b, rp, rd, k: float("nan"),
                          rtol=0.0, atol=1e-14, max_iter=5, verbose=False)
        beta0 = admm.beta
        with pytest.warns(RuntimeWarning, match="invalid penalty"):
            sol = admm.solve()
        assert admm.stop_reason == "invalid_beta_update"
        assert not admm.converged
        assert np.isclose(admm.beta, beta0)  # left untouched by the bad rule
        assert admm.num_iters == 1
        assert np.all(np.isfinite(sol))

    def test_nonfinite_subproblem_stops_on_last_finite_iterate(self):
        # A diverged inner solve stops before the projection / dual update.
        problem, _, _, _ = self._build()
        admm = ADMMLinear(problem=problem, rtol=0.0, atol=1e-14, max_iter=5,
                          verbose=False)
        N_y, N_u = problem.pde.num_state_dof, problem.pde.num_control_dof
        real, calls = admm._solve_u_subproblem, []

        def poisoned(*args, **kwargs):
            outcome = real(*args, **kwargs)
            calls.append(outcome)
            if len(calls) == 2:
                outcome.u = np.full_like(outcome.u, np.nan)
            return outcome

        admm._solve_u_subproblem = poisoned
        with pytest.warns(RuntimeWarning, match="non-finite"):
            sol = admm.solve()
        assert admm.stop_reason == "nonfinite_subproblem"
        assert not admm.converged
        assert admm.num_iters == 2  # the aborted sweep counts, its work was done
        assert np.all(np.isfinite(sol))
        assert np.allclose(sol[N_y:N_y + N_u], admm.z)  # the first sweep's z

    def test_beta_update_param_ignored_without_the_builtin_rule(self):
        # A fixed or user-supplied beta owns the whole schedule.
        problem, _, _, _ = self._build()
        for beta in (0.02, None, lambda b, rp, rd, k: b):
            with pytest.warns(UserWarning, match="beta_update_param is ignored"):
                admm = ADMMLinear(problem=problem, beta=beta,
                                  beta_update_param={"tau": 3.0}, verbose=False)
            # The rule is the identity (or the user's own), unaffected by tau.
            assert np.isclose(admm._beta_rule(admm.beta, 10.0, 1.0, 0),
                              0.02 if beta == 0.02 else self.ALPHA)

    def test_auto_sigma_inside_provable_bound(self):
        # Default sigma = 0.9*sqrt(2m)/(sqrt(2m)+sqrt(beta)) with m the
        # control-curvature scale (~alpha) -- inside the provable range
        # sqrt(2m)/(sqrt(2m)+sqrt(beta)).  With the auto beta = m this is the
        # alpha-independent constant 0.9*sqrt(2)/(sqrt(2)+1).
        problem, _, _, _ = self._build()
        admm = ADMMLinear(problem=problem, verbose=False)
        m = admm._curvature_m
        assert np.isclose(m, self.ALPHA, rtol=1e-6)
        s2m = np.sqrt(2.0 * m)
        assert np.isclose(admm.sigma, 0.9 * s2m / (s2m + np.sqrt(admm.beta)))
        assert np.isclose(admm.sigma, 0.9 * np.sqrt(2.0) / (np.sqrt(2.0) + 1.0))
        assert admm.sigma < s2m / (s2m + np.sqrt(admm.beta))

    def test_sigma_override_wins(self):
        problem, _, _, _ = self._build()
        admm = ADMMLinear(problem=problem, subproblem_tol=0.3, verbose=False)
        assert admm.sigma == 0.3


class TestADMMGuardrails:
    """cg requires a quadratic objective; line-search inner solvers do not."""

    ALPHA = 1e-2
    GAMMA = 1e-2
    DISCRET_LEVEL = 4

    @classmethod
    def _build_nonquadratic(cls):
        import scipy.sparse as sp
        alpha, gamma = cls.ALPHA, cls.GAMMA
        sin_mode = lambda x: np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])
        rhs_f = lambda x: 0.5 * sin_mode(x)
        target_state = lambda x: 5.0 * np.pi**2 * alpha * sin_mode(x)

        fem = UnitSquareTriMeshP1(discret_level=cls.DISCRET_LEVEL)
        N = fem.num_free_dof
        K = fem.stiffness_free(lambda x: np.eye(2))
        M_lump = fem.mass_lumped_free()
        M_lump_diag = np.asarray(M_lump.diagonal(), dtype=np.float64)
        yd = fem.nodal_interpolation_free(target_state).reshape(-1)
        rhs_vec = fem.rhs_vec_free(rhs_f)
        multigrid = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
        multigrid.construct_res_list()
        M_op = M_lump

        def obj(y, u):
            d = np.asarray(y).reshape(-1) - yd
            s = M_op @ d
            state = 0.5 * float(d @ s) + 0.25 * gamma * float(d @ s) ** 2
            ctrl = 0.5 * alpha * float(np.asarray(u) @ (M_op @ np.asarray(u)))
            return state + ctrl

        def obj_grad_state(y, u):
            d = np.asarray(y).reshape(-1) - yd
            s = np.asarray(M_op @ d).reshape(-1)
            return (1.0 + gamma * float(d @ s)) * s

        def obj_grad_control(y, u):
            return np.asarray(alpha * (M_op @ np.asarray(u))).reshape(-1)

        def obj_hess_state_state(y, u):
            d = np.asarray(y).reshape(-1) - yd
            s = np.asarray(M_op @ d).reshape(-1)
            return (1.0 + gamma * float(d @ s)) * sp.csr_matrix(M_op)

        def obj_hess_control_control(y, u):
            return alpha * sp.csr_matrix(M_op)

        def obj_hess_state_control(y, u):
            return sp.csr_matrix((N, N))

        objective = Objective(
            obj=obj, obj_grad_state=obj_grad_state, obj_grad_control=obj_grad_control,
            obj_hess_state_state=obj_hess_state_state,
            obj_hess_control_control=obj_hess_control_control,
            obj_hess_state_control=obj_hess_state_control,
            is_obj_hess_const=False, is_obj_hess_block_diagonal=True,
            obj_hess_state_state_lump=lambda y, u: (
                1.0 + gamma * float((np.asarray(y).reshape(-1) - yd) @ (M_op @ (np.asarray(y).reshape(-1) - yd)))
            ) * M_lump_diag,
            obj_hess_control_control_lump=lambda y, u: alpha * M_lump_diag,
        )
        pde = PDELinear(
            num_state_dof=N, lhs_mat=K, control_ops=[M_op],
            rhs_vec=rhs_vec, state_lump_diag=M_lump_diag,
            control_lump_diags=[M_lump_diag],
            control_mass_mat=[M_op], precond=multigrid,
        )
        cc = ControlConstraint(
            lower_bounds=[np.full((N,), -10.0)],
            upper_bounds=[np.full((N,), 10.0)],
        )
        return OCProblem(pde=pde, obj=objective, control_constraint=cc), N

    def test_cg_rejects_nonquadratic(self):
        problem, _ = self._build_nonquadratic()
        with pytest.raises(ValueError, match="linear-quadratic"):
            ADMMLinear(problem=problem, subproblem_solver="cg")

    def test_lbfgs_solves_nonquadratic(self):
        problem, N = self._build_nonquadratic()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            admm = ADMMLinear(problem=problem, subproblem_solver="lbfgs", beta=None,
                              subproblem_tol=0.1, rtol=0.0, atol=1e-5, max_iter=400,
                              subproblem_solver_opts={"max_iter": 200},
                              verbose=False)
            sol = admm.solve()
        N_u = problem.pde.num_control_dof
        u = sol[N:N + N_u]
        lb = problem.control_constraint.lower_bound
        ub = problem.control_constraint.upper_bound
        assert np.all(u >= lb - 1e-5)
        assert np.all(u <= ub + 1e-5)
        # KKT residual should be small at the reported (feasible) iterate.
        N_u = problem.pde.num_control_dof
        crit = KKTStopCrit(problem)
        res = crit.evaluate(sol[:N], sol[N:N + N_u], sol[N + N_u:2 * N + N_u],
                            rtol=0.0, atol=1.0)
        assert res.residual < 1e-3


class TestADMMStopping:
    """Relative / absolute stopping criteria (rtol, atol) and the z-based KKT."""

    ALPHA = 1e-2
    LOWER_BOUND = 0.3
    UPPER_BOUND = 1.0
    DISCRET_LEVEL = 5

    @classmethod
    def _build(cls):
        return _build_elliptic(cls.ALPHA, cls.LOWER_BOUND, cls.UPPER_BOUND,
                               cls.DISCRET_LEVEL)

    def test_default_relative_residual(self):
        problem, u_star, _, _ = self._build()
        N = problem.pde.num_state_dof
        admm = ADMMLinear(problem=problem, max_iter=400, verbose=False)
        assert admm.stop_criterion == "residual"
        assert admm.rtol == 1e-6 and admm.atol == 0.0
        sol = admm.solve()
        assert admm.converged
        assert admm.last_kkt is None
        assert admm.relative_residual == pytest.approx(
            admm.metrics["residual_relative"]
        )
        assert admm.stop_reason == "converged"
        # The knobs in force are reported alongside the residuals.
        assert admm.metrics["beta"] == pytest.approx(admm.beta)
        assert admm.metrics["sigma"] == pytest.approx(admm.sigma)
        assert admm.last_backend is not None  # the last u-subproblem solver
        u_h = sol[N:2 * N]
        rel_err = np.linalg.norm(u_h - u_star, np.inf) / np.linalg.norm(u_star, np.inf)
        assert rel_err < 5e-2

    def test_pure_relative_residual(self):
        # atol=0 -> only the relative term drives convergence.
        problem, u_star, _, _ = self._build()
        N = problem.pde.num_state_dof
        admm = ADMMLinear(problem=problem, stop_criterion="residual",
                          rtol=1e-6, atol=0.0, max_iter=400, verbose=False)
        sol = admm.solve()
        assert admm.converged
        u_h = sol[N:2 * N]
        rel_err = np.linalg.norm(u_h - u_star, np.inf) / np.linalg.norm(u_star, np.inf)
        assert rel_err < 5e-2

    def test_relative_kkt_at_feasible_z(self):
        # stop_criterion="kkt" with a purely relative tolerance; the KKT
        # residual is evaluated at the feasible projected control z.
        problem, u_star, _, _ = self._build()
        N = problem.pde.num_state_dof
        admm = ADMMLinear(problem=problem, stop_criterion="kkt",
                          rtol=1e-6, atol=0.0, max_iter=400, verbose=False)
        sol = admm.solve()
        assert admm.converged
        assert admm.last_kkt is not None
        assert admm.relative_residual == pytest.approx(
            admm.last_kkt.relative_residual
        )
        assert admm.metrics["kkt_relative"] == pytest.approx(
            admm.relative_residual
        )
        u_h = sol[N:2 * N]
        rel_err = np.linalg.norm(u_h - u_star, np.inf) / np.linalg.norm(u_star, np.inf)
        assert rel_err < 5e-2
        assert np.all(u_h >= self.LOWER_BOUND - 1e-6)
        assert np.all(u_h <= self.UPPER_BOUND + 1e-6)

    def test_both_criterion_converges(self):
        problem, _, _, _ = self._build()
        admm = ADMMLinear(problem=problem, stop_criterion="both",
                          rtol=1e-6, atol=1e-8, max_iter=400, verbose=False)
        admm.solve()
        assert admm.converged

    def test_kkt_history_reporting(self):
        # Under "kkt", history carries each Hilbert KKT component and its
        # reference/tolerance/relative residual; merit remains their maximum.
        # Under "residual", KKT is not computed and merit falls back to the
        # maximum ADMM residual.
        problem, _, _, _ = self._build()
        admm = ADMMLinear(problem=problem, stop_criterion="kkt",
                          rtol=1e-6, atol=0.0, max_iter=400,
                          record_history=True, verbose=False)
        admm.solve()
        assert admm.converged
        last = admm.history.records[-1]
        suffixes = ("y", "p", "u")
        assert {
            f"kkt_{quantity}_{suffix}"
            for quantity in ("res", "ref", "tol", "relres")
            for suffix in suffixes
        } <= set(last.aux)
        assert np.isclose(
            last.merit,
            max(last.aux[f"kkt_res_{suffix}"] for suffix in suffixes),
        )
        for suffix in suffixes:
            res = last.aux[f"kkt_res_{suffix}"]
            ref = last.aux[f"kkt_ref_{suffix}"]
            tol = last.aux[f"kkt_tol_{suffix}"]
            relres = last.aux[f"kkt_relres_{suffix}"]
            assert tol == max(admm.rtol * ref, admm.atol)
            assert relres == (res / ref if ref > 0.0 else float("inf"))

        admm_res = ADMMLinear(problem=problem, stop_criterion="residual",
                              max_iter=3, record_history=True, verbose=False)
        admm_res.solve()
        rec = admm_res.history.records[-1]
        assert not any(key.startswith("kkt_") for key in rec.aux)
        assert np.isclose(rec.merit, max(rec.aux["r_prim"], rec.aux["r_dual"]))

    def test_atol_floor_stops_earlier(self):
        # A loose atol (rtol=0 -> purely absolute) stops no later than a tight
        # one.
        problem, _, _, _ = self._build()
        loose = ADMMLinear(problem=problem, rtol=0.0, atol=1e-3, max_iter=400, verbose=False)
        loose.solve()
        tight = ADMMLinear(problem=problem, rtol=0.0, atol=1e-8, max_iter=400, verbose=False)
        tight.solve()
        assert loose.converged and tight.converged
        assert (loose.last_iter or 0) <= (tight.last_iter or 0)
