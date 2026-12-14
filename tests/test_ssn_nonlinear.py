"""Tests for the nonlinear-PDE semismooth Newton solver ``SSNNonlinear``.

All use P1 triangles on (0,1)^2, Dirichlet BCs, lumped mass.
"""

import numpy as np
import pytest
import scipy.sparse as sp

from ocpde.fem.utils.unit_square_tri_mesh_p1 import UnitSquareTriMeshP1
from ocpde.preconditioners.multigrid import TriangleP1Multigrid
from ocpde.problems import (
    OCProblem, PDELinear, PDENonlinear,
    ControlConstraint, QuadObjective, StateQuadTerm,
    ControlQuadTerm,
)
from ocpde.solvers.ssn.solver import SSNLinear
from ocpde.solvers.ssn_nonlinear import SSNNonlinear


def _rel_inf(a, b):
    return float(np.linalg.norm(a - b, np.inf) / np.linalg.norm(b, np.inf))


def _sin_mode(x):
    return np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])


class TestNonlinearPDEDerivatives:
    """``jac_state`` / ``jac_control`` / contracted Hessians vs finite diffs."""

    @staticmethod
    def _semilinear_pde():
        fem = UnitSquareTriMeshP1(discret_level=4)
        N = fem.num_free_dof
        K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
        m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
        M_lump = sp.diags(m, format="csr")
        rhs = np.zeros(N)
        pde = PDENonlinear(
            num_state_dof=N,
            residual=lambda y, u: K @ y + m * (y**3) - M_lump @ u - rhs,
            jac_state=lambda y, u: (K + sp.diags(3.0 * m * y**2)).tocsr(),
            jac_control=lambda y, u: [-M_lump],
            control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
            control_mass_mat=[M_lump],
            hess_state_state=lambda y, u, p: sp.diags(6.0 * m * y * p).tocsr())
        return pde, N

    @staticmethod
    def _bilinear_pde():
        fem = UnitSquareTriMeshP1(discret_level=4)
        N = fem.num_free_dof
        K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
        m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
        M_lump = sp.diags(m, format="csr")
        rhs = np.zeros(N)
        pde = PDENonlinear(
            num_state_dof=N,
            residual=lambda y, u: K @ y + m * (y * u) - rhs,
            jac_state=lambda y, u: (K + sp.diags(m * u)).tocsr(),
            jac_control=lambda y, u: [sp.diags(m * y).tocsr()],
            control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
            control_mass_mat=[M_lump],
            hess_state_control=lambda y, u, p: sp.diags(m * p).tocsr())
        return pde, N

    def test_jac_state_fd(self):
        pde, N = self._semilinear_pde()
        rng = np.random.default_rng(0)
        y = rng.standard_normal(N)
        u = rng.standard_normal(N)
        d = rng.standard_normal(N)
        eps = 1e-7
        fd = (pde.residual(y + eps * d, u) - pde.residual(y - eps * d, u)) / (2 * eps)
        an = pde.jac_state(y, u) @ d
        assert _rel_inf(fd, an) < 1e-5

    def test_jac_control_fd(self):
        pde, N = self._bilinear_pde()
        rng = np.random.default_rng(1)
        y = rng.standard_normal(N)
        u = rng.standard_normal(N)
        d = rng.standard_normal(N)
        eps = 1e-7
        fd = (pde.residual(y, u + eps * d) - pde.residual(y, u - eps * d)) / (2 * eps)
        an = pde.jac_control_stacked(y, u) @ d
        assert _rel_inf(fd, an) < 1e-5

    def test_hess_state_state_fd(self):
        # H_yy(p) = d/dy ( e_y(y,u)^T p )
        pde, N = self._semilinear_pde()
        rng = np.random.default_rng(2)
        y = rng.standard_normal(N)
        u = rng.standard_normal(N)
        p = rng.standard_normal(N)
        d = rng.standard_normal(N)
        eps = 1e-7
        gp = lambda yy: pde.jac_state(yy, u).T @ p
        fd = (gp(y + eps * d) - gp(y - eps * d)) / (2 * eps)
        H_yy, _, _ = pde.lagrangian_hess_blocks(y, u, p)
        assert _rel_inf(fd, H_yy @ d) < 1e-5

    def test_hess_state_control_fd(self):
        # H_yu(p) = d/du ( e_y(y,u)^T p );  also = (d/dy e_u^T p)^T
        pde, N = self._bilinear_pde()
        rng = np.random.default_rng(3)
        y = rng.standard_normal(N)
        u = rng.standard_normal(N)
        p = rng.standard_normal(N)
        d = rng.standard_normal(N)
        eps = 1e-7
        gp = lambda uu: pde.jac_state(y, uu).T @ p
        fd = (gp(u + eps * d) - gp(u - eps * d)) / (2 * eps)
        _, H_yu, _ = pde.lagrangian_hess_blocks(y, u, p)
        assert _rel_inf(fd, H_yu @ d) < 1e-5

    def test_zero_hess_defaults(self):
        pde, N = self._semilinear_pde()  # only hess_state_state supplied
        _, H_yu, H_uu = pde.lagrangian_hess_blocks(
            np.ones(N), np.ones(N), np.ones(N))
        assert H_yu.shape == (N, N) and H_yu.nnz == 0
        assert H_uu.shape == (N, N) and H_uu.nnz == 0


class TestLinearizedStateAndAdjointSolve:
    """``linearized_state_solve`` / ``adjoint_solve`` defaults + (y,u,rhs) hooks."""

    def test_linearized_state_solve_matches_direct_factor(self):
        # Default path: e_y(y, u) delta = rhs solved to high accuracy.
        pde, N = TestNonlinearPDEDerivatives._semilinear_pde()
        pde.default_solver = "direct"
        rng = np.random.default_rng(2)
        y, u, rhs = (rng.standard_normal(N) for _ in range(3))
        delta = pde.linearized_state_solve(y, u, rhs)
        assert np.linalg.norm(pde.jac_state(y, u) @ delta - rhs, np.inf) < 1e-9

    def test_adjoint_solve_matches_direct_factor(self):
        pde, N = TestNonlinearPDEDerivatives._semilinear_pde()
        pde.default_solver = "direct"
        rng = np.random.default_rng(3)
        y, u, rhs = (rng.standard_normal(N) for _ in range(3))
        p = pde.adjoint_solve(y, u, rhs)
        assert np.linalg.norm(
            pde.jac_state(y, u).T @ p - rhs, np.inf) < 1e-9

    def test_hooks_receive_linearization_point(self):
        # Both hooks must be called with (y, u, rhs) at the current point.
        pde, N = TestNonlinearPDEDerivatives._semilinear_pde()
        seen = {}

        def linearized_state_hook(y, u, rhs):
            seen["linearized_state"] = (y.copy(), u.copy())
            return sp.linalg.spsolve(pde.jac_state(y, u), rhs)

        def adjoint_hook(y, u, rhs):
            seen["adjoint"] = (y.copy(), u.copy())
            return sp.linalg.spsolve(pde.jac_state(y, u).T.tocsr(), rhs)

        pde.linearized_state_solver = linearized_state_hook
        pde.adjoint_solver = adjoint_hook
        rng = np.random.default_rng(4)
        y, u, rhs = (rng.standard_normal(N) for _ in range(3))

        delta = pde.linearized_state_solve(y, u, rhs)
        p = pde.adjoint_solve(y, u, rhs)
        assert np.allclose(seen["linearized_state"][0], y)
        assert np.allclose(seen["linearized_state"][1], u)
        assert np.allclose(seen["adjoint"][0], y) and np.allclose(seen["adjoint"][1], u)
        assert np.linalg.norm(pde.jac_state(y, u) @ delta - rhs, np.inf) < 1e-9
        assert np.linalg.norm(pde.jac_state(y, u).T @ p - rhs, np.inf) < 1e-9

    def test_state_solve_routes_through_linearized_state_hook(self):
        # The damped-Newton forward solve must use a wired linearized_state_solver.
        pde, N = TestNonlinearPDEDerivatives._semilinear_pde()
        calls = {"n": 0}

        def linearized_state_hook(y, u, rhs):
            calls["n"] += 1
            return sp.linalg.spsolve(pde.jac_state(y, u), rhs)

        pde.linearized_state_solver = linearized_state_hook
        rng = np.random.default_rng(5)
        u = rng.standard_normal(N)
        y = pde.state_solve(u)
        assert calls["n"] >= 1
        assert np.linalg.norm(pde.residual(y, u), np.inf) < 1e-8


class TestSSNLinearReduction:
    """SSNNonlinear on a linear PDE must agree with SSNLinear."""

    ALPHA = 1e-3
    LOWER, UPPER = 0.3, 1.0
    LEVEL = 5

    @classmethod
    def _common(cls):
        fem = UnitSquareTriMeshP1(discret_level=cls.LEVEL)
        N = fem.num_free_dof
        K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
        m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
        M_lump = sp.diags(m, format="csr")
        a, b, alpha = cls.LOWER, cls.UPPER, cls.ALPHA
        f_lin = lambda x: 2.0 * np.pi**4 * alpha * _sin_mode(x) - np.clip(
            2.0 * _sin_mode(x), a, b)
        yd = lambda x: 5.0 * np.pi**2 * alpha * _sin_mode(x)
        rhs = fem.rhs_vec_free(f_lin)
        yd_free = fem.nodal_interpolation_free(yd).reshape(-1)
        obj = QuadObjective(
            state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_lump,
                                       target_vec=yd_free, mass_lump_diag=m)],
            control_terms=[ControlQuadTerm(weight=alpha, mass_mat=M_lump,
                                           mass_lump_diag=m)])
        constraint = ControlConstraint(
            lower_bounds=[np.full((N,), a)], upper_bounds=[np.full((N,), b)])
        return fem, N, K, m, M_lump, rhs, obj, constraint

    def test_matches_ssnfull(self):
        fem, N, K, m, M_lump, rhs, obj, constraint = self._common()
        mg = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
        mg.construct_res_list()
        pde_lin = PDELinear(
            num_state_dof=N, lhs_mat=K, control_ops=[M_lump], rhs_vec=rhs,
            state_lump_diag=m, control_lump_diags=[m], control_mass_mat=[M_lump],
            precond=mg)
        prob_lin = OCProblem(pde=pde_lin, obj=obj,
                             control_constraint=constraint)
        ssn = SSNLinear(problem=prob_lin, prox_param=self.ALPHA, atol=1e-10,
                      gmres_sigma=1e-1, clip_control=True)
        sol = ssn.solve()
        y_ssn, u_ssn = sol[:N], sol[N:2 * N]

        pde_nl = PDENonlinear(
            num_state_dof=N, residual=lambda y, u: K @ y - M_lump @ u - rhs,
            jac_state=lambda y, u: K, jac_control=lambda y, u: [-M_lump],
            control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
            control_mass_mat=[M_lump], default_solver="direct")
        prob_nl = OCProblem(pde=pde_nl, obj=obj,
                            control_constraint=constraint)
        ssn_nl = SSNNonlinear(problem=prob_nl, prox_param=self.ALPHA,
                                  atol=1e-10, linear_solver="direct",
                                  clip_control=True, verbose=False)
        sol_nl = ssn_nl.solve()
        y_nl, u_nl = sol_nl[:N], sol_nl[N:2 * N]

        assert _rel_inf(u_nl, u_ssn) < 1e-5
        assert _rel_inf(y_nl, y_ssn) < 1e-5


class TestSSNSemilinearElliptic:
    """-Delta y + y^3 = u + f,  a <= u <= b."""

    ALPHA = 1e-3
    LOWER, UPPER = 0.3, 1.0
    LEVEL = 5

    @classmethod
    def _build_problem(cls):
        fem = UnitSquareTriMeshP1(discret_level=cls.LEVEL)
        N = fem.num_free_dof
        K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
        m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
        M_lump = sp.diags(m, format="csr")
        node_free = fem.node[fem.free_dof, :]
        a, b, alpha = cls.LOWER, cls.UPPER, cls.ALPHA
        s = _sin_mode(node_free).reshape(-1)
        u_star = np.clip(2.0 * s, a, b)
        y_star = s.copy()
        f = 2.0 * np.pi**2 * s + s**3 - u_star
        yd = (1.0 + 4.0 * np.pi**2 * alpha) * s + 6.0 * alpha * s**3
        rhs = m * f

        obj = QuadObjective(
            state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_lump,
                                       target_vec=yd, mass_lump_diag=m)],
            control_terms=[ControlQuadTerm(weight=alpha, mass_mat=M_lump,
                                           mass_lump_diag=m)])
        pde = PDENonlinear(
            num_state_dof=N,
            residual=lambda y, u: K @ y + m * (y**3) - M_lump @ u - rhs,
            jac_state=lambda y, u: (K + sp.diags(3.0 * m * y**2)).tocsr(),
            jac_control=lambda y, u: [-M_lump],
            control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
            control_mass_mat=[M_lump],
            hess_state_state=lambda y, u, p: sp.diags(6.0 * m * y * p).tocsr(),
            hess_state_state_lump=lambda y, u, p: 6.0 * m * y * p,
            default_solver="direct")
        constraint = ControlConstraint(
            lower_bounds=[np.full((N,), a)], upper_bounds=[np.full((N,), b)])
        problem = OCProblem(pde=pde, obj=obj,
                            control_constraint=constraint)
        return problem, u_star, y_star, M_lump, rhs

    @classmethod
    def _solve(cls, problem, linear_solver):
        ssn = SSNNonlinear(problem=problem, prox_param=cls.ALPHA, atol=1e-8,
                               gmres_sigma=1e-2, linear_solver=linear_solver,
                               clip_control=True, verbose=False)
        sol = ssn.solve()
        N = problem.pde.num_state_dof
        return sol[:N], sol[N:2 * N], ssn

    def test_accuracy_direct(self):
        problem, u_star, y_star, _, _ = self._build_problem()
        y_h, u_h, _ = self._solve(problem, "direct")
        assert _rel_inf(u_h, u_star) < 5e-2
        assert _rel_inf(y_h, y_star) < 5e-2

    def test_accuracy_auto_minres(self):
        problem, u_star, y_star, _, _ = self._build_problem()
        y_h, u_h, ssn = self._solve(problem, "auto")
        assert ssn.linear_solver == "minres"  # lumped mass => symmetric, SPD probe
        assert _rel_inf(u_h, u_star) < 5e-2
        assert _rel_inf(y_h, y_star) < 5e-2

    def test_accuracy_default_path(self):
        # No explicit linear_solver => the public default ("gmres"), which
        # exercises the Lagrangian-|A| preconditioner.
        problem, u_star, y_star, _, _ = self._build_problem()
        ssn = SSNNonlinear(problem=problem, prox_param=self.ALPHA, atol=1e-8,
                               gmres_sigma=1e-2, clip_control=True, verbose=False)
        assert ssn.linear_solver == "gmres"
        sol = ssn.solve()
        N = problem.pde.num_state_dof
        y_h, u_h = sol[:N], sol[N:2 * N]
        assert _rel_inf(u_h, u_star) < 5e-2
        assert _rel_inf(y_h, y_star) < 5e-2

    def test_pde_residual(self):
        problem, _, _, _, rhs = self._build_problem()
        y_h, u_h, _ = self._solve(problem, "direct")
        e = problem.pde.residual(y_h, u_h)
        assert (np.linalg.norm(e, np.inf) / max(np.linalg.norm(rhs, np.inf), 1.0)
                < 1e-7)

    def test_box_constraints(self):
        problem, _, _, _, _ = self._build_problem()
        _, u_h, _ = self._solve(problem, "direct")
        assert np.all(u_h >= self.LOWER - 1e-6)
        assert np.all(u_h <= self.UPPER + 1e-6)


# ======================================================================
# Bilinear control (exercises the H_yu Lagrangian-Hessian block)
# ======================================================================
class TestSSNBilinear:
    """-Delta y + y*u = f,  a <= u <= b."""

    ALPHA = 1e-2
    LOWER, UPPER = 0.3, 1.0
    LEVEL = 5

    @classmethod
    def _build_problem(cls):
        fem = UnitSquareTriMeshP1(discret_level=cls.LEVEL)
        N = fem.num_free_dof
        K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
        m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
        M_lump = sp.diags(m, format="csr")
        node_free = fem.node[fem.free_dof, :]
        a, b, alpha = cls.LOWER, cls.UPPER, cls.ALPHA
        s = _sin_mode(node_free).reshape(-1)
        y_star = s.copy()
        u_star = np.clip(s**2, a, b)
        f = 2.0 * np.pi**2 * s + s * u_star
        yd = s * (1.0 - 2.0 * np.pi**2 * alpha) - alpha * s * u_star
        rhs = m * f

        obj = QuadObjective(
            state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_lump,
                                       target_vec=yd, mass_lump_diag=m)],
            control_terms=[ControlQuadTerm(weight=alpha, mass_mat=M_lump,
                                           mass_lump_diag=m)])
        pde = PDENonlinear(
            num_state_dof=N,
            residual=lambda y, u: K @ y + m * (y * u) - rhs,
            jac_state=lambda y, u: (K + sp.diags(m * u)).tocsr(),
            jac_control=lambda y, u: [sp.diags(m * y).tocsr()],
            control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
            control_mass_mat=[M_lump],
            hess_state_control=lambda y, u, p: sp.diags(m * p).tocsr(),
            hess_state_control_lump=lambda y, u, p: m * p,
            default_solver="direct")
        constraint = ControlConstraint(
            lower_bounds=[np.full((N,), a)], upper_bounds=[np.full((N,), b)])
        problem = OCProblem(pde=pde, obj=obj,
                            control_constraint=constraint)
        return problem, u_star, y_star, rhs

    @classmethod
    def _solve(cls, problem, linear_solver="direct", offdiag_condensation=True):
        ssn = SSNNonlinear(
            problem=problem, prox_param=max(cls.ALPHA, 1e-2), atol=1e-8,
            gmres_sigma=1e-3, linear_solver=linear_solver,
            offdiag_condensation=offdiag_condensation,
            clip_control=True, max_iter=40, verbose=False)
        sol = ssn.solve()
        N = problem.pde.num_state_dof
        return sol[:N], sol[N:2 * N], ssn

    def test_accuracy(self):
        problem, u_star, y_star, _ = self._build_problem()
        y_h, u_h, _ = self._solve(problem)
        assert _rel_inf(u_h, u_star) < 8e-2
        assert _rel_inf(y_h, y_star) < 5e-2

    def test_pde_residual_and_box(self):
        problem, _, _, rhs = self._build_problem()
        y_h, u_h, _ = self._solve(problem)
        e = problem.pde.residual(y_h, u_h)
        assert (np.linalg.norm(e, np.inf) / max(np.linalg.norm(rhs, np.inf), 1.0)
                < 1e-7)
        assert np.all(u_h >= self.LOWER - 1e-6)
        assert np.all(u_h <= self.UPPER + 1e-6)

    def test_accuracy_default_path(self):
        # No explicit linear_solver => the public default ("gmres"): the
        # matched-Schur path with a non-zero off-diagonal H_yu and an active set.
        problem, u_star, y_star, _ = self._build_problem()
        ssn = SSNNonlinear(
            problem=problem, prox_param=max(self.ALPHA, 1e-2), atol=1e-8,
            gmres_sigma=1e-3, clip_control=True, max_iter=40, verbose=False)
        assert ssn.linear_solver == "gmres"
        sol = ssn.solve()
        N = problem.pde.num_state_dof
        y_h, u_h = sol[:N], sol[N:2 * N]
        assert _rel_inf(u_h, u_star) < 8e-2
        assert _rel_inf(y_h, y_star) < 5e-2
        assert np.all(u_h >= self.LOWER - 1e-6)
        assert np.all(u_h <= self.UPPER + 1e-6)

    def test_offdiag_condensation_toggle_consistent(self):
        # Off-diagonal condensation is a preconditioner choice only: both
        # settings must converge to the same optimum.
        problem, u_star, y_star, _ = self._build_problem()
        y_on, u_on, _ = self._solve(problem, linear_solver="gmres",
                                    offdiag_condensation=True)
        y_off, u_off, _ = self._solve(problem, linear_solver="gmres",
                                      offdiag_condensation=False)
        assert _rel_inf(u_on, u_star) < 8e-2 and _rel_inf(u_off, u_star) < 8e-2
        assert _rel_inf(u_on, u_off) < 1e-3
        assert _rel_inf(y_on, y_off) < 1e-3


class TestSSNSemilinearParabolic:
    """y_t - Delta y + y^3 = u + f,  u <= b  (backward Euler)."""

    ALPHA = 1e-2
    UPPER = 0.7
    LOWER = -1.0e6
    LEVEL = 4
    N_T = 16
    T_FINAL = 1.0

    _cache = None

    @classmethod
    def _build_problem(cls):
        from ocpde.spacetime import (
            BackwardEuler, TDPDELinear, TimeHomoQuadObjective)
        fem = UnitSquareTriMeshP1(discret_level=cls.LEVEL)
        K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
        m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
        M_lump = sp.diags(m, format="csr")
        free_coords = fem.node[fem.free_dof, :]
        alpha, T, b = cls.ALPHA, cls.T_FINAL, cls.UPPER

        s = _sin_mode
        u_star_fn = lambda x, t: np.minimum(s(x) * (T - t), b)
        f_fn = lambda x, t: 2.0 * np.pi**2 * s(x) + s(x)**3 - u_star_fn(x, t)
        yd_fn = lambda x, t: (s(x) + alpha * s(x)
                              + 2.0 * np.pi**2 * alpha * s(x) * (T - t)
                              + 3.0 * alpha * s(x)**3 * (T - t))
        y0_vec = s(free_coords).reshape(-1)
        load = lambda t: m * np.asarray(f_fn(free_coords, t)).reshape(-1)

        tdpde = TDPDELinear(
            lhs_mat_1=M_lump, lhs_mat_0=K, control_ops=[M_lump],
            rhs_vec=load, initial=y0_vec, free_coords=free_coords)
        scheme = BackwardEuler(n_t=cls.N_T, t_final=T)
        # No spatial precond is wired: the test uses the direct saddle solve.
        pde_lin, layout = tdpde.discretize(scheme)

        K_st = sp.csr_matrix(pde_lin.lhs_mat)
        M_st = sp.csr_matrix(pde_lin.control_op_stacked)
        rhs_st = np.asarray(pde_lin.rhs_vec).reshape(-1)
        m_st = np.asarray(pde_lin.state_lump_diag).reshape(-1)
        R_st = pde_lin.mass_mat_control_space[0]
        ctrl_lump = pde_lin.control_lump_diags[0]
        N_st = layout.num_state_dof

        pde = PDENonlinear(
            num_state_dof=N_st,
            residual=lambda y, u: K_st @ y + m_st * (y**3) - M_st @ u - rhs_st,
            jac_state=lambda y, u: (K_st + sp.diags(3.0 * m_st * y**2)).tocsr(),
            jac_control=lambda y, u: [-M_st],
            control_block_sizes=[N_st], state_lump_diag=m_st,
            control_lump_diags=[ctrl_lump], control_mass_mat=[R_st],
            hess_state_state=lambda y, u, p: sp.diags(6.0 * m_st * y * p).tocsr(),
            default_solver="direct")
        obj = TimeHomoQuadObjective(
            layout, state_hess=M_lump, control_hess=M_lump, state_target=yd_fn,
            state_weight=1.0, control_weight=alpha, state_hess_lump=m,
            control_hess_lump=m)
        constraint = ControlConstraint(
            lower_bounds=[np.full((N_st,), cls.LOWER)],
            upper_bounds=[np.full((N_st,), b)])
        problem = OCProblem(pde=pde, obj=obj,
                            control_constraint=constraint)
        u_star = layout.nodal_interpolation(u_star_fn)
        y_star = layout.nodal_interpolation(lambda x, t: s(x))
        return problem, u_star, y_star, M_st, layout.tau, rhs_st

    @classmethod
    def _solve_cached(cls):
        if cls._cache is not None:
            return cls._cache
        problem, u_star, y_star, M_st, tau, rhs_st = cls._build_problem()
        ssn = SSNNonlinear(problem=problem, prox_param=max(cls.ALPHA, 1e-2),
                               atol=1e-7, gmres_sigma=1e-3, linear_solver="direct",
                               clip_control=True, max_iter=30, verbose=False)
        sol = ssn.solve()
        N_st = problem.pde.num_state_dof
        y_h, u_h = sol[:N_st], sol[N_st:2 * N_st]
        cls._cache = (y_h, u_h, u_star, y_star, M_st, tau, rhs_st, problem)
        return cls._cache

    def test_accuracy(self):
        y_h, u_h, u_star, y_star, M_st, tau, _, _ = self._solve_cached()

        def L2L2(v):
            return float(np.sqrt(
                tau * (v.reshape(1, -1) @ (M_st @ v.reshape(-1, 1)))[0, 0]))

        assert L2L2(u_h - u_star) / L2L2(u_star) < 5e-2
        assert L2L2(y_h - y_star) / L2L2(y_star) < 5e-2

    def test_pde_residual_and_box(self):
        y_h, u_h, _, _, _, _, rhs_st, problem = self._solve_cached()
        e = problem.pde.residual(y_h, u_h)
        assert (np.linalg.norm(e, np.inf) / max(np.linalg.norm(rhs_st, np.inf), 1.0)
                < 1e-6)
        assert np.all(u_h <= self.UPPER + 1e-5)


# ======================================================================
# Bilinear parabolic: non-symmetric stacked e_y, non-zero off-diagonal
# H_yu = diag(m_st p) and an active set, through the |A| surrogate +
# off-diagonal matched-Schur on the GMRES path (LU of the spatial factor and
# its transpose).
# ======================================================================
class TestSSNBilinearParabolic:
    """y_t - Delta y + y*u = f,  a <= u  (backward Euler)."""

    ALPHA = 1e-1            # larger alpha => H_yu ~ O(alpha) is non-negligible
    LOWER, UPPER = -0.5, 1.0e6
    LEVEL = 4
    N_T = 16
    T_FINAL = 1.0

    @classmethod
    def _build_problem(cls):
        from ocpde.spacetime import (
            BackwardEuler, TDPDELinear, TimeHomoQuadObjective)
        fem = UnitSquareTriMeshP1(discret_level=cls.LEVEL)
        K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
        m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
        M_lump = sp.diags(m, format="csr")
        free_coords = fem.node[fem.free_dof, :]
        alpha, T = cls.ALPHA, cls.T_FINAL

        s = _sin_mode
        u_star_fn = lambda x, t: np.clip(-s(x) ** 2 * (T - t), cls.LOWER, cls.UPPER)
        f_fn = lambda x, t: 2.0 * np.pi**2 * s(x) + s(x) * u_star_fn(x, t)
        yd_fn = lambda x, t: (
            s(x) * (1.0 + alpha + 2.0 * np.pi**2 * alpha * (T - t))
            + alpha * s(x) * (T - t) * u_star_fn(x, t))
        y0_vec = s(free_coords).reshape(-1)
        load = lambda t: m * np.asarray(f_fn(free_coords, t)).reshape(-1)

        tdpde = TDPDELinear(
            lhs_mat_1=M_lump, lhs_mat_0=K, control_ops=[M_lump],
            rhs_vec=load, initial=y0_vec, free_coords=free_coords)
        pde_lin, layout = tdpde.discretize(BackwardEuler(n_t=cls.N_T, t_final=T))

        K_st = sp.csr_matrix(pde_lin.lhs_mat)
        rhs_st = np.asarray(pde_lin.rhs_vec).reshape(-1)
        m_st = np.asarray(pde_lin.state_lump_diag).reshape(-1)
        R_st = pde_lin.mass_mat_control_space[0]
        ctrl_lump = pde_lin.control_lump_diags[0]
        N_st = layout.num_state_dof

        pde = PDENonlinear(
            num_state_dof=N_st,
            residual=lambda y, u: K_st @ y + m_st * (y * u) - rhs_st,
            jac_state=lambda y, u: (K_st + sp.diags(m_st * u)).tocsr(),
            jac_control=lambda y, u: [sp.diags(m_st * y).tocsr()],
            control_block_sizes=[N_st], state_lump_diag=m_st,
            control_lump_diags=[ctrl_lump], control_mass_mat=[R_st],
            hess_state_control=lambda y, u, p: sp.diags(m_st * p).tocsr(),
            hess_state_control_lump=lambda y, u, p: m_st * p,
            default_solver="direct")
        obj = TimeHomoQuadObjective(
            layout, state_hess=M_lump, control_hess=M_lump, state_target=yd_fn,
            state_weight=1.0, control_weight=alpha, state_hess_lump=m,
            control_hess_lump=m)
        constraint = ControlConstraint(
            lower_bounds=[np.full((N_st,), cls.LOWER)],
            upper_bounds=[np.full((N_st,), cls.UPPER)])
        problem = OCProblem(pde=pde, obj=obj,
                            control_constraint=constraint)
        u_star = layout.nodal_interpolation(u_star_fn)
        y_star = layout.nodal_interpolation(lambda x, t: s(x))
        M_st = sp.csr_matrix(pde_lin.control_op_stacked)
        return problem, u_star, y_star, M_st, layout.tau

    @classmethod
    def _solve(cls, problem, linear_solver, offdiag=True):
        ssn = SSNNonlinear(
            problem=problem, prox_param=max(cls.ALPHA, 1e-2), atol=1e-7,
            gmres_sigma=1e-4, linear_solver=linear_solver, linear_max_iter=4000,
            offdiag_condensation=offdiag, clip_control=True, max_iter=30,
            verbose=False)
        sol = ssn.solve()
        N_st = problem.pde.num_state_dof
        return sol[:N_st], sol[N_st:2 * N_st]

    def test_accuracy_gmres_and_active_set(self):
        # GMRES path: converges to the analytic solution with a non-trivial
        # active set.
        problem, u_star, y_star, M_st, tau = self._build_problem()
        y_h, u_h = self._solve(problem, "gmres", offdiag=True)

        def L2L2(v):
            return float(np.sqrt(
                tau * (v.reshape(1, -1) @ (M_st @ v.reshape(-1, 1)))[0, 0]))

        assert L2L2(u_h - u_star) / L2L2(u_star) < 6e-2
        assert L2L2(y_h - y_star) / L2L2(y_star) < 5e-2
        assert np.all(u_h >= self.LOWER - 1e-6)
        assert int(np.sum(u_h <= self.LOWER + 1e-7)) > 0   # active set non-empty

    def test_gmres_matches_direct(self):
        # The matched-Schur GMRES path must reproduce the direct saddle solve.
        problem, *_ = self._build_problem()
        _, u_g = self._solve(problem, "gmres", offdiag=True)
        problem_d, *_ = self._build_problem()
        _, u_d = self._solve(problem_d, "direct")
        assert _rel_inf(u_g, u_d) < 1e-5

    def test_offdiag_toggle_consistent(self):
        problem, *_ = self._build_problem()
        _, u_on = self._solve(problem, "gmres", offdiag=True)
        problem2, *_ = self._build_problem()
        _, u_off = self._solve(problem2, "gmres", offdiag=False)
        assert _rel_inf(u_on, u_off) < 1e-4


# ======================================================================
# minres_check_level (0/1/2) + per-step A_yy/A_uu symmetry re-check
# ======================================================================
def _ssn_late_nonsym_problem(level=4, alpha=1e-3):
    """Constrained semilinear problem whose ``A_yy = J_yy + H_yy(p)`` is
    symmetric at the first semismooth Newton step (``p = 0`` from the zero
    initial iterate) but non-symmetric afterwards: ``H_yy(p)`` is a strictly
    upper-triangular matrix scaled by ``||p||_1``.  The Hessian is deliberately
    inconsistent with the residual, to trip the per-step symmetry check after
    step 1.  The box is wide enough (``u* = 2 s``) that the active set stays
    empty, isolating the ``A_yy`` symmetry effect."""
    fem = UnitSquareTriMeshP1(discret_level=level)
    N = fem.num_free_dof
    K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
    m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
    M_lump = sp.diags(m, format="csr")
    node_free = fem.node[fem.free_dof, :]
    s = _sin_mode(node_free).reshape(-1)
    u_star = 2.0 * s
    f = 2.0 * np.pi**2 * s + s**3 - u_star
    yd = (1.0 + 4.0 * np.pi**2 * alpha) * s + 6.0 * alpha * s**3
    rhs = m * f
    upper = sp.diags([np.ones(N - 1)], [1], format="csr")

    obj = QuadObjective(
        state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_lump,
                                   target_vec=yd, mass_lump_diag=m)],
        control_terms=[ControlQuadTerm(weight=alpha, mass_mat=M_lump,
                                       mass_lump_diag=m)])
    pde = PDENonlinear(
        num_state_dof=N,
        residual=lambda y, u: K @ y + m * (y**3) - M_lump @ u - rhs,
        jac_state=lambda y, u: (K + sp.diags(3.0 * m * y**2)).tocsr(),
        jac_control=lambda y, u: [-M_lump],
        control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
        control_mass_mat=[M_lump],
        hess_state_state=lambda y, u, p: (
            float(np.abs(p).sum()) * upper).tocsr(),
        default_solver="direct")
    constraint = ControlConstraint(
        lower_bounds=[np.full((N,), -10.0)], upper_bounds=[np.full((N,), 10.0)])
    return OCProblem(pde=pde, obj=obj, control_constraint=constraint)


class TestSSNMinresCheckLevel:

    @pytest.mark.parametrize("bad", [3, -1])
    def test_rejects_bad_check_level(self, bad):
        problem, *_ = TestSSNSemilinearElliptic._build_problem()
        with pytest.raises(ValueError, match="minres_check_level"):
            SSNNonlinear(problem=problem, prox_param=1e-2,
                             minres_check_level=bad, verbose=False)

    @pytest.mark.parametrize("level", [0, 1, 2])
    def test_levels_all_converge(self, level):
        problem, u_star, y_star, _, _ = \
            TestSSNSemilinearElliptic._build_problem()
        ssn = SSNNonlinear(
            problem=problem, prox_param=TestSSNSemilinearElliptic.ALPHA,
            atol=1e-8, gmres_sigma=1e-2, linear_solver="auto",
            minres_check_level=level, clip_control=True, verbose=False)
        sol = ssn.solve()
        assert ssn.linear_solver == "minres"  # symmetric SPD path stays MINRES
        N = problem.pde.num_state_dof
        assert _rel_inf(sol[N:2 * N], u_star) < 5e-2
        assert _rel_inf(sol[:N], y_star) < 5e-2

    def test_auto_falls_back_midrun_on_late_asymmetry(self):
        import warnings
        problem = _ssn_late_nonsym_problem()
        ssn = SSNNonlinear(
            problem=problem, prox_param=1e-2, atol=1e-10, gmres_sigma=1e-2,
            linear_solver="auto", minres_check_level=1, clip_control=True,
            max_iter=4, verbose=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ssn.solve()
        assert ssn.linear_solver == "gmres"

    def test_pinned_minres_raises_midrun_on_late_asymmetry(self):
        problem = _ssn_late_nonsym_problem()
        ssn = SSNNonlinear(
            problem=problem, prox_param=1e-2, atol=1e-10, gmres_sigma=1e-2,
            linear_solver="minres", minres_check_level=1, clip_control=True,
            max_iter=4, verbose=False)
        with pytest.raises(RuntimeError, match="A_yy"):
            ssn.solve()

    def test_level_zero_skips_all_checks(self):
        import warnings
        problem = _ssn_late_nonsym_problem()
        ssn = SSNNonlinear(
            problem=problem, prox_param=1e-2, atol=1e-10, gmres_sigma=1e-2,
            linear_solver="auto", minres_check_level=0, clip_control=True,
            max_iter=2, verbose=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ssn.solve()
        assert ssn.linear_solver == "minres"   # never re-examined


# ======================================================================
# iter_init: array or (partial) dict {"y","u","p","lam"}
# ======================================================================
class TestSSNNonlinearIterInit:
    """SSNNonlinear accepts an array or a (partial) dict; the dict form
    auto-fills missing blocks with zeros."""

    def test_partial_dict_fills_zeros(self):
        problem, u_star, _, _, _ = TestSSNSemilinearElliptic._build_problem()
        N = problem.pde.num_state_dof
        ssn = SSNNonlinear(problem=problem, prox_param=1e-3,
                               iter_init={"u": u_star}, verbose=False)
        expected = np.concatenate(
            [np.zeros(N), u_star, np.zeros(N), np.zeros(N)])
        assert np.allclose(ssn.iter_init, expected)

    def test_full_dict_matches_array(self):
        problem, u_star, y_star, _, _ = TestSSNSemilinearElliptic._build_problem()
        p0, lam0 = 0.2 * y_star, 0.5 * u_star
        ssn = SSNNonlinear(
            problem=problem, prox_param=1e-3, verbose=False,
            iter_init={"y": y_star, "u": u_star, "p": p0, "lam": lam0})
        assert np.allclose(
            ssn.iter_init, np.concatenate([y_star, u_star, p0, lam0]))

    def test_partial_dict_warm_start_solves(self):
        problem, u_star, y_star, _, _ = TestSSNSemilinearElliptic._build_problem()
        N = problem.pde.num_state_dof
        ssn = SSNNonlinear(problem=problem, prox_param=1e-3, atol=1e-8,
                               gmres_sigma=1e-2, linear_solver="direct",
                               clip_control=True, iter_init={"u": u_star},
                               verbose=False)
        sol = ssn.solve()
        np.testing.assert_allclose(ssn.iter, sol)
        assert not np.shares_memory(ssn.iter, sol)
        assert _rel_inf(sol[N:2 * N], u_star) < 5e-2

    def test_rejects_unknown_key(self):
        problem, u_star, _, _, _ = TestSSNSemilinearElliptic._build_problem()
        with pytest.raises(ValueError, match="unknown keys"):
            SSNNonlinear(problem=problem, prox_param=1e-3,
                             iter_init={"mu": u_star}, verbose=False)

    def test_rejects_wrong_block_length(self):
        problem, u_star, _, _, _ = TestSSNSemilinearElliptic._build_problem()
        with pytest.raises(ValueError, match="must have length"):
            SSNNonlinear(problem=problem, prox_param=1e-3,
                             iter_init={"lam": u_star[:-1]}, verbose=False)
