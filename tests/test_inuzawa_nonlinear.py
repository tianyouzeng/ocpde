"""Tests for the nonlinear-PDE inexact Uzawa solver ``InexactUzawaNonlinear``.

All FEM cases use P1 triangles on (0,1)^2, Dirichlet BCs, lumped mass.
"""

import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from ocpde.fem.utils.unit_square_tri_mesh_p1 import UnitSquareTriMeshP1
from ocpde.preconditioners.multigrid import TriangleP1Multigrid
from ocpde.problems import (
    OCProblem, Objective, PDELinear,
    PDENonlinear, ControlConstraint,
    QuadObjective, StateQuadTerm, ControlQuadTerm,
)
from ocpde.solvers.inuzawa.solver import InexactUzawaLinear
from ocpde.solvers.inuzawa_nonlinear import InexactUzawaNonlinear
from ocpde.solvers.ssn_nonlinear import SSNNonlinear


def _rel_inf(a, b):
    return float(np.linalg.norm(a - b, np.inf) / np.linalg.norm(b, np.inf))


def _sin_mode(x):
    return np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])


def _make_mg(fem):
    mg = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
    mg.construct_res_list()
    return mg


def _quad_objective(alpha, M_lump, m, yd):
    return QuadObjective(
        state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_lump,
                                   target_vec=yd, mass_lump_diag=m)],
        control_terms=[ControlQuadTerm(weight=alpha, mass_mat=M_lump,
                                       mass_lump_diag=m)])


def _build_semilinear(level=5, alpha=1e-2, lower=0.3, upper=1.0,
                      constrained=True, with_mg=True, general_obj=False,
                      split=False):
    """Box-constrained ``-Delta y + y^3 = u + f`` with a manufactured solution
    (valid for any alpha).  ``split=True`` declares the PDE with the full
    partial-linear split (``lhs_mat=K``, ``control_ops=[M]``, reaction
    remainder only); ``split="state"`` declares the state side only
    (``lhs_mat=K``, control kept in the remainder)."""
    fem = UnitSquareTriMeshP1(discret_level=level)
    N = fem.num_free_dof
    K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
    m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
    M_lump = sp.diags(m, format="csr")
    node_free = fem.node[fem.free_dof, :]
    s = _sin_mode(node_free).reshape(-1)
    u_star = np.clip(2.0 * s, lower, upper) if constrained else 2.0 * s
    y_star = s.copy()
    f = 2.0 * np.pi**2 * s + s**3 - u_star
    yd = (1.0 + 4.0 * np.pi**2 * alpha) * s + 6.0 * alpha * s**3
    rhs = m * f

    if general_obj:
        # Hand-built general objective: same J, but no lump callbacks and
        # non-const flags -> the solver must fall back to Hessian diagonals.
        wyd = m * yd
        obj = Objective(
            obj=lambda y, u: (0.5 * float((y - yd) @ (m * (y - yd)))
                              + 0.5 * alpha * float(u @ (m * u))),
            obj_grad_state=lambda y, u: m * y - wyd,
            obj_grad_control=lambda y, u: alpha * m * u,
            obj_hess_state_state=lambda y, u: sp.diags(m).tocsr(),
            obj_hess_control_control=lambda y, u: sp.diags(alpha * m).tocsr(),
            obj_hess_state_control=lambda y, u: sp.csr_matrix((N, N)),
            is_obj_hess_const=False, is_obj_hess_block_diagonal=False)
    else:
        obj = _quad_objective(alpha, M_lump, m, yd)

    mg = _make_mg(fem) if with_mg else None
    if split == "state":
        pde = PDENonlinear(
            num_state_dof=N,
            residual=lambda y, u: m * (y**3) - M_lump @ u,
            jac_state=lambda y, u: sp.diags(3.0 * m * y**2).tocsr(),
            jac_control=lambda y, u: [-M_lump],      # control side collapsed
            control_block_sizes=[N], state_lump_diag=m,
            control_lump_diags=[m], control_mass_mat=[M_lump],
            hess_state_state=lambda y, u, p: sp.diags(
                6.0 * m * y * p).tocsr(),
            hess_state_state_lump=lambda y, u, p: 6.0 * m * y * p,
            linearized_state_precond=mg,
            default_solver="direct",
            lhs_mat=K, rhs_vec=rhs)
    elif split:
        pde = PDENonlinear(
            num_state_dof=N,
            residual=lambda y, u: m * (y**3),
            jac_state=lambda y, u: sp.diags(3.0 * m * y**2).tocsr(),
            jac_control=None,                    # control enters linearly
            control_block_sizes=[N], state_lump_diag=m,
            control_lump_diags=[m], control_mass_mat=[M_lump],
            hess_state_state=lambda y, u, p: sp.diags(
                6.0 * m * y * p).tocsr(),
            hess_state_state_lump=lambda y, u, p: 6.0 * m * y * p,
            linearized_state_precond=mg,
            default_solver="direct",
            lhs_mat=K, control_ops=[M_lump], rhs_vec=rhs)
    else:
        pde = PDENonlinear(
            num_state_dof=N,
            residual=lambda y, u: K @ y + m * (y**3) - M_lump @ u - rhs,
            jac_state=lambda y, u: (K + sp.diags(3.0 * m * y**2)).tocsr(),
            jac_control=lambda y, u: [-M_lump],
            control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
            control_mass_mat=[M_lump],
            hess_state_state=lambda y, u, p: sp.diags(6.0 * m * y * p).tocsr(),
            hess_state_state_lump=lambda y, u, p: 6.0 * m * y * p,
            linearized_state_precond=mg,
            default_solver="direct")
    constraint = (ControlConstraint(
        lower_bounds=[np.full((N,), lower)],
        upper_bounds=[np.full((N,), upper)]) if constrained else None)
    problem = OCProblem(pde=pde, obj=obj,
                        control_constraint=constraint)
    return problem, u_star, y_star, rhs, mg


# ======================================================================
# Linear-reduction cross-check vs the linear InexactUzawaLinear
# ======================================================================
class TestInUzawaNonlinearLinearConsistency:
    """InexactUzawaNonlinear on a linear PDE must agree with InexactUzawaLinear."""

    ALPHA = 1e-2
    LOWER, UPPER = 0.3, 1.0
    LEVEL = 5

    @classmethod
    def _build_pair(cls):
        fem = UnitSquareTriMeshP1(discret_level=cls.LEVEL)
        N = fem.num_free_dof
        K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
        m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
        M_lump = sp.diags(m, format="csr")
        node_free = fem.node[fem.free_dof, :]
        a, b, alpha = cls.LOWER, cls.UPPER, cls.ALPHA
        s = _sin_mode(node_free).reshape(-1)
        u_star = np.clip(2.0 * s, a, b)
        y_star = np.pi**2 * alpha * s
        f = 2.0 * np.pi**4 * alpha * s - u_star
        yd = 5.0 * np.pi**2 * alpha * s
        rhs = m * f
        obj = _quad_objective(alpha, M_lump, m, yd)
        constraint = ControlConstraint(
            lower_bounds=[np.full((N,), a)], upper_bounds=[np.full((N,), b)])

        pde_lin = PDELinear(
            num_state_dof=N, lhs_mat=K, control_ops=[M_lump], rhs_vec=rhs,
            state_lump_diag=m, control_lump_diags=[m],
            control_mass_mat=[M_lump], precond=_make_mg(fem))
        prob_lin = OCProblem(pde=pde_lin, obj=obj,
                             control_constraint=constraint)

        pde_nl = PDENonlinear(
            num_state_dof=N,
            residual=lambda y, u: K @ y - M_lump @ u - rhs,
            jac_state=lambda y, u: K,
            jac_control=lambda y, u: [-M_lump],
            control_block_sizes=[N], state_lump_diag=m,
            control_lump_diags=[m], control_mass_mat=[M_lump],
            linearized_state_precond=_make_mg(fem))
        prob_nl = OCProblem(pde=pde_nl, obj=obj,
                            control_constraint=constraint)
        return prob_lin, prob_nl, u_star, y_star

    def test_lockstep_iterates_match(self):
        prob_lin, prob_nl, _, _ = self._build_pair()
        lin = InexactUzawaLinear(problem=prob_lin, atol=1e-6, verbose=False)
        nl = InexactUzawaNonlinear(problem=prob_nl, atol=1e-6, verbose=False)
        N = prob_lin.pde.num_state_dof
        w_lin = lin.iter_init.copy()
        w_nl = nl.iter_init.copy()
        for _ in range(10):
            w_lin = lin.step(w_lin)
            w_nl = nl.step(w_nl)
            for sl in (slice(0, N), slice(N, 2 * N), slice(2 * N, 3 * N)):
                assert np.linalg.norm(w_nl[sl] - w_lin[sl], np.inf) <= (
                    1e-10 * max(np.linalg.norm(w_lin[sl], np.inf), 1e-30) + 1e-14)

    def test_solve_matches(self):
        prob_lin, prob_nl, u_star, _ = self._build_pair()
        lin = InexactUzawaLinear(problem=prob_lin, max_iter=800, atol=1e-6,
                           verbose=False)
        nl = InexactUzawaNonlinear(problem=prob_nl, max_iter=800, atol=1e-6,
                                   verbose=False)
        sol_lin = lin.solve()
        sol_nl = nl.solve()
        N = prob_lin.pde.num_state_dof
        assert lin.converged and nl.converged
        assert abs(lin.last_iter - nl.last_iter) <= 1
        assert _rel_inf(sol_nl[N:2 * N], sol_lin[N:2 * N]) < 1e-8
        assert _rel_inf(sol_nl[:N], sol_lin[:N]) < 1e-8
        assert _rel_inf(sol_nl[N:2 * N], u_star) < 5e-2

    def test_precond_sources(self):
        _, prob_nl, _, _ = self._build_pair()
        nl = InexactUzawaNonlinear(problem=prob_nl, max_iter=3, atol=1e-6,
                                   verbose=False)
        nl.step(nl.iter_init.copy())
        assert nl._control_precond_source == "block11-lump"
        assert nl._state_precond_source == "block11-lump"
        assert nl._schur_precond_source == "matched-schur"


# ======================================================================
# Semilinear elliptic (constrained)
# ======================================================================
class TestInUzawaNonlinearSemilinearElliptic:
    """-Delta y + y^3 = u + f,  a <= u <= b."""

    ALPHA = 1e-2
    LOWER, UPPER = 0.3, 1.0
    LEVEL = 5

    _ssn_cache = None

    @classmethod
    def _build_problem(cls):
        return _build_semilinear(level=cls.LEVEL, alpha=cls.ALPHA,
                                 lower=cls.LOWER, upper=cls.UPPER)

    @classmethod
    def _ssn_reference(cls):
        if cls._ssn_cache is None:
            problem, *_ = cls._build_problem()
            ssn = SSNNonlinear(problem=problem, prox_param=max(cls.ALPHA, 1e-2),
                                   atol=1e-8, linear_solver="direct",
                                   clip_control=True, verbose=False)
            sol = ssn.solve()
            N = problem.pde.num_state_dof
            cls._ssn_cache = (sol[:N], sol[N:2 * N])
        return cls._ssn_cache

    def test_accuracy_native(self):
        problem, u_star, y_star, rhs, _ = self._build_problem()
        solver = InexactUzawaNonlinear(problem=problem, max_iter=800,
                                       atol=1e-5, verbose=False)
        sol = solver.solve()
        N = problem.pde.num_state_dof
        y_h, u_h = sol[:N], sol[N:2 * N]
        assert solver.converged is True
        assert _rel_inf(u_h, u_star) < 5e-2
        assert _rel_inf(y_h, y_star) < 5e-2
        y_ssn, u_ssn = self._ssn_reference()
        assert _rel_inf(u_h, u_ssn) < 5e-3
        e = problem.pde.residual(y_h, u_h)
        assert (np.linalg.norm(e, np.inf)
                / max(np.linalg.norm(rhs, np.inf), 1.0) < 1e-3)
        assert np.all(u_h >= self.LOWER - 1e-6)
        assert np.all(u_h <= self.UPPER + 1e-6)

    def test_accuracy_hilbert(self):
        problem, u_star, y_star, _, _ = self._build_problem()
        solver = InexactUzawaNonlinear(problem=problem, max_iter=800,
                                       atol=1e-4, verbose=False,
                                       kkt_residual_mode="hilbert")
        sol = solver.solve()
        N = problem.pde.num_state_dof
        assert solver.converged is True
        assert solver.last_kkt is not None
        assert solver.relative_residual == pytest.approx(
            solver.last_kkt.relative_residual
        )
        assert solver.metrics["kkt_relative"] == pytest.approx(
            solver.relative_residual
        )
        assert _rel_inf(sol[N:2 * N], u_star) < 5e-2
        assert _rel_inf(sol[:N], y_star) < 5e-2


# ======================================================================
# Semilinear elliptic (unconstrained)
# ======================================================================
class TestInUzawaNonlinearUnconstrained:
    """Same PDE, control_constraint=None (clip and clamp skipped)."""

    ALPHA = 1e-2
    LEVEL = 5

    def test_accuracy(self):
        problem, u_star, y_star, rhs, _ = _build_semilinear(
            level=self.LEVEL, alpha=self.ALPHA, constrained=False)
        solver = InexactUzawaNonlinear(problem=problem, max_iter=800,
                                       atol=1e-5, verbose=False)
        sol = solver.solve()
        N = problem.pde.num_state_dof
        y_h, u_h = sol[:N], sol[N:2 * N]
        assert solver.converged is True
        assert _rel_inf(u_h, u_star) < 5e-2
        assert _rel_inf(y_h, y_star) < 5e-2
        e = problem.pde.residual(y_h, u_h)
        assert (np.linalg.norm(e, np.inf)
                / max(np.linalg.norm(rhs, np.inf), 1.0) < 1e-3)


# ======================================================================
# Bilinear elliptic (H_yu != 0; off-diagonal condensation path)
# ======================================================================
class TestInUzawaNonlinearBilinearElliptic:
    """-Delta y + y*u = f,  a <= u <= b."""

    ALPHA = 1e-2
    LOWER, UPPER = 0.3, 1.0
    LEVEL = 4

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

        obj = _quad_objective(alpha, M_lump, m, yd)
        pde = PDENonlinear(
            num_state_dof=N,
            residual=lambda y, u: K @ y + m * (y * u) - rhs,
            jac_state=lambda y, u: (K + sp.diags(m * u)).tocsr(),
            jac_control=lambda y, u: [sp.diags(m * y).tocsr()],
            control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
            control_mass_mat=[M_lump],
            hess_state_control=lambda y, u, p: sp.diags(m * p).tocsr(),
            hess_state_control_lump=lambda y, u, p: m * p,
            linearized_state_precond=_make_mg(fem),
            default_solver="direct")
        constraint = ControlConstraint(
            lower_bounds=[np.full((N,), a)], upper_bounds=[np.full((N,), b)])
        problem = OCProblem(pde=pde, obj=obj,
                            control_constraint=constraint)
        return problem, u_star, y_star, rhs

    @classmethod
    def _ssn_reference(cls, problem):
        ssn = SSNNonlinear(problem=problem, prox_param=max(cls.ALPHA, 1e-2),
                               atol=1e-8, linear_solver="direct",
                               clip_control=True, max_iter=40, verbose=False)
        sol = ssn.solve()
        N = problem.pde.num_state_dof
        return sol[:N], sol[N:2 * N]

    def test_accuracy_frozen(self):
        problem, u_star, y_star, rhs = self._build_problem()
        y_ssn, u_ssn = self._ssn_reference(problem)
        solver = InexactUzawaNonlinear(problem=problem, max_iter=1500,
                                       atol=1e-5, init_state_solve=True,
                                       verbose=False)
        sol = solver.solve()
        N = problem.pde.num_state_dof
        y_h, u_h = sol[:N], sol[N:2 * N]
        assert solver.converged is True
        assert _rel_inf(u_h, u_star) < 8e-2
        assert _rel_inf(y_h, y_star) < 5e-2
        assert _rel_inf(u_h, u_ssn) < 1e-2
        assert np.all(u_h >= self.LOWER - 1e-6)
        assert np.all(u_h <= self.UPPER + 1e-6)

    def test_refresh_matches_frozen(self):
        # Refresh at p != 0 exercises the aligned A_yu != 0 surrogate path;
        # both runs must land on the same optimum.
        problem, u_star, _, _ = self._build_problem()
        frozen = InexactUzawaNonlinear(problem=problem, max_iter=1500,
                                       atol=1e-5, init_state_solve=True,
                                       verbose=False)
        sol_f = frozen.solve()
        problem2, *_ = self._build_problem()
        refresh = InexactUzawaNonlinear(problem=problem2, max_iter=1500,
                                        atol=1e-5, init_state_solve=True,
                                        precond_refresh_period=25,
                                        verbose=False)
        sol_r = refresh.solve()
        N = problem.pde.num_state_dof
        assert frozen.converged and refresh.converged
        assert _rel_inf(sol_r[N:2 * N], sol_f[N:2 * N]) < 1e-3
        assert _rel_inf(sol_r[N:2 * N], u_star) < 8e-2


# ======================================================================
# Two control blocks
# ======================================================================
class TestInUzawaNonlinearTwoControlBlocks:
    """-Delta y + y^3 = u_1 + 0.5 u_2 + f with per-block bounds."""

    ALPHA = 1e-2
    LEVEL = 4
    B1 = (0.3, 1.0)
    B2 = (0.15, 0.5)

    @classmethod
    def _build_problem(cls):
        fem = UnitSquareTriMeshP1(discret_level=cls.LEVEL)
        N = fem.num_free_dof
        K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
        m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
        M_lump = sp.diags(m, format="csr")
        M2 = (0.5 * M_lump).tocsr()
        node_free = fem.node[fem.free_dof, :]
        alpha = cls.ALPHA
        s = _sin_mode(node_free).reshape(-1)
        # p* = 2 alpha s  =>  u1* = clip(2s), u2* = clip(s) per the two
        # optimality rows  alpha m u1 = m p,  alpha m u2 = 0.5 m p.
        u1_star = np.clip(2.0 * s, *cls.B1)
        u2_star = np.clip(s, *cls.B2)
        y_star = s.copy()
        f = 2.0 * np.pi**2 * s + s**3 - u1_star - 0.5 * u2_star
        yd = (1.0 + 4.0 * np.pi**2 * alpha) * s + 6.0 * alpha * s**3
        rhs = m * f

        obj = QuadObjective(
            state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_lump,
                                       target_vec=yd, mass_lump_diag=m)],
            control_terms=[ControlQuadTerm(weight=alpha, mass_mat=M_lump,
                                           mass_lump_diag=m),
                           ControlQuadTerm(weight=alpha, mass_mat=M_lump,
                                           mass_lump_diag=m)])
        pde = PDENonlinear(
            num_state_dof=N,
            residual=lambda y, u: (K @ y + m * (y**3)
                                   - M_lump @ u[:N] - M2 @ u[N:] - rhs),
            jac_state=lambda y, u: (K + sp.diags(3.0 * m * y**2)).tocsr(),
            jac_control=lambda y, u: [-M_lump, -M2],
            control_block_sizes=[N, N], state_lump_diag=m,
            control_lump_diags=[m, m], control_mass_mat=[M_lump, M_lump],
            hess_state_state=lambda y, u, p: sp.diags(6.0 * m * y * p).tocsr(),
            hess_state_state_lump=lambda y, u, p: 6.0 * m * y * p,
            linearized_state_precond=_make_mg(fem),
            default_solver="direct")
        constraint = ControlConstraint(
            lower_bounds=[np.full((N,), cls.B1[0]), np.full((N,), cls.B2[0])],
            upper_bounds=[np.full((N,), cls.B1[1]), np.full((N,), cls.B2[1])])
        problem = OCProblem(pde=pde, obj=obj,
                            control_constraint=constraint)
        return problem, u1_star, u2_star, y_star

    def test_accuracy_and_blocks(self):
        problem, u1_star, u2_star, y_star = self._build_problem()
        N = problem.pde.num_state_dof
        ssn = SSNNonlinear(problem=problem, prox_param=max(self.ALPHA, 1e-2),
                               atol=1e-8, linear_solver="direct",
                               clip_control=True, verbose=False)
        sol_ssn = ssn.solve()
        u_ssn = sol_ssn[N:3 * N]

        solver = InexactUzawaNonlinear(problem=problem, max_iter=1000,
                                       atol=1e-5, verbose=False)
        sol = solver.solve()
        y_h = sol[:N]
        u1_h, u2_h = sol[N:2 * N], sol[2 * N:3 * N]
        assert solver.converged is True
        assert _rel_inf(y_h, y_star) < 5e-2
        assert _rel_inf(u1_h, u1_star) < 5e-2
        assert _rel_inf(u2_h, u2_star) < 5e-2
        assert _rel_inf(np.concatenate([u1_h, u2_h]), u_ssn) < 1e-2
        assert np.all(u1_h >= self.B1[0] - 1e-6) and np.all(u1_h <= self.B1[1] + 1e-6)
        assert np.all(u2_h >= self.B2[0] - 1e-6) and np.all(u2_h <= self.B2[1] + 1e-6)


# ======================================================================
# Control-nonlinear PDE (H_uu != 0), FEM-free algebraic case
# ======================================================================
class TestInUzawaNonlinearControlNonlinear:
    """K y + gamma (u + u^3) = f  (1D tridiagonal K, identity masses)."""

    N = 40
    ALPHA = 0.5
    GAMMA = 0.5

    @classmethod
    def _build_problem(cls):
        N, alpha, gamma = cls.N, cls.ALPHA, cls.GAMMA
        main = 2.0 * np.ones(N)
        off = -1.0 * np.ones(N - 1)
        K = sp.diags([off, main, off], [-1, 0, 1], format="csr")
        x = np.linspace(0.0, 1.0, N + 2)[1:-1]
        ones = np.ones(N)
        eye = sp.identity(N, format="csr")

        y_star = np.sin(np.pi * x)
        # |u*| < 1/sqrt(3) keeps the Lagrangian control curvature
        # L_uu = alpha (1 - 6 u^2/(1+3u^2)) positive at the solution -- a
        # first-order primal descent needs locally convex Lagrangian blocks.
        u_star = 0.3 + 0.1 * np.sin(2.0 * np.pi * x)          # in [0.2, 0.4]
        p_star = -alpha * u_star / (gamma * (1.0 + 3.0 * u_star**2))
        f = K @ y_star + gamma * (u_star + u_star**3)
        yd = y_star + K @ p_star

        obj = QuadObjective(
            state_terms=[StateQuadTerm(weight=1.0, mass_mat=eye,
                                       target_vec=yd, mass_lump_diag=ones)],
            control_terms=[ControlQuadTerm(weight=alpha, mass_mat=eye,
                                           mass_lump_diag=ones)])
        pde = PDENonlinear(
            num_state_dof=N,
            residual=lambda y, u: K @ y + gamma * (u + u**3) - f,
            jac_state=lambda y, u: K,
            jac_control=lambda y, u: [
                sp.diags(gamma * (1.0 + 3.0 * u**2)).tocsr()],
            control_block_sizes=[N], state_lump_diag=ones,
            control_lump_diags=[ones], control_mass_mat=[eye],
            hess_control_control=lambda y, u, p: sp.diags(
                6.0 * gamma * u * p).tocsr(),
            hess_control_control_lump=lambda y, u, p: 6.0 * gamma * u * p,
            default_solver="direct")
        constraint = ControlConstraint(
            lower_bounds=[np.full((N,), 0.0)],
            upper_bounds=[np.full((N,), 1.0)])
        problem = OCProblem(pde=pde, obj=obj,
                            control_constraint=constraint)
        return problem, u_star, y_star

    def test_accuracy(self):
        # The manufactured (y*, u*) satisfies the discrete KKT system exactly
        # (purely algebraic problem, no discretization error), so no
        # reference solver is needed.
        problem, u_star, y_star = self._build_problem()
        N = problem.pde.num_state_dof
        with warnings.catch_warnings():
            # No spatial preconditioner is wired: exact-LU fallback (expected).
            warnings.simplefilter("ignore", UserWarning)
            solver = InexactUzawaNonlinear(problem=problem, max_iter=2000,
                                           atol=1e-8, verbose=False)
            sol = solver.solve()
        assert solver.converged is True
        assert _rel_inf(sol[N:2 * N], u_star) < 1e-4
        assert _rel_inf(sol[:N], y_star) < 1e-4


# ======================================================================
# Partial-linear split fast path (apply-based gradient products)
# ======================================================================
class TestInUzawaNonlinearSplitFastPath:
    """With a declared split the per-iteration gradient products go through
    the memoized-transpose applies and the collapsed Jacobians are assembled
    only at the preconditioner build."""

    ALPHA = 1e-2
    LEVEL = 4

    def test_split_matches_collapsed(self):
        prob_c, u_star, *_ = _build_semilinear(level=self.LEVEL,
                                               alpha=self.ALPHA)
        prob_s, *_ = _build_semilinear(level=self.LEVEL, alpha=self.ALPHA,
                                       split=True)
        sc = InexactUzawaNonlinear(problem=prob_c, max_iter=800, atol=1e-5,
                                   verbose=False)
        ss = InexactUzawaNonlinear(problem=prob_s, max_iter=800, atol=1e-5,
                                   verbose=False)
        sol_c = sc.solve()
        sol_s = ss.solve()
        N = prob_c.pde.num_state_dof
        assert sc.converged and ss.converged
        assert abs(sc.last_iter - ss.last_iter) <= 1
        assert _rel_inf(sol_s[N:2 * N], sol_c[N:2 * N]) < 1e-6
        assert _rel_inf(sol_s[:N], sol_c[:N]) < 1e-6
        assert _rel_inf(sol_s[N:2 * N], u_star) < 5e-2

    def test_no_per_iteration_assembly(self):
        prob_s, *_ = _build_semilinear(level=self.LEVEL, alpha=self.ALPHA,
                                       split=True)
        pde = prob_s.pde
        calls = {"jac_state": 0, "jac_control": 0}
        orig_js, orig_jc = pde.jac_state_fn, pde.jac_control_fn

        def counting_js(y, u):
            calls["jac_state"] += 1
            return orig_js(y, u)

        def counting_jc(y, u):
            calls["jac_control"] += 1
            return orig_jc(y, u)

        pde.jac_state_fn = counting_js
        pde.jac_control_fn = counting_jc
        solver = InexactUzawaNonlinear(problem=prob_s, max_iter=800,
                                       atol=1e-5, verbose=False)
        solver.solve()
        assert solver.converged is True
        assert solver.last_iter >= 5
        # The collapsed Jacobians are assembled only at the preconditioner
        # build (once), never per outer iteration.
        assert calls["jac_state"] == 1
        assert calls["jac_control"] == 1

    def test_state_only_split_skips_state_assembly(self):
        """A state-only split (lhs_mat=K, control kept in the remainder) must
        never assemble the collapsed state Jacobian per iteration; only the
        non-split control side pays for itself."""
        prob, u_star, *_ = _build_semilinear(level=self.LEVEL,
                                             alpha=self.ALPHA, split="state")
        pde = prob.pde
        assert pde.linear_state_op is not None
        assert pde.linear_control_ops is None
        calls = {"jac_state": 0, "jac_control": 0}
        orig_js, orig_jc = pde.jac_state_fn, pde.jac_control_fn

        def counting_js(y, u):
            calls["jac_state"] += 1
            return orig_js(y, u)

        def counting_jc(y, u):
            calls["jac_control"] += 1
            return orig_jc(y, u)

        pde.jac_state_fn = counting_js
        pde.jac_control_fn = counting_jc
        solver = InexactUzawaNonlinear(problem=prob, max_iter=800,
                                       atol=1e-5, verbose=False)
        sol = solver.solve()
        N = pde.num_state_dof
        assert solver.converged is True
        assert solver.last_iter >= 5
        assert _rel_inf(sol[N:2 * N], u_star) < 5e-2
        # State side: assembled only at the preconditioner build.
        assert calls["jac_state"] == 1
        # Control side (no split): one assembly per gradient evaluation --
        # i.e. it scales with the iteration count, unlike the state side.
        assert calls["jac_control"] >= solver.last_iter


# ======================================================================
# General objective without lump callbacks (diag-extraction curvature)
# ======================================================================
class TestInUzawaNonlinearObjHessDiagFallback:

    ALPHA = 1e-2
    LEVEL = 4

    def test_diag_fallback_converges(self):
        problem, u_star, y_star, _, _ = _build_semilinear(
            level=self.LEVEL, alpha=self.ALPHA, general_obj=True)
        solver = InexactUzawaNonlinear(problem=problem, max_iter=800,
                                       atol=1e-5, verbose=False)
        sol = solver.solve()
        N = problem.pde.num_state_dof
        assert solver.converged is True
        assert _rel_inf(sol[N:2 * N], u_star) < 5e-2
        assert _rel_inf(sol[:N], y_star) < 5e-2
        assert solver._curvature_sources["obj_yy"] == "diag"
        assert solver._curvature_sources["obj_uu"] == "diag"
        assert solver._curvature_sources["pde_yy"] == "lump"
        assert solver._curvature_sources["pde_uu"] == "none"


# ======================================================================
# No spatial preconditioner: exact-LU matched-Schur fallback + warning
# ======================================================================
class TestInUzawaNonlinearNoSpatialPrecond:

    ALPHA = 1e-2
    LEVEL = 4

    def test_lu_fallback_warns_and_converges(self):
        problem, u_star, _, _, _ = _build_semilinear(
            level=self.LEVEL, alpha=self.ALPHA, with_mg=False)
        solver = InexactUzawaNonlinear(problem=problem, max_iter=800,
                                       atol=1e-5, verbose=False)
        with pytest.warns(UserWarning, match="linearized_state_precond"):
            sol = solver.solve()
        N = problem.pde.num_state_dof
        assert solver.converged is True
        assert solver._schur_precond_source == "matched-schur"
        assert _rel_inf(sol[N:2 * N], u_star) < 5e-2


# ======================================================================
# Degenerate default-preconditioner build -> clear RuntimeError
# ======================================================================
class TestInUzawaNonlinearDegenerateBuild:

    def test_degenerate_jacobians_raise_runtime_error(self):
        N = 20
        zero = sp.csr_matrix((N, N))
        ones = np.ones(N)
        eye = sp.identity(N, format="csr")
        pde = PDENonlinear(
            num_state_dof=N,
            residual=lambda y, u: np.zeros(N),
            jac_state=lambda y, u: zero,
            jac_control=lambda y, u: [zero],
            control_block_sizes=[N], state_lump_diag=ones,
            control_lump_diags=[ones], control_mass_mat=[eye])
        obj = QuadObjective(
            state_terms=[StateQuadTerm(weight=1.0, mass_mat=eye,
                                       target_vec=np.zeros(N),
                                       mass_lump_diag=ones)],
            control_terms=[ControlQuadTerm(weight=1.0, mass_mat=eye,
                                           mass_lump_diag=ones)])
        problem = OCProblem(pde=pde, obj=obj,
                            control_constraint=None)
        solver = InexactUzawaNonlinear(problem=problem, max_iter=5,
                                       verbose=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with pytest.raises(RuntimeError, match="linearization point"):
                solver.solve()

    def test_non_finite_curvature_raises_with_user_schur(self):
        """A NaN Hessian callback fails loudly at the preconditioner build
        (the W/D curvature), even when the user supplies Q_B (which bypasses
        the matched-Schur build)."""
        problem, *_ = _build_semilinear(level=3, alpha=1e-2)
        pde = problem.pde
        # Corrupt the contracted-Hessian lump callback (test-only monkeypatch
        # of the stored hook; the property is read-only).
        pde._hess_yy_lump_fn = lambda y, u, p: np.full(
            pde.num_state_dof, np.nan)
        solver = InexactUzawaNonlinear(
            problem=problem, max_iter=5,
            schur_precond=lambda r: np.array(r, copy=True).reshape(-1),
            iter_init={"p": np.ones(pde.num_state_dof)},  # H(p) != 0
            verbose=False)
        with pytest.raises(RuntimeError, match="linearization point"):
            solver.solve()


# ======================================================================
# Preconditioner lifetime: freeze / refresh / per-solve rebuild / caches
# ======================================================================
class TestInUzawaNonlinearPrecondLifetime:

    ALPHA = 1e-2
    LEVEL = 4

    @staticmethod
    def _count_set_matrix(mg):
        calls = {"n": 0}
        orig = mg.set_matrix

        def counting(matrix, *args, **kwargs):
            calls["n"] += 1
            return orig(matrix, *args, **kwargs)

        mg.set_matrix = counting
        return calls

    def test_frozen_builds_once_and_second_solve_rebuilds(self):
        problem, u_star, _, _, mg = _build_semilinear(
            level=self.LEVEL, alpha=self.ALPHA)
        calls = self._count_set_matrix(mg)
        solver = InexactUzawaNonlinear(problem=problem, max_iter=800,
                                       atol=1e-5, verbose=False)
        sol1 = solver.solve()
        assert solver.converged is True
        assert calls["n"] == 1
        # A second solve() call rebuilds the defaults at its own start.
        sol2 = solver.solve()
        assert solver.converged is True
        assert calls["n"] == 2
        N = problem.pde.num_state_dof
        assert _rel_inf(sol2[N:2 * N], sol1[N:2 * N]) < 1e-6
        assert _rel_inf(sol1[N:2 * N], u_star) < 5e-2

    def test_refresh_rebuilds_and_matches_frozen(self):
        problem, u_star, _, _, mg = _build_semilinear(
            level=self.LEVEL, alpha=self.ALPHA)
        frozen = InexactUzawaNonlinear(problem=problem, max_iter=800,
                                       atol=1e-5, verbose=False)
        sol_f = frozen.solve()

        problem2, _, _, _, mg2 = _build_semilinear(
            level=self.LEVEL, alpha=self.ALPHA)
        calls = self._count_set_matrix(mg2)
        refresh = InexactUzawaNonlinear(problem=problem2, max_iter=800,
                                        atol=1e-5, precond_refresh_period=5,
                                        verbose=False)
        sol_r = refresh.solve()
        assert refresh.converged is True
        assert calls["n"] > 1
        N = problem.pde.num_state_dof
        assert _rel_inf(sol_r[N:2 * N], sol_f[N:2 * N]) < 1e-3
        assert _rel_inf(sol_r[N:2 * N], u_star) < 5e-2

    def test_user_schur_precond_immune_to_refresh(self):
        problem, *_ = _build_semilinear(level=self.LEVEL, alpha=self.ALPHA)
        solver = InexactUzawaNonlinear(
            problem=problem, max_iter=3, atol=1e-5,
            schur_precond=lambda r: np.array(r, copy=True).reshape(-1),
            precond_refresh_period=1, verbose=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            solver.solve()
        assert solver._schur_precond_source == "user"
        assert solver._control_precond_source == "block11-lump"
        assert solver._state_precond_source == "block11-lump"

    def test_native_kkt_cache_consistency(self):
        problem, *_ = _build_semilinear(level=self.LEVEL, alpha=self.ALPHA)
        solver = InexactUzawaNonlinear(problem=problem, max_iter=800,
                                       atol=1e-5, verbose=False)
        sol = solver.solve()
        # Cached-path value (sol is the stashed iterate object) vs a fresh
        # solver recomputing everything from scratch on a copied vector.
        reported = solver.relative_residual
        _, res_cached, _, _ = solver._native_kkt(sol, solver.rtol, solver.atol)
        fresh = InexactUzawaNonlinear(problem=problem, max_iter=1,
                                      atol=1e-5, verbose=False)
        _, res_fresh, _, _ = fresh._native_kkt(sol.copy(), solver.rtol,
                                               solver.atol)
        assert np.isclose(res_cached, res_fresh, rtol=1e-12, atol=0.0)
        # A pure query: probing at an iterate far from the solution must not
        # overwrite what the solve reported.
        _, _, _, probe_rel = solver._native_kkt(
            0.5 * sol, solver.rtol, solver.atol
        )
        assert probe_rel != pytest.approx(reported)
        assert solver.relative_residual == reported

    def test_ctor_validation(self):
        problem, *_ = _build_semilinear(level=self.LEVEL, alpha=self.ALPHA)
        with pytest.raises(ValueError, match="precond_refresh_period"):
            InexactUzawaNonlinear(problem=problem, precond_refresh_period=-1,
                                  verbose=False)
        with pytest.raises(ValueError, match="linear PDEs only"):
            InexactUzawaNonlinear(problem=problem,
                                  kkt_residual_mode="linear", verbose=False)
        with pytest.raises(ValueError, match="state_step_size"):
            InexactUzawaNonlinear(problem=problem, state_step_size=0.0,
                                  verbose=False)
        with pytest.raises(ValueError, match="complementarity_scale"):
            InexactUzawaNonlinear(problem=problem, complementarity_scale=0.0,
                                  verbose=False)

    def test_rejects_linear_pde(self):
        fem = UnitSquareTriMeshP1(discret_level=3)
        N = fem.num_free_dof
        K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
        m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
        M_lump = sp.diags(m, format="csr")
        pde = PDELinear(
            num_state_dof=N, lhs_mat=K, control_ops=[M_lump],
            rhs_vec=np.zeros(N), state_lump_diag=m, control_lump_diags=[m],
            control_mass_mat=[M_lump])
        obj = _quad_objective(1e-2, M_lump, m, np.zeros(N))
        problem = OCProblem(pde=pde, obj=obj,
                            control_constraint=None)
        with pytest.raises(TypeError, match="PDENonlinear"):
            InexactUzawaNonlinear(problem=problem, verbose=False)
