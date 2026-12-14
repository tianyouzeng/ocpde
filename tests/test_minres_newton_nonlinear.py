"""Tests for ``NewtonNonlinear`` (Newton + preconditioned Krylov inner solves
(MINRES/GMRES), nonlinear PDE, unconstrained).

- TestLinearConsistency: a linear PDE wrapped as ``PDENonlinear``
  must reproduce ``MINRES``; pins the ``e_u = -M`` sign convention and
  exercises the empty-active-set matched-Schur path.

All use P1 triangles on (0,1)^2, Dirichlet BCs, lumped mass, and
``default_solver="direct"``.
"""

import numpy as np
import pytest
import scipy.sparse as sp

from ocpde.fem.utils.unit_square_tri_mesh_p1 import UnitSquareTriMeshP1
from ocpde.problems import (
    OCProblem, PDELinear, PDENonlinear,
    ControlConstraint, QuadObjective, StateQuadTerm,
    ControlQuadTerm,
)
from ocpde.solvers.kkt_hilbert import kkt_residual
from ocpde.solvers.minres import MINRES
from ocpde.solvers.minres_nonlinear import NewtonNonlinear


def _rel_inf(a, b):
    return float(np.linalg.norm(a - b, np.inf) / np.linalg.norm(b, np.inf))


def _sin_mode(x):
    return np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])


def _fem_data(level):
    fem = UnitSquareTriMeshP1(discret_level=level)
    N = fem.num_free_dof
    K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
    m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
    M_lump = sp.diags(m, format="csr")
    s = _sin_mode(fem.node[fem.free_dof, :]).reshape(-1)
    return fem, N, K, m, M_lump, s


def _quad_objective(alpha, M_lump, m, yd):
    return QuadObjective(
        state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_lump,
                                   target_vec=yd, mass_lump_diag=m)],
        control_terms=[ControlQuadTerm(weight=alpha, mass_mat=M_lump,
                                       mass_lump_diag=m)])


def _semilinear_problem(alpha=1e-3, level=5):
    """Unconstrained ``-Delta y + y^3 = u + f``; manufactured ``y* = s``,
    ``p* = 2*alpha*s`` (KKT sign, e_u = -M), ``u* = p*/alpha = 2s``."""
    _, N, K, m, M_lump, s = _fem_data(level)
    u_star = 2.0 * s
    y_star = s.copy()
    p_star = 2.0 * alpha * s
    f = 2.0 * np.pi**2 * s + s**3 - u_star
    yd = (1.0 + 4.0 * np.pi**2 * alpha) * s + 6.0 * alpha * s**3
    rhs = m * f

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
    problem = OCProblem(pde=pde, obj=_quad_objective(
        alpha, M_lump, m, yd))
    return problem, u_star, y_star, p_star, s, N


def _bilinear_problem(alpha=1e-2, level=5):
    """Unconstrained ``-Delta y + y*u = f`` (state-dependent ``e_u``,
    ``H_yu = diag(m p)``); manufactured ``y* = s``, ``p* = -alpha*s``
    (KKT sign, e_u = +diag(m y)), ``u* = -y* p*/alpha = s^2``."""
    _, N, K, m, M_lump, s = _fem_data(level)
    y_star = s.copy()
    u_star = s**2
    p_star = -alpha * s
    f = 2.0 * np.pi**2 * s + s * u_star
    yd = s * (1.0 - 2.0 * np.pi**2 * alpha) - alpha * s * u_star
    rhs = m * f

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
    problem = OCProblem(pde=pde, obj=_quad_objective(
        alpha, M_lump, m, yd))
    return problem, u_star, y_star, p_star, s, N


def _linear_pair(level=5, alpha=1e-3):
    """Unconstrained LQ benchmark as a ``PDELinear`` and its
    ``PDENonlinear`` wrap (``e_u = -M``)."""
    fem, N, K, m, M_lump, _ = _fem_data(level)
    node = fem.node[fem.free_dof, :]
    f = ((2.0 * np.pi**4 * alpha - 2.0) * _sin_mode(node)).reshape(-1)
    yd = (5.0 * np.pi**2 * alpha * _sin_mode(node)).reshape(-1)
    rhs = m * f
    obj = _quad_objective(alpha, M_lump, m, yd)

    pde_lin = PDELinear(
        num_state_dof=N, lhs_mat=K, control_ops=[M_lump], rhs_vec=rhs,
        state_lump_diag=m, control_lump_diags=[m], control_mass_mat=[M_lump],
        default_solver="direct")
    pde_nl = PDENonlinear(
        num_state_dof=N,
        residual=lambda y, u: K @ y - M_lump @ u - rhs,
        jac_state=lambda y, u: K,
        jac_control=lambda y, u: [-M_lump],
        control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
        control_mass_mat=[M_lump], default_solver="direct")
    prob_lin = OCProblem(pde=pde_lin, obj=obj)
    prob_nl = OCProblem(pde=pde_nl, obj=obj)
    return prob_lin, prob_nl, N


# ======================================================================
# Constructor contracts
# ======================================================================
class TestValidation:

    def test_rejects_linear_pde(self):
        prob_lin, _, _ = _linear_pair(level=3)
        with pytest.raises(TypeError, match="MINRES"):
            NewtonNonlinear(prob_lin, verbose=False)

    def test_rejects_control_constraint(self):
        problem, _, _, _, _, N = _semilinear_problem(level=3)
        constrained = OCProblem(
            pde=problem.pde, obj=problem.obj,
            control_constraint=ControlConstraint(
                lower_bounds=[np.full((N,), -1.0)],
                upper_bounds=[np.full((N,), 1.0)]))
        with pytest.raises(ValueError, match="SSNNonlinear"):
            NewtonNonlinear(constrained, verbose=False)

    def test_rejects_linear_kkt_mode(self):
        problem, _, _, _, _, _ = _semilinear_problem(level=3)
        with pytest.raises(ValueError, match="linear"):
            NewtonNonlinear(problem, kkt_residual_mode="linear",
                                  verbose=False)
        with pytest.raises(ValueError):
            NewtonNonlinear(problem, kkt_residual_mode="bogus",
                                  verbose=False)

    def test_rejects_bad_linear_solver(self):
        problem, _, _, _, _, _ = _semilinear_problem(level=3)
        with pytest.raises(ValueError, match="linear_solver"):
            NewtonNonlinear(problem, linear_solver="cg", verbose=False)

    def test_rejects_bad_iter_init(self):
        problem, _, _, _, _, N = _semilinear_problem(level=3)
        with pytest.raises(ValueError, match="iter_init"):
            NewtonNonlinear(problem, iter_init=np.zeros(2 * N),
                                  verbose=False)

    @pytest.mark.parametrize("kw", [
        {"max_iter": 0}, {"linear_max_iter": 0}, {"rtol": -1e-6},
        {"atol": -1.0}, {"inexactness_sigma": 0.0}, {"inexactness_sigma": -1e-3},
        {"minres_check_level": 3}, {"minres_check_level": -1},
    ])
    def test_rejects_bad_scalar_params(self, kw):
        problem, _, _, _, _, _ = _semilinear_problem(level=3)
        with pytest.raises(ValueError):
            NewtonNonlinear(problem, verbose=False, **kw)


# ======================================================================
# FD consistency of the assembled Newton system (blocks/transposes/signs)
# ======================================================================
class TestNewtonSystemFD:
    """``mat_j(w) v`` must match the central FD of ``Phi`` at a generic
    non-solution point (requires the user second derivatives, exact for the
    manufactured problems)."""

    @staticmethod
    def _fd_check(problem, w0, seed, eps=1e-5, tol=1e-6):
        solver = NewtonNonlinear(problem, linear_solver="direct",
                                       verbose=False)

        def phi(w):
            _, _, _, r_y, r_u, r_p = solver._phi_blocks(w)
            return np.concatenate([r_y, r_u, r_p])

        y0, u0, p0 = solver._slice_solution(w0)
        mat_j = solver._assemble_newton_system(y0, u0, p0)
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(w0.shape[0])
        v /= np.linalg.norm(v, np.inf)
        jv = mat_j @ v
        fd = (phi(w0 + eps * v) - phi(w0 - eps * v)) / (2.0 * eps)
        rel = (np.linalg.norm(jv - fd, np.inf)
               / max(np.linalg.norm(jv, np.inf), 1e-14))
        assert rel < tol, f"Newton-system FD mismatch: rel {rel:.3e}"

    def test_fd_semilinear(self):
        problem, _, _, _, s, N = _semilinear_problem(level=4)
        w0 = np.concatenate([1.0 + 0.3 * s, 1.0 + 0.5 * s, 0.2 * s])
        self._fd_check(problem, w0, seed=0)

    def test_fd_bilinear(self):
        problem, _, _, _, s, N = _bilinear_problem(level=4)
        w0 = np.concatenate([1.0 + 0.3 * s, 1.0 + 0.5 * s, 0.2 * s])
        self._fd_check(problem, w0, seed=1)


# ======================================================================
# Linear consistency (wrapped linear PDE vs MINRES)
# ======================================================================
class TestLinearConsistency:
    """One Newton step on the affine KKT system == the LQ solve."""

    @classmethod
    def _reference(cls):
        prob_lin, prob_nl, N = _linear_pair()
        ref = MINRES(prob_lin, max_iter=400, rtol=1e-10,
                         verbose=False).solve()
        return prob_nl, ref, N

    @pytest.mark.parametrize("linear_solver", ["direct", "minres"])
    def test_matches_minresfull(self, linear_solver):
        prob_nl, ref, N = self._reference()
        solver = NewtonNonlinear(
            prob_nl, linear_solver=linear_solver, inexactness_sigma=1e-8,
            rtol=1e-6, atol=1e-10, max_iter=10, verbose=False)
        sol = solver.solve()
        assert solver.converged
        assert _rel_inf(sol[:N], ref[:N]) < 1e-6              # y
        assert _rel_inf(sol[N:2 * N], ref[N:2 * N]) < 1e-6    # u
        assert _rel_inf(sol[2 * N:], ref[2 * N:]) < 1e-6      # p

    def test_auto_resolves_to_minres(self):
        prob_nl, ref, N = self._reference()
        solver = NewtonNonlinear(
            prob_nl, linear_solver="auto", inexactness_sigma=1e-8,
            rtol=1e-6, atol=1e-10, max_iter=10, verbose=False)
        sol = solver.solve()
        assert solver.converged
        assert solver.linear_solver == "minres"
        assert _rel_inf(sol[N:2 * N], ref[N:2 * N]) < 1e-5


# ======================================================================
# Semilinear elliptic (H_yy, aligned |A| surrogate, all inner paths)
# ======================================================================
class TestSemilinearElliptic:
    """-Delta y + y^3 = u + f, unconstrained."""

    @pytest.mark.parametrize("linear_solver", ["direct", "auto", "gmres"])
    def test_accuracy_and_kkt(self, linear_solver):
        problem, u_star, y_star, p_star, _, N = _semilinear_problem()
        solver = NewtonNonlinear(
            problem, linear_solver=linear_solver, inexactness_sigma=1e-2,
            rtol=1e-6, atol=1e-10, max_iter=30, verbose=False,
            record_history=True)
        sol = solver.solve()
        assert solver.converged
        if linear_solver == "auto":
            assert solver.linear_solver == "minres"
        assert solver.history.n_records <= 10  # a handful of Newton steps

        y_h, u_h, p_h = sol[:N], sol[N:2 * N], sol[2 * N:]
        assert _rel_inf(y_h, y_star) < 5e-2
        assert _rel_inf(u_h, u_star) < 5e-2
        assert _rel_inf(p_h, p_star) < 5e-2  # adjoint-sign witness

        r_y, r_u, r_p = kkt_residual(problem, y_h, u_h, p_h)
        assert np.linalg.norm(r_y, np.inf) < 1e-6
        assert np.linalg.norm(r_u, np.inf) < 1e-6
        assert np.linalg.norm(r_p, np.inf) < 1e-6

    def test_hilbert_mode(self):
        problem, u_star, _, _, _, N = _semilinear_problem()
        solver = NewtonNonlinear(
            problem, linear_solver="auto", inexactness_sigma=1e-2,
            rtol=1e-6, atol=1e-10, kkt_residual_mode="hilbert",
            max_iter=30, verbose=False)
        sol = solver.solve()
        assert solver.converged
        assert _rel_inf(sol[N:2 * N], u_star) < 5e-2

    def test_history_serializes(self):
        problem, _, _, _, _, _ = _semilinear_problem(level=4)
        solver = NewtonNonlinear(
            problem, linear_solver="direct", atol=1e-10, max_iter=10,
            verbose=False, record_history=True)
        solver.solve()
        d = solver.history.to_dict()  # numeric aux only; must not raise
        assert d["stop_reason"] == "converged"
        assert all(isinstance(v, float)
                   for r in d["records"] for v in r["aux"].values())


# ======================================================================
# Bilinear elliptic (H_yu, aligned 2x2 |A| + off-diagonal condensation)
# ======================================================================
class TestBilinearElliptic:
    """-Delta y + y*u = f, unconstrained (state-dependent e_u)."""

    @staticmethod
    def _solve(problem, **kw):
        solver = NewtonNonlinear(
            problem, inexactness_sigma=1e-2, rtol=1e-6, atol=1e-10, max_iter=30,
            verbose=False, **kw)
        sol = solver.solve()
        assert solver.converged
        return sol, solver

    @pytest.mark.parametrize("linear_solver", ["direct", "auto", "gmres"])
    def test_accuracy(self, linear_solver):
        problem, u_star, y_star, p_star, _, N = _bilinear_problem()
        sol, solver = self._solve(problem, linear_solver=linear_solver)
        if linear_solver == "auto":
            assert solver.linear_solver == "minres"
        assert _rel_inf(sol[:N], y_star) < 5e-2
        assert _rel_inf(sol[N:2 * N], u_star) < 8e-2
        assert _rel_inf(sol[2 * N:], p_star) < 8e-2  # negative-p sign witness

    def test_offdiag_condensation_consistency(self):
        problem, u_star, _, _, _, N = _bilinear_problem()
        sol_on, _ = self._solve(problem, linear_solver="gmres",
                                offdiag_condensation=True)
        sol_off, _ = self._solve(problem, linear_solver="gmres",
                                 offdiag_condensation=False)
        assert _rel_inf(sol_on[N:2 * N], u_star) < 8e-2
        assert _rel_inf(sol_off[N:2 * N], u_star) < 8e-2
        assert _rel_inf(sol_on[N:2 * N], sol_off[N:2 * N]) < 1e-3
        assert _rel_inf(sol_on[:N], sol_off[:N]) < 1e-3


# ======================================================================
# minres_check_level (0/1/2) + per-step symmetry re-check
# ======================================================================
def _late_nonsym_problem(level=4, alpha=1e-3):
    """Semilinear problem whose ``A_yy = J_yy + H_yy(p)`` is symmetric at the
    first Newton step (``p = 0`` from the zero initial iterate) but
    non-symmetric afterwards: ``H_yy(p)`` is a strictly upper-triangular
    matrix scaled by ``||p||_1``.  The Hessian is deliberately inconsistent
    with the residual; it only trips the per-step symmetry check after step 1."""
    _, N, K, m, M_lump, s = _fem_data(level)
    u_star = 2.0 * s
    f = 2.0 * np.pi**2 * s + s**3 - u_star
    yd = (1.0 + 4.0 * np.pi**2 * alpha) * s + 6.0 * alpha * s**3
    rhs = m * f
    upper = sp.diags([np.ones(N - 1)], [1], format="csr")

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
    return OCProblem(pde=pde, obj=_quad_objective(
        alpha, M_lump, m, yd))


class TestMinresCheckLevel:

    @pytest.mark.parametrize("level", [0, 1, 2])
    def test_levels_all_converge(self, level):
        problem, u_star, _, _, _, N = _semilinear_problem()
        solver = NewtonNonlinear(
            problem, linear_solver="auto", inexactness_sigma=1e-2, rtol=1e-6,
            atol=1e-10, max_iter=30, minres_check_level=level, verbose=False)
        sol = solver.solve()
        assert solver.converged
        assert solver.linear_solver == "minres"
        assert _rel_inf(sol[N:2 * N], u_star) < 5e-2

    def test_auto_falls_back_midrun_on_late_asymmetry(self):
        import warnings
        problem = _late_nonsym_problem()
        solver = NewtonNonlinear(
            problem, linear_solver="auto", inexactness_sigma=1e-2, rtol=1e-6,
            atol=1e-10, max_iter=4, minres_check_level=1, verbose=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            solver.solve()
        # Step 1 (p = 0) passes; the re-check at step 2 switches to GMRES.
        assert solver.linear_solver == "gmres"

    def test_pinned_minres_raises_midrun_on_late_asymmetry(self):
        problem = _late_nonsym_problem()
        solver = NewtonNonlinear(
            problem, linear_solver="minres", inexactness_sigma=1e-2, rtol=1e-6,
            atol=1e-10, max_iter=4, minres_check_level=1, verbose=False)
        with pytest.raises(RuntimeError, match="A_yy"):
            solver.solve()

    def test_level_zero_skips_all_checks(self):
        import warnings
        problem = _late_nonsym_problem()
        solver = NewtonNonlinear(
            problem, linear_solver="auto", inexactness_sigma=1e-2, rtol=1e-6,
            atol=1e-10, max_iter=2, minres_check_level=0, verbose=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            solver.solve()
        assert solver.linear_solver == "minres"   # never re-examined


# ======================================================================
# solve() contracts: final ``iter`` attribute + initial-convergence return
# ======================================================================
class TestSolveContracts:

    def test_final_iter_matches_returned_solution(self):
        problem, _, _, _, _, _ = _semilinear_problem(level=4)
        solver = NewtonNonlinear(
            problem, linear_solver="direct", rtol=1e-6, atol=1e-10,
            max_iter=30, verbose=False)
        sol = solver.solve()
        assert solver.converged
        assert np.array_equal(solver.iter, sol)

    def test_converged_initial_iterate_returns_immediately(self):
        problem, _, _, _, _, _ = _semilinear_problem(level=4)
        first = NewtonNonlinear(
            problem, linear_solver="direct", rtol=1e-6, atol=1e-10,
            max_iter=30, verbose=False)
        sol = first.solve()
        assert first.converged

        warm = NewtonNonlinear(
            problem, iter_init=sol, linear_solver="direct", rtol=1e-6,
            atol=1e-10, max_iter=30, verbose=False, record_history=True)
        sol2 = warm.solve()
        assert warm.converged
        assert warm.history.n_records == 0     # no Newton step taken
        assert warm.history.stop_reason == "converged"
        assert np.array_equal(sol2, sol)
        assert np.array_equal(warm.iter, sol)


# ======================================================================
# Semilinear parabolic (backward Euler, non-symmetric e_y)
# ======================================================================
class TestSemilinearParabolic:
    """y_t - Delta y + y^3 = u + f, unconstrained (backward Euler)."""

    ALPHA = 1e-2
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
        u_star_fn = lambda x, t: s(x) * (T - t)
        f_fn = lambda x, t: 2.0 * np.pi**2 * s(x) + s(x)**3 - u_star_fn(x, t)
        yd_fn = lambda x, t: (s(x) + alpha * s(x)
                              + 2.0 * np.pi**2 * alpha * s(x) * (T - t)
                              + 3.0 * alpha * s(x)**3 * (T - t))
        y0_vec = s(free_coords).reshape(-1)
        load = lambda t: m * np.asarray(f_fn(free_coords, t)).reshape(-1)

        tdpde = TDPDELinear(
            lhs_mat_1=M_lump, lhs_mat_0=K, control_ops=[M_lump],
            rhs_vec=load, initial=y0_vec, free_coords=free_coords)
        pde_lin, layout = tdpde.discretize(
            BackwardEuler(n_t=cls.N_T, t_final=T))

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
            hess_state_state_lump=lambda y, u, p: 6.0 * m_st * y * p,
            default_solver="direct")
        obj = TimeHomoQuadObjective(
            layout, state_hess=M_lump, control_hess=M_lump, state_target=yd_fn,
            state_weight=1.0, control_weight=alpha, state_hess_lump=m,
            control_hess_lump=m)
        problem = OCProblem(pde=pde, obj=obj)
        u_star = layout.nodal_interpolation(u_star_fn)
        y_star = layout.nodal_interpolation(lambda x, t: s(x))
        return problem, u_star, y_star, M_st, layout.tau, N_st

    @classmethod
    def _solve(cls, problem, linear_solver):
        solver = NewtonNonlinear(
            problem, linear_solver=linear_solver, inexactness_sigma=1e-3,
            rtol=1e-6, atol=1e-8, max_iter=30, verbose=False)
        sol = solver.solve()
        assert solver.converged
        return sol, solver

    def test_accuracy_direct_and_auto(self):
        problem, u_star, y_star, M_st, tau, N_st = self._build_problem()

        def L2L2(v):
            return float(np.sqrt(
                tau * (v.reshape(1, -1) @ (M_st @ v.reshape(-1, 1)))[0, 0]))

        sol_d, _ = self._solve(problem, "direct")
        sol_a, solver_a = self._solve(problem, "auto")
        # mat_j is symmetric even with the non-symmetric stacked e_y, and the
        # exact-LU Schur pair keeps the certification green.
        assert solver_a.linear_solver == "minres"

        for sol in (sol_d, sol_a):
            y_h, u_h = sol[:N_st], sol[N_st:2 * N_st]
            assert L2L2(u_h - u_star) / L2L2(u_star) < 5e-2
            assert L2L2(y_h - y_star) / L2L2(y_star) < 5e-2
            e = problem.pde.residual(y_h, u_h)
            assert np.linalg.norm(e, np.inf) < 1e-6
        assert _rel_inf(sol_a[N_st:2 * N_st], sol_d[N_st:2 * N_st]) < 1e-3


# ======================================================================
# iter_init normalization: array or (partial) dict {"y","u","p"}
# ======================================================================
class TestNewtonNonlinearIterInit:
    """NewtonNonlinear accepts an array or a (partial) dict; the dict form
    auto-fills missing blocks with zeros."""

    def test_partial_dict_fills_zeros(self):
        problem, u_star, _, _, _, N = _semilinear_problem(level=3)
        solver = NewtonNonlinear(problem, iter_init={"u": u_star}, verbose=False)
        assert np.allclose(
            solver.iter_init, np.concatenate([np.zeros(N), u_star, np.zeros(N)]))

    def test_full_dict_matches_array(self):
        problem, u_star, y_star, p_star, _, N = _semilinear_problem(level=3)
        solver = NewtonNonlinear(
            problem, iter_init={"y": y_star, "u": u_star, "p": p_star},
            verbose=False)
        assert np.allclose(
            solver.iter_init, np.concatenate([y_star, u_star, p_star]))

    def test_partial_dict_warm_start_solves(self):
        problem, u_star, _, _, _, N = _semilinear_problem()
        solver = NewtonNonlinear(
            problem, linear_solver="direct", rtol=1e-6, atol=1e-10, max_iter=30,
            iter_init={"u": u_star}, verbose=False)
        sol = solver.solve()
        assert solver.converged
        assert _rel_inf(sol[N:2 * N], u_star) < 5e-2

    def test_rejects_unknown_key(self):
        problem, u_star, _, _, _, _ = _semilinear_problem(level=3)
        with pytest.raises(ValueError, match="unknown keys"):
            NewtonNonlinear(problem, iter_init={"lam": u_star}, verbose=False)

    def test_rejects_wrong_block_length(self):
        problem, u_star, _, _, _, _ = _semilinear_problem(level=3)
        with pytest.raises(ValueError, match="must have length"):
            NewtonNonlinear(problem, iter_init={"u": u_star[:-1]}, verbose=False)
