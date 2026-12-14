"""Tests for the line-search solvers on nonlinear PDE constraints.

Covers ``ReducedObjectivePDENonlinear`` + the type dispatch in
``LineSearchSolverBase``:

- TestReducedGradientFD: central finite-difference check of the reduced
  gradient ``phi'(u) = J_u + e_u^T p`` (KKT adjoint ``e_y^T p = -J_y``) on
  the semilinear (constant ``e_u``) and bilinear (state-dependent ``e_u``)
  elliptic problems.
- TestMemoWarmStartAndWarnings: solve-counter semantics of the one-entry
  memo, ``iter_init`` state seeding, the Newton-exhaustion RuntimeWarning,
  and the ignored-control-constraint RuntimeWarning.

All use P1 triangles on (0,1)^2, Dirichlet BCs, lumped mass, and
``default_solver="direct"``.
"""

import warnings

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
from ocpde.solvers.linesearch import (
    GradientDescent, LBFGS, NCG,
    ReducedObjectivePDELinear, ReducedObjectivePDENonlinear,
)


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


def _semilinear_problem(alpha=1e-3, level=4, newton_tol=None,
                        newton_max_iter=None):
    """Unconstrained ``-Delta y + y^3 = u + f``; manufactured
    ``y* = s``, ``p* = 2*alpha*s`` (KKT sign), ``u* = p*/alpha = 2s``."""
    _, N, K, m, M_lump, s = _fem_data(level)
    u_star = 2.0 * s
    y_star = s.copy()
    p_star = 2.0 * alpha * s
    f = 2.0 * np.pi**2 * s + s**3 - u_star
    yd = (1.0 + 4.0 * np.pi**2 * alpha) * s + 6.0 * alpha * s**3
    rhs = m * f

    kw = {}
    if newton_tol is not None:
        kw["state_newton_tol"] = newton_tol
    if newton_max_iter is not None:
        kw["state_newton_max_iter"] = newton_max_iter
    pde = PDENonlinear(
        num_state_dof=N,
        residual=lambda y, u: K @ y + m * (y**3) - M_lump @ u - rhs,
        jac_state=lambda y, u: (K + sp.diags(3.0 * m * y**2)).tocsr(),
        jac_control=lambda y, u: [-M_lump],
        control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
        control_mass_mat=[M_lump],
        default_solver="direct", **kw)
    problem = OCProblem(pde=pde, obj=_quad_objective(
        alpha, M_lump, m, yd))
    return problem, u_star, y_star, p_star, s, N


def _bilinear_problem(alpha=1e-2, level=4, newton_tol=None):
    """Unconstrained ``-Delta y + y*u = f`` (state-dependent ``e_u``);
    manufactured ``y* = s``, ``p* = -alpha*s`` (KKT sign),
    ``u* = -y* p*/alpha = s^2``."""
    _, N, K, m, M_lump, s = _fem_data(level)
    y_star = s.copy()
    u_star = s**2
    p_star = -alpha * s
    f = 2.0 * np.pi**2 * s + s * u_star
    yd = s * (1.0 - 2.0 * np.pi**2 * alpha) - alpha * s * u_star
    rhs = m * f

    kw = {"state_newton_tol": newton_tol} if newton_tol is not None else {}
    pde = PDENonlinear(
        num_state_dof=N,
        residual=lambda y, u: K @ y + m * (y * u) - rhs,
        jac_state=lambda y, u: (K + sp.diags(m * u)).tocsr(),
        jac_control=lambda y, u: [sp.diags(m * y).tocsr()],
        control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
        control_mass_mat=[M_lump],
        default_solver="direct", **kw)
    problem = OCProblem(pde=pde, obj=_quad_objective(
        alpha, M_lump, m, yd))
    return problem, u_star, y_star, p_star, s, N


def _linear_pair(level=5, alpha=1e-3):
    """Unconstrained LQ benchmark (test_ncg_reduced.py manufactured data) as
    a ``PDELinear`` and its ``PDENonlinear`` wrap."""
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
# Reduced-gradient finite-difference check (the sign witness)
# ======================================================================
class TestReducedGradientFD:
    """Central FD of phi vs <grad, d> validates formula and sign."""

    @staticmethod
    def _fd_check(problem, u0, seed, eps=1e-5, tol=1e-5):
        rf = ReducedObjectivePDENonlinear(problem)
        rng = np.random.default_rng(seed)
        d = rng.standard_normal(u0.shape[0])
        d /= np.linalg.norm(d, np.inf)
        g, _, _ = rf.grad(u0)
        directional = float(g @ d)
        fd = (rf.phi(u0 + eps * d) - rf.phi(u0 - eps * d)) / (2.0 * eps)
        rel = abs(fd - directional) / max(abs(directional), 1e-14)
        assert rel < tol, (
            f"FD gradient mismatch: fd={fd:.10e} vs <g,d>={directional:.10e} "
            f"(rel {rel:.3e})")

    def test_fd_semilinear(self):
        problem, _, _, _, s, _ = _semilinear_problem(newton_tol=1e-12)
        self._fd_check(problem, 1.0 + 0.3 * s, seed=0)

    def test_fd_bilinear(self):
        # u0 keeps e_y = K + diag(m u) coercive at u0 +/- eps*d.
        problem, _, _, _, s, _ = _bilinear_problem(newton_tol=1e-12)
        self._fd_check(problem, 1.0 + 0.5 * s, seed=1)


# ======================================================================
# Linear consistency + dispatch
# ======================================================================
class TestLinearConsistency:
    """NCG on a linear PDE vs its nonlinear wrap must agree."""

    def test_ncg_linear_vs_wrapped_nonlinear(self):
        prob_lin, prob_nl, N = _linear_pair()
        ncg_lin = NCG(problem=prob_lin, max_iter=100, atol=1e-7,
                             formula="PR+", verbose=False)
        sol_lin = ncg_lin.solve()
        ncg_nl = NCG(problem=prob_nl, max_iter=100, atol=1e-7,
                            formula="PR+", verbose=False)
        sol_nl = ncg_nl.solve()
        assert ncg_lin.converged, f"linear NCG: info={ncg_lin.info}"
        assert ncg_nl.converged, f"wrapped-nonlinear NCG: info={ncg_nl.info}"
        assert _rel_inf(sol_nl[N:2 * N], sol_lin[N:2 * N]) < 1e-3   # u
        assert _rel_inf(sol_nl[:N], sol_lin[:N]) < 1e-3             # y
        assert _rel_inf(sol_nl[2 * N:], sol_lin[2 * N:]) < 1e-3     # p (KKT)

    def test_dispatch_types(self):
        prob_lin, prob_nl, _ = _linear_pair(level=4)
        ncg_lin = NCG(problem=prob_lin, verbose=False)
        ncg_nl = NCG(problem=prob_nl, verbose=False)
        assert type(ncg_lin.reduced) is ReducedObjectivePDELinear
        assert isinstance(ncg_nl.reduced, ReducedObjectivePDENonlinear)


# ======================================================================
# Semilinear elliptic accuracy + KKT + adjoint sign
# ======================================================================
class TestSemilinearEllipticNCG:
    """-Delta y + y^3 = u + f, unconstrained."""

    ALPHA = 1e-3
    LEVEL = 4
    _cache = None

    @classmethod
    def _solve_cached(cls):
        if cls._cache is None:
            problem, u_star, y_star, p_star, _, N = _semilinear_problem(
                alpha=cls.ALPHA, level=cls.LEVEL)
            ncg = NCG(problem=problem, max_iter=150, atol=1e-7,
                             formula="PR+", verbose=False)
            sol = ncg.solve()
            cls._cache = (ncg, sol, problem, u_star, y_star, p_star, N)
        return cls._cache

    def test_converges_and_accuracy(self):
        ncg, sol, _, u_star, y_star, _, N = self._solve_cached()
        assert ncg.converged, f"NCG did not converge: info={ncg.info}"
        assert _rel_inf(sol[N:2 * N], u_star) < 5e-2
        assert _rel_inf(sol[:N], y_star) < 5e-2

    def test_kkt_residuals(self):
        _, sol, problem, _, _, _, N = self._solve_cached()
        y_h, u_h, p_h = sol[:N], sol[N:2 * N], sol[2 * N:]
        r_y, r_u, r_p = kkt_residual(problem, y_h, u_h, p_h)
        assert np.linalg.norm(r_p, np.inf) < 1e-9   # Newton tol 1e-10 (2-norm)
        assert np.linalg.norm(r_y, np.inf) < 1e-9   # direct adjoint solve
        assert np.linalg.norm(r_u, np.inf) < 1e-6   # dual-norm 1e-7 stop

    def test_adjoint_sign_of_output(self):
        # A sign-flipped reconstruct_kkt would give rel err 2.0 here.
        _, sol, _, _, _, p_star, N = self._solve_cached()
        assert _rel_inf(sol[2 * N:], p_star) < 5e-2


# ======================================================================
# Bilinear elliptic (state-dependent e_u, nonconvex)
# ======================================================================
class TestBilinearEllipticNCG:
    """-Delta y + y*u = f, unconstrained (local minimizer)."""

    ALPHA = 1e-2
    LEVEL = 4

    def test_converges_and_accuracy(self):
        problem, u_star, y_star, p_star, _, N = _bilinear_problem(
            alpha=self.ALPHA, level=self.LEVEL)
        ncg = NCG(problem=problem, max_iter=200, atol=1e-7,
                         formula="PR+", verbose=False)
        sol = ncg.solve()
        assert ncg.converged, f"NCG did not converge: info={ncg.info}"
        assert _rel_inf(sol[N:2 * N], u_star) < 8e-2
        assert _rel_inf(sol[:N], y_star) < 5e-2
        # Opposite-sign p* (= -alpha*s): the second adjoint-sign witness.
        assert _rel_inf(sol[2 * N:], p_star) < 8e-2


# ======================================================================
# Memo / warm start / warnings
# ======================================================================
class TestMemoWarmStartAndWarnings:

    def test_memo_counters(self):
        problem, _, _, _, s, _ = _semilinear_problem()
        rf = ReducedObjectivePDENonlinear(problem)
        u = 0.5 + 0.2 * s
        rf.phi(u)
        assert (rf.n_state_solves, rf.n_adjoint_solves) == (1, 0)
        rf.grad(u)                       # memo hit: no new forward solve
        assert (rf.n_state_solves, rf.n_adjoint_solves) == (1, 1)
        rf.phi_and_grad(u)               # memo hit with its adjoint: no solve
        assert (rf.n_state_solves, rf.n_adjoint_solves) == (1, 1)
        u2 = u + 1e-3
        rf.grad(u2)                      # memo miss: forward + adjoint
        assert (rf.n_state_solves, rf.n_adjoint_solves) == (2, 2)
        rf.reconstruct_kkt(u2)           # memo hit with its adjoint: no solve
        assert rf.n_state_solves == 2
        assert rf.n_kkt_extra_solves == 0
        rf.reconstruct_kkt(u)            # memo holds u2: forward + adjoint
        assert rf.n_state_solves == 2    # reconstruct books under kkt_extra
        assert rf.n_kkt_extra_solves == 2
        y, p = rf.reconstruct_kkt(u)
        seeded = ReducedObjectivePDENonlinear(problem)
        seeded.seed_solution(u, y, p)    # trusted pair: grad(u) solves nothing
        g, _, _ = seeded.grad(u)
        assert (seeded.n_state_solves, seeded.n_adjoint_solves) == (0, 0)
        assert np.array_equal(g, rf.grad(u)[0])

    def test_seed_state_via_iter_init(self):
        problem, _, y_star, _, s, N = _semilinear_problem()
        u0 = 2.0 * s
        ncg = NCG(problem=problem, iter_init={"u": u0, "y": y_star},
                         verbose=False)
        assert np.allclose(ncg.reduced._y_warm, y_star)
        full = np.concatenate([y_star, u0, np.zeros(N)])
        ncg2 = NCG(problem=problem, iter_init=full, verbose=False)
        assert np.allclose(ncg2.reduced._y_warm, y_star)
        assert np.allclose(ncg2.iter_init, u0)
        with pytest.raises(ValueError, match="iter_init\\['y'\\]"):
            NCG(problem=problem,
                       iter_init={"u": u0, "y": y_star[:-1]}, verbose=False)
        # A linear problem with a "y" key constructs (the seed is inert).
        prob_lin, _, N_lin = _linear_pair(level=4)
        ncg_lin = NCG(problem=prob_lin,
                             iter_init={"u": np.zeros(N_lin),
                                        "y": np.zeros(N_lin)},
                             verbose=False)
        assert type(ncg_lin.reduced) is ReducedObjectivePDELinear

    def test_newton_failure_warning(self):
        problem, _, _, _, _, N = _semilinear_problem(newton_max_iter=1)
        u_bad = 5.0 * np.ones(N)
        with pytest.warns(RuntimeWarning, match="did not reach"):
            problem.pde.state_solve(u_bad)
        rf = ReducedObjectivePDENonlinear(problem)
        with pytest.warns(RuntimeWarning, match="did not reach"):
            val = rf.phi(u_bad)
        assert rf.n_state_solves == 1      # best-effort state still counted
        assert np.isfinite(val) or val == float("inf")

    def test_constraint_warning(self):
        problem, _, _, _, _, N = _semilinear_problem()
        constraint = ControlConstraint(
            lower_bounds=[np.full((N,), -10.0)],
            upper_bounds=[np.full((N,), 10.0)])
        prob_c = OCProblem(pde=problem.pde, obj=problem.obj,
                           control_constraint=constraint)
        with pytest.warns(RuntimeWarning, match="unconstrained"):
            NCG(problem=prob_c, verbose=False)
        # _skip_validation suppresses the warning (knowing composers).
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            NCG(problem=prob_c, verbose=False, _skip_validation=True)


# ======================================================================
# GD / L-BFGS gain nonlinear support through the shared machinery
# ======================================================================
class TestGDLBFGSSmoke:

    def test_gd_semilinear(self):
        # Floor-aware atol: below it the required phi decrease c1*||g||_*^2
        # drops under the phi noise of the forward-Newton tolerance and the
        # stagnation guard fires.
        problem, u_star, _, _, _, N = _semilinear_problem()
        gd = GradientDescent(problem=problem, max_iter=3000,
                                    atol=1e-5, verbose=False)
        sol = gd.solve()
        assert gd.converged, f"GD did not converge: info={gd.info}"
        assert _rel_inf(sol[N:2 * N], u_star) < 5e-2

    def test_lbfgs_semilinear(self):
        problem, u_star, _, _, _, N = _semilinear_problem()
        lbfgs = LBFGS(problem=problem, max_iter=200, atol=1e-7,
                             verbose=False)
        sol = lbfgs.solve()
        assert lbfgs.converged, f"L-BFGS did not converge: info={lbfgs.info}"
        assert _rel_inf(sol[N:2 * N], u_star) < 5e-2


# ======================================================================
# Semilinear parabolic (backward Euler, non-symmetric e_y)
# ======================================================================
class TestSemilinearParabolicNCG:
    """y_t - Delta y + y^3 = u + f, unconstrained (backward Euler)."""

    ALPHA = 1e-2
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
    def _solve_cached(cls):
        if cls._cache is None:
            problem, u_star, y_star, M_st, tau, N_st = cls._build_problem()
            ncg = NCG(problem=problem, max_iter=200, atol=1e-7,
                             formula="PR+", verbose=False)
            sol = ncg.solve()
            cls._cache = (ncg, sol, problem, u_star, y_star, M_st, tau, N_st)
        return cls._cache

    def test_accuracy(self):
        ncg, sol, _, u_star, y_star, M_st, tau, N_st = self._solve_cached()
        assert ncg.converged, f"NCG did not converge: info={ncg.info}"

        def L2L2(v):
            return float(np.sqrt(
                tau * (v.reshape(1, -1) @ (M_st @ v.reshape(-1, 1)))[0, 0]))

        y_h, u_h = sol[:N_st], sol[N_st:2 * N_st]
        assert L2L2(u_h - u_star) / L2L2(u_star) < 5e-2
        assert L2L2(y_h - y_star) / L2L2(y_star) < 5e-2

    def test_pde_residual(self):
        _, sol, problem, _, _, _, _, N_st = self._solve_cached()
        e = problem.pde.residual(sol[:N_st], sol[N_st:2 * N_st])
        assert np.linalg.norm(e, np.inf) < 1e-8
