"""Tests for the MoreauYosida driver (fixed-epsilon references, the
S_hat_1 identity, continuation, and failure handling).

Every fixed-epsilon comparison is against an independent plain semismooth Newton
loop (assembled saddle systems + spsolve, driven to ||Phi||_inf <= 1e-12) written
from the KKT system of the regularized problem: it shares the objective callables
but none of the solver machinery.
"""

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ocpde.preconditioners.base import Preconditioner
from ocpde.problems import (
    ControlConstraint,
    ControlQuadTerm,
    Objective,
    OCProblem,
    PDELinear,
    PDENonlinear,
    QuadObjective,
    StateConstraint,
    StateQuadTerm,
)
from ocpde.solvers.moreau_yosida import (
    MoreauYosida,
    build_regularized_problem,
)

N = 48
BETA = 1e-2
UB = 0.05


class ExactPrecond(Preconditioner):
    """Exact-LU shim standing in for a multigrid V-cycle in tests."""

    def set_matrix(self, matrix, *a, **k):
        self._fac = spla.factorized(sp.csc_matrix(matrix))

    def solve(self, rhs, *a, **k):
        return self._fac(np.asarray(rhs).reshape(-1))


# ---------------------------------------------------------------------------
# 1D Poisson fixtures (hand-built; no FEM dependency)
# ---------------------------------------------------------------------------
def _grid(n=N):
    h = 1.0 / (n + 1)
    K = sp.csr_matrix(
        sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n)) / h)
    m = np.full(n, h)
    M = sp.csr_matrix(sp.diags(m))
    x = np.linspace(h, 1 - h, n)
    return K, M, m, x


def _quad_obj(M, m, yd):
    return QuadObjective(
        state_terms=[StateQuadTerm(1.0, M, yd, m)],
        control_terms=[ControlQuadTerm(BETA, M, m)])


def _state_sc(n=N, ub=UB):
    return StateConstraint(np.full(n, -np.inf), np.full(n, ub))


def _linear_problem(box=None):
    K, M, m, x = _grid()
    yd = 0.3 * np.sin(np.pi * x)
    pde = PDELinear(
        num_state_dof=N, lhs_mat=K, control_ops=[M], rhs_vec=np.zeros(N),
        state_lump_diag=m, control_lump_diags=[m], control_mass_mat=[M],
        precond=ExactPrecond())
    return OCProblem(
        pde=pde, obj=_quad_obj(M, m, yd), control_constraint=box,
        state_constraint=_state_sc())


def _semilinear_pde(K, M, m, precond=True):
    return PDENonlinear(
        num_state_dof=N,
        residual=lambda y, u: K @ y + m * y**3 - M @ u,
        jac_state=lambda y, u: (K + sp.diags(3.0 * m * y**2)).tocsr(),
        jac_control=lambda y, u: [(-M).tocsr()],
        control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
        control_mass_mat=[M],
        hess_state_state=lambda y, u, p: sp.diags(6.0 * m * y * p).tocsr(),
        hess_state_state_lump=lambda y, u, p: 6.0 * m * y * p,
        linearized_state_precond=ExactPrecond() if precond else None)


def _nonlinear_problem(box=None):
    K, M, m, x = _grid()
    yd = 0.3 * np.sin(np.pi * x)
    return OCProblem(
        pde=_semilinear_pde(K, M, m), obj=_quad_obj(M, m, yd),
        control_constraint=box, state_constraint=_state_sc())


def _default_box():
    # Compatible with the state bound: lower control edge active on the
    # flanks, state bound active near the peak.
    return ControlConstraint(
        lower_bounds=[np.full(N, 0.02)], upper_bounds=[np.full(N, 5.0)])


# ---------------------------------------------------------------------------
# Independent direct semismooth Newton reference
# ---------------------------------------------------------------------------
def _pde_pieces(pde, y, u, p):
    if isinstance(pde, PDENonlinear):
        E_y = sp.csr_matrix(pde.jac_state(y, u))
        E_u = sp.csr_matrix(pde.jac_control_stacked(y, u))
        H_yy, H_yu, H_uu = pde.lagrangian_hess_blocks(y, u, p)
        res = pde.residual(y, u)
        return E_y, E_u, (sp.csr_matrix(H_yy), sp.csr_matrix(H_yu),
                          sp.csr_matrix(H_uu)), res
    K = sp.csr_matrix(pde.lhs_mat)
    M_tot = sp.csr_matrix(pde.control_op_stacked)
    n_y, n_u = K.shape[0], M_tot.shape[1]
    zeros = (sp.csr_matrix((n_y, n_y)), sp.csr_matrix((n_y, n_u)),
             sp.csr_matrix((n_u, n_u)))
    res = (np.asarray(K @ y).reshape(-1) - np.asarray(M_tot @ u).reshape(-1)
           - np.asarray(pde.rhs_vec).reshape(-1))
    return K, -M_tot, zeros, res


def reference_ssn(reg, rho=1.0, max_iter=300, tol=1e-12):
    """Plain update-form semismooth Newton on the regularized problem."""
    pde, obj, cc = reg.pde, reg.obj, reg.control_constraint
    n_y = pde.num_state_dof
    n_u = pde.num_control_dof
    R = sp.csr_matrix(sp.block_diag(
        [sp.csr_matrix(Rk) for Rk in pde.mass_mat_control_space]))
    y = np.zeros(n_y)
    u = np.zeros(n_u)
    p = np.zeros(n_y)
    mu = np.zeros(n_u)
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        E_y, E_u, (H_yy, H_yu, H_uu), res_p = _pde_pieces(pde, y, u, p)
        A_yy = sp.csr_matrix(obj.obj_hess_state_state(y, u)) + H_yy
        A_yu = sp.csr_matrix(obj.obj_hess_state_control(y, u)) + H_yu
        A_uu = sp.csr_matrix(obj.obj_hess_control_control(y, u)) + H_uu
        r_y = (np.asarray(obj.obj_grad_state(y, u)).reshape(-1)
               + np.asarray(E_y.T @ p).reshape(-1))
        r_u_red = (np.asarray(obj.obj_grad_control(y, u)).reshape(-1)
                   + np.asarray(E_u.T @ p).reshape(-1))
        if cc is not None:
            c_a = mu + rho * (u - cc.lower_bound)
            c_b = mu + rho * (u - cc.upper_bound)
            act_m = np.where(c_a < 0)[0]
            act_p = np.where(c_b > 0)[0]
            act = np.sort(np.concatenate([act_m, act_p]))
            r_c = u - np.clip(u + mu / rho, cc.lower_bound, cc.upper_bound)
        else:
            act = np.zeros(0, dtype=int)
            r_c = np.zeros(n_u)
        r_u_kkt = r_u_red + np.asarray(R @ mu).reshape(-1)
        res = max(np.linalg.norm(r_y, np.inf),
                  np.linalg.norm(r_u_kkt, np.inf),
                  np.linalg.norm(res_p, np.inf),
                  np.linalg.norm(r_c, np.inf))
        if res < tol:
            break
        na = act.size
        P_A = sp.csr_matrix((np.ones(na), (np.arange(na), act)),
                            shape=(na, n_u))
        R_cols = sp.csr_matrix(R @ P_A.T)
        R_AA_P = (sp.csr_matrix(sp.csr_matrix(R[act, :][:, act]) @ P_A)
                  if na else sp.csr_matrix((0, n_u)))
        mat = sp.bmat([
            [A_yy, A_yu, E_y.T, None],
            [A_yu.T, A_uu, E_u.T, R_cols],
            [E_y, E_u, None, None],
            [None, R_AA_P, None, None],
        ]).tocsc()
        temp = np.zeros(n_u)
        if cc is not None:
            temp[act_m] = cc.lower_bound[act_m] - u[act_m]
            temp[act_p] = cc.upper_bound[act_p] - u[act_p]
        b4 = (np.asarray(sp.csr_matrix(R[act, :][:, act]) @ temp[act])
              .reshape(-1) if na else np.zeros(0))
        rhs = np.concatenate([
            -r_y,
            -(r_u_red + (np.asarray(R_cols @ mu[act]).reshape(-1)
                         if na else 0.0)),
            -res_p, b4])
        d = spla.spsolve(mat, rhs)
        y = y + d[:n_y]
        u = u + d[n_y:n_y + n_u]
        p = p + d[n_y + n_u:2 * n_y + n_u]
        dmu = np.zeros(n_u)
        if na:
            dmu[act] = d[2 * n_y + n_u:]
        inact = np.ones(n_u, dtype=bool)
        inact[act] = False
        dmu[inact] = -mu[inact]
        mu = mu + dmu
    return y, u, p, mu, n_iter


def _driver_vs_reference(problem, eps, prox_param=None,
                         subproblem_solver_opts=None, **driver_kwargs):
    # These tests compare the *path* semantics against an independent
    # reference, so the outer KKT stop must not truncate the path.
    driver_kwargs = {"stop_criterion": "path", **driver_kwargs}
    opts = dict(subproblem_solver_opts or {})
    if prox_param is not None:
        opts["prox_param"] = prox_param
    driver = MoreauYosida(
        problem, eps, rtol=0.0, atol=1e-11,
        kkt_residual_mode="native", verbose=False,
        subproblem_solver_opts=opts, **driver_kwargs)
    w = driver.solve()
    assert driver.converged
    reg = driver.regularized_problem
    yr, ur, pr, mur, _ = reference_ssn(reg)
    n_y = problem.pde.num_state_dof
    n_u = problem.pde.num_control_dof
    err = max(np.linalg.norm(w[:n_y] - yr, np.inf),
              np.linalg.norm(w[n_y:n_y + n_u] - ur, np.inf),
              np.linalg.norm(w[n_y + n_u:2 * n_y + n_u] - pr, np.inf),
              np.linalg.norm(w[2 * n_y + n_u:] - mur, np.inf))
    assert err < 1e-7, f"driver vs direct reference mismatch: {err:.3e}"
    return driver, w


class TestFullKKTJacobianFD:
    def test_semilinear_kkt_jacobian(self):
        reg = build_regularized_problem(_nonlinear_problem(), 1e-2)
        pde, obj = reg.pde, reg.obj
        rng = np.random.default_rng(3)
        # A point away from kinks with a nonzero adjoint so H_yy(p) enters.
        y = 0.4 * np.sin(np.pi * np.linspace(0, 1, N)) + 0.02
        y[np.abs(y - UB) < 5e-3] += 1e-2      # keep a kink margin
        u = rng.standard_normal(N)
        p = 0.1 * rng.standard_normal(N)

        def phi(w):
            yv, uv, pv = w[:N], w[N:2 * N], w[2 * N:]
            E_y, E_u, _, res_p = _pde_pieces(pde, yv, uv, pv)
            return np.concatenate([
                np.asarray(obj.obj_grad_state(yv, uv)).reshape(-1)
                + np.asarray(E_y.T @ pv).reshape(-1),
                np.asarray(obj.obj_grad_control(yv, uv)).reshape(-1)
                + np.asarray(E_u.T @ pv).reshape(-1),
                res_p])

        E_y, E_u, (H_yy, H_yu, H_uu), _ = _pde_pieces(pde, y, u, p)
        A_yy = sp.csr_matrix(obj.obj_hess_state_state(y, u)) + H_yy
        A_yu = sp.csr_matrix(obj.obj_hess_state_control(y, u)) + H_yu
        A_uu = sp.csr_matrix(obj.obj_hess_control_control(y, u)) + H_uu
        mat_j = sp.bmat([[A_yy, A_yu, E_y.T],
                         [A_yu.T, A_uu, E_u.T],
                         [E_y, E_u, None]]).tocsr()

        w0 = np.concatenate([y, u, p])
        h = 1e-6
        for _ in range(3):
            d = rng.standard_normal(3 * N)
            fd = (phi(w0 + h * d) - phi(w0 - h * d)) / (2.0 * h)
            an = np.asarray(mat_j @ d).reshape(-1)
            np.testing.assert_allclose(fd, an, rtol=2e-5, atol=1e-7)


class TestFixedEpsilonReferences:
    @pytest.mark.parametrize("eps", [1e-2, 1e-4])
    def test_linear_pure_state(self, eps):
        driver, _ = _driver_vs_reference(_linear_problem(), eps)
        assert driver.inner_solver == "ssn_linear"
        assert driver.lam_opt is None
        rec = driver.history[-1]
        assert rec.converged and rec.n_active_upper > 0
        assert rec.violation_linf < 0.5 * UB

    def test_linear_with_box(self):
        # Control lower bound 0.1 binds on the flanks; the state upper bound
        # binds near the peak -> both constraint kinds simultaneously active.
        box = ControlConstraint(
            lower_bounds=[np.full(N, 0.1)], upper_bounds=[np.full(N, 5.0)])
        driver, w = _driver_vs_reference(
            _linear_problem(box=box), 1e-3, prox_param=1.0)
        assert driver.lam_opt is not None
        assert driver.history[-1].n_active_upper > 0
        assert np.min(driver.u_opt) >= 0.1 - 1e-8
        assert np.any(np.isclose(driver.u_opt, 0.1, atol=1e-8))

    @pytest.mark.parametrize("linear_solver", ["direct", "gmres", "auto"])
    def test_nonlinear_pure_state(self, linear_solver):
        driver, _ = _driver_vs_reference(
            _nonlinear_problem(), 1e-3,
            subproblem_solver_opts={"linear_solver": linear_solver,
                           "gmres_sigma": 1e-6})
        assert driver.inner_solver == "ssn_nonlinear"

    def test_nonlinear_with_box(self):
        _driver_vs_reference(
            _nonlinear_problem(box=_default_box()), 1e-3, prox_param=1.0,
            subproblem_solver_opts={"linear_solver": "direct"})

    def test_multiblock_rectangular_control(self):
        # Two control blocks acting on the left / right half of the domain
        # (rectangular M_k); state bound active near the peak, control lower
        # bound active on block 1.
        K, M, m, x = _grid()
        n_half = N // 2
        sel_left = sp.csr_matrix(
            (np.ones(n_half), (np.arange(n_half), np.arange(n_half))),
            shape=(N, n_half))
        sel_right = sp.csr_matrix(
            (np.ones(N - n_half),
             (np.arange(n_half, N), np.arange(N - n_half))),
            shape=(N, N - n_half))
        M1 = sp.csr_matrix(M @ sel_left)
        M2 = sp.csr_matrix(M @ sel_right)
        R1 = sp.csr_matrix(sp.diags(m[:n_half]))
        R2 = sp.csr_matrix(sp.diags(m[n_half:]))
        yd = 0.3 * np.sin(np.pi * x)
        obj = QuadObjective(
            state_terms=[StateQuadTerm(1.0, M, yd, m)],
            control_terms=[ControlQuadTerm(BETA, R1, m[:n_half]),
                           ControlQuadTerm(BETA, R2, m[n_half:])])
        pde = PDELinear(
            num_state_dof=N, lhs_mat=K, control_ops=[M1, M2],
            rhs_vec=np.zeros(N), state_lump_diag=m,
            control_lump_diags=[m[:n_half], m[n_half:]],
            control_mass_mat=[R1, R2], precond=ExactPrecond())
        box = ControlConstraint(
            lower_bounds=[np.full(n_half, 0.05), np.full(N - n_half, -5.0)],
            upper_bounds=[np.full(n_half, 5.0), np.full(N - n_half, 5.0)])
        problem = OCProblem(
            pde=pde, obj=obj, control_constraint=box,
            state_constraint=_state_sc())
        driver, _ = _driver_vs_reference(problem, 1e-3, prox_param=1.0)
        rec = driver.history[-1]
        assert rec.n_active_upper > 0            # state bound active

    def test_nonquadratic_coupled_base_objective(self):
        # Variable J_yy (quartic state term) + nonzero constant J_yu, no lump
        # callbacks: exercises the wrapper's delegation and the no-lump
        # fallback inside the nonlinear backend.
        K, M, m, x = _grid()
        yd = 0.3 * np.sin(np.pi * x)
        gamma = 1e-3       # small bilinear coupling keeps the problem convex
        delta = 0.1
        Myd = np.asarray(M @ yd).reshape(-1)

        def obj_val(y, u):
            return (0.5 * float((y - yd) @ (M @ (y - yd)))
                    + 0.5 * BETA * float(u @ (M @ u))
                    + gamma * float(y @ (M @ u))
                    + 0.25 * delta * float(np.sum(m * y**4)))

        base = Objective(
            obj=obj_val,
            obj_grad_state=lambda y, u: (np.asarray(M @ y).reshape(-1) - Myd
                                         + gamma * np.asarray(M @ u).reshape(-1)
                                         + delta * m * y**3),
            obj_grad_control=lambda y, u: (BETA * np.asarray(M @ u).reshape(-1)
                                           + gamma * np.asarray(M @ y).reshape(-1)),
            obj_hess_state_state=lambda y, u: (
                M + sp.diags(3.0 * delta * m * y**2)).tocsr(),
            obj_hess_control_control=lambda y, u: (BETA * M).tocsr(),
            obj_hess_state_control=lambda y, u: (gamma * M).tocsr(),
            is_obj_hess_const=False,
            is_obj_hess_block_diagonal=False,
        )
        problem = OCProblem(
            pde=_semilinear_pde(K, M, m), obj=base,
            state_constraint=_state_sc())
        _driver_vs_reference(problem, 1e-3,
                             subproblem_solver_opts={"linear_solver": "direct"})


class TestS1Identity:
    @pytest.mark.parametrize("form", ["scaled", "shifted"])
    def test_matched_factor_equals_pearson_s1(self, form):
        from ocpde.solvers.ssn.solver import SSNLinear
        problem = _linear_problem()
        K, M, m, _ = _grid()
        eps = 1e-4
        reg = build_regularized_problem(problem, eps)
        solver = SSNLinear(reg, prox_param=1.0, verbose=False,
                         schur_factor_form=form)
        # Place the solver at an iterate with a nonempty state active set and
        # build the (general-branch) matched-Schur closure there.
        y = np.full(N, UB / 2)
        y[10:20] = 3 * UB                      # upper-active strip
        w = np.concatenate([y, np.zeros(3 * N)])
        solver.iter = w
        schur = solver._get_default_schur_system_precond()
        # Dense P^{-1} from the closure (cc=None: maps N -> N), then P.
        P_inv = np.column_stack([
            schur(e, w) for e in np.eye(N)])
        P = np.linalg.inv(P_inv)
        # S_hat_1 = (K + M_hat) L^{-1} (K + M_hat)^T with
        # L = J_yy_lump + eps^{-1} m chi and M_hat = sqrt(alpha * L),
        # alpha = diag(M J_uu^{-1} M^T) = m / beta.
        chi = (y > UB).astype(float)
        L = m + m / eps * chi                  # J_yy lump = m (weight 1.0)
        alpha = m / BETA
        M_hat = np.sqrt(alpha * L)
        A = K.toarray() + np.diag(M_hat)
        S1 = A @ np.diag(1.0 / L) @ A.T
        # The absolute floor absorbs the dense-inversion roundoff on the
        # structurally zero entries.
        np.testing.assert_allclose(
            P, S1, rtol=1e-8, atol=1e-9 * float(np.abs(S1).max()))


class TestShiftedFactorForm:
    """``schur_factor_form="shifted"`` (the driver's linear-backend default)
    realizes the algebraically identical matched-Schur preconditioner as
    ``P^{-1} = F^{-T} diag(J_yy) F^{-1}`` with ``F = K + diag(sqrt(J_yy *
    alpha_actdel))``."""

    def test_apply_identical_to_scaled_form(self):
        from ocpde.solvers.ssn.solver import SSNLinear
        rng = np.random.default_rng(7)
        y = np.zeros(N)
        y[N // 3: 2 * N // 3] = UB + 0.3       # nonempty state active set
        w0 = np.concatenate([y, rng.standard_normal(N),
                             rng.standard_normal(N), np.zeros(N)])
        residuals = rng.standard_normal((3, N))
        outs = {}
        for form in ("scaled", "shifted"):
            reg = build_regularized_problem(_linear_problem(), 1e-4)
            solver = SSNLinear(reg, prox_param=1.0, verbose=False,
                             schur_factor_form=form)
            solver.iter = w0.copy()
            schur = solver._get_default_schur_system_precond()
            outs[form] = np.stack([schur(r, w0) for r in residuals])
        scale = float(np.abs(outs["scaled"]).max())
        np.testing.assert_allclose(outs["shifted"], outs["scaled"],
                                   rtol=1e-9, atol=1e-10 * scale)

    def test_forms_reach_the_same_solution(self):
        _, w_shift = _driver_vs_reference(_linear_problem(), 1e-4)
        _, w_scale = _driver_vs_reference(
            _linear_problem(), 1e-4,
            subproblem_solver_opts={"schur_factor_form": "scaled"})
        np.testing.assert_allclose(w_shift, w_scale, rtol=0.0, atol=2e-7)

    def test_shifted_bypasses_legacy_on_proportional_lumps(self):
        # A plain control-constrained problem (constant J_uu/J_yy ratio)
        # takes the single-block branch by default; requesting "shifted" routes
        # it through the general branch, which must reach the same solution
        # (the shifted factor there is K + diag(improd/improd2)).
        from ocpde.solvers.ssn.solver import SSNLinear
        K, M, m, x = _grid()
        yd = 0.3 * np.sin(np.pi * x)
        sols = {}
        for form in ("scaled", "shifted"):
            pde = PDELinear(
                num_state_dof=N, lhs_mat=K, control_ops=[M],
                rhs_vec=np.zeros(N), state_lump_diag=m,
                control_lump_diags=[m], control_mass_mat=[M],
                precond=ExactPrecond())
            plain = OCProblem(
                pde=pde, obj=_quad_obj(M, m, yd),
                control_constraint=_default_box())
            solver = SSNLinear(plain, prox_param=1.0, rtol=0.0, atol=1e-11,
                             verbose=False, schur_factor_form=form)
            sols[form] = np.asarray(solver.solve()).reshape(-1)
            assert solver.converged
        np.testing.assert_allclose(sols["shifted"], sols["scaled"],
                                   rtol=0.0, atol=1e-8)

    def test_validation_and_driver_injection(self):
        from ocpde.solvers.ssn.solver import SSNLinear
        reg = build_regularized_problem(_linear_problem(), 1e-3)
        with pytest.raises(ValueError, match="schur_factor_form"):
            SSNLinear(reg, prox_param=1.0, schur_factor_form="bogus")
        problem = _linear_problem()
        drv = MoreauYosida(problem, 1e-3, verbose=False)
        backend = drv._make_backend(reg, drv.iter_init, 0)
        assert backend.schur_factor_form == "shifted"
        drv2 = MoreauYosida(
            problem, 1e-3, verbose=False,
            subproblem_solver_opts={"schur_factor_form": "scaled"})
        backend2 = drv2._make_backend(reg, drv2.iter_init, 0)
        assert backend2.schur_factor_form == "scaled"


class TestShiftedFactorFormNonlinear:
    """``build_matched_schur(factor_form="shifted")`` realizes the algebraically
    identical preconditioner ``F^{-T} diag(s_yy) F^{-1}`` with ``F = e_y^hat +
    diag(sqrt(s_yy * alpha_actdel))`` (the ``w``-lift cancels), and the driver
    injects the shifted default for the nonlinear backend."""

    @pytest.mark.parametrize("with_offdiag", [False, True])
    def test_apply_identical_to_scaled_form(self, with_offdiag):
        from ocpde.solvers.ssn_nonlinear._schur import build_matched_schur
        rng = np.random.default_rng(11)
        K, M, m, _ = _grid()
        e_y = (K + sp.diags(3.0 * m * (0.3 + 0.1 * rng.random(N)) ** 2)
               ).tocsr()
        e_u = (-M).tocsr()
        # Jumping Lagrangian state curvature (eps^{-1} strip) plus a nonempty
        # control active set, so tau/shift, G_A and k_A all engage.
        absA_yy = m * (1.0 + 1e4 * (rng.random(N) < 0.3))
        absA_uu = BETA * m * (1.0 + 0.2 * rng.random(N))
        absA_yu = (0.5 * np.sqrt(absA_yy * absA_uu) if with_offdiag else None)
        is_active = rng.random(N) < 0.25
        where_active = np.where(is_active)[0]
        residuals = rng.standard_normal((3, N + len(where_active)))
        outs = {}
        for form in ("scaled", "shifted"):
            schur = build_matched_schur(
                absA_yy=absA_yy, absA_uu=absA_uu, absA_yu=absA_yu,
                e_y=e_y, e_u_blocks=[e_u], e_u_stacked=e_u,
                num_state_dof=N, num_control_dof=N,
                control_block_sizes=[N], control_block_starts=[0],
                is_active=is_active, where_active=where_active,
                l1_mat_precond=None, adjoint_precond=None,
                l1_mat_cache={}, factor_form=form)
            outs[form] = np.stack(
                [schur(r, np.zeros(4 * N)) for r in residuals])
        scale = float(np.abs(outs["scaled"]).max())
        np.testing.assert_allclose(outs["shifted"], outs["scaled"],
                                   rtol=1e-9, atol=1e-10 * scale)

    def test_forms_reach_the_same_solution(self):
        krylov = {"linear_solver": "gmres", "gmres_sigma": 1e-8}
        _, w_shift = _driver_vs_reference(
            _nonlinear_problem(), 1e-3, subproblem_solver_opts=dict(krylov))
        _, w_scale = _driver_vs_reference(
            _nonlinear_problem(), 1e-3,
            subproblem_solver_opts=dict(krylov, schur_factor_form="scaled"))
        np.testing.assert_allclose(w_shift, w_scale, rtol=0.0, atol=2e-7)

    def test_validation_and_driver_injection(self):
        from ocpde.solvers.ssn_nonlinear import SSNNonlinear
        problem = _nonlinear_problem()
        reg = build_regularized_problem(problem, 1e-3)
        with pytest.raises(ValueError, match="schur_factor_form"):
            SSNNonlinear(reg, prox_param=1.0, schur_factor_form="bogus")
        drv = MoreauYosida(problem, 1e-3, verbose=False)
        backend = drv._make_backend(reg, drv.iter_init, 0)
        assert backend.schur_factor_form == "shifted"
        drv2 = MoreauYosida(
            problem, 1e-3, verbose=False,
            subproblem_solver_opts={"schur_factor_form": "scaled"})
        backend2 = drv2._make_backend(reg, drv2.iter_init, 0)
        assert backend2.schur_factor_form == "scaled"


class TestContinuation:
    def test_path_matches_fixed_eps_and_reports(self):
        problem = _nonlinear_problem()
        path = (1e-2, 1e-3, 1e-4)
        driver = MoreauYosida(
            problem, path, rtol=0.0, atol=1e-11,
            kkt_residual_mode="native", verbose=False,
            stop_criterion="path",
            subproblem_solver_opts={"linear_solver": "direct"})
        w = driver.solve()
        assert driver.converged
        assert len(driver.history) == 3
        assert [r.epsilon for r in driver.history] == list(path)
        assert driver.history[0].warm_start == "cold"
        assert driver.history[1].warm_start == "previous_stage"
        # Violation decays along the path (convex LQ-type configuration).
        assert (driver.history[-1].violation_linf
                < 0.2 * driver.history[0].violation_linf)
        # Final iterate == direct reference at the final epsilon.
        reg = driver.regularized_problem
        yr, ur, pr, _, _ = reference_ssn(reg)
        assert np.linalg.norm(w[:N] - yr, np.inf) < 1e-7
        assert np.linalg.norm(w[N:2 * N] - ur, np.inf) < 1e-7

    def test_state_solve_called_at_most_once(self):
        problem = _nonlinear_problem()
        pde = problem.pde
        counter = {"n": 0}
        orig = pde.state_solve

        def counting_state_solve(u, **kwargs):
            counter["n"] += 1
            return orig(u, **kwargs)

        pde.state_solve = counting_state_solve
        driver = MoreauYosida(
            problem, (1e-2, 1e-3), rtol=0.0, atol=1e-11,
            kkt_residual_mode="native", verbose=False,
            stop_criterion="path",
            subproblem_solver_opts={"linear_solver": "direct",
                                    "init_state_solve": True})
        driver.solve()
        assert driver.converged
        assert counter["n"] == 1     # first stage only

    def test_fail_fast_on_stage_failure(self):
        problem = _nonlinear_problem()
        driver = MoreauYosida(
            problem, (1e-2, 1e-3), rtol=0.0, atol=1e-13,
            kkt_residual_mode="native", verbose=False,
            subproblem_solver_opts={"linear_solver": "direct", "max_iter": 1})
        driver.solve()
        assert not driver.converged
        assert len(driver.history) == 1          # stopped after stage 1
        rec = driver.history[0]
        assert not rec.converged
        assert rec.fail_reason is not None and "converge" in rec.fail_reason


class TestDriverValidation:
    def test_requires_state_constraint(self):
        problem = _linear_problem()
        problem.state_constraint = None
        with pytest.raises(ValueError, match="state_constraint"):
            MoreauYosida(problem, 1e-2)

    def test_epsilon_path_validation(self):
        problem = _linear_problem()
        with pytest.raises(ValueError, match="strictly decreasing"):
            MoreauYosida(problem, (1e-3, 1e-2))
        with pytest.raises(ValueError, match="finite and positive"):
            MoreauYosida(problem, (1e-2, -1e-3))
        with pytest.raises(ValueError, match="finite and positive"):
            MoreauYosida(problem, float("nan"))
        with pytest.raises(ValueError, match="at least one"):
            MoreauYosida(problem, ())

    def test_floor_knob_linear_dispatch_rejected(self):
        with pytest.raises(ValueError, match="curvature_floor_eps"):
            MoreauYosida(
                _linear_problem(), 1e-2,
                subproblem_solver_opts={"curvature_floor_eps": 1e-12})

    def test_subproblem_solver_opts_reach_the_backend(self):
        # Every native backend argument goes through the mapping; the driver
        # forwards its own stage defaults underneath it, and only the two
        # keys it owns outright collide.
        def backend_of(**kwargs):
            driver = MoreauYosida(
                _linear_problem(box=_default_box()), 1e-2, verbose=False,
                **kwargs)
            reg = build_regularized_problem(driver.problem, 1e-2)
            return driver, driver._make_backend(reg, driver.iter_init, 0)

        driver, plain = backend_of()
        assert plain.prox_param == 1.0          # backend default, not required
        assert (plain.rtol, plain.atol) == (driver.rtol, driver.atol)

        driver, tuned = backend_of(subproblem_solver_opts={
            "prox_param": 3.0, "max_iter": 7, "rtol": 1e-9})
        assert (tuned.prox_param, tuned.max_iter, tuned.rtol) == (3.0, 7, 1e-9)
        assert tuned.atol == driver.atol

        with pytest.raises(ValueError, match="driver-owned"):
            backend_of(subproblem_solver_opts={"iter_init": None})

    def test_dispatch_mismatch(self):
        with pytest.raises(ValueError, match="ssn_nonlinear"):
            MoreauYosida(_linear_problem(), 1e-2,
                            inner_solver="ssn_nonlinear")
        with pytest.raises(ValueError, match="ssn_linear"):
            MoreauYosida(_nonlinear_problem(), 1e-2,
                            inner_solver="ssn_linear")

    def test_floor_advisory_warning(self):
        problem = _nonlinear_problem()
        with pytest.warns(UserWarning, match="curvature floor"):
            MoreauYosida(
                problem, 1e-8, verbose=False,
                subproblem_solver_opts={"linear_solver": "direct",
                                        "max_iter": 1,
                                        "curvature_floor_eps": 1e-2}).solve()

    def test_inner_krylov_nonconvergence_surfaces(self):
        problem = _nonlinear_problem()
        driver = MoreauYosida(
            problem, 1e-2, rtol=0.0, atol=1e-13, verbose=False,
            subproblem_solver_opts={"linear_solver": "gmres", "max_iter": 2,
                                    "linear_max_iter": 1,
                                    "gmres_sigma": 1e-12})
        with pytest.warns(RuntimeWarning, match="did not reach"):
            driver.solve()
        assert not driver.converged
        assert driver.history[0].fail_reason is not None
