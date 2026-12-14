"""Tests for the semi-implicit (IMEX) Euler lowering of ``TDPDENonlinear``.

The ``SemiImplicitEuler`` scheme treats the affine part ``K y - sum_k M_k u_k``
implicitly at ``t_n`` and the nonlinear remainder ``e`` explicitly at the
previous state / current control, ``e(t_n, y_{n-1}, u_n)``.  This makes the
forward march a single linear solve per step (constant ``M1/tau + K``) and puts
the ``e_y`` term on the stacked-Jacobian sub-diagonal, the ``e_yu`` Hessian on a
super-diagonal (state ``n-1`` <-> control ``n``) block.

- TestIMEXAssemblyFD: central FD of the stacked residual / Jacobians / contracted
  Hessians (semilinear = state-nonlinear; bilinear = state+control), including
  the ``H_yu`` transpose-consistency that pins the super-diagonal placement.
- TestForwardMarching: ``state_solve`` drives ``||E||`` to ~0 with no Newton
  (a single linear solve per slab, no marching-Newton warnings); the linearized
  / adjoint substitution closures match the assembled sparse solves.
- TestIMEXPrecond: the forward/transpose preconditioner pair sets up every
  diagonal block of every matrix it is given (the transpose one sharing the
  setups), exact for slab-varying diagonals.
- TestReducedGradientFD: central FD of the reduced functional through the IMEX
  marching adjoint.
- TestConvergenceAndAgreement: Newton converges on the IMEX stacked problem
  (validates the Hessians); NCG agrees with Newton; IMEX vs the fully-implicit
  BackwardEuler agree to O(tau).
- TestValidationAndScheme: ``SemiImplicitEuler`` needs the linear split; is a
  ``BackwardEuler`` subclass.

P1 triangles on (0,1)^2, lumped mass, ``spatial_default_solver="direct"``.
"""

import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ocpde.fem.utils.unit_square_tri_mesh_p1 import UnitSquareTriMeshP1
from ocpde.problems import OCProblem, PDENonlinear
from ocpde.solvers.linesearch import NCG, ReducedObjectivePDENonlinear
from ocpde.solvers.minres_nonlinear import NewtonNonlinear
from ocpde.spacetime import (
    BackwardEuler, SemiImplicitEuler, TDPDENonlinear,
    TimeHomoQuadObjective,
)


def _rel(a, b):
    d = np.linalg.norm(b, np.inf)
    return float(np.linalg.norm(a - b, np.inf) / (d if d else 1.0))


def _fem(level=3):
    fem = UnitSquareTriMeshP1(discret_level=level)
    n = fem.num_free_dof
    K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
    m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
    M = sp.diags(m, format="csr")
    coords = fem.node[fem.free_dof, :]
    return n, K, m, M, coords


def _slab(kind, n, K, m, M):
    """Split-form slab PDE: semilinear (state-nonlinear) or bilinear."""
    if kind == "semilinear":       # e = m y^3, linear control
        return PDENonlinear(
            num_state_dof=n,
            residual=lambda y, u: m * (y**3),
            jac_state=lambda y, u: sp.diags(3.0 * m * y**2).tocsr(),
            jac_control=None,
            control_block_sizes=[n], state_lump_diag=m, control_lump_diags=[m],
            control_mass_mat=[M], lhs_mat=K, control_ops=[M],
            hess_state_state=lambda y, u, p: sp.diags(6.0 * m * y * p).tocsr(),
            hess_state_state_lump=lambda y, u, p: 6.0 * m * y * p)
    return PDENonlinear(   # e = m (y*u), control nonlinear (no lin M)
        num_state_dof=n,
        residual=lambda y, u: m * (y * u),
        jac_state=lambda y, u: sp.diags(m * u).tocsr(),
        jac_control=lambda y, u: [sp.diags(m * y).tocsr()],
        control_block_sizes=[n], state_lump_diag=m, control_lump_diags=[m],
        control_mass_mat=[M], lhs_mat=K,
        hess_state_control=lambda y, u, p: sp.diags(m * p).tocsr())


class _SpyBackend:
    """Spatial backend counting its setups (exact LU of the last block set)."""

    def __init__(self):
        self.n_set = 0
        self._fac = None

    def set_matrix(self, D, *a, **k):
        self.n_set += 1
        self._fac = spla.splu(sp.csc_matrix(D))
        return ()

    def solve(self, r, *args):
        return self._fac.solve(np.asarray(r).reshape(-1)).reshape(-1, 1)


class TestIMEXAssemblyFD:
    N_T = 4
    T = 1.0

    def _pde(self, kind, seed=0):
        n, K, m, M, _ = _fem()
        y0 = 0.3 * np.random.default_rng(seed).standard_normal(n)
        td = TDPDENonlinear(M, _slab(kind, n, K, m, M), initial=y0)
        pde, _ = td.discretize(SemiImplicitEuler(self.N_T, self.T),
                               install_as="both", spatial_default_solver="direct")
        return pde

    @pytest.mark.parametrize("kind", ["semilinear", "bilinear"])
    def test_jacobians_fd(self, kind):
        pde = self._pde(kind)
        rng = np.random.default_rng(4)
        Ns, Nu = pde.num_state_dof, pde.num_control_dof
        y, u = rng.standard_normal(Ns), rng.standard_normal(Nu)
        eps = 1e-7
        d = rng.standard_normal(Ns)
        fd = (pde.residual(y + eps * d, u) - pde.residual(y - eps * d, u)) / (2 * eps)
        assert _rel(fd, pde.jac_state(y, u) @ d) < 1e-5
        du = rng.standard_normal(Nu)
        fd = (pde.residual(y, u + eps * du) - pde.residual(y, u - eps * du)) / (2 * eps)
        assert _rel(fd, pde.jac_control_stacked(y, u) @ du) < 1e-5

    @pytest.mark.parametrize("kind", ["semilinear", "bilinear"])
    def test_hessians_fd(self, kind):
        pde = self._pde(kind)
        rng = np.random.default_rng(5)
        Ns, Nu = pde.num_state_dof, pde.num_control_dof
        y, u, p = (rng.standard_normal(Ns), rng.standard_normal(Nu),
                   rng.standard_normal(Ns))
        eps = 1e-7
        Hyy, Hyu, Huu = pde.lagrangian_hess_blocks(y, u, p)
        d, du = rng.standard_normal(Ns), rng.standard_normal(Nu)
        # H_yy = d/dy (e_y^T p)
        gy = lambda yy: pde.jac_state(yy, u).T @ p
        assert _rel((gy(y + eps * d) - gy(y - eps * d)) / (2 * eps), Hyy @ d) < 1e-5
        # H_yu = d/du (e_y^T p) = (d/dy e_u^T p)^T  (super-diagonal placement)
        gu = lambda uu: pde.jac_state(y, uu).T @ p
        assert _rel((gu(u + eps * du) - gu(u - eps * du)) / (2 * eps), Hyu @ du) < 1e-5
        gcy = lambda yy: pde.jac_control_stacked(yy, u).T @ p
        assert _rel((gcy(y + eps * d) - gcy(y - eps * d)) / (2 * eps), Hyu.T @ d) < 1e-5
        # H_uu = d/du (e_u^T p)
        gcu = lambda uu: pde.jac_control_stacked(y, uu).T @ p
        assert _rel((gcu(u + eps * du) - gcu(u - eps * du)) / (2 * eps), Huu @ du) < 1e-5

    def test_time_varying_slab_spec(self):
        """Shared K, time-varying ``e``: assembly, Hessian and marching stay exact."""
        n, K, m, M, _ = _fem()

        def slab_at(t):
            kappa = 1.0 + 0.5 * t            # time-dependent reaction strength
            return PDENonlinear(
                num_state_dof=n,
                residual=lambda y, u: kappa * m * (y**3),
                jac_state=lambda y, u: sp.diags(3.0 * kappa * m * y**2).tocsr(),
                jac_control=None,
                control_block_sizes=[n], state_lump_diag=m,
                control_lump_diags=[m], control_mass_mat=[M],
                lhs_mat=K, control_ops=[M],
                hess_state_state=lambda y, u, p: sp.diags(
                    6.0 * kappa * m * y * p).tocsr())

        td = TDPDENonlinear(M, slab_at, initial=0.2 * np.ones(n))
        pde, _ = td.discretize(SemiImplicitEuler(self.N_T, self.T),
                               install_as="both", spatial_default_solver="direct")
        rng = np.random.default_rng(9)
        Ns, Nu = pde.num_state_dof, pde.num_control_dof
        y, u, p = (rng.standard_normal(Ns), rng.standard_normal(Nu),
                   rng.standard_normal(Ns))
        eps, d = 1e-7, rng.standard_normal(Ns)
        fd = (pde.residual(y + eps * d, u) - pde.residual(y - eps * d, u)) / (2 * eps)
        assert _rel(fd, pde.jac_state(y, u) @ d) < 1e-5
        Hyy, _, _ = pde.lagrangian_hess_blocks(y, u, p)
        gy = lambda yy: pde.jac_state(yy, u).T @ p
        assert _rel((gy(y + eps * d) - gy(y - eps * d)) / (2 * eps), Hyy @ d) < 1e-5
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ys = pde.state_solve(u)
        assert np.linalg.norm(pde.residual(ys, u), np.inf) < 1e-9


class TestForwardMarching:
    N_T = 5
    T = 1.0

    def _pde(self, kind="semilinear", **kw):
        n, K, m, M, _ = _fem()
        td = TDPDENonlinear(M, _slab(kind, n, K, m, M),
                            initial=np.zeros(n), **kw)
        pde, _ = td.discretize(SemiImplicitEuler(self.N_T, self.T),
                               install_as="both", spatial_default_solver="direct")
        return pde

    def test_state_solve_no_newton_and_residual(self):
        pde = self._pde()
        u = 2.0 * np.ones(pde.num_control_dof)
        with warnings.catch_warnings():
            warnings.simplefilter("error")     # any marching warning would raise
            y = pde.state_solve(u)             # IMEX: pure linear solve per slab
        assert np.linalg.norm(pde.residual(y, u), np.inf) < 1e-10

    def test_vcycle_setup_cached_for_constant_D(self):
        """Constant D (homogeneous K) => one set_matrix per direction, not per slab."""

        class _SpyPrecond:
            def __init__(self):
                self.n_set = 0
                self._fac = None

            def set_matrix(self, D, *a, **k):
                self.n_set += 1
                self._fac = spla.splu(sp.csc_matrix(D))
                return ()

            def solve(self, r, *args):
                return self._fac.solve(np.asarray(r).reshape(-1)).reshape(-1, 1)

        n, K, m, M, _ = _fem()
        td = TDPDENonlinear(M, _slab("semilinear", n, K, m, M),
                            initial=np.zeros(n))
        spy = _SpyPrecond()
        pde, _ = td.discretize(SemiImplicitEuler(self.N_T, self.T),
                               install_as="solver", spatial_precond=spy)
        u = 0.5 * np.ones(pde.num_control_dof)
        y = pde.state_solve(u)                 # N_T forward block solves
        pde.adjoint_solve(y, u, np.ones(pde.num_state_dof))  # N_T adjoint solves
        assert spy.n_set == 2                  # forward + adjoint, 2*N_T solves
        assert np.linalg.norm(pde.residual(y, u), np.inf) < 1e-10

    def test_callable_slabs_shared_K_keep_constant_diag(self):
        """Shared K: one marching setup; a per-slab K sets up every slab."""
        n, K, m, M, _ = _fem()

        def _slab_with(K_t, kappa):
            return PDENonlinear(
                num_state_dof=n,
                residual=lambda y, u: kappa * m * (y**3),
                jac_state=lambda y, u: sp.diags(
                    3.0 * kappa * m * y**2).tocsr(),
                jac_control=None,
                control_block_sizes=[n], state_lump_diag=m,
                control_lump_diags=[m], control_mass_mat=[M],
                lhs_mat=K_t, control_ops=[M])

        def _setups(slab_at):
            spy = _SpyBackend()
            td = TDPDENonlinear(M, slab_at, initial=np.zeros(n))
            pde = td.discretize(SemiImplicitEuler(self.N_T, self.T),
                                install_as="solver", spatial_precond=spy)[0]
            pde.state_solve(0.5 * np.ones(pde.num_control_dof))
            return spy.n_set

        # Shared K: same object per slab (identity detection) and distinct
        # but equal matrices (numerical detection) both keep constant D.
        assert _setups(lambda t: _slab_with(K, 1.0 + 0.5 * t)) == 1
        assert _setups(lambda t: _slab_with(K.copy(), 1.0 + 0.5 * t)) == 1
        # Per-slab-varying K: constant D must not be assumed.
        assert _setups(lambda t: _slab_with((1.0 + t) * K, 1.0)) == self.N_T

    def test_linearized_and_adjoint_closures(self):
        pde = self._pde("bilinear")
        rng = np.random.default_rng(2)
        Ns = pde.num_state_dof
        y = rng.standard_normal(Ns)
        u = rng.standard_normal(pde.num_control_dof)
        rhs = rng.standard_normal(Ns)
        Ey = sp.csr_matrix(pde.jac_state(y, u))
        # linearized (forward substitution) vs sparse solve
        x_close = pde.linearized_state_solve(y, u, rhs)
        x_ref = spla.spsolve(Ey.tocsc(), rhs)
        assert _rel(x_close, x_ref) < 1e-8
        # adjoint (back substitution) vs sparse transpose solve
        p_close = pde.adjoint_solve(y, u, rhs)
        p_ref = spla.spsolve(Ey.T.tocsc(), rhs)
        assert _rel(p_close, p_ref) < 1e-8


class TestIMEXPrecond:
    N_T = 5
    T = 1.0

    def _pde(self, spatial_precond=None, spatial_default_solver=None):
        n, K, m, M, _ = _fem()
        td = TDPDENonlinear(M, _slab("semilinear", n, K, m, M),
                            initial=np.zeros(n))
        return td.discretize(SemiImplicitEuler(self.N_T, self.T),
                             install_as="precond",
                             spatial_precond=spatial_precond,
                             spatial_default_solver=spatial_default_solver)[0]

    def test_precond_is_exact_bidiagonal_solve(self):
        """Exact diagonal solves make the precond pair exact on the IMEX Jacobian."""
        pde = self._pde(spatial_default_solver="direct")
        rng = np.random.default_rng(3)
        Ns = pde.num_state_dof
        y = rng.standard_normal(Ns)
        u = rng.standard_normal(pde.num_control_dof)
        rhs = rng.standard_normal(Ns)
        J = sp.csr_matrix(pde.jac_state(y, u))
        P, PT = pde.linearized_state_precond, pde.adjoint_precond
        P.set_matrix(J)
        x = np.asarray(P.solve(rhs.reshape(-1, 1))).reshape(-1)
        assert _rel(x, spla.spsolve(J.tocsc(), rhs)) < 1e-10
        PT.set_matrix(J)                      # forward-matrix contract
        p = np.asarray(PT.solve(rhs.reshape(-1, 1))).reshape(-1)
        assert _rel(p, spla.spsolve(J.T.tocsc(), rhs)) < 1e-10

    def test_precond_honours_slab_varying_diagonal(self):
        """A matrix with per-slab, per-call diagonal blocks is solved exactly."""
        pde = self._pde(spatial_default_solver="direct")
        rng = np.random.default_rng(5)
        Ns = pde.num_state_dof
        u = rng.standard_normal(pde.num_control_dof)
        rhs = rng.standard_normal(Ns)
        P, PT = pde.linearized_state_precond, pde.adjoint_precond
        for _ in range(2):                    # two steps, two factors
            J = sp.csr_matrix(pde.jac_state(rng.standard_normal(Ns), u))
            F = (J + sp.diags(rng.uniform(0.5, 50.0, Ns))).tocsr()
            P.set_matrix(F)
            PT.set_matrix(F)
            x = np.asarray(P.solve(rhs.reshape(-1, 1))).reshape(-1)
            assert _rel(x, spla.spsolve(F.tocsc(), rhs)) < 1e-10
            p = np.asarray(PT.solve(rhs.reshape(-1, 1))).reshape(-1)
            assert _rel(p, spla.spsolve(F.T.tocsc(), rhs)) < 1e-10

    def test_setup_per_slab_shared_with_adjoint(self):
        """Each set_matrix sets up the N_T blocks once; the transpose shares them."""
        spy = _SpyBackend()
        pde = self._pde(spatial_precond=spy)
        rng = np.random.default_rng(4)
        Ns = pde.num_state_dof
        u = rng.standard_normal(pde.num_control_dof)
        P, PT = pde.linearized_state_precond, pde.adjoint_precond
        for _ in range(3):                    # 3 "Newton iterations"
            J = sp.csr_matrix(pde.jac_state(rng.standard_normal(Ns), u))
            P.set_matrix(J)
            PT.set_matrix(J)
        assert spy.n_set == 3 * self.N_T


class TestReducedGradientFD:
    def test_fd(self):
        n, K, m, M, coords = _fem()
        td = TDPDENonlinear(M, _slab("semilinear", n, K, m, M),
                            initial=np.zeros(n), free_coords=coords)
        pde, layout = td.discretize(SemiImplicitEuler(6, 1.0),
                                    install_as="solver",
                                    spatial_default_solver="direct")
        obj = TimeHomoQuadObjective(
            layout, state_hess=M, control_hess=M,
            state_target=lambda x, t: np.sin(np.pi * x[:, 0]) * np.sin(np.pi * x[:, 1]),
            state_weight=1.0, control_weight=1e-2,
            state_hess_lump=m, control_hess_lump=m)
        prob = OCProblem(pde=pde, obj=obj)
        rf = ReducedObjectivePDENonlinear(prob)
        rng = np.random.default_rng(0)
        u0 = 0.1 * rng.standard_normal(pde.num_control_dof)
        d = rng.standard_normal(u0.shape[0])
        d /= np.linalg.norm(d, np.inf)
        g, _, _ = rf.grad(u0)
        eps = 1e-6
        fd = (rf.phi(u0 + eps * d) - rf.phi(u0 - eps * d)) / (2 * eps)
        assert abs(fd - float(g @ d)) / max(abs(float(g @ d)), 1e-14) < 1e-5


class TestConvergenceAndAgreement:
    T = 1.0
    ALPHA = 1e-2

    def _problem(self, scheme, n_t):
        n, K, m, M, coords = _fem()
        td = TDPDENonlinear(M, _slab("semilinear", n, K, m, M),
                            initial=np.zeros(n), free_coords=coords)
        pde, layout = td.discretize(scheme, install_as="both",
                                    spatial_default_solver="direct")
        obj = TimeHomoQuadObjective(
            layout, state_hess=M, control_hess=M,
            state_target=lambda x, t: np.sin(np.pi * x[:, 0]) * np.sin(np.pi * x[:, 1]),
            state_weight=1.0, control_weight=self.ALPHA,
            state_hess_lump=m, control_hess_lump=m)
        return OCProblem(pde=pde, obj=obj), pde

    def _solve_newton(self, prob, pde):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sol = NewtonNonlinear(problem=prob, atol=1e-8, rtol=1e-8,
                                  linear_solver="gmres").solve()
        Ns, Nu = pde.num_state_dof, pde.num_control_dof
        return sol[Ns:Ns + Nu]

    def test_newton_converges_and_ncg_matches(self):
        prob, pde = self._problem(SemiImplicitEuler(6, self.T), 6)
        u_newton = self._solve_newton(prob, pde)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sol = NCG(problem=prob, atol=1e-7, max_iter=300).solve()
        Ns, Nu = pde.num_state_dof, pde.num_control_dof
        u_ncg = sol[Ns:Ns + Nu]
        assert _rel(u_ncg, u_newton) < 1e-4

    def test_imex_vs_be_is_first_order(self):
        errs = {}
        for n_t in (8, 16):
            pb, pb_pde = self._problem(BackwardEuler(n_t, self.T), n_t)
            pi, pi_pde = self._problem(SemiImplicitEuler(n_t, self.T), n_t)
            u_be = self._solve_newton(pb, pb_pde)
            u_im = self._solve_newton(pi, pi_pde)
            errs[n_t] = _rel(u_im, u_be)
        # both first-order schemes: the O(tau) gap roughly halves with tau.
        assert errs[8] < 5e-3
        assert errs[16] < 0.65 * errs[8]


class TestValidationAndScheme:
    def test_requires_linear_split(self):
        n, K, m, M, _ = _fem()
        # folded slab (no lhs_mat) -> IMEX cannot separate K.
        folded = PDENonlinear(
            num_state_dof=n,
            residual=lambda y, u: K @ y + m * (y**3) - M @ u,
            jac_state=lambda y, u: (K + sp.diags(3.0 * m * y**2)).tocsr(),
            jac_control=lambda y, u: [-M],
            control_block_sizes=[n], state_lump_diag=m, control_lump_diags=[m],
            control_mass_mat=[M])
        td = TDPDENonlinear(M, folded, initial=np.zeros(n))
        with pytest.raises(ValueError, match="linear state operator"):
            td.discretize(SemiImplicitEuler(4, 1.0),
                          spatial_default_solver="direct")

    def test_subclass_of_backward_euler(self):
        assert issubclass(SemiImplicitEuler, BackwardEuler)
        # An unknown scheme is rejected.
        n, K, m, M, _ = _fem()
        td = TDPDENonlinear(M, _slab("semilinear", n, K, m, M),
                            initial=np.zeros(n))

        class _Bogus:
            n_t = 4
            t_final = 1.0
        with pytest.raises(NotImplementedError):
            td.discretize(_Bogus(), spatial_default_solver="direct")
