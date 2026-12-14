"""Tests for ``TDPDENonlinear`` (spacetime lowering to the stacked
``PDENonlinear``).

- TestAgreementWithHandRolled: the lowered stacked residual / Jacobians /
  contracted Hessians / Grams reproduce the hand-rolled construction
  (semilinear and bilinear).
- TestFiniteDifferenceK2: FD checks on a two-block slab that is nonlinear in
  the state and both controls (``e = K y + m y^3 + m (y u1) + m u2^2 - f``);
  pins the block ordering and the block-major <-> slab-major permutation
  conjugations.
- TestSolverClosures: marching ``state_solve`` vs the stacked damped Newton;
  forward/adjoint substitution closures vs sparse solves (non-symmetric slab
  Jacobian); hook kwarg forwarding and its positional fallback.
- TestSourceAndGrams: fold-convention degenerate match with ``TDPDELinear``
  (nonzero y0 and source); source-in-slab vs ``rhs_vec`` equivalence;
  ``control_time_weights``; per-slab Grams; validation errors.
- TestFailureErgonomics: slab-indexed warnings / errors.
"""

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ocpde.fem.utils.unit_square_tri_mesh_p1 import UnitSquareTriMeshP1
from ocpde.problems import (
    OCProblem, PDENonlinear, ControlConstraint,
)
from ocpde.solvers.kkt_hilbert import KKTStopCrit
from ocpde.solvers.linesearch import NCG
from ocpde.solvers.minres_nonlinear import NewtonNonlinear
from ocpde.solvers.ssn_nonlinear import SSNNonlinear
from ocpde.spacetime import (
    BackwardEuler, TDPDELinear, TDPDENonlinear,
    TimeHomoQuadObjective,
)


def _sin_mode(x):
    return np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])


def _mat_close(A, B, rtol=1e-12):
    A = sp.csr_matrix(A)
    B = sp.csr_matrix(B)
    d = abs(A - B)
    scale = max(abs(A).max(), abs(B).max(), 1e-300)
    return d.nnz == 0 or d.max() <= rtol * scale


def _fem_data(level):
    fem = UnitSquareTriMeshP1(discret_level=level)
    K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
    m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
    M_lump = sp.diags(m, format="csr")
    free_coords = fem.node[fem.free_dof, :]
    return K, m, M_lump, free_coords


class TestAgreementWithHandRolled:
    LEVEL = 3
    N_T = 5
    T_FINAL = 1.0

    @classmethod
    def _data(cls):
        K, m, M_lump, coords = _fem_data(cls.LEVEL)
        load = lambda t: m * (1.0 + t) * np.asarray(
            _sin_mode(coords)).reshape(-1)
        y0 = np.asarray(_sin_mode(coords)).reshape(-1)
        scheme = BackwardEuler(n_t=cls.N_T, t_final=cls.T_FINAL)
        return K, m, M_lump, coords, load, y0, scheme

    @classmethod
    def _hand_rolled_stacked(cls, K, m, M_lump, coords, load, y0, scheme,
                             kind):
        tdpde_lin = TDPDELinear(
            lhs_mat_1=M_lump, lhs_mat_0=K, control_ops=[M_lump],
            rhs_vec=load, initial=y0, free_coords=coords)
        pde_lin, layout = tdpde_lin.discretize(scheme)
        K_st = sp.csr_matrix(pde_lin.lhs_mat)
        M_st = sp.csr_matrix(pde_lin.control_op_stacked)
        rhs_st = np.asarray(pde_lin.rhs_vec).reshape(-1)
        m_st = np.asarray(pde_lin.state_lump_diag).reshape(-1)
        R_st = pde_lin.mass_mat_control_space[0]
        ctrl_lump = pde_lin.control_lump_diags[0]
        N_st = layout.num_state_dof
        if kind == "semilinear":
            pde = PDENonlinear(
                num_state_dof=N_st,
                residual=lambda y, u: K_st @ y + m_st * (y**3) - M_st @ u - rhs_st,
                jac_state=lambda y, u: (K_st + sp.diags(3.0 * m_st * y**2)).tocsr(),
                jac_control=lambda y, u: [-M_st],
                control_block_sizes=[N_st], state_lump_diag=m_st,
                control_lump_diags=[ctrl_lump], control_mass_mat=[R_st],
                hess_state_state=lambda y, u, p: sp.diags(
                    6.0 * m_st * y * p).tocsr(),
                hess_state_state_lump=lambda y, u, p: 6.0 * m_st * y * p)
        else:
            pde = PDENonlinear(
                num_state_dof=N_st,
                residual=lambda y, u: K_st @ y + m_st * (y * u) - rhs_st,
                jac_state=lambda y, u: (K_st + sp.diags(m_st * u)).tocsr(),
                jac_control=lambda y, u: [sp.diags(m_st * y).tocsr()],
                control_block_sizes=[N_st], state_lump_diag=m_st,
                control_lump_diags=[ctrl_lump], control_mass_mat=[R_st],
                hess_state_control=lambda y, u, p: sp.diags(m_st * p).tocsr(),
                hess_state_control_lump=lambda y, u, p: m_st * p)
        return pde, layout

    @classmethod
    def _spacetime_stacked(cls, K, m, M_lump, coords, load, y0, scheme, kind):
        n = m.shape[0]
        if kind == "semilinear":
            spatial = PDENonlinear(
                num_state_dof=n,
                residual=lambda y, u: K @ y + m * (y**3) - M_lump @ u,
                jac_state=lambda y, u: (K + sp.diags(3.0 * m * y**2)).tocsr(),
                jac_control=lambda y, u: [-M_lump],
                control_block_sizes=[n], state_lump_diag=m,
                control_lump_diags=[m], control_mass_mat=[M_lump],
                hess_state_state=lambda y, u, p: sp.diags(6.0 * m * y * p).tocsr(),
                hess_state_state_lump=lambda y, u, p: 6.0 * m * y * p)
        else:
            spatial = PDENonlinear(
                num_state_dof=n,
                residual=lambda y, u: K @ y + m * (y * u),
                jac_state=lambda y, u: (K + sp.diags(m * u)).tocsr(),
                jac_control=lambda y, u: [sp.diags(m * y).tocsr()],
                control_block_sizes=[n], state_lump_diag=m,
                control_lump_diags=[m], control_mass_mat=[M_lump],
                hess_state_control=lambda y, u, p: sp.diags(m * p).tocsr(),
                hess_state_control_lump=lambda y, u, p: m * p)
        tdpde = TDPDENonlinear(
            M_lump, spatial, rhs_vec=load, initial=y0, free_coords=coords)
        return tdpde.discretize(scheme)

    @pytest.mark.parametrize("kind", ["semilinear", "bilinear"])
    def test_agreement(self, kind):
        K, m, M_lump, coords, load, y0, scheme = self._data()
        ref, layout_ref = self._hand_rolled_stacked(
            K, m, M_lump, coords, load, y0, scheme, kind)
        new, layout = self._spacetime_stacked(
            K, m, M_lump, coords, load, y0, scheme, kind)

        assert new.num_state_dof == ref.num_state_dof
        assert new.control_block_sizes == ref.control_block_sizes
        np.testing.assert_allclose(new.state_lump_diag, ref.state_lump_diag)
        np.testing.assert_allclose(
            new.control_lump_diags[0], ref.control_lump_diags[0])
        assert _mat_close(new.mass_mat_control_space[0],
                          ref.mass_mat_control_space[0])
        assert layout.num_state_dof == layout_ref.num_state_dof
        np.testing.assert_allclose(layout.time_grid, layout_ref.time_grid)

        rng = np.random.default_rng(0)
        N_st = ref.num_state_dof
        for _ in range(3):
            y = rng.standard_normal(N_st)
            u = rng.standard_normal(ref.num_control_dof)
            p = rng.standard_normal(N_st)
            np.testing.assert_allclose(
                new.residual(y, u), ref.residual(y, u), rtol=1e-12, atol=1e-14)
            assert _mat_close(new.jac_state(y, u), ref.jac_state(y, u))
            assert _mat_close(new.jac_control_stacked(y, u),
                              ref.jac_control_stacked(y, u))
            H_new = new.lagrangian_hess_blocks(y, u, p)
            H_ref = ref.lagrangian_hess_blocks(y, u, p)
            for A, B in zip(H_new, H_ref):
                assert _mat_close(A, B)
            L_new = new.lagrangian_hess_lumps(y, u, p)
            L_ref = ref.lagrangian_hess_lumps(y, u, p)
            for a, b in zip(L_new, L_ref):
                if b is None:
                    assert a is None
                else:
                    np.testing.assert_allclose(a, b, rtol=1e-12)


class TestFiniteDifferenceK2:
    LEVEL = 3
    N_T = 4
    T_FINAL = 1.0

    @classmethod
    def _stacked(cls):
        K, m, M_lump, coords = _fem_data(cls.LEVEL)
        n = m.shape[0]
        f_vec = m * np.asarray(_sin_mode(coords)).reshape(-1)

        def _split(u):
            return u[:n], u[n:]

        def residual(y, u):
            u1, u2 = _split(u)
            return K @ y + m * (y**3) + m * (y * u1) + m * (u2**2) - f_vec

        def jac_state(y, u):
            u1, _ = _split(u)
            return (K + sp.diags(m * (3.0 * y**2 + u1))).tocsr()

        def jac_control(y, u):
            _, u2 = _split(u)
            return [sp.diags(m * y).tocsr(), sp.diags(2.0 * m * u2).tocsr()]

        def hess_yy(y, u, p):
            return sp.diags(6.0 * m * y * p).tocsr()

        def hess_yu(y, u, p):
            return sp.hstack(
                [sp.diags(m * p), sp.csr_matrix((n, n))], format="csr")

        def hess_uu(y, u, p):
            zero = sp.csr_matrix((n, n))
            return sp.bmat(
                [[zero, None], [None, sp.diags(2.0 * m * p)]], format="csr")

        spatial = PDENonlinear(
            num_state_dof=n,
            residual=residual, jac_state=jac_state, jac_control=jac_control,
            control_block_sizes=[n, n], state_lump_diag=m,
            control_lump_diags=[m, m], control_mass_mat=[M_lump, M_lump],
            hess_state_state=hess_yy, hess_state_control=hess_yu,
            hess_control_control=hess_uu)
        tdpde = TDPDENonlinear(M_lump, spatial)
        scheme = BackwardEuler(n_t=cls.N_T, t_final=cls.T_FINAL)
        return tdpde.discretize(scheme)

    def test_fd(self):
        pde, layout = self._stacked()
        rng = np.random.default_rng(1)
        N_y, N_u = pde.num_state_dof, pde.num_control_dof
        assert pde.control_block_sizes == (N_y, N_y)
        y = 0.5 * rng.standard_normal(N_y)
        u = 0.5 * rng.standard_normal(N_u)
        p = rng.standard_normal(N_y)
        dy = rng.standard_normal(N_y)
        du = rng.standard_normal(N_u)
        h = 1e-4

        def rel(a, b):
            return np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-14)

        # First derivatives of the stacked residual.
        fd_y = (pde.residual(y + h * dy, u) - pde.residual(y - h * dy, u)) / (2 * h)
        assert rel(fd_y, pde.jac_state(y, u) @ dy) < 1e-6
        fd_u = (pde.residual(y, u + h * du) - pde.residual(y, u - h * du)) / (2 * h)
        assert rel(fd_u, pde.jac_control_stacked(y, u) @ du) < 1e-6

        # Adjoint-contracted second derivatives (L(y,u) = p^T e(y,u)):
        # grad_y L = e_y^T p, grad_u L = e_u^T p.
        H_yy, H_yu, H_uu = pde.lagrangian_hess_blocks(y, u, p)

        def grad_y(yv, uv):
            return sp.csr_matrix(pde.jac_state(yv, uv)).T @ p

        fd_yy = (grad_y(y + h * dy, u) - grad_y(y - h * dy, u)) / (2 * h)
        assert rel(fd_yy, H_yy @ dy) < 1e-6
        fd_yu = (grad_y(y, u + h * du) - grad_y(y, u - h * du)) / (2 * h)
        assert rel(fd_yu, H_yu @ du) < 1e-6
        fd_uu = (pde.apply_jac_control_T(y, u + h * du, p)
                 - pde.apply_jac_control_T(y, u - h * du, p)) / (2 * h)
        assert rel(fd_uu, H_uu @ du) < 1e-6


class TestSolverClosures:
    LEVEL = 3
    N_T = 6
    T_FINAL = 1.0

    @classmethod
    def _semilinear_spatial(cls, K, m, M_lump, nonsym=False):
        n = m.shape[0]
        C = 0.05 * sp.diags(m[:-1], 1, shape=(n, n), format="csr") \
            if nonsym else sp.csr_matrix((n, n))
        A = (K + C).tocsr()
        return PDENonlinear(
            num_state_dof=n,
            residual=lambda y, u: A @ y + m * (y**3) - M_lump @ u,
            jac_state=lambda y, u: (A + sp.diags(3.0 * m * y**2)).tocsr(),
            jac_control=lambda y, u: [-M_lump],
            control_block_sizes=[n], state_lump_diag=m,
            control_lump_diags=[m], control_mass_mat=[M_lump],
            hess_state_state=lambda y, u, p: sp.diags(6.0 * m * y * p).tocsr())

    @classmethod
    def _build(cls, install_as, nonsym=False, **disc_kwargs):
        K, m, M_lump, coords = _fem_data(cls.LEVEL)
        load = lambda t: m * (1.0 + t) * np.asarray(
            _sin_mode(coords)).reshape(-1)
        y0 = np.asarray(_sin_mode(coords)).reshape(-1)
        spatial = cls._semilinear_spatial(K, m, M_lump, nonsym=nonsym)
        tdpde = TDPDENonlinear(
            M_lump, spatial, rhs_vec=load, initial=y0, free_coords=coords)
        scheme = BackwardEuler(n_t=cls.N_T, t_final=cls.T_FINAL)
        pde, layout = tdpde.discretize(
            scheme, install_as=install_as, **disc_kwargs)
        return pde, layout

    def test_marching_matches_stacked_newton(self):
        pde_march, layout = self._build(
            "solver", spatial_default_solver="direct")
        pde_stacked, _ = self._build("solver", default_solver="direct")
        assert pde_march.state_solver is not None
        assert pde_stacked.state_solver is None     # no backend -> no closures

        rng = np.random.default_rng(2)
        u = 0.3 * rng.standard_normal(pde_march.num_control_dof)
        y_march = pde_march.state_solve(u)
        y_stacked = pde_stacked.state_solve(u)
        assert np.linalg.norm(y_march - y_stacked, np.inf) < 1e-8
        assert np.linalg.norm(pde_march.residual(y_march, u)) <= 1e-10

    def test_substitution_closures_nonsymmetric(self):
        pde, _ = self._build("solver", nonsym=True,
                             spatial_default_solver="direct")
        rng = np.random.default_rng(3)
        N = pde.num_state_dof
        y = 0.3 * rng.standard_normal(N)
        u = 0.3 * rng.standard_normal(pde.num_control_dof)
        rhs = rng.standard_normal(N)
        E_y = sp.csr_matrix(pde.jac_state(y, u))
        asym = abs(E_y - E_y.T)
        assert asym.nnz and asym.max() > 1e-8

        delta = pde.linearized_state_solve(y, u, rhs)
        ref = spla.spsolve(E_y.tocsc(), rhs)
        assert np.linalg.norm(delta - ref) / np.linalg.norm(ref) < 1e-8

        pad = pde.adjoint_solve(y, u, rhs)
        ref_T = spla.spsolve(E_y.T.tocsc(), rhs)
        assert np.linalg.norm(pad - ref_T) / np.linalg.norm(ref_T) < 1e-8

    def test_adjoint_precond_direct_transposes_nonsymmetric(self):
        # A direct spatial backend is an exact per-block solve, so the
        # transpose block-bidiagonal sweep must factor D^T: with a
        # non-symmetric e_y a forward factor would apply D^{-1} != D^{-T}.
        pde, _ = self._build("precond", nonsym=True,
                             spatial_default_solver="direct")
        assert pde.state_solver is None            # precond role only
        rng = np.random.default_rng(4)
        N = pde.num_state_dof
        y = 0.3 * rng.standard_normal(N)
        u = 0.3 * rng.standard_normal(pde.num_control_dof)
        rhs = rng.standard_normal(N)
        E_y = sp.csr_matrix(pde.jac_state(y, u))

        pde.linearized_state_precond.set_matrix(E_y)
        fwd = np.asarray(pde.linearized_state_precond.solve(rhs)).reshape(-1)
        ref = spla.spsolve(E_y.tocsc(), rhs)
        assert np.linalg.norm(fwd - ref) / np.linalg.norm(ref) < 1e-9

        # set_matrix receives the forward matrix also for the transpose role.
        pde.adjoint_precond.set_matrix(E_y)
        adj = np.asarray(pde.adjoint_precond.solve(rhs)).reshape(-1)
        ref_T = spla.spsolve(E_y.T.tocsc(), rhs)
        assert np.linalg.norm(adj - ref_T) / np.linalg.norm(ref_T) < 1e-9

    def test_install_both_direct_wires_closures_and_preconds(self):
        pde, _ = self._build("both", nonsym=True,
                             spatial_default_solver="direct")
        assert pde.state_solver is not None
        assert pde.linearized_state_precond is not None
        assert pde.adjoint_precond is not None
        rng = np.random.default_rng(5)
        N = pde.num_state_dof
        y = 0.3 * rng.standard_normal(N)
        u = 0.3 * rng.standard_normal(pde.num_control_dof)
        rhs = rng.standard_normal(N)
        E_y = sp.csr_matrix(pde.jac_state(y, u))
        ref_T = spla.spsolve(E_y.T.tocsc(), rhs)

        # Exact adjoint closure and exact direct adjoint precond agree.
        pad = pde.adjoint_solve(y, u, rhs)
        assert np.linalg.norm(pad - ref_T) / np.linalg.norm(ref_T) < 1e-9
        pde.adjoint_precond.set_matrix(E_y)
        adj = np.asarray(pde.adjoint_precond.solve(rhs)).reshape(-1)
        assert np.linalg.norm(adj - ref_T) / np.linalg.norm(ref_T) < 1e-9

        # Marching state solve through the "both" wiring.
        y_sol = pde.state_solve(u)
        assert np.linalg.norm(pde.residual(y_sol, u)) <= 1e-10

    def test_hook_kwarg_forwarding_and_legacy(self):
        # Recording hook that accepts the forwardable kwargs.
        seen = {}

        def recording_hook(u, y0=None, tol=None, max_iter=None):
            seen.update(y0=y0, tol=tol, max_iter=max_iter)
            return np.zeros(4)

        pde = PDENonlinear(
            num_state_dof=4,
            residual=lambda y, u: y - u,
            jac_state=lambda y, u: sp.identity(4, format="csr"),
            jac_control=lambda y, u: [-sp.identity(4, format="csr")],
            control_block_sizes=[4], state_lump_diag=np.ones(4),
            control_lump_diags=[np.ones(4)],
            control_mass_mat=[sp.identity(4, format="csr")],
            state_solver=recording_hook)
        warm = np.arange(4.0)
        pde.state_solve(np.ones(4), y0=warm, tol=1e-8, max_iter=7)
        assert seen["tol"] == 1e-8 and seen["max_iter"] == 7
        np.testing.assert_allclose(seen["y0"], warm)

        # (u) -> y hook: positional call, no kwargs.
        calls = []

        def legacy_hook(u):
            calls.append(u.copy())
            return np.zeros(4)

        pde_legacy = PDENonlinear(
            num_state_dof=4,
            residual=lambda y, u: y - u,
            jac_state=lambda y, u: sp.identity(4, format="csr"),
            jac_control=lambda y, u: [-sp.identity(4, format="csr")],
            control_block_sizes=[4], state_lump_diag=np.ones(4),
            control_lump_diags=[np.ones(4)],
            control_mass_mat=[sp.identity(4, format="csr")],
            state_solver=legacy_hook)
        assert pde_legacy._state_solver_fwd_kwargs == ()
        pde_legacy.state_solve(np.ones(4), y0=warm, tol=1e-8)
        assert len(calls) == 1

        # Positional-only parameters named y0/tol/max_iter cannot receive
        # keyword arguments: forwarding must fall back to the positional call
        # instead of raising TypeError.
        seen_pos = []

        def pos_only_hook(u, y0=None, /):
            seen_pos.append(y0)
            return np.zeros(4)

        pde_pos = PDENonlinear(
            num_state_dof=4,
            residual=lambda y, u: y - u,
            jac_state=lambda y, u: sp.identity(4, format="csr"),
            jac_control=lambda y, u: [-sp.identity(4, format="csr")],
            control_block_sizes=[4], state_lump_diag=np.ones(4),
            control_lump_diags=[np.ones(4)],
            control_mass_mat=[sp.identity(4, format="csr")],
            state_solver=pos_only_hook)
        assert pde_pos._state_solver_fwd_kwargs == ()
        pde_pos.state_solve(np.ones(4), y0=warm, tol=1e-8)
        assert seen_pos == [None]                  # y0 not forwarded


class TestSourceAndGrams:
    LEVEL = 3
    N_T = 4
    T_FINAL = 1.0

    @classmethod
    def _data(cls):
        K, m, M_lump, coords = _fem_data(cls.LEVEL)
        load = lambda t: m * (1.0 + t) * np.asarray(
            _sin_mode(coords)).reshape(-1)
        y0 = 0.7 * np.asarray(_sin_mode(coords)).reshape(-1)   # nonzero y0
        scheme = BackwardEuler(n_t=cls.N_T, t_final=cls.T_FINAL)
        return K, m, M_lump, coords, load, y0, scheme

    @staticmethod
    def _linear_spatial(K, m, M_lump):
        n = m.shape[0]
        return PDENonlinear(
            num_state_dof=n,
            residual=lambda y, u: K @ y - M_lump @ u,
            jac_state=lambda y, u: K,
            jac_control=lambda y, u: [-M_lump],
            control_block_sizes=[n], state_lump_diag=m,
            control_lump_diags=[m], control_mass_mat=[M_lump])

    def test_linear_degenerate_match(self):
        """R == 0 slab with nonzero y0 and source matches ``TDPDELinear``."""
        K, m, M_lump, coords, load, y0, scheme = self._data()
        pde_lin, _ = TDPDELinear(
            lhs_mat_1=M_lump, lhs_mat_0=K, control_ops=[M_lump],
            rhs_vec=load, initial=y0).discretize(scheme)
        K_st = sp.csr_matrix(pde_lin.lhs_mat)
        M_st = sp.csr_matrix(pde_lin.control_op_stacked)
        rhs_st = np.asarray(pde_lin.rhs_vec).reshape(-1)

        pde_nl, _ = TDPDENonlinear(
            M_lump, self._linear_spatial(K, m, M_lump),
            rhs_vec=load, initial=y0).discretize(scheme)
        rng = np.random.default_rng(4)
        y = rng.standard_normal(pde_nl.num_state_dof)
        u = rng.standard_normal(pde_nl.num_control_dof)
        np.testing.assert_allclose(
            pde_nl.residual(y, u), K_st @ y - M_st @ u - rhs_st,
            rtol=1e-12, atol=1e-13)
        assert _mat_close(pde_nl.jac_state(y, u), K_st)

    def test_source_convention_equivalence(self):
        """Source folded into the slab residuals equals ``rhs_vec=load``."""
        K, m, M_lump, coords, load, y0, scheme = self._data()
        n = m.shape[0]

        def spatial_with_source(t):
            f_t = load(t)
            return PDENonlinear(
                num_state_dof=n,
                residual=lambda y, u: K @ y + m * (y**3) - M_lump @ u - f_t,
                jac_state=lambda y, u: (K + sp.diags(3.0 * m * y**2)).tocsr(),
                jac_control=lambda y, u: [-M_lump],
                control_block_sizes=[n], state_lump_diag=m,
                control_lump_diags=[m], control_mass_mat=[M_lump])

        spatial_free = PDENonlinear(
            num_state_dof=n,
            residual=lambda y, u: K @ y + m * (y**3) - M_lump @ u,
            jac_state=lambda y, u: (K + sp.diags(3.0 * m * y**2)).tocsr(),
            jac_control=lambda y, u: [-M_lump],
            control_block_sizes=[n], state_lump_diag=m,
            control_lump_diags=[m], control_mass_mat=[M_lump])

        pde_a, _ = TDPDENonlinear(
            M_lump, spatial_with_source, rhs_vec=None, initial=y0,
        ).discretize(scheme, spatial_default_solver="direct")
        pde_b, _ = TDPDENonlinear(
            M_lump, spatial_free, rhs_vec=load, initial=y0,
        ).discretize(scheme, spatial_default_solver="direct")

        rng = np.random.default_rng(5)
        y = rng.standard_normal(pde_a.num_state_dof)
        u = 0.3 * rng.standard_normal(pde_a.num_control_dof)
        np.testing.assert_allclose(
            pde_a.residual(y, u), pde_b.residual(y, u),
            rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(
            pde_a.state_solve(u), pde_b.state_solve(u),
            rtol=1e-10, atol=1e-12)

    def test_control_time_weights(self):
        K, m, M_lump, coords, load, y0, scheme = self._data()
        tau = scheme.tau
        pde, _ = TDPDENonlinear(
            M_lump, self._linear_spatial(K, m, M_lump),
            control_time_weights=[scheme.time_quadrature_weights()],
        ).discretize(scheme)
        ref = sp.kron(tau * sp.identity(self.N_T), M_lump, format="csr")
        assert _mat_close(pde.mass_mat_control_space[0], ref)
        np.testing.assert_allclose(
            pde.control_lump_diags[0], tau * np.tile(m, self.N_T))

    def test_per_slab_grams(self):
        """Time-varying Grams of a callable spec stack as blkdiag_n[R(t_n)]."""
        K, m, M_lump, coords, load, y0, scheme = self._data()
        n = m.shape[0]

        def spatial(t):
            return PDENonlinear(
                num_state_dof=n,
                residual=lambda y, u: K @ y - M_lump @ u,
                jac_state=lambda y, u: K,
                jac_control=lambda y, u: [-M_lump],
                control_block_sizes=[n], state_lump_diag=m,
                control_lump_diags=[(1.0 + t) * m],
                control_mass_mat=[((1.0 + t) * M_lump).tocsr()])

        pde, _ = TDPDENonlinear(M_lump, spatial).discretize(scheme)
        ref = sp.block_diag(
            [(1.0 + t) * M_lump for t in scheme.time_grid], format="csr")
        assert _mat_close(pde.mass_mat_control_space[0], ref)
        ref_lump = np.concatenate(
            [(1.0 + t) * m for t in scheme.time_grid])
        np.testing.assert_allclose(pde.control_lump_diags[0], ref_lump)

    def test_validation_errors(self):
        K, m, M_lump, coords, load, y0, scheme = self._data()
        n = m.shape[0]
        spatial = self._linear_spatial(K, m, M_lump)

        # Wrong-length sequence spec.
        with pytest.raises(ValueError, match="n_t"):
            TDPDENonlinear(
                M_lump, [spatial] * (self.N_T - 1)).discretize(scheme)

        # Differing state_lump_diag across slabs -> error naming the override.
        def spatial_varying_lump(t):
            return PDENonlinear(
                num_state_dof=n,
                residual=lambda y, u: K @ y - M_lump @ u,
                jac_state=lambda y, u: K,
                jac_control=lambda y, u: [-M_lump],
                control_block_sizes=[n], state_lump_diag=(1.0 + t) * m,
                control_lump_diags=[m], control_mass_mat=[M_lump])

        with pytest.raises(ValueError, match="state_mass_lump"):
            TDPDENonlinear(
                M_lump, spatial_varying_lump).discretize(scheme)
        # ... unless the override is passed explicitly.
        pde, _ = TDPDENonlinear(
            M_lump, spatial_varying_lump, state_mass_lump=m,
        ).discretize(scheme)
        np.testing.assert_allclose(pde.state_lump_diag, np.tile(m, self.N_T))

        # spatial_precond and spatial_default_solver are mutually exclusive.
        with pytest.raises(ValueError, match="not both"):
            TDPDENonlinear(M_lump, spatial).discretize(
                scheme, spatial_precond=object(),
                spatial_default_solver="direct")


class TestFailureErgonomics:
    LEVEL = 3
    N_T = 3
    T_FINAL = 1.0

    def test_marching_nonconvergence_names_slab(self):
        K, m, M_lump, coords = _fem_data(self.LEVEL)
        n = m.shape[0]
        spatial = PDENonlinear(
            num_state_dof=n,
            residual=lambda y, u: K @ y + m * (y**3) - M_lump @ u,
            jac_state=lambda y, u: (K + sp.diags(3.0 * m * y**2)).tocsr(),
            jac_control=lambda y, u: [-M_lump],
            control_block_sizes=[n], state_lump_diag=m,
            control_lump_diags=[m], control_mass_mat=[M_lump])
        pde, _ = TDPDENonlinear(M_lump, spatial).discretize(
            BackwardEuler(n_t=self.N_T, t_final=self.T_FINAL),
            install_as="solver", spatial_default_solver="direct")
        u = 5.0 * np.ones(pde.num_control_dof)   # strong forcing, 1 iter short
        with pytest.warns(RuntimeWarning, match="slab"):
            pde.state_solve(u, tol=1e-14, max_iter=1)

    def test_singular_block_names_slab(self):
        K, m, M_lump, coords = _fem_data(self.LEVEL)
        n = m.shape[0]
        tau = self.T_FINAL / self.N_T
        # Spatial e_y = -M1/tau makes the slab diagonal D = M1/tau + e_y = 0.
        singular = PDENonlinear(
            num_state_dof=n,
            residual=lambda y, u: -(1.0 / tau) * (m * y) - M_lump @ u,
            jac_state=lambda y, u: (-(1.0 / tau) * M_lump).tocsr(),
            jac_control=lambda y, u: [-M_lump],
            control_block_sizes=[n], state_lump_diag=m,
            control_lump_diags=[m], control_mass_mat=[M_lump])
        pde, _ = TDPDENonlinear(M_lump, singular).discretize(
            BackwardEuler(n_t=self.N_T, t_final=self.T_FINAL),
            install_as="solver", spatial_default_solver="direct")
        y = np.zeros(pde.num_state_dof)
        u = np.ones(pde.num_control_dof)
        rhs = np.ones(pde.num_state_dof)
        # UMFPACK only warns on a singular factor; force the SuperLU backend,
        # which raises, to exercise the slab-context re-raise deterministically.
        spla.use_solver(useUmfpack=False)
        try:
            with pytest.raises(RuntimeError, match="slab 0"):
                pde.linearized_state_solve(y, u, rhs)
        finally:
            spla.use_solver(useUmfpack=True)


class TestEndToEnd:
    """SSN on the semilinear parabolic benchmark; Newton smoke on the bilinear
    problem; NCG smoke."""

    ALPHA = 1e-2
    UPPER = 0.7
    LOWER = -1.0e6
    LEVEL = 4
    N_T = 16
    T_FINAL = 1.0

    @classmethod
    def _semilinear_problem(cls, **disc_kwargs):
        K, m, M_lump, coords = _fem_data(cls.LEVEL)
        n = m.shape[0]
        alpha, T, b = cls.ALPHA, cls.T_FINAL, cls.UPPER
        s = _sin_mode
        u_star_fn = lambda x, t: np.minimum(s(x) * (T - t), b)
        f_fn = lambda x, t: 2.0 * np.pi**2 * s(x) + s(x)**3 - u_star_fn(x, t)
        yd_fn = lambda x, t: (s(x) + alpha * s(x)
                              + 2.0 * np.pi**2 * alpha * s(x) * (T - t)
                              + 3.0 * alpha * s(x)**3 * (T - t))
        y0_vec = s(coords).reshape(-1)
        load = lambda t: m * np.asarray(f_fn(coords, t)).reshape(-1)

        spatial = PDENonlinear(
            num_state_dof=n,
            residual=lambda y, u: K @ y + m * (y**3) - M_lump @ u,
            jac_state=lambda y, u: (K + sp.diags(3.0 * m * y**2)).tocsr(),
            jac_control=lambda y, u: [-M_lump],
            control_block_sizes=[n], state_lump_diag=m,
            control_lump_diags=[m], control_mass_mat=[M_lump],
            hess_state_state=lambda y, u, p: sp.diags(6.0 * m * y * p).tocsr())
        tdpde = TDPDENonlinear(
            M_lump, spatial, rhs_vec=load, initial=y0_vec, free_coords=coords)
        scheme = BackwardEuler(n_t=cls.N_T, t_final=T)
        pde, layout = tdpde.discretize(scheme, **disc_kwargs)
        obj = TimeHomoQuadObjective(
            layout, state_hess=M_lump, control_hess=M_lump, state_target=yd_fn,
            state_weight=1.0, control_weight=alpha, state_hess_lump=m,
            control_hess_lump=m)
        M_st = sp.block_diag([M_lump] * cls.N_T, format="csr")
        u_star = layout.nodal_interpolation(u_star_fn)
        y_star = layout.nodal_interpolation(lambda x, t: s(x))
        return pde, obj, layout, M_st, u_star, y_star

    def test_ssn_semilinear(self):
        pde, obj, layout, M_st, u_star, y_star = self._semilinear_problem(
            default_solver="direct")
        N_st = pde.num_state_dof
        constraint = ControlConstraint(
            lower_bounds=[np.full((N_st,), self.LOWER)],
            upper_bounds=[np.full((N_st,), self.UPPER)])
        problem = OCProblem(pde=pde, obj=obj,
                            control_constraint=constraint)
        ssn = SSNNonlinear(
            problem=problem, prox_param=max(self.ALPHA, 1e-2), atol=1e-7,
            gmres_sigma=1e-3, linear_solver="direct", clip_control=True,
            max_iter=30, verbose=False)
        sol = ssn.solve()
        y_h, u_h = sol[:N_st], sol[N_st:2 * N_st]
        p_h = sol[2 * N_st:3 * N_st]
        tau = layout.tau

        def L2L2(v):
            return float(np.sqrt(
                tau * (v.reshape(1, -1) @ (M_st @ v.reshape(-1, 1)))[0, 0]))

        assert L2L2(u_h - u_star) / L2L2(u_star) < 5e-2
        assert L2L2(y_h - y_star) / L2L2(y_star) < 5e-2
        assert np.all(u_h <= self.UPPER + 1e-5)

        crit = KKTStopCrit(problem)
        assert crit.evaluate(y_h, u_h, p_h, rtol=1e-4, atol=1e-6).converged

    def test_ncg_reduced_marching(self):
        """NCG through the marching state/adjoint closures."""
        pde, obj, layout, M_st, u_star, y_star = self._semilinear_problem(
            install_as="solver", spatial_default_solver="direct")
        assert pde.state_solver is not None
        assert pde.adjoint_solver is not None
        problem = OCProblem(pde=pde, obj=obj)
        ncg = NCG(problem=problem, max_iter=200, rtol=0.0, atol=1e-6,
                         verbose=False)
        sol = ncg.solve()
        N_st = pde.num_state_dof
        y_h, u_h = sol[:N_st], sol[N_st:2 * N_st]
        tau = layout.tau

        def L2L2(v):
            return float(np.sqrt(
                tau * (v.reshape(1, -1) @ (M_st @ v.reshape(-1, 1)))[0, 0]))

        assert ncg.converged
        # Unconstrained solution: compare only the state (u* here is the
        # clipped constrained one).
        assert L2L2(y_h - y_star) / L2L2(y_star) < 5e-2
        assert np.linalg.norm(pde.residual(y_h, u_h), np.inf) < 1e-8

    def test_newton_bilinear_smoke(self):
        K, m, M_lump, coords = _fem_data(3)
        n = m.shape[0]
        alpha, T = 1e-2, 1.0
        n_t = 8
        s = _sin_mode
        u_star_fn = lambda x, t: -s(x) ** 2 * (T - t)
        f_fn = lambda x, t: 2.0 * np.pi**2 * s(x) + s(x) * u_star_fn(x, t)
        yd_fn = lambda x, t: (
            s(x) * (1.0 + alpha + 2.0 * np.pi**2 * alpha * (T - t))
            + alpha * s(x) * (T - t) * u_star_fn(x, t))
        y0_vec = s(coords).reshape(-1)
        load = lambda t: m * np.asarray(f_fn(coords, t)).reshape(-1)

        spatial = PDENonlinear(
            num_state_dof=n,
            residual=lambda y, u: K @ y + m * (y * u),
            jac_state=lambda y, u: (K + sp.diags(m * u)).tocsr(),
            jac_control=lambda y, u: [sp.diags(m * y).tocsr()],
            control_block_sizes=[n], state_lump_diag=m,
            control_lump_diags=[m], control_mass_mat=[M_lump],
            hess_state_control=lambda y, u, p: sp.diags(m * p).tocsr(),
            hess_state_control_lump=lambda y, u, p: m * p)
        tdpde = TDPDENonlinear(
            M_lump, spatial, rhs_vec=load, initial=y0_vec, free_coords=coords)
        pde, layout = tdpde.discretize(
            BackwardEuler(n_t=n_t, t_final=T), default_solver="direct")
        obj = TimeHomoQuadObjective(
            layout, state_hess=M_lump, control_hess=M_lump, state_target=yd_fn,
            state_weight=1.0, control_weight=alpha, state_hess_lump=m,
            control_hess_lump=m)
        problem = OCProblem(pde=pde, obj=obj)
        newton = NewtonNonlinear(problem=problem, linear_solver="direct",
                                 rtol=1e-6, atol=1e-10, max_iter=30,
                                 verbose=False)
        sol = newton.solve()
        assert newton.converged
        N_st = pde.num_state_dof
        y_h, u_h = sol[:N_st], sol[N_st:2 * N_st]
        u_star = layout.nodal_interpolation(u_star_fn)
        assert (np.linalg.norm(u_h - u_star, np.inf)
                / np.linalg.norm(u_star, np.inf)) < 2e-1
        assert np.linalg.norm(pde.residual(y_h, u_h), np.inf) < 1e-8


class TestBackwardEulerSplitPropagation:
    """A slab-declared split (lhs_mat / control_ops) propagates to the
    stacked PDE (K_st = time coupling + blkdiag(K), M_st = blkdiag(M),
    nonlinear remainder only), matching the collapsed lowering; slabs
    without a split lower to the no-split stacked PDE."""

    LEVEL = 3
    N_T = 4

    @classmethod
    def _lowered(cls, split):
        K, m, M_lump, free_coords = _fem_data(cls.LEVEL)
        n_sp = m.shape[0]
        y0 = _sin_mode(free_coords).reshape(-1)
        load = lambda t: m * (1.0 + t) * y0
        if split:
            slab = PDENonlinear(
                num_state_dof=n_sp,
                residual=lambda y, u: m * (y**3),
                jac_state=lambda y, u: sp.diags(3.0 * m * y**2).tocsr(),
                jac_control=None,
                control_block_sizes=[n_sp], state_lump_diag=m,
                control_lump_diags=[m], control_mass_mat=[M_lump],
                hess_state_state=lambda y, u, p: sp.diags(
                    6.0 * m * y * p).tocsr(),
                lhs_mat=K, control_ops=[M_lump])
        else:
            slab = PDENonlinear(
                num_state_dof=n_sp,
                residual=lambda y, u: K @ y + m * (y**3) - M_lump @ u,
                jac_state=lambda y, u: (K + sp.diags(3.0 * m * y**2)).tocsr(),
                jac_control=lambda y, u: [-M_lump],
                control_block_sizes=[n_sp], state_lump_diag=m,
                control_lump_diags=[m], control_mass_mat=[M_lump],
                hess_state_state=lambda y, u, p: sp.diags(
                    6.0 * m * y * p).tocsr())
        tdpde = TDPDENonlinear(
            M_lump, slab, rhs_vec=load, initial=y0, free_coords=free_coords)
        return tdpde.discretize(BackwardEuler(n_t=cls.N_T, t_final=1.0))

    def test_records_and_equivalence(self):
        pde_s, layout = self._lowered(split=True)
        pde_c, _ = self._lowered(split=False)

        # Records: the split-slab lowering emits the stacked constants; the
        # collapsed-slab lowering emits none.
        assert pde_s.has_linear_part
        assert pde_s.linear_state_op is not None
        assert pde_s.linear_control_ops is not None
        assert pde_s.rhs_vec is not None
        assert pde_s.nonlinear_jac_control_fn is None     # control fully linear
        assert not pde_c.has_linear_part

        N_st = layout.num_state_dof
        rng = np.random.default_rng(5)
        for _ in range(3):
            y = rng.standard_normal(N_st)
            u = rng.standard_normal(N_st)
            p = rng.standard_normal(N_st)
            r_s = pde_s.residual(y, u)
            r_c = pde_c.residual(y, u)
            scale = max(float(np.linalg.norm(r_c, np.inf)), 1e-300)
            assert np.linalg.norm(r_s - r_c, np.inf) <= 1e-12 * scale
            assert _mat_close(pde_s.jac_state(y, u), pde_c.jac_state(y, u))
            assert _mat_close(pde_s.jac_control(y, u)[0],
                              pde_c.jac_control(y, u)[0])
            # Split-aware applies vs the collapsed assembled products.
            ref_y = np.asarray(pde_c.jac_state(y, u).T @ p).reshape(-1)
            ref_u = np.asarray(
                pde_c.jac_control_stacked(y, u).T @ p).reshape(-1)
            scale_y = max(float(np.linalg.norm(ref_y, np.inf)), 1e-300)
            scale_u = max(float(np.linalg.norm(ref_u, np.inf)), 1e-300)
            assert (np.linalg.norm(
                pde_s.apply_jac_state_T(y, u, p) - ref_y, np.inf)
                <= 1e-12 * scale_y)
            assert (np.linalg.norm(
                pde_s.apply_jac_control_T(y, u, p) - ref_u, np.inf)
                <= 1e-12 * scale_u)

    def test_partial_and_mixed_slab_variants(self):
        """State-only / rhs-only / mixed-slab splits match the collapsed reference."""
        K, m, M_lump, free_coords = _fem_data(self.LEVEL)
        n_sp = m.shape[0]
        y0 = _sin_mode(free_coords).reshape(-1)
        load = lambda t: m * (1.0 + t) * y0
        f_sp = 0.5 * m * y0                       # per-slab constant source

        def collapsed_slab():
            return PDENonlinear(
                num_state_dof=n_sp,
                residual=lambda y, u: K @ y + m * (y**3) - M_lump @ u - f_sp,
                jac_state=lambda y, u: (K + sp.diags(3.0 * m * y**2)).tocsr(),
                jac_control=lambda y, u: [-M_lump],
                control_block_sizes=[n_sp], state_lump_diag=m,
                control_lump_diags=[m], control_mass_mat=[M_lump])

        def full_split_slab():
            return PDENonlinear(
                num_state_dof=n_sp,
                residual=lambda y, u: m * (y**3),
                jac_state=lambda y, u: sp.diags(3.0 * m * y**2).tocsr(),
                jac_control=None,
                control_block_sizes=[n_sp], state_lump_diag=m,
                control_lump_diags=[m], control_mass_mat=[M_lump],
                lhs_mat=K, control_ops=[M_lump], rhs_vec=f_sp)

        def state_only_slab():
            return PDENonlinear(
                num_state_dof=n_sp,
                residual=lambda y, u: m * (y**3) - M_lump @ u,
                jac_state=lambda y, u: sp.diags(3.0 * m * y**2).tocsr(),
                jac_control=lambda y, u: [-M_lump],
                control_block_sizes=[n_sp], state_lump_diag=m,
                control_lump_diags=[m], control_mass_mat=[M_lump],
                lhs_mat=K, rhs_vec=f_sp)

        def rhs_only_slab():
            return PDENonlinear(
                num_state_dof=n_sp,
                residual=lambda y, u: K @ y + m * (y**3) - M_lump @ u,
                jac_state=lambda y, u: (K + sp.diags(3.0 * m * y**2)).tocsr(),
                jac_control=lambda y, u: [-M_lump],
                control_block_sizes=[n_sp], state_lump_diag=m,
                control_lump_diags=[m], control_mass_mat=[M_lump],
                rhs_vec=f_sp)

        def lower(spec):
            tdpde = TDPDENonlinear(
                M_lump, spec, rhs_vec=load, initial=y0,
                free_coords=free_coords)
            return tdpde.discretize(BackwardEuler(n_t=self.N_T, t_final=1.0))

        pde_ref, layout = lower(collapsed_slab())
        assert not pde_ref.has_linear_part
        N_st = layout.num_state_dof
        rng = np.random.default_rng(9)
        y = rng.standard_normal(N_st)
        u = rng.standard_normal(N_st)
        p = rng.standard_normal(N_st)
        r_ref = pde_ref.residual(y, u)
        jy_ref = pde_ref.jac_state(y, u)
        ju_ref = pde_ref.jac_control(y, u)[0]
        aty_ref = np.asarray(jy_ref.T @ p).reshape(-1)
        atu_ref = np.asarray(
            pde_ref.jac_control_stacked(y, u).T @ p).reshape(-1)
        r_scale = max(float(np.linalg.norm(r_ref, np.inf)), 1e-300)
        aty_scale = max(float(np.linalg.norm(aty_ref, np.inf)), 1e-300)
        atu_scale = max(float(np.linalg.norm(atu_ref, np.inf)), 1e-300)

        mixed_slabs = [full_split_slab() if nn % 2 == 0 else collapsed_slab()
                       for nn in range(self.N_T)]
        variants = {
            "state_only": lower(state_only_slab())[0],
            "rhs_only": lower(rhs_only_slab())[0],
            "mixed": lower(mixed_slabs)[0],
        }
        for name, pde_v in variants.items():
            assert pde_v.has_linear_part, name
            # The time coupling is always emitted into the stacked K.
            assert pde_v.linear_state_op is not None, name
            assert (np.linalg.norm(pde_v.residual(y, u) - r_ref, np.inf)
                    <= 1e-12 * r_scale), name
            assert _mat_close(pde_v.jac_state(y, u), jy_ref), name
            assert _mat_close(pde_v.jac_control(y, u)[0], ju_ref), name
            assert (np.linalg.norm(
                pde_v.apply_jac_state_T(y, u, p) - aty_ref, np.inf)
                <= 1e-12 * aty_scale), name
            assert (np.linalg.norm(
                pde_v.apply_jac_control_T(y, u, p) - atu_ref, np.inf)
                <= 1e-12 * atu_scale), name
        assert variants["state_only"].linear_control_ops is None
        assert variants["rhs_only"].rhs_vec is not None
        # Mixed: control ops emitted with zero blocks for the collapsed slabs.
        assert variants["mixed"].linear_control_ops is not None
