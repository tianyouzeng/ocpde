"""Tests for the Chebyshev-smoothed geometric multigrid.

Covers the mixin math (exact scaled-Chebyshev error polynomial, per-level
Gershgorin windows), the V-cycle operator properties needed inside MINRES
(symmetry, positive definiteness, convergence for extreme Moreau-Yosida
diagonal shifts), the set_matrix refresh of the spectral windows, and the
end-to-end Moreau-Yosida driver on a Chebyshev-smoothed GMG backend.
"""

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ocpde.fem.utils.unit_square_tri_mesh_p1 import UnitSquareTriMeshP1
from ocpde.preconditioners.multigrid import (
    TriangleP1ChebyshevMultigrid,
    TriangleP1Multigrid,
)
from ocpde.problems import (
    ControlQuadTerm,
    OCProblem,
    PDELinear,
    QuadObjective,
    StateConstraint,
    StateQuadTerm,
)
from ocpde.solvers.moreau_yosida import MoreauYosida


def _build_fem(level):
    fem = UnitSquareTriMeshP1(discret_level=level)
    K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
    m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
    return fem, K, m


def _shifted_factor(fem, K, m, eps, seed=20260721):
    """Moreau-Yosida matched-factor pattern F = K + diag(m/sqrt(eps) * chi)."""
    rng = np.random.default_rng(seed)
    chi = (rng.random(K.shape[0]) < 0.4).astype(np.float64)
    return sp.csr_matrix(K + sp.diags((m / np.sqrt(eps)) * chi))


def _cheb_mg(fem, **kwargs):
    mg = TriangleP1ChebyshevMultigrid(fem.mesh_list, fem.fe_space_list,
                                      **kwargs)
    mg.construct_res_list()
    return mg


class TestChebyshevPolynomial:
    """The smoother realizes the exact scaled-Chebyshev error operator."""

    def test_error_polynomial_matches_scaled_chebyshev(self):
        fem, K, m = _build_fem(3)
        F = _shifted_factor(fem, K, m, eps=1e-6)
        N = F.shape[0]
        mg = _cheb_mg(fem)
        mg.set_matrix(F)

        diag_inv, lmin, lmax = mg.Smoother_list[0]
        d = 0.5 * (lmax + lmin)
        c = 0.5 * (lmax - lmin)
        k = mg.cheby_degree

        eye = np.eye(N)
        C = np.column_stack([
            mg._chebyshev_correction(0, eye[:, [i]]).reshape(-1)
            for i in range(N)
        ])
        E = eye - C @ F.toarray()

        # T_k((d - t)/c) / T_k(d/c) evaluated at D^{-1} F by the Chebyshev
        # three-term recurrence on dense matrices.
        Atil = diag_inv.reshape(-1, 1) * F.toarray()
        X = (d * eye - Atil) / c
        T_prev, T_cur = eye, X.copy()
        t_prev, t_cur = 1.0, d / c
        for _ in range(k - 1):
            T_prev, T_cur = T_cur, 2.0 * X @ T_cur - T_prev
            t_prev, t_cur = t_cur, 2.0 * (d / c) * t_cur - t_prev
        P_expected = T_cur / t_cur

        scale = np.max(np.abs(P_expected))
        assert np.max(np.abs(E - P_expected)) <= 1e-10 * scale

    def test_gershgorin_window_bounds_spectrum(self):
        fem, K, m = _build_fem(5)
        F = _shifted_factor(fem, K, m, eps=1e-9)
        mg = _cheb_mg(fem)
        mg.set_matrix(F)
        # rebuild the Galerkin level matrices independently
        mats = [sp.csr_array(F)]
        for R, R_tr in zip(mg.res_free_list, mg.res_free_tr_list):
            mats.append(R_tr @ (mats[-1] @ R))
        assert len(mg.Smoother_list) == len(mats)
        for A, payload in zip(mats, mg.Smoother_list):
            diag_inv, lmin, lmax = payload
            assert lmin == pytest.approx(mg.cheby_window_fraction * lmax)
            # eig(D^{-1} A) equals eig of the symmetrized similar form
            dinv_sqrt = np.sqrt(np.asarray(diag_inv).reshape(-1))
            S = dinv_sqrt[:, None] * A.toarray() * dinv_sqrt[None, :]
            lam = np.linalg.eigvalsh(0.5 * (S + S.T))
            assert lam.max() <= lmax * (1.0 + 1e-12)
            assert lam.min() > 0.0


class TestChebyshevVCycle:
    """Operator properties of the Chebyshev-smoothed V-cycle."""

    @pytest.mark.parametrize("eps", [1e-6, 1e-9])
    def test_symmetric_spd_and_convergent(self, eps):
        fem, K, m = _build_fem(4)
        F = _shifted_factor(fem, K, m, eps=eps)
        N = F.shape[0]
        mg = _cheb_mg(fem)
        mg.set_matrix(F)

        eye = np.eye(N)
        B = np.column_stack([
            np.asarray(mg.solve(eye[:, [i]])).reshape(-1) for i in range(N)
        ])
        scale = np.max(np.abs(B))
        assert np.max(np.abs(B - B.T)) <= 1e-12 * scale
        assert np.linalg.eigvalsh(0.5 * (B + B.T)).min() > 0.0
        # A-convergent smoothing + exact coarse solve: spec(B F) in (0, 2)
        lam = np.linalg.eigvals(B @ F.toarray()).real
        assert lam.min() > 0.0
        assert np.max(np.abs(1.0 - lam)) < 1.0

    def test_set_matrix_refreshes_window_and_diag(self):
        fem, K, m = _build_fem(4)
        mg = _cheb_mg(fem)
        mg.set_matrix(K)

        F = _shifted_factor(fem, K, m, eps=1e-9)
        mg.set_matrix(F)
        # The payload diagonal must be F's: the Gershgorin bound may coincide,
        # as the unshifted interior rows dominate it for both matrices.
        diag_inv = mg.Smoother_list[0][0]
        np.testing.assert_allclose(
            1.0 / diag_inv.reshape(-1), F.diagonal(), rtol=1e-14)
        assert not np.allclose(1.0 / diag_inv.reshape(-1), K.diagonal())

        # Stationary iteration with the refreshed cycle contracts the F-residual.
        rng = np.random.default_rng(3)
        b = rng.standard_normal(F.shape[0])
        z = np.zeros_like(b)
        for _ in range(6):
            z = z + np.asarray(
                mg.solve((b - F @ z).reshape(-1, 1))).reshape(-1)
        assert np.linalg.norm(b - F @ z) <= 1e-8 * np.linalg.norm(b)

    def test_validation(self):
        fem, K, m = _build_fem(3)
        with pytest.raises(ValueError, match="cheby_degree"):
            TriangleP1ChebyshevMultigrid(
                fem.mesh_list, fem.fe_space_list, cheby_degree=0)
        with pytest.raises(ValueError, match="cheby_window_fraction"):
            TriangleP1ChebyshevMultigrid(
                fem.mesh_list, fem.fe_space_list, cheby_window_fraction=1.5)
        mg = _cheb_mg(fem)
        bad = sp.csr_matrix(K - sp.diags(np.full(K.shape[0], 10.0)))
        with pytest.raises(ValueError, match="positive"):
            mg.set_matrix(bad)

    def test_jacobi_default_payload_untouched(self):
        fem, K, m = _build_fem(3)
        mg = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
        mg.construct_res_list()
        mg.set_matrix(K)
        np.testing.assert_array_equal(
            np.asarray(mg.Smoother_list[0]).reshape(-1),
            2.0 * np.asarray(K.diagonal()).reshape(-1))

    @pytest.mark.parametrize("cls", [TriangleP1Multigrid,
                                     TriangleP1ChebyshevMultigrid])
    def test_n_cycles_composition_and_default(self, cls):
        """n_cycles=k is the stationary composition of k single cycles; default 1."""
        fem, K, m = _build_fem(4)
        F = _shifted_factor(fem, K, m, eps=1e-9)
        rng = np.random.default_rng(5)
        r = rng.standard_normal((F.shape[0], 1))

        mg1 = cls(fem.mesh_list, fem.fe_space_list)
        mg1.construct_res_list()
        mg1.set_matrix(F)
        assert mg1.n_cycles == 1

        mg2 = cls(fem.mesh_list, fem.fe_space_list, n_cycles=2)
        mg2.construct_res_list()
        mg2.set_matrix(F)
        z1 = np.asarray(mg1.solve(r.copy()))
        manual = z1 + np.asarray(mg1.solve(r - F @ z1))
        z2 = np.asarray(mg2.solve(r.copy()))
        np.testing.assert_allclose(z2, manual, rtol=1e-13,
                                   atol=1e-13 * np.max(np.abs(manual)))
        assert mg2.num_solve_calls == 1     # one solve = 2 composed cycles

        with pytest.raises(ValueError, match="n_cycles"):
            cls(fem.mesh_list, fem.fe_space_list, n_cycles=0)


class TestChebyshevMINRES:
    """MINRES with the 2-cycle Chebyshev GMG on the shifted matched factor."""

    def test_minres_converges_at_extreme_shift(self):
        fem, K, m = _build_fem(5)
        F = _shifted_factor(fem, K, m, eps=1e-9)
        N = F.shape[0]
        mg = _cheb_mg(fem, n_cycles=2)
        mg.set_matrix(F)

        M_op = spla.LinearOperator(
            shape=(N, N),
            matvec=lambda r: np.asarray(
                mg.solve(np.asarray(r).reshape(-1, 1))).reshape(-1),
            dtype=np.float64)
        rng = np.random.default_rng(11)
        b = rng.standard_normal(N)
        try:
            x, info = spla.minres(F, b, M=M_op, rtol=1e-10, maxiter=400)
        except TypeError:  # SciPy < 1.12
            x, info = spla.minres(F, b, M=M_op, tol=1e-10, maxiter=400)
        assert info == 0
        assert np.linalg.norm(b - F @ x) <= 1e-8 * np.linalg.norm(b)


class TestMoreauYosidaChebyshevGMG:
    """End-to-end eps-path on the Chebyshev-smoothed GMG backend."""

    BETA = 1e-2
    Y_UB = 0.1

    def _build_problem(self, level):
        fem, K, m = _build_fem(level)
        N = K.shape[0]
        M_lump = sp.csr_matrix(sp.diags(m))
        node_free = fem.node[fem.free_dof, :]
        yd = np.sin(2.0 * np.pi * node_free[:, 0] * node_free[:, 1])

        mg = _cheb_mg(fem, n_cycles=2)

        objective = QuadObjective(
            state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_lump,
                                       target_vec=yd, mass_lump_diag=m)],
            control_terms=[ControlQuadTerm(weight=self.BETA, mass_mat=M_lump,
                                           mass_lump_diag=m)])
        pde = PDELinear(
            num_state_dof=N, lhs_mat=K, control_ops=[M_lump],
            rhs_vec=np.zeros(N), state_lump_diag=m, control_lump_diags=[m],
            control_mass_mat=[M_lump], precond=mg)
        sc = StateConstraint(np.full(N, -np.inf), np.full(N, self.Y_UB))
        return OCProblem(pde=pde, obj=objective,
                         state_constraint=sc)

    def test_eps_path_converges_to_1e8(self):
        problem = self._build_problem(level=4)
        driver = MoreauYosida(
            problem, (1e-2, 1e-4, 1e-6, 1e-8), rtol=1e-6, atol=0,
            kkt_residual_mode="hilbert", stop_criterion="path", verbose=False,
            subproblem_solver_opts={"gmres_sigma": 1e-8})
        driver.solve()
        assert driver.converged
        assert all(rec.converged for rec in driver.history)
        assert (driver.history[-1].violation_linf
                < driver.history[0].violation_linf)
        assert driver.history[-1].violation_linf < 1e-4

    def test_parabolic_blockbidiagonal_chebyshev_backend(self):
        """Chebyshev GMG as spatial backend of the block-bidiagonal preconditioners."""
        from ocpde.spacetime import BackwardEuler, TDPDELinear

        fem, K_x, m_x = _build_fem(3)
        M_x = sp.csr_matrix(sp.diags(m_x))
        lhs0 = sp.csr_matrix(K_x + sp.diags(m_x))
        node_free = fem.node[fem.free_dof, :]
        phi = (np.sin(2.0 * np.pi * node_free[:, 0])
               * np.sin(2.0 * np.pi * node_free[:, 1]))

        mg = _cheb_mg(fem)
        tdpde = TDPDELinear(
            lhs_mat_1=M_x, lhs_mat_0=lhs0, control_ops=[M_x], initial=phi)
        pde, layout = tdpde.discretize(
            BackwardEuler(n_t=6, t_final=1.0),
            spatial_precond=mg, install_as="precond")
        assert pde.adjoint_precond is not None

        n = layout.num_state_dof
        w_st = layout.tau * np.asarray(pde.state_lump_diag, np.float64)
        M_st = sp.csr_matrix(sp.diags(w_st))
        yd = np.concatenate(
            [np.exp(t) * phi for t in layout.time_grid])
        obj = QuadObjective(
            state_terms=[StateQuadTerm(1.0, M_st, yd, w_st)],
            control_terms=[ControlQuadTerm(1e-7, M_st, w_st)])
        bound = 2.0
        sc = StateConstraint(np.full(n, -bound), np.full(n, bound))
        problem = OCProblem(pde=pde, obj=obj,
                            state_constraint=sc)

        # atol=1e-10: gamma = 1e-7 makes the adjoint microscopic (p ~ gamma*u),
        # so the ||p||-scaled reference of the adjoint block vanishes.
        driver = MoreauYosida(
            problem, (1e-2, 1e-4), rtol=1e-6, atol=1e-10,
            kkt_residual_mode="hilbert", stop_criterion="path",
            penalty_weights=w_st,
            verbose=False, subproblem_solver_opts={"gmres_sigma": 1e-4})
        w = driver.solve()
        assert driver.converged
        # two-sided activity, confined to slabs with e^{t_n} > bound
        last = driver.history[-1]
        assert last.n_active_lower > 0 and last.n_active_upper > 0
        reg = driver.regularized_problem
        idx_lo, idx_up, _ = reg.obj.active_sets(w[:n])
        first_binding_slab = int(
            np.argmax(np.exp(layout.time_grid) > bound))
        cutoff = first_binding_slab * layout.n_space
        assert np.all(idx_lo >= cutoff) and np.all(idx_up >= cutoff)
        assert (driver.history[-1].violation_linf
                < driver.history[0].violation_linf)
