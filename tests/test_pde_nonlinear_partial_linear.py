"""Tests for the partial-linear representation of ``PDENonlinear``.

The constraint may be supplied as ``K y - sum_k M_k u_k + e(y, u) = rhs_vec``
(``lhs_mat``/``control_ops``/``rhs_vec`` + the nonlinear remainder ``e``); the
constructor collapses it into the single residual ``E(y, u) = 0`` the solvers
consume, keeping the affine pieces as records for structure-aware lowerings.

Covers:
- TestSplitEqualsFolded: a split-built PDE reproduces the residual/Jacobians/
  contracted Hessians of the equivalent folded-built PDE on the semilinear
  (control-free remainder) and bilinear (state+control remainder) cases --
  including the ``jac_state=None`` / ``jac_control=None`` conveniences.
- TestRecords: the read-only records (``linear_state_op``, ...) and
  ``has_linear_part`` expose exactly what was passed.
- TestValidation: the guard errors fire (None Jacobian without its operator,
  shape mismatches).
- TestSolverParity: an SSN solve on a split-built PDE matches the folded-built
  one (the solvers never see the split).

P1 triangles on (0,1)^2, lumped mass, ``default_solver="direct"`` for
determinism.
"""

import numpy as np
import pytest
import scipy.sparse as sp

from ocpde.fem.utils.unit_square_tri_mesh_p1 import UnitSquareTriMeshP1
from ocpde.problems import (
    OCProblem, PDENonlinear,
    ControlConstraint, QuadObjective, StateQuadTerm,
    ControlQuadTerm,
)
from ocpde.solvers.ssn_nonlinear import SSNNonlinear


def _rel_inf(a, b):
    denom = np.linalg.norm(b, np.inf)
    return float(np.linalg.norm(a - b, np.inf) / (denom if denom else 1.0))


def _fem(level=3):
    fem = UnitSquareTriMeshP1(discret_level=level)
    N = fem.num_free_dof
    K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
    m = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
    M = sp.diags(m, format="csr")
    return N, K, m, M


class TestSplitEqualsFolded:
    @staticmethod
    def _semilinear_pair():
        """Semilinear ``K y + m y^3 - M u - f = 0`` (remainder control-free)."""
        N, K, m, M = _fem()
        rng = np.random.default_rng(0)
        f = rng.standard_normal(N)
        folded = PDENonlinear(
            num_state_dof=N,
            residual=lambda y, u: K @ y + m * (y**3) - M @ u - f,
            jac_state=lambda y, u: (K + sp.diags(3.0 * m * y**2)).tocsr(),
            jac_control=lambda y, u: [-M],
            control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
            control_mass_mat=[M],
            hess_state_state=lambda y, u, p: sp.diags(6.0 * m * y * p).tocsr())
        split = PDENonlinear(
            num_state_dof=N,
            residual=lambda y, u: m * (y**3),
            jac_state=lambda y, u: sp.diags(3.0 * m * y**2).tocsr(),
            jac_control=None,                       # remainder is control-free
            control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
            control_mass_mat=[M],
            lhs_mat=K, control_ops=[M], rhs_vec=f,
            hess_state_state=lambda y, u, p: sp.diags(6.0 * m * y * p).tocsr())
        return folded, split, N

    @staticmethod
    def _bilinear_pair():
        """Bilinear ``K y + m (y*u) - f = 0`` (remainder in both y and u)."""
        N, K, m, M = _fem()
        rng = np.random.default_rng(1)
        f = rng.standard_normal(N)
        folded = PDENonlinear(
            num_state_dof=N,
            residual=lambda y, u: K @ y + m * (y * u) - f,
            jac_state=lambda y, u: (K + sp.diags(m * u)).tocsr(),
            jac_control=lambda y, u: [sp.diags(m * y).tocsr()],
            control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
            control_mass_mat=[M],
            hess_state_control=lambda y, u, p: sp.diags(m * p).tocsr())
        split = PDENonlinear(
            num_state_dof=N,
            residual=lambda y, u: m * (y * u),
            jac_state=lambda y, u: sp.diags(m * u).tocsr(),
            jac_control=lambda y, u: [sp.diags(m * y).tocsr()],
            control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
            control_mass_mat=[M],
            lhs_mat=K, rhs_vec=f,                   # no linear control op here
            hess_state_control=lambda y, u, p: sp.diags(m * p).tocsr())
        return folded, split, N

    @pytest.mark.parametrize("pair", ["_semilinear_pair", "_bilinear_pair"])
    def test_equivalence(self, pair):
        folded, split, N = getattr(self, pair)()
        rng = np.random.default_rng(7)
        for _ in range(5):
            y = rng.standard_normal(N)
            u = rng.standard_normal(N)
            p = rng.standard_normal(N)
            assert _rel_inf(split.residual(y, u), folded.residual(y, u)) < 1e-13 \
                or np.allclose(split.residual(y, u), folded.residual(y, u))
            assert abs(split.jac_state(y, u) - folded.jac_state(y, u)).max() < 1e-12
            assert abs(split.jac_control(y, u)[0]
                       - folded.jac_control(y, u)[0]).max() < 1e-12
            Hf = folded.lagrangian_hess_blocks(y, u, p)
            Hs = split.lagrangian_hess_blocks(y, u, p)
            for a, b in zip(Hs, Hf):
                assert abs((a - b)).max() < 1e-12

    def test_state_solve_agrees(self):
        folded, split, N = self._semilinear_pair()
        u = np.random.default_rng(3).standard_normal(N)
        yf = folded.state_solve(u, tol=1e-12, max_iter=100)
        ys = split.state_solve(u, tol=1e-12, max_iter=100)
        assert np.linalg.norm(yf - ys, np.inf) < 1e-9

    def test_jac_state_none_gives_K(self):
        """A remainder affine in y (``jac_state=None``) collapses to E_y = K."""
        N, K, m, M = _fem()
        pde = PDENonlinear(
            num_state_dof=N,
            residual=lambda y, u: m * (u**3),       # depends on u only
            jac_state=None,
            jac_control=lambda y, u: [sp.diags(3.0 * m * u**2).tocsr()],
            control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
            control_mass_mat=[M], lhs_mat=K)
        y = np.random.default_rng(0).standard_normal(N)
        assert abs(pde.jac_state(y, np.zeros(N)) - K).max() < 1e-12


class TestRecords:
    def test_records_exposed(self):
        N, K, m, M = _fem()
        f = np.arange(N, dtype=float)
        pde = PDENonlinear(
            num_state_dof=N,
            residual=lambda y, u: m * (y**3),
            jac_state=lambda y, u: sp.diags(3.0 * m * y**2).tocsr(),
            jac_control=None,
            control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
            control_mass_mat=[M], lhs_mat=K, control_ops=[M], rhs_vec=f)
        assert pde.has_linear_part is True
        assert abs(pde.linear_state_op - K).max() == 0.0
        assert len(pde.linear_control_ops) == 1
        assert abs(pde.linear_control_ops[0] - M).max() == 0.0
        np.testing.assert_allclose(pde.rhs_vec, f)
        assert pde.nonlinear_residual_fn is not None
        assert pde.nonlinear_jac_control_fn is None

    def test_no_linear_part_defaults(self):
        N, K, m, M = _fem()
        pde = PDENonlinear(
            num_state_dof=N,
            residual=lambda y, u: K @ y + m * (y**3) - M @ u,
            jac_state=lambda y, u: (K + sp.diags(3.0 * m * y**2)).tocsr(),
            jac_control=lambda y, u: [-M],
            control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
            control_mass_mat=[M])
        assert pde.has_linear_part is False
        assert pde.linear_state_op is None
        assert pde.linear_control_ops is None
        assert pde.rhs_vec is None
        # Fast path: residual_fn is the raw callable object (zero wrapping).
        assert pde.residual_fn is pde.nonlinear_residual_fn


class TestValidation:
    def _base_kwargs(self, N, m, M):
        return dict(
            num_state_dof=N, control_block_sizes=[N], state_lump_diag=m,
            control_lump_diags=[m], control_mass_mat=[M])

    def test_jac_state_none_without_lhs_mat(self):
        N, K, m, M = _fem()
        with pytest.raises(ValueError, match="jac_state=None requires lhs_mat"):
            PDENonlinear(
                residual=lambda y, u: m * u, jac_state=None,
                jac_control=lambda y, u: [-M], **self._base_kwargs(N, m, M))

    def test_jac_control_none_without_control_ops(self):
        N, K, m, M = _fem()
        with pytest.raises(ValueError,
                           match="jac_control=None requires control_ops"):
            PDENonlinear(
                residual=lambda y, u: m * (y**3),
                jac_state=lambda y, u: sp.diags(3.0 * m * y**2).tocsr(),
                jac_control=None, lhs_mat=K, **self._base_kwargs(N, m, M))

    def test_lhs_mat_shape(self):
        N, K, m, M = _fem()
        with pytest.raises(ValueError, match="lhs_mat must be square"):
            PDENonlinear(
                residual=lambda y, u: m * (y**3),
                jac_state=lambda y, u: sp.diags(3.0 * m * y**2).tocsr(),
                jac_control=lambda y, u: [-M],
                lhs_mat=sp.identity(N + 1, format="csr"),
                **self._base_kwargs(N, m, M))

    def test_control_ops_shape(self):
        N, K, m, M = _fem()
        with pytest.raises(ValueError, match=r"control_ops\[0\] must have shape"):
            PDENonlinear(
                residual=lambda y, u: m * (y**3),
                jac_state=lambda y, u: sp.diags(3.0 * m * y**2).tocsr(),
                jac_control=None, control_ops=[sp.identity(N + 1, format="csr")],
                **self._base_kwargs(N, m, M))

    def test_rhs_vec_length(self):
        N, K, m, M = _fem()
        with pytest.raises(ValueError, match="rhs_vec length"):
            PDENonlinear(
                residual=lambda y, u: m * (y**3),
                jac_state=lambda y, u: sp.diags(3.0 * m * y**2).tocsr(),
                jac_control=lambda y, u: [-M], rhs_vec=np.ones(N + 2),
                **self._base_kwargs(N, m, M))

    @pytest.mark.parametrize("n_returned", [0, 2])
    def test_jac_control_wrong_block_count(self, n_returned):
        # The split wrapper validates the raw jac_control's block count: too
        # few would IndexError, extras would be silently dropped otherwise.
        N, K, m, M = _fem()
        pde = PDENonlinear(
            residual=lambda y, u: m * (y * u),
            jac_state=lambda y, u: sp.diags(m * u).tocsr(),
            jac_control=lambda y, u: [sp.diags(m * y).tocsr()] * n_returned,
            lhs_mat=K, control_ops=[M], **self._base_kwargs(N, m, M))
        y = np.ones(N)
        u = np.ones(N)
        with pytest.raises(ValueError,
                           match=rf"jac_control returned {n_returned} "
                                 rf"block\(s\); expected"):
            pde.jac_control(y, u)


class TestSolverParity:
    def _problem(self, split):
        N, K, m, M = _fem(level=3)
        # The box constraint is inactive-ish.
        y_d = np.zeros(N)
        alpha = 1e-2
        obj = QuadObjective(
            state_terms=[StateQuadTerm(weight=1.0, mass_mat=M,
                                       target_vec=y_d, mass_lump_diag=m)],
            control_terms=[ControlQuadTerm(weight=alpha, mass_mat=M,
                                           mass_lump_diag=m)])
        f = m * np.ones(N)
        if split:
            pde = PDENonlinear(
                num_state_dof=N,
                residual=lambda y, u: m * (y**3),
                jac_state=lambda y, u: sp.diags(3.0 * m * y**2).tocsr(),
                jac_control=None,
                control_block_sizes=[N], state_lump_diag=m,
                control_lump_diags=[m], control_mass_mat=[M],
                lhs_mat=K, control_ops=[M], rhs_vec=f,
                hess_state_state=lambda y, u, p: sp.diags(6.0 * m * y * p).tocsr(),
                default_solver="direct")
        else:
            pde = PDENonlinear(
                num_state_dof=N,
                residual=lambda y, u: K @ y + m * (y**3) - M @ u - f,
                jac_state=lambda y, u: (K + sp.diags(3.0 * m * y**2)).tocsr(),
                jac_control=lambda y, u: [-M],
                control_block_sizes=[N], state_lump_diag=m,
                control_lump_diags=[m], control_mass_mat=[M],
                hess_state_state=lambda y, u, p: sp.diags(6.0 * m * y * p).tocsr(),
                default_solver="direct")
        constraint = ControlConstraint(
            lower_bounds=[np.full(N, -50.0)], upper_bounds=[np.full(N, 50.0)])
        return OCProblem(pde=pde, obj=obj,
                         control_constraint=constraint), N

    def test_ssn_split_matches_folded(self):
        prob_s, N = self._problem(split=True)
        prob_f, _ = self._problem(split=False)
        sol_s = SSNNonlinear(problem=prob_s, prox_param=1e-2, atol=1e-9,
                                 linear_solver="gmres").solve()
        sol_f = SSNNonlinear(problem=prob_f, prox_param=1e-2, atol=1e-9,
                                 linear_solver="gmres").solve()
        assert np.linalg.norm(sol_s - sol_f, np.inf) < 1e-6

    def test_ssn_split_assembles_once_per_newton_step(self):
        """SSN assembles the collapsed Jacobians exactly once per Newton step."""
        prob_s, _ = self._problem(split=True)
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
        ssn = SSNNonlinear(problem=prob_s, prox_param=1e-2, atol=1e-9,
                               linear_solver="gmres", verbose=False)
        steps = {"n": 0}
        orig_step = ssn.step

        def counting_step(w):
            steps["n"] += 1
            return orig_step(w)

        ssn.step = counting_step
        ssn.solve()
        assert steps["n"] >= 2
        assert calls["jac_state"] == steps["n"]
        assert calls["jac_control"] == steps["n"]


class TestApplyJacTranspose:
    """The memoized-transpose fast paths match the assembled products.

    ``apply_jac_state_T`` / ``apply_jac_control_T`` compute
    ``E_y^T p`` / ``E_u^T p`` as (memoized constant transpose) + (nonlinear
    remainder evaluated fresh) on split-built PDEs, and fall back to the
    assembled collapsed Jacobians otherwise.
    """

    @pytest.mark.parametrize("pair", ["_semilinear_pair", "_bilinear_pair"])
    def test_matches_assembled(self, pair):
        folded, split, N = getattr(TestSplitEqualsFolded, pair)()
        rng = np.random.default_rng(11)
        for _ in range(3):
            y, u, p = (rng.standard_normal(N) for _ in range(3))
            ref_y = np.asarray(folded.jac_state(y, u).T @ p).reshape(-1)
            ref_u = np.asarray(
                folded.jac_control_stacked(y, u).T @ p).reshape(-1)
            for pde in (folded, split):
                assert _rel_inf(pde.apply_jac_state_T(y, u, p), ref_y) < 1e-12
                assert _rel_inf(
                    pde.apply_jac_control_T(y, u, p), ref_u) < 1e-12

    def test_constant_transposes_memoized(self):
        _, split, N = TestSplitEqualsFolded._semilinear_pair()
        rng = np.random.default_rng(12)
        y, u, p = (rng.standard_normal(N) for _ in range(3))
        split.apply_jac_state_T(y, u, p)
        split.apply_jac_control_T(y, u, p)
        KT = split._linear_lhs_mat_T
        MT = split._linear_control_ops_stacked_T
        assert KT is not None and MT is not None
        split.apply_jac_state_T(y, u, p)
        split.apply_jac_control_T(y, u, p)
        assert split._linear_lhs_mat_T is KT              # built exactly once
        assert split._linear_control_ops_stacked_T is MT

    def test_none_remainder_block(self):
        """A ``None`` remainder block contributes zero on the fast path."""
        N, K, m, M = _fem()
        pde = PDENonlinear(
            num_state_dof=N,
            residual=lambda y, u: m * (y**3),
            jac_state=lambda y, u: sp.diags(3.0 * m * y**2).tocsr(),
            jac_control=lambda y, u: [None],
            control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
            control_mass_mat=[M], lhs_mat=K, control_ops=[M])
        rng = np.random.default_rng(13)
        y, u, p = (rng.standard_normal(N) for _ in range(3))
        ref = np.asarray(pde.jac_control_stacked(y, u).T @ p).reshape(-1)
        assert _rel_inf(pde.apply_jac_control_T(y, u, p), ref) < 1e-12

    def test_bad_remainder_shapes_raise(self):
        """Malformed remainder-Jacobian hooks raise shape errors on the fast path."""
        N, K, m, M = _fem()
        bad_state = PDENonlinear(
            num_state_dof=N,
            residual=lambda y, u: m * (y**3),
            jac_state=lambda y, u: sp.csr_matrix((N - 1, N - 1)),   # wrong
            jac_control=None,
            control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
            control_mass_mat=[M], lhs_mat=K, control_ops=[M])
        y = u = p = np.zeros(N)
        with pytest.raises(ValueError, match="jac_state must have shape"):
            bad_state.apply_jac_state_T(y, u, p)

        bad_ctrl = PDENonlinear(
            num_state_dof=N,
            residual=lambda y, u: m * (y**3),
            jac_state=lambda y, u: sp.diags(3.0 * m * y**2).tocsr(),
            jac_control=lambda y, u: [sp.csr_matrix((N, N - 1))],   # wrong
            control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
            control_mass_mat=[M], lhs_mat=K, control_ops=[M])
        with pytest.raises(ValueError, match="jac_control"):
            bad_ctrl.apply_jac_control_T(y, u, p)
