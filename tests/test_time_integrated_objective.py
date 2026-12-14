"""Tests for ``TimeIntObjective`` — the generic time-quadrature lift

    J_st(y, u) = sum_n w_n J_n(y_n, u_n)  ~  int_0^T J(y, u) dt

of per-slab functionals modeled as general ``Objective``s.
Covers: agreement with ``TimeHomoQuadObjective`` on quadratic tracking data,
a non-quadratic slab functional against finite differences, the block-major
<-> slab-major control permutation for multiple control blocks, time weights,
spec forms, and validation.
"""

import numpy as np
import pytest
import scipy.sparse as sp

from pathlib import Path
import importlib.util
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
if importlib.util.find_spec("ocpde") is None:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from ocpde.problems.objective.base import Objective
from ocpde.problems.objective.quadratic import QuadObjective
from ocpde.spacetime.layout import SpaceTimeLayout
from ocpde.spacetime.objective import TimeHomoQuadObjective
from ocpde.spacetime.objective_integrated import TimeIntObjective


def _layout(n_space=5, n_t=3, control_space_sizes=None, seed=0):
    coords = np.random.default_rng(seed).uniform(size=(n_space, 2))
    tau = 0.5
    return SpaceTimeLayout(
        n_t=n_t, n_space=n_space,
        control_space_sizes=(control_space_sizes or (n_space,)),
        time_grid=np.arange(1, n_t + 1) * tau, tau=tau, free_coords=coords)


def _quad_slab(m, alpha_m, yd_vec, lam=1.0):
    """Tracking + quadratic control slab J, lumped-mass diagonal operators."""
    n = m.shape[0]
    wyd = lam * m * yd_vec
    offset = 0.5 * float(yd_vec @ wyd)
    hess_y = sp.csr_matrix(sp.diags(lam * m))
    hess_u = sp.csr_matrix(sp.diags(alpha_m))
    zero_yu = sp.csr_array((n, alpha_m.shape[0]))
    return Objective(
        obj=lambda y, u: (0.5 * lam * float(y @ (m * y)) - float(y @ wyd)
                          + offset + 0.5 * float(u @ (alpha_m * u))),
        obj_grad_state=lambda y, u: lam * m * y - wyd,
        obj_grad_control=lambda y, u: alpha_m * u,
        obj_hess_state_state=lambda y, u: hess_y,
        obj_hess_control_control=lambda y, u: hess_u,
        obj_hess_state_control=lambda y, u: zero_yu,
        is_obj_hess_const=True, is_obj_hess_block_diagonal=True,
        obj_hess_precond=lambda y, u: (
            lambda r: np.concatenate([r[:n] / (lam * m), r[n:] / alpha_m])),
        obj_hess_control_control_lump=lambda y, u: alpha_m,
        obj_hess_state_state_lump=lambda y, u: lam * m)


class TestAgainstTimeHomoObjective:
    """Quadratic slabs with a time-dependent target must reproduce
    TimeHomoQuadObjective exactly (default weights w_n = 1)."""

    def setup_method(self):
        self.layout = _layout()
        rng = np.random.default_rng(1)
        self.m = rng.uniform(0.5, 2.0, self.layout.n_space)
        H = sp.diags(self.m).tocsr()
        lam, alpha = 1.3, 0.3
        yd_fn = lambda x, t: (x[:, [0]] - x[:, [1]]) * (1.0 + t)
        self.ref = TimeHomoQuadObjective(
            self.layout, state_hess=H, control_hess=H, state_target=yd_fn,
            state_weight=lam, control_weight=alpha, state_hess_lump=self.m,
            control_hess_lump=self.m)
        coords = self.layout.free_coords
        self.new = TimeIntObjective(
            self.layout,
            lambda t: _quad_slab(
                self.m, alpha * self.m,
                np.asarray(yd_fn(coords, t)).reshape(-1), lam=lam))
        N = self.layout.num_state_dof
        self.y = rng.normal(size=N)
        self.u = rng.normal(size=N)

    def test_value_and_gradients_agree(self):
        assert self.new.obj(self.y, self.u) == pytest.approx(
            self.ref.obj(self.y, self.u), rel=1e-13)
        np.testing.assert_allclose(self.new.obj_grad_state(self.y, self.u),
                                   self.ref.obj_grad_state(self.y, self.u),
                                   rtol=1e-13)
        np.testing.assert_allclose(self.new.obj_grad_control(self.y, self.u),
                                   self.ref.obj_grad_control(self.y, self.u),
                                   rtol=1e-13)

    def test_hessians_lumps_precond_agree(self):
        y, u = self.y, self.u
        assert (self.new.obj_hess_state_state(y, u)
                != self.ref.obj_hess_state_state(y, u)).nnz == 0
        assert (self.new.obj_hess_control_control(y, u)
                != self.ref.obj_hess_control_control(y, u)).nnz == 0
        assert self.new.obj_hess_state_control(y, u).nnz == 0
        np.testing.assert_allclose(
            self.new.obj_hess_state_state_lump(y, u),
            self.ref.obj_hess_state_state_lump(y, u), rtol=1e-13)
        np.testing.assert_allclose(
            self.new.obj_hess_control_control_lump(y, u),
            self.ref.obj_hess_control_control_lump(y, u), rtol=1e-13)
        r = np.arange(2 * self.layout.num_state_dof, dtype=np.float64) + 1.0
        np.testing.assert_allclose(self.new.obj_hess_precond(y, u)(r),
                                   self.ref.obj_hess_precond(y, u)(r),
                                   rtol=1e-13)
        assert self.new.is_obj_hess_const
        assert self.new.is_obj_hess_block_diagonal

    def test_is_general_discretized_objective_not_quad(self):
        assert isinstance(self.new, Objective)
        assert not isinstance(self.new, QuadObjective)


def _nonquad_slab(m, alpha, scale):
    """Non-quadratic slab: J = scale*[1/4 sum m y^4 + 1/2 sum m y^2 u
    + alpha/2 sum m u^2] — y/u-dependent Hessians, nonzero cross block."""
    def hess_yy(y, u):
        return sp.csr_matrix(sp.diags(scale * m * (3.0 * y**2 + u)))

    def hess_yu(y, u):
        return sp.csr_matrix(sp.diags(scale * m * y))

    hess_uu = sp.csr_matrix(sp.diags(scale * alpha * m))
    return Objective(
        obj=lambda y, u: scale * float(
            0.25 * (m @ y**4) + 0.5 * (m @ (y**2 * u))
            + 0.5 * alpha * (m @ u**2)),
        obj_grad_state=lambda y, u: scale * m * (y**3 + y * u),
        obj_grad_control=lambda y, u: scale * (0.5 * m * y**2 + alpha * m * u),
        obj_hess_state_state=hess_yy,
        obj_hess_control_control=lambda y, u: hess_uu,
        obj_hess_state_control=hess_yu,
        is_obj_hess_const=False, is_obj_hess_block_diagonal=False)


class TestNonQuadraticSlabs:
    """A general (non-quadratic) slab functional: FD consistency of the
    lifted gradients and Hessian blocks; slab-varying data via a sequence."""

    def setup_method(self):
        self.layout = _layout(n_space=4, n_t=3)
        rng = np.random.default_rng(2)
        self.m = rng.uniform(0.5, 2.0, 4)
        self.scales = [1.0, 2.0, 0.5]           # slab-dependent J
        self.obj = TimeIntObjective(
            self.layout,
            [_nonquad_slab(self.m, 0.7, s) for s in self.scales])
        N = self.layout.num_state_dof
        self.y = rng.normal(size=N)
        self.u = rng.normal(size=N)

    def test_value_is_weighted_slab_sum(self):
        y2 = self.y.reshape(3, 4)
        u2 = self.u.reshape(3, 4)
        manual = sum(
            _nonquad_slab(self.m, 0.7, s).obj(y2[n], u2[n])
            for n, s in enumerate(self.scales))
        assert self.obj.obj(self.y, self.u) == pytest.approx(manual, rel=1e-13)

    def test_gradients_fd(self):
        N = self.layout.num_state_dof
        gy = self.obj.obj_grad_state(self.y, self.u)
        gu = self.obj.obj_grad_control(self.y, self.u)
        eps = 1e-6
        rng = np.random.default_rng(3)
        for j in rng.choice(N, size=5, replace=False):
            e = np.zeros(N)
            e[j] = eps
            fd_y = (self.obj.obj(self.y + e, self.u)
                    - self.obj.obj(self.y - e, self.u)) / (2 * eps)
            fd_u = (self.obj.obj(self.y, self.u + e)
                    - self.obj.obj(self.y, self.u - e)) / (2 * eps)
            assert fd_y == pytest.approx(gy[j], rel=1e-5, abs=1e-8)
            assert fd_u == pytest.approx(gu[j], rel=1e-5, abs=1e-8)

    def test_hessian_blocks_fd(self):
        N = self.layout.num_state_dof
        Hyy = self.obj.obj_hess_state_state(self.y, self.u).toarray()
        Hyu = self.obj.obj_hess_state_control(self.y, self.u).toarray()
        Huu = self.obj.obj_hess_control_control(self.y, self.u).toarray()
        assert not self.obj.is_obj_hess_const
        assert not self.obj.is_obj_hess_block_diagonal
        eps = 1e-6
        rng = np.random.default_rng(4)
        for j in rng.choice(N, size=4, replace=False):
            e = np.zeros(N)
            e[j] = eps
            fd_yy = (self.obj.obj_grad_state(self.y + e, self.u)
                     - self.obj.obj_grad_state(self.y - e, self.u)) / (2 * eps)
            fd_yu = (self.obj.obj_grad_state(self.y, self.u + e)
                     - self.obj.obj_grad_state(self.y, self.u - e)) / (2 * eps)
            fd_uu = (self.obj.obj_grad_control(self.y, self.u + e)
                     - self.obj.obj_grad_control(self.y, self.u - e)) / (2 * eps)
            np.testing.assert_allclose(Hyy[:, j], fd_yy, rtol=1e-5, atol=1e-7)
            np.testing.assert_allclose(Hyu[:, j], fd_yu, rtol=1e-5, atol=1e-7)
            np.testing.assert_allclose(Huu[:, j], fd_uu, rtol=1e-5, atol=1e-7)

    def test_missing_lumps_and_precond_propagate_as_none(self):
        assert self.obj.obj_hess_state_state_lump is None
        assert self.obj.obj_hess_control_control_lump is None
        assert self.obj.obj_hess_precond is None


class TestMultiBlockPermutation:
    """Two control blocks (m_1=3, m_2=2): the lift must map the block-major
    global control vector to per-slab [u_1n; u_2n] correctly."""

    def setup_method(self):
        self.layout = _layout(n_space=4, n_t=3, control_space_sizes=(3, 2))
        rng = np.random.default_rng(5)
        self.m = rng.uniform(0.5, 2.0, 4)
        self.mu = rng.uniform(0.5, 2.0, 5)      # slab control "mass" (m1+m2)
        n, msl = 4, 5

        def slab(t):
            wy = self.m * (1.0 + t)
            return Objective(
                obj=lambda y, u: float(0.5 * (wy @ y**2) + 0.5 * (self.mu @ u**2)),
                obj_grad_state=lambda y, u: wy * y,
                obj_grad_control=lambda y, u: self.mu * u,
                obj_hess_state_state=lambda y, u: sp.csr_matrix(sp.diags(wy)),
                obj_hess_control_control=lambda y, u: sp.csr_matrix(
                    sp.diags(self.mu)),
                obj_hess_state_control=lambda y, u: sp.csr_array((n, msl)),
                is_obj_hess_const=True, is_obj_hess_block_diagonal=True)

        self.slab = slab
        self.obj = TimeIntObjective(self.layout, slab)
        self.y = rng.normal(size=self.layout.num_state_dof)
        self.u = rng.normal(size=3 * 5)         # n_t * (m1 + m2)

    def _slab_control(self, n):
        """Reference: slab-n control [u_1n; u_2n] from the block-major u."""
        u1 = self.u[:9].reshape(3, 3)           # block 1: n_t x m_1
        u2 = self.u[9:].reshape(3, 2)           # block 2: n_t x m_2
        return np.concatenate([u1[n], u2[n]])

    def test_value_matches_reference_indexing(self):
        y2 = self.y.reshape(3, 4)
        manual = sum(
            self.slab(t).obj(y2[n], self._slab_control(n))
            for n, t in enumerate(self.layout.time_grid))
        assert self.obj.obj(self.y, self.u) == pytest.approx(manual, rel=1e-13)

    def test_gradient_fd(self):
        gu = self.obj.obj_grad_control(self.y, self.u)
        eps = 1e-6
        for j in range(15):
            e = np.zeros(15)
            e[j] = eps
            fd = (self.obj.obj(self.y, self.u + e)
                  - self.obj.obj(self.y, self.u - e)) / (2 * eps)
            assert fd == pytest.approx(gu[j], rel=1e-6, abs=1e-9)

    def test_control_hessian_matches_gradient(self):
        # J is quadratic in u ⇒ H_uu @ u == grad_u (no linear term here).
        Huu = self.obj.obj_hess_control_control(self.y, self.u)
        np.testing.assert_allclose(
            np.asarray(Huu @ self.u).reshape(-1),
            self.obj.obj_grad_control(self.y, self.u), rtol=1e-13)


class TestWeightsAndSpecs:
    def test_time_weights_scale_everything(self):
        layout = _layout()
        rng = np.random.default_rng(6)
        m = rng.uniform(0.5, 2.0, layout.n_space)
        yd = rng.normal(size=layout.n_space)
        slab = _quad_slab(m, 0.3 * m, yd)
        tau = layout.tau
        plain = TimeIntObjective(layout, slab)
        weighted = TimeIntObjective(
            layout, slab, time_weights=tau * np.ones(layout.n_t))
        y = rng.normal(size=layout.num_state_dof)
        u = rng.normal(size=layout.num_state_dof)
        assert weighted.obj(y, u) == pytest.approx(tau * plain.obj(y, u),
                                                   rel=1e-13)
        np.testing.assert_allclose(weighted.obj_grad_control(y, u),
                                   tau * plain.obj_grad_control(y, u),
                                   rtol=1e-13)
        np.testing.assert_allclose(
            weighted.obj_hess_state_state(y, u).toarray(),
            tau * plain.obj_hess_state_state(y, u).toarray(), rtol=1e-13)
        r = np.arange(2 * layout.num_state_dof, dtype=np.float64) + 1.0
        np.testing.assert_allclose(weighted.obj_hess_precond(y, u)(r),
                                   plain.obj_hess_precond(y, u)(r) / tau,
                                   rtol=1e-13)

    def test_single_instance_broadcast_and_callable_grid(self):
        layout = _layout()
        m = np.ones(layout.n_space)
        slab = _quad_slab(m, m, np.zeros(layout.n_space))
        obj = TimeIntObjective(layout, slab)
        assert all(s is slab for s in obj.slab_objectives)
        seen = []

        def factory(t):
            seen.append(t)
            return slab

        TimeIntObjective(layout, factory)
        np.testing.assert_allclose(seen, layout.time_grid)

    def test_validation_errors(self):
        layout = _layout()
        m = np.ones(layout.n_space)
        slab = _quad_slab(m, m, np.zeros(layout.n_space))
        with pytest.raises(ValueError, match="n_t"):
            TimeIntObjective(layout, [slab] * (layout.n_t + 1))
        with pytest.raises(TypeError, match="expected an Objective"):
            TimeIntObjective(layout, [slab, "bogus", slab])
        with pytest.raises(ValueError, match="time_weights"):
            TimeIntObjective(layout, slab, time_weights=np.ones(2))
        # wrong slab dimension caught eagerly for constant Hessians
        bad = _quad_slab(np.ones(layout.n_space + 1),
                         np.ones(layout.n_space + 1),
                         np.zeros(layout.n_space + 1))
        with pytest.raises(ValueError, match="per-slab"):
            TimeIntObjective(layout, bad)
