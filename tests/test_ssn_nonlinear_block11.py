"""Unit tests for the floored absolute-value surrogate ``_block11``.

Checks that ``build_block11_floored_surrogate`` reproduces the per-DOF spectral
absolute value ``|T_j|``, reduces to the diagonal absolute value without
off-diagonal coupling, floors eigenvalue magnitudes to a strictly-positive
surrogate, and that ``mat_a_solver`` is the exact ``|A|^{-1}``.
"""
import numpy as np
import pytest

from ocpde.solvers.ssn_nonlinear._block11 import build_block11_floored_surrogate


def _abs_2x2_dense(a, b, c):
    """Dense spectral |T| of T=[[a,b],[b,c]] via eigh (per DOF)."""
    out = np.empty((len(a), 2, 2))
    for j in range(len(a)):
        T = np.array([[a[j], b[j]], [b[j], c[j]]])
        w, V = np.linalg.eigh(T)
        out[j] = V @ np.diag(np.abs(w)) @ V.T
    return out


class TestBlock11Aligned:
    def test_matches_eigh_when_floor_inactive(self):
        rng = np.random.default_rng(0)
        N = 50
        # Well-separated-from-zero eigenvalues so the floor never binds; mix of
        # signs (indefinite) so the absolute value is non-trivial.
        a = rng.uniform(-3, 3, N)
        c = rng.uniform(-3, 3, N)
        b = rng.uniform(-1.5, 1.5, N)
        blk = build_block11_floored_surrogate(A_yy_diag=a, A_uu_diag=c, A_yu_diag=b,
                                       floor_eps=1e-12)
        dense = _abs_2x2_dense(a, b, c)
        # surrogate (absA_yy, absA_yu, absA_uu) are the entries of |T|
        rec = np.stack([np.stack([blk.absA_yy, blk.absA_yu], -1),
                        np.stack([blk.absA_yu, blk.absA_uu], -1)], -2)
        # only compare DOFs where the floor did not bind
        lam = np.linalg.eigvalsh(np.stack([np.stack([a, b], -1),
                                           np.stack([b, c], -1)], -2))
        unbound = np.min(np.abs(lam), axis=1) > 10 * blk.floor
        assert np.allclose(rec[unbound], dense[unbound], atol=1e-10)

    def test_surrogate_is_spd(self):
        rng = np.random.default_rng(1)
        N = 80
        a = rng.uniform(-2, 2, N)
        c = rng.uniform(-2, 2, N)
        b = rng.uniform(-1, 1, N)
        blk = build_block11_floored_surrogate(A_yy_diag=a, A_uu_diag=c, A_yu_diag=b,
                                       floor_eps=1e-8)
        assert np.all(blk.absA_yy > 0) and np.all(blk.absA_uu > 0)
        det = blk.absA_yy * blk.absA_uu - blk.absA_yu ** 2
        assert np.all(det > 0)               # SPD 2x2 => positive determinant
        # eigenvalues of |T| are floored magnitudes, hence >= floor
        lam = np.linalg.eigvalsh(np.stack([np.stack([blk.absA_yy, blk.absA_yu], -1),
                                           np.stack([blk.absA_yu, blk.absA_uu], -1)], -2))
        assert np.all(lam >= blk.floor - 1e-12)

    def test_floor_binds_near_singular(self):
        # T with a near-zero eigenvalue: surrogate must floor it, not blow up.
        a = np.array([1.0, 2.0])
        c = np.array([1.0, 2.0])
        b = np.array([1.0 - 1e-14, 0.0])     # first block ~ rank deficient
        blk = build_block11_floored_surrogate(A_yy_diag=a, A_uu_diag=c, A_yu_diag=b,
                                       floor_eps=1e-6)
        lam = np.linalg.eigvalsh(np.array([[blk.absA_yy[0], blk.absA_yu[0]],
                                           [blk.absA_yu[0], blk.absA_uu[0]]]))
        assert np.all(lam >= blk.floor - 1e-12)
        assert blk.floor > 0

    def test_mat_a_solver_is_exact_inverse(self):
        rng = np.random.default_rng(2)
        N = 40
        a = rng.uniform(-2, 2, N)
        c = rng.uniform(-2, 2, N)
        b = rng.uniform(-1, 1, N)
        blk = build_block11_floored_surrogate(A_yy_diag=a, A_uu_diag=c, A_yu_diag=b,
                                       floor_eps=1e-8)
        r = rng.standard_normal(2 * N)
        z = blk.mat_a_solver(r)
        # reconstruct |A| (2N x 2N with the y/u interleave of the stacked layout)
        zy, zu = z[:N], z[N:]
        Az_y = blk.absA_yy * zy + blk.absA_yu * zu
        Az_u = blk.absA_yu * zy + blk.absA_uu * zu
        assert np.allclose(np.concatenate([Az_y, Az_u]), r, atol=1e-10)

    def test_linear_convex_limit_is_noop(self):
        # A_yy=m>0, A_uu=alpha m>0, A_yu=0 => (absA_yy,absA_yu,absA_uu)=(m,0,alpha m), floor off.
        m = np.full(10, 0.5)
        alpha = 0.05
        blk = build_block11_floored_surrogate(A_yy_diag=m, A_uu_diag=alpha * m,
                                      A_yu_diag=np.zeros(10), floor_eps=1e-8)
        assert np.allclose(blk.absA_yy, m)
        assert np.allclose(blk.absA_uu, alpha * m)
        assert np.allclose(blk.absA_yu, 0.0)


class TestBlock11Diagonal:
    def test_reduces_to_diagonal_abs(self):
        rng = np.random.default_rng(3)
        a = rng.uniform(-2, 2, 30)
        c = rng.uniform(-2, 2, 25)        # non-aligned lengths
        blk = build_block11_floored_surrogate(A_yy_diag=a, A_uu_diag=c, A_yu_diag=None,
                                      floor_eps=1e-12)
        assert blk.absA_yu is None
        assert np.allclose(blk.absA_yy, np.abs(a))
        assert np.allclose(blk.absA_uu, np.abs(c))

    def test_b_zero_matches_diagonal_path(self):
        # Aligned with b identically zero must equal the diagonal path.
        rng = np.random.default_rng(4)
        a = rng.uniform(-2, 2, 20)
        c = rng.uniform(-2, 2, 20)
        blk_off = build_block11_floored_surrogate(A_yy_diag=a, A_uu_diag=c,
                                          A_yu_diag=np.zeros(20), floor_eps=1e-10)
        blk_diag = build_block11_floored_surrogate(A_yy_diag=a, A_uu_diag=c,
                                           A_yu_diag=None, floor_eps=1e-10)
        assert np.allclose(blk_off.absA_yy, blk_diag.absA_yy)
        assert np.allclose(blk_off.absA_uu, blk_diag.absA_uu)
        assert np.allclose(blk_off.absA_yu, 0.0)

    def test_mat_a_solver_diagonal(self):
        rng = np.random.default_rng(5)
        a = rng.uniform(0.1, 2, 15)
        c = rng.uniform(0.1, 2, 12)
        blk = build_block11_floored_surrogate(A_yy_diag=a, A_uu_diag=c, A_yu_diag=None,
                                      floor_eps=1e-10)
        r = rng.standard_normal(27)
        z = blk.mat_a_solver(r)
        assert np.allclose(z[:15], r[:15] / np.abs(a))
        assert np.allclose(z[15:], r[15:] / np.abs(c))


def test_offdiag_path_requires_aligned():
    with pytest.raises(ValueError):
        build_block11_floored_surrogate(A_yy_diag=np.ones(5), A_uu_diag=np.ones(4),
                                A_yu_diag=np.ones(5))


def test_non_finite_curvature_rejected():
    """NaN/Inf curvature must fail loudly."""
    good = np.ones(5)
    for bad in (np.nan, np.inf):
        vec = good.copy()
        vec[2] = bad
        with pytest.raises(ValueError, match="non-finite"):
            build_block11_floored_surrogate(A_yy_diag=vec, A_uu_diag=good,
                                            A_yu_diag=None)
        with pytest.raises(ValueError, match="non-finite"):
            build_block11_floored_surrogate(A_yy_diag=good, A_uu_diag=vec,
                                            A_yu_diag=None)
        with pytest.raises(ValueError, match="non-finite"):
            build_block11_floored_surrogate(A_yy_diag=good, A_uu_diag=good,
                                            A_yu_diag=vec)
