"""Unit tests for the matched-Schur preconditioner ``_schur``.

The matched Schur approximates the outer Schur ``S = B |A|^{-1} B^T`` of the SPD
surrogate, with ``B = [[e_y, e_u], [0, P_A]]``.  Two layers of checks:

1. Real code, exact: when every control DOF is active the matched factor is
   exact (the inactive control term vanishes), so ``build_matched_schur``
   reproduces ``S^{-1}`` to machine precision -- an end-to-end check of the
   active-coupling formulas, the off-diagonal active condensation and the minus
   signs.  A linear-limit ``e_u = -M`` case pins the sign convention.

2. Algebra, exact, all active-set configs: the closed-form apply (with an exact
   spatial ``S_red`` inverse) reproduces ``S^{-1}`` for empty / mixed /
   all-active sets, with and without off-diagonal, and the plus-sign variant
   does not.  This checks the inactive-only state condensation and the
   ``G_A``/``k_A`` active coupling.
"""
import numpy as np
import scipy.sparse as sp

from ocpde.solvers.ssn_nonlinear._block11 import build_block11_floored_surrogate
from ocpde.solvers.ssn_nonlinear._schur import build_matched_schur


# ----------------------------------------------------------------------
# dense reference S = B |A|^{-1} B^T
# ----------------------------------------------------------------------
def _assemble_S(a, b, c, e_y, e_u, where_active):
    N = len(a)
    Amat = np.block([[np.diag(a), np.diag(b)], [np.diag(b), np.diag(c)]])
    P_A = np.zeros((len(where_active), N))
    for i, j in enumerate(where_active):
        P_A[i, j] = 1.0
    B = np.block([[e_y, e_u], [np.zeros((len(where_active), N)), P_A]])
    return B @ np.linalg.inv(Amat) @ B.T


def _real_apply_matrix(blk, e_y, e_u, is_active, where_active, N):
    """Dense matrix of the ``build_matched_schur`` apply (exact LU)."""
    precond = build_matched_schur(
        absA_yy=blk.absA_yy, absA_uu=blk.absA_uu, absA_yu=blk.absA_yu,
        e_y=sp.csr_matrix(e_y), e_u_blocks=[sp.csr_matrix(e_u)],
        e_u_stacked=sp.csr_matrix(e_u),
        num_state_dof=N, num_control_dof=N,
        control_block_sizes=[N], control_block_starts=[0],
        is_active=is_active, where_active=where_active,
        l1_mat_precond=None, adjoint_precond=None, l1_mat_cache={})
    n = N + len(where_active)
    G = np.zeros((n, n))
    for k in range(n):
        ek = np.zeros(n); ek[k] = 1.0
        G[:, k] = precond(ek, None)
    return G


def _surrogate(rng, N, offdiag):
    a0 = rng.uniform(-2, 2, N)
    c0 = rng.uniform(-2, 2, N)
    b0 = rng.uniform(-1, 1, N) if offdiag else np.zeros(N)
    blk = build_block11_floored_surrogate(
        A_yy_diag=a0, A_uu_diag=c0,
        A_yu_diag=(b0 if offdiag else None), floor_eps=1e-12)
    return blk


def _active(N, idx):
    is_active = np.zeros(N)
    for j in idx:
        is_active[j] = 1.0
    return is_active, np.array(idx, dtype=int)


# ----------------------------------------------------------------------
# Layer 1: real code, exact (all-active)
# ----------------------------------------------------------------------
class TestMatchedSchurRealExact:
    def test_all_active_no_offdiag(self):
        rng = np.random.default_rng(20)
        N = 7
        blk = _surrogate(rng, N, offdiag=False)
        e_y = rng.standard_normal((N, N)) + 3 * np.eye(N)
        e_u = rng.standard_normal((N, N))
        is_active, where = _active(N, list(range(N)))
        G = _real_apply_matrix(blk, e_y, e_u, is_active, where, N)
        S = _assemble_S(blk.absA_yy, np.zeros(N), blk.absA_uu, e_y, e_u, where)
        err = np.linalg.norm(G @ S - np.eye(S.shape[0])) / np.sqrt(S.shape[0])
        assert err < 1e-9

    def test_all_active_offdiag(self):
        rng = np.random.default_rng(21)
        N = 7
        blk = _surrogate(rng, N, offdiag=True)
        e_y = rng.standard_normal((N, N)) + 3 * np.eye(N)
        e_u = rng.standard_normal((N, N))
        is_active, where = _active(N, list(range(N)))
        G = _real_apply_matrix(blk, e_y, e_u, is_active, where, N)
        S = _assemble_S(blk.absA_yy, blk.absA_yu, blk.absA_uu, e_y, e_u, where)
        err = np.linalg.norm(G @ S - np.eye(S.shape[0])) / np.sqrt(S.shape[0])
        assert err < 1e-9

    def test_linear_limit_sign_convention(self):
        # e_u = -M (linear PDE convention): the all-active matched Schur is exact.
        rng = np.random.default_rng(22)
        N = 6
        blk = _surrogate(rng, N, offdiag=False)
        e_y = rng.standard_normal((N, N)) + 3 * np.eye(N)
        e_u = -(rng.standard_normal((N, N)) + 2 * np.eye(N))     # = -M
        is_active, where = _active(N, list(range(N)))
        G = _real_apply_matrix(blk, e_y, e_u, is_active, where, N)
        S = _assemble_S(blk.absA_yy, np.zeros(N), blk.absA_uu, e_y, e_u, where)
        err = np.linalg.norm(G @ S - np.eye(S.shape[0])) / np.sqrt(S.shape[0])
        assert err < 1e-9


# ----------------------------------------------------------------------
# Layer 2: algebra (exact S_red), all configs + negative control
# ----------------------------------------------------------------------
def _algebra_apply_matrix(a, b, c, e_y, e_u, is_active, where_active, coupling_sign):
    """Closed-form Schur apply with an exact dense ``S_red`` inverse.

    ``coupling_sign = -1`` is the form of ``_schur.schur_system_precond``, ``+1``
    the negative control.
    """
    N = len(a)
    chi = is_active.astype(float)
    D_I = (1 - chi) * b / c
    s_yy = a - (1 - chi) * b * b / c
    e_hat_y = e_y - e_u @ np.diag(D_I)
    S_red = (e_hat_y @ np.diag(1.0 / s_yy) @ e_hat_y.T
             + e_u @ np.diag((1 - chi) / c) @ e_u.T)
    A = where_active
    na = len(A)
    if na:
        G_A = e_u[:, A] - e_y[:, A] @ np.diag(b[A] / a[A])
        k_A = c[A] - b[A] ** 2 / a[A]
    n = N + na
    G = np.zeros((n, n))
    for k in range(n):
        r = np.zeros(n); r[k] = 1.0
        r1, r2 = r[:N], r[N:]
        r_1 = r1 + coupling_sign * (G_A @ r2 if na else 0.0)
        z1 = np.linalg.solve(S_red, r_1)
        z2 = (k_A * r2 + coupling_sign * (G_A.T @ z1)) if na else np.zeros(0)
        G[:, k] = np.concatenate([z1, z2])
    return G


CONFIGS = [
    ("empty,  offdiag",   [],            True),
    ("empty,  no-offdiag", [],           False),
    ("mixed,  offdiag",   [1, 4],        True),
    ("mixed,  no-offdiag", [1, 4],       False),
    ("all,    offdiag",   list(range(6)), True),
    ("all,    no-offdiag", list(range(6)), False),
]


class TestMatchedSchurAlgebra:
    def test_minus_sign_exact_all_configs(self):
        rng = np.random.default_rng(30)
        N = 6
        for name, idx, offdiag in CONFIGS:
            blk = _surrogate(rng, N, offdiag=offdiag)
            b = blk.absA_yu if blk.absA_yu is not None else np.zeros(N)
            e_y = rng.standard_normal((N, N)) + 3 * np.eye(N)
            e_u = rng.standard_normal((N, N))
            is_active, where = _active(N, idx)
            G = _algebra_apply_matrix(blk.absA_yy, b, blk.absA_uu, e_y, e_u, is_active,
                                      where, coupling_sign=-1.0)
            S = _assemble_S(blk.absA_yy, b, blk.absA_uu, e_y, e_u, where)
            err = np.linalg.norm(G @ S - np.eye(S.shape[0])) / np.sqrt(S.shape[0])
            assert err < 1e-9, f"{name}: err={err:.2e}"

    def test_plus_sign_is_wrong_for_nonempty_active(self):
        # Negative control: the plus signs do not invert S.
        rng = np.random.default_rng(31)
        N = 6
        for name, idx, offdiag in CONFIGS:
            if len(idx) == 0:
                continue
            blk = _surrogate(rng, N, offdiag=offdiag)
            b = blk.absA_yu if blk.absA_yu is not None else np.zeros(N)
            e_y = rng.standard_normal((N, N)) + 3 * np.eye(N)
            e_u = rng.standard_normal((N, N))
            is_active, where = _active(N, idx)
            G = _algebra_apply_matrix(blk.absA_yy, b, blk.absA_uu, e_y, e_u, is_active,
                                      where, coupling_sign=+1.0)
            S = _assemble_S(blk.absA_yy, b, blk.absA_uu, e_y, e_u, where)
            err = np.linalg.norm(G @ S - np.eye(S.shape[0])) / np.sqrt(S.shape[0])
            assert err > 1e-3, f"{name}: plus-sign unexpectedly accurate ({err:.2e})"
