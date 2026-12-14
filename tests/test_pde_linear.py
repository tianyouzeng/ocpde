"""Tests for ``PDELinear`` solve dispatch, including the cached
``default_solver='direct'`` LU fallback.

A symmetric operator cannot tell a correct adjoint (``K^T``) solve from one that
silently solves ``K``, so these tests use a non-symmetric ``K``.
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from ocpde.problems import PDELinear


def _nonsymmetric_K(n: int = 40, seed: int = 0) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    main = 4.0 + rng.uniform(0.0, 1.0, n)
    upper = rng.uniform(0.5, 1.0, n - 1)
    lower = -rng.uniform(0.1, 0.4, n - 1)  # != upper => non-symmetric
    return sp.diags([lower, main, upper], offsets=[-1, 0, 1], format="csr").tocsr()


def _spd_K(n: int = 40, seed: int = 0) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    main = 4.0 + rng.uniform(0.0, 1.0, n)
    off = -rng.uniform(0.1, 0.4, n - 1)  # symmetric tridiagonal, diag-dominant => SPD
    return sp.diags([off, main, off], offsets=[-1, 0, 1], format="csr").tocsr()


def _make_pde(K, default_solver="direct", **kw):
    n = K.shape[0]
    M = sp.identity(n, format="csr")
    lump = np.ones(n)
    return PDELinear(
        num_state_dof=n, lhs_mat=K, control_ops=[M], rhs_vec=np.zeros(n),
        state_lump_diag=lump, control_lump_diags=[lump], control_mass_mat=[M],
        default_solver=default_solver, **kw,
    )


def test_direct_state_and_adjoint_solves_are_exact():
    K = _nonsymmetric_K()
    pde = _make_pde(K, default_solver="direct")
    rng = np.random.default_rng(1)
    rhs = rng.standard_normal(K.shape[0])

    y = pde.state_solve(rhs)        # K y = rhs
    p = pde.adjoint_solve(rhs)      # K^T p = rhs
    assert np.linalg.norm(K @ y - rhs, np.inf) < 1e-10
    assert np.linalg.norm(K.T @ p - rhs, np.inf) < 1e-10
    # non-symmetric => the two solves must differ (guards an adjoint that
    # mistakenly solves K instead of K^T)
    assert np.linalg.norm(y - p, np.inf) > 1e-6
    assert y.ndim == 1 and y.dtype == np.float64


def test_direct_forward_solve_with_control_and_rhs():
    K = _nonsymmetric_K(seed=4)
    n = K.shape[0]
    rng = np.random.default_rng(2)
    f = rng.standard_normal(n)
    pde = PDELinear(
        num_state_dof=n, lhs_mat=K, control_ops=[sp.identity(n, format="csr")],
        rhs_vec=f, state_lump_diag=np.ones(n), control_lump_diags=[np.ones(n)],
        control_mass_mat=[sp.identity(n, format="csr")], default_solver="direct",
    )
    u = rng.standard_normal(n)
    y = pde.solve(u)                # K y = M u + f  (M = I)
    assert np.linalg.norm(K @ y - (u + f), np.inf) < 1e-10


def test_direct_factorization_is_cached():
    pde = _make_pde(_nonsymmetric_K(), default_solver="direct")
    assert pde._factor_forward is None and pde._factor_adjoint is None
    rhs = np.ones(pde.num_state_dof)
    pde.state_solve(rhs)
    fwd = pde._factor_forward
    assert fwd is not None
    pde.state_solve(2.0 * rhs)
    assert pde._factor_forward is fwd          # reused, not re-factored
    assert pde._factor_adjoint is None         # adjoint factor only on demand
    pde.adjoint_solve(rhs)
    assert pde._factor_adjoint is not None


def test_iterative_default_matches_direct():
    K = _nonsymmetric_K(seed=7)
    rng = np.random.default_rng(3)
    rhs = rng.standard_normal(K.shape[0])
    y_dir = _make_pde(K, default_solver="direct").state_solve(rhs)
    y_it = _make_pde(K, default_solver="iterative").state_solve(rhs)
    assert np.linalg.norm(y_dir - y_it, np.inf) < 1e-7


def test_closures_take_precedence_over_direct_fallback():
    K = _nonsymmetric_K(seed=9)
    sentinel = np.full(K.shape[0], 123.0)
    pde = _make_pde(K, default_solver="direct",
                    state_solver=lambda rhs: sentinel.copy())
    assert np.allclose(pde.state_solve(np.ones(K.shape[0])), sentinel)
    assert pde._factor_forward is None         # fallback never built


def test_invalid_default_solver_raises():
    with pytest.raises(ValueError):
        _make_pde(_nonsymmetric_K(), default_solver="lu")


def test_cholmod_spd_exact_and_reuses_single_factor():
    pytest.importorskip("sksparse")
    K = _spd_K()
    pde = _make_pde(K, default_solver="cholmod")
    rng = np.random.default_rng(1)
    rhs = rng.standard_normal(K.shape[0])

    y = pde.state_solve(rhs)         # K y = rhs
    p = pde.adjoint_solve(rhs)       # K^T p = rhs  (= K p, SPD)
    assert np.linalg.norm(K @ y - rhs, np.inf) < 1e-10
    assert np.linalg.norm(K.T @ p - rhs, np.inf) < 1e-10
    # SPD => one CHOLMOD factor is reused for both the state and adjoint solves.
    assert pde._chol_ok is True
    assert pde._factor_adjoint is pde._factor_forward
    # ...and agrees with the umfpack/SuperLU LU 'direct' path.
    y_dir = _make_pde(K, default_solver="direct").state_solve(rhs)
    assert np.linalg.norm(y - y_dir, np.inf) < 1e-9


def test_cholmod_rejects_nonsymmetric():
    # CHOLMOD reads one triangle and assumes symmetry, so a non-symmetric K
    # must be rejected rather than silently solved against half the matrix.
    pytest.importorskip("sksparse")
    pde = _make_pde(_nonsymmetric_K(), default_solver="cholmod")
    with pytest.raises(ValueError):
        pde.state_solve(np.ones(pde.num_state_dof))


def test_cholmod_handles_symmetric_indefinite():
    # CHOLMOD's LDL^T factors a symmetric indefinite operator too (not only
    # SPD), so the solve must still be exact.
    pytest.importorskip("sksparse")
    n = 12
    diag = np.full(n, 2.0)
    diag[3] = -3.0                   # symmetric but indefinite
    K = sp.diags(diag, format="csr").tocsr()
    pde = _make_pde(K, default_solver="cholmod")
    rng = np.random.default_rng(5)
    rhs = rng.standard_normal(n)
    y = pde.state_solve(rhs)
    assert np.linalg.norm(K @ y - rhs, np.inf) < 1e-10
