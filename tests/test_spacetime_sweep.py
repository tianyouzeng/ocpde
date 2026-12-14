"""Block-bidiagonal sweeps over an inexact spatial block solver.

``TDPDELinear.discretize(spatial_precond=...)`` wires the solver role as sweeps
whose block solves are :class:`KrylovSpatialSolver` iterations preconditioned by
the spatial backend, the adjoint sweep's on ``D^T``.  These tests check that the
solver role stays exact for a non-symmetric spatial operator, and the Krylov
block solver's transpose mode and non-convergence warning.
"""

import numpy as np
import pytest
import scipy.sparse as sp

from ocpde.preconditioners.krylov import KrylovSpatialSolver
from ocpde.spacetime import BackwardEuler, TDPDELinear


class _JacobiBackend:
    """Inexact block solver: one Jacobi step ``r -> diag(D)^{-1} r``."""

    def set_matrix(self, D, *args, **kwargs):
        return (1.0 / sp.csr_matrix(D).diagonal(),)

    def solve(self, r, inv_diag):
        return (inv_diag * np.asarray(r).reshape(-1)).reshape(-1, 1)


def _tridiag(n, lower, diag, upper):
    return sp.diags(
        [lower * np.ones(n - 1), diag, upper * np.ones(n - 1)],
        offsets=[-1, 0, 1], format="csr",
    )


@pytest.mark.parametrize("install_as", ["solver", "both"])
def test_iterative_solver_role_exact_for_nonsymmetric_operator(install_as):
    n_space = 8
    M_op = sp.diags(np.linspace(1.0, 2.0, n_space), format="csr")
    K = _tridiag(n_space, -1.0, 2.0 * np.ones(n_space), -0.6)   # advection
    tdpde = TDPDELinear(
        lhs_mat_1=M_op, lhs_mat_0=K, control_ops=[M_op],
        initial=np.random.default_rng(0).standard_normal(n_space),
    )
    pde, layout = tdpde.discretize(
        BackwardEuler(n_t=5, t_final=1.0), spatial_precond=_JacobiBackend(),
        install_as=install_as)

    K_stacked = sp.csr_matrix(pde.lhs_mat)
    assert abs(K_stacked - K_stacked.T).max() > 1e-8
    b = np.random.default_rng(1).standard_normal(layout.num_state_dof)
    y = np.asarray(pde.state_solve(b)).reshape(-1)
    p = np.asarray(pde.adjoint_solve(b)).reshape(-1)
    assert np.linalg.norm(K_stacked @ y - b, np.inf) < 1e-9
    assert np.linalg.norm(K_stacked.T @ p - b, np.inf) < 1e-9


def test_krylov_spatial_solver_transpose_mode():
    rng = np.random.default_rng(2)
    D = _tridiag(10, -0.3, 4.0 + rng.random(10), 0.8)
    r = rng.standard_normal(10)
    for transpose, A in ((False, D), (True, D.T)):
        block = KrylovSpatialSolver(_JacobiBackend(), transpose=transpose)
        x = np.asarray(block.solve(r, *block.set_matrix(D))).reshape(-1)
        assert np.linalg.norm(A @ x - r) <= 1e-10 * np.linalg.norm(r)


def test_krylov_spatial_solver_warns_short_of_rtol():
    D = _tridiag(10, -1.0, 2.5 * np.ones(10), -1.0)
    block = KrylovSpatialSolver(_JacobiBackend(), maxiter=1)
    r = np.random.default_rng(3).standard_normal(10)
    with pytest.warns(RuntimeWarning, match="did not reach"):
        block.solve(r, *block.set_matrix(D))
