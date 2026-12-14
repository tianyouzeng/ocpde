"""Accurate block solve by a preconditioned Krylov iteration."""

from __future__ import annotations

import warnings

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .base import Preconditioner


class KrylovSpatialSolver(Preconditioner):
    """Solve ``D x = r`` (or ``D^T x = r``) by preconditioned CG / GMRES.

    Turns an inexact block solver ``inner`` (a multigrid V-cycle, ...) into one
    accurate to ``rtol``, e.g. for the diagonal blocks of a
    :class:`~ocpde.spacetime.BlkBidiagSweep`.  ``set_matrix`` receives the
    forward block ``D``, sets ``inner`` up on it and returns the state; with
    ``transpose=True`` the iteration runs on ``D^T``, preconditioned by that
    setup of ``D``.  A solve that stops short of ``rtol`` warns.

    Parameters
    ----------
    inner : Preconditioner
        Preconditioner of ``D`` (``state = set_matrix(D)``,
        ``solve(r, *state)``).
    method : {"auto", "cg", "gmres"}
        Krylov method; ``"auto"`` takes CG for a symmetric ``D`` and GMRES
        otherwise.  CG also needs ``D`` and ``inner`` positive definite.
    rtol : float
        Relative residual tolerance (``atol = 0``).
    maxiter : int
        SciPy's iteration cap (restart cycles for GMRES).
    restart : int
        GMRES restart length.
    transpose : bool
        Solve ``D^T x = r`` instead of ``D x = r``.
    """

    def __init__(self, inner, method="auto", rtol=1e-12, maxiter=50,
                 restart=50, transpose=False):
        if method not in ("auto", "cg", "gmres"):
            raise ValueError(
                f"KrylovSpatialSolver method must be 'auto', 'cg' or 'gmres'; "
                f"got {method!r}."
            )
        self.inner = inner
        self.method = method
        self.rtol = float(rtol)
        self.maxiter = int(maxiter)
        self.restart = int(restart)
        self.transpose = bool(transpose)
        self._default = None

    def set_matrix(self, matrix, *args, **kwargs) -> tuple:
        D = sp.csr_matrix(matrix)
        inner_state = self.inner.set_matrix(D)
        inner_args = () if inner_state is None else inner_state

        def _precond(r):
            return np.asarray(self.inner.solve(
                np.asarray(r).reshape(-1, 1), *inner_args)).reshape(-1)

        M = spla.LinearOperator(shape=D.shape, matvec=_precond, dtype=np.float64)
        method = self.method
        if method == "auto":
            asym = abs(D - D.T)
            symmetric = (asym.nnz == 0
                         or asym.max() <= 1e-10 * max(abs(D).max(), 1.0))
            method = "cg" if symmetric else "gmres"
        A = D.T.tocsr() if self.transpose else D
        self._default = (A, M, method)
        return self._default

    def solve(self, rhs, *args, **kwargs) -> np.ndarray:
        state = args if args else self._default
        assert state is not None, "set_matrix must be called before solve."
        A, M, method = state
        b = np.asarray(rhs).reshape(-1)
        if method == "cg":
            try:
                x, info = spla.cg(A, b, M=M, rtol=self.rtol, atol=0.0,
                                  maxiter=self.maxiter)
            except TypeError:  # SciPy < 1.12
                x, info = spla.cg(A, b, M=M, tol=self.rtol,
                                  maxiter=self.maxiter)
        else:
            try:
                x, info = spla.gmres(A, b, M=M, rtol=self.rtol, atol=0.0,
                                     restart=self.restart, maxiter=self.maxiter)
            except TypeError:  # SciPy < 1.12
                x, info = spla.gmres(A, b, M=M, tol=self.rtol,
                                     restart=self.restart, maxiter=self.maxiter)
        if info != 0:
            warnings.warn(
                f"KrylovSpatialSolver: {method.upper()} did not reach "
                f"rtol={self.rtol:g} (info={info}); the block solve is inexact.",
                RuntimeWarning, stacklevel=2,
            )
        return np.asarray(x).reshape(-1, 1)
