import numpy as np
import scipy.sparse

from numpy.typing import NDArray
from typing import Optional

from .base import Preconditioner
from ..utils.typing import SparseMatrix


class ChebyshevSemiIteration(Preconditioner):
    """
    Chebyshev semi-iteration for an SPD mass-like matrix ``M`` with spectral
    bounds ``[lmin, lmax]`` of its diagonally-preconditioned form
    ``D^{-1} M`` (``D = diag(M)``).

    A fixed-iteration polynomial preconditioner approximating ``M^{-1} b``
    without a sparse-direct solve, used inside the block-diagonal MINRES
    preconditioner.

    Parameters
    ----------
    num_iter : int
        Number of Chebyshev steps per ``solve`` call (default 20).
    lmin, lmax : float
        Spectral bounds of ``D^{-1} M``.  For consistent or lumped mass
        matrices on a quasi-uniform mesh the default ``[0.5, 2.0]`` is
        accurate.

    Notes
    -----
    The Chebyshev coefficients follow the standard three-term recurrence

        alpha_0 = 1 / d,
        beta_k  = (c * alpha_{k-1} / 2)^2,         k >= 1,
        alpha_k = 1 / (d - beta_k / alpha_{k-1}),

    with ``d = (lmax + lmin) / 2`` and ``c = (lmax - lmin) / 2``.  Each
    step applies the inner Jacobi preconditioner ``z = D^{-1} r`` and
    updates ``p, x, r`` accordingly.  Early exit when ``||r|| < 1e-15``.
    """

    def __init__(
        self,
        num_iter: int = 20,
        lmin: float = 0.5,
        lmax: float = 2.0,
    ):
        if num_iter < 1:
            raise ValueError("num_iter must be a positive integer.")
        if not (lmax > lmin > 0.0):
            raise ValueError("Must have 0 < lmin < lmax.")
        self.num_iter = int(num_iter)
        self.lmin = float(lmin)
        self.lmax = float(lmax)
        self._mat: Optional[SparseMatrix] = None
        self._diag_inv: Optional[NDArray] = None

    def set_matrix(self, matrix: SparseMatrix, *args, **kwargs) -> None:
        """Cache ``matrix`` and its inverse diagonal for the inner Jacobi step."""
        diag = np.asarray(matrix.diagonal()).reshape(-1)
        if np.any(diag == 0.0):
            raise ValueError(
                "ChebyshevSemiIteration requires a strictly positive diagonal."
            )
        self._mat = matrix
        self._diag_inv = 1.0 / diag

    def solve(self, rhs: NDArray, *args, **kwargs) -> NDArray:
        """Apply ``num_iter`` Chebyshev semi-iterations starting from zero."""
        if self._mat is None or self._diag_inv is None:
            raise RuntimeError(
                "ChebyshevSemiIteration: call set_matrix before solve."
            )
        b = np.asarray(rhs, dtype=np.float64).reshape(-1)
        d = 0.5 * (self.lmax + self.lmin)
        c = 0.5 * (self.lmax - self.lmin)

        x = np.zeros_like(b)
        r = b - self._mat @ x

        p = np.zeros_like(b)
        alpha = 1.0 / d
        for i in range(self.num_iter):
            z = self._diag_inv * r
            if i == 0:
                p = z
                alpha = 1.0 / d
            else:
                beta = (c * alpha / 2.0) ** 2
                alpha = 1.0 / (d - beta / alpha)
                p = z + beta * p
            x = x + alpha * p
            r = b - self._mat @ x
            if np.linalg.norm(r) < 1e-15:
                break

        return x.reshape(rhs.shape)
