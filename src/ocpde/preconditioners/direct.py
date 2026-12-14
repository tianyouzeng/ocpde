"""Exact block solve by a reused sparse direct factorization."""

from __future__ import annotations

from collections.abc import Callable
from typing import Optional

import numpy as np
import scipy.sparse as sp

from ..linalg.direct import direct_factor
from .base import Preconditioner


class DirectSpatialSolver(Preconditioner):
    """Exact block solve by one reused sparse factorization (CHOLMOD or LU).

    ``set_matrix(D)`` factors the block and returns the factor as its state, so
    one instance serves every diagonal block of a
    :class:`~ocpde.spacetime.BlkBidiagSweep`.  The space-time ``discretize``
    methods build it from ``spatial_default_solver``.

    ``transpose=True`` factors ``D^T`` from the forward block ``D`` (the adjoint
    convention): in a transpose sweep an exact ``D^{-1}`` is the wrong operator
    for a non-symmetric ``D``.  For a symmetric block both modes give the same
    factor, and CHOLMOD rejects a non-symmetric one.

    Parameters
    ----------
    solver : {"cholmod", "direct"}
        ``"cholmod"``: CHOLMOD Cholesky / LDL^T of a symmetric block, falling
        back to the umfpack / SuperLU LU when scikit-sparse is absent;
        ``"direct"``: that LU.
    transpose : bool
        Factor ``D^T`` instead of ``D``.
    """

    def __init__(self, solver: str = "cholmod", *, transpose: bool = False):
        if solver not in ("direct", "cholmod"):
            raise ValueError(
                f"DirectSpatialSolver solver must be 'direct' or 'cholmod'; "
                f"got {solver!r}."
            )
        self.solver = solver
        self.transpose = bool(transpose)
        self._default: Optional[Callable[[np.ndarray], np.ndarray]] = None

    def set_matrix(self, D, *args, **kwargs) -> tuple:
        if self.transpose:
            D = sp.csc_matrix(D).T
        fac, _ = direct_factor(
            D, self.solver, label="spatial_default_solver"
        )
        self._default = fac
        return (fac,)

    def solve(self, rhs, *args, **kwargs) -> np.ndarray:
        fac = args[0] if args else self._default
        assert fac is not None, "set_matrix must be called before solve."
        return np.asarray(fac(np.asarray(rhs).reshape(-1))).reshape(-1, 1)
