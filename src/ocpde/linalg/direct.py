"""Direct (factorization-based) sparse solve closures.

Each helper factors a sparse matrix once and returns a solve closure reused
across right-hand sides.  They serve
:class:`~ocpde.problems.pde.linear.PDELinear` (``default_solver`` in
``{'direct', 'cholmod'}``) and
:class:`~ocpde.preconditioners.direct.DirectSpatialSolver`
(``spatial_default_solver``), so the backend selection (CHOLMOD with an LU
fallback) lives in one place.

Backends:

* ``'direct'``  -- umfpack/SuperLU LU, general (possibly non-symmetric ``mat``).
* ``'cholmod'`` -- CHOLMOD symmetric Cholesky / LDL^T, falling back to the LU
  when scikit-sparse is absent.
"""

from __future__ import annotations

import warnings

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
from collections.abc import Callable
from typing import Optional
from numpy.typing import NDArray

from ..utils.typing import SparseMatrix

__all__ = ["lu_factor", "cholmod_factor", "direct_factor"]


def lu_factor(mat: SparseMatrix) -> Callable[[NDArray], NDArray]:
    """Cached LU solve closure (UMFPACK-backed when available, else SuperLU)."""
    return scipy.sparse.linalg.factorized(scipy.sparse.csc_matrix(mat))


def cholmod_factor(
    mat: SparseMatrix, *, label: str = "default_solver"
) -> Optional[Callable[[NDArray], NDArray]]:
    """CHOLMOD symmetric (Cholesky / LDL^T) solve closure for ``mat``.

    Returns ``None`` when scikit-sparse is not installed (the caller then falls
    back to :func:`lu_factor`).  CHOLMOD reads a single triangle, so a
    non-symmetric ``mat`` would be silently wrong and is rejected.  ``label`` is
    the caller's parameter name used in messages.
    """
    try:
        from sksparse.cholmod import cholesky
    except ImportError:
        warnings.warn(
            f"{label}='cholmod' requested but scikit-sparse is not "
            f"installed; falling back to the umfpack/SuperLU LU "
            f"({label}='direct').",
            RuntimeWarning, stacklevel=2,
        )
        return None
    A = scipy.sparse.csc_matrix(mat)
    asym = abs(A - A.T)
    if asym.nnz and asym.max() > 1e-10 * max(abs(A).max(), 1.0):
        raise ValueError(
            f"{label}='cholmod' requires a symmetric operator; "
            f"use {label}='direct' for a non-symmetric operator."
        )
    factor = cholesky(A)
    return lambda rhs, _f=factor: np.asarray(
        _f(np.asarray(rhs).reshape(-1))).reshape(-1)


def direct_factor(
    mat: SparseMatrix, solver: str, *, label: str = "default_solver"
) -> tuple[Callable[[NDArray], NDArray], bool]:
    """Forward solve closure for ``mat`` under ``solver`` (``'direct'``/``'cholmod'``).

    Returns ``(factor, used_cholmod)``.  ``'cholmod'`` attempts a CHOLMOD
    symmetric factor and falls back to the umfpack/SuperLU LU when scikit-sparse
    is absent (``used_cholmod`` is then False); ``'direct'`` always uses the LU.
    """
    fac: Optional[Callable[[NDArray], NDArray]] = None
    if solver == "cholmod":
        fac = cholmod_factor(mat, label=label)
    used_cholmod = fac is not None
    if fac is None:                          # 'direct', or cholmod fallback
        fac = lu_factor(mat)
    return fac, used_cholmod
