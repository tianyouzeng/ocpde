"""Direct-kernel CSR mat-vec, bypassing scipy.sparse operator dispatch.

scipy's ``A @ x`` runs through several Python dispatch layers
(``__matmul__`` -> ``_matmul_dispatch`` -> ``_matmul_vector``: scalar /
shape / dtype checks plus output allocation) whose cost rivals the C
kernel itself for small operands.

:class:`KernelCSR` pre-extracts the CSR arrays once and has ``A @ x``
call the private ``scipy.sparse._sparsetools.csr_matvec`` kernel
directly.  Only the dense mat-vec product is supported, with ``x`` a 1-D
or column ``(n, 1)`` float array; the result matches the shape of ``x``.

:func:`as_kernel_csr` is the safe entry point: if the private kernel is
unavailable (future scipy reorganisation) it returns the scipy matrix
unchanged, so callers degrade to the dispatched product instead of
breaking.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

try:  # private scipy API -- guard against future reorganisation
    from scipy.sparse._sparsetools import csr_matvec as _csr_matvec
except ImportError:  # pragma: no cover
    _csr_matvec = None


__all__ = ["KernelCSR", "as_kernel_csr"]


class KernelCSR:
    """CSR matrix exposing only ``A @ x`` via the raw C kernel."""

    __slots__ = ("shape", "nnz", "_indptr", "_indices", "_data")

    def __init__(self, matrix):
        A = sp.csr_array(matrix)
        self.shape = A.shape
        self.nnz = A.nnz
        self._indptr = A.indptr
        self._indices = A.indices
        self._data = np.asarray(A.data, dtype=np.float64)

    def __matmul__(self, x):
        xr = x.ravel()
        if xr.dtype != np.float64:
            xr = xr.astype(np.float64)
        y = np.zeros(self.shape[0], dtype=np.float64)
        _csr_matvec(self.shape[0], self.shape[1], self._indptr,
                    self._indices, self._data, xr, y)
        return y if x.ndim == 1 else y.reshape(-1, 1)


def as_kernel_csr(matrix):
    """Wrap ``matrix`` for fast ``A @ x``; scipy passthrough as fallback."""
    if _csr_matvec is None:  # pragma: no cover
        return sp.csr_array(matrix)
    return KernelCSR(matrix)
