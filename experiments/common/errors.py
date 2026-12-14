"""Discrete-field error norms (state ``y``, control ``u``, adjoint ``p``).

Every field gets the absolute and the relative error in three norms:

* ``L2``   -- the consistent-mass ``L^2`` norm.  For time-stacked (parabolic)
  fields this is the ``L^2(0,T;L^2(\\Omega))`` Bochner norm, obtained by
  weighting the squared spatial norm of every slab by the time step ``tau``.
* ``H1``   -- the full ``H^1`` norm ``sqrt(||e||_M^2 + |e|_K^2)`` with ``K`` the
  stiffness (``H^1`` semi-norm Gram).  Omitted when no stiffness is supplied.
* ``Linf`` -- the nodal max-norm.

The relative error divides by the same norm of the exact (projected) field.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray


def gram_norm(e: NDArray, gram: Any, time_weight: float = 1.0) -> float:
    """Return ``sqrt(time_weight * e^T G e)``, its radicand clipped at zero."""
    e = np.asarray(e, dtype=np.float64).reshape(-1)
    val = float(e @ np.asarray(gram @ e).reshape(-1))
    return float(np.sqrt(max(time_weight * val, 0.0)))


def field_errors(
    name: str,
    approx: NDArray,
    exact: NDArray,
    mass: Any,
    stiffness: Optional[Any] = None,
    time_weight: float = 1.0,
) -> dict[str, float]:
    """Return the absolute and relative L2 / H1 / Linf errors of one field.

    Parameters
    ----------
    name
        Field tag (``"y"`` / ``"u"`` / ``"p"``) used as the key prefix.
    approx, exact
        Discrete coefficient vectors (free DOFs, or space-time stacked).
    mass
        Consistent mass Gram matrix for the ``L^2`` norm.
    stiffness
        Stiffness (``H^1`` semi-norm) Gram matrix; ``None`` omits the H1 keys.
    time_weight
        Multiplies the squared norm before the square root -- ``tau`` for the
        parabolic Bochner norms, ``1.0`` for elliptic.

    Returns
    -------
    dict
        Keys ``err_{name}_{L2,H1,Linf}_{abs,rel}`` (H1 only if ``stiffness``).
    """
    approx = np.asarray(approx, dtype=np.float64).reshape(-1)
    exact = np.asarray(exact, dtype=np.float64).reshape(-1)
    e = approx - exact
    out: dict[str, float] = {}

    def _rel(abs_val: float, ref_val: float) -> float:
        return abs_val / ref_val if ref_val > 0 else float("nan")

    l2_abs = gram_norm(e, mass, time_weight)
    l2_ref = gram_norm(exact, mass, time_weight)
    out[f"err_{name}_L2_abs"] = l2_abs
    out[f"err_{name}_L2_rel"] = _rel(l2_abs, l2_ref)

    if stiffness is not None:
        h1_abs = float(np.hypot(gram_norm(e, mass, time_weight),
                                gram_norm(e, stiffness, time_weight)))
        h1_ref = float(np.hypot(gram_norm(exact, mass, time_weight),
                                gram_norm(exact, stiffness, time_weight)))
        out[f"err_{name}_H1_abs"] = h1_abs
        out[f"err_{name}_H1_rel"] = _rel(h1_abs, h1_ref)

    linf_abs = float(np.linalg.norm(e, ord=np.inf))
    linf_ref = float(np.linalg.norm(exact, ord=np.inf))
    out[f"err_{name}_Linf_abs"] = linf_abs
    out[f"err_{name}_Linf_rel"] = _rel(linf_abs, linf_ref)
    return out


def stacked_blockdiag(block: Any, n_t: int) -> sp.csr_matrix:
    """Return a spatial Gram matrix repeated block-diagonally over ``n_t`` slabs."""
    return sp.block_diag([block] * n_t, format="csr").tocsr()
