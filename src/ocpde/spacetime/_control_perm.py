"""Block-major (global) <-> slab-major control permutation.

The stacked space-time control layout is *block-major*: control block ``k``
occupies a contiguous range of size ``n_t*m_k``, slab-major inside (see
:class:`SpaceTimeLayout`).  Per-slab objects (a slab objective, a spatial
PDE) instead see the *slab-major* control ``u_n = [u_{1,n}; ...; u_{K,n}]``
(blocks concatenated at one time).  This module holds the permutation between
the two, shared by :class:`~ocpde.spacetime.TimeIntObjective` and
:class:`~ocpde.spacetime.TDPDENonlinear`.

For a single control block (``K <= 1``) the two layouts coincide and the
permutation is the identity (``perm``/``perm_mat`` are ``None``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp


@dataclass(frozen=True)
class ControlPermutation:
    """Gather/scatter between the global (block-major) and slab-major layouts.

    ``perm[s] = g`` (slab-major index ``s`` reads the global index ``g``) and
    ``perm_mat`` is the same permutation as a CSR matrix ``P`` (rows
    slab-major, columns global: ``P @ u_global = u_slab_major``); both are
    ``None`` for the identity (``K <= 1``).  ``m_slab = sum_k m_k`` and
    ``n_ctrl = n_t * m_slab``.
    """

    n_t: int
    m_sizes: tuple[int, ...]
    m_slab: int
    n_ctrl: int
    perm: Optional[npt.NDArray]
    perm_mat: Optional[sp.csr_matrix]

    def gather(self, u_vec: npt.NDArray) -> npt.NDArray:
        """Global (block-major) -> slab-major."""
        return u_vec if self.perm is None else u_vec[self.perm]

    def scatter(self, v_slab: npt.NDArray) -> npt.NDArray:
        """Slab-major -> global (block-major)."""
        if self.perm is None:
            return v_slab
        out = np.empty_like(v_slab)
        out[self.perm] = v_slab
        return out


def build_control_permutation(
    n_t: int, m_sizes: Sequence[int]
) -> ControlPermutation:
    """Build the block-major <-> slab-major :class:`ControlPermutation`.

    Global index of (block k, slab n, local i): ``start_k + n*m_k + i``;
    slab-major index: ``n*m_slab + offset_k + i``.  ``perm[s] = g``.
    """
    n_t = int(n_t)
    m_sizes = tuple(int(m) for m in m_sizes)
    m_slab = int(sum(m_sizes))
    n_ctrl = n_t * m_slab

    perm: Optional[npt.NDArray] = None
    perm_mat: Optional[sp.csr_matrix] = None
    if len(m_sizes) > 1:
        perm = np.empty(n_ctrl, dtype=np.intp)
        start_k = 0
        offset_k = 0
        for m_k in m_sizes:
            for n in range(n_t):
                s0 = n * m_slab + offset_k
                perm[s0:s0 + m_k] = start_k + n * m_k + np.arange(m_k)
            start_k += n_t * m_k
            offset_k += m_k
        perm_mat = sp.csr_matrix(
            (np.ones(n_ctrl), (np.arange(n_ctrl), perm)),
            shape=(n_ctrl, n_ctrl))
    return ControlPermutation(
        n_t=n_t, m_sizes=m_sizes, m_slab=m_slab, n_ctrl=n_ctrl,
        perm=perm, perm_mat=perm_mat)
