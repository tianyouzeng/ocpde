"""Schur preconditioner for the Lavrentiev mixed control--state Newton system.

The Newton matrix of :mod:`.subproblem` is the saddle system

    mat_j = [[A, B^T], [B, 0]],
    A = [[A_yy, A_yu], [A_yu^T, A_uu]],
    B = [[E_y, E_u], [W_A, eps*W_A]],                                     (1)

with ``W_A = D_A P_A`` the active rows of the diagonal state metric ``W``
(``P_A`` the ``|A| x N_y`` selector, ``D_A = diag(W[A])``).  The preconditioner
approximates ``S = B Ahat^{-1} B^T`` with ``Ahat = diag(absA_yy, absA_uu)`` the
floored ``|A|`` surrogate (:mod:`..ssn_nonlinear._block11`); the cross block
``A_yu`` is omitted from ``Ahat``.

With ``a = 1/absA_yy`` and ``c = 1/absA_uu`` the blocks of ``S`` are

    S_11 = E_y diag(a) E_y^T + E_u diag(c) E_u^T,
    S_12 = C P_A^T D_A,          C := E_y diag(a) + eps E_u diag(c),
    S_22 = D_A^2 (a_A + eps^2 c_A).                                        (2)

``S_22`` is diagonal, so the multiplier block is eliminated exactly by the 2x2
block inverse of (2).  The remaining ``S_eff = S_11 - S_12 S_22^{-1} S_21``
collapses pointwise,

    a - a^2/(a + eps^2 c)      = eps^2 / (absA_uu + eps^2 absA_yy),
    c - eps^2 c^2/(a + eps^2 c) = 1 / (absA_uu + eps^2 absA_yy),

so, dropping the ``O(eps)`` cross term ``-eps E_y diag(.) E_u^T + h.c.``,

    S_eff ~= E_y Jhat_yy^{-1} E_y^T + E_u Jhat_uu^{-1} E_u^T,
    Jhat_yy = absA_yy + chi_A * absA_uu / eps^2,
    Jhat_uu = absA_uu + chi_A * eps^2 * absA_yy.                           (3)

The spatial factor is :func:`..ssn_nonlinear._schur.build_matched_schur` with an
empty active set and the curvatures (3).  Under ``factor_form="shifted"`` it is
``E_y`` plus a nonnegative diagonal reaction shift, which keeps a stacked
space-time ``E_y`` block-bidiagonal for :class:`~ocpde.spacetime.BlkBidiagSweep`.

The dropped cross term is ``O(eps)`` relative to the kept control term, so the
approximation degrades as ``eps`` grows towards 1.  As ``eps -> 0`` the active
shift ``~ 1/eps^2`` grows without bound and the spatial preconditioner limits the
attainable ``eps``.  The control must be a single distributed block aligned with
the state (``num_control_dof == num_state_dof``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Optional, Sequence

import numpy as np
import scipy.sparse
from numpy.typing import NDArray

from ...preconditioners.base import Preconditioner
from ...utils.typing import SparseMatrix
from ...utils.vector import as_vector
from ..ssn_nonlinear._schur import build_matched_schur


__all__ = ["build_mixed_schur_precond"]


def build_mixed_schur_precond(
    *,
    absA_yy: NDArray,
    absA_uu: NDArray,
    e_y: SparseMatrix,
    e_u_blocks: Sequence[SparseMatrix],
    e_u_stacked: SparseMatrix,
    state_weights: NDArray,
    eps: float,
    num_state_dof: int,
    num_control_dof: int,
    control_block_sizes: Sequence[int],
    control_block_starts: Sequence[int],
    is_active: NDArray,
    where_active: NDArray,
    l1_mat_precond: Optional[Preconditioner],
    adjoint_precond: Optional[Preconditioner],
    l1_mat_cache: dict,
    factor_form: str = "shifted",
) -> Callable[[NDArray, NDArray], NDArray]:
    """Build the mixed-Schur preconditioner closure ``(r, iter) -> z``.

    ``r`` and ``z`` have length ``N_y + |A|`` (adjoint block, then active
    multiplier block).  ``state_weights`` is ``W``, ``is_active`` the ``0/1``
    state-DOF mask of the mixed active set and ``where_active`` its indices; the
    remaining arguments go to :func:`..ssn_nonlinear._schur.build_matched_schur`,
    which factors the spatial block by sparse LU when ``l1_mat_precond`` is None.
    """
    N_y = int(num_state_dof)
    N_u = int(num_control_dof)
    if N_u != N_y:
        raise ValueError(
            "mixed-Schur: 'y + eps*u' needs num_control_dof == num_state_dof; "
            f"got num_control_dof={N_u}, num_state_dof={N_y}."
        )
    eps = float(eps)
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and positive; got {eps!r}.")

    absA_yy = np.asarray(absA_yy, dtype=np.float64).reshape(-1)
    absA_uu = np.asarray(absA_uu, dtype=np.float64).reshape(-1)
    weights = as_vector(state_weights).astype(np.float64, copy=False)
    chi_A = np.asarray(is_active, dtype=np.float64).reshape(-1)
    where_active = np.asarray(where_active, dtype=int).reshape(-1)
    num_active = where_active.shape[0]
    eps_sq = eps * eps

    # Curvatures (3).
    jhat_yy = absA_yy + chi_A * absA_uu / eps_sq
    jhat_uu = absA_uu + chi_A * eps_sq * absA_yy
    for name, arr in (("Jhat_yy", jhat_yy), ("Jhat_uu", jhat_uu)):
        bad = np.where(~(arr > 0.0) | ~np.isfinite(arr))[0]
        if bad.size:
            raise ValueError(
                f"mixed-Schur: {name} must be finite and > 0 at every DOF; "
                f"{bad.size} entr{'y' if bad.size == 1 else 'ies'} failed "
                f"(first at index {int(bad[0])}, value {float(arr[bad[0]]):g}) "
                f"with eps={eps:g}; check the |A| surrogate or raise eps."
            )

    # Spatial factor: matched Schur on (3) with an empty active set.
    spatial_apply = build_matched_schur(
        absA_yy=jhat_yy,
        absA_uu=jhat_uu,
        absA_yu=None,
        e_y=e_y,
        e_u_blocks=e_u_blocks,
        e_u_stacked=e_u_stacked,
        num_state_dof=N_y,
        num_control_dof=N_u,
        control_block_sizes=control_block_sizes,
        control_block_starts=control_block_starts,
        is_active=np.zeros(N_u, dtype=int),
        where_active=np.zeros(0, dtype=int),
        l1_mat_precond=l1_mat_precond,
        adjoint_precond=adjoint_precond,
        l1_mat_cache=l1_mat_cache,
        factor_form=factor_form,
    )

    if num_active == 0:
        def schur_system_precond(
            residual: NDArray, iter_current: NDArray
        ) -> NDArray:
            residual = as_vector(residual)
            if residual.shape[0] != N_y:
                raise ValueError(
                    f"mixed-Schur residual must have length {N_y}; "
                    f"got {residual.shape[0]}."
                )
            return spatial_apply(residual, iter_current)

        return schur_system_precond

    # Exact elimination of the diagonal multiplier block (2).
    d_a = weights[where_active]
    s_22 = d_a * d_a * (
        1.0 / absA_yy[where_active] + eps_sq / absA_uu[where_active]
    )
    mat_c = (
        scipy.sparse.csr_matrix(e_y) @ scipy.sparse.diags(1.0 / absA_yy)
        + eps * scipy.sparse.csr_matrix(e_u_stacked)
        @ scipy.sparse.diags(1.0 / absA_uu)
    ).tocsr()
    mat_c_T = mat_c.T.tocsr()

    def schur_system_precond(
        residual: NDArray, iter_current: NDArray
    ) -> NDArray:
        residual = as_vector(residual)
        if residual.shape[0] != N_y + num_active:
            raise ValueError(
                f"mixed-Schur residual must have length {N_y + num_active}; "
                f"got {residual.shape[0]}."
            )
        r_1 = residual[:N_y]
        r_2 = residual[N_y:]
        # z_1 = S_eff^{-1} (r_1 - S_12 S_22^{-1} r_2)
        scatter = np.zeros(N_y, dtype=np.float64)
        scatter[where_active] = d_a * r_2 / s_22
        z_1 = spatial_apply(r_1 - np.asarray(mat_c @ scatter).reshape(-1),
                            iter_current)
        # z_2 = S_22^{-1} (r_2 - S_21 z_1)
        gathered = np.asarray(mat_c_T @ z_1).reshape(-1)[where_active]
        z_2 = (r_2 - d_a * gathered) / s_22
        return np.concatenate((z_1, z_2))

    return schur_system_precond
