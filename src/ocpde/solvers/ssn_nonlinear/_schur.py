"""Matched-Schur preconditioner on the PDE Jacobians and the floored ``|A|``.

Approximates

    S = B |A|⁻¹ Bᵀ,      B = [[e_y, e_u], [0, P_A]],                       (1)

with ``|A|`` from :mod:`._block11`.  Eliminating the active multiplier from (1)
gives exactly a spatial Schur complement plus an active correction:

    S_red = e_y^hat diag(1/s_yy) e_y^hatᵀ + e_u (I - Π_A) diag(1/absA_uu) e_uᵀ  (2)
    G_A   = e_u[:, A] - e_y[:, A] diag(absA_yu_A / absA_yy_A)                (3)
    k_A   = absA_uu_A - absA_yu_A² / absA_yy_A  > 0                          (4)

with the state-side condensation over the inactive controls

    D_I     = (1 - chi_A) absA_yu / absA_uu,
    s_yy    = absA_yy - (1 - chi_A) absA_yu² / absA_uu  > 0,
    e_y^hat = e_y - e_u diag(D_I).

``S_red`` is approximated by ``P = L diag(w)⁻¹ Lᵀ``,
``L = e_y^hat diag(sigma) + diag(tau)``, with at each state DOF

    beta = diag(e_u e_uᵀ),   alpha = diag(e_u diag(1/absA_uu) e_uᵀ),
    alpha_actdel = diag(e_u (I - Π_A) diag(1/absA_uu) e_uᵀ),
    w = beta / alpha,   sigma = sqrt(w / s_yy),   tau = sqrt(w alpha_actdel).

``P`` does not depend on ``w``.  ``L`` is nonsymmetric when ``sigma`` varies,
so the spatial preconditioner receives the ``"scaled"`` factor
``L_sym = D_s e_y^hat D_s + diag(tau)``, ``D_s = diag(sqrt(sigma))``, or the
``"shifted"`` factor ``F = e_y^hat + diag(sqrt(s_yy alpha_actdel))``, applied as
``F⁻ᵀ diag(s_yy) F⁻¹``.  The shifted factor turns a jump of ``s_yy`` into a
nonnegative reaction shift.  (3) and (4) are applied exactly, with
``e_u = ∂e/∂u`` carrying its own sign (``-M`` for ``e = K y - M u - f``).

With a diagonal ``|A|`` (``absA_yu is None``): ``s_yy = absA_yy``,
``e_y^hat = e_y``, ``G_A = e_u[:, A]`` and ``k_A = absA_uu_A``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Optional, Sequence

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
from numpy.typing import NDArray

from ...preconditioners.base import Preconditioner
from ...utils.typing import SparseMatrix
from ...utils.vector import as_vector


__all__ = ["build_matched_schur"]


def build_matched_schur(
    *,
    absA_yy: NDArray,
    absA_uu: NDArray,
    absA_yu: Optional[NDArray],
    e_y: SparseMatrix,
    e_u_blocks: Sequence[SparseMatrix],
    e_u_stacked: SparseMatrix,
    num_state_dof: int,
    num_control_dof: int,
    control_block_sizes: Sequence[int],
    control_block_starts: Sequence[int],
    is_active: NDArray,
    where_active: NDArray,
    l1_mat_precond: Optional[Preconditioner],
    adjoint_precond: Optional[Preconditioner],
    l1_mat_cache: dict,
    factor_form: str = "scaled",
) -> Callable[[NDArray, NDArray], NDArray]:
    """Return the matched-Schur preconditioner ``(r, iter) -> z``.

    The spatial factor is rebuilt on every call.

    Parameters
    ----------
    absA_yy, absA_uu, absA_yu : NDArray
        Diagonals of the :class:`._block11.Block11` surrogate;
        ``absA_yu=None`` selects the diagonal path.
    e_y, e_u_blocks, e_u_stacked : SparseMatrix
        State Jacobian, and control Jacobian per block and stacked.
    num_state_dof, num_control_dof : int
        ``N_y`` and ``N_u``.
    control_block_sizes, control_block_starts : sequence of int
        Layout of the concatenated control.
    is_active, where_active : NDArray
        Active-set indicator and indices on the concatenated control.
    l1_mat_precond : Preconditioner, optional
        Receives the spatial factor via ``set_matrix``; ``None`` factors it by
        sparse LU.
    adjoint_precond : Preconditioner, optional
        Transpose solve of the factor; ``None`` reuses ``l1_mat_precond``.
    l1_mat_cache : dict
        Caller-owned record of the last factor handed to the preconditioners.
    factor_form : {"scaled", "shifted"}
        Spatial factor (module docstring).
    """
    if factor_form not in ("scaled", "shifted"):
        raise ValueError(
            f"factor_form must be 'scaled' or 'shifted'; got {factor_form!r}.")
    N_y = int(num_state_dof)
    N_u = int(num_control_dof)
    num_active = len(where_active)
    starts = tuple(control_block_starts)

    absA_yy = np.asarray(absA_yy, dtype=np.float64).reshape(-1)
    absA_uu = np.asarray(absA_uu, dtype=np.float64).reshape(-1)
    if absA_yy.shape[0] != N_y:
        raise ValueError(
            f"surrogate 'absA_yy' must have length N_y={N_y}; got {absA_yy.shape[0]}.")
    if absA_uu.shape[0] != N_u:
        raise ValueError(
            f"surrogate 'absA_uu' must have length N_u={N_u}; got {absA_uu.shape[0]}.")
    if not np.all(absA_uu > 0.0):
        raise ValueError(
            "build_matched_schur: absA_uu must be positive; pass the floored "
            "|A| of _block11.")
    absA_yu = None if absA_yu is None else np.asarray(absA_yu, dtype=np.float64).reshape(-1)
    if absA_yu is not None and not (absA_yu.shape[0] == N_y == N_u):
        raise ValueError(
            "build_matched_schur: absA_yu needs an aligned control with "
            f"len(absA_yu) == N_y == N_u; got {absA_yu.shape[0]}, {N_y}, "
            f"{N_u}.")

    chi_A = np.asarray(is_active).astype(np.float64).reshape(-1)

    # ---- state-side condensation (inactive controls only) ----------------
    if absA_yu is not None:
        D_I = (1.0 - chi_A) * absA_yu / absA_uu              # length N (aligned)
        s_yy = absA_yy - (1.0 - chi_A) * absA_yu * absA_yu / absA_uu
        e_hat_y = (scipy.sparse.csr_matrix(e_y)
                   - scipy.sparse.csr_matrix(e_u_stacked) @ scipy.sparse.diags(D_I)
                   ).tocsr()
    else:
        s_yy = absA_yy
        e_hat_y = scipy.sparse.csr_matrix(e_y)
    if not np.all(s_yy > 0.0):
        raise ValueError(
            "build_matched_schur: the condensed curvature s_yy must be "
            "positive; pass the floored |A| of _block11.")

    inv_absA_uu_inactive = (1.0 - chi_A) / absA_uu
    inv_absA_uu_all = 1.0 / absA_uu

    # beta = diag(e_u e_u^T), alpha = diag(e_u absA_uu^{-1} e_u^T),
    # alpha_actdel = diag(e_u (I-Pi_A) absA_uu^{-1} e_u^T).  All at state DOFs.
    beta = np.zeros(N_y, dtype=np.float64)
    alpha = np.zeros(N_y, dtype=np.float64)
    alpha_actdel = np.zeros(N_y, dtype=np.float64)
    for k, n_c_k in enumerate(control_block_sizes):
        sl = slice(starts[k], starts[k] + n_c_k)
        E_u_k = e_u_blocks[k]
        E_u_k_sq = E_u_k.multiply(E_u_k)
        beta += np.asarray(E_u_k_sq @ np.ones(n_c_k)).reshape(-1)
        alpha += np.asarray(E_u_k_sq @ inv_absA_uu_all[sl]).reshape(-1)
        alpha_actdel += np.asarray(E_u_k_sq @ inv_absA_uu_inactive[sl]).reshape(-1)

    if factor_form == "shifted":
        # P⁻¹ = F⁻ᵀ diag(s_yy) F⁻¹, F = e_y^hat + diag(shift).
        shift = np.sqrt(s_yy * np.maximum(alpha_actdel, 0.0))
        mat_l1 = (scipy.sparse.csr_matrix(e_hat_y)
                  + scipy.sparse.diags(shift)).tocsr()
        mid_weight = s_yy
        factor_scale = None
    else:
        coupled = alpha > 0.0
        w = np.empty(N_y, dtype=np.float64)
        if np.any(coupled):
            w[coupled] = beta[coupled] / alpha[coupled]
            w_repr = float(np.mean(w[coupled]))
        else:
            w_repr = 1.0
        w[~coupled] = w_repr

        sigma = np.sqrt(w / s_yy)
        tau = np.sqrt(w * np.maximum(alpha_actdel, 0.0))

        # P⁻¹ = D_s L_sym⁻ᵀ diag(w/sigma) L_sym⁻¹ D_s, D_s = diag(sqrt(sigma)).
        s_diag = np.sqrt(sigma)
        Ds = scipy.sparse.diags(s_diag)
        mat_l1 = (Ds @ e_hat_y @ Ds + scipy.sparse.diags(tau)).tocsr()
        mid_weight = w / sigma
        factor_scale = s_diag

    if l1_mat_precond is not None:
        if l1_mat_cache.get("mat") is not mat_l1:
            l1_mat_cache.clear()
            l1_mat_cache["mat"] = mat_l1
            l1_mat_precond.set_matrix(mat_l1)
            if adjoint_precond is not None:
                adjoint_precond.set_matrix(mat_l1)
        pre_sym = lambda x: as_vector(
            l1_mat_precond.solve(np.asarray(x).reshape(-1, 1)))
        if adjoint_precond is not None:
            pre_sym_T = lambda x: as_vector(
                adjoint_precond.solve(np.asarray(x).reshape(-1, 1)))
        else:
            pre_sym_T = pre_sym
    else:
        # No spatial preconditioner wired: exact LU of the factor and its
        # transpose.
        lu =scipy.sparse.linalg.splu(scipy.sparse.csc_matrix(mat_l1))
        pre_sym = lambda x: lu.solve(as_vector(x))
        lu_T = scipy.sparse.linalg.splu(scipy.sparse.csc_matrix(mat_l1.T))
        pre_sym_T = lambda x: lu_T.solve(as_vector(x))

    if factor_scale is None:
        def factor_apply(r_1: NDArray) -> NDArray:
            return pre_sym_T(mid_weight * pre_sym(r_1))
    else:
        def factor_apply(r_1: NDArray) -> NDArray:
            return factor_scale * pre_sym_T(
                mid_weight * pre_sym(factor_scale * r_1))

    # ---- active coupling G_A (N_y x |A|) and curvature k_A (|A|) -----------
    if num_active > 0:
        G_A = scipy.sparse.csr_matrix(e_u_stacked)[:, where_active].tocsr()
        k_A = absA_uu[where_active].copy()
        if absA_yu is not None:
            # Active DOFs condense the state out, eqs. (3)-(4); k_A is a Schur
            # complement of the SPD |A|, hence positive.
            absA_yy_act = absA_yy[where_active]
            absA_yu_act = absA_yu[where_active]
            ratio = absA_yu_act / absA_yy_act
            E_y_active = scipy.sparse.csr_matrix(e_y)[:, where_active]
            G_A = (G_A - E_y_active @ scipy.sparse.diags(ratio)).tocsr()
            k_A = k_A - absA_yu_act * absA_yu_act / absA_yy_act
        if not np.all(k_A > 0.0):
            raise ValueError(
                "build_matched_schur: the active curvature k_A must be "
                "positive; pass the floored |A| of _block11.")
    else:
        G_A = scipy.sparse.csr_matrix((N_y, 0))
        k_A = np.zeros(0, dtype=np.float64)

    def schur_system_precond(residual: NDArray, iter_current: NDArray) -> NDArray:
        residual = as_vector(residual)
        if residual.shape[0] != N_y + num_active:
            raise ValueError("Schur residual has invalid length.")
        r1_in = residual[:N_y]
        r2_in = residual[N_y:]
        # z_1 = S_red^{-1} (r_1 - G_A r_2);  z_2 = k_A r_2 - G_A^T z_1.
        r_1 = r1_in - (np.asarray(G_A @ r2_in).reshape(-1)
                       if num_active > 0 else 0.0)
        z_1 = factor_apply(r_1)
        if num_active > 0:
            r_2 = k_A * r2_in - np.asarray(G_A.T @ z_1).reshape(-1)
        else:
            r_2 = np.zeros(0, dtype=np.float64)
        return np.concatenate((z_1, r_2))

    return schur_system_precond
