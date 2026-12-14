"""Floored absolute value ``|A|`` of the Lagrangian Hessian ``A = J'' + H(p)``.

``A`` is indefinite for a nonconvex problem, so the block preconditioners need
an SPD surrogate with a cheap inverse and the spectrum of ``|A|``.  It is built
per DOF from the signed curvature diagonals, and the same surrogate serves the
primal-block inverse ``mat_a_solver`` and :func:`._schur.build_matched_schur`,
which keeps the two consistent.

For an aligned single-block distributed control (control DOF ``j`` paired with
state DOF ``j``) the per-DOF curvature is the symmetric 2x2 block
``T_j = [[A_yy,j, A_yu,j], [A_yu,j, A_uu,j]]`` and the surrogate is its floored
absolute value ``|T_j|``.  Otherwise it is the floored absolute value of the
two diagonals and ``absA_yu`` is ``None``.

Each eigenvalue magnitude is floored at ``floor_eps`` times the global
spectral radius.  The floored absolute value keeps every diagonal entry and
every 2x2 determinant positive, so the matched-Schur square roots and
reciprocals stay finite and the MINRES preconditioner stays SPD.  With
``A_yu = 0`` and positive diagonals above the floor, ``|A| = A``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from numpy.typing import NDArray

from ...utils.vector import as_vector


__all__ = ["Block11", "build_block11_floored_surrogate"]


@dataclass
class Block11:
    """Floored ``|A|``: its positive per-DOF diagonals and its inverse.

    ``absA_yu`` is ``None`` on the diagonal path; ``mat_a_solver`` applies
    ``|A|⁻¹`` to a stacked ``[r_y; r_u]``.
    """

    absA_yy: NDArray
    absA_uu: NDArray
    absA_yu: Optional[NDArray]
    mat_a_solver: Callable[[NDArray], NDArray]
    spectral_scale: float  # global spectral radius of the surrogate
    floor: float  # floor_eps * spectral_scale


def build_block11_floored_surrogate(
    *,
    A_yy_diag: NDArray,
    A_uu_diag: NDArray,
    A_yu_diag: Optional[NDArray] = None,
    floor_eps: float = 1e-8,
) -> Block11:
    """Build the floored ``|A|`` from the signed Lagrangian diagonals.

    Parameters
    ----------
    A_yy_diag, A_uu_diag : NDArray
        Signed diagonals of the state and control curvature of
        ``J'' + H(p)``.
    A_yu_diag : NDArray, optional
        Signed diagonal of the cross curvature for an aligned single-block
        control; ``None`` selects the diagonal path.
    floor_eps : float
        Relative floor on the eigenvalue magnitudes.
    """
    if floor_eps < 0.0:
        raise ValueError(
            f"floor_eps must be non-negative; got {floor_eps}.")
    A_yy_signed = as_vector(A_yy_diag).astype(np.float64)
    A_uu_signed = as_vector(A_uu_diag).astype(np.float64)
    N_y = A_yy_signed.shape[0]
    N_u = A_uu_signed.shape[0]
    # The degenerate-DOF guard below would silently turn NaN into 1.0, and
    # Inf would zero the preconditioned step.
    for name, arr in (("A_yy_diag", A_yy_signed), ("A_uu_diag", A_uu_signed)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(
                f"build_block11_floored_surrogate: {name} has non-finite "
                "entries; check the objective and PDE Hessians at the "
                "linearization point.")

    if A_yu_diag is None:
        return _build_diagonal(A_yy_signed, A_uu_signed, floor_eps, N_y, N_u)

    A_yu_signed = as_vector(A_yu_diag).astype(np.float64)
    if not np.all(np.isfinite(A_yu_signed)):
        raise ValueError(
            "build_block11_floored_surrogate: A_yu_diag has non-finite "
            "entries; check the objective and PDE Hessians at the "
            "linearization point.")
    if not (A_yu_signed.shape[0] == N_y == N_u):
        raise ValueError(
            "build_block11_floored_surrogate: A_yu_diag needs an aligned "
            f"control with len(A_yu_diag) == N_y == N_u; got "
            f"{A_yu_signed.shape[0]}, {N_y}, {N_u}.")
    return _build_aligned_2x2(A_yy_signed, A_yu_signed, A_uu_signed, floor_eps)


def _build_diagonal(
    A_yy_signed: NDArray, A_uu_signed: NDArray, floor_eps: float, N_y: int, N_u: int
) -> Block11:
    scale = max(
        float(np.max(np.abs(A_yy_signed))) if N_y else 0.0,
        float(np.max(np.abs(A_uu_signed))) if N_u else 0.0,
    )
    floor = floor_eps * scale
    absA_yy = np.maximum(np.abs(A_yy_signed), floor)
    absA_uu = np.maximum(np.abs(A_uu_signed), floor)
    # Guard the all-zero degenerate case (scale == 0 => floor == 0).
    absA_yy = np.where(absA_yy > 0.0, absA_yy, 1.0)
    absA_uu = np.where(absA_uu > 0.0, absA_uu, 1.0)

    def mat_a_solver(r: NDArray) -> NDArray:
        r = as_vector(r)
        z = np.empty_like(r)
        z[:N_y] = r[:N_y] / absA_yy
        z[N_y:] = r[N_y:] / absA_uu
        return z

    return Block11(absA_yy=absA_yy, absA_uu=absA_uu, absA_yu=None,
                   mat_a_solver=mat_a_solver, spectral_scale=scale, floor=floor)


def _build_aligned_2x2(
    A_yy_signed: NDArray, A_yu_signed: NDArray, A_uu_signed: NDArray, floor_eps: float
) -> Block11:
    # Eigenvalues of T_j = [[A_yy, A_yu],[A_yu, A_uu]]:  lambda+- = tr/2 +- delta,
    # delta = sqrt(((A_yy-A_uu)/2)^2 + A_yu^2).  Spectral radius = |tr/2| + delta.
    half_tr = 0.5 * (A_yy_signed + A_uu_signed)
    delta = np.sqrt((0.5 * (A_yy_signed - A_uu_signed)) ** 2 + A_yu_signed ** 2)
    lam_plus = half_tr + delta
    lam_minus = half_tr - delta

    scale = float(np.max(np.abs(half_tr) + delta)) if A_yy_signed.size else 0.0
    floor = floor_eps * scale

    abs_plus = np.maximum(np.abs(lam_plus), floor)
    abs_minus = np.maximum(np.abs(lam_minus), floor)
    # Guard all-zero degenerate DOFs (scale == 0 => floor == 0).
    abs_plus = np.where(abs_plus > 0.0, abs_plus, 1.0)
    abs_minus = np.where(abs_minus > 0.0, abs_minus, 1.0)

    # |T| = c1 I + c2 T   (any function of a symmetric 2x2 is affine in T).
    # c2 = (|lam+| - |lam-|) / (lam+ - lam-) = (|lam+| - |lam-|) / (2 delta);
    # c1 = |lam+| - c2 lam+.  Degenerate delta -> 0  =>  c2 = 0, c1 = |tr/2|.
    two_delta = 2.0 * delta
    tiny = np.finfo(np.float64).tiny
    c2 = np.where(two_delta > tiny, (abs_plus - abs_minus) / np.where(
        two_delta > tiny, two_delta, 1.0), 0.0)
    c1 = abs_plus - c2 * lam_plus

    absA_yy = c1 + c2 * A_yy_signed
    absA_yu = c2 * A_yu_signed
    absA_uu = c1 + c2 * A_uu_signed
    det = absA_yy * absA_uu - absA_yu * absA_yu   # = |lam+| |lam-| > 0 (SPD)

    N = A_yy_signed.shape[0]

    def mat_a_solver(r: NDArray) -> NDArray:
        r = as_vector(r)
        r_y = r[:N]
        r_u = r[N:]
        z = np.empty_like(r)
        z[:N] = (absA_uu * r_y - absA_yu * r_u) / det
        z[N:] = (absA_yy * r_u - absA_yu * r_y) / det
        return z

    return Block11(absA_yy=absA_yy, absA_uu=absA_uu, absA_yu=absA_yu,
                   mat_a_solver=mat_a_solver, spectral_scale=scale, floor=floor)
