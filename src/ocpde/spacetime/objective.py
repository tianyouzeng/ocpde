"""Time-homogeneous quadratic objective for stacked parabolic OC problems.

:class:`TimeHomoQuadObjective` is the common case: every time slab shares the
*same* spatial Hessian blocks, so the stacked state / control Hessians are
block-diagonal ``H = kron(I_{n_t}, H_block)``.  The user supplies the spatial
Hessian block for a single slab (the per-slab ``d^2J/dy^2`` / ``d^2J/du^2``)
and the class tiles it across time; only the tracking *target* (the linear
term) may vary in time.

It is a thin :class:`QuadObjective` subclass.  For time-inhomogeneous objectives
(terminal-only tracking, time-varying weights, ``R = tau * I``) build a
``QuadObjective`` directly from stacked ``StateQuadTerm`` /
``ControlQuadTerm`` (see ``examples/.../parabolic_bndctrl_1d_ssn_fenicsx.py``).
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from collections.abc import Callable

from ..problems.objective.quadratic import (
    QuadObjective,
    StateQuadTerm,
    ControlQuadTerm,
)
from ..utils.typing import SparseMatrix
from .layout import SpaceTimeLayout


TargetSpec = Union[Callable[[npt.NDArray, float], npt.NDArray], npt.NDArray, None]


def _tile_block(block: SparseMatrix, n_t: int) -> SparseMatrix:
    """``kron(I_{n_t}, block)`` = blkdiag([block]*n_t)."""
    return sp.kron(sp.identity(n_t, format="csr"),
                   sp.csr_matrix(block), format="csr").tocsr()


def _tile_lump(lump: Optional[npt.NDArray], n_t: int) -> Optional[npt.NDArray]:
    if lump is None:
        return None
    return np.tile(np.asarray(lump, dtype=np.float64).reshape(-1), n_t)


def _resolve_target(target: TargetSpec, layout: SpaceTimeLayout) -> npt.NDArray:
    """Build a length ``n_t*n_space`` target vector from a homogeneous spec."""
    num_state_dof = layout.num_state_dof
    if target is None:
        return np.zeros(num_state_dof, dtype=np.float64)
    if callable(target):
        return layout.nodal_interpolation(target).reshape(-1)
    arr = np.asarray(target, dtype=np.float64).reshape(-1)
    if arr.shape[0] == num_state_dof:
        return arr
    if arr.shape[0] == layout.n_space:
        # A single spatial field broadcast to every slab.
        return np.tile(arr, layout.n_t)
    raise ValueError(
        f"state_target length {arr.shape[0]} is neither n_t*n_space "
        f"({num_state_dof}) nor n_space ({layout.n_space})."
    )


class TimeHomoQuadObjective(QuadObjective):
    """Time-homogeneous quadratic OC objective.

        J = (state_weight/2) sum_n (y_n - yd_n)^T H_y (y_n - yd_n)
          + sum_k (control_weight_k/2) sum_n u_{k,n}^T H_{u,k} u_{k,n}

    The spatial Hessian blocks ``H_y`` / ``H_{u,k}`` are identical for every
    time slab; the stacked Hessians are built as ``kron(I_{n_t}, H_block)``.

    Parameters
    ----------
    layout : SpaceTimeLayout
        Supplies ``n_t`` / ``n_space`` and (for a callable target) the
        free-DOF coordinates.
    state_hess : spatial state Hessian block ``H_y`` (n_space x n_space).
    control_hess : spatial control Hessian block ``H_{u,k}`` (m_k x m_k), or a
        sequence of one block per control.
    state_target : tracking target ``y_d``.  A callable ``(coords, t)``
        stacked over the time grid, a pre-stacked length-(n_t*n_space) array, a
        single (n_space,) spatial field broadcast to every slab, or ``None``
        (track toward zero).
    state_weight : scalar weight on the state term.
    control_weight : scalar weight on the control term, or one per control.
    state_hess_lump : optional spatial lumped diagonal of ``H_y`` (length
        n_space); the stacked lump is the tile across time.
    control_hess_lump : optional spatial lumped diagonal of ``H_{u,k}``, or one
        per control.
    """

    def __init__(
        self,
        layout: SpaceTimeLayout,
        *,
        state_hess: SparseMatrix,
        control_hess: Union[SparseMatrix, Sequence[SparseMatrix]],
        state_target: TargetSpec = None,
        state_weight: float = 1.0,
        control_weight: Union[float, Sequence[float]] = 1.0,
        state_hess_lump: Optional[npt.NDArray] = None,
        control_hess_lump: Optional[Union[npt.NDArray, Sequence[npt.NDArray]]] = None,
    ):
        n_t = layout.n_t

        # ---------------- state term ----------------
        state_mass = _tile_block(state_hess, n_t)
        target_vec = _resolve_target(state_target, layout).reshape(-1, 1)
        state_terms = [
            StateQuadTerm(
                weight=float(state_weight),
                mass_mat=state_mass,
                target_vec=target_vec,
                mass_lump_diag=_tile_lump(state_hess_lump, n_t),
            )
        ]

        # ---------------- control term(s) ----------------
        if _is_single_matrix(control_hess):
            control_blocks: list[SparseMatrix] = [control_hess]  # type: ignore[list-item]
        else:
            control_blocks = list(control_hess)  # type: ignore[arg-type]
        n_ctrl = len(control_blocks)

        weights = _as_sequence(control_weight, n_ctrl, "control_weight")
        lumps = _as_lump_sequence(control_hess_lump, n_ctrl)

        control_terms = [
            ControlQuadTerm(
                weight=float(weights[k]),
                mass_mat=_tile_block(control_blocks[k], n_t),
                mass_lump_diag=_tile_lump(lumps[k], n_t),
            )
            for k in range(n_ctrl)
        ]

        super().__init__(state_terms=state_terms, control_terms=control_terms)
        self.layout = layout


def _is_single_matrix(obj) -> bool:
    return hasattr(obj, "shape") and not isinstance(obj, (list, tuple))


def _as_sequence(value, n: int, name: str) -> list:
    if isinstance(value, (list, tuple)):
        if len(value) != n:
            raise ValueError(f"{name} must have {n} entries; got {len(value)}.")
        return list(value)
    return [value] * n


def _as_lump_sequence(value, n: int) -> list:
    if value is None:
        return [None] * n
    if isinstance(value, (list, tuple)):
        if len(value) != n:
            raise ValueError(
                f"control_hess_lump must have {n} entries; got {len(value)}."
            )
        return list(value)
    return [value] * n
