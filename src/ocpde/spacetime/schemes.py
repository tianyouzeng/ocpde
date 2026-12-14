"""Time-discretization schemes that *lower* a semi-discrete parabolic PDE.

A :class:`TimeDiscretization` turns the spatial-only operators of a
semi-discrete first-order-in-time problem

    lhs_mat_1 y'(t) + lhs_mat_0 y(t) = sum_i B_i u_i(t) + f(t),   y(0) = y0,

into the stacked space-time matrices consumed by ``PDELinear``.
``lhs_mat_1`` and ``lhs_mat_0`` are arbitrary square spatial operators -- they
need *not* be a mass / stiffness matrix; both enter the lowering verbatim.
Two schemes are implemented: fully-implicit backward Euler
(:class:`BackwardEuler`) and its semi-implicit IMEX marker subclass
(:class:`SemiImplicitEuler` -- identical linear stacking; the explicit
treatment of a nonlinear remainder lives in the nonlinear spacetime lowering).

The backward-Euler lowering is::

    tau = t_final / n_t
    D   = lhs_mat_1/tau + lhs_mat_0           (diagonal block)
    S   = -lhs_mat_1/tau                      (subdiagonal coupling)
    K_stacked = blkdiag([D]*n_t) + subdiag([S]*(n_t-1))
    B_i_stacked = blkdiag([B_i^spatial]*n_t)
    R_i_stacked = kron(diag(time_weights), R_i)
    rhs[block n] = source_stacked[block n],   t_n = n*tau
    rhs[block 1] += (lhs_mat_1 @ y0) / tau

The *source* and *initial* data enter pre-discretized: the caller supplies
``source_stacked`` (the stacked per-slab discrete load, e.g. assembled by any
FEM library) and ``initial_vec`` (the free-DOF ``y0``).  No lumping happens
inside the scheme: to use a mass-lumped time derivative, pass the lumped
diagonal matrix as ``lhs_mat_1``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from ..utils.typing import SparseMatrix


# ---------------------------------------------------------------------------
# Spatial operator bundles
# ---------------------------------------------------------------------------
@dataclass
class SpatialOperators:
    """Per-slab spatial operators of the semi-discrete system.

    These are exactly the matrices a user assembles with any FEM library for
    ``lhs_mat_1 y'(t) + lhs_mat_0 y(t) = ...``; the scheme needs nothing about
    the underlying mesh / coordinates (the source and initial data enter
    :meth:`assemble_rhs` already discretized).  Neither matrix is assumed to be
    a mass / stiffness matrix -- both are used verbatim in the lowering, so any
    lumping is the caller's explicit choice of what to pass as ``lhs_mat_1``.

    Attributes
    ----------
    lhs_mat_1 : the operator multiplying ``y'`` (n_space x n_space, free DOFs).
    lhs_mat_0 : the operator multiplying ``y`` (n_space x n_space, free DOFs).
    n_space : free-DOF count per slab.
    """

    lhs_mat_1: SparseMatrix
    lhs_mat_0: SparseMatrix
    n_space: int


@dataclass
class ControlCoupling:
    """Per-slab control coupling and control-space Gram.

    Attributes
    ----------
    spatial_op : ``B_i^spatial`` mapping one slab's control (size ``m``) into
        the state-DOF space (shape ``n_space x m``).  For a distributed
        control this is the state mass ``M_op``; for a scalar boundary
        control it is a single column.
    gram : control-space Gram ``R_i`` (shape ``m x m``), per slab, *untimed*.
    gram_lump_diag : lumped diagonal of ``R_i`` (length ``m``).
    m : control spatial size.
    time_weights : optional per-slab weights ``w`` for the stacked Gram
        ``kron(diag(w), R_i)``.  ``None`` -> ``ones(n_t)`` ("drop tau").
        Pass ``scheme.time_quadrature_weights()`` for a true L^2(0,T) scaling
        (needed e.g. for scalar boundary control: ``R = tau * I``).
    """

    spatial_op: SparseMatrix
    gram: SparseMatrix
    gram_lump_diag: npt.NDArray
    m: int
    time_weights: Optional[npt.NDArray] = None


@dataclass
class BlockStructure:
    """Block layout of a stacked state operator."""

    diagonal_block: SparseMatrix
    subdiagonal_block: SparseMatrix
    n_blocks: int
    block_size: int
    diag_constant: bool = True


# ---------------------------------------------------------------------------
# Time-discretization ABC
# ---------------------------------------------------------------------------
class TimeDiscretization(ABC):
    """Lower a semi-discrete parabolic problem to stacked space-time matrices."""

    n_t: int
    t_final: float

    @property
    def tau(self) -> float:
        return self.t_final / self.n_t

    @property
    def time_grid(self) -> npt.NDArray:
        """Slab times ``t_n``."""
        return self._time_grid()

    @abstractmethod
    def _time_grid(self) -> npt.NDArray:
        raise NotImplementedError

    @abstractmethod
    def time_quadrature_weights(self) -> npt.NDArray:
        """Per-slab time-quadrature weights ``(n_t,)``."""
        raise NotImplementedError

    # -- block structure -------------------------------------------------
    @abstractmethod
    def diagonal_block(self, ops: SpatialOperators) -> SparseMatrix:
        raise NotImplementedError

    @abstractmethod
    def subdiagonal_block(self, ops: SpatialOperators) -> SparseMatrix:
        raise NotImplementedError

    def block_structure(self, ops: SpatialOperators) -> BlockStructure:
        return BlockStructure(
            diagonal_block=self.diagonal_block(ops),
            subdiagonal_block=self.subdiagonal_block(ops),
            n_blocks=self.n_t,
            block_size=ops.n_space,
            diag_constant=True,
        )

    # -- explicit lowering ----------------------------------------------
    @abstractmethod
    def assemble_state_operator(self, ops: SpatialOperators) -> SparseMatrix:
        raise NotImplementedError

    def assemble_control_op(self, c: ControlCoupling) -> SparseMatrix:
        """Stacked control coupling ``blkdiag([B_i^spatial]*n_t)``."""
        return sp.block_diag([sp.csr_matrix(c.spatial_op)] * self.n_t,
                             format="csr").tocsr()

    def assemble_control_gram(self, c: ControlCoupling) -> SparseMatrix:
        """Stacked control Gram ``kron(diag(time_weights), R_i)``."""
        w = c.time_weights
        if w is None:
            w = np.ones(self.n_t, dtype=np.float64)
        w = np.asarray(w, dtype=np.float64).reshape(-1)
        if w.shape[0] != self.n_t:
            raise ValueError(
                f"control time_weights length {w.shape[0]} != n_t {self.n_t}."
            )
        return sp.kron(sp.diags(w), sp.csr_matrix(c.gram), format="csr").tocsr()

    def assemble_control_gram_lump(self, c: ControlCoupling) -> npt.NDArray:
        """Stacked control-Gram lumped diagonal ``(w (x) gram_lump_diag)``."""
        w = c.time_weights
        if w is None:
            w = np.ones(self.n_t, dtype=np.float64)
        w = np.asarray(w, dtype=np.float64).reshape(-1)
        gl = np.asarray(c.gram_lump_diag, dtype=np.float64).reshape(-1)
        return (w[:, None] * gl[None, :]).reshape(-1)

    @abstractmethod
    def assemble_rhs(
        self,
        *,
        source_stacked: npt.NDArray,
        initial_vec: Optional[npt.NDArray],
        lhs_mat_1: SparseMatrix,
        n_space: int,
    ) -> npt.NDArray:
        """Stacked right-hand side from a pre-discretized source + initial.

        ``source_stacked`` is the length ``n_t*n_space`` stacked discrete load
        (zeros if no source); ``initial_vec`` is the free-DOF ``y0`` (or None);
        ``lhs_mat_1`` is the ``y'`` coefficient used to carry ``y0`` into the
        first slab.
        """
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Backward Euler
# ---------------------------------------------------------------------------
class BackwardEuler(TimeDiscretization):
    """Backward-Euler time stacking (right-rectangle quadrature in time)."""

    def __init__(self, n_t: int, t_final: float):
        self.n_t = int(n_t)
        self.t_final = float(t_final)

    def _time_grid(self) -> npt.NDArray:
        return np.arange(1, self.n_t + 1) * self.tau

    def time_quadrature_weights(self) -> npt.NDArray:
        return self.tau * np.ones(self.n_t, dtype=np.float64)

    # -- block structure -------------------------------------------------
    def diagonal_block(self, ops: SpatialOperators) -> SparseMatrix:
        A1 = sp.csr_matrix(ops.lhs_mat_1)
        return ((A1 / self.tau) + sp.csr_matrix(ops.lhs_mat_0)).tocsr()

    def subdiagonal_block(self, ops: SpatialOperators) -> SparseMatrix:
        A1 = sp.csr_matrix(ops.lhs_mat_1)
        return (-A1 / self.tau).tocsr()

    # -- explicit lowering ----------------------------------------------
    def assemble_state_operator(self, ops: SpatialOperators) -> SparseMatrix:
        D = self.diagonal_block(ops)
        S = self.subdiagonal_block(ops)
        sub_kron = sp.kron(
            sp.diags(np.ones(self.n_t - 1), offsets=-1,
                     shape=(self.n_t, self.n_t), format="csr"),
            S,
            format="csr",
        )
        return (sp.block_diag([D] * self.n_t, format="csr") + sub_kron).tocsr()

    def assemble_rhs(
        self,
        *,
        source_stacked: npt.NDArray,
        initial_vec: Optional[npt.NDArray],
        lhs_mat_1: SparseMatrix,
        n_space: int,
    ) -> npt.NDArray:
        rhs = np.asarray(source_stacked, dtype=np.float64).reshape(-1).copy()
        n_total = self.n_t * n_space
        if rhs.shape[0] != n_total:
            raise ValueError(
                f"source_stacked length {rhs.shape[0]} != n_t*n_space {n_total}."
            )
        if initial_vec is not None:
            y0 = np.asarray(initial_vec, dtype=np.float64).reshape(-1)
            if y0.shape[0] != n_space:
                raise ValueError(
                    f"initial length {y0.shape[0]} != n_space {n_space}."
                )
            contrib = np.asarray(
                sp.csr_matrix(lhs_mat_1) @ y0, dtype=np.float64
            ).reshape(-1)
            rhs[:n_space] += contrib / self.tau
        return rhs


# ---------------------------------------------------------------------------
# Semi-implicit (IMEX) Euler
# ---------------------------------------------------------------------------
class SemiImplicitEuler(BackwardEuler):
    """Semi-implicit (IMEX) Euler stacking for nonlinear parabolic problems.

    The *linear* stacking is identical to :class:`BackwardEuler` -- the affine
    operator ``lhs_mat_1 y' + lhs_mat_0 y`` is treated fully implicitly, giving
    the same block-lower-bidiagonal ``blkdiag(M1/tau + lhs_mat_0) +
    subdiag(-M1/tau)``.  The *nonlinear remainder* ``e(t, y, u)`` is lagged one
    step in the state, ``e(t_n, y_{n-1}, u_n)`` (explicit / "IMEX"), so the
    per-step forward solve is a single *linear* solve with the constant diagonal
    block ``M1/tau + K``.

    This class is only meaningful for :class:`TDPDENonlinear`, which
    reads the linear/nonlinear split off the per-slab
    :class:`~ocpde.problems.pde.nonlinear.PDENonlinear`
    (``linear_state_op`` / ``linear_control_ops`` / ``nonlinear_residual_fn``,
    ...).  For a purely linear PDE the IMEX and backward-Euler stackings coincide.
    """
