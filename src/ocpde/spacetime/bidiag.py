"""Block-bidiagonal time sweeps for stacked parabolic operators.

A backward-Euler stacked state operator ``K`` is block lower-bidiagonal with
equal-size blocks, ``blkdiag(D_n) + subdiag(S_n)``.  The forward sweep

    x_n = D_n^{-1} (b_n - S_n x_{n-1}),    n = 0, ..., n_t - 1,

solves ``K x = b``; the backward sweep solves ``K^T x = b`` with ``D_n^{-T}``
and the transposed sub-diagonal blocks.  Each diagonal-block solve is delegated
to a block solver, and the sweep is exactly as accurate as that block solver:
over one multigrid V-cycle it is a preconditioner, over a
:class:`~ocpde.preconditioners.direct.DirectSpatialSolver` or a
:class:`~ocpde.preconditioners.krylov.KrylovSpatialSolver` it is a solve.

``set_matrix`` always receives the forward matrix ``K``.  A transpose sweep
applies its block solver as ``D_n^{-T}``, so the block solver owns that
transposition: a V-cycle of ``D_n`` is preconditioner-quality for ``D_n^T``,
while an exact block solve must be the transpose-aware one.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import scipy.sparse as sp

from ..preconditioners.base import Preconditioner
from ..preconditioners.direct import DirectSpatialSolver
from ..utils.fast_csr import as_kernel_csr


class BlkBidiagSweep(Preconditioner):
    """Forward or transpose block-bidiagonal sweep over a block solver.

    ``set_matrix`` sets the block solver up on the diagonal blocks of the
    forward matrix (also for ``transpose=True``); ``solve`` runs the sweep.

    Parameters
    ----------
    block_solver : Preconditioner
        Diagonal-block solver with explicit state (``state = set_matrix(D)``,
        ``solve(r, *state)``): a V-cycle, :class:`DirectSpatialSolver` or
        :class:`KrylovSpatialSolver`.  Under ``transpose=True`` its ``solve``
        stands for ``D^{-T}``.
    n_blocks, block_size : int
        Block layout of the stacked operator.
    transpose : bool
        Run the backward sweep for ``K^T`` (``pde.adjoint_precond`` /
        ``pde.adjoint_solver``) instead of the forward one for ``K``.
    assume_constant_diag : bool
        Set the block solver up (and take the sub-diagonal block) once, from
        blocks ``(0, 0)`` / ``(1, 0)``.  Safe only when the diagonal blocks are
        truly constant (``K_stacked``); keep ``False`` for the SSN Schur
        factor, whose diagonal blocks vary with the active set.
    setup_from : BlkBidiagSweep, optional
        Twin on the same block solver, block layout and
        ``assume_constant_diag`` (the forward sweep of a transpose one); when
        it holds the matrix :meth:`set_matrix` gets, its per-block setup is
        reused.
    """

    def __init__(
        self,
        block_solver,
        *,
        n_blocks: int,
        block_size: int,
        transpose: bool = False,
        assume_constant_diag: bool = False,
        setup_from: Optional["BlkBidiagSweep"] = None,
    ):
        self.block_solver = block_solver
        self.n_blocks = int(n_blocks)
        self.block_size = int(block_size)
        self.transpose = bool(transpose)
        self.assume_constant_diag = bool(assume_constant_diag)
        if setup_from is not None and (
            setup_from.block_solver is not block_solver
            or (setup_from.n_blocks, setup_from.block_size,
                setup_from.assume_constant_diag)
            != (self.n_blocks, self.block_size, self.assume_constant_diag)
        ):
            raise ValueError(
                "BlkBidiagSweep: setup_from must share the block solver, the "
                "block layout and assume_constant_diag."
            )
        self._setup_from = setup_from

        # Identity-checked strong reference to the last matrix seen by
        # set_matrix: an ``id()``-keyed sentinel would let a freed matrix's
        # id be reused, silently skipping the setup.
        self._matrix = None
        self._diag_states: list = []   # per-block block-solver states
        self._subblocks: list = []     # per-block (i, i-1) sub-diagonal blocks
        self._subblocks_tr: list = []  # lazy S^T cache, reset by set_matrix
        self._subblocks_mv: list = []  # kernel-wrapped S, reset by set_matrix

    # ------------------------------------------------------------------
    def set_matrix(self, matrix, *args, **kwargs):
        if matrix is self._matrix and self._diag_states:
            return
        src = self._setup_from
        if src is not None and matrix is src._matrix and src._diag_states:
            self._diag_states = src._diag_states
            self._subblocks = src._subblocks
            self._subblocks_mv = src._subblocks_mv
            self._subblocks_tr = [None] * len(self._subblocks)
            self._matrix = matrix
            return
        L = sp.csr_matrix(matrix)
        bs = self.block_size
        n = self.n_blocks

        if self.assume_constant_diag:
            D0 = L[0:bs, :][:, 0:bs].tocsr()
            self._diag_states = [self.block_solver.set_matrix(D0)]
            if n > 1:
                S = L[bs:2 * bs, :][:, 0:bs].tocsr()
            else:
                S = None
            self._subblocks = [S]
        else:
            states: list = []
            subblocks: list = []
            for i in range(n):
                sl = slice(i * bs, (i + 1) * bs)
                Di = L[sl, :][:, sl].tocsr()
                states.append(self.block_solver.set_matrix(Di))
                if i > 0:
                    sl_prev = slice((i - 1) * bs, i * bs)
                    subblocks.append(L[sl, :][:, sl_prev].tocsr())
                else:
                    subblocks.append(None)
            self._diag_states = states
            self._subblocks = subblocks
        self._check_coupling_present()
        # Tying the transpose cache's lifetime to set_matrix keeps it correct
        # for iteration-dependent operators (nonlinear PDEs, the SSN Schur
        # factor), not just constant linear-PDE stacks.
        self._subblocks_tr = [None] * len(self._subblocks)
        self._subblocks_mv = [
            None if S is None else as_kernel_csr(S) for S in self._subblocks
        ]
        self._matrix = matrix

    def _check_coupling_present(self) -> None:
        """Raise when every extracted sub-diagonal block is empty.

        A transposed (upper-bidiagonal) matrix has empty sub-diagonal blocks and
        would turn the sweep into block Jacobi.
        """
        if self.n_blocks > 1 and all(
            S is None or S.nnz == 0 for S in self._subblocks
        ):
            raise ValueError(
                "BlkBidiagSweep.set_matrix: all sub-diagonal blocks are empty; "
                "pass the forward (block lower-bidiagonal) matrix, also for "
                "transpose=True."
            )

    # ------------------------------------------------------------------
    def _diag_state(self, i: int):
        return self._diag_states[0] if self.assume_constant_diag \
            else self._diag_states[i]

    def _subblock_mv(self, i: int):
        """Kernel-wrapped sub-diagonal block at row ``i`` (mat-vec only)."""
        return self._subblocks_mv[0] if self.assume_constant_diag \
            else self._subblocks_mv[i]

    def _subblock_tr(self, i: int):
        """Transpose of the row-``i`` sub-diagonal block, cached until set_matrix."""
        j = 0 if self.assume_constant_diag else i
        S_tr = self._subblocks_tr[j]
        if S_tr is None:
            S_tr = as_kernel_csr(self._subblocks[j].T)
            self._subblocks_tr[j] = S_tr
        return S_tr

    def _substitute(self, rhs, transpose: bool) -> np.ndarray:
        assert self._diag_states, "set_matrix must be called before solve."
        rhs = np.asarray(rhs).reshape(-1)
        x = np.zeros_like(rhs)
        bs = self.block_size
        n = self.n_blocks
        if not transpose:
            # Lower block-bidiagonal forward substitution.
            for i in range(n):
                sl = slice(i * bs, (i + 1) * bs)
                r = rhs[sl].copy()
                if i > 0:
                    r = r - self._subblock_mv(i) @ x[(i - 1) * bs:i * bs]
                y = self.block_solver.solve(r.reshape(-1, 1), *self._diag_state(i))
                x[sl] = np.asarray(y).reshape(-1)
        else:
            # Upper block-bidiagonal back substitution (K^T).
            for i in range(n - 1, -1, -1):
                sl = slice(i * bs, (i + 1) * bs)
                r = rhs[sl].copy()
                if i < n - 1:
                    # superdiagonal of K^T at (i, i+1) is (subblock at i+1)^T.
                    r = r - self._subblock_tr(i + 1) @ x[(i + 1) * bs:(i + 2) * bs]
                y = self.block_solver.solve(r.reshape(-1, 1), *self._diag_state(i))
                x[sl] = np.asarray(y).reshape(-1)
        return x

    def solve(self, rhs, *args, **kwargs):
        return self._substitute(rhs, self.transpose)


# ---------------------------------------------------------------------------
# Wiring shared by TDPDELinear.discretize and TDPDENonlinear.discretize
# ---------------------------------------------------------------------------
def _spatial_backends(spatial_precond, spatial_default_solver):
    """Return the forward / transpose block solvers of the precond role.

    A V-cycle of ``D`` preconditions ``D^T`` as well; an exact factor of ``D``
    is the wrong operator for ``D^T``, so the transpose role factors ``D^T``.
    """
    if spatial_default_solver is None:
        return spatial_precond, spatial_precond
    return (DirectSpatialSolver(spatial_default_solver),
            DirectSpatialSolver(spatial_default_solver, transpose=True))


def _precond_sweeps(backend, adjoint_backend, n_blocks, block_size, adjoint):
    """Return the forward sweep and, when ``adjoint``, its transpose twin."""
    fwd = BlkBidiagSweep(backend, n_blocks=n_blocks, block_size=block_size)
    if not adjoint:
        return fwd, None
    adj = BlkBidiagSweep(
        adjoint_backend, n_blocks=n_blocks, block_size=block_size,
        transpose=True,
        setup_from=fwd if adjoint_backend is backend else None,
    )
    return fwd, adj
