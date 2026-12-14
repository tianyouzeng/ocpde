"""Algebraic multigrid preconditioner via PETSc + hypre BoomerAMG.

Wraps PETSc's ``PC`` of type ``hypre`` (``HYPREType = "boomeramg"``) behind
the :class:`Preconditioner` interface::

    state = precond.set_matrix(M)
    y     = precond.solve(r[, *state])

so it composes with :class:`ocpde.spacetime.BlkBidiagSweep` (one setup per
diagonal block).  ``set_matrix`` accepts any matrix that
``scipy.sparse.csr_matrix`` can ingest; each call builds a fresh ``PC`` and
returns its state, which is also cached for a later ``solve(r)`` without a
state argument.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from petsc4py import PETSc

from .base import Preconditioner


__all__ = ["HypreAMG"]


class HypreAMG(Preconditioner):
    """One BoomerAMG V-cycle as an OCPDE preconditioner.

    Parameters
    ----------
    **boomeramg_opts
        Optional PETSc option-database entries (without leading dash), e.g.
        ``pc_hypre_boomeramg_strong_threshold``,
        ``pc_hypre_boomeramg_coarsen_type`` (``"HMIS"``, ``"PMIS"``, ...),
        ``pc_hypre_boomeramg_interp_type`` (``"ext+i"``, ``"classical"``, ...).
    """

    def __init__(self, **boomeramg_opts: Any):
        self._opts: dict[str, Any] = dict(boomeramg_opts)
        # State of the latest ``set_matrix``, used by ``solve(r)`` without one.
        self._default_state: tuple[PETSc.PC, PETSc.Vec, PETSc.Vec] | None = None
        # Not the AMG level count, which petsc4py does not expose.
        self.level: int = 0

    # ------------------------------------------------------------------
    @staticmethod
    def _to_petsc_mat(matrix: Any) -> PETSc.Mat:
        M_csr = sp.csr_matrix(matrix)
        Mp = PETSc.Mat().createAIJ(
            size=M_csr.shape,
            csr=(
                M_csr.indptr.astype(PETSc.IntType, copy=False),
                M_csr.indices.astype(PETSc.IntType, copy=False),
                M_csr.data.astype(PETSc.RealType, copy=False),
            ),
        )
        Mp.assemble()
        return Mp

    def _build_state(
        self, Mp: PETSc.Mat
    ) -> tuple[PETSc.PC, PETSc.Vec, PETSc.Vec]:
        pc = PETSc.PC().create()
        pc.setOperators(Mp)
        pc.setType("hypre")
        pc.setHYPREType("boomeramg")
        if self._opts:
            prefix = f"_ocpde_amg_{id(pc)}_"
            pc.setOptionsPrefix(prefix)
            opts = PETSc.Options()
            for k, v in self._opts.items():
                opts[prefix + k] = v
            pc.setFromOptions()
        pc.setUp()
        b = Mp.createVecRight()
        x = Mp.createVecRight()
        return (pc, b, x)

    # ------------------------------------------------------------------
    # OCPDE Preconditioner interface
    # ------------------------------------------------------------------
    def set_matrix(
        self, matrix: Any, *args: Any, **kwargs: Any
    ) -> tuple[PETSc.PC, PETSc.Vec, PETSc.Vec]:
        """Build (and cache) a BoomerAMG hierarchy for ``matrix``.

        Returns the state tuple ``(pc, b, x)`` to pass back into ``solve``.
        """
        Mp = self._to_petsc_mat(matrix)
        state = self._build_state(Mp)
        self._default_state = state
        return state

    def solve(
        self, rhs: Any, *args: Any, **kwargs: Any
    ) -> np.ndarray:
        """Apply one BoomerAMG V-cycle to ``rhs``.

        Uses the positional state ``(pc, b, x)`` when given, else that of the
        latest ``set_matrix``.  Returns a column vector of shape ``(N, 1)``.
        """
        if len(args) >= 3 and args[0] is not None:
            pc, b, x = args[0], args[1], args[2]
        else:
            assert self._default_state is not None, (
                "HypreAMG.solve called before set_matrix."
            )
            pc, b, x = self._default_state
        r = np.asarray(rhs, dtype=np.float64).reshape(-1)
        b.array[:] = r
        pc.apply(b, x)
        return np.asarray(x.array, dtype=np.float64).copy().reshape(-1, 1)
