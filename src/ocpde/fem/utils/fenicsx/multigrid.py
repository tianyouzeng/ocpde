"""Prebuilt geometric multigrid that consumes externally supplied prolongations.

Runs the V-cycle of :class:`GeometricMultigrid` on prolongation operators from
an external FEM stack (e.g. FEniCSx) instead of the in-tree mesh/space
hierarchy.
"""

from __future__ import annotations

from typing import Sequence

import scipy.sparse as sp

from ....preconditioners.multigrid.base import GeometricMultigrid


class PrebuiltMultigrid(GeometricMultigrid):
    """Geometric multigrid V-cycle from a pre-computed prolongation list.

    Parameters
    ----------
    prolongations_coarse_to_fine
        ``P[k]`` is the prolongation from level ``k`` (coarser) to level
        ``k + 1`` (finer), already restricted to free DOFs.  The finest
        space is the last entry; the coarsest is at index 0.
    min_coarse_size
        Stop adding coarser levels once a prolongation's coarse-side
        dimension drops below this threshold.
    n_cycles
        V-cycles per ``solve`` call (see :class:`GeometricMultigrid`).
    """

    def __init__(
        self,
        prolongations_coarse_to_fine: Sequence[sp.spmatrix | sp.sparray],
        *,
        min_coarse_size: int = 100,
        mu0: int = 2,
        smoothing_ratio: int = 2,
        n_cycles: int = 1,
    ):
        # Bypass GeometricMultigrid.__init__, which requires mesh and space
        # hierarchies.
        if int(n_cycles) < 1:
            raise ValueError("n_cycles must be a positive integer.")
        self.n_cycles = int(n_cycles)
        self.mesh_hierarchy = ()  # type: ignore[assignment]
        self.fe_space_hierarchy = ()  # type: ignore[assignment]
        self.num_mesh = len(prolongations_coarse_to_fine) + 1

        # Fine-first ordering, the convention of the GeometricMultigrid V-cycle.
        fine_first = [
            sp.csr_array(P) for P in reversed(list(prolongations_coarse_to_fine))
        ]
        kept = []
        self.mui = [mu0]
        for i, P in enumerate(fine_first):
            kept.append(P)
            self.mui.append(self.mui[i] * smoothing_ratio)
            if P.shape[1] < min_coarse_size:
                break
        self.res_free_list = kept
        # Mesh-level transposes, cached once (matrix-independent).
        self.res_free_tr_list = [sp.csr_array(P.T) for P in kept]
        self.num_grid = len(kept)
        self.level = self.num_grid
        self._compile_transfer_matvecs()

    def _construct_res_step(self, old_mesh, new_mesh):  # pragma: no cover
        raise NotImplementedError(
            "PrebuiltMultigrid receives prolongations directly; no mesh-level "
            "construction is performed."
        )

    def construct_res_list(self):  # pragma: no cover - already constructed
        return None
