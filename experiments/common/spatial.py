"""Build-once P1-triangle FEM data per mesh level.

:func:`build_spatial` assembles, for one mesh level on one domain, the stiffness
``K`` (SPD), the consistent mass ``M_cons``, the lumped mass ``M_lump`` (and its
diagonal) and the free-DOF coordinates.  :meth:`SpatialFEM.multigrid` builds the
geometric-multigrid transfer operators at its first call, which only the
multigrid family's PDE wiring makes (``t_multigrid_s``); the solver's
``set_matrix`` then sets up the coarse operators.

Two domains, both with homogeneous Dirichlet boundaries:

* ``"unit_square"``  -- ``(0,1)^2`` (UCD1, UCD3, CCD1, CCD3).
* ``"square_m1p1"``  -- ``(-1,1)^2`` (UCD2, CCD2; parabolic, ``d = 2``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Optional

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from ocpde.fem.domain.unit_square import UnitSquareTriPartitionDirichlet
from ocpde.fem.utils.unit_square_tri_mesh_p1 import UnitSquareTriMeshP1
from ocpde.preconditioners.multigrid import TriangleP1Multigrid


class _MinusOneOneSquareDirichlet(UnitSquareTriPartitionDirichlet):
    """Coarse partition for ``(-1,1)^2``."""

    node = np.array(([-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]),
                    dtype="float")


@dataclass
class SpatialFEM:
    """Spatial FEM operators for one mesh level (geometric MG built on demand)."""

    n_dof: int
    K: sp.spmatrix              # stiffness (SPD)  -- the discrete -Delta
    M_cons: sp.spmatrix         # consistent mass
    M_lump: sp.spmatrix         # lumped (diagonal) mass
    M_lump_diag: NDArray        # diagonal of M_lump
    coords: NDArray             # (n_dof, dim) free-DOF coordinates
    _fem: Any = field(repr=False, default=None)
    _mg: Optional[TriangleP1Multigrid] = field(repr=False, default=None)
    #: Seconds :meth:`multigrid` took to build the hierarchy (0 until built).
    t_multigrid_s: float = 0.0

    def mass(self, lumped: bool) -> sp.spmatrix:
        return self.M_lump if lumped else self.M_cons

    def load_vector(self, node_fn: Any) -> NDArray:
        """Return the free-DOF load vector ``int f v`` of ``node_fn``.

        ``node_fn(node)`` returns an ``(n_node, 1)`` array.
        """
        return np.asarray(self._fem.rhs_vec_free(node_fn), dtype=np.float64).reshape(-1)

    def nodal_interpolation(self, node_fn: Any) -> NDArray:
        """Return the free-DOF nodal interpolant of ``node_fn(node) -> (n_node, 1)``."""
        return np.asarray(
            self._fem.nodal_interpolation_free(node_fn), dtype=np.float64
        ).reshape(-1)

    @property
    def built_multigrid(self) -> Optional[TriangleP1Multigrid]:
        """The multigrid :meth:`multigrid` built, ``None`` before."""
        return self._mg

    def multigrid(self) -> TriangleP1Multigrid:
        """Construct (once) and return the geometric-multigrid V-cycle."""
        if self._mg is None:
            t0 = perf_counter()
            mg = TriangleP1Multigrid(self._fem.mesh_list, self._fem.fe_space_list)
            mg.construct_res_list()
            self._mg = mg
            self.t_multigrid_s = perf_counter() - t0
        return self._mg


def build_spatial(discret_level: int, *, domain: str) -> SpatialFEM:
    """Assemble the spatial operators for ``domain`` at ``discret_level``."""
    if domain == "unit_square":
        fem = UnitSquareTriMeshP1(discret_level=discret_level)
        K = sp.csr_matrix(fem.stiffness_free())
    elif domain == "square_m1p1":
        fem = UnitSquareTriMeshP1(discret_level=discret_level,
                                  coarse_partition=_MinusOneOneSquareDirichlet())
        K = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
    else:
        raise ValueError(f"unknown domain {domain!r}; "
                         "use 'unit_square' or 'square_m1p1'.")

    M_cons = sp.csr_matrix(fem.mass_free())
    M_lump = sp.csr_matrix(fem.mass_lumped_free())
    M_lump_diag = np.asarray(M_lump.diagonal(), dtype=np.float64)
    coords = np.asarray(fem.node[fem.free_dof, :], dtype=np.float64)

    return SpatialFEM(
        n_dof=int(K.shape[0]), K=K, M_cons=M_cons, M_lump=M_lump,
        M_lump_diag=M_lump_diag, coords=coords, _fem=fem,
    )
