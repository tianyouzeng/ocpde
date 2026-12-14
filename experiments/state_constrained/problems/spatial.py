"""Build-once P1-triangle FEM data for the shared benchmark domain.

The homogeneous-Dirichlet unit-square bundle carries the operators the
problem modules assemble from, plus the consistent mass and the stiffness
for the error norms, and builds its geometric multigrid lazily: only the
"multigrid" solver family (my / lav / alm) needs the hierarchy.  The V-cycle
is Chebyshev-smoothed, robust under the eps^{-1}-scaled active-set reaction
shifts of the Moreau--Yosida / Lavrentiev stages.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Optional

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from ocpde.fem.utils.unit_square_tri_mesh_p1 import UnitSquareTriMeshP1
from ocpde.preconditioners.multigrid import TriangleP1ChebyshevMultigrid

# The Chebyshev-GMG configuration of every multigrid-family run.
CHEBY_DEGREE = 10
N_VCYCLES = 2


def _chebyshev_mg(fem: Any) -> TriangleP1ChebyshevMultigrid:
    mg = TriangleP1ChebyshevMultigrid(
        fem.mesh_list, fem.fe_space_list,
        cheby_degree=CHEBY_DEGREE, n_cycles=N_VCYCLES,
    )
    mg.construct_res_list()
    return mg


@dataclass
class DirichletFEM:
    """Homogeneous-Dirichlet unit-square bundle (SCD1; SCD2's spatial part)."""

    n_space: int
    free_coords: NDArray            # (n_space, 2) free-DOF coordinates
    nodes_all: NDArray              # (n_node, 2) all node coordinates
    elem: NDArray                   # (n_elem, 3) triangle connectivity, 0-based
    free_dof: NDArray               # free-DOF indices into the full node set
    m_x: NDArray                    # spatial lumped-mass diagonal
    M_x: sp.spmatrix                # diag(m_x)
    K_x: sp.spmatrix                # stiffness
    M_cons: sp.spmatrix             # consistent spatial mass
    reaction_diffusion: sp.spmatrix  # K_x + diag(m_x)  (-Delta + 1, lumped)
    _fem: Any = field(repr=False, default=None)
    _mg: Optional[TriangleP1ChebyshevMultigrid] = field(repr=False, default=None)
    #: Seconds :meth:`multigrid` took to build the hierarchy (0 until built).
    t_multigrid_s: float = 0.0

    @property
    def built_multigrid(self) -> Optional[TriangleP1ChebyshevMultigrid]:
        """The multigrid :meth:`multigrid` built, ``None`` before."""
        return self._mg

    def multigrid(self) -> TriangleP1ChebyshevMultigrid:
        """Construct (once) and return the Chebyshev-smoothed V-cycle."""
        if self._mg is None:
            t0 = perf_counter()
            self._mg = _chebyshev_mg(self._fem)
            self.t_multigrid_s = perf_counter() - t0
        return self._mg


def build_dirichlet(discret_level: int) -> DirichletFEM:
    """Build the P1 operators on ``(0,1)^2`` with homogeneous Dirichlet conditions."""
    fem = UnitSquareTriMeshP1(discret_level=discret_level)
    K_x = sp.csr_matrix(fem.stiffness_free(lambda x: np.eye(2)))
    m_x = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
    M_x = sp.diags(m_x).tocsr()
    return DirichletFEM(
        n_space=int(fem.num_free_dof),
        free_coords=np.asarray(fem.node[fem.free_dof, :], dtype=np.float64),
        nodes_all=np.asarray(fem.node, dtype=np.float64),
        # fem.elem is 1-based.
        elem=np.asarray(fem.elem, dtype=np.intp) - 1,
        free_dof=np.asarray(fem.free_dof, dtype=np.intp),
        m_x=m_x,
        M_x=M_x,
        K_x=K_x,
        M_cons=sp.csr_matrix(fem.mass_free()),
        reaction_diffusion=(K_x + M_x).tocsr(),
        _fem=fem,
    )
