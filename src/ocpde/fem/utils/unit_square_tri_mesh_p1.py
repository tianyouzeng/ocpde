"""High-level convenience wrapper around the P1-triangular FEM stack on
the unit square ``[0, 1]^2`` with homogeneous Dirichlet boundary.

Bundles together the coarse partition, mesh hierarchy, FE-space hierarchy,
assembler, and free-DOF restriction, so ``K``, ``M``, the lumped ``M`` and the
load vector are available directly on the free DOFs.
"""

from collections.abc import Callable
from typing import Optional

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from ..assembly.triangle_p1 import TriangleP1Assembler
from ..domain.base import CoarsePartition
from ..domain.unit_square import UnitSquareTriPartitionDirichlet
from ..element.lagrange import FiniteElementLP1
from ..mesh.triangle_ops import TriangleMeshBuilder, UniformTriangleRefiner
from ..space.triangle import TriangleFESpace


class UnitSquareTriMeshP1:
    """P1 triangular FEM on the unit square with Dirichlet boundary.

    Holds the ``discret_level + 1`` refined meshes ``mesh_list`` with their
    ``fe_space_list``, and on the finest mesh the interior (free) DOFs
    ``free_dof``, ``node``, ``elem`` and the ``assembler``.
    """

    def __init__(
        self,
        discret_level: int = 6,
        coarse_partition: Optional[CoarsePartition] = None,
    ):
        if coarse_partition is None:
            coarse_partition = UnitSquareTriPartitionDirichlet()
        mesh_initializer = TriangleMeshBuilder(coarse_partition)
        mesh_refiner = UniformTriangleRefiner()
        init_mesh = mesh_initializer.initialize_mesh()
        mesh_list = mesh_refiner.refine_mesh(init_mesh, discret_level)
        assert mesh_list is not None, "Mesh refinement failed."
        self.mesh_list = mesh_list
        self.fe_space_list = [
            TriangleFESpace(FiniteElementLP1("LP1"), self.mesh_list[i])
            for i in range(discret_level + 1)
        ]
        self.assembler = TriangleP1Assembler(
            mesh_trial=self.mesh_list[-1],
            mesh_test=self.mesh_list[-1],
            fe_trial=FiniteElementLP1("LP1"),
            fe_test=FiniteElementLP1("LP1"),
        )
        self.node = self.mesh_list[-1].node
        self.elem = self.mesh_list[-1].elem
        self.free_dof = self.fe_space_list[-1].get_freeDof()
        self.num_free_dof = len(self.free_dof)

    # ------------------------------------------------------------------
    # Full-DOF accessors (matrices/vectors over all nodes)
    # ------------------------------------------------------------------
    def get_mass_matrix(self) -> sp.csr_array:
        return sp.csr_array(self.assembler.get_mass_matrix())

    def get_stiffness_matrix(
        self,
        diffusion_func: Callable[[npt.NDArray], npt.NDArray] = lambda x: np.eye(2),
    ) -> sp.csr_array:
        return sp.csr_array(self.assembler.get_stiffness_matrix(diffusion_func))

    def get_rhs_vec(self, func: Callable[[npt.NDArray], npt.NDArray]) -> npt.NDArray:
        return self.assembler.get_rhs_vec(func)

    def nodal_interpolation(
        self, func: Callable[[npt.NDArray], npt.NDArray]
    ) -> npt.NDArray:
        return func(self.node).reshape(-1, 1)

    # ------------------------------------------------------------------
    # Free-DOF accessors (interior rows/cols only)
    # ------------------------------------------------------------------
    def _restrict(self, A) -> sp.csr_array:
        """Restrict ``A`` to free DOFs. Accepts both ``sparray`` and ``spmatrix``."""
        A_arr = sp.csr_array(A) if not isinstance(A, sp.csr_array) else A
        return A_arr[self.free_dof, :][:, self.free_dof]

    def mass_free(self) -> sp.csr_array:
        return self._restrict(self.get_mass_matrix())

    def stiffness_free(
        self,
        diffusion_func: Callable[[npt.NDArray], npt.NDArray] = lambda x: np.eye(2),
    ) -> sp.csr_array:
        return self._restrict(self.get_stiffness_matrix(diffusion_func))

    def mass_lumped_free(self) -> sp.csr_array:
        """Row-sum lumped mass matrix restricted to free DOFs."""
        M_full = self.get_mass_matrix()
        lump_vec = np.asarray(M_full.sum(axis=1)).reshape(-1)
        M_lump_full = sp.diags_array(lump_vec, format="csr")
        return self._restrict(M_lump_full)

    def rhs_vec_free(
        self, func: Callable[[npt.NDArray], npt.NDArray]
    ) -> npt.NDArray:
        """Load vector ``∫ f φ_i`` restricted to free DOFs, as a 1-D array."""
        return np.asarray(self.get_rhs_vec(func)[self.free_dof, :]).reshape(-1)

    def nodal_interpolation_free(
        self, func: Callable[[npt.NDArray], npt.NDArray]
    ) -> npt.NDArray:
        """Nodal interpolant on free DOFs, returned as ``(num_free_dof, 1)``."""
        return np.asarray(self.nodal_interpolation(func)[self.free_dof, :])


