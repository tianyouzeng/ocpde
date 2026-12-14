# 2D finite element space base class.
# Copyright @ Zhiyu Tan-Nov. 11, 2022.
# ==================================================================================
from abc import ABC

import numpy as np

from ..element.base import FiniteElement
from ..mesh.base import Mesh
from .base import FESpace


class FESpace2D(FESpace, ABC):
    """
    Abstract base class for finite element spaces on 2D meshes.

    Assumes the mesh exposes ``node``, ``elem``, ``nd4ed`` (with 1-based
    indices), ``dirichlet_ed`` and ``neumann_ed``, and that ``fem.dof`` is a
    length-3 array ``[vertex_dof, edge_dof, cell_dof]``. Vertex / edge counts
    per cell are read from ``mesh.n_local_vertices`` and ``mesh.n_local_edges``,
    so this class supports any 2D cell shape (triangles, quadrilaterals, ...).

    Concrete subclasses only need to implement the basis-function evaluation
    methods that are tied to the cell shape and reference element.
    """

    def __init__(self, fem: FiniteElement, mesh: Mesh):
        super().__init__(fem, mesh)

    def _compute_space_dim(self) -> int:
        fem = self.space_fem
        mesh = self.space_mesh
        Nn = mesh.node.shape[0]
        Ne = mesh.nd4ed.shape[0]
        NT = mesh.elem.shape[0]
        return int(fem.dof[0] * Nn + fem.dof[1] * Ne + fem.dof[2] * NT)

    def dof_management(self):
        """
        Return the local-to-global dof map of the finite element space.
        """
        # ---------------------------------------------------------------------------
        fem = self.space_fem
        mesh = self.space_mesh
        Nn = mesh.node.shape[0]
        NT = mesh.elem.shape[0]
        Ne = mesh.nd4ed.shape[0]
        nlv = mesh.n_local_vertices
        nle = mesh.n_local_edges
        # ---------------------------------------------------------------------------
        # the following part works in python 3.9 and numpy 1.23.4 but not for numpy 1.19.2
        free_base = np.hstack((np.kron(Nn * np.arange(fem.dof[0]), np.ones((1, nlv))),
                               np.kron(Nn * fem.dof[0] + Ne * np.arange(fem.dof[1]), np.ones((1, nle))),
                               np.kron(Nn * fem.dof[0] + Ne * fem.dof[1] + NT * np.arange(fem.dof[2]),
                                       np.ones((1, 1)))))
        free_deg = np.ones((NT, 1)) @ free_base + np.hstack((np.kron(np.ones((1, fem.dof[0])), mesh.elem),
                                                             np.kron(np.ones((1, fem.dof[1])), mesh.elem),
                                                             np.kron(np.ones((1, fem.dof[2])),
                                                                     np.array([np.arange(NT) + 1]).T)))
        return free_deg.astype(int)

    def get_freeDof(self):
        dim = self.space_dim
        Nn = self.space_mesh.node.shape[0]
        Ne = self.space_mesh.nd4ed.shape[0]
        bd_ed = np.hstack((self.space_mesh.dirichlet_ed.transpose().squeeze(), self.space_mesh.neumann_ed.transpose().squeeze())).astype(int)
        free_base = np.hstack((np.kron(Nn * np.arange(self.space_fem.dof[0]), np.ones((1, len(bd_ed)))),
                            np.kron(Nn * self.space_fem.dof[0] + Ne * np.arange(self.space_fem.dof[1]),
                                    np.ones((1, len(bd_ed))))))
        un_freedom = free_base + np.hstack((np.kron(np.ones((1, self.space_fem.dof[0])), self.space_mesh.nd4ed[bd_ed - 1, 0]),
                                            np.kron(np.ones((1, self.space_fem.dof[1])), bd_ed)))
        un_freedom = un_freedom.astype(int)
        return np.setdiff1d(np.arange(dim, dtype=int) + 1, un_freedom[0])-1
