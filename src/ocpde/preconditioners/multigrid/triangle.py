import numpy as np
import scipy as scp

from .base import GeometricMultigrid
from ...fem.space.triangle import TriangleFESpace
from ...fem.element.lagrange import FiniteElementLP1

from ...fem.mesh.triangle import TriangleMesh
from typing import Optional, Sequence


class TriangleP1Multigrid(GeometricMultigrid):
    """Geometric multigrid for triangular meshes with P1 Lagrange elements."""

    def __init__(
        self,
        mesh_hierarchy: Sequence[TriangleMesh],
        fe_space_hierarchy: Optional[Sequence[TriangleFESpace]] = None,
        n_cycles: int = 1,
    ):
        if fe_space_hierarchy is None:
            fe_space_hierarchy = [
                TriangleFESpace(FiniteElementLP1('LP1'), mesh) for mesh in mesh_hierarchy
            ]
        super().__init__(mesh_hierarchy, fe_space_hierarchy, n_cycles=n_cycles)

    def _construct_res_step(self, old_mesh, new_mesh):
        ii1=np.arange(0, len(old_mesh.node))
        ii2=np.arange(len(old_mesh.node), len(new_mesh.node))
        ii3=np.arange(len(old_mesh.node), len(new_mesh.node))
        ii=np.hstack((ii1,ii2,ii3))
        jj1=np.arange(0,len(old_mesh.node))
        jj2=old_mesh.nd4ed[:,0]-1
        jj3=old_mesh.nd4ed[:,1]-1
        jj=np.hstack((jj1,jj2,jj3))
        ss1=np.ones(len(old_mesh.node))
        ss2=0.5*np.ones(len(new_mesh.node)-len(old_mesh.node))
        ss3=0.5*np.ones(len(new_mesh.node)-len(old_mesh.node))
        ss=np.hstack((ss1,ss2,ss3))
        P=scp.sparse.csr_array((ss, (ii,jj)),shape=(len(new_mesh.node),len(old_mesh.node)))
        return P
