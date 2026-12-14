# This subroutine is used to define the triangle mesh class.
# Copyright @ Zhiyu Tan-Nov. 11, 2022.
# ==================================================================================
import numpy as np
from scipy.sparse import csr_matrix

from .base import Mesh


class TriangleMesh(Mesh):
    """
    Container for the basic structures of a triangular mesh.
    """

    def __init__(self):
        """
        # mesh type: triangle
        self.mesh_type = []
        # nodes : Nn-by-2
        self.node = []
        # elements : NT-by-3
        self.elem = []
        # elements to edges : NT-by-3
        self.edge = []
        # nodes index related to the corner of the domain: 1-by-Nn_c
        self.corner = []
        # nodes to edges: Ne-by-2
        self.nd4ed = []
        # nodes related to the dirichlet boundary condition : Nnb_d-by-2
        self.dirichlet_nd = []
        # nodes related to the neumann boundary condition : Nnb_n-by-2
        self.neumann_nd = []
        # boundary edges related to the dirichlet boundary condition: Neb_d-by-1
        self.dirichlet_ed = []
        # boundary edges related to the neumann boundary condition: Neb_n-by-1
        self.neumann_ed = []
        # The parent of the element in the previous level mesh: NT-by-1
        self.parent4el = []
        # The parent of the edge in the previous level mesh: Ne-by-1
        self.parent4el = []
        # The subordinates of each element in next level. NT-by-4
        self.sub4el = []
        # The subordinates of each edge in next level. Ne-by-2
        self.sub4ed = []
        """

        # spatial dimension
        self.dim = 2
        # number of vertices per cell
        self.n_local_vertices = 3
        # number of edges per cell
        self.n_local_edges = 3
        # mesh type: triangle
        self.mesh_type = np.array([], dtype=str)
        # nodes : Nn-by-2
        self.node = np.array([], dtype='float')
        # elements : NT-by-3
        self.elem = np.array([], dtype='int')
        # elements to edges : NT-by-3
        self.edge = np.array([], dtype='int')
        # nodes index related to the corner of the domain: 1-by-Nn_c
        self.corner = np.array([], dtype='int')
        # nodes to edges: Ne-by-2
        self.nd4ed = np.array([], dtype='int')
        # nodes related to the dirichlet boundary condition : Nnb_d-by-2
        self.dirichlet_nd = np.array([], dtype='int')
        # nodes related to the neumann boundary condition : Nnb_n-by-2
        self.neumann_nd = np.array([], dtype='int')
        # boundary edges related to the dirichlet boundary condition: Neb_d-by-1
        self.dirichlet_ed = np.array([], dtype='int')
        # boundary edges related to the neumann boundary condition: Neb_n-by-1
        self.neumann_ed = np.array([], dtype='int')

        # Optional: for adaptive mesh refinement

        # The parent of the element in the previous level mesh: NT-by-1
        self.parent4el = csr_matrix(np.array([], dtype='int'))
        # The parent of the edge in the previous level mesh: Ne-by-1
        self.parent4ed = csr_matrix(np.array([], dtype='int'))
        # The subordinates of each element in next level. NT-by-4
        self.sub4el = np.array([], dtype='int')
        # The subordinates of each edge in next level. Ne-by-2
        self.sub4ed = np.array([], dtype='int')

    def transform_information(self):
        """
                Return the transfer information between reference and physical elements.
                The output is (area, inv_transf, transf):
                          area : a NT-by-1 array, which is given in 2D array form, |T|
                    inv_transf : a 2-by-NT-by-2 array, T --> K
                        transf : a 2-by-NT-by-2 array, K --> T
                """
        # the transfer matrix
        transf1 = self.node[self.elem[:, 1] - 1, :] - self.node[self.elem[:, 0] - 1, :]
        transf2 = self.node[self.elem[:, 2] - 1, :] - self.node[self.elem[:, 0] - 1, :]
        transf = np.array([transf1, transf2])
        # the area
        area = 0.5 * (transf[0, :, 0] * transf[1, :, 1] - transf[0, :, 1] * transf[1, :, 0])
        # the inverse of the transfer matrix
        inv_transf00 = 0.5 * transf[1, :, 1] / area  # inv_transf[0,:,0]
        inv_transf10 = -0.5 * transf[1, :, 0] / area  # inv_transf[1,:,0]
        inv_transf01 = -0.5 * transf[0, :, 1] / area  # inv_transf[0,:,1]
        inv_transf11 = 0.5 * transf[0, :, 0] / area  # inv_transf[1,:,1]
        inv_transf0 = np.vstack((inv_transf00, inv_transf01)).T
        inv_transf1 = np.vstack((inv_transf10, inv_transf11)).T
        inv_transf = np.array([inv_transf0, inv_transf1])
        return np.array([area]).T,  inv_transf,  transf
        # return {'array': np.array([area]).T, 'inv_transf': inv_transf, 'transf': transf}

    def edge_length(self):
        """
                Return the length of the edges of the mesh.
                The output is:
                       le : a 1-by-Ne array, which in 2D array form |e|
                """
        print('The length of edges is:\n ')
        le = np.float_power(np.sum((self.node[self.nd4ed[:, 1] - 1, :] - self.node[self.nd4ed[:, 0] - 1, :]) ** 2, 1),
                            0.5)
        return np.array([le])

    def mesh_plot(self):
        pass

    def label_mesh(self):
        pass

    def edges_plot(self, edges):
        pass
