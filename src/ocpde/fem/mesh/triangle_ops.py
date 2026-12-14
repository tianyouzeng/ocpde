import numpy as np
from scipy.sparse import csr_matrix, find, triu

from ..domain.base import CoarsePartition
from .builder import MeshBuilder
from .refiner import MeshRefiner
from .triangle import TriangleMesh

from collections.abc import Sequence


class TriangleMeshBuilder(MeshBuilder):
    def __init__(
        self,
        coarse_partition: CoarsePartition,
    ):
        self.coarse_partition = coarse_partition
        self.mesh0 = TriangleMesh()

    def initialize_mesh(self) -> TriangleMesh:
        """
        Generate the mesh ``mesh0`` from the coarse partition and return it.
        """
        # ---------------------------------------
        node = self.coarse_partition.node
        elem = self.coarse_partition.elem
        dirichlet = self.coarse_partition.dirichlet
        neumann = self.coarse_partition.neumann
        corner = self.coarse_partition.corner
        # ---------------------------------------
        Nn = node.shape[0]
        NT = elem.shape[0]
        # ---------------------------------------
        # numerate the edges
        # ---------------------------------------
        # generate the adjacent matrix of the graph related to the partition
        index_b = [1, 2, 0]
        # Note: index starting from 0 in Python.
        graph_matrix_dir = csr_matrix(
            (np.ones([NT, 3], dtype='int').reshape(-1), ((elem - 1).reshape(-1), (elem[:, index_b] - 1).reshape(-1))),
            shape=(Nn, Nn))
        graph_matrix = graph_matrix_dir + graph_matrix_dir.T  # without direction
        # index of the nonzero items
        I = find(triu(graph_matrix))
        # the edges with endpoints: Ne-by-2
        nd4ed = (np.array([I[0], I[1]]) + 1).transpose()
        # adjust the direction of the boundary edges: counterclockwise
        # Note: matrix type can't be used as index
        index_of_edge_unmatched = np.asarray(graph_matrix_dir[I[0], I[1]] == 0)
        # change the direction
        nd4ed[index_of_edge_unmatched[0], :] = nd4ed[index_of_edge_unmatched[0], ::-1]
        # ---------------------------------------
        Ne = nd4ed.shape[0]
        # generate the nodes for edges matrix
        edge4node = csr_matrix((np.arange(Ne, dtype='int') + 1, (I[0], I[1])), shape=(Nn, Nn))
        edge4node = edge4node + edge4node.T
        # ---------------------------------------
        # The Dirichlet boundary
        dirichlet_ed = np.array([], dtype='int')
        Ne_bd = len(dirichlet)
        if Ne_bd > 0:
            dirichlet_ed = np.asarray(
                edge4node[dirichlet[:, 0] - 1, dirichlet[:, 1] - 1]).transpose()  # convert to an array

        # The Neumann boundary
        neumann_ed = np.array([], dtype='int')
        if hasattr(self.coarse_partition, 'neumann'):
            Ne_bn = len(neumann)
            if Ne_bn > 0:
                neumann_ed = np.asarray(edge4node[neumann[:, 0] - 1, neumann[:, 1] - 1]).transpose()  # convert to an array

        # ---------------------------------------
        # the matrix of the representation of the topology of nodes and the edges in each element
        index_b2 = [2, 0, 1]
        edge = np.asarray(edge4node[(elem[:, index_b] - 1).reshape(-1), (elem[:, index_b2] - 1).reshape(-1)]).reshape(
            (NT, 3))
        # ---------------------------------------
        # update the mesh
        self.mesh0.mesh_type = np.array(self.coarse_partition.mesh_type, dtype=str)
        self.mesh0.node = node
        self.mesh0.elem = elem
        self.mesh0.edge = edge
        self.mesh0.corner = corner
        self.mesh0.nd4ed = nd4ed
        self.mesh0.dirichlet_nd = dirichlet
        self.mesh0.dirichlet_ed = dirichlet_ed
        self.mesh0.neumann_nd = neumann
        self.mesh0.neumann_ed = neumann_ed
        # ------------------------------------------

        return self.mesh0


class UniformTriangleRefiner(MeshRefiner[TriangleMesh]):
    def __init__(
        self
    ):
        self.mesh_init = None

    def refine_mesh(
        self,
        mesh_init: TriangleMesh,
        level: int
    ) -> Sequence[TriangleMesh] | None:
        self.mesh_init = mesh_init
        mesh_list = [self.mesh_init]
        mesh_current = self.mesh_init
        for i in range(level):
            mesh_tuple = self._refine_mesh_step(mesh_current)
            assert mesh_tuple is not None, "Mesh refinement failed. Please check the input mesh and the refinement subroutine."
            new_mesh, old_mesh = mesh_tuple
            mesh_list.append(new_mesh)
            mesh_current = new_mesh
        return mesh_list

    def _refine_mesh_step(self, old_mesh: TriangleMesh) -> tuple[TriangleMesh, TriangleMesh] | None:
        """
        Refine the mesh uniformly (triangles only).
        """
        # --------------------------------------------------------
        # check the mesh type
        if np.any(old_mesh.mesh_type != 'Triangle'):
            print('The input mesh is not a simplicial triangulation. \n')
            print('Please give a simplicial triangulation or use the proper refinement subroutine.\n')
            return None

        # --------------------------------------------------------
        # generate the new mesh container
        new_mesh = TriangleMesh()
        # --------------------------------------------------------
        # the basic information of the given mesh
        Nn = old_mesh.node.shape[0]  # the number of the nodes
        NT = old_mesh.elem.shape[0]  # the number of the elements
        Ne = old_mesh.nd4ed.shape[0]  # the number of the edges
        # --------------------------------------------------------
        # compute the midpoint of the edges
        mid_node = 1 / 2 * (old_mesh.node[old_mesh.nd4ed[:, 0] - 1, :] + old_mesh.node[old_mesh.nd4ed[:, 1] - 1, :])
        # --------------------------------------------------------
        new_Nn = Nn + Ne
        new_mesh.node = np.append(old_mesh.node, mid_node, axis=0)
        # deal with the boundary nodes
        if len(old_mesh.dirichlet_ed) > 0:
            # dn1 = np.array([old_mesh.dirichlet_nd[:,0], Nn + old_mesh.dirichlet_ed.T[0,:]]).T
            # dn2 = np.array([Nn + old_mesh.dirichlet_ed.T[0,:], old_mesh.dirichlet_nd[:,1]]).T
            # new_mesh.dirichlet_nd = np.append(dn1, dn2, axis = 0)
            # another way
            Ne_bd = old_mesh.dirichlet_ed.shape[0]
            w1 = [old_mesh.dirichlet_nd[:, 0], Nn + old_mesh.dirichlet_ed.T[0, :], Nn + old_mesh.dirichlet_ed.T[0, :], old_mesh.dirichlet_nd[:, 1]]
            new_mesh.dirichlet_nd = np.array(w1).reshape(2, 2 * Ne_bd).T
            # new_mesh.dirichlet_nd = np.array([old_mesh.dirichlet_nd[:, 0], Nn + old_mesh.dirichlet_ed.T[0, :], \
            #                                  Nn + old_mesh.dirichlet_ed.T[0, :], old_mesh.dirichlet_nd[:, 1]]).reshape(2,2 * Ne_bd).T

        if len(old_mesh.neumann_ed) > 0:
            # nn1 = np.array([old_mesh.neumann_nd[:,0], Nn + old_mesh.neumann_ed.T[0,:]]).T
            # nn2 = np.array([Nn + old_mesh.neumann_ed.T[0,:], old_mesh.neumann_nd[:,1]]).T
            # new_mesh.neumann_nd = np.append(dn1, dn2, axis = 0)
            # another way
            Ne_bn = old_mesh.neumann_ed.shape[0]
            new_mesh.neumann_nd = np.array([old_mesh.neumann_nd[:, 0], Nn + old_mesh.neumann_ed.T[0, :], \
                                              Nn + old_mesh.neumann_ed.T[0, :], old_mesh.neumann_nd[:, 1]]).reshape(2,
                                                                                                                    2 * Ne_bn).T

        # --------------------------------------------------------
        new_NT = 4 * NT
        # the new nodes on the edges of the parent elements
        N_nd4el = Nn + old_mesh.edge
        # generate the new elements
        elem1 = np.array([old_mesh.elem[:, 0], N_nd4el[:, 2], N_nd4el[:, 1]])
        elem2 = np.array([N_nd4el[:, 2], old_mesh.elem[:, 1], N_nd4el[:, 0]])
        elem3 = np.array([N_nd4el[:, 1], N_nd4el[:, 0], old_mesh.elem[:, 2], ])
        elem4 = N_nd4el.T
        new_mesh.elem = np.hstack((elem1, elem2, elem3, elem4)).reshape(3, new_NT).T
        # --------------------------------------------------------
        # numerate the edges
        # --------------------------------------------------------
        # generate the adjacent matrix of the graph related to the partition
        index_b = [1, 2, 0]
        # Note: index starting from 0 in Python.
        elem = new_mesh.elem
        graph_matrix_dir = csr_matrix(
            (np.ones([new_NT, 3], dtype=int).reshape(-1), ((elem - 1).reshape(-1), (elem[:, index_b] - 1).reshape(-1))),
            shape=(new_Nn, new_Nn))
        graph_matrix = graph_matrix_dir + graph_matrix_dir.T  # without direction
        # index of the nonzero items
        I = find(triu(graph_matrix))
        # the edges with endpoints: Ne-by-2
        nd4ed = (np.array([I[0], I[1]]) + 1).transpose()
        # adjust the direction of the boundary edges: counterclockwise
        # Note: matrix type can't be used as index
        index_of_edge_unmatched = np.asarray(graph_matrix_dir[I[0], I[1]] == 0)
        # change the direction
        nd4ed[index_of_edge_unmatched[0], :] = nd4ed[index_of_edge_unmatched[0], ::-1]
        # the new nodes for edges array
        new_mesh.nd4ed = nd4ed
        # --------------------------------------------------------
        new_Ne = 2 * Ne + 3 * NT
        # generate the nodes for edges matrix
        edge4node = csr_matrix((np.arange(new_Ne, dtype=int) + 1, (I[0], I[1])), shape=(new_Nn, new_Nn))
        edge4node = edge4node + edge4node.T
        # The Dirichlet boundary
        Ne_bd = len(old_mesh.dirichlet_nd)
        if Ne_bd > 0:
            new_mesh.dirichlet_ed = np.asarray(edge4node[new_mesh.dirichlet_nd[:, 0] - 1, new_mesh.dirichlet_nd[:, 1] - 1]).transpose()  # convert to an array

        # The Neumann boundary
        Ne_bn = len(old_mesh.neumann_nd)
        if Ne_bn > 0:
            new_mesh.neumann_ed = np.asarray(
                edge4node[new_mesh.neumann_nd[:, 0] - 1, new_mesh.neumann_nd[:, 1] - 1]).transpose()  # convert to an array

        # --------------------------------------------------------
        # the matrix of the representation of the topology of nodes and the edges in each element
        index_b2 = [2, 0, 1]
        new_mesh.edge = np.asarray(
            edge4node[(elem[:, index_b] - 1).reshape(-1), (elem[:, index_b2] - 1).reshape(-1)]).reshape((new_NT, 3))
        # --------------------------------------------------------
        # The relationship between the new mesh and the old mesh
        # subordinates of the old elements
        old_sub4el = np.array([np.arange(NT) + 1]).T @ np.ones((1, 4)) + np.ones((NT, 1)) @ np.array(
            [[0, NT, 2 * NT, 3 * NT]])
        # parents of the new elements
        new_parent4el = csr_matrix(((np.array([np.arange(NT) + 1]).T @ np.ones((1, 4))).reshape(-1),
                                    ((old_sub4el - 1).reshape(-1), (np.ones((4 * NT, 1)) - 1).reshape(-1))),
                                shape=(4 * NT, 1))
        # subordinates of the old edges
        old_sub4ed = np.vstack((np.asarray(edge4node[old_mesh.nd4ed[:, 0] - 1, Nn + np.arange(Ne)]),
                                np.asarray(edge4node[Nn + np.arange(Ne), old_mesh.nd4ed[:, 1] - 1]))).transpose()
        # parents of the new edges
        new_parent4ed = csr_matrix(((np.array([np.arange(Ne) + 1]).T @ np.ones((1, 2))).reshape(-1),
                                    ((old_sub4ed - 1).reshape(-1), (np.ones((2 * Ne, 1)) - 1).reshape(-1))),
                                shape=(new_Ne, 1))
        # --------------------------------------------------------
        # update: old_mesh
        old_mesh.sub4el = old_sub4el
        old_mesh.sub4ed = old_sub4ed
        # new mesh
        new_mesh.parent4el = new_parent4el
        new_mesh.parent4ed = new_parent4ed
        # ---------------------------------------------------------
        return new_mesh, old_mesh


class Quadrature:
    """
    Quadrature formulas.
    """

    @staticmethod
    def quad2d_triangle27():
        """
        Return the 27-point quadrature formula of order 11 on the reference triangle.
        The output is a 27-by-3 array.
        """
        v = np.array([[0.323649481112758957701558415465115104e-1, 0.323649481112758957701558415465115104e-1,
                       0.136597310026778627489729700528187095e-1],
                      [0.323649481112758957701558415465115104e-1, 0.935270103777448236215263932535890490,
                       0.136597310026778627489729700528187095e-1],
                      [0.935270103777448236215263932535890490, 0.323649481112758957701558415465115104e-1,
                       0.136597310026778627489729700528187095e-1],
                      [0.119350912282581309020734749992698198, 0.119350912282581309020734749992698198,
                       0.361845405034180792047671104683104204e-1],
                      [0.119350912282581309020734749992698198, 0.761298175434837354202954884385690093,
                       0.361845405034180792047671104683104204e-1],
                      [0.761298175434837354202954884385690093, 0.119350912282581309020734749992698198,
                       0.361845405034180792047671104683104204e-1],
                      [0.534611048270758337785935054853325710, 0.534611048270758337785935054853325710,
                       0.927006328960676049232014772627508137e-3],
                      [0.534611048270758337785935054853325710, -0.692220965415166200607188784488243982e-1,
                       0.927006328960676049232014772627508137e-3],
                      [-0.692220965415166200607188784488243982e-1, 0.534611048270758337785935054853325710,
                       0.927006328960676049232014772627508137e-3],
                      [0.203309900431282469801530510267184582, 0.203309900431282469801530510267184582,
                       0.593229773807740709545832658022845862e-1],
                      [0.203309900431282469801530510267184582, 0.593380199137435004885787748207803816,
                       0.593229773807740709545832658022845862e-1],
                      [0.593380199137435004885787748207803816, 0.203309900431282469801530510267184582,
                       0.593229773807740709545832658022845862e-1],
                      [0.398969302965855199261113739339634776, 0.398969302965855199261113739339634776,
                       0.771495349148131198679934072970354464e-1],
                      [0.398969302965855199261113739339634776, 0.202061394068289545966621290062903427,
                       0.771495349148131198679934072970354464e-1],
                      [0.202061394068289545966621290062903427, 0.398969302965855199261113739339634776,
                       0.771495349148131198679934072970354464e-1],
                      [0.593201213428212748013379496114794165, 0.501781383104946618334274432982056169e-1,
                       0.523371119622040720242850397880829405e-1],
                      [0.501781383104946618334274432982056169e-1, 0.356620648261292583214299156679771841,
                       0.523371119622040720242850397880829405e-1],
                      [0.356620648261292583214299156679771841, 0.593201213428212748013379496114794165,
                       0.523371119622040720242850397880829405e-1],
                      [0.593201213428212748013379496114794165, 0.356620648261292583214299156679771841,
                       0.523371119622040720242850397880829405e-1],
                      [0.501781383104946618334274432982056169e-1, 0.593201213428212748013379496114794165,
                       0.523371119622040720242850397880829405e-1],
                      [0.356620648261292583214299156679771841, 0.501781383104946618334274432982056169e-1,
                       0.523371119622040720242850397880829405e-1],
                      [0.807489003159792106956160750996787101, 0.210220165361662963965372341590409633e-1,
                       0.207076596391406880792729339191282634e-1],
                      [0.210220165361662963965372341590409633e-1, 0.171488980304041555013938591400801670,
                       0.207076596391406880792729339191282634e-1],
                      [0.171488980304041555013938591400801670, 0.807489003159792106956160750996787101,
                       0.207076596391406880792729339191282634e-1],
                      [0.807489003159792106956160750996787101, 0.171488980304041555013938591400801670,
                       0.207076596391406880792729339191282634e-1],
                      [0.210220165361662963965372341590409633e-1, 0.807489003159792106956160750996787101,
                       0.207076596391406880792729339191282634e-1],
                      [0.171488980304041555013938591400801670, 0.210220165361662963965372341590409633e-1,
                       0.207076596391406880792729339191282634e-1]])
        return v
