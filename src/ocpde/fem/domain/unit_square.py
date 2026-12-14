import numpy as np

from .base import CoarsePartition


class UnitSquareTriPartition(CoarsePartition):
    """
    Coarse triangular partition of the unit square ``[0, 1]^2`` into two
    triangles, with no boundary tags assigned by default.
    """

    mesh_type = 'Triangle'
    # nodes Nn-by-2
    node = np.array(([0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]), dtype='float')  # node.transpose()
    # elements NT-by-3
    elem = np.array(([3, 4, 1], [2, 1, 4]), dtype='int')
    # nodes related to the dirichlet boundary condition: Ne_bd-by-2
    dirichlet = np.array([], dtype='int')
    # nodes related to the neumann boundary condition
    neumann = np.array([], dtype='int')
    # nodes at corners of the domain: 1-by-Nn_c
    corner = np.array([1, 3, 4, 2], dtype='int')


class UnitSquareTriPartitionDirichlet(UnitSquareTriPartition):
    """Unit-square triangular partition with the whole boundary as Dirichlet."""
    # nodes related to the dirichlet boundary condition: Ne_bd-by-2
    dirichlet = np.array(([1, 3], [3, 4], [4, 2], [2, 1]), dtype='int')


class UnitSquareTriPartitionNeumann(UnitSquareTriPartition):
    """Unit-square triangular partition with no Dirichlet boundary."""
    pass
