from abc import ABC
import numpy.typing as npt

class Mesh(ABC):
    """Abstract base class for FEM meshes."""

    # Spatial dimension of the mesh (2 for surface meshes, 3 for volume meshes).
    dim: int
    # Number of vertices per cell (e.g. 3 for triangles, 4 for quads/tets).
    n_local_vertices: int
    # Number of edges per cell (e.g. 3 for triangles, 4 for quads, 6 for tets).
    n_local_edges: int

    node: npt.NDArray
    elem: npt.NDArray
    edge: npt.NDArray
    corner: npt.NDArray
    nd4ed: npt.NDArray
    dirichlet_nd: npt.NDArray
    neumann_nd: npt.NDArray
    dirichlet_ed: npt.NDArray
    neumann_ed: npt.NDArray
