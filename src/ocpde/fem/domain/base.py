from abc import ABC

import numpy.typing as npt


class CoarsePartition(ABC):
    """Abstract base class for coarse partitions of a physical domain."""

    mesh_type: str
    node: "npt.NDArray"
    elem: "npt.NDArray"
    dirichlet: "npt.NDArray"
    neumann: "npt.NDArray"
    corner: "npt.NDArray"
