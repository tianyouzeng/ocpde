from abc import ABC, abstractmethod
from .base import Mesh


class MeshBuilder(ABC):
    """Build an initial mesh from a coarse partition specification."""

    @abstractmethod
    def initialize_mesh(self) -> "Mesh":
        ...
