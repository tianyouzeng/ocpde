from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Generic, TypeVar, TYPE_CHECKING

if TYPE_CHECKING:
    from .base import Mesh

MeshT = TypeVar('MeshT', bound='Mesh')


class MeshRefiner(ABC, Generic[MeshT]):
    """Refine a mesh, producing a hierarchy of meshes."""

    @abstractmethod
    def refine_mesh(self, mesh_init: MeshT, level: int) -> Sequence[MeshT] | None:
        ...
