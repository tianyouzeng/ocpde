from abc import ABC, abstractmethod

from collections.abc import Callable
import numpy.typing as npt
from scipy.sparse import csr_array


class MatrixAssembler(ABC):
	@abstractmethod
	def get_stiffness_matrix(self, diffusion_func: "Callable[[npt.NDArray], npt.NDArray]") -> "csr_array":
		raise NotImplementedError("Subclasses must implement this method")

	@abstractmethod
	def get_mass_matrix(self) -> "csr_array":
		raise NotImplementedError("Subclasses must implement this method")

	@abstractmethod
	def get_rhs_vec(self, rhs_func: "Callable[[npt.NDArray], npt.NDArray]") -> "npt.NDArray":
		raise NotImplementedError("Subclasses must implement this method")
