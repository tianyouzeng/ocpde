from abc import ABC, abstractmethod
from dataclasses import dataclass

from collections.abc import Callable
from typing import Optional, Union, TypeAlias
from numpy.typing import NDArray
from scipy.sparse import csr_array, csc_array, coo_array, csr_matrix, csc_matrix, coo_matrix

from ...utils.typing import SparseMatrix

class ObjectiveBase(ABC):
    """Abstract objective functional ``J(y, u)`` for an OC problem."""


@dataclass
class Objective(ObjectiveBase):
    ''' Discretized objective function: its value, gradient and Hessian evaluations. '''
    
    obj: Callable[[NDArray, NDArray], float]
    obj_grad_state: Callable[[NDArray, NDArray], NDArray]
    obj_grad_control: Callable[[NDArray, NDArray], NDArray]
    obj_hess_state_state: Callable[[NDArray, NDArray], SparseMatrix]
    obj_hess_control_control: Callable[[NDArray, NDArray], SparseMatrix]
    obj_hess_state_control: Callable[[NDArray, NDArray], SparseMatrix]
    is_obj_hess_const: bool=False
    is_obj_hess_block_diagonal: bool=False
    obj_hess_precond: Optional[Callable[[NDArray, NDArray], Callable]]=None
    obj_hess_control_control_lump: Optional[Callable[[NDArray, NDArray], NDArray]]=None
    obj_hess_state_state_lump: Optional[Callable[[NDArray, NDArray], NDArray]]=None
