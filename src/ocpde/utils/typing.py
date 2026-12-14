from typing import TypeAlias, Union

from scipy.sparse import csr_array, csc_array, coo_array, csr_matrix, csc_matrix, coo_matrix

SparseMatrix: TypeAlias = Union[csr_array, csc_array, coo_array, csr_matrix, csc_matrix, coo_matrix]