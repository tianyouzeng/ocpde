# Base class for finite element spaces.
# Copyright @ Zhiyu Tan-Nov. 11, 2022.
# ==================================================================================
from abc import ABC, abstractmethod

import numpy as np

from ..element.base import FiniteElement
from ..mesh.base import Mesh


class FESpace(ABC):
    """
    Abstract base class for finite element spaces.

    This class makes no assumption about the mesh shape (triangle, quad, tet,
    ...) or the spatial dimension. It only assumes that:

    * the mesh exposes a spatial dimension ``mesh.dim``;
    * a concrete subclass provides ``_compute_space_dim``,
      ``dof_management``, ``get_freeDof`` and the basis-function evaluation
      methods.

    The ``fem_functions_*_ref`` helpers are generic over mesh shape and
    spatial dimension; they only assume the rank of the gradient/Hessian
    matches ``mesh.dim``.
    """

    def __init__(self, fem: FiniteElement, mesh: Mesh):
        self.space_fem = fem
        self.space_mesh = mesh
        self.space_dim = self._compute_space_dim()

    @abstractmethod
    def _compute_space_dim(self) -> int:
        """Return the global number of degrees of freedom of the space."""
        ...

    @abstractmethod
    def dof_management(self) -> np.ndarray:
        """
        Return the local-to-global dof map as an ``NT``-by-``total_local_dofs``
        integer array (1-based).
        """
        ...

    @abstractmethod
    def get_freeDof(self) -> np.ndarray:
        """Return the indices (0-based) of the free degrees of freedom."""
        ...

    # -----------------------------------------------------------
    # Reference-point evaluation: a single point on the reference element is
    # broadcast to all (selected) physical elements.
    # -----------------------------------------------------------
    @abstractmethod
    def fem_basis_functions_value_ref(self, elem_index, x) -> np.ndarray:
        ...

    @abstractmethod
    def fem_basis_functions_gradient_ref(self, elem_index, x) -> np.ndarray:
        ...

    @abstractmethod
    def fem_basis_functions_hessian_ref(self, elem_index, x) -> np.ndarray | int:
        ...

    def fem_functions_value_ref(self, elem_index, f_h, x):
        """
        Compute the value of a finite element function at the reference point x.
        elem_index is '[]' or a 1D index array selecting the elements.
        f_h is a 1D array. 1-by-dim
        The output is a 1-by-Nt array.
        """
        free_deg_all = self.dof_management()
        if len(elem_index) == 0:
            free_deg = free_deg_all
        else:
            free_deg = free_deg_all[elem_index, :]

        # the function value at the degrees of freedom : Nt-by-(local dofs)
        m_fh = f_h[free_deg - 1]
        # compute the value of basis functions at the reference point: Nt-by-(local dofs)
        B_v = self.fem_basis_functions_value_ref(elem_index, x)
        # compute the values of f_h on each element at the reference point
        v = np.sum(m_fh * B_v, axis=1)

        return v

    def fem_functions_gradient_ref(self, elem_index, f_h, x):
        """
        Compute the gradient of a finite element function at the reference point x.
        elem_index is '[]' or a 1D index array selecting the elements.
        f_h is a 1D array. 1-by-dim
        The output is a Nt-by-d array, where d = mesh.dim.
        """
        d = self.space_mesh.dim
        free_deg_all = self.dof_management()
        if len(elem_index) == 0:
            free_deg = free_deg_all
        else:
            free_deg = free_deg_all[elem_index, :]

        # the function value at the degrees of freedom : Nt-by-(local dofs)
        m_fh = f_h[free_deg - 1]
        # compute the gradient of basis functions at the reference point: (local dofs)-by-Nt-by-d
        G_v = self.fem_basis_functions_gradient_ref(elem_index, x)
        G_v = np.transpose(G_v, (2, 1, 0))  # d-by-Nt-by-(local dofs)
        # compute the gradients of f_h on each element at the reference point
        Nt = free_deg.shape[0]
        gv = np.zeros((Nt, d))
        for i in range(d):
            gv[:, i] = np.sum(m_fh * G_v[i, :, :], axis=1)

        return gv

    def fem_functions_hessian_ref(self, elem_index, f_h, x):
        """
        Compute the Hessian of a finite element function at the reference point x.
        elem_index is '[]' or a 1D index array selecting the elements.
        f_h is a 1D array. 1-by-dim
        The output is a Nt-by-(d*d) array (flattened Hessian), where d = mesh.dim.
        """
        d2 = self.space_mesh.dim ** 2
        free_deg_all = self.dof_management()
        if len(elem_index) == 0:
            free_deg = free_deg_all
        else:
            free_deg = free_deg_all[elem_index, :]

        # the function value at the degrees of freedom : Nt-by-(local dofs)
        m_fh = f_h[free_deg - 1]
        # compute the Hessian of basis functions at the reference point: (local dofs)-by-Nt-by-(d*d)
        H_v = self.fem_basis_functions_hessian_ref(elem_index, x)
        H_v = np.transpose(H_v, (2, 1, 0))  # (d*d)-by-Nt-by-(local dofs)
        # compute the Hessian of f_h on each element at the reference point
        Nt = free_deg.shape[0]
        hv = np.zeros((Nt, d2))
        for i in range(d2):
            hv[:, i] = np.sum(m_fh * H_v[i, :, :], axis=1)

        return hv

    # Evaluation at points x not related to a reference point, one point per
    # given element.

    def fem_basis_functions_value(self, elem_index, x):
        pass

    def fem_basis_functions_gradient(self, elem_index, x):
        pass

    def fem_basis_functions_hessian(self, elem_index, x):
        pass

    def fem_functions_value(self, elem_index, f_h, x):
        pass

    def fem_functions_gradient(self, elem_index, f_h, x):
        pass

    def fem_functions_hessian(self, elem_index, f_h, x):
        pass
