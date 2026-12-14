# This part defines Lagrange finite elements.

# Copyright @ Zhiyu Tan-Nov. 11, 2022.
# ==================================================================================
import numpy as np

from .base import FiniteElement


class FiniteElementLP1(FiniteElement):
    """
    Lagrange P1 finite element.
    """

    def __init__(self, name):
        # FiniteElement.__init__(self, name) # keep inheritance of the parent's class FiniteElement
        super().__init__(name)
        # self.name = 'LP1'
        self.K_type = 'Triangle'
        self.K_reference = np.array(
            [[0, 1, 0], [0, 0, 1]])  # vertices of the reference element domain, counterclockwise
        self.dof = np.array([1, 0, 0])  # each [vertex, edge, element]
        self.total_local_dofs = 3

    @staticmethod
    def basis_functions_value(x):
        """
        Return the value of the basis functions at a reference point x.
        x is a 1-by-2 array.
        The output is a 1-by-3 array.
        """
        return np.array([np.hstack((1 - x[0] - x[1], x[0], x[1]))])

    @staticmethod
    def basis_functions_gradient(x):
        """
        Return the gradient of the basis functions at a reference point x.
        x is a 1-by-2 array.
        The output is a 2-by-3 array.
        """
        return np.array([[-1, 1, 0], [-1, 0, 1]])

    @staticmethod
    def basis_functions_hessian(x):
        """
        Return the Hessian of the basis functions at a reference point x.
        x is a 1-by-2 array.
        The output is a 4-by-3 array.
        """
        return np.zeros((4, 3))

        # --------------------------------------------------------------------------------

    @staticmethod
    def basis_functions_value_ve(x):
        """
        Return the value of the basis functions at some reference points x.
        x is a 2-by-Nt array.
        The output is a 3-by-Nt array. (total_local_dof-by-Nt)
        """
        return np.vstack((1 - x[0] - x[1], x[0], x[1]))

    @staticmethod
    def basis_functions_gradient_ve(x):
        """
        Return the gradient of the basis functions at some reference points x.
        x is a 2-by-Nt array.
        The output is a 2-by-3-by-Nt array. (2-by-total_local_dof-by-Nt)
        """
        n = x.shape[1]
        # partial x
        gx = np.array([[-1, 1, 0]]).T @ np.ones((1, n))
        # partial y
        gy = np.array([[-1, 0, 1]]).T @ np.ones((1, n))
        return np.array([gx, gy])

    @staticmethod
    def basis_functions_hessian_ve(x):
        """
        Return the Hessian of the basis functions at some reference points x.
        x is a 2-by-Nt array.
        The output is a 4-by-3-by-Nt array. (4-by-total_local_dof-by-Nt)
        """
        n = x.shape[1]
        return np.zeros((4, 3, n))
