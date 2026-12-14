# This part defines the finite element base class.

# Copyright @ Zhiyu Tan-Nov. 11, 2022.
# ==================================================================================
import numpy as np


class FiniteElement:
    """
    Base class holding the basic information of a finite element.
    """

    def __init__(self, name):
        self.name = name  # np.array([], dtype=str)
        # the type of the element domain
        self.K_type = np.array([], dtype=str)
        # the reference element
        self.K_reference = np.array([], dtype=float)
        # the degrees of freedom: 1-by-3
        self.dof = np.array([], dtype=int)
        # the total local dofs : 1-by-1
        self.total_local_dofs = np.array([], dtype=int)

    def printname(self):
        print('This is the %s finite element.\n' % self.name)
