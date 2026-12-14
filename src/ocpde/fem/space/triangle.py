# Triangular finite element space.
# Copyright @ Zhiyu Tan-Nov. 11, 2022.
# ==================================================================================
import numpy as np

from ..element.base import FiniteElement
from ..element.lagrange import FiniteElementLP1
from ..mesh.triangle import TriangleMesh
from .two_d import FESpace2D


class TriangleFESpace(FESpace2D):
    """
    Finite element space on a :class:`TriangleMesh`.

    Implements basis-function evaluation using the affine reference-to-physical
    transform supplied by :meth:`TriangleMesh.transform_information`. The
    dof-management / boundary-dof bookkeeping is inherited from
    :class:`FESpace2D`.
    """

    space_mesh: TriangleMesh

    def __init__(self, fem: FiniteElement, mesh: TriangleMesh):
        super().__init__(fem, mesh)

    def fem_basis_functions_value_ref(self, elem_index, x):
        """
        Compute the value of basis functions at the reference point x.
        elem_index is '[]' or a 1D index array selecting the elements.
        The output is a Nt-by-3 array.
        """
        # ---------------------------------------------------------------------------
        fem = self.space_fem
        mesh = self.space_mesh
        if len(elem_index) == 0:
            elem = mesh.elem
        else:
            elem = mesh.elem[elem_index, :]

        if fem.name == 'LP1':
            Nt = elem.shape[0]
            b_value = FiniteElementLP1.basis_functions_value(x)
            v = np.zeros((Nt, 3))
            v = np.ones((Nt, 1)) @ b_value
        else:
            v = np.array([])

        return v

    def fem_basis_functions_gradient_ref(self, elem_index, x):
        """
        Compute the gradient of basis functions at the reference point x.
        elem_index is '[]' or a 1D index array selecting the elements.
        The output is a 3-by-Nt-by-2 array.
        """
        # ---------------------------------------------------------------------------
        fem = self.space_fem
        mesh = self.space_mesh
        # compute the transfer matrices
        inv_transf_all = mesh.transform_information()[1]
        if len(elem_index) == 0:
            elem = mesh.elem
            inv_transf = inv_transf_all
        else:
            elem = mesh.elem[elem_index, :]
            inv_transf = inv_transf_all[:, elem_index, :]

        if fem.name == 'LP1':
            Nt = elem.shape[0]
            b_gradient = FiniteElementLP1.basis_functions_gradient(x)
            g_v = np.zeros((3, Nt, 2))
            g_v[0, :, 0] = b_gradient[0, 0] * inv_transf[0, :, 0] + b_gradient[1, 0] * inv_transf[0, :, 1]
            g_v[0, :, 1] = b_gradient[0, 0] * inv_transf[1, :, 0] + b_gradient[1, 0] * inv_transf[1, :, 1]  # \nabla\varphi_1
            g_v[1, :, 0] = b_gradient[0, 1] * inv_transf[0, :, 0] + b_gradient[1, 1] * inv_transf[0, :, 1]
            g_v[1, :, 1] = b_gradient[0, 1] * inv_transf[1, :, 0] + b_gradient[1, 1] * inv_transf[1, :, 1]  # \nabla\varphi_2
            g_v[2, :, 0] = b_gradient[0, 2] * inv_transf[0, :, 0] + b_gradient[1, 2] * inv_transf[0, :, 1]
            g_v[2, :, 1] = b_gradient[0, 2] * inv_transf[1, :, 0] + b_gradient[1, 2] * inv_transf[1, :, 1]  # \nabla\varphi_3
        else:
            g_v = np.array([])

        return g_v

    def fem_basis_functions_hessian_ref(self, elem_index, x):
        """
        Compute the Hessian of basis functions at the reference point x.
        elem_index is '[]' or a 1D index array selecting the elements.
        The output is a 3-by-Nt-by-4 array.
        """
        # ---------------------------------------------------------------------------
        fem = self.space_fem
        mesh = self.space_mesh
        # compute the transfer matrices
        inv_transf_all = mesh.transform_information()[1]
        if len(elem_index) == 0:
            elem = mesh.elem
            inv_transf = inv_transf_all
        else:
            elem = mesh.elem[elem_index, :]
            inv_transf = inv_transf_all[:, elem_index, :]

        if fem.name == 'LP1':
            Nt = elem.shape[0]
            H_v = np.zeros((3, Nt, 4))
            '''
            # a general approach which can be used to any finite element
            # get the value of the basis functions on the reference element at x
            b_hessian = FEM.basis_functions_hessian(x)
            # some auxiliary arrays
            BHB = np.zeros((3, Nt, 4))
            HB = np.zeros((3, Nt, 4))
            # part one: BHB
            BHB[0,:,:] = np.kron(np.ones((Nt,1)),b_hessian[:,0]) # the first base function
            BHB[1,:,:] = np.kron(np.ones((Nt,1)),b_hessian[:,1]) # the second base function
            BHB[2,:,:] = np.kron(np.ones((Nt,1)),b_hessian[:,2]) # the third base function
            for i in range(3):
                # Hessian matrix on the elements (part two: HB = B^{-T}(BHB))
                HB[i,:,0] = inv_transf[0,:,0]*BHB[i,:,0] + inv_transf[0,:,1]*BHB[i,:,1]  # the partial_{11}
                HB[i,:,1] = inv_transf[1,:,0]*BHB[i,:,0] + inv_transf[1,:,1]*BHB[i,:,1]  # the partial_{21}
                HB[i,:,2] = inv_transf[0,:,0]*BHB[i,:,2] + inv_transf[0,:,1]*BHB[i,:,3]  # the partial_{12}
                HB[i,:,3] = inv_transf[1,:,0]*BHB[i,:,2] + inv_transf[1,:,1]*BHB[i,:,3]  # the partial_{12}
                # Hessian matrix on the elements (part three: H = B^{-T}(BHB)B^{-1})
                H_v[i,:,0] = HB[i,:,0]*inv_transf[0,:,0] + HB[i,:,2]*inv_transf[0,:,1]  # the partial_{11}
                H_v[i,:,1] = HB[i,:,1]*inv_transf[0,:,0] + HB[i,:,3]*inv_transf[0,:,1]  # the partial_{21}
                H_v[i,:,2] = HB[i,:,0]*inv_transf[1,:,0] + HB[i,:,2]*inv_transf[1,:,1]  # the partial_{12}
                H_v[i,:,3] = HB[i,:,1]*inv_transf[1,:,0] + HB[i,:,3]*inv_transf[1,:,1]  # the partial_{12}
            '''
        else:
            H_v = 0

        return H_v
