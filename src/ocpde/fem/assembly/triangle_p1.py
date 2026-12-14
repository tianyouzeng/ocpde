import numpy as np
from scipy.sparse import csr_array

from ..element.lagrange import FiniteElementLP1
from ..mesh.triangle import TriangleMesh
from ..mesh.triangle_ops import Quadrature as quad
from ..space.triangle import TriangleFESpace
from .base import MatrixAssembler

from collections.abc import Callable
import numpy.typing as npt


class TriangleP1Assembler(MatrixAssembler):
    def __init__(
        self,
        mesh_trial: TriangleMesh,
        mesh_test: TriangleMesh,
        fe_trial: FiniteElementLP1,
        fe_test: FiniteElementLP1
    ):
        self.mesh_trial = mesh_trial
        self.mesh_test = mesh_test
        self.fe_trial = fe_trial
        self.fe_test = fe_test

        self._initialize_fe_space()

    def _initialize_fe_space(self) -> None:
        self.fe_space_trial = TriangleFESpace(self.fe_trial, self.mesh_trial)
        self.fe_space_test = TriangleFESpace(self.fe_test, self.mesh_test)

    def get_stiffness_matrix(self, diffusion_func: "Callable[[npt.NDArray], npt.NDArray]") -> csr_array:
        """
        Return the second-order stiffness matrix (nabla, nabla).
        """
        quad2d = quad.quad2d_triangle27()
        Ni = quad2d.shape[0]
        dim_trial = self.fe_space_trial.space_dim
        dim_test = self.fe_space_test.space_dim
        free_deg_trial = self.fe_space_trial.dof_management()  # NT-by-l_dim1 array
        free_deg_test = self.fe_space_test.dof_management()  # NT-by-l_dim2 array
        # the area of the elements: NT-by-1 array(2D)
        area = self.fe_space_trial.space_mesh.transform_information()[0]
        l_dim1 = self.fe_space_trial.space_fem.total_local_dofs
        l_dim2 = self.fe_space_test.space_fem.total_local_dofs

        A = csr_array((dim_test, dim_trial), dtype=np.double)
        # assembling the matrix
        for i in range(Ni):
            # compute the reference point
            x_node = (1 - quad2d[i, 0] - quad2d[i, 1]) * np.array([0, 0]) + \
                    quad2d[i, 0] * np.array([1, 0]) + quad2d[i, 1] * np.array([0, 1])
            gv1 = self.fe_space_trial.fem_basis_functions_gradient_ref([], x_node)  # l_dim1-by-Nt-by-2 array
            gv2 = self.fe_space_test.fem_basis_functions_gradient_ref([], x_node)  # l_dim2-by-Nt-by-2 array
            # accumulate the matrix
            for l in range(l_dim1):
                for k in range(l_dim2):
                    # Apply the coefficient matrix: (a \nabla u) \cdot \nabla v
                    # gv1 rows are gradients, so gv1 @ a^T gives (a \nabla u).
                    # gu_rotated = gv1[l, :, :] @ coeff_mat.T
                    vv = quad2d[i, 2] * np.sum((gv1[l, :, :] @ diffusion_func(x_node).T) * (gv2[k, :, :]), axis=1) * area.T[0]  # NT-by-1 array
                    A = A + csr_array((vv, (free_deg_test[:, k] - 1, free_deg_trial[:, l] - 1)), shape=(dim_test, dim_trial),
                                    dtype=np.double)
        return A

    def get_mass_matrix(self) -> csr_array:
        """
        Return the mass matrix (cdot, cdot).
        """
        quad2d = quad.quad2d_triangle27()
        Ni = quad2d.shape[0]
        dim1 = self.fe_space_trial.space_dim
        dim2 = self.fe_space_test.space_dim
        free_deg1 = self.fe_space_trial.dof_management()  # NT-by-l_dim1 array
        free_deg2 = self.fe_space_test.dof_management()  # NT-by-l_dim2 array
        # the area of the elements: NT-by-1 array(2D)
        area = self.fe_space_trial.space_mesh.transform_information()[0]
        l_dim1 = self.fe_space_trial.space_fem.total_local_dofs
        l_dim2 = self.fe_space_test.space_fem.total_local_dofs

        M = csr_array((dim2, dim1), dtype=np.double)
        # assembling the matrix
        for i in range(Ni):
            # compute the reference point
            x_node = (1 - quad2d[i, 0] - quad2d[i, 1]) * np.array([0, 0]) + \
                    quad2d[i, 0] * np.array([1, 0]) + quad2d[i, 1] * np.array([0, 1])
            v1 = self.fe_space_trial.fem_basis_functions_value_ref([], x_node)  # NT-by-l_dim1 array
            v2 = self.fe_space_test.fem_basis_functions_value_ref([], x_node)  # NT-by-l_dim2 array
            # accumulate the matrix
            for l in range(l_dim1):
                for k in range(l_dim2):
                    vv = quad2d[i, 2] * v1[:, l] * v2[:, k] * area.T[0]  # NT-by-1 array
                    M = M + csr_array((vv, (free_deg2[:, k] - 1, free_deg1[:, l] - 1)), shape=(dim2, dim1),
                                    dtype=np.double)
        return M

    def get_reaction_matrix(
        self, reaction_func: "Callable[[npt.NDArray], npt.NDArray]"
    ) -> csr_array:
        """
        Assemble the reaction matrix ``(c(x) u, v)`` using the given scalar
        coefficient ``reaction_func``. ``reaction_func(x)`` may return shape
        ``(NT,)`` or ``(NT, 1)``; the values are evaluated at quadrature points
        on each element.
        """
        quad2d = quad.quad2d_triangle27()
        Ni = quad2d.shape[0]
        dim1 = self.fe_space_trial.space_dim
        dim2 = self.fe_space_test.space_dim
        free_deg1 = self.fe_space_trial.dof_management()
        free_deg2 = self.fe_space_test.dof_management()
        area = self.fe_space_trial.space_mesh.transform_information()[0]
        l_dim1 = self.fe_space_trial.space_fem.total_local_dofs
        l_dim2 = self.fe_space_test.space_fem.total_local_dofs

        mesh = self.fe_space_trial.space_mesh

        R = csr_array((dim2, dim1), dtype=np.double)
        for i in range(Ni):
            x_node = (1 - quad2d[i, 0] - quad2d[i, 1]) * np.array([0, 0]) + \
                    quad2d[i, 0] * np.array([1, 0]) + quad2d[i, 1] * np.array([0, 1])
            v1 = self.fe_space_trial.fem_basis_functions_value_ref([], x_node)
            v2 = self.fe_space_test.fem_basis_functions_value_ref([], x_node)
            x_elem = (1 - quad2d[i, 0] - quad2d[i, 1]) * mesh.node[mesh.elem[:, 0] - 1, :] + \
                    quad2d[i, 0] * mesh.node[mesh.elem[:, 1] - 1, :] + \
                    quad2d[i, 1] * mesh.node[mesh.elem[:, 2] - 1, :]
            cv = np.asarray(reaction_func(x_elem), dtype=np.double).reshape(-1)
            for l in range(l_dim1):
                for k in range(l_dim2):
                    vv = quad2d[i, 2] * cv * v1[:, l] * v2[:, k] * area.T[0]
                    R = R + csr_array(
                        (vv, (free_deg2[:, k] - 1, free_deg1[:, l] - 1)),
                        shape=(dim2, dim1),
                        dtype=np.double,
                    )
        return R

    def get_rhs_vec(self, rhs_func: Callable[[npt.NDArray], npt.NDArray]) -> npt.NDArray:
        """
        Return the right-hand side vector of the given function ``rhs_func``.
        """
        quad2d = quad.quad2d_triangle27()
        Ni = quad2d.shape[0]
        dim = self.fe_space_test.space_dim
        free_deg = self.fe_space_test.dof_management()  # NT-by-l_dim1 array
        # the area of the elements: NT-by-1 array(2D)
        area = self.fe_space_test.space_mesh.transform_information()[0]
        l_dim = self.fe_space_test.space_fem.total_local_dofs

        F = csr_array((dim, 1), dtype=np.double)
        mesh = self.fe_space_test.space_mesh
        NT = mesh.elem.shape[0]
        # assembling the vector
        for i in range(Ni):
            # compute the reference point
            x_node = (1 - quad2d[i, 0] - quad2d[i, 1]) * np.array([0, 0]) + \
                    quad2d[i, 0] * np.array([1, 0]) + quad2d[i, 1] * np.array([0, 1])
            v = self.fe_space_test.fem_basis_functions_value_ref([], x_node)  # NT-by-l_dim1 array
            # the points on the elements: NT-by-2
            x_elem = (1 - quad2d[i, 0] - quad2d[i, 1]) * mesh.node[mesh.elem[:, 0] - 1, :] + \
                    quad2d[i, 0] * mesh.node[mesh.elem[:, 1] - 1, :] + quad2d[i, 1] * mesh.node[mesh.elem[:, 2] - 1, :]
            # the values of the given function at the points
            Fv = rhs_func(x_elem).reshape(-1)  # Ensure Fv is a 1D array of shape (NT,)
            # accumulate the vector
            for k in range(l_dim):
                vv = quad2d[i, 2] * v[:, k] * Fv * area.T[0]  # NT-by-1 array
                F = F + csr_array((vv, (free_deg[:, k] - 1, np.zeros(NT, dtype=int))), shape=(dim, 1), dtype=np.double)
        return F.todense()
