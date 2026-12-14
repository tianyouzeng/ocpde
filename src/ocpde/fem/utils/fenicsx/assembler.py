"""FEniCSx helper that automates linear-PDE FEM assembly + MG construction.

User workflow (see ``examples/ssn/elliptic_ssn_fenicsx_amg.py``)::

    def make_coarse_mesh():
        return dolfinx.mesh.create_unit_square(MPI.COMM_SELF, 2, 2)

    def make_bcs(V):
        # locate boundary, return list[dolfinx.fem.DirichletBC]
        ...

    def a_form(y, v):
        return ufl.inner(ufl.grad(y), ufl.grad(v)) * ufl.dx

    def b_form(u, v):
        return u * v * ufl.dx

    def L_form(v, ctx):
        f = dolfinx.fem.Function(ctx.V); f.interpolate(rhs_callable)
        return f * v * ufl.dx

    pde = FenicsxLinearPDE(make_coarse_mesh, num_refinements=6,
                           element=("Lagrange", 1),
                           a_form=a_form, b_form=b_form, L_form=L_form,
                           bcs_factory=make_bcs)
    K        = pde.K_free          # discretized a(y, v)
    B        = pde.B_free          # discretized b(u, v)
    rhs      = pde.rhs_free        # discretized L(v), with BC lift
    M        = pde.M_free          # consistent mass on free DOFs (always built)
    M_lump_d = pde.M_lump_free_diag
    mg       = pde.multigrid       # PrebuiltMultigrid V-cycle for K
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

import basix
import dolfinx
import dolfinx.fem.petsc as _fpetsc
import ufl
from dolfinx import fem as _fem
from dolfinx import mesh as _dmesh
from petsc4py import PETSc

from .multigrid import PrebuiltMultigrid


# ---------------------------------------------------------------------------
# Mesh / space hierarchy construction
# ---------------------------------------------------------------------------
def _refine_mesh(msh: _dmesh.Mesh) -> _dmesh.Mesh:
    msh.topology.create_entities(1)
    out = _dmesh.refine(msh, partitioner=None)
    return out[0] if isinstance(out, tuple) else out


def _scipy_csr_from_petsc(A: PETSc.Mat) -> sp.csr_array:
    A.assemble()
    ai, aj, av = A.getValuesCSR()
    return sp.csr_array((av, aj, ai), shape=A.size)


# ---------------------------------------------------------------------------
# Free-DOF identification from a list of Dirichlet BCs
# ---------------------------------------------------------------------------
def _free_dofs(V: _fem.FunctionSpace, bcs: Sequence[_fem.DirichletBC]) -> np.ndarray:
    N = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
    if not bcs:
        return np.arange(N, dtype=np.int32)
    bc_dofs = np.unique(np.concatenate([bc._cpp_object.dof_indices()[0] for bc in bcs]))
    return np.setdiff1d(np.arange(N, dtype=np.int32), bc_dofs, assume_unique=True)


# ---------------------------------------------------------------------------
# Prolongation between two nested spaces via one-hot interpolation, exact
# where Function.interpolate_nonmatching is exact on nested meshes; for
# non-nested or higher-order spaces it remains correct but is not a
# Galerkin-projection prolongation.
# ---------------------------------------------------------------------------
def _build_prolongation(
    V_coarse: _fem.FunctionSpace,
    V_fine: _fem.FunctionSpace,
    padding: float = 1e-14,
) -> sp.csr_array:
    fine_mesh = V_fine.mesh
    fine_cells = np.arange(
        fine_mesh.topology.index_map(fine_mesh.topology.dim).size_local,
        dtype=np.int32,
    )
    interp_data = _fem.create_interpolation_data(V_fine, V_coarse, fine_cells, padding=padding)
    u_c = _fem.Function(V_coarse)
    u_f = _fem.Function(V_fine)
    bs_c = V_coarse.dofmap.index_map_bs
    bs_f = V_fine.dofmap.index_map_bs
    N_c = V_coarse.dofmap.index_map.size_local * bs_c
    N_f = V_fine.dofmap.index_map.size_local * bs_f

    rows, cols, vals = [], [], []
    for j in range(N_c):
        u_c.x.array[:] = 0.0
        u_c.x.array[j] = 1.0
        u_f.x.array[:] = 0.0
        u_f.interpolate_nonmatching(u_c, fine_cells, interpolation_data=interp_data)
        col = u_f.x.array[:N_f]
        nz = np.flatnonzero(np.abs(col) > 1e-14)
        rows.append(nz)
        cols.append(np.full(nz.size, j, dtype=np.int32))
        vals.append(col[nz])
    rows = np.concatenate(rows) if rows else np.empty(0, dtype=np.int32)
    cols = np.concatenate(cols) if cols else np.empty(0, dtype=np.int32)
    vals = np.concatenate(vals) if vals else np.empty(0, dtype=np.float64)
    return sp.csr_array((vals, (rows, cols)), shape=(N_f, N_c))


# ---------------------------------------------------------------------------
# Public assembler context
# ---------------------------------------------------------------------------
@dataclass
class FenicsxAssemblyContext:
    """Bundle handed to user-supplied form factories.

    Holds the finest-level function space ``V`` and ``mesh``.
    """

    V: _fem.FunctionSpace
    mesh: _dmesh.Mesh


class FenicsxLinearPDE:
    """Automated FEM assembly for the parametric linear PDE ``a(y, v) = b(u, v) + L(v)``.

    Parameters
    ----------
    coarse_mesh_factory
        Zero-argument callable returning the coarse-level
        :class:`dolfinx.mesh.Mesh`.
    num_refinements
        Number of uniform refinements applied on top of the coarse mesh
        (``num_refinements + 1`` levels total, finest last).
    element
        ``(family, degree)`` tuple forwarded to :func:`dolfinx.fem.functionspace`.
    a_form
        Callable ``(y, v) -> ufl.Form`` for the state bilinear form.
    b_form
        Callable ``(u, v) -> ufl.Form`` for the control coupling form.
        ``None`` means the consistent mass coupling ``u * v * dx``.
    L_form
        Callable ``(v, ctx) -> ufl.Form`` for the load functional.
        ``ctx`` is a :class:`FenicsxAssemblyContext` giving access to the
        finest function space.
    bcs_factory
        Callable ``V -> Sequence[dolfinx.fem.DirichletBC]`` invoked on every
        level to identify its free DOFs.
    """

    def __init__(
        self,
        coarse_mesh_factory: Optional[Callable[[], _dmesh.Mesh]] = None,
        *,
        num_refinements: int = 0,
        element: tuple[str, int] = ("Lagrange", 1),
        a_form: Callable[[ufl.Argument, ufl.Argument], ufl.Form],
        b_form: Optional[Callable[[ufl.Argument, ufl.Argument], ufl.Form]] = None,
        L_form: Callable[[ufl.Argument, "FenicsxAssemblyContext"], ufl.Form],
        bcs_factory: Callable[[_fem.FunctionSpace], Sequence[_fem.DirichletBC]],
        padding: float = 1e-14,
        refine_postprocess: Optional[Callable[[_dmesh.Mesh], None]] = None,
        mesh_list: Optional[Sequence[_dmesh.Mesh]] = None,
    ):
        if mesh_list is not None:
            mesh_list = list(mesh_list)
            if len(mesh_list) == 0:
                raise ValueError("mesh_list must contain at least one mesh")
        else:
            if coarse_mesh_factory is None:
                raise ValueError("Either mesh_list or coarse_mesh_factory must be supplied")
            if num_refinements < 0:
                raise ValueError("num_refinements must be non-negative")
            mesh_list = [coarse_mesh_factory()]
            for _ in range(num_refinements):
                refined = _refine_mesh(mesh_list[-1])
                if refine_postprocess is not None:
                    refine_postprocess(refined)
                mesh_list.append(refined)

        V_list = [_fem.functionspace(m, element) for m in mesh_list]
        bcs_list = [list(bcs_factory(V)) for V in V_list]
        free_list = [_free_dofs(V, bcs) for V, bcs in zip(V_list, bcs_list)]

        self.mesh_list = mesh_list
        self.V_list = V_list
        self.bcs_list = bcs_list
        self.free_dof_list = free_list

        self.mesh = mesh_list[-1]
        self.V = V_list[-1]
        self.bcs = bcs_list[-1]
        self.free_dof = free_list[-1]
        self.num_free_dof = int(self.free_dof.size)

        ctx = FenicsxAssemblyContext(V=self.V, mesh=self.mesh)

        # --- forms on finest space
        y = ufl.TrialFunction(self.V)
        v = ufl.TestFunction(self.V)
        a_ufl = a_form(y, v)
        b_ufl = (b_form(y, v) if b_form is not None else y * v * ufl.dx)
        m_ufl = y * v * ufl.dx
        L_ufl = L_form(v, ctx)

        a_compiled = _fem.form(a_ufl)
        b_compiled = _fem.form(b_ufl)
        m_compiled = _fem.form(m_ufl)
        L_compiled = _fem.form(L_ufl)

        # --- assemble full matrices (no BC application -- we restrict instead)
        K_full = _scipy_csr_from_petsc(_fpetsc.assemble_matrix(a_compiled))
        B_full = _scipy_csr_from_petsc(_fpetsc.assemble_matrix(b_compiled))
        M_full = _scipy_csr_from_petsc(_fpetsc.assemble_matrix(m_compiled))

        # --- assemble RHS with Dirichlet lift
        b_vec = _fpetsc.assemble_vector(L_compiled)
        _fpetsc.apply_lifting(b_vec, [a_compiled], bcs=[self.bcs])
        b_vec.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        _fpetsc.set_bc(b_vec, self.bcs)
        rhs_full = np.asarray(b_vec.array, dtype=np.float64).copy()

        # --- restrict to free DOFs on finest level
        fd = self.free_dof
        self.K_full = K_full
        self.B_full = B_full
        self.M_full = M_full
        self.rhs_full = rhs_full
        self.K_free = K_full[fd, :][:, fd]
        self.B_free = B_full[fd, :][:, fd]
        self.M_free = M_full[fd, :][:, fd]
        self.rhs_free = rhs_full[fd].copy()

        # --- lumped mass: row-sum on full space, diagonal, then restrict
        lump_full = np.asarray(M_full.sum(axis=1)).reshape(-1)
        self.M_lump_full_diag = lump_full
        self.M_lump_free_diag = lump_full[fd].copy()
        self.M_lump_free = sp.diags_array(self.M_lump_free_diag, format="csr")

        # --- prolongations on free DOFs (coarse-to-fine)
        prolongations: list[sp.csr_array] = []
        for k in range(len(V_list) - 1):
            P_full = _build_prolongation(V_list[k], V_list[k + 1], padding=padding)
            P_free = P_full[free_list[k + 1], :][:, free_list[k]]
            prolongations.append(P_free)
        self.prolongations_coarse_to_fine = prolongations

        # --- multigrid V-cycle, ready for set_matrix
        self.multigrid = PrebuiltMultigrid(prolongations) if prolongations else None

    # ------------------------------------------------------------------
    # Convenience: nodal interpolation on free DOFs
    # ------------------------------------------------------------------
    def nodal_interpolation_free(
        self, expr: Callable[[npt.NDArray], npt.NDArray]
    ) -> np.ndarray:
        """Interpolate ``expr(x)`` into the finest FE space and restrict to free DOFs.

        ``expr`` receives the spatial coordinates with shape ``(gdim, N_pts)``
        (the standard FEniCSx convention) and must return either a 1-D array
        of length ``N_pts`` or a 2-D array of shape ``(value_size, N_pts)``.
        """
        f = _fem.Function(self.V)
        f.interpolate(expr)
        return np.asarray(f.x.array[self.free_dof].copy(), dtype=np.float64)

    @property
    def dof_coordinates(self) -> np.ndarray:
        """Coordinates of all DOFs on the finest level, shape ``(N, gdim)``."""
        return self.V.tabulate_dof_coordinates()[:, : self.mesh.geometry.dim]

    @property
    def free_dof_coordinates(self) -> np.ndarray:
        """Coordinates of the free DOFs on the finest level."""
        return self.dof_coordinates[self.free_dof, :]
