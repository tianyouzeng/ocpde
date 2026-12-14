"""Tests for the SSN solver on gmsh-based domains (L-shape, disk).

Neumann boundary control on the L-shape with the default and with an AMG-based
block-Schur preconditioner; convection-diffusion on the disk with AMG.
"""

import numpy as np
import pytest

gmsh = pytest.importorskip("gmsh")
dolfinx = pytest.importorskip("dolfinx")
ufl = pytest.importorskip("ufl")

import scipy.sparse as sp
from dolfinx import fem as dfem
from dolfinx import mesh as dmesh
import dolfinx.fem.petsc as fpetsc
from mpi4py import MPI
from petsc4py import PETSc

from ocpde.fem.utils.fenicsx import FenicsxLinearPDE
from ocpde.preconditioners.fenics_amg import HypreAMG
from ocpde.problems import (
    ControlConstraint,
    Objective,
    OCProblem,
    PDELinear,
    QuadObjective,
    StateQuadTerm,
    ControlQuadTerm,
)
from ocpde.solvers.ssn.solver import SSNLinear


class TestSSNBndCtrlLshape:
    """SSN on L-shaped Neumann boundary control.

    min  1/2 ||y - y_d||^2_{L^2} + alpha/2 ||u||^2_{L^2(Gamma)}
         + <g_1, y>_{L^2(Gamma)}
    s.t. -Delta y + y = 0 in Omega, d_n y = u + g_2 on Gamma,
         -0.5 <= u <= 0.5.

    Analytic optimum: y* = 0, p* = +y_d, u* = proj_{[-0.5,0.5]}(y_d|_Gamma).
    """

    OMEGA_ANGLE = 1.5 * np.pi
    LAM = float(np.pi / (1.5 * np.pi))
    LOWER_BOUND = -0.5
    UPPER_BOUND = 0.5
    ALPHA = 1.0
    FINE_H = 0.05

    @classmethod
    def _gmsh_lshape(cls, h):
        import gmsh
        from dolfinx.io.gmsh import model_to_mesh

        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.option.setNumber("Mesh.MeshSizeMin", h)
            gmsh.option.setNumber("Mesh.MeshSizeMax", h)
            gmsh.model.add("lshape")
            outer = gmsh.model.occ.addRectangle(-1.0, -1.0, 0.0, 2.0, 2.0)
            notch = gmsh.model.occ.addRectangle(0.0, -1.0, 0.0, 1.0, 1.0)
            gmsh.model.occ.cut([(2, outer)], [(2, notch)])
            gmsh.model.occ.synchronize()
            surfs = gmsh.model.getEntities(dim=2)
            gmsh.model.addPhysicalGroup(2, [s[1] for s in surfs], tag=1)
            gmsh.model.mesh.generate(2)
            data = model_to_mesh(gmsh.model, MPI.COMM_SELF, rank=0, gdim=2)
        finally:
            gmsh.finalize()
        return data.mesh

    @classmethod
    def _phi_np(cls, x):
        a = np.arctan2(x[1], x[0])
        return np.where(x[1] >= 0, a, a + 2.0 * np.pi)

    @classmethod
    def _yd_np(cls, x):
        r = np.sqrt(x[0] ** 2 + x[1] ** 2 + 1e-30)
        return -(r ** cls.LAM) * np.cos(cls.LAM * cls._phi_np(x))

    @classmethod
    def _scipy_csr_from_petsc(cls, A):
        A.assemble()
        ai, aj, av = A.getValuesCSR()
        return sp.csr_array((av, aj, ai), shape=A.size)

    @classmethod
    def _build_problem(cls):
        _R_EPS = 1e-30
        LAM = cls.LAM
        LOWER_BOUND = cls.LOWER_BOUND
        UPPER_BOUND = cls.UPPER_BOUND
        ALPHA = cls.ALPHA

        def _phi_ufl(x):
            a = ufl.atan2(x[1], x[0])
            return ufl.conditional(x[1] >= 0, a, a + 2.0 * ufl.pi)

        def _yd_ufl(x):
            r = ufl.sqrt(x[0] ** 2 + x[1] ** 2 + _R_EPS)
            return -(r ** LAM) * ufl.cos(LAM * _phi_ufl(x))

        def bcs_factory(V):
            return []

        def a_form(y, v):
            return ufl.inner(ufl.grad(y), ufl.grad(v)) * ufl.dx + y * v * ufl.dx

        def b_form(u, v):
            return u * v * ufl.dx

        def L_form(v, ctx):
            msh = ctx.mesh
            x = ufl.SpatialCoordinate(msh)
            yd = _yd_ufl(x)
            g2 = -ufl.min_value(ufl.max_value(yd, LOWER_BOUND), UPPER_BOUND)
            return g2 * v * ufl.ds

        fine_mesh = cls._gmsh_lshape(cls.FINE_H)
        pde_data = FenicsxLinearPDE(
            element=("Lagrange", 1),
            a_form=a_form, b_form=b_form, L_form=L_form,
            bcs_factory=bcs_factory, mesh_list=[fine_mesh],
        )
        N = pde_data.num_free_dof
        K = pde_data.K_free
        M_vol_cons = pde_data.M_free
        M_vol_lump_diag = pde_data.M_lump_free_diag
        M_vol_lump = pde_data.M_lump_free
        rhs_g2 = pde_data.rhs_free

        V = pde_data.V
        msh = pde_data.mesh
        y_tr = ufl.TrialFunction(V)
        v_te = ufl.TestFunction(V)
        M_bdry_form = dfem.form(y_tr * v_te * ufl.ds)
        M_bdry_full = cls._scipy_csr_from_petsc(fpetsc.assemble_matrix(M_bdry_form))

        msh.topology.create_connectivity(msh.topology.dim - 1, msh.topology.dim)
        bdry_facets = dmesh.exterior_facet_indices(msh.topology)
        bdry_dofs = np.sort(np.asarray(
            dfem.locate_dofs_topological(V, msh.topology.dim - 1, bdry_facets),
            dtype=np.int64,
        ))
        n_b = int(bdry_dofs.size)

        B_bdry = (M_bdry_full[:, bdry_dofs]).tocsr()
        M_bdry = (M_bdry_full[bdry_dofs, :][:, bdry_dofs]).tocsr()
        M_bdry_lump_full = np.asarray(M_bdry_full.sum(axis=1)).reshape(-1)
        M_bdry_lump_diag = M_bdry_lump_full[bdry_dofs].copy()
        M_bdry_lump = sp.diags_array(M_bdry_lump_diag, format="csr")

        n_facet = ufl.FacetNormal(msh)
        x_sym = ufl.SpatialCoordinate(msh)
        g1_ufl = -ufl.inner(ufl.grad(_yd_ufl(x_sym)), n_facet)
        b_g_petsc = fpetsc.assemble_vector(dfem.form(g1_ufl * v_te * ufl.ds))
        b_g_petsc.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        b_g = np.asarray(b_g_petsc.array, dtype=np.float64).copy()

        yd_nodal = pde_data.nodal_interpolation_free(cls._yd_np)

        H_yy = M_vol_cons.tocsr()
        H_uu = (ALPHA * M_bdry_lump).tocsr()
        H_yu = sp.csr_array((N, n_b))
        H_yy_lump_diag = np.asarray(M_vol_lump_diag, dtype=np.float64).reshape(-1).copy()
        H_uu_lump_diag = (ALPHA * np.asarray(M_bdry_lump_diag, dtype=np.float64)
                          .reshape(-1)).copy()
        _b_g_const = b_g.copy()
        _yd_const = yd_nodal.copy()

        def _obj(y, u):
            y_vec = np.asarray(y, dtype=np.float64).reshape(-1)
            u_vec = np.asarray(u, dtype=np.float64).reshape(-1)
            dy = y_vec - _yd_const
            return (0.5 * float(dy @ (H_yy @ dy)) + float(y_vec @ _b_g_const)
                    + 0.5 * float(u_vec @ (H_uu @ u_vec)))

        def _obj_grad_state(y, u):
            y_vec = np.asarray(y, dtype=np.float64).reshape(-1)
            return np.asarray(H_yy @ (y_vec - _yd_const)).reshape(-1) + _b_g_const

        def _obj_grad_control(y, u):
            u_vec = np.asarray(u, dtype=np.float64).reshape(-1)
            return np.asarray(H_uu @ u_vec).reshape(-1)

        def _obj_hess_state_state(y, u):
            return H_yy

        def _obj_hess_control_control(y, u):
            return H_uu

        def _obj_hess_state_control(y, u):
            return H_yu

        def _obj_hess_precond(y, u):
            inv_state = 1.0 / H_yy_lump_diag
            inv_ctrl = 1.0 / H_uu_lump_diag

            def _solve(r):
                r_vec = np.asarray(r, dtype=np.float64).reshape(-1)
                return np.concatenate(
                    [r_vec[:N] * inv_state, r_vec[N:N + n_b] * inv_ctrl])
            return _solve

        objective = Objective(
            obj=_obj,
            obj_grad_state=_obj_grad_state,
            obj_grad_control=_obj_grad_control,
            obj_hess_state_state=_obj_hess_state_state,
            obj_hess_control_control=_obj_hess_control_control,
            obj_hess_state_control=_obj_hess_state_control,
            is_obj_hess_const=True,
            is_obj_hess_block_diagonal=True,
            obj_hess_precond=_obj_hess_precond,
            obj_hess_state_state_lump=lambda y, u: H_yy_lump_diag.copy(),
            obj_hess_control_control_lump=lambda y, u: H_uu_lump_diag.copy(),
        )

        amg = HypreAMG(
            pc_hypre_boomeramg_strong_threshold=0.5,
            pc_hypre_boomeramg_coarsen_type="HMIS",
            pc_hypre_boomeramg_interp_type="ext+i",
        )

        pde = PDELinear(
            num_state_dof=N, lhs_mat=K, control_ops=[B_bdry],
            rhs_vec=rhs_g2, state_lump_diag=M_vol_lump_diag,
            control_lump_diags=[M_bdry_lump_diag],
            control_mass_mat=[M_bdry_lump], precond=amg,
        )

        control_constraint = ControlConstraint(
            lower_bounds=[np.full((n_b,), LOWER_BOUND)],
            upper_bounds=[np.full((n_b,), UPPER_BOUND)],
        )

        problem = OCProblem(
            pde=pde, obj=objective, control_constraint=control_constraint)

        return dict(
            problem=problem, pde_data=pde_data, N=N, n_b=n_b,
            bdry_dofs=bdry_dofs, K=K, B_bdry=B_bdry, rhs_g2=rhs_g2,
            M_vol_cons=M_vol_cons, M_bdry=M_bdry, yd_nodal=yd_nodal,
        )

    @classmethod
    def _solve(cls, problem):
        ssn = SSNLinear(
            problem=problem, prox_param=cls.ALPHA, atol=1e-8,
            gmres_sigma=1e-1, clip_control=True,
        )
        return ssn.solve()

    @classmethod
    def _exact_solutions(cls, ctx):
        vol_coords = ctx["pde_data"].free_dof_coordinates.T
        bdry_coords = ctx["pde_data"].dof_coordinates[ctx["bdry_dofs"], :].T
        y_star = np.zeros(ctx["N"], dtype=np.float64)
        p_star = cls._yd_np(vol_coords)
        u_star = np.clip(cls._yd_np(bdry_coords), cls.LOWER_BOUND, cls.UPPER_BOUND)
        return y_star, u_star, p_star

    def test_solution_accuracy(self):
        ctx = self._build_problem()
        sol = self._solve(ctx["problem"])
        N, n_b = ctx["N"], ctx["n_b"]

        y_h = sol[:N]
        u_h = sol[N:N + n_b]
        p_h = sol[N + n_b:2 * N + n_b]
        y_star, u_star, p_star = self._exact_solutions(ctx)

        def M_norm(v, mass):
            return float(np.sqrt((v.reshape(1, -1) @ (mass @ v.reshape(-1, 1)))[0, 0]))

        rel_y = M_norm(y_h - y_star, ctx["M_vol_cons"]) / M_norm(ctx["yd_nodal"], ctx["M_vol_cons"])
        rel_u = M_norm(u_h - u_star, ctx["M_bdry"]) / M_norm(u_star, ctx["M_bdry"])
        rel_p = M_norm(p_h - p_star, ctx["M_vol_cons"]) / M_norm(p_star, ctx["M_vol_cons"])

        assert rel_y < 0.1, f"State relative error too large: {rel_y:.3e}"
        assert rel_u < 0.1, f"Control relative error too large: {rel_u:.3e}"
        assert rel_p < 0.1, f"Adjoint relative error too large: {rel_p:.3e}"

    def test_pde_residual(self):
        ctx = self._build_problem()
        sol = self._solve(ctx["problem"])
        N, n_b = ctx["N"], ctx["n_b"]

        y_h = sol[:N]
        u_h = sol[N:N + n_b]
        pde_res = ctx["K"] @ y_h - ctx["B_bdry"] @ u_h - ctx["rhs_g2"]
        rhs_norm = np.linalg.norm(ctx["rhs_g2"], np.inf)
        assert np.linalg.norm(pde_res, np.inf) / max(rhs_norm, 1.0) < 1e-7

    def test_box_constraints(self):
        ctx = self._build_problem()
        sol = self._solve(ctx["problem"])
        N, n_b = ctx["N"], ctx["n_b"]
        u_h = sol[N:N + n_b]
        assert np.all(u_h >= self.LOWER_BOUND - 1e-6)
        assert np.all(u_h <= self.UPPER_BOUND + 1e-6)


class TestSSNBndCtrlLshapePrecond:
    """SSN on L-shaped boundary control with AMG-based block-Schur preconditioner.

    Same problem as TestSSNBndCtrlLshape but uses a custom Newton-system
    preconditioner (matched-Schur on (y,p), diagonal on (u, nu)).
    """

    OMEGA_ANGLE = 1.5 * np.pi
    LAM = float(np.pi / (1.5 * np.pi))
    LOWER_BOUND = -0.5
    UPPER_BOUND = 0.5
    ALPHA = 1.0
    FINE_H = 0.05

    @classmethod
    def _gmsh_lshape(cls, h):
        import gmsh
        from dolfinx.io.gmsh import model_to_mesh

        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.option.setNumber("Mesh.MeshSizeMin", h)
            gmsh.option.setNumber("Mesh.MeshSizeMax", h)
            gmsh.model.add("lshape")
            outer = gmsh.model.occ.addRectangle(-1.0, -1.0, 0.0, 2.0, 2.0)
            notch = gmsh.model.occ.addRectangle(0.0, -1.0, 0.0, 1.0, 1.0)
            gmsh.model.occ.cut([(2, outer)], [(2, notch)])
            gmsh.model.occ.synchronize()
            surfs = gmsh.model.getEntities(dim=2)
            gmsh.model.addPhysicalGroup(2, [s[1] for s in surfs], tag=1)
            gmsh.model.mesh.generate(2)
            data = model_to_mesh(gmsh.model, MPI.COMM_SELF, rank=0, gdim=2)
        finally:
            gmsh.finalize()
        return data.mesh

    @classmethod
    def _phi_np(cls, x):
        a = np.arctan2(x[1], x[0])
        return np.where(x[1] >= 0, a, a + 2.0 * np.pi)

    @classmethod
    def _yd_np(cls, x):
        r = np.sqrt(x[0] ** 2 + x[1] ** 2 + 1e-30)
        return -(r ** cls.LAM) * np.cos(cls.LAM * cls._phi_np(x))

    @classmethod
    def _scipy_csr_from_petsc(cls, A):
        A.assemble()
        ai, aj, av = A.getValuesCSR()
        return sp.csr_array((av, aj, ai), shape=A.size)

    @classmethod
    def _build_problem(cls):
        _R_EPS = 1e-30
        LAM = cls.LAM
        LOWER_BOUND = cls.LOWER_BOUND
        UPPER_BOUND = cls.UPPER_BOUND
        ALPHA = cls.ALPHA

        def _phi_ufl(x):
            a = ufl.atan2(x[1], x[0])
            return ufl.conditional(x[1] >= 0, a, a + 2.0 * ufl.pi)

        def _yd_ufl(x):
            r = ufl.sqrt(x[0] ** 2 + x[1] ** 2 + _R_EPS)
            return -(r ** LAM) * ufl.cos(LAM * _phi_ufl(x))

        def bcs_factory(V):
            return []

        def a_form(y, v):
            return ufl.inner(ufl.grad(y), ufl.grad(v)) * ufl.dx + y * v * ufl.dx

        def b_form(u, v):
            return u * v * ufl.dx

        def L_form(v, ctx):
            msh = ctx.mesh
            x = ufl.SpatialCoordinate(msh)
            yd = _yd_ufl(x)
            g2 = -ufl.min_value(ufl.max_value(yd, LOWER_BOUND), UPPER_BOUND)
            return g2 * v * ufl.ds

        fine_mesh = cls._gmsh_lshape(cls.FINE_H)
        pde_data = FenicsxLinearPDE(
            element=("Lagrange", 1),
            a_form=a_form, b_form=b_form, L_form=L_form,
            bcs_factory=bcs_factory, mesh_list=[fine_mesh],
        )
        N = pde_data.num_free_dof
        K = pde_data.K_free
        M_vol_cons = pde_data.M_free
        M_vol_lump_diag = pde_data.M_lump_free_diag
        M_vol_lump = pde_data.M_lump_free
        rhs_g2 = pde_data.rhs_free

        V = pde_data.V
        msh = pde_data.mesh
        y_tr = ufl.TrialFunction(V)
        v_te = ufl.TestFunction(V)
        M_bdry_form = dfem.form(y_tr * v_te * ufl.ds)
        M_bdry_full = cls._scipy_csr_from_petsc(fpetsc.assemble_matrix(M_bdry_form))

        msh.topology.create_connectivity(msh.topology.dim - 1, msh.topology.dim)
        bdry_facets = dmesh.exterior_facet_indices(msh.topology)
        bdry_dofs = np.sort(np.asarray(
            dfem.locate_dofs_topological(V, msh.topology.dim - 1, bdry_facets),
            dtype=np.int64,
        ))
        n_b = int(bdry_dofs.size)

        B_bdry = (M_bdry_full[:, bdry_dofs]).tocsr()
        M_bdry = (M_bdry_full[bdry_dofs, :][:, bdry_dofs]).tocsr()
        M_bdry_lump_full = np.asarray(M_bdry_full.sum(axis=1)).reshape(-1)
        M_bdry_lump_diag = M_bdry_lump_full[bdry_dofs].copy()
        M_bdry_lump = sp.diags_array(M_bdry_lump_diag, format="csr")

        n_facet = ufl.FacetNormal(msh)
        x_sym = ufl.SpatialCoordinate(msh)
        g1_ufl = -ufl.inner(ufl.grad(_yd_ufl(x_sym)), n_facet)
        b_g_petsc = fpetsc.assemble_vector(dfem.form(g1_ufl * v_te * ufl.ds))
        b_g_petsc.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        b_g = np.asarray(b_g_petsc.array, dtype=np.float64).copy()

        yd_nodal = pde_data.nodal_interpolation_free(cls._yd_np)

        H_yy = M_vol_cons.tocsr()
        H_uu = (ALPHA * M_bdry_lump).tocsr()
        H_yu = sp.csr_array((N, n_b))
        H_yy_lump_diag = np.asarray(M_vol_lump_diag, dtype=np.float64).reshape(-1).copy()
        H_uu_lump_diag = (ALPHA * np.asarray(M_bdry_lump_diag, dtype=np.float64)
                          .reshape(-1)).copy()
        _b_g_const = b_g.copy()
        _yd_const = yd_nodal.copy()

        def _obj(y, u):
            y_vec = np.asarray(y, dtype=np.float64).reshape(-1)
            u_vec = np.asarray(u, dtype=np.float64).reshape(-1)
            dy = y_vec - _yd_const
            return (0.5 * float(dy @ (H_yy @ dy)) + float(y_vec @ _b_g_const)
                    + 0.5 * float(u_vec @ (H_uu @ u_vec)))

        def _obj_grad_state(y, u):
            y_vec = np.asarray(y, dtype=np.float64).reshape(-1)
            return np.asarray(H_yy @ (y_vec - _yd_const)).reshape(-1) + _b_g_const

        def _obj_grad_control(y, u):
            u_vec = np.asarray(u, dtype=np.float64).reshape(-1)
            return np.asarray(H_uu @ u_vec).reshape(-1)

        def _obj_hess_state_state(y, u):
            return H_yy

        def _obj_hess_control_control(y, u):
            return H_uu

        def _obj_hess_state_control(y, u):
            return H_yu

        def _obj_hess_precond(y, u):
            inv_state = 1.0 / H_yy_lump_diag
            inv_ctrl = 1.0 / H_uu_lump_diag

            def _solve(r):
                r_vec = np.asarray(r, dtype=np.float64).reshape(-1)
                return np.concatenate(
                    [r_vec[:N] * inv_state, r_vec[N:N + n_b] * inv_ctrl])
            return _solve

        objective = Objective(
            obj=_obj,
            obj_grad_state=_obj_grad_state,
            obj_grad_control=_obj_grad_control,
            obj_hess_state_state=_obj_hess_state_state,
            obj_hess_control_control=_obj_hess_control_control,
            obj_hess_state_control=_obj_hess_state_control,
            is_obj_hess_const=True,
            is_obj_hess_block_diagonal=True,
            obj_hess_precond=_obj_hess_precond,
            obj_hess_state_state_lump=lambda y, u: H_yy_lump_diag.copy(),
            obj_hess_control_control_lump=lambda y, u: H_uu_lump_diag.copy(),
        )

        amg = HypreAMG(
            pc_hypre_boomeramg_strong_threshold=0.5,
            pc_hypre_boomeramg_coarsen_type="HMIS",
            pc_hypre_boomeramg_interp_type="ext+i",
        )

        pde = PDELinear(
            num_state_dof=N, lhs_mat=K, control_ops=[B_bdry],
            rhs_vec=rhs_g2, state_lump_diag=M_vol_lump_diag,
            control_lump_diags=[M_bdry_lump_diag],
            control_mass_mat=[M_bdry_lump], precond=amg,
        )

        control_constraint = ControlConstraint(
            lower_bounds=[np.full((n_b,), LOWER_BOUND)],
            upper_bounds=[np.full((n_b,), UPPER_BOUND)],
        )

        problem = OCProblem(
            pde=pde, obj=objective, control_constraint=control_constraint)

        return dict(
            problem=problem, pde_data=pde_data, N=N, n_b=n_b,
            bdry_dofs=bdry_dofs, K=K, B_bdry=B_bdry, rhs_g2=rhs_g2,
            M_vol_cons=M_vol_cons, M_bdry=M_bdry, yd_nodal=yd_nodal,
            H_yy_lump_diag=H_yy_lump_diag, H_uu_lump_diag=H_uu_lump_diag,
            M_bdry_lump_diag=M_bdry_lump_diag,
        )

    @classmethod
    def _build_newton_precond(cls, ctx):
        problem = ctx["problem"]
        N = ctx["N"]
        N_u = ctx["n_b"]
        K_csr = ctx["K"]
        H_yy_lump_diag = ctx["H_yy_lump_diag"]
        H_uu_lump_diag = ctx["H_uu_lump_diag"]
        M_c_lump_diag = np.asarray(ctx["M_bdry_lump_diag"], dtype=np.float64).reshape(-1)
        ALPHA = cls.ALPHA

        lb = np.asarray(problem.control_constraint.lower_bound).reshape(-1)
        ub = np.asarray(problem.control_constraint.upper_bound).reshape(-1)

        amg = HypreAMG(
            pc_hypre_boomeramg_strong_threshold=0.5,
            pc_hypre_boomeramg_coarsen_type="HMIS",
            pc_hypre_boomeramg_interp_type="ext+i",
        )
        amg.set_matrix(K_csr)
        K_T = K_csr.T.tocsr()

        def _amg_apply(rhs):
            return amg.solve(np.asarray(rhs).reshape(-1, 1)).reshape(-1)

        def _where_active_from_iter(iter_current):
            u = iter_current[N:N + N_u]
            mu = iter_current[2 * N + N_u:]
            c_a = mu + ALPHA * (u - lb)
            c_b = mu + ALPHA * (u - ub)
            is_active = (c_a < 0).astype(int) + (c_b > 0).astype(int)
            return np.where(is_active == 1)[0]

        def newton_system_precond(residual, iter_current):
            residual = np.asarray(residual, dtype=np.float64).reshape(-1)
            iter_current = np.asarray(iter_current, dtype=np.float64).reshape(-1)
            N_active = residual.shape[0] - (2 * N + N_u)

            r_y = residual[:N]
            r_u = residual[N:N + N_u]
            r_p = residual[N + N_u:2 * N + N_u]
            r_nu = residual[2 * N + N_u:]

            du = r_u / H_uu_lump_diag
            if N_active > 0:
                where_active = _where_active_from_iter(iter_current)
                dnu = r_nu / M_c_lump_diag[where_active]
            else:
                dnu = np.zeros(0, dtype=np.float64)

            tmp = _amg_apply(r_p)
            tmp = H_yy_lump_diag * tmp
            dp = _amg_apply(tmp)
            dy = (r_y - K_T @ dp) / H_yy_lump_diag

            return np.concatenate([dy, du, dp, dnu])

        return newton_system_precond

    @classmethod
    def _solve(cls, ctx):
        newton_precond = cls._build_newton_precond(ctx)
        ssn = SSNLinear(
            problem=ctx["problem"], prox_param=cls.ALPHA, atol=1e-8,
            gmres_sigma=1e-1, newton_precond=newton_precond, clip_control=True,
        )
        return ssn.solve()

    @classmethod
    def _exact_solutions(cls, ctx):
        vol_coords = ctx["pde_data"].free_dof_coordinates.T
        bdry_coords = ctx["pde_data"].dof_coordinates[ctx["bdry_dofs"], :].T
        y_star = np.zeros(ctx["N"], dtype=np.float64)
        p_star = cls._yd_np(vol_coords)
        u_star = np.clip(cls._yd_np(bdry_coords), cls.LOWER_BOUND, cls.UPPER_BOUND)
        return y_star, u_star, p_star

    def test_solution_accuracy(self):
        ctx = self._build_problem()
        sol = self._solve(ctx)
        N, n_b = ctx["N"], ctx["n_b"]

        y_h = sol[:N]
        u_h = sol[N:N + n_b]
        p_h = sol[N + n_b:2 * N + n_b]
        y_star, u_star, p_star = self._exact_solutions(ctx)

        def M_norm(v, mass):
            return float(np.sqrt((v.reshape(1, -1) @ (mass @ v.reshape(-1, 1)))[0, 0]))

        rel_y = M_norm(y_h - y_star, ctx["M_vol_cons"]) / M_norm(ctx["yd_nodal"], ctx["M_vol_cons"])
        rel_u = M_norm(u_h - u_star, ctx["M_bdry"]) / M_norm(u_star, ctx["M_bdry"])
        rel_p = M_norm(p_h - p_star, ctx["M_vol_cons"]) / M_norm(p_star, ctx["M_vol_cons"])

        assert rel_y < 0.1, f"State relative error too large: {rel_y:.3e}"
        assert rel_u < 0.1, f"Control relative error too large: {rel_u:.3e}"
        assert rel_p < 0.1, f"Adjoint relative error too large: {rel_p:.3e}"

    def test_pde_residual(self):
        ctx = self._build_problem()
        sol = self._solve(ctx)
        N, n_b = ctx["N"], ctx["n_b"]

        y_h = sol[:N]
        u_h = sol[N:N + n_b]
        pde_res = ctx["K"] @ y_h - ctx["B_bdry"] @ u_h - ctx["rhs_g2"]
        rhs_norm = np.linalg.norm(ctx["rhs_g2"], np.inf)
        # SSN's native r_p block, which the stop drives to rtol * Ref_p = 1e-6 * 1.
        assert np.linalg.norm(pde_res, np.inf) / max(rhs_norm, 1.0) < 1e-6

    def test_box_constraints(self):
        ctx = self._build_problem()
        sol = self._solve(ctx)
        N, n_b = ctx["N"], ctx["n_b"]
        u_h = sol[N:N + n_b]
        assert np.all(u_h >= self.LOWER_BOUND - 1e-6)
        assert np.all(u_h <= self.UPPER_BOUND + 1e-6)


class TestSSNConvDiffDisk:
    """SSN on convection-diffusion OCP on unit-disk domain (gmsh).

    min  1/2 ||y - y_d||_M^2 + alpha/2 ||u||_M^2
    s.t. -Delta y + v.grad y + y = u + f in disk,
         d_n y = g on boundary,  -0.2 <= u <= 0.2.

    Manufactured solution: y* = x1^2, p* = alpha*(1-r^2)^2*x1,
    u* = clip((1-r^2)^2*x1, -0.2, 0.2).
    """

    ALPHA = 1e-2
    LOWER_BOUND = -0.2
    UPPER_BOUND = 0.2
    FINE_H = 0.03

    @classmethod
    def _gmsh_disk(cls, h):
        import gmsh
        from dolfinx.io.gmsh import model_to_mesh

        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.option.setNumber("Mesh.MeshSizeMin", h)
            gmsh.option.setNumber("Mesh.MeshSizeMax", h)
            gmsh.model.add(f"disk_h{h}")
            gmsh.model.occ.addDisk(0.0, 0.0, 0.0, 1.0, 1.0)
            gmsh.model.occ.synchronize()
            surfs = gmsh.model.getEntities(dim=2)
            gmsh.model.addPhysicalGroup(2, [s[1] for s in surfs], tag=1)
            gmsh.model.mesh.generate(2)
            data = model_to_mesh(gmsh.model, MPI.COMM_SELF, rank=0, gdim=2)
        finally:
            gmsh.finalize()
        return data.mesh

    @classmethod
    def _exact_state_expr(cls, x):
        return x[0] ** 2

    @classmethod
    def _exact_adjoint_expr(cls, x):
        return cls.ALPHA * (1.0 - x[0] ** 2 - x[1] ** 2) ** 2 * x[0]

    @classmethod
    def _exact_control_expr(cls, x):
        return np.clip(
            (1.0 - x[0] ** 2 - x[1] ** 2) ** 2 * x[0],
            cls.LOWER_BOUND, cls.UPPER_BOUND)

    @classmethod
    def _build_problem(cls):
        ALPHA = cls.ALPHA
        LOWER_BOUND = cls.LOWER_BOUND
        UPPER_BOUND = cls.UPPER_BOUND

        def _convection_field_ufl(x):
            return ufl.as_vector([-2.0 * x[1], 2.0 * x[0]])

        def bcs_factory(V):
            return []

        def a_form(y, w):
            x = ufl.SpatialCoordinate(y.ufl_function_space().mesh)
            vfield = _convection_field_ufl(x)
            return (
                ufl.inner(ufl.grad(y), ufl.grad(w)) * ufl.dx
                + ufl.inner(vfield, ufl.grad(y)) * w * ufl.dx
                + y * w * ufl.dx
            )

        def b_form(u, w):
            return u * w * ufl.dx

        def L_form(w, ctx):
            msh = ctx.mesh
            x = ufl.SpatialCoordinate(msh)
            n = ufl.FacetNormal(msh)
            r2 = x[0] ** 2 + x[1] ** 2
            u_star_unclipped = (1.0 - r2) ** 2 * x[0]
            u_star = ufl.min_value(ufl.max_value(u_star_unclipped, LOWER_BOUND), UPPER_BOUND)
            vfield = _convection_field_ufl(x)
            grad_y_star = ufl.as_vector([2.0 * x[0], 0.0])
            f = -2.0 + ufl.inner(vfield, grad_y_star) + x[0] ** 2 - u_star
            g = ufl.inner(grad_y_star, n)
            return f * w * ufl.dx + g * w * ufl.ds

        def target_yd_expr(x):
            r2 = x[0] ** 2 + x[1] ** 2
            one_minus_r2 = 1.0 - r2
            minus_lap_p = ALPHA * (16.0 * x[0] - 24.0 * x[0] * r2)
            minus_v_dot_grad_p = ALPHA * 2.0 * x[1] * one_minus_r2 ** 2
            p_star = ALPHA * one_minus_r2 ** 2 * x[0]
            return cls._exact_state_expr(x) + (minus_lap_p + minus_v_dot_grad_p + p_star)

        fine_mesh = cls._gmsh_disk(cls.FINE_H)
        pde_data = FenicsxLinearPDE(
            element=("Lagrange", 1),
            a_form=a_form, b_form=b_form, L_form=L_form,
            bcs_factory=bcs_factory, mesh_list=[fine_mesh],
        )

        K = pde_data.K_free
        M_lump = pde_data.M_lump_free
        M_lump_diag = pde_data.M_lump_free_diag
        rhs_vec = pde_data.rhs_free
        N = pde_data.num_free_dof

        amg = HypreAMG(
            pc_hypre_boomeramg_strong_threshold=0.5,
            pc_hypre_boomeramg_coarsen_type="HMIS",
            pc_hypre_boomeramg_interp_type="ext+i",
        )

        yd_free = pde_data.nodal_interpolation_free(target_yd_expr).reshape(-1, 1)
        objective = QuadObjective(
            state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_lump,
                                       target_vec=yd_free, mass_lump_diag=M_lump_diag)],
            control_terms=[ControlQuadTerm(weight=ALPHA, mass_mat=M_lump,
                                           mass_lump_diag=M_lump_diag)],
        )
        pde = PDELinear(
            num_state_dof=N, lhs_mat=K, control_ops=[M_lump],
            rhs_vec=rhs_vec, state_lump_diag=M_lump_diag,
            control_lump_diags=[M_lump_diag],
            control_mass_mat=[M_lump], precond=amg,
        )
        control_constraint = ControlConstraint(
            lower_bounds=[np.full((N,), LOWER_BOUND)],
            upper_bounds=[np.full((N,), UPPER_BOUND)],
        )
        problem = OCProblem(
            pde=pde, obj=objective, control_constraint=control_constraint)

        return dict(
            problem=problem, pde_data=pde_data, N=N,
            K=K, M_lump=M_lump, rhs_vec=rhs_vec,
        )

    @classmethod
    def _solve(cls, problem):
        ssn = SSNLinear(
            problem=problem, prox_param=cls.ALPHA, atol=1e-8,
            gmres_sigma=1e-1, clip_control=True,
        )
        return ssn.solve()

    def test_solution_accuracy(self):
        ctx = self._build_problem()
        sol = self._solve(ctx["problem"])
        N = ctx["N"]
        M_op = ctx["M_lump"]

        y_h = sol[:N]
        u_h = sol[N:2 * N]

        free_coords = ctx["pde_data"].free_dof_coordinates.T
        y_star = self._exact_state_expr(free_coords)
        u_star = self._exact_control_expr(free_coords)

        diff_y = (y_h - y_star).reshape(-1, 1)
        diff_u = (u_h - u_star).reshape(-1, 1)
        u_star_col = u_star.reshape(-1, 1)
        y_star_col = y_star.reshape(-1, 1)

        err_y_M = float(np.sqrt((diff_y.T @ (M_op @ diff_y))[0, 0]))
        err_u_M = float(np.sqrt((diff_u.T @ (M_op @ diff_u))[0, 0]))
        norm_y_M = float(np.sqrt((y_star_col.T @ (M_op @ y_star_col))[0, 0]))
        norm_u_M = float(np.sqrt((u_star_col.T @ (M_op @ u_star_col))[0, 0]))

        rel_err_y = err_y_M / norm_y_M
        rel_err_u = err_u_M / norm_u_M

        assert rel_err_y < 5e-2, f"State relative error too large: {rel_err_y:.3e}"
        assert rel_err_u < 5e-2, f"Control relative error too large: {rel_err_u:.3e}"

    def test_pde_residual(self):
        ctx = self._build_problem()
        sol = self._solve(ctx["problem"])
        N = ctx["N"]

        y_h = sol[:N]
        u_h = sol[N:2 * N]
        pde_res = ctx["K"] @ y_h - ctx["M_lump"] @ u_h - ctx["rhs_vec"]
        rhs_norm = np.linalg.norm(ctx["rhs_vec"], np.inf)
        assert np.linalg.norm(pde_res, np.inf) / max(rhs_norm, 1.0) < 1e-7

    def test_box_constraints(self):
        ctx = self._build_problem()
        sol = self._solve(ctx["problem"])
        N = ctx["N"]
        u_h = sol[N:2 * N]
        assert np.all(u_h >= self.LOWER_BOUND - 1e-6)
        assert np.all(u_h <= self.UPPER_BOUND + 1e-6)
