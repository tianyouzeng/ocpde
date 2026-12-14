"""Tests for the MINRES solver on gmsh-based domains (L-shape)."""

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
    Objective,
    OCProblem,
    PDELinear,
)
from ocpde.solvers.minres import MINRES


class TestMINRESBndCtrlLshape:
    """MINRES on L-shaped Neumann boundary control (unconstrained).

    Exercises the matched-Schur preconditioner with a
    rectangular control coupling B_bdry of shape (N, n_b), n_b << N.

    min  1/2 ||y - y_d||^2_{L^2} + alpha/2 ||u||^2_{L^2(Gamma)}
         + <g_1, y>_{L^2(Gamma)}
    s.t. -Delta y + y = 0 in Omega, d_n y = u + g_2 on Gamma.

    No analytic solution is available; the tests check discrete KKT residuals.
    """

    OMEGA_ANGLE = 1.5 * np.pi
    LAM = float(np.pi / (1.5 * np.pi))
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
            g2 = -_yd_ufl(x)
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

        problem = OCProblem(pde=pde, obj=objective)

        return dict(
            problem=problem, N=N, n_b=n_b,
            K=K, B_bdry=B_bdry, rhs_g2=rhs_g2,
            H_yy=H_yy, H_uu=H_uu,
            _b_g_const=_b_g_const, _yd_const=_yd_const,
        )

    @classmethod
    def _solve(cls, ctx):
        solver = MINRES(
            problem=ctx["problem"], max_iter=200,
            rtol=1e-10, verbose=False,
        )
        sol = solver.solve()
        return sol, solver

    def test_kkt_residuals(self):
        ctx = self._build_problem()
        sol, _ = self._solve(ctx)
        N, n_b = ctx["N"], ctx["n_b"]

        y_h = sol[:N]
        u_h = sol[N:N + n_b]
        p_h = sol[N + n_b:]

        K = ctx["K"]
        B_bdry = ctx["B_bdry"]
        rhs_g2 = ctx["rhs_g2"]
        H_yy = ctx["H_yy"]
        H_uu = ctx["H_uu"]
        _b_g_const = ctx["_b_g_const"]
        _yd_const = ctx["_yd_const"]

        pde_res = K @ y_h - B_bdry @ u_h - rhs_g2
        adj_res = K.T @ p_h + (H_yy @ y_h - H_yy @ _yd_const) + _b_g_const
        opt_res = (H_uu @ u_h) - (B_bdry.T @ p_h)

        sol_norm = max(np.linalg.norm(y_h, np.inf), np.linalg.norm(p_h, np.inf), 1.0)
        rel_pde = np.linalg.norm(pde_res, np.inf) / sol_norm
        rel_adj = np.linalg.norm(adj_res, np.inf) / sol_norm
        rel_opt = np.linalg.norm(opt_res, np.inf) / sol_norm

        assert rel_pde < 1e-6, f"PDE residual too large: {rel_pde:.3e}"
        assert rel_adj < 1e-6, f"Adjoint residual too large: {rel_adj:.3e}"
        assert rel_opt < 1e-6, f"Optimality residual too large: {rel_opt:.3e}"

    def test_solver_converges(self):
        ctx = self._build_problem()
        _, solver = self._solve(ctx)
        assert solver.info == 0, f"MINRES did not converge: info={solver.info}"

    def test_solution_finite(self):
        ctx = self._build_problem()
        sol, _ = self._solve(ctx)
        assert np.all(np.isfinite(sol)), "Solution contains non-finite values"
