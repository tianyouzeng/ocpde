"""Tests for the SSN (semismooth Newton) solver without FEniCS dependencies.

Elliptic OCP on (0,1)^2, parabolic OCP on (-1,1)^2, the MINRES validity gate
(``minres_check_level`` 0/1/2) and the ``init_state_solve`` seeding of the state.
"""

import inspect

import numpy as np
import pytest
import scipy.sparse as sp

from ocpde.fem.utils.unit_square_tri_mesh_p1 import UnitSquareTriMeshP1
from ocpde.preconditioners.multigrid import TriangleP1Multigrid
from ocpde.problems import (
    OCProblem,
    PDELinear,
    ControlConstraint,
    QuadObjective,
    StateQuadTerm,
    ControlQuadTerm,
)
from ocpde.solvers.ssn.solver import SSNLinear


class TestSSNEllipticDirichlet:
    """SSN on the elliptic OCP with Dirichlet BCs.

    min  1/2 ||y - y_d||_M^2 + alpha/2 ||u||_M^2
    s.t. -Delta y = u + f in (0,1)^2,  y=0 on boundary,  a <= u <= b.
    """

    ALPHA = 1e-3
    LOWER_BOUND = 0.3
    UPPER_BOUND = 1.0
    DISCRET_LEVEL = 5

    @classmethod
    def _build_problem(cls):
        alpha = cls.ALPHA
        lower, upper = cls.LOWER_BOUND, cls.UPPER_BOUND

        sin_mode = lambda x: np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])
        exact_control = lambda x: np.clip(2.0 * sin_mode(x), lower, upper)
        exact_state = lambda x: np.pi**2 * alpha * sin_mode(x)
        rhs_f = lambda x: 2.0 * np.pi**4 * alpha * sin_mode(x) - exact_control(x)
        target_state = lambda x: 5.0 * np.pi**2 * alpha * sin_mode(x)

        fem = UnitSquareTriMeshP1(discret_level=cls.DISCRET_LEVEL)
        N = fem.num_free_dof

        K = fem.stiffness_free(lambda x: np.eye(2))
        M_lump = fem.mass_lumped_free()
        M_lump_diag = np.asarray(M_lump.diagonal(), dtype=np.float64)

        ydh_free = fem.nodal_interpolation_free(target_state)
        rhs_vec = fem.rhs_vec_free(rhs_f)

        multigrid = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
        multigrid.construct_res_list()

        objective = QuadObjective(
            state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_lump,
                                       target_vec=ydh_free, mass_lump_diag=M_lump_diag)],
            control_terms=[ControlQuadTerm(weight=alpha, mass_mat=M_lump,
                                           mass_lump_diag=M_lump_diag)],
        )
        pde = PDELinear(
            num_state_dof=N, lhs_mat=K, control_ops=[M_lump],
            rhs_vec=rhs_vec, state_lump_diag=M_lump_diag,
            control_lump_diags=[M_lump_diag],
            control_mass_mat=[M_lump], precond=multigrid,
        )
        control_constraint = ControlConstraint(
            lower_bounds=[np.full((N,), lower)],
            upper_bounds=[np.full((N,), upper)],
        )
        problem = OCProblem(pde=pde, obj=objective,
                            control_constraint=control_constraint)

        node_free = fem.node[fem.free_dof, :]
        u_star = exact_control(node_free).reshape(-1)
        y_star = exact_state(node_free).reshape(-1)
        return problem, u_star, y_star, M_lump

    @classmethod
    def _solve(cls, problem):
        ssn = SSNLinear(problem=problem, prox_param=cls.ALPHA, rtol=0.0,
                      atol=1e-8, gmres_sigma=1e-1, clip_control=True)
        sol = ssn.solve()
        N = problem.pde.num_state_dof
        y_h = sol[:N]
        u_h = sol[N:2*N]
        return y_h, u_h

    def test_solution_accuracy(self):
        problem, u_star, y_star, M_op = self._build_problem()
        y_h, u_h = self._solve(problem)

        rel_err_u = np.linalg.norm(u_h - u_star, np.inf) / np.linalg.norm(u_star, np.inf)
        rel_err_y = np.linalg.norm(y_h - y_star, np.inf) / np.linalg.norm(y_star, np.inf)
        assert rel_err_u < 5e-2
        assert rel_err_y < 5e-2

        diff_u = (u_h - u_star).reshape(-1, 1)
        diff_y = (y_h - y_star).reshape(-1, 1)
        M_norm_u = float(np.sqrt((diff_u.T @ (M_op @ diff_u))[0, 0]))
        M_norm_y = float(np.sqrt((diff_y.T @ (M_op @ diff_y))[0, 0]))
        M_norm_u_star = float(np.sqrt((u_star.reshape(-1, 1).T @ (M_op @ u_star.reshape(-1, 1)))[0, 0]))
        M_norm_y_star = float(np.sqrt((y_star.reshape(-1, 1).T @ (M_op @ y_star.reshape(-1, 1)))[0, 0]))
        assert M_norm_u / M_norm_u_star < 5e-2
        assert M_norm_y / M_norm_y_star < 5e-2

    def test_pde_residual(self):
        problem, u_star, y_star, _ = self._build_problem()
        y_h, u_h = self._solve(problem)

        K = problem.pde.lhs_mat
        M = problem.pde.control_op_stacked
        f = problem.pde.rhs_vec
        pde_res = K @ y_h - M @ u_h - f

        rhs_norm = np.linalg.norm(f, np.inf)
        rel_pde_res = np.linalg.norm(pde_res, np.inf) / max(rhs_norm, 1.0)
        assert rel_pde_res < 1e-8

    def test_box_constraints(self):
        problem, _, _, _ = self._build_problem()
        _, u_h = self._solve(problem)
        assert np.all(u_h >= self.LOWER_BOUND - 1e-6)
        assert np.all(u_h <= self.UPPER_BOUND + 1e-6)


class TestSSNParabolic:
    """SSN on the parabolic OCP with backward Euler.

    min  1/2 int_0^T ||y - y_d||^2 + alpha/2 int_0^T ||u||^2
    s.t. y_t - Delta y = u + f,  y|_dOmega=0,  y(.,0)=y_0,  u<=20.

    Uses ``adjoint_precond=False`` to cover the fallback path
    (``pde.adjoint_precond is None`` => the forward block-bidiagonal V-cycle is
    reused for the ``K^T`` apply).
    """

    DIM = 2
    T_FINAL = 1.0
    ALPHA = 0.05
    LOWER_BOUND = -1.0e6
    UPPER_BOUND = 20.0
    DISCRET_LEVEL = 5
    N_T = 16

    @classmethod
    def _build_problem(cls):
        import scipy.sparse as sp
        from ocpde.fem.domain.unit_square import UnitSquareTriPartitionDirichlet
        from ocpde.spacetime import (
            BackwardEuler, TDPDELinear, TimeHomoQuadObjective)

        A = 4.0 / (cls.DIM * np.pi**2 * cls.ALPHA)
        B = 4.0 / ((4.0 + cls.DIM * np.pi**2) * cls.ALPHA)
        C1 = (cls.DIM * np.pi**2 / 4.0) + 4.0 / (cls.DIM * np.pi**2 * cls.ALPHA)
        C2 = 1.0 - (cls.DIM * np.pi**2 / 4.0) - 4.0 / ((4.0 + cls.DIM * np.pi**2) * cls.ALPHA)

        cosprod = lambda x: np.prod(np.cos(0.5 * np.pi * x), axis=-1, keepdims=True)
        coeff_a = lambda x: np.eye(cls.DIM)
        exact_state = lambda x, t: (A * np.exp(cls.T_FINAL) - B * np.exp(t)) * cosprod(x)
        exact_control = lambda x, t: np.minimum(
            20.0 * (np.exp(cls.T_FINAL) - np.exp(t)) * cosprod(x), cls.UPPER_BOUND)
        source_f = lambda x, t: 20.0 * (np.exp(cls.T_FINAL) - np.exp(t)) * cosprod(x) - exact_control(x, t)
        target_yd = lambda x, t: (C1 * np.exp(cls.T_FINAL) + C2 * np.exp(t)) * cosprod(x)
        initial_y0 = lambda x: exact_state(x, 0.0)

        class MinusOneOneSquare(UnitSquareTriPartitionDirichlet):
            node = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]], dtype="float")

        fem = UnitSquareTriMeshP1(discret_level=cls.DISCRET_LEVEL, coarse_partition=MinusOneOneSquare())
        K = fem.stiffness_free(coeff_a)
        mass_lump_diag = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
        M_lump_op = sp.diags(mass_lump_diag, format="csr")
        free_coords = fem.node[fem.free_dof, :]
        y0_vec = np.asarray(initial_y0(free_coords), dtype=np.float64).reshape(-1)
        load = lambda t: mass_lump_diag * np.asarray(source_f(free_coords, t)).reshape(-1)
        tdpde = TDPDELinear(
            lhs_mat_1=M_lump_op, lhs_mat_0=K, control_ops=[M_lump_op],
            rhs_vec=load, initial=y0_vec, free_coords=free_coords)

        multigrid = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
        multigrid.construct_res_list()
        scheme = BackwardEuler(n_t=cls.N_T, t_final=cls.T_FINAL)
        pde, layout = tdpde.discretize(
            scheme, spatial_precond=multigrid, install_as="precond",
            adjoint_precond=False)

        objective = TimeHomoQuadObjective(
            layout, state_hess=M_lump_op, control_hess=M_lump_op,
            state_target=target_yd, state_weight=1.0, control_weight=cls.ALPHA,
            state_hess_lump=mass_lump_diag, control_hess_lump=mass_lump_diag)
        N_total = layout.num_state_dof
        control_constraint = ControlConstraint(
            lower_bounds=[np.full((N_total,), cls.LOWER_BOUND)],
            upper_bounds=[np.full((N_total,), cls.UPPER_BOUND)],
        )
        problem = OCProblem(pde=pde, obj=objective,
                            control_constraint=control_constraint)

        M_stacked = pde.control_op_stacked
        u_star = layout.nodal_interpolation(exact_control)
        y_star = layout.nodal_interpolation(exact_state)
        return problem, u_star, y_star, M_stacked, layout.tau

    @classmethod
    def _solve(cls, problem):
        ssn = SSNLinear(problem=problem, prox_param=cls.ALPHA, rtol=0.0,
                      atol=1e-8, gmres_sigma=1e-3, max_iter=30,
                      clip_control=True)
        sol = ssn.solve()
        N = problem.pde.num_state_dof
        return sol[:N], sol[N:2*N]

    def test_solution_accuracy(self):
        problem, u_star, y_star, M_stacked, tau = self._build_problem()
        y_h, u_h = self._solve(problem)

        def L2L2_norm(v):
            return float(np.sqrt(tau * (v.reshape(1, -1) @ (M_stacked @ v.reshape(-1, 1)))[0, 0]))

        rel_err_u = L2L2_norm(u_h - u_star) / L2L2_norm(u_star)
        rel_err_y = L2L2_norm(y_h - y_star) / L2L2_norm(y_star)
        assert rel_err_u < 5e-2
        assert rel_err_y < 5e-2

        rel_err_u_inf = np.linalg.norm(u_h - u_star, np.inf) / np.linalg.norm(u_star, np.inf)
        rel_err_y_inf = np.linalg.norm(y_h - y_star, np.inf) / np.linalg.norm(y_star, np.inf)
        assert rel_err_u_inf < 0.15
        assert rel_err_y_inf < 0.15

    def test_pde_residual(self):
        problem, _, _, _, _ = self._build_problem()
        y_h, u_h = self._solve(problem)

        K = problem.pde.lhs_mat
        M = problem.pde.control_op_stacked
        f = problem.pde.rhs_vec
        pde_res = K @ y_h - M @ u_h - f

        rhs_norm = np.linalg.norm(f, np.inf)
        rel_pde_res = np.linalg.norm(pde_res, np.inf) / max(rhs_norm, 1.0)
        assert rel_pde_res < 1e-6

    def test_box_constraints(self):
        problem, _, _, _, _ = self._build_problem()
        _, u_h = self._solve(problem)
        assert np.all(u_h <= self.UPPER_BOUND + 1e-4)


class TestSSNParabolicTranspose:
    """SSN on the TestSSNParabolic problem with adjoint_precond for the
    non-symmetric stacked backward-Euler operator.
    """

    DIM = 2
    T_FINAL = 1.0
    ALPHA = 0.05
    LOWER_BOUND = -1.0e6
    UPPER_BOUND = 20.0
    DISCRET_LEVEL = 5
    N_T = 16

    @classmethod
    def _build_problem(cls):
        import scipy.sparse as sp
        from ocpde.fem.domain.unit_square import UnitSquareTriPartitionDirichlet
        from ocpde.spacetime import (
            BackwardEuler, TDPDELinear, TimeHomoQuadObjective)

        A = 4.0 / (cls.DIM * np.pi**2 * cls.ALPHA)
        B = 4.0 / ((4.0 + cls.DIM * np.pi**2) * cls.ALPHA)
        C1 = (cls.DIM * np.pi**2 / 4.0) + 4.0 / (cls.DIM * np.pi**2 * cls.ALPHA)
        C2 = 1.0 - (cls.DIM * np.pi**2 / 4.0) - 4.0 / ((4.0 + cls.DIM * np.pi**2) * cls.ALPHA)

        cosprod = lambda x: np.prod(np.cos(0.5 * np.pi * x), axis=-1, keepdims=True)
        coeff_a = lambda x: np.eye(cls.DIM)
        exact_state = lambda x, t: (A * np.exp(cls.T_FINAL) - B * np.exp(t)) * cosprod(x)
        exact_control = lambda x, t: np.minimum(
            20.0 * (np.exp(cls.T_FINAL) - np.exp(t)) * cosprod(x), cls.UPPER_BOUND)
        source_f = lambda x, t: 20.0 * (np.exp(cls.T_FINAL) - np.exp(t)) * cosprod(x) - exact_control(x, t)
        target_yd = lambda x, t: (C1 * np.exp(cls.T_FINAL) + C2 * np.exp(t)) * cosprod(x)
        initial_y0 = lambda x: exact_state(x, 0.0)

        class MinusOneOneSquare(UnitSquareTriPartitionDirichlet):
            node = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]], dtype="float")

        fem = UnitSquareTriMeshP1(discret_level=cls.DISCRET_LEVEL, coarse_partition=MinusOneOneSquare())
        K = fem.stiffness_free(coeff_a)
        mass_lump_diag = np.asarray(fem.mass_lumped_free().diagonal(), dtype=np.float64)
        M_lump_op = sp.diags(mass_lump_diag, format="csr")
        free_coords = fem.node[fem.free_dof, :]
        y0_vec = np.asarray(initial_y0(free_coords), dtype=np.float64).reshape(-1)
        load = lambda t: mass_lump_diag * np.asarray(source_f(free_coords, t)).reshape(-1)
        tdpde = TDPDELinear(
            lhs_mat_1=M_lump_op, lhs_mat_0=K, control_ops=[M_lump_op],
            rhs_vec=load, initial=y0_vec, free_coords=free_coords)

        multigrid = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
        multigrid.construct_res_list()
        scheme = BackwardEuler(n_t=cls.N_T, t_final=cls.T_FINAL)
        pde, layout = tdpde.discretize(
            scheme, spatial_precond=multigrid, install_as="precond",
            adjoint_precond=True)

        objective = TimeHomoQuadObjective(
            layout, state_hess=M_lump_op, control_hess=M_lump_op,
            state_target=target_yd, state_weight=1.0, control_weight=cls.ALPHA,
            state_hess_lump=mass_lump_diag, control_hess_lump=mass_lump_diag)
        N_total = layout.num_state_dof
        control_constraint = ControlConstraint(
            lower_bounds=[np.full((N_total,), cls.LOWER_BOUND)],
            upper_bounds=[np.full((N_total,), cls.UPPER_BOUND)],
        )
        problem = OCProblem(pde=pde, obj=objective,
                            control_constraint=control_constraint)

        M_stacked = pde.control_op_stacked
        u_star = layout.nodal_interpolation(exact_control)
        y_star = layout.nodal_interpolation(exact_state)
        return problem, u_star, y_star, M_stacked, layout.tau

    @classmethod
    def _solve(cls, problem):
        ssn = SSNLinear(problem=problem, prox_param=cls.ALPHA, rtol=0.0,
                      atol=1e-8, gmres_sigma=1e-3, max_iter=30,
                      clip_control=True)
        sol = ssn.solve()
        N = problem.pde.num_state_dof
        return sol[:N], sol[N:2*N]

    def test_solution_accuracy(self):
        problem, u_star, y_star, M_stacked, tau = self._build_problem()
        y_h, u_h = self._solve(problem)

        def L2L2_norm(v):
            return float(np.sqrt(tau * (v.reshape(1, -1) @ (M_stacked @ v.reshape(-1, 1)))[0, 0]))

        rel_err_u = L2L2_norm(u_h - u_star) / L2L2_norm(u_star)
        rel_err_y = L2L2_norm(y_h - y_star) / L2L2_norm(y_star)
        assert rel_err_u < 5e-2
        assert rel_err_y < 5e-2

    def test_pde_residual(self):
        problem, _, _, _, _ = self._build_problem()
        y_h, u_h = self._solve(problem)

        K = problem.pde.lhs_mat
        M = problem.pde.control_op_stacked
        f = problem.pde.rhs_vec
        pde_res = K @ y_h - M @ u_h - f

        rhs_norm = np.linalg.norm(f, np.inf)
        rel_pde_res = np.linalg.norm(pde_res, np.inf) / max(rhs_norm, 1.0)
        assert rel_pde_res < 1e-6

    def test_box_constraints(self):
        problem, _, _, _, _ = self._build_problem()
        _, u_h = self._solve(problem)
        assert np.all(u_h <= self.UPPER_BOUND + 1e-4)


# ======================================================================
# iter_init: array or (partial) dict {"y","u","p","lam"}
# ======================================================================
class TestSSNIterInit:
    """SSNLinear accepts a length-``2*N_y+2*N_u`` array or a (partial) dict; the
    dict form auto-fills missing blocks with zeros."""

    def test_full_dict_matches_array(self):
        problem, u_star, y_star, _ = TestSSNEllipticDirichlet._build_problem()
        p0, lam0 = 0.2 * y_star, 0.7 * u_star
        ssn = SSNLinear(problem=problem, prox_param=1e-3,
                      iter_init={"y": y_star, "u": u_star, "p": p0, "lam": lam0})
        assert np.allclose(
            ssn.iter_init, np.concatenate([y_star, u_star, p0, lam0]))

    def test_partial_dict_fills_zeros(self):
        problem, u_star, _, _ = TestSSNEllipticDirichlet._build_problem()
        N = problem.pde.num_state_dof
        ssn = SSNLinear(problem=problem, prox_param=1e-3, iter_init={"u": u_star})
        expected = np.concatenate(
            [np.zeros(N), u_star, np.zeros(N), np.zeros(N)])
        assert np.allclose(ssn.iter_init, expected)

    def test_partial_dict_warm_start_solves(self):
        problem, u_star, y_star, _ = TestSSNEllipticDirichlet._build_problem()
        N = problem.pde.num_state_dof
        ssn = SSNLinear(problem=problem, prox_param=1e-3, atol=1e-8,
                      gmres_sigma=1e-1, clip_control=True,
                      iter_init={"u": u_star, "y": y_star})
        sol = ssn.solve()
        np.testing.assert_allclose(ssn.iter, sol)
        assert not np.shares_memory(ssn.iter, sol)
        rel_u = (np.linalg.norm(sol[N:2 * N] - u_star, np.inf)
                 / np.linalg.norm(u_star, np.inf))
        assert rel_u < 5e-2

    def test_rejects_unknown_key(self):
        problem, u_star, _, _ = TestSSNEllipticDirichlet._build_problem()
        with pytest.raises(ValueError, match="unknown keys"):
            SSNLinear(problem=problem, prox_param=1e-3, iter_init={"mu": u_star})

    def test_rejects_wrong_block_length(self):
        problem, u_star, _, _ = TestSSNEllipticDirichlet._build_problem()
        with pytest.raises(ValueError, match="must have length"):
            SSNLinear(problem=problem, prox_param=1e-3,
                    iter_init={"u": u_star[:-1]})

    def test_rejects_wrong_array_length(self):
        problem, _, _, _ = TestSSNEllipticDirichlet._build_problem()
        N = problem.pde.num_state_dof
        with pytest.raises(ValueError, match="iter_init array length"):
            SSNLinear(problem=problem, prox_param=1e-3, iter_init=np.zeros(2 * N))


# ======================================================================
# minres_check_level (0/1/2) + per-step J_yy/J_uu symmetry re-check
# ======================================================================
def _late_nonsym_problem():
    """Elliptic problem whose ``J_yy`` is symmetric at the first Newton step
    (``y = 0`` from the zero initial iterate) but non-symmetric afterwards: a
    small strictly upper-triangular term is switched on once ``y != 0``.  The
    Hessian is deliberately inconsistent with the gradient, to trip the
    per-step symmetry check after step 1."""
    problem, *_ = TestSSNEllipticDirichlet._build_problem()
    N = problem.pde.num_state_dof
    upper = sp.diags([np.ones(N - 1)], [1], format="csr")
    base = problem.obj.obj_hess_state_state
    scale = 1e-4 * float(
        abs(sp.csr_matrix(base(np.zeros(N), np.zeros(N)))).max())
    problem.obj.obj_hess_state_state = lambda y, u: (
        sp.csr_matrix(base(y, u)) + (scale if np.any(y) else 0.0) * upper
    ).tocsr()
    return problem


class TestSSNMinresCheckLevel:

    def test_defaults_match_nonlinear(self):
        from ocpde.solvers.ssn_nonlinear import SSNNonlinear
        lin = inspect.signature(SSNLinear).parameters
        nonlin = inspect.signature(SSNNonlinear).parameters
        for name in ("minres_check_level", "init_state_solve"):
            assert lin[name].default == nonlin[name].default

    @pytest.mark.parametrize("bad", [3, -1])
    def test_rejects_bad_check_level(self, bad):
        problem, *_ = TestSSNEllipticDirichlet._build_problem()
        with pytest.raises(ValueError, match="minres_check_level"):
            SSNLinear(problem=problem, prox_param=1e-3,
                      minres_check_level=bad, verbose=False)

    @pytest.mark.parametrize("level", [0, 1, 2])
    def test_levels_all_converge(self, level):
        problem, u_star, y_star, _ = TestSSNEllipticDirichlet._build_problem()
        ssn = SSNLinear(
            problem=problem, prox_param=TestSSNEllipticDirichlet.ALPHA,
            atol=1e-8, gmres_sigma=1e-1, linear_solver="auto",
            minres_check_level=level, clip_control=True, verbose=False)
        sol = ssn.solve()
        assert ssn.converged
        assert ssn.linear_solver == "minres"  # symmetric SPD path stays MINRES
        N = problem.pde.num_state_dof
        rel_u = (np.linalg.norm(sol[N:2 * N] - u_star, np.inf)
                 / np.linalg.norm(u_star, np.inf))
        assert rel_u < 5e-2

    def test_auto_falls_back_midrun_on_late_asymmetry(self):
        ssn = SSNLinear(
            problem=_late_nonsym_problem(), prox_param=1e-2, atol=1e-10,
            gmres_sigma=1e-2, linear_solver="auto", minres_check_level=1,
            max_iter=3, verbose=False)
        ssn.solve()
        assert ssn.linear_solver == "gmres"

    def test_pinned_minres_raises_midrun_on_late_asymmetry(self):
        ssn = SSNLinear(
            problem=_late_nonsym_problem(), prox_param=1e-2, atol=1e-10,
            gmres_sigma=1e-2, linear_solver="minres", minres_check_level=1,
            max_iter=3, verbose=False)
        with pytest.raises(RuntimeError, match="J_yy"):
            ssn.solve()
        assert ssn.num_iters == 1

    def test_level_zero_skips_all_checks(self):
        ssn = SSNLinear(
            problem=_late_nonsym_problem(), prox_param=1e-2, atol=1e-10,
            gmres_sigma=1e-2, linear_solver="auto", minres_check_level=0,
            max_iter=3, verbose=False)
        ssn.solve()
        assert ssn.linear_solver == "minres"   # never re-examined


# ======================================================================
# init_state_solve: seed y with the discrete state of the initial control
# ======================================================================
class TestSSNInitStateSolve:

    def test_seeds_discrete_state_of_initial_control(self):
        problem, u_star, _, _ = TestSSNEllipticDirichlet._build_problem()
        N = problem.pde.num_state_dof
        ssn = SSNLinear(problem=problem, prox_param=1e-3,
                        iter_init={"u": u_star}, init_state_solve=True,
                        max_iter=0, verbose=False)
        sol = ssn.solve()
        np.testing.assert_allclose(sol[:N], problem.pde.solve(u_star))
        np.testing.assert_allclose(sol[N:2 * N], u_star)

    def test_seeded_run_reaches_same_solution(self):
        problem, u_star, _, _ = TestSSNEllipticDirichlet._build_problem()
        N = problem.pde.num_state_dof
        kwargs = dict(problem=problem,
                      prox_param=TestSSNEllipticDirichlet.ALPHA, atol=1e-8,
                      gmres_sigma=1e-1, iter_init={"u": u_star},
                      clip_control=True, verbose=False)
        seeded = SSNLinear(init_state_solve=True, **kwargs)
        plain = SSNLinear(**kwargs)
        sol_seeded, sol_plain = seeded.solve(), plain.solve()
        assert seeded.converged and plain.converged
        assert (np.linalg.norm(sol_seeded[N:2 * N] - sol_plain[N:2 * N], np.inf)
                < 1e-5 * np.linalg.norm(sol_plain[N:2 * N], np.inf))
