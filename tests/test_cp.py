"""Tests for the Chambolle-Pock (CP) solver without FEniCS dependencies."""

import warnings

import numpy as np
import pytest

from ocpde.fem.utils.unit_square_tri_mesh_p1 import UnitSquareTriMeshP1
from ocpde.preconditioners.multigrid import TriangleP1Multigrid
from ocpde.problems import (
    OCProblem,
    PDELinear,
    Objective,
    ControlConstraint,
    QuadObjective,
    StateQuadTerm,
    ControlQuadTerm,
)
from ocpde.solvers.cp import CPLinear
from ocpde.solvers.kkt_hilbert import KKTStopCrit
from ocpde.solvers.ssn.solver import SSNLinear


# ---------------------------------------------------------------------------
# Shared problem builders
# ---------------------------------------------------------------------------
def _build_elliptic(alpha, lower, upper, discret_level=5, clip_exact=True):
    """Elliptic OCP on (0,1)^2.  Returns (problem, u*, y*, M_lump)."""
    sin_mode = lambda x: np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])
    if clip_exact:
        exact_control = lambda x: np.clip(2.0 * sin_mode(x), lower, upper)
    else:
        exact_control = lambda x: 2.0 * sin_mode(x)
    exact_state = lambda x: np.pi**2 * alpha * sin_mode(x)
    rhs_f = lambda x: 2.0 * np.pi**4 * alpha * sin_mode(x) - exact_control(x)
    target_state = lambda x: 5.0 * np.pi**2 * alpha * sin_mode(x)

    fem = UnitSquareTriMeshP1(discret_level=discret_level)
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
    cc = None
    if clip_exact:
        cc = ControlConstraint(
            lower_bounds=[np.full((N,), lower)],
            upper_bounds=[np.full((N,), upper)],
        )
    problem = OCProblem(pde=pde, obj=objective, control_constraint=cc)

    node_free = fem.node[fem.free_dof, :]
    u_star = exact_control(node_free).reshape(-1)
    y_star = exact_state(node_free).reshape(-1)
    return problem, u_star, y_star, M_lump


def _make_cp(problem, **kwargs):
    """CP constructor with the setup warnings (power iteration / enlarged
    stepsize reminders) silenced -- they are exercised explicitly in
    TestCPOptions / TestCPGuardrails."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return CPLinear(problem=problem, verbose=False, **kwargs)


def _build_scalar_linear(
    *, state_weight=1.0, control_weight=1.0, control_mass=1.0,
    state_solver=None, rhs=0.0, control_coupling=1.0, state_target=1.0,
):
    """One-DOF linear OCP for metric, validation, and stopping tests."""
    import scipy.sparse as sp

    I = sp.identity(1, format="csr")
    R = sp.csr_matrix([[control_mass]])
    M = sp.csr_matrix([[control_coupling]])
    pde = PDELinear(
        num_state_dof=1,
        lhs_mat=I,
        control_ops=[M],
        rhs_vec=np.array([rhs]),
        state_lump_diag=np.ones(1),
        control_lump_diags=[np.array([control_mass])],
        control_mass_mat=[R],
        solver=state_solver,
        default_solver="direct",
    )
    objective = QuadObjective(
        state_terms=[
            StateQuadTerm(
                state_weight,
                I,
                np.array([state_target]),
                mass_lump_diag=np.ones(1),
            )
        ],
        control_terms=[
            ControlQuadTerm(
                control_weight,
                R,
                mass_lump_diag=np.array([control_mass]),
            )
        ],
    )
    return OCProblem(pde, objective, None)


def _quartic_objective():
    """Separable convex nonquadratic objective on one state/control DOF."""
    import scipy.sparse as sp

    def obj(y, u):
        return 0.25 * float((y[0] - 1.0) ** 4 + u[0] ** 4)

    return Objective(
        obj=obj,
        obj_grad_state=lambda y, u: np.array([(y[0] - 1.0) ** 3]),
        obj_grad_control=lambda y, u: np.array([u[0] ** 3]),
        obj_hess_state_state=lambda y, u: sp.csr_array(
            [[3.0 * (y[0] - 1.0) ** 2]]
        ),
        obj_hess_control_control=lambda y, u: sp.csr_array(
            [[3.0 * u[0] ** 2]]
        ),
        obj_hess_state_control=lambda y, u: sp.csr_array((1, 1)),
        is_obj_hess_const=False,
        is_obj_hess_block_diagonal=True,
    )


def _quartic_prox(value, step, target=0.0):
    """Prox of ``(x-target)^4/4`` by scalar Newton iterations."""
    value = np.asarray(value, dtype=float).reshape(-1)
    x = value.copy()
    for _ in range(30):
        delta = x - target
        update = (x - value + step * delta**3) / (
            1.0 + 3.0 * step * delta**2
        )
        x -= update
        if np.linalg.norm(update, np.inf) <= 1e-14:
            break
    return x


class TestCPEllipticDirichlet:
    """CP (default auto enlarged stepsizes) on the box-constrained elliptic OCP."""

    ALPHA = 1e-2
    LOWER_BOUND = 0.3
    UPPER_BOUND = 1.0
    DISCRET_LEVEL = 5

    @classmethod
    def _build_problem(cls):
        return _build_elliptic(cls.ALPHA, cls.LOWER_BOUND, cls.UPPER_BOUND,
                               cls.DISCRET_LEVEL)

    @classmethod
    def _solve(cls, problem):
        cp = _make_cp(problem, rtol=0.0, atol=1e-8, max_iter=500)
        sol = cp.solve()
        N = problem.pde.num_state_dof
        return sol[:N], sol[N:2 * N], cp

    def test_solution_accuracy(self):
        problem, u_star, y_star, M_op = self._build_problem()
        y_h, u_h, cp = self._solve(problem)
        assert cp.converged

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

    def test_matches_ssn(self):
        problem, _, _, _ = self._build_problem()
        y_h, u_h, _ = self._solve(problem)
        ssn = SSNLinear(problem=problem, prox_param=self.ALPHA, atol=1e-10,
                      gmres_sigma=1e-2, clip_control=True)
        N = problem.pde.num_state_dof
        import io, contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            sol_s = ssn.solve()
        u_s = sol_s[N:2 * N]
        assert np.linalg.norm(u_h - u_s, np.inf) < 1e-4

    def test_pde_residual(self):
        # The output state is recomputed exactly at the reported control, so
        # the PDE residual sits at the inner-solve tolerance.
        problem, _, _, _ = self._build_problem()
        y_h, u_h, _ = self._solve(problem)
        K = problem.pde.lhs_mat
        M = problem.pde.control_op_stacked
        f = problem.pde.rhs_vec
        pde_res = K @ y_h - M @ u_h - f
        rel_pde_res = np.linalg.norm(pde_res, np.inf) / max(np.linalg.norm(f, np.inf), 1.0)
        assert rel_pde_res < 1e-6

    def test_box_constraints(self):
        problem, _, _, _ = self._build_problem()
        _, u_h, _ = self._solve(problem)
        assert np.all(u_h >= self.LOWER_BOUND - 1e-10)
        assert np.all(u_h <= self.UPPER_BOUND + 1e-10)

    def test_quad_weight_probes(self):
        # Lam_y = 1 (scalar) and Lam_u = alpha for the standard objective.
        problem, _, _, _ = self._build_problem()
        cp = _make_cp(problem, stepsize=(1.0, 1.0))
        assert cp._lam_y_scalar is not None
        assert np.isclose(cp._lam_y_scalar, 1.0)
        assert np.allclose(cp._lam_u, self.ALPHA)
        assert cp._c_tilde is None
        assert np.isclose(cp._m_med, self.ALPHA)
        assert np.isclose(cp._m_min, self.ALPHA)


class TestCPEllipticUnconstrained:
    """CP on the elliptic OCP without box constraints."""

    ALPHA = 1e-2
    DISCRET_LEVEL = 5

    @classmethod
    def _build_problem(cls):
        return _build_elliptic(cls.ALPHA, 0.0, 1.0, cls.DISCRET_LEVEL,
                               clip_exact=False)

    def test_matches_cg_reduced(self):
        from ocpde.solvers.cg import CG
        problem, u_star, y_star, M_op = self._build_problem()
        N = problem.pde.num_state_dof

        cp = _make_cp(problem, rtol=0.0, atol=1e-9, max_iter=1000)
        sol = cp.solve()
        u_cp = sol[N:2 * N]
        assert cp.converged

        cg = CG(problem=problem, rtol=1e-10, max_iter=500)
        sol_cg = cg.solve()
        u_cg = sol_cg[N:2 * N]
        # Without the box constraint CP converges to the same unconstrained
        # optimum CG solves directly.
        rel = np.linalg.norm(u_cp - u_cg, np.inf) / np.linalg.norm(u_cg, np.inf)
        assert rel < 1e-3

        rel_err_u = np.linalg.norm(u_cp - u_star, np.inf) / np.linalg.norm(u_star, np.inf)
        assert rel_err_u < 5e-2


class TestCPMultiBlock:
    """CP on a two-control-block elliptic OCP, compared against SSN."""

    ALPHA = 1e-2
    LOWER_BOUND = 0.3
    UPPER_BOUND = 1.0
    DISCRET_LEVEL = 4

    @classmethod
    def _build_problem(cls):
        alpha = cls.ALPHA
        sin_mode = lambda x: np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])
        rhs_f = lambda x: 0.5 * sin_mode(x)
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

        M1 = 0.5 * M_lump
        M2 = 1.0 * M_lump
        objective = QuadObjective(
            state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_lump,
                                       target_vec=ydh_free, mass_lump_diag=M_lump_diag)],
            control_terms=[
                ControlQuadTerm(weight=alpha, mass_mat=M_lump, mass_lump_diag=M_lump_diag),
                ControlQuadTerm(weight=2.0 * alpha, mass_mat=M_lump, mass_lump_diag=M_lump_diag),
            ],
        )
        pde = PDELinear(
            num_state_dof=N, lhs_mat=K, control_ops=[M1, M2],
            rhs_vec=rhs_vec, state_lump_diag=M_lump_diag,
            control_lump_diags=[M_lump_diag, M_lump_diag],
            control_mass_mat=[M_lump, M_lump], precond=multigrid,
        )
        cc = ControlConstraint(
            lower_bounds=[np.full((N,), cls.LOWER_BOUND), np.full((N,), -0.5)],
            upper_bounds=[np.full((N,), cls.UPPER_BOUND), np.full((N,), 0.5)],
        )
        problem = OCProblem(pde=pde, obj=objective, control_constraint=cc)
        return problem, N

    def test_matches_ssn_multiblock(self):
        import io, contextlib
        problem, N = self._build_problem()
        cp = _make_cp(problem, rtol=0.0, atol=1e-9, max_iter=1000)
        sol = cp.solve()
        Nu = problem.pde.num_control_dof
        u_cp = sol[N:N + Nu]
        assert cp.converged

        ssn = SSNLinear(problem=problem, prox_param=self.ALPHA, atol=1e-10,
                      gmres_sigma=1e-2, clip_control=True)
        with contextlib.redirect_stdout(io.StringIO()):
            sol_s = ssn.solve()
        u_s = sol_s[N:N + Nu]
        assert np.linalg.norm(u_cp - u_s, np.inf) < 1e-4

    def test_box_constraints_per_block(self):
        problem, N = self._build_problem()
        Nu = problem.pde.num_control_dof
        cp = _make_cp(problem, rtol=0.0, atol=1e-8, max_iter=1000)
        sol = cp.solve()
        u = sol[N:N + Nu]
        lb = problem.control_constraint.lower_bound
        ub = problem.control_constraint.upper_bound
        assert np.all(u >= lb - 1e-10)
        assert np.all(u <= ub + 1e-10)


class TestCPRectangularControl:
    """Rectangular (boundary-control-like) control coupling.

    The control acts through a non-square operator; exercises the
    Riesz / ``M^T`` path of ``S*`` on a control space strictly smaller than
    the state space.
    """

    ALPHA = 1e-2
    DISCRET_LEVEL = 4

    @classmethod
    def _build_rectangular_control(cls):
        import scipy.sparse as sp
        alpha = cls.ALPHA
        sin_mode = lambda x: np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])
        rhs_f = lambda x: 0.5 * sin_mode(x)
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

        # Control acts only on the left half of the domain.
        node_free = fem.node[fem.free_dof, :]
        idx = np.where(node_free[:, 0] < 0.5)[0]
        n_c = int(idx.size)
        M_ctrl = M_lump.tocsc()[:, idx].tocsr()           # (N, n_c)
        ctrl_lump = M_lump_diag[idx].copy()
        R_ctrl = sp.diags(ctrl_lump, format="csr")        # control Gram

        objective = QuadObjective(
            state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_lump,
                                       target_vec=ydh_free,
                                       mass_lump_diag=M_lump_diag)],
            control_terms=[ControlQuadTerm(weight=alpha, mass_mat=R_ctrl,
                                           mass_lump_diag=ctrl_lump)],
        )
        pde = PDELinear(
            num_state_dof=N, lhs_mat=K, control_ops=[M_ctrl],
            rhs_vec=rhs_vec, state_lump_diag=M_lump_diag,
            control_lump_diags=[ctrl_lump],
            control_mass_mat=[R_ctrl], precond=multigrid,
        )
        cc = ControlConstraint(
            lower_bounds=[np.full((n_c,), -0.5)],
            upper_bounds=[np.full((n_c,), 0.5)],
        )
        problem = OCProblem(pde=pde, obj=objective,
                            control_constraint=cc)
        return problem, N, n_c

    def test_rectangular_control_matches_ssn(self):
        import io, contextlib
        problem, N, n_c = self._build_rectangular_control()
        cp = _make_cp(problem, rtol=0.0, atol=1e-9, max_iter=1000)
        sol = cp.solve()
        assert cp.converged
        ssn = SSNLinear(problem=problem, prox_param=self.ALPHA, atol=1e-10,
                      gmres_sigma=1e-2, clip_control=True)
        with contextlib.redirect_stdout(io.StringIO()):
            sol_s = ssn.solve()
        assert np.linalg.norm(sol[N:N + n_c] - sol_s[N:N + n_c], np.inf) < 1e-4


class TestCPParabolic:
    """CP on the parabolic OCP with backward Euler."""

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
            state_mass_lump=mass_lump_diag,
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
        cp = _make_cp(problem, rtol=0.0, atol=1e-6, max_iter=500)
        sol = cp.solve()
        N = problem.pde.num_state_dof
        return sol[:N], sol[N:2 * N], cp

    def test_solution_accuracy(self):
        problem, u_star, y_star, M_stacked, tau = self._build_problem()
        y_h, u_h, cp = self._solve(problem)
        assert cp.converged

        def L2L2_norm(v):
            return float(np.sqrt(tau * (v.reshape(1, -1) @ (M_stacked @ v.reshape(-1, 1)))[0, 0]))

        assert L2L2_norm(u_h - u_star) / L2L2_norm(u_star) < 5e-2
        assert L2L2_norm(y_h - y_star) / L2L2_norm(y_star) < 5e-2
        assert np.linalg.norm(u_h - u_star, np.inf) / np.linalg.norm(u_star, np.inf) < 0.15

    def test_pde_residual(self):
        problem, _, _, _, _ = self._build_problem()
        y_h, u_h, _ = self._solve(problem)
        K = problem.pde.lhs_mat
        M = problem.pde.control_op_stacked
        f = problem.pde.rhs_vec
        pde_res = K @ y_h - M @ u_h - f
        rel_pde_res = np.linalg.norm(pde_res, np.inf) / max(np.linalg.norm(f, np.inf), 1.0)
        assert rel_pde_res < 1e-5

    def test_box_constraints(self):
        problem, _, _, _, _ = self._build_problem()
        _, u_h, _ = self._solve(problem)
        assert np.all(u_h <= self.UPPER_BOUND + 1e-8)


class TestCPOptions:
    """Stepsize selection, op_norm bypass, warm start, history recording."""

    ALPHA = 1e-2
    LOWER_BOUND = 0.3
    UPPER_BOUND = 1.0
    DISCRET_LEVEL = 4

    @classmethod
    def _build(cls):
        return _build_elliptic(cls.ALPHA, cls.LOWER_BOUND, cls.UPPER_BOUND,
                               cls.DISCRET_LEVEL)

    def test_explicit_stepsizes_no_estimation(self):
        # An explicit (tau, sigma) tuple is used verbatim: no power
        # iteration, no warning, no PDE solves in the constructor.
        problem, u_star, _, _ = self._build()
        N = problem.pde.num_state_dof
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            cp = CPLinear(problem=problem, stepsize=(187.0, 1.87),
                    rtol=0.0, atol=1e-8, max_iter=500, verbose=False)
        assert cp.tau == 187.0 and cp.sigma == 1.87
        assert cp.pdesol_op_norm_used is None
        assert cp.n_state_solves == 0 and cp.n_adjoint_solves == 0
        sol = cp.solve()
        assert cp.converged
        u_h = sol[N:2 * N]
        rel_err = np.linalg.norm(u_h - u_star, np.inf) / np.linalg.norm(u_star, np.inf)
        assert rel_err < 5e-2

    def test_forward_wrapper_delegates_to_pde_solve(self, monkeypatch):
        problem = _build_scalar_linear()
        original = problem.pde.solve
        calls = []

        def record(control, tol=1e-12):
            calls.append((np.asarray(control).copy(), tol))
            return original(control, tol=tol)

        monkeypatch.setattr(problem.pde, "solve", record)
        cp = CPLinear(
            problem,
            stepsize=(0.3, 0.7),
            pde_tol=2e-9,
            verbose=False,
        )
        state = cp._forward_solve(np.array([0.2]))

        assert np.allclose(state, 0.2)
        assert len(calls) == 1
        assert np.array_equal(calls[0][0], np.array([0.2]))
        assert calls[0][1] == cp.pde_tol
        assert cp.n_state_solves == 1

    def test_explicit_stepsizes_ignore_operator_norm_hint(self):
        problem = _build_scalar_linear()
        cp = CPLinear(
            problem,
            stepsize=(0.3, 0.7),
            pdesol_op_norm=9.0,
            verbose=False,
        )
        assert cp.tau == 0.3 and cp.sigma == 0.7
        assert cp.pdesol_op_norm_used is None

    def test_auto_stepsize_warns_about_power_iteration(self):
        problem, _, _, _ = self._build()
        with pytest.warns(UserWarning, match="power iteration"):
            CPLinear(problem=problem, stepsize="classical", verbose=False)

    def test_op_norm_skips_power_iteration(self):
        # op_norm supplied: the string rule uses it directly, no PDE solves
        # and no power-iteration warning in the constructor.
        problem, _, _, _ = self._build()
        L = 1.0 / (2.0 * np.pi**2)   # ||S|| for -Laplace on the unit square
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            cp = CPLinear(problem=problem, stepsize="classical", pdesol_op_norm=L,
                    verbose=False)
        assert cp.n_state_solves == 0 and cp.n_adjoint_solves == 0
        assert np.isclose(cp.pdesol_op_norm_used, L)
        # classical rule: tau*sigma*L^2 = 0.9 with tau/sigma = 1/m, m ~ alpha.
        assert np.isclose(cp.tau * cp.sigma * L**2, 0.9)
        assert np.isclose(cp.tau / cp.sigma, 1.0 / self.ALPHA)

    def test_default_stepsize_is_enlarged(self):
        # The default rule is "enlarged": for the standard alpha-regularised
        # (strongly convex) cost it gives the same steps as stepsize="enlarged".
        problem, _, _, _ = self._build()
        L = 1.0 / (2.0 * np.pi**2)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)  # no fall-back warning
            cp_default = CPLinear(problem=problem, pdesol_op_norm=L, verbose=False)
            cp_enlarged = CPLinear(problem=problem, stepsize="enlarged",
                             pdesol_op_norm=L, verbose=False)
        assert np.isclose(cp_default.tau, cp_enlarged.tau)
        assert np.isclose(cp_default.sigma, cp_enlarged.sigma)

    def test_enlarged_stepsize_used_when_strongly_convex(self):
        # The alpha-regularised cost is strongly convex (min Lam_u = alpha > 0),
        # so "enlarged" is verified-applicable and used without a fall-back
        # warning, taking larger steps than the classical product.
        problem, u_star, _, _ = self._build()
        N = problem.pde.num_state_dof
        L = 1.0 / (2.0 * np.pi**2)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            cp = CPLinear(problem=problem, stepsize="enlarged", pdesol_op_norm=L,
                    rtol=0.0, atol=1e-8, max_iter=500, verbose=False)
        assert cp._enlarged_stepsize_applicable()
        # Enlarged steps exceed the classical product tau*sigma = 0.9/L^2.
        assert cp.tau * cp.sigma > 0.9 / L**2
        # ... but satisfy the enlarged bound tau*sigma < (4+2m tau)/(3L^2).
        m = cp._m_min
        assert cp.tau * cp.sigma < (4.0 + 2.0 * m * cp.tau) / (3.0 * L**2)
        sol = cp.solve()
        assert cp.converged
        u_h = sol[N:2 * N]
        rel_err = np.linalg.norm(u_h - u_star, np.inf) / np.linalg.norm(u_star, np.inf)
        assert rel_err < 5e-2

    def test_enlarged_falls_back_when_not_strongly_convex(self):
        # A control cost that vanishes on part of the mesh has modulus
        # min(Lam_u) = 0: not strongly convex, so the enlarged bound does not
        # apply and CP must warn and fall back to the classical product.  The
        # lumped (diagonal) control mass keeps the weight a pure multiplication
        # operator (no spurious non-locality warning).
        import scipy.sparse as sp
        problem, _, _, _ = self._build()
        pde, obj = problem.pde, problem.obj
        m_lump = np.asarray(pde.control_lump_concat, dtype=np.float64)
        lam = np.full(pde.num_control_dof, self.ALPHA)
        lam[: pde.num_control_dof // 2] = 0.0          # modulus min(Lam_u) = 0
        B = sp.diags(lam * m_lump).tocsr()
        obj.obj_hess_control_control = lambda y, u, _B=B: _B
        obj.obj_hess_control_control_lump = None
        L = 1.0 / (2.0 * np.pi**2)
        with pytest.warns(UserWarning, match="strongly convex"):
            cp = CPLinear(problem=problem, stepsize="enlarged", pdesol_op_norm=L,
                    verbose=False)
        assert not cp._enlarged_stepsize_applicable()
        assert cp._m_min == 0.0
        # Fell back to classical: tau*sigma*L^2 = 0.9, ratio tied to m_med.
        assert np.isclose(cp.tau * cp.sigma * L**2, 0.9)
        assert np.isclose(cp.tau / cp.sigma, 1.0 / cp._m_med)

    def test_estimated_op_norm_matches_analytic(self):
        # The power iteration recovers ||S|| = 1/(2 pi^2) (up to the
        # discretization and the 1.05 safety factor).
        problem, _, _, _ = self._build()
        cp = _make_cp(problem, stepsize="classical")
        L_analytic = 1.0 / (2.0 * np.pi**2)
        assert 0.95 * L_analytic < cp.pdesol_op_norm_used < 1.15 * L_analytic

    def test_invalid_stepsize_rejected(self):
        problem, _, _, _ = self._build()
        with pytest.raises(ValueError, match="stepsize"):
            _make_cp(problem, stepsize="adaptive")
        with pytest.raises(ValueError, match="positive"):
            _make_cp(problem, stepsize=(-1.0, 1.0))
        with pytest.raises(ValueError, match="stepsize"):
            _make_cp(problem, stepsize=(1.0, 2.0, 3.0))
        for bad in ((np.inf, 1.0), (1.0, np.nan)):
            with pytest.raises(ValueError, match="positive and finite"):
                _make_cp(problem, stepsize=bad)
        with pytest.raises(ValueError, match="positive and finite"):
            _make_cp(
                problem,
                stepsize="classical",
                pdesol_op_norm=np.inf,
            )

    def test_lumped_mass_controls_prox_with_euclidean_explicit_step(self):
        # The explicit solution-operator step remains Euclidean, while the
        # built-in quadratic prox deliberately uses the supplied control lump.
        problem = _build_scalar_linear(control_mass=4.0)
        cp = CPLinear(
            problem,
            stepsize=(0.1, 0.1),
            inner_product="euclidean",
            max_iter=2000,
            rtol=0.0,
            atol=1e-11,
            pde_tol=1e-12,
            verbose=False,
        )
        sol = cp.solve()

        assert cp.converged
        assert cp._control_space.is_euclidean
        assert np.allclose(cp._lam_u, 1.0)
        assert np.isclose(sol[1], 0.5, atol=1e-9)

    def test_affine_prox_uses_lump_but_explicit_step_uses_mass(self):
        import scipy.sparse as sp

        I = sp.identity(2, format="csr")
        R = sp.csr_matrix([[2.0, 1.0], [1.0, 2.0]])
        lump = np.array([3.0, 3.0])
        alpha = 0.4
        c = np.array([4.0, 5.0])
        pde = PDELinear(
            num_state_dof=2,
            lhs_mat=I,
            control_ops=[I],
            rhs_vec=np.zeros(2),
            state_lump_diag=np.ones(2),
            control_lump_diags=[lump],
            control_mass_mat=[R],
            default_solver="direct",
        )
        objective = Objective(
            obj=lambda y, u: 0.5 * float(y @ y) + (
                0.5 * alpha * float(u @ (R @ u)) - float(c @ u)
            ),
            obj_grad_state=lambda y, u: y,
            obj_grad_control=lambda y, u: alpha * (R @ u) - c,
            obj_hess_state_state=lambda y, u: I,
            obj_hess_control_control=lambda y, u: alpha * R,
            obj_hess_state_control=lambda y, u: sp.csr_matrix((2, 2)),
            is_obj_hess_const=True,
            is_obj_hess_block_diagonal=True,
            obj_hess_state_state_lump=lambda y, u: np.ones(2),
            obj_hess_control_control_lump=lambda y, u: alpha * lump,
        )
        cp = CPLinear(
            OCProblem(pde, objective, None),
            stepsize=(0.1, 0.1),
            verbose=False,
        )

        assert np.allclose(cp._lam_u, alpha)
        assert np.allclose(cp._c_tilde, c / lump)
        expected_explicit = np.linalg.solve(R.toarray(), c)
        assert np.allclose(
            cp._apply_S_star(c, adjoint_solution=c), expected_explicit
        )
        assert not np.allclose(cp._c_tilde, expected_explicit)

        objective.obj_hess_control_control_lump = None
        cp_fallback = CPLinear(
            OCProblem(pde, objective, None),
            stepsize=(0.1, 0.1),
            verbose=False,
        )
        assert np.allclose(cp_fallback._lam_u, alpha)

    def test_warm_start(self):
        problem, _, _, _ = self._build()
        N = problem.pde.num_state_dof
        cold = _make_cp(problem, rtol=0.0, atol=1e-8, max_iter=500)
        sol = cold.solve()
        assert cold.converged

        warm = _make_cp(problem, rtol=0.0, atol=1e-8, max_iter=500,
                        iter_init=sol)
        sol_w = warm.solve()
        assert warm.converged
        assert (warm.last_iter or 0) <= (cold.last_iter or 0)
        assert np.linalg.norm(sol_w[N:2 * N] - sol[N:2 * N], np.inf) < 1e-6

    def test_record_history(self):
        problem, _, _, _ = self._build()
        cp = _make_cp(problem, rtol=0.0, atol=1e-8, max_iter=500,
                      record_history=True)
        cp.solve()
        assert cp.history is not None
        assert cp.history.n_records == (cp.last_iter or 0) + 1
        rec = cp.history.records[0]
        assert {"chg_u", "chg_mu", "relchg_u", "relchg_mu"} <= set(rec.aux.keys())
        assert cp.history.n_state_solves == cp.n_state_solves
        assert cp.history.stop_reason == "converged"

    def test_history_helper_is_not_called_when_recording_is_disabled(
        self, monkeypatch
    ):
        problem = _build_scalar_linear()
        cp = CPLinear(
            problem,
            stepsize=(0.1, 0.1),
            max_iter=2,
            atol=0.0,
            verbose=False,
        )

        def fail(*args, **kwargs):
            raise AssertionError("history helper should not be called")

        monkeypatch.setattr(cp, "_record_iteration_history", fail)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            cp.solve()

    def test_history_records_solve_counts(self):
        problem = _build_scalar_linear()
        cp = CPLinear(
            problem,
            stepsize=(0.1, 0.1),
            max_iter=2,
            atol=0.0,
            verbose=False,
            record_history=True,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            cp.solve()
        last = cp.history.records[-1]
        # Output reconstruction performs one final forward and adjoint solve.
        assert last.aux["n_state_solves"] == cp.n_state_solves - 1
        assert last.aux["n_adjoint_solves"] == cp.n_adjoint_solves - 1


class TestCPStopping:
    """iterate / kkt / both stopping criteria reach the same solution."""

    ALPHA = 1e-2
    LOWER_BOUND = 0.3
    UPPER_BOUND = 1.0
    DISCRET_LEVEL = 5

    @classmethod
    def _build(cls):
        return _build_elliptic(cls.ALPHA, cls.LOWER_BOUND, cls.UPPER_BOUND,
                               cls.DISCRET_LEVEL)

    def test_default_iterate_criterion(self):
        problem, u_star, _, _ = self._build()
        N = problem.pde.num_state_dof
        cp = _make_cp(problem, max_iter=500)
        assert cp.stop_criterion == "iterate"
        assert cp.rtol == 1e-6 and cp.atol == 0.0
        sol = cp.solve()
        assert cp.converged
        u_h = sol[N:2 * N]
        rel_err = np.linalg.norm(u_h - u_star, np.inf) / np.linalg.norm(u_star, np.inf)
        assert rel_err < 5e-2

    def test_relative_kkt_criterion(self):
        problem, u_star, _, _ = self._build()
        N = problem.pde.num_state_dof
        cp = _make_cp(problem, stop_criterion="kkt",
                      rtol=1e-6, atol=0.0, max_iter=500)
        sol = cp.solve()
        assert cp.converged
        assert cp.last_kkt is not None
        assert cp.relative_residual == pytest.approx(
            cp.last_kkt.relative_residual
        )
        assert cp.metrics["kkt_relative"] == pytest.approx(
            cp.relative_residual
        )
        # The "kkt" stop uses the shared KKTStopCrit; re-evaluate it at the
        # returned iterate to confirm a small KKT residual.
        crit = KKTStopCrit(problem)
        res = crit.evaluate(sol[:N], sol[N:2 * N], sol[2 * N:3 * N],
                            rtol=1e-6, atol=1e-8)
        assert res.converged
        u_h = sol[N:2 * N]
        rel_err = np.linalg.norm(u_h - u_star, np.inf) / np.linalg.norm(u_star, np.inf)
        assert rel_err < 5e-2

    def test_both_criterion_converges(self):
        problem, _, _, _ = self._build()
        cp = _make_cp(problem, stop_criterion="both",
                      rtol=1e-6, atol=1e-8, max_iter=500)
        cp.solve()
        assert cp.converged

    @pytest.mark.parametrize("criterion", ["kkt", "both"])
    def test_kkt_stopping_uses_coherent_candidate_adjoint(self, criterion):
        problem = _build_scalar_linear()
        cp = CPLinear(
            problem,
            stepsize=(0.4, 0.4),
            stop_criterion=criterion,
            max_iter=1000,
            rtol=0.0,
            atol=1e-10,
            pde_tol=1e-12,
            verbose=False,
        )
        sol = cp.solve()
        assert cp.converged
        y, u, p = sol[:1], sol[1:2], sol[2:3]
        assert np.linalg.norm(problem.pde.adjoint_lhs_mat @ p + cp.dual) < 1e-12
        assert cp.n_kkt_extra_solves == cp.last_iter + 1
        # The first primal step needs one adjoint solve.  Thereafter each KKT
        # candidate adjoint is reused by the following primal step, and the
        # final one is reused for output reconstruction.
        assert cp.n_adjoint_solves == cp.n_kkt_extra_solves + 1
        if criterion == "kkt":
            assert cp.kkt_residual(np.concatenate([y, u, p])).converged

    def test_inexact_state_hook_cannot_trigger_iterate_convergence(self):
        problem = _build_scalar_linear(
            state_solver=lambda u: np.zeros(1),
            rhs=1.0,
            control_coupling=0.0,
            state_target=0.0,
        )
        cp = CPLinear(
            problem,
            stepsize=(0.5, 0.5),
            max_iter=1,
            rtol=1e-6,
            atol=1e-8,
            pde_tol=1e-10,
            verbose=False,
        )
        cp.solve()
        assert not cp.converged

    def test_kkt_history_reporting(self):
        # Under "kkt", merit is the absolute Hilbert KKT residual and the
        # component diagnostics are recorded in aux. Under "iterate", KKT is
        # not computed and merit falls back to max(chg_u, chg_mu).
        problem, _, _, _ = self._build()
        cp = _make_cp(problem, stop_criterion="kkt",
                      rtol=1e-6, atol=0.0, max_iter=500, record_history=True)
        cp.solve()
        assert cp.converged
        last = cp.history.records[-1]
        assert np.isclose(
            last.merit,
            max(
                last.aux["kkt_res_y"],
                last.aux["kkt_res_p"],
                last.aux["kkt_res_u"],
            ),
        )
        assert {
            "kkt_res_y", "kkt_res_p", "kkt_res_u",
            "kkt_ref_y", "kkt_ref_p", "kkt_ref_u",
            "kkt_tol_y", "kkt_tol_p", "kkt_tol_u",
            "kkt_relres_y", "kkt_relres_p", "kkt_relres_u",
            "n_state_solves", "n_adjoint_solves",
        } <= set(last.aux)
        assert cp.history.n_kkt_extra_solves == cp.n_kkt_extra_solves

        cp_it = _make_cp(problem, stop_criterion="iterate",
                         max_iter=3, record_history=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            cp_it.solve()
        rec = cp_it.history.records[-1]
        assert np.isclose(rec.merit, max(rec.aux["chg_u"], rec.aux["chg_mu"]))


class TestCPGuardrails:
    """General convex proximal maps and CP applicability checks."""

    ALPHA = 1e-2
    GAMMA = 1e-2
    DISCRET_LEVEL = 4

    @classmethod
    def _build_nonquadratic(cls):
        import scipy.sparse as sp
        alpha, gamma = cls.ALPHA, cls.GAMMA
        sin_mode = lambda x: np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])
        rhs_f = lambda x: 0.5 * sin_mode(x)
        target_state = lambda x: 5.0 * np.pi**2 * alpha * sin_mode(x)

        fem = UnitSquareTriMeshP1(discret_level=cls.DISCRET_LEVEL)
        N = fem.num_free_dof
        K = fem.stiffness_free(lambda x: np.eye(2))
        M_lump = fem.mass_lumped_free()
        M_lump_diag = np.asarray(M_lump.diagonal(), dtype=np.float64)
        yd = fem.nodal_interpolation_free(target_state).reshape(-1)
        rhs_vec = fem.rhs_vec_free(rhs_f)
        multigrid = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
        multigrid.construct_res_list()
        M_op = M_lump

        def obj(y, u):
            d = np.asarray(y).reshape(-1) - yd
            s = M_op @ d
            state = 0.5 * float(d @ s) + 0.25 * gamma * float(d @ s) ** 2
            ctrl = 0.5 * alpha * float(np.asarray(u) @ (M_op @ np.asarray(u)))
            return state + ctrl

        def obj_grad_state(y, u):
            d = np.asarray(y).reshape(-1) - yd
            s = np.asarray(M_op @ d).reshape(-1)
            return (1.0 + gamma * float(d @ s)) * s

        def obj_grad_control(y, u):
            return np.asarray(alpha * (M_op @ np.asarray(u))).reshape(-1)

        def obj_hess_state_state(y, u):
            d = np.asarray(y).reshape(-1) - yd
            s = np.asarray(M_op @ d).reshape(-1)
            return (1.0 + gamma * float(d @ s)) * sp.csr_matrix(M_op)

        def obj_hess_control_control(y, u):
            return alpha * sp.csr_matrix(M_op)

        def obj_hess_state_control(y, u):
            return sp.csr_matrix((N, N))

        objective = Objective(
            obj=obj, obj_grad_state=obj_grad_state, obj_grad_control=obj_grad_control,
            obj_hess_state_state=obj_hess_state_state,
            obj_hess_control_control=obj_hess_control_control,
            obj_hess_state_control=obj_hess_state_control,
            is_obj_hess_const=False, is_obj_hess_block_diagonal=True,
        )
        pde = PDELinear(
            num_state_dof=N, lhs_mat=K, control_ops=[M_op],
            rhs_vec=rhs_vec, state_lump_diag=M_lump_diag,
            control_lump_diags=[M_lump_diag],
            control_mass_mat=[M_op], precond=multigrid,
        )
        cc = ControlConstraint(
            lower_bounds=[np.full((N,), -10.0)],
            upper_bounds=[np.full((N,), 10.0)],
        )
        return OCProblem(pde=pde, obj=objective, control_constraint=cc)

    def test_rejects_nonquadratic(self):
        problem = self._build_nonquadratic()
        with pytest.raises(ValueError, match="quadratic"):
            CPLinear(problem=problem, stepsize=(1.0, 1.0), verbose=False)

    def test_general_convex_objective_with_user_proximal_maps(self):
        problem = _build_scalar_linear()
        problem.obj = _quartic_objective()
        problem.control_constraint = ControlConstraint(
            [np.array([-0.25])], [np.array([0.40])]
        )
        control_steps = []
        state_steps = []

        def prox_control(value, step):
            control_steps.append(step)
            return np.clip(_quartic_prox(value, step), -0.25, 0.40)

        def prox_state(value, step):
            state_steps.append(step)
            return _quartic_prox(value, step, target=1.0)

        cp = CPLinear(
            problem,
            stepsize=(0.4, 0.4),
            prox_control=prox_control,
            prox_state=prox_state,
            max_iter=2000,
            rtol=0.0,
            atol=1e-10,
            pde_tol=1e-12,
            verbose=False,
        )
        sol = cp.solve()

        assert cp.converged
        assert np.allclose(sol[:2], [0.40, 0.40], atol=2e-9)
        assert len(control_steps) == cp.last_iter + 1
        assert len(state_steps) == cp.last_iter + 1
        assert np.allclose(control_steps, cp.tau)
        assert np.allclose(state_steps, 1.0 / cp.sigma)

    def test_nonquadratic_objective_requires_both_proximal_maps(self):
        problem = _build_scalar_linear()
        problem.obj = _quartic_objective()
        with pytest.raises(ValueError, match="both prox_control and prox_state"):
            CPLinear(
                problem,
                stepsize=(0.2, 0.2),
                prox_control=lambda value, step: value,
                verbose=False,
            )
        with pytest.raises(TypeError, match="prox_state"):
            CPLinear(
                _build_scalar_linear(),
                stepsize=(0.2, 0.2),
                prox_state=1,
                verbose=False,
            )

    @pytest.mark.parametrize("name", ["prox_control", "prox_state"])
    def test_proximal_map_output_dimension_is_validated(self, name):
        cp = CPLinear(
            _build_scalar_linear(),
            stepsize=(0.2, 0.2),
            verbose=False,
            **{name: lambda value, step: np.zeros(2)},
        )
        with pytest.raises(ValueError, match=rf"{name}.*length 1"):
            cp.solve()

    def test_rejects_cross_term(self):
        problem, _, _, _ = _build_elliptic(self.ALPHA, 0.3, 1.0,
                                           self.DISCRET_LEVEL)
        problem.obj.is_obj_hess_block_diagonal = False
        with pytest.raises(ValueError, match="separable"):
            CPLinear(problem=problem, stepsize=(1.0, 1.0), verbose=False)

    @pytest.mark.parametrize(
        ("state_weight", "control_weight", "block"),
        [(-1.0, 1.0, "state"), (1.0, -1.0, "control")],
    )
    def test_negative_quadratic_curvature_is_rejected(
        self, state_weight, control_weight, block
    ):
        problem = _build_scalar_linear(
            state_weight=state_weight,
            control_weight=control_weight,
        )
        with pytest.raises(ValueError, match=f"non-negative {block} curvature"):
            CPLinear(problem, stepsize=(0.2, 0.2), verbose=False)

    def test_constructor_numeric_validation(self):
        problem = _build_scalar_linear()
        with pytest.raises(ValueError, match="max_iter"):
            CPLinear(problem, stepsize=(0.2, 0.2), max_iter=0, verbose=False)
        for name, kwargs in (
            ("rtol", {"rtol": -1.0}),
            ("rtol", {"rtol": np.nan}),
            ("atol", {"atol": np.inf}),
        ):
            with pytest.raises(ValueError, match=name):
                CPLinear(problem, stepsize=(0.2, 0.2), verbose=False, **kwargs)
        with pytest.raises(ValueError, match="pde_tol"):
            CPLinear(
                problem,
                stepsize=(0.2, 0.2),
                pde_tol=np.nan,
                verbose=False,
            )
        with pytest.raises(ValueError, match="theta"):
            CPLinear(
                problem,
                stepsize=(0.2, 0.2),
                theta=np.nan,
                verbose=False,
            )
        with pytest.raises(TypeError, match="kkt_residual_mode"):
            CPLinear(
                problem,
                stepsize=(0.2, 0.2),
                kkt_residual_mode=1,
                verbose=False,
            )

    def test_rejects_nonlinear_pde_and_validates_kkt_input(self):
        import scipy.sparse as sp
        from ocpde.problems import PDENonlinear

        linear_problem = _build_scalar_linear()
        I = sp.identity(1, format="csr")
        nonlinear_pde = PDENonlinear(
            num_state_dof=1,
            residual=lambda y, u: y - u,
            jac_state=lambda y, u: I,
            jac_control=lambda y, u: [-I],
            control_block_sizes=[1],
            state_lump_diag=np.ones(1),
            control_lump_diags=[np.ones(1)],
            control_mass_mat=[I],
            default_solver="direct",
        )
        nonlinear_problem = OCProblem(
            nonlinear_pde, linear_problem.obj, None
        )
        with pytest.raises(TypeError, match="CPNonlinear"):
            CPLinear(nonlinear_problem, stepsize=(0.2, 0.2), verbose=False)

        cp = CPLinear(linear_problem, stepsize=(0.2, 0.2), verbose=False)
        with pytest.raises(ValueError, match="at least"):
            cp.kkt_residual(np.zeros(2))


class TestCPNonlocalControl:
    """CP's pointwise primal prox is faithful iff J_uu is a multiplication
    operator (a weighted control mass).  ``_extract_quad_weights`` must stay
    silent for a spatially varying pointwise weight but warn when J_uu
    carries a non-local term (e.g. an H^1/gradient control regularisation),
    detected by a row-sum vs diagonal lumping disagreement.  Uses a
    consistent control mass so the two lumpings differ."""

    ALPHA = 1e-2
    DISCRET_LEVEL = 3

    @classmethod
    def _build(cls, control_hess):
        """``control_hess(M_cons, K, coords) -> sparse`` sets J_uu over a
        consistent-mass control space."""
        import scipy.sparse as sp
        alpha = cls.ALPHA
        fem = UnitSquareTriMeshP1(discret_level=cls.DISCRET_LEVEL)
        N = fem.num_free_dof
        K = fem.stiffness_free(lambda x: np.eye(2)).tocsr()
        M_cons = fem.mass_free().tocsr()
        M_lump = fem.mass_lumped_free()
        M_lump_diag = np.asarray(M_lump.diagonal(), dtype=np.float64)
        coords = fem.node[fem.free_dof, :]
        multigrid = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
        multigrid.construct_res_list()

        objective = QuadObjective(
            state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_lump,
                                       target_vec=np.zeros(N),
                                       mass_lump_diag=M_lump_diag)],
            control_terms=[ControlQuadTerm(weight=alpha, mass_mat=M_cons,
                                           mass_lump_diag=M_lump_diag)],
        )
        H = sp.csr_matrix(control_hess(M_cons, K, coords))
        objective.obj_hess_control_control = lambda y, u, _H=H: _H
        objective.obj_hess_control_control_lump = None
        pde = PDELinear(
            num_state_dof=N, lhs_mat=K, control_ops=[M_cons],
            rhs_vec=np.zeros(N), state_lump_diag=M_lump_diag,
            control_lump_diags=[M_lump_diag],
            control_mass_mat=[M_cons], precond=multigrid,
        )
        return OCProblem(pde=pde, obj=objective, control_constraint=None)

    @staticmethod
    def _nonlocal_warnings(problem):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            CPLinear(problem=problem, stepsize=(0.1, 0.1), verbose=False)
        return [w for w in rec if "non-local" in str(w.message)]

    def test_constant_weight_silent(self):
        problem = self._build(lambda M, K, x: self.ALPHA * M)
        assert self._nonlocal_warnings(problem) == []

    def test_varying_pointwise_weight_silent(self):
        # J_uu = diag(sqrt(lam)) M diag(sqrt(lam)), lam(x) = alpha (1 + 2 x_0)
        # -- a spatially varying multiplication operator: prox stays pointwise.
        import scipy.sparse as sp
        def control_hess(M, K, x):
            sq = sp.diags(np.sqrt(self.ALPHA * (1.0 + 2.0 * x[:, 0])))
            return sq @ M @ sq
        problem = self._build(control_hess)
        assert self._nonlocal_warnings(problem) == []

    def test_nonlocal_control_warns(self):
        # J_uu = alpha M + gamma Stiff -- the stiffness term has ~zero row
        # sums (invisible to the row-sum weight) but inflates the diagonal.
        problem = self._build(lambda M, K, x: self.ALPHA * M + 1e-2 * K)
        nl = self._nonlocal_warnings(problem)
        assert len(nl) == 1
        assert "block 0" in str(nl[0].message)
