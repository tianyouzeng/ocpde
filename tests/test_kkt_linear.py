"""Tests for the linear-PDE-specialized function-space KKT criterion.

Covers :class:`ocpde.solvers.kkt_hilbert.KKTStopCritLinear` and the
``make_kkt_criterion`` factory, plus the opt-in ``kkt_residual_mode="linear"``
wiring of SSN, inexact Uzawa, MINRES, ADMM and Chambolle--Pock, on a
constrained elliptic OCP and its unconstrained variant for MINRES (no FEniCS /
no spacetime).
"""

import warnings

import numpy as np
import pytest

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
from ocpde.solvers.inuzawa.solver import InexactUzawaLinear
from ocpde.solvers.admm.solver import ADMMLinear
from ocpde.solvers.cp.solver import CPLinear
from ocpde.solvers.minres import MINRES
from ocpde.solvers.kkt_hilbert import (
    KKTStopCrit,
    KKTStopCritLinear,
    make_kkt_criterion,
)
from ocpde.utils.stopping import is_converged

ALPHA = 1e-3
LOWER, UPPER = 0.3, 1.0
LEVEL = 5


# ---------------------------------------------------------------------------
# Problem builders
# ---------------------------------------------------------------------------
def _build_elliptic():
    """Constrained elliptic OCP with a known exact (clipped) optimum."""
    sin_mode = lambda x: np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])
    exact_control = lambda x: np.clip(2.0 * sin_mode(x), LOWER, UPPER)
    exact_state = lambda x: np.pi**2 * ALPHA * sin_mode(x)
    rhs_f = lambda x: 2.0 * np.pi**4 * ALPHA * sin_mode(x) - exact_control(x)
    target_state = lambda x: 5.0 * np.pi**2 * ALPHA * sin_mode(x)

    fem = UnitSquareTriMeshP1(discret_level=LEVEL)
    N = fem.num_free_dof
    K = fem.stiffness_free(lambda x: np.eye(2))
    M_lump = fem.mass_lumped_free()
    M_lump_diag = np.asarray(M_lump.diagonal(), dtype=np.float64)
    ydh = fem.nodal_interpolation_free(target_state)
    rhs_vec = fem.rhs_vec_free(rhs_f)
    mg = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
    mg.construct_res_list()

    obj = QuadObjective(
        state_terms=[StateQuadTerm(1.0, M_lump, ydh, M_lump_diag)],
        control_terms=[ControlQuadTerm(ALPHA, M_lump, M_lump_diag)],
    )
    pde = PDELinear(
        num_state_dof=N, lhs_mat=K, control_ops=[M_lump], rhs_vec=rhs_vec,
        state_lump_diag=M_lump_diag, control_lump_diags=[M_lump_diag],
        control_mass_mat=[M_lump], precond=mg,
    )
    cc = ControlConstraint(
        [np.full((N,), LOWER)], [np.full((N,), UPPER)]
    )
    problem = OCProblem(pde=pde, obj=obj, control_constraint=cc)
    node = fem.node[fem.free_dof, :]
    return problem, exact_control(node).reshape(-1), exact_state(node).reshape(-1)


def _build_elliptic_unconstrained():
    """Unconstrained elliptic OCP (manufactured solution).

    y* = pi^2 alpha s,  u* = 2 s,  p* = 2 alpha s,  s = sin(pi x) sin(pi y).
    """
    sin_mode = lambda x: np.sin(np.pi * x[:, [0]]) * np.sin(np.pi * x[:, [1]])
    exact_control = lambda x: 2.0 * sin_mode(x)
    exact_state = lambda x: np.pi**2 * ALPHA * sin_mode(x)
    exact_adjoint = lambda x: 2.0 * ALPHA * sin_mode(x)
    rhs_f = lambda x: (2.0 * np.pi**4 * ALPHA - 2.0) * sin_mode(x)
    target_state = lambda x: 5.0 * np.pi**2 * ALPHA * sin_mode(x)

    fem = UnitSquareTriMeshP1(discret_level=LEVEL)
    N = fem.num_free_dof
    K = fem.stiffness_free(lambda x: np.eye(2))
    M_lump = fem.mass_lumped_free()
    M_lump_diag = np.asarray(M_lump.diagonal(), dtype=np.float64)
    ydh = fem.nodal_interpolation_free(target_state)
    rhs_vec = fem.rhs_vec_free(rhs_f)
    mg = TriangleP1Multigrid(fem.mesh_list, fem.fe_space_list)
    mg.construct_res_list()

    obj = QuadObjective(
        state_terms=[StateQuadTerm(1.0, M_lump, ydh, M_lump_diag)],
        control_terms=[ControlQuadTerm(ALPHA, M_lump, M_lump_diag)],
    )
    pde = PDELinear(
        num_state_dof=N, lhs_mat=K, control_ops=[M_lump], rhs_vec=rhs_vec,
        state_lump_diag=M_lump_diag, control_lump_diags=[M_lump_diag],
        control_mass_mat=[M_lump], precond=mg,
    )
    problem = OCProblem(pde=pde, obj=obj)
    node = fem.node[fem.free_dof, :]
    return (problem,
            exact_control(node).reshape(-1),
            exact_state(node).reshape(-1),
            exact_adjoint(node).reshape(-1))


def _ndual(problem, g):
    """Lumped-mass state dual norm sqrt(sum g_i^2 / m_{s,i}) (the criterion's)."""
    sl = np.asarray(problem.pde.state_lump_diag).reshape(-1)
    g = np.asarray(g).reshape(-1)
    return float(np.sqrt(np.sum(g * g / sl)))


def _slice(sol, N):
    return sol[:N], sol[N:2 * N], sol[2 * N:3 * N]


# ---------------------------------------------------------------------------
# The criterion in isolation
# ---------------------------------------------------------------------------
class TestLinearCriterionUnit:
    def test_factory_and_subclass(self):
        problem, _, _ = _build_elliptic()
        crit = make_kkt_criterion("linear", problem)
        assert isinstance(crit, KKTStopCritLinear)
        assert isinstance(crit, KKTStopCrit)
        assert isinstance(make_kkt_criterion("hilbert", problem),
                          KKTStopCrit)
        with pytest.raises(ValueError):
            make_kkt_criterion("native", problem)

    def test_ref_p_formula(self):
        """Ref_p = ||K y|| + ||M u|| + ||f|| in the lumped state dual norm."""
        problem, _, _ = _build_elliptic()
        crit = KKTStopCritLinear(problem)
        N = problem.pde.num_state_dof
        rng = np.random.default_rng(0)
        y = rng.standard_normal(N)
        u = rng.standard_normal(problem.pde.num_control_dof)
        p = rng.standard_normal(N)

        rtol, atol = 1e-6, 1e-10
        res = crit.evaluate(y, u, p, rtol=rtol, atol=atol)
        Ky = problem.pde.lhs_mat @ y
        Mu = problem.pde.apply_control(u)
        f = problem.pde.rhs_vec
        ref_p_expect = _ndual(problem, Ky) + _ndual(problem, Mu) + _ndual(problem, f)
        assert np.isclose(res.ref_p, ref_p_expect, rtol=1e-10)
        assert res.tol_p == max(rtol * res.ref_p, atol)
        assert res.relres_p == res.r_p_norm / res.ref_p
        # Genuine relative residual: ||r_p|| <= Ref_p (triangle inequality).
        assert res.r_p_norm <= res.ref_p * (1.0 + 1e-10)

    def test_ref_y_affine_formula(self):
        """Affine J_y => Ref_y = ||g|| + ||Ay|| + ||Bu|| + ||K^T p|| (dual)."""
        problem, _, _ = _build_elliptic()
        assert problem.obj.is_obj_hess_const  # quadratic => affine gradient
        crit = KKTStopCritLinear(problem)
        N = problem.pde.num_state_dof
        rng = np.random.default_rng(1)
        y = rng.standard_normal(N)
        u = rng.standard_normal(problem.pde.num_control_dof)
        p = rng.standard_normal(N)

        res = crit.evaluate(y, u, p, rtol=1e-6, atol=1e-10)
        z_s = np.zeros(N)
        z_c = np.zeros(problem.pde.num_control_dof)
        jy00 = np.asarray(problem.obj.obj_grad_state(z_s, z_c)).reshape(-1)
        a_y = np.asarray(problem.obj.obj_grad_state(y, z_c)).reshape(-1) - jy00
        b_u = np.asarray(problem.obj.obj_grad_state(z_s, u)).reshape(-1) - jy00
        ktp = problem.pde.adjoint_lhs_mat @ p
        ref_y_expect = (_ndual(problem, jy00) + _ndual(problem, a_y)
                        + _ndual(problem, b_u) + _ndual(problem, ktp))
        assert np.isclose(res.ref_y, ref_y_expect, rtol=1e-10)
        # Tracking objective has J_yu = 0 => the B u probe vanishes.
        assert _ndual(problem, b_u) < 1e-12
        # Genuine relative residual for the adjoint block too.
        assert res.r_y_norm <= res.ref_y * (1.0 + 1e-10)

    def test_nonaffine_falls_back_to_p_norm(self):
        """Non-affine objective: Ref_y reverts to the parent ||p||_{M_s};
        Ref_p still uses the exact linear form."""
        problem, _, _ = _build_elliptic()
        # Force the non-affine branch (the gradient is no longer certified
        # affine), then build the criterion so it picks up the flag.
        problem.obj.is_obj_hess_const = False
        crit = KKTStopCritLinear(problem)
        assert crit._affine_grad is False
        N = problem.pde.num_state_dof
        rng = np.random.default_rng(2)
        y = rng.standard_normal(N)
        u = rng.standard_normal(problem.pde.num_control_dof)
        p = rng.standard_normal(N)

        res = crit.evaluate(y, u, p, rtol=1e-6, atol=1e-10)
        parent = KKTStopCrit(problem)
        res_parent = parent.evaluate(y, u, p, rtol=1e-6, atol=1e-10)
        # Ref_y is the parent's ||p|| fallback ...
        assert np.isclose(res.ref_y, res_parent.ref_y, rtol=1e-12)
        # ... while Ref_p keeps the linear (data-magnitude) scale (!= 1).
        Ky = problem.pde.lhs_mat @ y
        Mu = problem.pde.apply_control(u)
        f = problem.pde.rhs_vec
        ref_p_expect = _ndual(problem, Ky) + _ndual(problem, Mu) + _ndual(problem, f)
        assert np.isclose(res.ref_p, ref_p_expect, rtol=1e-10)
        assert res.ref_p > 1.0

    def test_large_control_rescaling(self):
        """A huge ||M u|| makes the absolute Ref_p = 1 test (Hilbert) reject a
        feasibility residual that is excellent in the relative (linear) scale."""
        problem = _build_elliptic_unconstrained()[0]
        N = problem.pde.num_state_dof

        # Control with a huge norm; y solves K y = M u + f up to a tiny
        # relative perturbation so r_p is moderate, not machine-zero.
        u = 1.0e6 * np.ones(problem.pde.num_control_dof)
        rhs = problem.pde.apply_control(u) + problem.pde.rhs_vec
        y0 = problem.pde.state_solve(rhs, tol=1e-12)
        eps = 1.0e-8
        y = (1.0 + eps) * y0           # => r_p = eps * (M u + f)
        p = np.zeros(N)

        lin = KKTStopCritLinear(problem)
        hil = KKTStopCrit(problem)
        rl = lin.evaluate(y, u, p, rtol=1e-6, atol=1e-12)
        rh = hil.evaluate(y, u, p, rtol=1e-6, atol=1e-12)

        # Same residual block, different reference.
        assert np.isclose(rl.r_p_norm, rh.r_p_norm, rtol=1e-10)
        assert rh.ref_p == 1.0
        assert rl.ref_p > 1.0e5
        # The feasibility decision flips purely because of the rescaling.
        rtol, atol = 1e-6, 1e-12
        assert not is_converged(rh.r_p_norm, rh.ref_p, rtol, atol)
        assert is_converged(rl.r_p_norm, rl.ref_p, rtol, atol)


# ---------------------------------------------------------------------------
# Per-solver: linear mode converges to the discrete optimum
# ---------------------------------------------------------------------------
class TestLinearPerSolver:
    def test_ssn(self):
        problem, u_star, y_star = _build_elliptic()
        s = SSNLinear(problem=problem, prox_param=ALPHA, atol=1e-8,
                    gmres_sigma=1e-1, clip_control=True,
                    kkt_residual_mode="linear")
        sol = s.solve()
        self._check(problem, sol, u_star, y_star)

    def test_uzawa(self):
        problem, u_star, y_star = _build_elliptic()
        s = InexactUzawaLinear(problem=problem, max_iter=2000, atol=1e-7,
                         stop_criterion="kkt", kkt_residual_mode="linear",
                         verbose=False)
        sol = s.solve()
        assert s.converged
        self._check(problem, sol, u_star, y_star)

    def test_admm(self):
        problem, u_star, y_star = _build_elliptic()
        s = ADMMLinear(problem=problem, max_iter=400, rtol=1e-6, atol=1e-8,
                       stop_criterion="kkt", kkt_residual_mode="linear", verbose=False)
        sol = s.solve()
        assert s.converged
        self._check(problem, sol, u_star, y_star)

    def test_cp(self):
        problem, u_star, y_star = _build_elliptic()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # power-iteration op-norm notice
            s = CPLinear(problem=problem, max_iter=600, rtol=1e-6, atol=1e-8,
                   stop_criterion="kkt", kkt_residual_mode="linear",
                   verbose=False)
            sol = s.solve()
        assert s.converged
        self._check(problem, sol, u_star, y_star)

    def test_minres(self):
        problem, u_star, y_star, _ = _build_elliptic_unconstrained()
        s = MINRES(problem=problem, max_iter=300, rtol=1e-7, atol=1e-10,
                       kkt_residual_mode="linear", verbose=False)
        sol = s.solve()
        self._check(problem, sol, u_star, y_star)

    @staticmethod
    def _check(problem, sol, u_star, y_star):
        N = problem.pde.num_state_dof
        y, u, _ = _slice(sol, N)
        rel_u = np.linalg.norm(u - u_star, np.inf) / np.linalg.norm(u_star, np.inf)
        rel_y = np.linalg.norm(y - y_star, np.inf) / np.linalg.norm(y_star, np.inf)
        assert rel_u < 5e-2, f"control rel-err {rel_u:.2e}"
        assert rel_y < 5e-2, f"state rel-err {rel_y:.2e}"


# ---------------------------------------------------------------------------
# Cross-criterion: linear and hilbert certify the same optimum
# ---------------------------------------------------------------------------
class TestLinearVsHilbert:
    def test_both_certify_optimum(self):
        problem, u_star, y_star = _build_elliptic()
        s = SSNLinear(problem=problem, prox_param=ALPHA, atol=1e-9,
                    gmres_sigma=1e-1, clip_control=True,
                    kkt_residual_mode="linear")
        sol = s.solve()
        N = problem.pde.num_state_dof
        y, u, p = _slice(sol, N)
        for crit in (KKTStopCritLinear(problem),
                     KKTStopCrit(problem)):
            res = crit.evaluate(y, u, p, rtol=1e-5, atol=1e-6)
            assert res.converged, (
                f"{type(crit).__name__}: r_y={res.r_y_norm:.2e} "
                f"r_p={res.r_p_norm:.2e} r_c={res.r_c_norm:.2e}"
            )
