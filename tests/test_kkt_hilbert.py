"""Tests for the unified function-space (Hilbert) KKT residual.

Covers the shared :class:`ocpde.solvers.kkt_hilbert.KKTStopCrit`
(residual-block math, references, the unconstrained / consistent-mass
distinction) and its opt-in wiring into SSN, inexact Uzawa, ADMM and
Chambolle--Pock, on a constrained elliptic OCP (no FEniCS / no spacetime).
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
from ocpde.solvers.kkt_hilbert import (
    KKTResult,
    KKTStopCrit,
    KKTResultSC,
)

ALPHA = 1e-3
LOWER, UPPER = 0.3, 1.0
LEVEL = 5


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


def _slice(sol, N):
    return sol[:N], sol[N:2 * N], sol[2 * N:3 * N]


def _run_solver(name, problem):
    """Run one solver in kkt_residual_mode='hilbert'; return (y, u, p, converged)."""
    N = problem.pde.num_state_dof
    if name == "SSN":
        s = SSNLinear(problem=problem, prox_param=ALPHA, atol=1e-8,
                    gmres_sigma=1e-1, clip_control=True,
                    kkt_residual_mode="hilbert")
        sol = s.solve()
        conv = True
    elif name == "Uzawa":
        s = InexactUzawaLinear(problem=problem, max_iter=2000, atol=1e-7,
                         stop_criterion="kkt", kkt_residual_mode="hilbert",
                         verbose=False)
        sol = s.solve()
        conv = bool(s.converged)
    elif name == "ADMM":
        # stop_criterion="kkt" uses the shared KKTStopCrit.
        s = ADMMLinear(problem=problem, max_iter=400, rtol=1e-6, atol=1e-8,
                       stop_criterion="kkt", verbose=False)
        sol = s.solve()
        conv = bool(s.converged)
    elif name == "CP":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # power-iteration op-norm notice
            s = CPLinear(problem=problem, max_iter=600, rtol=1e-6, atol=1e-8,
                   stop_criterion="kkt", verbose=False)
            sol = s.solve()
        conv = bool(s.converged)
    else:
        raise ValueError(name)
    y, u, p = _slice(sol, N)
    return y, u, p, conv


SOLVERS = ["SSN", "Uzawa", "ADMM", "CP"]


@pytest.fixture(scope="module")
def solved():
    """Build the problem once and run all four solvers in hilbert mode once."""
    problem, u_star, y_star = _build_elliptic()
    results = {name: _run_solver(name, problem) for name in SOLVERS}
    return problem, u_star, y_star, results


# ---------------------------------------------------------------------------
# The criterion in isolation
# ---------------------------------------------------------------------------
class TestHilbertCriterionUnit:
    def test_origin_not_converged(self):
        problem, _, _ = _build_elliptic()
        crit = KKTStopCrit(problem)
        N = problem.pde.num_state_dof
        z_y = np.zeros(N)
        z_u = np.zeros(problem.pde.num_control_dof)
        res = crit.evaluate(z_y, z_u, z_y, rtol=0.0, atol=1e-8)
        # f != 0 => the state-equation block r_p = -f is sizeable.
        assert not res.converged
        assert res.r_p_norm > 1e-3

    def test_mu_and_rc_match_spec(self):
        """residual_blocks reproduces mu = M_lump^{-1}(M^T p - J_u) and
        r_c = u - clip(u + mu/c), recomputed independently."""
        problem, _, _ = _build_elliptic()
        c = 0.7
        crit = KKTStopCrit(problem, complementarity_scale=c)
        N = problem.pde.num_state_dof
        rng = np.random.default_rng(0)
        y = rng.standard_normal(N)
        u = rng.standard_normal(problem.pde.num_control_dof)
        p = rng.standard_normal(N)

        blocks = crit.residual_blocks(y, u, p)
        # Independent recomputation.
        r_u = (np.asarray(problem.obj.obj_grad_control(y, u)).reshape(-1)
               - np.asarray(problem.pde.apply_control_T(p)).reshape(-1))
        lump = np.asarray(problem.pde.control_lump_concat).reshape(-1)
        mu_expect = -r_u / lump
        lb = np.asarray(problem.control_constraint.lower_bound).reshape(-1)
        ub = np.asarray(problem.control_constraint.upper_bound).reshape(-1)
        rc_expect = u - np.clip(u + mu_expect / c, lb, ub)

        assert np.allclose(blocks["mu"], mu_expect, rtol=0, atol=1e-12)
        assert np.allclose(blocks["r_c"], rc_expect, rtol=0, atol=1e-12)
        # The clip must actually bind somewhere for this to be a real test.
        assert np.any(np.abs(rc_expect) > 1e-6)

    def test_references_are_raw_magnitudes(self):
        """References are the bare block magnitudes:
        Ref_y = ||p||_{M_s}, Ref_p = 1, Ref_c = max(||u||, ||u+mu/c||)."""
        problem, u_star, y_star = _build_elliptic()
        c = 1.0
        crit = KKTStopCrit(problem, complementarity_scale=c)
        N = problem.pde.num_state_dof
        rng = np.random.default_rng(2)
        p = 0.01 * rng.standard_normal(N)  # small adjoint => Ref_y < 1
        res = crit.evaluate(y_star, u_star, p, rtol=1e-6, atol=1e-8)
        blocks = crit.residual_blocks(y_star, u_star, p)

        # Independent recomputation of the references.
        sl = np.asarray(problem.pde.state_lump_diag).reshape(-1)
        p_norm = float(np.sqrt(np.sum(p * p * sl)))
        Mc = problem.pde.mass_mat_control_space[0]
        cnorm = lambda v: float(np.sqrt(v @ (Mc @ v)))
        ref_c_expect = max(cnorm(u_star), cnorm(blocks["pre_prox"]))

        assert res.ref_p == 1.0
        assert np.isclose(res.ref_y, p_norm, rtol=1e-10)
        assert np.isclose(res.ref_c, ref_c_expect, rtol=1e-10)
        # A small adjoint yields a reference below 1.
        assert res.ref_y < 1.0

    def test_component_tolerances_and_relative_residuals(self):
        """The evaluation result exposes the exact component diagnostics."""
        problem, u_star, y_star = _build_elliptic()
        crit = KKTStopCrit(problem)
        N = problem.pde.num_state_dof
        rng = np.random.default_rng(3)
        p = rng.standard_normal(N)
        rtol, atol = 2e-4, 3e-8

        res = crit.evaluate(y_star, u_star, p, rtol=rtol, atol=atol)

        for norm, ref, tol, relres in (
            (res.r_y_norm, res.ref_y, res.tol_y, res.relres_y),
            (res.r_p_norm, res.ref_p, res.tol_p, res.relres_p),
            (res.r_c_norm, res.ref_c, res.tol_c, res.relres_c),
        ):
            assert tol == max(rtol * ref, atol)
            assert relres == norm / ref

    def test_component_relative_residual_has_infinite_zero_reference(self):
        """Component ratios use infinity at zero scale; the aggregate
        ``relative_residual`` keeps its fallback."""
        res = KKTResult(
            converged=False,
            residual=0.5,
            r_y_norm=0.5,
            r_p_norm=0.2,
            r_c_norm=0.0,
            ref_y=0.0,
            ref_p=1.0,
            ref_c=0.0,
        )

        assert np.isinf(res.relres_y)
        assert res.relres_p == 0.2
        assert np.isinf(res.relres_c)
        assert res.relative_residual == 0.5

    def test_state_box_aggregate_reports_a_non_finite_block(self):
        """A ``nan`` block dominates the six-way ``max`` instead of being
        dropped in favour of a converged sibling."""
        res = KKTResultSC(
            converged=False,
            residual=float("nan"),
            r_y_norm=1e-9,
            r_p_norm=1e-9,
            r_c_norm=1e-9,
            r_feas_norm=1e-9,
            r_comp_norm=float("nan"),
            r_dual_norm=1e-9,
            ref_y=1.0,
            ref_p=1.0,
            ref_c=1.0,
            ref_feas=1.0,
            ref_comp=1.0,
            ref_dual=1.0,
        )

        assert np.isinf(res.relative_residual)
        assert np.isinf(res.metrics["kkt_relative"])
        assert np.isinf(res.metrics["kkt_rel_comp"])

    def test_unconstrained_consistent_mass(self):
        """No bounds => r_c = -mu/c; control norm uses the consistent mass
        while mu is recovered with the lumped diagonal."""
        fem = UnitSquareTriMeshP1(discret_level=3)
        N = fem.num_free_dof
        K = fem.stiffness_free(lambda x: np.eye(2))
        M_c = fem.mass_free()                      # consistent (non-diagonal)
        M_lump = fem.mass_lumped_free()
        M_lump_diag = np.asarray(M_lump.diagonal(), dtype=np.float64)
        rhs_vec = fem.rhs_vec_free(lambda x: np.ones((x.shape[0], 1)))
        ydh = fem.nodal_interpolation_free(
            lambda x: np.zeros((x.shape[0], 1))
        )
        obj = QuadObjective(
            state_terms=[StateQuadTerm(1.0, M_lump, ydh, M_lump_diag)],
            control_terms=[ControlQuadTerm(ALPHA, M_lump, M_lump_diag)],
        )
        pde = PDELinear(
            num_state_dof=N, lhs_mat=K, control_ops=[M_lump], rhs_vec=rhs_vec,
            state_lump_diag=M_lump_diag, control_lump_diags=[M_lump_diag],
            control_mass_mat=[M_c],                # consistent for the M_c norm
        )
        problem = OCProblem(pde=pde, obj=obj, control_constraint=None)

        c = 1.3
        crit = KKTStopCrit(problem, complementarity_scale=c)
        rng = np.random.default_rng(1)
        v = rng.standard_normal(N)
        # Consistent-mass primal norm.
        assert np.isclose(
            crit._control_norm(v), float(np.sqrt(v @ (M_c @ v))), rtol=1e-10
        )
        # The criterion's M_c really is non-diagonal (consistent != lumped).
        assert not np.allclose(M_c.toarray(), np.diag(M_lump_diag))

        y = rng.standard_normal(N)
        u = rng.standard_normal(N)
        p = rng.standard_normal(N)
        blocks = crit.residual_blocks(y, u, p)
        assert np.allclose(blocks["r_c"], -blocks["mu"] / c, atol=1e-12)


# ---------------------------------------------------------------------------
# Per-solver: hilbert mode converges to the discrete optimum
# ---------------------------------------------------------------------------
class TestHilbertPerSolver:
    @pytest.mark.parametrize("name", SOLVERS)
    def test_converges_and_accurate(self, name, solved):
        problem, u_star, y_star, results = solved
        y, u, p, conv = results[name]
        assert conv, f"{name} did not converge in hilbert mode"

        rel_u = np.linalg.norm(u - u_star, np.inf) / np.linalg.norm(u_star, np.inf)
        rel_y = np.linalg.norm(y - y_star, np.inf) / np.linalg.norm(y_star, np.inf)
        assert rel_u < 5e-2, f"{name} control rel-err {rel_u:.2e}"
        assert rel_y < 5e-2, f"{name} state rel-err {rel_y:.2e}"

    @pytest.mark.parametrize("name", SOLVERS)
    def test_hilbert_residual_small(self, name, solved):
        problem, _, _, results = solved
        y, u, p, _ = results[name]
        crit = KKTStopCrit(problem)
        res = crit.evaluate(y, u, p, rtol=1e-5, atol=1e-6)
        assert res.converged, (
            f"{name}: r_y={res.r_y_norm:.2e} r_p={res.r_p_norm:.2e} "
            f"r_c={res.r_c_norm:.2e}"
        )
        assert res.r_y_norm < 1e-5
        assert res.r_p_norm < 1e-5
        assert res.r_c_norm < 1e-5

    def test_box_constraints_respected(self, solved):
        _, _, _, results = solved
        for name in SOLVERS:
            _, u, _, _ = results[name]
            assert np.all(u >= LOWER - 1e-6), name
            assert np.all(u <= UPPER + 1e-6), name


# ---------------------------------------------------------------------------
# Unification: one metric certifies all four; minimisers agree
# ---------------------------------------------------------------------------
class TestHilbertUnification:
    def test_single_metric_certifies_all(self, solved):
        problem, _, _, results = solved
        crit = KKTStopCrit(problem)  # one shared metric, default config
        for name in SOLVERS:
            y, u, p, _ = results[name]
            res = crit.evaluate(y, u, p, rtol=1e-5, atol=1e-6)
            assert res.converged, f"{name} not certified by the shared metric"

    def test_minimisers_agree(self, solved):
        problem, u_star, _, results = solved
        scale = np.linalg.norm(u_star, np.inf)
        us = {name: results[name][1] for name in SOLVERS}
        for i, a in enumerate(SOLVERS):
            for b in SOLVERS[i + 1:]:
                rel = np.linalg.norm(us[a] - us[b], np.inf) / scale
                assert rel < 5e-3, f"{a} vs {b} controls differ by {rel:.2e}"


# ---------------------------------------------------------------------------
# Default behaviour builds no Hilbert criterion
# ---------------------------------------------------------------------------
class TestNativeUnchanged:
    def test_ssn_uzawa_default_is_native(self):
        # SSN / Uzawa default to the native per-component test (kkt_residual_mode).
        problem, _, _ = _build_elliptic()
        for s in [
            SSNLinear(problem=problem, prox_param=ALPHA),
            InexactUzawaLinear(problem=problem, verbose=False),
        ]:
            assert s.kkt_residual_mode == "native"
            assert s._hilbert_criterion is None

    def test_admm_cp_build_criterion_only_for_kkt(self):
        # ADMM/CP have no native KKT: the Hilbert criterion is built iff the
        # stop criterion involves "kkt".
        problem, _, _ = _build_elliptic()
        assert ADMMLinear(problem=problem, verbose=False)._hilbert_criterion is None
        assert CPLinear(problem=problem, verbose=False,
                  pdesol_op_norm=1.0)._hilbert_criterion is None
        assert ADMMLinear(problem=problem, stop_criterion="kkt",
                          verbose=False)._hilbert_criterion is not None
        assert CPLinear(problem=problem, stop_criterion="both", verbose=False,
                  pdesol_op_norm=1.0)._hilbert_criterion is not None
