"""Correctness core of the fixed-eps Lavrentiev semismooth Newton solver.

Covers the KKT blocks, the generalized Jacobian (against a finite-difference
Jacobian of ``Phi``), the equivalence of the active-set-condensed system with
the full one, agreement with a dense reference solve, both PDE families, and
the constructor guards.
"""

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ocpde.preconditioners.base import Preconditioner
from ocpde.problems import (
    ControlConstraint,
    ControlQuadTerm,
    OCProblem,
    PDELinear,
    PDENonlinear,
    QuadObjective,
    StateConstraint,
    StateQuadTerm,
)
from ocpde.solvers.lavrentiev.subproblem import LavrentievSSN


N = 12
ALPHA = 1e-2
UPPER = 0.2
EPS = 1e-2


class ExactFactorPrecond(Preconditioner):
    """Sparse-LU of whatever matched factor it is handed (test double)."""

    def __init__(self, transpose: bool = False):
        self.set_calls = 0
        self.solve_calls = 0
        self.transpose = bool(transpose)
        self._lu = None

    def set_matrix(self, matrix, *args, **kwargs):
        mat = sp.csc_matrix(matrix)
        if self.transpose:
            mat = mat.T.tocsc()
        self._lu = spla.splu(mat)
        self.set_calls += 1

    def solve(self, rhs, *args, **kwargs):
        assert self._lu is not None
        self.solve_calls += 1
        return self._lu.solve(np.asarray(rhs).reshape(-1))


def _linear_data():
    """1-D reaction-diffusion ``K`` with a lumped mass control operator."""
    weights = np.linspace(0.75, 1.25, N)
    mass = sp.diags(weights).tocsr()
    laplace = sp.diags(
        [-np.ones(N - 1), 2.0 * np.ones(N), -np.ones(N - 1)], [-1, 0, 1]
    ).tocsr()
    state_op = (laplace + mass).tocsr()
    target = np.linspace(-0.5, 1.5, N)
    objective = QuadObjective(
        state_terms=[StateQuadTerm(1.0, mass, target, weights)],
        control_terms=[ControlQuadTerm(ALPHA, mass, weights)],
    )
    return weights, mass, state_op, target, objective


def _linear_problem(precond=None, adjoint_precond=None, upper=UPPER,
                    lower=-np.inf):
    weights, mass, state_op, _, objective = _linear_data()
    pde = PDELinear(
        num_state_dof=N,
        lhs_mat=state_op,
        control_ops=[mass],
        rhs_vec=np.zeros(N),
        state_lump_diag=weights,
        control_lump_diags=[weights],
        control_mass_mat=[mass],
        precond=precond,
        adjoint_precond=adjoint_precond,
    )
    constraint = StateConstraint(np.full(N, lower), np.full(N, upper))
    problem = OCProblem(
        pde=pde, obj=objective, state_constraint=constraint
    )
    return problem, weights, mass, state_op


def _nonlinear_problem(precond=None):
    weights, mass, state_op, _, objective = _linear_data()
    pde = PDENonlinear(
        num_state_dof=N,
        residual=lambda y, u: state_op @ y + weights * y**3 - mass @ u,
        jac_state=lambda y, u: (
            state_op + sp.diags(3.0 * weights * y**2)
        ).tocsr(),
        jac_control=lambda y, u: [(-mass).tocsr()],
        control_block_sizes=[N],
        state_lump_diag=weights,
        control_lump_diags=[weights],
        control_mass_mat=[mass],
        hess_state_state=lambda y, u, p: sp.diags(
            6.0 * weights * y * p
        ).tocsr(),
        hess_state_state_lump=lambda y, u, p: 6.0 * weights * y * p,
        linearized_state_precond=precond,
    )
    constraint = StateConstraint(np.full(N, -np.inf), np.full(N, UPPER))
    return OCProblem(
        pde=pde, obj=objective, state_constraint=constraint
    ), weights, mass, state_op


def _phi(solver, w):
    blocks = solver._phi_blocks(w)
    return np.concatenate(blocks[6:10])


def _mixed_active_point(seed: int) -> np.ndarray:
    """An iterate whose mixed state straddles ``UPPER`` (a partial active set)."""
    w = 0.05 * np.random.default_rng(seed).standard_normal(4 * N)
    w[:N] += np.linspace(0.0, 2.0 * UPPER, N)
    return w


def _full_generalized_jacobian(solver, w):
    """The uncondensed 4N x 4N generalized Jacobian at ``w``."""
    y, u, p, _ = solver._slice_solution(w)
    is_active, _, _, where_active = solver._get_active_set(w)
    mat_j = solver._assemble_newton_system(y, u, p, where_active)
    weights = solver.penalty_weights
    chi = is_active.astype(float)
    full = np.zeros((4 * N, 4 * N))
    full[:2 * N, :2 * N] = mat_j[:2 * N, :2 * N].toarray()
    full[:N, 2 * N:3 * N] = solver._E_y.T.toarray()
    full[N:2 * N, 2 * N:3 * N] = solver._E_u.T.toarray()
    full[:N, 3 * N:] = np.diag(weights)
    full[N:2 * N, 3 * N:] = solver.eps * np.diag(weights)
    full[2 * N:3 * N, :2 * N] = mat_j[2 * N:3 * N, :2 * N].toarray()
    full[3 * N:, :N] = np.diag(chi)
    full[3 * N:, N:2 * N] = solver.eps * np.diag(chi)
    full[3 * N:, 3 * N:] = -np.diag((1.0 - chi) / solver.prox_param)
    return full, where_active


class TestKKTBlocks:
    def test_linear_blocks_match_the_closed_form(self):
        problem, weights, mass, state_op = _linear_problem()
        _, _, _, target, _ = _linear_data()
        solver = LavrentievSSN(
            problem, eps=EPS, linear_solver="direct", verbose=False
        )
        rng = np.random.default_rng(0)
        w = rng.standard_normal(4 * N)
        y, u, p, sigma = w[:N], w[N:2 * N], w[2 * N:3 * N], w[3 * N:]
        q = y + EPS * u
        expected = np.concatenate([
            mass @ (y - target) + state_op.T @ p + weights * sigma,
            ALPHA * (mass @ u) - mass.T @ p + EPS * weights * sigma,
            state_op @ y - mass @ u,
            q - np.clip(q + sigma / solver.prox_param, -np.inf, UPPER),
        ])
        np.testing.assert_allclose(_phi(solver, w), expected, atol=1e-13)

    def test_infinite_and_coincident_bounds_are_nan_free(self):
        weights, mass, state_op, _, objective = _linear_data()
        pde = PDELinear(
            num_state_dof=N, lhs_mat=state_op, control_ops=[mass],
            rhs_vec=np.zeros(N), state_lump_diag=weights,
            control_lump_diags=[weights], control_mass_mat=[mass],
        )
        lower = np.full(N, -np.inf)
        upper = np.full(N, np.inf)
        lower[2] = upper[2] = 0.1                 # coincident (pinned) DOF
        upper[5] = 0.3
        problem = OCProblem(
            pde=pde, obj=objective,
            state_constraint=StateConstraint(lower, upper),
        )
        solver = LavrentievSSN(
            problem, eps=EPS, linear_solver="direct", verbose=False
        )
        w = np.random.default_rng(1).standard_normal(4 * N)
        residual = _phi(solver, w)
        assert np.all(np.isfinite(residual))
        is_active, _, _, where_active = solver._get_active_set(w)
        assert np.all(np.isin(is_active, (0, 1)))
        # Only bounded DOFs can be active.
        assert set(where_active.tolist()) <= {2, 5}


class TestNewtonSystem:
    @pytest.mark.parametrize("nonlinear", [False, True])
    def test_assembled_jacobian_matches_finite_differences(self, nonlinear):
        problem = (_nonlinear_problem() if nonlinear else _linear_problem())[0]
        solver = LavrentievSSN(
            problem, eps=EPS, linear_solver="direct", verbose=False
        )
        w = _mixed_active_point(2)
        full, where_active = _full_generalized_jacobian(solver, w)
        assert 0 < len(where_active) < N        # a non-degenerate active set

        base = _phi(solver, w)
        step = 1e-7
        finite_difference = np.zeros((4 * N, 4 * N))
        for column in range(4 * N):
            shifted = w.copy()
            shifted[column] += step
            finite_difference[:, column] = (_phi(solver, shifted) - base) / step
        scale = max(np.max(np.abs(full)), 1.0)
        assert np.max(np.abs(finite_difference - full)) / scale < 1e-5

    def test_condensed_system_reproduces_the_full_newton_step(self):
        problem = _linear_problem()[0]
        solver = LavrentievSSN(
            problem, eps=EPS, linear_solver="direct", verbose=False
        )
        w = _mixed_active_point(3)
        solver.iter = w.copy()
        full, where_active = _full_generalized_jacobian(solver, w)
        condensed = np.linalg.solve(
            solver.mat_j.toarray(), solver._get_residual(w)
        )
        reference = np.linalg.solve(full, -_phi(solver, w))

        sigma = w[3 * N:]
        delta_sigma = -sigma.copy()
        delta_sigma[where_active] = condensed[3 * N:]
        rebuilt = np.concatenate([condensed[:3 * N], delta_sigma])
        np.testing.assert_allclose(rebuilt, reference, atol=1e-10)

    def test_matrix_is_symmetric_and_minres_is_selected(self):
        problem = _linear_problem(
            precond=ExactFactorPrecond(),
            adjoint_precond=ExactFactorPrecond(transpose=True),
        )[0]
        solver = LavrentievSSN(problem, eps=EPS, verbose=False)
        assert solver.linear_solver == "minres"
        solver.solve()
        assert solver.converged
        assert solver.linear_solver == "minres"   # the SPD probe passed
        mat_j = solver.mat_j
        assert abs(mat_j - mat_j.T).max() <= 1e-12 * abs(mat_j).max()


class TestSolve:
    def _dense_reference(self, problem, eps, weights, mass, state_op):
        """Solve the regularized QP densely."""
        from scipy.optimize import LinearConstraint, minimize

        state_inv = np.linalg.inv(state_op.toarray())
        gram = np.diag(weights)
        reduced = state_inv @ mass.toarray()
        target = _linear_data()[3]
        hess = reduced.T @ gram @ reduced + ALPHA * gram
        grad = -reduced.T @ (gram @ target)
        constraint = reduced + eps * np.eye(N)
        result = minimize(
            lambda x: 0.5 * x @ hess @ x + grad @ x,
            np.zeros(N),
            jac=lambda x: hess @ x + grad,
            method="trust-constr",
            constraints=[LinearConstraint(
                constraint,
                problem.state_constraint.lower_bound,
                problem.state_constraint.upper_bound,
            )],
            options={"gtol": 1e-14, "xtol": 1e-15, "maxiter": 4000},
        )
        return result.x

    def test_linear_matches_a_dense_qp_reference(self):
        problem, weights, mass, state_op = _linear_problem()
        solver = LavrentievSSN(
            problem, eps=EPS, linear_solver="direct", verbose=False,
            rtol=1e-12, atol=1e-14,
        )
        solution = solver.solve()
        assert solver.converged
        control = solution[N:2 * N]
        reference = self._dense_reference(
            problem, EPS, weights, mass, state_op
        )
        assert np.max(np.abs(control - reference)) < 1e-7

    def test_solution_satisfies_the_mixed_kkt_system(self):
        problem = _linear_problem()[0]
        solver = LavrentievSSN(
            problem, eps=EPS, linear_solver="direct", verbose=False,
            rtol=1e-12, atol=1e-14,
        )
        solution = solver.solve()
        assert solver.converged
        y, u, _, sigma = solver._slice_solution(solution)
        mixed = y + EPS * u
        assert np.max(mixed) <= UPPER + 1e-10       # mixed feasibility
        assert np.min(sigma) >= -1e-12              # upper box: sigma >= 0
        # Complementarity: sigma vanishes off the active set.
        inactive = mixed < UPPER - 1e-9
        assert np.max(np.abs(sigma[inactive])) < 1e-10

    @pytest.mark.parametrize("linear_solver", ["minres", "gmres"])
    def test_krylov_paths_reproduce_the_direct_solve(self, linear_solver):
        reference = LavrentievSSN(
            _linear_problem()[0], eps=EPS, linear_solver="direct",
            verbose=False, rtol=1e-10, atol=1e-13,
        ).solve()
        solver = LavrentievSSN(
            _linear_problem(
                precond=ExactFactorPrecond(),
                adjoint_precond=ExactFactorPrecond(transpose=True),
            )[0],
            eps=EPS, linear_solver=linear_solver, verbose=False,
            rtol=1e-10, atol=1e-13, gmres_sigma=1e-10,
        )
        solution = solver.solve()
        assert solver.converged
        np.testing.assert_allclose(solution, reference, atol=1e-8)

    def test_preconditioner_is_wired_and_no_direct_branch_is_taken(self):
        precond = ExactFactorPrecond()
        adjoint = ExactFactorPrecond(transpose=True)
        problem = _linear_problem(precond=precond, adjoint_precond=adjoint)[0]
        solver = LavrentievSSN(problem, eps=EPS, verbose=False)
        solver.solve()
        assert solver.converged
        assert precond.set_calls > 0 and precond.solve_calls > 0
        assert adjoint.set_calls > 0 and adjoint.solve_calls > 0
        assert solver.linear_solver != "direct"

    def test_nonlinear_pde_converges_and_is_feasible(self):
        problem = _nonlinear_problem()[0]
        solver = LavrentievSSN(
            problem, eps=EPS, linear_solver="direct", verbose=False,
            rtol=1e-10, atol=1e-13, init_state_solve=True,
        )
        solution = solver.solve()
        assert solver.converged
        y, u, _, sigma = solver._slice_solution(solution)
        assert np.max(np.abs(problem.pde.residual(y, u))) < 1e-9
        assert np.max(y + EPS * u) <= UPPER + 1e-10
        assert np.min(sigma) >= -1e-12

    def test_hilbert_mode_agrees_with_the_native_solution(self):
        native = LavrentievSSN(
            _linear_problem()[0], eps=EPS, linear_solver="direct",
            verbose=False, rtol=1e-11, atol=1e-14,
        )
        native.solve()
        hilbert = LavrentievSSN(
            _linear_problem()[0], eps=EPS, linear_solver="direct",
            verbose=False, rtol=1e-11, atol=1e-14,
            kkt_residual_mode="hilbert",
        )
        hilbert.solve()
        assert native.converged and hilbert.converged
        np.testing.assert_allclose(hilbert.iter, native.iter, atol=1e-8)
        assert set(hilbert.metrics) == set(native.metrics)

    def test_reported_attributes_follow_the_outer_solver_contract(self):
        problem = _linear_problem()[0]
        solver = LavrentievSSN(
            problem, eps=EPS, linear_solver="direct", verbose=False
        )
        solver.solve()
        assert solver.converged is True
        assert solver.num_iters >= 1
        assert solver.iter.shape == (4 * N,)
        assert isinstance(solver.relative_residual, float)
        assert solver.relative_residual <= solver.rtol
        assert solver.metrics["kkt_relative"] == solver.relative_residual
        assert solver.active_set.ndim == 1


class TestGuards:
    def test_state_constraint_is_required(self):
        weights, mass, state_op, _, objective = _linear_data()
        pde = PDELinear(
            num_state_dof=N, lhs_mat=state_op, control_ops=[mass],
            rhs_vec=np.zeros(N), state_lump_diag=weights,
            control_lump_diags=[weights], control_mass_mat=[mass],
        )
        problem = OCProblem(pde=pde, obj=objective)
        with pytest.raises(ValueError, match="state_constraint"):
            LavrentievSSN(problem, eps=EPS)

    def test_control_constraint_is_rejected(self):
        weights, mass, state_op, _, objective = _linear_data()
        pde = PDELinear(
            num_state_dof=N, lhs_mat=state_op, control_ops=[mass],
            rhs_vec=np.zeros(N), state_lump_diag=weights,
            control_lump_diags=[weights], control_mass_mat=[mass],
        )
        problem = OCProblem(
            pde=pde, obj=objective,
            control_constraint=ControlConstraint(
                [np.full(N, -1.0)], [np.full(N, 1.0)]
            ),
            state_constraint=StateConstraint(
                np.full(N, -np.inf), np.full(N, UPPER)
            ),
        )
        with pytest.raises(ValueError, match="control_constraint"):
            LavrentievSSN(problem, eps=EPS)

    def test_non_aligned_control_is_rejected(self):
        weights = np.linspace(0.75, 1.25, N)
        mass = sp.diags(weights).tocsr()
        state_op = sp.eye(N, format="csr")
        control_op = sp.csr_matrix(np.ones((N, 3)))
        objective = QuadObjective(
            state_terms=[StateQuadTerm(1.0, mass, np.zeros(N), weights)],
            control_terms=[ControlQuadTerm(
                ALPHA, sp.eye(3, format="csr"), np.ones(3)
            )],
        )
        pde = PDELinear(
            num_state_dof=N, lhs_mat=state_op, control_ops=[control_op],
            rhs_vec=np.zeros(N), state_lump_diag=weights,
            control_lump_diags=[np.ones(3)],
            control_mass_mat=[sp.eye(3, format="csr")],
        )
        problem = OCProblem(
            pde=pde, obj=objective,
            state_constraint=StateConstraint(
                np.full(N, -np.inf), np.full(N, UPPER)
            ),
        )
        with pytest.raises(ValueError, match="one control block"):
            LavrentievSSN(problem, eps=EPS)

    @pytest.mark.parametrize("bad_eps", [0.0, -1.0, np.inf, np.nan])
    def test_eps_must_be_finite_and_positive(self, bad_eps):
        problem = _linear_problem()[0]
        with pytest.raises(ValueError, match="eps"):
            LavrentievSSN(problem, eps=bad_eps)

    def test_penalty_weights_must_be_positive(self):
        problem = _linear_problem()[0]
        with pytest.raises(ValueError, match="penalty_weights"):
            LavrentievSSN(
                problem, eps=EPS, penalty_weights=np.zeros(N)
            )

    def test_unknown_kkt_residual_mode(self):
        problem = _linear_problem()[0]
        with pytest.raises(ValueError, match="kkt_residual_mode"):
            LavrentievSSN(problem, eps=EPS, kkt_residual_mode="linear")


class TestIterInit:
    def test_dict_array_and_none_agree(self):
        problem = _linear_problem()[0]
        seed = np.random.default_rng(4).standard_normal(4 * N)
        by_array = LavrentievSSN(
            problem, eps=EPS, iter_init=seed, linear_solver="direct",
            verbose=False,
        )
        by_dict = LavrentievSSN(
            problem, eps=EPS, linear_solver="direct", verbose=False,
            iter_init={
                "y": seed[:N], "u": seed[N:2 * N],
                "p": seed[2 * N:3 * N], "sigma": seed[3 * N:],
            },
        )
        np.testing.assert_allclose(by_array.iter_init, by_dict.iter_init)
        cold = LavrentievSSN(
            problem, eps=EPS, linear_solver="direct", verbose=False
        )
        np.testing.assert_allclose(cold.iter_init, np.zeros(4 * N))

    def test_partial_dict_fills_zeros_and_rejects_unknown_keys(self):
        problem = _linear_problem()[0]
        solver = LavrentievSSN(
            problem, eps=EPS, linear_solver="direct", verbose=False,
            iter_init={"u": np.ones(N)},
        )
        np.testing.assert_allclose(solver.iter_init[N:2 * N], np.ones(N))
        np.testing.assert_allclose(solver.iter_init[:N], np.zeros(N))
        with pytest.raises(ValueError, match="unknown keys"):
            LavrentievSSN(
                problem, eps=EPS, iter_init={"lam": np.ones(N)}
            )
