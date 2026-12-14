"""Tests for StateConstraint, the OCProblem state_constraint
field, and the unabsorbed-state-constraint guards on every solver entry point.
"""

import numpy as np
import pytest
import scipy.sparse as sp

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

N = 4


# ---------------------------------------------------------------------------
# Tiny problem fixtures (no FEM needed; guards fire before any numerics)
# ---------------------------------------------------------------------------
def _tiny_operators():
    K = sp.csr_matrix(
        sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(N, N))
    )
    m = np.full(N, 0.25)
    M = sp.csr_matrix(sp.diags(m))
    return K, M, m


def _tiny_objective(M, m):
    return QuadObjective(
        state_terms=[StateQuadTerm(weight=1.0, mass_mat=M,
                                   target_vec=np.zeros(N), mass_lump_diag=m)],
        control_terms=[ControlQuadTerm(weight=1e-2, mass_mat=M,
                                       mass_lump_diag=m)],
    )


def _state_constraint():
    return StateConstraint(np.full(N, -np.inf), np.full(N, 0.1))


def _control_box():
    return ControlConstraint(
        lower_bounds=[np.full(N, -1.0)], upper_bounds=[np.full(N, 1.0)])


def _linear_problem(with_box: bool, with_sc: bool = True):
    K, M, m = _tiny_operators()
    pde = PDELinear(
        num_state_dof=N, lhs_mat=K, control_ops=[M], rhs_vec=np.zeros(N),
        state_lump_diag=m, control_lump_diags=[m], control_mass_mat=[M])
    return OCProblem(
        pde=pde, obj=_tiny_objective(M, m),
        control_constraint=_control_box() if with_box else None,
        state_constraint=_state_constraint() if with_sc else None)


def _nonlinear_problem(with_box: bool, with_sc: bool = True):
    K, M, m = _tiny_operators()
    pde = PDENonlinear(
        num_state_dof=N,
        residual=lambda y, u: K @ y + m * y**3 - M @ u,
        jac_state=lambda y, u: (K + sp.diags(3.0 * m * y**2)).tocsr(),
        jac_control=lambda y, u: [(-M).tocsr()],
        control_block_sizes=[N], state_lump_diag=m, control_lump_diags=[m],
        control_mass_mat=[M],
        hess_state_state=lambda y, u, p: sp.diags(6.0 * m * y * p).tocsr())
    return OCProblem(
        pde=pde, obj=_tiny_objective(M, m),
        control_constraint=_control_box() if with_box else None,
        state_constraint=_state_constraint() if with_sc else None)


class TestStateConstraint:
    def test_validation_errors(self):
        with pytest.raises(ValueError, match="length"):
            StateConstraint(np.zeros(3), np.zeros(4))
        with pytest.raises(ValueError, match="NaN"):
            StateConstraint(np.array([0.0, np.nan]), np.array([1.0, 1.0]))
        with pytest.raises(ValueError, match="entrywise"):
            StateConstraint(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
        with pytest.raises(ValueError, match="finite"):
            StateConstraint(np.full(3, -np.inf), np.full(3, np.inf))
        with pytest.raises(ValueError, match="non-empty"):
            StateConstraint(np.zeros(0), np.zeros(0))
        # Wrong-signed infinities are infeasible bounds, not absent ones.
        with pytest.raises(ValueError, match="lower_bound entries"):
            StateConstraint(np.array([0.0, np.inf]),
                            np.array([1.0, np.inf]))
        with pytest.raises(ValueError, match="upper_bound entries"):
            StateConstraint(np.array([0.0, -np.inf]),
                            np.array([1.0, -np.inf]))

    def test_masks_and_equality(self):
        lb = np.array([-np.inf, 0.0, 1.0, -2.0])
        ub = np.array([0.5, np.inf, 1.0, 2.0])
        c = StateConstraint(lb, ub)
        assert c.num_state_dof == 4
        np.testing.assert_array_equal(c.has_lower, [False, True, True, True])
        np.testing.assert_array_equal(c.has_upper, [True, False, True, True])
        np.testing.assert_array_equal(
            c.equality_mask, [False, False, True, False])

    def test_violation_masked_no_nan(self):
        # One-sided bounds must never produce inf*0 = NaN.
        c = StateConstraint(np.array([-np.inf, 0.0]), np.array([0.5, np.inf]))
        v_minus, v_plus = c.violation(np.array([1.0, -1.0]))
        assert np.all(np.isfinite(v_minus)) and np.all(np.isfinite(v_plus))
        np.testing.assert_allclose(v_minus, [0.0, -1.0])
        np.testing.assert_allclose(v_plus, [0.5, 0.0])

    def test_active_sets_strict(self):
        c = StateConstraint(np.array([0.0, 0.0]), np.array([1.0, 1.0]))
        # Exactly at a (non-coincident) bound => inactive.
        idx_lower, idx_upper = c.active_sets(np.array([0.0, 1.0]))
        assert idx_lower.size == 0 and idx_upper.size == 0
        idx_lower, idx_upper = c.active_sets(np.array([-0.1, 1.1]))
        np.testing.assert_array_equal(idx_lower, [0])
        np.testing.assert_array_equal(idx_upper, [1])

    def test_state_length_check(self):
        c = _state_constraint()
        with pytest.raises(ValueError, match="num_state_dof"):
            c.violation(np.zeros(N + 1))


class TestProblemField:
    def test_three_argument_construction_unchanged(self):
        problem = _linear_problem(with_box=True, with_sc=False)
        assert problem.state_constraint is None

    def test_accepts_state_constraint(self):
        problem = _linear_problem(with_box=False, with_sc=True)
        assert isinstance(problem.state_constraint, StateConstraint)

    def test_type_and_size_validation(self):
        K, M, m = _tiny_operators()
        pde = PDELinear(
            num_state_dof=N, lhs_mat=K, control_ops=[M], rhs_vec=np.zeros(N),
            state_lump_diag=m, control_lump_diags=[m], control_mass_mat=[M])
        obj = _tiny_objective(M, m)
        with pytest.raises(TypeError, match="StateConstraint"):
            OCProblem(pde=pde, obj=obj,
                      state_constraint=np.zeros(N))
        bad = StateConstraint(np.zeros(N + 1), np.ones(N + 1))
        with pytest.raises(ValueError, match="num_state_dof"):
            OCProblem(pde=pde, obj=obj, state_constraint=bad)


# ---------------------------------------------------------------------------
# Guards: every solver entry point rejects an unabsorbed state constraint
# ---------------------------------------------------------------------------
class TestSolverGuards:
    MATCH = "state_constraint"

    def test_ssn_linear(self):
        from ocpde.solvers.ssn.solver import SSNLinear
        with pytest.raises(ValueError, match=self.MATCH):
            SSNLinear(_linear_problem(with_box=True), prox_param=1.0)

    def test_ssn_nonlinear(self):
        from ocpde.solvers.ssn_nonlinear import SSNNonlinear
        with pytest.raises(ValueError, match=self.MATCH):
            SSNNonlinear(_nonlinear_problem(with_box=True), prox_param=1.0)

    def test_minres_full(self):
        from ocpde.solvers.minres import MINRES
        with pytest.raises(ValueError, match=self.MATCH):
            MINRES(_linear_problem(with_box=False))

    def test_minres_newton_via_engine(self):
        from ocpde.solvers.minres import NewtonLinear
        with pytest.raises(ValueError, match=self.MATCH):
            NewtonLinear(_linear_problem(with_box=False))

    def test_newton_nonlinear(self):
        from ocpde.solvers.minres_nonlinear import NewtonNonlinear
        with pytest.raises(ValueError, match=self.MATCH):
            NewtonNonlinear(_nonlinear_problem(with_box=False))

    def test_inuzawa(self):
        from ocpde.solvers.inuzawa import InexactUzawaLinear
        with pytest.raises(ValueError, match=self.MATCH):
            InexactUzawaLinear(_linear_problem(with_box=True))

    def test_inuzawa_nonlinear(self):
        from ocpde.solvers.inuzawa_nonlinear import InexactUzawaNonlinear
        with pytest.raises(ValueError, match=self.MATCH):
            InexactUzawaNonlinear(_nonlinear_problem(with_box=True))

    def test_admm(self):
        from ocpde.solvers.admm import ADMMLinear
        with pytest.raises(ValueError, match=self.MATCH):
            ADMMLinear(_linear_problem(with_box=True))

    def test_admm_nonlinear(self):
        from ocpde.solvers.admm_nonlinear import ADMMNonlinear
        with pytest.raises(ValueError, match=self.MATCH):
            ADMMNonlinear(_nonlinear_problem(with_box=True))

    def test_cp(self):
        from ocpde.solvers.cp import CPLinear
        with pytest.raises(ValueError, match=self.MATCH):
            CPLinear(_linear_problem(with_box=True))

    def test_cp_nonlinear(self):
        from ocpde.solvers.cp_nonlinear import CPNonlinear
        with pytest.raises(ValueError, match=self.MATCH):
            CPNonlinear(_nonlinear_problem(with_box=True))

    def test_cg_reduced(self):
        from ocpde.solvers.cg import CG
        with pytest.raises(ValueError, match=self.MATCH):
            CG(_linear_problem(with_box=False))

    @pytest.mark.parametrize("cls_name", [
        "GradientDescent", "NCG", "LBFGS"])
    def test_linesearch_family(self, cls_name):
        import ocpde.solvers as solvers
        cls = getattr(solvers, cls_name)
        with pytest.raises(ValueError, match=self.MATCH):
            cls(_linear_problem(with_box=False))

    def test_regularized_problem_passes(self):
        # A problem without a state constraint is accepted by an ordinary
        # solver: the guard keys on the field only.
        from ocpde.solvers.minres import MINRES
        MINRES(_linear_problem(with_box=False, with_sc=False))
