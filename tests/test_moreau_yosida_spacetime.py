"""Spacetime integration test for the Moreau--Yosida driver.

A tiny nonsymmetric parabolic problem (convection-diffusion, stacked backward
Euler via the spacetime facade), with
- terminal-only state bounds (±inf on every earlier time slab),
- an explicit tau-weighted penalty vector,
- the transpose ``adjoint_precond`` wired (block-bidiagonal transpose sweep).

Correctness is checked against an independent direct semismooth Newton reference.
"""

import numpy as np
import scipy.sparse as sp

from ocpde.problems import (
    ControlQuadTerm,
    OCProblem,
    QuadObjective,
    StateConstraint,
    StateQuadTerm,
)
from ocpde.solvers.moreau_yosida import MoreauYosida
from ocpde.spacetime import BackwardEuler, TDPDELinear

from tests.test_moreau_yosida_ssn import reference_ssn

N_SPACE = 12
N_T = 6
T_FINAL = 0.5
BETA = 1e-2
UB_TERMINAL = 0.02


def _build_problem():
    h = 1.0 / (N_SPACE + 1)
    lump = np.full(N_SPACE, h)
    M_x = sp.csr_matrix(sp.diags(lump))
    # Nonsymmetric spatial operator: diffusion + convection (central diff).
    K_x = sp.csr_matrix(
        sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1],
                 shape=(N_SPACE, N_SPACE)) / h
        + 2.0 * sp.diags([-0.5, 0.5], [-1, 1],
                         shape=(N_SPACE, N_SPACE)))
    x = np.linspace(h, 1 - h, N_SPACE)
    y0 = 0.2 * np.sin(np.pi * x)

    tdpde = TDPDELinear(
        lhs_mat_1=M_x, lhs_mat_0=K_x, control_ops=[M_x], initial=y0)
    scheme = BackwardEuler(n_t=N_T, t_final=T_FINAL)
    pde, layout = tdpde.discretize(
        scheme, spatial_default_solver="direct", install_as="precond")
    assert pde.adjoint_precond is not None    # transpose sweep wired

    tau = layout.tau
    n = layout.num_state_dof
    # Space-time L^2-type weights: tau-weighted tiled spatial lump, passed
    # explicitly (pde.state_lump_diag is the unweighted tiled lump).
    w_spacetime = tau * np.asarray(pde.state_lump_diag, dtype=np.float64)
    M_st = sp.csr_matrix(sp.diags(w_spacetime))

    yd = np.tile(0.1 * np.sin(np.pi * x), N_T)
    obj = QuadObjective(
        state_terms=[StateQuadTerm(1.0, M_st, yd, w_spacetime)],
        control_terms=[ControlQuadTerm(BETA, M_st, w_spacetime)])

    # Terminal-only upper bound: +inf on every slab except the last.
    ub = np.full(n, np.inf)
    ub[(N_T - 1) * N_SPACE:] = UB_TERMINAL
    sc = StateConstraint(np.full(n, -np.inf), ub)

    problem = OCProblem(pde=pde, obj=obj, state_constraint=sc)
    return problem, layout, w_spacetime


def test_parabolic_terminal_bound_matches_reference():
    problem, layout, w_spacetime = _build_problem()
    n = layout.num_state_dof
    eps = 1e-4
    driver = MoreauYosida(
        problem, eps, rtol=0.0, atol=1e-11,
        kkt_residual_mode="native", stop_criterion="path",
        penalty_weights=w_spacetime, verbose=False,
        subproblem_solver_opts={"gmres_sigma": 1e-8})
    w = driver.solve()
    assert driver.converged
    assert driver.inner_solver == "ssn_linear"

    reg = driver.regularized_problem
    yr, ur, pr, _, _ = reference_ssn(reg)
    err = max(np.linalg.norm(w[:n] - yr, np.inf),
              np.linalg.norm(w[n:2 * n] - ur, np.inf),
              np.linalg.norm(w[2 * n:3 * n] - pr, np.inf))
    assert err < 1e-7, f"parabolic driver vs reference mismatch: {err:.3e}"

    # Only terminal-slab DOFs can be active; the bound binds there.
    idx_lower, idx_upper, idx_eq = reg.obj.active_sets(w[:n])
    assert idx_lower.size == 0 and idx_eq.size == 0
    assert idx_upper.size > 0
    assert np.all(idx_upper >= (N_T - 1) * N_SPACE)
    # Terminal violation is O(eps)-small; earlier slabs are unconstrained.
    assert reg.obj.violation_linf(w[:n]) < 0.5 * UB_TERMINAL


def test_parabolic_eps_path_reduces_violation():
    problem, layout, w_spacetime = _build_problem()
    driver = MoreauYosida(
        problem, (1e-2, 1e-4), rtol=0.0, atol=1e-11,
        kkt_residual_mode="native", stop_criterion="path",
        penalty_weights=w_spacetime,
        verbose=False, subproblem_solver_opts={"gmres_sigma": 1e-8})
    driver.solve()
    assert driver.converged
    assert (driver.history[-1].violation_linf
            < driver.history[0].violation_linf)
