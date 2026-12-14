"""The C1--C6 experiments, declared as typed specs.

Each :class:`ExperimentSpec` is the cartesian-product recipe consumed by the
generic sweep engine: ``fixed`` parameters, swept ``axes``, ``exclude``d
combinations, and per-solver ``solver_opts`` overrides.

The six families (all three problems -- CCD1 elliptic, CCD2 parabolic,
CCD3 semilinear parabolic -- unless noted; CCD3 additionally has an
all-solver ``smoke_ccd3`` spec for the pytest wiring test):

* **C1** method comparison -- the six solvers on a fixed problem, convergence
  traces.
* **C2** mesh independence -- iterations vs. ``h = 2^-L``; the parabolic
  problems additionally get a temporal complement (``c2_time_independence_*``):
  iterations vs. ``tau = T/n_t`` at a fixed spatial mesh.
* **C3** regularization     -- iterations vs. ``alpha``.
* **C4** constraint activity -- iterations vs. active-set fraction (vary ``u_b``).
* **C5** preconditioning    -- structure-exploiting precond on/off (ssn_exact, uzawa).
* **C6** discretization error -- error vs. ``h``, and for the parabolic problems
  vs. ``tau`` (plots only).
"""

from __future__ import annotations

from typing import Any

from experiments.common.sweep import ExperimentSpec

ALL_SOLVERS = ["ssn", "ssn_exact", "uzawa", "admm", "admm_exact", "cp"]


# Iteration budgets of the first-order solvers; ssn and ssn_exact keep their
# defaults.  admm_exact shares admm's outer budget: the two differ only in the
# accuracy of the inner solve.
_BUDGET = {"uzawa": {"max_iter": 4000}, "admm": {"max_iter": 1000},
           "admm_exact": {"max_iter": 1000}, "cp": {"max_iter": 3000}}
_BUDGET_HARD = {"uzawa": {"max_iter": 8000}, "admm": {"max_iter": 2000},
                "admm_exact": {"max_iter": 2000}, "cp": {"max_iter": 6000}}

# Fixed-parameter fragments common to a problem.
_CCD1_BOX = {"backend": "native", "lower_bound": 0.3, "upper_bound": 1.0,
             "use_lumped_mass": True}
_CCD2_BASE = {"backend": "native", "t_final": 1.0, "dim": 2, "alpha": 0.05,
              "upper_bound": 20.0, "use_lumped_mass": True}


CATALOG: dict[str, ExperimentSpec] = {}


def _add(spec: ExperimentSpec) -> None:
    CATALOG[spec.exp_id] = spec


# --- C1: method comparison (with convergence traces) -----------------------
_add(ExperimentSpec(
    "c1_method_comparison_ccd1", "ccd1",
    fixed={**_CCD1_BOX, "discret_level": 7, "alpha": 1e-3,
           "convergence_trace": True},
    axes={"solver": list(ALL_SOLVERS)}, solver_opts=_BUDGET))
_add(ExperimentSpec(
    "c1_method_comparison_ccd2", "ccd2",
    fixed={**_CCD2_BASE, "discret_level": 5, "n_t": 512,
           "convergence_trace": True},
    axes={"solver": list(ALL_SOLVERS)}, solver_opts=_BUDGET))

# --- C2: mesh independence -------------------------------------------------
_add(ExperimentSpec(
    "c2_mesh_independence", "ccd1",
    fixed={**_CCD1_BOX, "alpha": 1e-3},
    axes={"discret_level": [4, 5, 6, 7], "solver": list(ALL_SOLVERS)},
    solver_opts=_BUDGET))
_add(ExperimentSpec(
    "c2_mesh_independence_ccd2", "ccd2",
    fixed={**_CCD2_BASE, "n_t": 512},
    axes={"discret_level": [4, 5, 6, 7], "solver": list(ALL_SOLVERS)},
    solver_opts=_BUDGET))
# Temporal complement of C2: the spatial mesh is fixed and only the time
# discretization is refined, to test the outer counts' dependence on the time
# step.
_add(ExperimentSpec(
    "c2_time_independence_ccd2", "ccd2",
    fixed={**_CCD2_BASE, "discret_level": 5},
    axes={"n_t": [64, 128, 256, 512, 1024], "solver": list(ALL_SOLVERS)},
    solver_opts=_BUDGET))

# --- C3: regularization robustness -----------------------------------------
_add(ExperimentSpec(
    "c3_regularization", "ccd1",
    fixed={**_CCD1_BOX, "discret_level": 7},
    axes={"alpha": [0.1, 0.01, 1e-3, 1e-4, 1e-5, 1e-6],
          "solver": list(ALL_SOLVERS)},
    solver_opts=_BUDGET_HARD))
# The first-order budgets are sized for every alpha to converge, so the growth
# of the iteration count with 1/alpha is measured, not capped.
_add(ExperimentSpec(
    "c3_regularization_ccd2", "ccd2",
    fixed={k: v for k, v in _CCD2_BASE.items() if k != "alpha"}
    | {"discret_level": 5, "n_t": 512},
    axes={"alpha": [0.1, 0.01, 1e-3, 1e-4], "solver": list(ALL_SOLVERS)},
    solver_opts={"uzawa": {"max_iter": 4000}, "admm": {"max_iter": 3000},
                 "admm_exact": {"max_iter": 3000}, "cp": {"max_iter": 600}}))

# --- C4: constraint activity (vary the upper bound) ------------------------
_add(ExperimentSpec(
    "c4_constraint_activity", "ccd1",
    fixed={"backend": "native", "lower_bound": 0.3, "use_lumped_mass": True,
           "discret_level": 7, "alpha": 1e-3},
    axes={"upper_bound": [1.9, 1.5, 1.0, 0.7, 0.5, 0.4],
          "solver": list(ALL_SOLVERS)},
    solver_opts=_BUDGET))
_add(ExperimentSpec(
    "c4_constraint_activity_ccd2", "ccd2",
    fixed={k: v for k, v in _CCD2_BASE.items() if k != "upper_bound"}
    | {"discret_level": 5, "n_t": 512},
    axes={"upper_bound": [30.0, 20.0, 12.0, 6.0, 3.0, 1.5],
          "solver": list(ALL_SOLVERS)},
    solver_opts=_BUDGET))

# --- C5: preconditioning on/off (ssn_exact, uzawa; traces) -----------------
_add(ExperimentSpec(
    "c5_preconditioning", "ccd1",
    fixed={**_CCD1_BOX, "discret_level": 5, "alpha": 1e-3,
           "convergence_trace": True},
    axes={"solver": ["ssn_exact", "uzawa"], "precond": ["default", "none"]},
    exclude=[{"solver": "uzawa", "precond": "none"}],
    solver_opts={"ssn_exact": {"max_iter": 20}, "uzawa": {"max_iter": 500}}))
# Runs at the resolution of c5_preconditioning_ccd3, so the
# preconditioned-vs-identity SSN contrast compares across the linear and
# semilinear parabolic problems.
_add(ExperimentSpec(
    "c5_preconditioning_ccd2", "ccd2",
    fixed={**_CCD2_BASE, "discret_level": 4, "n_t": 64,
           "convergence_trace": True},
    axes={"solver": ["ssn_exact", "uzawa"], "precond": ["default", "none"]},
    exclude=[{"solver": "uzawa", "precond": "none"}],
    solver_opts={"ssn_exact": {"max_iter": 12}, "uzawa": {"max_iter": 300}}))

# --- C6: discretization error (plots only) ---------------------------------
_add(ExperimentSpec(
    "c6_discretization_error", "ccd1",
    fixed={**_CCD1_BOX, "alpha": 1e-3},
    axes={"discret_level": [4, 5, 6, 7, 8], "solver": ["ssn_exact"]},
    solver_opts={"ssn_exact": {"max_iter": 20}}))
# Spatial rate: a small fixed time step keeps the backward-Euler O(tau) error
# below the P1 spatial error; the L range ends where the temporal error at this
# n_t (c6_temporal_error_ccd2) would dominate the spatial u and p errors.
_add(ExperimentSpec(
    "c6_discretization_error_ccd2", "ccd2",
    fixed={**_CCD2_BASE, "n_t": 4096},
    axes={"discret_level": [2, 3, 4, 5], "solver": ["ssn"]},
    solver_opts={"ssn": {"max_iter": 50}}))
# Temporal rate: the spatial mesh is fixed fine and only time is refined.
_add(ExperimentSpec(
    "c6_temporal_error_ccd2", "ccd2",
    fixed={**_CCD2_BASE, "discret_level": 6},
    axes={"n_t": [16, 32, 64, 128, 256, 512], "solver": ["ssn"]},
    solver_opts={"ssn": {"max_iter": 50}}))


# ===========================================================================
# Semilinear parabolic CCD3: the C1-C6 families with the same six solver
# keys.  The factory builds the nonlinear solver classes; every family lowers
# time with SemiImplicitEuler/IMEX (multigrid for ssn/ssn_exact/uzawa, CHOLMOD
# for admm/admm_exact/cp; recorded per run as ``time_scheme``).
# ===========================================================================
_CCD3_BASE = {"backend": "native", "t_final": 1.0, "alpha": 1e-3,
              "lower_bound": -1.0, "upper_bound": 1.0,
              "use_lumped_mass": True}
_CCD3_BUDGET = {"uzawa": {"max_iter": 3000}, "admm": {"max_iter": 150},
                "admm_exact": {"max_iter": 150}, "cp": {"max_iter": 1000}}
_CCD3_BUDGET_HARD = {"uzawa": {"max_iter": 4000}, "admm": {"max_iter": 300},
                     "admm_exact": {"max_iter": 300}, "cp": {"max_iter": 2000}}
# The C6 reference runs use ssn at a tightened tolerance, whose optimization
# error sits below the discretization error.
_CCD3_SSN_TIGHT = {"ssn": {"max_iter": 50, "rtol": 1e-8, "atol": 1e-11}}

# All-solver wiring smoke at a trivial size (both families, the record/report
# integration): the pytest harness test (tests/experiments/
# test_control_constrained_ccd3_smoke.py) runs this spec into a tmp results root.
_add(ExperimentSpec(
    "smoke_ccd3", "ccd3",
    fixed={**_CCD3_BASE, "discret_level": 2, "n_t": 4},
    axes={"solver": list(ALL_SOLVERS)},
    solver_opts={"uzawa": {"max_iter": 300}, "admm": {"max_iter": 30},
                 "admm_exact": {"max_iter": 30}, "cp": {"max_iter": 100}}))

# --- C1: method comparison (with convergence traces) -----------------------
_add(ExperimentSpec(
    "c1_method_comparison_ccd3", "ccd3",
    fixed={**_CCD3_BASE, "discret_level": 6, "n_t": 256,
           "convergence_trace": True},
    axes={"solver": list(ALL_SOLVERS)}, solver_opts=_CCD3_BUDGET))

# --- C2: mesh independence --------------------------------------------------
_add(ExperimentSpec(
    "c2_mesh_independence_ccd3", "ccd3",
    fixed={**_CCD3_BASE, "n_t": 256},
    axes={"discret_level": [3, 4, 5, 6], "solver": list(ALL_SOLVERS)},
    solver_opts=_CCD3_BUDGET))
# Temporal complement of C2: iterations vs n_t at a fixed spatial mesh.
_add(ExperimentSpec(
    "c2_time_independence_ccd3", "ccd3",
    fixed={**_CCD3_BASE, "discret_level": 6},
    axes={"n_t": [32, 64, 128, 256, 512], "solver": list(ALL_SOLVERS)},
    solver_opts=_CCD3_BUDGET))

# --- C3: regularization robustness ------------------------------------------
# Uzawa runs the whole alpha sweep at state/adjoint step sizes 0.25 (the
# default 0.5 violates the step bound of the frozen matched-Schur
# preconditioner at alpha = 0.1), so its counts are not comparable to C1's.
_add(ExperimentSpec(
    "c3_regularization_ccd3", "ccd3",
    fixed={k: v for k, v in _CCD3_BASE.items() if k != "alpha"}
    | {"discret_level": 5, "n_t": 256},
    axes={"alpha": [0.1, 0.01, 1e-3, 1e-4], "solver": list(ALL_SOLVERS)},
    solver_opts={**_CCD3_BUDGET_HARD,
                 "uzawa": {"max_iter": 4000, "state_step_size": 0.25,
                           "adjoint_step_size": 0.25}}))

# --- C4: constraint activity (vary the upper bound) -------------------------
# The manufactured family is box-parametric (u* = clip(w, lb, ub), exact
# active measures from the plane geometry), so varying u_b stays an exact
# benchmark; lb = -1 is held fixed.
_add(ExperimentSpec(
    "c4_constraint_activity_ccd3", "ccd3",
    fixed={k: v for k, v in _CCD3_BASE.items() if k != "upper_bound"}
    | {"discret_level": 5, "n_t": 256},
    axes={"upper_bound": [1.75, 1.5, 1.25, 1.0, 0.75, 0.5],
          "solver": list(ALL_SOLVERS)},
    solver_opts=_CCD3_BUDGET))

# --- C5: preconditioning on/off (ssn_exact, uzawa; traces) ------------------
# Small resolution: the unpreconditioned ssn_exact branch solves the
# space-time Newton system with MINRES to the floor.  The branches pair GMRES
# with the indefinite block-factorization preconditioner against MINRES with
# the identity (MINRES needs an SPD preconditioner, and unpreconditioned
# restarted GMRES stagnates), so the Krylov method changes with the
# preconditioner.
_add(ExperimentSpec(
    "c5_preconditioning_ccd3", "ccd3",
    fixed={**_CCD3_BASE, "discret_level": 4, "n_t": 64,
           "convergence_trace": True},
    axes={"solver": ["ssn_exact", "uzawa"], "precond": ["default", "none"]},
    exclude=[{"solver": "uzawa", "precond": "none"}],
    solver_opts={"ssn_exact": {"max_iter": 10}, "uzawa": {"max_iter": 300}}))

# --- C6: discretization error (tight-tolerance ssn; plots only) -------------
# Spatial rate: a small fixed time step keeps the O(tau) error below the P1
# spatial error.
_add(ExperimentSpec(
    "c6_discretization_error_ccd3", "ccd3",
    fixed={**_CCD3_BASE, "n_t": 2048},
    axes={"discret_level": [2, 3, 4, 5], "solver": ["ssn"]},
    solver_opts=_CCD3_SSN_TIGHT))
# Temporal rate: the spatial mesh is fixed fine and only time is refined.
_add(ExperimentSpec(
    "c6_temporal_error_ccd3", "ccd3",
    fixed={**_CCD3_BASE, "discret_level": 6},
    axes={"n_t": [16, 32, 64, 128, 256], "solver": ["ssn"]},
    solver_opts=_CCD3_SSN_TIGHT))


def all_exp_ids() -> list[str]:
    return list(CATALOG.keys())
