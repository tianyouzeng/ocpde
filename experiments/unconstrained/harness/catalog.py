"""The e1--e6 experiments, declared as typed specs (one per problem).

Each :class:`ExperimentSpec` is the cartesian-product recipe consumed by the
generic sweep engine: ``fixed`` parameters, swept ``axes``, ``exclude``d
combinations, and per-solver ``solver_opts`` overrides.

The six families (elliptic = UCD1, parabolic = UCD2, semilinear
parabolic = UCD3):

* **e1** method comparison    -- all solvers on a fixed problem, convergence traces.
* **e2** mesh independence    -- iterations vs ``h = 2^-L``; the parabolic
  problems additionally get a temporal complement (``e2_time_independence_*``):
  iterations vs ``tau = T/n_t`` at a fixed spatial mesh.
* **e3** regularization       -- iterations / time vs ``alpha``.
* **e4** preconditioning      -- preconditioner on/off (traces): MINRES's block
  preconditioner (linear), Newton's inner-MINRES block preconditioner (semilinear).
* **e5** line-search step-size -- step-size rules x {gd, ncg, lbfgs}.
* **e6** discretization error -- error vs ``h`` (+ ``tau`` for the parabolic ones).

The semilinear specs replace the two linear-only solvers (minres / cg) with
``newton`` and reuse the experiment ids with a ``_semilinear`` stem.
"""

from __future__ import annotations

from typing import Any

from experiments.common.sweep import ExperimentSpec

ALL_SOLVERS = ["minres", "cg", "gd", "ncg", "lbfgs"]
NL_SOLVERS = ["newton", "gd", "ncg", "lbfgs"]


# Iteration caps of the line-search methods.  A run that reaches its cap is
# reported as not converged.
_LS_BUDGET = {"gd": {"max_iter": 20000}, "ncg": {"max_iter": 2000},
              "lbfgs": {"max_iter": 1000}}
_LS_BUDGET_PARABOLIC = {"gd": {"max_iter": 2000}, "ncg": {"max_iter": 600},
                        "lbfgs": {"max_iter": 300}}
# Semilinear e1/e2/e3 options.
_NL_HEADLINE_OPTS = {"gd": {"max_iter": 2000},
                     "ncg": {"max_iter": 600},
                     "lbfgs": {"max_iter": 300, "stepsize_rule": "armijo"}}

CATALOG: dict[str, ExperimentSpec] = {}


def _add(spec: ExperimentSpec) -> None:
    CATALOG[spec.exp_id] = spec


# --- smoke: fast correctness check (used by the tests) ---------------------
_add(ExperimentSpec(
    "smoke", "ucd1",
    fixed={"discret_level": 4, "alpha": 1e-2, "use_lumped_mass": True},
    axes={"solver": list(ALL_SOLVERS)},
    solver_opts={"gd": {"max_iter": 5000}}))

# --- e1: method comparison (with convergence traces) -----------------------
_add(ExperimentSpec(
    "e1_method_comparison_elliptic", "ucd1",
    fixed={"discret_level": 7, "alpha": 1e-3, "use_lumped_mass": True,
           "convergence_trace": True},
    axes={"solver": list(ALL_SOLVERS)}, solver_opts=_LS_BUDGET))
_add(ExperimentSpec(
    "e1_method_comparison_parabolic", "ucd2",
    fixed={"discret_level": 5, "n_t": 512, "alpha": 0.05, "use_lumped_mass": True,
           "convergence_trace": True},
    axes={"solver": list(ALL_SOLVERS)}, solver_opts=_LS_BUDGET_PARABOLIC))

# --- e2: mesh independence -------------------------------------------------
_add(ExperimentSpec(
    "e2_mesh_independence_elliptic", "ucd1",
    fixed={"alpha": 1e-3, "use_lumped_mass": True},
    axes={"discret_level": [4, 5, 6, 7], "solver": list(ALL_SOLVERS)},
    solver_opts=_LS_BUDGET))
_add(ExperimentSpec(
    "e2_mesh_independence_parabolic", "ucd2",
    fixed={"alpha": 0.05, "n_t": 32, "use_lumped_mass": True},
    axes={"discret_level": [3, 4, 5, 6], "solver": list(ALL_SOLVERS)},
    solver_opts=_LS_BUDGET_PARABOLIC))
# Temporal complement of e2: only n_t is refined, the setting of
# control_constrained's c2_time_independence_ccd2, so the two compare.
_add(ExperimentSpec(
    "e2_time_independence_parabolic", "ucd2",
    fixed={"alpha": 0.05, "discret_level": 5, "use_lumped_mass": True},
    axes={"n_t": [64, 128, 256, 512, 1024], "solver": list(ALL_SOLVERS)},
    solver_opts=_LS_BUDGET_PARABOLIC))

# --- e3: regularization robustness -----------------------------------------
_add(ExperimentSpec(
    "e3_regularization_elliptic", "ucd1",
    fixed={"discret_level": 7, "use_lumped_mass": True},
    axes={"alpha": [0.1, 0.01, 1e-3, 1e-4, 1e-5, 1e-6],
          "solver": list(ALL_SOLVERS)},
    solver_opts=_LS_BUDGET))
_add(ExperimentSpec(
    "e3_regularization_parabolic", "ucd2",
    fixed={"discret_level": 5, "n_t": 512, "use_lumped_mass": True},
    axes={"alpha": [0.1, 0.01, 1e-3, 1e-4], "solver": list(ALL_SOLVERS)},
    solver_opts=_LS_BUDGET_PARABOLIC))

# --- e4: preconditioning on/off (MINRES; traces) ---------------------------
# The budgets let the identity arm converge too, so the contrast is a ratio of
# converged costs.  The elliptic problem runs at the resolution of
# control_constrained's c5_preconditioning.
_add(ExperimentSpec(
    "e4_preconditioning_elliptic", "ucd1",
    fixed={"discret_level": 5, "alpha": 1e-3, "use_lumped_mass": True,
           "convergence_trace": True},
    axes={"solver": ["minres"], "precond": ["default", "none"]},
    solver_opts={"minres": {"max_iter": 2000}}))
# The resolution of the semilinear e4 and of control_constrained's
# c5_preconditioning_ccd2 and c5_preconditioning_ccd3, so the contrasts compare.
_add(ExperimentSpec(
    "e4_preconditioning_parabolic", "ucd2",
    fixed={"discret_level": 4, "n_t": 64, "alpha": 0.05, "use_lumped_mass": True,
           "convergence_trace": True},
    axes={"solver": ["minres"], "precond": ["default", "none"]},
    solver_opts={"minres": {"max_iter": 2000}}))

# --- e5: line-search step-size comparison ----------------------------------
# The report draws one figure per method with a curve per rule.  A BB step is
# accepted without a descent test, so ncg and lbfgs run Armijo and strong Wolfe
# only.
_E5_AXES = {"solver": ["gd", "ncg", "lbfgs"],
            "stepsize_rule": ["armijo", "wolfe", "bb1", "bb2"]}
_E5_EXCLUDE = [{"solver": "ncg", "stepsize_rule": ["bb1", "bb2"]},
               {"solver": "lbfgs", "stepsize_rule": ["bb1", "bb2"]}]
# gd (and the parabolic ncg) are capped below their e1/e3 budgets: all rules share
# one axis per figure, and a slowly converging rule would stretch it.
_add(ExperimentSpec(
    "e5_linesearch_elliptic", "ucd1",
    fixed={"discret_level": 7, "alpha": 1e-3, "use_lumped_mass": True,
           "convergence_trace": True},
    axes=dict(_E5_AXES), exclude=list(_E5_EXCLUDE),
    solver_opts={"gd": {"max_iter": 1000}}))
_add(ExperimentSpec(
    "e5_linesearch_parabolic", "ucd2",
    fixed={"discret_level": 5, "n_t": 512, "alpha": 0.05, "use_lumped_mass": True,
           "convergence_trace": True},
    axes=dict(_E5_AXES), exclude=list(_E5_EXCLUDE),
    solver_opts={"gd": {"max_iter": 1000}, "ncg": {"max_iter": 300}}))

# --- e6: discretization error (CG driven to convergence; plots + table) ----
# CG on the reduced Hessian with direct CHOLMOD solves drives every run to a
# solver error far below the discretization error.
_add(ExperimentSpec(
    "e6_discretization_error_elliptic", "ucd1",
    fixed={"alpha": 1e-2, "use_lumped_mass": True},
    axes={"discret_level": [4, 5, 6, 7, 8], "solver": ["cg"]}))
# Fix the time step small (n_t large) and refine space only, so the O(tau)
# backward-Euler floor stays below the P1 O(h^2) spatial error.
_add(ExperimentSpec(
    "e6_discretization_error_parabolic", "ucd2",
    fixed={"alpha": 0.05, "n_t": 4096, "use_lumped_mass": True},
    axes={"discret_level": [2, 3, 4, 5], "solver": ["cg"]}))
# Fix space fine, refine time only: isolates the backward-Euler O(tau) rate.
_add(ExperimentSpec(
    "e6_temporal_error_parabolic", "ucd2",
    fixed={"alpha": 0.05, "discret_level": 6, "use_lumped_mass": True},
    axes={"n_t": [8, 16, 32, 64, 128, 256], "solver": ["cg"]}))


# ---------------------------------------------------------------------------
# Semilinear parabolic (UCD3): the same experiment families with the solvers
# newton, gd, ncg and lbfgs, at alpha = 1e-4, where the reference optimum J* is
# known.  There is no semilinear smoke spec.
# ---------------------------------------------------------------------------

# --- e1: method comparison (with convergence traces) -----------------------
_add(ExperimentSpec(
    "e1_method_comparison_semilinear", "ucd3",
    fixed={"discret_level": 6, "n_t": 256, "alpha": 1e-4,
           "convergence_trace": True},
    axes={"solver": list(NL_SOLVERS)}, solver_opts=_NL_HEADLINE_OPTS))

# --- e2: mesh independence -------------------------------------------------
_add(ExperimentSpec(
    "e2_mesh_independence_semilinear", "ucd3",
    fixed={"alpha": 1e-4, "n_t": 256},
    axes={"discret_level": [3, 4, 5, 6], "solver": list(NL_SOLVERS)},
    solver_opts=_NL_HEADLINE_OPTS))
# Temporal complement of e2, the setting of control_constrained's
# c2_time_independence_ccd3, so the two compare.
_add(ExperimentSpec(
    "e2_time_independence_semilinear", "ucd3",
    fixed={"alpha": 1e-4, "discret_level": 6},
    axes={"n_t": [32, 64, 128, 256, 512], "solver": list(NL_SOLVERS)},
    solver_opts=_NL_HEADLINE_OPTS))

# --- e3: regularization robustness -----------------------------------------
# The manufactured solution is exact for every alpha (y* and u* do not depend
# on it).
_add(ExperimentSpec(
    "e3_regularization_semilinear", "ucd3",
    fixed={"discret_level": 6, "n_t": 256},
    axes={"alpha": [1e-2, 1e-3, 1e-4, 1e-5], "solver": list(NL_SOLVERS)},
    solver_opts=_NL_HEADLINE_OPTS))

# --- e4: preconditioning on/off (Newton's inner MINRES; traces) ------------
# ``precond="none"`` replaces Newton's block preconditioner by the identity.
# ``linear_max_iter`` is raised so both arms solve every inner MINRES system to
# the forcing tolerance.
_add(ExperimentSpec(
    "e4_preconditioning_semilinear", "ucd3",
    fixed={"discret_level": 4, "n_t": 64, "alpha": 1e-4,
           "convergence_trace": True},
    axes={"solver": ["newton"], "precond": ["default", "none"]},
    solver_opts={"newton": {"max_iter": 8, "linear_max_iter": 20000}}))

# --- e5: line-search step-size comparison ----------------------------------
_add(ExperimentSpec(
    "e5_linesearch_semilinear", "ucd3",
    fixed={"discret_level": 6, "n_t": 256, "alpha": 1e-4,
           "convergence_trace": True},
    axes=dict(_E5_AXES), exclude=list(_E5_EXCLUDE),
    # The caps of the linear e5 keep the shared axis readable.
    solver_opts={"gd": {"max_iter": 1000},
                 "ncg": {"max_iter": 300, "armijo_rho_init": 1000}}))

# --- e6: discretization error (Newton driven to convergence) ---------------
# CG needs a linear PDE, so Newton at a tightened Hilbert-KKT tolerance drives
# these runs.
_NEWTON_TIGHT = {"newton": {"rtol": 1e-8, "atol": 1e-11}}
# Fix the time step small (n_t large) and refine space only, so the O(tau)
# IMEX floor stays below the P1 O(h^2) spatial error.
_add(ExperimentSpec(
    "e6_discretization_error_semilinear", "ucd3",
    fixed={"alpha": 1e-4, "n_t": 2048},
    axes={"discret_level": [2, 3, 4, 5], "solver": ["newton"]},
    solver_opts=_NEWTON_TIGHT))
# Fix space fine, refine time only: isolates the IMEX O(tau) rate.
_add(ExperimentSpec(
    "e6_temporal_error_semilinear", "ucd3",
    fixed={"alpha": 1e-4, "discret_level": 6},
    axes={"n_t": [8, 16, 32, 64, 128, 256], "solver": ["newton"]},
    solver_opts=_NEWTON_TIGHT))


def all_exp_ids() -> list[str]:
    return list(CATALOG.keys())
