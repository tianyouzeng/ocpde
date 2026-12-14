"""The s1--s10 experiments, declared as typed specs.

Each :class:`ExperimentSpec` is the cartesian-product recipe consumed by the
generic sweep engine: ``fixed`` parameters, swept ``axes``, and per-solver
``solver_opts`` overrides.  The families:

* **s1** method comparison -- all four drivers on the headline grids; the
  my/lav rows measure the cost of reaching the KKT gate at ``eps*``, the eps
  that reaches it, under two start modes (``start_mode`` axis: ``"cold"``, a
  single stage at ``eps*`` from zero, and ``"warm"``, one preliminary stage
  at 1e-2 then directly ``eps*``), the alm/admm rows the adaptive sigma/beta
  cost.  ``eps*`` itself is calibrated per run by one continuation whose cost
  is reported separately (``t_calib_s``), so both start modes are compared at
  the same eps.  ``start_mode`` is not an alm/admm option, so their two
  combinations collapse to one run each.  Traced (``convergence_trace``):
  my/lav per inner SSN step over the eps-path, alm/admm per outer iteration.
* **s2** mesh/time independence -- alm/admm outer iterations vs. ``h``
  (and vs. ``tau`` for SCD2), each driver stopped on its own relative
  primal--dual residual (``stop_criterion="residual"``, the pair of
  :mod:`..metrics.diagnostics`) instead of the KKT gate, whose feasibility
  block is a sup norm; the relative KKT residual is still traced per outer
  iteration and recorded at the stop.  admm runs a fixed ``beta`` and alm its
  adaptive ``sigma`` (see ``_S2_PENALTY``).  Traced per outer iteration, so
  the report shows the whole residual history per resolution.
* **s3** eps vs. resolution -- my/lav ``eps_final`` on the same grids.
* **s4** regularization error -- my/lav at fixed eps (``stop_criterion="path"``,
  every stage run to the inner tolerance) vs. eps on one fixed mesh:
  SCD1's field errors against the optimum of that mesh's discrete problem
  (so only the regularization error is left), and the relative KKT residual,
  which is all SCD2 can report (no analytic solution).
* **s5** eps vs. alpha -- my/lav ``eps_final`` on the alpha-parametric
  SCD1.
* **s6** discretization error -- alm as reference solver, errors vs. ``h``.
* **s7** multiplier structure -- all four drivers at one alpha, level and
  profile cut (my/lav at a fixed eps), feeding the report-side figure that
  redraws each measured multiplier on a finer display mesh.
* **s8** constraint activity -- all four drivers vs. SCD2's bound.
* **s9** continuation ablation -- my/lav fixed-eps cold vs. warm-path.
* **s10** penalty sensitivity -- alm/admm at a fixed outer budget with the
  stop disabled (``rtol = 0``: the KKT gate is still evaluated every outer
  iteration, feeding the trace and the terminal record, but can never fire),
  swept over the penalty -- alm's ``sigma`` and admm's ``beta``, each grid
  bracketing the value the adaptive rule reaches, plus the adaptive rule
  itself as a reference row.  The measured quantity is the accuracy at equal
  outer work: terminal field errors (SCD1), relative KKT residual, and
  the drivers' own primal--dual pair.

Every SCD1 run discretizes the continuous problem (the P1 loads of its
``f`` and ``y_d``, see :mod:`..problems.scd1`), so its error columns are
distances to the solution of the *continuous* problem and include the
finite-element error -- except s4's, which also measures against the discrete
optimum -- while its relative KKT residual is the discrete one.
"""

from __future__ import annotations

from typing import Any

from experiments.common.sweep import ExperimentSpec

ALL_SOLVERS = ["my", "lav", "alm", "admm"]


# Per-problem solver_opts fragments.
_SC2_OPTS = {"alm": {"gmres_sigma": 1e-10}}
_GLW_OPTS = {
    "my": {"eps_path": (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7),
           "gmres_sigma": 1e-9},
    "lav": {"inner_max_iter": 40},
}
# Fixed-eps runs at small eps need a larger cold-start Newton budget.
_FIXED_EPS_OPTS = {"my": {"inner_max_iter": 200}, "lav": {"inner_max_iter": 100}}
_S4_GLW_OPTS = {
    **_GLW_OPTS,
    "my": {**_GLW_OPTS["my"], **_FIXED_EPS_OPTS["my"]},
    "lav": {**_GLW_OPTS["lav"], **_FIXED_EPS_OPTS["lav"]},
}
# s1 start-mode runs: the same enlarged budget on both start modes, so a cold
# stage is never capped where its warm counterpart is not.
_S1_COLD_BUDGET = {"inner_max_iter": 100}
_S1_SC2_OPTS = {**_SC2_OPTS,
                "my": dict(_S1_COLD_BUDGET), "lav": dict(_S1_COLD_BUDGET)}
_S1_GLW_OPTS = {**_GLW_OPTS,
                "my": {**_GLW_OPTS["my"], **_S1_COLD_BUDGET},
                "lav": {**_GLW_OPTS["lav"], **_S1_COLD_BUDGET}}
_START_MODES = ["cold", "warm"]

CATALOG: dict[str, ExperimentSpec] = {}


def _add(spec: ExperimentSpec) -> None:
    CATALOG[spec.exp_id] = spec


def all_exp_ids() -> list[str]:
    return list(CATALOG.keys())


# --- smoke (wiring test; small elliptic grid) -------------------------------
# _add(ExperimentSpec(
#     "smoke", "scd1",
#     fixed={"discret_level": 4, "alpha": 0.01},
#     axes={"solver": list(ALL_SOLVERS)}, solver_opts=_SC2_OPTS))

# --- s1: method comparison (with convergence traces) ------------------------
_add(ExperimentSpec(
    "s1_method_comparison_scd1", "scd1",
    fixed={"discret_level": 7, "alpha": 0.01, "convergence_trace": True},
    axes={"solver": list(ALL_SOLVERS), "start_mode": list(_START_MODES)},
    solver_opts=_S1_SC2_OPTS))
_add(ExperimentSpec(
    "s1_method_comparison_scd2", "scd2",
    fixed={"discret_level": 5, "n_t": 128, "state_bound": 2.0,
           "convergence_trace": True},
    axes={"solver": list(ALL_SOLVERS), "start_mode": list(_START_MODES)},
    solver_opts=_S1_GLW_OPTS))

# --- s2: mesh / time independence (alm + admm outer counts) -----------------
# admm runs a fixed beta and alm its adaptive sigma rule: ADMM converges at any
# fixed bounded beta, so pinning it leaves the resolution as the one thing
# varying along a sweep (beta also scales admm's dual residual); ALM's
# convergence rests on driving sigma up.
_S2_PENALTY = {
    "scd1": {"beta_rule": 64.0},
    "scd2": {"beta_rule": 4.0},
}
# Each driver stops on its own relative primal-dual residual at the common
# rtol; neither penalty rule reads the KKT gate, so the iterates are those of a
# KKT-gated run and only the exit moves.
_S2_STOP = {"stop_criterion": "residual"}
_add(ExperimentSpec(
    "s2_mesh_independence_scd1", "scd1",
    fixed={"alpha": 1e-2, "convergence_trace": True,
           **_S2_PENALTY["scd1"], **_S2_STOP},
    axes={"discret_level": [4, 5, 6, 7, 8], "solver": ["alm", "admm"]},
    solver_opts=_SC2_OPTS))
_add(ExperimentSpec(
    "s2_mesh_independence_scd2", "scd2",
    fixed={"n_t": 64, "state_bound": 2.0, "convergence_trace": True,
           **_S2_PENALTY["scd2"], **_S2_STOP},
    axes={"discret_level": [2, 3, 4, 5], "solver": ["alm", "admm"]},
    solver_opts=_GLW_OPTS))
_add(ExperimentSpec(
    "s2_time_independence_scd2", "scd2",
    fixed={"discret_level": 4, "state_bound": 2.0, "convergence_trace": True,
           **_S2_PENALTY["scd2"], **_S2_STOP},
    axes={"n_t": [32, 64, 128, 256], "solver": ["alm", "admm"]},
    solver_opts=_GLW_OPTS))

# --- s3: eps vs. resolution (my + lav eps_final) ----------------------------
_add(ExperimentSpec(
    "s3_eps_vs_h_scd1", "scd1",
    fixed={"alpha": 0.01},
    axes={"discret_level": [3, 4, 5, 6, 7], "solver": ["my", "lav"]}))
_add(ExperimentSpec(
    "s3_eps_vs_h_scd2", "scd2",
    fixed={"n_t": 128, "state_bound": 2.0},
    axes={"discret_level": [2, 3, 4, 5], "solver": ["my", "lav"]},
    solver_opts=_GLW_OPTS))
_add(ExperimentSpec(
    "s3_eps_vs_tau_scd2", "scd2",
    fixed={"discret_level": 4, "state_bound": 2.0},
    axes={"n_t": [32, 64, 128, 256], "solver": ["my", "lav"]},
    solver_opts=_GLW_OPTS))

# --- s4: regularization error (fixed eps via warm continuation) -------------
# The error-vs-eps curve measures the eps-solution, which the decade
# continuation ending at eps_fixed computes (a cold single stage at small eps
# can break down; that is the s9 ablation's subject).
# SCD1 runs on a fine mesh so that the fixed-mesh regime, where the
# Moreau--Yosida control/adjoint error turns first order once alpha * eps
# falls below a fixed fraction of h^4, lies below the eps axis.  Its errors are
# measured against the optimum of the same discrete problem
# (``discrete_reference``, the err_*disc_* columns), the limit of the
# eps-solutions on that mesh, so the finite-element error drops out.
# Both drivers solve every Newton system by sparse LU (linear_solver="direct"):
# at this resolution small-eps Lavrentiev steps exhaust MINRES with the
# Chebyshev-GMG factor.
_S4_EPS = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9]
_S4_SC2_OPTS = {name: {**opts, "linear_solver": "direct"}
                for name, opts in _FIXED_EPS_OPTS.items()}
_add(ExperimentSpec(
    "s4_regularization_error_scd1", "scd1",
    fixed={"discret_level": 9, "alpha": 0.01, "stop_criterion": "path",
           "warm_path": True, "discrete_reference": True},
    axes={"eps_fixed": list(_S4_EPS), "solver": ["my", "lav"]},
    solver_opts=_S4_SC2_OPTS))
# SCD2 has no analytic solution, so its s4 reports the relative KKT
# residual alone.  Its eps axis stops at 1e-6: below that, my's stages leave
# the regime this problem configures them for (eps_path, gmres_sigma).
_add(ExperimentSpec(
    "s4_regularization_error_scd2", "scd2",
    fixed={"discret_level": 5, "n_t": 128, "state_bound": 2.0,
           "stop_criterion": "path", "warm_path": True},
    axes={"eps_fixed": [e for e in _S4_EPS if e >= 1e-6],
          "solver": ["my", "lav"]},
    solver_opts=_S4_GLW_OPTS))

# --- s5: eps vs. alpha (alpha-parametric SCD1) ------------------------------
_add(ExperimentSpec(
    "s5_eps_vs_alpha_scd1", "scd1",
    fixed={"discret_level": 6},
    axes={"alpha": [1.0, 1e-1, 1e-2, 1e-3, 1e-4], "solver": ["my", "lav"]}))

# --- s6: discretization error (alm reference) -------------------------------
# The reference solve is tightened so that the optimizer error stays below the
# finite-element error this sweep measures.
_add(ExperimentSpec(
    "s6_discretization_error_scd1", "scd1",
    fixed={"alpha": 0.01},
    axes={"discret_level": [3, 4, 5, 6, 7], "solver": ["alm"]},
    solver_opts={"alm": {"gmres_sigma": 1e-10, "rtol": 1e-8}}))

# --- s7: multiplier structure (one solve per driver, same alpha/level/cut) --
# The report-side figure redraws each measured multiplier, and the discrete
# optimum's, on a far finer display mesh, so all four must be read at the same
# alpha, level and profile cut.  my and lav are run at a fixed eps via the
# decade continuation: their multipliers spread the line part of nu over
# layers of width (alpha eps)^(1/4) and sqrt(eps), both thinner than the mesh
# size at that eps, while alm and admm stop at the common gate.
_S7_FIXED_EPS = {"stop_criterion": "path", "eps_fixed": 1e-9, "warm_path": True}
_add(ExperimentSpec(
    "s7_multiplier_scd1", "scd1",
    fixed={"discret_level": 7, "alpha": 0.01},
    axes={"solver": list(ALL_SOLVERS)},
    solver_opts={**_SC2_OPTS,
                 "my": {**_FIXED_EPS_OPTS["my"], **_S7_FIXED_EPS},
                 "lav": {**_FIXED_EPS_OPTS["lav"], **_S7_FIXED_EPS}}))

# --- s8: constraint activity (SCD2 bound sweep) -----------------------------
_add(ExperimentSpec(
    "s8_constraint_activity_scd2", "scd2",
    fixed={"discret_level": 4, "n_t": 128},
    axes={"state_bound": [1.5, 2.0, 2.5, 3.0], "solver": list(ALL_SOLVERS)},
    solver_opts=_GLW_OPTS))

# --- s9: continuation ablation (cold vs. warm-path fixed eps) ---------------
_add(ExperimentSpec(
    "s9_continuation_ablation_scd1", "scd1",
    fixed={"discret_level": 7, "alpha": 0.01, "stop_criterion": "path"},
    axes={"eps_fixed": [1e-4, 1e-6, 1e-8], "warm_path": [False, True],
          "solver": ["my", "lav"]},
    solver_opts=_FIXED_EPS_OPTS))

# --- s10: penalty sensitivity at a fixed outer budget (alm + admm) ----------
# Both penalty axes appear in one spec; each solver hashes only its own key
# (sigma_rule for alm, beta_rule for admm), so the cartesian product
# de-duplicates to |sigmas| + |betas| runs per problem.  rtol = 0 disables the
# outer stop -- every run spends exactly its per-solver max_iter outer
# iterations (converged is False by construction; the non-finite guards still
# abort a blown-up run) -- and stop_criterion stays "kkt" so the gate's
# evaluation keeps feeding the per-iteration trace.  The budgets are the outer
# counts the adaptive penalties need to certify the common gate on each
# problem, and the grids bracket the values the adaptive rules reach.
_S10_SIGMAS = [1.0, 1e1, 1e2, 1e3, 1e4, 1e5, "adaptive"]
_S10_BETAS = [0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0, "adaptive"]
_add(ExperimentSpec(
    "s10_penalty_sensitivity_scd1", "scd1",
    fixed={"discret_level": 7, "alpha": 1e-2, "convergence_trace": True},
    axes={"solver": ["alm", "admm"], "sigma_rule": list(_S10_SIGMAS),
          "beta_rule": list(_S10_BETAS)},
    solver_opts={"alm": {**_SC2_OPTS["alm"], "rtol": 0.0, "max_iter": 15},
                 "admm": {"rtol": 0.0, "max_iter": 300}}))
_add(ExperimentSpec(
    "s10_penalty_sensitivity_scd2", "scd2",
    fixed={"discret_level": 5, "n_t": 128, "state_bound": 2.0,
           "convergence_trace": True},
    axes={"solver": ["alm", "admm"], "sigma_rule": list(_S10_SIGMAS),
          "beta_rule": list(_S10_BETAS)},
    solver_opts={"alm": {"rtol": 0.0, "max_iter": 10},
                 "admm": {"rtol": 0.0, "max_iter": 50}}))
