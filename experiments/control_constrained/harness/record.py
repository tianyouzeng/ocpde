"""The CSV record schema and the run-config helpers of this suite.

``config_hash`` and ``collect_opts`` are those of :mod:`experiments.common.config`
with the option keys of :mod:`..solvers.specs`.
"""

from __future__ import annotations

from typing import Any

from experiments.common import config
from experiments.common.timing import TIMING_COLUMNS

from ..solvers.specs import ALL_OPT_KEYS, relevant_opt_keys

CSV_COLUMNS = [
    # provenance
    "run_id", "exp_id", "config_hash", "git_sha", "hostname", "start_ts_iso",
    "python_version", "numpy_version", "scipy_version", "dolfinx_version",
    "petsc4py_version", "omp_num_threads", "blas_num_threads", "n_workers",
    "load_avg_1m",
    # problem ("J_star" = reference objective; semilinear CCD3 only)
    "problem_name", "backend", "discret_level", "n_dof_state", "n_dof_control",
    "n_t", "dim", "t_final", "alpha", "lower_bound", "upper_bound",
    "use_lumped_mass", "J_star", "active_frac_exact", "active_frac_exact_lower",
    "active_frac_exact_upper",
    # solver config ("pde_family" / "time_scheme" = the family's PDE wiring and
    # time scheme, CCD3's IMEX; blank where not applicable)
    "solver_name", "max_iter", "tol_kind", "tol_value", "stop_criterion",
    "precond", "prox_param", "beta_rule", "stepsize_mode", "control_step_size",
    "adjoint_step_size", "inner_product", "subproblem_solver",
    "pde_family", "time_scheme",
    # timing (windows of experiments.common.timing; t_solve_net_s =
    # t_wiring_s + t_solve_s - t_kkt_s - t_tune_s - t_trace_s with t_solve_s =
    # t_ctor_s + solve(); t_mg_hierarchy_s is part of t_wiring_s)
    *TIMING_COLUMNS,
    # counts (the work columns are those of experiments.common.counts;
    # "linear_solver_resolved" = SSN's post-resolution Krylov method;
    # "n_inner_failures" = ADMM u-subproblems that missed their certified
    # absolute target; "active_set_stable_iter" = SSN's first Newton step
    # whose active set never changes again, a diagnostic only; blank/0
    # elsewhere)
    "n_iter", "n_pde_solves", "inner_iter_total", "inner_iter_max",
    "inner_iter_avg", "linear_solver_resolved", "n_inner_failures",
    "active_set_stable_iter",
    "lin_iter", "n_vcycles", "n_pde_solves_stop",
    # convergence (the solver's own status; "kkt_converged" = the post-hoc KKT
    # test at the run's tolerances; "J_h" = the physically scaled objective,
    # "J_gap" = |J_h - J_star| where a reference objective exists)
    "converged", "stop_reason", "kkt_converged", "phi_final", "J_h", "J_gap",
    # kkt (common constrained metric)
    "kkt_abs", "kkt_rel",
    # constraint diagnostics at the reported control ("feas_violation" = the
    # max pointwise violation of the control box)
    "feas_violation", "active_frac_lower", "active_frac_upper",
    "active_frac_total",
    # errors (abs + rel) for y, u, p in L2 / H1 / Linf
    "err_y_L2_abs", "err_y_L2_rel", "err_y_H1_abs", "err_y_H1_rel",
    "err_y_Linf_abs", "err_y_Linf_rel",
    "err_u_L2_abs", "err_u_L2_rel", "err_u_H1_abs", "err_u_H1_rel",
    "err_u_Linf_abs", "err_u_Linf_rel",
    "err_p_L2_abs", "err_p_L2_rel", "err_p_H1_abs", "err_p_H1_rel",
    "err_p_Linf_abs", "err_p_Linf_rel",
]


def config_hash(run_cfg: dict[str, Any]) -> str:
    """Return the hash naming ``run_cfg``'s result file."""
    return config.config_hash(run_cfg, ALL_OPT_KEYS, relevant_opt_keys)


def collect_opts(run_cfg: dict[str, Any]) -> dict[str, Any]:
    """Merge ``solver_opts`` with the option keys ``run_cfg`` sets as sweep axes."""
    return config.collect_opts(run_cfg, ALL_OPT_KEYS)
