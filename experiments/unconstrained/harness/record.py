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
    # problem (J_star: reference optimal objective, semilinear UCD3 only)
    "problem_name", "backend", "discret_level", "n_dof_state", "n_dof_control",
    "n_t", "dim", "t_final", "alpha", "use_lumped_mass", "J_star",
    # solver config ("inexactness_sigma" to "linear_max_iter" are newton's:
    # "linear_solver" is the requested inner solver, "linear_solver_resolved"
    # the one in use after the "auto" certification)
    "solver_name", "max_iter", "tol_kind", "tol_value", "precond",
    "stepsize_rule", "inner_product", "memory", "formula", "restart",
    "inexactness_sigma", "linear_solver", "linear_solver_resolved",
    "linear_max_iter", "armijo_rho_init",
    # timing (windows of experiments.common.timing; t_solve_net_s =
    # t_wiring_s + t_solve_s - t_kkt_s - t_tune_s - t_trace_s with t_solve_s =
    # t_ctor_s + solve(); t_mg_hierarchy_s is part of t_wiring_s)
    *TIMING_COLUMNS,
    # counts (the work columns are those of experiments.common.counts; the
    # state / adjoint / phi / gradient counts are those of cg, gd, ncg, lbfgs)
    "n_iter", "n_pde_solves", "n_state_solves", "n_adjoint_solves",
    "n_phi_evals", "n_grad_evals", "lin_iter", "inner_iter_total",
    "inner_iter_max", "inner_iter_avg", "n_vcycles", "n_pde_solves_stop",
    # convergence (the solver's own status; kkt_converged = the post-hoc KKT
    # test at the run's tolerances; J_h = the physically scaled objective,
    # J_gap = |J_h - J_star| where a reference objective exists)
    "converged", "stop_reason", "kkt_converged", "phi_final", "J_h", "J_gap",
    # kkt (relative KKT metric: the linear or the Hilbert criterion by PDE type)
    "kkt_abs", "kkt_rel",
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
