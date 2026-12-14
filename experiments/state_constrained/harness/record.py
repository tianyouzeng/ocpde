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
    # problem ("state_bound" = SCD2's scalar box half-width; blank for
    # SCD1's constant-zero lower bound)
    "problem_name", "backend", "discret_level", "n_dof_state", "n_dof_control",
    "n_t", "dim", "t_final", "alpha", "state_bound", "h", "tau",
    # solver config (outer pair = tol_value/atol, gating the test tol_kind
    # names; inner pair = inner_*)
    "solver_name", "pde_family", "max_iter", "tol_kind", "tol_value", "atol",
    "stop_criterion", "kkt_residual_mode", "subproblem_solver",
    "inner_rtol", "inner_atol", "inner_max_iter",
    "eps_fixed", "warm_path", "start_mode", "eps_target",
    "gmres_sigma", "prox_param", "sigma_rule", "beta_rule",
    # timing (windows of experiments.common.timing; t_solve_net_s =
    # t_wiring_s + t_solve_s - t_kkt_s - t_tune_s - t_trace_s with t_solve_s =
    # t_ctor_s + solve(); t_mg_hierarchy_s is part of t_wiring_s)
    *TIMING_COLUMNS,
    # eps* calibration inner Newton steps, outside every iteration count
    "n_calib_inner",
    # counts (the work columns are those of experiments.common.counts:
    # "n_iter" = eps/sigma stages or ADMM outer iterations; "inner_iter_*" =
    # SSN Newton steps (my/lav/alm) or CG iterations (admm); "n_pde_solves" =
    # admm's exact solves, its inner CG's closing ones included;
    # "n_pde_solves_stop" = those booked to t_kkt_s)
    "n_iter", "inner_iter_total", "inner_iter_max", "inner_iter_avg",
    "n_pde_solves", "n_stage_failures",
    "lin_iter", "n_vcycles", "n_pde_solves_stop",
    # path finals
    "eps_final", "sigma_final", "beta_final",
    # convergence (phi_final = the discrete objective, physically scaled for
    # both problems, so J_h = phi_final)
    "converged", "stop_reason", "kkt_converged", "phi_final", "J_h",
    # kkt (the common six-block state-box metric at the reported iterate) and
    # "feas_violation", the max pointwise violation of the state box
    "kkt_abs", "kkt_rel", "kkt_rel_y", "kkt_rel_p", "kkt_rel_c",
    "kkt_rel_feas", "kkt_rel_comp", "kkt_rel_dual", "feas_violation",
    # the splitting drivers' own primal-dual pair at the reported iterate,
    # both W-metric quotients (alm/admm; blank for my/lav)
    "primal_rel_final", "dual_rel_final",
    # SCD2 diagnostics
    "rel_dist_yd", "u_norm_W",
    # SCD1 multiplier-measure diagnostics (exact: density 1 on Omega_R, line
    # mass 31 alpha / (75 pi) on Gamma, total 1/2 + 31 alpha / (75 pi))
    "mu_density_omega_r", "mu_mass_gamma", "mu_mass_total",
    # errors (abs + rel) for y, u, p against the solution of the continuous
    # problem (SCD1 only; both forms carry the finite-element error):
    # L2 / H1 / Linf of the coefficient vectors against its nodal interpolant,
    # and err_*_L2cont_*, the P1 function against the analytic fields in
    # L2(Omega) -- the distance to the continuous optimum, which the report
    # tabulates except in s4 (the interpolant-based L2 omits the interpolation
    # error).
    "err_y_L2_abs", "err_y_L2_rel", "err_y_H1_abs", "err_y_H1_rel",
    "err_y_Linf_abs", "err_y_Linf_rel",
    "err_u_L2_abs", "err_u_L2_rel", "err_u_H1_abs", "err_u_H1_rel",
    "err_u_Linf_abs", "err_u_Linf_rel",
    "err_p_L2_abs", "err_p_L2_rel", "err_p_H1_abs", "err_p_H1_rel",
    "err_p_Linf_abs", "err_p_Linf_rel",
    "err_y_L2cont_abs", "err_y_L2cont_rel",
    "err_u_L2cont_abs", "err_u_L2cont_rel",
    "err_p_L2cont_abs", "err_p_L2cont_rel",
    # the same L2 / H1 / Linf norms against the optimum of the run's own
    # discrete problem, solved to round-off (SCD1 runs with
    # discrete_reference, i.e. the fixed-mesh s4 eps study; blank otherwise):
    # regularization + solver error, no discretization error
    "err_y_L2disc_abs", "err_y_L2disc_rel", "err_y_H1disc_abs",
    "err_y_H1disc_rel", "err_y_Linfdisc_abs", "err_y_Linfdisc_rel",
    "err_u_L2disc_abs", "err_u_L2disc_rel", "err_u_H1disc_abs",
    "err_u_H1disc_rel", "err_u_Linfdisc_abs", "err_u_Linfdisc_rel",
    "err_p_L2disc_abs", "err_p_L2disc_rel", "err_p_H1disc_abs",
    "err_p_H1disc_rel", "err_p_Linfdisc_abs", "err_p_Linfdisc_rel",
]


def config_hash(run_cfg: dict[str, Any]) -> str:
    """Return the hash naming ``run_cfg``'s result file."""
    return config.config_hash(run_cfg, ALL_OPT_KEYS, relevant_opt_keys)


def collect_opts(run_cfg: dict[str, Any]) -> dict[str, Any]:
    """Merge ``solver_opts`` with the option keys ``run_cfg`` sets as sweep axes."""
    return config.collect_opts(run_cfg, ALL_OPT_KEYS)
