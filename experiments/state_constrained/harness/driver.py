"""The run driver of the state-constrained suite (:mod:`experiments.common.driver`).

A *run config* is a flat dict fully specifying one experiment point, e.g.::

    {"problem": "scd1", "discret_level": 7, "alpha": 1.0, "solver": "my",
     "solver_opts": {...}}

A my/lav ``start_mode`` run first calibrates ``eps*`` (``t_calib_s``, see
:mod:`..solvers.calibrate`).  The solution is read off
``solver.y_opt / u_opt / p_opt``, which all four drivers expose, and judged by
the state-box KKT metric of :mod:`..metrics.kkt`.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray

from experiments.common.driver import Run, SuiteDriver

from ..metrics import diagnostics
from ..metrics.kkt import measure_covector, state_kkt_result
from ..problems import build_case
from ..solvers.calibrate import needs_calibration, resolve_eps_target
from ..solvers.factory import build_solver
from ..solvers.recorder import StateConstrainedRecorder
from ..solvers.specs import family_of, merged_opts, solver_metadata
from .record import collect_opts, config_hash

# Per-block relative KKT residuals of the state-box metric.
_KKT_BLOCKS = ("kkt_rel_y", "kkt_rel_p", "kkt_rel_c", "kkt_rel_feas",
               "kkt_rel_comp", "kkt_rel_dual")


def _as_field(v: Optional[NDArray], n: int) -> NDArray:
    if v is None:
        return np.full(n, np.nan)
    return np.asarray(v, dtype=np.float64).reshape(-1)


def _feas_violation(y: NDArray, constraint: Any) -> float:
    """Return the max pointwise state-box violation (0 for a feasible state)."""
    lb = np.asarray(constraint.lower_bound, dtype=np.float64).reshape(-1)
    ub = np.asarray(constraint.upper_bound, dtype=np.float64).reshape(-1)
    viol = 0.0
    lo = np.isfinite(lb)
    if np.any(lo):
        viol = max(viol, float(np.max(lb[lo] - y[lo])))
    hi = np.isfinite(ub)
    if np.any(hi):
        viol = max(viol, float(np.max(y[hi] - ub[hi])))
    return max(viol, 0.0)


class StateConstrainedDriver(SuiteDriver):
    """The state-constrained suite's hooks."""

    config_hash = staticmethod(config_hash)
    collect_opts = staticmethod(collect_opts)
    build_case = staticmethod(build_case)
    family_of = staticmethod(family_of)

    def merged_opts(self, run: Run) -> dict[str, Any]:
        return merged_opts(run.name, run.opts)

    def calibrate(self, run: Run) -> float:
        run.extras["calib"] = None
        if not needs_calibration(run.merged):
            return 0.0
        calib = resolve_eps_target(run.name, run.problem, run.opts,
                                   penalty_weights=run.case.penalty_weights_arg(),
                                   complementarity_scale=run.case.alpha)
        run.opts = {**run.opts, "eps_target": calib["eps_target"]}
        run.merged = merged_opts(run.name, run.opts)
        run.extras["calib"] = calib
        return float(calib["t_calib_s"])

    def make_recorder(self, run: Run, trace: bool) -> StateConstrainedRecorder:
        run.extras["weights"] = run.case.resolved_weights(run.problem.pde)
        return StateConstrainedRecorder(
            run.name, run.problem, run.extras["weights"], trace=trace,
            trace_errors=run.case.trace_errors_fn,
            multigrid=run.case.spatial.built_multigrid)

    def build_solver(self, run: Run, recorder: StateConstrainedRecorder) -> Any:
        return build_solver(run.name, run.problem, run.opts,
                            penalty_weights=run.case.penalty_weights_arg(),
                            complementarity_scale=run.case.alpha,
                            callbacks=[recorder])

    def read_solution(self, run: Run, solver: Any,
                      sol: Any) -> tuple[NDArray, NDArray, NDArray]:
        return (_as_field(solver.y_opt, run.n_y), _as_field(solver.u_opt, run.n_u),
                _as_field(solver.p_opt, run.n_y))

    def kkt_metric(self, run: Run, y, u, p, rtol: float, atol: float) -> Any:
        return state_kkt_result(run.problem, y, u, p, run.extras["weights"],
                                rtol, atol, complementarity_scale=run.case.alpha)

    def kkt_columns(self, result: Any) -> dict[str, Any]:
        if result is None:
            return {key: float("inf") for key in _KKT_BLOCKS}
        return {key: result.metrics[key] for key in _KKT_BLOCKS}

    def run_columns(self, run: Run, solver: Any,
                    rec_info: dict[str, Any]) -> dict[str, Any]:
        calib = run.extras["calib"]
        return {
            **solver_metadata(run.name, run.opts),
            "pde_family": run.family,
            "n_calib_inner": (calib["n_calib_inner"] if calib else 0),
            **diagnostics.extract(run.name, solver, rec_info),
        }

    def solution_columns(self, run: Run, solver: Any, y, u, p,
                         finite: bool) -> dict[str, Any]:
        if not finite:
            return {"feas_violation": float("nan")}
        measure = measure_covector(run.name, solver)
        extra_cols, run.extras["profile"] = run.case.extra_diagnostics(
            y, u, p, measure)
        return {"feas_violation": _feas_violation(y, run.case.state_constraint),
                **extra_cols, **run.case.errors(y, u, p)}

    def json_fields(self, run: Run, rec_info: dict[str, Any]) -> dict[str, Any]:
        # alm / admm: their own (primal, dual) pair per outer iteration.
        out: dict[str, Any] = {"pd_residuals": rec_info["pd_residuals"]}
        if run.extras.get("profile") is not None:
            out["multiplier_profile"] = run.extras["profile"]
        if run.extras["calib"] is not None:
            out["eps_calibration"] = run.extras["calib"]
        return out


_DRIVER = StateConstrainedDriver()


def run_one(run_cfg: dict[str, Any], exp_id: str = "adhoc"
            ) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute one run; return ``(flat_record, full_json)``."""
    return _DRIVER.run_one(run_cfg, exp_id)
