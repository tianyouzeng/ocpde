"""The run driver of the control-constrained suite (:mod:`experiments.common.driver`).

A *run config* is a flat dict fully specifying one experiment point, e.g.::

    {"problem": "ccd1", "discret_level": 7, "alpha": 1e-3,
     "lower_bound": 0.3, "upper_bound": 1.0, "solver": "ssn",
     "precond": "default", "convergence_trace": false}

The case's ``alpha`` is the shared KKT criterion's complementarity scale ``c``
(:mod:`experiments.common.kkt`), handed to the factory and to the post-hoc
metric alike, so that the solvers stop on the quantity the record tabulates.
Every solver runs with ``clip_control=False`` (:mod:`..solvers.specs`), so the
reported ``(y, u, p)`` is the tuple its own stopping test judged: ADMM's
u-subproblem triple, SSN's Newton iterate.  CP's ``||S||`` estimate is the
calibration (``t_calib_s``).
"""

from __future__ import annotations

from typing import Any

from ocpde.problems import PDENonlinear

from experiments.common.driver import Run, SuiteDriver, objective_gap
from experiments.common.kkt import kkt_result

from ..metrics.diagnostics import active_set_diagnostics
from ..problems import build_case
from ..solvers.factory import build_solver
from ..solvers.recorder import ControlConstrainedRecorder
from ..solvers.specs import family_of, merged_opts, solver_metadata
from ..solvers.stepsize import cp_pdesol_op_norm
from .record import collect_opts, config_hash


class ControlConstrainedDriver(SuiteDriver):
    """The control-constrained suite's hooks."""

    config_hash = staticmethod(config_hash)
    collect_opts = staticmethod(collect_opts)
    build_case = staticmethod(build_case)
    family_of = staticmethod(family_of)

    def merged_opts(self, run: Run) -> dict[str, Any]:
        # A nonlinear PDE (CCD3) reroutes the factory to the *Nonlinear
        # classes and applies the nonlinear default overlays.
        run.extras["nonlinear"] = isinstance(run.problem.pde,
                                             PDENonlinear)
        return merged_opts(run.name, run.opts, nonlinear=run.extras["nonlinear"])

    def calibrate(self, run: Run) -> float:
        # CP's ||S||, or a bound on ||S'(u)|| when nonlinear: CCD3 carries its
        # bound in meta, as the coarse-grid power iteration assumes a linear S.
        run.extras["op_norm"] = None
        if run.name != "cp":
            return 0.0
        op_norm = run.case.meta.get("pdesol_op_norm")
        t_calib = 0.0
        if op_norm is None:
            op_norm, t_calib = cp_pdesol_op_norm(run.cfg["problem"])
        run.extras["op_norm"] = op_norm
        return t_calib

    def make_recorder(self, run: Run, trace: bool) -> ControlConstrainedRecorder:
        return ControlConstrainedRecorder(
            run.name, run.problem, trace=trace,
            trace_errors=run.case.trace_errors_fn,
            multigrid=run.case.spatial.built_multigrid)

    def build_solver(self, run: Run, recorder: ControlConstrainedRecorder) -> Any:
        alpha = run.case.alpha
        return build_solver(run.name, run.problem, run.opts, alpha=alpha,
                            pdesol_op_norm=run.extras["op_norm"],
                            complementarity_scale=alpha, callbacks=[recorder])

    def kkt_metric(self, run: Run, y, u, p, rtol: float, atol: float) -> Any:
        return kkt_result(run.problem, y, u, p, run.case.control_space, rtol, atol,
                          complementarity_scale=run.case.alpha)

    def run_columns(self, run: Run, solver: Any,
                    rec_info: dict[str, Any]) -> dict[str, Any]:
        return {
            **solver_metadata(run.name, run.opts, alpha=run.case.alpha,
                              nonlinear=run.extras["nonlinear"]),
            # The family's time scheme (CCD3's IMEX); blank time_scheme where
            # the case declares none (elliptic).
            "pde_family": run.family,
            "time_scheme": (run.case.scheme_by_family or {}).get(run.family, ""),
            "linear_solver_resolved": str(getattr(solver, "linear_solver", "")
                                          or ""),
            "n_inner_failures": int(getattr(solver, "n_inner_failures", 0) or 0),
            "active_set_stable_iter": rec_info["active_set_stable_iter"],
            "J_gap": objective_gap(run),
        }

    def solution_columns(self, run: Run, solver: Any, y, u, p,
                         finite: bool) -> dict[str, Any]:
        return {**active_set_diagnostics(u, run.problem),
                **run.case.errors(y, u, p)}


_DRIVER = ControlConstrainedDriver()


def run_one(run_cfg: dict[str, Any], exp_id: str = "adhoc"
            ) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute one run; return ``(flat_record, full_json)``."""
    return _DRIVER.run_one(run_cfg, exp_id)
