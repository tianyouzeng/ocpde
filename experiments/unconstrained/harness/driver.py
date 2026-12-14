"""The run driver of the unconstrained suite (:mod:`experiments.common.driver`).

A *run config* is a flat dict fully specifying one experiment point, e.g.::

    {"problem": "ucd1", "discret_level": 7, "alpha": 1e-3,
     "solver": "minres", "precond": "default", "convergence_trace": false}

The post-hoc metric is the shared KKT residual of :mod:`experiments.common.kkt`
at ``c = alpha``, the scale ``minres`` and ``newton`` stop on.  A
``convergence_trace`` request makes the recorder trace the same solve; a MINRES
trace also gets its one-step outer view (``convergence_trace_outer``).
"""

from __future__ import annotations

from typing import Any

from ocpde.linalg.fem_hilbert_translater import FEMSpaceHilbertOp

from experiments.common.driver import Run, SuiteDriver, objective_gap
from experiments.common.kkt import kkt_result

from ..metrics.diagnostics import solve_counters
from ..problems import build_case
from ..solvers.factory import build_solver
from ..solvers.recorder import UnconstrainedRecorder, minres_outer_trace
from ..solvers.specs import REDUCED_NAMES, family_of, merged_opts, solver_metadata
from .record import collect_opts, config_hash


class UnconstrainedDriver(SuiteDriver):
    """The unconstrained suite's hooks."""

    config_hash = staticmethod(config_hash)
    collect_opts = staticmethod(collect_opts)
    build_case = staticmethod(build_case)
    family_of = staticmethod(family_of)

    def merged_opts(self, run: Run) -> dict[str, Any]:
        return merged_opts(run.name, run.opts)

    def make_recorder(self, run: Run, trace: bool) -> UnconstrainedRecorder:
        return UnconstrainedRecorder(
            run.name, run.case, run.problem, trace=trace,
            multigrid=run.case.spatial.built_multigrid)

    def build_solver(self, run: Run, recorder: UnconstrainedRecorder) -> Any:
        # The recorder books the stopping norms taken on this space to t_kkt.
        space = None
        if run.name in REDUCED_NAMES:
            space = FEMSpaceHilbertOp.from_spec(run.merged["inner_product"],
                                                run.problem.pde)
            recorder.watch_stop_norm(space)
        return build_solver(run.name, run.problem, run.opts,
                            complementarity_scale=run.case.alpha,
                            control_space=space, callbacks=[recorder])

    def kkt_metric(self, run: Run, y, u, p, rtol: float, atol: float) -> Any:
        return kkt_result(run.problem, y, u, p, run.case.control_space, rtol, atol,
                          complementarity_scale=run.case.alpha)

    def run_columns(self, run: Run, solver: Any,
                    rec_info: dict[str, Any]) -> dict[str, Any]:
        return {**solver_metadata(run.name, run.opts),
                **solve_counters(run.name, solver),
                # Newton's inner Krylov method once "auto" has resolved it.
                "linear_solver_resolved": str(getattr(solver, "linear_solver", "")
                                              or ""),
                "J_gap": objective_gap(run)}

    def json_fields(self, run: Run, rec_info: dict[str, Any]) -> dict[str, Any]:
        trace = rec_info["trace"]
        return {"convergence_trace_outer": (
            minres_outer_trace(trace)
            if run.name == "minres" and trace is not None else None)}


_DRIVER = UnconstrainedDriver()


def run_one(run_cfg: dict[str, Any], exp_id: str = "adhoc"
            ) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute one run; return ``(flat_record, full_json)``."""
    return _DRIVER.run_one(run_cfg, exp_id)
