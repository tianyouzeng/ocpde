"""The run pipeline of every suite: one flat run config -> ``(record, full_json)``.

A *run config* is a flat dict that fully specifies one experiment point.
:meth:`SuiteDriver.run_one` builds the problem case, forks the PDE for the
solver's family, builds the solver with its recorder, solves, and measures the
reported solution, so that every solver of a suite is judged the same way.  The
timing windows and the reported ``t_solve_net_s`` are those of
:mod:`experiments.common.timing`; a suite's calibration before the solve is
``t_calib_s``, outside them.  These columns are common to all suites:

* ``converged`` and ``stop_reason`` as the solver reports them, and
  ``kkt_converged``, the verdict of the suite's KKT metric at the run's
  tolerances on the reported solution;
* the outer iteration count and the work columns of
  :mod:`experiments.common.counts`, summed over the recorder's ``outer_log``,
  and ``n_pde_solves_stop``, the stop-only solves the recorder booked to
  ``t_kkt_s``;
* ``phi_final``, the discrete objective, and ``J_h``, the case's physically
  scaled ``objective_value``.

A suite supplies the rest through the hooks of :class:`SuiteDriver`.
"""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .counts import count_columns, outer_iterations, solver_status
from .provenance import META_COLUMNS, collect_meta, run_timestamp
from .recorder import RunRecorder
from .timing import RunClock, pre_solve_time, timing_columns


@dataclass
class Run:
    """One run as the hooks see it; a hook keeps its own values in ``extras``."""

    cfg: dict[str, Any]
    name: str
    opts: dict[str, Any]
    case: Any = None
    family: str = ""
    problem: Any = None
    merged: dict[str, Any] = field(default_factory=dict)
    J_h: float = float("nan")
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def n_y(self) -> int:
        return int(self.problem.pde.num_state_dof)

    @property
    def n_u(self) -> int:
        return int(self.problem.pde.num_control_dof)


def objective_gap(run: Run) -> float:
    """Return ``|J_h - J_star|`` for a case with a finite ``J_star``, else NaN."""
    J_star = float(run.case.meta.get("J_star", float("nan")))
    if np.isfinite(J_star) and np.isfinite(run.J_h):
        return abs(run.J_h - J_star)
    return float("nan")


class SuiteDriver:
    """The suite's parts of :meth:`run_one`.

    A subclass implements the hooks that raise :class:`NotImplementedError` and
    may override the others.
    """

    # -- hooks -------------------------------------------------------------
    def config_hash(self, run_cfg: dict[str, Any]) -> str:
        """Return the hash naming the run's result file."""
        raise NotImplementedError

    def collect_opts(self, run_cfg: dict[str, Any]) -> dict[str, Any]:
        """Return the solver options the run config sets."""
        raise NotImplementedError

    def build_case(self, run_cfg: dict[str, Any]) -> Any:
        """Return the problem case; timed as ``setup``."""
        raise NotImplementedError

    def family_of(self, name: str) -> str:
        """Return the spatial linear-algebra family of solver ``name``."""
        raise NotImplementedError

    def merged_opts(self, run: Run) -> dict[str, Any]:
        """Return the options the factory applies, defaults merged in."""
        raise NotImplementedError

    def calibrate(self, run: Run) -> float:
        """Calibrate the run before its solver is built; return the seconds spent."""
        return 0.0

    def make_recorder(self, run: Run, trace: bool) -> RunRecorder:
        """Return the run's recorder."""
        raise NotImplementedError

    def build_solver(self, run: Run, recorder: RunRecorder) -> Any:
        """Return the solver, ``recorder`` among its callbacks; timed as ``ctor``."""
        raise NotImplementedError

    def read_solution(self, run: Run, solver: Any,
                      sol: Any) -> tuple[NDArray, NDArray, NDArray]:
        """Return the reported ``(y, u, p)``, by default split off ``[y|u|p|...]``."""
        sol = np.asarray(sol, dtype=np.float64).reshape(-1)
        n_y, n_u = run.n_y, run.n_u
        return (sol[:n_y].copy(), sol[n_y:n_y + n_u].copy(),
                sol[n_y + n_u:2 * n_y + n_u].copy())

    def kkt_metric(self, run: Run, y: NDArray, u: NDArray, p: NDArray,
                   rtol: float, atol: float) -> Any:
        """Return the KKT result at a finite ``(y, u, p)``; timed as ``posthoc_kkt``."""
        raise NotImplementedError

    def kkt_columns(self, result: Any) -> dict[str, Any]:
        """Return the suite's columns of the KKT result (``None`` when unavailable)."""
        return {}

    def run_columns(self, run: Run, solver: Any,
                    rec_info: dict[str, Any]) -> dict[str, Any]:
        """Return the suite's columns of the run: solver metadata and counters."""
        return {}

    def solution_columns(self, run: Run, solver: Any, y: NDArray, u: NDArray,
                         p: NDArray, finite: bool) -> dict[str, Any]:
        """Return the suite's columns of the reported solution, by default errors."""
        return run.case.errors(y, u, p)

    def json_fields(self, run: Run, rec_info: dict[str, Any]) -> dict[str, Any]:
        """Return the suite's extra fields of the run JSON."""
        return {}

    # -- pipeline ----------------------------------------------------------
    def run_one(self, run_cfg: dict[str, Any], exp_id: str = "adhoc"
                ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Execute one run; return ``(flat_record, full_json)``."""
        clock = RunClock()
        start_ts = run_timestamp()
        chash = self.config_hash(run_cfg)
        run = Run(cfg=run_cfg, name=run_cfg["solver"],
                  opts=self.collect_opts(run_cfg))
        with clock.window("setup"):
            run.case = self.build_case(run_cfg)
        run.family = self.family_of(run.name)
        with clock.window("wiring"):
            run.problem = run.case.problem_for(run.family)
        run.merged = self.merged_opts(run)
        t_calib = self.calibrate(run)

        recorder = self.make_recorder(run, bool(run_cfg.get("convergence_trace")))
        with clock.window("ctor"):
            solver = self.build_solver(run, recorder)
        recorder.offset = pre_solve_time(clock)
        with clock.window("solve"), contextlib.redirect_stdout(io.StringIO()):
            sol = solver.solve()
        rec_info = recorder.finalize()

        y, u, p = self.read_solution(run, solver, sol)
        finite = bool(np.all(np.isfinite(y)) and np.all(np.isfinite(u))
                      and np.all(np.isfinite(p)))
        rtol = float(run.merged.get("rtol", 0.0))
        atol = float(run.merged.get("atol", 0.0))
        kkt = None
        with clock.window("posthoc_kkt"):
            if finite:
                try:
                    kkt = self.kkt_metric(run, y, u, p, rtol, atol)
                except Exception:
                    kkt = None
        phi_final = float(run.problem.obj.obj(y, u)) if finite else float("nan")
        run.J_h = (float(run.case.objective_value(y, u)) if finite
                   else float("nan"))
        converged, stop_reason = solver_status(solver)

        meta = collect_meta()
        record: dict[str, Any] = {
            "run_id": f"{exp_id}__{chash}", "exp_id": exp_id, "config_hash": chash,
            "start_ts_iso": start_ts,
            **{k: meta.get(k) for k in META_COLUMNS},
            **run.case.meta,
            "n_iter": outer_iterations(solver, rec_info["n_outer_events"]),
            **count_columns(rec_info["outer_log"]),
            "n_pde_solves_stop": int(recorder.n_stop_adjoints),
            "converged": converged, "stop_reason": stop_reason,
            "kkt_converged": bool(kkt is not None and kkt.converged),
            "phi_final": phi_final, "J_h": run.J_h,
            "kkt_abs": float(kkt.residual) if kkt is not None else float("inf"),
            "kkt_rel": (float(kkt.relative_residual) if kkt is not None
                        else float("inf")),
            **self.kkt_columns(kkt),
            **self.run_columns(run, solver, rec_info),
            **self.solution_columns(run, solver, y, u, p, finite),
        }
        record.update(timing_columns(
            clock, t_kkt=rec_info["kkt_eval_s"], t_tune=rec_info["tune_s"],
            t_trace=rec_info["trace_s"],
            t_mg_hierarchy=getattr(run.case.spatial, "t_multigrid_s", 0.0),
            t_calib=t_calib))

        full_json = {
            "run_cfg": run_cfg, "record": record,
            # The options the factory applied, defaults and overlays included.
            "effective_opts": run.merged,
            "outer_log": rec_info["outer_log"],
            # Per-iteration convergence trace; None unless the run asked for it.
            "convergence_trace": rec_info["trace"],
            **self.json_fields(run, rec_info),
        }
        return record, full_json
