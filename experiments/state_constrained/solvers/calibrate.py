"""Calibrate ``eps*``, the terminal regularization parameter of a my/lav run.

The s1 start-mode comparison solves the same eps -- the largest one whose
regularized solution passes the common outer gate -- from a cold start and from
a single preliminary stage, so both settings need that eps up front.  It is an
output of the decade continuation, not a closed-form quantity: this module runs
that continuation once (exactly the ``start_mode="path"`` configuration of the
same run, under the same gate) and reads ``eps_final`` off it.

The calibration is harness cost, not the cost of either start strategy: it is
excluded from ``t_solve_s`` / ``t_solve_net_s`` and reported separately as
``t_calib_s`` / ``n_calib_inner``.  Pinning ``eps_target`` to a float in a spec
skips it.
"""

from __future__ import annotations

import contextlib
import io
from time import perf_counter
from typing import Any

from experiments.common.counts import count_columns, outer_iterations, solver_status

from ..metrics import diagnostics
from .factory import build_solver
from .recorder import StateConstrainedRecorder

# Solvers with an eps path; the only ones ``start_mode`` applies to.
CALIBRATED_SOLVERS = ("my", "lav")


def needs_calibration(merged: dict[str, Any]) -> bool:
    """Return whether this run's eps* must be measured before the reported solve."""
    return (merged.get("start_mode") in ("cold", "warm")
            and merged.get("eps_target", "auto") == "auto")


def _clean(eps: float) -> float:
    """Strip the float noise of a repeatedly divided eps (1.0000000000000002e-6)."""
    return float(f"{float(eps):.6g}")


def resolve_eps_target(name: str, problem: Any, opts: dict[str, Any] | None,
                       *, penalty_weights: Any,
                       complementarity_scale: float) -> dict[str, Any]:
    """Solve the decade continuation under the outer gate; return eps* + its cost.

    ``eps_target`` is the continuation's terminal eps -- the gate's own answer
    to "which eps suffices" when the gate fired, and the path's last entry when
    it did not (``calib_converged=False``, which the reported run will then
    reproduce as a non-converged row).
    """
    if name not in CALIBRATED_SOLVERS:
        raise ValueError(f"{name!r} has no eps path to calibrate.")
    calib_opts = {**(opts or {}), "start_mode": "path", "eps_target": "auto"}
    # Its own recorder: the outer log gives the path's counts, the last eps.
    recorder = StateConstrainedRecorder(name, problem, None)
    t0 = perf_counter()
    solver = build_solver(name, problem, calib_opts,
                          penalty_weights=penalty_weights,
                          complementarity_scale=complementarity_scale,
                          callbacks=[recorder])
    with contextlib.redirect_stdout(io.StringIO()):
        solver.solve()
    t_calib_s = perf_counter() - t0
    info = recorder.finalize()
    converged, stop_reason = solver_status(solver)
    return {
        "eps_target": _clean(diagnostics.extract(name, solver, info)["eps_final"]),
        "t_calib_s": t_calib_s,
        "n_calib_stages": outer_iterations(solver, info["n_outer_events"]),
        "n_calib_inner": count_columns(info["outer_log"])["inner_iter_total"],
        "calib_converged": converged,
        "calib_stop_reason": stop_reason,
    }
