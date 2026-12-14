"""Path finals, stage failures and the splitting pair of one driver run.

The status and count columns are the common ones of
:mod:`experiments.common.counts`.  This module adds, from the drivers' public
attributes and the run recorder (:class:`..solvers.recorder.StateConstrainedRecorder`):

* **my / lav / alm** -- ``n_stage_failures``, the stages whose SSN backend did
  not converge or returned a non-finite iterate (the drivers continue from the
  finite iterate), and the path final: the last stage's ``eps_final`` (my,
  lav) or ``sigma_final`` (alm).
* **admm** -- ``beta_final``.

``primal_rel_final`` / ``dual_rel_final`` are the two splitting drivers' own
primal--dual pair at the reported iterate, the quantities their
``stop_criterion="residual"`` test gates on: the primal is the state
feasibility of the splitting ``||y - z||_W``, the dual is admm's
``beta ||y - y_prev||_W`` and alm's stationarity of the augmented stage
objective ``J + sigma/2 ||y - z||_W^2``, both relative to
``max(||y||_W, ||z||_W)``.  Both are quotients of ``L^2(Q)``-type norms at
every resolution.  Blank for my/lav, which carry no splitting residual.  Note
the alm metric keys: its ``feasibility_relative`` is the primal member and its
``primal_relative`` (the *primal subproblem's* stationarity) the dual one.
"""

from __future__ import annotations

import math
from typing import Any


def _splitting_pair(solver: Any, primal_key: str, dual_key: str
                    ) -> dict[str, float]:
    """Return the driver's terminal primal / dual relative residual pair."""
    metrics = getattr(solver, "metrics", None) or {}
    return {
        "primal_rel_final": float(metrics.get(primal_key, math.nan)),
        "dual_rel_final": float(metrics.get(dual_key, math.nan)),
    }


def extract(name: str, solver: Any, rec_info: dict[str, Any]) -> dict[str, Any]:
    """Return the suite's columns of one solved driver, given its recorder's info."""
    out: dict[str, Any] = {
        "n_stage_failures": 0,
        "eps_final": "", "sigma_final": "", "beta_final": "",
        "primal_rel_final": "", "dual_rel_final": "",
    }
    if name == "my":
        last_eps = rec_info["last_eps"]
        out.update(n_stage_failures=int(rec_info["stage_failures"]),
                   eps_final=(float(last_eps) if last_eps is not None else ""))
        return out
    if name == "lav":
        out.update(n_stage_failures=int(rec_info["stage_failures"]),
                   eps_final=float(solver.eps))
        return out
    if name == "alm":
        out.update(
            n_stage_failures=int(rec_info["stage_failures"]),
            sigma_final=float(solver.metrics.get("sigma", math.nan)),
            **_splitting_pair(solver, "feasibility_relative",
                              "primal_relative"),
        )
        return out
    if name == "admm":
        out.update(
            beta_final=float(solver.beta),
            **_splitting_pair(solver, "primal_relative", "dual_relative"),
        )
        return out
    raise ValueError(f"unknown solver {name!r}.")
