"""Stage counts, stopping-criterion timing and the per-iteration traces.

:class:`StateConstrainedRecorder` is a solver callback handed to the driver at
construction.  Every KKT-gated driver evaluates the state-box KKT criterion
once per outer iteration / eps-stage and announces it; the elapsed wall-clock
is booked to ``t_kkt_s``, which the driver subtracts from the solve time.
The criterion performs matvecs only, no PDE solves.  Under
``stop_criterion="residual"`` (the s2 sweeps) alm and admm build no criterion
and ``t_kkt_s`` stays 0.

ADMMSC's counter ``n_kkt_extra_solves`` counts the inner CG's closing solves
and, under the residual stop, the returned ``p``.  The state is the next
z-update's input and stays in the net time.  The adjoint is read only by a KKT
gate and the returned ``p``: under a gate the recorder times the run PDE's
adjoint solves and books the last one of each ``u``-subproblem to
``t_kkt_s`` (``n_pde_solves_stop``), checked against that counter; under the
residual stop CG skips it and ADMMSC solves ``p`` once, at the end.

The base class logs every run's work per outer iteration, a stage's
convergence included; this recorder adds to each entry the eps of a my / lav
stage and the sigma of an alm stage.  alm and admm also record, at each outer
iteration, their own primal--dual pair off ``metrics`` (the feasibility
``||y - z||_W`` and the stage stationarity for alm, the primal and dual residual
for admm), which the s2 figures read.

Traces (``convergence_trace``)
------------------------------

A traced run records, per iteration, the scalar snapshot
``{iter, t_s, err_u_rel, err_y_rel, err_p_rel, kkt_rel}``: relative L2 errors
from the case's evaluator (NaN when the problem has no analytic solution) and
the common state-box relative KKT residual at that iterate.  The iteration
unit differs per driver, which is why the figures group the four in two
families:

* **alm / admm**: the outer iteration.  Under a KKT gate the snapshot is the
  tested ``(y, u, p)`` and the gate's own value.  A residual-stopped run has no
  gate: the triple is the one each outer iteration judges (alm's stage iterate
  at ``on_iteration``, admm's u-subproblem output at that solver's
  ``on_solve_end``, its skipped adjoint solved here) and its residual is
  evaluated here by the criterion the gate would have been.
* **my / lav**: the inner SSN Newton step of each eps-stage, cumulative over
  the eps-path.  Each snapshot carries its ``stage`` index and ``eps`` so the
  figures can mark the stage boundaries.  The residual is evaluated from
  ``(y, u, p)`` alone, the criterion recovering its own multiplier as the
  drivers' gates and the post-hoc record do.

Residuals evaluated here use a criterion that announces nothing, and the trace
cost is booked to ``t_trace_s``, which the driver also subtracts, so
``t_kkt_s`` stays the stopping cost alone.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np
from numpy.typing import NDArray

from ocpde.solvers.kkt_hilbert import make_state_kkt_criterion
from ocpde.utils.vector import as_vector

from experiments.common.recorder import RunRecorder, finite

# (y, u, p) -> (err_u_rel, err_y_rel, err_p_rel).
TraceErrorsFn = Callable[[NDArray, NDArray, NDArray], tuple[float, float, float]]

_INNER_TRACED = ("my", "lav")
_OUTER_TRACED = ("alm", "admm")
# The (primal, dual) members of the drivers' own residual pair in ``metrics``.
_PD_KEYS = {"alm": ("feasibility_relative", "primal_relative"),
            "admm": ("primal_relative", "dual_relative")}


def _residual_of(res: Any) -> float:
    try:
        return float(res.relative_residual)
    except Exception:                                  # pragma: no cover
        return float("nan")


class StateConstrainedRecorder(RunRecorder):
    """Stage counts, stopping-criterion wall-clock and the trace of one run.

    ``resolved_weights`` is read only by the trace, so an untraced run may pass
    ``None``.
    """

    def __init__(self, name: str, problem: Any,
                 resolved_weights: Optional[NDArray], *,
                 trace: bool = False,
                 trace_errors: Optional[TraceErrorsFn] = None,
                 multigrid: Any = None) -> None:
        super().__init__(trace=trace, multigrid=multigrid)
        self.name = name
        self._problem = problem
        self._weights = resolved_weights
        self._n_y = int(problem.pde.num_state_dof)
        self._n_u = int(problem.pde.num_control_dof)
        self._trace_errors = trace_errors
        self._ungated = False
        self._stop_adjoint = False
        if name == "admm":
            self.watch_adjoint_solves(problem.pde)
        self._criterion: Any = None
        self._tols: tuple[float, float] = (0.0, 0.0)
        #: my / lav / alm: stages that did not converge with a finite iterate.
        self.stage_failures = 0
        #: my / lav: the eps of the last stage.
        self.last_eps: Optional[float] = None
        #: alm / admm, per outer iteration: their own (primal, dual) pair.
        self.pd_residuals: list[tuple[float, float]] = []
        # The current stage (1-based) and, for my / lav, its eps.
        self._stage_index = 0
        self._eps = float("nan")

    # -- hooks -------------------------------------------------------------
    def top_begin(self) -> None:
        top = self.top
        self._tols = (float(top.rtol), float(top.atol))
        self._ungated = (self.name in _OUTER_TRACED
                         and top.stop_criterion not in ("kkt", "both"))
        self._stop_adjoint = (self.name == "admm" and not self._ungated
                              and top.subproblem_solver == "cg")

    def top_test(self, point: tuple[NDArray, ...], result: Any) -> None:
        if self.trace and self.name in _OUTER_TRACED:
            self.snapshot(*point, kkt=_residual_of(result))

    def top_iteration(self, k: int, iterate: NDArray) -> None:
        if self.name in _INNER_TRACED:
            self.outer_log[-1]["eps"] = self._eps
        elif self.name == "alm":
            self.outer_log[-1]["sigma"] = float(
                self.top.metrics.get("sigma", np.nan))
        if self.name in _PD_KEYS:
            metrics = self.top.metrics
            primal, dual = _PD_KEYS[self.name]
            self.pd_residuals.append((float(metrics.get(primal, np.nan)),
                                      float(metrics.get(dual, np.nan))))
        if self.trace and self._ungated and self.name == "alm":
            self._snapshot_finite(*self._split(iterate))

    def stage_begin(self, solver: Any) -> None:
        self._stage_index += 1
        if self.name in _INNER_TRACED:
            self._eps = float(solver.eps if self.name == "lav"
                              else solver.problem.obj.epsilon)

    def stage_iteration(self, solver: Any, k: int, iterate: NDArray) -> None:
        if self.trace and self.name in _INNER_TRACED:
            self.snapshot(*self._split(iterate), stage=self._stage_index,
                          eps=self._eps)

    def stage_end(self, solver: Any) -> None:
        if self._stop_adjoint:
            self.book_last_adjoint()
        if self.name != "admm":
            self.stage_failures += not (bool(solver.converged)
                                        and finite(solver.iter))
        if self.name in _INNER_TRACED:
            self.last_eps = self._eps
        if self.trace and self._ungated and self.name == "admm":
            y, u, p = self._split(solver.iter)
            if not getattr(solver, "return_adjoint", True):
                # CG skipped the adjoint: solve it for the trace.
                with self.trace_cost():
                    p = -as_vector(solver.pde.adjoint_solve(
                        as_vector(solver.obj.obj_grad_state(y, u))))
            self._snapshot_finite(y, u, p)

    def finalize(self) -> dict[str, Any]:
        """Return the booked costs, the outer log, the trace and the pd pairs."""
        if self._stop_adjoint:
            expected = int(self.top.n_kkt_extra_solves) // 2
            if self.n_stop_adjoints != expected:
                raise RuntimeError(
                    f"StateConstrainedRecorder: booked {self.n_stop_adjoints} "
                    f"stop-only adjoint solves; ADMMSC ran {expected} "
                    "u-subproblems.")
        return {**super().finalize(),
                "stage_failures": self.stage_failures, "last_eps": self.last_eps,
                "pd_residuals": (self.pd_residuals if self.name in _PD_KEYS
                                 else None)}

    # -- trace -------------------------------------------------------------
    def errors_at(self, y: NDArray, u: NDArray, p: NDArray) -> dict[str, float]:
        if self._trace_errors is None:
            return {}
        return dict(zip(self.error_keys, self._trace_errors(y, u, p)))

    def residual_at(self, y: NDArray, u: NDArray, p: NDArray) -> float:
        """Return the relative KKT residual at ``(y, u, p)`` with ``mu`` recovered."""
        if self._criterion is None:
            top = self.top
            mode = ("linear" if top.kkt_residual_mode == "linear"
                    else "hilbert")
            self._criterion = make_state_kkt_criterion(
                mode, self._problem, self._weights,
                # MY's own setting; the other drivers use the control mass.
                inner_product=getattr(top, "inner_product", "mass"),
                complementarity_scale=top.complementarity_scale,
            )
        rtol, atol = self._tols
        return _residual_of(self._criterion.evaluate(y, u, p, None, rtol, atol))

    def _split(self, iterate: NDArray) -> tuple[NDArray, NDArray, NDArray]:
        x = np.asarray(iterate, dtype=np.float64).reshape(-1)
        n_y, n_u = self._n_y, self._n_u
        return x[:n_y], x[n_y:n_y + n_u], x[n_y + n_u:2 * n_y + n_u]

    def _snapshot_finite(self, y: NDArray, u: NDArray, p: NDArray) -> None:
        """Snapshot a residual-stopped outer iterate.

        A non-finite triple is skipped: both drivers abort on it before judging
        it, so a KKT-gated run never snapshots it either.
        """
        if finite(y, u, p):
            self.snapshot(y, u, p)
