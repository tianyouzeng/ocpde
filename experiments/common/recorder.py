"""Base class of the suites' run recorders, built on the solver callbacks.

A recorder is handed to the solver of one run (``callbacks=[recorder]``) and
reads everything it records off the events and the public solver state
(:mod:`ocpde.solvers.callback`).  The *top* solver is the first one whose
``on_solve_begin`` arrives outside any solve: the run's own driver or solver.
A *stage* is a solver the top runs directly inside its solve (an MY eps-stage,
an ADMM u-subproblem); solvers nested deeper are not seen by the hooks.

Three costs are booked so the driver can subtract them from the solve time:

* ``t_kkt``: the top solver's stopping tests, from ``on_test_begin`` to
  ``on_test_end``, plus the stop-only adjoint solves a subclass books with
  :meth:`RunRecorder.book_last_adjoint` and the stopping norms timed by
  :meth:`RunRecorder.watch_stop_norm`.  A stage's tests and a test made
  after the solve are not stopping cost of the run and are ignored.
* ``t_tune``: the top solver's choice of its own parameters, from
  ``on_tuning_begin`` to ``on_tuning_end``, in its constructor or its solve.
* ``t_trace``: everything the convergence trace measures, inside
  :meth:`RunRecorder.trace_cost`.

The work of the solve is logged per outer iteration in :attr:`RunRecorder.outer_log`
under the count rules of :mod:`experiments.common.counts`: one entry
``{k, inner, krylov, vcycles, pde_solves}`` per iteration of the top solver,
with ``converged`` when stages ran in it.  A MINRES or CG solve is one outer
iteration, its steps inner ones.  The last entry also carries the work after the
last iteration (closing solves); a solve with work but no iteration gets one
entry with ``k = 0``.

A trace record is the scalar snapshot ``{iter, t_s, <errors>, kkt_rel, ...}``
of one iterate: scalars rather than iterate copies, because a space-time
triple costs tens of MB.  ``t_s`` is the net clock: :attr:`RunRecorder.offset`
(the time spent before ``solve()`` that the reported time counts) plus the
wall-clock since the top solver started, minus the three booked costs.  A
blown-up iterate records ``kkt_rel = inf`` and NaN errors rather than
crashing: divergence is itself an outcome.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter
from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray

from ocpde.solvers import Callback

from .counts import (
    KRYLOV_SOLVERS, krylov_iterations, pde_solves, stage_counts, step_krylov,
    vcycles,
)


def finite(*arrays: NDArray) -> bool:
    '''Return whether every entry of ``arrays`` is finite.'''
    return all(bool(np.all(np.isfinite(a))) for a in arrays)


class RunRecorder(Callback):
    '''Route one run's events to the top solver or its current stage.

    Subclasses override the ``top_*`` and ``stage_*`` hooks and, for a trace,
    :meth:`errors_at` and :meth:`residual_at`; each is a no-op here.
    ``top_test`` runs after the test's time is added to ``t_kkt``.

    Parameters
    ----------
    trace : bool
        Record the convergence trace.
    multigrid : GeometricMultigrid, optional
        The run's spatial multigrid, whose V-cycles are counted; ``None`` when
        the run builds none.
    '''

    #: Error columns of a trace record, NaN unless :meth:`errors_at` sets them.
    error_keys: tuple[str, ...] = ("err_u_rel", "err_y_rel", "err_p_rel")

    def __init__(self, *, trace: bool = False, multigrid: Any = None) -> None:
        self.trace = bool(trace)
        self._multigrid = multigrid
        #: One entry per outer iteration of the top solver (module docstring).
        self.outer_log: list[dict[str, Any]] = []
        #: The top solver's ``on_iteration`` events.
        self.n_outer_events = 0
        self._marks = (0, 0)
        self._stage_krylov = 0
        self._pending: Optional[dict[str, Any]] = None
        #: Seconds added to the net clock; the driver sets it before ``solve()``.
        self.offset = 0.0
        self.top: Any = None
        self.t_kkt = 0.0
        self.t_tune = 0.0
        self.t_trace = 0.0
        #: Stop-only adjoint solves booked to ``t_kkt``.
        self.n_stop_adjoints = 0
        self.points: list[dict[str, float]] = []
        self._t0 = perf_counter()
        self._running = False
        self._depth = 0
        self._stage: Any = None
        self._test_t0: Optional[float] = None
        self._tune_t0: Optional[float] = None
        self._last_adjoint: Optional[float] = None

    # -- clocks ------------------------------------------------------------
    def elapsed(self) -> float:
        '''Return the wall-clock since the top solver's ``on_solve_begin``.'''
        return perf_counter() - self._t0

    def net_elapsed(self) -> float:
        '''Return the offset plus :meth:`elapsed`, less the booked costs.'''
        return (self.offset + self.elapsed()
                - self.t_trace - self.t_kkt - self.t_tune)

    @contextmanager
    def trace_cost(self) -> Iterator[None]:
        '''Book the wall-clock of the enclosed block to ``t_trace``.'''
        t = perf_counter()
        try:
            yield
        finally:
            self.t_trace += perf_counter() - t

    # -- events ------------------------------------------------------------
    def on_solve_begin(self, solver: Any) -> None:
        if self._depth == 0 and self.top is None:
            self.top = solver
            self._running = True
            self._t0 = perf_counter()
            self._marks = (vcycles(self._multigrid), 0)
            self.top_begin()
        elif self._running and self._depth == 1:
            self._stage = solver
            self._stage_krylov = 0
            self.stage_begin(solver)
        self._depth += 1

    def on_solve_end(self, solver: Any) -> None:
        self._depth -= 1
        if solver is self.top:
            self._close_outer_log()
            self._running = False
        elif solver is self._stage:
            self._count_stage(solver)
            self.stage_end(solver)
            self._stage = None

    def on_iteration(self, solver: Any, k: int, iterate: NDArray) -> None:
        if not self._running:
            return
        if solver is self.top:
            self._count_outer(k)
            self.top_iteration(k, iterate)
        elif solver is self._stage:
            self._stage_krylov += step_krylov(solver)
            self.stage_iteration(solver, k, iterate)

    def on_test_begin(self, solver: Any) -> None:
        if self._running and solver is self.top and self._depth == 1:
            self._test_t0 = perf_counter()

    def on_test_end(self, solver: Any, point: tuple[NDArray, ...],
                    result: Any) -> None:
        if solver is not self.top or self._test_t0 is None:
            return
        self.t_kkt += perf_counter() - self._test_t0
        self._test_t0 = None
        self.top_test(point, result)

    def on_tuning_begin(self, solver: Any) -> None:
        # Outside a solve, the solver under construction is the top one.
        if not self._running or solver is self.top:
            self._tune_t0 = perf_counter()

    def on_tuning_end(self, solver: Any) -> None:
        if self._tune_t0 is None:
            return
        self.t_tune += perf_counter() - self._tune_t0
        self._tune_t0 = None

    # -- stop-only adjoint solves ------------------------------------------
    def watch_adjoint_solves(self, pde: Any) -> None:
        '''Time every ``pde.adjoint_solve`` call, keeping the last duration.

        Call before the solver is built; the wrapper replaces the method on
        this run's PDE instance only.
        '''
        solve = pde.adjoint_solve

        def adjoint_solve(*args: Any, **kwargs: Any) -> Any:
            t = perf_counter()
            try:
                return solve(*args, **kwargs)
            finally:
                self._last_adjoint = perf_counter() - t

        pde.adjoint_solve = adjoint_solve

    def watch_stop_norm(self, space: Any) -> None:
        '''Book the top solver's own ``space.dual_norm`` calls to ``t_kkt``.

        For a stopping norm that costs a Riesz solve of its own.  Call before the
        solver is built; the wrapper replaces the method on this instance only.
        '''
        dual_norm = space.dual_norm

        def timed_dual_norm(*args: Any, **kwargs: Any) -> Any:
            t = perf_counter()
            try:
                return dual_norm(*args, **kwargs)
            finally:
                if self._running and self._depth == 1:
                    self.t_kkt += perf_counter() - t

        space.dual_norm = timed_dual_norm

    def book_last_adjoint(self) -> None:
        '''Book the last watched adjoint solve to ``t_kkt``, once.'''
        if self._last_adjoint is None:
            return
        self.t_kkt += self._last_adjoint
        self.n_stop_adjoints += 1
        self._last_adjoint = None

    # -- trace -------------------------------------------------------------
    def snapshot(self, y: NDArray, u: NDArray, p: NDArray, *,
                 kkt: Optional[float] = None, index: Optional[int] = None,
                 t_s: Optional[float] = None, **fields: float) -> None:
        '''Append the trace record of ``(y, u, p)``, its cost booked to ``t_trace``.

        ``kkt`` given (the solver's own tested value) is reused, otherwise
        :meth:`residual_at` evaluates it.  ``index`` defaults to the record
        count and ``t_s`` to the net clock now; ``fields`` are extra columns.
        '''
        with self.trace_cost():
            ok = finite(y, u, p)
            errors: dict[str, float] = {}
            if ok:
                try:
                    errors = self.errors_at(y, u, p)
                except Exception:
                    errors = {}
            if not ok:
                kkt = float("inf")
            elif kkt is None:
                kkt = self.residual_at(y, u, p)
        rec: dict[str, float] = {
            "iter": len(self.points) + 1 if index is None else int(index),
            "t_s": self.net_elapsed() if t_s is None else float(t_s),
            **{k: float(errors.get(k, float("nan"))) for k in self.error_keys},
            "kkt_rel": float(kkt),
            **fields,
        }
        self.points.append(rec)

    def errors_at(self, y: NDArray, u: NDArray, p: NDArray) -> dict[str, float]:
        '''Return the :attr:`error_keys` at a finite ``(y, u, p)``.'''
        return {}

    def residual_at(self, y: NDArray, u: NDArray, p: NDArray) -> float:
        '''Return the relative KKT residual at a finite ``(y, u, p)``.'''
        return float("nan")

    def finalize(self) -> dict[str, Any]:
        '''Return the booked costs, the outer log and the trace (or ``None``).'''
        return {"kkt_eval_s": self.t_kkt, "tune_s": self.t_tune,
                "trace_s": self.t_trace, "outer_log": self.outer_log,
                "n_outer_events": self.n_outer_events,
                "trace": self.points if self.trace else None}

    # -- outer log ---------------------------------------------------------
    def _work_since_mark(self) -> dict[str, int]:
        """Return the V-cycles and PDE solves since the last outer iteration."""
        vc, pde = vcycles(self._multigrid), pde_solves(self.top)
        work = {"vcycles": vc - self._marks[0], "pde_solves": pde - self._marks[1]}
        self._marks = (vc, pde)
        return work

    def _count_stage(self, solver: Any) -> None:
        inner, krylov, ok = stage_counts(solver, self._stage_krylov)
        pending = self._pending or {"inner": 0, "krylov": 0, "converged": True}
        pending["inner"] += inner
        pending["krylov"] += krylov
        pending["converged"] = pending["converged"] and ok
        self._pending = pending

    def _count_outer(self, k: int) -> None:
        self.n_outer_events += 1
        if isinstance(self.top, KRYLOV_SOLVERS):
            return
        if self._pending is not None:
            entry: dict[str, Any] = {"k": int(k), **self._pending}
            self._pending = None
        else:
            n = step_krylov(self.top)
            entry = {"k": int(k), "inner": n, "krylov": n}
        entry.update(self._work_since_mark())
        self.outer_log.append(entry)

    def _close_outer_log(self) -> None:
        work = self._work_since_mark()
        if isinstance(self.top, KRYLOV_SOLVERS):
            n = krylov_iterations(self.top, self.n_outer_events)
            self.outer_log.append({"k": 1, "inner": n, "krylov": n, **work})
            return
        pending = self._pending or {"inner": 0, "krylov": 0}
        tail = {"inner": pending["inner"], "krylov": pending["krylov"], **work}
        self._pending = None
        if not any(tail.values()):
            return
        if self.outer_log:
            for key, value in tail.items():
                self.outer_log[-1][key] += value
        else:
            self.outer_log.append({"k": 0, **tail})

    # -- hooks -------------------------------------------------------------
    def top_begin(self) -> None:
        '''Called once, when the top solver starts.'''

    def top_test(self, point: tuple[NDArray, ...], result: Any) -> None:
        '''Called after each of the top solver's stopping tests.'''

    def top_iteration(self, k: int, iterate: NDArray) -> None:
        '''Called at each ``on_iteration`` of the top solver.'''

    def stage_begin(self, solver: Any) -> None:
        '''Called when a stage starts.'''

    def stage_iteration(self, solver: Any, k: int, iterate: NDArray) -> None:
        '''Called at each ``on_iteration`` of the current stage.'''

    def stage_end(self, solver: Any) -> None:
        '''Called when a stage ends, its status and ``iter`` set.'''
