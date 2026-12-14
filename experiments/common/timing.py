"""Wall-clock windows of one run and the solve time the suites report.

The windows are ``setup`` (``build_case``: FEM assembly, problem data),
``wiring`` (``problem_for``: the family's time discretization, multigrid
hierarchy and eagerly built factors), ``ctor``, ``solve`` and ``posthoc_kkt``
(the check after the solve).  The reported ``t_solve_net_s`` is wiring + ctor +
solve, less what the run's recorder books inside them: the top solver's
stopping tests with their stop-only adjoint solves, its own parameter choice,
and the trace.  Setup, the calibration of harness-supplied parameters and the
after-solve check stay out.  A trace's time axis starts at the same pre-solve
offset and leaves out the same booked costs.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter

# StrongWolfe imports it at its first construction, inside a timed window.
import scipy.optimize  # noqa: F401

#: The timing columns of every suite's record, in CSV order.
TIMING_COLUMNS = (
    "t_setup_s", "t_wiring_s", "t_mg_hierarchy_s", "t_calib_s", "t_ctor_s",
    "t_solve_s", "t_kkt_s", "t_tune_s", "t_trace_s", "t_posthoc_kkt_s",
    "t_solve_net_s", "t_total_s",
)


class RunClock:
    '''Accumulate the named wall-clock windows of one run.'''

    def __init__(self) -> None:
        self._t0 = perf_counter()
        self._seconds: dict[str, float] = {}

    @contextmanager
    def window(self, name: str) -> Iterator[None]:
        '''Book the wall-clock of the enclosed block to window ``name``.'''
        t = perf_counter()
        try:
            yield
        finally:
            self._seconds[name] = (self._seconds.get(name, 0.0)
                                   + perf_counter() - t)

    def __getitem__(self, name: str) -> float:
        return self._seconds.get(name, 0.0)

    def elapsed(self) -> float:
        '''Return the wall-clock since the clock was created.'''
        return perf_counter() - self._t0


def pre_solve_time(clock: RunClock) -> float:
    '''Return the reported time spent before ``solve()``: wiring and constructor.'''
    return clock["wiring"] + clock["ctor"]


def timing_columns(clock: RunClock, *, t_kkt: float, t_tune: float,
                   t_trace: float, t_mg_hierarchy: float,
                   t_calib: float) -> dict[str, float]:
    '''Return the record's timing columns; ``t_total_s`` is read at the call.

    ``t_kkt``, ``t_tune`` and ``t_trace`` are the recorder's booked costs;
    ``t_mg_hierarchy`` is part of the wiring window, ``t_calib`` outside every
    window.
    '''
    net = (pre_solve_time(clock) + clock["solve"]
           - t_kkt - t_tune - t_trace)
    return {
        "t_setup_s": clock["setup"],
        "t_wiring_s": clock["wiring"],
        "t_mg_hierarchy_s": float(t_mg_hierarchy),
        "t_calib_s": float(t_calib),
        "t_ctor_s": clock["ctor"],
        "t_solve_s": clock["ctor"] + clock["solve"],
        "t_kkt_s": float(t_kkt),
        "t_tune_s": float(t_tune),
        "t_trace_s": float(t_trace),
        "t_posthoc_kkt_s": clock["posthoc_kkt"],
        "t_solve_net_s": max(net, 0.0),
        "t_total_s": clock.elapsed(),
    }
