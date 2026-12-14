r"""The run's iteration counters, stopping cost and convergence trace.

:class:`ControlConstrainedRecorder` is a solver callback, handed to the solver
at construction::

    rec = ControlConstrainedRecorder(name, problem, trace=..., trace_errors=...,
                                     multigrid=...)
    solver = build_solver(..., callbacks=[rec])
    sol = solver.solve()
    info = rec.finalize()

What is recorded:

* All six solver keys stop on the shared function-space criterion
  (SSN/Uzawa via ``kkt_residual_mode``, ADMM/CP via ``stop_criterion="kkt"``),
  which announces each test.  Its wall-clock accumulates into ``kkt_eval_s``,
  which the driver subtracts from the solve time.  A trace run records at each
  test the snapshot ``{iter, t_s, err_u_rel, err_y_rel, err_p_rel, kkt_rel}``:
  the errors from the case's relative-L2 evaluator (``trace_errors``), the
  criterion's own ``relative_residual``.  The trace cost accumulates into
  ``trace_s``, also subtracted, so ``t_s`` leaves out the same costs as the
  table's net time.
* SSN / ssn_exact: at each Newton step, the active-set signature, whose
  last change gives the active-set-stabilization iteration.

The base class logs every run's work per outer iteration.

ADMM's tested tuple is its u-subproblem's coherent ``(S(u), u, p(u))`` at the
unprojected control.  The suite runs every solver with ``clip_control=False``,
so that is also what ADMM returns, and the traced ``kkt_rel``, the solver's
stop and the driver's post-hoc ``kkt_rel`` measure the same point.

SSNNonlinear also tests its initial iterate, which traces as iteration 0, so
its last trace point is ``n_iter`` like every other solver's.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np
from numpy.typing import NDArray

from experiments.common.recorder import RunRecorder
from ocpde.solvers import SSNNonlinear

_SSN_NAMES = ("ssn", "ssn_exact")

# (y, u, p) -> (err_u_rel, err_y_rel, err_p_rel).
TraceErrorsFn = Callable[[NDArray, NDArray, NDArray], tuple[float, float, float]]


def _active_set_stable_iter(sigs: list) -> Optional[int]:
    """Return the first (1-based) step whose active set equals the final one
    and never changes again: the active-set-stabilization iteration."""
    if not sigs or sigs[-1] is None:
        return None
    final = sigs[-1]
    for i, s in enumerate(sigs):
        if s == final and all(t == final for t in sigs[i:]):
            return i + 1
    return None


class ControlConstrainedRecorder(RunRecorder):
    """Stopping cost, SSN active sets and scalar convergence trace of one run."""

    def __init__(self, name: str, problem: Any, *, trace: bool = False,
                 trace_errors: Optional[TraceErrorsFn] = None,
                 multigrid: Any = None) -> None:
        super().__init__(trace=trace, multigrid=multigrid)
        self.name = name
        self.n_u = int(problem.pde.num_control_dof)
        self._sigs: list = []
        self._trace_errors = trace_errors
        self._first_iter = 1

    def errors_at(self, y: NDArray, u: NDArray, p: NDArray) -> dict[str, float]:
        if self._trace_errors is None:
            return {}
        return dict(zip(self.error_keys, self._trace_errors(y, u, p)))

    def top_begin(self) -> None:
        self._first_iter = 0 if isinstance(self.top, SSNNonlinear) else 1

    def top_test(self, point: tuple[NDArray, ...], result: Any) -> None:
        if self.trace:
            self.snapshot(*point, kkt=float(result.relative_residual),
                          index=len(self.points) + self._first_iter)

    def top_iteration(self, k: int, iterate: NDArray) -> None:
        if self.name not in _SSN_NAMES:
            return
        try:
            _, _, _, where_active = self.top.get_active_set(iterate)
            mask = np.zeros(self.n_u, dtype=bool)
            mask[np.asarray(where_active, dtype=np.intp)] = True
            self._sigs.append(hash(mask.tobytes()))
        except Exception:
            self._sigs.append(None)

    def finalize(self) -> dict[str, Any]:
        """Return the base results and SSN's active-set-stabilization step."""
        return {**super().finalize(),
                "active_set_stable_iter": _active_set_stable_iter(self._sigs)}
