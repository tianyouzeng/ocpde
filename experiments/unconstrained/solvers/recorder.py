r"""The run's convergence trace and stopping cost, from the solver callbacks.

:class:`UnconstrainedRecorder` is a solver callback, handed to the solver at
construction::

    rec = UnconstrainedRecorder(name, case, problem, trace=..., multigrid=...)
    solver = build_solver(..., callbacks=[rec])
    solver.solve()
    info = rec.finalize()

A trace run records the snapshot
``{iter, t_s, err_u_rel, err_y_rel, err_p_rel, err_Su_rel, kkt_rel, ...}`` at
the initial iterate and after every iteration: the case's relative L2 errors,
the error of the exact state of the iterate's control ``S(u_k)`` (a CHOLMOD
forward solve, ``case.forward_solve``), and the shared KKT residual
(:func:`experiments.common.kkt.kkt_result` at ``c = alpha``, which ``minres`` and
``newton`` also stop on).  The iteration unit and the extra columns per solver:

* **gd / ncg / lbfgs**: the outer step.  The control iterate is reconstructed to
  ``(S(u), u, p(u))``; ``grad_abs`` is the solver's reduced-gradient norm
  (recomputed at ``u_0``, which the solver does not expose) and ``grad_rel``
  that over the initial one, the quantity their stop compares.
* **cg**: the Krylov step, same columns; ``grad_abs`` is recomputed at ``u_k``
  (the true residual ``||b - A x_k||_*``, not the drifting recurrence).
* **minres**: the Krylov step on ``[y, u, p]``; :func:`minres_outer_trace` gives
  its one-step outer view.
* **newton**: the Newton step on ``[y, u, p]``; ``inner_iters`` is the step's
  Krylov count (``last_linear_iters``; 0 at iteration 0).

The base class logs every run's work per outer iteration.  The trace cost
accumulates into ``trace_s`` and the stopping tests into ``kkt_eval_s``; the
driver subtracts both.  ``minres`` and ``newton`` announce their KKT tests; for
cg, gd, ncg and lbfgs the recorder times the ``dual_norm`` calls on their
control space (``watch_stop_norm``), the whole test of cg and lbfgs (gd and ncg
reuse their step's Riesz solve).  The initial point is measured after the first
iteration, stamped with the solve's start: measuring it earlier would book a
direct factorization the solver builds at its first solve to the trace.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray

from ocpde.problems import PDENonlinear
from ocpde.solvers.linesearch.reduced import ReducedObjectivePDELinear
from ocpde.solvers.linesearch.reduced_nonlinear import ReducedObjectivePDENonlinear
from ocpde.utils.vector import as_vector

from experiments.common.kkt import kkt_result
from experiments.common.recorder import RunRecorder, finite


# Solvers whose iterate is the control alone.
_CONTROL_ITERATE = ("cg", "gd", "ncg", "lbfgs")


def _add_grad_rel(records: list[dict[str, float]]) -> None:
    """Add ``grad_rel = ||grad phi(u_k)|| / ||grad phi(u_0)||`` to each record."""
    g0 = next((r["grad_abs"] for r in records
               if np.isfinite(r.get("grad_abs", float("nan")))
               and r["grad_abs"] > 0.0), None)
    for r in records:
        ga = r.get("grad_abs")
        r["grad_rel"] = (float(ga / g0) if g0 and ga is not None
                         and np.isfinite(ga) else float("nan"))


def minres_outer_trace(inner: list[dict[str, float]]) -> list[dict[str, float]]:
    """Return the outer-iteration view of a one-shot MINRES solve.

    MINRES solves the KKT system in a single solve, so as an outer method it
    takes exactly one iteration: iteration 0 (the initial state at the solve's
    start) and iteration 1 (the final state at the total solve time), taken from
    the Krylov trace.
    """
    if not inner:
        return []
    first = dict(inner[0])
    first["iter"] = 0
    if len(inner) == 1:
        return [first]
    last = dict(inner[-1])
    last["iter"] = 1
    return [first, last]


class UnconstrainedRecorder(RunRecorder):
    """Scalar convergence trace of one run."""

    error_keys = ("err_u_rel", "err_y_rel", "err_p_rel", "err_Su_rel")

    def __init__(self, name: str, case: Any, problem: Any, *,
                 trace: bool = False, multigrid: Any = None) -> None:
        super().__init__(trace=trace, multigrid=multigrid)
        self.name = name
        self._case = case
        self._problem = problem
        self._n_y = int(problem.pde.num_state_dof)
        self._n_u = int(problem.pde.num_control_dof)
        self._reduced: Any = None
        self._initial: Optional[tuple[float, NDArray]] = None

    # -- hooks -------------------------------------------------------------
    def top_begin(self) -> None:
        if self.trace:
            x0 = np.array(as_vector(self.top.iter_init), dtype=np.float64)
            self._initial = (self.net_elapsed(), x0.reshape(-1))

    def top_iteration(self, k: int, iterate: NDArray) -> None:
        if self.trace:
            self._flush_initial()
            self._point(k, iterate)

    def finalize(self) -> dict[str, Any]:
        """Return the booked costs, the outer log and the trace."""
        if self.trace:
            self._flush_initial()
            if self.name in _CONTROL_ITERATE:
                _add_grad_rel(self.points)
        return super().finalize()

    # -- trace -------------------------------------------------------------
    def errors_at(self, y: NDArray, u: NDArray, p: NDArray) -> dict[str, float]:
        case = self._case
        errs = case.errors(y, u, p)
        try:
            s_u = as_vector(case.forward_solve(u))
            err_su = float(case.errors(s_u, u, p).get("err_y_L2_rel", np.nan))
        except Exception:
            err_su = float("nan")
        return {"err_u_rel": errs.get("err_u_L2_rel", np.nan),
                "err_y_rel": errs.get("err_y_L2_rel", np.nan),
                "err_p_rel": errs.get("err_p_L2_rel", np.nan),
                "err_Su_rel": err_su}

    def residual_at(self, y: NDArray, u: NDArray, p: NDArray) -> float:
        try:
            return float(kkt_result(
                self._problem, y, u, p, self._case.control_space, 0.0, 0.0,
                complementarity_scale=self._case.alpha).relative_residual)
        except Exception:
            return float("nan")

    def _reduced_functional(self) -> Any:
        """Return the reconstruction functional matching the problem's PDE type."""
        if self._reduced is None:
            pde = self._problem.pde
            self._reduced = (ReducedObjectivePDENonlinear(self._problem)
                             if isinstance(pde, PDENonlinear)
                             else ReducedObjectivePDELinear(self._problem))
        return self._reduced

    def _flush_initial(self) -> None:
        if self._initial is not None:
            t_s, x0 = self._initial
            self._initial = None
            self._point(0, x0, t_s=t_s)

    def _point(self, k: int, x: NDArray, t_s: Optional[float] = None) -> None:
        """Snapshot iteration ``k`` at the solver's iterate ``x``."""
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        fields: dict[str, float] = {}
        if self.name in _CONTROL_ITERATE:
            u = x
            with self.trace_cost():
                y = p = u
                grad_abs = float("nan")
                if finite(u):
                    rf = self._reduced_functional()
                    y, p = rf.reconstruct_kkt(u)
                    if self.name == "cg" or k == 0:
                        grad, _, _ = rf.grad(u)
                        grad_abs = float(self._case.control_space.dual_norm(grad))
            fields["grad_abs"] = (float(self.top.residual)
                                  if self.name != "cg" and k else grad_abs)
        else:
            n_y, n_u = self._n_y, self._n_u
            y, u, p = x[:n_y], x[n_y:n_y + n_u], x[n_y + n_u:]
            if self.name == "newton":
                fields["inner_iters"] = (float(self.top.last_linear_iters)
                                         if k else 0.0)
        self.snapshot(y, u, p, index=k, t_s=t_s, **fields)
