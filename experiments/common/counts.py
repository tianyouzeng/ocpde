"""Count rules and status of the run records, the same in every suite.

Each count is measured on the run, none derived from another:

* outer iterations: the solver's own count (:func:`outer_iterations`);
* inner iterations: the most expensive work one level below an outer
  iteration, namely the Krylov iterations of a MINRES or CG solve or of a Newton
  step, the iterations of an ADMM u-subproblem, and the Newton steps of an eps-
  or sigma-stage; the other solvers have none;
* Krylov iterations (MINRES, GMRES, CG) at every level the recorder sees;
* V-cycles of the spatial multigrid, ``n_cycles`` per ``solve`` call;
* exact state and adjoint solves for any purpose, from the solvers' counters.

PDE solves and V-cycles are never inner iterations.  The solvers' counters must
cover the current ``solve`` only: a counted solve in a constructor would land in
the run's total.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ocpde.solvers.admm import ADMMLinear
from ocpde.solvers.admm_nonlinear import ADMMNonlinear
from ocpde.solvers.admm_sc import ADMMSC
from ocpde.solvers.cg import CG
from ocpde.solvers.cp import CPLinear
from ocpde.solvers.cp_nonlinear import CPNonlinear
from ocpde.solvers.linesearch.base import LineSearchSolverBase
from ocpde.solvers.minres import MINRES

# Their iterations are Krylov steps: one outer iteration, the steps inner.
KRYLOV_SOLVERS = (MINRES, CG)


def outer_iterations(solver: Any, n_events: int) -> int:
    """Return the outer iterations of a finished solve.

    ``n_events`` counts the solver's ``on_iteration`` events, the answer for a
    solver that keeps no count of its own.
    """
    if isinstance(solver, KRYLOV_SOLVERS):
        return 1
    for name in ("num_iters", "num_iter"):
        n = getattr(solver, name, None)
        if n is not None:
            return int(n)
    last = getattr(solver, "last_iter", None)
    if last is not None:
        return int(last) + 1
    return int(n_events)


def solver_status(solver: Any) -> tuple[bool, str]:
    """Return ``(converged, stop_reason)`` as the solver reports them."""
    if isinstance(solver, MINRES):
        converged = solver.info == 0
    else:
        converged = bool(solver.converged)
    return bool(converged), str(solver.stop_reason or "")


def pde_solves(solver: Any) -> int:
    """Return the exact state and adjoint solves the solver has counted."""
    if isinstance(solver, (ADMMLinear, ADMMNonlinear, ADMMSC)):
        return int(solver.total_pde_solves)
    if isinstance(solver, (CPLinear, CPNonlinear)):
        # A KKT test's adjoint is also counted as an extra solve; the next step
        # reuses it.
        return int(solver.n_state_solves) + int(solver.n_adjoint_solves)
    if isinstance(solver, LineSearchSolverBase):
        solver = solver.reduced
    elif not isinstance(solver, CG):
        return 0
    return (int(solver.n_state_solves) + int(solver.n_adjoint_solves)
            + int(solver.n_kkt_extra_solves))


def vcycles(multigrid: Any) -> int:
    """Return the V-cycles ``multigrid`` has run (0 for ``None``)."""
    if multigrid is None:
        return 0
    return int(multigrid.num_solve_calls) * int(multigrid.n_cycles)


def step_krylov(solver: Any) -> int:
    """Return the Krylov iterations of the solver's latest Newton step, else 0."""
    return int(getattr(solver, "last_linear_iters", 0) or 0)


def krylov_iterations(solver: Any, n_events: int) -> int:
    """Return the iterations of a finished MINRES or CG solve.

    MINRES keeps no count; ``n_events`` counts its ``on_iteration`` events.
    """
    if isinstance(solver, CG):
        return int(solver.num_inner_iter)
    return int(n_events)


def stage_counts(solver: Any, krylov: int) -> tuple[int, int, bool]:
    """Return ``(inner, krylov, ok)`` of a finished stage.

    ``krylov`` sums the stage's :func:`step_krylov`; ``ok`` says the stage
    converged with a finite iterate.
    """
    if isinstance(solver, CG):
        # Its p is NaN when it skipped the closing adjoint, so only the flag counts.
        n = int(solver.num_inner_iter)
        return n, n, bool(solver.converged)
    n = getattr(solver, "num_iters", None)
    if n is None:
        n = getattr(solver, "num_iter", 0)
    ok = bool(solver.converged) and bool(np.all(np.isfinite(solver.iter)))
    return int(n), int(krylov), ok


def count_columns(outer_log: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the record's work columns, summed over ``outer_log``."""
    inner = [int(e["inner"]) for e in outer_log if e["k"] >= 1]
    return {
        "inner_iter_total": sum(int(e["inner"]) for e in outer_log),
        "inner_iter_max": max(inner, default=0),
        "inner_iter_avg": float(np.mean(inner)) if inner else 0.0,
        "lin_iter": sum(int(e["krylov"]) for e in outer_log),
        "n_vcycles": sum(int(e["vcycles"]) for e in outer_log),
        "n_pde_solves": sum(int(e["pde_solves"]) for e in outer_log),
    }
