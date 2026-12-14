"""The solver-agnostic problem bundle and the family-aware PDE fork.

A :class:`StateConstrainedCase` holds everything that does not depend on
which solver runs: the objective, the state box, the (optional) analytic
solution + error report, the penalty-weight vector for the state-constraint
metric, per-problem extra diagnostics, and the metadata row.  The solver-
dependent part is how the PDE's linear algebra is wired, captured by the
*solver family*:

* ``"cholmod"``   -- exact direct solves (admm's u-subproblem CG).  The PDE has
  no preconditioner, so ``solve`` / ``state_solve`` / ``adjoint_solve``
  reach the cached CHOLMOD factor (elliptic) or the factored block-bidiagonal
  time sweeps (parabolic).
* ``"multigrid"`` -- Chebyshev-GMG V-cycle (the SSN stages of my / lav / alm).
  The PDE exposes ``precond`` / ``adjoint_precond`` and has no state solver.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
from numpy.typing import NDArray

from ocpde.problems import OCProblem

# A closure that builds the PDE wired for a given solver family.
PdeBuilder = Callable[[str], Any]
# (y_h, u_h, p_h) -> {err_*} against the analytic solution.
ErrorsFn = Callable[[NDArray, NDArray, NDArray], dict[str, float]]
# Lightweight per-iteration errors for the convergence traces:
# (y, u, p) -> (err_u_rel, err_y_rel, err_p_rel).
TraceErrorsFn = Callable[
    [NDArray, NDArray, NDArray], tuple[float, float, float]]
# (y_h, u_h, p_h, measure) -> (scalar columns, full-json extras or None);
# ``measure`` is the solver's multiplier measure (nodal masses, ``mu >= 0`` for
# an active lower bound) or None when the solver exposes none.
ExtraDiagnosticsFn = Callable[
    [NDArray, NDArray, NDArray, Optional[NDArray]],
    tuple[dict[str, float], Optional[dict[str, Any]]],
]

FAMILIES = ("cholmod", "multigrid")


@dataclass
class StateConstrainedCase:
    """Solver-agnostic problem data; :meth:`problem_for` forks the PDE wiring."""

    name: str                       # "scd1" | "scd2"
    objective: Any                  # QuadObjective
    state_constraint: Any           # StateConstraint
    meta: dict[str, Any]
    _pde_builder: PdeBuilder
    # Analytic solution + error report (None for SCD2).
    y_star: Optional[NDArray] = None
    u_star: Optional[NDArray] = None
    p_star: Optional[NDArray] = None
    errors_fn: Optional[ErrorsFn] = None
    # Relative-L2-only errors evaluated at every traced iteration (see
    # ``solvers/recorder.py``); None (SCD2, which has no analytic
    # solution) leaves the trace's error columns NaN.
    trace_errors_fn: Optional[TraceErrorsFn] = None
    # Explicit penalty-weight vector for the drivers + the KKT metric; None
    # means the drivers' ``"state_lump"`` default (the elliptic case).
    penalty_weights: Optional[NDArray] = None
    extra_diagnostics_fn: Optional[ExtraDiagnosticsFn] = None
    # Spatial FEM bundle; the driver reads its multigrid build time.
    spatial: Optional[Any] = field(default=None, repr=False, compare=False)

    @property
    def alpha(self) -> float:
        return float(self.meta["alpha"])

    def penalty_weights_arg(self) -> Any:
        """Return the ``penalty_weights`` argument handed to every driver."""
        return self.penalty_weights if self.penalty_weights is not None \
            else "state_lump"

    def resolved_weights(self, pde: Any) -> NDArray:
        """Return the weight vector the drivers resolve internally (for the metric)."""
        if self.penalty_weights is not None:
            return np.asarray(self.penalty_weights, dtype=np.float64)
        return np.asarray(pde.state_lump_diag, dtype=np.float64)

    def problem_for(self, family: str) -> OCProblem:
        """Build the OC problem with the PDE wired for ``family``."""
        if family not in FAMILIES:
            raise ValueError(
                f"unknown solver family {family!r}; expected {FAMILIES}.")
        pde = self._pde_builder(family)
        if family == "cholmod":
            assert pde.precond is None, (
                "cholmod-family PDE must have no preconditioner so the direct "
                "factor is reached by solve/state_solve/adjoint_solve."
            )
        else:  # multigrid
            assert getattr(pde, "state_solver", None) is None, (
                "multigrid-family PDE must have no state_solver so the SSN "
                "stages use the V-cycle preconditioner (and mis-routing fails "
                "loudly)."
            )
            assert pde.precond is not None, (
                "multigrid-family PDE must expose a preconditioner."
            )
        return OCProblem(
            pde=pde, obj=self.objective, state_constraint=self.state_constraint)

    def objective_value(self, y: NDArray, u: NDArray) -> float:
        """Return the discrete objective at ``(y, u)``, whose weights are physical."""
        return float(self.objective.obj(y, u))

    def errors(self, y_h: NDArray, u_h: NDArray, p_h: NDArray
               ) -> dict[str, float]:
        if self.errors_fn is None:
            return {}
        return self.errors_fn(y_h, u_h, p_h)

    def extra_diagnostics(
        self, y_h: NDArray, u_h: NDArray, p_h: NDArray,
        measure: Optional[NDArray],
    ) -> tuple[dict[str, float], Optional[dict[str, Any]]]:
        if self.extra_diagnostics_fn is None:
            return {}, None
        return self.extra_diagnostics_fn(y_h, u_h, p_h, measure)


def build_case(run_cfg: dict[str, Any]) -> StateConstrainedCase:
    """Dispatch to the per-problem builder named by ``run_cfg['problem']``."""
    problem = run_cfg["problem"]
    if problem == "scd1":
        from .scd1 import build_case as _build
    elif problem == "scd2":
        from .scd2 import build_case as _build
    else:
        raise ValueError(f"unknown problem {problem!r}; "
                         "use 'scd1' or 'scd2'.")
    return _build(run_cfg)
