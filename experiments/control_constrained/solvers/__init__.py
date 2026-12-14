"""Solver construction + instrumentation for the control-constrained suite.

* :mod:`specs`   -- per-solver defaults (plus the nonlinear-PDE overlays for
  the semilinear CCD3), the option keys each solver consumes (the single
  source of truth used by both the factory and the config hash), the solver ->
  spatial-family map, and the CSV metadata builder.
* :mod:`factory` -- build a configured solver instance from a name + options;
  dispatches to the *Nonlinear solver classes for a nonlinear-PDE problem
  under the same six solver keys.
* :mod:`recorder` -- :class:`~recorder.ControlConstrainedRecorder`, the solver
  callback that records a run's iteration counters, stopping cost (subtracted
  from the solve time), active-set-stabilization signal and scalar convergence
  trace.
* :mod:`stepsize` -- CP's ``||S||``, estimated once per problem on a coarse grid.
"""

from .factory import build_solver
from .specs import SOLVER_NAMES, family_of, relevant_opt_keys, solver_metadata

__all__ = [
    "SOLVER_NAMES", "family_of", "relevant_opt_keys", "solver_metadata",
    "build_solver",
]
