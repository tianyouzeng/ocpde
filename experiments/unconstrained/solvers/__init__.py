"""Solver construction + instrumentation for the unconstrained suite.

* :mod:`specs`    -- per-solver defaults, the option keys each solver consumes
  (the single source of truth used by both the factory and the config hash),
  the solver -> spatial-family map, and the CSV metadata builder.
* :mod:`factory`  -- build a configured solver instance from a name + options.
* :mod:`recorder` -- :class:`~recorder.UnconstrainedRecorder`, the solver
  callback that logs a run's work per outer iteration and records its
  convergence trace (its cost subtracted from the reported solve time).
"""
