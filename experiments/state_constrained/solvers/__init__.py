"""Solver construction + instrumentation for the state-constrained suite.

* :mod:`specs`   -- per-solver defaults, the option keys each solver consumes
  (the single source of truth used by both the factory and the config hash),
  the solver -> spatial-family map, and the CSV metadata builder.
* :mod:`factory` -- build a configured driver instance from a name + options
  (the four state-constraint drivers: my / lav / alm / admm).
* :mod:`recorder` -- :class:`~recorder.StateConstrainedRecorder`, the driver
  callback that books the outer KKT tests (and admm's stop-only adjoints) to
  ``t_kkt_s``, outside ``t_solve_net_s``, logs each stage's eps / sigma, and
  records the traces and alm / admm's primal--dual pairs.
* :mod:`calibrate` -- the ``eps*`` calibration of the s1 my / lav start modes.
"""

from .factory import build_solver
from .specs import SOLVER_NAMES, family_of, relevant_opt_keys, solver_metadata

__all__ = [
    "SOLVER_NAMES", "family_of", "relevant_opt_keys", "solver_metadata",
    "build_solver",
]
