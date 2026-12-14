"""Problem definitions (the math) for the state-constrained suite.

* :mod:`spatial`    -- build-once P1-triangle FEM data per mesh level: the
  homogeneous-Dirichlet unit-square bundle shared by both problems, with a
  lazily-built Chebyshev-smoothed geometric multigrid.
* :mod:`case`       -- :class:`~case.StateConstrainedCase`, the solver-agnostic
  bundle whose :meth:`~case.StateConstrainedCase.problem_for` forks the PDE
  wiring by solver family.
* :mod:`scd1`       -- elliptic SCD1 with a known solution,
  alpha-parametric; each mesh discretizes its continuous data.
* :mod:`scd2`       -- a parabolic problem with a two-sided state bound, built
  through :mod:`ocpde.spacetime`.
"""

from .case import StateConstrainedCase, build_case

__all__ = ["StateConstrainedCase", "build_case"]
