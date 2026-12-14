"""Problem definitions (the math) for the control-constrained suite.

* :mod:`analytic` -- generic plumbing for the manufactured solution: error
  reports and exact active-set fractions.
* :mod:`case`     -- :class:`ProblemCase`, the solver-agnostic bundle, whose
  :meth:`~case.ProblemCase.problem_for` forks the PDE wiring by solver family.
* :mod:`ccd1`     -- the elliptic problem.
* :mod:`ccd2`     -- the parabolic heat-equation problem, built through
  :mod:`ocpde.spacetime`.
* :mod:`ccd3`     -- the semilinear parabolic problem: Schloegl reaction, linear
  ``e_z u`` objective term, two-sided box, built through
  :mod:`ocpde.spacetime`'s nonlinear front-end with the IMEX time scheme.

The spatial FEM data per mesh level come from :mod:`experiments.common.spatial`.
"""

from .case import ProblemCase, build_case

__all__ = ["ProblemCase", "build_case"]
