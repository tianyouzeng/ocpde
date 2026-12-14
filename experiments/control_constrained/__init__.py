"""Control-constrained experiment suite (survey Section 3).

Experiments C1--C6 on CCD1 (elliptic), CCD2 (parabolic) and CCD3 (semilinear
parabolic) with the solver keys ``ssn``, ``ssn_exact``, ``uzawa``, ``admm``,
``admm_exact`` and ``cp``, on the shared :mod:`experiments.common` harness.  The
parabolic problems are built through :mod:`ocpde.spacetime`, and ADMM and CP
solve their spatial systems with CHOLMOD.  The code is layered into
``problems`` (the math), ``solvers`` (construction and instrumentation),
``metrics`` (measurements), ``harness`` (driver hooks, sweep and catalog) and
``report`` (figures and tables).

On CCD3, whose PDE is a ``PDENonlinear``, the factory builds the
nonlinear solver classes (``SSNNonlinear``, ``InexactUzawaNonlinear``,
``ADMMNonlinear``, ``CPNonlinear``) under the same keys, and every family
lowers time with the IMEX scheme (recorded per run as ``time_scheme``).
"""
