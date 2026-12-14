"""State-constrained experiment suite (survey Section 4).

Benchmarks the four state-constraint drivers -- Moreau--Yosida (``my``),
Lavrentiev (``lav``), augmented Lagrangian (``alm``) and ADMM (``admm``) -- on
two model problems:

* **SCD1** (elliptic): homogeneous-Dirichlet unit square, lower state bound
  active on half the domain with a measure-valued multiplier (Lebesgue density
  plus a line measure on the interface), known analytic solution,
  alpha-parametric data.  Each mesh discretizes the continuous data (the P1
  loads of ``f`` and ``y_d``), so the errors are measured against the solution
  of the continuous problem and include the finite-element error -- except in
  the fixed-mesh eps study s4, which measures against the optimum of its
  discrete problem -- while the relative KKT residual is the discrete one (see
  :mod:`problems.scd1`).
* **SCD2** (parabolic, control on the whole domain, ``gamma = 1e-7``):
  two-sided state bound binding on the late time slabs, no analytic solution;
  assembled through the :mod:`ocpde.spacetime` facade.

Every run stops on the common state-box KKT criterion
(``kkt_residual_mode="linear"``), except the fixed-eps runs
(``stop_criterion="path"``), s2, which stops alm and admm on their own
relative primal--dual residual at the same tolerance, and s10, which disables
the outer stop (``rtol = 0``) and spends a fixed outer budget so accuracies
compare at equal outer work; the tolerances are those of :mod:`solvers.specs`.
The reported solve time ``t_solve_net_s`` excludes the stopping tests and any
per-iteration convergence trace (see :mod:`solvers.recorder`), and the
``eps*`` calibration of the s1 my/lav start-mode runs (``t_calib_s``, see
:mod:`solvers.calibrate`).

Layered into ``problems`` (the math), ``solvers`` (construction +
instrumentation), ``metrics`` (measurements), ``harness`` (driver hooks +
sweep + catalog) and ``report`` (figures + tables), on top of the shared
:mod:`experiments.common` harness.
"""
