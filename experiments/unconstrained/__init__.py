"""Unconstrained optimal-control experiment suite (survey Section 2).

Solvers for unconstrained PDE-constrained optimal control -- linear CG, gradient
descent, nonlinear CG and L-BFGS on the reduced functional of the control,
preconditioned MINRES on the linear KKT system, and inexact Newton with an
inner MINRES (``NewtonNonlinear``) on the semilinear one -- on the shared
:mod:`experiments.common` harness, layered into ``problems``, ``solvers``,
``metrics``, ``harness`` and ``report``.

The six experiment families run on an elliptic problem ``UCD1``, a parabolic
problem ``UCD2`` and, with the solvers newton / gd / ncg / lbfgs, a
semilinear parabolic problem ``UCD3``:

* **e1** method comparison       -- convergence traces (iter + time axes).
* **e2** mesh independence       -- iterations vs ``h = 2^-L`` (and vs ``tau``).
* **e3** regularization          -- iterations / time vs ``alpha``.
* **e4** preconditioning         -- preconditioner on/off for MINRES and for
  Newton's inner MINRES.
* **e5** line-search step-size   -- step-size rules x {gd, ncg, lbfgs}.
* **e6** discretization error    -- error vs ``h`` (and ``tau`` for parabolic).
"""
