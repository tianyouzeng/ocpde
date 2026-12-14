"""Construct a configured solver instance from a name + options.

The ``precond`` meta-knob (``"default"`` | ``"none"``, minres and newton only)
drives the e4 experiments: ``"none"`` swaps in an identity preconditioner --
for MINRES's default block preconditioner, or for NewtonNonlinear's whole
Newton-system block preconditioner.  It is consumed here (never passed to a
constructor verbatim) and participates in the config hash so ``default`` /
``none`` fork as distinct runs.  No solver records a history: the run's counts
come from public solver state and the recorder.

Solver/PDE compatibility is validated up front: ``minres`` / ``cg`` are
linear-PDE-only (constant KKT system / constant SPD reduced Hessian), while
``newton`` requires a :class:`PDENonlinear`.  The catalog never
produces an invalid pair; the guard makes accidental misuse fail loudly instead
of deep inside a solver.

``complementarity_scale`` (required, keyword-only) is the ``c`` of the KKT
criterion's control block ``r_c = u - clip(u + mu/c)``; the suite passes the
case's ``alpha`` throughout (see :mod:`experiments.common.kkt`).  Only minres
and newton consume it -- they *stop* on that criterion -- but it is required of
every call so a build site cannot drift from the scale the post-hoc metric
reports on; cg, gd, ncg and lbfgs stop on their own reduced-gradient test and
ignore it.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ocpde.linalg.fem_hilbert_translater import FEMSpaceHilbertOp
from ocpde.problems import PDELinear, PDENonlinear
from ocpde.solvers import Callback
from ocpde.solvers.cg import CG
from ocpde.solvers.linesearch import (
    GradientDescent,
    LBFGS,
    NCG,
)
from ocpde.solvers.minres import MINRES
from ocpde.solvers.minres_nonlinear import NewtonNonlinear

from .specs import merged_opts


def _identity_precond(r: NDArray) -> NDArray:
    return np.asarray(r, dtype=np.float64).reshape(-1).copy()


def _identity_newton_precond(r: NDArray, iter_current: NDArray) -> NDArray:
    """Return ``r`` unchanged: the identity Newton-system preconditioner.

    Matches NewtonNonlinear's ``(residual, iterate) -> vec`` signature.  Being
    SPD, it lets the ``linear_solver="auto"`` check keep MINRES, so the inner
    Krylov solves run unpreconditioned."""
    _ = iter_current
    return np.asarray(r, dtype=np.float64).reshape(-1).copy()


_LINEAR_ONLY = ("minres", "cg")


def _validate_solver_pde(name: str, problem: Any) -> None:
    """Fail loudly on a solver/PDE-type mismatch (see module docstring)."""
    pde = problem.pde
    if name in _LINEAR_ONLY and not isinstance(pde, PDELinear):
        raise ValueError(
            f"solver {name!r} requires a PDELinear (linear KKT "
            f"system); got {type(pde).__name__}.  Use 'newton' or the "
            "line-search solvers for e(y,u)=0 problems.")
    if name == "newton" and not isinstance(pde, PDENonlinear):
        raise ValueError(
            f"solver 'newton' requires a PDENonlinear; got "
            f"{type(pde).__name__}.  Use 'minres' for the linear problems.")


# Armijo initial step of gd and ncg.  A spec can override it per problem via the
# ``armijo_rho_init`` opt key.
_ARMIJO_SD_RHO_INIT = 100.0
_ARMIJO_SD_NAMES = ("gd", "ncg")


def _armijo_opts(name: str, o: dict[str, Any]) -> dict[str, Any] | None:
    """Return the ``stepsize_rule_opts`` of a line-search solver's Armijo run.

    Consumes (pops) the optional ``armijo_rho_init`` spec knob -- it is a
    factory-level option, not a solver-constructor kwarg.  Precedence: explicit
    knob > default.  ``None`` (rule defaults) for any non-Armijo rule."""
    rho = o.pop("armijo_rho_init", None)
    if o.get("stepsize_rule") != "armijo":
        return None
    if rho is None and name in _ARMIJO_SD_NAMES:
        rho = _ARMIJO_SD_RHO_INIT
    return None if rho is None else {"rho_init": float(rho)}


def build_solver(name: str, problem: Any, opts: dict[str, Any] | None = None,
                 *, complementarity_scale: float,
                 control_space: FEMSpaceHilbertOp | None = None,
                 callbacks: Iterable[Callback] = ()):
    """Build a configured solver instance.

    ``control_space``, built from the ``inner_product`` of cg, gd, ncg or lbfgs,
    replaces that option.  ``callbacks`` go to the solver unchanged; they
    observe the run and are not part of its configuration.
    """
    o = merged_opts(name, opts)
    _validate_solver_pde(name, problem)
    if control_space is not None:
        o["inner_product"] = control_space
    if name == "newton":
        precond = o.pop("precond", "default")
        newton_precond = (_identity_newton_precond if precond == "none"
                          else None)
        # Stop on the library's Hilbert-space relative KKT residual (the
        # reported/plotted metric); ``rtol`` is then the KKT relative tolerance.
        return NewtonNonlinear(problem=problem, newton_precond=newton_precond,
                               kkt_residual_mode="hilbert",
                               complementarity_scale=complementarity_scale,
                               verbose=False, callbacks=callbacks, **o)
    if name == "minres":
        precond = o.pop("precond", "default")
        block_precond = _identity_precond if precond == "none" else None
        # Stop on the library's linear-PDE relative KKT residual (the
        # reported/plotted metric), not the preconditioned algebraic residual;
        # ``rtol`` is then the KKT relative tolerance.
        return MINRES(problem=problem, block_precond=block_precond,
                          kkt_residual_mode="linear",
                          complementarity_scale=complementarity_scale,
                          callbacks=callbacks, **o)
    if name == "cg":
        return CG(problem=problem, callbacks=callbacks, **o)
    if name == "gd":
        return GradientDescent(problem=problem,
                                      stepsize_rule_opts=_armijo_opts(name, o),
                                      callbacks=callbacks, **o)
    if name == "ncg":
        return NCG(problem=problem,
                          stepsize_rule_opts=_armijo_opts(name, o),
                          callbacks=callbacks, **o)
    if name == "lbfgs":
        # An explicit ``armijo_rho_init`` still applies.
        return LBFGS(problem=problem,
                            stepsize_rule_opts=_armijo_opts(name, o),
                            callbacks=callbacks, **o)
    raise ValueError(f"unknown solver {name!r}.")
