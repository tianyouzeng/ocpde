"""Stopping test shared by all iterative solvers.

Every outer/inner iteration in ocpde stops with the same mixed
absolute / relative criterion

    ``residual <= max(rtol * reference, atol)``

where ``residual`` is the solver's convergence quantity (KKT residual,
gradient norm, Krylov residual, ...) and ``reference`` is a
solver-documented scaling (KKT residual at the origin ``w = 0``, the
initial gradient norm, ``||b||``, ...).  ``rtol = 0`` yields a purely
absolute test, ``atol = 0`` a purely relative one.  ``atol`` is also the
only guard against a degenerate ``reference ~ 0`` -- there is no
special-casing anywhere else, so a problem whose reference collapses
(an optimum at the origin, an all-zero data block) needs ``atol > 0``
or the test can only pass on an exactly-zero residual.

The outer solvers report the dimensionless quotient behind the test through
:func:`relative_quantity`, so that one number is comparable against one
``rtol`` whichever solver produced it.

This module lives in ``utils`` (not ``solvers``) so that the low-level
Krylov routines in :mod:`ocpde.linalg` can share it without importing
from the solver layer.
"""

from __future__ import annotations

import math

__all__ = ["stopping_target", "is_converged", "relative_quantity"]


def stopping_target(ref: float, rtol: float, atol: float) -> float:
    """Return the stopping threshold ``max(rtol * reference, atol)``.

    Exposed separately from :func:`is_converged` for callers that need
    the target value itself (e.g. inner-solver tolerance floors derived
    from the outer stopping target).
    """
    return max(rtol * ref, atol)


def is_converged(res: float, ref: float, rtol: float, atol: float) -> bool:
    """Return whether ``residual <= max(rtol * reference, atol)``."""
    return res <= stopping_target(ref, rtol, atol)


def relative_quantity(value: float, reference: float) -> float:
    """Return the scale-free ``value / reference``.

    The dimensionless companion of :func:`is_converged`: the number a caller
    compares against ``rtol``.  Applies to any nonnegative quantity measured
    against a nonnegative scale (a KKT residual against its reference, an
    iterate change against the iterate norm).

    Two degenerate inputs have a convention.  A zero reference carries no
    scale to divide by, so the absolute value passes through unchanged --
    consistent with :func:`is_converged`, whose test degenerates to
    ``value <= atol`` there.  A non-finite or negative input yields
    ``inf``, so a caller reducing several components with ``max`` cannot
    mistake a ``nan`` for a converged block.
    """
    if (
        not math.isfinite(value)
        or not math.isfinite(reference)
        or value < 0.0
        or reference < 0.0
    ):
        return float("inf")
    return value / reference if reference > 0.0 else value
