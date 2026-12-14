"""Generic manufactured-solution plumbing (problem-independent).

The per-problem field formulas live in :mod:`ccd1` / :mod:`ccd2` /
:mod:`ccd3`; this module turns a *projected* analytic solution ``(y*, u*, p*)``
into an error report (via :func:`experiments.common.errors.field_errors`) and a
per-iteration trace evaluator, and gives the nodal active-set fractions of the
exact control (the C4 x-axis of CCD1 and CCD2).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from numpy.typing import NDArray

from experiments.common.errors import field_errors, gram_norm

ErrorsFn = Callable[[NDArray, NDArray, NDArray], dict[str, float]]
# Lightweight per-iteration errors: (y, u, p) -> (err_u_rel, err_y_rel, err_p_rel).
TraceErrorsFn = Callable[[NDArray, NDArray, NDArray], tuple[float, float, float]]

_ACTIVE_TOL = 1e-9


def make_errors_fn(
    y_star: NDArray,
    u_star: NDArray,
    p_star: NDArray,
    mass: Any,
    stiffness: Any,
    time_weight: float = 1.0,
) -> ErrorsFn:
    """Build ``(y_h, u_h, p_h) -> {err_*}`` against the projected solution.

    ``mass`` / ``stiffness`` are the consistent-mass and stiffness Grams (for
    parabolic problems, their space-time block-diagonal replications), and
    ``time_weight`` is ``tau`` for the Bochner norms (``1.0`` for elliptic).
    """
    def errors_fn(y_h: NDArray, u_h: NDArray, p_h: NDArray) -> dict[str, float]:
        out: dict[str, float] = {}
        out.update(field_errors("y", y_h, y_star, mass, stiffness, time_weight))
        out.update(field_errors("u", u_h, u_star, mass, stiffness, time_weight))
        out.update(field_errors("p", p_h, p_star, mass, stiffness, time_weight))
        return out

    return errors_fn


def make_trace_errors_fn(
    y_star: NDArray,
    u_star: NDArray,
    p_star: NDArray,
    mass: Any,
    time_weight: float = 1.0,
) -> TraceErrorsFn:
    """Build ``(y_h, u_h, p_h) -> (err_u_rel, err_y_rel, err_p_rel)`` for traces.

    Relative ``L^2`` errors only (consistent mass, Bochner ``tau`` weight), one
    Gram mat-vec per field; the reference norms are computed at the first call.
    """
    refs: dict[str, float] = {}

    def _refs() -> dict[str, float]:
        if not refs:
            refs.update(
                y=gram_norm(y_star, mass, time_weight),
                u=gram_norm(u_star, mass, time_weight),
                p=gram_norm(p_star, mass, time_weight),
            )
        return refs

    def _rel(approx: NDArray, exact: NDArray, ref: float) -> float:
        if ref <= 0.0:
            return float("nan")
        e = np.asarray(approx, dtype=np.float64).reshape(-1) - exact
        return gram_norm(e, mass, time_weight) / ref

    def trace_errors(y_h: NDArray, u_h: NDArray, p_h: NDArray):
        r = _refs()
        return (_rel(u_h, u_star, r["u"]),
                _rel(y_h, y_star, r["y"]),
                _rel(p_h, p_star, r["p"]))

    return trace_errors


def exact_active_fractions(
    u_star: NDArray, lower: float, upper: float, tol: float = _ACTIVE_TOL
) -> dict[str, float]:
    """Return the fractions of the exact control at the lower / upper bound."""
    u = np.asarray(u_star, dtype=np.float64).reshape(-1)
    act_lo = float(np.mean(u <= lower + tol))
    act_hi = float(np.mean(u >= upper - tol))
    return {
        "active_frac_exact_lower": act_lo,
        "active_frac_exact_upper": act_hi,
        "active_frac_exact": act_lo + act_hi,
    }
