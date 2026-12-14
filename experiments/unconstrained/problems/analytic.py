"""Generic manufactured-solution error plumbing (problem-independent).

The per-problem field formulas live in :mod:`ucd1`, :mod:`ucd2` and
:mod:`ucd3`; here a *projected* analytic solution ``(y*, u*, p*)`` becomes
the error report (via :func:`experiments.common.errors.field_errors`).
"""

from __future__ import annotations

from typing import Any, Callable

from numpy.typing import NDArray

from experiments.common.errors import field_errors

ErrorsFn = Callable[[NDArray, NDArray, NDArray], dict[str, float]]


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
