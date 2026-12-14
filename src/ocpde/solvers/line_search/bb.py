"""Barzilai--Borwein stepsize rules.

With ``s = u_k - u_{k-1}``, the covector difference ``y = g_k - g_{k-1}`` and
``R`` the mass of the control inner product,

    rho^{BB1} = <s, s>_R / <s, y>,    rho^{BB2} = <s, y> / <y, R^{-1} y>,

clamped to ``[rho_min, rho_max]``.  The fallback rule takes the first
iteration, a failed curvature test ``<s, y> > 0`` (possible on a nonconvex
problem) and any quotient that is not finite and positive.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

import numpy as np
from numpy.typing import NDArray

from .armijo import ArmijoBacktracking
from .base import LineSearchResult, StepsizeHistory, StepsizeRule
from ...utils.vector import as_vector


__all__ = ["BarzilaiBorwein"]


class BarzilaiBorwein(StepsizeRule):
    """Two-point Barzilai--Borwein stepsize rule.

    A BB step is always accepted.  The rule takes ``requires_phi_value`` and
    ``requires_grad_at_trial`` from its fallback.

    Parameters
    ----------
    variant : {"bb1", "bb2"}
        ``"bb1"``: the long step ``<s, s>_R / <s, y>``; ``"bb2"``: the short
        step ``<s, y> / <y, R^{-1} y>``.
    fallback : StepsizeRule, optional
        Rule for the first iteration and for a rejected BB quotient; ``None``
        uses :class:`ArmijoBacktracking` with its defaults.
    rho_min : float
        Positive lower clamp of the BB step.
    rho_max : float
        Upper clamp, greater than ``rho_min``.
    """

    requires_phi_value = False  # overridden per instance from the fallback
    requires_grad_at_trial = False

    def __init__(
        self,
        variant: Literal["bb1", "bb2"] = "bb1",
        fallback: Optional[StepsizeRule] = None,
        rho_min: float = 1e-10,
        rho_max: float = 1e10,
    ):
        if variant not in ("bb1", "bb2"):
            raise ValueError(
                f"BarzilaiBorwein variant must be 'bb1' or 'bb2'; got {variant!r}."
            )
        if rho_min <= 0.0 or rho_max <= rho_min:
            raise ValueError(
                f"BarzilaiBorwein requires 0 < rho_min < rho_max; got "
                f"rho_min={rho_min!r}, rho_max={rho_max!r}."
            )
        self.variant = variant
        self.fallback = fallback if fallback is not None else ArmijoBacktracking()
        self.rho_min = float(rho_min)
        self.rho_max = float(rho_max)
        # The solver's checks must cover what the fallback evaluates.
        self.requires_phi_value = bool(getattr(self.fallback, "requires_phi_value", False))
        self.requires_grad_at_trial = bool(
            getattr(self.fallback, "requires_grad_at_trial", False)
        )

    def __call__(
        self,
        u_k: NDArray,
        g_k: NDArray,
        d_k: NDArray,
        phi_k: Optional[float],
        reduced: Any,
        space: Any,
        history: StepsizeHistory,
    ) -> LineSearchResult:
        """Return the clamped BB stepsize, or the fallback's result."""
        if history.u_prev is None or history.g_prev is None:
            return self.fallback(u_k, g_k, d_k, phi_k, reduced, space, history)

        u_arr = as_vector(u_k)
        g_arr = as_vector(g_k)
        u_prev = as_vector(history.u_prev)
        g_prev = as_vector(history.g_prev)

        s = u_arr - u_prev
        y = g_arr - g_prev

        # y is a covector difference: plain pairing, no R.
        sy = float(s @ y)
        if not np.isfinite(sy) or sy <= 0.0:
            return self.fallback(u_k, g_k, d_k, phi_k, reduced, space, history)

        if self.variant == "bb1":
            ss_R = float(space.inner(s, s))
            rho = ss_R / sy
        else:  # "bb2"
            riesz_y = as_vector(space.riesz(y))
            yRy = float(y @ riesz_y)
            if not np.isfinite(yRy) or yRy <= 0.0:
                return self.fallback(u_k, g_k, d_k, phi_k, reduced, space, history)
            rho = sy / yRy

        if not np.isfinite(rho) or rho <= 0.0:
            return self.fallback(u_k, g_k, d_k, phi_k, reduced, space, history)

        rho = float(np.clip(rho, self.rho_min, self.rho_max))
        return LineSearchResult(rho=rho, accepted=True)
