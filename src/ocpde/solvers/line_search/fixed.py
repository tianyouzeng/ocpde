"""Constant stepsize rule ``rho_k = rho``."""

from __future__ import annotations

from typing import Any, Optional

from numpy.typing import NDArray

from .base import LineSearchResult, StepsizeHistory, StepsizeRule


__all__ = ["FixedStep"]


class FixedStep(StepsizeRule):
    """Stepsize rule returning the same accepted ``rho`` on every call.

    Parameters
    ----------
    rho : float
        Positive stepsize.
    """

    requires_phi_value = False
    requires_grad_at_trial = False

    def __init__(self, rho: float = 1.0):
        if rho <= 0.0:
            raise ValueError(f"FixedStep rho must be positive; got {rho!r}.")
        self.rho = float(rho)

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
        """Return the fixed stepsize."""
        del u_k, g_k, d_k, phi_k, reduced, space, history
        return LineSearchResult(rho=self.rho, accepted=True)
