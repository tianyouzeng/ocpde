"""Armijo backtracking line search.

Backtracks ``rho <- shrink * rho`` from a first trial and accepts the first of
at most ``max_trials`` trials with

    phi(u + rho d) <= phi(u) + c1 * rho * <phi'(u), d>.

Only values of ``phi`` are queried, one forward solve per trial.  A direction
with ``<phi'(u), d> >= 0`` is rejected with ``rho = 0``.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray

from .base import LineSearchResult, StepsizeHistory, StepsizeRule
from ...utils.vector import as_vector


__all__ = ["ArmijoBacktracking"]


class ArmijoBacktracking(StepsizeRule):
    """Backtracking line search enforcing the Armijo condition.

    An exhausted budget returns ``accepted=False`` with an untested ``rho``,
    one shrink past the last trial.

    Parameters
    ----------
    rho_init : float
        Positive first trial.
    c1 : float
        Sufficient-decrease constant in ``(0, 1)``.
    shrink : float
        Backtracking factor in ``(0, 1)``.
    max_trials : int
        Positive maximum number of trials.
    grow : float, optional
        Positive factor; once a previous step exists the first trial is
        ``min(rho_init, grow * rho_prev)``.  ``None`` always starts from
        ``rho_init``.
    """

    requires_phi_value = True
    requires_grad_at_trial = False

    def __init__(
        self,
        rho_init: float = 1.0,
        c1: float = 1e-4,
        shrink: float = 0.5,
        max_trials: int = 30,
        grow: Optional[float] = None,
    ):
        if not (0.0 < c1 < 1.0):
            raise ValueError(f"Armijo c1 must lie in (0, 1); got {c1!r}.")
        if not (0.0 < shrink < 1.0):
            raise ValueError(
                f"Armijo shrink must lie in (0, 1); got {shrink!r}."
            )
        if rho_init <= 0.0:
            raise ValueError(
                f"Armijo rho_init must be positive; got {rho_init!r}."
            )
        if max_trials <= 0:
            raise ValueError(
                f"Armijo max_trials must be positive; got {max_trials!r}."
            )
        if grow is not None and grow <= 0.0:
            raise ValueError(
                f"Armijo grow must be positive or None; got {grow!r}."
            )
        self.rho_init = float(rho_init)
        self.c1 = float(c1)
        self.shrink = float(shrink)
        self.max_trials = int(max_trials)
        self.grow = None if grow is None else float(grow)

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
        """Return the first trial stepsize that satisfies the Armijo condition."""
        num_phi = 0
        if phi_k is None:
            phi_k = reduced.phi(u_k)
            num_phi += 1

        # g_k is a covector: the slope is the plain pairing, no mass.
        slope = float(as_vector(g_k) @ as_vector(d_k))
        if slope >= 0.0:
            # Not a descent direction: the solver resets (NCG, L-BFGS) or stops.
            return LineSearchResult(
                rho=0.0, accepted=False, num_phi_evals=num_phi
            )

        if self.grow is not None and history.rho_prev is not None:
            rho = min(self.rho_init, history.rho_prev * self.grow)
        else:
            rho = self.rho_init

        last_phi = None
        assert phi_k is not None
        for _ in range(self.max_trials):
            u_trial = as_vector(u_k) + rho * as_vector(d_k)
            phi_trial = reduced.phi(u_trial)
            num_phi += 1
            last_phi = phi_trial
            if phi_trial <= phi_k + self.c1 * rho * slope:
                return LineSearchResult(
                    rho=rho,
                    accepted=True,
                    num_phi_evals=num_phi,
                    new_phi=phi_trial,
                )
            rho *= self.shrink

        return LineSearchResult(
            rho=rho,
            accepted=False,
            num_phi_evals=num_phi,
            new_phi=last_phi,
        )
