"""Stepsize-rule interface for the line-search solvers.

A rule picks ``rho_k > 0`` for the step ``u_{k+1} = u_k + rho_k d_k`` from the
iterate, the covector gradient ``g_k``, the direction ``d_k``, the reduced
functional ``phi(u) = J(S(u), u)``, the control space and a
:class:`StepsizeHistory`.  Line searches (Armijo, strong Wolfe) and
closed-form rules (fixed, Barzilai--Borwein) share the interface.  The
reduced functional and the control space are passed per call, so this package
imports neither.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

from numpy.typing import NDArray


__all__ = [
    "StepsizeHistory",
    "LineSearchResult",
    "StepsizeRule",
]


@dataclass
class StepsizeHistory:
    """State carried from one stepsize call to the next.

    ``u_prev`` and ``g_prev`` feed the Barzilai--Borwein differences;
    ``rho_prev`` caps the first trial of Armijo (with ``grow``) and is the
    default first trial of strong Wolfe.
    """

    u_prev: Optional[NDArray] = None
    g_prev: Optional[NDArray] = None
    phi_prev: Optional[float] = None
    rho_prev: Optional[float] = None
    k: int = 0


@dataclass
class LineSearchResult:
    """Outcome of one :class:`StepsizeRule` call.

    With ``accepted=False`` ``rho`` may be untested (``0`` for a non-descent
    direction) and the solver decides what to do.  On an accepted step
    ``new_phi`` and ``new_grad`` are ``phi`` and ``phi'`` at ``u + rho d`` when
    the rule already evaluated them, else ``None``.
    """

    rho: float
    accepted: bool
    num_phi_evals: int = 0
    num_grad_evals: int = 0
    new_phi: Optional[float] = None
    new_grad: Optional[NDArray] = None


class StepsizeRule(ABC):
    """Abstract stepsize rule.

    A subclass implements :meth:`__call__`.  ``requires_phi_value`` declares
    that the rule evaluates ``phi``, so the solver checks that ``obj.obj``
    exists; ``requires_grad_at_trial`` declares gradient evaluations at trial
    points.
    """

    requires_phi_value: bool = False
    requires_grad_at_trial: bool = False

    @abstractmethod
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
        """Return the stepsize for the step ``u_k + rho d_k``.

        ``g_k`` is a covector, so the slope is ``g_k @ d_k``.  ``phi_k`` may be
        ``None``; a rule that needs it evaluates ``reduced.phi(u_k)`` itself.
        ``space`` provides ``inner`` and ``riesz`` of the control space, and
        ``history`` is read-only.
        """
