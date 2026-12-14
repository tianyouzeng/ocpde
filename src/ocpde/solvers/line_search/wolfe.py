"""Strong Wolfe line search.

Finds ``rho > 0`` with

    phi(u + rho d) <= phi(u) + c1 * rho * <phi'(u), d>,
    |<phi'(u + rho d), d>| <= c2 * |<phi'(u), d>|,

``0 < c1 < c2 < 1``, by SciPy's ``scalar_search_wolfe2`` on the restriction of
the reduced functional to the line.  SciPy's first trial is ``min(1, amax)``, so
the search runs in ``alpha = rho / rho0``, in which both conditions are
unchanged, and starts at ``rho0`` (see ``rho_init``).
"""

from __future__ import annotations

import inspect
from typing import Any, Optional, Union

import numpy as np
from numpy.typing import NDArray

from .base import LineSearchResult, StepsizeHistory, StepsizeRule
from ...utils.vector import as_vector


__all__ = ["StrongWolfe"]


class StrongWolfe(StepsizeRule):
    """Strong Wolfe line search on SciPy's ``scalar_search_wolfe2``.

    A failed search returns ``accepted=False`` with the last cached trial, and
    so does one that runs out of ``max_trials``: SciPy then returns its last
    trial untested.  ``new_grad`` is set when the accepted step's gradient is
    still cached.

    Parameters
    ----------
    rho_init : float | "previous"
        Positive finite first trial of every search.  ``"previous"`` is the
        previous accepted step (1 before the first).
    c1 : float
        Sufficient-decrease constant, ``0 < c1 < c2``.
    c2 : float
        Curvature constant, ``c1 < c2 < 1``.
    max_trials : int
        Positive ``maxiter`` of the SciPy search.
    amax : float
        Upper bound on ``rho``.
    """

    requires_phi_value = True
    requires_grad_at_trial = True

    def __init__(
        self,
        rho_init: Union[float, str] = "previous",
        c1: float = 1e-4,
        c2: float = 0.9,
        max_trials: int = 25,
        amax: float = 1e10,
    ):
        if not (0.0 < c1 < c2 < 1.0):
            raise ValueError(
                f"StrongWolfe requires 0 < c1 < c2 < 1; got c1={c1!r}, "
                f"c2={c2!r}."
            )
        if isinstance(rho_init, str) and rho_init.lower() == "previous":
            rho_init = "previous"
        elif isinstance(rho_init, str) or not (np.isfinite(rho_init)
                                               and rho_init > 0.0):
            raise ValueError(
                "StrongWolfe rho_init must be positive and finite or 'previous'; "
                f"got {rho_init!r}."
            )
        if max_trials <= 0:
            raise ValueError(
                "StrongWolfe max_trials must be positive; got "
                f"{max_trials!r}."
            )
        self.rho_init = rho_init if isinstance(rho_init, str) else float(rho_init)
        self.c1 = float(c1)
        self.c2 = float(c2)
        self.max_trials = int(max_trials)
        self.amax = float(amax)
        self._scalar_search = self._import_scalar_search_wolfe2()
        # Read off the signature: a TypeError from phi or grad must reach the caller.
        self._search_takes_maxiter = (
            "maxiter" in inspect.signature(self._scalar_search).parameters
        )

    @staticmethod
    def _import_scalar_search_wolfe2():
        """Return SciPy's ``scalar_search_wolfe2`` from the module that holds it."""
        try:
            from scipy.optimize._linesearch import scalar_search_wolfe2  # type: ignore
            return scalar_search_wolfe2
        except ImportError:
            pass
        try:
            from scipy.optimize.linesearch import scalar_search_wolfe2  # type: ignore
            return scalar_search_wolfe2
        except ImportError:
            pass
        from scipy.optimize import line_search  # type: ignore
        return getattr(line_search, "scalar_search_wolfe2")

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
        """Return a stepsize that satisfies the strong Wolfe conditions."""
        del space  # the curvature test uses the plain covector pairing
        u_arr = as_vector(u_k)
        d_arr = as_vector(d_k)
        g_arr = as_vector(g_k)

        slope0 = float(np.dot(g_arr, d_arr))
        if slope0 >= 0.0:
            # Not a descent direction: reject before calling SciPy.
            return LineSearchResult(
                rho=0.0, accepted=False, num_phi_evals=0, num_grad_evals=0
            )

        num_phi = 0
        num_grad = 0
        if phi_k is None:
            phi_k = reduced.phi(u_arr)
            num_phi += 1

        if self.rho_init == "previous":
            rho0 = float(history.rho_prev) if history.rho_prev else 1.0
        else:
            rho0 = self.rho_init
        # Trial points are formed like the solver's step, u + (rho0*alpha)*d, so the
        # returned phi and gradient, and a memo keyed on u, belong to it exactly.

        # One-slot cache of (alpha, phi, grad): SciPy re-queries the same alpha.
        cache: dict = {"alpha": None, "phi": None, "grad": None}

        def phi_alpha(alpha: float) -> float:
            nonlocal num_phi
            if cache["alpha"] == alpha and cache["phi"] is not None:
                return float(cache["phi"])
            val = reduced.phi(u_arr + (rho0 * alpha) * d_arr)
            num_phi += 1
            cache["alpha"] = alpha
            cache["phi"] = float(val)
            cache["grad"] = None
            return float(val)

        def dphi_alpha(alpha: float) -> float:
            nonlocal num_grad
            if cache["alpha"] == alpha and cache["grad"] is not None:
                return rho0 * float(np.dot(as_vector(cache["grad"]), d_arr))
            g_new, _, _ = reduced.grad(u_arr + (rho0 * alpha) * d_arr)
            num_grad += 1
            cache["alpha"] = alpha
            cache["grad"] = as_vector(g_new).copy()
            # Drops the cached phi: a later phi query at this alpha re-solves.
            cache["phi"] = None
            return rho0 * float(np.dot(as_vector(cache["grad"]), d_arr))

        search_opts = dict(phi0=float(phi_k), derphi0=rho0 * slope0, c1=self.c1,
                           c2=self.c2, amax=self.amax / rho0)
        if self._search_takes_maxiter:
            search_opts["maxiter"] = self.max_trials
        alpha_star, phi_star, _, derphi_star = self._scalar_search(
            phi_alpha, dphi_alpha, **search_opts
        )

        # Out of trials, SciPy returns its last trial untested, with derphi_star None.
        if (alpha_star is None or derphi_star is None or alpha_star <= 0.0
                or not np.isfinite(alpha_star)):
            # Failure: return the last cached trial.
            fallback = cache["alpha"] if cache["alpha"] is not None else 1.0
            return LineSearchResult(
                rho=rho0 * float(fallback) if fallback and fallback > 0.0 else 0.0,
                accepted=False,
                num_phi_evals=num_phi,
                num_grad_evals=num_grad,
                new_phi=cache["phi"],
                new_grad=cache["grad"],
            )

        new_grad = None
        if cache["alpha"] == alpha_star and cache["grad"] is not None:
            new_grad = as_vector(cache["grad"]).copy()
        return LineSearchResult(
            rho=rho0 * float(alpha_star),
            accepted=True,
            num_phi_evals=num_phi,
            num_grad_evals=num_grad,
            new_phi=None if phi_star is None else float(phi_star),
            new_grad=new_grad,
        )
