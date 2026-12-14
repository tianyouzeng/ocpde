"""Nonlinear conjugate gradients on ``u -> J(S(u), u)`` for unconstrained OCPs.

Solves ``min_u phi(u) = J(S(u), u)``, with ``y = S(u)`` the solution of the
linear PDE ``K y = sum_k M_k u_k + f`` or of a nonlinear PDE ``e(y, u) = 0``,
along the directions

    d_0 = -z_0,    d_k = -z_k + beta_k d_{k-1},    z_k = P g_k,

with ``g_k = phi'(u_k)``, ``P`` the control preconditioner (by default the Riesz
map ``R^{-1}``) and

    FR  : beta = <z_k, g_k> / <z_{k-1}, g_{k-1}>,
    PR  : beta = <z_k, g_k - g_{k-1}> / <z_{k-1}, g_{k-1}>,
    PR+ : beta = max(0, PR),
    HS  : beta = <z_k, g_k - g_{k-1}> / <d_{k-1}, g_k - g_{k-1}>.

Each product pairs a coefficient vector with a gradient covector, so it is the
Euclidean dot product and ``<z, g> = g^T R^{-1} g = ||g||_*^2`` without any
``R``.  The direction is reset to ``-z_k`` by the restart rule, when
``<g_k, d_k> >= 0``, and when its line search fails.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Callable, Literal, Optional, Union

import numpy as np
from numpy.typing import NDArray

from ...linalg.fem_hilbert_translater import FEMSpaceHilbertOp
from ...solvers.line_search import StepsizeHistory, StepsizeRule
from ...problems.discrete import OCProblem
from ...utils.stopping import relative_quantity
from ...utils.vector import as_vector
from ..callback import Callback, CallbackList
from .base import LineSearchSolverBase


__all__ = ["NCG"]


class NCG(LineSearchSolverBase):
    """Nonlinear CG for unconstrained OCPs with a linear or nonlinear PDE.

    :meth:`solve` returns ``[y | u | p]`` (length ``2*N_y + N_u``) with ``p`` the
    KKT-sign adjoint, and sets ``converged``, ``info`` (0 on convergence, else
    1), ``num_iter``, ``residual``, ``relative_residual`` and ``stop_reason``.
    It stops on ``||g_k||_* <= max(rtol * ||g_0||_*, atol)`` with the dual norm
    ``||g||_* = sqrt(g^T R^{-1} g)`` (``"converged"``), at ``max_iter``
    (``"max_iter"``) or on a callback request (``"callback"``).  A failed line
    search along ``d_k`` is retried once along ``-z_k``; the iteration stops as
    ``"stagnated"`` when the retry fails, when the iterate does not move, or
    after ``stagnation_resets`` consecutive retries.  Every :meth:`solve` restarts
    from ``iter_init``.

    Parameters
    ----------
    problem : OCProblem
        Problem with a linear or nonlinear PDE and an objective providing
        ``obj_grad_state`` and ``obj_grad_control``.  A control box is ignored
        with a warning; a state constraint is rejected.
    iter_init : NDArray | dict, optional
        Initial control ``u``, a ``[y | u | p]`` array, or a dict with ``"u"``
        and an optional ``"y"`` that seeds the first forward solve of a
        nonlinear PDE.  Zeros by default.
    max_iter : int
        Maximum number of iterations.
    rtol : float
        Relative tolerance of the test ``||g_k||_* <= max(rtol * ||g_0||_*, atol)``.
    atol : float
        Absolute floor of that test.
    formula : {"FR", "PR", "PR+", "HS"}
        ``beta`` formula (module docstring); case-insensitive.
    stepsize_rule : {"wolfe", "armijo", "fixed", "bb1", "bb2"} | StepsizeRule
        Stepsize rule; ``"wolfe"`` uses ``c2 = 0.4`` unless
        ``stepsize_rule_opts`` sets it.  A rule that evaluates ``phi`` needs
        ``obj.obj``.
    stepsize_rule_opts : dict, optional
        Options forwarded to the rule constructor when ``stepsize_rule`` is a
        string.
    restart : {"powell", "off"} | int
        ``"powell"``: restart when ``|<g_k, z_{k-1}>| >= 0.1 <g_k, z_k>``; an
        integer ``n > 0``: every ``n`` iterations; ``"off"``: only the descent
        and line-search resets.
    stagnation_resets : int
        Number of consecutive iterations rescued by the ``-z_k`` retry after
        which the iteration stops as stagnated; positive.
    inner_product : {"mass", "euclidean"} | FEMSpaceHilbertOp
        Control inner product of the default ``P`` and of the stopping norm.
    reduced_precond : callable, optional
        Preconditioner ``g -> z`` on the control DOFs; ``None`` uses the Riesz
        map of ``inner_product``.
    verbose : bool
        Per-iteration printing.
    record_history : bool
        Record an :class:`IterationHistory`.
    run_to_max_iter : bool
        Ignore every early exit and run exactly ``max_iter`` iterations; a failed
        retry keeps the current iterate, and the control iterates are kept in
        ``iterate_trace``.
    _skip_validation : bool
        Skip the state-constraint guard and the control-box warning.
    callbacks : iterable of Callback
        Observers of the run (:mod:`ocpde.solvers.callback`).
        ``on_iteration`` gets the control ``u`` after accepted step ``k``;
        ``residual`` and ``relative_residual`` hold its stopping test.
    """

    _solver_tag = "NCG"

    def __init__(
        self,
        problem: OCProblem,
        iter_init=None,
        max_iter: int = 300,
        rtol: float=0.0,
        atol: float=1e-10,
        formula: Literal["FR", "PR", "PR+", "HS"] = "PR+",
        stepsize_rule: Union[str, StepsizeRule] = "wolfe",
        stepsize_rule_opts: Optional[Mapping[str, Any]] = None,
        restart: Union[Literal["powell", "off"], int] = "powell",
        stagnation_resets: int = 5,
        inner_product: Union[str, FEMSpaceHilbertOp] = "mass",
        reduced_precond: Optional[Callable[[NDArray], NDArray]] = None,
        verbose: bool = False,
        record_history: bool = False,
        run_to_max_iter: bool = False,
        _skip_validation: bool = False,
        callbacks: Union[Iterable[Callback], CallbackList] = (),
    ):
        formula = str(formula).upper()
        if formula not in ("FR", "PR", "PR+", "HS"):
            raise ValueError(
                f"NCG formula must be 'FR', 'PR', 'PR+', or 'HS'; got {formula!r}."
            )
        self.formula = formula

        if (
            isinstance(stepsize_rule, str)
            and stepsize_rule.lower() == "wolfe"
            and (stepsize_rule_opts is None or "c2" not in stepsize_rule_opts)
        ):
            stepsize_rule_opts = dict(stepsize_rule_opts) if stepsize_rule_opts else {}
            stepsize_rule_opts.setdefault("c2", 0.4)

        self._init_common(
            problem=problem,
            iter_init=iter_init,
            max_iter=max_iter,
            rtol=rtol,
            atol=atol,
            stepsize_rule=stepsize_rule,
            stepsize_rule_opts=stepsize_rule_opts,
            inner_product=inner_product,
            reduced_precond=reduced_precond,
            verbose=verbose,
            skip_validation=_skip_validation,
            record_history=record_history,
            run_to_max_iter=run_to_max_iter,
            callbacks=callbacks,
        )

        if int(stagnation_resets) <= 0:
            raise ValueError(
                f"stagnation_resets must be positive; got {stagnation_resets!r}."
            )
        self.stagnation_resets = int(stagnation_resets)

        if isinstance(restart, str):
            if restart.lower() not in ("powell", "off"):
                raise ValueError(
                    f"restart must be 'powell', 'off', or an int; got {restart!r}."
                )
            self.restart = restart.lower()
        elif isinstance(restart, int):
            if restart <= 0:
                raise ValueError(f"restart period must be positive; got {restart!r}.")
            self.restart = int(restart)
        else:
            raise TypeError(
                "restart must be 'powell', 'off', or an int; "
                f"got {type(restart).__name__}."
            )

    # ------------------------------------------------------------------
    # beta computation
    # ------------------------------------------------------------------
    def _beta(
        self,
        z_k: NDArray,
        g_k: NDArray,
        z_prev: NDArray,
        g_prev: NDArray,
        d_prev: NDArray,
    ) -> float:
        """Return ``beta`` of the selected formula; a zero denominator gives 0."""
        y = g_k - g_prev
        if self.formula == "FR":
            denom = float(np.dot(z_prev, g_prev))
            return float(np.dot(z_k, g_k)) / denom if denom != 0.0 else 0.0
        if self.formula == "PR":
            denom = float(np.dot(z_prev, g_prev))
            return float(np.dot(z_k, y)) / denom if denom != 0.0 else 0.0
        if self.formula == "PR+":
            denom = float(np.dot(z_prev, g_prev))
            beta = float(np.dot(z_k, y)) / denom if denom != 0.0 else 0.0
            return max(0.0, beta)
        if self.formula == "HS":
            denom = float(np.dot(d_prev, y))
            return float(np.dot(z_k, y)) / denom if denom != 0.0 else 0.0
        raise RuntimeError(f"unreachable: bad formula {self.formula!r}")

    # ------------------------------------------------------------------
    # Restart decision
    # ------------------------------------------------------------------
    def _should_restart(
        self,
        k: int,
        g_k: NDArray,
        g_prev: NDArray,
        z_k: NDArray,
        z_prev: NDArray,
    ) -> bool:
        """Return whether the direction after iteration ``k`` restarts at ``-z_k``.

        The Powell test pairs with the cached ``z = R^{-1} g``, so
        ``g_k^T z_prev = <g_k, g_{k-1}>_*`` and ``g_k^T z_k = ||g_k||_*^2``.
        """
        if self.restart == "off":
            return False
        if isinstance(self.restart, int):
            return (k % self.restart) == 0
        num = abs(float(np.dot(g_k, z_prev)))
        den = float(np.dot(g_k, z_k))
        # if den <= 0.0:
        #     return False
        return (num / den) >= 0.1

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def solve(self) -> NDArray:
        """Run nonlinear CG and return ``[y | u | p]``."""
        self._callbacks.solve_begin(self)
        from time import perf_counter
        t0 = perf_counter()
        self._init_history()
        u_k = self.iter_init.copy()

        if self.stepsize_rule.requires_phi_value:
            phi_k, g_k = self._grad_value(u_k)
        else:
            phi_k = float("nan")
            g_k, _, _ = self.reduced.grad(u_k)
        self.num_grad_evals += 1
        g0_norm, z_k = self._dual_norm_and_precond(g_k)
        self._record_iter(t0, 0, g0_norm, phi=phi_k,
                          u_norm=float(np.linalg.norm(u_k)))
        self._trace_iterate(u_k)
        if z_k is None:
            z_k = as_vector(self._precond_apply(g_k))
        d_k = -z_k

        history = StepsizeHistory(k=0)
        converged = False
        stagnated = False
        # Seeded so that a zero-iteration run reports the initial residual.
        g_next_norm = g0_norm
        restart_now = False
        consec_resets = 0   # consecutive line-search failures along d_k

        if self.verbose:
            print(
                f"  [{self._solver_tag} it 000]  formula={self.formula}  "
                f"||g||={g0_norm:.3e}  phi={phi_k:.6e}  "
                f"||u||={np.linalg.norm(u_k):.3e}"
            )

        last_iter = 0
        stopped = False
        for k in range(1, self.max_iter + 1):
            stepsize_result = self.stepsize_rule(
                u_k, g_k, d_k, phi_k, self.reduced, self.space, history
            )
            self.num_phi_evals += stepsize_result.num_phi_evals
            self.num_grad_evals += stepsize_result.num_grad_evals

            primary_failed = (
                not stepsize_result.accepted or stepsize_result.rho <= 0.0
            )
            if primary_failed:
                # Retry once along the preconditioned steepest descent.
                d_k = -z_k
                stepsize_result = self.stepsize_rule(
                    u_k, g_k, d_k, phi_k, self.reduced, self.space, history
                )
                self.num_phi_evals += stepsize_result.num_phi_evals
                self.num_grad_evals += stepsize_result.num_grad_evals
                if not stepsize_result.accepted or stepsize_result.rho <= 0.0:
                    if self.run_to_max_iter:
                        last_iter = k
                        self._record_iter(t0, k, self.space.dual_norm(g_k),
                                          phi=phi_k,
                                          u_norm=float(np.linalg.norm(u_k)))
                        self._trace_iterate(u_k)
                        d_k = -z_k
                        continue
                    stagnated = True
                    break
            consec_resets = consec_resets + 1 if primary_failed else 0

            u_next = u_k + stepsize_result.rho * d_k

            # Reuse the trial gradient a Wolfe search returns.
            if stepsize_result.new_grad is not None:
                g_next = as_vector(stepsize_result.new_grad)
                # SciPy can return the trial gradient without its phi value.
                if self.stepsize_rule.requires_phi_value and stepsize_result.new_phi is None:
                    phi_next = self.reduced.phi(u_next)
                    self.num_phi_evals += 1
                else:
                    phi_next = stepsize_result.new_phi if stepsize_result.new_phi is not None else float("nan")
            else:
                if self.stepsize_rule.requires_phi_value:
                    phi_next, g_next = self._grad_value(u_next)
                else:
                    g_next, _, _ = self.reduced.grad(u_next)
                    phi_next = float("nan")
                self.num_grad_evals += 1

            g_next_norm, z_next = self._dual_norm_and_precond(g_next)

            history = StepsizeHistory(
                u_prev=u_k.copy(),
                g_prev=as_vector(g_k).copy(),
                phi_prev=phi_k,
                rho_prev=stepsize_result.rho,
                k=history.k + 1,
            )

            if self.verbose:
                print(
                    f"  [{self._solver_tag} it {k:03d}]  formula={self.formula}  "
                    f"||g||={g_next_norm:.3e}  phi={phi_next:.6e}  "
                    f"rho={stepsize_result.rho:.3e}  "
                    f"restart={'Y' if restart_now else 'N'}  "
                    f"||u||={np.linalg.norm(u_next):.3e}"
                )

            last_iter = k
            self._record_iter(t0, k, g_next_norm, phi=phi_next,
                              rho=float(stepsize_result.rho),
                              restart_flag=float(restart_now),
                              u_norm=float(np.linalg.norm(u_next)))
            self._trace_iterate(u_next)
            self.residual = g_next_norm
            self.relative_residual = relative_quantity(g_next_norm, g0_norm)
            stopped = self._callbacks.iteration(self, k, u_next)
            if self._is_converged(g_next_norm, g0_norm) and not self.run_to_max_iter:
                converged = True
                u_k = u_next
                break
            # Stagnated: at the gradient floor of inexact solves each rescued
            # iteration costs a full backtracking budget for a vanishing step.
            if not self.run_to_max_iter and (
                np.array_equal(u_next, u_k)
                or consec_resets >= self.stagnation_resets
            ):
                stagnated = True
                u_k = u_next
                break

            if z_next is None:
                z_next = as_vector(self._precond_apply(g_next))
            restart_now = self._should_restart(k, g_next, g_k, z_next, z_k)
            if restart_now:
                d_next = -z_next
            else:
                beta = self._beta(z_next, g_next, z_k, g_k, d_k)
                d_next = -z_next + beta * d_k
                # Not a descent direction: restart.
                if float(np.dot(g_next, d_next)) >= 0.0:
                    d_next = -z_next
                    restart_now = True

            u_k = u_next
            phi_k = phi_next
            g_k = g_next
            z_k = z_next
            d_k = d_next
            if stopped:
                break

        self.iter = self._build_output(u_k)
        self.info = 0 if converged else 1
        self.num_iter = last_iter
        self.converged = converged
        self.residual = g_next_norm
        self.relative_residual = relative_quantity(g_next_norm, g0_norm)
        self.stop_reason = (
            "converged" if converged
            else "stagnated" if stagnated
            else "callback" if stopped else "max_iter"
        )
        self._finalize_history(self.stop_reason)
        self._callbacks.solve_end(self)
        return self.iter
