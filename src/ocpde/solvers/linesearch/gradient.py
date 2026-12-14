"""Gradient descent on ``u -> J(S(u), u)`` for unconstrained OCPs.

Solves ``min_u phi(u) = J(S(u), u)``, with ``y = S(u)`` the solution of the
linear PDE ``K y = sum_k M_k u_k + f`` or of a nonlinear PDE ``e(y, u) = 0``, by

    u_{k+1} = u_k - rho_k P g_k,

with ``g_k = phi'(u_k)``, ``P`` the control preconditioner (by default the Riesz
map ``R^{-1}`` of the control inner product) and ``rho_k`` from a stepsize rule.
A step the rule cannot certify leaves the iterate unchanged, which stops the
iteration as stagnated.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Callable, Optional, Union

import numpy as np
from numpy.typing import NDArray

from ...linalg.fem_hilbert_translater import FEMSpaceHilbertOp
from ...solvers.line_search import StepsizeHistory, StepsizeRule
from ...problems.discrete import OCProblem
from ...utils.stopping import relative_quantity
from ...utils.vector import as_vector
from ..callback import Callback, CallbackList
from .base import LineSearchSolverBase


__all__ = ["GradientDescent"]


class GradientDescent(LineSearchSolverBase):
    """Gradient descent for unconstrained OCPs with a linear or nonlinear PDE.

    :meth:`solve` returns ``[y | u | p]`` (length ``2*N_y + N_u``) with ``p`` the
    KKT-sign adjoint, and sets ``converged``, ``info`` (0 on convergence, else
    1), ``num_iter``, ``residual``, ``relative_residual`` and ``stop_reason``.
    It stops on ``||g_k||_* <= max(rtol * ||g_0||_*, atol)`` with the dual norm
    ``||g||_* = sqrt(g^T R^{-1} g)`` (``"converged"``), when a step leaves the
    iterate unchanged (``"stagnated"``), at ``max_iter`` (``"max_iter"``) or on
    a callback request (``"callback"``); a warm start that already passes the
    test returns after zero iterations.  Every :meth:`solve` restarts from
    ``iter_init``.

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
    stepsize_rule : {"armijo", "wolfe", "fixed", "bb1", "bb2"} | StepsizeRule
        Stepsize rule; a rule that evaluates ``phi`` needs ``obj.obj``.
    stepsize_rule_opts : dict, optional
        Options forwarded to the rule constructor when ``stepsize_rule`` is a
        string.
    inner_product : {"mass", "euclidean"} | FEMSpaceHilbertOp
        Control inner product of the default ``P`` and of the stopping norm.
    reduced_precond : callable, optional
        Preconditioner ``g -> P g`` on the control DOFs; ``None`` uses the Riesz
        map of ``inner_product``.
    verbose : bool
        Per-iteration printing.
    record_history : bool
        Record an :class:`IterationHistory`.
    run_to_max_iter : bool
        Ignore every early exit and run exactly ``max_iter`` iterations; a
        non-finite step keeps the current iterate, and the control iterates are
        kept in ``iterate_trace``.
    _skip_validation : bool
        Skip the state-constraint guard and the control-box warning.
    callbacks : iterable of Callback
        Observers of the run (:mod:`ocpde.solvers.callback`).
        ``on_iteration`` gets the control ``u`` after step ``k``;
        ``residual`` and ``relative_residual`` hold its stopping test.
    """

    _solver_tag = "GDReduced"

    def __init__(
        self,
        problem: OCProblem,
        iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]] = None,
        max_iter: int = 500,
        rtol: float = 0.0,
        atol: float = 1e-10,
        stepsize_rule: Union[str, StepsizeRule] = "armijo",
        stepsize_rule_opts: Optional[Mapping[str, Any]] = None,
        inner_product: Union[str, FEMSpaceHilbertOp] = "mass",
        reduced_precond: Optional[Callable[[NDArray], NDArray]] = None,
        verbose: bool = False,
        record_history: bool = False,
        run_to_max_iter: bool = False,
        _skip_validation: bool = False,
        callbacks: Union[Iterable[Callback], CallbackList] = (),
    ):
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

    # ------------------------------------------------------------------
    # One iteration
    # ------------------------------------------------------------------
    def step(
        self,
        u_k: NDArray,
        history: StepsizeHistory,
        phi_k: Optional[float] = None,
        g_k: Optional[NDArray] = None,
        z_k: Optional[NDArray] = None,
    ) -> tuple[NDArray, float, NDArray, StepsizeHistory,
               Optional[float], Optional[NDArray]]:
        """Return ``(u_next, phi_k, g_k, history_next, phi_next, g_next)`` of one step.

        ``phi_k``, ``g_k`` and the preconditioned gradient ``z_k`` skip their
        evaluation when given; ``z_k`` is used only together with ``g_k``.
        ``phi_next`` and ``g_next`` are the rule's ``new_phi`` and ``new_grad``
        at an accepted ``u_next``, else ``None``.
        """
        u_arr = as_vector(u_k)
        if g_k is None:
            z_k = None
            if phi_k is None and self.stepsize_rule.requires_phi_value:
                phi_k, g_k = self._grad_value(u_arr)
            else:
                g_k, _, _ = self.reduced.grad(u_arr)

        d_k = -as_vector(self._precond_apply(g_k) if z_k is None else z_k)

        result = self.stepsize_rule(
            u_arr, g_k, d_k, phi_k, self.reduced, self.space, history
        )
        self.num_phi_evals += result.num_phi_evals
        self.num_grad_evals += result.num_grad_evals

        if not result.accepted or result.rho <= 0.0:
            # After an exhausted trial budget ``rho`` is untested: return ``u_k``
            # so that the loop stops as stagnated.
            return (u_arr, phi_k if phi_k is not None else float("nan"),
                    as_vector(g_k), history, None, None)

        u_next = u_arr + result.rho * d_k

        history_next = StepsizeHistory(
            u_prev=u_arr.copy(),
            g_prev=as_vector(g_k).copy(),
            phi_prev=phi_k,
            rho_prev=result.rho,
            k=history.k + 1,
        )
        return (u_next, phi_k if phi_k is not None else float("nan"),
                as_vector(g_k), history_next, result.new_phi, result.new_grad)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def solve(self) -> NDArray:
        """Run gradient descent and return ``[y | u | p]``."""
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
        g0_norm, z_k = self._dual_norm_and_precond(g_k)
        self.num_grad_evals += 1
        self._record_iter(t0, 0, g0_norm, phi=phi_k,
                          u_norm=float(np.linalg.norm(u_k)))
        self._trace_iterate(u_k)

        history = StepsizeHistory(k=0)
        converged = False
        stagnated = False
        # Seeded so that a zero-iteration run reports the initial residual.
        g_next_norm = g0_norm

        if self.verbose:
            print(
                f"  [{self._solver_tag} it 000]  "
                f"||g||={g0_norm:.3e}  phi={phi_k:.6e}  "
                f"||u||={np.linalg.norm(u_k):.3e}"
            )

        # Test the warm start first: the line search rejects the zero step at a
        # stationary point, which would be reported as stagnation.
        if self._is_converged(g0_norm, g0_norm) and not self.run_to_max_iter:
            self.iter = self._build_output(u_k)
            self.info = 0
            self.num_iter = 0
            self.converged = True
            self.residual = g0_norm
            self.relative_residual = relative_quantity(g0_norm, g0_norm)
            self.stop_reason = "converged"
            self._finalize_history(self.stop_reason)
            self._callbacks.solve_end(self)
            return self.iter

        last_iter = 0
        stopped = False
        for k in range(1, self.max_iter + 1):
            u_next, phi_at_uk, g_at_uk, history, phi_next, g_next = self.step(
                u_k, history, phi_k=phi_k, g_k=g_k, z_k=z_k
            )

            # At the rounding floor a rule can emit a non-finite step (BB's 0/0).
            if self.run_to_max_iter and not np.all(np.isfinite(u_next)):
                u_next = u_k.copy()
                g_next = None

            # Reuse the trial gradient a Wolfe search returns.
            if g_next is not None:
                g_next = as_vector(g_next)
                if self.stepsize_rule.requires_phi_value and phi_next is None:
                    phi_next = self.reduced.phi(u_next)
                    self.num_phi_evals += 1
                elif phi_next is None:
                    phi_next = float("nan")
            else:
                if self.stepsize_rule.requires_phi_value:
                    phi_next, g_next = self._grad_value(u_next)
                else:
                    g_next, _, _ = self.reduced.grad(u_next)
                    phi_next = float("nan")
                self.num_grad_evals += 1
            g_next_norm, z_next = self._dual_norm_and_precond(g_next)

            # No stepsize exists until a step is accepted: the first search
            # can fail.
            rho_prev = history.rho_prev
            if self.verbose:
                rho_text = "" if rho_prev is None else f"rho={rho_prev:.3e}  "
                print(
                    f"  [{self._solver_tag} it {k:03d}]  "
                    f"||g||={g_next_norm:.3e}  phi={phi_next:.6e}  "
                    f"{rho_text}||u||={np.linalg.norm(u_next):.3e}"
                )

            last_iter = k
            rho_aux = {} if rho_prev is None else {"rho": float(rho_prev)}
            self._record_iter(t0, k, g_next_norm, phi=phi_next, **rho_aux,
                              u_norm=float(np.linalg.norm(u_next)))
            self._trace_iterate(u_next)
            self.residual = g_next_norm
            self.relative_residual = relative_quantity(g_next_norm, g0_norm)
            stopped = self._callbacks.iteration(self, k, u_next)
            if self._is_converged(g_next_norm, g0_norm) and not self.run_to_max_iter:
                converged = True
                u_k = u_next
                break
            # Exact equality: ``np.allclose`` treats a small real step as zero
            # while ``||g||_*`` is still above a strict tolerance.
            if np.array_equal(u_next, u_k) and not self.run_to_max_iter:
                stagnated = True
                break

            u_k = u_next
            phi_k = phi_next
            g_k = g_next
            z_k = z_next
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
