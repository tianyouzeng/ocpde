"""Limited-memory BFGS on ``u -> J(S(u), u)`` for unconstrained OCPs.

Solves ``min_u phi(u) = J(S(u), u)``, with ``y = S(u)`` the solution of the
linear PDE ``K y = sum_k M_k u_k + f`` or of a nonlinear PDE ``e(y, u) = 0``,
along ``d_k = -H_k g_k``.  ``H_k`` is the inverse-Hessian approximation of the
two-loop recursion over the newest ``memory`` pairs
``(s_i, y_i) = (u_{i+1} - u_i, g_{i+1} - g_i)``.  The recursion uses the
Euclidean pairing of coefficient vectors with covectors; the control metric
``R`` enters only through the initial operator

    H_k^0 = gamma_k R^{-1},    gamma_k = <s, y> / <y, R^{-1} y>,

with ``(s, y)`` the newest pair, and ``H_k^0 = R^{-1}`` without a pair or when
either pairing is nonpositive (``R = I`` for ``inner_product="euclidean"``).

Unless the stepsize rule is strong Wolfe, a pair with
``<s, y> <= curvature_eps ||s|| ||y||_*`` is discarded to keep ``H_k`` positive
definite.  A non-descent direction clears the memory; a failed line search
clears it and retries once along ``-H^0 g_k``.
"""

from __future__ import annotations

import copy
from collections import deque
from collections.abc import Iterable, Mapping
from typing import Any, Callable, Optional, Union

import numpy as np
from numpy.typing import NDArray

from ...linalg.fem_hilbert_translater import FEMSpaceHilbertOp
from ...solvers.line_search import StepsizeHistory, StepsizeRule, StrongWolfe
from ...problems.discrete import OCProblem
from ...utils.stopping import relative_quantity
from ...utils.vector import as_vector
from ..callback import Callback, CallbackList
from .base import LineSearchSolverBase


__all__ = ["LBFGS"]


class LBFGS(LineSearchSolverBase):
    """Limited-memory BFGS for unconstrained OCPs with a linear or nonlinear PDE.

    :meth:`solve` returns ``[y | u | p]`` (length ``2*N_y + N_u``) with ``p`` the
    KKT-sign adjoint, and sets ``converged``, ``info`` (0 on convergence, else
    1), ``num_iter``, ``residual``, ``relative_residual`` and ``stop_reason``.
    It stops on ``||g_k||_* <= max(rtol * ||g_0||_*, atol)`` with the dual norm
    ``||g||_* = sqrt(g^T R^{-1} g)`` (``"converged"``), at ``max_iter``
    (``"max_iter"``), on a callback request (``"callback"``), and as
    ``"stagnated"`` when the line search fails again after the memory reset.
    Every :meth:`solve` restarts from ``iter_init`` with an empty memory.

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
    memory : int
        Number of pairs ``(s, y)`` kept; positive.
    stepsize_rule : {"wolfe", "armijo", "fixed", "bb1", "bb2"} | StepsizeRule
        Stepsize rule; ``"wolfe"`` uses ``c2 = 0.9`` and ``rho_init = 1`` (the
        unit quasi-Newton step) unless ``stepsize_rule_opts`` sets them, and a
        :class:`StrongWolfe` instance at ``rho_init="previous"`` runs as a copy
        at ``rho_init = 1``.  Any rule other than :class:`StrongWolfe` enables
        the curvature filter; a rule that evaluates ``phi`` needs ``obj.obj``.
    stepsize_rule_opts : dict, optional
        Options forwarded to the rule constructor when ``stepsize_rule`` is a
        string.
    inner_product : {"mass", "euclidean"} | FEMSpaceHilbertOp
        Control inner product of ``H^0``, the curvature filter and the stopping
        norm.
    H0_apply : callable, optional
        ``q -> H^0 q`` replacing ``gamma_k R^{-1}`` at every iteration, including
        the first and after a memory reset; ``None`` uses the scaled Riesz map.
    curvature_eps : float
        Threshold of the curvature filter; non-negative.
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

    _solver_tag = "LBFGS"

    def __init__(
        self,
        problem: OCProblem,
        iter_init=None,
        max_iter: int = 200,
        rtol: float = 0.0,
        atol: float = 1e-10,
        memory: int = 10,
        stepsize_rule: Union[str, StepsizeRule] = "wolfe",
        stepsize_rule_opts: Optional[Mapping[str, Any]] = None,
        inner_product: Union[str, FEMSpaceHilbertOp] = "mass",
        H0_apply: Optional[Callable[[NDArray], NDArray]] = None,
        curvature_eps: float = 1e-12,
        verbose: bool = False,
        record_history: bool = False,
        run_to_max_iter: bool = False,
        _skip_validation: bool = False,
        callbacks: Union[Iterable[Callback], CallbackList] = (),
    ):
        if memory <= 0:
            raise ValueError(f"memory must be a positive integer; got {memory!r}.")
        if curvature_eps < 0.0:
            raise ValueError(
                f"curvature_eps must be non-negative; got {curvature_eps!r}."
            )

        if isinstance(stepsize_rule, str) and stepsize_rule.lower() == "wolfe":
            stepsize_rule_opts = dict(stepsize_rule_opts) if stepsize_rule_opts else {}
            stepsize_rule_opts.setdefault("c2", 0.9)
            stepsize_rule_opts.setdefault("rho_init", 1.0)
        elif (isinstance(stepsize_rule, StrongWolfe)
              and stepsize_rule.rho_init == "previous"):
            # A copy: the caller's instance may serve another solver.
            stepsize_rule = copy.copy(stepsize_rule)
            stepsize_rule.rho_init = 1.0

        self._init_common(
            problem=problem,
            iter_init=iter_init,
            max_iter=max_iter,
            rtol=rtol,
            atol=atol,
            stepsize_rule=stepsize_rule,
            stepsize_rule_opts=stepsize_rule_opts,
            inner_product=inner_product,
            reduced_precond=None,  # the metric enters through H0
            verbose=verbose,
            skip_validation=_skip_validation,
            record_history=record_history,
            run_to_max_iter=run_to_max_iter,
            callbacks=callbacks,
        )

        self.memory = int(memory)
        self.curvature_eps = float(curvature_eps)
        self._user_H0_apply = H0_apply

        # ``(s, y, 1 / <s, y>, R^{-1} y or None)``, oldest first.
        self._pairs: deque = deque(maxlen=self.memory)

    # ------------------------------------------------------------------
    # H_k^0 apply
    # ------------------------------------------------------------------
    def _h0_apply(
        self, q: NDArray, s_last: Optional[NDArray], y_last: Optional[NDArray],
        riesz_y_last: Optional[NDArray] = None,
    ) -> NDArray:
        """Return ``H_k^0 q`` scaled by the newest pair ``(s_last, y_last)``.

        ``riesz_y_last``, when given, is ``R^{-1} y_last`` and skips that solve.
        """
        if self._user_H0_apply is not None:
            return as_vector(self._user_H0_apply(q))

        if s_last is None or y_last is None:
            return self.space.riesz(q)

        s = as_vector(s_last)
        y = as_vector(y_last)
        sy = float(s @ y)  # pairing: no R
        if sy <= 0.0:
            return self.space.riesz(q)

        R_inv_y = self.space.riesz(y) if riesz_y_last is None else riesz_y_last
        yRy = float(y @ R_inv_y)  # ||y||_*^2
        if yRy <= 0.0:
            return self.space.riesz(q)
        gamma = sy / yRy
        return gamma * self.space.riesz(q)

    # ------------------------------------------------------------------
    # Two-loop recursion
    # ------------------------------------------------------------------
    def _two_loop(self, g_k: NDArray) -> NDArray:
        """Return ``d_k = -H_k g_k`` by the two-loop recursion."""
        q = as_vector(g_k).copy()
        alphas: list[float] = []

        # Backward loop, newest pair first.
        pairs_list = list(self._pairs)
        for (s_i, y_i, rho_i, _) in reversed(pairs_list):
            a_i = rho_i * float(s_i @ q)
            alphas.append(a_i)
            q = q - a_i * y_i

        s_last, y_last, _, riesz_y_last = pairs_list[-1] if pairs_list else (None,) * 4
        r = self._h0_apply(q, s_last, y_last, riesz_y_last)

        # Forward loop, oldest pair first; ``alphas`` was built newest first.
        alphas.reverse()
        for ((s_i, y_i, rho_i, _), a_i) in zip(pairs_list, alphas):
            b_i = rho_i * float(y_i @ r)
            r = r + (a_i - b_i) * s_i

        return -as_vector(r)

    # ------------------------------------------------------------------
    # Curvature pair update
    # ------------------------------------------------------------------
    def _maybe_record_pair(
        self, s: NDArray, y: NDArray
    ) -> bool:
        """Store the pair ``(s, y)`` unless filtered out; return whether it was stored.

        The filter applies only to a rule other than :class:`StrongWolfe`; its
        Riesz solve ``R^{-1} y`` is kept with the pair for the ``H_0`` scaling.
        """
        sy = float(s @ y)
        riesz_y = None
        if not isinstance(self.stepsize_rule, StrongWolfe):
            riesz_y, y_dual_norm = self.space.riesz_and_dual_norm(y)
            threshold = self.curvature_eps * self.space.norm(s) * y_dual_norm
            if sy <= threshold:
                return False
        self._pairs.append((s.copy(), y.copy(), 1.0 / sy, riesz_y))
        return True

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def solve(self) -> NDArray:
        """Run L-BFGS and return ``[y | u | p]``."""
        self._callbacks.solve_begin(self)
        from time import perf_counter
        t0 = perf_counter()
        self._init_history()
        self._pairs.clear()

        u_k = self.iter_init.copy()
        if self.stepsize_rule.requires_phi_value:
            phi_k, g_k = self._grad_value(u_k)
        else:
            g_k, _, _ = self.reduced.grad(u_k)
            phi_k = float("nan")
        self.num_grad_evals += 1
        g0_norm = self.space.dual_norm(g_k)
        self._record_iter(t0, 0, g0_norm, phi=phi_k, memory_size=0,
                          u_norm=float(np.linalg.norm(u_k)))
        self._trace_iterate(u_k)

        history = StepsizeHistory(k=0)
        converged = False
        stagnated = False
        # Seeded so that a zero-iteration run reports the initial residual.
        g_next_norm = g0_norm

        if self.verbose:
            print(
                f"  [{self._solver_tag} it 000]  mem=0/{self.memory}  "
                f"||g||={g0_norm:.3e}  phi={phi_k:.6e}  "
                f"||u||={np.linalg.norm(u_k):.3e}"
            )

        last_iter = 0
        stopped = False
        for k in range(1, self.max_iter + 1):
            d_k = self._two_loop(g_k)

            # Not a descent direction (stale pairs): use ``-H^0 g_k``.
            if float(g_k @ d_k) >= 0.0:
                self._pairs.clear()
                d_k = self._two_loop(g_k)

            result = self.stepsize_rule(
                u_k, g_k, d_k, phi_k, self.reduced, self.space, history
            )
            self.num_phi_evals += result.num_phi_evals
            self.num_grad_evals += result.num_grad_evals
            if not result.accepted or result.rho <= 0.0:
                # Retry once with an empty memory.
                self._pairs.clear()
                d_k = self._two_loop(g_k)
                result = self.stepsize_rule(
                    u_k, g_k, d_k, phi_k, self.reduced, self.space, history
                )
                self.num_phi_evals += result.num_phi_evals
                self.num_grad_evals += result.num_grad_evals
                if not result.accepted or result.rho <= 0.0:
                    if self.run_to_max_iter:
                        last_iter = k
                        self._record_iter(t0, k, self.space.dual_norm(g_k),
                                          phi=phi_k,
                                          memory_size=len(self._pairs),
                                          u_norm=float(np.linalg.norm(u_k)))
                        self._trace_iterate(u_k)
                        continue
                    stagnated = True
                    break

            u_next = u_k + result.rho * d_k

            # Reuse the trial gradient a Wolfe search returns.
            if result.new_grad is not None:
                g_next = as_vector(result.new_grad)
                if self.stepsize_rule.requires_phi_value and result.new_phi is None:
                    phi_next = self.reduced.phi(u_next)
                    self.num_phi_evals += 1
                else:
                    phi_next = result.new_phi if result.new_phi is not None else float("nan")
            else:
                if self.stepsize_rule.requires_phi_value:
                    phi_next, g_next = self._grad_value(u_next)
                else:
                    g_next, _, _ = self.reduced.grad(u_next)
                    phi_next = float("nan")
                self.num_grad_evals += 1

            g_next_norm = self.space.dual_norm(g_next)

            s = u_next - u_k
            y = g_next - g_k
            self._maybe_record_pair(s, y)

            history = StepsizeHistory(
                u_prev=u_k.copy(),
                g_prev=as_vector(g_k).copy(),
                phi_prev=phi_k,
                rho_prev=result.rho,
                k=history.k + 1,
            )

            if self.verbose:
                print(
                    f"  [{self._solver_tag} it {k:03d}]  "
                    f"mem={len(self._pairs)}/{self.memory}  "
                    f"||g||={g_next_norm:.3e}  phi={phi_next:.6e}  "
                    f"rho={result.rho:.3e}  "
                    f"||u||={np.linalg.norm(u_next):.3e}"
                )

            last_iter = k
            self._record_iter(t0, k, g_next_norm, phi=phi_next,
                              rho=float(result.rho),
                              memory_size=len(self._pairs),
                              u_norm=float(np.linalg.norm(u_next)))
            self._trace_iterate(u_next)
            self.residual = g_next_norm
            self.relative_residual = relative_quantity(g_next_norm, g0_norm)
            stopped = self._callbacks.iteration(self, k, u_next)
            if self._is_converged(g_next_norm, g0_norm) and not self.run_to_max_iter:
                converged = True
                u_k = u_next
                break

            u_k = u_next
            phi_k = phi_next
            g_k = g_next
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
