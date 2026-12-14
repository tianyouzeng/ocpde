"""Lavrentiev regularization driver for state-constrained OCPs.

Replaces the state box of ``min J(y, u)  s.t.  E(y, u) = 0,  y_a <= y <= y_b``
by the mixed control--state constraint

    y_a <= y + eps*u <= y_b,

whose multiplier is an ``L^2`` function rather than a measure, and solves the
regularized problem by :class:`~.subproblem.LavrentievSSN` along a decreasing
``eps``-path, each stage warm-started from the previous one.  ``u_eps -> u*``
only as ``eps -> 0``: a stage satisfies the mixed constraint and violates the
true box by ``O(eps)``.  After every stage the driver therefore evaluates the
original problem's KKT criterion
(:class:`~ocpde.solvers.kkt_hilbert.KKTStopCritSC`), whose
control block carries the ``O(eps)`` bias ``eps * W sigma``; it gates the path
under ``stop_criterion="kkt"``/``"native"`` and is only reported under
``"path"``.

A control box, and a control that does not live on the state DOFs, are not
supported.  The mixed Schur preconditioner carries an active-set state shift of
order ``1/eps^2``, so the wired spatial preconditioner bounds how small ``eps``
can go.  A large ``decay`` moves the mixed active set far in one stage; weakly
active DOFs with nearly dependent constraint rows then give huge Newton steps
and the stage can cycle between two active sets until ``max_iter``.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping, Sequence
from timeit import default_timer as timer
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional, Union

import numpy as np
from numpy.typing import NDArray

from ...problems.discrete import OCProblem
from ...problems.pde.nonlinear import PDENonlinear
from ...utils.validation import nonnegative_finite, positive_finite
from ...utils.vector import as_vector
from ..base import Solver
from ..callback import Callback, CallbackList
from ..kkt_hilbert import make_state_kkt_criterion, KKTResultSC
from .subproblem import LavrentievSSN, validate_lavrentiev_problem

if TYPE_CHECKING:
    from ...diagnostics import IterationHistory


__all__ = ["Lavrentiev"]


#: Initial ``eps`` of the ``"geometric"`` rule and of a callable rule.
DEFAULT_EPS_INIT = 1e-2


class Lavrentiev(Solver):
    """Lavrentiev ``eps``-continuation driver for state-constrained OCPs.

    :meth:`solve` returns ``[y | u | p | lam]`` (length ``2*N_y + 2*N_u``) with
    ``lam = 0``; the state multiplier ``sigma`` is :attr:`state_multiplier_opt`
    and its covector ``W sigma`` (``J_y + E_y^T p + W sigma = 0``) is
    :attr:`state_multiplier_covector_opt`.  Under ``stop_criterion="kkt"`` or
    ``"native"``, ``converged`` means the outer KKT criterion passed, whatever
    the last stage's own flag, ``stop_reason`` is ``"kkt_converged"`` or
    ``"kkt_not_reached"`` and :attr:`relative_residual` is the outer merit.
    Under ``"path"``, ``converged`` means the schedule ended on a converged
    stage (``"converged"`` or ``"subproblem_not_converged"``) and
    :attr:`relative_residual` is that stage's.  ``"max_iter"``, ``"callback"``,
    ``"nonfinite_subproblem"`` and ``"invalid_eps_update"`` occur in every mode;
    the last two warn and keep the last finite stage.  Every :meth:`solve`
    starts from ``iter_init``.

    Parameters
    ----------
    problem : OCProblem
        Problem with a linear or nonlinear PDE, a state box, no control box and
        one control block aligned with the state.  Without a ``newton_precond``
        in ``subproblem_solver_opts`` it must wire ``pde.precond``
        (``pde.linearized_state_precond`` for a nonlinear PDE).
    eps : float | Sequence[float] | "geometric" | callable | None
        Schedule.  ``"geometric"`` (also ``None``):
        ``eps <- max(eps / decay, min)`` until ``min`` is reached; a float: one
        stage; a strictly decreasing sequence: its entries in turn; a callable
        ``(eps, violation, subproblem_residual, stage) -> eps``: applied after
        every stage from ``DEFAULT_EPS_INIT``, with ``violation`` the true box
        violation ``kkt_feas`` and ``stage`` 0-based, without floor or
        monotonicity checks.  A new ``eps`` not below the current one (relative
        ``1e-9``) ends the path.
    eps_update_param : dict, optional
        Parameters of ``"geometric"`` (ignored with a warning otherwise):
        ``init`` (``1e-2``), ``decay`` (``10``, ``> 1``) and ``min`` (``1e-8``,
        at most ``init``; ``None`` lifts the floor).
    iter_init : NDArray | dict, optional
        Initial ``[y, u, p, state_multiplier]`` (length ``3*N_y + N_u``) of the
        first stage, or a dict with any of these keys (missing blocks zero).
        Zeros by default.
    max_iter : int
        Maximum number of ``eps``-stages.
    rtol : float
        Relative tolerance of the outer KKT test and default of every stage.
    atol : float
        Absolute floor of those tests; pass ``atol > 0`` when the references
        can vanish (an optimum at ``u* = 0``).
    subproblem_solver_opts : dict, optional
        Options forwarded to :class:`~.subproblem.LavrentievSSN`; ``problem``,
        ``eps``, ``iter_init``, ``penalty_weights`` and ``callbacks`` are
        rejected.
    penalty_weights : "state_lump" | NDArray
        Diagonal state metric ``W`` of the multiplier covector and of the outer
        feasibility norm; a space-time problem must pass
        ``layout.tau * pde.state_lump_diag``.
    stop_criterion : {"kkt", "native", "path"}
        ``"kkt"`` and ``"native"`` stop once the original problem's KKT
        criterion passes, with candidate multiplier ``mu = -(J_y + E_y^T p)``
        or ``W sigma``; ``"path"`` runs the schedule to its end and only
        reports the criterion.
    kkt_residual_mode : {"hilbert", "linear"}
        Reference set of that criterion; ``"linear"`` needs a linear PDE.
    complementarity_scale : float
        Step ``c`` of the criterion's control block ``u - P_[a,b](u + mu_c/c)``;
        that block carries the ``O(eps)`` bias, so ``c`` sets how small ``eps``
        must become to certify.
    verbose : bool
        Per-stage printing.
    record_history : bool
        Record a per-stage :class:`IterationHistory` with merit
        :attr:`relative_residual`.
    callbacks : iterable of Callback
        Observers of the run (:mod:`ocpde.solvers.callback`), also handed to
        every stage's backend; a backend stopped by a callback is an
        unconverged stage.  ``on_iteration`` gets the backend's
        ``[y, u, p, sigma]`` of finite stage ``k``; ``relative_residual``,
        ``metrics``, ``last_kkt`` and ``outer_kkt`` hold its stopping test.
        The path's own end at that stage wins over a stop request.
    """

    _EPS_KEYS = {"geometric": frozenset({"init", "decay", "min"})}

    def __init__(
        self,
        problem: OCProblem,
        eps: Optional[
            Union[
                float,
                Sequence[float],
                Literal["geometric"],
                Callable[[float, float, float, int], float],
            ]
        ] = None,
        eps_update_param: Optional[Mapping[str, Any]] = None,
        iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]] = None,
        max_iter: int = 8,
        rtol: float = 1e-5,
        atol: float = 0.0,
        subproblem_solver_opts: Optional[Mapping[str, Any]] = None,
        penalty_weights: Union[str, NDArray] = "state_lump",
        stop_criterion: str = "kkt",
        kkt_residual_mode: str = "hilbert",
        complementarity_scale: float = 1.0,
        verbose: bool = True,
        record_history: bool = False,
        callbacks: Union[Iterable[Callback], CallbackList] = (),
    ):
        validate_lavrentiev_problem(problem, "Lavrentiev")
        self.problem = problem
        self._callbacks = CallbackList(callbacks)
        pde = problem.pde

        self.eps0 = self._resolve_eps(eps, eps_update_param)
        self.eps: float = self.eps0

        self.max_iter = int(max_iter)
        if self.max_iter < 1:
            raise ValueError(
                f"max_iter must be a positive integer; got {max_iter!r}."
            )
        self.rtol = nonnegative_finite(rtol, "rtol")
        self.atol = nonnegative_finite(atol, "atol")
        self.subproblem_solver_opts = self._configure_subproblem_opts(
            problem, subproblem_solver_opts
        )
        self.penalty_weights = LavrentievSSN._resolve_penalty_weights(
            penalty_weights, pde
        )

        if stop_criterion not in ("path", "kkt", "native"):
            raise ValueError(
                f"stop_criterion must be 'kkt', 'native' or 'path'; got "
                f"{stop_criterion!r}."
            )
        self.stop_criterion = stop_criterion
        self.kkt_residual_mode = kkt_residual_mode
        self.complementarity_scale = float(complementarity_scale)
        self._outer_criterion = make_state_kkt_criterion(
            self.kkt_residual_mode, problem, self.penalty_weights,
            complementarity_scale=self.complementarity_scale,
            callbacks=self._callbacks, owner=self,
        )

        self.verbose = bool(verbose)
        self.record_history = bool(record_history)

        self._num_state_dof = int(pde.num_state_dof)
        self._num_control_dof = int(pde.num_control_dof)
        self.iter_init = self._normalize_iter_init(iter_init)

        # Populated/reset by solve(); one "iteration" is one eps-stage.
        self.converged = False
        self.num_iters: int = 0
        self.stop_reason: Optional[str] = None
        self.last_iter: Optional[int] = None
        self.last_kkt: Any = None
        self.relative_residual: Optional[float] = None
        self.metrics: dict[str, float] = {}
        self.outer_kkt: Optional[KKTResultSC] = None
        self.history: Optional["IterationHistory"] = None
        self.iter: Optional[NDArray] = None
        self.y_opt: Optional[NDArray] = None
        self.u_opt: Optional[NDArray] = None
        self.p_opt: Optional[NDArray] = None
        self.lam_opt: Optional[NDArray] = None
        self.state_multiplier_opt: Optional[NDArray] = None
        self.state_multiplier_covector_opt: Optional[NDArray] = None
        self.last_backend: Optional[LavrentievSSN] = None
        self.total_subproblem_iters = 0

    # ------------------------------------------------------------------
    # eps schedule
    # ------------------------------------------------------------------
    def _resolve_eps(
        self, eps: Any, eps_update_param: Optional[Mapping[str, Any]]
    ) -> float:
        """Set ``self._eps_rule`` from ``eps`` and return the initial ``eps``.

        Call ONLY when constructing.  Every form becomes a stateless rule
        ``(eps, violation, residual, stage) -> eps``; a value ``>= eps`` ends
        the path.
        """
        self._eps_rule: Callable[[float, float, float, int], float]

        if eps is None:
            eps = "geometric"

        if isinstance(eps, str):
            kind = eps.lower()
            if kind not in self._EPS_KEYS:
                raise ValueError(
                    "eps must be a positive float, a strictly decreasing "
                    "sequence, a callable rule, or "
                    f"{sorted(self._EPS_KEYS)}; got {eps!r}."
                )
            spec = dict(eps_update_param or {})
            unknown = set(spec) - self._EPS_KEYS[kind]
            if unknown:
                raise ValueError(
                    f"eps_update_param keys {sorted(unknown)} are not "
                    f"accepted by the {kind!r} rule, which reads "
                    f"{sorted(self._EPS_KEYS[kind])}."
                )
            eps_init = positive_finite(
                spec.get("init", DEFAULT_EPS_INIT), "eps_update_param['init']"
            )
            decay = 10.0
            if "decay" in spec:
                decay = float(spec["decay"])
                if not np.isfinite(decay) or decay <= 1.0:
                    raise ValueError(
                        "eps_update_param['decay'] must be finite and > 1; "
                        f"got {spec['decay']!r}."
                    )
            eps_min: Optional[float] = 1e-8
            if "min" in spec:
                eps_min = (
                    None if spec["min"] is None
                    else positive_finite(spec["min"], "eps_update_param['min']")
                )
            if eps_min is not None and eps_min > eps_init:
                raise ValueError(
                    f"eps_update_param['min']={eps_min:g} must be at most "
                    f"eps_update_param['init']={eps_init:g}; pass an explicit "
                    "'min' (or None) to lift the default floor."
                )
            floor = (
                (lambda e: e) if eps_min is None
                else (lambda e: max(e, eps_min))
            )
            self._eps_rule = lambda e, viol, res, stage: floor(e / decay)
            return eps_init

        # Every non-string form owns the whole schedule.
        if eps_update_param:
            warnings.warn(
                "Lavrentiev: eps_update_param is ignored unless "
                f"eps='geometric'; got eps={eps!r}.",
                UserWarning,
                stacklevel=3,
            )
        if callable(eps):
            self._eps_rule = eps
            return DEFAULT_EPS_INIT
        if isinstance(eps, (Sequence, np.ndarray)) and not isinstance(
            eps, (str, bytes)
        ):
            path = [
                positive_finite(value, f"eps[{index}]")
                for index, value in enumerate(np.asarray(eps).reshape(-1))
            ]
            if not path:
                raise ValueError("an explicit eps sequence must be non-empty.")
            if any(later >= earlier for earlier, later in zip(path, path[1:])):
                raise ValueError(
                    f"an explicit eps sequence must be strictly decreasing; "
                    f"got {path}."
                )
            # Stage ``k`` finishing at ``path[k]`` advances to ``path[k+1]``;
            # the last entry returns itself, which ends the path.
            self._eps_rule = lambda e, viol, res, stage: path[
                min(stage + 1, len(path) - 1)
            ]
            return path[0]
        # Fixed eps: one stage, no continuation.
        self._eps_rule = lambda e, viol, res, stage: e
        return positive_finite(eps, "eps")

    @staticmethod
    def _configure_subproblem_opts(
        problem: OCProblem,
        options: Optional[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Return a validated copy of the backend options."""
        opts = dict(options or {})
        redirect = {
            "iter_init": "; use the driver's own iter_init.",
            "penalty_weights": (
                "; use the driver's own penalty_weights, which also defines "
                "the outer criterion's feasibility norm."
            ),
        }
        for reserved in ("problem", "eps", "iter_init", "penalty_weights",
                         "callbacks"):
            if reserved in opts:
                raise ValueError(
                    "subproblem_solver_opts may not set the "
                    f"Lavrentiev-controlled {reserved!r} argument"
                    + redirect.get(reserved, ".")
                )
        pde = problem.pde
        spatial_precond = (
            pde.linearized_state_precond
            if isinstance(pde, PDENonlinear)
            else pde.precond
        )
        if spatial_precond is None and opts.get("newton_precond") is None:
            required = (
                "pde.linearized_state_precond"
                if isinstance(pde, PDENonlinear)
                else "pde.precond"
            )
            raise ValueError(
                f"Lavrentiev requires {required} unless "
                "subproblem_solver_opts sets newton_precond."
            )
        return opts

    def _normalize_iter_init(
        self, value: Optional[Union[NDArray, Mapping[str, NDArray]]]
    ) -> dict[str, NDArray]:
        """Return the first-stage ``y, u, p, state_multiplier`` as copies."""
        n_y = self._num_state_dof
        n_u = self._num_control_dof
        y = np.zeros(n_y)
        u = np.zeros(n_u)
        p = np.zeros(n_y)
        state_multiplier = np.zeros(n_y)

        if value is None:
            pass
        elif isinstance(value, Mapping):
            allowed = {"y", "u", "p", "state_multiplier"}
            extra = set(value) - allowed
            if extra:
                raise ValueError(
                    f"iter_init dict has unknown keys {sorted(extra)}; "
                    f"accepted keys are {sorted(allowed)}."
                )
            if "y" in value:
                y = as_vector(value["y"])
            if "u" in value:
                u = as_vector(value["u"])
            if "p" in value:
                p = as_vector(value["p"])
            if "state_multiplier" in value:
                state_multiplier = as_vector(value["state_multiplier"])
        else:
            array = as_vector(value)
            expected = 3 * n_y + n_u
            if array.shape[0] != expected:
                raise ValueError(
                    "iter_init array length must be 3*N_y + N_u = "
                    f"{expected}; got {array.shape[0]}."
                )
            y = array[:n_y]
            u = array[n_y:n_y + n_u]
            p = array[n_y + n_u:2 * n_y + n_u]
            state_multiplier = array[2 * n_y + n_u:]

        for name, vector, size in (
            ("y", y, n_y),
            ("u", u, n_u),
            ("p", p, n_y),
            ("state_multiplier", state_multiplier, n_y),
        ):
            if vector.shape[0] != size:
                raise ValueError(
                    f"iter_init['{name}'] must have length {size}; "
                    f"got {vector.shape[0]}."
                )
            if not np.all(np.isfinite(vector)):
                raise ValueError(f"iter_init['{name}'] must be finite.")
        return {
            "y": y.astype(np.float64, copy=True),
            "u": u.astype(np.float64, copy=True),
            "p": p.astype(np.float64, copy=True),
            "state_multiplier": state_multiplier.astype(np.float64, copy=True),
        }

    # ------------------------------------------------------------------
    # Reporting helpers
    # ------------------------------------------------------------------
    def _weighted_norm(self, value: NDArray) -> float:
        """Return ``||value||_W``."""
        vec = as_vector(value)
        return float(
            np.sqrt(max(np.sum(self.penalty_weights * vec * vec), 0.0))
        )

    def _record_stage_history(
        self,
        *,
        iteration: int,
        elapsed_s: float,
        stage_time_s: float,
        eps: float,
        num_subproblem_iters: int,
        num_active: int,
        warm_start: str,
        finite: bool,
        subproblem_converged: bool,
        terminal: bool,
        converged: bool,
        relative_residual: float = float("nan"),
        subproblem_aux: Optional[dict[str, float]] = None,
        y: Optional[NDArray] = None,
        u: Optional[NDArray] = None,
        state_multiplier: Optional[NDArray] = None,
        warning_reason: Optional[str] = None,
    ) -> None:
        """Record one ``eps``-stage in :attr:`history`."""
        assert self.history is not None

        if finite:
            assert y is not None and u is not None
            assert state_multiplier is not None
            multiplier_linf = float(
                np.max(np.abs(state_multiplier), initial=0.0)
            )
            multiplier_wnorm = self._weighted_norm(state_multiplier)
            j_value = float(self.problem.obj.obj(y, u))
        else:
            multiplier_linf = float("nan")
            multiplier_wnorm = float("nan")
            j_value = float("nan")

        aux = {
            "eps": float(eps),
            "stage_time_s": float(stage_time_s),
            "num_subproblem_iters": float(num_subproblem_iters),
            "num_active": float(num_active),
            "j_value": j_value,
            "relative_residual": float(relative_residual),
            "state_multiplier_linf": multiplier_linf,
            "state_multiplier_wnorm": multiplier_wnorm,
        }
        aux.update(subproblem_aux or {})
        self.history.add(
            iteration,
            elapsed_s,
            relative_residual,
            meta={
                "finite": finite,
                "subproblem_converged": subproblem_converged,
                "terminal": terminal,
                "converged": converged,
                "warm_start": warm_start,
                "warning_reason": warning_reason,
                "kkt_residual_mode": getattr(
                    self.last_backend, "kkt_residual_mode", None
                ),
            },
            **aux,
        )

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def solve(self) -> NDArray:
        """Run the ``eps``-path and return ``[y | u | p | lam]``."""
        self._callbacks.solve_begin(self)
        if self.record_history:
            from ...diagnostics import IterationHistory

            self.history = IterationHistory()
        else:
            self.history = None
        solve_t0 = timer()

        n_y, n_u = self._num_state_dof, self._num_control_dof
        y_last = self.iter_init["y"].copy()
        u_last = self.iter_init["u"].copy()
        p_last = self.iter_init["p"].copy()
        sigma_last = self.iter_init["state_multiplier"].copy()
        stage_init: Union[dict[str, NDArray], NDArray] = {
            "y": y_last.copy(),
            "u": u_last.copy(),
            "p": p_last.copy(),
            "sigma": sigma_last.copy(),
        }
        warm_label = "outer_iter" if np.any(
            np.concatenate([y_last, u_last, p_last, sigma_last])
        ) else "cold"

        eps = self.eps0
        self.eps = eps
        self.converged = False
        self.num_iters = 0
        self.stop_reason = "max_iter"
        self.last_iter = None
        self.last_kkt = None
        self.relative_residual = None
        self.metrics = {}
        self.outer_kkt = None
        self.last_backend = None
        self.total_subproblem_iters = 0

        for k in range(self.max_iter):
            if self.verbose:
                print(
                    f"[Lavrentiev stage {k + 1}/{self.max_iter}] "
                    f"eps={eps:.3e}  warm_start={warm_label}",
                    flush=True,
                )
            stage_kwargs: dict[str, Any] = {
                "rtol": self.rtol,
                "atol": self.atol,
                "penalty_weights": self.penalty_weights,
                "verbose": False,
            }
            stage_kwargs.update(self.subproblem_solver_opts)
            backend = LavrentievSSN(
                self.problem, eps=eps, iter_init=stage_init,
                callbacks=self._callbacks, **stage_kwargs
            )
            self.last_backend = backend
            self.eps = eps
            t0 = timer()
            native = as_vector(backend.solve()).copy()
            stage_time_s = timer() - t0

            y = native[:n_y]
            u = native[n_y:n_y + n_u]
            p = native[n_y + n_u:2 * n_y + n_u]
            sigma = native[2 * n_y + n_u:]
            self.last_iter = k
            n_subproblem = int(backend.num_iters)
            self.total_subproblem_iters += n_subproblem

            if not np.all(np.isfinite(native)):
                if self.history is not None:
                    self._record_stage_history(
                        iteration=k,
                        elapsed_s=timer() - solve_t0,
                        stage_time_s=stage_time_s,
                        eps=eps,
                        num_subproblem_iters=n_subproblem,
                        num_active=int(backend.active_set.size),
                        warm_start=warm_label,
                        finite=False,
                        subproblem_converged=False,
                        terminal=False,
                        converged=False,
                        warning_reason=(
                            "non-finite iterate returned by the subproblem "
                            "solver"
                        ),
                    )
                self.stop_reason = "nonfinite_subproblem"
                warnings.warn(
                    "Lavrentiev: the subproblem solver returned a non-finite "
                    "iterate; returning the last finite stage.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                break

            subproblem_ok = bool(backend.converged)
            relative_residual = float(backend.relative_residual)
            subproblem_aux = {
                f"subproblem_{key}": float(value)
                for key, value in backend.metrics.items()
            }
            subproblem_aux["subproblem_relative_residual"] = relative_residual

            warning_reason = None
            if not subproblem_ok:
                warning_reason = (
                    "subproblem solver did not converge according to its own "
                    "criterion; continuing from its finite returned iterate"
                )
                warnings.warn(
                    f"Lavrentiev stage {k + 1} (eps={eps:g}): "
                    f"{warning_reason}.",
                    RuntimeWarning,
                    stacklevel=2,
                )

            # Original-problem KKT at the stage iterate; None makes the
            # criterion recover mu = -(J_y + E_y^T p).
            candidate = (None if self.stop_criterion == "kkt"
                         else self.penalty_weights * sigma)
            outer = self._outer_criterion.evaluate(
                y, u, p, candidate, self.rtol, self.atol
            )
            self.outer_kkt = outer
            feas = outer.metrics["kkt_feas"]
            gating = self.stop_criterion != "path"
            kkt_stop = gating and outer.converged
            headline = (
                outer.relative_residual if gating else relative_residual
            )
            stage_aux = {**subproblem_aux, **outer.metrics}

            y_last, u_last, p_last, sigma_last = (
                y.copy(), u.copy(), p.copy(), sigma.copy()
            )
            self.last_kkt = backend.last_kkt
            self.relative_residual = headline
            self.metrics = {
                "relative_residual": headline,
                "eps": float(eps),
                **stage_aux,
            }
            stage_init = native.copy()

            eps_next = float(self._eps_rule(
                eps, feas, relative_residual, k
            ))
            invalid_eps = not np.isfinite(eps_next) or eps_next <= 0.0
            # An eps that does not decrease ends the path; the relative slack
            # absorbs the drift of repeated division.
            terminal = (not invalid_eps) and eps_next >= eps * (1.0 - 1e-9)
            stage_ok = (
                kkt_stop if gating else (terminal and subproblem_ok)
            )

            if self.verbose:
                print(
                    f"[Lavrentiev stage {k + 1}] "
                    f"subproblem={subproblem_ok} "
                    f"newton={n_subproblem} "
                    f"|A|={int(backend.active_set.size)} "
                    f"relKKT={relative_residual:.3e} "
                    f"outer_relKKT={outer.relative_residual:.3e}",
                    flush=True,
                )
            if self.history is not None:
                self._record_stage_history(
                    iteration=k,
                    elapsed_s=timer() - solve_t0,
                    stage_time_s=stage_time_s,
                    eps=eps,
                    num_subproblem_iters=n_subproblem,
                    num_active=int(backend.active_set.size),
                    warm_start=warm_label,
                    finite=True,
                    subproblem_converged=subproblem_ok,
                    terminal=terminal or kkt_stop,
                    converged=stage_ok,
                    relative_residual=headline,
                    subproblem_aux=stage_aux,
                    y=y,
                    u=u,
                    state_multiplier=sigma,
                    warning_reason=warning_reason,
                )

            stopped = self._callbacks.iteration(self, k + 1, native)
            if kkt_stop:
                # The outer test ignores the stage's own convergence flag.
                self.converged = True
                self.stop_reason = "kkt_converged"
                break
            if invalid_eps:
                self.stop_reason = "invalid_eps_update"
                warnings.warn(
                    "Lavrentiev: the eps update rule returned the invalid "
                    f"parameter {eps_next!r}; returning the last finite stage.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                break
            if terminal:
                if gating:
                    self.converged = False
                    self.stop_reason = "kkt_not_reached"
                else:
                    self.converged = stage_ok
                    self.stop_reason = (
                        "converged" if stage_ok
                        else "subproblem_not_converged"
                    )
                break
            if stopped:
                self.stop_reason = "callback"
                break
            warm_label = "previous_stage"
            eps = eps_next
            self.eps = eps

        self.num_iters = 0 if self.last_iter is None else self.last_iter + 1
        self.iter = np.concatenate(
            [y_last, u_last, p_last, np.zeros(n_u, dtype=np.float64)]
        )
        self.y_opt = y_last.copy()
        self.u_opt = u_last.copy()
        self.p_opt = p_last.copy()
        self.lam_opt = np.zeros(n_u, dtype=np.float64)
        self.state_multiplier_opt = sigma_last.copy()
        self.state_multiplier_covector_opt = self.penalty_weights * sigma_last
        if self.history is not None:
            self.history.t_solve_s = timer() - solve_t0
            self.history.stop_reason = str(self.stop_reason)
        self._callbacks.solve_end(self)
        return self.iter
