"""Moreau--Yosida regularization driver for state-constrained OCPs.

Solves ``min J(y, u)  s.t.  E(y, u) = 0,  y_lb <= y <= y_ub`` (and optionally
``a <= u <= b``) through the penalized problems

    min J(y, u) + phi_eps(y)   s.t.  E(y, u) = 0  [,  a <= u <= b]

along a decreasing path ``eps_1 > eps_2 > ...``, each stage warm-started from
the previous one.  :func:`build_regularized_problem` absorbs the state box into
an :class:`MYObjective` and returns a problem with
``state_constraint=None``; a stage is solved by ``SSNLinear`` for a linear PDE
and by ``SSNNonlinear`` otherwise.  After every stage the driver evaluates the
original problem's state-box KKT criterion.

Each stage is an undamped, locally convergent Newton solve: the path supplies
warm starts, not globalization, and a stage whose backend does not converge or
returns a non-finite iterate stops it.  The inner forcing term must match the
hardest stage, ``gmres_sigma <~ min(eps)``, and ``pde.precond`` must deliver
that reduction: a loose inner solve misses the O(eps) active-set margins and
the outer iteration chatters or diverges.  Damped-Jacobi V-cycles lose
robustness as the active-set reaction shift grows.

On the nonlinear backend the ``|A|`` surrogate floors curvature at
``curvature_floor_eps`` times the spectral scale, ``~ m/eps`` once a state DOF
is active, so the floor swamps a genuine curvature ``c`` when
``curvature_floor_eps * m_max / eps > c``; keep
``curvature_floor_eps <~ eps * c_min / m_max``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from timeit import default_timer as timer

import numpy as np

from ...problems.discrete import OCProblem
from ...problems.pde.linear import PDELinear
from ...problems.pde.nonlinear import PDENonlinear
from ...utils.vector import as_vector
from ..base import Solver
from ..callback import Callback, CallbackList
from ..kkt_hilbert import (
    KKTStopCritSC,
    KKTResultSC,
    make_state_kkt_criterion,
)
from .objective import MYObjective

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Optional, Union
from numpy.typing import NDArray


__all__ = [
    "build_regularized_problem",
    "DEFAULT_EPS_PATH",
    "MoreauYosida",
    "MYStageRecord",
]


#: Default ``epsilon`` path; it fits the default stage cap ``max_iter=8``.
DEFAULT_EPS_PATH: tuple[float, ...] = (
    1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8,
)


def build_regularized_problem(
    problem: OCProblem,
    epsilon: float,
    penalty_weights: Union[str, NDArray] = "state_lump",
) -> OCProblem:
    '''Return ``problem`` with its state box absorbed into a penalty.

    The result shares the PDE and the control box, wraps ``problem.obj`` in an
    :class:`MYObjective` and has ``state_constraint=None``.

    Parameters
    ----------
    problem : OCProblem
        Problem with a :class:`StateConstraint`.
    epsilon : float
        Penalty parameter ``eps > 0``.
    penalty_weights : "state_lump" | NDArray
        Penalty weights ``m``; see :class:`MYObjective`.
    '''
    if problem.state_constraint is None:
        raise ValueError(
            "build_regularized_problem requires problem.state_constraint to "
            "be set."
        )
    obj_eps = MYObjective(
        base_obj=problem.obj,
        state_constraint=problem.state_constraint,
        epsilon=epsilon,
        penalty_weights=penalty_weights,
        pde=problem.pde,
    )
    return OCProblem(
        pde=problem.pde,
        obj=obj_eps,
        control_constraint=problem.control_constraint,
        state_constraint=None,
    )


@dataclass
class MYStageRecord:
    '''Record of one ``epsilon``-stage of a :class:`MoreauYosida` run.

    ``kkt`` is the backend's last stopping-test evaluation, on the regularized
    problem; ``outer_kkt`` is the original problem's
    :class:`~ocpde.solvers.kkt_hilbert.KKTResultSC` at the stage iterate
    (``None`` for a non-finite stage).  The multiplier maxima are those of the
    pointwise estimates ``eps^{-1} v_plus`` and ``-eps^{-1} v_minus``.
    '''

    epsilon: float
    converged: bool
    num_newton_iters: int
    kkt: Any
    j_base: float
    penalty: float
    j_total: float
    violation_linf: float
    violation_wnorm: float
    n_active_lower: int
    n_active_upper: int
    n_equality: int
    multiplier_lower_max: float
    multiplier_upper_max: float
    warm_start: str
    t_stage_s: float
    fail_reason: Optional[str] = field(default=None)
    outer_kkt: Optional[KKTResultSC] = field(default=None)


class MoreauYosida(Solver):
    '''Moreau--Yosida driver for state-constrained OCPs.

    :meth:`solve` returns the last stage's backend iterate ``[y | u | p | lam]``
    (length ``2*N_y + 2*N_u``), ``lam`` the control-box multiplier.
    ``stop_reason`` is ``"kkt_converged"``, ``"kkt_not_reached"``,
    ``"stage_failed"``, ``"callback"`` or ``"max_iter"`` under
    ``stop_criterion="kkt"`` or ``"native"``, and ``"converged"``,
    ``"stage_failed"``, ``"callback"`` or ``"max_iter"`` under ``"path"``.
    :attr:`history` holds one
    :class:`MYStageRecord` per stage; :attr:`relative_residual` and
    :attr:`metrics` come from the original problem's KKT criterion at the
    last stage.

    Parameters
    ----------
    problem : OCProblem
        Problem with a :class:`StateConstraint`; the control box is
        optional.
    epsilon : float | sequence of float, optional
        Penalty parameter, or a finite, positive, strictly decreasing path.
        :data:`DEFAULT_EPS_PATH` for ``None``.
    iter_init : NDArray | dict, optional
        Initial ``[y, u, p, lam]`` of the first stage, or a dict with any of
        ``y, u, p, lam`` (missing blocks zero).  Zeros by default.
    max_iter : int
        Maximum number of ``epsilon``-stages; a longer path is truncated.  The
        Newton cap is the backend's ``max_iter`` in ``subproblem_solver_opts``.
    rtol : float
        Relative tolerance of the outer KKT test, also forwarded to each
        stage.
    atol : float
        Absolute floor of that test, also forwarded; pass ``atol > 0`` when
        the references collapse (an optimum at ``u* = 0``).
    kkt_residual_mode : {"hilbert", "native", "linear"}
        Stopping test of each stage.  The outer test is ``"linear"`` for
        ``"linear"`` (linear PDE only) and ``"hilbert"`` otherwise.
    inner_product : {"mass", "euclidean"} | FEMSpaceHilbertOp
        Control inner product of the outer criterion and of each stage.
    complementarity_scale : float
        Step ``c`` of the KKT control block ``u - clip(u + mu/c)``, outer and
        stage.
    inner_solver : {"auto", "ssn_linear", "ssn_nonlinear"}
        Backend; ``"auto"`` dispatches on the PDE type.
    penalty_weights : "state_lump" | NDArray
        Penalty weights ``m``; see :class:`MYObjective`.
    stop_criterion : {"kkt", "native", "path"}
        ``"kkt"`` and ``"native"`` stop at the first stage that passes the
        original problem's KKT test, with the state multiplier recovered as
        ``mu = -(J_y + E_y^T p)`` or taken as the penalty gradient
        ``eps^{-1} m (v_plus + v_minus)``.  ``"path"`` runs the whole path and
        ``converged`` means every stage converged.
    subproblem_solver_opts : Mapping, optional
        Backend keyword arguments, applied over the driver's stage defaults;
        ``problem``, ``iter_init`` and ``callbacks`` are rejected.
        ``schur_factor_form`` defaults to ``"shifted"``; the nonlinear
        backend's ``init_state_solve`` applies to the first stage only.
    verbose : bool
        Per-stage printing, forwarded to the backend.
    callbacks : iterable of Callback
        Observers of the run (:mod:`ocpde.solvers.callback`), also handed to
        every stage's backend.  ``on_iteration`` gets stage ``k``'s backend
        iterate, with ``history[-1]`` its record and, if finite,
        ``outer_kkt``, ``relative_residual`` and ``metrics`` its KKT test.  A
        backend stopped by a callback fails its stage.
    '''

    _DRIVER_OWNED = frozenset({"problem", "iter_init", "callbacks"})

    def __init__(
        self,
        problem: OCProblem,
        epsilon: Optional[Union[float, Sequence[float]]] = None,
        iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]] = None,
        max_iter: int = 8,
        rtol: float = 1e-5,
        atol: float = 0.0,
        kkt_residual_mode: str = "hilbert",
        inner_product: str = "mass",
        complementarity_scale: float = 1.0,
        inner_solver: str = "auto",
        penalty_weights: Union[str, NDArray] = "state_lump",
        stop_criterion: str = "kkt",
        subproblem_solver_opts: Optional[Mapping[str, Any]] = None,
        verbose: bool = True,
        callbacks: Union[Iterable[Callback], CallbackList] = (),
    ):
        if problem.state_constraint is None:
            raise ValueError(
                "MoreauYosida requires problem.state_constraint; use an "
                "ordinary solver for a problem without state bounds."
            )
        self.problem = problem
        self._callbacks = CallbackList(callbacks)

        # ---- epsilon path ------------------------------------------------
        if epsilon is None:
            epsilon = DEFAULT_EPS_PATH
        if np.isscalar(epsilon) or (
                isinstance(epsilon, np.ndarray) and epsilon.ndim == 0):
            # np.isscalar is False for 0-d arrays.
            path = [float(epsilon)]
        else:
            path = [float(e) for e in epsilon]
        if len(path) == 0:
            raise ValueError("epsilon path must contain at least one value.")
        if not all(np.isfinite(e) and e > 0.0 for e in path):
            raise ValueError(
                f"every epsilon must be finite and positive; got {path}.")
        if any(b >= a for a, b in zip(path[:-1], path[1:])):
            raise ValueError(
                "the epsilon continuation path must be strictly decreasing; "
                f"got {path}."
            )
        self.epsilon_path: tuple[float, ...] = tuple(path)

        # ---- backend dispatch --------------------------------------------
        pde = problem.pde
        if inner_solver == "auto":
            inner_solver = ("ssn_linear"
                            if isinstance(pde, PDELinear)
                            else "ssn_nonlinear")
        if inner_solver == "ssn_linear":
            if not isinstance(pde, PDELinear):
                raise ValueError(
                    "inner_solver='ssn_linear' requires a "
                    "PDELinear problem.pde."
                )
        elif inner_solver == "ssn_nonlinear":
            if not isinstance(pde, PDENonlinear):
                raise ValueError(
                    "inner_solver='ssn_nonlinear' requires a "
                    "PDENonlinear problem.pde."
                )
        else:
            raise ValueError(
                "inner_solver must be 'auto', 'ssn_linear' or "
                f"'ssn_nonlinear'; got {inner_solver!r}."
            )
        self.inner_solver = inner_solver

        # ---- subproblem options ------------------------------------------
        opts = dict(subproblem_solver_opts or {})
        collisions = self._DRIVER_OWNED.intersection(opts.keys())
        if collisions:
            raise ValueError(
                f"subproblem_solver_opts may not set the driver-owned keys "
                f"{sorted(collisions)}; use the driver arguments instead."
            )
        if "curvature_floor_eps" in opts and inner_solver == "ssn_linear":
            raise ValueError(
                "curvature_floor_eps applies to the nonlinear backend only."
            )
        self.subproblem_solver_opts = opts

        if stop_criterion not in ("path", "kkt", "native"):
            raise ValueError(
                f"stop_criterion must be 'kkt', 'native' or 'path'; got "
                f"{stop_criterion!r}."
            )
        self.stop_criterion = stop_criterion

        self.max_iter = int(max_iter)
        if self.max_iter < 1:
            raise ValueError("max_iter must be a positive integer; "
                             f"got {max_iter!r}.")
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.kkt_residual_mode = kkt_residual_mode
        self.inner_product = inner_product
        self.complementarity_scale = float(complementarity_scale)
        self.penalty_weights = penalty_weights
        self.verbose = bool(verbose)

        self._num_state_dof = int(pde.num_state_dof)
        self._num_control_dof = int(pde.num_control_dof)
        self.iter_init = self._normalize_iter_init(iter_init)

        self.converged = False
        self.stop_reason: Optional[str] = None
        self.history: list[MYStageRecord] = []
        self.relative_residual: Optional[float] = None
        self.metrics: dict[str, float] = {}
        self.outer_kkt: Optional[KKTResultSC] = None
        self._outer_criterion: Optional[KKTStopCritSC] = None
        self.y_opt: Optional[NDArray] = None
        self.u_opt: Optional[NDArray] = None
        self.p_opt: Optional[NDArray] = None
        self.lam_opt: Optional[NDArray] = None
        self.regularized_problem: Optional[OCProblem] = None

    # ------------------------------------------------------------------
    # Initial iterate
    # ------------------------------------------------------------------
    def _normalize_iter_init(
        self, iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]]
    ) -> dict[str, NDArray]:
        """Return the initial iterate as a dict of ``y, u, p, lam`` blocks."""
        N_y, N_u = self._num_state_dof, self._num_control_dof
        out = {
            "y": np.zeros(N_y), "u": np.zeros(N_u),
            "p": np.zeros(N_y), "lam": np.zeros(N_u),
        }
        if iter_init is None:
            return out
        if isinstance(iter_init, Mapping):
            allowed = {"y", "u", "p", "lam"}
            extra = set(iter_init.keys()) - allowed
            if extra:
                raise ValueError(
                    f"iter_init dict has unknown keys {sorted(extra)}; "
                    f"accepted keys are {sorted(allowed)}."
                )
            for key in iter_init:
                vec = as_vector(iter_init[key])
                if vec.shape[0] != out[key].shape[0]:
                    raise ValueError(
                        f"iter_init['{key}'] must have length "
                        f"{out[key].shape[0]}; got {vec.shape[0]}."
                    )
                out[key] = vec.astype(np.float64, copy=True)
            return out
        arr = as_vector(iter_init)
        if arr.shape[0] != 2 * N_y + 2 * N_u:
            raise ValueError(
                f"iter_init array length must be 2*num_state_dof + "
                f"2*num_control_dof = {2 * N_y + 2 * N_u}; got "
                f"{arr.shape[0]}."
            )
        out["y"] = arr[:N_y].astype(np.float64, copy=True)
        out["u"] = arr[N_y:N_y + N_u].astype(np.float64, copy=True)
        out["p"] = arr[N_y + N_u:2 * N_y + N_u].astype(np.float64, copy=True)
        out["lam"] = arr[2 * N_y + N_u:].astype(np.float64, copy=True)
        return out

    # ------------------------------------------------------------------
    # Curvature-floor advisory
    # ------------------------------------------------------------------
    def _floor_advisory(self, reg_obj: MYObjective,
                        eps: float) -> None:
        """Warn when the ``|A|`` floor at ``eps`` exceeds 10% of the smallest lump.

        The base objective's lumps are evaluated at ``(y, u) = (0, 0)``.
        """
        floor_eps_eff = float(
            self.subproblem_solver_opts.get("curvature_floor_eps", 1e-8))
        sc = reg_obj.state_constraint
        bounded = sc.has_lower | sc.has_upper
        if not np.any(bounded):
            return
        weights = reg_obj.penalty_weight_diag
        floor_est = floor_eps_eff * float(np.max(weights[bounded])) / eps
        base = reg_obj.base_obj
        y0 = np.zeros(self._num_state_dof)
        u0 = np.zeros(self._num_control_dof)
        curv_mins: list[float] = []
        for lump_fn, args in (
            (base.obj_hess_state_state_lump, (y0, u0)),
            (base.obj_hess_control_control_lump, (y0, u0)),
        ):
            if lump_fn is None:
                continue
            vec = as_vector(lump_fn(*args))
            positive = vec[vec > 0.0]
            if positive.size:
                curv_mins.append(float(np.min(positive)))
        if curv_mins and floor_est > 0.1 * min(curv_mins):
            warnings.warn(
                f"MoreauYosida: the |A| curvature floor ~{floor_est:.2e} "
                f"(curvature_floor_eps={floor_eps_eff:g}, epsilon={eps:g}) "
                f"exceeds 10% of the smallest curvature lump "
                f"{min(curv_mins):.2e}; lower curvature_floor_eps to "
                f"<= epsilon * c_min / m_max.",
                UserWarning,
                stacklevel=3,
            )

    # ------------------------------------------------------------------
    # Stage solve
    # ------------------------------------------------------------------
    def _make_backend(self, reg: OCProblem,
                      stage_init: Mapping[str, NDArray], stage_index: int):
        """Build the SSN backend of one stage."""
        common: dict[str, Any] = dict(
            rtol=self.rtol,
            atol=self.atol,
            kkt_residual_mode=self.kkt_residual_mode,
            inner_product=self.inner_product,
            complementarity_scale=self.complementarity_scale,
            verbose=self.verbose,
        )
        common.update(self.subproblem_solver_opts)
        common["iter_init"] = dict(stage_init)
        common["callbacks"] = self._callbacks
        if self.inner_solver == "ssn_linear":
            from ..ssn.solver import SSNLinear
            common.setdefault("schur_factor_form", "shifted")
            return SSNLinear(reg, **common)
        from ..ssn_nonlinear import SSNNonlinear
        if stage_index > 0:
            # A warm stage already carries the previous state.
            common["init_state_solve"] = False
        common.setdefault("schur_factor_form", "shifted")
        return SSNNonlinear(reg, **common)

    def solve(self) -> NDArray:
        '''Run the epsilon path and return the last stage's ``[y, u, p, lam]``.'''
        self._callbacks.solve_begin(self)
        N_y, N_u = self._num_state_dof, self._num_control_dof
        stage_init = self.iter_init
        warm_label = "user" if any(
            np.any(v != 0.0) for v in stage_init.values()) else "cold"
        self.history = []
        self.converged = False
        self.stop_reason = None
        self.relative_residual = None
        self.metrics = {}
        self.outer_kkt = None
        w = None
        all_ok = True
        kkt_done = False
        stopped = False
        path = self.epsilon_path[:self.max_iter]
        truncated = len(self.epsilon_path) > self.max_iter

        for k, eps in enumerate(path):
            reg = build_regularized_problem(
                self.problem, eps, penalty_weights=self.penalty_weights)
            reg_obj: MYObjective = reg.obj  # type: ignore[assignment]
            if self.inner_solver == "ssn_nonlinear":
                self._floor_advisory(reg_obj, eps)
            if self.verbose:
                print(f"[MY-SSN stage {k + 1}/{len(path)}] "
                      f"epsilon={eps:.3e}  warm_start={warm_label}",
                      flush=True)
            solver = self._make_backend(reg, stage_init, k)
            t0 = timer()
            w = as_vector(solver.solve())
            t_stage = timer() - t0

            finite = bool(np.all(np.isfinite(w)))
            stage_ok = bool(solver.converged) and finite
            fail_reason = None
            if not finite:
                fail_reason = "non-finite iterate returned by the backend"
            elif solver.stop_reason == "callback":
                fail_reason = "backend stopped by a callback"
            elif not solver.converged:
                fail_reason = (
                    f"backend did not converge within max_iter="
                    f"{solver.max_iter}")

            y = w[:N_y]
            u = w[N_y:N_y + N_u]
            p = w[N_y + N_u:2 * N_y + N_u]
            idx_lower, idx_upper, idx_eq = reg_obj.active_sets(y) \
                if finite else (np.zeros(0, int),) * 3

            # Original-problem KKT at the stage iterate.  Gates under "kkt"
            # and "native"; reported only under "path".
            outer: Optional[KKTResultSC] = None
            if finite:
                if self._outer_criterion is None:
                    self._outer_criterion = make_state_kkt_criterion(
                        # "native" has no state-box analogue.
                        "linear" if self.kkt_residual_mode == "linear"
                        else "hilbert",
                        self.problem,
                        reg_obj.penalty_weight_diag,
                        inner_product=self.inner_product,
                        complementarity_scale=self.complementarity_scale,
                        callbacks=self._callbacks, owner=self,
                    )
                # None makes the criterion recover mu = -(J_y + E_y^T p).
                candidate = (None if self.stop_criterion == "kkt"
                             else reg_obj.multiplier_covector(y))
                outer = self._outer_criterion.evaluate(
                    y, u, p, candidate, self.rtol, self.atol,
                )
                self.outer_kkt = outer
                self.relative_residual = outer.relative_residual
                self.metrics = dict(outer.metrics)

            record = MYStageRecord(
                epsilon=eps,
                converged=stage_ok,
                num_newton_iters=int(solver.num_iters),
                kkt=solver.last_kkt,
                j_base=(float(reg_obj.base_obj.obj(y, u)) if finite
                        else float("nan")),
                penalty=(reg_obj.penalty_value(y) if finite
                         else float("nan")),
                j_total=(float(reg_obj.obj(y, u)) if finite
                         else float("nan")),
                violation_linf=(reg_obj.violation_linf(y) if finite
                                else float("nan")),
                violation_wnorm=(reg_obj.violation_wnorm(y) if finite
                                 else float("nan")),
                n_active_lower=int(idx_lower.size),
                n_active_upper=int(idx_upper.size),
                n_equality=int(idx_eq.size),
                multiplier_lower_max=(
                    float(np.max(reg_obj.multiplier_lower(y), initial=0.0))
                    if finite else float("nan")),
                multiplier_upper_max=(
                    float(np.max(reg_obj.multiplier_upper(y), initial=0.0))
                    if finite else float("nan")),
                warm_start=warm_label,
                t_stage_s=t_stage,
                fail_reason=fail_reason,
                outer_kkt=outer,
            )
            self.history.append(record)
            if self.verbose:
                print(f"[MY-SSN stage {k + 1}] converged={stage_ok} "
                      f"newton_its={record.num_newton_iters} "
                      f"viol_inf={record.violation_linf:.3e} "
                      f"|A-|={record.n_active_lower} "
                      f"|A+|={record.n_active_upper}"
                      + (f" outer_relKKT={outer.relative_residual:.3e}"
                         if outer is not None else ""),
                      flush=True)

            self.regularized_problem = reg
            stopped = self._callbacks.iteration(self, k + 1, w)
            if (self.stop_criterion != "path" and outer is not None
                    and outer.converged):
                # Self-contained test: it may certify a stage whose own
                # backend flag is False.
                kkt_done = True
                break
            if not stage_ok:
                # Fail fast: a smaller epsilon would start from a bad iterate.
                all_ok = False
                break
            if stopped:
                break
            stage_init = {
                "y": w[:N_y].copy(),
                "u": w[N_y:N_y + N_u].copy(),
                "p": w[N_y + N_u:2 * N_y + N_u].copy(),
                "lam": w[2 * N_y + N_u:].copy(),
            }
            warm_label = "previous_stage"

        assert w is not None  # epsilon_path is non-empty
        if self.stop_criterion != "path":
            self.converged = kkt_done
            self.stop_reason = (
                "kkt_converged" if kkt_done
                else "stage_failed" if not all_ok
                else "callback" if stopped
                else "max_iter" if truncated
                else "kkt_not_reached")
        else:
            # A stop requested at the last stage still completes the path.
            self.converged = (all_ok and not truncated
                              and len(self.history) == len(path))
            self.stop_reason = (
                "converged" if self.converged
                else "stage_failed" if not all_ok
                else "callback" if stopped
                else "max_iter")
        self.y_opt = w[:N_y].copy()
        self.u_opt = w[N_y:N_y + N_u].copy()
        self.p_opt = w[N_y + N_u:2 * N_y + N_u].copy()
        self.lam_opt = (w[2 * N_y + N_u:].copy()
                        if self.problem.control_constraint is not None
                        else None)
        self._callbacks.solve_end(self)
        return w
