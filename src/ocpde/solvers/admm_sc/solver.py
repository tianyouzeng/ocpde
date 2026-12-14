"""ADMM solver for state-constrained optimal control problems.

Solves ``min J(y, u)  s.t.  E(y, u) = 0,  y_lb <= y <= y_ub`` for a linear or
a nonlinear PDE by splitting ``S(u) = z`` (``S`` the control-to-state map) at a
fixed penalty ``beta``, with the diagonal state metric ``W``.  The sweep order
``z -> u -> lam`` is required for convergence:

    (z)   z^{k+1}  = clip(y^k + lam^k / beta, y_lb, y_ub),
    (u)   u^{k+1} ~= argmin_u  J(S(u), u) + <lam^k, S(u) - z^{k+1}>_W
                               + (beta/2) ||S(u) - z^{k+1}||_W^2,
    (lam) lam^{k+1} = lam^k + beta (y^{k+1} - z^{k+1}),  y^{k+1} = S(u^{k+1}).

``W`` diagonal makes the ``z``-step a pointwise clip.  At each subproblem
solution ``J_y + E_y^T p + W lam = 0`` holds to inner accuracy.  ``lam`` is not
sign-constrained along the way: on inactive DOFs it equals the dual residual.

The residuals ``r_prim = ||y - z||_W`` and ``r_dual = beta ||y - y_prev||_W``
are measured against ``max(||y||_W, ||z||_W)``; ``merit_e = beta r_prim^2 +
r_dual^2 / beta`` is nonincreasing for affine ``S`` and exact inner solves.
The KKT stop uses the recovered multiplier ``mu = -(J_y + E_y^T p)``, not
``lam``, which carries a transient on inactive DOFs and scales with ``beta``.
Its control block holds only to the inner tolerance, so ``rtol`` must stay
above ``subproblem_tol``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Optional, Union, cast

import numpy as np
from numpy.typing import NDArray

from ...linalg.fem_hilbert_translater import FEMSpaceHilbertOp
from ...problems.discrete import OCProblem
from ...problems.pde.linear import PDELinear
from ...problems.pde.nonlinear import PDENonlinear
from ...utils.stopping import (
    is_converged,
    relative_quantity,
    stopping_target,
)
from ...utils.validation import positive_finite
from ...utils.vector import as_vector
from ..base import Solver
from ..callback import Callback, CallbackList
from ..kkt_hilbert import (
    KKTStopCritSC,
    KKTResultSC,
    make_state_kkt_criterion,
)
from .subproblem import (
    ADMMSCShiftState,
    DEFAULT_SUBPROBLEM_TOL,
    INNER_SOLVER_NAMES,
    make_inner_solver,
    make_subproblem_objective,
)

if TYPE_CHECKING:
    from ...diagnostics import IterationHistory


__all__ = ["ADMMSC"]


@dataclass
class _InnerOutcome:
    """One solved ``u``-subproblem: its iterate and PDE-solve counts.

    ``p`` is NaN when the inner CG skipped the adjoint.
    """

    y: NDArray
    u: NDArray
    p: NDArray
    iterations: int
    n_state_solves: int
    n_adjoint_solves: int
    n_kkt_extra_solves: int
    converged: bool
    relative_residual: float
    sigma: float  # the inner tolerance this sweep was solved to


class ADMMSC(Solver):
    """ADMM solver for state-constrained optimal control problems.

    :meth:`solve` returns ``[y | u | p | 0]`` (length ``2*N_y + 2*N_u``; the
    control-multiplier block is zero).  ``y`` solves the PDE and meets the box
    only to ``r_prim``; :attr:`z_opt` is feasible but not a state.  The state
    multiplier is :attr:`state_multiplier_opt`, its covector ``W lam``
    :attr:`state_multiplier_covector_opt`.  ``stop_reason`` is
    ``"converged"``, ``"kkt_converged"``, ``"max_iter"``, ``"callback"``,
    ``"nonfinite_subproblem"`` or ``"invalid_beta_update"``; the last two warn
    and keep the last finite iterate.  A repeated :meth:`solve` resumes from
    the stored iterate.

    Parameters
    ----------
    problem : OCProblem
        Problem with a linear or nonlinear PDE and a ``state_constraint``; a
        ``control_constraint`` is rejected.
    iter_init : NDArray | dict, optional
        Initial ``u``, ``[y, u, p]`` or ``[y, u, p, lam]`` (``lam`` ignored), or
        a dict with any of ``y, u, p, z, state_multiplier``, the only form that
        carries the state multiplier.  Zeros by default.
    max_iter : int
        Maximum number of outer iterations.
    rtol, atol : float
        Tolerances of the test ``residual <= max(rtol * ref, atol)``; ``atol``
        guards a vanishing reference.
    beta : float | "adaptive" | callable | None
        Penalty.  ``None``: fixed at the state curvature scale
        ``m = median(|diag(J_yy)| / W)`` (``~ 1`` for tracking); a float:
        fixed; ``"adaptive"``: residual balancing tuned by
        ``beta_update_param``; a callable ``(beta, r_prim, r_dual, k) -> beta``:
        applied after every outer iteration, without clamps.
    beta_update_param : dict, optional
        Parameters of ``"adaptive"`` (ignored with a warning otherwise):
        ``beta`` is multiplied (divided) by ``tau`` when ``r_prim`` (``r_dual``)
        exceeds ``mu`` times the other, clamped to ``[min, max]``.  Keys and
        defaults: ``init`` (``m``), ``tau`` (2), ``mu`` (10), ``min``
        (``1e-6 m``), ``max`` (``1e6 m``); ``None`` lifts a clamp.
    subproblem_tol : float | callable, optional
        Relative inner tolerance (default ``1e-6``); a callable ``k -> tol`` is
        evaluated per outer iteration.  The value in force is :attr:`sigma`.
    subproblem_solver : {"cg", "gd", "ncg", "lbfgs"}, optional
        Inner solver; ``None`` picks ``"cg"`` for a linear PDE with a constant
        objective Hessian and ``"gd"`` otherwise.
    subproblem_solver_opts : dict, optional
        Options forwarded to the inner solver; ``iter_init``,
        ``inner_product``, ``callbacks`` and CG's ``warm_state`` and
        ``return_adjoint`` are overridden.
    inner_product : {"mass", "euclidean"} | FEMSpaceHilbertOp
        Control inner product of the inner solvers.
    penalty_weights : "state_lump" | NDArray
        Diagonal state metric ``W`` (default ``pde.state_lump_diag``).
        Space-time problems must pass ``layout.tau * pde.state_lump_diag``.
    stop_criterion : {"residual", "kkt", "both"}
        ``"residual"``: the primal/dual pair, which needs no adjoint, so an
        inner CG skips it and ``p`` is solved once at the end.  ``"kkt"``: the
        original problem's KKT system, stored in :attr:`outer_kkt`.
        ``"both"``: either.
    kkt_residual_mode : {"hilbert", "linear"}
        Reference set of the KKT criterion; ``"linear"`` needs a linear PDE.
    complementarity_scale : float
        Step ``c`` of the KKT control block ``u - P(u + mu_c/c)``.
    verbose : bool
        Per-iteration printing.
    inner_verbose : bool
        Forward ``verbose`` to the inner solver.
    record_history : bool
        Record an :class:`IterationHistory`.
    callbacks : iterable of Callback
        Observers of the run (:mod:`ocpde.solvers.callback`), also handed to
        every ``u``-subproblem solver; one stopped by a callback returns its
        last iterate to the sweep.  ``on_iteration`` gets the ``u``-subproblem
        control after iteration ``k``; ``relative_residual``, ``metrics`` and,
        under ``stop_criterion="kkt"``/``"both"``, ``outer_kkt`` hold its
        stopping test.  The curvature probe that sets ``beta`` is bracketed by
        ``on_tuning_begin`` / ``on_tuning_end``.
    """

    _BETA_KEYS = frozenset({"init", "tau", "mu", "min", "max"})

    def __init__(
        self,
        problem: OCProblem,
        iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]] = None,
        max_iter: int = 200,
        rtol: float = 1e-6,
        atol: float = 1e-10,
        beta: Optional[
            Union[
                float,
                Literal["adaptive"],
                Callable[[float, float, float, int], float],
            ]
        ] = None,
        beta_update_param: Optional[Mapping[str, Any]] = None,
        subproblem_tol: Optional[Union[float, Callable[[int], float]]] = None,
        subproblem_solver: Optional[Literal["cg", "gd", "ncg", "lbfgs"]] = None,
        subproblem_solver_opts: Optional[Mapping[str, Any]] = None,
        inner_product: Union[str, FEMSpaceHilbertOp] = "mass",
        penalty_weights: Union[str, NDArray] = "state_lump",
        stop_criterion: str = "residual",
        kkt_residual_mode: str = "hilbert",
        complementarity_scale: float = 1.0,
        verbose: bool = True,
        inner_verbose: bool = False,
        record_history: bool = False,
        callbacks: Union[Iterable[Callback], CallbackList] = (),
    ):
        pde = problem.pde
        if isinstance(pde, PDENonlinear):
            self._nonlinear = True
        elif isinstance(pde, PDELinear):
            self._nonlinear = False
        else:
            raise TypeError(
                "problem.pde must be a PDELinear or a "
                f"PDENonlinear; got {type(pde).__name__}."
            )
        if problem.state_constraint is None:
            raise ValueError(
                "ADMMSC requires problem.state_constraint; without a state box "
                "use an ordinary solver."
            )
        if problem.control_constraint is not None:
            raise ValueError(
                "ADMMSC does not accept problem.control_constraint (its inner "
                "solvers are unconstrained); use ALM or MoreauYosida for both "
                "boxes."
            )
        # The state shift keeps a constant Hessian constant (z is frozen).
        self._lq_reduced = (not self._nonlinear) and bool(
            getattr(problem.obj, "is_obj_hess_const", False)
        )

        self.problem = problem
        self._callbacks = CallbackList(callbacks)
        self.num_state_dof = pde.num_state_dof
        self.num_control_dof = pde.num_control_dof
        self.control_block_sizes = pde.control_block_sizes

        # Diagonal, so that the z-projection is a pointwise clip.
        self.penalty_weights = self._resolve_penalty_weights(
            penalty_weights, pde
        )

        # Parsed first: the curvature probe evaluates J_yy at it.
        (self._y, self._u, self._p, self._z, self._lam) = self._normalize_iter_init(
            iter_init
        )
        # y must equal S(u) before the leading z-update; solve() repairs it.
        self._state_consistent = False

        self._callbacks.tuning_begin(self)
        self._curvature_m = self._state_curvature_scale(self._y, self._u)

        self.beta = self._resolve_beta(beta, beta_update_param)
        self._callbacks.tuning_end(self)

        self.max_iter = int(max_iter)
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.verbose = bool(verbose)
        self.inner_verbose = bool(inner_verbose)
        self.record_history = bool(record_history)
        self.history: Optional["IterationHistory"] = None

        if subproblem_solver is None:
            self.subproblem_solver = "cg" if self._lq_reduced else "gd"
        else:
            self.subproblem_solver = str(subproblem_solver).lower()
            if self.subproblem_solver not in INNER_SOLVER_NAMES:
                raise ValueError(
                    f"subproblem_solver must be one of {INNER_SOLVER_NAMES}; "
                    f"got {subproblem_solver!r}."
                )
            if self.subproblem_solver == "cg" and not self._lq_reduced:
                raise ValueError(
                    "subproblem_solver='cg' requires a linear-quadratic "
                    "subproblem (a linear PDE and problem.obj.is_obj_hess_const); "
                    "use 'gd', 'ncg' or 'lbfgs'."
                )
        self.subproblem_solver_opts = dict(subproblem_solver_opts or {})

        self.subproblem_tol = subproblem_tol
        self._tol_rule: Optional[Callable[[int], float]] = (
            cast("Callable[[int], float]", subproblem_tol)
            if callable(subproblem_tol) else None
        )
        self._tol_value: float = (
            DEFAULT_SUBPROBLEM_TOL
            if subproblem_tol is None or self._tol_rule is not None
            else self._validate_subproblem_tol(subproblem_tol, iteration=None)
        )
        self.sigma: Optional[float] = (
            None if self._tol_rule is not None else self._tol_value
        )

        sc = problem.state_constraint
        self._lb = as_vector(sc.lower_bound)
        self._ub = as_vector(sc.upper_bound)

        self._control_space = FEMSpaceHilbertOp.from_spec(inner_product, pde)

        self.stop_criterion = str(stop_criterion).lower()
        if self.stop_criterion not in ("residual", "kkt", "both"):
            raise ValueError(
                "stop_criterion must be 'residual', 'kkt', or 'both'; got "
                f"{stop_criterion!r}."
            )
        self.kkt_residual_mode = str(kkt_residual_mode).lower()
        self.complementarity_scale = float(complementarity_scale)
        # Built only when it gates the stop.
        self._outer_criterion: Optional[KKTStopCritSC] = (
            make_state_kkt_criterion(
                self.kkt_residual_mode,
                problem,
                self.penalty_weights,
                inner_product=self._control_space,
                complementarity_scale=self.complementarity_scale,
                callbacks=self._callbacks, owner=self,
            )
            if self.stop_criterion in ("kkt", "both")
            else None
        )
        # r_c holds only to the inner tolerance: a tighter KKT gate cannot fire.
        if (
            self._outer_criterion is not None
            and self._tol_rule is None
            and not {"rtol", "atol"} & set(self.subproblem_solver_opts)
            and self._tol_value > self.rtol
        ):
            warnings.warn(
                f"ADMMSC: subproblem_tol ({self._tol_value:.1e}) exceeds rtol "
                f"({self.rtol:.1e}); r_c bottoms out at the inner tolerance, so "
                "the KKT stop may never fire.  Tighten subproblem_tol or "
                "loosen rtol.",
                UserWarning,
                stacklevel=2,
            )

        # Built once; solve() updates the shift in place.
        self._shift = ADMMSCShiftState(
            z=self._z.copy(),
            lam=self._lam.copy(),
            beta=self.beta,
        )
        self.subproblem_objective = make_subproblem_objective(
            problem.obj, self.penalty_weights, self._shift
        )
        self._u_subprob = OCProblem(
            pde=pde,
            obj=self.subproblem_objective,
            control_constraint=None,
            state_constraint=None,
        )

        # Used only for the initial y = S(u) repair.
        if self._nonlinear:
            from ..linesearch.reduced_nonlinear import ReducedObjectivePDENonlinear
            self._reduced: Any = ReducedObjectivePDENonlinear(problem)
        else:
            from ..linesearch.reduced import ReducedObjectivePDELinear
            self._reduced = ReducedObjectivePDELinear(problem)

        # Outputs filled by solve().
        self.converged: Optional[bool] = None
        self.stop_reason: Optional[str] = None
        self.last_iter: Optional[int] = None
        self.iter: Optional[NDArray] = None
        self.num_iters: int = 0
        # The inner solvers carry no KKT result; see ``outer_kkt``.
        self.last_kkt = None
        self.outer_kkt: Optional[KKTResultSC] = None
        self.relative_residual: Optional[float] = None
        self.metrics: dict[str, float] = {}
        self.y_opt: Optional[NDArray] = None
        self.u_opt: Optional[NDArray] = None
        self.p_opt: Optional[NDArray] = None
        self.lam_opt: Optional[NDArray] = None
        self.z_opt: Optional[NDArray] = None
        self.state_multiplier_opt: Optional[NDArray] = None
        self.state_multiplier_covector_opt: Optional[NDArray] = None
        # The last inner solver, kept for diagnostics.
        self.last_backend: Optional[Any] = None
        self.total_subproblem_iters: int = 0
        self.n_state_solves: int = 0
        self.n_adjoint_solves: int = 0
        self.n_kkt_extra_solves: int = 0

    # ------------------------------------------------------------------
    # Validation / parsing
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_penalty_weights(
        value: Union[str, NDArray], pde: Any
    ) -> NDArray:
        """Return the validated diagonal state metric ``W``."""
        if isinstance(value, str):
            if value.lower() != "state_lump":
                raise ValueError(
                    "penalty_weights must be 'state_lump' or a positive "
                    f"vector; got {value!r}."
                )
            state_lump = getattr(pde, "state_lump_diag", None)
            if state_lump is None:
                raise ValueError(
                    "penalty_weights='state_lump' requires pde.state_lump_diag."
                )
            weights = as_vector(state_lump)
        else:
            weights = as_vector(value)

        weights = weights.astype(np.float64, copy=True)
        if weights.shape[0] != pde.num_state_dof:
            raise ValueError(
                f"penalty_weights length {weights.shape[0]} must equal the "
                f"state dimension {pde.num_state_dof}."
            )
        if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
            raise ValueError(
                "penalty_weights must be finite and strictly positive."
            )
        return weights

    def _resolve_beta(
        self,
        beta: Optional[
            Union[
                float, Literal["adaptive"], Callable[[float, float, float, int], float]
            ]
        ],
        beta_update_param: Optional[Mapping[str, Any]],
    ) -> float:
        """Parse ``beta`` into ``self._beta_rule``; return the initial penalty.

        Call ONLY when constructing :class:`ADMMSC`.
        """
        self._beta_rule: Callable[[float, float, float, int], float]

        if not isinstance(beta, str):
            if beta_update_param:
                warnings.warn(
                    "ADMMSC: beta_update_param is ignored unless "
                    f"beta='adaptive'; got beta={beta!r}.",
                    UserWarning,
                    stacklevel=3,
                )
            if callable(beta):
                self._beta_rule = cast(
                    "Callable[[float, float, float, int], float]", beta
                )
                return self._curvature_m
            self._beta_rule = lambda b, r_prim, r_dual, k: b
            return (
                self._curvature_m if beta is None
                else positive_finite(beta, "beta")
            )

        if beta.lower() != "adaptive":
            raise ValueError(
                "beta must be None, a positive float, 'adaptive' or a "
                f"callable; got {beta!r}."
            )

        spec = dict(beta_update_param or {})
        unknown = set(spec) - self._BETA_KEYS
        if unknown:
            raise ValueError(
                f"beta_update_param keys {sorted(unknown)} are not accepted; "
                f"valid keys are {sorted(self._BETA_KEYS)}."
            )

        beta_init = (
            positive_finite(spec["init"], "beta_update_param['init']")
            if "init" in spec
            else self._curvature_m
        )
        tau = 2.0
        mu = 10.0
        # Scaled with m, so rescaling J keeps the auto penalty inside them.
        beta_min = 1e-6 * self._curvature_m
        beta_max = 1e6 * self._curvature_m
        if "tau" in spec:
            tau = float(spec["tau"])
            if not np.isfinite(tau) or tau < 1.0:
                raise ValueError(
                    "beta_update_param['tau'] must be finite and at least 1; "
                    f"got {spec['tau']!r}."
                )
        if "mu" in spec:
            mu = float(spec["mu"])
            if not np.isfinite(mu) or mu < 1.0:
                raise ValueError(
                    "beta_update_param['mu'] must be finite and at least 1; "
                    f"got {spec['mu']!r}."
                )
        # ``None`` lifts that side of the clamp.
        if "min" in spec:
            beta_min = (
                0.0 if spec["min"] is None
                else positive_finite(spec["min"], "beta_update_param['min']")
            )
        if "max" in spec:
            beta_max = (
                float("inf") if spec["max"] is None
                else positive_finite(spec["max"], "beta_update_param['max']")
            )
        # The first update would silently move an init outside the clamps.
        if not beta_min <= beta_init <= beta_max:
            raise ValueError(
                f"beta_update_param['init']={beta_init:g} must lie in the "
                f"clamp interval [{beta_min:g}, {beta_max:g}]; widen it with "
                "'min'/'max' (None uncaps)."
            )
        # Grow on primal dominance, shrink on dual dominance, hold in between.
        self._beta_rule = lambda b, r_prim, r_dual, k: (
            min(b * tau, beta_max)
            if r_prim > mu * r_dual
            else max(b / tau, beta_min) if r_dual > mu * r_prim
            else b
        )
        return beta_init

    @staticmethod
    def _validate_subproblem_tol(value: Any, iteration: Optional[int]) -> float:
        """Coerce one ``subproblem_tol`` value to a positive finite float."""
        where = "" if iteration is None else f" at outer iteration {iteration}"
        try:
            tol = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"subproblem_tol{where} must be a positive finite float; "
                f"got {value!r}."
            ) from exc
        if not np.isfinite(tol) or tol <= 0.0:
            raise ValueError(
                f"subproblem_tol{where} must be positive and finite; got {tol!r}."
            )
        return tol

    def _subproblem_tol_at(self, iteration: int) -> float:
        """Return the inner tolerance for outer iteration ``iteration``."""
        if self._tol_rule is not None:
            return self._validate_subproblem_tol(
                self._tol_rule(int(iteration)), iteration=iteration
            )
        return self._tol_value

    def _state_curvature_scale(self, y: NDArray, u: NDArray) -> float:
        """Return ``m = median(|diag(J_yy)| / W)`` at ``(y, u)``, else 1.

        Uses the lumped ``J_yy`` when available.
        """
        try:
            lump = getattr(self.problem.obj, "obj_hess_state_state_lump", None)
            if lump is not None:
                diag = np.abs(as_vector(lump(y, u)))
            else:
                H = self.problem.obj.obj_hess_state_state(y, u)
                diag = np.abs(as_vector(H.diagonal()))
            ratio = diag / self.penalty_weights
            ratio = ratio[ratio > 0]
            if ratio.size == 0:
                return 1.0
            return float(np.median(ratio))
        except Exception:
            return 1.0

    def _normalize_iter_init(
        self, iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]]
    ) -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray]:
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        y = np.zeros(N_y)
        u = np.zeros(N_u)
        p = np.zeros(N_y)
        z = np.zeros(N_y)
        lam = np.zeros(N_y)

        if iter_init is None:
            pass
        elif isinstance(iter_init, Mapping):
            allowed = {"y", "u", "p", "z", "state_multiplier"}
            extra = set(iter_init.keys()) - allowed
            if extra:
                raise ValueError(
                    f"iter_init dict has unknown keys {sorted(extra)}; "
                    f"accepted keys are {sorted(allowed)}."
                )
            if "y" in iter_init:
                y = self._check_len(as_vector(iter_init["y"]), N_y, "y")
            if "u" in iter_init:
                u = self._check_len(as_vector(iter_init["u"]), N_u, "u")
            if "p" in iter_init:
                p = self._check_len(as_vector(iter_init["p"]), N_y, "p")
            if "z" in iter_init:
                z = self._check_len(as_vector(iter_init["z"]), N_y, "z")
            if "state_multiplier" in iter_init:
                lam = self._check_len(
                    as_vector(iter_init["state_multiplier"]), N_y,
                    "state_multiplier",
                )
        else:
            arr = as_vector(iter_init)
            # The trailing block is the (zero) control multiplier.
            if arr.shape[0] in (2 * N_y + N_u, 2 * N_y + 2 * N_u):
                y = arr[:N_y]
                u = arr[N_y:N_y + N_u]
                p = arr[N_y + N_u:2 * N_y + N_u]
            elif arr.shape[0] == N_u:
                u = arr
            else:
                raise ValueError(
                    f"iter_init array length must be N_u={N_u}, "
                    f"2*N_y+N_u={2 * N_y + N_u}, or 2*N_y+2*N_u="
                    f"{2 * N_y + 2 * N_u}; got {arr.shape[0]}."
                )
        return tuple(  # type: ignore[return-value]
            v.astype(np.float64, copy=True) for v in (y, u, p, z, lam)
        )

    @staticmethod
    def _check_len(v: NDArray, n: int, name: str) -> NDArray:
        if v.shape[0] != n:
            raise ValueError(
                f"iter_init['{name}'] must have length {n}; got {v.shape[0]}."
            )
        return v

    # ------------------------------------------------------------------
    # ADMM sub-steps
    # ------------------------------------------------------------------
    def _update_z(self, y: NDArray, lam: NDArray) -> NDArray:
        """Return ``clip(y + lam/beta)``."""
        return np.clip(
            as_vector(y) + as_vector(lam) / self.beta, self._lb, self._ub
        )

    def _update_lambda(
        self, lam: NDArray, y_new: NDArray, z_new: NDArray
    ) -> NDArray:
        """Return ``lam + beta (y - z)``.

        Not ``beta (q - P(q))``: ``z`` was built from the previous state.
        """
        return as_vector(lam) + self.beta * (as_vector(y_new) - as_vector(z_new))

    def _solve_u_subproblem(
        self,
        y_warm: NDArray,
        u_warm: NDArray,
        z: NDArray,
        lam: NDArray,
        iteration: int,
        return_adjoint: bool = True,
    ) -> _InnerOutcome:
        """Solve the ``u``-subproblem from the previous iterate.

        ``return_adjoint=False`` lets an inner CG return ``p`` as NaN.
        """
        self.sigma = sigma = self._subproblem_tol_at(iteration)
        self._shift.z = as_vector(z)
        self._shift.lam = as_vector(lam)
        self._shift.beta = self.beta

        # Rebuilt every iteration: the shifted objective changes.
        solver = make_inner_solver(
            self.subproblem_solver,
            self._u_subprob,
            {"y": as_vector(y_warm), "u": as_vector(u_warm)},
            sigma=sigma,
            inner_product=self._control_space,
            verbose=self.inner_verbose,
            opts=self.subproblem_solver_opts,
            callbacks=self._callbacks,
            return_adjoint=return_adjoint,
        )
        self.last_backend = solver
        sol = as_vector(solver.solve())
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        # CG's num_iter is one exact step; count its Krylov iterations.
        inner_iter = int(
            getattr(solver, "num_inner_iter", None)
            or getattr(solver, "num_iter", None)
            or 0
        )
        # Line-search solvers keep their PDE-solve counters on solver.reduced.
        counters = getattr(solver, "reduced", None) or solver
        return _InnerOutcome(
            y=as_vector(sol[:N_y]),
            u=as_vector(sol[N_y:N_y + N_u]),
            p=as_vector(sol[N_y + N_u:2 * N_y + N_u]),
            iterations=inner_iter,
            n_state_solves=int(getattr(counters, "n_state_solves", 0)),
            n_adjoint_solves=int(getattr(counters, "n_adjoint_solves", 0)),
            n_kkt_extra_solves=int(getattr(counters, "n_kkt_extra_solves", 0)),
            converged=bool(getattr(solver, "converged", False)),
            # ``or`` would misread an exactly converged inner solve as missing.
            relative_residual=float(
                float("nan")
                if getattr(solver, "relative_residual", None) is None
                else solver.relative_residual
            ),
            sigma=sigma,
        )

    # ------------------------------------------------------------------
    # Residuals / convergence
    # ------------------------------------------------------------------
    def _weighted_norm(self, v: NDArray) -> float:
        """Return ``||v||_W``."""
        vec = as_vector(v)
        return float(
            np.sqrt(max(float(np.sum(self.penalty_weights * vec * vec)), 0.0))
        )

    def _admm_residuals(
        self, y: NDArray, z: NDArray, y_prev: NDArray
    ) -> tuple[float, float]:
        """Return ``(||y - z||_W, beta ||y - y_prev||_W)``."""
        r_prim = self._weighted_norm(as_vector(y) - as_vector(z))
        r_dual = self.beta * self._weighted_norm(as_vector(y) - as_vector(y_prev))
        return r_prim, r_dual

    def _residual_reference(self, y: NDArray, z: NDArray) -> float:
        """Return the reference ``max(||y||_W, ||z||_W)``."""
        return max(self._weighted_norm(y), self._weighted_norm(z))

    def _is_converged(self, r_prim: float, r_dual: float, ref: float) -> bool:
        """Return whether both residuals pass ``max(rtol * ref, atol)``."""
        return (
            is_converged(r_prim, ref, self.rtol, self.atol)
            and is_converged(r_dual, ref, self.rtol, self.atol)
        )

    def _merit_e(self, r_prim: float, r_dual: float) -> float:
        """Return the merit ``beta r_prim^2 + r_dual^2 / beta``."""
        return self.beta * r_prim * r_prim + r_dual * r_dual / self.beta

    # ------------------------------------------------------------------
    # Outer loop
    # ------------------------------------------------------------------
    def _flat_output(self, y: NDArray, u: NDArray, p: NDArray) -> NDArray:
        return np.concatenate(
            [as_vector(y), as_vector(u), as_vector(p),
             np.zeros(self.num_control_dof)]
        )

    def _subproblem_adjoint(self, y: NDArray, u: NDArray,
                            lam: NDArray) -> NDArray:
        """Return the ``u``-subproblem's adjoint at its solution ``(y, u)``.

        Its state gradient ``J_y + W (lam_k + beta (y - z))`` is ``J_y + W lam``
        at the updated ``lam``.
        """
        g_y = as_vector(self.problem.obj.obj_grad_state(y, u))
        p = -as_vector(
            self.problem.pde.adjoint_solve(g_y + self.penalty_weights * lam)
        )
        self.n_kkt_extra_solves += 1
        return p

    def solve(self) -> NDArray:
        """Run ADMM-SC from the stored iterate; return the flat ``[y, u, p, 0]``."""
        from time import perf_counter

        self._callbacks.solve_begin(self)
        if self.record_history:
            from ...diagnostics import IterationHistory
            self.history = IterationHistory()
        else:
            self.history = None
        t0 = perf_counter()

        u, z, lam = self._u.copy(), self._z.copy(), self._lam.copy()
        y, p = self._y.copy(), self._p.copy()
        # Reset the reported values; keep the iterate for continuation.
        self.converged = False
        self.stop_reason = "max_iter"
        self.num_iters = 0
        self.last_iter = None
        self.outer_kkt = None
        self.relative_residual = None
        self.metrics = {}
        self.last_backend = None
        self.total_subproblem_iters = 0
        self.n_state_solves = 0
        self.n_adjoint_solves = 0
        self.n_kkt_extra_solves = 0

        # Only a KKT gate reads p before the end.
        defer_adjoint = (self.stop_criterion == "residual"
                         and self.subproblem_solver == "cg")
        adjoint_pending = False

        # The leading z-update needs y = S(u); later states come from the
        # inner solver.
        if not self._state_consistent:
            if self._nonlinear:
                self._reduced.seed_state(y)
            before = int(self._reduced.n_state_solves)
            y = as_vector(self._reduced.state_from_control(u))
            self.n_state_solves += int(self._reduced.n_state_solves) - before
            self._state_consistent = True

        for k in range(self.max_iter):
            # Held local until the subproblem is known finite, so an abort
            # cannot leave z paired with a state it was not built from.
            z_new = self._update_z(y, lam)

            outcome = self._solve_u_subproblem(
                y, u, z_new, lam, k, return_adjoint=not defer_adjoint)
            u_new, y_new, p_new = outcome.u, outcome.y, outcome.p
            inner_iter = outcome.iterations

            self.total_subproblem_iters += inner_iter
            self.n_state_solves += outcome.n_state_solves
            self.n_adjoint_solves += outcome.n_adjoint_solves
            self.n_kkt_extra_solves += outcome.n_kkt_extra_solves
            self.last_iter = k

            # Abort before the z-commit so the last finite iterate is kept.
            if not (
                np.all(np.isfinite(u_new))
                and np.all(np.isfinite(y_new))
                and (defer_adjoint or np.all(np.isfinite(p_new)))
            ):
                self.stop_reason = "nonfinite_subproblem"
                warnings.warn(
                    "ADMMSC: the u-subproblem returned a non-finite iterate; "
                    "returning the last finite iterate.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                break

            lam_new = self._update_lambda(lam, y_new, z_new)

            r_prim, r_dual = self._admm_residuals(y_new, z_new, y)
            ref = self._residual_reference(y_new, z_new)
            tol = stopping_target(ref, self.rtol, self.atol)
            relres_p = relative_quantity(r_prim, ref)
            relres_d = relative_quantity(r_dual, ref)
            merit_e = self._merit_e(r_prim, r_dual)
            residual_ok = self._is_converged(r_prim, r_dual, ref)

            outer: Optional[KKTResultSC] = None
            if self._outer_criterion is not None:
                # candidate=None recovers mu = -(J_y + E_y^T p).
                outer = self._outer_criterion.evaluate(
                    y_new, u_new, p_new, None, self.rtol, self.atol,
                )
                self.outer_kkt = outer
            kkt_ok = outer is not None and outer.converged
            if self.stop_criterion == "kkt":
                assert outer is not None
                outer_ok = kkt_ok
                relative = outer.relative_residual
            elif self.stop_criterion == "both":
                assert outer is not None
                outer_ok = residual_ok or kkt_ok
                relative = min(
                    max(relres_p, relres_d), outer.relative_residual
                )
            else:
                outer_ok = residual_ok
                relative = max(relres_p, relres_d)

            self.relative_residual = float(relative)
            self.metrics = {
                "relative_residual": self.relative_residual,
                "primal_relative": float(relres_p),
                "dual_relative": float(relres_d),
                "primal_residual": float(r_prim),
                "dual_residual": float(r_dual),
                "reference": float(ref),
                "target": float(tol),
                "beta": float(self.beta),
                "sigma": float(outcome.sigma),
                "merit_e": float(merit_e),
                "subproblem_relative_residual": outcome.relative_residual,
                **(outer.metrics if outer is not None else {}),
            }

            if self.verbose:
                print(
                    f"  [ADMMSC it {k:03d}]  "
                    f"r_p={r_prim:.3e}  r_d={r_dual:.3e}  tol={tol:.3e}  "
                    f"E={merit_e:.3e}  inner={inner_iter:>4d}  "
                    f"beta={self.beta:.2e}  "
                    f"||u||={np.linalg.norm(u_new):.3e}  "
                    f"y∈[{y_new.min():.4f},{y_new.max():.4f}]"
                    + (f"  relKKT={outer.relative_residual:.3e}"
                       if outer is not None else ""),
                    flush=True,
                )

            if self.history is not None:
                self._record_history(
                    iteration=k,
                    elapsed_s=perf_counter() - t0,
                    y=y_new, u=u_new, z=z_new, lam=lam, lam_new=lam_new,
                    outcome=outcome,
                    r_prim=r_prim, r_dual=r_dual, ref=ref, tol=tol,
                    relres_p=relres_p, relres_d=relres_d,
                    merit_e=merit_e, converged=outer_ok, outer=outer,
                )

            u, z, lam, y, p = u_new, z_new, lam_new, y_new, p_new
            adjoint_pending = defer_adjoint

            stopped = self._callbacks.iteration(self, k + 1, u)
            if outer_ok:
                self.converged = True
                self.stop_reason = "kkt_converged" if kkt_ok else "converged"
                break
            if stopped:
                self.stop_reason = "callback"
                break

            beta_next = float(self._beta_rule(self.beta, r_prim, r_dual, k))
            if not np.isfinite(beta_next) or beta_next <= 0.0:
                self.stop_reason = "invalid_beta_update"
                warnings.warn(
                    "ADMMSC: the beta rule returned the invalid penalty "
                    f"{beta_next!r}; returning the last finite iterate.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                break
            self.beta = beta_next

        self.num_iters = 0 if self.last_iter is None else self.last_iter + 1
        if adjoint_pending:
            p = self._subproblem_adjoint(y, u, lam)
        self._u, self._z, self._lam, self._y, self._p = u, z, lam, y, p

        self.iter = self._flat_output(y, u, p)
        self.y_opt = y.copy()
        self.u_opt = u.copy()
        self.p_opt = p.copy()
        self.lam_opt = None  # no control box
        self.z_opt = z.copy()
        self.state_multiplier_opt = lam.copy()
        self.state_multiplier_covector_opt = self.penalty_weights * lam

        if self.history is not None:
            self.history.t_solve_s = perf_counter() - t0
            self.history.stop_reason = str(self.stop_reason)
            self.history.n_state_solves = self.n_state_solves
            self.history.n_adjoint_solves = self.n_adjoint_solves
            self.history.n_kkt_extra_solves = self.n_kkt_extra_solves

        # The aborted paths have warned already.
        if self.stop_reason == "max_iter" and self.verbose:
            warnings.warn(
                f"ADMMSC did not converge within max_iter={self.max_iter} "
                f"(rtol={self.rtol:.1e}, atol={self.atol:.1e}).",
                UserWarning,
                stacklevel=2,
            )
        self._callbacks.solve_end(self)
        return self.iter

    def _record_history(
        self,
        *,
        iteration: int,
        elapsed_s: float,
        y: NDArray,
        u: NDArray,
        z: NDArray,
        lam: NDArray,
        lam_new: NDArray,
        outcome: _InnerOutcome,
        r_prim: float,
        r_dual: float,
        ref: float,
        tol: float,
        relres_p: float,
        relres_d: float,
        merit_e: float,
        converged: bool,
        outer: Optional[KKTResultSC] = None,
    ) -> None:
        """Append one outer iteration to :attr:`history`.

        ``augmented_term`` is the shift term at the subproblem's ``(z, lam)``.
        """
        assert self.history is not None
        d = as_vector(y) - as_vector(z)
        j_base = float(self.problem.obj.obj(y, u))
        augmented_term = float(lam @ (self.penalty_weights * d)) + 0.5 * (
            self.beta * float(d @ (self.penalty_weights * d))
        )
        self.history.add(
            iteration,
            elapsed_s,
            float(self.relative_residual),
            meta={
                "finite": True,
                "subproblem_converged": outcome.converged,
                "converged": converged,
                "subproblem_solver": self.subproblem_solver,
                "stop_criterion": self.stop_criterion,
            },
            beta=float(self.beta),
            sigma=float(outcome.sigma),
            num_subproblem_iters=float(outcome.iterations),
            j_base=j_base,
            augmented_term=augmented_term,
            j_augmented=j_base + augmented_term,
            feasibility_wnorm=float(r_prim),
            feasibility_reference=float(ref),
            feasibility_target=float(tol),
            feasibility_relative=float(relres_p),
            dual_wnorm=float(r_dual),
            dual_relative=float(relres_d),
            relative_residual=float(self.relative_residual),
            merit_e=float(merit_e),
            state_multiplier_linf=float(np.max(np.abs(lam_new), initial=0.0)),
            state_multiplier_wnorm=self._weighted_norm(lam_new),
            subproblem_relative_residual=outcome.relative_residual,
            **(outer.metrics if outer is not None else {}),
        )

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------
    @property
    def total_pde_solves(self) -> int:
        """All PDE solves of the last :meth:`solve` (state + adjoint + extra)."""
        return (
            self.n_state_solves + self.n_adjoint_solves + self.n_kkt_extra_solves
        )
