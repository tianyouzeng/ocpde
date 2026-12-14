"""ADMM solver for control-constrained optimal control problems.

Solves ``min J(y, u)  s.t.  E(y, u) = 0,  a <= u <= b`` for a linear or a
nonlinear PDE.  With ``u = z`` coupled in the lumped control mass ``R_L``, one
sweep is

    (u)   u^{k+1} ~= argmin_u  J(S(u), u) - <lam^k, u - z^k>_{R_L}
                               + (beta/2) ||u - z^k||_{R_L}^2,
    (z)   z^{k+1}  = clip(u^{k+1} - lam^k / beta, a, b),
    (lam) lam^{k+1} = lam^k - beta (u^{k+1} - z^{k+1}).

The ``u``-step is an unconstrained OCP in ``u`` with ``y = S(u)``, solved by
``subproblem_solver`` warm-started at ``u^k`` to the relative gradient
tolerance ``sigma``.  Convergence needs ``u -> J(S(u), u)`` convex and
``0 < sigma < sqrt(2m)/(sqrt(2m)+sqrt(beta))``, ``m`` the strong convexity
modulus of ``J`` in ``u``; for a nonlinear PDE the rule is a heuristic and
``converged`` a numerical certificate only.

An inner solve that does no work (too small an inner ``max_iter``) makes both
residuals of ``stop_criterion="residual"`` vanish spuriously; ``"kkt"`` is
immune.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Optional, Union, cast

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
from ..base import Solver, require_no_state_constraint
from ..callback import Callback, CallbackList
from ...utils.validation import positive_finite
from ...utils.vector import as_vector
from ..kkt_hilbert import (
    KKTStopCrit,
    KKTResult,
    make_kkt_criterion,
)
from .subproblem import (
    ADMMShiftState,
    INNER_SOLVER_NAMES,
    make_inner_solver,
    make_subproblem_objective,
)


__all__ = ["ADMMLinear"]


@dataclass
class _InnerOutcome:
    """One solved ``u``-subproblem: its coherent iterate and PDE-solve counts."""

    y: NDArray
    u: NDArray
    p: NDArray
    iterations: int
    n_state_solves: int
    n_adjoint_solves: int
    n_kkt_extra_solves: int
    sigma: float  # the inner tolerance this sweep was solved to


def _auto_sigma(beta: float, m: float = 1.0) -> float:
    """Return 0.9 times the bound ``sqrt(2m)/(sqrt(2m)+sqrt(beta))`` on sigma."""
    s2m = np.sqrt(2.0 * float(m))
    return 0.9 * s2m / (s2m + np.sqrt(float(beta)))


class ADMMLinear(Solver):
    """ADMM solver for control-constrained optimal control problems.

    :meth:`solve` returns ``[y | u | p | lam]`` (length ``2*N_y + 2*N_u``) with
    ``y``, ``p`` the state and adjoint of the reported control: the projected
    ``z`` when a box exists and ``clip_control=True`` (one extra forward and
    adjoint solve), else ``u``.  ``stop_reason`` is ``"converged"``,
    ``"max_iter"``, ``"callback"``, ``"nonfinite_subproblem"`` or
    ``"invalid_beta_update"``; the last two warn and keep the last finite
    iterate.  A repeated
    :meth:`solve` resumes from the stored iterate.

    Parameters
    ----------
    problem : OCProblem
        Problem with a linear or nonlinear PDE; the control box is optional.
    iter_init : NDArray | dict, optional
        Initial ``u``, ``[y, u, p]`` or ``[y, u, p, lam]``, or a dict with any
        of ``y, u, p, z, lam`` (missing entries zero, ``z`` defaults to
        ``u``).  Zeros by default.
    max_iter : int
        Maximum number of outer iterations.
    rtol : float
        Relative tolerance of the test ``residual <= max(rtol * ref, atol)``.
    atol : float
        Absolute floor of that test.
    beta : float | "adaptive" | callable | None
        Penalty.  ``None``: fixed at the control curvature scale
        ``m = median(|diag(J_uu)| / R_L)`` (``~ alpha``); a float: fixed;
        ``"adaptive"``: residual balancing tuned by ``beta_update_param``; a
        callable ``(beta, r_prim, r_dual, k) -> beta``: applied after every
        outer iteration, without clamps.
    beta_update_param : dict, optional
        Parameters of ``"adaptive"`` (ignored with a warning otherwise):
        ``beta`` is multiplied (divided) by ``tau`` when ``r_prim`` (``r_dual``)
        exceeds ``mu`` times the other, clamped to ``[min, max]``.  Keys and
        defaults: ``init`` (``m``), ``tau`` (2), ``mu`` (10), ``min`` (1e-6),
        ``max`` (1e6); ``None`` lifts a clamp.
    subproblem_tol : float | callable, optional
        Relative inner tolerance ``sigma``.  ``None``:
        ``0.9 sqrt(2m)/(sqrt(2m)+sqrt(beta))``, following ``beta``; a callable
        ``k -> sigma`` is evaluated per outer iteration.  The value in force
        is :attr:`sigma`.
    subproblem_solver : {"cg", "gd", "ncg", "lbfgs"}, optional
        Inner solver; ``None`` picks ``"cg"`` for a linear PDE with a constant
        objective Hessian and ``"gd"`` otherwise.
    subproblem_solver_opts : dict, optional
        Options forwarded to the inner solver; ``rtol``/``atol`` default to
        ``sigma``/0, ``iter_init``, ``inner_product`` and ``callbacks`` are
        overridden.
    inner_product : {"mass", "euclidean"} | FEMSpaceHilbertOp
        Control inner product of the inner solvers and the outer residuals.
    stop_criterion : {"kkt", "residual", "both"}
        ``"residual"``: ``||u - z||`` against ``max(||u||, ||z||)`` and
        ``beta ||z - z_prev||`` against ``||lam||``.  ``"kkt"``: the KKT
        criterion at ``(S(u), u, p(u))``.  ``"both"``: either.
    kkt_residual_mode : {"hilbert", "linear"}
        KKT criterion of ``"kkt"``/``"both"`` and :meth:`kkt_residual`;
        ``"linear"`` (state reference ``||K y|| + ||M u|| + ||f||``) needs a
        linear PDE.
    clip_control : bool
        Report the tuple at ``z`` rather than ``u`` when a box exists.
    verbose : bool
        Per-iteration printing.
    inner_verbose : bool
        Forward ``verbose`` to the inner solver.
    record_history : bool
        Record an :class:`IterationHistory`.
    complementarity_scale : float
        Step ``c`` of the KKT control block ``u - clip(u + mu/c)``.
    callbacks : iterable of Callback
        Observers of the run (:mod:`ocpde.solvers.callback`), also handed to
        every ``u``-subproblem solver; one stopped by a callback returns its
        last iterate to the sweep.  ``on_iteration`` gets the ``u``-subproblem
        control after iteration ``k``; ``relative_residual``, ``metrics`` and
        ``last_kkt`` hold its stopping test.  The curvature probe that sets
        ``beta`` is bracketed by ``on_tuning_begin`` / ``on_tuning_end``.
    """

    _VALID_STOP_CRITERIA = ("kkt", "residual", "both")
    _BETA_KEYS = frozenset({"init", "tau", "mu", "min", "max"})

    def __init__(
        self,
        problem: OCProblem,
        iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]] = None,
        max_iter: int = 200,
        rtol: float = 1e-6,
        atol: float = 0,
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
        stop_criterion: Literal["kkt", "residual", "both"] = "residual",
        kkt_residual_mode: Literal["hilbert", "linear"] = "hilbert",
        clip_control: bool = True,
        verbose: bool = True,
        inner_verbose: bool = False,
        record_history: bool = False,
        complementarity_scale: float = 1.0,
        callbacks: Union[Iterable[Callback], CallbackList] = (),
    ):
        require_no_state_constraint(problem, "ADMMLinear")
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
        self._lq_reduced = (not self._nonlinear) and bool(
            getattr(problem.obj, "is_obj_hess_const", False)
        )

        self.problem = problem
        self._callbacks = CallbackList(callbacks)
        self.num_state_dof = problem.pde.num_state_dof
        self.num_control_dof = problem.pde.num_control_dof
        self.control_block_sizes = problem.pde.control_block_sizes

        # Lumped, so that the z-projection is a pointwise clip.
        self._R_L = as_vector(problem.pde.control_lump_concat)
        self._state_lump = as_vector(problem.pde.state_lump_diag)

        # Parsed first: the curvature probe evaluates J_uu at it.
        (self._y, self._u, self._p, self._z, self._lam) = self._normalize_iter_init(
            iter_init
        )

        self._callbacks.tuning_begin(self)
        self._curvature_m = self._control_curvature_scale(self._y, self._u)

        self.beta = self._resolve_beta(beta, beta_update_param)
        self._callbacks.tuning_end(self)

        self.max_iter = int(max_iter)
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.verbose = bool(verbose)
        self.inner_verbose = bool(inner_verbose)
        self.record_history = bool(record_history)
        self.history = None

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

        self.stop_criterion = self._normalize_stop_criterion(stop_criterion)
        self.kkt_residual_mode = str(kkt_residual_mode).lower()
        if self.kkt_residual_mode not in ("hilbert", "linear"):
            raise ValueError(
                f"kkt_residual_mode must be 'hilbert' or 'linear'; got "
                f"{kkt_residual_mode!r}."
            )
        self.clip_control = bool(clip_control)

        self.subproblem_tol = subproblem_tol
        self._tol_rule: Optional[Callable[[int], float]] = (
            cast("Callable[[int], float]", subproblem_tol)
            if callable(subproblem_tol) else None
        )
        self._tol_value: Optional[float] = (
            None if subproblem_tol is None or self._tol_rule is not None
            else self._validate_subproblem_tol(subproblem_tol, iteration=None)
        )
        self.sigma: Optional[float] = (
            None if self._tol_rule is not None else self._subproblem_tol_at(0)
        )

        cc = problem.control_constraint
        if cc is not None:
            self._lb = as_vector(cc.lower_bound)
            self._ub = as_vector(cc.upper_bound)
        else:
            self._lb = None
            self._ub = None

        self._control_space = FEMSpaceHilbertOp.from_spec(inner_product, problem.pde)

        # Built once; solve() updates the shift in place.
        self._shift = ADMMShiftState(
            z=self._z.copy(),
            lam=self._lam.copy(),
            beta=self.beta,
        )
        self._u_subprob_obj = make_subproblem_objective(
            problem.obj, self._R_L, self._shift
        )
        self._u_subprob = OCProblem(
            pde=problem.pde, obj=self._u_subprob_obj, control_constraint=None
        )

        # Used only to reconstruct the coherent output at z.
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
        self.last_kkt = None
        self.relative_residual: Optional[float] = None
        self.metrics: dict[str, float] = {}
        # The last inner solver, kept for diagnostics.
        self.last_backend: Optional[Any] = None
        self.total_subproblem_iters: int = 0
        self.n_final_state_solves: int = 0
        self.n_final_adjoint_solves: int = 0
        self.n_state_solves: int = 0
        self.n_adjoint_solves: int = 0
        self.n_kkt_extra_solves: int = 0

        # Built eagerly for a KKT stop and for mode "linear", which must reject
        # a nonlinear PDE here; otherwise on first use.
        self._complementarity_scale = float(complementarity_scale)
        self._hilbert_criterion: Optional[KKTStopCrit] = (
            make_kkt_criterion(
                self.kkt_residual_mode,
                problem,
                inner_product=self._control_space,
                complementarity_scale=complementarity_scale,
                callbacks=self._callbacks, owner=self,
            )
            if self.stop_criterion in ("kkt", "both")
            or self.kkt_residual_mode == "linear"
            else None
        )

    # ------------------------------------------------------------------
    # Validation / parsing
    # ------------------------------------------------------------------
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

        Call ONLY when constructing :class:`ADMMLinear`.
        """
        self._beta_rule: Callable[[float, float, float, int], float]

        if not isinstance(beta, str):
            if beta_update_param:
                warnings.warn(
                    "ADMMLinear: beta_update_param is ignored unless "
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
        beta_min = 1e-6
        beta_max = 1e6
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
        """Return ``sigma`` for outer iteration ``iteration``."""
        if self._tol_rule is not None:
            return self._validate_subproblem_tol(
                self._tol_rule(int(iteration)), iteration=iteration
            )
        if self._tol_value is not None:
            return self._tol_value
        # The auto default tracks an adaptive beta.
        return _auto_sigma(self.beta, self._curvature_m)

    def _control_curvature_scale(self, y: NDArray, u: NDArray) -> float:
        """Return ``m = median(|diag(J_uu)| / R_L)`` at ``(y, u)``, else 1."""
        try:
            H = self.problem.obj.obj_hess_control_control(y, u)
            diagH = np.abs(as_vector(H.diagonal()))
            mask = self._R_L > 0
            ratio = diagH[mask] / self._R_L[mask]
            ratio = ratio[ratio > 0]
            if ratio.size == 0:
                return 1.0
            return float(np.median(ratio))
        except Exception:
            return 1.0

    @classmethod
    def _normalize_stop_criterion(cls, value: str) -> str:
        if not isinstance(value, str) or value.lower() not in cls._VALID_STOP_CRITERIA:
            raise ValueError(
                f"stop_criterion must be one of {cls._VALID_STOP_CRITERIA}; "
                f"got {value!r}."
            )
        return value.lower()

    def _normalize_iter_init(
        self, iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]]
    ) -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray]:
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        y = np.zeros(N_y)
        u = np.zeros(N_u)
        p = np.zeros(N_y)
        z = None
        lam = np.zeros(N_u)

        if iter_init is None:
            pass
        elif isinstance(iter_init, Mapping):
            allowed = {"y", "u", "p", "z", "lam"}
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
                z = self._check_len(as_vector(iter_init["z"]), N_u, "z")
            if "lam" in iter_init:
                lam = self._check_len(as_vector(iter_init["lam"]), N_u, "lam")
        else:
            arr = as_vector(iter_init)
            if arr.shape[0] == 2 * N_y + 2 * N_u:
                y = arr[:N_y]
                u = arr[N_y:N_y + N_u]
                p = arr[N_y + N_u:2 * N_y + N_u]
                lam = arr[2 * N_y + N_u:]
            elif arr.shape[0] == 2 * N_y + N_u:
                y = arr[:N_y]
                u = arr[N_y:N_y + N_u]
                p = arr[N_y + N_u:]
            elif arr.shape[0] == N_u:
                u = arr
            else:
                raise ValueError(
                    f"iter_init array length must be N_u={N_u}, "
                    f"2*N_y+N_u={2 * N_y + N_u}, or 2*N_y+2*N_u="
                    f"{2 * N_y + 2 * N_u}; got {arr.shape[0]}."
                )
        if z is None:
            z = u.copy()
        return (
            y.astype(np.float64, copy=True),
            u.astype(np.float64, copy=True),
            p.astype(np.float64, copy=True),
            z.astype(np.float64, copy=True),
            lam.astype(np.float64, copy=True),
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
    def _solve_u_subproblem(
        self,
        y_warm: NDArray,
        u_warm: NDArray,
        p_warm: NDArray,
        z: NDArray,
        lam: NDArray,
        iteration: int,
        reuse_warm: bool = False,
    ) -> _InnerOutcome:
        """Solve the ``u``-subproblem from the previous iterate.

        Starting at ``u_warm`` makes the inner relative stop the sigma-rule.
        ``reuse_warm`` asserts ``(y_warm, p_warm) = (S(u_warm), p(u_warm))``.
        """
        self.sigma = sigma = self._subproblem_tol_at(iteration)
        self._shift.z = as_vector(z)
        self._shift.lam = as_vector(lam)
        self._shift.beta = self.beta

        # Rebuilt every iteration: the shifted objective changes.
        solver = make_inner_solver(
            self.subproblem_solver,
            self._u_subprob,
            {"y": as_vector(y_warm), "u": as_vector(u_warm),
             "p": as_vector(p_warm)},
            sigma=sigma,
            inner_product=self._control_space,
            verbose=self.inner_verbose,
            opts=self.subproblem_solver_opts,
            reuse_state_adjoint=reuse_warm,
            callbacks=self._callbacks,
        )
        self.last_backend = solver
        sol = as_vector(solver.solve())
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        y = as_vector(sol[:N_y])
        u = as_vector(sol[N_y:N_y + N_u])
        p = as_vector(sol[N_y + N_u:2 * N_y + N_u])
        # CG's num_iter is one exact step; count its Krylov iterations.
        inner_iter = int(
            getattr(solver, "num_inner_iter", None)
            or getattr(solver, "num_iter", None)
            or 0
        )

        # Line-search solvers keep their PDE-solve counters on solver.reduced.
        counters = getattr(solver, "reduced", None) or solver
        return _InnerOutcome(
            y=y,
            u=u,
            p=p,
            iterations=inner_iter,
            n_state_solves=int(getattr(counters, "n_state_solves", 0)),
            n_adjoint_solves=int(getattr(counters, "n_adjoint_solves", 0)),
            n_kkt_extra_solves=int(getattr(counters, "n_kkt_extra_solves", 0)),
            sigma=sigma,
        )

    def _update_z(self, u_new: NDArray, lam: NDArray) -> NDArray:
        z = as_vector(u_new) - as_vector(lam) / self.beta
        if self._lb is not None:
            z = np.clip(z, self._lb, self._ub)
        return z

    def _update_lambda(
        self, lam: NDArray, u_new: NDArray, z_new: NDArray
    ) -> NDArray:
        return as_vector(lam) - self.beta * (as_vector(u_new) - as_vector(z_new))

    # ------------------------------------------------------------------
    # Residuals / convergence
    # ------------------------------------------------------------------
    def _control_norm(self, v: NDArray) -> float:
        """Return ``||v||_{M_c}`` in the ``inner_product`` metric."""
        return self._control_space.norm(as_vector(v))

    def _admm_residuals(
        self, u: NDArray, z: NDArray, z_prev: NDArray
    ) -> tuple[float, float]:
        """Return ``(||u - z||, beta ||z - z_prev||)`` in the ``M_c`` norm."""
        r_prim = self._control_norm(as_vector(u) - as_vector(z))
        r_dual = self.beta * self._control_norm(as_vector(z) - as_vector(z_prev))
        return r_prim, r_dual

    def _admm_residual_refs(
        self, u: NDArray, z: NDArray, lam: NDArray
    ) -> tuple[float, float]:
        """Return the references ``(max(||u||, ||z||), ||lam||)``."""
        ref_prim = max(self._control_norm(u), self._control_norm(z))
        ref_dual = self._control_norm(lam)
        return ref_prim, ref_dual

    def _is_converged(
        self,
        r_prim: float,
        ref_prim: float,
        r_dual: float,
        ref_dual: float,
        kkt_ok: Optional[bool] = None,
    ) -> bool:
        """Apply ``stop_criterion``; ``kkt_ok`` is needed for ``"kkt"``/``"both"``."""
        res_ok = self._residual_converged(r_prim, ref_prim, r_dual, ref_dual)
        if self.stop_criterion == "residual":
            return res_ok
        assert kkt_ok is not None  # the outer loop computes it for "kkt"/"both"
        if self.stop_criterion == "kkt":
            return kkt_ok
        return kkt_ok or res_ok  # "both"

    def _residual_converged(
        self, r_prim: float, ref_prim: float, r_dual: float, ref_dual: float
    ) -> bool:
        """Return whether both residuals pass ``max(rtol*ref, atol)``."""
        return (
            is_converged(r_prim, ref_prim, self.rtol, self.atol)
            and is_converged(r_dual, ref_dual, self.rtol, self.atol)
        )

    # ------------------------------------------------------------------
    # Output reconstruction
    # ------------------------------------------------------------------
    def _flat_output(
        self, y: NDArray, u: NDArray, p: NDArray, lam: NDArray
    ) -> NDArray:
        return np.concatenate(
            [as_vector(y), as_vector(u), as_vector(p), as_vector(lam)]
        )

    def _reconstruct_projected_output(
        self, y_u: NDArray, u: NDArray, p_u: NDArray, z: NDArray, lam: NDArray
    ) -> NDArray:
        """Return ``[S(z), z, p(z), lam]``; a no-op when ``z == u``.

        The counters use ``reconstruct_kkt``'s own count, which omits the
        forward solve on a state-memo hit.
        """
        if np.array_equal(as_vector(u), as_vector(z)):
            return self._flat_output(y_u, z, p_u, lam)

        if self._nonlinear:
            self._reduced.seed_state(as_vector(y_u))
        before = int(self._reduced.n_kkt_extra_solves)
        y_z, p_z = self._reduced.reconstruct_kkt(as_vector(z))
        extra = int(self._reduced.n_kkt_extra_solves) - before
        self.n_kkt_extra_solves += extra
        self.n_final_state_solves += extra - 1
        self.n_final_adjoint_solves += 1
        return self._flat_output(y_z, z, p_z, lam)

    # ------------------------------------------------------------------
    # Outer loop
    # ------------------------------------------------------------------
    def solve(self) -> NDArray:
        """Run ADMM from the stored iterate; return the flat ``[y, u, p, lam]``."""
        from time import perf_counter

        self._callbacks.solve_begin(self)
        if self.record_history:
            from ...diagnostics import IterationHistory
            self.history = IterationHistory()
        t0 = perf_counter()

        u, z, lam = self._u.copy(), self._z.copy(), self._lam.copy()
        y, p = self._y.copy(), self._p.copy()
        # Reset the reported values; keep the iterate for continuation.
        self.converged = False
        self.stop_reason = "max_iter"
        self.num_iters = 0
        self.last_iter = None
        self.last_kkt = None
        self.relative_residual = None
        self.metrics = {}
        self.last_backend = None
        self.total_subproblem_iters = 0
        self.n_final_state_solves = 0
        self.n_final_adjoint_solves = 0
        self.n_state_solves = 0
        self.n_adjoint_solves = 0
        self.n_kkt_extra_solves = 0

        # The KKT residual costs a Riesz solve; compute it only for a KKT stop.
        record_kkt = self.stop_criterion in ("kkt", "both")
        report_projected = self._lb is not None and self.clip_control

        # (y, p) equals (S(u), p(u)) only after the first CG sweep.
        warm_consistent = False
        for k in range(self.max_iter):
            z_prev = z

            outcome = self._solve_u_subproblem(
                y, u, p, z, lam, k, reuse_warm=warm_consistent
            )
            u_new, y_new, p_new = outcome.u, outcome.y, outcome.p
            inner_iter = outcome.iterations
            warm_consistent = self.subproblem_solver == "cg"

            self.total_subproblem_iters += inner_iter
            self.n_state_solves += outcome.n_state_solves
            self.n_adjoint_solves += outcome.n_adjoint_solves
            self.n_kkt_extra_solves += outcome.n_kkt_extra_solves
            self.last_iter = k

            # Abort before the projection so the last finite iterate is kept.
            if not (
                np.all(np.isfinite(u_new))
                and np.all(np.isfinite(y_new))
                and np.all(np.isfinite(p_new))
            ):
                self.stop_reason = "nonfinite_subproblem"
                warnings.warn(
                    "ADMMLinear: the u-subproblem returned a non-finite iterate; "
                    "returning the last finite iterate.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                break

            z_new = self._update_z(u_new, lam)
            lam_new = self._update_lambda(lam, u_new, z_new)

            r_prim, r_dual = self._admm_residuals(u_new, z_new, z_prev)
            ref_prim, ref_dual = self._admm_residual_refs(u_new, z_new, lam_new)
            relres_p = relative_quantity(r_prim, ref_prim)
            relres_d = relative_quantity(r_dual, ref_dual)
            tol_p = stopping_target(ref_prim, self.rtol, self.atol)
            tol_d = stopping_target(ref_dual, self.rtol, self.atol)
            # At the coherent (S(u), u, p(u)) only the complementarity block is
            # nonzero, so no PDE solve is needed.
            kkt_ok: Optional[bool] = None
            kkt: Optional[float] = None
            kkt_result: Optional[KKTResult] = None
            if record_kkt:
                kkt_result = self._criterion().evaluate(
                    y_new, u_new, p_new, self.rtol, self.atol
                )
                kkt = kkt_result.residual
                kkt_ok = kkt_result.converged
            outer_ok = self._is_converged(
                r_prim, ref_prim, r_dual, ref_dual, kkt_ok
            )

            residual_relative = max(relres_p, relres_d)
            kkt_relative = (
                float(kkt_result.relative_residual)
                if kkt_result is not None
                else float("inf")
            )
            # "both" stops on whichever criterion passes first.
            if self.stop_criterion == "residual":
                relative = residual_relative
            elif self.stop_criterion == "kkt":
                relative = kkt_relative
            else:
                relative = min(residual_relative, kkt_relative)
            self.last_kkt = kkt_result
            self.relative_residual = float(relative)
            self.metrics = {
                "residual_relative": float(residual_relative),
                "primal_relative": float(relres_p),
                "dual_relative": float(relres_d),
                "primal_residual": float(r_prim),
                "dual_residual": float(r_dual),
                "primal_reference": float(ref_prim),
                "dual_reference": float(ref_dual),
                "beta": float(self.beta),
                "sigma": float(outcome.sigma),
            }
            if kkt_result is not None:
                self.metrics["kkt_relative"] = kkt_relative

            if self.verbose:
                kkt_str = (
                    f"KKT={kkt:.3e}  " if kkt is not None else ""
                )
                bounds_str = (
                    f"  u∈[{u_new.min():.4f},{u_new.max():.4f}]"
                    if self._lb is not None else ""
                )
                print(
                    f"  [ADMM it {k:03d}]  "
                    f"r_p/tol={r_prim:.3e}/{tol_p:.3e}  "
                    f"r_d/tol={r_dual:.3e}/{tol_d:.3e}  "
                    f"{kkt_str}inner={inner_iter:>3d}  "
                    f"beta={self.beta:.2e}  "
                    f"||y||={np.linalg.norm(y_new):.3e}  "
                    f"||u||={np.linalg.norm(u_new):.3e}"
                    + bounds_str
                )

            if self.history is not None:
                aux = dict(
                    r_prim=r_prim, r_dual=r_dual,
                    ref_p=ref_prim, ref_d=ref_dual,
                    tol_p=tol_p, tol_d=tol_d,
                    relres_p=relres_p, relres_d=relres_d,
                    inner_iter=float(inner_iter), beta=self.beta,
                )
                if kkt_result is not None:
                    merit = kkt_result.residual
                    aux.update(
                        kkt_res_y=kkt_result.r_y_norm,
                        kkt_res_p=kkt_result.r_p_norm,
                        kkt_res_u=kkt_result.r_c_norm,
                        kkt_ref_y=kkt_result.ref_y,
                        kkt_ref_p=kkt_result.ref_p,
                        kkt_ref_u=kkt_result.ref_c,
                        kkt_tol_y=kkt_result.tol_y,
                        kkt_tol_p=kkt_result.tol_p,
                        kkt_tol_u=kkt_result.tol_c,
                        kkt_relres_y=kkt_result.relres_y,
                        kkt_relres_p=kkt_result.relres_p,
                        kkt_relres_u=kkt_result.relres_c,
                    )
                else:
                    merit = max(r_prim, r_dual)
                self.history.add(k, perf_counter() - t0, merit, **aux)

            u, z, lam, y, p = u_new, z_new, lam_new, y_new, p_new

            stopped = self._callbacks.iteration(self, k + 1, u)
            if outer_ok:
                self.converged = True
                self.stop_reason = "converged"
                break
            if stopped:
                self.stop_reason = "callback"
                break

            beta_next = float(self._beta_rule(self.beta, r_prim, r_dual, k))
            if not np.isfinite(beta_next) or beta_next <= 0.0:
                self.stop_reason = "invalid_beta_update"
                warnings.warn(
                    "ADMMLinear: the beta rule returned the invalid penalty "
                    f"{beta_next!r}; returning the last finite iterate.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                break
            self.beta = beta_next

        self.num_iters = 0 if self.last_iter is None else self.last_iter + 1
        self._u, self._z, self._lam, self._y, self._p = u, z, lam, y, p

        self.iter = (
            self._reconstruct_projected_output(y, u, p, z, lam)
            if report_projected
            else self._flat_output(y, u, p, lam)
        )

        if self.history is not None:
            self.history.t_solve_s = perf_counter() - t0
            self.history.stop_reason = str(self.stop_reason)
            self.history.n_state_solves = self.n_state_solves
            self.history.n_adjoint_solves = self.n_adjoint_solves
            self.history.n_kkt_extra_solves = self.n_kkt_extra_solves

        # The aborted paths have warned already.
        if self.stop_reason == "max_iter" and self.verbose:
            warnings.warn(
                f"ADMMLinear did not converge within max_iter={self.max_iter} "
                f"(stop_criterion={self.stop_criterion!r}, "
                f"rtol={self.rtol:.1e}, atol={self.atol:.1e}).",
                UserWarning,
                stacklevel=2,
            )
        self._callbacks.solve_end(self)
        return self.iter

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------
    @property
    def z(self) -> NDArray:
        """The exactly box-feasible projected control ``z`` at exit."""
        return self._z

    @property
    def multiplier(self) -> NDArray:
        """The ADMM/box Lagrange multiplier ``lam`` at exit."""
        return self._lam

    @property
    def unprojected_control(self) -> NDArray:
        """Copy of the final ``u``-subproblem control retained for continuation."""
        return self._u.copy()

    @property
    def total_pde_solves(self) -> int:
        """All PDE solves of the last :meth:`solve` (state + adjoint + extra)."""
        return (
            self.n_state_solves + self.n_adjoint_solves + self.n_kkt_extra_solves
        )

    def _criterion(self) -> KKTStopCrit:
        """Return the KKT criterion, building it on first use."""
        if self._hilbert_criterion is None:
            self._hilbert_criterion = make_kkt_criterion(
                self.kkt_residual_mode,
                self.problem,
                inner_product=self._control_space,
                complementarity_scale=self._complementarity_scale,
                callbacks=self._callbacks, owner=self,
            )
        return self._hilbert_criterion

    def kkt_residual(self, sol: Optional[NDArray] = None) -> KKTResult:
        """Evaluate the KKT criterion at a flat ``[y, u, p, ...]`` iterate.

        ``sol`` defaults to the output of the last :meth:`solve`.
        """
        sol = self.iter if sol is None else sol
        if sol is None:
            raise RuntimeError("no iterate available; call solve() first.")
        v = as_vector(sol)
        n_y = self.num_state_dof
        n_u = self.num_control_dof
        if v.shape[0] < 2 * n_y + n_u:
            raise ValueError(
                f"flat KKT iterate must have at least {2 * n_y + n_u} entries; "
                f"got {v.shape[0]}."
            )
        return self._criterion().evaluate(
            v[:n_y], v[n_y:n_y + n_u], v[n_y + n_u:2 * n_y + n_u],
            self.rtol, self.atol,
        )
