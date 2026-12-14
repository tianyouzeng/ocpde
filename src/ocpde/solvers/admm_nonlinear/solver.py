"""ADMM for control-constrained optimal control with nonlinear PDEs.

Solves ``min J(y, u)  s.t.  E(y, u) = 0,  a <= u <= b`` by the sweep

    u^{k+1} ~= argmin_u  J(S(u), u) - <lam^k, u - z^k>_{R_L}
                         + (beta/2) ||u - z^k||_{R_L}^2,
    z^{k+1}  = clip(u^{k+1} - lam^k / beta, a, b),
    lam^{k+1} = lam^k - beta (u^{k+1} - z^{k+1}).

Each ``u``-subproblem is solved to an absolute dual-gradient target
``epsilon_k`` and certified from the returned state and adjoint (no extra PDE
solve); an uncertified step is accepted with a warning but cannot end the
iteration.  ``converged`` is a numerical certificate assuming ``E_y``
nonsingular and a locally smooth branch ``y = S(u)``.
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
from ...problems.pde import PDENonlinear
from ..base import Solver, require_no_state_constraint
from ..callback import Callback, CallbackList
from ...utils.stopping import is_converged, stopping_target
from ...utils.vector import as_vector
from ..kkt_hilbert import (
    KKTResult,
    KKTStopCrit,
    make_kkt_criterion,
)
from .subproblem import (
    ADMMShiftState,
    NL_INNER_SOLVER_NAMES,
    make_inner_solver,
    make_subproblem_objective,
)


__all__ = ["ADMMNonlinear"]


BetaRule = Callable[[float, float, float, int], float]
SubproblemTolerance = Union[float, Callable[[int], float]]


@dataclass
class _InnerOutcome:
    """One solved and independently certified ADMM u-subproblem."""

    y: NDArray
    u: NDArray
    p: NDArray
    iterations: int
    tol: float
    grad_norm: float
    certified: bool
    solver_converged: bool
    n_state_solves: int
    n_adjoint_solves: int
    n_kkt_extra_solves: int


class ADMMNonlinear(Solver):
    """ADMM for box-constrained OCPs governed by a nonlinear PDE.

    :meth:`solve` returns ``[y | u | p | lam]``; with a box and
    ``clip_control=True`` the control is ``z``, and one extra forward and
    adjoint solve make the tuple coherent.  ``stop_reason`` is
    ``"converged"``, ``"max_iter"`` or ``"callback"``.

    Parameters
    ----------
    problem
        Problem with a ``PDENonlinear``; the box is optional.
    iter_init
        ``None``, ``u``, ``[y, u, p]``, ``[y, u, p, lam]``, or a dict with any
        of ``y, u, p, z, lam`` (missing entries zero, ``z`` defaults to ``u``).
    max_iter, rtol, atol
        Outer iteration limit and the tolerances of
        ``residual <= max(rtol * ref, atol)``.
    beta
        ``None`` (the control curvature scale), a positive float,
        ``"adaptive"`` (residual balancing), or a callable
        ``(beta, r_prim, r_dual, k) -> beta``.
    subproblem_tol
        Absolute dual-gradient tolerance of each subproblem, or a callable
        ``k -> tol``.
    subproblem_solver
        ``"gd"`` (BB1 steps), ``"ncg"`` or ``"lbfgs"``.
    subproblem_solver_opts
        Inner-solver options; ``iter_init``, ``inner_product``, ``rtol``,
        ``atol`` and ``callbacks`` are overridden.
    inner_product
        Control inner product of the inner solvers and the outer residuals.
    stop_criterion
        ``"residual"``, ``"kkt"`` or ``"both"``; each also requires the
        current subproblem to be certified.
    kkt_residual_mode
        Only ``"hilbert"``.
    clip_control
        Report the tuple at ``z`` rather than ``u`` when a box exists.
    verbose
        Per-iteration printing; ``!`` marks an uncertified subproblem.
    inner_verbose
        Forward ``verbose`` to the inner solver.
    record_history
        Record an :class:`IterationHistory`.
    complementarity_scale
        Step ``c`` of the KKT control block ``u - clip(u + mu/c)``.
    callbacks
        Observers of the run (:mod:`ocpde.solvers.callback`), also handed to
        every ``u``-subproblem solver; one stopped by a callback returns its
        last iterate to the sweep.  ``on_iteration`` gets the ``u``-subproblem
        control after iteration ``k``.  The curvature probe that sets ``beta``
        is bracketed by ``on_tuning_begin`` / ``on_tuning_end``.
    """

    _VALID_STOP_CRITERIA = ("kkt", "residual", "both")

    def __init__(
        self,
        problem: OCProblem,
        iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]] = None,
        max_iter: int = 200,
        rtol: float = 1e-6,
        atol: float = 1e-8,
        beta: Optional[Union[float, Literal["adaptive"], BetaRule]] = None,
        subproblem_tol: SubproblemTolerance = 1e-8,
        subproblem_solver: Literal["gd", "ncg", "lbfgs"] = "gd",
        subproblem_solver_opts: Optional[Mapping[str, Any]] = None,
        inner_product: Union[str, FEMSpaceHilbertOp] = "mass",
        stop_criterion: Literal["kkt", "residual", "both"] = "residual",
        kkt_residual_mode: str = "hilbert",
        clip_control: bool = True,
        verbose: bool = True,
        inner_verbose: bool = False,
        record_history: bool = False,
        complementarity_scale: float = 1.0,
        callbacks: Union[Iterable[Callback], CallbackList] = (),
    ):
        require_no_state_constraint(problem, "ADMMNonlinear")
        pde = problem.pde
        if not isinstance(pde, PDENonlinear):
            raise TypeError(
                "ADMMNonlinear requires problem.pde to be a "
                f"PDENonlinear; got {type(pde).__name__}."
            )

        self.problem = problem
        self._callbacks = CallbackList(callbacks)
        self.num_state_dof = int(pde.num_state_dof)
        self.num_control_dof = int(pde.num_control_dof)
        self.control_block_sizes = tuple(pde.control_block_sizes)

        self._R_L = as_vector(pde.control_lump_concat)
        if (
            self._R_L.shape[0] != self.num_control_dof
            or not np.all(np.isfinite(self._R_L))
            or np.any(self._R_L <= 0.0)
        ):
            raise ValueError(
                "pde.control_lump_concat must have num_control_dof finite, "
                "strictly positive entries."
            )
        self._state_lump = as_vector(pde.state_lump_diag)

        self.max_iter = int(max_iter)
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be >= 1; got {max_iter!r}.")
        self.rtol = float(rtol)
        self.atol = float(atol)
        if (
            not np.isfinite(self.rtol)
            or not np.isfinite(self.atol)
            or self.rtol < 0.0
            or self.atol < 0.0
        ):
            raise ValueError(
                "rtol and atol must be finite and non-negative; got "
                f"rtol={rtol!r}, atol={atol!r}."
            )

        self.verbose = bool(verbose)
        self.inner_verbose = bool(inner_verbose)
        self.record_history = bool(record_history)
        self.history = None
        self.clip_control = bool(clip_control)

        (self._y, self._u, self._p, self._z, self._lam) = (
            self._normalize_iter_init(iter_init)
        )

        self._callbacks.tuning_begin(self)
        self._curvature_m = self._control_curvature_scale(self._y, self._u)
        self._beta_rule: Optional[BetaRule] = None
        self._ab_mu = 10.0
        self._ab_tau = 2.0
        self._ab_beta_min = 1e-6
        self._ab_beta_max = 1e6
        self.beta = self._resolve_beta(beta)
        self._callbacks.tuning_end(self)
        self.adapt_beta = self._beta_rule is not None

        self.subproblem_solver = str(subproblem_solver).lower()
        if self.subproblem_solver == "cg":
            raise ValueError(
                "subproblem_solver='cg' is for linear PDEs only; use 'gd', "
                "'ncg' or 'lbfgs'."
            )
        if self.subproblem_solver not in NL_INNER_SOLVER_NAMES:
            raise ValueError(
                f"subproblem_solver must be one of {NL_INNER_SOLVER_NAMES}; "
                f"got {subproblem_solver!r}."
            )
        self.subproblem_solver_opts = dict(subproblem_solver_opts or {})

        self.subproblem_tol: SubproblemTolerance = subproblem_tol
        self._subproblem_tol_rule: Optional[Callable[[int], float]] = None
        self._subproblem_tol_value: Optional[float] = None
        if callable(subproblem_tol):
            self._subproblem_tol_rule = cast(Callable[[int], float], subproblem_tol)
        else:
            self._subproblem_tol_value = self._validate_subproblem_tol(
                subproblem_tol, iteration=None
            )

        self.stop_criterion = self._normalize_stop_criterion(stop_criterion)
        if not isinstance(kkt_residual_mode, str):
            raise TypeError("kkt_residual_mode must be the string 'hilbert'.")
        mode = kkt_residual_mode.lower()
        if mode == "linear":
            raise ValueError(
                "kkt_residual_mode='linear' is for linear PDEs only; use "
                "'hilbert' for ADMMNonlinear."
            )
        if mode != "hilbert":
            raise ValueError(
                "kkt_residual_mode must be 'hilbert' for ADMMNonlinear; "
                f"got {kkt_residual_mode!r}."
            )
        self.kkt_residual_mode = mode

        cc = problem.control_constraint
        if cc is None:
            self._lb: Optional[NDArray] = None
            self._ub: Optional[NDArray] = None
        else:
            self._lb = as_vector(cc.lower_bound)
            self._ub = as_vector(cc.upper_bound)

        self._control_space = FEMSpaceHilbertOp.from_spec(inner_product, pde)

        self._shift = ADMMShiftState(
            z=self._z.copy(), lam=self._lam.copy(), beta=self.beta
        )
        self._u_subprob_obj = make_subproblem_objective(
            problem.obj, self._R_L, self._shift
        )
        self._u_subprob = OCProblem(
            pde=pde, obj=self._u_subprob_obj, control_constraint=None
        )

        self._complementarity_scale = float(complementarity_scale)
        self._hilbert_criterion: Optional[KKTStopCrit] = (
            make_kkt_criterion(
                "hilbert",
                problem,
                inner_product=self._control_space,
                complementarity_scale=complementarity_scale,
                callbacks=self._callbacks, owner=self,
            )
            if self.stop_criterion in ("kkt", "both")
            else None
        )

        self.converged: Optional[bool] = None
        self.stop_reason: Optional[str] = None
        self.last_iter: Optional[int] = None
        self.iter: Optional[NDArray] = None
        self.total_inner_iter = 0
        self.total_pde_solves = 0
        self.n_final_state_solves = 0
        self.n_final_adjoint_solves = 0
        self.n_inner_failures = 0
        self.inner_converged_all: Optional[bool] = None
        self.last_inner_grad_norm: Optional[float] = None
        self.worst_inner_grad_ratio = 0.0

        self.n_state_solves = 0
        self.n_adjoint_solves = 0
        self.n_kkt_extra_solves = 0

    # ------------------------------------------------------------------
    # Validation and initialization
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_subproblem_tol(value: Any, iteration: Optional[int]) -> float:
        try:
            tol = float(value)
        except (TypeError, ValueError) as exc:
            where = "" if iteration is None else f" at outer iteration {iteration}"
            raise ValueError(
                f"subproblem_tol{where} must be a positive finite float; "
                f"got {value!r}."
            ) from exc
        if not np.isfinite(tol) or tol <= 0.0:
            where = "" if iteration is None else f" at outer iteration {iteration}"
            raise ValueError(
                f"subproblem_tol{where} must be positive and finite; got {tol!r}."
            )
        return tol

    def _subproblem_tol_at(self, iteration: int) -> float:
        if self._subproblem_tol_rule is None:
            assert self._subproblem_tol_value is not None
            return self._subproblem_tol_value
        value = self._subproblem_tol_rule(int(iteration))
        return self._validate_subproblem_tol(value, iteration=iteration)

    def _resolve_beta(
        self,
        beta: Optional[Union[float, Literal["adaptive"], BetaRule]],
    ) -> float:
        if beta is None:
            return self._curvature_m
        if isinstance(beta, str):
            if beta.lower() != "adaptive":
                raise ValueError(
                    "beta string must be 'adaptive'; "
                    f"got {beta!r}."
                )
            self._beta_rule = self._default_adaptive_beta
            return self._curvature_m
        if callable(beta):
            self._beta_rule = cast(BetaRule, beta)
            return self._curvature_m
        beta0 = float(beta)
        if not np.isfinite(beta0) or beta0 <= 0.0:
            raise ValueError(f"beta must be positive and finite; got {beta!r}.")
        return beta0

    def _default_adaptive_beta(
        self, beta: float, r_prim: float, r_dual: float, iteration: int
    ) -> float:
        _ = iteration
        if r_prim > self._ab_mu * r_dual:
            return min(beta * self._ab_tau, self._ab_beta_max)
        if r_dual > self._ab_mu * r_prim:
            return max(beta / self._ab_tau, self._ab_beta_min)
        return beta

    def _control_curvature_scale(self, y: NDArray, u: NDArray) -> float:
        """Return ``m = median(|diag(J_uu)| / R_L)`` at ``(y, u)``, else 1."""
        try:
            hess = self.problem.obj.obj_hess_control_control(y, u)
            diag = np.abs(as_vector(hess.diagonal()))
            mask = (self._R_L > 0.0) & np.isfinite(diag)
            ratio = diag[mask] / self._R_L[mask]
            ratio = ratio[np.isfinite(ratio) & (ratio > 0.0)]
            if ratio.size:
                scale = float(np.median(ratio))
                if np.isfinite(scale) and scale > 0.0:
                    return scale
        except Exception:
            pass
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
        n_y = self.num_state_dof
        n_u = self.num_control_dof
        y = np.zeros(n_y)
        u = np.zeros(n_u)
        p = np.zeros(n_y)
        z: Optional[NDArray] = None
        lam = np.zeros(n_u)

        if iter_init is None:
            pass
        elif isinstance(iter_init, Mapping):
            allowed = {"y", "u", "p", "z", "lam"}
            extra = set(iter_init) - allowed
            if extra:
                raise ValueError(
                    f"iter_init dict has unknown keys {sorted(extra)}; "
                    f"accepted keys are {sorted(allowed)}."
                )
            if "y" in iter_init:
                y = self._check_len(iter_init["y"], n_y, "y")
            if "u" in iter_init:
                u = self._check_len(iter_init["u"], n_u, "u")
            if "p" in iter_init:
                p = self._check_len(iter_init["p"], n_y, "p")
            if "z" in iter_init:
                z = self._check_len(iter_init["z"], n_u, "z")
            if "lam" in iter_init:
                lam = self._check_len(iter_init["lam"], n_u, "lam")
        else:
            arr = as_vector(iter_init)
            if arr.shape[0] == n_u:
                u = arr
            elif arr.shape[0] == 2 * n_y + n_u:
                y = arr[:n_y]
                u = arr[n_y:n_y + n_u]
                p = arr[n_y + n_u:]
            elif arr.shape[0] == 2 * n_y + 2 * n_u:
                y = arr[:n_y]
                u = arr[n_y:n_y + n_u]
                p = arr[n_y + n_u:2 * n_y + n_u]
                lam = arr[2 * n_y + n_u:]
            else:
                raise ValueError(
                    f"iter_init array length must be N_u={n_u}, "
                    f"2*N_y+N_u={2*n_y+n_u}, or "
                    f"2*N_y+2*N_u={2*n_y+2*n_u}; got {arr.shape[0]}."
                )

        if z is None:
            z = as_vector(u).copy()
        return tuple(
            as_vector(v).astype(np.float64, copy=True)
            for v in (y, u, p, z, lam)
        )  # type: ignore[return-value]

    @staticmethod
    def _check_len(value: NDArray, expected: int, name: str) -> NDArray:
        vec = as_vector(value)
        if vec.shape[0] != expected:
            raise ValueError(
                f"iter_init['{name}'] must have length {expected}; "
                f"got {vec.shape[0]}."
            )
        return vec

    # ------------------------------------------------------------------
    # ADMM substeps
    # ------------------------------------------------------------------
    def _solve_u_subproblem(
        self,
        y_warm: NDArray,
        u_warm: NDArray,
        z: NDArray,
        lam: NDArray,
        iteration: int,
        p_warm: Optional[NDArray] = None,
    ) -> _InnerOutcome:
        """Solve the u-subproblem from ``u_warm``.

        ``p_warm``, when given, is the KKT adjoint at ``(y_warm, u_warm)`` with
        ``y_warm = S(u_warm)``: the shift leaves ``J_y`` alone, so the pair seeds
        the inner solver's first evaluation.
        """
        epsilon = self._subproblem_tol_at(iteration)
        self._shift.z = as_vector(z)
        self._shift.lam = as_vector(lam)
        self._shift.beta = self.beta

        solver = make_inner_solver(
            self.subproblem_solver,
            self._u_subprob,
            {"y": as_vector(y_warm), "u": as_vector(u_warm)},
            tol=epsilon,
            inner_product=self._control_space,
            verbose=self.inner_verbose,
            opts=self.subproblem_solver_opts,
            callbacks=self._callbacks,
        )
        if p_warm is not None:
            solver.reduced.seed_solution(u_warm, y_warm, p_warm)
        sol = as_vector(solver.solve())
        n_y = self.num_state_dof
        n_u = self.num_control_dof
        y = sol[:n_y]
        u = sol[n_y:n_y + n_u]
        p = sol[n_y + n_u:2 * n_y + n_u]

        # Certify before the shared shift changes.
        g_sub = (
            as_vector(self._u_subprob_obj.obj_grad_control(y, u))
            + as_vector(self.problem.pde.apply_jac_control_T(y, u, p))
        )
        try:
            grad_norm = float(self._control_space.dual_norm(g_sub))
        except Exception:
            grad_norm = float("inf")
        if not np.isfinite(grad_norm):
            grad_norm = float("inf")
        certified = grad_norm <= epsilon

        iterations = getattr(solver, "num_iter", 0)
        iterations = 0 if iterations is None else int(iterations)
        reduced = getattr(solver, "reduced", None)
        n_state = int(getattr(reduced, "n_state_solves", 0))
        n_adjoint = int(getattr(reduced, "n_adjoint_solves", 0))
        n_kkt_extra = int(getattr(reduced, "n_kkt_extra_solves", 0))

        return _InnerOutcome(
            y=as_vector(y),
            u=as_vector(u),
            p=as_vector(p),
            iterations=iterations,
            tol=epsilon,
            grad_norm=grad_norm,
            certified=certified,
            solver_converged=bool(getattr(solver, "converged", False)),
            n_state_solves=n_state,
            n_adjoint_solves=n_adjoint,
            n_kkt_extra_solves=n_kkt_extra,
        )

    def _update_z(self, u: NDArray, lam: NDArray) -> NDArray:
        z = as_vector(u) - as_vector(lam) / self.beta
        if self._lb is not None:
            z = np.clip(z, self._lb, self._ub)
        return as_vector(z)

    def _update_lambda(self, lam: NDArray, u: NDArray, z: NDArray) -> NDArray:
        return as_vector(lam) - self.beta * (as_vector(u) - as_vector(z))

    def _update_adaptive_beta(
        self, r_prim: float, r_dual: float, iteration: int
    ) -> bool:
        if self._beta_rule is None:
            return False
        beta_new = float(self._beta_rule(self.beta, r_prim, r_dual, iteration))
        if not np.isfinite(beta_new) or beta_new <= 0.0:
            raise ValueError(
                "beta rule returned a non-positive or non-finite value: "
                f"{beta_new!r}."
            )
        changed = beta_new != self.beta
        self.beta = beta_new
        return changed

    # ------------------------------------------------------------------
    # Residuals and stopping
    # ------------------------------------------------------------------
    def _control_norm(self, value: NDArray) -> float:
        return self._control_space.norm(as_vector(value))

    def _admm_residuals(
        self, u: NDArray, z: NDArray, z_previous: NDArray
    ) -> tuple[float, float]:
        return (
            self._control_norm(as_vector(u) - as_vector(z)),
            self.beta * self._control_norm(as_vector(z) - as_vector(z_previous)),
        )

    def _admm_residual_refs(
        self, u: NDArray, z: NDArray, lam: NDArray
    ) -> tuple[float, float]:
        return (
            max(self._control_norm(u), self._control_norm(z)),
            self._control_norm(lam),
        )

    def _residual_converged(
        self, r_prim: float, ref_prim: float, r_dual: float, ref_dual: float
    ) -> bool:
        return (
            is_converged(r_prim, ref_prim, self.rtol, self.atol)
            and is_converged(r_dual, ref_dual, self.rtol, self.atol)
        )

    def _is_converged(
        self,
        r_prim: float,
        ref_prim: float,
        r_dual: float,
        ref_dual: float,
        kkt_ok: Optional[bool],
    ) -> bool:
        residual_ok = self._residual_converged(
            r_prim, ref_prim, r_dual, ref_dual
        )
        if self.stop_criterion == "residual":
            return residual_ok
        assert kkt_ok is not None
        if self.stop_criterion == "kkt":
            return kkt_ok
        return residual_ok or kkt_ok

    # ------------------------------------------------------------------
    # Coherent public output
    # ------------------------------------------------------------------
    def _flat_output(
        self, y: NDArray, u: NDArray, p: NDArray, lam: NDArray
    ) -> NDArray:
        return np.concatenate(
            [as_vector(y), as_vector(u), as_vector(p), as_vector(lam)]
        )

    def _reconstruct_projected_output(
        self,
        y_u: NDArray,
        u: NDArray,
        p_u: NDArray,
        z: NDArray,
        lam: NDArray,
        *,
        count_as_final: bool = True,
    ) -> NDArray:
        if np.array_equal(as_vector(u), as_vector(z)):
            return self._flat_output(y_u, z, p_u, lam)

        pde = self.problem.pde
        y_z = as_vector(pde.state_solve(z, y0=y_u))
        if count_as_final:
            self.n_final_state_solves += 1
        self.total_pde_solves += 1
        self.n_kkt_extra_solves += 1

        g_y = as_vector(self.problem.obj.obj_grad_state(y_z, z))
        p_z = as_vector(pde.adjoint_solve(y_z, z, -g_y))
        if count_as_final:
            self.n_final_adjoint_solves += 1
        self.total_pde_solves += 1
        self.n_kkt_extra_solves += 1
        return self._flat_output(y_z, z, p_z, lam)

    def _criterion(self) -> KKTStopCrit:
        """Return the KKT criterion, building it on first use."""
        if self._hilbert_criterion is None:
            self._hilbert_criterion = make_kkt_criterion(
                "hilbert",
                self.problem,
                inner_product=self._control_space,
                complementarity_scale=self._complementarity_scale,
                callbacks=self._callbacks, owner=self,
            )
        return self._hilbert_criterion

    def _report_kkt(self, report: NDArray) -> KKTResult:
        n_y = self.num_state_dof
        n_u = self.num_control_dof
        return self._criterion().evaluate(
            report[:n_y],
            report[n_y:n_y + n_u],
            report[n_y + n_u:2 * n_y + n_u],
            self.rtol,
            self.atol,
        )

    def _record_iteration_history(
        self,
        k: int,
        elapsed_s: float,
        outcome: _InnerOutcome,
        inner_grad_ratio: float,
        r_prim: float,
        ref_prim: float,
        r_dual: float,
        ref_dual: float,
        kkt_result: Optional[KKTResult],
    ) -> None:
        """Record diagnostics for one outer iteration."""
        assert self.history is not None
        tol_prim = stopping_target(ref_prim, self.rtol, self.atol)
        tol_dual = stopping_target(ref_dual, self.rtol, self.atol)
        relres_prim = (
            r_prim / ref_prim if ref_prim > 0.0 else float("inf")
        )
        relres_dual = (
            r_dual / ref_dual if ref_dual > 0.0 else float("inf")
        )
        aux = dict(
            r_prim=r_prim,
            r_dual=r_dual,
            ref_p=ref_prim,
            ref_d=ref_dual,
            tol_p=tol_prim,
            tol_d=tol_dual,
            relres_p=relres_prim,
            relres_d=relres_dual,
            beta=self.beta,
            inner_iter=float(outcome.iterations),
            inner_tol=outcome.tol,
            inner_grad_norm=outcome.grad_norm,
            inner_grad_ratio=inner_grad_ratio,
            inner_converged=float(outcome.certified),
            inner_solver_converged=float(outcome.solver_converged),
        )
        if kkt_result is None:
            merit = max(r_prim, r_dual)
        else:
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
        self.history.add(k, elapsed_s, merit, **aux)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def solve(self) -> NDArray:
        """Run ADMM from the stored iterate; return the flat ``[y, u, p, lam]``."""
        from time import perf_counter

        self._callbacks.solve_begin(self)
        if self.record_history:
            from ...diagnostics import IterationHistory

            self.history = IterationHistory()
        else:
            self.history = None
        t0 = perf_counter()

        y = self._y.copy()
        u = self._u.copy()
        p = self._p.copy()
        z = self._z.copy()
        lam = self._lam.copy()

        self.total_inner_iter = 0
        self.total_pde_solves = 0
        self.n_final_state_solves = 0
        self.n_final_adjoint_solves = 0
        self.n_inner_failures = 0
        self.inner_converged_all = None
        self.last_inner_grad_norm = None
        self.worst_inner_grad_ratio = 0.0
        self.n_state_solves = 0
        self.n_adjoint_solves = 0
        self.n_kkt_extra_solves = 0

        converged = False
        stopped = False
        report_cache: Optional[tuple[NDArray, NDArray]] = None
        record_kkt = self.stop_criterion in ("kkt", "both")
        report_projected = self._lb is not None and self.clip_control

        for k in range(self.max_iter):
            z_previous = z.copy()
            # From k = 1 on, (y, u, p) is the previous inner solver's coherent output.
            outcome = self._solve_u_subproblem(
                y, u, z, lam, k, p_warm=p if k > 0 else None)
            y_new, u_new, p_new = outcome.y, outcome.u, outcome.p
            z_new = self._update_z(u_new, lam)
            lam_new = self._update_lambda(lam, u_new, z_new)

            self.total_inner_iter += outcome.iterations
            self.n_state_solves += outcome.n_state_solves
            self.n_adjoint_solves += outcome.n_adjoint_solves
            self.n_kkt_extra_solves += outcome.n_kkt_extra_solves
            self.total_pde_solves += (
                outcome.n_state_solves
                + outcome.n_adjoint_solves
                + outcome.n_kkt_extra_solves
            )
            self.last_inner_grad_norm = outcome.grad_norm
            ratio = outcome.grad_norm / outcome.tol
            if not np.isfinite(ratio):
                ratio = float("inf")
            self.worst_inner_grad_ratio = max(self.worst_inner_grad_ratio, ratio)
            if not outcome.certified:
                self.n_inner_failures += 1

            r_prim, r_dual = self._admm_residuals(
                u_new, z_new, z_previous
            )
            ref_prim, ref_dual = self._admm_residual_refs(
                u_new, z_new, lam_new
            )
            residual_ok = self._residual_converged(
                r_prim, ref_prim, r_dual, ref_dual
            )

            kkt_ok: Optional[bool] = None
            kkt: Optional[float] = None
            kkt_result: Optional[KKTResult] = None
            if record_kkt:
                # Test the control the returned tuple carries.
                kkt_control = z_new if report_projected else u_new
                kkt_result = self._criterion().evaluate(
                    y_new, kkt_control, p_new, self.rtol, self.atol
                )
                kkt_ok = kkt_result.converged
                kkt = kkt_result.residual

            outer_ok = self._is_converged(
                r_prim, ref_prim, r_dual, ref_dual, kkt_ok
            )
            outer_ok = outer_ok and outcome.certified

            # A KKT-only stop is confirmed on the coherent tuple returned.
            kkt_only_reason = (
                outer_ok
                and report_projected
                and self.stop_criterion in ("kkt", "both")
                and bool(kkt_ok)
                and not (self.stop_criterion == "both" and residual_ok)
            )
            if kkt_only_reason:
                needed_projection_solves = not np.array_equal(u_new, z_new)
                report = self._reconstruct_projected_output(
                    y_new,
                    u_new,
                    p_new,
                    z_new,
                    lam_new,
                    count_as_final=False,
                )
                coherent = self._report_kkt(report)
                kkt_result = coherent
                kkt_ok = coherent.converged
                kkt = coherent.residual
                outer_ok = coherent.converged
                # A failed check is not cached: an unchanged z can pair with a
                # newer multiplier or branch.  A passing one is the returned
                # tuple, so its solves count as final.
                if coherent.converged:
                    report_cache = (z_new.copy(), report.copy())
                    if needed_projection_solves:
                        self.n_final_state_solves += 1
                        self.n_final_adjoint_solves += 1

            if self.verbose:
                tol_p = stopping_target(ref_prim, self.rtol, self.atol)
                tol_d = stopping_target(ref_dual, self.rtol, self.atol)
                kkt_str = f"KKT={kkt:.3e}  " if kkt is not None else ""
                inner_mark = "" if outcome.certified else "!"
                bounds_str = (
                    f"  z in [{z_new.min():.4f},{z_new.max():.4f}]"
                    if self._lb is not None
                    else ""
                )
                print(
                    f"  [ADMM-NL it {k:03d}]  "
                    f"r_p/tol={r_prim:.3e}/{tol_p:.3e}  "
                    f"r_d/tol={r_dual:.3e}/{tol_d:.3e}  "
                    f"{kkt_str}inner={outcome.iterations:>3d}{inner_mark}  "
                    f"||g_inner||*={outcome.grad_norm:.3e}/"
                    f"{outcome.tol:.1e}  beta={self.beta:.2e}"
                    + bounds_str
                )

            if self.history is not None:
                self._record_iteration_history(
                    k=k,
                    elapsed_s=perf_counter() - t0,
                    outcome=outcome,
                    inner_grad_ratio=ratio,
                    r_prim=r_prim,
                    ref_prim=ref_prim,
                    r_dual=r_dual,
                    ref_dual=ref_dual,
                    kkt_result=kkt_result,
                )

            y, u, p, z, lam = y_new, u_new, p_new, z_new, lam_new
            self.last_iter = k
            stopped = self._callbacks.iteration(self, k + 1, u)
            if outer_ok:
                converged = True
                break
            if stopped:
                break

            self._update_adaptive_beta(r_prim, r_dual, k)

        self.converged = converged
        self.stop_reason = ("converged" if converged
                            else "callback" if stopped else "max_iter")
        self.inner_converged_all = self.n_inner_failures == 0
        self._y, self._u, self._p = y, u, p
        self._z, self._lam = z, lam

        if report_projected:
            if report_cache is not None and np.array_equal(report_cache[0], z):
                self.iter = report_cache[1].copy()
            else:
                self.iter = self._reconstruct_projected_output(y, u, p, z, lam)
        else:
            self.iter = self._flat_output(y, u, p, lam)

        if self.history is not None:
            self.history.t_solve_s = perf_counter() - t0
            self.history.stop_reason = self.stop_reason
            self.history.n_state_solves = self.n_state_solves
            self.history.n_adjoint_solves = self.n_adjoint_solves
            self.history.n_kkt_extra_solves = self.n_kkt_extra_solves

        if self.n_inner_failures:
            warnings.warn(
                f"ADMMNonlinear: {self.n_inner_failures} u-subproblem solve(s) "
                "missed subproblem_tol (worst achieved/target ratio "
                f"{self.worst_inner_grad_ratio:.3e}); raise "
                "subproblem_solver_opts['max_iter'] or loosen subproblem_tol.",
                UserWarning,
                stacklevel=2,
            )
        if self.stop_reason == "max_iter" and self.verbose:
            warnings.warn(
                f"ADMMNonlinear did not converge within max_iter={self.max_iter} "
                f"(stop_criterion={self.stop_criterion!r}, "
                f"rtol={self.rtol:.1e}, atol={self.atol:.1e}).",
                UserWarning,
                stacklevel=2,
            )
        self._callbacks.solve_end(self)
        return self.iter

    # ------------------------------------------------------------------
    # Public accessors and diagnostics
    # ------------------------------------------------------------------
    @property
    def z(self) -> NDArray:
        """Exactly box-feasible projected control at the current ADMM iterate."""
        return self._z

    @property
    def multiplier(self) -> NDArray:
        """ADMM multiplier ``lam`` (sign convention ``-<lam, u - z>``)."""
        return self._lam

    @property
    def unprojected_control(self) -> NDArray:
        """Copy of the final u-subproblem control retained for continuation."""
        return self._u.copy()

    def kkt_residual(self, sol: Optional[NDArray] = None) -> KKTResult:
        """Evaluate the KKT criterion at a flat iterate (default: the last output)."""
        value = self.iter if sol is None else sol
        if value is None:
            raise RuntimeError("no iterate available; call solve() first.")
        vec = as_vector(value)
        expected_min = 2 * self.num_state_dof + self.num_control_dof
        if vec.shape[0] < expected_min:
            raise ValueError(
                f"flat KKT iterate must have at least {expected_min} entries; "
                f"got {vec.shape[0]}."
            )
        return self._report_kkt(vec)
