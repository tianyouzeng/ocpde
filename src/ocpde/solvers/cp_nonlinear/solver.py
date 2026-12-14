"""Chambolle--Pock solver for nonlinear-PDE OCPs with a control box.

Solves ``min F(y) + G(u)  s.t.  E(y, u) = 0,  a <= u <= b`` for convex ``F``
and ``G``, with ``y = S(u)`` the state branch selected by warm-started
nonlinear solves.  With the state dual ``q`` stored as the covector
``mu = R_Y q`` (``R_Y`` the lumped state mass), one iteration is

    u^{k+1} = prox_{tau (G + I_[a,b])}(u^k - tau S'(u^k)* q^k),
    ubar    = u^{k+1} + theta (u^{k+1} - u^k),
    q^{k+1} = prox_{sigma F*}(q^k + sigma ybar),

where ``S'(u)* q = -R_U^{-1} E_u^T E_y^{-T} mu`` at ``y = S(u)``, and
``ybar`` is ``S(ubar)`` (``dual_state_mode="full"``) or the tangent state
``y + S'(u^k)(ubar - u^k)`` (``"linearized"``).  The carried state is always
the nonlinear solve ``S(u^{k+1})``, so every Jacobian is evaluated at a
feasible point.

``E_y`` must be nonsingular along the selected branch, and convergence is not
guaranteed when ``u -> F(S(u)) + G(u)`` is nonconvex.  The built-in proximal
maps are those of a constant-Hessian objective with pointwise curvature; a
nonquadratic objective needs user proximal maps, and the classical stepsize
rule needs a user bound on ``sup ||S'(u)||``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Literal, Optional, Union

import numpy as np
from numpy.typing import NDArray

from ...linalg.fem_hilbert_translater import FEMSpaceHilbertOp
from ...problems.discrete import OCProblem
from ...problems.pde import PDENonlinear
from ..base import Solver, require_no_state_constraint
from ..callback import Callback, CallbackList
from ...utils.stopping import is_converged
from ...utils.vector import as_vector
from ..kkt_hilbert import (
    KKTResult,
    KKTStopCrit,
    make_kkt_criterion,
)


__all__ = ["CPNonlinear"]


_NONLOCAL_REL_TOL = 0.25
_VALID_DUAL_STATE_MODES = ("full", "linearized")


class CPNonlinear(Solver):
    """Chambolle--Pock solver for nonlinear-PDE OCPs with a control box.

    :meth:`solve` returns ``[y | u | p | lam]`` (length ``2*N_y + 2*N_u``) with
    ``y = S(u)``, ``p = -E_y^{-T} mu`` and ``lam = R_L^{-1}(J_u + E_u^T p)``,
    ``R_L`` the lumped control mass; a ``u`` moved by clipping gets a new
    state and adjoint.  ``stop_reason`` is ``"converged"``, ``"max_iter"`` or
    ``"callback"``, and a solve that reaches ``max_iter`` warns when
    ``verbose``.  A repeated :meth:`solve` resumes from the stored ``(u, mu)``
    and state.

    Parameters
    ----------
    problem : OCProblem
        Problem with a nonlinear PDE and a separable convex objective
        ``J = F(y) + G(u)``; the control box is optional and a state
        constraint is rejected.
    iter_init : NDArray | dict, optional
        Initial ``u``, ``[y, u, p]`` or ``[y, u, p, lam]``, or a dict with any
        of ``y, u, p, mu``.  ``y`` warm-starts the first state solve, ``p``
        gives ``mu = -E_y^T p`` at the solved state unless ``mu`` is given,
        and ``lam`` is ignored.  Zeros by default.
    max_iter : int
        Maximum number of iterations.
    rtol : float
        Relative tolerance of the test ``residual <= max(rtol * ref, atol)``.
    atol : float
        Absolute floor of that test.
    stepsize : (float, float) | "classical" | None
        Explicit ``(tau, sigma)``, or the classical rule (also for ``None``):
        ``tau sigma L^2 = 0.9`` and ``tau/sigma = 1/m`` with
        ``L = pdesol_op_norm`` and ``m`` the median control curvature (1 with
        two custom proximal maps).  ``"enlarged"`` is rejected.
    pdesol_op_norm : float, optional
        Bound ``L >= sup ||S'(u)||`` over the iterates; required by the
        classical rule.
    theta : float
        Extrapolation parameter in ``[0, 1]``.
    dual_state_mode : {"full", "linearized"}
        State of the dual step: ``S(ubar)``, or the tangent state at the
        current ``(y, u)`` (a linearized solve in place of a nonlinear one).
    pde_tol : float
        Tolerance of every nonlinear, tangent and adjoint solve, and the bound
        on ``||E(y, u)||_2`` that gates an iterate-change stop.
    inner_product : {"mass", "euclidean"} | FEMSpaceHilbertOp
        Control inner product of ``S'(u)*``, the iterate norms and the KKT
        criterion; the built-in control prox uses ``R_L``.
    stop_criterion : {"iterate", "kkt", "both"}
        ``"iterate"``: the relative changes of ``u`` and ``mu``, gated by
        ``pde_tol``.  ``"kkt"``: the KKT criterion at
        ``(y, u, -E_y^{-T} mu)``, whose adjoint solve the next step reuses.
        ``"both"``: either.
    kkt_residual_mode : {"hilbert"}
        KKT criterion of ``"kkt"``/``"both"`` and :meth:`kkt_residual`.
    clip_control : bool
        Clip the returned ``u`` to the box.
    verbose : bool
        Per-iteration printing and the non-convergence warning.
    record_history : bool
        Record an :class:`IterationHistory`.
    complementarity_scale : float
        Step ``c`` of the KKT control block ``u - clip(u + mu/c)``.
    prox_control : callable, optional
        ``(v, step) -> prox_{step (G + I_[a,b])}(v)`` in the control inner
        product; it must enforce the box.  ``None``: the built-in prox.
    prox_state : callable, optional
        ``(v, step) -> prox_{step F}(v)`` in the ``R_Y`` metric; the dual prox
        follows by Moreau's identity.  ``None``: the built-in prox.  A
        nonquadratic objective needs both maps.
    callbacks : iterable of Callback
        Observers of the run (:mod:`ocpde.solvers.callback`).
        ``on_iteration`` gets the control ``u`` after step ``k``;
        ``relative_residual`` and ``metrics`` hold its stopping test.  The
        step-size choice is bracketed by ``on_tuning_begin`` /
        ``on_tuning_end``.
    """

    _VALID_STOP_CRITERIA = ("iterate", "kkt", "both")

    def __init__(
        self,
        problem: OCProblem,
        iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]] = None,
        max_iter: int = 10000,
        rtol: float = 1e-6,
        atol: float = 1e-8,
        stepsize: Optional[
            Union[tuple[float, float], Literal["classical", "enlarged"]]
        ] = "classical",
        pdesol_op_norm: Optional[float] = None,
        theta: float = 1.0,
        dual_state_mode: Literal["full", "linearized"] = "full",
        pde_tol: float = 1e-10,
        inner_product: Union[str, FEMSpaceHilbertOp] = "mass",
        stop_criterion: Literal["iterate", "kkt", "both"] = "iterate",
        kkt_residual_mode: str = "hilbert",
        clip_control: bool = True,
        verbose: bool = True,
        record_history: bool = False,
        complementarity_scale: float = 1.0,
        prox_control: Optional[Callable[[NDArray, float], NDArray]] = None,
        prox_state: Optional[Callable[[NDArray, float], NDArray]] = None,
        callbacks: Union[Iterable[Callback], CallbackList] = (),
    ) -> None:
        require_no_state_constraint(problem, "CPNonlinear")
        pde = problem.pde
        if not isinstance(pde, PDENonlinear):
            raise TypeError(
                "CPNonlinear requires problem.pde to be a "
                f"PDENonlinear; got {type(pde).__name__}."
            )

        self.problem = problem
        self._callbacks = CallbackList(callbacks)
        self.num_state_dof = int(pde.num_state_dof)
        self.num_control_dof = int(pde.num_control_dof)
        self.control_block_sizes = tuple(pde.control_block_sizes)

        for name, prox in (
            ("prox_control", prox_control),
            ("prox_state", prox_state),
        ):
            if prox is not None and not callable(prox):
                raise TypeError(f"{name} must be callable or None.")
        self._prox_control_callable = prox_control
        self._prox_state_callable = prox_state

        if not bool(getattr(problem.obj, "is_obj_hess_block_diagonal", False)):
            raise ValueError(
                "CPNonlinear requires a separable objective "
                "J(y,u)=F(y)+G(u) (problem.obj.is_obj_hess_block_diagonal "
                "must be True)."
            )
        is_quadratic = bool(
            getattr(problem.obj, "is_obj_hess_const", False)
        )
        has_custom_pair = prox_control is not None and prox_state is not None
        if not is_quadratic and not has_custom_pair:
            raise ValueError(
                "CPNonlinear requires both prox_control and prox_state for "
                "a nonquadratic objective "
                "(problem.obj.is_obj_hess_const is False)."
            )
        self._uses_quadratic_prox_data = is_quadratic and not has_custom_pair

        self._control_lump = as_vector(pde.control_lump_concat)
        self._state_lump = as_vector(pde.state_lump_diag)
        if (
            self._control_lump.shape[0] != self.num_control_dof
            or not np.all(np.isfinite(self._control_lump))
            or np.any(self._control_lump <= 0.0)
        ):
            raise ValueError(
                "pde.control_lump_concat must have num_control_dof finite, "
                "strictly positive entries."
            )
        if (
            self._state_lump.shape[0] != self.num_state_dof
            or not np.all(np.isfinite(self._state_lump))
            or np.any(self._state_lump <= 0.0)
        ):
            raise ValueError(
                "pde.state_lump_diag must have num_state_dof finite, "
                "strictly positive entries."
            )

        cc = problem.control_constraint
        if cc is None:
            self._lb: Optional[NDArray] = None
            self._ub: Optional[NDArray] = None
        else:
            self._lb = as_vector(cc.lower_bound)
            self._ub = as_vector(cc.upper_bound)

        self._control_space = FEMSpaceHilbertOp.from_spec(inner_product, pde)
        if self._uses_quadratic_prox_data:
            self._extract_quad_weights()
        else:
            self._lam_y = None
            self._lam_u = None
            self._c_tilde = None
            self._m_med = 1.0
            self._m_min = 0.0

        self._state_warm, self._u, self._pending_p, self._mu = self._normalize_iter_init(iter_init)
        self._y: Optional[NDArray] = None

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

        self.pde_tol = float(pde_tol)
        if not np.isfinite(self.pde_tol) or self.pde_tol <= 0.0:
            raise ValueError(
                f"pde_tol must be positive and finite; got {pde_tol!r}."
            )
        self.theta = float(theta)
        if not np.isfinite(self.theta) or not 0.0 <= self.theta <= 1.0:
            raise ValueError(
                f"theta must lie in [0, 1]; got {theta!r}."
            )
        if (
            not isinstance(dual_state_mode, str)
            or dual_state_mode.lower() not in _VALID_DUAL_STATE_MODES
        ):
            raise ValueError(
                "dual_state_mode must be 'full' or 'linearized'; got "
                f"{dual_state_mode!r}."
            )
        self.dual_state_mode = dual_state_mode.lower()

        self.stop_criterion = self._normalize_stop_criterion(stop_criterion)
        if not isinstance(kkt_residual_mode, str):
            raise TypeError("kkt_residual_mode must be the string 'hilbert'.")
        mode = kkt_residual_mode.lower()
        if mode == "linear":
            raise ValueError(
                "kkt_residual_mode='linear' is for linear PDEs only; use "
                "'hilbert' for CPNonlinear."
            )
        if mode != "hilbert":
            raise ValueError(
                "kkt_residual_mode must be 'hilbert' for CPNonlinear; got "
                f"{kkt_residual_mode!r}."
            )
        self.kkt_residual_mode = mode

        self.clip_control = bool(clip_control)
        self.verbose = bool(verbose)
        self.record_history = bool(record_history)
        self.history = None

        self.n_state_solves = 0
        self.n_linearized_state_solves = 0
        self.n_adjoint_solves = 0
        self.n_kkt_extra_solves = 0

        self.pdesol_op_norm_used: Optional[float] = None
        self._callbacks.tuning_begin(self)
        self.tau, self.sigma = self._resolve_stepsizes(
            stepsize, pdesol_op_norm
        )
        self._callbacks.tuning_end(self)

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
        self.relative_residual: Optional[float] = None
        self.metrics: dict[str, float] = {}
        self.last_iter: Optional[int] = None
        self.iter: Optional[NDArray] = None
        self._p: Optional[NDArray] = None
        self._lam: Optional[NDArray] = None

    # ------------------------------------------------------------------
    # Quadratic proximal data
    # ------------------------------------------------------------------
    def _extract_quad_weights(self) -> None:
        """Probe the pointwise weights and linear term of the built-in proxes.

        ``lam_y = lump(F'') / R_Y`` and ``lam_u = lump(G'') / R_L``, with the
        objective's lump of each Hessian if supplied and its row sums
        otherwise.
        """
        obj = self.problem.obj
        y0 = np.zeros(self.num_state_dof)
        u0 = np.zeros(self.num_control_dof)

        def _lump_of(hess_mat: Any, lump_callable: Any) -> NDArray:
            if lump_callable is not None:
                return as_vector(lump_callable(y0, u0))
            return as_vector(
                np.asarray(hess_mat @ np.ones(hess_mat.shape[1]))
            )

        A = obj.obj_hess_state_state(y0, u0)
        a_lump = _lump_of(
            A, getattr(obj, "obj_hess_state_state_lump", None)
        )
        lam_y = a_lump / self._state_lump
        if not np.all(np.isfinite(lam_y)) or np.any(lam_y < 0.0):
            raise ValueError(
                "CPNonlinear requires finite, non-negative state curvature."
            )
        self._lam_y = lam_y

        B = obj.obj_hess_control_control(y0, u0)
        b_lump = _lump_of(
            B, getattr(obj, "obj_hess_control_control_lump", None)
        )
        # The built-in prox uses R_L even when inner_product is a consistent Gram.
        lam_u = b_lump / self._control_lump
        if not np.all(np.isfinite(lam_u)) or np.any(lam_u < 0.0):
            raise ValueError(
                "CPNonlinear requires finite, non-negative control curvature."
            )
        self._lam_u = lam_u
        self._warn_if_control_nonlocal(B)

        # G(u) = u^T B u / 2 - c^T u + const, so c = -G'(0); the prox uses
        # c_tilde = R_L^{-1} c, not the inner_product Riesz map.
        c_cov = -as_vector(obj.obj_grad_control(y0, u0))
        if float(np.linalg.norm(c_cov, np.inf)) > 0.0:
            self._c_tilde: Optional[NDArray] = c_cov / self._control_lump
        else:
            self._c_tilde = None

        # m_med sets the classical tau/sigma ratio.
        positive = self._lam_u[self._lam_u > 0.0]
        self._m_med = (
            float(np.median(positive)) if positive.size > 0 else 1.0
        )
        self._m_min = (
            float(self._lam_u.min()) if self._lam_u.size > 0 else 0.0
        )

    def _warn_if_control_nonlocal(self, B: Any) -> None:
        """Warn for each block whose ``J_uu`` row-sum and diagonal weights differ."""
        gram = self._control_space.gram
        ones = np.ones(self.num_control_dof)
        if gram is None:
            gram_rowsum = ones
            gram_diag = ones
        else:
            gram_rowsum = as_vector(np.asarray(gram @ ones))
            gram_diag = as_vector(gram.diagonal())
        b_rowsum = as_vector(np.asarray(B @ ones))
        b_diag = as_vector(B.diagonal())
        with np.errstate(divide="ignore", invalid="ignore"):
            lam_row = np.where(
                gram_rowsum > 0.0, b_rowsum / gram_rowsum, 0.0
            )
            lam_diag = np.where(gram_diag > 0.0, b_diag / gram_diag, 0.0)
            scale = np.maximum(np.abs(lam_row), np.abs(lam_diag))
            rel_gap = np.where(
                scale > 0.0, np.abs(lam_diag - lam_row) / scale, 0.0
            )

        offset = 0
        for block, size in enumerate(self.control_block_sizes):
            gap = rel_gap[offset:offset + size]
            if gap.size and float(gap.max()) > _NONLOCAL_REL_TOL:
                warnings.warn(
                    f"CPNonlinear: control-curvature block {block} is "
                    "non-local; the built-in control prox needs a pointwise "
                    "J_uu, so pass prox_control and prox_state or use "
                    "SSNNonlinear or ADMMNonlinear.",
                    UserWarning,
                    stacklevel=4,
                )
            offset += size

    # ------------------------------------------------------------------
    # Validation and initialization
    # ------------------------------------------------------------------
    @classmethod
    def _normalize_stop_criterion(cls, value: str) -> str:
        """Return the validated, lower-cased ``stop_criterion``."""
        if (
            not isinstance(value, str)
            or value.lower() not in cls._VALID_STOP_CRITERIA
        ):
            raise ValueError(
                f"stop_criterion must be one of {cls._VALID_STOP_CRITERIA}; "
                f"got {value!r}."
            )
        return value.lower()

    def _normalize_iter_init(
        self, iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]]
    ) -> tuple[Optional[NDArray], NDArray, Optional[NDArray], NDArray]:
        """Parse ``iter_init`` into ``(y_warm, u, pending_p, mu)``."""
        n_y = self.num_state_dof
        n_u = self.num_control_dof
        y: Optional[NDArray] = None
        u = np.zeros(n_u)
        p: Optional[NDArray] = None
        mu: Optional[NDArray] = None

        if iter_init is None:
            pass
        elif isinstance(iter_init, Mapping):
            allowed = {"y", "u", "p", "mu"}
            extra = set(iter_init) - allowed
            if extra:
                raise ValueError(
                    f"iter_init dict has unknown keys {sorted(extra)}; "
                    f"accepted keys are {sorted(allowed)}."
                )
            if "y" in iter_init:
                y = self._check_len(as_vector(iter_init["y"]), n_y, "y")
            if "u" in iter_init:
                u = self._check_len(as_vector(iter_init["u"]), n_u, "u")
            if "p" in iter_init:
                p = self._check_len(as_vector(iter_init["p"]), n_y, "p")
            if "mu" in iter_init:
                mu = self._check_len(
                    as_vector(iter_init["mu"]), n_y, "mu"
                )
        else:
            arr = as_vector(iter_init)
            if arr.shape[0] == 2 * n_y + 2 * n_u:
                y = arr[:n_y]
                u = arr[n_y:n_y + n_u]
                p = arr[n_y + n_u:2 * n_y + n_u]
            elif arr.shape[0] == 2 * n_y + n_u:
                y = arr[:n_y]
                u = arr[n_y:n_y + n_u]
                p = arr[n_y + n_u:]
            elif arr.shape[0] == n_u:
                u = arr
            else:
                raise ValueError(
                    f"iter_init array length must be N_u={n_u}, "
                    f"2*N_y+N_u={2 * n_y + n_u}, or 2*N_y+2*N_u="
                    f"{2 * n_y + 2 * n_u}; got {arr.shape[0]}."
                )

        # A p without mu becomes mu only once solve() has the state at u.
        pending_p = None if mu is not None else p
        if mu is None:
            mu = np.zeros(n_y)
        return (
            None if y is None else y.astype(np.float64, copy=True),
            u.astype(np.float64, copy=True),
            None
            if pending_p is None
            else pending_p.astype(np.float64, copy=True),
            mu.astype(np.float64, copy=True),
        )

    @staticmethod
    def _check_len(value: NDArray, expected: int, name: str) -> NDArray:
        """Return ``value`` after checking that it has length ``expected``."""
        if value.shape[0] != expected:
            raise ValueError(
                f"iter_init['{name}'] must have length {expected}; got "
                f"{value.shape[0]}."
            )
        return value

    def _resolve_stepsizes(
        self,
        stepsize: Optional[Union[tuple[float, float], str]],
        pdesol_op_norm: Optional[float],
    ) -> tuple[float, float]:
        """Return ``(tau, sigma)`` from an explicit pair or the classical rule."""
        if stepsize is None or isinstance(stepsize, str):
            rule = "classical" if stepsize is None else stepsize.lower()
            if rule == "enlarged":
                raise ValueError(
                    "stepsize='enlarged' is valid only for linear CP; pass "
                    "stepsize=(tau, sigma) or stepsize='classical' with "
                    "pdesol_op_norm."
                )
            if rule != "classical":
                raise ValueError(
                    "stepsize must be a positive (tau, sigma) pair, "
                    f"'classical' or None; got {stepsize!r}."
                )
            if pdesol_op_norm is None:
                raise ValueError(
                    "CPNonlinear cannot infer a bound on ||S'(u)||; pass "
                    "stepsize=(tau, sigma) or pdesol_op_norm."
                )
            L = float(pdesol_op_norm)
            if not np.isfinite(L) or L <= 0.0:
                raise ValueError(
                    "pdesol_op_norm must be positive and finite; got "
                    f"{pdesol_op_norm!r}."
                )
            self.pdesol_op_norm_used = L
            tau = np.sqrt(0.9 / self._m_med) / L
            sigma = np.sqrt(0.9 * self._m_med) / L
            return float(tau), float(sigma)

        try:
            tau_raw, sigma_raw = stepsize
        except (TypeError, ValueError):
            raise ValueError(
                "stepsize must be a positive (tau, sigma) pair, "
                f"'classical' or None; got {stepsize!r}."
            ) from None
        tau, sigma = float(tau_raw), float(sigma_raw)
        if (
            not np.isfinite(tau)
            or not np.isfinite(sigma)
            or tau <= 0.0
            or sigma <= 0.0
        ):
            raise ValueError(
                "stepsizes must be positive and finite; got "
                f"tau={tau!r}, sigma={sigma!r}."
            )
        return tau, sigma

    # ------------------------------------------------------------------
    # PDE and derivative solves
    # ------------------------------------------------------------------
    def _forward_solve(
        self, control: NDArray, y0: Optional[NDArray] = None
    ) -> NDArray:
        """Return ``S(control)`` by a nonlinear solve warm-started at ``y0``."""
        self.n_state_solves += 1
        return as_vector(
            self.problem.pde.state_solve(
                as_vector(control), y0=y0, tol=self.pde_tol
            )
        )

    def _linearized_state_solve(
        self, y: NDArray, u: NDArray, control_direction: NDArray
    ) -> NDArray:
        """Return the tangent state ``S'(u) control_direction`` at ``(y, u)``."""
        pde = self.problem.pde
        rhs = -as_vector(
            pde.jac_control_stacked(y, u) @ as_vector(control_direction)
        )
        self.n_linearized_state_solves += 1
        return as_vector(
            pde.linearized_state_solve(y, u, rhs, tol=self.pde_tol)
        )

    def _adjoint_solve(
        self, y: NDArray, u: NDArray, rhs: NDArray
    ) -> NDArray:
        """Return ``E_y(y, u)^{-T} rhs``."""
        self.n_adjoint_solves += 1
        return as_vector(
            self.problem.pde.adjoint_solve(
                y, u, as_vector(rhs), tol=self.pde_tol
            )
        )

    def _apply_solution_derivative_adjoint(
        self, y: NDArray, u: NDArray, mu: NDArray, w: Optional[NDArray] = None
    ) -> tuple[NDArray, NDArray]:
        """Return ``w = E_y^{-T} mu`` (``w`` if given) and ``-R_U^{-1} E_u^T w``."""
        pde = self.problem.pde
        if w is None:
            w = self._adjoint_solve(y, u, mu)
        covector = -as_vector(pde.apply_jac_control_T(y, u, w))
        return w, self._control_space.riesz(covector)

    # ------------------------------------------------------------------
    # Proximal steps and stopping
    # ------------------------------------------------------------------
    def _prox_control(self, u: NDArray, derivative_adjoint: NDArray) -> NDArray:
        """Return the control prox of the explicit step ``u - tau S'(u)* mu``."""
        v = as_vector(u) - self.tau * as_vector(derivative_adjoint)
        if self._prox_control_callable is not None:
            return self._validate_prox_output(
                self._prox_control_callable(v, self.tau),
                self.num_control_dof,
                "prox_control",
            )
        assert self._c_tilde is not None or self._lam_u is not None

        # Prox of <Lambda_u w, w>_{R_L} / 2 - <c_tilde, w>_{R_L} on [a, b]:
        #   w_i = clip((v_i + tau c_tilde_i) / (1 + tau lam_u_i), a_i, b_i).
        if self._c_tilde is not None:
            v = v + self.tau * self._c_tilde
        u_new = v / (1.0 + self.tau * self._lam_u)
        if self._lb is not None:
            u_new = np.clip(u_new, self._lb, self._ub)
        return u_new

    def _dual_update(
        self, mu: NDArray, state: NDArray, control: NDArray
    ) -> NDArray:
        """Return the covector of ``prox_{sigma F*}(R_Y^{-1} mu + sigma state)``."""
        if self._prox_state_callable is not None:
            # Moreau: prox_{sigma F*}(z) = z - sigma prox_{F/sigma}(z / sigma).
            z = (
                as_vector(mu) / self._state_lump
                + self.sigma * as_vector(state)
            )
            prox_f = self._validate_prox_output(
                self._prox_state_callable(z / self.sigma, 1.0 / self.sigma),
                self.num_state_dof,
                "prox_state",
            )
            return self._state_lump * (z - self.sigma * prox_f)

        assert self._lam_y is not None
        # Pointwise dual prox of the quadratic F, with the covector
        # g = F'(state):  mu_new_i = (lam_y_i mu_i + sigma g_i) / (lam_y_i + sigma).
        grad_state = as_vector(
            self.problem.obj.obj_grad_state(state, control)
        )
        return (
            self._lam_y * as_vector(mu)
            + self.sigma * as_vector(grad_state)
        ) / (self._lam_y + self.sigma)

    @staticmethod
    def _validate_prox_output(
        value: NDArray, expected: int, name: str
    ) -> NDArray:
        """Return a user prox result as a vector after checking its length."""
        try:
            result = as_vector(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{name} must return a vector of length {expected}."
            ) from exc
        if result.shape[0] != expected:
            raise ValueError(
                f"{name} must return a vector of length {expected}; got "
                f"{result.shape[0]}."
            )
        return result

    def _control_norm(self, value: NDArray) -> float:
        """Return the control-space norm of ``value``."""
        return self._control_space.norm(as_vector(value))

    def _state_dual_norm(self, value: NDArray) -> float:
        """Return the dual norm ``sqrt(g^T R_Y^{-1} g)`` of a state covector."""
        vec = as_vector(value)
        return float(
            np.sqrt(max(np.sum(vec * vec / self._state_lump), 0.0))
        )

    def _iterate_converged(
        self,
        chg_u: float,
        ref_u: float,
        chg_mu: float,
        ref_mu: float,
    ) -> bool:
        """Return whether the changes of ``u`` and ``mu`` both pass the test."""
        return is_converged(chg_u, ref_u, self.rtol, self.atol) and is_converged(
            chg_mu, ref_mu, self.rtol, self.atol
        )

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

    # ------------------------------------------------------------------
    # History and output
    # ------------------------------------------------------------------
    def _record_iteration_history(
        self,
        iteration: int,
        elapsed_s: float,
        chg_u: float,
        chg_mu: float,
        relchg_u: float,
        relchg_mu: float,
        pde_residual: Optional[float],
        kkt_result: Optional[KKTResult],
    ) -> None:
        """Append the record of one iteration to :attr:`history`."""
        assert self.history is not None
        aux = dict(
            chg_u=chg_u,
            chg_mu=chg_mu,
            relchg_u=relchg_u,
            relchg_mu=relchg_mu,
            n_state_solves=float(self.n_state_solves),
            n_linearized_state_solves=float(
                self.n_linearized_state_solves
            ),
            n_adjoint_solves=float(self.n_adjoint_solves),
        )
        if pde_residual is not None:
            aux["pde_residual"] = pde_residual
        if kkt_result is None:
            merit = max(chg_u, chg_mu)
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
        self.history.add(iteration, elapsed_s, merit, **aux)

    def _build_output(
        self,
        y: NDArray,
        u: NDArray,
        mu: NDArray,
        p: Optional[NDArray] = None,
    ) -> NDArray:
        """Return ``[y, u, p, lam]`` at the carried state.

        ``p`` defaults to ``-E_y^{-T} mu``; clipping that moves ``u``
        re-solves ``y`` and ``p``.
        """
        pde = self.problem.pde
        obj = self.problem.obj
        y_out = as_vector(y).copy()
        u_out = as_vector(u).copy()
        if self.clip_control and self._lb is not None:
            clipped = np.clip(u_out, self._lb, self._ub)
            if not np.array_equal(clipped, u_out):
                u_out = clipped
                y_out = self._forward_solve(u_out, y0=y_out)
                p = None
        if p is None:
            p_out = -self._adjoint_solve(y_out, u_out, mu)
        else:
            p_out = as_vector(p).copy()
        reduced_grad = as_vector(obj.obj_grad_control(y_out, u_out)) + as_vector(
            pde.apply_jac_control_T(y_out, u_out, p_out)
        )
        lam_out = reduced_grad / self._control_lump

        self._y = y_out
        self._p = p_out
        self._lam = lam_out
        return np.concatenate([y_out, u_out, p_out, lam_out])

    # ------------------------------------------------------------------
    # Main iteration
    # ------------------------------------------------------------------
    def solve(self) -> NDArray:
        """Run the iteration and return the final ``[y, u, p, lam]``."""
        from time import perf_counter

        self._callbacks.solve_begin(self)
        if self.record_history:
            from ...diagnostics import IterationHistory

            self.history = IterationHistory()
        else:
            self.history = None
        t0 = perf_counter()

        u = self._u.copy()
        mu = self._mu.copy()
        y0 = self._y if self._y is not None else self._state_warm
        y = self._forward_solve(u, y0=y0)
        if self._pending_p is not None:
            mu = -as_vector(
                self.problem.pde.apply_jac_state_T(
                    y, u, self._pending_p
                )
            )
            self._pending_p = None

        self.converged = False
        self.relative_residual = None
        self.metrics = {}
        self.last_iter = None
        record_kkt = self.stop_criterion in ("kkt", "both")
        cached_p: Optional[NDArray] = None
        stopped = False

        if self.verbose:
            norm_text = (
                f"  L_bound={self.pdesol_op_norm_used:.4e}"
                if self.pdesol_op_norm_used is not None
                else ""
            )
            print(
                f"  [CP-NL] tau={self.tau:.4e}  sigma={self.sigma:.4e}  "
                f"theta={self.theta:.2f}  dual_state={self.dual_state_mode}"
                + norm_text
            )

        for k in range(self.max_iter):
            # The previous test solved w = E_y^{-T} mu at this (y, u, mu).
            _, derivative_adjoint = self._apply_solution_derivative_adjoint(
                y, u, mu, w=None if cached_p is None else -cached_p
            )
            u_new = self._prox_control(u, derivative_adjoint)
            ubar = u_new + self.theta * (u_new - u)

            if self.dual_state_mode == "full":
                ybar = self._forward_solve(ubar, y0=y)
            else:
                delta_ybar = self._linearized_state_solve(
                    y, u, ubar - u
                )
                ybar = y + delta_ybar

            mu_new = self._dual_update(mu, ybar, ubar)

            # Carry the nonlinear state at u_new: with "full" and theta = 0 it
            # is ybar, otherwise ybar warm-starts its solve.
            if self.dual_state_mode == "full" and self.theta == 0.0:
                y_new = ybar
            else:
                y_new = self._forward_solve(u_new, y0=ybar)

            chg_u = self._control_norm(u_new - u)
            ref_u = self._control_norm(u)
            chg_mu = self._state_dual_norm(mu_new - mu)
            ref_mu = self._state_dual_norm(mu)
            relchg_u = np.inf if ref_u == 0.0 else chg_u / ref_u
            relchg_mu = np.inf if ref_mu == 0.0 else chg_mu / ref_mu

            kkt_result: Optional[KKTResult] = None
            if record_kkt:
                cached_p = -self._adjoint_solve(y_new, u_new, mu_new)
                self.n_kkt_extra_solves += 1
                kkt_result = self._criterion().evaluate(
                    y_new, u_new, cached_p, self.rtol, self.atol
                )

            raw_iter_ok = self._iterate_converged(
                chg_u, ref_u, chg_mu, ref_mu
            )
            pde_residual: Optional[float] = None
            iter_ok = raw_iter_ok
            if (
                raw_iter_ok
                and self.stop_criterion in ("iterate", "both")
            ):
                # The nonlinear state solves are inexact; gate on ||E(y, u)||.
                pde_residual = float(
                    np.linalg.norm(self.problem.pde.residual(y_new, u_new))
                )
                iter_ok = pde_residual <= self.pde_tol

            kkt_ok = bool(kkt_result.converged) if kkt_result is not None else False
            iterate_relative = max(relchg_u, relchg_mu)
            kkt_relative = (
                float(kkt_result.relative_residual)
                if kkt_result is not None
                else float("inf")
            )
            if self.stop_criterion == "iterate":
                stop = iter_ok
                self.relative_residual = iterate_relative
            elif self.stop_criterion == "kkt":
                stop = kkt_ok
                self.relative_residual = kkt_relative
            else:
                stop = iter_ok or kkt_ok
                self.relative_residual = min(iterate_relative, kkt_relative)
            self.metrics = {
                "iterate_relative": float(iterate_relative),
                "control_relative": float(relchg_u),
                "dual_relative": float(relchg_mu),
            }
            if pde_residual is not None:
                self.metrics["pde_residual"] = float(pde_residual)
            if kkt_result is not None:
                self.metrics["kkt_relative"] = kkt_relative

            if self.verbose:
                kkt_text = (
                    f"KKT={kkt_result.residual:.3e}  "
                    if kkt_result is not None
                    else ""
                )
                bounds_text = (
                    f"  u in [{u_new.min():.4f},{u_new.max():.4f}]"
                    if self._lb is not None
                    else ""
                )
                print(
                    f"  [CP-NL it {k:03d}]  relchg_u={relchg_u:.3e}  "
                    f"relchg_mu={relchg_mu:.3e}  {kkt_text}"
                    f"||y||={np.linalg.norm(y_new):.3e}  "
                    f"||u||={np.linalg.norm(u_new):.3e}"
                    + bounds_text
                )

            if self.history is not None:
                self._record_iteration_history(
                    iteration=k,
                    elapsed_s=perf_counter() - t0,
                    chg_u=chg_u,
                    chg_mu=chg_mu,
                    relchg_u=relchg_u,
                    relchg_mu=relchg_mu,
                    pde_residual=pde_residual,
                    kkt_result=kkt_result,
                )

            u, mu, y = u_new, mu_new, y_new
            self.last_iter = k
            stopped = self._callbacks.iteration(self, k + 1, u)
            if stop:
                self.converged = True
                break
            if stopped:
                break

        self.stop_reason = ("converged" if self.converged
                            else "callback" if stopped else "max_iter")
        self._u = u
        self._mu = mu
        self._state_warm = y.copy()
        self.iter = self._build_output(y, u, mu, p=cached_p)

        if self.history is not None:
            self.history.t_solve_s = perf_counter() - t0
            self.history.n_state_solves = self.n_state_solves
            self.history.n_adjoint_solves = self.n_adjoint_solves
            self.history.n_kkt_extra_solves = self.n_kkt_extra_solves
            self.history.stop_reason = self.stop_reason

        if self.stop_reason == "max_iter" and self.verbose:
            warnings.warn(
                f"CPNonlinear: did not converge within max_iter={self.max_iter} "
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
    def dual(self) -> NDArray:
        """The dual iterate as the state covector ``mu = R_Y q``."""
        return self._mu

    @property
    def multiplier(self) -> Optional[NDArray]:
        """The box multiplier ``lam = R_L^{-1}(J_u + E_u^T p)`` at exit."""
        return self._lam

    def kkt_residual(self, sol: Optional[NDArray] = None) -> KKTResult:
        """Evaluate the KKT criterion at a flat iterate, by default the last one."""
        value = self.iter if sol is None else sol
        if value is None:
            raise RuntimeError("no iterate available; call solve() first.")
        vec = as_vector(value)
        expected = 2 * self.num_state_dof + self.num_control_dof
        if vec.shape[0] < expected:
            raise ValueError(
                f"flat KKT iterate must have at least {expected} entries; "
                f"got {vec.shape[0]}."
            )
        n_y = self.num_state_dof
        n_u = self.num_control_dof
        return self._criterion().evaluate(
            vec[:n_y],
            vec[n_y:n_y + n_u],
            vec[n_y + n_u:2 * n_y + n_u],
            self.rtol,
            self.atol,
        )
