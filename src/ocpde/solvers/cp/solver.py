"""Chambolle--Pock solver for linear-PDE OCPs with a control box.

Solves ``min F(y) + G(u)  s.t.  K y = M u + f,  a <= u <= b`` for convex ``F``
and ``G``.  With ``S = K^{-1} M``, ``y_f = K^{-1} f`` and the state dual ``q``,
one iteration is

    u^{k+1} = prox_{tau (G + I_[a,b])}(u^k - tau S* q^k),
    ubar    = u^{k+1} + theta (u^{k+1} - u^k),
    q^{k+1} = prox_{sigma F*}(q^k + sigma (S ubar + y_f)).

The dual is stored as the state covector ``mu = R_Y q`` (``R_Y`` the lumped
state mass), so ``S* q = R_U^{-1} M^T K^{-T} mu``: one adjoint and one forward
solve per iteration.  The state at ``u^{k+1}`` follows from ``S ubar`` by
affine linearity and is re-solved at exit.

For a constant-Hessian objective the built-in proximal maps are pointwise,
with weights ``lump(F'') / R_Y`` and ``lump(G'') / R_L`` probed once; ``R_L``
is the lumped control mass, used by the control prox whatever
``inner_product`` is.  A non-local ``G''`` makes that prox wrong and warns; a
non-local ``F''`` or a nonquadratic objective needs user proximal maps.  The
iterate-change stop is gated by the PDE residual, which ``relative_residual``
does not include.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Literal, Optional, Union

import numpy as np
from numpy.typing import NDArray

from ...linalg.fem_hilbert_translater import FEMSpaceHilbertOp
from ...problems.discrete import OCProblem
from ...problems.pde import PDELinear
from ..base import Solver, require_no_state_constraint
from ..callback import Callback, CallbackList
from ...utils.stopping import is_converged
from ...utils.vector import as_vector
from ..kkt_hilbert import (
    KKTStopCrit,
    KKTResult,
    make_kkt_criterion,
)


__all__ = ["CPLinear"]


_STEPSIZE_RULES = ("classical", "enlarged")

# Row-sum/diagonal relative gap used to detect non-local control curvature.
_NONLOCAL_REL_TOL = 0.25

# Relative numerical-zero threshold for the strong-convexity modulus.
_STRONG_CONVEXITY_REL_TOL = 1e-12


class CPLinear(Solver):
    """Chambolle--Pock solver for linear-PDE OCPs with a control box.

    :meth:`solve` returns ``[y | u | p | lam]`` (length ``2*N_y + 2*N_u``) with
    ``y`` re-solved at the returned ``u``, ``p = -K^{-T} mu`` and
    ``lam = R_L^{-1}(J_u - M^T p)``; the dual covector ``mu`` is :attr:`dual`.
    ``stop_reason`` is ``"converged"``, ``"max_iter"`` or ``"callback"``, and
    a solve that reaches ``max_iter`` warns when ``verbose``.  A repeated
    :meth:`solve` resumes from the stored ``(u, mu)``.

    Parameters
    ----------
    problem : OCProblem
        Problem with a linear PDE and a separable convex objective
        ``J = F(y) + G(u)``; the control box is optional and a state
        constraint is rejected.
    iter_init : NDArray | dict, optional
        Initial ``u``, ``[y, u, p]`` or ``[y, u, p, lam]``, or a dict with any
        of ``y, u, p, mu``.  ``y`` and ``lam`` are ignored and
        ``mu = -K^T p`` unless ``mu`` is given.  Zeros by default.
    max_iter : int
        Maximum number of iterations.
    rtol : float
        Relative tolerance of the test ``residual <= max(rtol * ref, atol)``.
    atol : float
        Absolute floor of that test.
    stepsize : (float, float) | {"enlarged", "classical"}
        Explicit ``(tau, sigma)``, or a rule from ``L >= ||S||``.
        ``"classical"``: ``tau sigma L^2 = 0.9`` and ``tau/sigma = 1/m``, ``m``
        the median control curvature (1 with two custom proximal maps).
        ``"enlarged"``: ``sigma = m_min tau`` for a control cost strongly
        convex with modulus ``m_min``, else ``"classical"`` with a warning.
    pdesol_op_norm : float, optional
        ``L`` of a string ``stepsize``; ``None`` estimates it by a power
        iteration on ``S* S`` (with a warning, as it costs PDE solves).
    theta : float
        Extrapolation parameter in ``[0, 1]``.
    pde_tol : float
        Tolerance of every PDE solve, and the bound on the relative PDE
        residual that gates an iterate-change stop.
    inner_product : {"mass", "euclidean"} | FEMSpaceHilbertOp
        Control inner product of ``S*``, the power iteration, the iterate norms
        and the KKT criterion; the built-in control prox uses ``R_L``.
    stop_criterion : {"iterate", "kkt", "both"}
        ``"iterate"``: the relative changes of ``u`` and ``mu``, gated by
        ``pde_tol``.  ``"kkt"``: the KKT criterion at
        ``(y, u, -K^{-T} mu)``, one extra adjoint solve per iteration that the
        next step reuses.  ``"both"``: either.
    kkt_residual_mode : {"hilbert", "linear"}
        KKT criterion of ``"kkt"``/``"both"`` and :meth:`kkt_residual`;
        ``"linear"`` uses the state reference ``||K y|| + ||M u|| + ||f||``.
    clip_control : bool
        Clip the returned ``u`` to the box before the output state solve.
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
        ``relative_residual``, ``metrics`` and ``last_kkt`` hold its stopping
        test.  The step-size choice, including the power iteration for
        ``||S||``, is bracketed by ``on_tuning_begin`` / ``on_tuning_end``.
    """

    _VALID_STOP_CRITERIA = ("iterate", "kkt", "both")

    def __init__(
        self,
        problem: OCProblem,
        iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]] = None,
        max_iter: int = 500,
        rtol: float = 1e-6,
        atol: float = 0,
        stepsize: Union[
            tuple[float, float], Literal["enlarged", "classical"]
        ] = "enlarged",
        pdesol_op_norm: Optional[float] = None,
        theta: float = 1.0,
        pde_tol: float = 1e-10,
        inner_product: Union[str, FEMSpaceHilbertOp] = "mass",
        stop_criterion: Literal["iterate", "kkt", "both"] = "iterate",
        kkt_residual_mode: Literal["hilbert", "linear"] = "hilbert",
        clip_control: bool = True,
        verbose: bool = True,
        record_history: bool = False,
        complementarity_scale: float = 1.0,
        prox_control: Optional[Callable[[NDArray, float], NDArray]] = None,
        prox_state: Optional[Callable[[NDArray, float], NDArray]] = None,
        callbacks: Union[Iterable[Callback], CallbackList] = (),
    ) -> None:
        require_no_state_constraint(problem, "CPLinear")
        pde = problem.pde
        if not isinstance(pde, PDELinear):
            raise TypeError(
                "CPLinear requires problem.pde to be a PDELinear; got "
                f"{type(pde).__name__}. Use CPNonlinear for a "
                "PDENonlinear."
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

        is_quadratic = bool(
            getattr(problem.obj, "is_obj_hess_const", False)
        )
        has_custom_pair = prox_control is not None and prox_state is not None
        if not is_quadratic and not has_custom_pair:
            raise ValueError(
                "CPLinear requires both prox_control and prox_state for a "
                "nonquadratic objective (problem.obj.is_obj_hess_const is "
                "False)."
            )
        self._uses_quadratic_prox_data = is_quadratic and not has_custom_pair
        if not bool(getattr(problem.obj, "is_obj_hess_block_diagonal", False)):
            raise ValueError(
                "CPLinear requires a separable objective J(y, u) = F(y) + G(u) "
                "(problem.obj.is_obj_hess_block_diagonal must be True); use "
                "SSNLinear for a coupled objective."
            )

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
        if cc is not None:
            self._lb = as_vector(cc.lower_bound)
            self._ub = as_vector(cc.upper_bound)
        else:
            self._lb = None
            self._ub = None

        self._control_space = FEMSpaceHilbertOp.from_spec(inner_product, pde)
        if self._uses_quadratic_prox_data:
            self._extract_quad_weights()
            if self._prox_state_callable is not None:
                # A custom state prox works in R_Y, so the power iteration must.
                self._lam_y_scalar = None
                self._state_hess = None
        else:
            self._lam_y_scalar = None
            self._state_hess = None
            self._lam_y = None
            self._lam_u = None
            self._c_tilde = None
            self._m_med = 1.0
            self._m_min = 0.0

        self._u, self._mu = self._normalize_iter_init(iter_init)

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
        self.record_history = bool(record_history)
        self.history = None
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

        self.stop_criterion = self._normalize_stop_criterion(stop_criterion)
        if not isinstance(kkt_residual_mode, str):
            raise TypeError(
                "kkt_residual_mode must be the string 'hilbert' or 'linear'."
            )
        mode = kkt_residual_mode.lower()
        if mode not in ("hilbert", "linear"):
            raise ValueError(
                f"kkt_residual_mode must be 'hilbert' or 'linear'; got "
                f"{kkt_residual_mode!r}."
            )
        self.kkt_residual_mode = mode
        self.clip_control = bool(clip_control)

        self.n_state_solves: int = 0
        self.n_adjoint_solves: int = 0
        self.n_kkt_extra_solves: int = 0

        self.pdesol_op_norm_used: Optional[float] = None
        self._callbacks.tuning_begin(self)
        self.tau, self.sigma = self._resolve_stepsizes(stepsize, pdesol_op_norm)
        self._callbacks.tuning_end(self)

        self.converged: Optional[bool] = None
        self.stop_reason: Optional[str] = None
        self.last_iter: Optional[int] = None
        self.iter: Optional[NDArray] = None
        self.num_iters: int = 0
        self.last_kkt = None
        self.relative_residual: Optional[float] = None
        self.metrics: dict[str, float] = {}
        self._lam: Optional[NDArray] = None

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
            else None
        )

    # ------------------------------------------------------------------
    # Quadratic-data probes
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

        def _lump_of(hess_mat, lump_callable) -> NDArray:
            if lump_callable is not None:
                return as_vector(lump_callable(y0, u0))
            return as_vector(
                np.asarray(hess_mat @ np.ones(hess_mat.shape[1]))
            )

        A = obj.obj_hess_state_state(y0, u0)
        a_lump = _lump_of(A, getattr(obj, "obj_hess_state_state_lump", None))
        lam_y = a_lump / self._state_lump
        if not np.all(np.isfinite(lam_y)) or np.any(lam_y < 0.0):
            raise ValueError(
                "CPLinear requires finite, non-negative state curvature."
            )

        # A uniform lam_y makes A / lam_y a consistent state metric for the
        # power iteration.
        self._lam_y_scalar: Optional[float] = None
        self._state_hess: Optional[Any] = None
        if lam_y.size > 0:
            lam_max = float(lam_y.max())
            lam_min = float(lam_y.min())
            if lam_max > 0.0 and (lam_max - lam_min) <= 1e-10 * lam_max:
                self._lam_y_scalar = float(lam_y.mean())
                self._state_hess = A
        self._lam_y: NDArray = lam_y

        B = obj.obj_hess_control_control(y0, u0)
        b_lump = _lump_of(B, getattr(obj, "obj_hess_control_control_lump", None))
        # The built-in prox uses R_L even when inner_product is a consistent Gram.
        lam_u = b_lump / self._control_lump
        if not np.all(np.isfinite(lam_u)) or np.any(lam_u < 0.0):
            raise ValueError(
                "CPLinear requires finite, non-negative control curvature."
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

        # m_med sets the classical tau/sigma ratio; m_min, the control
        # strong-convexity modulus, gates the enlarged rule.
        positive = self._lam_u[self._lam_u > 0]
        self._m_med = float(np.median(positive)) if positive.size > 0 else 1.0
        self._m_min = float(self._lam_u.min()) if self._lam_u.size > 0 else 0.0

    def _warn_if_control_nonlocal(self, B: Any) -> None:
        """Warn for each block whose ``J_uu`` row-sum and diagonal weights differ."""
        gram = self._control_space.gram
        ones_c = np.ones(self.num_control_dof)
        if gram is not None:
            mc_rowsum = as_vector(np.asarray(gram @ ones_c))
            mc_diag = as_vector(gram.diagonal())
        else:
            mc_rowsum = ones_c
            mc_diag = ones_c
        b_rowsum = as_vector(np.asarray(B @ ones_c))
        b_diag = as_vector(B.diagonal())
        with np.errstate(divide="ignore", invalid="ignore"):
            lam_row = np.where(mc_rowsum > 0.0, b_rowsum / mc_rowsum, 0.0)
            lam_diag = np.where(mc_diag > 0.0, b_diag / mc_diag, 0.0)
            scale = np.maximum(np.abs(lam_row), np.abs(lam_diag))
            rel_gap = np.where(scale > 0.0, np.abs(lam_diag - lam_row) / scale, 0.0)

        offset = 0
        for k, n_c_k in enumerate(self.control_block_sizes):
            blk = rel_gap[offset:offset + n_c_k]
            if blk.size > 0 and float(blk.max()) > _NONLOCAL_REL_TOL:
                i_loc = int(np.argmax(blk))
                i_glob = offset + i_loc
                warnings.warn(
                    f"CPLinear: control-curvature block {k} is non-local "
                    f"(lumping discrepancy {float(blk.max()):.0%} at local "
                    f"DOF {i_loc}: {lam_row[i_glob]:.3e} versus "
                    f"{lam_diag[i_glob]:.3e}); the built-in control prox "
                    "needs a pointwise J_uu, so pass prox_control and "
                    "prox_state or use SSNLinear or ADMMLinear.",
                    UserWarning,
                    stacklevel=4,
                )
            offset += n_c_k

    def _state_metric_matvec(self, v: NDArray) -> NDArray:
        """Apply the power-iteration state metric, ``A / lam_y`` or ``R_Y``."""
        if self._lam_y_scalar is not None and self._state_hess is not None:
            return as_vector(self._state_hess @ as_vector(v)) / self._lam_y_scalar
        return self._state_lump * as_vector(v)

    # ------------------------------------------------------------------
    # Stepsizes
    # ------------------------------------------------------------------
    def _enlarged_stepsize_applicable(self) -> bool:
        """Return whether the built-in control cost is strongly convex."""
        return (
            self._uses_quadratic_prox_data
            and self._m_min > _STRONG_CONVEXITY_REL_TOL * self._m_med
        )

    def _resolve_stepsizes(
        self,
        stepsize: Union[tuple[float, float], str],
        pdesol_op_norm: Optional[float],
    ) -> tuple[float, float]:
        """Return ``(tau, sigma)`` from an explicit pair or a stepsize rule."""
        if isinstance(stepsize, str):
            rule = stepsize.lower()
            if rule not in _STEPSIZE_RULES:
                raise ValueError(
                    f"stepsize string must be one of {_STEPSIZE_RULES}; "
                    f"got {stepsize!r}."
                )
            if pdesol_op_norm is not None:
                L = float(pdesol_op_norm)
                if not np.isfinite(L) or L <= 0.0:
                    raise ValueError(
                        "pdesol_op_norm must be positive and finite; got "
                        f"{pdesol_op_norm!r}."
                    )
            else:
                warnings.warn(
                    "CPLinear: estimating ||S|| by a power iteration on S*S "
                    "(repeated PDE solves); pass stepsize=(tau, sigma) or "
                    "pdesol_op_norm to skip it.",
                    UserWarning,
                    stacklevel=3,
                )
                L = self._estimate_op_norm()
            if not np.isfinite(L) or L <= 0.0:
                raise RuntimeError(
                    "CPLinear: the estimate of ||S|| is not positive and "
                    f"finite (got {L!r}); pass stepsize=(tau, sigma) or "
                    "pdesol_op_norm."
                )
            self.pdesol_op_norm_used = L

            if rule == "enlarged":
                if self._enlarged_stepsize_applicable():
                    m = self._m_min
                    # Positive root of the enlarged bound with sigma=m*tau.
                    tau_star = (1.0 + np.sqrt(1.0 + 12.0 * L**2 / m)) / (3.0 * L**2)
                    tau = 0.95 * tau_star
                    sigma = m * tau
                    return float(tau), float(sigma)
                reason = (
                    "the probed control curvature is not bounded away from "
                    f"zero (min(Lam_u)={self._m_min:.3e} versus median "
                    f"{self._m_med:.3e})"
                    if self._uses_quadratic_prox_data
                    else "custom proximal maps provide no strong-convexity "
                    "modulus"
                )
                warnings.warn(
                    "CPLinear: stepsize='enlarged' needs a strongly convex "
                    f"control cost, but {reason}; using 'classical'.",
                    UserWarning,
                    stacklevel=3,
                )
                rule = "classical"

            # Classical: tau*sigma*L^2=0.9 and tau/sigma=1/m.
            m = self._m_med
            tau = np.sqrt(0.9 / m) / L
            sigma = np.sqrt(0.9 * m) / L
            return float(tau), float(sigma)

        try:
            tau_raw, sigma_raw = stepsize
        except (TypeError, ValueError):
            raise ValueError(
                f"stepsize must be a (tau, sigma) pair or one of "
                f"{_STEPSIZE_RULES}; got {stepsize!r}."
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

    def _estimate_op_norm(
        self,
        tol: float = 1e-8,
        max_iter: int = 20,
        rel_change_tol: float = 1e-2,
        safety: float = 1.05,
    ) -> float:
        """Return ``safety`` times a power-iteration estimate of ``||S||``.

        ``S`` maps the control inner product to the state metric of
        :meth:`_state_metric_matvec`.
        """
        pde = self.problem.pde
        rng = np.random.default_rng(0)
        v = rng.standard_normal(self.num_control_dof)
        nv = self._control_space.norm(v)
        if nv <= 0.0:
            v = np.ones(self.num_control_dof)
            nv = self._control_space.norm(v)
        v = v / nv

        lam_est = 0.0
        lam_prev = 0.0
        for i in range(max_iter):
            w = pde.state_solve(pde.apply_control(v), tol=tol)
            a = pde.adjoint_solve(self._state_metric_matvec(w), tol=tol)
            z = self._control_space.riesz(pde.apply_control_T(a))
            self.n_state_solves += 1
            self.n_adjoint_solves += 1
            lam_est = self._control_space.inner(v, z)
            nz = self._control_space.norm(z)
            if nz <= 0.0 or lam_est <= 0.0:
                break
            v = z / nz
            if i > 0 and abs(lam_est - lam_prev) <= rel_change_tol * abs(lam_est):
                break
            lam_prev = lam_est

        if lam_est <= 0.0:
            raise RuntimeError(
                "CPLinear: the power iteration gave no positive estimate of "
                "||S||^2; pass stepsize=(tau, sigma) or pdesol_op_norm."
            )
        L = safety * float(np.sqrt(lam_est))
        if self.verbose:
            print(f"  [CP setup]  power iteration: ||S|| ~ {L:.4e} "
                  f"({i + 1} iterations, safety {safety:.2f})")
        return L

    # ------------------------------------------------------------------
    # Validation / parsing
    # ------------------------------------------------------------------
    @classmethod
    def _normalize_stop_criterion(cls, value: str) -> str:
        """Return the validated, lower-cased ``stop_criterion``."""
        if not isinstance(value, str) or value.lower() not in cls._VALID_STOP_CRITERIA:
            raise ValueError(
                f"stop_criterion must be one of {cls._VALID_STOP_CRITERIA}; "
                f"got {value!r}."
            )
        return value.lower()

    def _normalize_iter_init(
        self, iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]]
    ) -> tuple[NDArray, NDArray]:
        """Parse ``iter_init`` into the pair ``(u, mu)``."""
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        u = np.zeros(N_u)
        mu: Optional[NDArray] = None
        p: Optional[NDArray] = None

        if iter_init is None:
            pass
        elif isinstance(iter_init, Mapping):
            allowed = {"y", "u", "p", "mu"}
            extra = set(iter_init.keys()) - allowed
            if extra:
                raise ValueError(
                    f"iter_init dict has unknown keys {sorted(extra)}; "
                    f"accepted keys are {sorted(allowed)}."
                )
            if "y" in iter_init:
                self._check_len(as_vector(iter_init["y"]), N_y, "y")
            if "u" in iter_init:
                u = self._check_len(as_vector(iter_init["u"]), N_u, "u")
            if "p" in iter_init:
                p = self._check_len(as_vector(iter_init["p"]), N_y, "p")
            if "mu" in iter_init:
                mu = self._check_len(as_vector(iter_init["mu"]), N_y, "mu")
        else:
            arr = as_vector(iter_init)
            if arr.shape[0] == 2 * N_y + 2 * N_u:
                u = arr[N_y:N_y + N_u]
                p = arr[N_y + N_u:2 * N_y + N_u]
            elif arr.shape[0] == 2 * N_y + N_u:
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

        if mu is None:
            if p is not None:
                mu = -as_vector(self.problem.pde.adjoint_lhs_mat @ as_vector(p))
            else:
                mu = np.zeros(N_y)
        return (
            u.astype(np.float64, copy=True),
            mu.astype(np.float64, copy=True),
        )

    @staticmethod
    def _check_len(v: NDArray, n: int, name: str) -> NDArray:
        """Return ``v`` after checking that it has length ``n``."""
        if v.shape[0] != n:
            raise ValueError(
                f"iter_init['{name}'] must have length {n}; got {v.shape[0]}."
            )
        return v

    # ------------------------------------------------------------------
    # PDE solves
    # ------------------------------------------------------------------
    def _forward_solve(self, control: NDArray) -> NDArray:
        """Return ``y = K^{-1}(M u + f)`` solved to ``pde_tol``."""
        self.n_state_solves += 1
        return as_vector(
            self.problem.pde.solve(as_vector(control), tol=self.pde_tol)
        )

    def _adjoint_solve(self, rhs: NDArray) -> NDArray:
        """Return ``K^{-T} rhs`` solved to ``pde_tol``."""
        self.n_adjoint_solves += 1
        return as_vector(self.problem.pde.adjoint_solve(as_vector(rhs),
                                                        tol=self.pde_tol))

    # ------------------------------------------------------------------
    # CP sub-steps
    # ------------------------------------------------------------------
    def _apply_S_star(
        self,
        mu: NDArray,
        *,
        adjoint_solution: Optional[NDArray] = None,
    ) -> NDArray:
        """Return ``S* mu = R_U^{-1} M^T K^{-T} mu``, reusing a given ``K^{-T} mu``."""
        w = (
            self._adjoint_solve(mu)
            if adjoint_solution is None
            else as_vector(adjoint_solution)
        )
        return self._control_space.riesz(
            self.problem.pde.apply_control_T(w)
        )

    def _prox_control(self, u: NDArray, s: NDArray) -> NDArray:
        """Return the control prox of the explicit step ``u - tau s``, ``s = S* mu``."""
        v = as_vector(u) - self.tau * as_vector(s)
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
        g_state = as_vector(
            self.problem.obj.obj_grad_state(state, control)
        )
        return (self._lam_y * as_vector(mu) + self.sigma * as_vector(g_state)) / (
            self._lam_y + self.sigma
        )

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

    # ------------------------------------------------------------------
    # Residuals / convergence
    # ------------------------------------------------------------------
    def _control_norm(self, v: NDArray) -> float:
        """Return the control-space norm of ``v``."""
        return self._control_space.norm(as_vector(v))

    def _state_dual_norm(self, g: NDArray) -> float:
        """Return the dual norm ``sqrt(g^T R_Y^{-1} g)`` of a state covector."""
        g = as_vector(g)
        return float(np.sqrt(max(np.sum(g * g / self._state_lump), 0.0)))

    def _iterate_converged(
        self,
        chg_u: float,
        ref_u: float,
        chg_mu: float,
        ref_mu: float,
    ) -> bool:
        """Return whether the changes of ``u`` and ``mu`` both pass the test."""
        return (
            is_converged(chg_u, ref_u, self.rtol, self.atol)
            and is_converged(chg_mu, ref_mu, self.rtol, self.atol)
        )

    def _pde_residual_norm(self, y: NDArray, u: NDArray) -> float:
        """Return ``||K y - M u - f|| / max(||M u + f||, 1)``."""
        pde = self.problem.pde
        rhs = (
            as_vector(pde.apply_control(as_vector(u)))
            + as_vector(pde.rhs_vec)
        )
        residual = as_vector(pde.lhs_mat @ as_vector(y)) - rhs
        scale = max(float(np.linalg.norm(rhs)), 1.0)
        return float(np.linalg.norm(residual)) / scale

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

    # ------------------------------------------------------------------
    # History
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

    # ------------------------------------------------------------------
    # Output reconstruction
    # ------------------------------------------------------------------
    def _build_output(
        self,
        u: NDArray,
        mu: NDArray,
        p: Optional[NDArray] = None,
    ) -> NDArray:
        """Return ``[y, u, p, lam]`` with ``y`` re-solved at the returned ``u``.

        ``p`` defaults to ``-K^{-T} mu``.
        """
        obj = self.problem.obj
        pde = self.problem.pde
        u_out = as_vector(u).copy()
        if self.clip_control and self._lb is not None:
            u_out = np.clip(u_out, self._lb, self._ub)
        y_out = self._forward_solve(u_out)
        p_out = (
            -self._adjoint_solve(mu)
            if p is None
            else as_vector(p).copy()
        )
        lam_out = (
            as_vector(obj.obj_grad_control(y_out, u_out))
            - as_vector(pde.apply_control_T(p_out))
        ) / self._control_lump
        self._lam = lam_out
        return np.concatenate([y_out, u_out, p_out, lam_out])

    # ------------------------------------------------------------------
    # Outer loop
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

        u, mu = self._u.copy(), self._mu.copy()
        y = self._forward_solve(u)
        self.converged = False
        self.last_iter = None
        record_kkt = self.stop_criterion in ("kkt", "both")
        cached_p: Optional[NDArray] = None
        cached_adjoint: Optional[NDArray] = None

        if self.verbose:
            print(
                f"  [CP] tau={self.tau:.4e}  sigma={self.sigma:.4e}  "
                f"theta={self.theta:.2f}"
                + (f"  ||S||~{self.pdesol_op_norm_used:.4e}"
                   if self.pdesol_op_norm_used is not None else "")
            )

        # Set when the iterate test passed but the PDE-residual gate vetoed it.
        pde_gate_blocked = False
        pde_residual = None
        stopped = False
        for k in range(self.max_iter):
            s = self._apply_S_star(
                mu, adjoint_solution=cached_adjoint
            )
            cached_adjoint = None
            u_new = self._prox_control(u, s)

            ubar = u_new + self.theta * (u_new - u)
            ybar = self._forward_solve(ubar)

            mu_new = self._dual_update(mu, ybar, ubar)

            # S is affine, so the state at u_new follows from ybar and y.
            y_new = (ybar + self.theta * y) / (1.0 + self.theta)

            chg_u = self._control_norm(u_new - u)
            ref_u = self._control_norm(u)
            chg_mu = self._state_dual_norm(mu_new - mu)
            ref_mu = self._state_dual_norm(mu)
            relchg_u = chg_u / (ref_u if ref_u > 1e-12 else 1.0)
            relchg_mu = chg_mu / (ref_mu if ref_mu > 1e-12 else 1.0)

            # The KKT adjoint must belong to mu^{k+1}; the next step reuses it.
            kkt_result: Optional[KKTResult] = None
            if record_kkt:
                cached_adjoint = self._adjoint_solve(mu_new)
                cached_p = -cached_adjoint
                self.n_kkt_extra_solves += 1
                kkt_result = self._criterion().evaluate(
                    y_new, u_new, cached_p, self.rtol, self.atol
                )

            raw_iter_ok = self._iterate_converged(
                chg_u, ref_u, chg_mu, ref_mu
            )
            pde_residual: Optional[float] = None
            iter_ok = raw_iter_ok
            if raw_iter_ok and self.stop_criterion in ("iterate", "both"):
                pde_residual = self._pde_residual_norm(y_new, u_new)
                iter_ok = pde_residual <= self.pde_tol
            pde_gate_blocked = raw_iter_ok and not iter_ok

            kkt_ok = (
                bool(kkt_result.converged)
                if kkt_result is not None
                else False
            )
            iterate_relative = max(relchg_u, relchg_mu)
            kkt_relative = (
                float(kkt_result.relative_residual)
                if kkt_result is not None
                else float("inf")
            )
            # The pde_tol gate is a separate veto, not part of this quotient.
            if self.stop_criterion == "iterate":
                relative = iterate_relative
            elif self.stop_criterion == "kkt":
                relative = kkt_relative
            else:
                relative = min(iterate_relative, kkt_relative)
            self.last_kkt = kkt_result
            self.relative_residual = float(relative)
            self.metrics = {
                "iterate_relative": float(iterate_relative),
                "control_relative": float(relchg_u),
                "dual_relative": float(relchg_mu),
            }
            if pde_residual is not None:
                self.metrics["pde_residual"] = float(
                    pde_residual
                )
            if kkt_result is not None:
                self.metrics["kkt_relative"] = kkt_relative
            if self.stop_criterion == "iterate":
                stop = iter_ok
            elif self.stop_criterion == "kkt":
                stop = kkt_ok
            else:
                stop = iter_ok or kkt_ok

            if self.verbose:
                kkt_str = (
                    f"KKT={kkt_result.residual:.3e}  "
                    if kkt_result is not None
                    else ""
                )
                bounds_str = (
                    f"  u∈[{u_new.min():.4f},{u_new.max():.4f}]"
                    if self._lb is not None else ""
                )
                print(
                    f"  [CP it {k:03d}]  "
                    f"relchg_u={relchg_u:.3e}  relchg_mu={relchg_mu:.3e}  "
                    f"{kkt_str}"
                    f"||y||={np.linalg.norm(y_new):.3e}  "
                    f"||u||={np.linalg.norm(u_new):.3e}"
                    + bounds_str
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
        self._u, self._mu = u, mu
        self.num_iters = 0 if self.last_iter is None else self.last_iter + 1
        self.iter = self._build_output(u, mu, p=cached_p)

        if self.history is not None:
            self.history.t_solve_s = perf_counter() - t0
            self.history.n_state_solves = self.n_state_solves
            self.history.n_adjoint_solves = self.n_adjoint_solves
            self.history.n_kkt_extra_solves = self.n_kkt_extra_solves
            self.history.stop_reason = self.stop_reason

        if self.stop_reason == "max_iter" and self.verbose:
            message = (
                f"CP did not converge within max_iter={self.max_iter} "
                f"(stop_criterion={self.stop_criterion!r}, "
                f"rtol={self.rtol:.1e}, atol={self.atol:.1e})."
            )
            if pde_gate_blocked:
                message += (
                    " The iterate-change test passed but the forward-solve "
                    f"gate did not (PDE residual {pde_residual:.3e} > "
                    f"pde_tol={self.pde_tol:.1e}); relative_residual="
                    f"{self.relative_residual:.3e} reflects only the iterate "
                    "change and understates the true error -- solve the state "
                    "equation more accurately."
                )
            warnings.warn(message, UserWarning, stacklevel=2)
        self._callbacks.solve_end(self)
        return self.iter

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------
    @property
    def dual(self) -> NDArray:
        """The dual iterate as the state covector ``mu = R_Y q``."""
        return self._mu

    @property
    def multiplier(self) -> Optional[NDArray]:
        """The box multiplier ``lam = R_L^{-1}(J_u - M^T p)`` at exit."""
        return self._lam

    def kkt_residual(self, sol: Optional[NDArray] = None) -> KKTResult:
        """Evaluate the KKT criterion at a flat iterate, by default the last one."""
        value = self.iter if sol is None else sol
        if value is None:
            raise RuntimeError("no iterate available; call solve() first.")
        v = as_vector(value)
        n_y = self.num_state_dof
        n_u = self.num_control_dof
        expected = 2 * n_y + n_u
        if v.shape[0] < expected:
            raise ValueError(
                f"flat KKT iterate must have at least {expected} entries; "
                f"got {v.shape[0]}."
            )
        return self._criterion().evaluate(
            v[:n_y], v[n_y:n_y + n_u], v[n_y + n_u:2 * n_y + n_u],
            self.rtol, self.atol,
        )
