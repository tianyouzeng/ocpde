"""Augmented Lagrangian method for state-constrained OCPs.

Solves ``min J(y, u)  s.t.  E(y, u) = 0,  a <= u <= b,  y_lb <= y <= y_ub``
by splitting ``y = z`` with ``z`` in the state box ``C`` and penalizing in
the diagonal state metric ``W``.  With ``q = y + lam^k / sigma_k``, stage
``k`` is

    (y, u)    ~= argmin  J(y, u) + (sigma_k/2) ||q - P_C(q)||_W^2
                 s.t.  E(y, u) = 0,  a <= u <= b,
    z          = P_C(q),
    lam^{k+1}  = sigma_k (q - z),

where ``z`` is eliminated pointwise (:mod:`.subproblem`), so each stage is a
control-constrained OCP for a pluggable backend.  The multiplier update drives
``y - z`` to zero even at a fixed ``sigma``.

The stage Hessian carries a ``sigma W`` shift on the active set: an uncapped
``sigma`` eventually outruns an inexact spatial preconditioner.  A finite
inequality bound makes the active set ``y``-dependent, which rules out ADMM
with inner CG and, without custom proximal maps, ``"cp"``.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping
from timeit import default_timer as timer
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional, Union

import numpy as np
from numpy.typing import NDArray

from ...linalg.fem_hilbert_translater import FEMSpaceHilbertOp
from ...problems.constraint.state import StateConstraint
from ...problems.discrete import OCProblem
from ...problems.pde.linear import PDELinear
from ...problems.pde.nonlinear import PDENonlinear
from ...utils.validation import nonnegative_finite, positive_finite
from ...utils.vector import as_vector
from ..base import Solver
from ..callback import Callback, CallbackList
from ..kkt_hilbert import (
    KKTStopCritSC,
    KKTResultSC,
    make_state_kkt_criterion,
)
from .subproblem import (
    ALMShiftState,
    _shifted_projection,
    make_inner_solver,
    make_subproblem_objective,
)

if TYPE_CHECKING:
    from ...diagnostics import IterationHistory


__all__ = ["ALM"]


class ALM(Solver):
    """Augmented Lagrangian driver for state-constrained OCPs.

    :meth:`solve` returns ``[y | u | p | lam]`` (length ``2*N_y + 2*N_u``) of
    the last finite stage, ``lam`` the control-box multiplier with
    ``J_u + E_u^T p + R lam = 0`` (zero without a box); the state multiplier is
    ``state_multiplier_opt``.  One iteration is one stage, and every finite
    stage advances the iterate and multiplier; an unconverged backend warns
    unless the stage stops the solve.  ``stop_reason`` is ``"converged"``,
    ``"kkt_converged"`` (the KKT gate passed), ``"max_iter"``, ``"callback"``,
    ``"nonfinite_subproblem"`` or ``"invalid_sigma_update"``; the last two
    warn.  ``last_kkt`` is the backend's result for the augmented stage
    problem.  ``relative_residual`` is the larger of the relative feasibility
    and the backend's ``relative_residual`` under ``"residual"``, the KKT
    merit under ``"kkt"`` and the smaller of the two under ``"both"``.  A
    repeated :meth:`solve` restarts from ``iter_init``.

    Parameters
    ----------
    problem : OCProblem
        Problem with a state box and a linear or nonlinear PDE; the control
        box is optional.
    sigma : float | "adaptive" | "geometric" | callable | None
        Penalty schedule.  A float: fixed.  ``"adaptive"`` (also ``None``):
        multiplied by ``growth`` after a stage that failed to reduce
        ``||y - z||_W`` by ``violation_ratio``, never after the first stage.
        ``"geometric"``: multiplied by ``growth`` every ``period`` stages.  A
        callable ``(sigma, feasibility, subproblem_residual, stage) -> sigma``
        starts from 1, without cap or monotonicity; it receives ``||y - z||_W``,
        the backend's ``relative_residual`` and the 0-based stage index.
    sigma_update_param : dict, optional
        Parameters of ``"adaptive"``/``"geometric"`` (ignored with a warning
        otherwise).  Keys and defaults: ``init`` (1), ``growth`` (10, at
        least 1), ``max`` (1e8, at least ``init``; ``None`` uncaps),
        ``period`` (1, ``"geometric"`` only), ``violation_ratio`` (0.5, in
        ``(0, 1)``, ``"adaptive"`` only).
    iter_init : NDArray | dict, optional
        Initial ``[y, u, state_multiplier]``, or a dict with any of these keys
        (missing entries zero).  Zeros by default.  A backend-native start
        for the first stage, ``subproblem_solver_opts["iter_init"]``, takes
        precedence; later stages start from the previous backend iterate.
    max_iter : int
        Maximum number of stages.
    rtol : float
        Relative tolerance of the test ``residual <= max(rtol * ref, atol)``.
    atol : float
        Absolute floor of that test.
    subproblem_solver : str
        Backend: ``"ssn_linear"``, ``"ssn_nonlinear"``, ``"inuzawa_linear"``,
        ``"inuzawa_nonlinear"``, or, for a linear PDE, ``"admm"``,
        ``"admm_cg"`` or ``"cp"``.  ``"auto"``/``"ssn"`` and ``"inuzawa"``
        pick the variant matching the PDE; case and ``-``/``_`` are ignored.
    subproblem_solver_opts : dict, optional
        Backend options under their native names.  ``problem`` and
        ``callbacks`` are reserved, SSN rejects ``linear_solver="direct"`` and
        needs ``pde.precond`` (nonlinear: ``pde.linearized_state_precond``) or
        ``newton_precond``, and SSN/ADMM reject ``clip_control=True``.
    penalty_weights : "state_lump" | NDArray
        Diagonal metric ``W``: ``pde.state_lump_diag`` or a strictly positive
        vector (tau-weighted for space-time problems).  Leave a region
        unconstrained with infinite bounds, not zero weights.
    stop_criterion : {"residual", "kkt", "both"}
        ``"residual"``: the backend converged and ``||y - z||_W`` passes
        against ``max(||y||_W, ||z||_W)``.  ``"kkt"``: the state-constrained
        KKT criterion at the stage iterate with the recovered multiplier
        ``mu = -(J_y + E_y^T p)``; ``rtol`` should not be tighter than the
        backend's.  ``"both"``: either.
    kkt_residual_mode : {"hilbert", "linear"}
        Reference set of the KKT criterion, read only under ``"kkt"``/``"both"``;
        ``"linear"`` needs a linear PDE.
    complementarity_scale : float
        Step ``c`` of the KKT control block ``u - clip(u + mu/c)``.
    verbose : bool
        Per-stage printing.
    record_history : bool
        Record an :class:`IterationHistory`.
    callbacks : iterable of Callback
        Observers of the run (:mod:`ocpde.solvers.callback`), also handed to
        every stage's backend; a backend stopped by a callback is an
        unconverged stage.  ``on_iteration`` gets the ``[y, u, p, lam]`` of
        finite stage ``k``; ``relative_residual``, ``metrics``, ``last_kkt``
        and, under ``stop_criterion="kkt"``/``"both"``, ``outer_kkt`` hold its
        stopping test.
    """

    _SIGMA_KEYS = {
        "geometric": frozenset({"init", "growth", "period", "max"}),
        "adaptive": frozenset({"init", "growth", "violation_ratio", "max"}),
    }

    def __init__(
        self,
        problem: OCProblem,
        sigma: Optional[
            Union[
                float,
                Literal["adaptive", "geometric"],
                Callable[[float, float, float, int], float],
            ]
        ] = None,
        sigma_update_param: Optional[Mapping[str, Any]] = None,
        iter_init: Optional[
            Union[NDArray, Mapping[str, NDArray]]
        ] = None,
        max_iter: int = 20,
        rtol: float = 1e-6,
        atol: float = 1e-10,
        subproblem_solver: str = "auto",
        subproblem_solver_opts: Optional[Mapping[str, Any]] = None,
        penalty_weights: Union[str, NDArray] = "state_lump",
        stop_criterion: str = "residual",
        kkt_residual_mode: str = "hilbert",
        complementarity_scale: float = 1.0,
        verbose: bool = True,
        record_history: bool = False,
        callbacks: Union[Iterable[Callback], CallbackList] = (),
    ):
        if problem.state_constraint is None:
            raise ValueError(
                "ALM requires problem.state_constraint "
                "to be set; use an ordinary solver when no state box exists."
            )
        self.problem = problem
        self._callbacks = CallbackList(callbacks)
        pde = problem.pde

        self.sigma0 = self._resolve_sigma(sigma, sigma_update_param)

        self.max_iter = int(max_iter)
        if self.max_iter < 1:
            raise ValueError("max_iter must be a positive integer.")
        self.rtol = nonnegative_finite(rtol, "rtol")
        self.atol = nonnegative_finite(atol, "atol")
        if stop_criterion not in ("residual", "kkt", "both"):
            raise ValueError(
                "stop_criterion must be 'residual', 'kkt', or 'both'; got "
                f"{stop_criterion!r}."
            )
        self.stop_criterion = stop_criterion
        self.kkt_residual_mode = kkt_residual_mode
        self.complementarity_scale = float(complementarity_scale)
        (
            self.subproblem_solver,
            self.subproblem_solver_opts,
        ) = self._configure_subproblem_solver(
            subproblem_solver, problem, subproblem_solver_opts
        )

        self.verbose = bool(verbose)
        self.record_history = bool(record_history)

        self._num_state_dof = int(pde.num_state_dof)
        self._num_control_dof = int(pde.num_control_dof)
        self._has_outer_iter_init = iter_init is not None
        self.iter_init = self._normalize_iter_init(iter_init)

        state_constraint = problem.state_constraint
        assert state_constraint is not None
        self.penalty_weights = self._resolve_penalty_weights(
            penalty_weights, state_constraint, pde
        )
        self._alm_shift = ALMShiftState(
            sigma=self.sigma0,
            state_multiplier=self.iter_init["state_multiplier"].copy(),
        )
        self.augmented_objective = make_subproblem_objective(
            problem.obj,
            state_constraint,
            self._alm_shift,
            self.penalty_weights,
            num_control_dof=self._num_control_dof,
        )
        self.augmented_problem = OCProblem(
            pde=pde,
            obj=self.augmented_objective,
            control_constraint=problem.control_constraint,
            state_constraint=None,
        )
        self._validate_subproblem_backend()

        # Set by solve(); one iteration is one sigma-stage.
        self.converged = False
        self.num_iters: int = 0
        self.stop_reason: Optional[str] = None
        self.last_iter: Optional[int] = None
        self.last_kkt = None
        self.outer_kkt: Optional[KKTResultSC] = None
        self.relative_residual: Optional[float] = None
        self.metrics: dict[str, float] = {}
        self.primal_relative_residual: Optional[float] = None
        self.feasibility_relative_residual: Optional[float] = None
        self.history: Optional["IterationHistory"] = None
        self.iter: Optional[NDArray] = None
        self.y_opt: Optional[NDArray] = None
        self.u_opt: Optional[NDArray] = None
        self.p_opt: Optional[NDArray] = None
        self.lam_opt: Optional[NDArray] = None
        self.z_opt: Optional[NDArray] = None
        self.state_multiplier_opt: Optional[NDArray] = None
        self.state_multiplier_covector_opt: Optional[NDArray] = None
        self.last_backend = None
        self.total_subproblem_iters = 0
        self._control_space_cache: Optional[FEMSpaceHilbertOp] = None
        # Built only when it gates: it assembles the control Gram matrix.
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

    # ------------------------------------------------------------------
    # Penalty schedule
    # ------------------------------------------------------------------
    def _resolve_sigma(
        self, sigma: Any, sigma_update_param: Optional[Mapping[str, Any]]
    ) -> float:
        """Parse ``sigma`` into ``self._sigma_rule`` and return ``sigma_0``.

        Call ONLY when constructing ALM.  The rules are closures over their
        validated parameters; the only schedule state is
        ``_previous_feasibility``, which :meth:`solve` owns.
        """
        self._sigma_rule: Callable[[float, float, float, int], float]
        self._previous_feasibility = float("inf")

        if sigma is None:
            sigma = "adaptive"

        if not isinstance(sigma, str):
            if sigma_update_param:
                warnings.warn(
                    "ALM: sigma_update_param is ignored unless sigma is "
                    f"'adaptive' or 'geometric'; got sigma={sigma!r}.",
                    UserWarning,
                    stacklevel=3,
                )
            if callable(sigma):
                self._sigma_rule = sigma
                return 1.0
            self._sigma_rule = lambda s, feas, res, stage: s
            return positive_finite(sigma, "sigma")

        kind = sigma.lower()
        if kind not in self._SIGMA_KEYS:
            raise ValueError(
                "sigma must be a positive float, a callable rule, or one of "
                f"{sorted(self._SIGMA_KEYS)}; got {sigma!r}."
            )

        spec = dict(sigma_update_param or {})
        unknown = set(spec) - self._SIGMA_KEYS[kind]
        if unknown:
            raise ValueError(
                f"sigma_update_param keys {sorted(unknown)} are not accepted "
                f"by the {kind!r} rule; accepted keys are "
                f"{sorted(self._SIGMA_KEYS[kind])}."
            )

        sigma_init = positive_finite(
            spec.get("init", 1.0), "sigma_update_param['init']"
        )
        growth = 10.0
        period = 1
        ratio = 0.5
        sigma_max: Optional[float] = 1e8
        if "growth" in spec:
            growth = float(spec["growth"])
            if not np.isfinite(growth) or growth < 1.0:
                raise ValueError(
                    "sigma_update_param['growth'] must be finite and at "
                    f"least 1; got {spec['growth']!r}."
                )
        if "period" in spec:
            period = int(spec["period"])
            if period < 1:
                raise ValueError(
                    "sigma_update_param['period'] must be a positive "
                    f"integer; got {spec['period']!r}."
                )
        if "violation_ratio" in spec:
            ratio = positive_finite(
                spec["violation_ratio"],
                "sigma_update_param['violation_ratio']",
            )
            if ratio >= 1.0:
                raise ValueError(
                    "sigma_update_param['violation_ratio'] must lie in "
                    f"(0, 1); got {spec['violation_ratio']!r}."
                )
        if "max" in spec:
            sigma_max = (
                None
                if spec["max"] is None
                else positive_finite(spec["max"], "sigma_update_param['max']")
            )
        # Checked against the effective cap, default included, so that the
        # first growth step never shrinks sigma.
        if sigma_max is not None and sigma_max < sigma_init:
            raise ValueError(
                f"sigma_update_param['max']={sigma_max:g} must be at least "
                f"sigma_update_param['init']={sigma_init:g}; raise 'max' or "
                "pass None to lift the cap."
            )

        cap = (
            (lambda s: s)
            if sigma_max is None
            else (lambda s: min(s, sigma_max))
        )
        if kind == "geometric":
            self._sigma_rule = lambda s, feas, res, stage: (
                cap(s * growth) if (stage + 1) % period == 0 else s
            )
        else:
            # Compares the unscaled ||y - z||_W: the relative reference
            # max(||y||_W, ||z||_W) drifts between stages.  solve() seeds
            # _previous_feasibility to inf, so the first stage never grows.
            self._sigma_rule = lambda s, feas, res, stage: (
                cap(s * growth)
                if feas > ratio * self._previous_feasibility
                else s
            )
        return sigma_init

    @staticmethod
    def _configure_subproblem_solver(
        name: str,
        problem: OCProblem,
        options: Optional[Mapping[str, Any]],
    ) -> tuple[str, dict[str, Any]]:
        """Resolve the backend name and validate its options."""
        if not isinstance(name, str):
            raise TypeError(
                "subproblem_solver must be a string; "
                f"got {type(name).__name__}."
            )

        pde = problem.pde
        resolved = name.lower().replace("-", "_")
        resolved = {
            "inexact_uzawa": "inuzawa",
            "chambolle_pock": "cp",
        }.get(resolved, resolved)
        if resolved in ("auto", "ssn"):
            if isinstance(pde, PDELinear):
                resolved = "ssn_linear"
            elif isinstance(pde, PDENonlinear):
                resolved = "ssn_nonlinear"
            else:
                raise TypeError(
                    "problem.pde must be PDELinear or "
                    f"PDENonlinear; got {type(pde).__name__}."
                )
        elif resolved == "inuzawa":
            if isinstance(pde, PDELinear):
                resolved = "inuzawa_linear"
            elif isinstance(pde, PDENonlinear):
                resolved = "inuzawa_nonlinear"
            else:
                raise TypeError(
                    "problem.pde must be PDELinear or "
                    f"PDENonlinear; got {type(pde).__name__}."
                )
        elif resolved == "admm_linear":
            resolved = "admm"
        elif resolved == "cp_linear":
            resolved = "cp"

        expected_pde = {
            "ssn_linear": PDELinear,
            "ssn_nonlinear": PDENonlinear,
            "inuzawa_linear": PDELinear,
            "inuzawa_nonlinear": PDENonlinear,
            "admm": PDELinear,
            "admm_cg": PDELinear,
            "cp": PDELinear,
        }
        if resolved not in expected_pde:
            raise ValueError(
                "subproblem_solver must be one of 'auto', 'ssn', "
                "'ssn_linear', 'ssn_nonlinear', 'inuzawa', "
                "'inuzawa_linear', 'inuzawa_nonlinear', 'admm', "
                f"'admm_cg', or 'cp'; got {name!r}."
            )
        if not isinstance(pde, expected_pde[resolved]):
            raise ValueError(
                f"subproblem_solver={resolved!r} is incompatible with "
                f"problem.pde={type(pde).__name__}."
            )

        opts = dict(options or {})
        for reserved in ("problem", "callbacks"):
            if reserved in opts:
                raise ValueError(
                    "subproblem_solver_opts may not set the ALM-controlled "
                    f"{reserved!r} argument."
                )
        if resolved in ("ssn_linear", "ssn_nonlinear"):
            if str(opts.get("linear_solver", "")).lower() == "direct":
                raise ValueError(
                    "The ALM SSN backend forbids linear_solver='direct'; "
                    "wire a spatial preconditioner and use MINRES/GMRES."
                )
            if opts.get("clip_control", False):
                raise ValueError(
                    "The ALM SSN backend requires clip_control=False."
                )

            spatial_precond = (
                getattr(pde, "precond", None)
                if resolved == "ssn_linear"
                else getattr(pde, "linearized_state_precond", None)
            )
            if spatial_precond is None and opts.get("newton_precond") is None:
                required = (
                    "pde.precond"
                    if resolved == "ssn_linear"
                    else "pde.linearized_state_precond"
                )
                raise ValueError(
                    f"The ALM SSN backend requires {required} unless "
                    "subproblem_solver_opts supplies a complete "
                    "newton_precond."
                )
        return resolved, opts

    def _validate_subproblem_backend(self) -> None:
        """Reject backend options that the stage objective cannot support."""
        objective = self.augmented_objective
        if (
            self.subproblem_solver in ("admm", "admm_cg")
            and self.subproblem_solver_opts.get("clip_control", False)
        ):
            raise ValueError(
                "The ALM ADMM backend requires clip_control=False."
            )
        requested_admm_inner = self.subproblem_solver_opts.get(
            "subproblem_solver"
        )
        if (
            self.subproblem_solver == "admm_cg"
            and requested_admm_inner is not None
            and str(requested_admm_inner).lower() != "cg"
        ):
            raise ValueError(
                "subproblem_solver='admm_cg' fixes ADMMLinear's inner solver to "
                "'cg'; remove the conflicting nested subproblem_solver option "
                "or select 'admm'."
            )
        admm_inner = (
            "cg"
            if self.subproblem_solver == "admm_cg"
            else str(requested_admm_inner or "gd").lower()
        )
        if (
            self.subproblem_solver in ("admm", "admm_cg")
            and admm_inner == "cg"
            and not objective.is_obj_hess_const
        ):
            raise ValueError(
                "ADMMLinear with subproblem_solver='cg' requires a constant-Hessian "
                "ALM stage objective, which a finite inequality state bound "
                "rules out; use 'gd', 'ncg' or 'lbfgs', or the 'inuzawa' or "
                "'ssn' backend."
            )
        if self.subproblem_solver != "cp":
            return
        has_custom_prox = (
            callable(self.subproblem_solver_opts.get("prox_control"))
            and callable(self.subproblem_solver_opts.get("prox_state"))
        )
        if not objective.is_obj_hess_const and not has_custom_prox:
            raise ValueError(
                "subproblem_solver='cp' requires prox_control and prox_state "
                "in subproblem_solver_opts when a finite inequality state "
                "bound makes the stage objective nonquadratic."
            )

    def _normalize_iter_init(
        self,
        value: Optional[Union[NDArray, Mapping[str, NDArray]]],
    ) -> dict[str, NDArray]:
        """Return the initial ``y``, ``u`` and state multiplier as a dict."""
        n_y = self._num_state_dof
        n_u = self._num_control_dof
        y = np.zeros(n_y)
        u = np.zeros(n_u)
        state_multiplier = np.zeros(n_y)

        if value is None:
            pass
        elif isinstance(value, Mapping):
            allowed = {"y", "u", "state_multiplier"}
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
            if "state_multiplier" in value:
                state_multiplier = as_vector(value["state_multiplier"])
        else:
            array = as_vector(value)
            expected = 2 * n_y + n_u
            if array.shape[0] != expected:
                raise ValueError(
                    "iter_init array length must be 2*N_y + N_u = "
                    f"{expected}; got {array.shape[0]}."
                )
            y = array[:n_y]
            u = array[n_y:n_y + n_u]
            state_multiplier = array[n_y + n_u:]

        for name, vector, size in (
            ("y", y, n_y),
            ("u", u, n_u),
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
            "state_multiplier": state_multiplier.astype(
                np.float64, copy=True
            ),
        }

    @staticmethod
    def _resolve_penalty_weights(
        value: Union[str, NDArray],
        constraint: StateConstraint,
        pde: Any,
    ) -> NDArray:
        """Return the validated diagonal metric ``W``."""
        if isinstance(value, str):
            if value != "state_lump":
                raise ValueError(
                    "penalty_weights must be 'state_lump' or a positive "
                    f"vector; got {value!r}."
                )
            state_lump = getattr(pde, "state_lump_diag", None)
            if state_lump is None:
                raise ValueError(
                    "penalty_weights='state_lump' requires "
                    "pde.state_lump_diag."
                )
            weights = as_vector(state_lump)
        else:
            weights = as_vector(value)

        weights = weights.astype(np.float64, copy=True)
        if weights.shape[0] != constraint.num_state_dof:
            raise ValueError(
                f"penalty_weights length {weights.shape[0]} must equal the "
                f"state dimension {constraint.num_state_dof}."
            )
        if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
            raise ValueError(
                "penalty_weights must be finite and strictly positive; use "
                "infinite bounds, not zero weights, for an unconstrained "
                "region."
            )
        return weights

    def _subproblem_iterate(self, value: Any, context: str) -> NDArray:
        """Return a copy of a backend ``[y, u, p, lam]`` iterate."""
        iterate = as_vector(value)
        expected = 2 * self._num_state_dof + 2 * self._num_control_dof
        if iterate.shape[0] != expected:
            raise RuntimeError(
                f"inner solver {context} iterate has length "
                f"{iterate.shape[0]}; expected {expected}."
            )
        return iterate.copy()

    def _split_subproblem_iterate(
        self, iterate: NDArray
    ) -> tuple[NDArray, NDArray, NDArray, Optional[NDArray]]:
        """Return ``(y, u, p, lam)``, with ``lam=None`` without a control box."""
        n_y, n_u = self._num_state_dof, self._num_control_dof
        y = iterate[:n_y]
        u = iterate[n_y:n_y + n_u]
        p = iterate[n_y + n_u:2 * n_y + n_u]
        lam = (
            iterate[2 * n_y + n_u:]
            if self.problem.control_constraint is not None
            else None
        )
        return y, u, p, lam

    @property
    def _control_space(self) -> FEMSpaceHilbertOp:
        """Return the control mass operator, assembled on first use."""
        if self._control_space_cache is None:
            self._control_space_cache = FEMSpaceHilbertOp.from_spec(
                "mass", self.augmented_problem.pde
            )
        return self._control_space_cache

    def _recover_control_multiplier(
        self, y: NDArray, u: NDArray, p: NDArray
    ) -> NDArray:
        """Return the control-box ``lam`` solving ``J_u + E_u^T p + R lam = 0``.

        The Uzawa backends store no multiplier.  ``R`` is the consistent
        control Gram matrix, inverted through its Riesz map.
        """
        if self.problem.control_constraint is None:
            return np.zeros(self._num_control_dof, dtype=np.float64)
        pde = self.augmented_problem.pde
        residual = as_vector(
            self.augmented_objective.obj_grad_control(y, u)
        )
        if isinstance(pde, PDELinear):
            residual = residual - as_vector(pde.apply_control_T(p))
        else:
            residual = residual + as_vector(
                pde.apply_jac_control_T(y, u, p)
            )
        return -as_vector(self._control_space.riesz(residual))

    def _canonical_subproblem_result(
        self, inner_solver: Any
    ) -> tuple[NDArray, NDArray]:
        """Return the backend-native and the canonical ``[y, u, p, lam]``."""
        native = as_vector(inner_solver.iter).copy()
        if self.subproblem_solver not in (
            "inuzawa_linear",
            "inuzawa_nonlinear",
        ):
            canonical = self._subproblem_iterate(native, "final")
            # ADMM and CP store the control multiplier with the opposite sign.
            if self.subproblem_solver in ("admm", "admm_cg", "cp"):
                canonical[
                    2 * self._num_state_dof + self._num_control_dof:
                ] *= -1.0
            return native, canonical

        expected = (
            2 * self._num_state_dof + self._num_control_dof
        )
        if native.shape[0] != expected:
            raise RuntimeError(
                "inner solver final iterate has length "
                f"{native.shape[0]}; expected {expected}."
            )
        n_y, n_u = self._num_state_dof, self._num_control_dof
        y = native[:n_y]
        u = native[n_y:n_y + n_u]
        p = native[n_y + n_u:]
        multiplier = self._recover_control_multiplier(y, u, p)
        canonical = np.concatenate([y, u, p, multiplier])
        return native, canonical

    def _weighted_norm(self, value: NDArray) -> float:
        """Return ``||value||_W``."""
        vec = as_vector(value)
        return float(
            np.sqrt(max(np.sum(self.penalty_weights * vec * vec), 0.0))
        )

    @staticmethod
    def _relative_component(value: float, reference: float) -> float:
        """Return ``value / reference``; ``value`` if the reference is zero."""
        if (
            not np.isfinite(value)
            or not np.isfinite(reference)
            or value < 0.0
            or reference < 0.0
        ):
            return float("inf")
        return value / reference if reference > 0.0 else value

    def _subproblem_stopping_metrics(
        self, inner_solver: Any
    ) -> tuple[float, dict[str, float]]:
        """Return the backend ``relative_residual`` and its prefixed metrics."""
        relative = getattr(inner_solver, "relative_residual", None)
        if relative is None:
            raise RuntimeError(
                f"{self.subproblem_solver} did not expose its final "
                "relative stopping residual."
            )
        relative = float(relative)
        aux = {
            "subproblem_relative_residual": relative,
        }
        for key, value in getattr(inner_solver, "metrics", {}).items():
            aux[f"subproblem_{key}"] = float(value)
        return relative, aux

    def _record_stage_history(
        self,
        *,
        iteration: int,
        elapsed_s: float,
        stage_time_s: float,
        sigma: float,
        num_subproblem_iters: int,
        warm_start: str,
        finite: bool,
        subproblem_converged: bool,
        optimality_converged: bool,
        feasibility_converged: bool,
        converged: bool,
        feasibility_wnorm: float = float("nan"),
        feasibility_reference: float = float("nan"),
        feasibility_target: float = float("nan"),
        primal_relative_residual: float = float("nan"),
        relative_residual: float = float("nan"),
        subproblem_aux: Optional[dict[str, float]] = None,
        y: Optional[NDArray] = None,
        u: Optional[NDArray] = None,
        next_multiplier: Optional[NDArray] = None,
        warning_reason: Optional[str] = None,
    ) -> None:
        """Append one stage record to :attr:`history`."""
        assert self.history is not None

        if finite:
            assert y is not None and u is not None
            assert next_multiplier is not None
            multiplier_linf = float(
                np.max(np.abs(next_multiplier), initial=0.0)
            )
            multiplier_wnorm = self._weighted_norm(next_multiplier)
            j_base = float(self.problem.obj.obj(y, u))
            j_augmented = float(self.augmented_objective.obj(y, u))
            augmented_term = j_augmented - j_base
            feasibility_relative = self._relative_component(
                feasibility_wnorm, feasibility_reference
            )
        else:
            multiplier_linf = float("nan")
            multiplier_wnorm = float("nan")
            augmented_term = float("nan")
            j_base = float("nan")
            j_augmented = float("nan")
            feasibility_relative = float("nan")

        aux = {
            "sigma": float(sigma),
            "stage_time_s": float(stage_time_s),
            "num_subproblem_iters": float(num_subproblem_iters),
            "j_base": j_base,
            "augmented_term": augmented_term,
            "j_augmented": j_augmented,
            "feasibility_wnorm": float(feasibility_wnorm),
            "feasibility_reference": float(feasibility_reference),
            "feasibility_target": float(feasibility_target),
            "feasibility_relative": float(feasibility_relative),
            "primal_relative_residual": float(
                primal_relative_residual
            ),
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
                "optimality_converged": optimality_converged,
                "feasibility_converged": feasibility_converged,
                "converged": converged,
                "warm_start": warm_start,
                "warning_reason": warning_reason,
                "subproblem_solver": self.subproblem_solver,
                "outer_stop_criterion": self.stop_criterion,
                "stop_criterion": getattr(
                    self.last_backend, "stop_criterion", "kkt"
                ),
                "kkt_residual_mode": getattr(
                    self.last_backend, "kkt_residual_mode", None
                ),
            },
            **aux,
        )

    def solve(self) -> NDArray:
        """Run the ALM stages and return the final ``[y, u, p, lam]``."""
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
        state_multiplier = self.iter_init["state_multiplier"].copy()
        inner_iter_init = self.subproblem_solver_opts.get("iter_init")
        if inner_iter_init is not None:
            stage_init = inner_iter_init
            warm_label = "subproblem_options"
        elif self._has_outer_iter_init:
            stage_init = {"y": y_last.copy(), "u": u_last.copy()}
            warm_label = "outer_iter"
        else:
            stage_init = None
            warm_label = "cold"
        sigma = self.sigma0

        self.converged = False
        self.num_iters = 0
        self.stop_reason = "max_iter"
        self.last_iter = None
        self.last_kkt = None
        self.outer_kkt = None
        self.relative_residual = None
        self.metrics = {}
        self.primal_relative_residual = None
        self.feasibility_relative_residual = None
        self.last_backend = None
        self.total_subproblem_iters = 0
        # Reset so that a repeated solve() restarts the adaptive rule.
        self._previous_feasibility = float("inf")

        p_last: Optional[NDArray] = np.zeros(n_y, dtype=np.float64)
        control_multiplier_last: Optional[NDArray] = (
            np.zeros(n_u, dtype=np.float64)
            if self.problem.control_constraint is not None
            else None
        )
        w_last = np.concatenate(
            [
                y_last,
                u_last,
                p_last,
                np.zeros(n_u, dtype=np.float64),
            ]
        )
        state_constraint = self.problem.state_constraint
        assert state_constraint is not None
        self._alm_shift.sigma = sigma
        self._alm_shift.state_multiplier = state_multiplier.copy()
        _, z_last, _ = _shifted_projection(
            y_last, state_constraint, self._alm_shift
        )

        for k in range(self.max_iter):
            self._alm_shift.sigma = sigma
            self._alm_shift.state_multiplier = state_multiplier.copy()
            if self.verbose:
                print(
                    f"[ALM stage {k + 1}/{self.max_iter}] "
                    f"solver={self.subproblem_solver} "
                    f"sigma={sigma:.3e}  warm_start={warm_label}",
                    flush=True,
                )

            inner_solver = make_inner_solver(
                self.subproblem_solver,
                self.augmented_problem,
                stage_init,
                stage_index=k,
                opts=self.subproblem_solver_opts,
                callbacks=self._callbacks,
            )
            self.last_backend = inner_solver
            t0 = timer()
            inner_solver.solve()
            stage_time_s = timer() - t0
            native_candidate, w_candidate = (
                self._canonical_subproblem_result(inner_solver)
            )
            y, u, p, control_multiplier = self._split_subproblem_iterate(
                w_candidate
            )
            self.last_kkt = getattr(inner_solver, "last_kkt", None)

            self.last_iter = k
            n_subproblem = int(inner_solver.num_iters)
            self.total_subproblem_iters += n_subproblem

            if not (
                np.all(np.isfinite(native_candidate))
                and np.all(np.isfinite(w_candidate))
                and np.all(np.isfinite(y))
                and np.all(np.isfinite(u))
            ):
                if self.history is not None:
                    self._record_stage_history(
                        iteration=k,
                        elapsed_s=timer() - solve_t0,
                        stage_time_s=stage_time_s,
                        sigma=sigma,
                        num_subproblem_iters=n_subproblem,
                        warm_start=warm_label,
                        finite=False,
                        subproblem_converged=False,
                        optimality_converged=False,
                        feasibility_converged=False,
                        converged=False,
                        warning_reason=(
                            "non-finite iterate returned by the subproblem "
                            "solver"
                        ),
                    )
                self.stop_reason = "nonfinite_subproblem"
                warnings.warn(
                    "ALM: the subproblem solver returned a non-finite "
                    "iterate; returning the last finite stage.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                break

            _, z, projection_distance = _shifted_projection(
                y, state_constraint, self._alm_shift
            )
            residual = y - z
            next_multiplier = sigma * projection_distance

            feas = self._weighted_norm(residual)
            feas_ref = max(self._weighted_norm(y), self._weighted_norm(z))
            target = max(self.rtol * feas_ref, self.atol)
            feas_ok = bool(feas <= target)
            feas_rel = self._relative_component(
                feas, feas_ref
            )

            primal_rel, subproblem_aux = self._subproblem_stopping_metrics(inner_solver)
            relative_residual = max(feas_rel, primal_rel)

            outer: Optional[KKTResultSC] = None
            if self._outer_criterion is not None:
                # None recovers mu = -(J_y + E_y^T p) from the stage iterate.
                outer = self._outer_criterion.evaluate(
                    y, u, p, None, self.rtol, self.atol,
                )
                self.outer_kkt = outer
                subproblem_aux = {**subproblem_aux, **outer.metrics}
                if self.stop_criterion == "kkt":
                    relative_residual = outer.relative_residual
                else:
                    relative_residual = min(
                        relative_residual, outer.relative_residual
                    )

            subproblem_ok = bool(inner_solver.converged)
            optimality_ok = subproblem_ok
            residual_ok = subproblem_ok and feas_ok
            kkt_ok = outer is not None and outer.converged
            if self.stop_criterion == "kkt":
                stage_ok = kkt_ok
            elif self.stop_criterion == "both":
                stage_ok = residual_ok or kkt_ok
            else:
                stage_ok = residual_ok
            warning_reason = None
            if not subproblem_ok and not stage_ok:
                warning_reason = (
                    "subproblem solver did not converge according to its "
                    "own criterion; "
                    "continuing from its finite returned iterate"
                )
                warnings.warn(
                    f"ALM stage {k + 1}: "
                    f"{warning_reason}.",
                    RuntimeWarning,
                    stacklevel=2,
                )

            if self.history is not None:
                self._record_stage_history(
                    iteration=k,
                    elapsed_s=timer() - solve_t0,
                    stage_time_s=stage_time_s,
                    sigma=sigma,
                    num_subproblem_iters=n_subproblem,
                    warm_start=warm_label,
                    finite=True,
                    subproblem_converged=subproblem_ok,
                    optimality_converged=optimality_ok,
                    feasibility_converged=feas_ok,
                    converged=stage_ok,
                    feasibility_wnorm=feas,
                    feasibility_reference=feas_ref,
                    feasibility_target=target,
                    primal_relative_residual=primal_rel,
                    relative_residual=relative_residual,
                    subproblem_aux=subproblem_aux,
                    y=y,
                    u=u,
                    next_multiplier=next_multiplier,
                    warning_reason=warning_reason,
                )

            # Every finite stage advances, certified by its backend or not.
            w_last = w_candidate.copy()
            y_last = y.copy()
            u_last = u.copy()
            p_last = p.copy()
            control_multiplier_last = (
                None
                if control_multiplier is None
                else control_multiplier.copy()
            )
            z_last = z.copy()
            state_multiplier = next_multiplier.copy()
            self.relative_residual = float(relative_residual)
            self.primal_relative_residual = float(primal_rel)
            self.feasibility_relative_residual = float(
                feas_rel
            )
            self.metrics = {
                "relative_residual": float(relative_residual),
                "primal_relative": float(primal_rel),
                "feasibility_relative": float(feas_rel),
                "feasibility_wnorm": float(feas),
                "feasibility_reference": float(feas_ref),
                "feasibility_target": float(target),
                "sigma": float(sigma),
                **subproblem_aux,
            }
            # Fed back in the backend's own format; ADMM restarts its z at u.
            stage_init = native_candidate.copy()

            if self.verbose:
                print(
                    f"[ALM stage {k + 1}] "
                    f"subproblem={subproblem_ok} "
                    f"inner_iters={n_subproblem} "
                    f"relPrimal={primal_rel:.3e} "
                    f"relfeas={feas_rel:.3e} "
                    f"relPD={relative_residual:.3e}"
                    + (f" relKKT={outer.relative_residual:.3e}"
                       if outer is not None else ""),
                    flush=True,
                )

            stopped = self._callbacks.iteration(self, k + 1, w_last)
            if stage_ok:
                self.converged = True
                self.stop_reason = "kkt_converged" if kkt_ok else "converged"
                break
            if stopped:
                self.stop_reason = "callback"
                break

            warm_label = "previous_stage"
            sigma_next = float(self._sigma_rule(sigma, feas, primal_rel, k))
            # Read back by the adaptive rule on the next stage.
            self._previous_feasibility = feas
            if not np.isfinite(sigma_next) or sigma_next <= 0.0:
                self.stop_reason = "invalid_sigma_update"
                warnings.warn(
                    "ALM: the sigma update rule returned the invalid penalty "
                    f"{sigma_next!r}; returning the last finite stage.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                break
            sigma = sigma_next

        self.num_iters = 0 if self.last_iter is None else self.last_iter + 1
        self.iter = w_last.copy()
        self.y_opt = y_last.copy()
        self.u_opt = u_last.copy()
        self.p_opt = None if p_last is None else p_last.copy()
        self.lam_opt = (
            None
            if control_multiplier_last is None
            else control_multiplier_last.copy()
        )
        self.z_opt = z_last.copy()
        self.state_multiplier_opt = state_multiplier.copy()
        self.state_multiplier_covector_opt = (
            self.penalty_weights * state_multiplier
        )
        if self.history is not None:
            self.history.t_solve_s = timer() - solve_t0
            self.history.stop_reason = str(self.stop_reason)
        self._callbacks.solve_end(self)
        return self.iter
