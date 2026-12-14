"""Shared scaffolding of the line-search solvers on ``u -> J(S(u), u)``.

:class:`LineSearchSolverBase` validates the problem, parses the initial
iterate, builds the reduced functional (:class:`ReducedObjectivePDELinear` for a linear
PDE, :class:`ReducedObjectivePDENonlinear` for a nonlinear one) and the control
space, resolves the stepsize rule and rebuilds the ``[y | u | p]`` output.  The
stop is ``||g_k||_* <= max(rtol * ||g_0||_*, atol)`` on the dual norm
``||g||_* = sqrt(g^T R^{-1} g)`` of the reduced gradient covector ``g``.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping
from typing import Any, Callable, Optional, Union

import numpy as np
from numpy.typing import NDArray

from ...linalg.fem_hilbert_translater import FEMSpaceHilbertOp
from ...solvers.line_search import StepsizeHistory, StepsizeRule, make_stepsize_rule
from ...utils.stopping import is_converged
from ...problems.discrete import OCProblem
from ...problems.pde.linear import PDELinear
from ...problems.pde.nonlinear import PDENonlinear
from ..base import Solver, require_no_state_constraint
from ..callback import Callback, CallbackList
from ...utils.vector import as_vector
from .reduced import ReducedObjectivePDELinear
from .reduced_nonlinear import ReducedObjectivePDENonlinear


__all__ = ["LineSearchSolverBase"]


class LineSearchSolverBase(Solver):
    """Common machinery of :class:`GradientDescent`, :class:`NCG` and :class:`LBFGS`.

    Subclasses call :meth:`_init_common` from ``__init__``, implement
    :meth:`solve` and set ``_solver_tag``, the verbose-print prefix.
    """

    _solver_tag: str = "LineSearch"

    # ------------------------------------------------------------------
    # Common __init__ machinery
    # ------------------------------------------------------------------
    def _init_common(
        self,
        problem: OCProblem,
        iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]],
        max_iter: int,
        rtol: float,
        atol: float,
        stepsize_rule: Union[str, StepsizeRule],
        stepsize_rule_opts: Optional[Mapping[str, Any]],
        inner_product: Union[str, FEMSpaceHilbertOp],
        reduced_precond: Optional[Callable[[NDArray], NDArray]],
        verbose: bool,
        skip_validation: bool,
        record_history: bool = False,
        run_to_max_iter: bool = False,
        callbacks: Union[Iterable[Callback], CallbackList] = (),
    ) -> None:
        """Validate the problem and build the iterate, functional, space and rule."""
        self.problem = problem
        self._callbacks = CallbackList(callbacks)
        self.record_history = bool(record_history)
        self.history = None
        # ``run_to_max_iter`` skips every early exit; ``iterate_trace`` then
        # holds the control iterates.
        self.run_to_max_iter = bool(run_to_max_iter)
        self.iterate_trace: list[NDArray] = []
        self.pde = problem.pde
        self.obj = problem.obj
        self.num_state_dof = problem.pde.num_state_dof
        self.num_control_dof = problem.pde.num_control_dof
        self.control_block_sizes = problem.pde.control_block_sizes

        # if not skip_validation:
        #     self._validate_unconstrained_linear(problem)

        if not skip_validation:
            require_no_state_constraint(problem, type(self).__name__)

        # The control box is not enforced; ``_skip_validation`` silences this.
        if not skip_validation and problem.control_constraint is not None:
            warnings.warn(
                f"{type(self).__name__}: problem.control_constraint is ignored "
                "and the unconstrained problem is solved; use SSNLinear, "
                "SSNNonlinear, ADMMLinear, ADMMNonlinear, CPLinear or "
                "CPNonlinear for a control box.",
                RuntimeWarning, stacklevel=3)

        # Must run before the reduced functional is built: it sets
        # ``_iter_init_state``.
        self.iter_init = self._normalize_iter_init(iter_init)

        self.max_iter = int(max_iter)
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.verbose = bool(verbose)

        if isinstance(problem.pde, PDENonlinear):
            self.reduced = ReducedObjectivePDENonlinear(problem)
            if self._iter_init_state is not None:
                self.reduced.seed_state(self._iter_init_state)
        else:
            self.reduced = ReducedObjectivePDELinear(problem)
        self.space: FEMSpaceHilbertOp = FEMSpaceHilbertOp.from_spec(
            inner_product, self.pde
        )

        self.stepsize_rule: StepsizeRule = make_stepsize_rule(
            stepsize_rule, stepsize_rule_opts
        )
        self._validate_stepsize_rule_compatibility(self.stepsize_rule)

        if reduced_precond is None:
            self._precond_apply = self.space.riesz
            self._precond_is_default = True
        else:
            self._precond_apply = reduced_precond
            self._precond_is_default = False

        # Filled in by solve().
        self.iter: Optional[NDArray] = None
        self.info: Optional[int] = None
        self.num_iter: Optional[int] = None
        self.num_phi_evals: int = 0
        self.num_grad_evals: int = 0
        self.converged: Optional[bool] = None
        self.stop_reason: Optional[str] = None
        # ``||g||_*`` at the returned iterate and its quotient by ``||g_0||_*``.
        self.residual: Optional[float] = None
        self.relative_residual: Optional[float] = None

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    # @staticmethod
    # def _validate_unconstrained_linear(problem: OCProblem) -> None:
    #     if not isinstance(problem.pde, PDELinear):
    #         raise TypeError(
    #             "Reduced line-search solvers require a linear PDE "
    #             "(problem.pde must be a PDELinear). Nonlinear "
    #             "PDEs are not supported."
    #         )
    #     if problem.control_constraint is not None:
    #         raise TypeError(
    #             "Reduced line-search solvers are for unconstrained "
    #             "problems; problem.control_constraint must be None. Use "
    #             "SSNLinear for box-constrained controls."
    #         )

    def _validate_stepsize_rule_compatibility(self, rule: StepsizeRule) -> None:
        """Raise if ``rule`` evaluates ``phi`` and ``obj.obj`` is missing."""
        if rule.requires_phi_value and getattr(self.obj, "obj", None) is None:
            raise TypeError(
                f"Stepsize rule {type(rule).__name__} evaluates phi(u) but "
                f"problem.obj.obj is None; supply obj.obj or use a value-free "
                f"rule such as FixedStep."
            )

    # ------------------------------------------------------------------
    # Iterate parsing
    # ------------------------------------------------------------------
    def _normalize_iter_init(
        self, iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]]
    ) -> NDArray:
        """Return the initial control and store any state seed in ``_iter_init_state``.

        A ``[y | u | p]`` array or a dict ``"y"`` entry gives the seed; ``p`` and
        other dict keys are ignored.
        """
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        self._iter_init_state: Optional[NDArray] = None
        if iter_init is None:
            return np.zeros(N_u, dtype=np.float64)
        if isinstance(iter_init, Mapping):
            if "y" in iter_init:
                y = as_vector(iter_init["y"])
                if y.shape[0] != N_y:
                    raise ValueError(
                        f"iter_init['y'] must have length {N_y}; "
                        f"got {y.shape[0]}."
                    )
                self._iter_init_state = y.astype(np.float64, copy=True)
            if "u" not in iter_init:
                return np.zeros(N_u, dtype=np.float64)
            u = as_vector(iter_init["u"])
            if u.shape[0] != N_u:
                raise ValueError(
                    f"iter_init['u'] must have length {N_u}; got {u.shape[0]}."
                )
            return u.astype(np.float64, copy=True)
        arr = as_vector(iter_init)
        if arr.shape[0] == N_u:
            return arr.astype(np.float64, copy=True)
        if arr.shape[0] == 2 * N_y + N_u:
            self._iter_init_state = arr[:N_y].astype(np.float64, copy=True)
            return arr[N_y:N_y + N_u].astype(np.float64, copy=True)
        raise ValueError(
            f"iter_init array length must be N_u={N_u} or 2*N_y + N_u="
            f"{2 * N_y + N_u}; got {arr.shape[0]}."
        )

    # ------------------------------------------------------------------
    # Output reconstruction
    # ------------------------------------------------------------------
    def _build_output(self, u_star: NDArray) -> NDArray:
        """Return ``[y | u | p]`` at ``u_star`` with the KKT-sign adjoint ``p``."""
        u_arr = as_vector(u_star)
        y_star, p_star_kkt = self.reduced.reconstruct_kkt(u_arr)
        return np.concatenate([y_star, u_arr, p_star_kkt])

    # ------------------------------------------------------------------
    # Convergence test
    # ------------------------------------------------------------------
    def _is_converged(self, merit_sol: float, merit_ref: float) -> bool:
        """Return whether ``||g_k||_* <= max(rtol * ||g_0||_*, atol)``.

        Both norms are the dual norm ``sqrt(g^T R^{-1} g)`` of ``space.dual_norm``.
        """
        return is_converged(merit_sol, merit_ref, self.rtol, self.atol)

    def _dual_norm_and_precond(self, g: NDArray) -> tuple[float, Optional[NDArray]]:
        """Return ``(||g||_*, P g)``; ``P g`` is ``None`` under a ``reduced_precond``.

        Under the default ``P = R^{-1}`` one Riesz solve gives both.
        """
        if self._precond_is_default:
            z, norm = self.space.riesz_and_dual_norm(g)
            return norm, z
        return self.space.dual_norm(g), None

    # ------------------------------------------------------------------
    # Optional per-iteration diagnostics
    # ------------------------------------------------------------------
    def _init_history(self) -> None:
        """Allocate ``self.history`` when ``record_history`` is set."""
        if not self.record_history:
            self.history = None
            return
        from ...diagnostics import IterationHistory
        self.history = IterationHistory()

    def _record_iter(self, t0, iteration: int, merit: float, **aux: float) -> None:
        """Append one iteration record when recording."""
        if self.history is None:
            return
        from time import perf_counter
        self.history.add(iteration, perf_counter() - t0, merit, **aux)

    def _trace_iterate(self, u: NDArray) -> None:
        """Append a copy of ``u`` to ``iterate_trace`` under ``run_to_max_iter``.

        Kept outside the history: :class:`IterationRecord` holds floats only.
        """
        if self.run_to_max_iter:
            self.iterate_trace.append(as_vector(u).copy())

    def _finalize_history(self, stop_reason: str) -> None:
        """Copy the solve and evaluation counters and ``stop_reason`` into history."""
        if self.history is None:
            return
        self.history.n_state_solves = self.reduced.n_state_solves
        self.history.n_adjoint_solves = self.reduced.n_adjoint_solves
        self.history.n_kkt_extra_solves = self.reduced.n_kkt_extra_solves
        self.history.n_phi_evals = self.num_phi_evals
        self.history.n_grad_evals = self.num_grad_evals
        self.history.stop_reason = stop_reason

    def _grad_value(self, u: NDArray) -> tuple[float, NDArray]:
        """Return ``(phi(u), grad(u))`` from one forward and one adjoint solve."""
        val, g, _, _ = self.reduced.phi_and_grad(u)
        return val, g

    def step(self, *args, **kwargs) -> Any:
        """Perform one iteration; implemented by subclasses that expose it."""
        raise NotImplementedError("Subclasses must implement step().")

    def solve(self) -> Any:
        """Run the iteration and return ``[y | u | p]``."""
        raise NotImplementedError("Subclasses must implement solve().")
