"""Inexact Uzawa solver for nonlinear-PDE OCPs with a control box.

Solves ``min J(y, u)  s.t.  E(y, u) = 0,  a <= u <= b`` on ``[y | u | p]`` for a
:class:`~ocpde.problems.pde.nonlinear.PDENonlinear`, whose
partial-linear split ``K y - sum_k M_k u_k + e(y, u) = f`` is collapsed into
``E``.  With SPD maps ``W`` (control), ``D`` (state), ``Q_B`` (dual) and step
sizes ``alpha_u, alpha_y, alpha_p``, one sweep is

    u^{k+1} = clip(u^k - alpha_u W^{-1} (J_u + E_u^T p^k), a, b),
    y^{k+1} = y^k - alpha_y D^{-1} (J_y + E_y^T p^k),
    p^{k+1} = p^k + alpha_p Q_B^{-1} E(y^{k+1}, u^{k+1}),

with ``J_u, J_y, E_u, E_y`` at ``(y^k, u^k)``.  Both primal updates read the old
iterate; the dual update reads the new primals.

The defaults are built at the initial iterate of :meth:`solve` (after the
optional ``init_state_solve``) from the floored absolute value ``|A|`` of the
Lagrangian curvature ``A = J'' + H(p)``: ``W`` and ``D`` are its ``uu`` and
``yy`` diagonals, each term taking a lump when one exists and the assembled
diagonal otherwise, and ``Q_B`` is the matched-Schur factor of
``B |A|^{-1} B^T``, ``B = [E_y, E_u]``, with an empty active set.  They stay
frozen unless ``precond_refresh_period`` rebuilds them; user callables are
fixed maps and never rebuilt.

For a nonconvex Lagrangian the floored ``|A|`` is a heuristic and the iteration
is local.  A nonsymmetric ``E_y`` needs a transpose ``pde.adjoint_precond``; no
symmetry check is made.  Building ``Q_B`` pushes its spatial factor into the
shared ``pde.linearized_state_precond`` via ``set_matrix``, so no PDE solve may
follow it (``init_state_solve`` runs before); without that preconditioner each
build LU-factors the spatial factor.

The native stop tests ``r_y = J_y + E_y^T p``, ``r_u = J_u + E_u^T p`` (reduced
to its sign-violating part where ``u`` sits on a bound) and ``r_p = E(y, u)``
in ``L^inf`` against

    Ref_y = ||p||_1 / N_y,    Ref_p = 1,
    Ref_u = (||u||_1 + ||u + mu/c||_1) / (2 N_u),

with ``mu = -(J_u + E_u^T p) / m_L`` from the lumped control mass ``m_L``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Mapping
from typing import Literal, Optional, Union

import numpy as np
import scipy.sparse

from numpy.typing import NDArray

from ...linalg.fem_hilbert_translater import FEMSpaceHilbertOp
from ...problems.discrete import OCProblem
from ...problems.pde import PDENonlinear
from ..base import Solver, require_no_state_constraint
from ..callback import Callback, CallbackList
from ...utils.stopping import is_converged, relative_quantity
from ...utils.vector import as_vector
from ..kkt_hilbert import KKTStopCrit, make_kkt_criterion
from ..ssn_nonlinear._block11 import build_block11_floored_surrogate
from ..ssn_nonlinear._schur import build_matched_schur


_DEFAULT_CONTROL_STEP = 1.0
_DEFAULT_STATE_STEP = 0.5
_DEFAULT_ADJOINT_STEP = 0.5


class InexactUzawaNonlinear(Solver):
    """Inexact Uzawa solver for nonlinear-PDE OCPs with a control box.

    :meth:`solve` returns ``[y | u | p]`` (length ``2*N_y + N_u``), with ``u``
    concatenated over ``pde.control_block_sizes``.  The box is enforced by the
    clip in the control update, so no multiplier is stored; without a box the
    clip is skipped.  Every :meth:`solve` restarts from ``iter_init`` and
    rebuilds the default preconditioners there; a standalone :meth:`step`
    builds them at its iterate on first use.  A solve that reaches ``max_iter``
    with a user preconditioner warns.  ``stop_reason`` is ``"converged"``,
    ``"max_iter"`` or ``"callback"``.

    Parameters
    ----------
    problem : OCProblem
        Problem with a :class:`PDENonlinear`; the control box is
        optional and a state constraint is rejected.
    iter_init : NDArray | dict, optional
        Initial ``[y, u, p]``, or a dict with any of ``y, u, p`` (missing
        blocks zero).  Zeros by default.  Also the linearization point of the
        default preconditioners.
    max_iter : int
        Maximum number of sweeps.
    rtol : float
        Relative tolerance of the test ``residual <= max(rtol * ref, atol)``.
    atol : float
        Absolute floor of that test.
    control_step_size : float
        Positive step ``alpha_u`` of the control update.
    state_step_size : float
        Positive step ``alpha_y`` of the state update.
    adjoint_step_size : float
        Positive step ``alpha_p`` of the dual update.
    control_precond : callable, optional
        Fixed map ``r -> W^{-1} r``; ``None`` builds the ``|A|_uu`` default.
    state_precond : callable, optional
        Fixed map ``r -> D^{-1} r``; ``None`` builds the ``|A|_yy`` default.
    schur_precond : callable, optional
        Fixed map ``r -> Q_B^{-1} r``; ``None`` builds the matched-Schur
        default.
    stop_criterion : {"kkt", "iterate", "both"}
        ``"kkt"``: the test of ``kkt_residual_mode``.  ``"iterate"``: every
        block ``b`` of ``(y, u, p)`` satisfies
        ``||b_new - b_old||_2 <= max(rtol ||b_new||_2, atol)``.  ``"both"``:
        either.
    verbose : bool
        Per-iteration printing.
    kkt_residual_mode : {"native", "hilbert"}
        KKT test: the native per-block test (module docstring) or the
        function-space KKT criterion.  ``"linear"`` is rejected.
    inner_product : {"mass", "euclidean"} | FEMSpaceHilbertOp
        Control inner product of the ``"hilbert"`` criterion.
    complementarity_scale : float
        Positive step ``c`` of the native reference ``Ref_u`` and of the KKT
        control block ``u - clip(u + mu/c)`` of the ``"hilbert"`` criterion.
    init_state_solve : bool
        Seed ``y_0 = pde.state_solve(u_0)`` before building the
        preconditioners.
    curvature_floor_eps : float
        Nonnegative relative floor of the ``|A|`` eigenvalue magnitudes.
    offdiag_condensation : bool
        Fold the cross curvature ``A_yu`` into ``|A|`` and the matched Schur;
        effective only for a single control block of length ``N_y``.
    precond_refresh_period : int, optional
        ``None`` or ``0``: freeze the default preconditioners after the
        initial build.  ``k >= 1``: rebuild them at the current iterate before
        sweeps ``k, 2k, ...``, one spatial-preconditioner setup each.
    callbacks : iterable of Callback
        Observers of the run (:mod:`ocpde.solvers.callback`).
        ``on_iteration`` gets ``[y, u, p]`` after sweep ``k``;
        ``relative_residual``, ``metrics`` and ``last_kkt`` hold its stopping
        test.
    """

    _VALID_STOP_CRITERIA = ("kkt", "iterate", "both")

    def __init__(
        self,
        problem: OCProblem,
        iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]] = None,
        max_iter: int = 1000,
        rtol: float = 0.0,
        atol: float = 1e-6,
        control_step_size: float = _DEFAULT_CONTROL_STEP,
        state_step_size: float = _DEFAULT_STATE_STEP,
        adjoint_step_size: float = _DEFAULT_ADJOINT_STEP,
        control_precond: Optional[Callable[[NDArray], NDArray]] = None,
        state_precond: Optional[Callable[[NDArray], NDArray]] = None,
        schur_precond: Optional[Callable[[NDArray], NDArray]] = None,
        stop_criterion: Literal["kkt", "iterate", "both"] = "kkt",
        verbose: bool = True,
        kkt_residual_mode: str = "native",
        inner_product: Union[str, FEMSpaceHilbertOp] = "mass",
        complementarity_scale: float = 1.0,
        init_state_solve: bool = False,
        curvature_floor_eps: float = 1e-8,
        offdiag_condensation: bool = True,
        precond_refresh_period: Optional[int] = None,
        callbacks: Union[Iterable[Callback], CallbackList] = (),
    ):
        require_no_state_constraint(problem, "InexactUzawaNonlinear")
        self._callbacks = CallbackList(callbacks)
        pde = problem.pde
        if not isinstance(pde, PDENonlinear):
            raise TypeError(
                "InexactUzawaNonlinear: problem.pde must be a "
                f"PDENonlinear; got {type(pde).__name__}."
            )

        self.problem = problem
        self.num_state_dof = pde.num_state_dof
        self.num_control_dof = pde.num_control_dof
        self.control_block_sizes = pde.control_block_sizes
        self._iter_size = 2 * self.num_state_dof + self.num_control_dof

        self.max_iter = int(max_iter)
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.verbose = bool(verbose)

        self.control_step_size = float(control_step_size)
        self.state_step_size = float(state_step_size)
        self.adjoint_step_size = float(adjoint_step_size)
        for name, value in (
            ("control_step_size", self.control_step_size),
            ("state_step_size", self.state_step_size),
            ("adjoint_step_size", self.adjoint_step_size),
        ):
            if value <= 0.0:
                raise ValueError(f"{name} must be positive; got {value!r}.")

        self.stop_criterion = self._normalize_stop_criterion(stop_criterion)

        self.init_state_solve = bool(init_state_solve)
        self.curvature_floor_eps = float(curvature_floor_eps)
        if self.curvature_floor_eps < 0.0:
            raise ValueError(
                "curvature_floor_eps must be non-negative; got "
                f"{curvature_floor_eps!r}.")
        self.offdiag_condensation = bool(offdiag_condensation)
        if precond_refresh_period is None or precond_refresh_period == 0:
            self.precond_refresh_period: Optional[int] = None
        else:
            period = int(precond_refresh_period)
            if period < 1:
                raise ValueError(
                    "precond_refresh_period must be None, 0 or a positive "
                    f"integer; got {precond_refresh_period!r}.")
            self.precond_refresh_period = period

        self._user_control_precond = control_precond
        self._user_state_precond = state_precond
        self._user_schur_precond = schur_precond
        self._user_provided_all_precond = all(
            p is not None
            for p in (control_precond, state_precond, schur_precond)
        )
        self._user_provided_any_precond = any(
            p is not None
            for p in (control_precond, state_precond, schur_precond)
        )

        # Used only by the default matched-Schur Q_B.
        self.l1_mat_precond = pde.linearized_state_precond
        self.l1_mat_precond_T = pde.adjoint_precond
        self.l1_mat_cache: dict = {}
        self._warned_no_spatial_precond = False


        self.iter_init = self._normalize_iter_init(iter_init)

        # The native test divides by the lumped control mass.
        control_lump = as_vector(pde.control_lump_concat)
        if not np.all(np.isfinite(control_lump)) or np.any(control_lump <= 0.0):
            raise ValueError(
                "pde.control_lump_concat must be finite and strictly "
                "positive.")

        # The defaults depend on the iterate; solve() builds them.
        self._control_precond_apply: Optional[Callable] = control_precond
        self._state_precond_apply: Optional[Callable] = state_precond
        self._schur_precond_apply: Optional[Callable] = schur_precond
        self._control_precond_source = "user" if control_precond is not None else None
        self._state_precond_source = "user" if state_precond is not None else None
        self._schur_precond_source = "user" if schur_precond is not None else None
        self._curvature_sources: Optional[dict] = None
        self._preconds_built = False

        # One-slot caches keyed by iterate identity, holding a strong reference
        # so a reused id cannot serve stale data: (r_y, r_u) from the KKT test
        # feed the next step, the dual step's r_p feeds the KKT test, and the
        # Jacobians serve the preconditioner builds.
        self._jac_cache: Optional[tuple] = None
        self._grad_cache: Optional[tuple] = None
        self._resid_cache: Optional[tuple] = None

        self.converged: Optional[bool] = None
        self.stop_reason: Optional[str] = None
        self.last_iter: Optional[int] = None
        self.num_iters: int = 0
        self.iter: NDArray = self.iter_init.copy()
        self.last_kkt = None
        self.relative_residual: Optional[float] = None
        self.metrics: dict[str, float] = {}

        if kkt_residual_mode not in ("native", "hilbert", "linear"):
            raise ValueError(
                f"kkt_residual_mode must be 'native' or 'hilbert'; "
                f"got {kkt_residual_mode!r}."
            )
        if kkt_residual_mode == "linear":
            raise ValueError(
                "kkt_residual_mode='linear' is for linear PDEs only; use "
                "'hilbert' or 'native'."
            )
        self.kkt_residual_mode = kkt_residual_mode
        self.complementarity_scale = float(complementarity_scale)
        if self.complementarity_scale <= 0.0:
            raise ValueError(
                "complementarity_scale must be positive; got "
                f"{complementarity_scale!r}.")
        self._hilbert_criterion: Optional[KKTStopCrit] = (
            make_kkt_criterion(
                "hilbert",
                problem,
                inner_product=inner_product,
                complementarity_scale=complementarity_scale,
                callbacks=self._callbacks, owner=self,
            )
            if kkt_residual_mode == "hilbert"
            else None
        )

    # ------------------------------------------------------------------
    # Stop-criterion validation
    # ------------------------------------------------------------------
    @classmethod
    def _normalize_stop_criterion(cls, value: str) -> str:
        """Return ``stop_criterion`` validated and lower-cased."""
        if not isinstance(value, str) or value.lower() not in cls._VALID_STOP_CRITERIA:
            raise ValueError(
                f"stop_criterion must be one of {cls._VALID_STOP_CRITERIA}; "
                f"got {value!r}."
            )
        return value.lower()

    # ------------------------------------------------------------------
    # Iterate slicing and initial iterate
    # ------------------------------------------------------------------
    def _slice_solution(
        self, w: NDArray
    ) -> tuple[NDArray, NDArray, NDArray]:
        """Return the blocks ``(y, u, p)`` of a flat iterate."""
        v = as_vector(w)
        if v.shape[0] != self._iter_size:
            raise ValueError(
                f"iterate length must be {self._iter_size}; got {v.shape[0]}."
            )
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        return v[:N_y], v[N_y:N_y + N_u], v[N_y + N_u:]

    def _normalize_iter_init(
        self, iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]]
    ) -> NDArray:
        """Return the initial iterate as a flat vector (zeros for ``None``)."""
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        if iter_init is None:
            return np.zeros(self._iter_size, dtype=np.float64)
        if isinstance(iter_init, Mapping):
            allowed = {"y", "u", "p"}
            extra = set(iter_init.keys()) - allowed
            if extra:
                raise ValueError(
                    f"iter_init dict has unknown keys {sorted(extra)}; "
                    f"accepted keys are {sorted(allowed)}."
                )
            y = as_vector(iter_init["y"]) if "y" in iter_init else np.zeros(N_y)
            u = as_vector(iter_init["u"]) if "u" in iter_init else np.zeros(N_u)
            p = as_vector(iter_init["p"]) if "p" in iter_init else np.zeros(N_y)
            if y.shape[0] != N_y:
                raise ValueError(
                    f"iter_init['y'] must have length {N_y}; got {y.shape[0]}."
                )
            if u.shape[0] != N_u:
                raise ValueError(
                    f"iter_init['u'] must have length {N_u}; got {u.shape[0]}."
                )
            if p.shape[0] != N_y:
                raise ValueError(
                    f"iter_init['p'] must have length {N_y}; got {p.shape[0]}."
                )
            return np.concatenate([y, u, p]).astype(np.float64, copy=False)
        arr = as_vector(iter_init).copy()
        if arr.shape[0] != self._iter_size:
            raise ValueError(
                f"iter_init array length must be 2*N_y + N_u = "
                f"{self._iter_size}; got {arr.shape[0]}."
            )
        return arr.astype(np.float64, copy=False)

    # ------------------------------------------------------------------
    # Jacobians and residuals, cached on iterate identity
    # ------------------------------------------------------------------
    def _jacobians(self, y: NDArray, u: NDArray, w_ref: Optional[NDArray]):
        """Return ``(E_y, E_u_blocks, E_u_stacked)`` at ``(y, u)``, cached on ``w_ref``.

        Used only by the preconditioner builds.
        """
        if (self._jac_cache is not None and w_ref is not None
                and self._jac_cache[0] is w_ref):
            return self._jac_cache[1], self._jac_cache[2], self._jac_cache[3]
        pde = self.problem.pde
        E_y = scipy.sparse.csr_matrix(pde.jac_state(y, u))
        E_u_blocks = [scipy.sparse.csr_matrix(B) for B in pde.jac_control(y, u)]
        E_u = (E_u_blocks[0] if len(E_u_blocks) == 1
               else scipy.sparse.hstack(E_u_blocks, format="csr"))
        if w_ref is not None:
            self._jac_cache = (w_ref, E_y, E_u_blocks, E_u)
        return E_y, E_u_blocks, E_u

    def _eval_pde_residual(self, y: NDArray, u: NDArray) -> NDArray:
        """Return ``E(y, u)``."""
        return as_vector(self.problem.pde.residual(y, u))

    # ------------------------------------------------------------------
    # KKT residual blocks
    # ------------------------------------------------------------------
    def _control_residual(
        self, y: NDArray, u: NDArray, p: NDArray
    ) -> NDArray:
        """Return ``J_u + E_u^T p``."""
        return (
            as_vector(self.problem.obj.obj_grad_control(y, u))
            + as_vector(self.problem.pde.apply_jac_control_T(y, u, p))
        )

    def _state_residual(
        self, y: NDArray, u: NDArray, p: NDArray
    ) -> NDArray:
        """Return ``J_y + E_y^T p``."""
        return (
            as_vector(self.problem.obj.obj_grad_state(y, u))
            + as_vector(self.problem.pde.apply_jac_state_T(y, u, p))
        )

    def _residuals_yu(
        self, y: NDArray, u: NDArray, p: NDArray, w_ref: Optional[NDArray]
    ) -> tuple[NDArray, NDArray]:
        """Return ``(r_y, r_u)`` at ``(y, u, p)``, cached on ``w_ref``.

        Callers must not mutate the returned vectors.
        """
        if (self._grad_cache is not None and w_ref is not None
                and self._grad_cache[0] is w_ref):
            return self._grad_cache[1], self._grad_cache[2]
        r_y = self._state_residual(y, u, p)
        r_u = self._control_residual(y, u, p)
        if w_ref is not None:
            self._grad_cache = (w_ref, r_y, r_u)
        return r_y, r_u

    # ------------------------------------------------------------------
    # Relaxation steps
    # ------------------------------------------------------------------
    def _step_control(self, u: NDArray, r_u: NDArray) -> NDArray:
        """Return the clipped control update."""
        u_new = u - self.control_step_size * self._control_precond_apply(r_u)
        if self.problem.control_constraint is not None:
            lb = np.asarray(
                self.problem.control_constraint.lower_bound
            ).reshape(-1)
            ub = np.asarray(
                self.problem.control_constraint.upper_bound
            ).reshape(-1)
            u_new = np.clip(u_new, lb, ub)
        return u_new

    def _step_state(self, y: NDArray, r_y: NDArray) -> NDArray:
        """Return the state update."""
        return y - self.state_step_size * self._state_precond_apply(r_y)

    def _step_adjoint(
        self, y_new: NDArray, u_new: NDArray, p: NDArray
    ) -> tuple[NDArray, NDArray]:
        """Return the dual update and ``E(y_new, u_new)``."""
        r_p = self._eval_pde_residual(y_new, u_new)
        return p + self.adjoint_step_size * self._schur_precond_apply(r_p), r_p

    # ------------------------------------------------------------------
    # One sweep
    # ------------------------------------------------------------------
    def step(self, w_prev: NDArray) -> NDArray:
        """Return the iterate after one sweep from ``w_prev``."""
        if not self._preconds_built:
            # Standalone use: build the defaults at this iterate.
            self._ensure_preconditioners(w_prev)
        y, u, p = self._slice_solution(w_prev)
        # Both primal updates read the old iterate; inside solve() the
        # residuals are the cached ones of the preceding KKT test.
        r_y, r_u = self._residuals_yu(y, u, p, w_prev)
        u_new = self._step_control(u, r_u)
        y_new = self._step_state(y, r_y)
        p_new, r_p_new = self._step_adjoint(y_new, u_new, p)
        w_next = np.concatenate([y_new, u_new, p_new])
        # r_p is p-independent, so the value at (y_new, u_new) is exactly the
        # feasibility block of the KKT test at w_next.
        self._resid_cache = (w_next, r_p_new)
        return w_next

    # ------------------------------------------------------------------
    # Preconditioners, built at a linearization point
    # ------------------------------------------------------------------
    def _ensure_preconditioners(self, w: NDArray) -> None:
        """Build the preconditioners at ``w`` unless they are built."""
        if self._preconds_built:
            return
        y, u, p = self._slice_solution(w)
        self._build_preconditioners(y, u, p, w_ref=w)

    def _build_preconditioners(
        self, y: NDArray, u: NDArray, p: NDArray,
        w_ref: Optional[NDArray] = None,
    ) -> None:
        """Build the three preconditioner applies at ``(y, u, p)``.

        User callables are kept as given; every default slot is rebuilt.
        """
        block11 = None
        schur_closure = None
        if not self._user_provided_all_precond:
            try:
                block11 = self._build_block11(y, u, p)
                if self._user_schur_precond is None:
                    schur_closure = self._build_default_schur(
                        y, u, block11, w_ref)
            except Exception as exc:
                raise RuntimeError(
                    "InexactUzawaNonlinear: building the default "
                    "preconditioners at the linearization point failed; try "
                    "init_state_solve=True, a better iter_init or user "
                    "preconditioners."
                ) from exc

        if self._user_control_precond is not None:
            self._control_precond_apply = self._user_control_precond
            self._control_precond_source = "user"
        else:
            inv_absA_uu = 1.0 / block11.absA_uu
            self._control_precond_apply = (
                lambda r, inv=inv_absA_uu: as_vector(r) * inv)
            self._control_precond_source = "block11-lump"

        if self._user_state_precond is not None:
            self._state_precond_apply = self._user_state_precond
            self._state_precond_source = "user"
        else:
            inv_absA_yy = 1.0 / block11.absA_yy
            self._state_precond_apply = (
                lambda r, inv=inv_absA_yy: as_vector(r) * inv)
            self._state_precond_source = "block11-lump"

        if self._user_schur_precond is not None:
            self._schur_precond_apply = self._user_schur_precond
            self._schur_precond_source = "user"
        else:
            self._schur_precond_apply = (
                lambda r, closure=schur_closure: closure(r, None))
            self._schur_precond_source = "matched-schur"

        self._preconds_built = True

    def _maybe_refresh_preconditioners(self, k: int, w: NDArray) -> None:
        """Rebuild the preconditioners at ``w`` when sweep ``k`` is a refresh."""
        if self.precond_refresh_period is None:
            return
        if k > 0 and k % self.precond_refresh_period == 0:
            y, u, p = self._slice_solution(w)
            self._build_preconditioners(y, u, p, w_ref=w)

    # ------------------------------------------------------------------
    # Default curvature surrogate and matched Schur
    # ------------------------------------------------------------------
    @staticmethod
    def _safe_diag(mat) -> NDArray:
        """Return the diagonal of a sparse or dense block as a vector."""
        return np.asarray(scipy.sparse.csr_matrix(mat).diagonal()).reshape(-1)

    @staticmethod
    def _objective_lump(fn, y, u, expected_len: int, name: str) -> Optional[NDArray]:
        """Return the value of an objective lump callback, or None without one."""
        if fn is None:
            return None
        vec = as_vector(fn(y, u))
        if vec.shape[0] != expected_len:
            raise ValueError(
                f"{name} must have length {expected_len}; got {vec.shape[0]}.")
        return vec

    def _build_block11(self, y: NDArray, u: NDArray, p: NDArray):
        """Return the floored ``|A|`` surrogate of the curvature at ``(y, u, p)``.

        Each signed diagonal sums an objective and a PDE term; each term is
        its lump (``obj_hess_*_lump``, ``pde.lagrangian_hess_lumps``) when one
        exists and the diagonal of its assembled block otherwise, and a
        missing PDE Hessian contributes zero.  The cross term enters only with
        ``offdiag_condensation`` for a single control block of length ``N_y``;
        its objective part is always ``diag(J_yu)``, as there is no ``yu`` lump.
        """
        pde = self.problem.pde
        obj = self.problem.obj
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        sources: dict = {}

        h_yy_lump, h_yu_lump, h_uu_lump = pde.lagrangian_hess_lumps(y, u, p)

        def obj_curv(lump_fn, hess_fn, expected_len, lump_name, key):
            vec = self._objective_lump(lump_fn, y, u, expected_len, lump_name)
            if vec is not None:
                sources[key] = "lump"
                return vec
            sources[key] = "diag"
            return self._safe_diag(hess_fn(y, u))

        def pde_curv(lump_vec, hess_fn, key):
            if lump_vec is not None:
                sources[key] = "lump"
                return as_vector(lump_vec)
            if hess_fn is None:
                sources[key] = "none"
                return 0.0
            sources[key] = "diag"
            return self._safe_diag(hess_fn(y, u, p))

        A_yy_diag = (
            obj_curv(obj.obj_hess_state_state_lump, obj.obj_hess_state_state,
                     N_y, "obj_hess_state_state_lump", "obj_yy")
            + pde_curv(h_yy_lump, pde.hess_state_state_fn, "pde_yy"))
        A_uu_diag = (
            obj_curv(obj.obj_hess_control_control_lump,
                     obj.obj_hess_control_control,
                     N_u, "obj_hess_control_control_lump", "obj_uu")
            + pde_curv(h_uu_lump, pde.hess_control_control_fn, "pde_uu"))

        aligned = (len(self.control_block_sizes) == 1
                   and self.control_block_sizes[0] == N_y)
        if aligned and self.offdiag_condensation:
            sources["obj_yu"] = "diag"
            A_yu_diag = (
                self._safe_diag(obj.obj_hess_state_control(y, u))
                + pde_curv(h_yu_lump, pde.hess_state_control_fn, "pde_yu"))
        else:
            A_yu_diag = None

        self._curvature_sources = sources
        return build_block11_floored_surrogate(
            A_yy_diag=A_yy_diag,
            A_uu_diag=A_uu_diag,
            A_yu_diag=A_yu_diag,
            floor_eps=self.curvature_floor_eps,
        )

    def _build_default_schur(
        self, y: NDArray, u: NDArray, block11,
        w_ref: Optional[NDArray] = None,
    ) -> Callable[[NDArray, Optional[NDArray]], NDArray]:
        """Return the matched-Schur closure for ``Q_B^{-1}`` at ``(y, u)``.

        The active set is empty, so ``A_yu`` is condensed on every row and the
        closure maps length-``N_y`` residuals to length-``N_y`` corrections.
        """
        if self.l1_mat_precond is None and not self._warned_no_spatial_precond:
            self._warned_no_spatial_precond = True
            warnings.warn(
                "InexactUzawaNonlinear: pde.linearized_state_precond is not "
                "wired, so every Q_B build LU-factors its spatial factor; wire "
                "it, and pde.adjoint_precond for a nonsymmetric E_y.",
                UserWarning,
                stacklevel=4,
            )
        E_y, E_u_blocks, E_u = self._jacobians(y, u, w_ref)
        N_u = self.num_control_dof
        return build_matched_schur(
            absA_yy=block11.absA_yy,
            absA_uu=block11.absA_uu,
            absA_yu=block11.absA_yu,
            e_y=E_y,
            e_u_blocks=E_u_blocks,
            e_u_stacked=E_u,
            num_state_dof=self.num_state_dof,
            num_control_dof=N_u,
            control_block_sizes=self.control_block_sizes,
            control_block_starts=self.problem.pde.control_block_starts,
            is_active=np.zeros(N_u, dtype=np.float64),
            where_active=np.zeros(0, dtype=int),
            l1_mat_precond=self.l1_mat_precond,
            adjoint_precond=self.l1_mat_precond_T,
            l1_mat_cache=self.l1_mat_cache,
        )

    # ------------------------------------------------------------------
    # Convergence criteria
    # ------------------------------------------------------------------
    def _compute_kkt_residual(self, w: NDArray) -> float:
        """Return the ``L^inf`` norm of the bound-clamped KKT residual at ``w``."""
        y, u, p = self._slice_solution(w)
        r_y, r_u = self._residuals_yu(y, u, p, None)
        r_u = r_u.copy()   # clamped in place below
        r_p = self._eval_pde_residual(y, u)
        if self.problem.control_constraint is not None:
            lb = np.asarray(
                self.problem.control_constraint.lower_bound
            ).reshape(-1)
            ub = np.asarray(
                self.problem.control_constraint.upper_bound
            ).reshape(-1)
            at_lower = np.abs(u - lb) < 1e-12
            at_upper = np.abs(u - ub) < 1e-12
            r_u[at_lower] = np.minimum(r_u[at_lower], 0.0)
            r_u[at_upper] = np.maximum(r_u[at_upper], 0.0)
        return float(
            np.linalg.norm(np.concatenate([r_y, r_u, r_p]), ord=np.inf)
        )

    def _native_kkt(
        self, w: NDArray, rtol: float, atol: float
    ) -> tuple[bool, float, tuple[float, float, float], float]:
        '''Return ``(converged, max_norm, (n_y, n_u, n_p), max_relative)``.

        Evaluates the native test of the module docstring from the residuals
        cached at ``w``; ``max_relative`` is the largest ``||r_i||_inf / Ref_i``.
        A pure query: :meth:`solve` assigns :attr:`relative_residual`.
        '''
        y, u, p = self._slice_solution(w)
        r_y, r_u_raw = self._residuals_yu(y, u, p, w)
        if self._resid_cache is not None and self._resid_cache[0] is w:
            r_p = self._resid_cache[1]
        else:
            r_p = self._eval_pde_residual(y, u)
        r_u = r_u_raw.copy()
        if self.problem.control_constraint is not None:
            lb = as_vector(self.problem.control_constraint.lower_bound)
            ub = as_vector(self.problem.control_constraint.upper_bound)
            at_lower = np.abs(u - lb) < 1e-12
            at_upper = np.abs(u - ub) < 1e-12
            r_u[at_lower] = np.minimum(r_u[at_lower], 0.0)
            r_u[at_upper] = np.maximum(r_u[at_upper], 0.0)

        n_y = float(np.linalg.norm(r_y, ord=np.inf))
        n_u = float(np.linalg.norm(r_u, ord=np.inf))
        n_p = float(np.linalg.norm(r_p, ord=np.inf))

        ref_y = float(np.linalg.norm(p, ord=1)) / p.shape[0]
        ref_p = 1.0
        control_lump = as_vector(self.problem.pde.control_lump_concat)
        mu = -r_u_raw / control_lump
        target = u + mu / self.complementarity_scale
        ref_u = (
            float(np.linalg.norm(u, ord=1)) + float(np.linalg.norm(target, ord=1))
        ) / (2 * u.shape[0])
        max_relative = max(
            relative_quantity(n_y, ref_y),
            relative_quantity(n_u, ref_u),
            relative_quantity(n_p, ref_p),
        )

        converged = (
            is_converged(n_y, ref_y, rtol, atol)
            and is_converged(n_u, ref_u, rtol, atol)
            and is_converged(n_p, ref_p, rtol, atol)
        )
        return converged, max(n_y, n_u, n_p), (n_y, n_u, n_p), max_relative

    def _compute_iterate_change(
        self, w_new: NDArray, w_old: NDArray
    ) -> list[tuple[float, float]]:
        """Return ``(||b_new - b_old||_2, ||b_new||_2)`` per block of ``(y, u, p)``."""
        new_blocks = self._slice_solution(w_new)
        old_blocks = self._slice_solution(w_old)
        return [
            (float(np.linalg.norm(a - b)), float(np.linalg.norm(a)))
            for a, b in zip(new_blocks, old_blocks)
        ]

    @staticmethod
    def _max_relative_change(
        iter_blocks: list[tuple[float, float]]
    ) -> float:
        """Return the largest relative block change."""
        return max(
            diff / ref if ref > 0.0 else diff for diff, ref in iter_blocks
        )

    def _is_converged(
        self,
        iter_blocks: list[tuple[float, float]],
        kkt_ok: bool,
    ) -> bool:
        """Return the ``stop_criterion`` decision given the KKT verdict ``kkt_ok``."""
        iter_ok = all(
            is_converged(diff, ref, self.rtol, self.atol)
            for diff, ref in iter_blocks
        )
        if self.stop_criterion == "kkt":
            return kkt_ok
        if self.stop_criterion == "iterate":
            return iter_ok
        return kkt_ok or iter_ok

    # ------------------------------------------------------------------
    # Solve loop
    # ------------------------------------------------------------------
    def solve(self) -> NDArray:
        """Run the sweeps from ``iter_init`` and return the final ``[y, u, p]``."""
        self._callbacks.solve_begin(self)
        iter_current = self.iter_init.copy()
        N_y = self.num_state_dof

        if self.init_state_solve:
            y0, u0, _ = self._slice_solution(iter_current)
            if self.verbose:
                print("  [InUzawaNL] seeding y via nonlinear state_solve(u0) ...",
                      flush=True)
            y0 = self.problem.pde.state_solve(u0, y0=y0)
            iter_current[:N_y] = y0

        # Linearize at this solve's initial iterate, on every call.
        y0, u0, p0 = self._slice_solution(iter_current)
        self._build_preconditioners(y0, u0, p0, w_ref=iter_current)

        iter_next = iter_current.copy()
        converged = False
        stopped = False
        for k in range(self.max_iter):
            self._maybe_refresh_preconditioners(k, iter_current)
            iter_next = self.step(iter_current)
            iter_blocks = self._compute_iterate_change(iter_next, iter_current)
            iter_diff = self._max_relative_change(iter_blocks)
            y, u, p = self._slice_solution(iter_next)
            if self._hilbert_criterion is not None:
                res = self._hilbert_criterion.evaluate(
                    y, u, p, self.rtol, self.atol
                )
                kkt_res = res.residual
                kkt_ok = res.converged
                kkt_relative = float(res.relative_residual)
                self.last_kkt = res
                kkt_blocks = (
                    float(res.r_y_norm),
                    float(res.r_c_norm),
                    float(res.r_p_norm),
                )
            else:
                kkt_ok, kkt_res, kkt_blocks, kkt_relative = self._native_kkt(
                    iter_next, self.rtol, self.atol
                )
                self.last_kkt = (kkt_ok, kkt_res, kkt_blocks)
            if self.stop_criterion == "kkt":
                relative_residual = kkt_relative
            elif self.stop_criterion == "iterate":
                relative_residual = iter_diff
            else:
                relative_residual = min(kkt_relative, iter_diff)
            self.relative_residual = float(relative_residual)
            self.metrics = {
                "iterate_relative": float(iter_diff),
                "kkt_relative": float(kkt_relative),
                "kkt_residual": float(kkt_res),
                "kkt_res_y": float(kkt_blocks[0]),
                "kkt_res_u": float(kkt_blocks[1]),
                "kkt_res_p": float(kkt_blocks[2]),
            }
            if self.verbose:
                bounds_str = (
                    f"  u∈[{u.min():.4f},{u.max():.4f}]"
                    if self.problem.control_constraint is not None
                    else ""
                )
                print(
                    f"  [InUzawaNL it {k:02d}]  "
                    f"||Δ||={iter_diff:.3e}  "
                    f"||KKT||={kkt_res:.3e}  "
                    f"||y||={np.linalg.norm(y):.3e}  "
                    f"||u||={np.linalg.norm(u):.3e}  "
                    f"||p||={np.linalg.norm(p):.3e}"
                    + bounds_str
                )
            self.last_iter = k
            converged = self._is_converged(iter_blocks, kkt_ok)
            stopped = self._callbacks.iteration(self, k + 1, iter_next)
            if converged or stopped:
                break
            iter_current = iter_next
        self.converged = converged
        self.stop_reason = ("converged" if converged
                            else "callback" if stopped else "max_iter")
        self.num_iters = 0 if self.last_iter is None else self.last_iter + 1
        self.iter = iter_next.copy()

        if self.stop_reason == "max_iter" and self._user_provided_any_precond:
            warnings.warn(
                "InexactUzawaNonlinear: no convergence within max_iter; check "
                "that the user preconditioners dominate the primal curvature "
                "(W, D) and the Schur complement (Q_B).",
                UserWarning,
                stacklevel=2,
            )
        self._callbacks.solve_end(self)
        return iter_next
