"""Semismooth Newton solver for one Lavrentiev-regularized subproblem.

At a fixed ``eps > 0``, :class:`LavrentievSSN` solves

    (P_eps)   min J(y, u)   s.t.  E(y, u) = 0,   y_a <= y + eps*u <= y_b,

the state box ``y_a <= y <= y_b`` replaced by a mixed control--state constraint
whose multiplier is an ``L^2`` function rather than a measure.  ``E`` is the
affine ``K y - sum_k M_k u_k - f`` of a ``PDELinear`` or the general
residual of a ``PDENonlinear``, which must also provide
``pde.lagrangian_hess_blocks``.

With ``W`` a positive diagonal state metric (``penalty_weights``),
``q = y + eps*u`` and a signed multiplier ``sigma = mu_b - mu_a``, the
Lagrangian is ``L = J + <p, E> + <W sigma, q>`` and the KKT system is

    r_p := E(y, u)                              = 0     (state)
    r_y := J_y + E_y^T p + W sigma               = 0     (adjoint)
    r_u := J_u + E_u^T p + eps * W sigma         = 0     (control)
    r_c := q - P_[y_a,y_b]( q + sigma/rho )      = 0     (complementarity)

for any ``rho = prox_param > 0``.  A state DOF is lower-active where
``sigma + rho (q - y_a) < 0`` and upper-active where ``sigma + rho (q - y_b) > 0``,
which stays NaN-free for infinite and coincident bounds.  One undamped Newton
step solves for ``[dy, du, dp, dsigma_A]``::

    [ A_yy      A_yu     E_y^T    W_A^T    ] [dy      ]   [ -r_y ]
    [ A_yu^T    A_uu     E_u^T   eps*W_A^T ] [du      ] = [ -r_u ]
    [ E_y       E_u       0        0       ] [dp      ]   [ -r_p ]
    [ W_A     eps*W_A     0        0       ] [dsigma_A]   [  b_A ]

with ``A_** = J_** + H_**(p)`` the Lagrangian Hessian blocks (``H = 0`` for a
linear PDE), ``W_A = D_A P_A`` the active rows of ``W`` and
``b_A = D_A (bound - q)_A``; inactive multipliers are set to zero.  Because ``W``
is diagonal the matrix is symmetric whenever ``A_yy`` and ``A_uu`` are, so
``linear_solver="auto"`` resolves to MINRES, preconditioned through
:func:`.precond.build_mixed_schur_precond`.

The problem must carry a state box, no control box, and exactly one control
block with ``num_control_dof == num_state_dof``.  The returned state violates the
true box by ``O(eps)``.  As ``eps -> 0`` the Schur factor carries an active-set
state shift of order ``1/eps^2``, so the spatial preconditioner limits how small
``eps`` can go.  Too small a ``prox_param`` lets ``sigma`` alone decide the trial
set, so ``r_c`` sits at the box width; too large a one makes ``r_c = O(sigma/rho)``
and the complementarity test vacuous.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Optional, Union

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
from numpy.typing import NDArray

from ...linalg.fem_hilbert_translater import FEMSpaceHilbertOp
from ...linalg.minres import MINRES
from ...problems.discrete import OCProblem
from ...problems.pde.linear import PDELinear
from ...problems.pde.nonlinear import PDENonlinear
from ...utils.stopping import (
    is_converged,
    relative_quantity,
    stopping_target,
)
from ...utils.validation import nonnegative_finite, positive_finite
from ...utils.vector import as_vector
from ..base import Solver
from ..callback import Callback, CallbackList
from ..ssn_nonlinear._block11 import build_block11_floored_surrogate
from .precond import build_mixed_schur_precond


__all__ = ["LavrentievSSN", "default_gmres_sigma"]

#: Bounds and slope of the ``eps``-scaled inner forcing term.
_SIGMA_CAP = 1e-6
_SIGMA_FLOOR = 1e-10
_SIGMA_SLOPE = 1e-5


def default_gmres_sigma(eps: float) -> float:
    """Return the inner forcing term ``clip(1e-5 * eps, 1e-10, 1e-6)``.

    The active row ``dy_A + eps*du_A`` amplifies the multiplier component of the
    Newton step as ``eps`` falls, so a fixed relative inner tolerance leaves an
    error in ``sigma`` comparable to ``sigma`` and the next active set is decided
    on noise.
    """
    return min(_SIGMA_CAP, max(_SIGMA_FLOOR, _SIGMA_SLOPE * float(eps)))


def _as_csr(mat) -> scipy.sparse.csr_matrix:
    """Return ``mat`` as CSR, without a copy when it already is."""
    if scipy.sparse.issparse(mat) and mat.format == "csr":
        return mat
    return scipy.sparse.csr_matrix(mat)


class LavrentievSSN(Solver):
    """Semismooth Newton solver for the Lavrentiev subproblem at a fixed ``eps``.

    :meth:`solve` returns ``[y | u | p | sigma]`` (length ``3*N_y + N_u``) with
    ``sigma`` the signed state multiplier in primal form (covector ``W sigma``),
    and sets ``converged``, ``num_iters``, the final ``active_set`` and
    ``stop_reason`` (``"converged"``, ``"max_iter"`` or ``"callback"``).  Every
    :meth:`solve` starts from ``iter_init``.  A failed MINRES check under
    ``linear_solver="auto"`` switches to GMRES for the rest of the solve.

    Parameters
    ----------
    problem : OCProblem
        Problem with a linear or nonlinear PDE, a state box, no control box and
        one control block aligned with the state.
    eps : float
        Parameter of the mixed constraint ``y_a <= y + eps*u <= y_b``.
    prox_param : float
        ``rho > 0`` of the active-set test and of ``r_c``; it leaves the root
        unchanged but decides the active-set path.
    iter_init : NDArray | dict, optional
        Initial ``[y, u, p, sigma]``, or a dict with any of ``y, u, p, sigma``
        (missing blocks zero).  Zeros by default.
    max_iter : int
        Maximum number of Newton steps.
    rtol : float
        Relative tolerance of the test ``residual <= max(rtol * ref, atol)``.
    atol : float
        Absolute floor of that test.
    gmres_sigma : float, optional
        Relative tolerance of the inner Krylov solve; ``None`` schedules it with
        ``eps`` by :func:`default_gmres_sigma`.
    linear_solver : {"auto", "minres", "gmres", "direct"}
        Inner solver.  ``"auto"`` picks MINRES and switches to GMRES when a
        ``minres_check_level`` check fails; ``"direct"`` is a sparse LU of the
        Newton matrix every step.
    linear_max_iter : int
        Iteration cap of the inner Krylov solve.
    minres_check_level : {0, 1, 2}
        MINRES checks: ``0`` none; ``1`` a symmetry check of ``A_yy`` and
        ``A_uu`` every step and an SPD probe of the preconditioner at the first
        step; ``2`` both every step.  A failed check raises under ``"minres"``.
    newton_precond : callable, optional
        Preconditioner ``(r, iter) -> z`` replacing the default; it must be SPD
        under MINRES.
    kkt_residual_mode : {"native", "hilbert"}
        Stopping test: the ``L^inf`` per-block test of :meth:`_native_stop` or
        the function-space test of :meth:`_hilbert_stop`.
    penalty_weights : "state_lump" | NDArray
        Diagonal state metric ``W``; ``"state_lump"`` reads
        ``pde.state_lump_diag``.  A space-time problem must pass
        ``layout.tau * pde.state_lump_diag`` (the lowered lump omits ``tau``).
    curvature_floor_eps : float
        Relative floor of the ``|A|`` curvature surrogate of the preconditioner.
    init_state_solve : bool
        Seed ``y`` by solving the state equation at the initial ``u``.
    verbose : bool
        Per-iteration printing.
    schur_factor_form : {"shifted", "scaled"}
        Factor handed to the spatial preconditioner by the matched Schur.
    callbacks : iterable of Callback
        Observers of the run (:mod:`ocpde.solvers.callback`).
        ``on_iteration`` gets ``[y, u, p, sigma]`` after Newton step ``k``;
        ``relative_residual``, ``metrics`` and ``last_kkt`` hold its stopping
        test and ``last_linear_iters`` its Krylov iterations (0 under
        ``"direct"``).
    """

    def __init__(
        self,
        problem: OCProblem,
        eps: float,
        prox_param: float = 1.0,
        iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]] = None,
        max_iter: int = 50,
        rtol: float = 1e-6,
        atol: float = 0.0,
        gmres_sigma: Optional[float] = None,
        linear_solver: str = "auto",
        linear_max_iter: int = 1000,
        minres_check_level: int = 1,
        newton_precond: Optional[Callable[[NDArray, NDArray], NDArray]] = None,
        kkt_residual_mode: str = "native",
        penalty_weights: Union[str, NDArray] = "state_lump",
        curvature_floor_eps: float = 1e-8,
        init_state_solve: bool = False,
        verbose: bool = True,
        schur_factor_form: str = "shifted",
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
        validate_lavrentiev_problem(problem, "LavrentievSSN")

        self.problem = problem
        self._callbacks = CallbackList(callbacks)
        self.eps = positive_finite(eps, "eps")
        self.prox_param = positive_finite(prox_param, "prox_param")
        self.max_iter = int(max_iter)
        self.rtol = nonnegative_finite(rtol, "rtol")
        self.atol = nonnegative_finite(atol, "atol")
        self.gmres_sigma = (
            default_gmres_sigma(self.eps) if gmres_sigma is None
            else positive_finite(gmres_sigma, "gmres_sigma")
        )
        self.linear_max_iter = int(linear_max_iter)
        self.minres_check_level = int(minres_check_level)
        if self.minres_check_level not in (0, 1, 2):
            raise ValueError(
                "minres_check_level must be 0, 1 or 2; got "
                f"{minres_check_level!r}."
            )
        self.curvature_floor_eps = nonnegative_finite(
            curvature_floor_eps, "curvature_floor_eps"
        )
        self.init_state_solve = bool(init_state_solve)
        self.verbose = bool(verbose)
        if schur_factor_form not in ("scaled", "shifted"):
            raise ValueError(
                f"schur_factor_form must be 'scaled' or 'shifted'; got "
                f"{schur_factor_form!r}."
            )
        self.schur_factor_form = schur_factor_form

        self.num_state_dof = int(pde.num_state_dof)
        self.num_control_dof = int(pde.num_control_dof)
        self.control_block_sizes = pde.control_block_sizes
        self._iter_size = 3 * self.num_state_dof + self.num_control_dof

        self.penalty_weights = self._resolve_penalty_weights(
            penalty_weights, pde
        )
        state_constraint = problem.state_constraint
        assert state_constraint is not None
        # +-inf bounds stay in: every use is inf-safe arithmetic or np.clip.
        self._lb = as_vector(state_constraint.lower_bound)
        self._ub = as_vector(state_constraint.upper_bound)

        self._linear_solver_request = linear_solver
        self.linear_solver = self._resolve_linear_solver(linear_solver)
        self._first_minres_step = True

        self.iter_init = self._normalize_iter_init(iter_init)
        self.iter = self.iter_init.copy()

        # Constant Jacobians of the affine PDE (rebuilt per step otherwise).
        if self._nonlinear:
            self._const_e_y = None
            self._const_e_u_blocks = None
        else:
            self._const_e_y = _as_csr(pde.lhs_mat)
            self._const_e_u_blocks = [
                (-_as_csr(M_k)).tocsr() for M_k in pde.control_ops
            ]

        # Per-step caches populated by _assemble_newton_system.
        self.mat_b = None
        self.mat_j = None
        self.mat_a_solver: Optional[Callable[[NDArray], NDArray]] = None
        self._block11 = None
        self._E_y = None
        self._E_u_blocks = None
        self._E_u = None
        self._A_yy = None
        self._A_uu = None
        self.schur_system_precond: Optional[Callable] = None

        # Populated by solve().
        self.converged = False
        self.stop_reason: Optional[str] = None
        self.num_iters = 0
        self.last_kkt: Any = None
        self.last_linear_iters = 0
        self.relative_residual: Optional[float] = None
        self.metrics: dict[str, float] = {}
        self.active_set: NDArray = np.zeros(0, dtype=int)

        self._uses_default_newton_precond = newton_precond is None
        self.newton_system_precond = (
            self._get_default_newton_system_precond()
            if self._uses_default_newton_precond
            else newton_precond
        )
        self.l1_mat_precond = (
            pde.linearized_state_precond if self._nonlinear else pde.precond
        )
        self.l1_mat_cache: dict = {}

        if kkt_residual_mode not in ("native", "hilbert"):
            raise ValueError(
                "kkt_residual_mode must be 'native' or 'hilbert'; got "
                f"{kkt_residual_mode!r}."
            )
        self.kkt_residual_mode = kkt_residual_mode
        self._control_space: Optional[FEMSpaceHilbertOp] = (
            FEMSpaceHilbertOp.from_spec("mass", pde)
            if kkt_residual_mode == "hilbert"
            else None
        )

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_penalty_weights(
        value: Union[str, NDArray], pde: Any
    ) -> NDArray:
        """Return the validated diagonal state metric ``W``."""
        if isinstance(value, str):
            if value != "state_lump":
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
        if weights.shape[0] != int(pde.num_state_dof):
            raise ValueError(
                f"penalty_weights length {weights.shape[0]} must equal the "
                f"state dimension {int(pde.num_state_dof)}."
            )
        if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
            raise ValueError(
                "penalty_weights must be finite and strictly positive; use "
                "infinite bounds, not zero weights, to leave a region free."
            )
        return weights

    def _resolve_linear_solver(self, linear_solver: str) -> str:
        """Map ``linear_solver`` to ``"minres"``, ``"gmres"`` or ``"direct"``.

        ``mat_j`` is symmetric whenever ``A_yy`` and ``A_uu`` are (checked per
        step), so ``"auto"`` maps to ``"minres"``.
        """
        if linear_solver not in ("auto", "minres", "gmres", "direct"):
            raise ValueError(
                "linear_solver must be 'auto', 'minres', 'gmres' or "
                f"'direct'; got {linear_solver!r}."
            )
        if linear_solver in ("direct", "gmres"):
            return linear_solver
        return "minres"

    def _normalize_iter_init(
        self, iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]]
    ) -> NDArray:
        """Return the initial iterate as a flat vector (zeros for ``None``)."""
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        if iter_init is None:
            return np.zeros(self._iter_size, dtype=np.float64)
        if isinstance(iter_init, Mapping):
            allowed = {"y", "u", "p", "sigma"}
            extra = set(iter_init) - allowed
            if extra:
                raise ValueError(
                    f"iter_init dict has unknown keys {sorted(extra)}; "
                    f"accepted keys are {sorted(allowed)}."
                )
            parts = []
            for name, length in (
                ("y", N_y), ("u", N_u), ("p", N_y), ("sigma", N_y)
            ):
                vec = (
                    as_vector(iter_init[name]) if name in iter_init
                    else np.zeros(length)
                )
                if vec.shape[0] != length:
                    raise ValueError(
                        f"iter_init['{name}'] must have length {length}; "
                        f"got {vec.shape[0]}."
                    )
                parts.append(vec)
            return np.concatenate(parts).astype(np.float64, copy=False)
        arr = as_vector(iter_init).copy()
        if arr.shape[0] != self._iter_size:
            raise ValueError(
                "iter_init array length must be 3*num_state_dof + "
                f"num_control_dof = {self._iter_size}; got {arr.shape[0]}."
            )
        return arr.astype(np.float64, copy=False)

    # ------------------------------------------------------------------
    # PDE facade
    # ------------------------------------------------------------------
    def _pde_residual(self, y: NDArray, u: NDArray) -> NDArray:
        """Return ``E(y, u)``."""
        pde = self.problem.pde
        if self._nonlinear:
            return as_vector(pde.residual(y, u))
        return (
            np.asarray(pde.lhs_mat @ y).reshape(-1)
            - pde.apply_control(u)
            - pde.rhs_vec
        )

    def _pde_jacobians(self, y: NDArray, u: NDArray):
        """Return ``(E_y, E_u_blocks)``; ``E_u = dE/du`` is ``-M_k`` if affine."""
        pde = self.problem.pde
        if not self._nonlinear:
            return self._const_e_y, self._const_e_u_blocks
        e_y = _as_csr(pde.jac_state(y, u))
        e_u_blocks = [_as_csr(B) for B in pde.jac_control(y, u)]
        return e_y, e_u_blocks

    def _apply_jac_state_T(
        self, y: NDArray, u: NDArray, p: NDArray
    ) -> NDArray:
        """Return ``E_y^T p``."""
        pde = self.problem.pde
        if self._nonlinear:
            return as_vector(pde.apply_jac_state_T(y, u, p))
        return np.asarray(pde.adjoint_lhs_mat @ p).reshape(-1)

    def _apply_jac_control_T(
        self, y: NDArray, u: NDArray, p: NDArray
    ) -> NDArray:
        """Return ``E_u^T p``."""
        pde = self.problem.pde
        if self._nonlinear:
            return as_vector(pde.apply_jac_control_T(y, u, p))
        return -pde.apply_control_T(p)

    def _lagrangian_hess_blocks(self, y, u, p):
        """Return ``(H_yy, H_yu, H_uu)`` of ``<p, E>`` (zero if affine)."""
        if self._nonlinear:
            return self.problem.pde.lagrangian_hess_blocks(y, u, p)
        N_y, N_u = self.num_state_dof, self.num_control_dof
        zero = scipy.sparse.csr_matrix
        return zero((N_y, N_y)), zero((N_y, N_u)), zero((N_u, N_u))

    def _lagrangian_hess_lumps(self, y, u, p):
        """Return the lumped ``(H_yy, H_yu, H_uu)`` (``None`` each if affine)."""
        if self._nonlinear:
            return self.problem.pde.lagrangian_hess_lumps(y, u, p)
        return None, None, None

    def _state_from_control(self, u: NDArray, y0: NDArray) -> NDArray:
        """Return the state of ``u`` (Newton from ``y0`` if nonlinear)."""
        pde = self.problem.pde
        if self._nonlinear:
            return as_vector(pde.state_solve(u, y0=y0))
        return as_vector(pde.solve(u))

    # ------------------------------------------------------------------
    # Slicing, mixed state, active set
    # ------------------------------------------------------------------
    def _slice_solution(
        self, sol: NDArray
    ) -> tuple[NDArray, NDArray, NDArray, NDArray]:
        """Return the blocks ``(y, u, p, sigma)`` of a flat iterate."""
        sol = as_vector(sol)
        if sol.shape[0] != self._iter_size:
            raise ValueError(
                f"solution iterate length must be {self._iter_size}; "
                f"got {sol.shape[0]}."
            )
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        return (
            sol[:N_y],
            sol[N_y:N_y + N_u],
            sol[N_y + N_u:2 * N_y + N_u],
            sol[2 * N_y + N_u:],
        )

    def mixed_state(self, y: NDArray, u: NDArray) -> NDArray:
        """Return the mixed state ``q = y + eps*u``."""
        return as_vector(y) + self.eps * as_vector(u)

    def _get_active_set(
        self, iter: NDArray
    ) -> tuple[NDArray, NDArray, NDArray, NDArray]:
        """Return ``(is_active, where_lower, where_upper, where_active)``."""
        y, u, _, sigma = self._slice_solution(iter)
        q = self.mixed_state(y, u)
        c_a = sigma + self.prox_param * (q - self._lb)
        c_b = sigma + self.prox_param * (q - self._ub)
        is_active = (c_a < 0).astype(int) + (c_b > 0).astype(int)
        return (
            is_active,
            np.where(c_a < 0)[0],
            np.where(c_b > 0)[0],
            np.where(is_active == 1)[0],
        )

    # ------------------------------------------------------------------
    # KKT residual blocks and stopping tests
    # ------------------------------------------------------------------
    def _phi_blocks(self, iter: NDArray):
        """Return ``(y, u, p, sigma, q, q + sigma/rho, r_y, r_u, r_p, r_c)``."""
        y, u, p, sigma = self._slice_solution(iter)
        obj = self.problem.obj
        weighted_sigma = self.penalty_weights * sigma

        r_y = (
            as_vector(obj.obj_grad_state(y, u))
            + self._apply_jac_state_T(y, u, p)
            + weighted_sigma
        )
        r_u = (
            as_vector(obj.obj_grad_control(y, u))
            + self._apply_jac_control_T(y, u, p)
            + self.eps * weighted_sigma
        )
        r_p = self._pde_residual(y, u)
        q = self.mixed_state(y, u)
        pre_prox = q + sigma / self.prox_param
        r_c = q - np.clip(pre_prox, self._lb, self._ub)
        return y, u, p, sigma, q, pre_prox, r_y, r_u, r_p, r_c

    @staticmethod
    def _pack_metrics(
        norms: tuple[float, ...],
        references: tuple[float, ...],
        rtol: float,
        atol: float,
    ) -> dict[str, float]:
        """Return the per-block metrics of a KKT test."""
        suffixes = ("y", "u", "p", "c")
        relative = tuple(
            relative_quantity(value, ref)
            for value, ref in zip(norms, references)
        )
        targets = tuple(
            stopping_target(ref, rtol, atol) for ref in references
        )
        return {
            "kkt_relative": float(max(relative)),
            "kkt_residual": float(max(norms)),
            **{f"kkt_res_{s}": float(v) for s, v in zip(suffixes, norms)},
            **{f"kkt_ref_{s}": float(v) for s, v in zip(suffixes, references)},
            **{f"kkt_tol_{s}": float(v) for s, v in zip(suffixes, targets)},
            **{f"kkt_relres_{s}": float(v) for s, v in zip(suffixes, relative)},
        }

    def _native_stop(self, iter: NDArray, rtol: float, atol: float):
        """Return ``(converged, residual, blocks, metrics)`` of the ``L^inf`` test.

        Each block is tested against::

            Ref_y = (||p||_1 + ||W sigma||_1) / (2 N_y)
            Ref_u = (||p||_1 + eps ||W sigma||_1) / (N_y + N_u)
            Ref_p = 1
            Ref_c = (||q||_1 + ||q + sigma/rho||_1) / (2 N_y)
        """
        (_, _, p, sigma, q, pre_prox,
         r_y, r_u, r_p, r_c) = self._phi_blocks(iter)
        norms = tuple(
            float(np.linalg.norm(block, ord=np.inf))
            for block in (r_y, r_u, r_p, r_c)
        )
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        p_l1 = float(np.linalg.norm(p, ord=1))
        sigma_l1 = float(
            np.linalg.norm(self.penalty_weights * sigma, ord=1)
        )
        references = (
            (p_l1 + sigma_l1) / (2 * N_y),
            (p_l1 + self.eps * sigma_l1) / (N_y + N_u),
            1.0,
            (float(np.linalg.norm(q, ord=1))
             + float(np.linalg.norm(pre_prox, ord=1))) / (2 * N_y),
        )
        converged = all(
            is_converged(value, ref, rtol, atol)
            for value, ref in zip(norms, references)
        )
        metrics = self._pack_metrics(norms, references, rtol, atol)
        return converged, max(norms), norms, metrics

    def _state_dual_norm(self, g: NDArray) -> float:
        """Return ``||g||_{W^{-1}}``."""
        return float(
            np.sqrt(max(np.sum(g * g / self.penalty_weights), 0.0))
        )

    def _state_primal_norm(self, v: NDArray) -> float:
        """Return ``||v||_W``."""
        return float(np.sqrt(max(np.sum(v * v * self.penalty_weights), 0.0)))

    def _hilbert_stop(self, iter: NDArray, rtol: float, atol: float):
        """Return ``(converged, residual, blocks, metrics)`` of the Hilbert test.

        The covectors ``r_y``, ``r_p`` use ``||g||_{W^{-1}}``, ``r_u`` the dual
        consistent control mass ``||g||_{M_c^{-1}}``, and the primal ``r_c`` uses
        ``||.||_W``, against::

            Ref_y = max(||p||_W, ||sigma||_W)
            Ref_u = max(||p||_W, eps ||sigma||_W)
            Ref_p = 1
            Ref_c = max(||q||_W, ||q + sigma/rho||_W)
        """
        assert self._control_space is not None
        (_, _, p, sigma, q, pre_prox,
         r_y, r_u, r_p, r_c) = self._phi_blocks(iter)
        norms = (
            self._state_dual_norm(r_y),
            self._control_space.dual_norm(r_u),
            self._state_dual_norm(r_p),
            self._state_primal_norm(r_c),
        )
        p_norm = self._state_primal_norm(p)
        sigma_norm = self._state_primal_norm(sigma)
        references = (
            max(p_norm, sigma_norm),
            max(p_norm, self.eps * sigma_norm),
            1.0,
            max(self._state_primal_norm(q),
                self._state_primal_norm(pre_prox)),
        )
        converged = all(
            is_converged(value, ref, rtol, atol)
            for value, ref in zip(norms, references)
        )
        metrics = self._pack_metrics(norms, references, rtol, atol)
        return converged, max(norms), norms, metrics

    def _kkt_report(self, iter_vec: NDArray) -> tuple[bool, str]:
        """Evaluate the stopping test, store its result and return ``(ok, label)``."""
        test = (
            self._hilbert_stop if self.kkt_residual_mode == "hilbert"
            else self._native_stop
        )
        converged, residual, blocks, metrics = test(
            iter_vec, self.rtol, self.atol
        )
        self.last_kkt = (converged, residual, blocks)
        self.relative_residual = metrics["kkt_relative"]
        self.metrics = metrics
        tag = "KKT_H" if self.kkt_residual_mode == "hilbert" else "Phi"
        label = (
            f"||{tag}||={residual:.3e} "
            f"(r_y={blocks[0]:.2e},r_u={blocks[1]:.2e},"
            f"r_p={blocks[2]:.2e},r_c={blocks[3]:.2e})"
        )
        return converged, label

    # ------------------------------------------------------------------
    # Outer loop (undamped update-form Newton)
    # ------------------------------------------------------------------
    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def _warn_inner_nonconvergence(self, solver_name: str, info: int) -> None:
        """Warn that the inner Krylov solve stopped with ``info != 0``."""
        warnings.warn(
            f"LavrentievSSN: inner {solver_name} did not reach the target "
            f"tolerance (info={info}); raise linear_max_iter, improve the "
            "spatial preconditioner or raise eps.",
            RuntimeWarning,
            stacklevel=3,
        )

    def solve(self) -> NDArray:
        """Run the Newton iteration and return the final ``[y, u, p, sigma]``."""
        self._callbacks.solve_begin(self)
        N_y = self.num_state_dof
        iter_current = self.iter_init.copy()

        if self.init_state_solve:
            y0, u0, _, _ = self._slice_solution(iter_current)
            self._log("  [LAV-SSN] seeding y via the state solve at u0 ...")
            iter_current[:N_y] = self._state_from_control(u0, y0)

        _, kkt_label0 = self._kkt_report(iter_current)
        self._log(f"  [LAV-SSN it 00]  {kkt_label0}")

        iter_next = iter_current
        converged = False
        stopped = False
        self.num_iters = 0
        for i in range(self.max_iter):
            iter_next = self.step(iter_current)
            converged, kkt_label = self._kkt_report(iter_next)
            self.num_iters = i + 1
            self._log(f"  [LAV-SSN it {i + 1:02d}]  {kkt_label}")
            iter_current = iter_next
            stopped = self._callbacks.iteration(self, i + 1, iter_next)
            if converged or stopped:
                break
        self.converged = bool(converged)
        self.stop_reason = ("converged" if converged
                            else "callback" if stopped else "max_iter")
        self.iter = iter_next.copy()
        _, _, _, self.active_set = self._get_active_set(self.iter)
        self._callbacks.solve_end(self)
        return iter_next

    # ------------------------------------------------------------------
    # One Newton step
    # ------------------------------------------------------------------
    def step(self, iter_prev: NDArray) -> NDArray:
        """Return the iterate after one Newton step from ``iter_prev``."""
        iter_prev = as_vector(iter_prev)
        if iter_prev.shape[0] != self._iter_size:
            raise ValueError(
                f"iter_prev length must be {self._iter_size}; "
                f"got {iter_prev.shape[0]}."
            )
        self.iter = iter_prev.copy()
        y_prev, u_prev, p_prev, sigma_prev = self._slice_solution(iter_prev)
        _, _, _, where_active = self._get_active_set(iter_prev)
        self.active_set = where_active

        N_y = self.num_state_dof
        N_u = self.num_control_dof
        num_active = len(where_active)
        system_size = 2 * N_y + N_u + num_active

        self._log(
            f"    [step] assembling Newton system "
            f"(|A|={num_active}/{N_y}) ..."
        )
        mat_j = self._assemble_newton_system(
            y_prev, u_prev, p_prev, where_active
        )
        if self._uses_default_newton_precond:
            self.schur_system_precond = self._get_default_schur_system_precond()
        precond_current = lambda r: self.newton_system_precond(r, iter_prev)

        if self.linear_solver == "minres" and self.minres_check_level >= 1:
            bad_block = self._nonsymmetric_diag_block()
            if bad_block is not None:
                if self._linear_solver_request == "minres":
                    raise RuntimeError(
                        f"LavrentievSSN: {bad_block} is not symmetric, so "
                        "MINRES is invalid; fix the Hessian callables or use "
                        "linear_solver='gmres' or 'direct'."
                    )
                self._log(
                    f"    [step] {bad_block} block not symmetric; "
                    "falling back to GMRES."
                )
                self.linear_solver = "gmres"
            elif (
                (self.minres_check_level >= 2 or self._first_minres_step)
                and not self._blockdiag_precond_is_spd(system_size, iter_prev)
            ):
                if self._linear_solver_request == "minres":
                    raise RuntimeError(
                        "LavrentievSSN: the block-diagonal MINRES "
                        "preconditioner is not SPD; wire a transpose "
                        "pde.adjoint_precond or use linear_solver='gmres' or "
                        "'direct'."
                    )
                self._log(
                    "    [step] block-diagonal precond not SPD; "
                    "falling back to GMRES."
                )
                self.linear_solver = "gmres"
        self._first_minres_step = False

        rhs = self._get_residual(iter_prev)
        rhs_norm = float(np.linalg.norm(rhs))
        delta0 = np.zeros(system_size, dtype=np.float64)
        self.last_linear_iters = 0

        self._log(
            f"    [step] solving (linear_solver={self.linear_solver}, "
            f"size={system_size}, ||rhs||={rhs_norm:.3e}) ..."
        )

        if self.linear_solver == "direct":
            lu = scipy.sparse.linalg.splu(scipy.sparse.csc_matrix(mat_j))
            delta = lu.solve(rhs)
            inner_info = "direct LU"
        elif self.linear_solver == "minres":
            euclidean = FEMSpaceHilbertOp(gram=None, size=system_size)
            minres_solver = MINRES(
                A=lambda v: mat_j @ as_vector(v),
                b=rhs,
                space=euclidean,
                precond=precond_current,
                initial=delta0,
                rtol=self.gmres_sigma,
                atol=0.0,
                max_iter=self.linear_max_iter,
            )
            delta = as_vector(minres_solver.solve())
            self.last_linear_iters = int(minres_solver.num_iter)
            inner_info = (
                f"MINRES it={minres_solver.num_iter} "
                f"info={minres_solver.info}"
            )
            if minres_solver.info != 0:
                self._warn_inner_nonconvergence("MINRES", minres_solver.info)
        else:
            precond_oper = scipy.sparse.linalg.LinearOperator(
                (system_size, system_size), matvec=precond_current,
                dtype=np.float64)  # type: ignore[arg-type]

            def count_iteration(_):
                self.last_linear_iters += 1

            # "pr_norm" calls back once per inner iteration and keeps maxiter
            # in restart cycles.
            delta, gmres_info = scipy.sparse.linalg.gmres(
                mat_j, rhs, x0=delta0, atol=self.gmres_sigma * rhs_norm,
                rtol=0.0, M=precond_oper, maxiter=self.linear_max_iter,
                callback=count_iteration, callback_type="pr_norm")
            inner_info = f"GMRES info={gmres_info}"
            if gmres_info != 0:
                self._warn_inner_nonconvergence("GMRES", gmres_info)

        delta = as_vector(delta)
        dy = delta[:N_y]
        du = delta[N_y:N_y + N_u]
        dp = delta[N_y + N_u:2 * N_y + N_u]

        # Inactive multipliers are not unknowns: drive them to zero exactly.
        dsigma = -sigma_prev.copy()
        if num_active > 0:
            dsigma[where_active] = delta[2 * N_y + N_u:]

        self._log(
            f"    [step] solved ({inner_info})  ||delta_w||="
            f"{float(np.linalg.norm(np.concatenate((dy, du, dp, dsigma)))):.3e}"
        )
        return np.concatenate(
            (y_prev + dy, u_prev + du, p_prev + dp, sigma_prev + dsigma)
        )

    # ------------------------------------------------------------------
    # Newton system assembly and right-hand side
    # ------------------------------------------------------------------
    def _active_weight_row(self, where_active: NDArray):
        """Return ``W_A = D_A P_A`` of shape ``(|A|, N_y)``."""
        num_active = len(where_active)
        return scipy.sparse.csr_matrix(
            (self.penalty_weights[where_active],
             (np.arange(num_active), where_active)),
            shape=(num_active, self.num_state_dof),
        )

    def _assemble_newton_system(
        self, y: NDArray, u: NDArray, p: NDArray, where_active: NDArray
    ):
        """Assemble ``mat_j`` and cache the blocks the preconditioner reads."""
        obj = self.problem.obj
        N_y = self.num_state_dof
        N_u = self.num_control_dof

        Jyy = _as_csr(obj.obj_hess_state_state(y, u))
        Jyu = _as_csr(obj.obj_hess_state_control(y, u))
        Juu = _as_csr(obj.obj_hess_control_control(y, u))

        E_y, E_u_blocks = self._pde_jacobians(y, u)
        E_u = (
            E_u_blocks[0] if len(E_u_blocks) == 1
            else scipy.sparse.hstack(E_u_blocks, format="csr")
        )
        self._E_y, self._E_u_blocks, self._E_u = E_y, E_u_blocks, E_u

        H_yy, H_yu, H_uu = self._lagrangian_hess_blocks(y, u, p)
        A_yy = (Jyy + _as_csr(H_yy)).tocsr()
        A_yu = (Jyu + _as_csr(H_yu)).tocsr()
        A_uu = (Juu + _as_csr(H_uu)).tocsr()
        self._A_yy, self._A_uu = A_yy, A_uu

        self._block11 = self._build_block11(
            Jyy, Juu, H_yy, H_uu, y, u, p
        )
        self.mat_a_solver = self._block11.mat_a_solver

        mat_w_a = self._active_weight_row(where_active)
        block_14 = mat_w_a.T.tocsr()

        self.mat_b = scipy.sparse.bmat(
            [[E_y, E_u], [mat_w_a, self.eps * mat_w_a]], format="csr"
        )
        self.mat_j = scipy.sparse.bmat(
            [
                [A_yy,   A_yu,   E_y.T,  block_14],
                [A_yu.T, A_uu,   E_u.T,  self.eps * block_14],
                [E_y,    E_u,    None,   None],
                [mat_w_a, self.eps * mat_w_a, None, None],
            ],
            format="csr",
        )
        return self.mat_j

    @staticmethod
    def _safe_diag(mat) -> NDArray:
        """Return the diagonal of ``mat`` as a flat array."""
        return np.asarray(_as_csr(mat).diagonal()).reshape(-1)

    def _build_block11(self, Jyy, Juu, H_yy, H_uu, y, u, p):
        """Build the floored ``|A|`` surrogate ``Ahat = diag(absA_yy, absA_uu)``.

        ``A_yu`` is omitted because the condensation of :mod:`.precond` needs a
        diagonal ``Ahat``; it vanishes for a tracking objective and a semilinear
        ``E``.
        """
        obj = self.problem.obj
        h_yy_lump, _, h_uu_lump = self._lagrangian_hess_lumps(y, u, p)

        obj_yy_lump = getattr(obj, "obj_hess_state_state_lump", None)
        obj_uu_lump = getattr(obj, "obj_hess_control_control_lump", None)
        A_yy_diag = (
            as_vector(obj_yy_lump(y, u)) if obj_yy_lump is not None
            else self._safe_diag(Jyy)
        ) + (h_yy_lump if h_yy_lump is not None else self._safe_diag(H_yy))
        A_uu_diag = (
            as_vector(obj_uu_lump(y, u)) if obj_uu_lump is not None
            else self._safe_diag(Juu)
        ) + (h_uu_lump if h_uu_lump is not None else self._safe_diag(H_uu))

        return build_block11_floored_surrogate(
            A_yy_diag=A_yy_diag,
            A_uu_diag=A_uu_diag,
            A_yu_diag=None,
            floor_eps=self.curvature_floor_eps,
        )

    def _get_residual(self, iter: NDArray) -> NDArray:
        """Return the Newton right-hand side with ``dsigma_I = -sigma_I`` eliminated.

        Reads the Jacobians cached by :meth:`_assemble_newton_system` at the same
        iterate.  Block 4 is ``q_A + dq_A = bound_A`` scaled by ``D_A``, which
        keeps ``mat_j`` symmetric.
        """
        y, u, p, sigma = self._slice_solution(iter)
        _, where_lower, where_upper, where_active = self._get_active_set(iter)
        obj = self.problem.obj

        block1 = -(
            as_vector(obj.obj_grad_state(y, u))
            + np.asarray(self._E_y.T @ p).reshape(-1)
        )
        block2 = -(
            as_vector(obj.obj_grad_control(y, u))
            + np.asarray(self._E_u.T @ p).reshape(-1)
        )
        if len(where_active) > 0:
            coupling = np.zeros(self.num_state_dof, dtype=np.float64)
            coupling[where_active] = (
                self.penalty_weights[where_active] * sigma[where_active]
            )
            block1 = block1 - coupling
            block2 = block2 - self.eps * coupling
        block3 = -self._pde_residual(y, u)

        q = self.mixed_state(y, u)
        gap = np.zeros(self.num_state_dof, dtype=np.float64)
        gap[where_lower] = self._lb[where_lower] - q[where_lower]
        gap[where_upper] = self._ub[where_upper] - q[where_upper]
        block4 = (self.penalty_weights * gap)[where_active]
        return np.concatenate([block1, block2, block3, block4])

    # ------------------------------------------------------------------
    # MINRES validity checks
    # ------------------------------------------------------------------
    def _nonsymmetric_diag_block(self, tol: float = 1e-8) -> Optional[str]:
        """Return ``"A_yy"`` or ``"A_uu"`` if that block is not symmetric, else None."""
        for name, block in (("A_yy", self._A_yy), ("A_uu", self._A_uu)):
            if block is None:
                continue
            scale = abs(block).max() if block.nnz else 0.0
            if scale == 0.0:
                continue
            if abs(block - block.T).max() > tol * scale:
                return name
        return None

    def _blockdiag_precond_is_spd(
        self, system_size: int, iter_current: NDArray,
        n_probe: int = 2, tol: float = 1e-8,
    ) -> bool:
        """Probe whether the realized block-diagonal preconditioner is SPD."""
        rng = np.random.default_rng(0)
        rel_sym = 0.0
        pos_min = np.inf
        for _ in range(n_probe):
            x = rng.standard_normal(system_size)
            z = rng.standard_normal(system_size)
            Px = as_vector(self.newton_system_precond(x, iter_current))
            Pz = as_vector(self.newton_system_precond(z, iter_current))
            num = abs(float(x @ Pz) - float(z @ Px))
            den = max(
                float(np.linalg.norm(Px)) * float(np.linalg.norm(z)),
                float(np.linalg.norm(Pz)) * float(np.linalg.norm(x)),
                1e-300,
            )
            rel_sym = max(rel_sym, num / den)
            pos_min = min(pos_min, float(x @ Px))
        return (rel_sym <= tol) and (pos_min > 0.0)

    # ------------------------------------------------------------------
    # Default block preconditioner
    # ------------------------------------------------------------------
    def _get_default_newton_system_precond(
        self,
    ) -> Callable[[NDArray, NDArray], NDArray]:
        """Return ``diag(Ahat^{-1}, S^{-1})`` under MINRES, else the block LDU.

        The multiplier coupling blocks of ``mat_j`` are exact transposes, so
        ``mat_b`` is its constraint block without rescaling.
        """
        def newton_system_precond(
            residual: NDArray, iter_current: NDArray
        ) -> NDArray:
            assert self.mat_a_solver is not None
            assert self.schur_system_precond is not None
            residual = as_vector(residual)
            split = self.num_state_dof + self.num_control_dof
            r_1 = self.mat_a_solver(residual[:split])
            if self.linear_solver == "minres":
                r_2 = self.schur_system_precond(residual[split:], iter_current)
                return np.concatenate((r_1, r_2))
            r_2 = residual[split:] - self.mat_b @ r_1
            r_2 = -self.schur_system_precond(r_2, iter_current)
            return np.concatenate(
                (r_1 - self.mat_a_solver(self.mat_b.T @ r_2), r_2)
            )

        return newton_system_precond

    def _get_default_schur_system_precond(
        self,
    ) -> Callable[[NDArray, NDArray], NDArray]:
        """Build the mixed Schur preconditioner at the current iterate."""
        if self.linear_solver == "direct" or self._block11 is None:
            return lambda r, iter_current: r
        is_active, _, _, where_active = self._get_active_set(self.iter)
        return build_mixed_schur_precond(
            absA_yy=self._block11.absA_yy,
            absA_uu=self._block11.absA_uu,
            e_y=self._E_y,
            e_u_blocks=self._E_u_blocks,
            e_u_stacked=self._E_u,
            state_weights=self.penalty_weights,
            eps=self.eps,
            num_state_dof=self.num_state_dof,
            num_control_dof=self.num_control_dof,
            control_block_sizes=self.control_block_sizes,
            control_block_starts=self.problem.pde.control_block_starts,
            is_active=is_active,
            where_active=where_active,
            l1_mat_precond=self.l1_mat_precond,
            adjoint_precond=getattr(self.problem.pde, "adjoint_precond", None),
            l1_mat_cache=self.l1_mat_cache,
            factor_form=self.schur_factor_form,
        )


def validate_lavrentiev_problem(
    problem: OCProblem, name: str
) -> None:
    """Reject a problem the Lavrentiev classes cannot handle.

    ``y + eps*u`` needs a single control block aligned with the state, and no
    control box is supported.
    """
    if problem.state_constraint is None:
        raise ValueError(
            f"{name} requires problem.state_constraint to be set; use an "
            "ordinary solver when no state box exists."
        )
    if problem.control_constraint is not None:
        raise ValueError(
            f"{name} cannot handle problem.control_constraint; use "
            "ocpde.solvers.alm.ALM or ocpde.solvers.moreau_yosida.MoreauYosida "
            "for a state box together with a control box."
        )
    pde = problem.pde
    if len(pde.control_block_sizes) != 1 or (
        int(pde.num_control_dof) != int(pde.num_state_dof)
    ):
        raise ValueError(
            f"{name} requires exactly one control block aligned with the "
            "state space (num_control_dof == num_state_dof); got "
            f"control_block_sizes={tuple(pde.control_block_sizes)} and "
            f"num_state_dof={int(pde.num_state_dof)}."
        )
