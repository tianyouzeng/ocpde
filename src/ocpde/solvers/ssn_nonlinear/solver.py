"""Semismooth Newton solver for nonlinear-PDE OCPs with a control box.

Solves ``min J(y, u)  s.t.  e(y, u) = 0,  a <= u <= b`` by an undamped
inexact semismooth Newton iteration in update form,

    mat_j(w) delta = -Phi(w),     w <- w + delta,

on ``w = [y | u | p | lam]``.  With ``rho = prox_param``, a control DOF is
active at ``a`` where ``lam + rho (u - a) < 0`` and at ``b`` where
``lam + rho (u - b) > 0``; the step moves ``u`` onto its bound there and sets
``lam = 0`` off the active set.  Each step re-evaluates the Jacobians ``e_y``,
``e_u`` and the Lagrangian Hessian ``A = J'' + H(p)`` (objective plus
adjoint-contracted PDE Hessian).  The iteration is undamped, so it needs a
reasonable start.

``A`` is indefinite for a nonconvex problem, so the preconditioners use its
floored absolute value ``|A|`` (:mod:`._block11`): GMRES the block
factorization ``[[I,-|A|⁻¹Bᵀ],[0,I]] diag(|A|⁻¹, -S⁻¹) [[I,0],[-B|A|⁻¹,I]]``
and MINRES the SPD ``diag(|A|⁻¹, +S⁻¹)``, with ``B = [[e_y, e_u], [0, P_A]]``
and ``S`` the matched Schur of :mod:`._schur`.  For an aligned single-block
distributed control ``|A|`` keeps the cross term ``A_yu``; otherwise it is
diagonal.  The spatial factor of ``S`` is handed to
``pde.linearized_state_precond``, and its transpose solve to
``pde.adjoint_precond`` when wired; without a spatial preconditioner it is
factored by sparse LU.

MINRES needs a symmetric ``mat_j``, i.e. every control mass
``R_k = pde.mass_mat_control_space[k]`` diagonal.  ``A_yy``, ``A_uu`` and the
preconditioner change with the iterate, so their symmetry and definiteness
are rechecked (``minres_check_level``).  An inner solve that misses its
tolerance warns: it can feed a poor Newton update.

The native stop tests each block of :meth:`SSNNonlinear._phi_blocks` in
``L^inf`` against

    Ref_y = ||p||_1 / N_y,    Ref_u = (||p||_1 + ||lam||_1) / (N_y + N_u),
    Ref_p = 1,                Ref_c = (||u||_1 + ||u + lam/rho||_1) / (2 N_u).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Mapping
from typing import Optional, Union

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
from numpy.typing import NDArray

from ...linalg.fem_hilbert_translater import FEMSpaceHilbertOp
from ...linalg.minres import MINRES
from ...problems.discrete import OCProblem
from ...problems.pde import PDENonlinear
from ..base import Solver, require_no_state_constraint
from ..callback import Callback, CallbackList
from ..kkt_hilbert import KKTStopCrit, make_kkt_criterion
from ...utils.stopping import (
    is_converged,
    relative_quantity,
    stopping_target,
)
from ...utils.vector import as_vector
from ._block11 import build_block11_floored_surrogate
from ._schur import build_matched_schur


def _is_diagonal_matrix(mat, tol: float = 0.0) -> bool:
    '''Return whether every stored off-diagonal entry of ``mat`` is at most ``tol``.'''
    if not scipy.sparse.issparse(mat):
        mat = scipy.sparse.csr_matrix(np.asarray(mat))
    coo = mat.tocoo()
    off = coo.row != coo.col
    if not np.any(off):
        return True
    data_off = coo.data[off]
    if tol <= 0.0:
        return not bool(np.any(data_off != 0.0))
    return not bool(np.any(np.abs(data_off) > tol))


class SSNNonlinear(Solver):
    '''Semismooth Newton solver for nonlinear-PDE OCPs with a control box.

    :meth:`solve` returns ``[y | u | p | lam]`` (length ``2*N_y + 2*N_u``),
    with ``u`` and ``lam`` concatenated over ``pde.control_block_sizes``.
    Without a control box the active set is empty, ``lam`` stays zero and the
    Newton system is the ``[y, u, p]`` saddle.  A failed MINRES check under
    ``linear_solver="auto"`` switches to GMRES for the rest of the solve.
    ``stop_reason`` is ``"converged"``, ``"max_iter"`` or ``"callback"``.

    Parameters
    ----------
    problem : OCProblem
        Problem with a :class:`PDENonlinear`; the control box is
        optional and a state constraint is rejected.
    prox_param : float
        ``rho`` of the active-set prediction and of the native complementarity
        block; unused without a control box.
    iter_init : NDArray | dict, optional
        Initial ``[y, u, p, lam]``, or a dict with any of ``y, u, p, lam``
        (missing blocks zero).  Zeros by default.
    max_iter : int
        Maximum number of Newton steps.
    rtol : float
        Relative tolerance of the test ``residual <= max(rtol * ref, atol)``.
    atol : float
        Absolute floor of that test.
    gmres_sigma : float
        Relative tolerance of the inner Krylov solve against ``||Phi||``
        (MINRES: in the preconditioner norm).
    linear_solver : {"gmres", "minres", "auto", "direct"}
        Inner solver.  ``"minres"`` needs every ``R_k`` diagonal; ``"auto"``
        picks it when admissible and the checks pass, else ``"gmres"``;
        ``"direct"`` is a sparse LU of the Newton matrix every step.
    linear_max_iter : int
        Iteration cap of the inner solve (GMRES: restart cycles).
    minres_check_level : {0, 1, 2}
        MINRES checks: ``0`` none; ``1`` a symmetry check of ``A_yy`` and
        ``A_uu`` every step and an SPD probe of the preconditioner at the
        first step; ``2`` both every step.  A failed check raises under
        ``"minres"``.
    newton_precond : callable, optional
        Preconditioner ``(r, iter) -> z`` replacing the default; it must be
        SPD under MINRES.
    clip_control : bool
        On convergence, clip the returned ``u`` to the box.
    kkt_residual_mode : {"native", "hilbert"}
        Stopping test: the native per-block test (module docstring) or the
        function-space KKT criterion.
    inner_product : {"mass", "euclidean"} | FEMSpaceHilbertOp
        Control inner product of the ``"hilbert"`` criterion.
    complementarity_scale : float
        Step ``c`` of the KKT control block ``u - clip(u + mu/c)`` of the
        ``"hilbert"`` criterion.
    init_state_solve : bool
        Seed ``y = pde.state_solve(u_0)``, warm-started at the initial ``y``.
    curvature_floor_eps : float
        Relative floor on the eigenvalue magnitudes of ``|A|``.
    offdiag_condensation : bool
        Keep the cross term ``A_yu`` in ``|A|`` for an aligned single-block
        control.
    verbose : bool
        Per-step printing.
    schur_factor_form : {"scaled", "shifted"}
        Spatial factor of the matched Schur (:mod:`._schur`).
    callbacks : iterable of Callback
        Observers of the run (:mod:`ocpde.solvers.callback`).
        ``on_iteration`` gets ``[y, u, p, lam]`` after Newton step ``k``,
        before ``clip_control``, with ``relative_residual``, ``metrics``,
        ``last_kkt``, ``last_precond_applications`` and ``last_linear_iters``
        (the step's Krylov iterations, 0 under ``"direct"``) already
        describing it.
    '''

    def __init__(
        self,
        problem: OCProblem,
        prox_param: float = 1.0,
        iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]] = None,
        max_iter: int = 50,
        rtol: float = 1e-6,
        atol: float = 0.0,
        gmres_sigma: float = 1e-6,
        linear_solver: str = "gmres",
        linear_max_iter: int = 1000,
        minres_check_level: int = 1,
        newton_precond: Optional[Callable[[NDArray, NDArray], NDArray]] = None,
        clip_control: bool = False,
        kkt_residual_mode: str = "native",
        inner_product: Union[str, FEMSpaceHilbertOp] = "mass",
        complementarity_scale: float = 1.0,
        init_state_solve: bool = False,
        curvature_floor_eps: float = 1e-8,
        offdiag_condensation: bool = True,
        verbose: bool = True,
        schur_factor_form: str = "scaled",
        callbacks: Union[Iterable[Callback], CallbackList] = (),
    ):
        require_no_state_constraint(problem, "SSNNonlinear")
        pde = problem.pde
        if not isinstance(pde, PDENonlinear):
            raise TypeError(
                "SSNNonlinear requires problem.pde to be a "
                f"PDENonlinear; got {type(pde).__name__}."
            )

        self.problem = problem
        self._callbacks = CallbackList(callbacks)
        self.prox_param = prox_param
        self.max_iter = int(max_iter)
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.gmres_sigma = float(gmres_sigma)
        self.linear_max_iter = int(linear_max_iter)
        self.minres_check_level = int(minres_check_level)
        if self.minres_check_level not in (0, 1, 2):
            raise ValueError(
                "minres_check_level must be 0, 1 or 2; got "
                f"{minres_check_level!r}.")
        self.clip_control = bool(clip_control)
        self.init_state_solve = bool(init_state_solve)
        self.curvature_floor_eps = float(curvature_floor_eps)
        if self.curvature_floor_eps < 0.0:
            raise ValueError(
                "curvature_floor_eps must be non-negative; got "
                f"{curvature_floor_eps!r}.")
        self.offdiag_condensation = bool(offdiag_condensation)
        self.verbose = bool(verbose)
        if schur_factor_form not in ("scaled", "shifted"):
            raise ValueError(
                f"schur_factor_form must be 'scaled' or 'shifted'; got "
                f"{schur_factor_form!r}."
            )
        self.schur_factor_form = schur_factor_form

        # A diagonal R_k is what makes mat_j symmetric (MINRES-admissible).
        self._linear_solver_request = linear_solver
        self._control_mass_is_diagonal = all(
            _is_diagonal_matrix(R_k)
            for R_k in self.problem.pde.mass_mat_control_space
        )
        self.linear_solver = self._resolve_linear_solver(linear_solver)
        self._first_minres_step = True

        self.num_state_dof = self.problem.pde.num_state_dof
        self.num_control_dof = self.problem.pde.num_control_dof
        self.control_block_sizes = self.problem.pde.control_block_sizes
        self._iter_size = 2 * self.num_state_dof + 2 * self.num_control_dof

        self.iter_init = self._normalize_iter_init(iter_init)

        # |A| surrogate and its solver (preconditioner only).
        self.mat_a = None
        self.mat_a_solver = None
        self._block11 = None
        self.mat_b = None
        self.mat_j = None
        # Jacobians and diagonal Hessian blocks of the current step.
        self._E_y = None
        self._E_u_blocks = None
        self._E_u = None
        self._A_yy = None
        self._A_uu = None
        self.schur_system_precond: Optional[Callable] = None

        self.iter = self.iter_init.copy()
        # last_kkt: a KKTResult in hilbert mode, else the native tuple
        # (converged, max_norm, (res_y, res_u, res_p, res_c)).
        self.converged = False
        self.stop_reason: Optional[str] = None
        self.num_iters = 0
        self.last_kkt = None
        self.last_precond_applications = 0
        self.last_linear_iters = 0
        self.relative_residual: Optional[float] = None
        self.metrics: dict[str, float] = {}

        self._uses_default_newton_precond = newton_precond is None
        self.newton_system_precond = (
            self._get_default_newton_system_precond()
            if self._uses_default_newton_precond
            else newton_precond
        )

        self.l1_mat_precond = (
            self.problem.pde.linearized_state_precond
            if self.problem.pde.linearized_state_precond is not None
            else None
        )
        self.l1_mat_cache: dict = {}

        if kkt_residual_mode not in ("native", "hilbert", "linear"):
            raise ValueError(
                f"kkt_residual_mode must be 'native' or 'hilbert'; "
                f"got {kkt_residual_mode!r}."
            )
        if kkt_residual_mode == "linear":
            raise ValueError(
                "kkt_residual_mode='linear' needs a linear PDE; use 'hilbert' "
                "or 'native'."
            )
        self.kkt_residual_mode = kkt_residual_mode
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
    # Inner Krylov solver selection
    # ------------------------------------------------------------------
    def _resolve_linear_solver(self, linear_solver: str) -> str:
        '''Map ``linear_solver`` to ``"minres"``, ``"gmres"`` or ``"direct"``.

        MINRES is admissible only when every ``R_k`` is diagonal.
        '''
        if linear_solver not in ("auto", "minres", "gmres", "direct"):
            raise ValueError(
                f"linear_solver must be 'auto', 'minres', 'gmres' or "
                f"'direct'; got {linear_solver!r}."
            )
        if linear_solver in ("direct", "gmres"):
            return linear_solver
        if not self._control_mass_is_diagonal:
            if linear_solver == "minres":
                raise ValueError(
                    "linear_solver='minres' needs every "
                    "pde.mass_mat_control_space[k] diagonal; use 'gmres', "
                    "'direct' or 'auto'."
                )
            return "gmres"
        return "minres"

    def _nonsymmetric_diag_block(self, tol: float = 1e-8) -> Optional[str]:
        '''Return ``"A_yy"`` or ``"A_uu"`` if that block is not symmetric, else None.

        Every other block pair of ``mat_j`` is a transpose pair by
        construction, and the SPD probe tests only the preconditioner, so an
        asymmetric Hessian would make MINRES silently invalid.
        '''
        for name, block in (("A_yy", self._A_yy), ("A_uu", self._A_uu)):
            if block is None:
                continue
            scale = abs(block).max() if block.nnz else 0.0
            if scale == 0.0:
                continue
            asym = abs(block - block.T).max()
            if asym > tol * scale:
                return name
        return None

    def _blockdiag_precond_is_spd(
        self, system_size: int, precond: Callable[[NDArray], NDArray],
        n_probe: int = 2, tol: float = 1e-8,
    ) -> bool:
        '''Probe whether the realized block-diagonal preconditioner is SPD.

        Requires a relative ``|<x, P y> - <y, P x>|`` of at most ``tol`` and
        ``<x, P x> > 0`` on seeded random vectors.  A forward-only V-cycle on a
        nonsymmetric ``e_y`` is O(1) asymmetric, so ``tol`` separates it from
        rounding; MINRES would stagnate on it.
        '''
        rng = np.random.default_rng(0)
        rel_sym = 0.0
        pos_min = np.inf
        for _ in range(n_probe):
            x = rng.standard_normal(system_size)
            y = rng.standard_normal(system_size)
            Px = as_vector(precond(x))
            Py = as_vector(precond(y))
            num = abs(float(x @ Py) - float(y @ Px))
            den = max(
                float(np.linalg.norm(Px)) * float(np.linalg.norm(y)),
                float(np.linalg.norm(Py)) * float(np.linalg.norm(x)),
                1e-300,
            )
            rel_sym = max(rel_sym, num / den)
            pos_min = min(pos_min, float(x @ Px))
        return (rel_sym <= tol) and (pos_min > 0.0)

    # ------------------------------------------------------------------
    # Initial iterate
    # ------------------------------------------------------------------
    def _normalize_iter_init(
        self, iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]]
    ) -> NDArray:
        """Return the initial iterate as a flat vector (zeros for ``None``)."""
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        if iter_init is None:
            return np.zeros(self._iter_size, dtype=np.float64)
        if isinstance(iter_init, Mapping):
            allowed = {"y", "u", "p", "lam"}
            extra = set(iter_init.keys()) - allowed
            if extra:
                raise ValueError(
                    f"iter_init dict has unknown keys {sorted(extra)}; "
                    f"accepted keys are {sorted(allowed)}."
                )
            y = as_vector(iter_init["y"]) if "y" in iter_init else np.zeros(N_y)
            u = as_vector(iter_init["u"]) if "u" in iter_init else np.zeros(N_u)
            p = as_vector(iter_init["p"]) if "p" in iter_init else np.zeros(N_y)
            lam = (as_vector(iter_init["lam"]) if "lam" in iter_init
                   else np.zeros(N_u))
            for name, vec, length in (
                ("y", y, N_y), ("u", u, N_u), ("p", p, N_y), ("lam", lam, N_u)
            ):
                if vec.shape[0] != length:
                    raise ValueError(
                        f"iter_init['{name}'] must have length {length}; "
                        f"got {vec.shape[0]}."
                    )
            return np.concatenate([y, u, p, lam]).astype(np.float64, copy=False)
        arr = as_vector(iter_init).copy()
        if arr.shape[0] != self._iter_size:
            raise ValueError(
                f"iter_init array length must be 2*num_state_dof + "
                f"2*num_control_dof = {self._iter_size}; got {arr.shape[0]}."
            )
        return arr.astype(np.float64, copy=False)

    # ------------------------------------------------------------------
    # Slicing & active-set helpers
    # ------------------------------------------------------------------
    def _slice_solution(
        self, sol: NDArray
    ) -> tuple[NDArray, NDArray, NDArray, NDArray]:
        '''Return the blocks ``(y, u, p, lam)`` of a flat iterate.'''
        sol = as_vector(sol)
        if sol.shape[0] != self._iter_size:
            raise ValueError(
                f"solution iterate length must be {self._iter_size}; "
                f"got {sol.shape[0]}."
            )
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        y = sol[:N_y]
        u = sol[N_y:N_y + N_u]
        p = sol[N_y + N_u:2 * N_y + N_u]
        lam = sol[2 * N_y + N_u:]
        return y, u, p, lam

    def get_active_set(
        self, iter: NDArray
    ) -> tuple[NDArray, NDArray, NDArray, NDArray]:
        '''Return ``(is_active, where_lower, where_upper, where_active)`` at ``iter``.

        ``where_active`` is the set the Newton step from ``iter`` linearizes
        on.  Indices refer to the concatenated control vector.
        '''
        _, u, _, mu = self._slice_solution(iter)
        cc = self.problem.control_constraint
        if cc is None:
            empty = np.zeros(0, dtype=int)
            return (np.zeros(self.num_control_dof, dtype=int),
                    empty, empty, empty)
        lb = cc.lower_bound
        ub = cc.upper_bound
        c_a = mu + self.prox_param * (u - lb)
        c_b = mu + self.prox_param * (u - ub)
        is_active = (c_a < 0).astype(int) + (c_b > 0).astype(int)
        where_active_minus = np.where(c_a < 0)[0]
        where_active_plus = np.where(c_b > 0)[0]
        where_active = np.where(is_active == 1)[0]
        return is_active, where_active_minus, where_active_plus, where_active

    # ------------------------------------------------------------------
    # Top-level solve loop
    # ------------------------------------------------------------------
    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def _warn_inner_nonconvergence(self, solver_name: str, info: int) -> None:
        '''Warn that the inner Krylov solve missed its tolerance (``info != 0``).'''
        warnings.warn(
            f"SSNNonlinear: inner {solver_name} did not reach its tolerance "
            f"(info={info}); raise linear_max_iter, improve the spatial "
            f"preconditioner or use linear_solver='direct'.",
            RuntimeWarning,
            stacklevel=3,
        )

    def _kkt_report(self, iter_vec: NDArray) -> tuple[bool, str]:
        '''Evaluate the stopping test at ``iter_vec`` and return ``(converged, label)``.

        Also sets ``last_kkt``, ``relative_residual`` and ``metrics``.
        '''
        if self._hilbert_criterion is not None:
            y, u, p, _ = self._slice_solution(iter_vec)
            res = self._hilbert_criterion.evaluate(y, u, p, self.rtol, self.atol)
            self.last_kkt = res
            self.relative_residual = float(
                res.relative_residual
            )
            self.metrics = {
                "kkt_relative": float(res.relative_residual),
                "kkt_residual": float(res.residual),
                "kkt_res_y": float(res.r_y_norm),
                "kkt_res_p": float(res.r_p_norm),
                "kkt_res_u": float(res.r_c_norm),
                "kkt_ref_y": float(res.ref_y),
                "kkt_ref_p": float(res.ref_p),
                "kkt_ref_u": float(res.ref_c),
                "kkt_tol_y": float(res.tol_y),
                "kkt_tol_p": float(res.tol_p),
                "kkt_tol_u": float(res.tol_c),
                "kkt_relres_y": float(res.relres_y),
                "kkt_relres_p": float(res.relres_p),
                "kkt_relres_u": float(res.relres_c),
            }
            label = (
                f"||KKT_H||={res.residual:.3e} "
                f"(r_y={res.r_y_norm:.2e},r_p={res.r_p_norm:.2e},"
                f"r_c={res.r_c_norm:.2e})"
            )
            return res.converged, label
        converged, phi_res, (res_y, res_u, res_p, res_c), metrics = (
            self._native_stop(iter_vec, self.rtol, self.atol)
        )
        self.last_kkt = (converged, phi_res, (res_y, res_u, res_p, res_c))
        self.relative_residual = metrics["kkt_relative"]
        self.metrics = metrics
        label = (
            f"||Phi||={phi_res:.3e} "
            f"(r_y={res_y:.2e},r_u={res_u:.2e},"
            f"r_p={res_p:.2e},r_c={res_c:.2e})"
        )
        return converged, label

    def solve(self) -> NDArray:
        '''Run the Newton iteration and return the final ``[y, u, p, lam]``.'''
        self._callbacks.solve_begin(self)
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        iter_current = self.iter_init.copy()

        if self.init_state_solve:
            y0, u0, _, _ = self._slice_solution(iter_current)
            self._log("  [SSN-NL] seeding y via nonlinear state_solve(u0) ...")
            y0 = self.problem.pde.state_solve(u0, y0=y0)
            iter_current[:N_y] = y0

        _, kkt_label0 = self._kkt_report(iter_current)
        self._log(f"  [SSN-NL it 00]  {kkt_label0}")

        iter_next = iter_current
        converged = False
        stopped = False
        for i in range(self.max_iter):
            iter_next = self.step(iter_current)
            converged, kkt_label = self._kkt_report(iter_next)
            self.num_iters = i + 1
            self._log(f"  [SSN-NL it {i + 1:02d}]  {kkt_label}")
            stopped = self._callbacks.iteration(self, i + 1, iter_next)
            if converged:
                if (self.clip_control
                        and self.problem.control_constraint is not None):
                    iter_next[N_y:N_y + N_u] = np.clip(
                        iter_next[N_y:N_y + N_u],
                        self.problem.control_constraint.lower_bound,
                        self.problem.control_constraint.upper_bound)
                iter_current = iter_next
                break
            iter_current = iter_next
            if stopped:
                break
        self.converged = bool(converged)
        self.stop_reason = ("converged" if converged
                            else "callback" if stopped else "max_iter")
        self.iter = iter_next.copy()
        self._callbacks.solve_end(self)
        return iter_next

    # ------------------------------------------------------------------
    # Single Newton step (update form: mat_j delta = -Phi)
    # ------------------------------------------------------------------
    def step(self, iter_prev: NDArray) -> NDArray:
        '''Take one Newton step from ``iter_prev`` and return the new iterate.'''
        iter_prev = as_vector(iter_prev)
        if iter_prev.shape[0] != self._iter_size:
            raise ValueError(
                f"iter_prev length must be {self._iter_size}; "
                f"got {iter_prev.shape[0]}."
            )
        self.iter = iter_prev.copy()
        y_prev, u_prev, p_prev, lam_prev = self._slice_solution(iter_prev)
        _, _, _, where_active = self.get_active_set(iter_prev)

        N_y = self.num_state_dof
        N_u = self.num_control_dof
        num_active = len(where_active)
        system_size = 2 * N_y + N_u + num_active

        self._log(
            f"    [step] assembling Newton system "
            f"(|A|={num_active}/{N_u}) ...")
        mat_j = self._assemble_newton_system(y_prev, u_prev, p_prev, where_active)
        # Only the default preconditioner uses the Schur factor.
        if self._uses_default_newton_precond:
            self.schur_system_precond = (
                self._get_default_schur_system_precond()
            )
        # Every application in the step counts, the MINRES probe's included.
        self.last_precond_applications = 0

        def precond_current(r: NDArray) -> NDArray:
            self.last_precond_applications += 1
            return self.newton_system_precond(r, iter_prev)

        # The probe must run while linear_solver is "minres", so that it
        # applies the block-diagonal branch.
        if self.linear_solver == "minres" and self.minres_check_level >= 1:
            bad_block = self._nonsymmetric_diag_block()
            if bad_block is not None:
                if self._linear_solver_request == "minres":
                    raise RuntimeError(
                        f"SSNNonlinear: the {bad_block} block is not "
                        "symmetric, so MINRES is invalid; fix the objective "
                        "or PDE Hessian or use linear_solver='gmres' or "
                        "'direct'.")
                self._log(
                    f"    [step] {bad_block} block not symmetric; "
                    "falling back to GMRES.")
                self.linear_solver = "gmres"
            elif ((self.minres_check_level >= 2 or self._first_minres_step)
                  and not self._blockdiag_precond_is_spd(
                      system_size, precond_current)):
                if self._linear_solver_request == "minres":
                    raise RuntimeError(
                        "SSNNonlinear: the block-diagonal MINRES "
                        "preconditioner is not SPD; wire a transpose "
                        "pde.adjoint_precond or use linear_solver='gmres' or "
                        "'direct'.")
                self._log("    [step] block-diagonal precond not SPD; "
                          "falling back to GMRES.")
                self.linear_solver = "gmres"
        self._first_minres_step = False

        rhs = self._get_residual(iter_prev)
        rhs_norm = float(np.linalg.norm(rhs))
        delta0 = np.zeros(system_size, dtype=np.float64)
        self.last_linear_iters = 0

        self._log(
            f"    [step] solving (linear_solver={self.linear_solver}, "
            f"size={system_size}, ||rhs||={rhs_norm:.3e}) ...")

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
            inner_info = f"MINRES it={minres_solver.num_iter} info={minres_solver.info}"
            if minres_solver.info != 0:
                self._warn_inner_nonconvergence("MINRES", minres_solver.info)
        else:
            precond_oper = scipy.sparse.linalg.LinearOperator(
                (system_size, system_size), matvec=precond_current,
                dtype=np.float64)  # type: ignore[arg-type]
            atol_eff = self.gmres_sigma * rhs_norm

            def count_iteration(_):
                self.last_linear_iters += 1

            # "pr_norm" calls back once per inner iteration and keeps maxiter
            # in restart cycles.
            delta, gmres_info = scipy.sparse.linalg.gmres(
                mat_j, rhs, x0=delta0, atol=atol_eff, rtol=0.0,
                M=precond_oper, maxiter=self.linear_max_iter,
                callback=count_iteration, callback_type="pr_norm")
            inner_info = f"GMRES info={gmres_info}"
            if gmres_info != 0:
                self._warn_inner_nonconvergence("GMRES", gmres_info)

        delta = as_vector(delta)
        dy = delta[:N_y]
        du = delta[N_y:N_y + N_u]
        dp = delta[N_y + N_u:2 * N_y + N_u]
        dlam_active = delta[2 * N_y + N_u:]

        # Inactive multipliers are set to zero by the step.
        dmu = np.zeros(N_u, dtype=np.float64)
        if num_active > 0:
            dmu[where_active] = dlam_active
        inactive_mask = np.ones(N_u, dtype=bool)
        if num_active > 0:
            inactive_mask[where_active] = False
        dmu[inactive_mask] = -lam_prev[inactive_mask]

        self._log(
            f"    [step] solved ({inner_info})  ||delta_w||="
            f"{float(np.linalg.norm(np.concatenate((dy, du, dp, dmu)))):.3e}")

        return np.concatenate(
            (y_prev + dy, u_prev + du, p_prev + dp, lam_prev + dmu))

    # ------------------------------------------------------------------
    # KKT residual (stopping criterion)
    # ------------------------------------------------------------------
    def _phi_blocks(self, iter: NDArray):
        '''Return ``(y, u, p, mu)`` and the signed KKT residuals at ``iter``::

            r_y = J_y + e_yᵀ p
            r_u = J_u + e_uᵀ p + R mu
            r_p = e(y, u)
            r_c = u - clip_[a,b](u + mu / rho)

        with ``R = blkdiag(R_k)`` and ``rho = prox_param``.
        '''
        y, u, p, mu = self._slice_solution(iter)
        pde = self.problem.pde
        obj = self.problem.obj
        cc = self.problem.control_constraint

        r_y = (as_vector(obj.obj_grad_state(y, u))
               + as_vector(pde.apply_jac_state_T(y, u, p)))

        R_mu = self._apply_multiplier_coupling(mu)
        r_u = (as_vector(obj.obj_grad_control(y, u))
               + as_vector(pde.apply_jac_control_T(y, u, p)) + R_mu)

        r_p = pde.residual(y, u)

        if cc is None:
            r_c = np.zeros_like(u)
        else:
            lb_flat = as_vector(cc.lower_bound)
            ub_flat = as_vector(cc.upper_bound)
            r_c = u - np.clip(u + mu / self.prox_param, lb_flat, ub_flat)
        return y, u, p, mu, r_y, r_u, r_p, r_c

    def _native_stop(
        self, iter: NDArray, rtol: float, atol: float
    ) -> tuple[
        bool,
        float,
        tuple[float, float, float, float],
        dict[str, float],
    ]:
        '''Return ``(converged, max_norm, block_norms, metrics)`` of the native stop.

        Leaves solver state untouched.
        '''
        y, u, p, mu, r_y, r_u, r_p, r_c = self._phi_blocks(iter)
        res_y = float(np.linalg.norm(r_y, ord=np.inf))
        res_u = float(np.linalg.norm(r_u, ord=np.inf))
        res_p = float(np.linalg.norm(r_p, ord=np.inf))
        res_c = float(np.linalg.norm(r_c, ord=np.inf))

        n_p = p.shape[0]
        n_mu = mu.shape[0]
        n_u = u.shape[0]
        p_l1 = float(np.linalg.norm(p, ord=1))
        mu_l1 = float(np.linalg.norm(mu, ord=1))
        ref_y = p_l1 / n_p
        ref_u = (p_l1 + mu_l1) / (n_p + n_mu)
        ref_p = 1.0
        if self.problem.control_constraint is None:
            # mu = 0 and prox_param may be 0 here: avoid 0/0.
            target = u
        else:
            target = u + mu / self.prox_param
        ref_c = (
            float(np.linalg.norm(u, ord=1)) + float(np.linalg.norm(target, ord=1))
        ) / (2 * n_u)

        converged = (
            is_converged(res_y, ref_y, rtol, atol)
            and is_converged(res_u, ref_u, rtol, atol)
            and is_converged(res_p, ref_p, rtol, atol)
            and is_converged(res_c, ref_c, rtol, atol)
        )
        suffixes = ("y", "u", "p", "c")
        norms = (res_y, res_u, res_p, res_c)
        references = (ref_y, ref_u, ref_p, ref_c)
        relative = tuple(
            relative_quantity(value, reference)
            for value, reference in zip(norms, references)
        )
        targets = tuple(
            stopping_target(reference, rtol, atol) for reference in references
        )
        metrics = {
            "kkt_relative": float(max(relative)),
            "kkt_residual": float(max(norms)),
            **{
                f"kkt_res_{suffix}": float(value)
                for suffix, value in zip(suffixes, norms)
            },
            **{
                f"kkt_ref_{suffix}": float(value)
                for suffix, value in zip(suffixes, references)
            },
            **{
                f"kkt_tol_{suffix}": float(value)
                for suffix, value in zip(suffixes, targets)
            },
            **{
                f"kkt_relres_{suffix}": float(value)
                for suffix, value in zip(suffixes, relative)
            },
        }
        return (converged, max(res_y, res_u, res_p, res_c),
                (res_y, res_u, res_p, res_c), metrics)

    # ------------------------------------------------------------------
    # Multiplier coupling helpers
    # ------------------------------------------------------------------
    def _multiplier_coupling_block(self, k: int):
        '''Return the multiplier coupling ``R_k = pde.mass_mat_control_space[k]``.'''
        R_k = self.problem.pde.mass_mat_control_space[k]
        n_c_k = self.problem.pde.control_block_sizes[k]
        if R_k.shape != (n_c_k, n_c_k):
            raise ValueError(
                f"mass_mat_control_space[{k}] must be square of shape "
                f"({n_c_k}, {n_c_k}); got {R_k.shape}.")
        return R_k

    def _apply_multiplier_coupling(self, mu_concat: NDArray) -> NDArray:
        '''Return ``blkdiag(R_k) @ mu_concat``.'''
        out = np.zeros_like(mu_concat)
        offset = 0
        for k, n_c_k in enumerate(self.control_block_sizes):
            R_k = self._multiplier_coupling_block(k)
            out[offset:offset + n_c_k] = np.asarray(
                R_k @ mu_concat[offset:offset + n_c_k]).reshape(-1)
            offset += n_c_k
        return out

    def _apply_multiplier_coupling_active_to_active(
        self, v_concat: NDArray, where_active: NDArray
    ) -> NDArray:
        '''Return ``R_k[A_k, A_k] @ v_k[A_k]`` per block, in active-set order.'''
        out = np.zeros(len(where_active), dtype=np.float64)
        if len(where_active) == 0:
            return out
        starts = self.problem.pde.control_block_starts
        offsets_active = 0
        for k, n_c_k in enumerate(self.control_block_sizes):
            block_start = starts[k]
            block_end = block_start + n_c_k
            mask = (where_active >= block_start) & (where_active < block_end)
            local_active_global = where_active[mask]
            if local_active_global.size == 0:
                continue
            local_active = local_active_global - block_start
            R_k = self._multiplier_coupling_block(k)
            piece = np.asarray(
                R_k[:, local_active][local_active, :]
                @ v_concat[local_active_global]).reshape(-1)
            out[offsets_active:offsets_active + piece.size] = piece
            offsets_active += piece.size
        return out

    # ------------------------------------------------------------------
    # Newton-system right-hand side
    # ------------------------------------------------------------------
    def _get_residual(self, iter: NDArray) -> NDArray:
        '''Return the right-hand side ``-Phi`` of the update ``mat_j delta = -Phi``::

            [ -(J_y + e_yᵀ p) ;
              -(J_u + e_uᵀ p) - R P_Aᵀ lam_A ;
              -e(y, u) ;
              R_AA (b - u)_A ]

        The last block makes the step land on the active bound ``b_A``.  Uses
        the Jacobians cached by :meth:`_assemble_newton_system` at ``iter``.
        '''
        y, u, p, lam = self._slice_solution(iter)
        is_active, A_minus, A_plus, where_active = self.get_active_set(iter)
        N_u = self.num_control_dof
        obj = self.problem.obj
        pde = self.problem.pde
        cc = self.problem.control_constraint

        block1 = -(as_vector(obj.obj_grad_state(y, u))
                   + as_vector(self._E_y.T @ p))
        r_u_red = (as_vector(obj.obj_grad_control(y, u))
                   + as_vector(self._E_u.T @ p))
        block2 = -r_u_red
        if len(where_active) > 0:
            block_24 = self._build_multiplier_active_column(where_active)
            block2 = block2 - np.asarray(
                block_24 @ lam[where_active]).reshape(-1)
        block3 = -pde.residual(y, u)
        temp = np.zeros(N_u)
        if cc is not None:
            lb_flat = np.asarray(cc.lower_bound).reshape(-1)
            ub_flat = np.asarray(cc.upper_bound).reshape(-1)
            temp[A_minus] = lb_flat[A_minus] - u[A_minus]
            temp[A_plus] = ub_flat[A_plus] - u[A_plus]
        block4 = self._apply_multiplier_coupling_active_to_active(
            temp, where_active)

        return np.concatenate([block1, block2, block3, block4])

    # ------------------------------------------------------------------
    # Newton-system assembly
    # ------------------------------------------------------------------
    def _assemble_newton_system(
        self, y: NDArray, u: NDArray, p: NDArray, where_active: NDArray
    ):
        '''Assemble and return the Newton matrix::

            mat_j = [ A_yy    A_yu      e_yᵀ   0       ]
                    [ A_yuᵀ   A_uu      e_uᵀ   R P_Aᵀ  ]
                    [ e_y     e_u       0      0       ]
                    [ 0       R_AA P_A  0      0       ]

        with ``A = J'' + H(p)``.  Also caches the Jacobians, ``A_yy``/``A_uu``,
        the ``|A|`` surrogate with its ``mat_a_solver``, and ``mat_b``.
        '''
        obj = self.problem.obj
        pde = self.problem.pde
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        num_active = len(where_active)

        Jyy = scipy.sparse.csr_matrix(obj.obj_hess_state_state(y, u))
        Jyu = scipy.sparse.csr_matrix(obj.obj_hess_state_control(y, u))
        Juu = scipy.sparse.csr_matrix(obj.obj_hess_control_control(y, u))

        E_y =scipy.sparse.csr_matrix(pde.jac_state(y, u))
        E_u_blocks = [scipy.sparse.csr_matrix(B) for B in pde.jac_control(y, u)]
        E_u = (E_u_blocks[0] if len(E_u_blocks) == 1
               else scipy.sparse.hstack(E_u_blocks, format="csr"))
        self._E_y, self._E_u_blocks, self._E_u = E_y, E_u_blocks, E_u

        H_yy, H_yu, H_uu = pde.lagrangian_hess_blocks(y, u, p)
        A_yy = (Jyy + scipy.sparse.csr_matrix(H_yy)).tocsr()
        A_yu = (Jyu + scipy.sparse.csr_matrix(H_yu)).tocsr()
        A_uu = (Juu + scipy.sparse.csr_matrix(H_uu)).tocsr()
        self._A_yy, self._A_uu = A_yy, A_uu

        # H depends on p, so |A| is rebuilt every step; mat_a_solver and the
        # matched Schur must share it.
        self._block11 = self._build_block11(Jyy, Jyu, Juu, H_yy, H_yu, H_uu, y, u, p)
        self.mat_a_solver = self._block11.mat_a_solver

        mat_active = scipy.sparse.csr_matrix(
            (np.ones(num_active), (np.arange(num_active), where_active)),
            shape=(num_active, N_u))

        block_24 = self._build_multiplier_active_column(where_active)
        block_42 = self._build_multiplier_active_row(where_active)

        self.mat_b = scipy.sparse.bmat(
            [[E_y, E_u],
             [scipy.sparse.csr_matrix((num_active, N_y)), mat_active]]).tocsr()

        self.mat_j = scipy.sparse.bmat(
            [
                [A_yy,    A_yu,   E_y.T,  None],
                [A_yu.T,  A_uu,   E_u.T,  block_24],
                [E_y,     E_u,    None,   None],
                [None,    block_42, None, None],
            ]).tocsr()
        return self.mat_j

    @staticmethod
    def _safe_diag(mat) -> NDArray:
        '''Return the dense diagonal of a (possibly zero) sparse block.'''
        return np.asarray(scipy.sparse.csr_matrix(mat).diagonal()).reshape(-1)

    def _build_block11(self, Jyy, Jyu, Juu, H_yy, H_yu, H_uu, y, u, p):
        '''Build the floored ``|A|`` from the signed diagonals of ``J + H(p)``.

        The PDE part comes from ``pde.lagrangian_hess_lumps`` when supplied,
        else from the diagonal of ``H``.  The cross term is kept only for an
        aligned single-block distributed control (``N_u == N_y``) with
        ``offdiag_condensation`` on; otherwise the surrogate is diagonal.
        '''
        pde = self.problem.pde
        N_y = self.num_state_dof
        h_yy_lump, h_yu_lump, h_uu_lump = pde.lagrangian_hess_lumps(y, u, p)

        A_yy_diag = self._safe_diag(Jyy) + (
            h_yy_lump if h_yy_lump is not None else self._safe_diag(H_yy))
        A_uu_diag = self._safe_diag(Juu) + (
            h_uu_lump if h_uu_lump is not None else self._safe_diag(H_uu))

        aligned = (len(self.control_block_sizes) == 1
                   and self.control_block_sizes[0] == N_y)
        if aligned and self.offdiag_condensation:
            A_yu_diag = self._safe_diag(Jyu) + (
                h_yu_lump if h_yu_lump is not None else self._safe_diag(H_yu))
        else:
            A_yu_diag = None

        return build_block11_floored_surrogate(
            A_yy_diag=A_yy_diag,
            A_uu_diag=A_uu_diag,
            A_yu_diag=A_yu_diag,
            floor_eps=self.curvature_floor_eps,
        )

    def _build_multiplier_active_column(self, where_active: NDArray):
        '''Return the (2,4) block ``blkdiag(R_k P_{A_k}ᵀ)`` (N_u x |A|).'''
        N_u = self.num_control_dof
        num_active = len(where_active)
        if num_active == 0:
            return scipy.sparse.csr_matrix((N_u, 0))
        starts = self.problem.pde.control_block_starts
        col_pieces: list = []
        for k, n_c_k in enumerate(self.control_block_sizes):
            block_start = starts[k]
            block_end = block_start + n_c_k
            mask = (where_active >= block_start) & (where_active < block_end)
            local_global = where_active[mask]
            if local_global.size == 0:
                continue
            local = local_global - block_start
            R_k = self._multiplier_coupling_block(k)
            P_A_k_T = scipy.sparse.csr_matrix(
                (np.ones(local.size), (local, np.arange(local.size))),
                shape=(n_c_k, local.size))
            R_PT = scipy.sparse.csr_matrix(R_k @ P_A_k_T)
            above = block_start
            below = N_u - block_end
            slab = scipy.sparse.vstack(
                [scipy.sparse.csr_matrix((above, local.size)),
                 R_PT,
                 scipy.sparse.csr_matrix((below, local.size))],
                format="csr")
            col_pieces.append(slab)
        if len(col_pieces) == 0:
            return scipy.sparse.csr_matrix((N_u, 0))
        return scipy.sparse.hstack(col_pieces, format="csr")

    def _build_multiplier_active_row(self, where_active: NDArray):
        '''Return the (4,2) block ``blkdiag(R_k[A_k, A_k] P_{A_k})`` (|A| x N_u).'''
        N_u = self.num_control_dof
        num_active = len(where_active)
        if num_active == 0:
            return scipy.sparse.csr_matrix((0, N_u))
        starts = self.problem.pde.control_block_starts
        row_pieces: list = []
        for k, n_c_k in enumerate(self.control_block_sizes):
            block_start = starts[k]
            block_end = block_start + n_c_k
            mask = (where_active >= block_start) & (where_active < block_end)
            local_global = where_active[mask]
            if local_global.size == 0:
                continue
            local = local_global - block_start
            R_k = self._multiplier_coupling_block(k)
            R_AA = R_k[:, local][local, :]
            P_A_k = scipy.sparse.csr_matrix(
                (np.ones(local.size), (np.arange(local.size), local)),
                shape=(local.size, n_c_k))
            R_AA_P = scipy.sparse.csr_matrix(R_AA @ P_A_k)
            left = block_start
            right = N_u - block_end
            slab = scipy.sparse.hstack(
                [scipy.sparse.csr_matrix((local.size, left)),
                 R_AA_P,
                 scipy.sparse.csr_matrix((local.size, right))],
                format="csr")
            row_pieces.append(slab)
        if len(row_pieces) == 0:
            return scipy.sparse.csr_matrix((0, N_u))
        return scipy.sparse.vstack(row_pieces, format="csr")

    # ------------------------------------------------------------------
    # Newton-system preconditioner
    # ------------------------------------------------------------------
    def _get_default_newton_system_precond(
        self,
    ) -> Callable[[NDArray, NDArray], NDArray]:
        '''Return the default preconditioner ``(r, iter) -> z`` for ``mat_j``.

        The block preconditioner of the module docstring with ``|A|``,
        ``B = mat_b`` and ``S⁻¹`` applied by ``schur_system_precond``.  The
        multiplier block is rescaled by ``W_A = pde.control_lump_concat[A]``,
        the lumped stand-in for ``R_AA``.
        '''
        def newton_system_precond(
            residual: NDArray, iter_current: NDArray
        ) -> NDArray:
            _ = iter_current
            assert self.mat_a_solver is not None
            residual = as_vector(residual)
            N_y = self.num_state_dof
            N_u = self.num_control_dof
            num_active = residual.shape[0] - (2 * N_y + N_u)
            residual_scaled = residual.copy()
            W_A = np.empty(num_active)
            if num_active > 0:
                _, _, _, where_active = self.get_active_set(self.iter)
                W_diag = np.asarray(
                    self.problem.pde.control_lump_concat).reshape(-1)
                W_A = W_diag[where_active]
                residual_scaled[2 * N_y + N_u:] = (
                    residual[2 * N_y + N_u:] / W_A)

            r_1 = self.mat_a_solver(residual_scaled[:N_y + N_u])
            if self.linear_solver == "minres":
                r_2 = self.schur_system_precond(
                    residual_scaled[N_y + N_u:], iter_current)
                step = np.concatenate((r_1, r_2))
            else:
                r_2 = residual_scaled[N_y + N_u:] - self.mat_b @ r_1
                r_2 = -self.schur_system_precond(r_2, iter_current)
                step = np.concatenate(
                    (r_1 - self.mat_a_solver(self.mat_b.T @ r_2), r_2))
            if num_active > 0:
                step[2 * N_y + N_u:] = step[2 * N_y + N_u:] / W_A
            return step

        return newton_system_precond

    # ------------------------------------------------------------------
    # Matched-Schur preconditioner
    # ------------------------------------------------------------------
    def _get_default_schur_system_precond(
        self,
    ) -> Callable[[NDArray, NDArray], NDArray]:
        '''Return the matched Schur at the current Jacobians and ``|A|``.

        Returns the identity under ``"direct"`` or before the first assembly.
        '''
        if self.linear_solver == "direct" or self._block11 is None:
            return lambda r, iter_current: r

        is_active, _, _, where_active = self.get_active_set(self.iter)

        return build_matched_schur(
            absA_yy=self._block11.absA_yy,
            absA_uu=self._block11.absA_uu,
            absA_yu=self._block11.absA_yu,
            e_y=self._E_y,
            e_u_blocks=self._E_u_blocks,
            e_u_stacked=self._E_u,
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
