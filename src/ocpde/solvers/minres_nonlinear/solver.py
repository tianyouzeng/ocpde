"""Newton solver for unconstrained nonlinear-PDE OCPs.

Solves ``min J(y, u)  s.t.  e(y, u) = 0`` by an undamped inexact Newton
iteration on ``w = [y | u | p]``,

    mat_j(w) delta = -Phi(w),     w <- w + delta,

    Phi(w) = [ J_y(y,u) + e_y(y,u)^T p ]      mat_j = [ A_yy    A_yu   e_y^T ]
             [ J_u(y,u) + e_u(y,u)^T p ]              [ A_yu^T  A_uu   e_u^T ]
             [ e(y,u)                  ]              [ e_y     e_u    0     ]

with ``A = J'' + H(p)`` the objective Hessian plus the adjoint-contracted
Hessian of ``e``.  The inner solve stops at the relative residual
``inexactness_sigma``.  Convergence is local; ``init_state_solve`` only seeds
``y``.

``mat_j`` is symmetric iff ``A_yy`` and ``A_uu`` are: the cross pair is
assembled as a transpose pair, so a wrong ``A_yu`` convention goes undetected.
With ``|A|`` the floored absolute value of the curvature diagonals of ``A``,
``B = [e_y, e_u]`` and ``S`` a matched-Schur approximation of
``B |A|^{-1} B^T``, MINRES is preconditioned by ``diag(|A|^{-1}, +S^{-1})`` and
GMRES by ``[[I,-|A|^{-1}B^T],[0,I]] diag(|A|^{-1}, -S^{-1}) [[I,0],[-B|A|^{-1},I]]``.
The objective curvature diagonals come from the ``*_lump`` callbacks when given,
else from the assembled blocks; a bare consistent-mass diagonal under-scales the
lump by about 2 on P1.  The MINRES preconditioner is SPD only if the spatial
solves respect symmetry (a nonsymmetric ``e_y`` needs a transpose
``pde.adjoint_precond``), which ``minres_check_level`` probes.

The native stop tests ``r_y``, ``r_u``, ``r_p`` of ``Phi`` in ``L^inf`` against
``ref_y = ref_u = ||p||_1 / N_y`` and ``ref_p = 1``.  These references are weak
for a tiny adjoint, a boundary control or several control blocks; use
``kkt_residual_mode="hilbert"`` or ``atol > 0`` there.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Mapping
from timeit import default_timer as timer
from typing import Optional, Union

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
from numpy.typing import NDArray

from ...linalg.fem_hilbert_translater import FEMSpaceHilbertOp
from ...linalg.minres import MINRES
from ...problems.discrete import OCProblem
from ...problems.pde import PDENonlinear
from ...utils.stopping import is_converged, relative_quantity
from ..base import Solver, require_no_state_constraint
from ..callback import Callback, CallbackList
from ...utils.vector import as_vector
from ..kkt_hilbert import KKTStopCrit, make_kkt_criterion
from ..ssn_nonlinear._block11 import build_block11_floored_surrogate
from ..ssn_nonlinear._schur import build_matched_schur


class NewtonNonlinear(Solver):
    '''Newton solver for unconstrained nonlinear-PDE OCPs.

    :meth:`solve` returns ``[y | u | p]`` (length ``2*N_y + N_u``), with ``u``
    concatenated over ``pde.control_block_sizes``, and sets ``converged`` and
    ``stop_reason`` (``"converged"``, ``"max_iter"`` or ``"callback"``).  A
    failed MINRES check under ``linear_solver="auto"`` switches to GMRES for the
    rest of the solve.  An inner solve that misses its tolerance warns, and its
    step is taken.

    Parameters
    ----------
    problem : OCProblem
        Problem with a nonlinear PDE and no control box; a state constraint is
        rejected.
    iter_init : NDArray | dict, optional
        Initial ``[y, u, p]``, or a dict with any of ``y, u, p`` (missing
        blocks zero).  Zeros by default.
    max_iter : int
        Maximum number of Newton steps.
    rtol : float
        Relative tolerance of the test ``residual <= max(rtol * ref, atol)``.
    atol : float
        Absolute floor of that test.
    inexactness_sigma : float
        Relative tolerance of the inner Krylov solve against its initial
        residual (MINRES: in the preconditioner norm).
    linear_solver : {"auto", "minres", "gmres", "direct"}
        Inner solver.  ``"auto"`` uses MINRES while the ``minres_check_level``
        checks pass, else GMRES; ``"direct"`` is a sparse LU of the Newton
        matrix every step.
    linear_max_iter : int
        Iteration cap of the inner MINRES or GMRES solve.
    minres_check_level : {0, 1, 2}
        MINRES checks: ``0`` none; ``1`` a symmetry check of ``A_yy`` and
        ``A_uu`` every step and an SPD probe of the preconditioner at the
        first step; ``2`` both every step.  A failed check raises under
        ``"minres"``.
    newton_precond : callable, optional
        Preconditioner ``(r, iter) -> z`` replacing the default; it must be
        SPD under MINRES.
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
        control (``N_u = N_y``).
    record_history : bool
        Record an :class:`IterationHistory`.
    verbose : bool
        Per-step printing.
    callbacks : iterable of Callback
        Observers of the run (:mod:`ocpde.solvers.callback`).
        ``on_iteration`` gets ``[y, u, p]`` after Newton step ``k``;
        ``residual`` and ``relative_residual`` hold its stopping test and
        ``last_linear_iters`` its Krylov iterations (0 under ``"direct"``).
    '''

    def __init__(
        self,
        problem: OCProblem,
        iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]] = None,
        max_iter: int = 50,
        rtol: float = 1e-6,
        atol: float = 0.0,
        inexactness_sigma: float = 1e-3,
        linear_solver: str = "auto",
        linear_max_iter: int = 1000,
        minres_check_level: int = 1,
        newton_precond: Optional[Callable[[NDArray, NDArray], NDArray]] = None,
        kkt_residual_mode: str = "native",
        inner_product: Union[str, FEMSpaceHilbertOp] = "mass",
        complementarity_scale: float = 1.0,
        init_state_solve: bool = False,
        curvature_floor_eps: float = 1e-8,
        offdiag_condensation: bool = True,
        record_history: bool = False,
        verbose: bool = True,
        callbacks: Union[Iterable[Callback], CallbackList] = (),
    ):
        require_no_state_constraint(problem, "NewtonNonlinear")
        if problem.control_constraint is not None:
            raise ValueError(
                "NewtonNonlinear rejects problem.control_constraint; use "
                "SSNNonlinear for a control box."
            )
        pde = problem.pde
        if not isinstance(pde, PDENonlinear):
            raise TypeError(
                "NewtonNonlinear needs problem.pde to be a "
                f"PDENonlinear; got {type(pde).__name__}. Use "
                "MINRES or NewtonLinear for a linear PDE."
            )

        self.problem = problem
        self._callbacks = CallbackList(callbacks)
        self.max_iter = int(max_iter)
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be >= 1; got {max_iter!r}.")
        self.rtol = float(rtol)
        self.atol = float(atol)
        if self.rtol < 0.0 or self.atol < 0.0:
            raise ValueError(
                f"rtol and atol must be non-negative; got rtol={rtol!r}, "
                f"atol={atol!r}.")
        self.inexactness_sigma = float(inexactness_sigma)
        if not self.inexactness_sigma > 0.0:
            raise ValueError(
                "inexactness_sigma must be positive; got "
                f"{inexactness_sigma!r}.")
        self.linear_max_iter = int(linear_max_iter)
        if self.linear_max_iter < 1:
            raise ValueError(
                f"linear_max_iter must be >= 1; got {linear_max_iter!r}.")
        self.minres_check_level = int(minres_check_level)
        if self.minres_check_level not in (0, 1, 2):
            raise ValueError(
                "minres_check_level must be 0, 1 or 2; got "
                f"{minres_check_level!r}.")
        self.init_state_solve = bool(init_state_solve)
        self.curvature_floor_eps = float(curvature_floor_eps)
        if self.curvature_floor_eps < 0.0:
            raise ValueError(
                "curvature_floor_eps must be non-negative; got "
                f"{curvature_floor_eps!r}.")
        self.offdiag_condensation = bool(offdiag_condensation)
        self.record_history = bool(record_history)
        self.verbose = bool(verbose)

        self._linear_solver_request = linear_solver
        self.linear_solver = self._resolve_linear_solver(linear_solver)
        # The level-1 SPD probe runs only while this is set.
        self._first_minres_step = True

        self.num_state_dof = self.problem.pde.num_state_dof
        self.num_control_dof = self.problem.pde.num_control_dof
        self.control_block_sizes = self.problem.pde.control_block_sizes
        self._iter_size = 2 * self.num_state_dof + self.num_control_dof

        self.iter_init = self._normalize_iter_init(iter_init)

        self.mat_a_solver = None
        self._block11 = None
        self.mat_b = None
        self.mat_j = None
        # Per-step cache filled by _assemble_newton_system.
        self._E_y = None
        self._E_u_blocks = None
        self._E_u = None
        self._A_yy = None
        self._A_uu = None
        self.schur_system_precond: Optional[Callable] = None
        self._last_inner_info = 0
        self.last_linear_iters = 0

        self.iter = self.iter_init.copy()
        self.converged = False
        self.stop_reason: Optional[str] = None
        self.residual: float | None = None
        self.relative_residual: float | None = None
        self.history = None

        self.newton_system_precond = (
            self._get_default_newton_system_precond()
            if newton_precond is None
            else newton_precond
        )

        self.l1_mat_precond = (
            self.problem.pde.linearized_state_precond
            if self.problem.pde.linearized_state_precond is not None
            else None
        )
        self.l1_mat_cache: dict = {}

        if kkt_residual_mode not in ("native", "hilbert"):
            raise ValueError(
                f"kkt_residual_mode must be 'native' or 'hilbert' ('linear' "
                f"needs a linear PDE); got {kkt_residual_mode!r}."
            )
        self.kkt_residual_mode = kkt_residual_mode
        # Without a box the criterion's control block is the recovered
        # control stationarity.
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

        ``"auto"`` starts as MINRES; :meth:`step` checks its admissibility.
        '''
        if linear_solver not in ("auto", "minres", "gmres", "direct"):
            raise ValueError(
                f"linear_solver must be 'auto', 'minres', 'gmres' or 'direct'; "
                f"got {linear_solver!r}."
            )
        if linear_solver in ("direct", "gmres"):
            return linear_solver
        return "minres"

    def _nonsymmetric_diag_block(self, tol: float = 1e-8) -> Optional[str]:
        '''Return ``"A_yy"`` or ``"A_uu"`` if that block is not symmetric, else None.

        The cross pair is a transpose pair by construction, and the SPD probe
        tests only the preconditioner, so an asymmetric diagonal block would
        make MINRES silently invalid.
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
        self, system_size: int, iter_current: NDArray,
        n_probe: int = 2, tol: float = 1e-8,
    ) -> bool:
        '''Probe whether the realized block-diagonal preconditioner is SPD.

        Requires a relative ``|<x, P y> - <y, P x>|`` of at most ``tol`` and
        ``<x, P x> > 0`` on seeded random vectors.
        '''
        rng = np.random.default_rng(0)
        rel_sym = 0.0
        pos_min = np.inf
        for _ in range(n_probe):
            x = rng.standard_normal(system_size)
            y = rng.standard_normal(system_size)
            Px = as_vector(self.newton_system_precond(x, iter_current))
            Py = as_vector(self.newton_system_precond(y, iter_current))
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
                f"iter_init array length must be 2*num_state_dof + "
                f"num_control_dof = {self._iter_size}; got {arr.shape[0]}."
            )
        return arr.astype(np.float64, copy=False)

    # ------------------------------------------------------------------
    # Slicing helper
    # ------------------------------------------------------------------
    def _slice_solution(
        self, sol: NDArray
    ) -> tuple[NDArray, NDArray, NDArray]:
        '''Return the blocks ``(y, u, p)`` of a flat iterate.'''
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
        p = sol[N_y + N_u:]
        return y, u, p

    # ------------------------------------------------------------------
    # Top-level solve loop (undamped update-form Newton)
    # ------------------------------------------------------------------
    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def _warn_inner_nonconvergence(self, solver_name: str, info: int) -> None:
        '''Warn that the inner Krylov solve missed its tolerance (``info != 0``).'''
        warnings.warn(
            f"NewtonNonlinear: inner {solver_name} did not reach its "
            f"tolerance (info={info}); raise linear_max_iter, improve the "
            f"spatial preconditioner or use linear_solver='direct'.",
            RuntimeWarning,
            stacklevel=3,
        )

    def _kkt_report(
        self, iter_vec: NDArray
    ) -> tuple[bool, str, float, float]:
        '''Evaluate the stopping test and return ``(converged, label, res, rel)``.'''
        if self._hilbert_criterion is not None:
            y, u, p = self._slice_solution(iter_vec)
            res = self._hilbert_criterion.evaluate(y, u, p, self.rtol, self.atol)
            label = (
                f"||KKT_H||={res.residual:.3e} "
                f"(r_y={res.r_y_norm:.2e},r_p={res.r_p_norm:.2e},"
                f"r_c={res.r_c_norm:.2e})"
            )
            return (res.converged, label, float(res.residual),
                    float(res.relative_residual))
        converged, phi_res, phi_rel, (res_y, res_u, res_p) = self._native_stop(
            iter_vec, self.rtol, self.atol)
        label = (
            f"||Phi||={phi_res:.3e} "
            f"(r_y={res_y:.2e},r_u={res_u:.2e},r_p={res_p:.2e})"
        )
        return converged, label, phi_res, phi_rel

    def solve(self) -> NDArray:
        '''Run the Newton iteration and return the final ``[y, u, p]``.'''
        self._callbacks.solve_begin(self)
        N_y = self.num_state_dof
        iter_current = self.iter_init.copy()
        t0 = timer()

        if self.record_history:
            from ...diagnostics import IterationHistory
            self.history = IterationHistory()

        if self.init_state_solve:
            y0, u0, _ = self._slice_solution(iter_current)
            self._log("  [Newton-NL] seeding y via nonlinear state_solve(u0) ...")
            y0 = self.problem.pde.state_solve(u0, y0=y0)
            iter_current[:N_y] = y0

        converged, kkt_label0, merit, relative = self._kkt_report(iter_current)
        self._log(f"  [Newton-NL it 00]  {kkt_label0}")

        iter_next = iter_current
        stopped = False
        if converged:
            self._log("  [Newton-NL] initial iterate already satisfies the "
                      "KKT test; no Newton step taken.")
        else:
            for i in range(self.max_iter):
                iter_next = self.step(iter_current)
                converged, kkt_label, merit, relative = self._kkt_report(iter_next)
                self._log(f"  [Newton-NL it {i + 1:02d}]  {kkt_label}")
                if self.history is not None:
                    self.history.add(
                        iteration=i + 1, t_s=timer() - t0, merit=merit,
                        inner_info=float(self._last_inner_info),
                        inner_iters=float(self.last_linear_iters),
                    )
                iter_current = iter_next
                self.residual = float(merit)
                self.relative_residual = float(relative)
                stopped = self._callbacks.iteration(self, i + 1, iter_next)
                if converged or stopped:
                    break

        self.converged = bool(converged)
        self.stop_reason = ("converged" if converged
                            else "callback" if stopped else "max_iter")
        self.residual = float(merit)
        self.relative_residual = float(relative)
        self.iter = iter_next.copy()
        if self.history is not None:
            self.history.t_solve_s = timer() - t0
            self.history.stop_reason = self.stop_reason
        self._callbacks.solve_end(self)
        return iter_next

    # ------------------------------------------------------------------
    # Newton step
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
        y_prev, u_prev, p_prev = self._slice_solution(iter_prev)

        N_y = self.num_state_dof
        N_u = self.num_control_dof
        system_size = self._iter_size

        self._log("    [step] assembling Newton system ...")
        mat_j = self._assemble_newton_system(y_prev, u_prev, p_prev)
        self.schur_system_precond = self._get_default_schur_system_precond()
        precond_current = lambda r: self.newton_system_precond(r, iter_prev)

        # ``A_yy`` and ``A_uu`` move with the iterate, so a symmetric first step
        # does not certify later ones.  The probe must run while linear_solver
        # is "minres", so that it applies the block-diagonal branch.
        if self.linear_solver == "minres" and self.minres_check_level >= 1:
            bad_block = self._nonsymmetric_diag_block()
            if bad_block is not None:
                if self._linear_solver_request == "minres":
                    raise RuntimeError(
                        f"NewtonNonlinear: the {bad_block} block is not "
                        "symmetric, so MINRES is invalid; fix the objective "
                        "or PDE Hessian or use linear_solver='gmres' or "
                        "'direct'.")
                self._log(
                    f"    [step] {bad_block} block not symmetric; "
                    "falling back to GMRES.")
                self.linear_solver = "gmres"
            elif ((self.minres_check_level >= 2 or self._first_minres_step)
                  and not self._blockdiag_precond_is_spd(
                      system_size, iter_prev)):
                if self._linear_solver_request == "minres":
                    raise RuntimeError(
                        "NewtonNonlinear: the block-diagonal MINRES "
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

        self._log(
            f"    [step] solving (linear_solver={self.linear_solver}, "
            f"size={system_size}, ||rhs||={rhs_norm:.3e}) ...")

        if self.linear_solver == "direct":
            lu = scipy.sparse.linalg.splu(scipy.sparse.csc_matrix(mat_j))
            delta = lu.solve(rhs)
            self._last_inner_info = 0
            self.last_linear_iters = 0
            inner_info = "direct LU"
        elif self.linear_solver == "minres":
            euclidean = FEMSpaceHilbertOp(gram=None, size=system_size)
            minres_solver = MINRES(
                A=lambda v: mat_j @ as_vector(v),
                b=rhs,
                space=euclidean,
                precond=precond_current,
                initial=delta0,
                rtol=self.inexactness_sigma,
                atol=0.0,
                max_iter=self.linear_max_iter,
            )
            delta = as_vector(minres_solver.solve())
            self._last_inner_info = int(minres_solver.info)
            self.last_linear_iters = int(minres_solver.num_iter)
            inner_info = f"MINRES it={minres_solver.num_iter} info={minres_solver.info}"
            if minres_solver.info != 0:
                self._warn_inner_nonconvergence("MINRES", minres_solver.info)
        else:
            precond_oper = scipy.sparse.linalg.LinearOperator(
                (system_size, system_size), matvec=precond_current,
                dtype=np.float64)  # type: ignore[arg-type]
            atol_eff = self.inexactness_sigma * rhs_norm
            self.last_linear_iters = 0

            def count_iteration(_):
                self.last_linear_iters += 1

            # "pr_norm" calls back once per inner iteration and keeps maxiter
            # in restart cycles.
            delta, gmres_info = scipy.sparse.linalg.gmres(
                mat_j, rhs, x0=delta0, atol=atol_eff, rtol=0.0,
                M=precond_oper, maxiter=self.linear_max_iter,
                callback=count_iteration, callback_type="pr_norm")
            self._last_inner_info = int(gmres_info)
            inner_info = f"GMRES info={gmres_info}"
            if gmres_info != 0:
                self._warn_inner_nonconvergence("GMRES", gmres_info)

        delta = as_vector(delta)
        self._log(
            f"    [step] solved ({inner_info})  ||delta_w||="
            f"{float(np.linalg.norm(delta)):.3e}")

        return iter_prev + delta

    # ------------------------------------------------------------------
    # KKT residual and native stop
    # ------------------------------------------------------------------
    def _phi_blocks(self, iter: NDArray):
        '''Return ``(y, u, p)`` and the signed KKT residuals ``(r_y, r_u, r_p)``.

        ``r_y = J_y + e_y^T p``, ``r_u = J_u + e_u^T p``, ``r_p = e(y, u)``.
        '''
        y, u, p = self._slice_solution(iter)
        pde = self.problem.pde
        obj = self.problem.obj

        r_y = (as_vector(obj.obj_grad_state(y, u))
               + as_vector(pde.apply_jac_state_T(y, u, p)))
        r_u = (as_vector(obj.obj_grad_control(y, u))
               + as_vector(pde.apply_jac_control_T(y, u, p)))
        r_p = pde.residual(y, u)
        return y, u, p, r_y, r_u, r_p

    def _native_stop(
        self, iter: NDArray, rtol: float, atol: float
    ) -> tuple[bool, float, float, tuple[float, float, float]]:
        '''Return ``(converged, residual, relative_residual, block_norms)``.

        The native per-block test of the module docstring.
        '''
        y, u, p, r_y, r_u, r_p = self._phi_blocks(iter)
        res_y = float(np.linalg.norm(r_y, ord=np.inf))
        res_u = float(np.linalg.norm(r_u, ord=np.inf))
        res_p = float(np.linalg.norm(r_p, ord=np.inf))

        n_p = p.shape[0]
        p_l1 = float(np.linalg.norm(p, ord=1))
        ref_y = p_l1 / n_p
        ref_u = p_l1 / n_p
        ref_p = 1.0

        converged = (
            is_converged(res_y, ref_y, rtol, atol)
            and is_converged(res_u, ref_u, rtol, atol)
            and is_converged(res_p, ref_p, rtol, atol)
        )
        relative = max(relative_quantity(res_y, ref_y),
                      relative_quantity(res_u, ref_u),
                      relative_quantity(res_p, ref_p))
        return (converged, max(res_y, res_u, res_p), relative,
                (res_y, res_u, res_p))

    # ------------------------------------------------------------------
    # Newton system
    # ------------------------------------------------------------------
    def _get_residual(self, iter: NDArray) -> NDArray:
        '''Return the right-hand side ``-Phi(iter)`` of the Newton update.

        Uses the Jacobians cached by :meth:`_assemble_newton_system`, which must
        have run at the same iterate.
        '''
        y, u, p = self._slice_solution(iter)
        obj = self.problem.obj
        pde = self.problem.pde

        block1 = -(as_vector(obj.obj_grad_state(y, u))
                   + as_vector(self._E_y.T @ p))
        block2 = -(as_vector(obj.obj_grad_control(y, u))
                   + as_vector(self._E_u.T @ p))
        block3 = -pde.residual(y, u)
        return np.concatenate([block1, block2, block3])

    def _assemble_newton_system(self, y: NDArray, u: NDArray, p: NDArray):
        '''Assemble and return ``mat_j`` at ``(y, u, p)``.

        Also builds ``|A|`` and ``mat_b = [e_y, e_u]`` and caches the Jacobians
        for the Schur factor and :meth:`_get_residual`.
        '''
        obj = self.problem.obj
        pde = self.problem.pde

        Jyy = scipy.sparse.csr_matrix(obj.obj_hess_state_state(y, u))
        Jyu = scipy.sparse.csr_matrix(obj.obj_hess_state_control(y, u))
        Juu = scipy.sparse.csr_matrix(obj.obj_hess_control_control(y, u))

        E_y = scipy.sparse.csr_matrix(pde.jac_state(y, u))
        E_u_blocks = [scipy.sparse.csr_matrix(B) for B in pde.jac_control(y, u)]
        E_u = (E_u_blocks[0] if len(E_u_blocks) == 1
               else scipy.sparse.hstack(E_u_blocks, format="csr"))
        self._E_y, self._E_u_blocks, self._E_u = E_y, E_u_blocks, E_u

        H_yy, H_yu, H_uu = pde.lagrangian_hess_blocks(y, u, p)
        A_yy = (Jyy + scipy.sparse.csr_matrix(H_yy)).tocsr()
        A_yu = (Jyu + scipy.sparse.csr_matrix(H_yu)).tocsr()
        A_uu = (Juu + scipy.sparse.csr_matrix(H_uu)).tocsr()
        self._A_yy, self._A_uu = A_yy, A_uu

        # The Schur builder must see the same |A| as mat_a_solver.
        self._block11 = self._build_block11(Jyy, Jyu, Juu, H_yy, H_yu, H_uu, y, u, p)
        self.mat_a_solver = self._block11.mat_a_solver

        self.mat_b = scipy.sparse.hstack([E_y, E_u], format="csr")

        self.mat_j = scipy.sparse.bmat(
            [
                [A_yy,    A_yu,  E_y.T],
                [A_yu.T,  A_uu,  E_u.T],
                [E_y,     E_u,   None],
            ]).tocsr()
        return self.mat_j

    @staticmethod
    def _safe_diag(mat) -> NDArray:
        '''Return the dense diagonal of a (possibly zero) sparse block.'''
        return np.asarray(scipy.sparse.csr_matrix(mat).diagonal()).reshape(-1)

    @staticmethod
    def _objective_lump(fn, y, u, expected_len: int, name: str) -> Optional[NDArray]:
        '''Return an objective ``*_lump`` callback's value, or None without one.'''
        if fn is None:
            return None
        vec = as_vector(fn(y, u))
        if vec.shape[0] != expected_len:
            raise ValueError(
                f"{name} must have length {expected_len}; got {vec.shape[0]}.")
        return vec

    def _build_block11(self, Jyy, Jyu, Juu, H_yy, H_yu, H_uu, y, u, p):
        '''Build the floored ``|A|`` from the signed diagonals of ``J + H(p)``.

        Each side takes its lump when given, else the assembled diagonal; the
        objective has no ``yu`` lump, so the cross term uses ``diag(J_yu)``.  The
        cross term is kept only for an aligned single-block control with
        ``offdiag_condensation`` on; otherwise the surrogate is diagonal.
        '''
        pde = self.problem.pde
        obj = self.problem.obj
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        h_yy_lump, h_yu_lump, h_uu_lump = pde.lagrangian_hess_lumps(y, u, p)

        j_yy = self._objective_lump(
            obj.obj_hess_state_state_lump, y, u, N_y, "obj_hess_state_state_lump")
        j_uu = self._objective_lump(
            obj.obj_hess_control_control_lump, y, u, N_u,
            "obj_hess_control_control_lump")

        A_yy_diag = (j_yy if j_yy is not None else self._safe_diag(Jyy)) + (
            h_yy_lump if h_yy_lump is not None else self._safe_diag(H_yy))
        A_uu_diag = (j_uu if j_uu is not None else self._safe_diag(Juu)) + (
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

    # ------------------------------------------------------------------
    # Default Newton-system preconditioner
    # ------------------------------------------------------------------
    def _get_default_newton_system_precond(
        self,
    ) -> Callable[[NDArray, NDArray], NDArray]:
        '''Return the default preconditioner ``(r, iter) -> z`` for ``mat_j``.

        The block preconditioner of the module docstring, with ``S^{-1}``
        applied by ``schur_system_precond``.
        '''
        def newton_system_precond(
            residual: NDArray, iter_current: NDArray
        ) -> NDArray:
            _ = iter_current
            assert self.mat_a_solver is not None
            residual = as_vector(residual)
            N_y = self.num_state_dof
            N_u = self.num_control_dof

            r_1 = self.mat_a_solver(residual[:N_y + N_u])
            if self.linear_solver == "minres":
                r_2 = self.schur_system_precond(
                    residual[N_y + N_u:], iter_current)
                return np.concatenate((r_1, r_2))
            r_2 = residual[N_y + N_u:] - self.mat_b @ r_1
            r_2 = -self.schur_system_precond(r_2, iter_current)
            return np.concatenate(
                (r_1 - self.mat_a_solver(self.mat_b.T @ r_2), r_2))

        return newton_system_precond

    # ------------------------------------------------------------------
    # Matched-Schur preconditioner
    # ------------------------------------------------------------------
    def _get_default_schur_system_precond(
        self,
    ) -> Callable[[NDArray, NDArray], NDArray]:
        '''Return the matched Schur at the current Jacobians and ``|A|``.

        Built with an empty active set.  Returns the identity under
        ``"direct"`` or before the first assembly.
        '''
        if self.linear_solver == "direct" or self._block11 is None:
            return lambda r, iter_current: r

        N_u = self.num_control_dof
        return build_matched_schur(
            absA_yy=self._block11.absA_yy,
            absA_uu=self._block11.absA_uu,
            absA_yu=self._block11.absA_yu,
            e_y=self._E_y,
            e_u_blocks=self._E_u_blocks,
            e_u_stacked=self._E_u,
            num_state_dof=self.num_state_dof,
            num_control_dof=N_u,
            control_block_sizes=self.control_block_sizes,
            control_block_starts=self.problem.pde.control_block_starts,
            is_active=np.zeros(N_u, dtype=np.float64),
            where_active=np.zeros(0, dtype=int),
            l1_mat_precond=self.l1_mat_precond,
            adjoint_precond=getattr(self.problem.pde, "adjoint_precond", None),
            l1_mat_cache=self.l1_mat_cache,
        )
