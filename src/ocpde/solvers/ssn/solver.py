"""Semismooth Newton solver for linear-PDE OCPs with a control box.

Solves ``min J(y, u)  s.t.  K y = M u + f,  a <= u <= b`` with
``M u = sum_k M_k u_k`` by a primal-dual active-set iteration on
``[y | u | p | lam]``.  With ``rho = prox_param``, a control DOF is active at
``a`` where ``lam + rho (u - a) < 0`` and at ``b`` where
``lam + rho (u - b) > 0``.  One step solves the KKT system linearized at the
current iterate (exact for a quadratic ``J``) for the next iterate, with ``u``
fixed to its bound on the active set and ``lam = 0`` off it.

The Newton matrix is symmetric iff every control mass
``R_k = pde.mass_mat_control_space[k]`` is diagonal.  With ``A`` the objective
Hessian, ``B`` the constraint rows and ``S`` a matched-Schur approximation of
``B A⁻¹ Bᵀ``, GMRES is preconditioned by
``[[I,-A⁻¹Bᵀ],[0,I]] diag(A⁻¹, -S⁻¹) [[I,0],[-BA⁻¹,I]]`` and MINRES by
``diag(A⁻¹, +S⁻¹)``.  The spatial factor of ``S`` is handed to
``pde.precond``, and its transpose solve to ``pde.adjoint_precond`` when
wired.  The MINRES preconditioner is SPD only if these solves respect
symmetry (a symmetric ``K`` with a symmetric V-cycle, or a nonsymmetric ``K``
with a transpose ``pde.adjoint_precond`` or a direct solve), which is probed
numerically.

``S`` needs a block-diagonal objective Hessian with both lumps; otherwise its
block of the preconditioner is the identity.  ``linear_solver="direct"``
cannot factor a space-time Newton matrix.

The native stop tests each block of :meth:`SSNLinear._phi_blocks` in
``L^inf`` against

    Ref_y = ||p||_1 / N_y,    Ref_u = (||p||_1 + ||lam||_1) / (N_y + N_u),
    Ref_p = 1,                Ref_c = (||u||_1 + ||u + lam/rho||_1) / (2 N_u).
"""

import numpy as np
import scipy.sparse

from ocpde.linalg.direct import lu_factor
from ocpde.linalg.fem_hilbert_translater import FEMSpaceHilbertOp
from ocpde.linalg.minres import MINRES
from ocpde.problems.discrete import OCProblem
from ocpde.solvers.base import Solver, require_no_state_constraint
from ocpde.solvers.callback import Callback, CallbackList
from ocpde.solvers.kkt_hilbert import (
    KKTStopCrit,
    make_kkt_criterion,
)
from ocpde.utils.stopping import (
    is_converged,
    relative_quantity,
    stopping_target,
)
from ocpde.utils.vector import as_vector

from numpy.typing import NDArray
from collections.abc import Callable, Iterable, Mapping
from typing import Optional, Union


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


class SSNLinear(Solver):
    '''Semismooth Newton solver for linear-PDE OCPs with a control box.

    :meth:`solve` returns ``[y | u | p | lam]`` (length ``2*N_y + 2*N_u``),
    with ``u`` and ``lam`` concatenated over ``pde.control_block_sizes``.
    Without a control box the active set is empty, ``lam`` stays zero and the
    Newton system is the ``[y, u, p]`` saddle.  A failed MINRES check under
    ``linear_solver="auto"`` switches to GMRES for the rest of the solve.
    ``stop_reason`` is ``"converged"``, ``"max_iter"`` or ``"callback"``.

    Parameters
    ----------
    problem : OCProblem
        Problem with a linear PDE; the control box is optional and a state
        constraint is rejected.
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
        Relative tolerance of the inner Krylov solve against its warm-started
        initial residual (MINRES: in the preconditioner norm).
    linear_solver : {"auto", "minres", "gmres", "direct"}
        Inner solver.  ``"minres"`` needs every ``R_k`` diagonal; ``"auto"``
        picks it when admissible and the checks pass, else ``"gmres"``;
        ``"direct"`` is a sparse LU of the Newton matrix every step.
    linear_max_iter : int
        Iteration cap of the inner MINRES solve.
    minres_check_level : {0, 1, 2}
        MINRES checks: ``0`` none; ``1`` a symmetry check of ``J_yy`` and
        ``J_uu`` every step and an SPD probe of the preconditioner at the
        first step; ``2`` both every step.  A failed check raises under
        ``"minres"``.
    newton_precond : callable, optional
        Preconditioner ``(r, iter) -> z`` replacing the default; it must be
        SPD under MINRES.
    clip_control : bool
        On convergence, clip the returned ``u`` to the box.
    kkt_residual_mode : {"native", "hilbert", "linear"}
        Stopping test: the native per-block test (module docstring), the
        function-space KKT criterion, or its linear-PDE variant with state
        reference ``||K y|| + ||M u|| + ||f||``.
    inner_product : {"mass", "euclidean"} | FEMSpaceHilbertOp
        Control inner product of the ``"hilbert"``/``"linear"`` criterion.
    complementarity_scale : float
        Step ``c`` of the KKT control block ``u - clip(u + mu/c)`` of the
        ``"hilbert"``/``"linear"`` criterion.
    init_state_solve : bool
        Seed ``y_0 = pde.solve(u_0)``; for a quadratic ``J`` this changes only
        the inner warm start.
    verbose : bool
        Per-iteration printing.
    schur_factor_form : {"scaled", "shifted"}
        Operator handed to ``pde.precond`` by the matched Schur:
        ``D_s K D_s + diag(tau)`` or ``K + diag(shift)``.  Both give the same
        preconditioner (:meth:`_build_schur_precond_general`).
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
        linear_solver: str = "auto",
        linear_max_iter: int = 1000,
        minres_check_level: int = 1,
        newton_precond: Optional[Callable[[NDArray, NDArray], NDArray]] = None,
        clip_control: bool = False,
        kkt_residual_mode: str = "native",
        inner_product: Union[str, FEMSpaceHilbertOp] = "mass",
        complementarity_scale: float = 1.0,
        init_state_solve: bool = False,
        verbose: bool = True,
        schur_factor_form: str = "scaled",
        callbacks: Union[Iterable[Callback], CallbackList] = (),
    ):
        require_no_state_constraint(problem, "SSNLinear")
        self.problem = problem
        self._callbacks = CallbackList(callbacks)
        self.prox_param = prox_param
        self.max_iter = max_iter
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.gmres_sigma = gmres_sigma
        self.linear_max_iter = int(linear_max_iter)
        self.minres_check_level = int(minres_check_level)
        if self.minres_check_level not in (0, 1, 2):
            raise ValueError(
                "minres_check_level must be 0, 1 or 2; got "
                f"{minres_check_level!r}.")
        self.init_state_solve = bool(init_state_solve)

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

        self.mat_a = None
        self.mat_a_solver = None
        # Diagonal Hessian blocks of the current mat_j, for the symmetry check.
        self._J_yy = None
        self._J_uu = None

        self.iter = self.iter_init.copy()
        self.clip_control = clip_control
        self.verbose = bool(verbose)
        # last_kkt: a KKTResult in hilbert/linear mode, else the native
        # tuple (converged, max_norm, (res_y, res_u, res_p, res_c)).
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
        # Rebuilt every step, and only for the default newton_precond.
        self.schur_system_precond: Optional[
            Callable[[NDArray, NDArray], NDArray]
        ] = None

        self.l1_mat_precond = (
            self.problem.pde.precond
            if self.problem.pde.precond is not None
            else lambda L, x: scipy.sparse.linalg.spsolve(L, x)
        )
        self.l1_mat_cache: dict = {}

        if kkt_residual_mode not in ("native", "hilbert", "linear"):
            raise ValueError(
                f"kkt_residual_mode must be 'native', 'hilbert' or 'linear'; "
                f"got {kkt_residual_mode!r}."
            )
        self.kkt_residual_mode = kkt_residual_mode
        self._hilbert_criterion: Optional[KKTStopCrit] = (
            make_kkt_criterion(
                kkt_residual_mode,
                problem,
                inner_product=inner_product,
                complementarity_scale=complementarity_scale,
                callbacks=self._callbacks, owner=self,
            )
            if kkt_residual_mode in ("hilbert", "linear")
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
        if linear_solver in ("gmres", "direct"):
            return linear_solver
        if not self._control_mass_is_diagonal:
            if linear_solver == "minres":
                raise ValueError(
                    "linear_solver='minres' needs every "
                    "pde.mass_mat_control_space[k] diagonal; use 'gmres' or "
                    "'auto'."
                )
            return "gmres"
        return "minres"

    def _nonsymmetric_diag_block(self, tol: float = 1e-8) -> Optional[str]:
        '''Return ``"J_yy"`` or ``"J_uu"`` if that block is not symmetric, else None.

        Every other block pair of ``mat_j`` is a transpose pair by
        construction, and the SPD probe tests only the preconditioner, so an
        asymmetric Hessian would make MINRES silently invalid.
        '''
        for name, block in (("J_yy", self._J_yy), ("J_uu", self._J_uu)):
            if block is None:
                continue
            block = scipy.sparse.csr_matrix(block)
            scale = abs(block).max() if block.nnz else 0.0
            if scale == 0.0:
                continue
            asym = abs(block - block.T).max()
            if asym > tol * scale:
                return name
        return None

    def _blockdiag_precond_is_spd(
        self,
        system_size: int,
        precond: Callable[[NDArray], NDArray],
        n_probe: int = 2,
        tol: float = 1e-8,
    ) -> bool:
        '''Probe whether the realized block-diagonal preconditioner is SPD.

        Requires a relative ``|<x, P y> - <y, P x>|`` of at most ``tol`` and
        ``<x, P x> > 0`` on seeded random vectors.  A forward-only V-cycle on a
        nonsymmetric ``K`` is O(1) asymmetric, so ``tol`` separates it from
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
        u = sol[N_y : N_y + N_u]
        p = sol[N_y + N_u : 2 * N_y + N_u]
        lam = sol[2 * N_y + N_u :]
        return y, u, p, lam

    def get_active_set(
        self,
        iter: NDArray,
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
    def solve(self) -> NDArray:
        '''Run the Newton iteration and return the final ``[y, u, p, lam]``.'''
        self._callbacks.solve_begin(self)
        iter_current = self.iter_init.copy()
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        if self.init_state_solve:
            _, u0, _, _ = self._slice_solution(iter_current)
            if self.verbose:
                print("  [SSNLinear] seeding y via pde.solve(u0) ...")
            iter_current[:N_y] = as_vector(self.problem.pde.solve(u0))
        iter_next = iter_current.copy()
        converged = False
        stopped = False
        for i in range(self.max_iter):
            iter_next = self.step(iter_current)
            diff = float(np.linalg.norm(iter_next - iter_current))
            y, u, p, lam = self._slice_solution(iter_next)
            if self._hilbert_criterion is not None:
                res = self._hilbert_criterion.evaluate(
                    y, u, p, self.rtol, self.atol
                )
                converged = res.converged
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
                kkt_label = (
                    f"||KKT_H||={res.residual:.3e} "
                    f"(r_y={res.r_y_norm:.2e},r_p={res.r_p_norm:.2e},"
                    f"r_c={res.r_c_norm:.2e})"
                )
            else:
                converged, phi_res, (res_y, res_u, res_p, res_c), metrics = (
                    self._native_stop(iter_next, self.rtol, self.atol)
                )
                self.last_kkt = (
                    converged, phi_res, (res_y, res_u, res_p, res_c))
                self.relative_residual = metrics["kkt_relative"]
                self.metrics = metrics
                kkt_label = (
                    f"||Φ||={phi_res:.3e} "
                    f"(r_y={res_y:.2e},r_u={res_u:.2e},"
                    f"r_p={res_p:.2e},r_c={res_c:.2e})"
                )
            self.num_iters = i + 1
            if self.verbose:
                print(
                    f"  [SSNLinear it {i:02d}]  ||Δ||={diff:.3e}  {kkt_label}  "
                    f"||y||={np.linalg.norm(y):.3e}  "
                    f"||u||={np.linalg.norm(u):.3e}  "
                    f"||p||={np.linalg.norm(p):.3e}  "
                    f"||λ||={np.linalg.norm(lam):.3e}  "
                    f"u∈[{u.min():.4f},{u.max():.4f}]"
                )
            stopped = self._callbacks.iteration(self, i + 1, iter_next)
            if converged:
                if (self.clip_control
                        and self.problem.control_constraint is not None):
                    u_clipped = np.clip(
                        u,
                        self.problem.control_constraint.lower_bound,
                        self.problem.control_constraint.upper_bound,
                    )
                    iter_next[N_y : N_y + N_u] = u_clipped
                break
            if stopped:
                break
            iter_current = iter_next
        self.converged = bool(converged)
        self.stop_reason = ("converged" if converged
                            else "callback" if stopped else "max_iter")
        self.iter = iter_next.copy()
        self._callbacks.solve_end(self)
        return iter_next

    # ------------------------------------------------------------------
    # Single Newton step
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
        is_active, where_active_minus, where_active_plus, where_active = (
            self.get_active_set(iter_prev)
        )
        mat_j = self._assemble_newton_system(y_prev, u_prev, where_active)
        # The Schur factor depends on the active set; skip it when unused.
        if self._uses_default_newton_precond and self.linear_solver != "direct":
            self.schur_system_precond = (
                self._get_default_schur_system_precond()
            )
        # Every application in the step counts, the MINRES probe's included.
        self.last_precond_applications = 0

        def precond_current(r: NDArray) -> NDArray:
            self.last_precond_applications += 1
            return self.newton_system_precond(r, iter_prev)

        N_y = self.num_state_dof
        N_u = self.num_control_dof
        num_active = len(where_active)
        system_size = 2 * N_y + N_u + num_active

        # The probe must run while linear_solver is "minres", so that it
        # applies the block-diagonal branch.
        if self.linear_solver == "minres" and self.minres_check_level >= 1:
            bad_block = self._nonsymmetric_diag_block()
            if bad_block is not None:
                if self._linear_solver_request == "minres":
                    raise RuntimeError(
                        f"SSNLinear: the {bad_block} block is not symmetric, "
                        "so MINRES is invalid; fix the objective Hessian or "
                        "use linear_solver='gmres' or 'direct'."
                    )
                if self.verbose:
                    print(
                        f"  [SSNLinear] {bad_block} block not symmetric; "
                        "falling back to GMRES for the Newton solves."
                    )
                self.linear_solver = "gmres"
            elif ((self.minres_check_level >= 2 or self._first_minres_step)
                  and not self._blockdiag_precond_is_spd(
                      system_size, precond_current)):
                if self._linear_solver_request == "minres":
                    raise RuntimeError(
                        "SSNLinear: the block-diagonal MINRES preconditioner "
                        "is not SPD; wire a transpose pde.adjoint_precond or "
                        "use linear_solver='gmres'."
                    )
                if self.verbose:
                    print(
                        "  [SSNLinear] block-diagonal preconditioner is not SPD; "
                        "falling back to GMRES for the Newton solves."
                    )
                self.linear_solver = "gmres"
        self._first_minres_step = False

        residual = self._get_residual(iter_prev)
        w0 = np.concatenate((y_prev, u_prev, p_prev, lam_prev[where_active]))
        self.last_linear_iters = 0

        # Floor-free forcing: the warm start makes ||r0|| track the outer
        # residual, and an absolute floor would cap the reachable accuracy.
        if self.linear_solver == "direct":
            w = as_vector(lu_factor(mat_j)(residual))
        elif self.linear_solver == "minres":
            # Euclidean space: MINRES measures the forcing in the
            # preconditioner norm.
            euclidean = FEMSpaceHilbertOp(gram=None, size=system_size)
            minres_solver = MINRES(
                A=lambda v: mat_j @ as_vector(v),
                b=residual,
                space=euclidean,
                precond=precond_current,
                initial=w0,
                rtol=self.gmres_sigma,
                atol=0.0,
                max_iter=self.linear_max_iter,
            )
            w = as_vector(minres_solver.solve())
            self.last_linear_iters = int(minres_solver.num_iter)
        else:
            precond_current_oper = scipy.sparse.linalg.LinearOperator(
                (system_size, system_size),
                matvec=precond_current,  # type: ignore
                dtype=np.float64,  # type: ignore
            )
            r0_norm = float(np.linalg.norm(mat_j @ w0 - residual))
            atol_eff = self.gmres_sigma * r0_norm
            rtol_eff = 0.0

            def count_iteration(_):
                self.last_linear_iters += 1

            # "pr_norm" calls back once per inner iteration and keeps maxiter
            # in restart cycles.
            w, _ = scipy.sparse.linalg.gmres(
                mat_j,
                residual,
                x0=w0,
                atol=atol_eff,
                rtol=rtol_eff,
                M=precond_current_oper,
                callback=count_iteration,
                callback_type="pr_norm",
            )

        y_next = w[:N_y]
        u_next = w[N_y : N_y + N_u]
        p_next = w[N_y + N_u : 2 * N_y + N_u]
        lam_next = np.zeros_like(lam_prev)
        if num_active > 0:
            lam_next[where_active] = w[2 * N_y + N_u :]
        return np.concatenate((y_next, u_next, p_next, lam_next))

    # ------------------------------------------------------------------
    # KKT residual (stopping criterion)
    # ------------------------------------------------------------------
    def _phi_blocks(self, iter: NDArray):
        '''Return ``(y, u, p, mu)`` and the signed KKT residuals at ``iter``::

            r_y = J_y + Kᵀ p                     (adjoint equation)
            r_u = J_u - Mᵀ p + R mu              (control stationarity)
            r_p = K y - M u - f                  (state equation)
            r_c = u - clip_[a,b](u + mu / rho)   (complementarity)

        with ``R = blkdiag(R_k)`` and ``rho = prox_param``.
        '''
        y, u, p, mu = self._slice_solution(iter)
        cc = self.problem.control_constraint

        r_y = as_vector(self.problem.obj.obj_grad_state(y, u)) \
            + self.problem.pde.adjoint_lhs_mat @ p

        R_mu = self._apply_multiplier_coupling(mu)
        r_u = as_vector(self.problem.obj.obj_grad_control(y, u)) \
            - self.problem.pde.apply_control_T(p) \
            + R_mu

        r_p = self.problem.pde.lhs_mat @ y \
            - self.problem.pde.apply_control(u) \
            - as_vector(self.problem.pde.rhs_vec)

        if cc is None:
            r_c = np.zeros_like(u)
        else:
            lb_flat = as_vector(cc.lower_bound)
            ub_flat = as_vector(cc.upper_bound)
            r_c = u - np.clip(u + mu / self.prox_param, lb_flat, ub_flat)
        return y, u, p, mu, r_y, r_u, r_p, r_c

    def _compute_phi_residual(self, iter: NDArray) -> float:
        '''Return ``||(r_y, r_u, r_p, r_c)||_inf`` at ``iter``.'''
        *_, r_y, r_u, r_p, r_c = self._phi_blocks(iter)
        return float(
            np.linalg.norm(np.concatenate([r_y, r_u, r_p, r_c]), ord=np.inf)
        )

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
        return (
            converged,
            max(res_y, res_u, res_p, res_c),
            (res_y, res_u, res_p, res_c),
            metrics,
        )

    # ------------------------------------------------------------------
    # Multiplier coupling helper
    # ------------------------------------------------------------------
    def _multiplier_coupling_block(self, k: int):
        '''Return the multiplier coupling ``R_k = pde.mass_mat_control_space[k]``.

        This is the control-space Gram matrix, not the possibly rectangular
        ``pde.control_ops[k]``.
        '''
        R_k = self.problem.pde.mass_mat_control_space[k]
        n_c_k = self.problem.pde.control_block_sizes[k]
        if R_k.shape != (n_c_k, n_c_k):
            raise ValueError(
                f"mass_mat_control_space[{k}] must be square of shape "
                f"({n_c_k}, {n_c_k}); got {R_k.shape}."
            )
        return R_k

    def _apply_multiplier_coupling(self, mu_concat: NDArray) -> NDArray:
        '''Return ``blkdiag(R_k) @ mu_concat``.'''
        out = np.zeros_like(mu_concat)
        offset = 0
        for k, n_c_k in enumerate(self.control_block_sizes):
            R_k = self._multiplier_coupling_block(k)
            out[offset:offset + n_c_k] = np.asarray(
                R_k @ mu_concat[offset:offset + n_c_k]
            ).reshape(-1)
            offset += n_c_k
        return out

    # ------------------------------------------------------------------
    # Newton-system right-hand side
    # ------------------------------------------------------------------
    def _get_residual(self, iter: NDArray) -> NDArray:
        '''Return the right-hand side of ``mat_j w = rhs`` for the next iterate ``w``::

            rhs = [ J_yy y + J_yu u - J_y ;
                    J_yuᵀ y + J_uu u - J_u ;
                    f ;
                    R_AA b_A ]

        with ``b_A`` the active bound and the objective linearized at ``iter``.
        '''
        y, u, p, lam = self._slice_solution(iter)
        is_active, where_active_minus, where_active_plus, where_active = (
            self.get_active_set(iter)
        )
        N_u = self.num_control_dof
        temp = np.zeros(N_u)
        cc = self.problem.control_constraint
        if cc is not None:
            lb_flat = np.asarray(cc.lower_bound).reshape(-1)
            ub_flat = np.asarray(cc.upper_bound).reshape(-1)
            temp[where_active_minus] = lb_flat[where_active_minus]
            temp[where_active_plus] = ub_flat[where_active_plus]

        def _flat(v):
            return np.asarray(v).reshape(-1)

        Jyy = self.problem.obj.obj_hess_state_state(y, u)
        Jyu = self.problem.obj.obj_hess_state_control(y, u)
        Juu = self.problem.obj.obj_hess_control_control(y, u)

        R_temp_active = self._apply_multiplier_coupling_active_to_active(
            temp, where_active
        )

        return np.concatenate(
            [
                _flat(Jyy @ y + Jyu @ u) - _flat(self.problem.obj.obj_grad_state(y, u)),
                _flat(Jyu.T @ y + Juu @ u) - _flat(self.problem.obj.obj_grad_control(y, u)),
                _flat(self.problem.pde.rhs_vec),
                R_temp_active,
            ]
        )

    def _apply_multiplier_coupling_active_to_active(
        self,
        v_concat: NDArray,
        where_active: NDArray,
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
                R_k[:, local_active][local_active, :] @ v_concat[local_active_global]
            ).reshape(-1)
            out[offsets_active:offsets_active + piece.size] = piece
            offsets_active += piece.size
        return out

    # ------------------------------------------------------------------
    # Newton-system assembly
    # ------------------------------------------------------------------
    def _assemble_newton_system(
        self, y: NDArray, u: NDArray, where_active: NDArray
    ):
        '''Assemble and return the Newton matrix::

            mat_j = [ J_yy    J_yu      Kᵀ    0       ]
                    [ J_yuᵀ   J_uu     -Mᵀ    R P_Aᵀ  ]
                    [ K      -M         0     0       ]
                    [ 0       R_AA P_A  0     0       ]

        with ``M = pde.control_op_stacked``, ``R = blkdiag(R_k)`` and ``P_A``
        the active-set selector.  Also sets the preconditioner blocks
        ``mat_a = [[J_yy, J_yu], [J_yuᵀ, J_uu]]`` (rebuilt only for a
        non-constant Hessian), its solver ``mat_a_solver`` and ``mat_b``.
        '''
        if not self.problem.obj.is_obj_hess_const or self.mat_a is None:
            Jyy = self.problem.obj.obj_hess_state_state(y, u)
            Jyu = self.problem.obj.obj_hess_state_control(y, u)
            Juu = self.problem.obj.obj_hess_control_control(y, u)
            self.mat_a = scipy.sparse.bmat(
                [[Jyy, Jyu], [Jyu.T, Juu]]
            ).tocsr()
            self.mat_a_solver = (
                self.problem.obj.obj_hess_precond(y, u)
                if self.problem.obj.obj_hess_precond is not None
                else None
            )
            if self.mat_a_solver is None:
                # obj_hess_precond may decline (None) at degenerate lumps.
                self.mat_a_solver = lambda r: scipy.sparse.linalg.minres(self.mat_a, r)[0]

        N_y = self.num_state_dof
        N_u = self.num_control_dof
        num_active = len(where_active)

        mat_active = scipy.sparse.csr_matrix(
            (np.ones(num_active), (np.arange(num_active), where_active)),
            shape=(num_active, N_u),
        )

        K = self.problem.pde.lhs_mat
        K_T = self.problem.pde.adjoint_lhs_mat
        M_total = self.problem.pde.control_op_stacked

        block_24 = self._build_multiplier_active_column(where_active)
        block_42 = self._build_multiplier_active_row(where_active)

        # mat_b carries the plain selector P_A: the preconditioner replaces
        # R_AA by the lumped W_A (see _get_default_newton_system_precond).
        self.mat_b = scipy.sparse.bmat(
            [
                [K, -M_total],
                [scipy.sparse.csr_matrix((num_active, N_y)), mat_active],
            ]
        ).tocsr()

        Jyy = self.problem.obj.obj_hess_state_state(y, u)
        Jyu = self.problem.obj.obj_hess_state_control(y, u)
        Juu = self.problem.obj.obj_hess_control_control(y, u)
        self._J_yy, self._J_uu = Jyy, Juu
        self.mat_j = scipy.sparse.bmat(
            [
                [Jyy,    Jyu,    K_T,        None],
                [Jyu.T,  Juu,    -M_total.T, block_24],
                [K,      -M_total, None,     None],
                [None,   block_42, None,     None],
            ]
        ).tocsr()
        return self.mat_j

    def _build_multiplier_active_column(self, where_active: NDArray):
        '''Return the (2,4) block ``blkdiag(R_k P_{A_k}ᵀ)`` (N_u x |A|).'''
        N_u = self.num_control_dof
        num_active = len(where_active)
        if num_active == 0:
            return scipy.sparse.csr_matrix((N_u, 0))

        starts = self.problem.pde.control_block_starts
        col_blocks: list = []
        col_offset = 0
        # One (N_u, |A_k|) slab per block, in active-set order.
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
                shape=(n_c_k, local.size),
            )
            R_PT = scipy.sparse.csr_matrix(R_k @ P_A_k_T)
            above = block_start
            below = N_u - block_end
            slab = scipy.sparse.vstack(
                [
                    scipy.sparse.csr_matrix((above, local.size)),
                    R_PT,
                    scipy.sparse.csr_matrix((below, local.size)),
                ],
                format="csr",
            )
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
                shape=(local.size, n_c_k),
            )
            R_AA_P = scipy.sparse.csr_matrix(R_AA @ P_A_k)
            left = block_start
            right = N_u - block_end
            slab = scipy.sparse.hstack(
                [
                    scipy.sparse.csr_matrix((local.size, left)),
                    R_AA_P,
                    scipy.sparse.csr_matrix((local.size, right)),
                ],
                format="csr",
            )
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

        The block preconditioner of the module docstring with ``A = mat_a``,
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
                W_diag = np.asarray(self.problem.pde.control_lump_concat).reshape(-1)
                W_A = W_diag[where_active]
                residual_scaled[2 * N_y + N_u :] = residual[2 * N_y + N_u :] / W_A

            r_1 = self.mat_a_solver(residual_scaled[: N_y + N_u])
            if self.linear_solver == "minres":
                r_2 = self.schur_system_precond(
                    residual_scaled[N_y + N_u :], iter_current
                )
                step = np.concatenate((r_1, r_2))
            else:
                r_2 = residual_scaled[N_y + N_u :] - self.mat_b @ r_1
                r_2 = -self.schur_system_precond(r_2, iter_current)
                step = np.concatenate(
                    (r_1 - self.mat_a_solver(self.mat_b.T @ r_2), r_2)
                )
            if num_active > 0:
                step[2 * N_y + N_u :] = step[2 * N_y + N_u :] / W_A
            return step

        return newton_system_precond

    # ------------------------------------------------------------------
    # Matched-Schur preconditioner
    # ------------------------------------------------------------------
    def _get_default_schur_system_precond(
        self,
    ) -> Callable[[NDArray, NDArray], NDArray]:
        '''Return the matched-Schur preconditioner ``(r, iter) -> z``.

        Returns the identity without a block-diagonal Hessian and both lumps.
        :meth:`_build_schur_precond_single_block` serves one control block on
        the state DOFs with constant ``J_uu/J_yy`` and
        ``schur_factor_form="scaled"``; :meth:`_build_schur_precond_general`
        serves the rest.
        '''
        y, u, p, lam = self._slice_solution(self.iter)
        is_active, _, _, where_active = self.get_active_set(self.iter)

        if not (
            self.problem.obj.is_obj_hess_block_diagonal
            and self.problem.obj.obj_hess_control_control_lump is not None
            and self.problem.obj.obj_hess_state_state_lump is not None
        ):
            return lambda r, iter_current: r

        single_block_applicable = (
            len(self.control_block_sizes) == 1
            and self.control_block_sizes[0] == self.num_state_dof
            # The shifted form exists only in the general branch.
            and self.schur_factor_form == "scaled"
        )
        if single_block_applicable:
            # K diag(sigma) + diag(improd), sigma = sqrt(J_uu/J_yy), is
            # symmetric only for constant sigma; otherwise the MINRES
            # preconditioner would not be SPD.
            J_uu_vec = np.asarray(
                self.problem.obj.obj_hess_control_control_lump(y, u)
            ).reshape(-1)
            J_yy_vec = np.asarray(
                self.problem.obj.obj_hess_state_state_lump(y, u)
            ).reshape(-1)
            if np.all(J_yy_vec > 0.0) and np.all(J_uu_vec > 0.0):
                ratio = J_uu_vec / J_yy_vec
                single_block_applicable = bool(
                    np.allclose(ratio, ratio[0], rtol=1e-8, atol=0.0))
            else:
                # The general branch divides by J_uu, so zero control lumps
                # stay on this branch while J_yy > 0.
                single_block_applicable = bool(np.all(J_yy_vec > 0.0))
        if single_block_applicable:
            return self._build_schur_precond_single_block(y, u, is_active, where_active)
        return self._build_schur_precond_general(y, u, is_active, where_active)

    def _build_schur_precond_single_block(
        self,
        y: NDArray,
        u: NDArray,
        is_active: NDArray,
        where_active: NDArray,
    ) -> Callable[[NDArray, NDArray], NDArray]:
        '''Return the matched Schur for one control block on the state DOFs.

        The case ``M_1 = diag(M_lump)`` of :meth:`_build_schur_precond_general`,
        where ``w = J_uu``: ``mat_l1 = K diag(sqrt(J_uu/J_yy)) +
        diag(M_lump (1 - chi_A))`` and ``z_1 = pre_sᵀ(J_uu * pre_s(r_1))``.
        Requires constant ``J_uu/J_yy``.
        '''
        N_y = self.num_state_dof
        num_active = len(where_active)

        obj_hess_uu_diag = self.problem.obj.obj_hess_control_control_lump(y, u)
        obj_hess_yy_diag = self.problem.obj.obj_hess_state_state_lump(y, u)
        M_lump_vec = np.asarray(self.problem.pde.state_lump_diag).reshape(-1)
        J_uu_vec = np.asarray(obj_hess_uu_diag).reshape(-1)
        J_yy_vec = np.asarray(obj_hess_yy_diag).reshape(-1)
        ker_uu = J_uu_vec[where_active]

        improd = M_lump_vec.copy()
        improd[is_active.astype(bool)] = 0.0
        improd2 = np.sqrt(J_uu_vec) / np.sqrt(J_yy_vec)
        mat_l1 = self.problem.pde.lhs_mat @ scipy.sparse.diags(improd2) \
                 + scipy.sparse.diags(improd)

        adjoint_precond = getattr(self.problem.pde, "adjoint_precond", None)
        if self.l1_mat_cache.get("mat") is not mat_l1:
            self.l1_mat_cache.clear()
            self.l1_mat_cache["mat"] = mat_l1
            self.l1_mat_precond.set_matrix(mat_l1)
            if adjoint_precond is not None:
                adjoint_precond.set_matrix(mat_l1)
        pre_s = lambda x: self.l1_mat_precond.solve(np.asarray(x).reshape(-1, 1)).reshape(-1)
        # pde.adjoint_precond applies the transpose solve needed for a
        # nonsymmetric K; without it the forward solve is reused.
        if adjoint_precond is not None:
            pre_s_T = lambda x: adjoint_precond.solve(np.asarray(x).reshape(-1, 1)).reshape(-1)
        else:
            pre_s_T = pre_s

        mat_active = scipy.sparse.csr_matrix(
            (np.ones(num_active), (np.arange(num_active), where_active)),
            shape=(num_active, N_y),
        )
        mat_active_T = mat_active.T.tocsr()

        def schur_system_precond(
            residual: NDArray, iter_current: NDArray
        ) -> NDArray:
            residual = as_vector(residual)
            if residual.shape[0] != N_y + num_active:
                raise ValueError("Schur residual has invalid length.")
            r1_in = residual[:N_y]
            r2_in = residual[N_y:]
            r_1 = r1_in + M_lump_vec * (mat_active_T @ r2_in)
            z_1 = pre_s_T(J_uu_vec * pre_s(r_1))
            r_2 = ker_uu * r2_in + mat_active @ (M_lump_vec * z_1)
            return np.concatenate((z_1, r_2))

        return schur_system_precond

    def _build_schur_precond_general(
        self,
        y: NDArray,
        u: NDArray,
        is_active: NDArray,
        where_active: NDArray,
    ) -> Callable[[NDArray, NDArray], NDArray]:
        '''Return the matched Schur for any control layout (``M_k`` may be rectangular).

        Approximates

            S = K J_yy⁻¹ Kᵀ + M (I - Π_A) J_uu⁻¹ Mᵀ                      (1)

        by ``P = L diag(w)⁻¹ Lᵀ``, ``L = K diag(sigma) + diag(tau)``, with at
        each state DOF::

            beta         = diag(M Mᵀ)
            alpha        = diag(M J_uu⁻¹ Mᵀ)
            alpha_actdel = diag(M (I - Π_A) J_uu⁻¹ Mᵀ)
            w            = beta / alpha      (w_repr where alpha = 0)
            sigma        = sqrt(w / J_yy)
            tau          = sqrt(w * alpha_actdel)

        ``P`` reproduces both terms of (1), the second lumped:
        ``K diag(sigma²/w) Kᵀ + diag(tau²/w) = K J_yy⁻¹ Kᵀ +
        diag(alpha_actdel)``, plus the cross term ``K diag(sigma tau / w)``
        and its transpose.  ``P`` does not depend on ``w``, which only scales
        ``L``; at DOFs coupled to no control (``alpha = 0``) ``w_repr``, the
        mean of ``w`` over the coupled DOFs, keeps the rows of ``L`` from
        vanishing.

        ``L`` is nonsymmetric when ``sigma`` varies, which degrades AMG and GMG
        V-cycles, so ``pde.precond`` receives one of two equivalent factors:

        - ``"scaled"``: ``L_sym = D_s K D_s + diag(tau)``,
          ``D_s = diag(sqrt(sigma))``, and
          ``P⁻¹ = D_s L_sym⁻ᵀ diag(w/sigma) L_sym⁻¹ D_s``.
        - ``"shifted"``: ``F = K + diag(sqrt(J_yy * alpha_actdel))`` and
          ``P⁻¹ = F⁻ᵀ diag(J_yy) F⁻¹``.  A jump of ``J_yy`` becomes a
          nonnegative reaction shift here and a discontinuous diffusion
          coefficient in the scaled form.

        Requires strictly positive ``obj_hess_control_control_lump``.
        '''
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        num_active = len(where_active)
        starts = self.problem.pde.control_block_starts

        obj_hess_uu_concat = np.asarray(
            self.problem.obj.obj_hess_control_control_lump(y, u)
        ).reshape(-1)
        J_yy_vec = np.asarray(
            self.problem.obj.obj_hess_state_state_lump(y, u)
        ).reshape(-1)

        if obj_hess_uu_concat.shape[0] != N_u:
            raise ValueError(
                f"obj_hess_control_control_lump must have length N_u={N_u}; "
                f"got {obj_hess_uu_concat.shape[0]}."
            )
        if J_yy_vec.shape[0] != N_y:
            raise ValueError(
                f"obj_hess_state_state_lump must have length N_y={N_y}; "
                f"got {J_yy_vec.shape[0]}."
            )
        if np.any(obj_hess_uu_concat <= 0.0):
            raise ValueError(
                "SSNLinear: the matched-Schur preconditioner needs "
                "obj_hess_control_control_lump > 0; pass newton_precond "
                "otherwise."
            )

        chi_A_concat = is_active.astype(np.float64).reshape(-1)
        inv_Juu_inactive = (1.0 - chi_A_concat) / obj_hess_uu_concat
        inv_Juu_all = 1.0 / obj_hess_uu_concat

        beta = np.zeros(N_y, dtype=np.float64)
        alpha = np.zeros(N_y, dtype=np.float64)
        alpha_actdel = np.zeros(N_y, dtype=np.float64)
        for k, n_c_k in enumerate(self.control_block_sizes):
            sl = slice(starts[k], starts[k] + n_c_k)
            M_k = self.problem.pde.control_ops[k]
            M_k_sq = M_k.multiply(M_k)
            beta += np.asarray(M_k_sq @ np.ones(n_c_k)).reshape(-1)
            alpha += np.asarray(M_k_sq @ inv_Juu_all[sl]).reshape(-1)
            alpha_actdel += np.asarray(
                M_k_sq @ inv_Juu_inactive[sl]
            ).reshape(-1)

        if self.schur_factor_form == "shifted":
            # P⁻¹ = F⁻ᵀ diag(J_yy) F⁻¹, F = K + diag(shift).
            shift = np.sqrt(J_yy_vec * np.maximum(alpha_actdel, 0.0))
            mat_l1 = scipy.sparse.csr_matrix(
                self.problem.pde.lhs_mat + scipy.sparse.diags(shift))
            mid_weight = J_yy_vec
            factor_scale = None
        else:
            # w_repr = 1 only in the degenerate case of no coupled DOFs.
            coupled = alpha > 0.0
            w = np.empty(N_y, dtype=np.float64)
            if np.any(coupled):
                w[coupled] = beta[coupled] / alpha[coupled]
                w_repr = float(np.mean(w[coupled]))
            else:
                w_repr = 1.0
            w[~coupled] = w_repr

            sigma = np.sqrt(w / J_yy_vec)
            tau = np.sqrt(w * np.maximum(alpha_actdel, 0.0))

            # P⁻¹ = D_s L_sym⁻ᵀ diag(w/sigma) L_sym⁻¹ D_s.
            s_diag = np.sqrt(sigma)
            Ds = scipy.sparse.diags(s_diag)
            mat_l1 = (Ds @ self.problem.pde.lhs_mat @ Ds
                      + scipy.sparse.diags(tau))
            mid_weight = w / sigma
            factor_scale = s_diag

        adjoint_precond = getattr(self.problem.pde, "adjoint_precond", None)
        if self.l1_mat_cache.get("mat") is not mat_l1:
            self.l1_mat_cache.clear()
            self.l1_mat_cache["mat"] = mat_l1
            self.l1_mat_precond.set_matrix(mat_l1)
            if adjoint_precond is not None:
                adjoint_precond.set_matrix(mat_l1)
        pre_sym = lambda x: self.l1_mat_precond.solve(np.asarray(x).reshape(-1, 1)).reshape(-1)
        # pde.adjoint_precond applies the transpose solve needed for a
        # nonsymmetric K; without it the forward solve is reused.
        if adjoint_precond is not None:
            pre_sym_T = lambda x: adjoint_precond.solve(np.asarray(x).reshape(-1, 1)).reshape(-1)
        else:
            pre_sym_T = pre_sym

        if factor_scale is None:
            def factor_apply(r_1: NDArray) -> NDArray:
                return pre_sym_T(mid_weight * pre_sym(r_1))
        else:
            def factor_apply(r_1: NDArray) -> NDArray:
                return factor_scale * pre_sym_T(
                    mid_weight * pre_sym(factor_scale * r_1))

        # Active columns of M, shape (N_y, num_active).
        if num_active > 0:
            M_act = self.problem.pde.control_op_stacked[:, where_active].tocsr()
        else:
            M_act = scipy.sparse.csr_matrix((N_y, 0))

        ker_uu = obj_hess_uu_concat[where_active]

        def schur_system_precond(
            residual: NDArray, iter_current: NDArray
        ) -> NDArray:
            residual = as_vector(residual)
            if residual.shape[0] != N_y + num_active:
                raise ValueError("Schur residual has invalid length.")
            r1_in = residual[:N_y]
            r2_in = residual[N_y:]
            r_1 = r1_in + (np.asarray(M_act @ r2_in).reshape(-1) if num_active > 0 else 0.0)
            z_1 = factor_apply(r_1)
            if num_active > 0:
                r_2 = ker_uu * r2_in + np.asarray(M_act.T @ z_1).reshape(-1)
            else:
                r_2 = np.zeros(0, dtype=np.float64)
            return np.concatenate((z_1, r_2))

        return schur_system_precond
