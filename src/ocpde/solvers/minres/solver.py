"""MINRES and Newton solvers for unconstrained linear-PDE OCPs.

Solves ``min J(y, u)  s.t.  K y = M u + f`` with ``M = [M_1, ..., M_K]``.  For a
quadratic ``J``, :class:`MINRES` solves the symmetric saddle-point KKT system

    [ J_yy   J_yu   K^T  ] [y]   [ -J_y(0,0) ]
    [ J_uy   J_uu  -M^T  ] [u] = [ -J_u(0,0) ]
    [ K     -M      0    ] [p]   [ f         ]

once.  For a general smooth ``J``, :class:`NewtonLinear` solves
``A(w_k) delta = -r(w_k)`` by MINRES at each iterate ``w_k = [y_k, u_k, p_k]``,
with ``A(w_k)`` the saddle matrix above at ``(y_k, u_k)`` and ``r`` the signed
KKT residual, and takes the full step ``w_{k+1} = w_k + delta``.

The default preconditioner is ``diag(H^{-1}, S^{-1})``: a Chebyshev
semi-iteration on each diagonal Hessian block, and the matched Schur factor
``S ~= L diag(w)^{-1} L^T`` with ``L = K diag(sigma) + diag(tau)``, applied
through ``L_sym = D_s K D_s + diag(tau)``, ``D_s = diag(sqrt(sigma))``.
``pde.precond`` approximates ``L_sym^{-1}``, and ``pde.adjoint_precond`` its
transpose; without the latter ``K`` is taken symmetric, and MINRES stagnates on
a nonsymmetric ``K``.  Without ``pde.precond`` both solves are sparse LU.  The
default needs a block-diagonal objective Hessian with both lumps; otherwise the
preconditioner is the identity.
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
from ...linalg.minres import MINRES as MINRESKernel
from ...preconditioners.chebyshev import ChebyshevSemiIteration
from ...utils.stopping import is_converged, relative_quantity
from ...problems.discrete import OCProblem
from ...problems.pde.linear import PDELinear
from ..base import Solver, require_no_state_constraint
from ..callback import Callback, CallbackList
from ...utils.typing import SparseMatrix
from ...utils.vector import as_vector
from ..kkt_hilbert import KKTStopCrit, make_kkt_criterion


class MINRES(Solver):
    """Preconditioned MINRES solver for unconstrained linear-quadratic OCPs.

    :meth:`solve` returns ``[y | u | p]`` (length ``2*N_y + N_u``), with ``u``
    concatenated over ``pde.control_block_sizes``, and sets ``info`` (``0``
    converged, ``> 0`` not) and ``stop_reason`` (``"converged"``,
    ``"max_iter"`` or ``"callback"``).  Under a KKT ``kkt_residual_mode``,
    ``info = 0`` only when the KKT test fired.  Each :meth:`solve` restarts
    from ``iter_init``.

    Parameters
    ----------
    problem : OCProblem
        Problem with a linear PDE, a quadratic objective
        (``obj.is_obj_hess_const``) and no control box; a state constraint is
        rejected.
    iter_init : NDArray | dict, optional
        Initial ``[y, u, p]``, or a dict with any of ``y, u, p`` (missing
        blocks zero).  Zeros by default.
    max_iter : int
        Maximum number of MINRES iterations.
    rtol : float
        Relative tolerance of the test ``residual <= max(rtol * ref, atol)``;
        under ``"native"`` the residual is the preconditioned MINRES residual
        and ``ref`` its initial value.
    atol : float
        Absolute floor of that test.
    block_precond : callable, optional
        SPD preconditioner ``r -> z`` replacing the default.
    chebyshev : ChebyshevSemiIteration, optional
        Template whose ``num_iter``, ``lmin`` and ``lmax`` configure the
        Chebyshev blocks of the default preconditioner; ``None`` uses the
        library defaults.  Ignored with ``block_precond``.
    verbose : bool
        Print MINRES progress.
    record_history : bool
        Record an :class:`IterationHistory` with one merit per Krylov step:
        ``||b - A w|| / ||b||`` under ``"native"``, else the relative KKT
        residual.
    kkt_residual_mode : {"native", "hilbert", "linear"}
        Stopping test: the preconditioned MINRES residual, the function-space
        KKT criterion (one evaluation per Krylov step), or its linear-PDE
        variant with state reference ``||K y|| + ||M u|| + ||f||``.  The
        preconditioned residual can sit far below the KKT residual, so a tight
        ``"native"`` stop does not certify the KKT residual.
    inner_product : {"mass", "euclidean"} | FEMSpaceHilbertOp
        Control inner product of the ``"hilbert"``/``"linear"`` criterion.
    complementarity_scale : float
        Step ``c`` of the KKT control block ``u - clip(u + mu/c)`` of the
        ``"hilbert"``/``"linear"`` criterion.
    _skip_validation : bool
        Skip the quadratic-objective, linear-PDE and no-box checks, so that
        :class:`NewtonLinear` can use this class for assembly and
        preconditioning.
    callbacks : iterable of Callback
        Observers of the run (:mod:`ocpde.solvers.callback`).
        ``on_iteration`` gets ``[y, u, p]`` after Krylov step ``k``; no
        stopping-test attribute is current.  Under ``"native"`` the solver
        cannot see scipy's residual test, so a stop requested at the step where
        it passes reports ``"callback"``.
    """

    def __init__(
        self,
        problem: OCProblem,
        iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]] = None,
        max_iter: int = 200,
        rtol: float = 1e-8,
        atol: float = 0.0,
        block_precond: Optional[Callable[[NDArray], NDArray]] = None,
        chebyshev: Optional[ChebyshevSemiIteration] = None,
        verbose: bool = False,
        record_history: bool = False,
        kkt_residual_mode: str = "native",
        inner_product: Union[str, FEMSpaceHilbertOp] = "mass",
        complementarity_scale: float = 1.0,
        _skip_validation: bool = False,
        callbacks: Union[Iterable[Callback], CallbackList] = (),
    ):
        # Outside ``_skip_validation``: the guard then covers NewtonLinear too.
        require_no_state_constraint(problem, "MINRES")
        self.problem = problem
        self._callbacks = CallbackList(callbacks)
        self.num_state_dof = problem.pde.num_state_dof
        self.num_control_dof = problem.pde.num_control_dof
        self.control_block_sizes = problem.pde.control_block_sizes
        self._iter_size = 2 * self.num_state_dof + self.num_control_dof

        if not _skip_validation:
            self._validate_lq_problem(problem)

        self.iter_init = self._normalize_iter_init(iter_init)

        self.max_iter = int(max_iter)
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.user_block_precond = block_precond
        self.chebyshev = chebyshev
        self.verbose = bool(verbose)
        self.record_history = bool(record_history)
        self.history = None
        # Spatial solves in the Schur block: forward + transpose per application.
        self.n_K_solves = 0

        self.l1_mat_precond = problem.pde.precond
        self.l1_mat_precond_T = problem.pde.adjoint_precond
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

        self.iter: Optional[NDArray] = None
        self.info: Optional[int] = None
        self.stop_reason: Optional[str] = None
        self.residual: Optional[float] = None
        self.relative_residual: Optional[float] = None
        self.A: Optional[SparseMatrix] = None
        self.b: Optional[NDArray] = None

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_lq_problem(problem: OCProblem) -> None:
        """Raise unless ``J`` is quadratic, the PDE linear and ``u`` unconstrained."""
        obj = problem.obj
        if not obj.is_obj_hess_const:
            raise TypeError(
                "MINRES needs a quadratic objective (obj.is_obj_hess_const); "
                "use NewtonLinear otherwise."
            )
        if not isinstance(problem.pde, PDELinear):
            raise TypeError(
                "MINRES needs problem.pde to be a PDELinear; "
                f"got {type(problem.pde).__name__}."
            )
        if problem.control_constraint is not None:
            raise TypeError(
                "MINRES rejects problem.control_constraint; use SSNLinear "
                "for a control box."
            )

    def _can_build_default_precond(self) -> bool:
        """Return whether the objective Hessian is block diagonal with both lumps."""
        obj = self.problem.obj
        return (
            obj.is_obj_hess_block_diagonal
            and obj.obj_hess_state_state_lump is not None
            and obj.obj_hess_control_control_lump is not None
        )

    # ------------------------------------------------------------------
    # Iterate slicing & init normalisation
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
    # System assembly
    # ------------------------------------------------------------------
    def _assemble_saddle_point_matrix(
        self, y: NDArray, u: NDArray
    ) -> SparseMatrix:
        """Assemble ``[[J'', C^T], [C, 0]]`` at ``(y, u)`` with ``C = [K, -M]``."""
        K = self.problem.pde.lhs_mat
        K_T = self.problem.pde.adjoint_lhs_mat
        M_tot = self.problem.pde.control_op_stacked
        Jyy = self.problem.obj.obj_hess_state_state(y, u)
        Jyu = self.problem.obj.obj_hess_state_control(y, u)
        Juu = self.problem.obj.obj_hess_control_control(y, u)
        return scipy.sparse.bmat(
            [
                [Jyy,   Jyu,    K_T],
                [Jyu.T, Juu,   -M_tot.T],
                [K,    -M_tot,  None],
            ]
        ).tocsr()

    def _assemble_lq_rhs(self) -> NDArray:
        """Return the right-hand side ``b = (-J_y(0, 0), -J_u(0, 0), f)``."""
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        y0 = np.zeros(N_y, dtype=np.float64)
        u0 = np.zeros(N_u, dtype=np.float64)
        b_y = -as_vector(self.problem.obj.obj_grad_state(y0, u0))
        b_u = -as_vector(self.problem.obj.obj_grad_control(y0, u0))
        b_p = as_vector(self.problem.pde.rhs_vec)
        return np.concatenate([b_y, b_u, b_p])

    # ------------------------------------------------------------------
    # Block-diagonal preconditioner
    # ------------------------------------------------------------------
    def _get_default_block_precond(
        self, y: NDArray, u: NDArray
    ) -> Callable[[NDArray], NDArray]:
        """Build ``r -> [H_pre(r_y, r_u); S_pre(r_p)]`` at ``(y, u)``.

        Returns the identity, with a warning, when
        :meth:`_can_build_default_precond` fails.
        """
        if not self._can_build_default_precond():
            warnings.warn(
                "MINRES: the default preconditioner needs a block-diagonal "
                "objective Hessian with both lumps; using the identity. Pass "
                "block_precond for a better one.",
                UserWarning,
                stacklevel=2,
            )
            return lambda r: as_vector(r).copy()

        N_y = self.num_state_dof
        N_u = self.num_control_dof

        h_pre = self._build_default_h_precond(y, u)
        s_pre = self._build_default_schur_precond(y, u)

        def block_precond(r: NDArray) -> NDArray:
            r_arr = as_vector(r)
            z_yu = h_pre(r_arr[: N_y + N_u])
            z_p = s_pre(r_arr[N_y + N_u:])
            return np.concatenate([z_yu, z_p])

        return block_precond

    def _make_chebyshev(self) -> ChebyshevSemiIteration:
        """Return a fresh Chebyshev iterator configured like ``chebyshev``.

        One instance per block keeps the ``set_matrix`` caches apart.
        """
        if self.chebyshev is None:
            return ChebyshevSemiIteration()
        return ChebyshevSemiIteration(
            num_iter=self.chebyshev.num_iter,
            lmin=self.chebyshev.lmin,
            lmax=self.chebyshev.lmax,
        )

    def _build_default_h_precond(
        self, y: NDArray, u: NDArray
    ) -> Callable[[NDArray], NDArray]:
        """Build the Chebyshev preconditioner of ``blkdiag(J_yy, J_uu_1, ...)``."""
        N_y = self.num_state_dof
        J_yy = self.problem.obj.obj_hess_state_state(y, u)
        cheb_state = self._make_chebyshev()
        cheb_state.set_matrix(J_yy)

        # Exact: ``is_obj_hess_block_diagonal`` zeroes the off-block entries.
        J_uu = self.problem.obj.obj_hess_control_control(y, u)
        starts = self.problem.pde.control_block_starts
        cheb_ctrl_blocks: list[ChebyshevSemiIteration] = []
        for k, n_c_k in enumerate(self.control_block_sizes):
            sl_start = starts[k]
            sl_end = sl_start + n_c_k
            J_uu_k = J_uu[sl_start:sl_end, sl_start:sl_end]
            cheb_k = self._make_chebyshev()
            cheb_k.set_matrix(J_uu_k)
            cheb_ctrl_blocks.append(cheb_k)

        def h_pre(r_yu: NDArray) -> NDArray:
            r_y = r_yu[:N_y]
            r_u = r_yu[N_y:]
            z_y = cheb_state.solve(r_y)
            z_u = np.empty_like(r_u)
            for k, n_c_k in enumerate(self.control_block_sizes):
                sl_start = starts[k]
                sl_end = sl_start + n_c_k
                z_u[sl_start:sl_end] = cheb_ctrl_blocks[k].solve(
                    r_u[sl_start:sl_end]
                )
            return np.concatenate([z_y, z_u])

        return h_pre

    def _build_default_schur_precond(
        self, y: NDArray, u: NDArray
    ) -> Callable[[NDArray], NDArray]:
        """Build the matched Schur of ``S = K J_yy^{-1} K^T + M J_uu^{-1} M^T``.

        The factor handed to ``pde.precond`` is ``L_sym = D_s K D_s +
        diag(tau)``, which is SPD for a symmetric ``K``.
        """
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        starts = self.problem.pde.control_block_starts

        J_yy_vec = as_vector(self.problem.obj.obj_hess_state_state_lump(y, u))
        J_uu_concat = as_vector(
            self.problem.obj.obj_hess_control_control_lump(y, u)
        )

        if J_yy_vec.shape[0] != N_y:
            raise ValueError(
                f"obj_hess_state_state_lump must have length N_y={N_y}; "
                f"got {J_yy_vec.shape[0]}."
            )
        if J_uu_concat.shape[0] != N_u:
            raise ValueError(
                f"obj_hess_control_control_lump must have length N_u={N_u}; "
                f"got {J_uu_concat.shape[0]}."
            )
        if np.any(J_uu_concat <= 0.0):
            raise ValueError(
                "MINRES: obj_hess_control_control_lump must be strictly "
                "positive."
            )

        inv_Juu = 1.0 / J_uu_concat

        # diag(M M^T) and diag(M J_uu^{-1} M^T) at state DOFs.
        beta = np.zeros(N_y, dtype=np.float64)
        alpha = np.zeros(N_y, dtype=np.float64)
        for k, n_c_k in enumerate(self.control_block_sizes):
            sl = slice(starts[k], starts[k] + n_c_k)
            M_k = self.problem.pde.control_ops[k]
            M_k_sq = M_k.multiply(M_k)
            beta += as_vector(M_k_sq @ np.ones(n_c_k))
            alpha += as_vector(M_k_sq @ inv_Juu[sl])

        coupled = alpha > 0.0
        w = np.empty(N_y, dtype=np.float64)
        if np.any(coupled):
            w[coupled] = beta[coupled] / alpha[coupled]
            w_repr = float(np.mean(w[coupled]))
        else:
            w_repr = 1.0
        w[~coupled] = w_repr

        sigma = np.sqrt(w / J_yy_vec)
        # tau^2 / w = alpha reproduces diag(M J_uu^{-1} M^T) in the factor.
        tau = np.sqrt(w * np.maximum(alpha, 0.0))

        s_diag = np.sqrt(sigma)
        Ds = scipy.sparse.diags(s_diag)
        mat_l1 = (
            Ds @ self.problem.pde.lhs_mat @ Ds + scipy.sparse.diags(tau)
        )

        # Without ``pde.adjoint_precond``, ``precond`` also serves the
        # ``L_sym^{-T}`` solve, which is right only for a symmetric ``K``.
        if self.l1_mat_precond is not None:
            # Hold the matrix itself: a freed matrix's ``id()`` can be reused
            # and would skip ``set_matrix``, leaving a stale hierarchy.
            if self.l1_mat_cache.get("mat") is not mat_l1:
                self.l1_mat_cache.clear()
                self.l1_mat_cache["mat"] = mat_l1
                self.l1_mat_precond.set_matrix(mat_l1)
                if self.l1_mat_precond_T is not None:
                    self.l1_mat_precond_T.set_matrix(mat_l1)
            pre_sym = lambda x: as_vector(
                self.l1_mat_precond.solve(np.asarray(x).reshape(-1, 1))
            )
            if self.l1_mat_precond_T is not None:
                pre_sym_T = lambda x: as_vector(
                    self.l1_mat_precond_T.solve(np.asarray(x).reshape(-1, 1))
                )
            else:
                pre_sym_T = pre_sym
        else:
            mat_l1_csc = scipy.sparse.csc_matrix(mat_l1)
            lu = scipy.sparse.linalg.splu(mat_l1_csc)
            pre_sym = lambda x: lu.solve(as_vector(x))
            mat_l1_T_csc = scipy.sparse.csc_matrix(mat_l1.T)
            lu_T = scipy.sparse.linalg.splu(mat_l1_T_csc)
            pre_sym_T = lambda x: lu_T.solve(as_vector(x))

        w_over_sigma = w / sigma

        def schur_pre(r: NDArray) -> NDArray:
            r1 = as_vector(r)
            self.n_K_solves += 2
            return s_diag * pre_sym_T(w_over_sigma * pre_sym(s_diag * r1))

        return schur_pre

    # ------------------------------------------------------------------
    # solve()
    # ------------------------------------------------------------------
    def solve(
        self,
        iterate_callback: Optional[Callable[[int, NDArray], None]] = None,
    ) -> NDArray:
        """Run one preconditioned MINRES solve and return ``[y, u, p]``.

        ``iterate_callback(k, w_k)``, if given, is called once per Krylov step.
        """
        self._callbacks.solve_begin(self)
        # The Hessian is constant, so the assembly point does not matter.
        y0, u0, _ = self._slice_solution(self.iter_init)
        A = self._assemble_saddle_point_matrix(y0, u0)
        b = self._assemble_lq_rhs()
        if self.user_block_precond is not None:
            block_precond = self.user_block_precond
        else:
            block_precond = self._get_default_block_precond(y0, u0)

        # A KKT mode stops through ``convergence_test`` alone; the kernel's own
        # residual test is disabled below.
        N_y, N_u = self.num_state_dof, self.num_control_dof
        kkt_merits: list[float] = []
        kkt_abs: list[float] = []
        kkt_converged = [False]
        convergence_test = None
        if self._hilbert_criterion is not None:
            def convergence_test(w: NDArray) -> bool:
                res = self._hilbert_criterion.evaluate(
                    w[:N_y], w[N_y:N_y + N_u], w[N_y + N_u:],
                    self.rtol, self.atol)
                kkt_merits.append(float(res.relative_residual))
                kkt_abs.append(float(res.residual))
                if res.converged:
                    kkt_converged[0] = True
                return bool(res.converged)

        # Installed in every mode; the kernel's rtol/atol still key on convergence_test.
        stopped = False
        num_steps = 0

        def kernel_test(w: NDArray) -> bool:
            nonlocal stopped, num_steps
            num_steps += 1
            ok = convergence_test is not None and convergence_test(w)
            stopped = self._callbacks.iteration(self, num_steps, w)
            return ok or stopped

        from time import perf_counter
        t0 = perf_counter()
        solver = MINRESKernel(
            A=A,
            b=b,
            precond=block_precond,
            initial=self.iter_init,
            rtol=0.0 if convergence_test is not None else self.rtol,
            atol=0.0 if convergence_test is not None else self.atol,
            max_iter=self.max_iter,
            verbose=self.verbose,
            record_residuals=self.record_history and convergence_test is None,
            convergence_test=kernel_test,
            iterate_callback=iterate_callback,
        )
        w = solver.solve()
        t_solve = perf_counter() - t0
        self.iter = w
        # The kernel's ``info = 0`` can also be a Lanczos breakdown with the KKT
        # residual still loose; only a fired KKT test counts as converged.
        if convergence_test is not None:
            self.info = 0 if kkt_converged[0] else max(int(solver.info or 0), 1)
            self.residual = kkt_abs[-1] if kkt_abs else None
            self.relative_residual = kkt_merits[-1] if kkt_merits else None
        else:
            self.info = int(solver.info if solver.info is not None else 0)
            if stopped:
                self.info = max(self.info, 1)
            # Unpreconditioned; the native test is on the preconditioned one.
            self.residual = float(np.linalg.norm(b - A @ w))
            self.relative_residual = relative_quantity(
                self.residual, float(np.linalg.norm(b))
            )
        self.stop_reason = ("converged" if self.info == 0
                            else "callback" if stopped else "max_iter")
        self.A = A
        self.b = b

        if self.record_history:
            from ...diagnostics import IterationHistory, IterationRecord
            hist = IterationHistory(
                t_solve_s=t_solve,
                n_state_solves=self.n_K_solves,
                stop_reason=self.stop_reason,
            )
            merit_seq = (kkt_merits if convergence_test is not None
                         else solver.residuals)
            for k, r in enumerate(merit_seq, start=1):
                hist.records.append(
                    IterationRecord(iter=k, t_s=0.0, merit=float(r), aux={})
                )
            self.history = hist
        self._callbacks.solve_end(self)
        return w


class NewtonLinear(Solver):
    """Newton solver for unconstrained linear-PDE OCPs with a smooth objective.

    :meth:`solve` returns ``[y | u | p]`` (length ``2*N_y + N_u``).  Each step
    solves the saddle system at the current iterate by preconditioned MINRES and
    takes the full step; for a quadratic ``J`` the first step from zero solves
    the whole problem.  The loop stops when ``||r_KKT||_inf`` passes the test
    against ``kkt_ref = ||r_KKT(0)||_inf``, or after ``newton_max_iter`` steps;
    no ``converged`` flag is set, the outcome is in ``residual`` and
    ``relative_residual``, and ``stop_reason`` is ``"converged"``,
    ``"max_iter"`` or ``"callback"``.

    Parameters
    ----------
    problem : OCProblem
        Problem with a linear PDE and no control box (neither is checked); a
        state constraint is rejected.
    iter_init : NDArray | dict, optional
        Initial ``[y, u, p]``, or a dict with any of ``y, u, p`` (missing
        blocks zero).  Zeros by default.
    newton_max_iter : int
        Maximum number of Newton steps.
    rtol : float
        Relative tolerance of the test
        ``||r_KKT||_inf <= max(rtol * kkt_ref, atol)``.
    atol : float
        Absolute floor of that test; it guards ``kkt_ref ~ 0``.
    minres_max_iter : int
        Iteration cap of the inner MINRES solve.
    minres_rtol : float
        Relative tolerance of the inner MINRES solve (preconditioned residual).
    minres_atol : float
        Absolute floor of the inner MINRES solve.
    inner_solver : {"minres"}
        Inner solver; other values raise ``NotImplementedError``.
    block_precond_factory : callable, optional
        ``(y, u) -> (r -> z)`` building an SPD preconditioner at the current
        iterate; ``None`` rebuilds the default of :class:`MINRES` every step.
    chebyshev : ChebyshevSemiIteration, optional
        Template for the Chebyshev blocks of the default preconditioner, as in
        :class:`MINRES`.
    verbose : bool
        Per-iteration printing.
    callbacks : iterable of Callback
        Observers of the run (:mod:`ocpde.solvers.callback`).
        ``on_iteration`` gets ``[y, u, p]`` after Newton step ``k``;
        ``residual`` and ``relative_residual`` hold its stopping test.
    """

    def __init__(
        self,
        problem: OCProblem,
        iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]] = None,
        newton_max_iter: int = 50,
        rtol: float = 0.0,
        atol: float = 1e-8,
        minres_max_iter: int = 200,
        minres_rtol: float = 1e-8,
        minres_atol: float = 0.0,
        inner_solver: str = "minres",
        block_precond_factory: Optional[
            Callable[[NDArray, NDArray], Callable[[NDArray], NDArray]]
        ] = None,
        chebyshev: Optional[ChebyshevSemiIteration] = None,
        verbose: bool = True,
        callbacks: Union[Iterable[Callback], CallbackList] = (),
    ):
        self.problem = problem
        self._callbacks = CallbackList(callbacks)
        self.num_state_dof = problem.pde.num_state_dof
        self.num_control_dof = problem.pde.num_control_dof
        self.control_block_sizes = problem.pde.control_block_sizes
        self._iter_size = 2 * self.num_state_dof + self.num_control_dof

        self.newton_max_iter = int(newton_max_iter)
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.minres_max_iter = int(minres_max_iter)
        self.minres_rtol = float(minres_rtol)
        self.minres_atol = float(minres_atol)
        if inner_solver != "minres":
            raise NotImplementedError(
                f"NewtonLinear: inner_solver must be 'minres'; got "
                f"{inner_solver!r}."
            )
        self.inner_solver = inner_solver
        self.block_precond_factory = block_precond_factory
        self.verbose = bool(verbose)

        # Assembly and default-preconditioner engine; skipping the LQ checks
        # admits a nonquadratic ``J``.
        self._engine = MINRES(
            problem=problem,
            iter_init=iter_init,
            max_iter=self.minres_max_iter,
            rtol=self.minres_rtol,
            atol=self.minres_atol,
            chebyshev=chebyshev,
            verbose=False,
            _skip_validation=True,
        )
        self.iter_init = self._engine.iter_init.copy()
        self.residual: Optional[float] = None
        self.relative_residual: Optional[float] = None
        self.stop_reason: Optional[str] = None

        # Initialization-independent reference: the KKT residual at w = 0.
        self.kkt_ref: float = self._compute_optimality_residual(
            np.zeros(self._iter_size)
        )

    # ------------------------------------------------------------------
    # Iterate slicing
    # ------------------------------------------------------------------
    def _slice_solution(
        self, w: NDArray
    ) -> tuple[NDArray, NDArray, NDArray]:
        """Return the blocks ``(y, u, p)`` of a flat iterate."""
        return self._engine._slice_solution(w)

    # ------------------------------------------------------------------
    # KKT residual
    # ------------------------------------------------------------------
    def _kkt_residual(self, w: NDArray) -> NDArray:
        """Return the KKT residual ``[J_y + K^T p; J_u - M^T p; K y - M u - f]``."""
        y, u, p = self._slice_solution(w)
        r_y = (
            as_vector(self.problem.obj.obj_grad_state(y, u))
            + as_vector(self.problem.pde.adjoint_lhs_mat @ p)
        )
        r_u = (
            as_vector(self.problem.obj.obj_grad_control(y, u))
            - as_vector(self.problem.pde.apply_control_T(p))
        )
        r_p = (
            as_vector(self.problem.pde.lhs_mat @ y)
            - as_vector(self.problem.pde.apply_control(u))
            - as_vector(self.problem.pde.rhs_vec)
        )
        return np.concatenate([r_y, r_u, r_p])

    def _compute_optimality_residual(self, w: NDArray) -> float:
        """Return ``||r_KKT(w)||_inf``."""
        return float(np.linalg.norm(self._kkt_residual(w), ord=np.inf))

    # ------------------------------------------------------------------
    # Block preconditioner at the current iterate
    # ------------------------------------------------------------------
    def _build_block_precond_at(
        self, y: NDArray, u: NDArray
    ) -> Callable[[NDArray], NDArray]:
        """Return the block preconditioner at ``(y, u)``."""
        if self.block_precond_factory is not None:
            return self.block_precond_factory(y, u)
        return self._engine._get_default_block_precond(y, u)

    # ------------------------------------------------------------------
    # Single Newton step
    # ------------------------------------------------------------------
    def step(self, w_prev: NDArray) -> tuple[NDArray, int]:
        """Take one Newton step and return ``(w_next, info)`` of the inner MINRES."""
        y_k, u_k, _ = self._slice_solution(w_prev)
        A_k = self._engine._assemble_saddle_point_matrix(y_k, u_k)
        neg_r_k = -self._kkt_residual(w_prev)
        # Rebuilt every step: the Hessian moves with the iterate.
        block_precond = self._build_block_precond_at(y_k, u_k)

        inner = MINRESKernel(
            A=A_k,
            b=neg_r_k,
            precond=block_precond,
            rtol=self.minres_rtol,
            atol=self.minres_atol,
            max_iter=self.minres_max_iter,
            verbose=False,
        )
        delta = inner.solve()
        info = inner.info if inner.info is not None else 0
        return w_prev + delta, int(info)

    # ------------------------------------------------------------------
    # solve()
    # ------------------------------------------------------------------
    def solve(self) -> NDArray:
        """Run the Newton iteration and return the final ``[y, u, p]``."""
        self._callbacks.solve_begin(self)
        iter_current = self.iter_init.copy()
        last_info = 0
        last_res = self._compute_optimality_residual(iter_current)
        self.residual = last_res
        self.relative_residual = relative_quantity(last_res, self.kkt_ref)
        if self.verbose:
            print(
                f"  [NewtonLinear it 00]  ||r_KKT||_inf = {last_res:.3e}"
            )
        converged = False
        stopped = False
        for k in range(self.newton_max_iter):
            iter_next, last_info = self.step(iter_current)
            res_next = self._compute_optimality_residual(iter_next)
            if self.verbose:
                y, u, p = self._slice_solution(iter_next)
                diff = float(np.linalg.norm(iter_next - iter_current))
                print(
                    f"  [NewtonLinear it {k + 1:02d}]  "
                    f"||r_KKT||_inf = {res_next:.3e}  "
                    f"||delta||_2 = {diff:.3e}  "
                    f"MINRES info = {last_info}  "
                    f"||y||={np.linalg.norm(y):.3e}  "
                    f"||u||={np.linalg.norm(u):.3e}  "
                    f"||p||={np.linalg.norm(p):.3e}"
                )
            iter_current = iter_next
            self.residual = res_next
            self.relative_residual = relative_quantity(res_next, self.kkt_ref)
            converged = is_converged(res_next, self.kkt_ref, self.rtol, self.atol)
            stopped = self._callbacks.iteration(self, k + 1, iter_current)
            if converged or stopped:
                break
            last_res = res_next
        self.stop_reason = ("converged" if converged
                            else "callback" if stopped else "max_iter")
        self._callbacks.solve_end(self)
        return iter_current
