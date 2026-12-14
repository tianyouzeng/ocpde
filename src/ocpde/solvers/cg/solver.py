"""Conjugate-gradient solver for unconstrained linear-quadratic OCPs.

Solves ``min J(y, u)  s.t.  K y = M u + f`` by eliminating the state,
``y = S(u) = K^{-1}(M u + f)``, and running preconditioned CG on

    H x = -phi'(u_0),    H = M^T K^{-T} J_yy K^{-1} M + J_uu,    u = u_0 + x,

for ``phi(u) = J(S(u), u)``.  One product ``H w`` costs a homogeneous state
solve ``K ybar = M w`` and an adjoint solve ``K^T pbar = J_yy ybar``; the
gradient ``phi'(u_0)`` costs a forward and an adjoint solve.

``H`` omits ``J_yu``, so the mixed objective Hessian block must vanish.  ``H``
is self-adjoint only in the control mass inner product ``<v, w>_R = v^T R w``
(``R`` block-diagonal in ``pde.mass_mat_control_space``); the CG residual
``b - H x = -phi'(u)`` is measured in its dual norm.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Optional, Union

import numpy as np

from numpy.typing import NDArray

from ...linalg.cg import CG as CGKernel
from ...linalg.fem_hilbert_translater import FEMSpaceHilbertOp
from ...problems.discrete import OCProblem
from ...problems.pde.linear import PDELinear
from ..base import Solver, require_no_state_constraint
from ..callback import Callback, CallbackList
from ...utils.typing import SparseMatrix
from ...utils.vector import as_vector


__all__ = ["CG"]


class CG(Solver):
    """Conjugate-gradient solver for unconstrained linear-quadratic OCPs.

    :meth:`solve` returns ``[y | u | p]`` (length ``2*N_y + N_u``) with
    ``y = S(u)`` and ``p`` the adjoint ``K^T p + J_y(y, u) = 0``, recovered by
    one forward and one adjoint solve after CG (NaN under
    ``return_adjoint=False``).  ``converged`` is ``info == 0``; ``num_iter`` is
    1 (one exact minimization), or 0 when ``u_0`` already meets the tolerance,
    and the Krylov count is ``num_inner_iter``.  ``stop_reason`` is
    ``"converged"``, ``"max_iter"`` or ``"callback"``.

    Parameters
    ----------
    problem : OCProblem
        Problem with a linear PDE, a quadratic objective
        (``obj.is_obj_hess_const``) and no control box; a state constraint is
        rejected.
    iter_init : NDArray | dict, optional
        Initial control ``u_0`` of length ``N_u``, or a dict whose ``"u"``
        entry is used (other keys ignored).  Zero by default or without
        ``"u"``.
    max_iter : int
        Maximum number of CG iterations.
    rtol : float
        Relative tolerance of the test ``||r|| <= max(rtol * ||b||, atol)``,
        with ``b = -phi'(u_0)`` and the dual norm of ``inner_product``.
    atol : float
        Absolute floor of that test.
    inner_product : {"mass", "euclidean"} | FEMSpaceHilbertOp
        Control inner product of the CG iteration; ``H`` is self-adjoint only
        under ``"mass"``.
    reduced_precond : callable, optional
        Preconditioner ``r -> z`` on the control space; ``None`` is the
        identity.
    warm_state : NDArray, optional
        State ``S(u_0)``; skips the initial state solve.
    warm_adjoint : NDArray, optional
        Adjoint at ``u_0`` with ``K^T p + J_y = 0``, used only together with
        ``warm_state``: the pair forms the initial gradient from matvecs only.
        An inconsistent state or pair yields a wrong gradient.
    return_adjoint : bool
        Recover ``p`` after CG.  ``False`` skips that adjoint solve and returns
        ``p`` as NaN.
    verbose : bool
        Print CG progress.
    record_history : bool
        Record an :class:`IterationHistory` of the CG residuals.
    _skip_validation : bool
        Skip the applicability check of ``problem``; for internal callers
        that have already made it.
    callbacks : iterable of Callback
        Observers of the run (:mod:`ocpde.solvers.callback`).
        ``on_iteration`` gets the control ``u_0 + x_k`` after Krylov step
        ``k``; no stopping-test attribute is current.
    """

    def __init__(
        self,
        problem: OCProblem,
        iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]] = None,
        max_iter: int = 200,
        rtol: float = 1e-8,
        atol: float = 0.0,
        inner_product: Union[str, FEMSpaceHilbertOp] = "mass",
        reduced_precond: Optional[Callable[[NDArray], NDArray]] = None,
        warm_state: Optional[NDArray] = None,
        warm_adjoint: Optional[NDArray] = None,
        return_adjoint: bool = True,
        verbose: bool = False,
        record_history: bool = False,
        _skip_validation: bool = False,
        callbacks: Union[Iterable[Callback], CallbackList] = (),
    ):
        require_no_state_constraint(problem, "CG")
        self.problem = problem
        self._callbacks = CallbackList(callbacks)
        self.stop_reason: Optional[str] = None
        self.pde = problem.pde
        self.obj = problem.obj
        self.num_state_dof = problem.pde.num_state_dof
        self.num_control_dof = problem.pde.num_control_dof
        self.control_block_sizes = problem.pde.control_block_sizes

        if not _skip_validation:
            self._validate_lq_problem(problem)

        self.iter_init = self._normalize_iter_init(iter_init)

        self._warm_state = (
            None if warm_state is None else self._check_warm(warm_state, self.num_state_dof, "warm_state")
        )
        self._warm_adjoint = (
            None if warm_adjoint is None else self._check_warm(warm_adjoint, self.num_state_dof, "warm_adjoint")
        )

        self.max_iter = int(max_iter)
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.return_adjoint = bool(return_adjoint)
        self.reduced_precond = reduced_precond
        self.verbose = bool(verbose)
        self.record_history = bool(record_history)
        self.history = None
        self.n_state_solves = 0
        self.n_adjoint_solves = 0
        self.n_kkt_extra_solves = 0

        # Evaluated once: the Hessian is constant (checked in validation).
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        y_probe = np.zeros(N_y, dtype=np.float64)
        u_probe = np.zeros(N_u, dtype=np.float64)
        self._J_yy: SparseMatrix = self.obj.obj_hess_state_state(y_probe, u_probe)
        self._J_uu: SparseMatrix = self.obj.obj_hess_control_control(y_probe, u_probe)
        self._M_stacked: SparseMatrix = self.pde.control_op_stacked

        self._space = self._build_space(inner_product)

        self.iter: Optional[NDArray] = None
        self.info: Optional[int] = None
        self.converged: Optional[bool] = None
        self.num_iter: Optional[int] = None
        self.num_inner_iter: Optional[int] = None
        self.residual: Optional[float] = None
        self.relative_residual: Optional[float] = None

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_lq_problem(problem: OCProblem) -> None:
        """Raise unless the objective is quadratic, the PDE linear and ``u`` free."""
        obj = problem.obj
        if not obj.is_obj_hess_const:
            raise TypeError(
                "CG requires a linear-quadratic objective "
                "(obj.is_obj_hess_const must be True)."
            )
        if not isinstance(problem.pde, PDELinear):
            raise TypeError(
                "CG requires a linear PDE (problem.pde must be a "
                "PDELinear)."
            )
        if problem.control_constraint is not None:
            raise TypeError(
                "CG requires problem.control_constraint=None; use SSNLinear "
                "for a control box."
            )

    # ------------------------------------------------------------------
    # Control space
    # ------------------------------------------------------------------
    def _build_space(
        self, inner_product: Union[str, FEMSpaceHilbertOp]
    ) -> FEMSpaceHilbertOp:
        """Return the control-space Hilbert operator for ``inner_product``."""
        return FEMSpaceHilbertOp.from_spec(inner_product, self.pde)

    # ------------------------------------------------------------------
    # Initial iterate
    # ------------------------------------------------------------------
    def _normalize_iter_init(
        self, iter_init: Optional[Union[NDArray, Mapping[str, NDArray]]]
    ) -> NDArray:
        """Return the initial control ``u_0`` (zeros for ``None``)."""
        N_y = self.num_state_dof
        N_u = self.num_control_dof
        if iter_init is None:
            return np.zeros(N_u, dtype=np.float64)
        if isinstance(iter_init, Mapping):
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
        raise ValueError(
            f"iter_init array length must be N_u={N_u}; got {arr.shape[0]}."
        )

    @staticmethod
    def _check_warm(v: NDArray, n: int, name: str) -> NDArray:
        """Return ``v`` as a flat vector after checking its length ``n``."""
        w = as_vector(v)
        if w.shape[0] != n:
            raise ValueError(f"{name} must have length {n}; got {w.shape[0]}.")
        return w.astype(np.float64, copy=False)

    # ------------------------------------------------------------------
    # Reduced gradient and Hessian-vector product
    # ------------------------------------------------------------------
    def _reduced_gradient(
        self,
        u: NDArray,
        y: Optional[NDArray] = None,
        p_kkt: Optional[NDArray] = None,
    ) -> NDArray:
        """Return ``phi'(u) = J_u + M^T p`` with ``K y = M u + f``, ``K^T p = J_y``.

        A given ``y`` is trusted to be ``S(u)`` and skips the state solve;
        ``p_kkt``, trusted to be the adjoint ``-p`` at ``u``, skips the adjoint
        solve when given together with ``y``.
        """
        u_vec = as_vector(u)
        if y is None:
            rhs_state = self.pde.apply_control(u_vec) + self.pde.rhs_vec
            y = self.pde.state_solve(rhs_state)
            self.n_state_solves += 1
            p_kkt = None
        else:
            y = self._check_warm(y, self.num_state_dof, "y")
        if p_kkt is None:
            g_y = as_vector(self.obj.obj_grad_state(y, u_vec))
            p = self.pde.adjoint_solve(g_y)
            self.n_adjoint_solves += 1
        else:
            p = -self._check_warm(p_kkt, self.num_state_dof, "p_kkt")
        g_u = as_vector(self.obj.obj_grad_control(y, u_vec))
        return g_u + self.pde.apply_control_T(p)

    def _reduced_hessian_apply(self, w: NDArray) -> NDArray:
        """Return ``H w = J_uu w + M^T K^{-T} J_yy K^{-1} M w``."""
        w_vec = as_vector(w)
        rhs_state = self.pde.apply_control(w_vec)
        ybar = self.pde.state_solve(rhs_state)
        self.n_state_solves += 1
        rhs_adj = np.asarray(self._J_yy @ ybar).reshape(-1)
        pbar = self.pde.adjoint_solve(rhs_adj)
        self.n_adjoint_solves += 1
        return (
            np.asarray(self._J_uu @ w_vec).reshape(-1)
            + self.pde.apply_control_T(pbar)
        )

    # ------------------------------------------------------------------
    # solve()
    # ------------------------------------------------------------------
    def solve(self) -> NDArray:
        """Run CG on ``H x = -phi'(u_0)`` and return ``[y, u, p]`` at ``u_0 + x``."""
        self._callbacks.solve_begin(self)
        from time import perf_counter
        t0 = perf_counter()
        u0 = self.iter_init.copy()
        b = -self._reduced_gradient(u0, self._warm_state, self._warm_adjoint)
        stopped = False

        def on_step(k: int, x: NDArray) -> bool:
            nonlocal stopped
            stopped = self._callbacks.iteration(self, k, u0 + as_vector(x))
            return stopped

        cg = CGKernel(
            A=self._reduced_hessian_apply,
            b=b,
            space=self._space,
            precond=self.reduced_precond,
            initial=self._space.zero.copy(),
            rtol=self.rtol,
            atol=self.atol,
            max_iter=self.max_iter,
            verbose=self.verbose,
            record_residuals=self.record_history,
            iterate_callback=on_step,
        )
        x, _info = cg.solve()
        u_star = u0 + as_vector(x)
        t_solve = perf_counter() - t0

        # The returned adjoint solves K^T p + J_y = 0, the negative of the
        # gradient's adjoint.
        rhs_state = self.pde.apply_control(u_star) + self.pde.rhs_vec
        y_star = self.pde.state_solve(rhs_state)
        self.n_kkt_extra_solves += 1
        if self.return_adjoint:
            g_y_star = as_vector(self.obj.obj_grad_state(y_star, u_star))
            p_star = -self.pde.adjoint_solve(g_y_star)
            self.n_kkt_extra_solves += 1
        else:
            p_star = np.full(self.num_state_dof, np.nan)

        self.num_inner_iter = cg.num_iter
        self.info = int(cg.info if cg.info is not None else 0)
        self.converged = self.info == 0
        self.stop_reason = ("converged" if self.converged
                            else "callback" if stopped else "max_iter")
        self.residual = cg.residual
        self.relative_residual = cg.relative_residual
        self.num_iter = int(bool(self.num_inner_iter))
        self.iter = np.concatenate([y_star, u_star, p_star])

        if self.record_history:
            from ...diagnostics import IterationHistory, IterationRecord
            hist = IterationHistory(
                t_solve_s=t_solve,
                n_state_solves=self.n_state_solves,
                n_adjoint_solves=self.n_adjoint_solves,
                n_kkt_extra_solves=self.n_kkt_extra_solves,
                stop_reason=self.stop_reason,
            )
            for k, r in enumerate(cg.residuals, start=1):
                hist.records.append(
                    IterationRecord(iter=k, t_s=0.0, merit=float(r), aux={})
                )
            self.history = hist
        self._callbacks.solve_end(self)
        return self.iter
