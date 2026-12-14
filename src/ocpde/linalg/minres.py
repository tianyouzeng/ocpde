"""Preconditioned MINRES with optional abstract-Hilbert-space iterates.

:class:`MINRES` solves a symmetric (possibly indefinite) system ``A x = b`` with
left preconditioning along one of two paths:

1. ``space=None`` (default).  Vectors are 1-D ``numpy.ndarray``; the class
   delegates to :func:`scipy.sparse.linalg.minres`, accepting any ``A`` /
   preconditioner form scipy supports (sparse matrices, dense arrays,
   ``LinearOperator``, callable).

2. ``space`` is a :class:`~ocpde.linalg.FEMSpaceHilbertOp`.  Vectors are any
   objects the operations of ``space`` accept, and ``A`` and ``precond`` must
   be callables ``vector -> vector``.

Both paths run the same preconditioned MINRES recurrence.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Optional, Union

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
from numpy.typing import NDArray

from .fem_hilbert_translater import FEMSpaceHilbertOp
from ..utils.stopping import stopping_target


__all__ = ["MINRES"]


class _MinresConverged(Exception):
    """Internal signal: ``convergence_test`` accepted the iterate ``xk`` at step ``k``."""

    def __init__(self, xk: NDArray, k: int) -> None:
        self.xk = xk
        self.k = k


class MINRES:
    """Preconditioned MINRES solver for symmetric (possibly indefinite) ``A x = b``.

    :meth:`solve` returns the final iterate and sets ``iter``, ``info`` (``0``
    on convergence, positive when the iteration cap was hit, negative from scipy
    on illegal input) and ``num_iter``, the iteration count (a best-effort
    estimate on the scipy path, equal to ``info`` at the cap).

    Parameters
    ----------
    A : sparse matrix | ndarray | LinearOperator | callable
        The (symmetric) operator.  For the default ``space=None`` path,
        any form accepted by :func:`scipy.sparse.linalg.minres` is
        permitted.  For an abstract ``space``, ``A`` must be a callable
        ``vector -> vector``.
    b : vector
        Right-hand side.  When ``space is None`` this is a 1-D
        ``numpy.ndarray``; otherwise any object compatible with the
        operations on ``space``.
    space : FEMSpaceHilbertOp, optional
        Abstract vector-space operations for the iterate type.  ``None``
        (default) selects the scipy fast path with ``numpy.ndarray``
        iterates.
    precond : callable | LinearOperator | sparse matrix | ndarray, optional
        Left preconditioner.  ``None`` means identity.  For the abstract
        path this must be a callable ``vector -> vector``.
    initial : vector, optional
        Initial guess.  Defaults to ``space.zero`` (abstract path) or to
        a zero ``ndarray`` matching ``b.shape`` (scipy path).
    rtol : float
        Relative stopping tolerance (default ``1e-8``): on the abstract path
        converged when ``|phi_bar_k| <= max(rtol * beta_1, atol)``, where
        ``|phi_bar_k|`` is the recursively-tracked preconditioned residual norm
        and ``beta_1`` the preconditioned initial-residual norm (equal to the
        preconditioned ``||b||`` for the default zero initial guess).
    atol : float
        Absolute floor of the stopping test (default ``0.0``: purely
        relative).  Set ``rtol=0`` for a purely absolute test.  On the
        scipy fast path, which lacks an absolute tolerance, ``atol`` is
        emulated by inflating ``rtol`` to ``max(rtol, atol / ||b||_2)``.
    max_iter : int
        Maximum MINRES iterations (default ``100``).
    verbose : bool
        If ``True``, print per-iteration residuals.
    """

    def __init__(
        self,
        A: Any,
        b: Any,
        space: Optional[FEMSpaceHilbertOp] = None,
        precond: Optional[Union[Callable[[Any], Any], Any]] = None,
        initial: Optional[Any] = None,
        rtol: float = 1e-8,
        atol: float = 0.0,
        max_iter: int = 100,
        verbose: bool = False,
        record_residuals: bool = False,
        convergence_test: Optional[Callable[[Any], bool]] = None,
        iterate_callback: Optional[Callable[[int, Any], None]] = None,
    ) -> None:
        self.A = A
        self.b = b
        self.space = space
        self.precond = precond
        self.initial = initial
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.max_iter = int(max_iter)
        self.verbose = bool(verbose)
        self.record_residuals = bool(record_residuals)
        # Caller hooks (e.g. the KKT stop of ``ocpde.solvers.MINRES``):
        #   ``convergence_test(x_k) -> bool`` -- stop (info = 0) when True;
        #   ``iterate_callback(k, x_k)``      -- per-iteration observer (k>=1).
        self.convergence_test = convergence_test
        self.iterate_callback = iterate_callback

        self.iter: Any = None
        self.info: Optional[int] = None
        self.num_iter: Optional[int] = None
        # Per-iteration relative residual norms (populated only when
        # ``record_residuals`` is True).
        self.residuals: list[float] = []

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------
    def solve(self) -> Any:
        if self.space is None:
            return self._solve_scipy()
        return self._solve_hilbert()

    # ------------------------------------------------------------------
    # scipy fast path
    # ------------------------------------------------------------------
    def _solve_scipy(self) -> NDArray:
        b_arr = np.asarray(self.b, dtype=np.float64).reshape(-1)
        n = b_arr.shape[0]

        if callable(self.A) and not scipy.sparse.issparse(self.A) \
                and not isinstance(self.A, np.ndarray):
            A_op = scipy.sparse.linalg.LinearOperator(
                shape=(n, n), matvec=self.A, dtype=np.float64
            )
        else:
            A_op = self.A

        if self.precond is None:
            M_op = None
        elif callable(self.precond) and not scipy.sparse.issparse(self.precond) \
                and not isinstance(self.precond, np.ndarray):
            M_op = scipy.sparse.linalg.LinearOperator(
                shape=(n, n), matvec=self.precond, dtype=np.float64
            )
        else:
            M_op = self.precond

        if self.initial is None:
            x0 = np.zeros(n, dtype=np.float64)
        else:
            x0 = np.asarray(self.initial, dtype=np.float64).reshape(-1)

        # Per-iteration callback: records ``||b - A xk|| / ||b||`` (one extra
        # matvec), calls ``iterate_callback`` and raises to stop on
        # ``convergence_test``, since scipy's callback cannot request a stop.
        ct = self.convergence_test
        icb = self.iterate_callback
        n_iter_box = [0]
        callback = None
        if self.record_residuals or ct is not None or icb is not None:
            b_norm = float(np.linalg.norm(b_arr)) or 1.0

            def callback(xk, _A=A_op, _b=b_arr, _bn=b_norm):
                n_iter_box[0] += 1
                k = n_iter_box[0]
                xk_arr = np.asarray(xk, dtype=np.float64).reshape(-1)
                if self.record_residuals:
                    rk = _b - np.asarray(_A @ xk_arr).reshape(-1)
                    self.residuals.append(float(np.linalg.norm(rk) / _bn))
                if icb is not None:
                    icb(k, xk_arr)
                if ct is not None and ct(xk_arr):
                    raise _MinresConverged(xk_arr, k)

        # scipy's minres has no absolute tolerance; emulate ``atol`` by
        # inflating ``rtol``.
        rtol_eff = self.rtol
        if self.atol > 0.0:
            bnorm = float(np.linalg.norm(b_arr))
            if bnorm > 0.0:
                rtol_eff = max(rtol_eff, self.atol / bnorm)

        # scipy >=1.12 uses ``rtol``; older versions use ``tol``.
        try:
            try:
                x, info = scipy.sparse.linalg.minres(
                    A_op, b_arr, x0=x0, rtol=rtol_eff,
                    maxiter=self.max_iter, M=M_op, show=self.verbose,
                    callback=callback,
                )
            except TypeError:
                x, info = scipy.sparse.linalg.minres(
                    A_op, b_arr, x0=x0, tol=rtol_eff,
                    maxiter=self.max_iter, M=M_op, show=self.verbose,
                    callback=callback,
                )
            self.iter = x
            self.info = int(info)
            # scipy reports no iteration count: use the callback counter, else
            # ``info`` (maxiter at the cap).
            self.num_iter = (n_iter_box[0] if callback is not None
                             else (int(info) if info > 0 else None))
        except _MinresConverged as conv:
            self.iter = conv.xk
            self.info = 0
            self.num_iter = conv.k
        return self.iter

    # ------------------------------------------------------------------
    # Abstract Hilbert-space path
    # ------------------------------------------------------------------
    def _solve_hilbert(self) -> Any:
        space = self.space
        assert space is not None

        if not callable(self.A):
            raise TypeError(
                "When ``space`` is supplied, ``A`` must be a callable "
                "vector -> vector (got a non-callable; only the scipy "
                "fast path accepts sparse matrices)."
            )
        A_fun = self.A
        precond = self.precond if self.precond is not None else (lambda x: x)
        initial = self.initial if self.initial is not None else space.zero

        x, info, num_iter = self._minres_hilbert(
            A_fun=A_fun,
            b=self.b,
            space=space,
            precond=precond,
            initial=initial,
            rtol=self.rtol,
            atol=self.atol,
            max_iter=self.max_iter,
            verbose=self.verbose,
        )
        self.iter = x
        self.info = int(info)
        self.num_iter = int(num_iter)
        return x

    # ------------------------------------------------------------------
    # Hilbert-space-generic MINRES
    # ------------------------------------------------------------------
    @staticmethod
    def _minres_hilbert(
        A_fun: Callable[[Any], Any],
        b: Any,
        space: FEMSpaceHilbertOp,
        precond: Callable[[Any], Any],
        initial: Any,
        rtol: float,
        atol: float,
        max_iter: int,
        verbose: bool,
    ) -> tuple[Any, int, int]:
        """Run preconditioned MINRES on a user-defined Hilbert space.

        All vector arithmetic goes through ``space``, never ``+``, ``-``,
        ``*`` or ``@``.  Stopping criterion:
        ``|phi_bar_k| <= max(rtol * beta_1, atol)``.  Returns
        ``(x, info, k)`` with ``info = 0`` when converged (or the initial
        residual was already below the stopping target) and ``info > 0`` when
        the iteration cap was reached.
        """
        add, sub, scale, inner = space.add, space.sub, space.scale, space.inner
        zero = space.zero

        x = initial
        r = sub(b, A_fun(x))
        pre_r = precond(r)
        beta1 = float(np.sqrt(inner(r, pre_r)))
        # The initial residual can only beat the target via the absolute
        # floor (the relative term is ``rtol * beta1`` >= ``beta1`` only
        # for rtol >= 1); ``beta1 == 0`` covers an exact initial guess.
        if beta1 == 0.0 or beta1 <= atol:
            return x, 0, 0

        beta = beta1
        dbar = 0.0
        epsln = 0.0
        cs = -1.0
        sn = 0.0
        phibar = beta1
        w = zero
        w2 = zero

        v = scale(1.0 / beta, r)
        z = scale(1.0 / beta, pre_r)

        v_old = zero  # placeholder; reset after the first iteration
        for k in range(max_iter):
            # ----- Lanczos step -----
            if k == 0:
                q = A_fun(z)
            else:
                q = sub(A_fun(z), scale(beta, v_old))
            alpha = float(inner(z, q))
            q = sub(q, scale(alpha, v))
            g = precond(q)
            beta_old = beta
            beta = float(np.sqrt(inner(q, g)))

            z_old = z
            if beta > 0.0:
                z = scale(1.0 / beta, g)
                v_old = v
                v = scale(1.0 / beta, q)
            else:
                # Lucky breakdown (``q = 0``): this step's Givens rotation
                # (``sn = beta / gamma = 0``) drives ``phi_bar`` to zero, the
                # update below gives the exact solution and the stopping test
                # returns it, so ``z`` / ``v`` are never used again.
                v_old = v
                z = zero
                v = zero

            # ----- Givens rotation (eliminate sub-diagonal) -----
            oldeps = epsln
            delta = cs * dbar + sn * alpha
            gbar = sn * dbar - cs * alpha
            epsln = sn * beta
            dbar = -cs * beta
            gamma = float(np.linalg.norm([gbar, beta]))
            cs = gbar / gamma
            sn = beta / gamma
            phi = cs * phibar
            phibar = sn * phibar
            denom = 1.0 / gamma

            # ----- Update the iterate -----
            w1 = w2
            w2 = w
            tmp1 = scale(-oldeps, w1)
            tmp2 = scale(-delta, w2)
            tmp3 = add(z_old, add(tmp1, tmp2))
            w = scale(denom, tmp3)
            x = add(x, scale(phi, w))

            current_residual = abs(phibar) / beta1
            if verbose:
                print(f"  [MINRES it {k + 1:03d}]  |phi_bar|/beta1 = "
                      f"{current_residual:.3e}")
            if abs(phibar) <= stopping_target(beta1, rtol, atol):
                return x, 0, k + 1

        return x, max_iter, max_iter
