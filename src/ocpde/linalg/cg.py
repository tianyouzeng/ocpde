"""Preconditioned Conjugate Gradient with optional abstract-Hilbert-space iterates.

:class:`CG` solves a symmetric positive-(semi)definite system ``A x = b`` with
left preconditioning along one of two paths:

1. ``space=None`` (default).  Vectors are 1-D ``numpy.ndarray``; the class
   delegates to :func:`scipy.sparse.linalg.cg`, accepting any ``A`` /
   preconditioner form scipy supports.

2. ``space`` is a :class:`~ocpde.linalg.FEMSpaceHilbertOp`.  Vectors are any
   objects the operations of ``space`` accept, ``A`` and ``precond`` must be
   callables ``vector -> vector``, and CG runs in the inner product of
   ``space`` (e.g. the mass-induced ``<u, v> = u^T R v`` of a finite-element
   control space).

For a SPD operator ``A`` and SPD preconditioner ``M``, with iterates
under inner product ``<.,.>`` and ``A`` self-adjoint under that inner
product, both paths converge to the same minimiser of
``1/2 <x, A x> - <b, x>``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Optional, Union

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
from numpy.typing import NDArray

from .fem_hilbert_translater import FEMSpaceHilbertOp
from ..utils.stopping import relative_quantity, stopping_target
from ..utils.vector import as_vector


__all__ = ["CG"]


class CG:
    """Preconditioned Conjugate Gradient for symmetric positive-(semi)definite ``A x = b``.

    :meth:`solve` returns ``(x, info)`` in the layout of
    :func:`scipy.sparse.linalg.cg`: ``info = 0`` on convergence, the number of
    iterations performed when the cap was hit or ``iterate_callback`` stopped the
    solve, negative from scipy on illegal input.  It also sets ``iter`` (``x``),
    ``info`` and ``num_iter``, the iteration count, which the scipy path knows
    only when ``info > 0`` (else ``None``).

    Parameters
    ----------
    A : sparse matrix | ndarray | LinearOperator | callable
        Symmetric positive-(semi)definite operator: any form accepted by
        :func:`scipy.sparse.linalg.cg` when ``space is None``, else a callable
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
        Relative stopping tolerance (default ``1e-8``): converged when
        ``||r_k|| <= max(rtol * ||b||, atol)``, in the dual norm of ``space``
        on the abstract path (scipy convention; ``||b|| = ||r_0||`` for the
        default zero initial guess).
    atol : float
        Absolute floor of the stopping test (default ``0.0``: purely
        relative).  Set ``rtol=0`` for a purely absolute test.
    max_iter : int
        Maximum CG iterations (default ``1000``).
    verbose : bool
        If ``True``, print per-iteration (preconditioned) residual norm.
    iterate_callback : callable, optional
        ``(k, x_k) -> bool`` called after the stopping test of iteration
        ``k >= 1``; ``True`` ends the solve with ``info = k`` unless that
        iteration converged.  Abstract-Hilbert-space path only.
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
        max_iter: int = 1000,
        verbose: bool = False,
        record_residuals: bool = False,
        iterate_callback: Optional[Callable[[int, Any], bool]] = None,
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
        self.iterate_callback = iterate_callback

        self.iter: Any = None
        self.info: Optional[int] = None
        self.num_iter: Optional[int] = None
        # Final ``||r_k||`` and ``||r_k|| / ||b||`` in the dual norm; ``None`` on
        # the scipy path.
        self.residual: Optional[float] = None
        self.relative_residual: Optional[float] = None
        # Per-iteration relative residual norms ``||r_k|| / ||r_0||``
        # (populated only when ``record_residuals`` is True).
        self.residuals: list[float] = []

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------
    def solve(self) -> tuple[Any, int]:
        """Run CG.  Returns ``(x, info)`` -- see class docstring."""
        if self.space is None:
            return self._solve_scipy()
        return self._solve_hilbert()

    # ------------------------------------------------------------------
    # scipy fast path
    # ------------------------------------------------------------------
    def _solve_scipy(self) -> tuple[NDArray, int]:
        if self.iterate_callback is not None:
            raise ValueError("iterate_callback needs an abstract space; pass space.")
        b_arr = as_vector(self.b)
        n = b_arr.shape[0]

        if callable(self.A) and not scipy.sparse.issparse(self.A) \
                and not isinstance(self.A, np.ndarray):
            A_op = scipy.sparse.linalg.LinearOperator(
                shape=(n, n), matvec=self.A, dtype=np.float64   # type: ignore
            )
        else:
            A_op = self.A

        if self.precond is None:
            M_op = None
        elif callable(self.precond) and not scipy.sparse.issparse(self.precond) \
                and not isinstance(self.precond, np.ndarray):
            M_op = scipy.sparse.linalg.LinearOperator(
                shape=(n, n), matvec=self.precond, dtype=np.float64     # type: ignore
            )
        else:
            M_op = self.precond

        if self.initial is None:
            x0 = np.zeros(n, dtype=np.float64)
        else:
            x0 = as_vector(self.initial)

        try:
            x, info = scipy.sparse.linalg.cg(
                A_op, b_arr, x0=x0, rtol=self.rtol, atol=self.atol,
                maxiter=self.max_iter, M=M_op,
            )
        except TypeError:
            # SciPy < 1.12 takes 'tol' instead of 'rtol'.
            x, info = scipy.sparse.linalg.cg(
                A_op, b_arr, x0=x0, tol=self.rtol, atol=self.atol,   # type: ignore
                maxiter=self.max_iter, M=M_op,
            )

        info_int = int(info)
        self.iter = x
        self.info = info_int
        self.num_iter = info_int if info_int > 0 else None
        return x, info_int

    # ------------------------------------------------------------------
    # Abstract Hilbert-space path
    # ------------------------------------------------------------------
    def _solve_hilbert(self) -> tuple[Any, int]:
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

        residuals = self.residuals if self.record_residuals else None
        x, info, num_iter, r_norm, b_norm = self._cg_hilbert(
            A_fun=A_fun,
            b=self.b,
            space=space,
            precond=precond,
            initial=initial,
            rtol=self.rtol,
            atol=self.atol,
            max_iter=self.max_iter,
            verbose=self.verbose,
            residuals=residuals,
            iterate_callback=self.iterate_callback,
        )
        info_int = int(info)
        self.iter = x
        self.info = info_int
        self.num_iter = int(num_iter)
        self.residual = float(r_norm)
        self.relative_residual = relative_quantity(float(r_norm), float(b_norm))
        return x, info_int

    # ------------------------------------------------------------------
    # Hilbert-space-generic CG
    # ------------------------------------------------------------------
    @staticmethod
    def _cg_hilbert(
        A_fun: Callable[[Any], Any],
        b: Any,
        space: FEMSpaceHilbertOp,
        precond: Callable[[Any], Any],
        initial: Any,
        rtol: float,
        atol: float,
        max_iter: int,
        verbose: bool,
        residuals: Optional[list] = None,
        iterate_callback: Optional[Callable[[int, Any], bool]] = None,
    ) -> tuple[Any, int, int, float, float]:
        """Run preconditioned CG on a user-defined Hilbert space.

        Stopping criterion: ``||r_k|| <= max(rtol * ||b||, atol)`` in the dual
        norm of ``space`` (``||b|| = ||r_0||`` for a zero initial guess).

        Returns ``(x, info, num_iter, r_norm, b_norm)`` with the scipy
        convention on ``info``: ``0`` on convergence, else the positive
        iteration count, at the cap or when ``iterate_callback`` stops the solve.
        ``num_iter`` is always the number of CG iterations performed.  ``r_norm`` is
        the dual-norm residual at ``x`` and ``b_norm`` its stopping reference.
        """
        add, sub, scale, inner = space.add, space.sub, space.scale, space.inner

        x = initial
        # ``A`` is linear, so ``r_0 = b`` at a zero guess: skip that (possibly
        # PDE-solve) matvec.
        x_is_zero = space.norm(x) == 0.0
        if x_is_zero:
            r = sub(b, space.zero)   # fresh copy of ``b``; no matvec
        else:
            r = sub(b, A_fun(x))
        z = precond(r)
        p = z
        rz = float(inner(r, z))

        # The residual ``r = b - A x`` is a covector, measured in the dual
        # (Riesz) norm; the recurrence stays in the ``space`` inner product.
        b_norm = space.dual_norm(b)
        r0_norm = b_norm if x_is_zero else space.dual_norm(r)
        target = stopping_target(b_norm, rtol, atol)
        # ``r0_norm == 0.0`` (exact initial guess) exits here, so the
        # ``residuals`` normalisation below never divides by zero.
        if r0_norm == 0.0 or r0_norm <= target:
            return x, 0, 0, r0_norm, b_norm

        # Residual norm at ``x``; seeded so a first-pass ``pAp <= 0``
        # breakdown (and ``max_iter == 0``) still report the norm at ``x``.
        r_norm = r0_norm

        for k in range(max_iter):
            Ap = A_fun(p)
            pAp = float(inner(p, Ap))
            if pAp <= 0.0:
                # Loss of positive definiteness (typically rounding near
                # convergence): return the current iterate.
                return x, 0, k, r_norm, b_norm
            alpha = rz / pAp
            x = add(x, scale(alpha, p))
            r_new = sub(r, scale(alpha, Ap))
            z_new = precond(r_new)
            rz_old = rz
            rz = float(inner(r_new, z_new))

            r_norm = space.dual_norm(r_new)
            if residuals is not None:
                residuals.append(float(r_norm / r0_norm))
            if verbose:
                print(f"  [CG it {k + 1:03d}]  ||r||/||r0|| = "
                      f"{r_norm / r0_norm:.3e}")
            converged = r_norm <= target
            if (iterate_callback is not None and iterate_callback(k + 1, x)
                    and not converged):
                return x, k + 1, k + 1, r_norm, b_norm
            if converged:
                return x, 0, k + 1, r_norm, b_norm

            beta = rz / rz_old
            p = add(z_new, scale(beta, p))
            r = r_new
            z = z_new

        return x, max_iter, max_iter, r_norm, b_norm
