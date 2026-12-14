"""Chebyshev-smoothed geometric multigrid.

:class:`ChebyshevSmootherMixin` overrides only the smoother hooks of
:class:`GeometricMultigrid` (``_smoother_setup`` / ``_presmooth`` /
``_postsmooth``) with a fixed-degree Chebyshev polynomial in ``D^{-1} A`` on a
per-level spectral window; the V-cycle skeleton, Galerkin coarse operators,
transfer kernels and the ``(A_free_list, Smoother_list, invA_c)`` state
contract are unchanged.  Degree ``k`` damps every error mode with
``lambda(D^{-1}A) in [lmin, lmax]`` by ``1/T_k((lmax + lmin) / (lmax - lmin))``,
independent of how strongly a nonnegative diagonal shift of the level matrices
jumps.

* The per-level payload ``(diag_inv, lmin, lmax)`` is rebuilt on every
  ``set_matrix`` call, so iteration-dependent shifts always see fresh
  spectral windows.
* ``lmax`` is the Gershgorin bound ``max_i sum_j |A_ij| / A_ii`` of
  ``D^{-1} A`` -- an upper bound on the true spectrum for any symmetric
  ``A`` with positive diagonal, so the polynomial can never be applied
  outside its stability window (an underestimated ``lmax`` would amplify
  the top modes).
* The recurrence is the exact Chebyshev semi-iteration with fixed work: no
  early exit, no norms, no adaptivity, identical pre- and post-smoothing.
  Each application is therefore a fixed polynomial in ``D^{-1} A`` -- a
  linear, symmetric map -- so the V-cycle remains a valid MINRES
  preconditioner block.
* The degree is the same on every level (the ``mui`` doubling schedule of
  the Jacobi smoother is ignored).
"""

import numpy as np

from .triangle import TriangleP1Multigrid


class ChebyshevSmootherMixin:
    """Chebyshev smoothing hooks for :class:`GeometricMultigrid` subclasses.

    Mix in *before* the concrete hierarchy class::

        class TriangleP1ChebyshevMultigrid(
                ChebyshevSmootherMixin, TriangleP1Multigrid):
            pass

    (also composable with ``PrebuiltMultigrid`` for external hierarchies).

    Caller contract: the matrices handed to ``set_matrix`` must be
    symmetric positive definite.  Only the strictly positive diagonal is
    checked at runtime.  For non-SPD input the real Gershgorin window
    need not enclose the spectrum of ``D^{-1} A``, and neither the
    smoother-stability nor the SPD-V-cycle / MINRES-preconditioner claims
    of the module docstring apply.

    Parameters
    ----------
    cheby_degree : int
        Polynomial degree per pre-/post-smoothing application (default 10).
    cheby_window_fraction : float
        Lower window edge as a fraction of the per-level Gershgorin bound
        ``lmax``: the smoother targets ``lambda(D^{-1}A) in
        [fraction * lmax, lmax]`` and leaves the modes below the window to
        the coarse-grid correction.  Default 0.25.
    """

    def __init__(
        self,
        *args,
        cheby_degree: int = 10,
        cheby_window_fraction: float = 0.25,
        **kwargs,
    ):
        if int(cheby_degree) < 1:
            raise ValueError("cheby_degree must be a positive integer.")
        if not 0.0 < float(cheby_window_fraction) < 1.0:
            raise ValueError("cheby_window_fraction must lie in (0, 1).")
        self.cheby_degree = int(cheby_degree)
        self.cheby_window_fraction = float(cheby_window_fraction)
        super().__init__(*args, **kwargs)

    # ------------------------------------------------------------------
    # Smoother hooks
    # ------------------------------------------------------------------
    def _smoother_setup(self, matrix):
        """Per-level payload ``(diag_inv, lmin, lmax)`` for ``D^{-1} A``."""
        diag = np.asarray(matrix.diagonal(), dtype=np.float64).reshape(-1, 1)
        if not np.all(diag > 0.0):
            raise ValueError(
                "Chebyshev smoothing requires strictly positive level-matrix "
                "diagonals."
            )
        abs_rowsum = np.asarray(
            abs(matrix).sum(axis=1), dtype=np.float64).reshape(-1, 1)
        # Gershgorin: lambda_max(D^{-1} A) <= max_i sum_j |A_ij| / A_ii.
        lmax = float(np.max(abs_rowsum / diag))
        if not np.isfinite(lmax) or lmax <= 0.0:
            raise ValueError(
                "Chebyshev smoothing: non-finite or nonpositive Gershgorin "
                "bound; check the level matrix."
            )
        return (1.0 / diag, self.cheby_window_fraction * lmax, lmax)

    def _presmooth(self, j, r):
        return self._chebyshev_correction(j, r)

    def _postsmooth(self, j, e, r):
        # k steps from ``e`` == ``e`` plus k steps from zero on A d = r - A e
        # (linear iteration); the identical polynomial pre and post keeps the
        # V-cycle symmetric.
        return e + self._chebyshev_correction(j, r - self.A_free_list[j] @ e)

    def _chebyshev_correction(self, j, r):
        """``cheby_degree`` Chebyshev steps from zero for ``A_j x = r``.

        Preconditioned Chebyshev semi-iteration in the rho-recurrence form
        with inner Jacobi step ``z = diag_inv * res`` on the window from
        :meth:`_smoother_setup`.  In this form the degree-``k`` error
        operator is exactly the scaled-and-shifted Chebyshev polynomial
        ``T_k((d - t)/c) / T_k(d/c)`` at ``t = lambda(D^{-1} A)``.  There is no
        early exit, so the map ``r -> x`` is a fixed symmetric polynomial in
        ``D^{-1} A``.
        """
        diag_inv, lmin, lmax = self.Smoother_list[j]
        A = self.A_free_list[j]
        d = 0.5 * (lmax + lmin)
        c = 0.5 * (lmax - lmin)
        sigma1 = d / c

        res = r
        rho = 1.0 / sigma1
        step = (diag_inv * res) / d
        x = step
        for _ in range(self.cheby_degree - 1):
            res = res - A @ step
            z = diag_inv * res
            rho_new = 1.0 / (2.0 * sigma1 - rho)
            step = (rho_new * rho) * step + (2.0 * rho_new / c) * z
            x = x + step
            rho = rho_new
        return x


class TriangleP1ChebyshevMultigrid(ChebyshevSmootherMixin, TriangleP1Multigrid):
    """:class:`TriangleP1Multigrid` with Chebyshev smoothing.

    Same construction interface as :class:`TriangleP1Multigrid` plus the
    ``cheby_degree`` / ``cheby_window_fraction`` keywords of
    :class:`ChebyshevSmootherMixin`.
    """
