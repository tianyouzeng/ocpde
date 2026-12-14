"""Hilbert-space operations on FEM coefficient vectors.

A flat array is either the coefficient vector ``u = (u_i)`` of a function
``u(x) = sum_i u_i phi_i(x)`` in H, or a covector ``g in H*`` given by its
action ``g_i = g(phi_i)`` on the nodal basis.  The Gram (mass) matrix
``R_ij = (phi_i, phi_j)_H`` relates the two: ``<u, v>_H = u^T R v``,
``||u||_H = sqrt(u^T R u)``, and the Riesz map ``H* -> H`` is
``g |-> R^{-1} g`` (for a discrete gradient ``g``, the steepest-descent
direction in H).  Addition, subtraction and scaling do not involve ``R``.
``gram=None`` selects the Euclidean case ``R = I``.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Union

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
from numpy.typing import NDArray

from ..utils.vector import as_vector


__all__ = ["FEMSpaceHilbertOp"]


class FEMSpaceHilbertOp:
    """Finite-element coefficient space with Hilbert-space semantics.

    Parameters
    ----------
    gram
        SPD Gram matrix ``R`` of the basis.  ``None`` selects the
        Euclidean inner product (``R = I``).  A list / tuple of blocks
        is assembled into a block-diagonal matrix (the layout of
        ``PDELinear.mass_mat_control_space`` for multi-block controls).
    size
        Dimension ``N`` of the coefficient space.  Required only when
        ``gram is None`` (no shape to read from); otherwise inferred
        from ``gram.shape[0]`` and an explicit ``size`` is cross-checked.
    gram_lump
        Optional strictly-positive lumped diagonal of ``gram`` (length
        ``N`` array, or a sequence of per-block arrays that gets
        concatenated to match the block-diagonal layout of ``gram``).
        When supplied, :meth:`riesz` solves ``R x = g`` with
        preconditioned CG using ``diag(gram_lump)^{-1}`` as Jacobi
        preconditioner.
    riesz_tol, riesz_max_iter
        Inner-CG settings for the Riesz solve (defaults ``1e-10``, ``1000``).
    """

    def __init__(
        self,
        gram: Optional[Union[Any, Sequence[Any]]] = None,
        size: Optional[int] = None,
        gram_lump: Optional[Union[Any, Sequence[Any]]] = None,
        riesz_tol: float = 1e-10,
        riesz_max_iter: int = 1000,
    ) -> None:
        if gram is None:
            if size is None:
                raise ValueError(
                    "FEMSpaceHilbertOp: either 'gram' or 'size' must be supplied."
                )
            if gram_lump is not None:
                raise ValueError(
                    "FEMSpaceHilbertOp: 'gram_lump' is only meaningful when "
                    "'gram' is supplied."
                )
            self._gram: Any = None
            self._n: int = int(size)
        else:
            if isinstance(gram, (list, tuple)):
                if len(gram) == 0:
                    raise ValueError("FEMSpaceHilbertOp: 'gram' sequence is empty.")
                blocks = [scipy.sparse.csr_array(B) for B in gram]
                if len(blocks) == 1:
                    R: Any = blocks[0]
                else:
                    R = scipy.sparse.csr_array(
                        scipy.sparse.block_diag(blocks, format="csr")
                    )
            else:
                R = scipy.sparse.csr_array(gram)
            if R.shape[0] != R.shape[1]:
                raise ValueError(
                    f"FEMSpaceHilbertOp: gram must be square; got shape {R.shape}."
                )
            self._gram = R
            self._n = int(R.shape[0])
            if size is not None and int(size) != self._n:
                raise ValueError(
                    f"FEMSpaceHilbertOp: size={size} inconsistent with gram of "
                    f"shape {R.shape}."
                )

        # Lumped-mass Jacobi preconditioner for the PCG-based Riesz solve.
        if gram_lump is None:
            # Try the diagonal of ``gram``.
            gram_lump_candidate = as_vector(
                self._gram.diagonal() if self._gram is not None else np.ones(self._n)
            )
            if np.all(gram_lump_candidate > 0.0):
                self._gram_lump = gram_lump_candidate
                self._lump_inv_mat = scipy.sparse.csr_array(
                    scipy.sparse.diags(1.0 / gram_lump_candidate, format="csr")
                )
            else:
                self._gram_lump: Optional[NDArray] = None
                self._lump_inv_mat: Any = None
        else:
            if isinstance(gram_lump, (list, tuple)):
                if len(gram_lump) == 0:
                    raise ValueError(
                        "FEMSpaceHilbertOp: 'gram_lump' sequence is empty."
                    )
                lump = np.concatenate(
                    [as_vector(d) for d in gram_lump]
                )
            else:
                lump = as_vector(gram_lump)
            if lump.shape[0] != self._n:
                raise ValueError(
                    f"FEMSpaceHilbertOp: gram_lump length {lump.shape[0]} does "
                    f"not match coefficient-space dimension {self._n}."
                )
            if not np.all(lump > 0.0):
                raise ValueError(
                    "FEMSpaceHilbertOp: 'gram_lump' must be strictly positive."
                )
            self._gram_lump = lump
            self._lump_inv_mat = scipy.sparse.csr_array(
                scipy.sparse.diags(1.0 / lump, format="csr")
            )

        self._riesz_tol = float(riesz_tol)
        self._riesz_max_iter = int(riesz_max_iter)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def n(self) -> int:
        return self._n

    @property
    def gram(self) -> Any:
        return self._gram

    @property
    def is_euclidean(self) -> bool:
        return self._gram is None

    @property
    def zero(self) -> NDArray:
        """A fresh zero coefficient vector of length :attr:`n`."""
        return np.zeros(self._n, dtype=np.float64)

    # ------------------------------------------------------------------
    # Basis-linear vector operations (independent of R)
    # ------------------------------------------------------------------
    @staticmethod
    def add(u: NDArray, v: NDArray) -> NDArray:
        return np.asarray(u).reshape(-1) + np.asarray(v).reshape(-1)

    @staticmethod
    def sub(u: NDArray, v: NDArray) -> NDArray:
        return np.asarray(u).reshape(-1) - np.asarray(v).reshape(-1)

    @staticmethod
    def scale(alpha: float, u: NDArray) -> NDArray:
        return float(alpha) * np.asarray(u).reshape(-1)

    # ------------------------------------------------------------------
    # Hilbert-space operations (involve R)
    # ------------------------------------------------------------------
    def inner(self, u: NDArray, v: NDArray) -> float:
        """Hilbert-space inner product ``<u, v>_H = u^T R v``."""
        u_arr = np.asarray(u).reshape(-1)
        v_arr = np.asarray(v).reshape(-1)
        if self._gram is None:
            return float(u_arr @ v_arr)
        return float(u_arr @ np.asarray(self._gram @ v_arr).reshape(-1))

    def norm(self, u: NDArray) -> float:
        """Induced (primal) norm ``||u||_H = sqrt(u^T R u)``.

        For a covector ``g`` (e.g. a gradient or residual) use :meth:`dual_norm`:
        ``norm`` would carry a spurious extra factor of ``R``.
        """
        return float(np.sqrt(self.inner(u, u)))

    def dual_norm(self, g: NDArray) -> float:
        """Dual (Riesz) norm of a covector ``g``: ``||g||_{H*} = sqrt(g^T R^{-1} g)``.

        This equals the H-norm of ``g``'s Riesz representative ``R^{-1} g``.
        Computed as ``sqrt(g . riesz(g))`` (one Riesz solve); for the Euclidean
        space (``R = I``) it coincides with :meth:`norm`.
        """
        g_arr = np.asarray(g, dtype=np.float64).reshape(-1)
        if self._gram is None:
            return float(np.linalg.norm(g_arr))
        return float(np.sqrt(max(g_arr @ np.asarray(self.riesz(g_arr)).reshape(-1), 0.0)))

    def riesz_and_dual_norm(self, g: NDArray) -> tuple[NDArray, float]:
        """Return ``(riesz(g), dual_norm(g))`` from a single Riesz solve."""
        g_arr = np.asarray(g, dtype=np.float64).reshape(-1)
        z = self.riesz(g_arr)
        if self._gram is None:
            return z, float(np.linalg.norm(g_arr))
        return z, float(np.sqrt(max(g_arr @ z, 0.0)))

    def riesz(self, g: NDArray) -> NDArray:
        """Riesz map ``H* -> H``,  ``g |-> R^{-1} g``.

        Given a covector ``g`` (e.g. a discrete gradient), returns the
        coefficient vector of its Riesz representative in H, solving
        ``R x = g`` by CG, Jacobi-preconditioned by ``diag(gram_lump)^{-1}``
        when ``gram_lump`` was supplied at construction.
        """
        g_arr = np.asarray(g, dtype=np.float64).reshape(-1)
        if self._gram is None:
            return g_arr.copy()
        if self._lump_inv_mat is not None:
            x, info = scipy.sparse.linalg.cg(
                self._gram, g_arr,
                rtol=self._riesz_tol,
                maxiter=self._riesz_max_iter,
                M=self._lump_inv_mat,
            )
        else:
            x, info = scipy.sparse.linalg.cg(
                self._gram, g_arr,
                rtol=self._riesz_tol,
                maxiter=self._riesz_max_iter,
            )
        if info != 0:
            raise RuntimeError(
                f"FEMSpaceHilbertOp.riesz: PCG failed to converge in "
                f"{self._riesz_max_iter} iterations with residual norm "
                f"{info:.2e} > tol {self._riesz_tol:.2e}."
            )
        return as_vector(x)

    # ------------------------------------------------------------------
    # String / instance dispatch -- used by the solver constructors
    # ------------------------------------------------------------------
    @staticmethod
    def from_spec(
        spec: Union[str, "FEMSpaceHilbertOp"],
        pde: Optional[Any] = None,
    ) -> "FEMSpaceHilbertOp":
        """Resolve ``spec`` into an :class:`FEMSpaceHilbertOp`.

        Parameters
        ----------
        spec
            - ``"mass"``: use the FEM mass matrix(es) of ``pde``'s
              control space (``pde.mass_mat_control_space``) as the
              Gram matrix, and the lumped diagonals
              (``pde.control_lump_diags``) as the Jacobi preconditioner
              for the Riesz PCG.
            - ``"euclidean"``: ``R = I``.
            - :class:`FEMSpaceHilbertOp` instance: returned unchanged.

        pde
            Required when ``spec`` is a string.  Provides
            ``num_control_dof``, ``mass_mat_control_space``, and
            ``control_lump_diags``.
        """
        if isinstance(spec, FEMSpaceHilbertOp):
            return spec
        if not isinstance(spec, str):
            raise TypeError(
                f"inner_product must be 'mass', 'euclidean', or an "
                f"FEMSpaceHilbertOp; got {type(spec).__name__}."
            )
        if pde is None:
            raise TypeError(
                f"inner_product={spec!r} requires the 'pde' argument."
            )
        key = spec.lower()
        N = int(pde.num_control_dof)
        if key == "euclidean":
            return FEMSpaceHilbertOp(gram=None, size=N)
        if key == "mass":
            blocks = list(pde.mass_mat_control_space)
            lumps = (
                list(pde.control_lump_diags)
                if getattr(pde, "control_lump_diags", None) is not None
                else None
            )
            return FEMSpaceHilbertOp(gram=blocks, gram_lump=lumps, size=N)
        raise ValueError(
            f"inner_product string must be 'mass' or 'euclidean'; "
            f"got {spec!r}."
        )
