"""Generic linear-algebra utilities (Krylov drivers, FEM Hilbert space).

Operator-level building blocks, independent of :mod:`ocpde.solvers` and
:mod:`ocpde.problems`:

* :class:`~ocpde.linalg.fem_hilbert_translater.FEMSpaceHilbertOp` -- FEM
  coefficient space with the inner product ``<u, v>_H = u^T R v`` and the Riesz
  map ``g |-> R^{-1} g`` from a covector to its coefficient-vector
  representative.
* :class:`~ocpde.linalg.minres.MINRES` -- preconditioned MINRES.
* :class:`~ocpde.linalg.cg.CG` -- preconditioned Conjugate Gradient.
* :mod:`ocpde.linalg.direct` -- reused direct (LU / CHOLMOD) factor closures.
"""

from .cg import CG
from .direct import cholmod_factor, direct_factor, lu_factor
from .fem_hilbert_translater import FEMSpaceHilbertOp
from .minres import MINRES

__all__ = [
    "FEMSpaceHilbertOp", "MINRES", "CG",
    "lu_factor", "cholmod_factor", "direct_factor",
]
