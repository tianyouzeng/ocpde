"""FEniCSx-based automation helpers for linear-PDE assembly + multigrid.

The :class:`FenicsxLinearPDE` helper takes a UFL bilinear form ``a(y, v)``,
a UFL "control coupling" form ``b(u, v)``, a load form ``L(v)``, a Dirichlet
BC list, and a coarse :class:`dolfinx.mesh.Mesh`; it returns ready-to-use
finite-element data (stiffness, mass, lumped-mass diagonal, load vector,
multigrid V-cycle) on the free DOFs of the finest refinement level.  Any
``dolfinx.mesh.Mesh`` and Lagrange ``(family, degree)`` element are supported,
with forms linear in the trial/test functions.

For a parabolic problem, feed ``K_free`` / ``M_lump_free_diag`` into
``TDPDELinear(...)`` (:mod:`ocpde.spacetime`) and lower with
``.discretize(BackwardEuler(...))``.
"""

from .assembler import FenicsxLinearPDE
from .multigrid import PrebuiltMultigrid

__all__ = [
    "FenicsxLinearPDE",
    "PrebuiltMultigrid",
]
