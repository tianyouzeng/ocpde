"""Semi-discrete space-time front-end + lowering layer for parabolic OCPs.

This package defines a first-order-in-time semi-discrete PDE / objective and
*lowers* them onto the library's IR -- ``PDELinear``,
``PDENonlinear`` (via :class:`TDPDENonlinear`),
``QuadObjective``, ``Preconditioner`` -- re-attaching (time x space)
structure via :class:`SpaceTimeLayout`.  Solvers consume only that IR
and never see the spacetime types.

Typical use (spatial matrices assembled with any FEM library)::

    K = fem.stiffness_free(a)
    lump = fem.mass_lumped_free().diagonal()
    M_op = scipy.sparse.diags(lump)        # lumped state mass
    tdpde = TDPDELinear(
        lhs_mat_1=M_op, lhs_mat_0=K, control_ops=[M_op],
        initial=y0_vec, free_coords=free_coords,
    )
    scheme = BackwardEuler(n_t=N_T, t_final=T)
    pde, layout = tdpde.discretize(scheme, spatial_precond=mg, install_as="precond")
    obj = TimeHomoQuadObjective(
        layout, state_hess=M_op, control_hess=M_op, state_target=y_d,
        state_weight=1.0, control_weight=alpha,
        state_hess_lump=lump, control_hess_lump=lump,
    )
    problem = OCProblem(pde=pde, obj=obj)
"""

from .layout import SpaceTimeLayout
from .schemes import (
    TimeDiscretization,
    BackwardEuler,
    SemiImplicitEuler,
    SpatialOperators,
    ControlCoupling,
    BlockStructure,
)
from .bidiag import BlkBidiagSweep
from .pde import TDPDELinear
from .pde_nonlinear import TDPDENonlinear
from .objective import TimeHomoQuadObjective
from .objective_integrated import TimeIntObjective

__all__ = [
    "SpaceTimeLayout",
    "TimeDiscretization",
    "BackwardEuler",
    "SemiImplicitEuler",
    "SpatialOperators",
    "ControlCoupling",
    "BlockStructure",
    "BlkBidiagSweep",
    "TDPDELinear",
    "TDPDENonlinear",
    "TimeHomoQuadObjective",
    "TimeIntObjective",
]
