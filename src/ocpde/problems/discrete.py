from typing import Optional, Union

from .base import OCProblemBase
from .pde import PDELinear, PDENonlinear
from .objective import Objective
from .constraint import ControlConstraint, StateConstraint


class OCProblem(OCProblemBase):
    '''
    Discretized OC problem with stacked (multi-block) control.

    The control vector is the concatenation of per-block controls
    `[u_1, ..., u_K]`; the PDE supplies the matching block sizes via
    `pde.control_block_sizes`.  The objective and the (optional) constraint
    must use the same block layout.

    Both constraints are optional.  Ordinary solvers cannot enforce a
    ``state_constraint`` (``y_lb <= y <= y_ub`` on the state DOFs) and reject a
    problem that still carries one; hand it to a state-constraint driver
    instead (``ocpde.solvers.moreau_yosida``, ``alm``, ``admm_sc`` or
    ``lavrentiev``).  The first three absorb or split the box and hand their
    inner solver a problem with ``state_constraint=None``; the last replaces
    it by a mixed ``y + eps*u`` constraint solved in place.
    '''

    def __init__(
        self,
        pde: Union[PDELinear, PDENonlinear],
        obj: Objective,
        control_constraint: Optional[ControlConstraint] = None,
        state_constraint: Optional[StateConstraint] = None,
    ):
        if control_constraint is not None and not isinstance(
            control_constraint, ControlConstraint
        ):
            raise TypeError(
                "control_constraint must be a ControlConstraint instance "
                "or None."
            )
        if state_constraint is not None:
            if not isinstance(state_constraint, StateConstraint):
                raise TypeError(
                    "state_constraint must be a StateConstraint instance "
                    "or None."
                )
            if state_constraint.num_state_dof != pde.num_state_dof:
                raise ValueError(
                    f"state_constraint num_state_dof "
                    f"{state_constraint.num_state_dof} does not match "
                    f"pde.num_state_dof {pde.num_state_dof}."
                )
        self.pde = pde
        self.obj = obj
        self.control_constraint = control_constraint
        self.state_constraint = state_constraint

        if (
            control_constraint is not None
            and control_constraint.block_sizes != pde.control_block_sizes
        ):
            raise ValueError(
                f"control_constraint block_sizes {control_constraint.block_sizes} "
                f"do not match pde.control_block_sizes {pde.control_block_sizes}."
            )
        # Cross-check with objective block layout when available.
        obj_blocks = getattr(obj, "control_block_sizes", None)
        if obj_blocks is not None and tuple(obj_blocks) != pde.control_block_sizes:
            raise ValueError(
                f"objective control_block_sizes {tuple(obj_blocks)} do not match "
                f"pde.control_block_sizes {pde.control_block_sizes}."
            )
        obj_state = getattr(obj, "num_state_dof", None)
        if obj_state is not None and int(obj_state) != pde.num_state_dof:
            raise ValueError(
                f"objective num_state_dof {obj_state} does not match "
                f"pde.num_state_dof {pde.num_state_dof}."
            )
