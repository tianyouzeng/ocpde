"""Problem definitions for PDE-constrained optimal control."""

from .base import OCProblemBase
from .discrete import OCProblem
from .pde import PDEBase, PDELinear, PDENonlinear
from .objective import (
    ObjectiveBase,
    Objective,
    QuadObjective,
    StateQuadTerm,
    ControlQuadTerm,
)
from .constraint import (
    Constraint,
    ControlConstraint,
    StateConstraint,
)

__all__ = [
    "OCProblemBase",
    "OCProblem",
    "PDEBase",
    "PDELinear",
    "PDENonlinear",
    "ObjectiveBase",
    "Objective",
    "QuadObjective",
    "StateQuadTerm",
    "ControlQuadTerm",
    "Constraint",
    "ControlConstraint",
    "StateConstraint",
]

