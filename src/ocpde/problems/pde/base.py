from abc import ABC


class PDEBase(ABC):
    """Abstract base class for a PDE.

    The PDE is a discretized weak-form equation; the user decides how it is
    discretized, e.g. with FEniCS/Firedrake or custom code.
    """
