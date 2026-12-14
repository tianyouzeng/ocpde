from abc import ABC, abstractmethod

class OCProblemBase(ABC):
    """Abstract base class for optimal control problems."""

    # @abstractmethod
    # def get_objective(self):
    #     """Return the objective functional of the optimal control problem."""
    #     raise NotImplementedError("Subclasses must implement this method")

    # @abstractmethod
    # def get_state_equation(self):
    #     """Return the state equation (PDE) of the optimal control problem."""
    #     raise NotImplementedError("Subclasses must implement this method")

    # @abstractmethod
    # def get_control_constraints(self):
    #     """Return the control constraints of the optimal control problem."""
    #     raise NotImplementedError("Subclasses must implement this method")