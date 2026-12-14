"""Abstract solver base and the state-constraint guard of the solver constructors."""

from abc import ABC, abstractmethod

from numpy.typing import NDArray


def require_no_state_constraint(problem, solver_name: str) -> None:
    '''Reject a problem that still carries a state constraint.

    A solver that cannot enforce ``y_lb <= y <= y_ub`` would silently return a
    state-infeasible iterate.  The state-constraint drivers absorb or split
    the box first and hand their backends ``state_constraint=None``.
    '''
    if getattr(problem, "state_constraint", None) is not None:
        raise ValueError(
            f"{solver_name} cannot handle problem.state_constraint; use "
            "MoreauYosida, ALM, ADMMSC or Lavrentiev from ocpde.solvers."
        )


class Solver(ABC):
    """Abstract base of the optimal-control solvers in :mod:`ocpde.solvers`."""

    @abstractmethod
    def solve(self, *args, **kwargs) -> NDArray:
        """Run the solver and return the flat iterate."""
