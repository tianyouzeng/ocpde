"""Line-search solvers on ``u -> J(S(u), u)`` for unconstrained OCPs.

:class:`GradientDescent`, :class:`NCG` and :class:`LBFGS` minimize
``phi(u) = J(S(u), u)``, with ``y = S(u)`` the solution of a linear PDE
``K y = sum_k M_k u_k + f`` (:class:`ReducedObjectivePDELinear`) or of a nonlinear PDE
``e(y, u) = 0`` (:class:`ReducedObjectivePDENonlinear`), chosen from the type of
``problem.pde``.  They need only the objective gradients, and ``obj.obj`` for a
stepsize rule that evaluates ``phi``.
"""

from .gradient import GradientDescent
from .lbfgs import LBFGS
from .ncg import NCG
from .reduced import ReducedObjectivePDELinear
from .reduced_nonlinear import ReducedObjectivePDENonlinear


__all__ = [
    "GradientDescent",
    "NCG",
    "LBFGS",
    "ReducedObjectivePDELinear",
    "ReducedObjectivePDENonlinear",
]
