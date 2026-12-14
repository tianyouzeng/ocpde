"""Reduced functional ``phi(u) = J(S(u), u)`` for a linear PDE.

With ``y = S(u)`` the solution of ``K y = sum_k M_k u_k + f`` and the adjoint
``K^T p_red = J_y(y, u)``, the reduced gradient covector is

    phi'(u) = J_u(y, u) + M^T p_red,

with ``u`` the concatenated control ``[u_1; ...; u_K]``.  :meth:`grad` and
:meth:`phi_and_grad` return ``p_red``; :meth:`reconstruct_kkt` returns the KKT
adjoint ``p = -p_red`` of the ``[y | u | p]`` output.
"""

from __future__ import annotations

from numpy.typing import NDArray

from ...problems.discrete import OCProblem
from ...utils.vector import as_vector


__all__ = ["ReducedObjectivePDELinear"]


class ReducedObjectivePDELinear:
    """Value and gradient of ``phi(u) = J(S(u), u)`` for a linear PDE.

    Every evaluation solves the state equation afresh; ``n_state_solves``,
    ``n_adjoint_solves`` and ``n_kkt_extra_solves`` count the PDE solves.

    Parameters
    ----------
    problem : OCProblem
        Problem with a linear PDE and an objective providing ``obj_grad_state``,
        ``obj_grad_control`` and, for :meth:`phi`, ``obj``.
    """

    def __init__(self, problem: OCProblem):
        self.problem = problem
        self.pde = problem.pde
        self.obj = problem.obj
        self.num_state_dof = problem.pde.num_state_dof
        self.num_control_dof = problem.pde.num_control_dof
        self.control_block_sizes = problem.pde.control_block_sizes
        # PDE-solve counters, copied into the solvers' iteration history.
        self.n_state_solves = 0
        self.n_adjoint_solves = 0
        self.n_kkt_extra_solves = 0

    # ------------------------------------------------------------------
    # State solve
    # ------------------------------------------------------------------
    def state_from_control(self, u: NDArray) -> NDArray:
        """Return ``y = S(u)`` from one forward solve ``pde.solve(u)``.

        ``pde.solve`` uses a wired forward ``solver`` or runs ``state_solve`` to
        convergence, so the gradient sees the exact discrete state.
        """
        u_vec = as_vector(u)
        y = self.pde.solve(u_vec)
        self.n_state_solves += 1
        return as_vector(y)

    # ------------------------------------------------------------------
    # Value / gradient
    # ------------------------------------------------------------------
    def phi(self, u: NDArray) -> float:
        """Return ``phi(u)``; one forward solve."""
        u_vec = as_vector(u)
        y = self.state_from_control(u_vec)
        return float(self.obj.obj(y, u_vec))

    def phi_and_grad(
        self, u: NDArray
    ) -> tuple[float, NDArray, NDArray, NDArray]:
        """Return ``(phi, grad, y, p_red)``; one forward and one adjoint solve."""
        u_vec = as_vector(u)
        y = self.state_from_control(u_vec)
        val = float(self.obj.obj(y, u_vec))
        g_y = as_vector(self.obj.obj_grad_state(y, u_vec))
        p = as_vector(self.pde.adjoint_solve(g_y))
        self.n_adjoint_solves += 1
        g_u = as_vector(self.obj.obj_grad_control(y, u_vec))
        grad = g_u + as_vector(self.pde.apply_control_T(p))
        return val, grad, y, p

    def grad(self, u: NDArray) -> tuple[NDArray, NDArray, NDArray]:
        """Return ``(grad, y, p_red)``; one forward and one adjoint solve."""
        u_vec = as_vector(u)
        y = self.state_from_control(u_vec)
        g_y = as_vector(self.obj.obj_grad_state(y, u_vec))
        p = as_vector(self.pde.adjoint_solve(g_y))
        self.n_adjoint_solves += 1
        g_u = as_vector(self.obj.obj_grad_control(y, u_vec))
        grad = g_u + as_vector(self.pde.apply_control_T(p))
        return grad, y, p

    # ------------------------------------------------------------------
    # KKT reconstruction at convergence
    # ------------------------------------------------------------------
    def reconstruct_kkt(self, u_star: NDArray) -> tuple[NDArray, NDArray]:
        """Return ``(y, p)`` at ``u_star`` with the KKT adjoint ``p = -p_red``.

        ``y`` comes from ``pde.state_solve(M u + f)``; one forward and one adjoint
        solve, counted in ``n_kkt_extra_solves``.
        """
        u_vec = as_vector(u_star)
        rhs_state = as_vector(self.pde.apply_control(u_vec)) + self.pde.rhs_vec
        y = as_vector(self.pde.state_solve(rhs_state))
        g_y = as_vector(self.obj.obj_grad_state(y, u_vec))
        p_red = as_vector(self.pde.adjoint_solve(g_y))
        self.n_kkt_extra_solves += 2
        return y, -p_red
