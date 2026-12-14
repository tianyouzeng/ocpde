"""Reduced functional ``phi(u) = J(S(u), u)`` for a nonlinear PDE.

With ``y = S(u)`` the solution of ``e(y, u) = 0`` and the KKT adjoint
``e_y(y, u)^T p = -J_y(y, u)``, the reduced gradient covector is

    phi'(u) = J_u(y, u) + e_u(y, u)^T p,

the stationarity block of :func:`ocpde.solvers.kkt_hilbert.kkt_residual`.
Every method returns this KKT adjoint.  ``e_y`` is assumed nonsingular along
the iteration, so that ``S`` is a locally unique smooth branch; this is not
checked.

Each forward solve is a damped Newton run of ``pde.state_solve`` warm-started
from the last computed state, rejected line-search trial points included, so
with several solution branches ``phi`` depends on the evaluation history;
:meth:`ReducedObjectivePDENonlinear.seed_state` selects the initial branch.  A
one-entry memo keyed on a bitwise-equal ``u`` holds ``y`` and, once solved,
``p``, so an evaluation there repeats neither solve (a gradient after ``phi`` at
the same trial point, :meth:`~ReducedObjectivePDENonlinear.reconstruct_kkt` after
the last gradient).  It assumes a fixed objective; the memoized arrays are
returned without a copy and must not be mutated.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.typing import NDArray

from ...problems.discrete import OCProblem
from ...problems.pde.nonlinear import PDENonlinear
from ...utils.vector import as_vector
from .reduced import ReducedObjectivePDELinear


__all__ = ["ReducedObjectivePDENonlinear"]


class ReducedObjectivePDENonlinear(ReducedObjectivePDELinear):
    """Value and gradient of ``phi(u) = J(S(u), u)`` for a nonlinear PDE.

    The counters count the solves actually run, memo hits excluded; those of
    :meth:`reconstruct_kkt` go to ``n_kkt_extra_solves``.

    Parameters
    ----------
    problem : OCProblem
        Problem with a :class:`PDENonlinear` and an objective
        providing ``obj_grad_state``, ``obj_grad_control`` and, for :meth:`phi`,
        ``obj``.
    """

    def __init__(self, problem: OCProblem):
        super().__init__(problem)
        if not isinstance(problem.pde, PDENonlinear):
            raise TypeError(
                "ReducedObjectivePDENonlinear needs problem.pde to be a "
                "PDENonlinear (use ReducedObjectivePDELinear for a linear "
                f"PDE); got {type(problem.pde).__name__}."
            )
        # Newton warm start: last computed state (any evaluation point).
        self._y_warm: Optional[NDArray] = None
        # One-entry memo: private key copy _memo_u -> (_memo_y, _memo_p or None).
        self._memo_u: Optional[NDArray] = None
        self._memo_y: Optional[NDArray] = None
        self._memo_p: Optional[NDArray] = None

    # ------------------------------------------------------------------
    # Warm-start seeding
    # ------------------------------------------------------------------
    def seed_state(self, y0: NDArray) -> None:
        """Seed the first forward Newton solve with ``y0``, selecting the branch.

        The memo stays empty: no control matching ``y0`` is known.
        """
        y_vec = as_vector(y0)
        if y_vec.shape[0] != self.num_state_dof:
            raise ValueError(
                f"seed_state: y0 must have length {self.num_state_dof}; "
                f"got {y_vec.shape[0]}."
            )
        self._y_warm = y_vec.astype(np.float64, copy=True)

    def seed_solution(self, u: NDArray, y: NDArray, p: NDArray) -> None:
        """Seed the memo with ``y = S(u)`` and its KKT adjoint ``p``, both trusted.

        The next evaluation at ``u`` then solves nothing; ``p`` must solve
        ``E_y^T p = -J_y(y, u)`` for this functional's objective.
        """
        self.seed_state(y)
        self._memo_u = as_vector(u).astype(np.float64, copy=True)
        self._memo_y = self._y_warm
        self._memo_p = as_vector(p)

    # ------------------------------------------------------------------
    # State solve
    # ------------------------------------------------------------------
    def _ensure_state(self, u_vec: NDArray) -> tuple[NDArray, bool]:
        """Return ``(y, solved)`` with ``e(y, u_vec) = 0``.

        ``solved`` is False on a memo hit.  ``pde.state_solve`` warns on Newton
        non-convergence; its last iterate is still cached and warm-starts the
        next solve.
        """
        if self._memo_u is not None and np.array_equal(self._memo_u, u_vec):
            return self._memo_y, False
        y = as_vector(self.pde.state_solve(u_vec, y0=self._y_warm))
        self._y_warm = y
        self._memo_u = u_vec.copy()
        self._memo_y = y
        self._memo_p = None
        return y, True

    def _memo_adjoint(self, y: NDArray, u_vec: NDArray) -> tuple[NDArray, bool]:
        """Return ``(p, solved)``, the KKT adjoint at the memo point ``(y, u_vec)``."""
        if self._memo_p is None:
            g_y = as_vector(self.obj.obj_grad_state(y, u_vec))
            self._memo_p = as_vector(self.pde.adjoint_solve(y, u_vec, -g_y))
            return self._memo_p, True
        return self._memo_p, False

    def state_from_control(self, u: NDArray) -> NDArray:
        """Return ``y = S(u)``; a memo hit is not counted in ``n_state_solves``."""
        u_vec = as_vector(u)
        y, solved = self._ensure_state(u_vec)
        if solved:
            self.n_state_solves += 1
        return y

    # ------------------------------------------------------------------
    # Value / gradient
    # ------------------------------------------------------------------
    def phi(self, u: NDArray) -> float:
        """Return ``phi(u)``, with a non-finite value mapped to ``+inf``.

        A trial point where the forward Newton diverged is then rejected by the
        line search instead of propagating NaN.
        """
        val = super().phi(u)
        return val if np.isfinite(val) else float("inf")

    def phi_and_grad(
        self, u: NDArray
    ) -> tuple[float, NDArray, NDArray, NDArray]:
        """Return ``(phi, grad, y, p)`` with the KKT adjoint ``p``."""
        u_vec = as_vector(u)
        y = self.state_from_control(u_vec)
        val = float(self.obj.obj(y, u_vec))
        if not np.isfinite(val):
            val = float("inf")
        p, solved = self._memo_adjoint(y, u_vec)
        self.n_adjoint_solves += int(solved)
        g_u = as_vector(self.obj.obj_grad_control(y, u_vec))
        grad = g_u + as_vector(self.pde.apply_jac_control_T(y, u_vec, p))
        return val, grad, y, p

    def grad(self, u: NDArray) -> tuple[NDArray, NDArray, NDArray]:
        """Return ``(grad, y, p)`` with the KKT adjoint ``p``."""
        u_vec = as_vector(u)
        y = self.state_from_control(u_vec)
        p, solved = self._memo_adjoint(y, u_vec)
        self.n_adjoint_solves += int(solved)
        g_u = as_vector(self.obj.obj_grad_control(y, u_vec))
        grad = g_u + as_vector(self.pde.apply_jac_control_T(y, u_vec, p))
        return grad, y, p

    # ------------------------------------------------------------------
    # KKT reconstruction at convergence
    # ------------------------------------------------------------------
    def reconstruct_kkt(self, u_star: NDArray) -> tuple[NDArray, NDArray]:
        """Return ``(y, p)`` at ``u_star`` with the KKT adjoint ``p``.

        Its solves (none at a memo point whose adjoint is known) count in
        ``n_kkt_extra_solves``, not in ``n_state_solves``.
        """
        u_vec = as_vector(u_star)
        y, solved = self._ensure_state(u_vec)
        p, p_solved = self._memo_adjoint(y, u_vec)
        self.n_kkt_extra_solves += int(p_solved) + int(solved)
        return y, p
