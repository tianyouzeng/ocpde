"""The solver-agnostic problem bundle and the family-aware PDE fork.

A :class:`ProblemCase` holds everything that does not depend on which solver
runs: the objective, the projected analytic solution, the error report, the
control Hilbert space (for dual-norm KKT residuals), and the metadata row.  The
one thing that does depend on the solver is how the PDE's linear algebra is
wired, captured by the *solver family*:

* ``"cholmod"``   -- exact CHOLMOD direct solves (CG, GD, NCG, L-BFGS).  The PDE
  has no preconditioner, so ``solve`` / ``state_solve`` / ``adjoint_solve``
  reach the cached direct factor.
* ``"multigrid"`` -- geometric-multigrid V-cycle
  (:class:`~ocpde.solvers.minres.MINRES`).  The PDE exposes ``precond`` /
  ``adjoint_precond`` -- consumed by MINRES's matched-Schur block factor -- and
  has no state/adjoint solver (MINRES never calls ``solve``).

MINRES builds its Schur factor from ``pde.precond`` / ``pde.adjoint_precond`` at
the start of ``solve``, while CG, GD, NCG and L-BFGS route every solve through
``pde.solve`` etc.  The two families therefore need two PDE wirings;
:meth:`ProblemCase.problem_for` builds the right one and asserts the invariant.
On the nonlinear UCD3 PDE the cholmod family carries the exact time-marching
solver closures, and the multigrid family the ``linearized_state_precond`` /
``adjoint_precond`` pair that ``NewtonNonlinear`` reads.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
from numpy.typing import NDArray

from ocpde.problems import OCProblem, PDENonlinear

from .analytic import ErrorsFn

# A closure that builds the PDE wired for a given solver family.
PdeBuilder = Callable[[str], Any]

FAMILIES = ("cholmod", "multigrid")


@dataclass
class ProblemCase:
    """Solver-agnostic problem data; :meth:`problem_for` forks the PDE wiring."""

    name: str                       # "ucd1" | "ucd2" | "ucd3"
    objective: Any                  # (TimeHomo)QuadObjective
    control_space: Any              # FEMSpaceHilbertOp (consistent-control metric)
    y_star: NDArray
    u_star: NDArray
    p_star: NDArray
    errors_fn: ErrorsFn
    meta: dict[str, Any]
    _pde_builder: PdeBuilder
    # Spatial FEM bundle; the driver reads its multigrid build time.
    spatial: Optional[Any] = field(default=None, repr=False, compare=False)
    # The time step of a space-time objective, which omits that quadrature weight.
    objective_weight: float = 1.0
    # Lazily-built cholmod PDE for the exact forward solve S(u) (see forward_solve).
    _forward_pde: Optional[Any] = field(default=None, repr=False, compare=False)

    @property
    def alpha(self) -> float:
        return float(self.meta["alpha"])

    def forward_solve(self, u: NDArray) -> NDArray:
        """Return the exact discrete state ``S(u)``, solved by the cholmod wiring.

        The convergence trace's ``err_Su`` uses it, so the exact-state error is
        the same whichever PDE wiring the solver under test uses.  For a
        linear PDE this is ``S(u) = K^{-1}(M u + f)``; for UCD3,
        ``state_solve`` takes the control itself and runs the IMEX
        (SemiImplicitEuler) forward march.
        """
        if self._forward_pde is None:
            self._forward_pde = self._pde_builder("cholmod")
        pde = self._forward_pde
        u = np.asarray(u, dtype=np.float64).reshape(-1)
        if isinstance(pde, PDENonlinear):
            return pde.state_solve(u)
        return pde.state_solve(pde.apply_control(u) + pde.rhs_vec)

    def problem_for(self, family: str) -> OCProblem:
        """Build the (unconstrained) OC problem with the PDE wired for ``family``."""
        if family not in FAMILIES:
            raise ValueError(f"unknown solver family {family!r}; expected {FAMILIES}.")
        pde = self._pde_builder(family)
        if isinstance(pde, PDENonlinear):
            # Nonlinear stacked PDE: the wiring lives in the marching-closure /
            # block-bidiagonal-precond attributes (there is no ``precond``).
            if family == "cholmod":
                assert (pde.state_solver is not None
                        and pde.linearized_state_solver is not None
                        and pde.adjoint_solver is not None), (
                    "cholmod-family nonlinear PDE must carry the exact "
                    "time-marching solver closures."
                )
                assert pde.linearized_state_precond is None, (
                    "cholmod-family nonlinear PDE must have no preconditioner "
                    "so every solve reaches the direct marching closures."
                )
            else:  # multigrid
                assert pde.state_solver is None, (
                    "multigrid-family nonlinear PDE must have no state_solver "
                    "so NewtonNonlinear uses the V-cycle preconditioner pair "
                    "(and mis-routing fails loudly)."
                )
                assert (pde.linearized_state_precond is not None
                        and pde.adjoint_precond is not None), (
                    "multigrid-family nonlinear PDE must expose the forward + "
                    "transpose block-bidiagonal preconditioners."
                )
        elif family == "cholmod":
            assert pde.precond is None, (
                "cholmod-family PDE must have no preconditioner so the direct "
                "factor is reached by solve/state_solve/adjoint_solve."
            )
        else:  # multigrid
            assert getattr(pde, "state_solver", None) is None, (
                "multigrid-family PDE must have no state_solver so MINRES uses "
                "the V-cycle preconditioner (and mis-routing fails loudly)."
            )
            assert pde.precond is not None, (
                "multigrid-family PDE must expose a preconditioner."
            )
        return OCProblem(pde=pde, obj=self.objective)

    def objective_value(self, y: NDArray, u: NDArray) -> float:
        """Return the discrete objective at ``(y, u)``, physically scaled."""
        return self.objective_weight * float(self.objective.obj(y, u))

    def errors(self, y_h: NDArray, u_h: NDArray, p_h: NDArray) -> dict[str, float]:
        return self.errors_fn(y_h, u_h, p_h)


def build_case(run_cfg: dict[str, Any]) -> ProblemCase:
    """Dispatch to the per-problem builder named by ``run_cfg['problem']``."""
    problem = run_cfg["problem"]
    if problem == "ucd1":
        from .ucd1 import build_case as _build
    elif problem == "ucd2":
        from .ucd2 import build_case as _build
    elif problem == "ucd3":
        from .ucd3 import build_case as _build
    else:
        raise ValueError(f"unknown problem {problem!r}; use 'ucd1', "
                         "'ucd2', or 'ucd3'.")
    return _build(run_cfg)
