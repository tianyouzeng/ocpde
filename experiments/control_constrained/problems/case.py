"""The solver-agnostic problem bundle and the PDE wiring per solver family.

A :class:`ProblemCase` holds everything that does not depend on which solver
runs: the objective, the box constraint, the projected analytic solution, the
error report, the control Hilbert space (for the KKT residual norms), and the
metadata row.  The PDE's linear algebra depends on the *solver family*:

* ``"cholmod"``   -- exact CHOLMOD direct solves (ADMM / Chambolle--Pock).  The
  PDE has no preconditioner, so ``solve`` / ``state_solve`` / ``adjoint_solve``
  reach the cached direct factor (on the parabolic problems, the time-marching
  closures built on it).
* ``"multigrid"`` -- geometric-multigrid V-cycle (SSN / Inexact Uzawa).  The PDE
  exposes ``precond`` / ``adjoint_precond`` and has no state solver.

``PDELinear`` gives ``precond`` priority over the direct factor in
all three solve methods, so the two families need two PDE wirings;
:meth:`ProblemCase.problem_for` builds the one for a family and asserts it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from numpy.typing import NDArray

from ocpde.problems import OCProblem, PDENonlinear

from .analytic import ErrorsFn, TraceErrorsFn

# A closure that builds the PDE wired for a given solver family.
PdeBuilder = Callable[[str], Any]

FAMILIES = ("cholmod", "multigrid")


@dataclass
class ProblemCase:
    """Solver-agnostic problem data; :meth:`problem_for` forks the PDE wiring."""

    name: str                       # "ccd1" | "ccd2" | "ccd3"
    objective: Any                  # (TimeHomo)QuadObjective | TimeIntObjective
    constraint: Any                 # ControlConstraint
    control_space: Any              # FEMSpaceHilbertOp (consistent-control metric)
    y_star: NDArray
    u_star: NDArray
    p_star: NDArray
    errors_fn: ErrorsFn
    meta: dict[str, Any]
    _pde_builder: PdeBuilder
    # Lightweight relative-L2-only errors for the per-iteration trace (see
    # solvers/recorder.py); None disables trace error curves.
    trace_errors_fn: Optional[TraceErrorsFn] = None
    # family -> time-scheme label ("backward_euler" / "imex"), recorded per run;
    # None / missing family means "no time scheme" (elliptic) -> blank column.
    scheme_by_family: Optional[dict[str, str]] = None
    # Spatial FEM bundle; the driver reads its multigrid build time.
    spatial: Optional[Any] = field(default=None, repr=False, compare=False)
    # The time step of a space-time objective, which omits that quadrature weight.
    objective_weight: float = 1.0

    @property
    def alpha(self) -> float:
        return float(self.meta["alpha"])

    def problem_for(self, family: str) -> OCProblem:
        """Build the OC problem with the PDE wired for ``family``."""
        if family not in FAMILIES:
            raise ValueError(f"unknown solver family {family!r}; expected {FAMILIES}.")
        pde = self._pde_builder(family)
        if isinstance(pde, PDENonlinear):
            # Nonlinear stacked PDE (CCD3): the wiring lives in the marching-
            # closure / block-bidiagonal-precond attributes (no ``precond``).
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
                    "so SSN/Uzawa use the V-cycle preconditioner pair (and "
                    "mis-routing fails loudly)."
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
                "multigrid-family PDE must have no state_solver so SSN/Uzawa use "
                "the V-cycle preconditioner (and mis-routing fails loudly)."
            )
            assert pde.precond is not None, (
                "multigrid-family PDE must expose a preconditioner."
            )
        return OCProblem(
            pde=pde, obj=self.objective, control_constraint=self.constraint)

    def objective_value(self, y: NDArray, u: NDArray) -> float:
        """Return the discrete objective at ``(y, u)``, physically scaled."""
        return self.objective_weight * float(self.objective.obj(y, u))

    def errors(self, y_h: NDArray, u_h: NDArray, p_h: NDArray) -> dict[str, float]:
        return self.errors_fn(y_h, u_h, p_h)


def build_case(run_cfg: dict[str, Any]) -> ProblemCase:
    """Dispatch to the per-problem builder named by ``run_cfg['problem']``."""
    problem = run_cfg["problem"]
    if problem == "ccd1":
        from .ccd1 import build_case as _build
    elif problem == "ccd2":
        from .ccd2 import build_case as _build
    elif problem == "ccd3":
        from .ccd3 import build_case as _build
    else:
        raise ValueError(f"unknown problem {problem!r}; "
                         "use 'ccd1', 'ccd2' or 'ccd3'.")
    return _build(run_cfg)
