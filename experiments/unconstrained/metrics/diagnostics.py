"""The unconstrained suite's own solve counters.

The iteration, Krylov, V-cycle and PDE-solve columns are the common ones of
:mod:`experiments.common.counts`.  This module adds the breakdown of the exact
solves of cg, gd, ncg and lbfgs (``n_state_solves`` / ``n_adjoint_solves``) and
the line searches' ``phi`` / gradient evaluations; the other solvers report 0.

On UCD3 the line-search solvers run through ``ReducedObjectivePDENonlinear``
on the IMEX (SemiImplicitEuler) lowering, whose ``n_state_solves`` counts
*forward marches*.  Each march is one linear solve per slab with the march's
reused CHOLMOD factor, so the counts compare with the linear parabolic ones.
"""

from __future__ import annotations

from typing import Any

REDUCED_NAMES = ("cg", "gd", "ncg", "lbfgs")
LINESEARCH_NAMES = ("gd", "ncg", "lbfgs")


def solve_counters(name: str, solver: Any) -> dict[str, int]:
    """Return the exact state / adjoint solves and the phi / gradient evaluations."""
    n_state = n_adjoint = n_phi = n_grad = 0
    if name == "cg":
        n_state = int(solver.n_state_solves)
        n_adjoint = int(solver.n_adjoint_solves)
    elif name in LINESEARCH_NAMES:
        n_state = int(solver.reduced.n_state_solves)
        n_adjoint = int(solver.reduced.n_adjoint_solves)
        n_phi = int(solver.num_phi_evals)
        n_grad = int(solver.num_grad_evals)
    return {"n_state_solves": n_state, "n_adjoint_solves": n_adjoint,
            "n_phi_evals": n_phi, "n_grad_evals": n_grad}
