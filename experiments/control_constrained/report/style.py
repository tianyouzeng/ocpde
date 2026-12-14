"""Solver colours / markers / labels and axis labels for the figures.

Stable per-solver styling so every figure is visually consistent; generic
matplotlib defaults (serif, vector PDF) live in :mod:`experiments.common.plotstyle`.
"""

from __future__ import annotations

# Drawing / tabulation order.  ``ssn_exact`` / ``admm_exact`` each sit next to
# their adaptive-inner-solve counterpart so the pairs read together.
SOLVERS = ("ssn", "ssn_exact", "uzawa", "admm", "admm_exact", "cp")

_SOLVER_STYLE = {
    "ssn": ("#1f77b4", "o"),
    "ssn_exact": ("#ff7f0e", "v"),
    "uzawa": ("#d62728", "s"),
    "admm": ("#2ca02c", "^"),
    "admm_exact": ("#17becf", "<"),
    "cp": ("#9467bd", "D"),
}
_SOLVER_LABEL = {
    "ssn": "SSN",
    "ssn_exact": "SSN (exact)",
    "uzawa": "Inexact Uzawa",
    "admm": "ADMM",
    "admm_exact": "ADMM (exact)",
    "cp": "Primal-Dual",
}

# Preconditioned vs unpreconditioned (C5).
PRECOND_LABEL = {"default": "preconditioned", "none": "unpreconditioned"}

# Math-only axis labels.
XLABEL_ITER = "iteration"
XLABEL_TIME = "time"
YLABEL_ERRU = r"$\|u^k - u^\ast\|/\|u^\ast\|$"
YLABEL_ERRY = r"$\|y^k - y^\ast\|/\|y^\ast\|$"
YLABEL_ERRP = r"$\|p^k - p^\ast\|/\|p^\ast\|$"
# Forward-solve state error; not plotted (the trace records no err_Su_rel).
YLABEL_ERR_SU = r"$\|S(u^k) - y^\ast\|/\|y^\ast\|$"
YLABEL_ERR = "relative error"
YLABEL_KKT = "relative KKT"
YLABEL_ITERS = "iterations"
YLABEL_WALLTIME = "time"


def style_for(solver: str) -> tuple[str, str]:
    return _SOLVER_STYLE.get(solver, ("black", "x"))


def label_for(solver: str) -> str:
    return _SOLVER_LABEL.get(solver, solver)
