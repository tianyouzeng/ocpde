"""Solver colours / markers / labels, axis labels and the plotted iteration count.

Stable per-solver styling so every figure is visually consistent; generic
matplotlib defaults (serif, vector PDF) live in
:mod:`experiments.common.plotstyle`.
"""

from __future__ import annotations

from typing import Any

# Drawing / tabulation order.
SOLVERS = ("minres", "cg", "gd", "ncg", "lbfgs")

# MINRES's Krylov steps on the KKT saddle system are not commensurable with the
# others' iterations (each about one forward and one adjoint solve), so the
# e1/e2/e3 iteration figures plot the two groups separately.
REDUCED_SOLVERS = ("cg", "gd", "ncg", "lbfgs")
ALLATONCE_SOLVERS = ("minres",)

# One outer iteration each, whose Krylov steps are the inner iterations.
_KRYLOV_SOLVERS = ("minres", "cg")

# The semilinear (UCD3) solver set.  A Newton iteration is an outer step
# (one inexact inner MINRES solve), commensurable with the others' iterations,
# so the semilinear iteration figures share one axis; Newton's own ``_newton``
# panels show its error components and its KKT residual.
NL_SOLVERS = ("newton", "gd", "ncg", "lbfgs")
NL_REDUCED_SOLVERS = ("gd", "ncg", "lbfgs")
NL_ALLATONCE_SOLVERS = ("newton",)

_SOLVER_STYLE = {
    "minres": ("#1f77b4", "o"),
    "newton": ("#1f77b4", "o"),   # MINRES's slot: newton and minres never
    "cg": ("#d62728", "s"),       # share a problem, so no clash
    "gd": ("#2ca02c", "^"),
    "ncg": ("#9467bd", "D"),
    "lbfgs": ("#ff7f0e", "v"),
}
_SOLVER_LABEL = {
    "minres": "MINRES",
    "newton": "Newton",
    "cg": "CG",
    "gd": "GD",
    "ncg": "NCG",
    "lbfgs": "L-BFGS",
}

# Step-size rules (e5).
RULE_STYLE = {
    "armijo": ("#1f77b4", "o"),
    "wolfe": ("#d62728", "s"),
    "bb1": ("#2ca02c", "^"),
    "bb2": ("#9467bd", "D"),
}
RULE_LABEL = {"armijo": "Armijo", "wolfe": "Wolfe", "bb1": "BB1", "bb2": "BB2"}

# Preconditioned vs unpreconditioned (e4).
PRECOND_LABEL = {"default": "preconditioned", "none": "unpreconditioned"}

# Label of an axis of inner MINRES iterations summed over the Newton steps.
XLABEL_INNER = "cumulative inner iterations"

# Concise math-only axis labels; the figure captions carry the description.
XLABEL_ITER = "iteration"
XLABEL_TIME = "time"
YLABEL_ERRU = r"$\|u^k - u^\ast\|/\|u^\ast\|$"
YLABEL_ERRY = r"$\|y^k - y^\ast\|/\|y^\ast\|$"
YLABEL_ERRP = r"$\|p^k - p^\ast\|/\|p^\ast\|$"
YLABEL_ERR = "relative error"
YLABEL_KKT = "relative KKT"
YLABEL_GRAD = "Gradient norm (relative)"
YLABEL_ITERS = "iterations"
YLABEL_WALLTIME = "time"


def iterations(row: dict) -> Any:
    """Return the iteration count a table cell or figure point shows for ``row``.

    MINRES and CG take one outer iteration, so theirs is the inner (Krylov)
    count ``inner_iter_total``; every other solver's is the outer count
    ``n_iter``.
    """
    key = ("inner_iter_total" if row.get("solver_name") in _KRYLOV_SOLVERS
           else "n_iter")
    return row.get(key)


def style_for(solver: str) -> tuple[str, str]:
    return _SOLVER_STYLE.get(solver, ("black", "x"))


def label_for(solver: str) -> str:
    return _SOLVER_LABEL.get(solver, solver)


def legend_label(solver: str, rule: str | None = None) -> str:
    """Return the curve-legend label, tagged with the step-size rule for line-search.

    The three line-search methods are tagged with the step-size rule that
    produced the run -- e.g. ``"GD (BB1)"``, ``"NCG (Armijo)"``.  Callers pass
    the *recorded* rule from the run record / master row, since a spec may
    override the rule per experiment; when absent, the solver-spec default is
    the fallback.  e5, which sweeps the rule and legends by it, keeps the bare
    :func:`label_for` name.
    """
    from ..solvers.specs import LINESEARCH_NAMES, merged_opts

    base = label_for(solver)
    if solver in LINESEARCH_NAMES:
        rule = rule or merged_opts(solver, None).get("stepsize_rule")
        if rule:
            return f"{base} ({RULE_LABEL.get(rule, rule)})"
    return base
