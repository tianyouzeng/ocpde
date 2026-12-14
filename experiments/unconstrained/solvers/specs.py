"""Per-solver configuration: defaults, consumed keys, family, and metadata.

Single source of truth for *which option keys each solver reads* -- the config
hash (:mod:`harness.record`) and the factory both consult
:func:`relevant_opt_keys`, so a swept axis a solver ignores never forks its
run.

cg / gd / ncg / lbfgs share one relative stopping criterion on the relative
reduced-gradient norm ``||grad phi(u_k)||_* <= rtol * ||grad phi(u_0)||_*``,
where ``||.||_*`` is the dual (Riesz) norm ``sqrt(g^T M^{-1} g)`` of the
gradient covector, a mesh-independent function-space magnitude.  For the
quadratic reduced functional the CG residual ``||r_k||_*/||b||_*`` equals this
ratio.  ``atol`` is an absolute backstop only.  MINRES uses
``kkt_residual_mode="linear"``, so it stops on the library's linear-PDE
relative KKT residual, the metric the driver reports, rather than on its
preconditioned saddle residual, which can sit far below the KKT residual.

The semilinear problem (UCD3) replaces the two linear-only solvers with
``newton`` (:class:`~ocpde.solvers.minres_nonlinear.NewtonNonlinear`, inexact
Newton with an inner preconditioned MINRES): ``CG`` requires a constant SPD
reduced Hessian and ``MINRES`` a linear KKT system, so neither applies to
``e(y,u) = 0``.  Newton uses ``kkt_residual_mode="hilbert"``, so it stops on
the Hilbert-space relative KKT residual the driver reports post-hoc for every
solver; the line-search methods keep the dual-norm reduced-gradient test above
(their iterates satisfy the state/adjoint blocks by construction).
"""

from __future__ import annotations

from typing import Any

SOLVER_NAMES = ("minres", "newton", "cg", "gd", "ncg", "lbfgs")

# Solver -> spatial linear-algebra family.  MINRES (linear problems) and
# Newton-MINRES (semilinear) precondition with the geometric-multigrid V-cycle
# (matched-Schur factors read ``pde.precond`` / the nonlinear
# ``linearized_state_precond`` + ``adjoint_precond`` pair); cg, gd, ncg and lbfgs
# solve each state and adjoint equation exactly with a reused CHOLMOD factor.
_FAMILY = {
    "minres": "multigrid", "newton": "multigrid",
    "cg": "cholmod", "gd": "cholmod", "ncg": "cholmod", "lbfgs": "cholmod",
}

REDUCED_NAMES = ("cg", "gd", "ncg", "lbfgs")
LINESEARCH_NAMES = ("gd", "ncg", "lbfgs")

_DEFAULTS: dict[str, dict[str, Any]] = {
    "minres": {"max_iter": 500, "rtol": 1e-6, "atol": 0.0, "precond": "default"},
    "newton": {"max_iter": 30, "rtol": 1e-6, "atol": 1e-10,
               "inexactness_sigma": 1e-3, "linear_solver": "auto",
               "linear_max_iter": 2000, "precond": "default"},
    "cg": {"max_iter": 300, "rtol": 1e-6, "atol": 0.0, "inner_product": "mass"},
    "gd": {"max_iter": 5000, "rtol": 1e-6, "atol": 1e-12,
           "stepsize_rule": "bb1", "inner_product": "mass"},
    "ncg": {"max_iter": 1000, "rtol": 1e-6, "atol": 1e-12, "formula": "PR+",
            "stepsize_rule": "wolfe", "restart": "powell", "inner_product": "mass"},
    "lbfgs": {"max_iter": 500, "rtol": 1e-6, "atol": 1e-12, "memory": 10,
              "stepsize_rule": "wolfe", "inner_product": "mass"},
}

# Option keys each solver consumes: constructor keywords (besides ``problem``)
# and two factory knobs, ``precond`` (MINRES and Newton; ``"none"`` swaps in an
# identity preconditioner) and ``armijo_rho_init`` (below).
_RELEVANT: dict[str, frozenset[str]] = {
    "minres": frozenset({"max_iter", "rtol", "atol", "precond"}),
    "newton": frozenset({"max_iter", "rtol", "atol", "inexactness_sigma",
                         "linear_solver", "linear_max_iter", "precond"}),
    "cg": frozenset({"max_iter", "rtol", "atol", "inner_product"}),
    "gd": frozenset({"max_iter", "rtol", "atol", "stepsize_rule", "inner_product",
                     "armijo_rho_init"}),
    "ncg": frozenset({"max_iter", "rtol", "atol", "stepsize_rule", "formula",
                      "restart", "inner_product", "armijo_rho_init"}),
    "lbfgs": frozenset({"max_iter", "rtol", "atol", "stepsize_rule", "memory",
                        "inner_product", "armijo_rho_init"}),
}
# ``armijo_rho_init`` (optional, line-search solvers): per-problem override of
# the Armijo initial trial step consumed by the factory (only when
# ``stepsize_rule == "armijo"``).  Absent -> the factory's default.

ALL_OPT_KEYS: frozenset[str] = frozenset().union(*_RELEVANT.values())


def _require(name: str) -> None:
    if name not in SOLVER_NAMES:
        raise ValueError(f"unknown solver {name!r}; expected {SOLVER_NAMES}.")


def family_of(name: str) -> str:
    """Return the solver family, ``"multigrid"`` (minres, newton) or ``"cholmod"``."""
    _require(name)
    return _FAMILY[name]


def relevant_opt_keys(name: str) -> frozenset[str]:
    _require(name)
    return _RELEVANT[name]


def merged_opts(name: str, opts: dict[str, Any] | None) -> dict[str, Any]:
    """Return the defaults overlaid with the solver-relevant subset of ``opts``."""
    _require(name)
    relevant = _RELEVANT[name]
    merged = dict(_DEFAULTS[name])
    if opts:
        merged.update({k: v for k, v in opts.items() if k in relevant})
    return {k: v for k, v in merged.items() if k in relevant}


def _tol_kind(name: str) -> str:
    if name == "minres":
        return "kkt_rel_resid"  # linear-KKT stopping (not the preconditioned resid)
    if name == "newton":
        return "kkt_hilbert_rel"  # Hilbert-KKT stopping (nonlinear-safe criterion)
    if name == "cg":
        return "cg_rel_resid"
    return "grad_norm_rtol"


def solver_metadata(name: str, opts: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the flat solver-configuration columns of the CSV record."""
    o = merged_opts(name, opts)
    return {
        "solver_name": name,
        "max_iter": o.get("max_iter"),
        "tol_kind": _tol_kind(name),
        "tol_value": o.get("rtol"),
        "precond": o.get("precond", "") if name in ("minres", "newton") else "",
        "stepsize_rule": o.get("stepsize_rule", "") if name in LINESEARCH_NAMES else "",
        "inner_product": o.get("inner_product", "") if name in REDUCED_NAMES else "",
        "memory": o.get("memory", "") if name == "lbfgs" else "",
        "formula": o.get("formula", "") if name == "ncg" else "",
        "restart": o.get("restart", "") if name == "ncg" else "",
        "inexactness_sigma": o.get("inexactness_sigma", "") if name == "newton" else "",
        "linear_solver": o.get("linear_solver", "") if name == "newton" else "",
        "linear_max_iter": o.get("linear_max_iter", "") if name == "newton" else "",
        "armijo_rho_init": (o.get("armijo_rho_init", "")
                            if name in LINESEARCH_NAMES
                            and o.get("stepsize_rule") == "armijo" else ""),
    }
