"""Per-solver configuration: defaults, consumed keys, family, and metadata.

This is the single source of truth for which option keys each solver reads --
the config hash (``harness.record``) and the factory both consult
:func:`relevant_opt_keys`, so a swept axis a solver ignores never forks its
run.  Every solver stops on the shared KKT criterion at a common
``(rtol, atol)``, the criterion of the post-hoc metric
(:mod:`experiments.common.kkt`) that gets tabulated.
"""

from __future__ import annotations

from typing import Any

SOLVER_NAMES = ("ssn", "ssn_exact", "uzawa", "admm", "admm_exact", "cp")

# ssn_exact is ssn with its Newton systems solved to the accuracy floor (a tiny
# ``gmres_sigma`` in SSN's inner stop ``||r_k|| <= gmres_sigma * ||r_0||``), so
# its inner count measures the per-step linear work.
_SSN_NAMES = ("ssn", "ssn_exact")

# The inner cap (shared with ssn) lets the unpreconditioned C5 runs reach the
# floor too.
_SSN_EXACT_INNER_SIGMA = 1e-10
_SSN_INNER_MAXITER = 20000

# admm_exact is admm with each u-subproblem solved to the accuracy floor (set in
# the factory), so the inner count measures the per-subproblem linear work.
_ADMM_NAMES = ("admm", "admm_exact")

# Solver -> spatial linear-algebra family.  SSN and Uzawa precondition with the
# geometric-multigrid V-cycle; ADMM and CP solve each spatial/space-time block
# exactly with a reused CHOLMOD factor.
_FAMILY = {
    "ssn": "multigrid", "ssn_exact": "multigrid", "uzawa": "multigrid",
    "admm": "cholmod", "admm_exact": "cholmod", "cp": "cholmod",
}

# SSN proximal parameter rho = max(alpha, 1e-2); the reformulation
# u = clip(u + mu/rho) is exact for any rho > 0.
_SSN_PROX_FLOOR = 1e-2

_COMMON_TOL = {"rtol": 1e-6, "atol": 1e-10}

# Every solver reports its own iterate (``clip_control=False``), so the tuple the
# driver measures post-hoc is the tuple the solver's stopping test judged.  The
# reported control is box-feasible only up to the ``feas_violation`` column,
# which vanishes with the KKT residual.
_CLIP = {"clip_control": False}

_DEFAULTS: dict[str, dict[str, Any]] = {
    "ssn": {"max_iter": 50, **_COMMON_TOL, "gmres_sigma": 1e-3,
            "linear_max_iter": _SSN_INNER_MAXITER,
            **_CLIP, "precond": "default",
            "kkt_residual_mode": "linear"},
    "ssn_exact": {"max_iter": 50, **_COMMON_TOL,
                  "gmres_sigma": _SSN_EXACT_INNER_SIGMA,
                  "linear_max_iter": _SSN_INNER_MAXITER,
                  **_CLIP, "precond": "default",
                  "kkt_residual_mode": "linear"},
    "uzawa": {"max_iter": 2000, **_COMMON_TOL,
              "control_step_size": 1.0, "state_step_size": 0.95,
              "adjoint_step_size": 0.95, "stop_criterion": "kkt",
              "precond": "default", "kkt_residual_mode": "linear"},
    "admm": {"max_iter": 500, **_COMMON_TOL, "beta_rule": None,
             "subproblem_solver": "cg", "inner_product": "mass",
             "stop_criterion": "kkt", "kkt_residual_mode": "linear",
             **_CLIP},
    "cp": {"max_iter": 1000, **_COMMON_TOL, "stepsize": "enlarged",
           "theta": 1.0, "inner_product": "mass", "stop_criterion": "kkt",
           "kkt_residual_mode": "linear", **_CLIP},
}

_RELEVANT: dict[str, frozenset[str]] = {
    "ssn": frozenset({"max_iter", "rtol", "atol", "gmres_sigma",
                      "linear_max_iter", "clip_control", "prox_param",
                      "precond", "kkt_residual_mode"}),
    "ssn_exact": frozenset({"max_iter", "rtol", "atol", "gmres_sigma",
                            "linear_max_iter", "clip_control", "prox_param",
                            "precond", "kkt_residual_mode"}),
    "uzawa": frozenset({"max_iter", "rtol", "atol", "control_step_size",
                        "state_step_size", "adjoint_step_size",
                        "stop_criterion", "precond", "kkt_residual_mode",
                        "precond_refresh_period"}),
    "admm": frozenset({"max_iter", "rtol", "atol", "beta_rule", "subproblem_tol",
                       "subproblem_solver", "inner_product",
                       "stop_criterion", "kkt_residual_mode", "clip_control",
                       # nonlinear-PDE inner-tolerance schedule (see
                       # _NONLINEAR_OVERRIDES), read by the factory's
                       # nonlinear branch only.
                       "subproblem_tol0", "subproblem_tol_decay",
                       "subproblem_tol_floor", "subproblem_max_iter"}),
    "cp": frozenset({"max_iter", "rtol", "atol", "stepsize", "theta",
                     "inner_product", "stop_criterion", "kkt_residual_mode",
                     "clip_control", "dual_state_mode", "pde_tol"}),
}

# admm_exact shares every ADMM default + relevant-key set (the accuracy-floor
# inner-CG knobs are injected by the factory, not declared here); derive them so
# the two stay in lock-step.
_DEFAULTS["admm_exact"] = dict(_DEFAULTS["admm"])
_RELEVANT["admm_exact"] = _RELEVANT["admm"]

# --- Nonlinear-PDE (CCD3) default overlays ---------------------------------
# Same six solver keys: when the problem's PDE is a ``PDENonlinear``
# the factory builds the nonlinear solver classes, which (a) reject
# ``kkt_residual_mode="linear"`` (its affine references need a linear PDE; the
# "hilbert" criterion is the common stop instead) and (b) expose a few
# different knobs.  ``merged_opts`` applies these overlays on top of
# ``_DEFAULTS`` when ``nonlinear=True``.  The values are set for CCD3, the
# suite's only nonlinear problem; a new nonlinear problem needs them re-checked.
#
# ADMM's inner-tolerance schedule ``eps_k = max(tol0 * decay^k, floor)`` is
# encoded as hashable scalars; the factory builds the callable (a lambda in the
# run config would enter the JSON config hash by its memory address).
_NONLINEAR_OVERRIDES: dict[str, dict[str, Any]] = {
    # ``clip_control`` stays False (``_CLIP``): under the "hilbert" criterion's
    # absolute feasibility reference (Ref_p = 1), clipping the reported control
    # on CCD3's degenerate active sets turns a passing complementarity residual
    # into a feasibility residual of the same size.
    "ssn": {"kkt_residual_mode": "hilbert"},
    "ssn_exact": {"kkt_residual_mode": "hilbert"},
    "uzawa": {"kkt_residual_mode": "hilbert",
              # InexactUzawaNonlinear's default step sizes; the C3 alpha sweep
              # overrides them (see harness/catalog.py).
              "control_step_size": 1.0, "state_step_size": 0.5,
              "adjoint_step_size": 0.5,
              "precond_refresh_period": None},
    "admm": {"kkt_residual_mode": "hilbert",
             # The u-subproblem is a certified line search (inner CG requires
             # a linear PDE) on an adaptive absolute-tolerance schedule.  Its
             # floor must sit well below beta * (the absolute feasibility
             # tolerance), since ADMM's split gap ||u - z|| levels off near
             # eps_inner/beta.
             "subproblem_solver": "gd",
             "subproblem_tol0": 1e-4, "subproblem_tol_decay": 0.3,
             "subproblem_tol_floor": 1e-10, "subproblem_max_iter": 2000},
    "cp": {"kkt_residual_mode": "hilbert",
           # The enlarged rule assumes a linear solution operator; nonlinear
           # CP requires the classical rule + a global bound on ||S'(u)||,
           # supplied by the problem case (``meta["pdesol_op_norm"]``).
           "stepsize": "classical", "dual_state_mode": "full",
           "pde_tol": 1e-9},
}
_NONLINEAR_OVERRIDES["admm_exact"] = dict(_NONLINEAR_OVERRIDES["admm"])

ALL_OPT_KEYS: frozenset[str] = frozenset().union(*_RELEVANT.values())


def _require(name: str) -> None:
    if name not in SOLVER_NAMES:
        raise ValueError(f"unknown solver {name!r}; expected {SOLVER_NAMES}.")


def is_ssn(name: str) -> bool:
    return name in _SSN_NAMES


def is_admm(name: str) -> bool:
    return name in _ADMM_NAMES


def family_of(name: str) -> str:
    """Return the spatial linear-algebra family, ``"multigrid"`` or ``"cholmod"``."""
    _require(name)
    return _FAMILY[name]


def relevant_opt_keys(name: str) -> frozenset[str]:
    _require(name)
    return _RELEVANT[name]


def ssn_prox(alpha: float | None) -> float:
    """Return SSN's proximal parameter ``rho = max(alpha, 1e-2)``."""
    return _SSN_PROX_FLOOR if alpha is None else max(float(alpha), _SSN_PROX_FLOOR)


def merged_opts(
    name: str, opts: dict[str, Any] | None, *, nonlinear: bool = False,
) -> dict[str, Any]:
    """Return the defaults overlaid with the solver-relevant subset of ``opts``.

    ``nonlinear=True`` first applies the per-solver ``_NONLINEAR_OVERRIDES``,
    the defaults for a ``PDENonlinear`` problem.
    """
    _require(name)
    relevant = _RELEVANT[name]
    merged = dict(_DEFAULTS[name])
    if nonlinear:
        merged.update(_NONLINEAR_OVERRIDES[name])
    if opts:
        merged.update({k: v for k, v in opts.items() if k in relevant})
    return {k: v for k, v in merged.items() if k in relevant}


def solver_metadata(
    name: str, opts: dict[str, Any] | None = None, *, alpha: float | None = None,
    nonlinear: bool = False,
) -> dict[str, Any]:
    """Return the flat dict of solver-configuration columns for the CSV record."""
    o = merged_opts(name, opts, nonlinear=nonlinear)
    prox = o.get("prox_param", ssn_prox(alpha))
    return {
        "solver_name": name,
        "max_iter": o.get("max_iter"),
        "tol_kind": "kkt_rel",
        "tol_value": o.get("rtol"),
        "stop_criterion": o.get("stop_criterion", "kkt"),
        "precond": o.get("precond", "default"),
        "prox_param": prox if is_ssn(name) else "",
        "beta_rule": o.get("beta_rule", "") if is_admm(name) else "",
        "stepsize_mode": o.get("stepsize", "") if name == "cp" else "",
        "control_step_size": o.get("control_step_size", "") if name == "uzawa" else "",
        "adjoint_step_size": o.get("adjoint_step_size", "") if name == "uzawa" else "",
        "inner_product": o.get("inner_product", ""),
        "subproblem_solver": o.get("subproblem_solver", "") if is_admm(name) else "",
    }
