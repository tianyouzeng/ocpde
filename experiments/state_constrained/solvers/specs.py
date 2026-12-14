"""Per-solver configuration: defaults, consumed keys, family, and metadata.

The single source of truth for which option keys each solver reads: the
config hash (``harness.record``, through :func:`relevant_opt_keys`) and the
factory (through :func:`merged_opts`) read the same key sets, so a swept axis a
solver ignores never forks its run.

The tolerance regime:

* **outer** state-box KKT stop (``kkt_residual_mode="linear"``) -- purely
  relative, on every driver, with the complementarity scale ``c = alpha``
  (see :mod:`..metrics.kkt`);
* **inner SSN stages** (my / lav / alm) -- purely relative (an absolute stage
  stop is unreachable for the small-eps Moreau--Yosida stages, whose
  ``eps^{-1}`` penalty gradient amplifies rounding);
* **the CG of admm's u-subproblem** -- absolute (``inner_max_iter`` caps every
  inner budget).

``stop_criterion`` is ``"kkt"`` everywhere except the fixed-eps runs (s4, s7,
s9), which set ``"path"`` (run the eps schedule to its end; my/lav only), and
the s2 mesh/time-independence runs, which set ``"residual"`` (alm/admm only):
the driver's own relative primal--dual test at the same ``(rtol, atol)``,
recorded as ``tol_kind = "pd_rel"``.  ``eps_fixed`` + ``warm_path`` control
the fixed-eps runs: a fixed eps solved cold (single stage) or via the decade
continuation ending at that eps.

``start_mode`` (my/lav) selects the eps schedule of a KKT-gated run:

* ``"path"`` (default) -- the decade continuation ``1e-2 -> 1e-3 -> ...``,
  stopped by the outer gate;
* ``"cold"`` -- a single stage at ``eps_target``, from a zero start;
* ``"warm"`` -- one preliminary stage at the path's opening eps, then
  directly ``eps_target``; no intermediate decade is visited.

``eps_target`` is ``eps*``, the largest eps whose regularized solution passes
the outer gate.  ``"auto"`` (the default) has the harness calibrate it with
one continuation before the reported solve (:mod:`..solvers.calibrate`); a
float pins it.  It is read only by ``start_mode in ("cold", "warm")``.
"""

from __future__ import annotations

from typing import Any

SOLVER_NAMES = ("my", "lav", "alm", "admm")

# Solver -> spatial linear-algebra family.  The SSN stages precondition with
# the Chebyshev-GMG V-cycle; admm's u-subproblem CG solves each spatial /
# space-time block exactly with a reused CHOLMOD factor.
_FAMILY = {"my": "multigrid", "lav": "multigrid",
           "alm": "multigrid", "admm": "cholmod"}

_COMMON = {"rtol": 1e-5, "atol": 0.0, "stop_criterion": "kkt",
           "kkt_residual_mode": "linear"}
_INNER_SSN = {"inner_rtol": 1e-6, "inner_atol": 0.0}
_INNER_CG = {"inner_rtol": 0.0, "inner_atol": 1e-10}

_DEFAULTS: dict[str, dict[str, Any]] = {
    # eps path / gmres_sigma: the elliptic values (the catalog overrides them
    # for SCD2).  gmres_sigma <~ min(eps path).
    # linear_solver (my / lav): the backend's Newton-system solver; None keeps
    # the backend default ("auto": preconditioned MINRES), "direct" factors
    # every Newton system by sparse LU.
    "my": {**_COMMON, **_INNER_SSN, "max_iter": 8, "inner_max_iter": 50,
           "eps_path": (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9),
           "eps_fixed": None, "warm_path": False, "gmres_sigma": 1e-9,
           "start_mode": "path", "eps_target": "auto",
           "linear_solver": None},
    # prox_param: the SSN active-set balance rho of "sigma + rho*(q - bound)";
    # at rho = 1 the undamped iteration cycles at small eps on SCD2,
    # whose multiplier density lies decades above the box width.
    # eps_min: the continuation must be able to reach eps* ~ rtol * alpha, where
    # the Lavrentiev bias in r_c meets the gate (see ..metrics.kkt).  It is a
    # floor, not a target -- the outer gate ends the path.
    "lav": {**_COMMON, **_INNER_SSN, "max_iter": 12, "inner_max_iter": 60,
            "eps_init": 1e-2, "eps_decay": 10.0, "eps_min": 1e-12,
            "eps_fixed": None, "warm_path": False, "prox_param": 100.0,
            "start_mode": "path", "eps_target": "auto",
            "linear_solver": None},
    # sigma rule: "adaptive" starts at sigma_init and multiplies it by
    # sigma_growth after a stage that does not reduce ||y - z||_W enough.
    # gmres_sigma=None leaves the SSNLinear backend default.
    "alm": {**_COMMON, **_INNER_SSN, "max_iter": 50, "inner_max_iter": 50,
            "sigma_rule": "adaptive", "sigma_init": 1.0, "sigma_growth": 5.0,
            "gmres_sigma": None},
    "admm": {**_COMMON, **_INNER_CG, "max_iter": 50000, "inner_max_iter": 2000,
             "beta_rule": "adaptive"},
}

_RELEVANT: dict[str, frozenset[str]] = {
    name: frozenset(defaults.keys()) for name, defaults in _DEFAULTS.items()
}

ALL_OPT_KEYS: frozenset[str] = frozenset().union(*_RELEVANT.values())


def _require(name: str) -> None:
    if name not in SOLVER_NAMES:
        raise ValueError(f"unknown solver {name!r}; expected {SOLVER_NAMES}.")


def family_of(name: str) -> str:
    """Return the spatial linear-algebra family, ``"multigrid"`` or ``"cholmod"``."""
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
    return merged


def solver_metadata(name: str, opts: dict[str, Any] | None = None
                    ) -> dict[str, Any]:
    """Return the solver-configuration columns of the CSV record."""
    o = merged_opts(name, opts)
    return {
        "solver_name": name,
        "max_iter": o["max_iter"],
        # What (rtol, atol) gate: the drivers' own primal-dual residual under
        # stop_criterion="residual", the state-box KKT criterion otherwise.
        "tol_kind": ("pd_rel" if o["stop_criterion"] == "residual"
                     else "state_kkt_rel"),
        "tol_value": o["rtol"],
        "atol": o["atol"],
        "stop_criterion": o["stop_criterion"],
        "kkt_residual_mode": o["kkt_residual_mode"],
        "subproblem_solver": "cg" if name == "admm" else "ssn",
        "inner_rtol": o["inner_rtol"],
        "inner_atol": o["inner_atol"],
        "inner_max_iter": o["inner_max_iter"],
        "eps_fixed": "" if o.get("eps_fixed") is None else o["eps_fixed"],
        "warm_path": o.get("warm_path", ""),
        "start_mode": o.get("start_mode", ""),
        "prox_param": o.get("prox_param", ""),
        # The resolved eps* (the harness overwrites the "auto" request with
        # the calibrated value before this record is built).
        "eps_target": ("" if o.get("eps_target") in (None, "auto")
                       else o["eps_target"]),
        "gmres_sigma": "" if o.get("gmres_sigma") is None
                       else o.get("gmres_sigma", ""),
        "sigma_rule": o.get("sigma_rule", ""),
        "beta_rule": o.get("beta_rule", ""),
    }
