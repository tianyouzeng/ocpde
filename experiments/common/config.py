"""Hashing and option merging of flat run configs, given a suite's option keys.

A run config is a flat dict that fully specifies one experiment point.  Its hash
names the run's result file and covers the normalized config: without the option
keys the run's solver does not read, so sweeping an axis a solver ignores does
not fork its run, and without the trace flag, so tracing a run does not fork it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Collection
from typing import Any

# Trace-only flags excluded from the config hash.
DIAGNOSTIC_FLAGS = frozenset({"convergence_trace"})


def normalize_cfg(
    run_cfg: dict[str, Any], opt_keys: Collection[str],
    relevant_opt_keys: Callable[[str], Collection[str]],
) -> dict[str, Any]:
    """Return ``run_cfg`` without diagnostic flags and the options its solver ignores.

    ``opt_keys`` are the suite's solver option keys and
    ``relevant_opt_keys(solver)`` the ones that ``solver`` reads.
    """
    solver = run_cfg.get("solver")
    if solver is None:
        return dict(run_cfg)
    relevant = relevant_opt_keys(solver)
    out: dict[str, Any] = {}
    for k, v in run_cfg.items():
        if k in DIAGNOSTIC_FLAGS:
            continue
        if k in opt_keys and k not in relevant:
            continue
        if k == "solver_opts" and isinstance(v, dict):
            v = {kk: vv for kk, vv in v.items() if kk in relevant}
            if not v:
                continue
        out[k] = v
    return out


def config_hash(
    run_cfg: dict[str, Any], opt_keys: Collection[str],
    relevant_opt_keys: Callable[[str], Collection[str]],
) -> str:
    """Return the 12-hex-digit hash of the normalized ``run_cfg``."""
    payload = json.dumps(normalize_cfg(run_cfg, opt_keys, relevant_opt_keys),
                         sort_keys=True, default=str)
    return hashlib.sha1(payload.encode()).hexdigest()[:12]


def collect_opts(run_cfg: dict[str, Any], opt_keys: Collection[str]) -> dict[str, Any]:
    """Merge ``solver_opts`` with the option keys ``run_cfg`` sets as sweep axes."""
    opts = dict(run_cfg.get("solver_opts", {}))
    for key in opt_keys:
        if key in run_cfg:
            opts[key] = run_cfg[key]
    return opts
