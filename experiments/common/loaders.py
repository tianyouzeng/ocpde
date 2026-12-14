"""Read a sweep's results back in for the report (figures/tables) layer.

``master.csv`` carries the per-run summary rows; each ``run_<hash>.json`` carries
the full record, any stage summaries (state-constrained runs) and the optional
per-iteration ``convergence_trace``.  Summary rows are numeric-cast for
plotting; traces are read straight from the JSON (native types) to avoid the
CSV autocast mangling a ``config_hash`` that happens to look like scientific
notation.
"""

from __future__ import annotations

import glob
import json
import math
import os
from pathlib import Path
from typing import Any

from .serialize import load_master_csv


def results_dir_for(results_root: str | os.PathLike, exp_id: str) -> Path:
    return Path(results_root) / exp_id


def _maybe_num(v: Any) -> Any:
    if v == "" or v is None:
        return None
    if v in ("True", "False"):
        return v == "True"
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def _cast_row(row: dict[str, str]) -> dict[str, Any]:
    return {k: _maybe_num(v) for k, v in row.items()}


def load_rows(results_root: str | os.PathLike, exp_id: str) -> list[dict[str, Any]]:
    """Load the master-CSV rows for an experiment, numeric-casting cells."""
    rows = load_master_csv(results_dir_for(results_root, exp_id) / "master.csv")
    return [_cast_row(r) for r in rows]


def load_run_jsons(results_root: str | os.PathLike, exp_id: str) -> list[dict[str, Any]]:
    """Load every per-run JSON (record, summaries, trace) for an experiment."""
    d = results_dir_for(results_root, exp_id)
    out: list[dict[str, Any]] = []
    for f in sorted(glob.glob(str(d / "run_*.json"))):
        try:
            with open(f) as fh:
                out.append(json.load(fh))
        except Exception:
            continue
    return out


def index_by_hash(runs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Return the per-run JSONs keyed by ``config_hash``."""
    out: dict[str, dict[str, Any]] = {}
    for run in runs:
        ch = run.get("record", {}).get("config_hash")
        if ch:
            out[ch] = run
    return out


def load_traces(
    results_root: str | os.PathLike, exp_id: str
) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
    """Return ``(record, convergence_trace)`` for every traced run."""
    out: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    for run in load_run_jsons(results_root, exp_id):
        trace = run.get("convergence_trace")
        if trace:
            out.append((run.get("record", {}), trace))
    return out


def group_by(rows: list[dict[str, Any]], key: str) -> dict[Any, list[dict[str, Any]]]:
    out: dict[Any, list[dict[str, Any]]] = {}
    for r in rows:
        out.setdefault(r.get(key), []).append(r)
    return out


def fit_loglog_slope(xs: list[float], ys: list[float]) -> float:
    """Return the least-squares slope of ``log(y)`` against ``log(x)``."""
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    n = len(lx)
    if n < 2:
        return float("nan")
    mx, my = sum(lx) / n, sum(ly) / n
    num = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    den = sum((a - mx) ** 2 for a in lx)
    return num / den if den else float("nan")
