"""A generic cartesian-product sweep engine.

The engine is domain-free: a suite injects its own ``run_one`` callable,
``config_hash`` function and ``csv_columns`` schema.  Given an experiment
*spec* ::

    {
      "exp_id": "c2_mesh_independence",
      "problem": "ccd1",
      "fixed":   {"backend": "native", "alpha": 1e-3, ...},
      "axes":    {"discret_level": [4,5,6,7], "solver": ["ssn","admm",...]},
      "exclude": [{"solver": "admm", "precond": "none"}],
      "solver_opts": {"uzawa": {"max_iter": 4000}}
    }

it expands the cartesian product of ``axes`` over ``fixed``, drops ``exclude``d
combinations, de-duplicates by per-run config hash, runs each (serially or with
a process pool), writes one ``run_<hash>.json`` per run, and rebuilds an
idempotent ``master.csv`` from those JSONs.  Re-running a spec runs every config
again and overwrites its JSON, so ``master.csv`` never duplicates a row.

Before rebuilding ``master.csv`` the sweep also *prunes* any ``run_<hash>.json``
whose hash is no longer produced by the current spec -- so dropping an axis value
(e.g. removing ``discret_level=3``) removes its data from both ``master.csv`` and
the trace-based figures (which glob ``run_*.json`` directly).
"""

from __future__ import annotations

import glob as _glob
import itertools
import os
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .provenance import blas_num_threads
from .serialize import append_csv_row, read_json, write_json

# A suite's single-run driver: ``run_one(run_cfg, exp_id) -> (record, full_json)``.
RunOne = Callable[[dict[str, Any], str], tuple[dict[str, Any], dict[str, Any]]]
# A suite's per-run hash: ``config_hash(run_cfg) -> str``.
ConfigHash = Callable[[dict[str, Any]], str]
# A suite's progress line: ``(label, record column)`` pairs, an empty label
# printing the value alone.
ProgressFields = Sequence[tuple[str, str]]


@dataclass(frozen=True)
class ExperimentSpec:
    """One experiment's cartesian-product recipe."""

    exp_id: str
    problem: str
    fixed: dict[str, Any]
    axes: dict[str, list[Any]]
    exclude: list[dict[str, Any]] = field(default_factory=list)
    solver_opts: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_sweep_dict(self) -> dict[str, Any]:
        """Return the spec in the dict form :func:`run_sweep` reads."""
        return {
            "exp_id": self.exp_id, "problem": self.problem,
            "fixed": dict(self.fixed), "axes": dict(self.axes),
            "exclude": list(self.exclude), "solver_opts": dict(self.solver_opts),
        }


def _is_excluded(run_cfg: dict[str, Any], exclude: Sequence[dict[str, Any]]) -> bool:
    """Return whether ``run_cfg`` matches an exclusion entry (a list: any member)."""
    for entry in exclude:
        if all(
            run_cfg.get(k) in (v if isinstance(v, (list, tuple)) else [v])
            for k, v in entry.items()
        ):
            return True
    return False


def expand_runs(spec: dict[str, Any], config_hash: ConfigHash) -> list[dict[str, Any]]:
    """Expand a spec into the de-duplicated list of flat run configs."""
    fixed = dict(spec.get("fixed", {}))
    axes = spec.get("axes", {})
    solver_opts_map = spec.get("solver_opts", {})
    exclude = spec.get("exclude", [])

    axis_names = list(axes.keys())
    axis_values = [axes[name] for name in axis_names]

    runs: list[dict[str, Any]] = []
    seen: set[str] = set()
    combos = itertools.product(*axis_values) if axis_names else [()]
    for combo in combos:
        run_cfg: dict[str, Any] = {"problem": spec["problem"], **fixed}
        run_cfg.update(dict(zip(axis_names, combo)))
        if _is_excluded(run_cfg, exclude):
            continue
        solver_name = run_cfg.get("solver")
        if solver_name in solver_opts_map:
            run_cfg["solver_opts"] = dict(solver_opts_map[solver_name])
        chash = config_hash(run_cfg)
        if chash in seen:
            continue
        seen.add(chash)
        runs.append(run_cfg)
    return runs


def _load_avg_1m() -> float:
    try:
        return float(os.getloadavg()[0])
    except OSError:
        return float("nan")


def _run_and_persist(args) -> dict[str, Any]:
    """Worker body: run one config, persist its JSON, return the CSV record.

    A failure is *recorded* (and the traceback stored) rather than aborting the
    whole sweep -- divergence / errors are themselves reportable outcomes.  The
    record also carries the worker count and the one-minute load average at
    the run's start, the context of its timings.
    """
    run_cfg, exp_id, results_dir, run_one, config_hash, workers = args
    load_avg = _load_avg_1m()
    try:
        record, full_json = run_one(run_cfg, exp_id)
    except Exception as exc:
        chash = config_hash(run_cfg)
        record = {
            "run_id": f"{exp_id}__{chash}", "exp_id": exp_id,
            "config_hash": chash, "converged": False,
            "stop_reason": f"ERROR: {exc}",
            "solver_name": run_cfg.get("solver"),
        }
        full_json = {"run_cfg": run_cfg, "record": record,
                     "error": traceback.format_exc()}
    record["n_workers"] = int(workers)
    record["load_avg_1m"] = load_avg
    full_json["record"] = record
    out_dir = Path(results_dir) / exp_id
    write_json(out_dir / f"run_{record['config_hash']}.json", full_json)
    return record


def run_experiment(
    exp_id: str,
    catalog: Mapping[str, ExperimentSpec],
    *,
    run_one: RunOne,
    config_hash: ConfigHash,
    csv_columns: Sequence[str],
    progress_fields: ProgressFields,
    results_root: str | Path,
    workers: int = 1,
    limit: int | None = None,
) -> Path:
    """Run catalog experiment ``exp_id``; return the path to its ``master.csv``."""
    if exp_id not in catalog:
        raise KeyError(f"unknown experiment {exp_id!r}; have {list(catalog)}.")
    return run_sweep(
        catalog[exp_id].to_sweep_dict(), run_one=run_one, config_hash=config_hash,
        csv_columns=csv_columns, progress_fields=progress_fields,
        results_dir=results_root, workers=workers, limit=limit,
    )


def run_sweep(
    spec: dict[str, Any],
    *,
    run_one: RunOne,
    config_hash: ConfigHash,
    csv_columns: Sequence[str],
    progress_fields: ProgressFields,
    results_dir: str | Path,
    workers: int = 1,
    limit: int | None = None,
    prune: bool = True,
) -> Path:
    """Execute every run of ``spec`` and (re)build its ``master.csv``.

    ``prune`` (default ``True``) deletes any ``run_<hash>.json`` on disk whose
    hash is not in the *full* spec expansion (not the ``limit``-truncated set),
    so a debugging ``--limit`` run never deletes still-valid runs it merely
    skipped.  Unless BLIS reports one thread, as the timing protocol requires,
    a warning is printed before the first run.  Each finished run prints one
    line with the record columns of ``progress_fields``.
    """
    exp_id = spec["exp_id"]
    runs = expand_runs(spec, config_hash)
    valid_hashes = {config_hash(rc) for rc in runs}
    if limit is not None:
        runs = runs[:limit]

    out_dir = Path(results_dir) / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    master_csv = out_dir / "master.csv"

    print(f"[sweep:{exp_id}] {len(runs)} runs, workers={workers}", flush=True)
    threads = blas_num_threads()
    if threads != 1:
        print(f"[sweep:{exp_id}] warning: BLAS threads = {threads}; timed runs "
              "need one (OMP_NUM_THREADS=1, BLIS_NUM_THREADS=1)", flush=True)
    work = [(rc, exp_id, str(results_dir), run_one, config_hash, workers)
            for rc in runs]

    if workers <= 1:
        for i, w in enumerate(work, 1):
            record = _run_and_persist(w)
            _print_progress(i, len(runs), record, progress_fields)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_run_and_persist, w) for w in work]
            for i, fut in enumerate(as_completed(futures), 1):
                _print_progress(i, len(runs), fut.result(), progress_fields)

    if prune:
        removed = prune_orphan_runs(out_dir, valid_hashes)
        if removed:
            print(f"[sweep:{exp_id}] pruned {len(removed)} stale run(s) no "
                  f"longer in the spec: {', '.join(removed)}", flush=True)
    rebuild_master(out_dir, master_csv, csv_columns)
    print(f"[sweep:{exp_id}] done -> {master_csv}", flush=True)
    return master_csv


def prune_orphan_runs(
    out_dir: str | Path, valid_hashes: set[str]
) -> list[str]:
    """Delete ``run_<hash>.json`` files whose ``config_hash`` is not in
    ``valid_hashes``; return the removed file names.

    A JSON that cannot be parsed or carries no ``config_hash`` is left
    untouched (``rebuild_master`` already ignores it).
    """
    out_dir = Path(out_dir)
    removed: list[str] = []
    for f in sorted(_glob.glob(str(out_dir / "run_*.json"))):
        try:
            ch = read_json(f).get("record", {}).get("config_hash")
        except Exception:
            continue
        if ch and ch not in valid_hashes:
            Path(f).unlink()
            removed.append(Path(f).name)
    return removed


def rebuild_master(
    out_dir: str | Path, master_csv: str | Path, csv_columns: Sequence[str]
) -> None:
    """Rebuild ``master.csv`` from the per-run JSONs (dedup by config hash)."""
    out_dir, master_csv = Path(out_dir), Path(master_csv)
    records: dict[str, dict[str, Any]] = {}
    for f in sorted(_glob.glob(str(out_dir / "run_*.json"))):
        try:
            rec = read_json(f).get("record", {})
        except Exception:
            continue
        if rec.get("config_hash"):
            records[rec["config_hash"]] = rec
    if master_csv.exists():
        master_csv.unlink()
    for rec in records.values():
        append_csv_row(master_csv, rec, csv_columns)


def _print_progress(i: int, n: int, record: dict[str, Any],
                    fields: ProgressFields) -> None:
    cells = [f"{label}={record.get(key, '?')}" if label
             else str(record.get(key, "?")) for label, key in fields]
    print(f"  [{i}/{n}] " + " ".join(cells), flush=True)
