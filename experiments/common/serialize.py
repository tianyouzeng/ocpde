"""I/O helpers: per-run JSON and flock-protected master-CSV append.

A sweep writes one JSON file per run (the full record plus any stage summaries
and trace) and rebuilds ``master.csv`` from them, one summary row per run.  A
CSV append holds an ``fcntl`` advisory lock, so concurrent appends never
interleave rows.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Iterable

try:
    import fcntl  # POSIX only
    _HAVE_FCNTL = True
except ImportError:  # pragma: no cover - non-POSIX fallback
    _HAVE_FCNTL = False


def _json_default(o: Any):
    import numpy as np
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def write_json(path: str | os.PathLike, obj: dict[str, Any]) -> None:
    """Write ``obj`` to ``path`` as pretty JSON (creating parent dirs)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)


def read_json(path: str | os.PathLike) -> dict[str, Any]:
    with open(path) as fh:
        return json.load(fh)


def append_csv_row(
    path: str | os.PathLike,
    row: dict[str, Any],
    fieldnames: Iterable[str],
) -> None:
    """Append one ``row`` to a CSV at ``path`` under a file lock.

    Writes the header if the file is empty.  ``fieldnames`` fixes the column
    order; extra keys in ``row`` are ignored and missing fields are blank.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(fieldnames)
    with open(p, "a", newline="") as fh:
        if _HAVE_FCNTL:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.seek(0, os.SEEK_END)
            need_header = fh.tell() == 0
            writer = csv.DictWriter(fh, fieldnames=fieldnames,
                                    extrasaction="ignore")
            if need_header:
                writer.writeheader()
            writer.writerow({k: row.get(k, "") for k in fieldnames})
            fh.flush()
        finally:
            if _HAVE_FCNTL:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def load_master_csv(path: str | os.PathLike) -> list[dict[str, str]]:
    """Read a master CSV back into a list of (string-valued) row dicts."""
    p = Path(path)
    if not p.exists():
        return []
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))
