"""Provenance metadata captured with every experiment run.

Records enough environment information (git SHA, package versions, hostname,
thread settings) that a results file is self-describing and a run can in
principle be reproduced.  All lookups are best-effort: a missing tool or import
never raises -- it yields ``"unknown"``.
"""

from __future__ import annotations

import ctypes
import os
import platform
import subprocess
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Callable


def _safe(fn: Callable[[], Any], default: Any = "unknown") -> Any:
    try:
        return fn()
    except Exception:
        return default


def blas_num_threads() -> Any:
    """Return the thread count of the loaded BLIS, or ``"unknown"``.

    Queried from BLIS (``bli_thread_get_num_threads``), so it is the count in
    effect: ``BLIS_NUM_THREADS``, else ``OMP_NUM_THREADS``.  Another BLAS, or
    none loaded yet, gives ``"unknown"``.
    """
    def query() -> int:
        with open("/proc/self/maps") as maps:
            path = next(
                fields[-1] for fields in map(str.split, maps)
                if len(fields) >= 6
                and os.path.basename(fields[-1]).startswith("libblis")
            )
        get = ctypes.CDLL(path).bli_thread_get_num_threads
        get.restype = ctypes.c_int64
        return int(get())
    return _safe(query)


def _git_sha() -> str:
    return _safe(lambda: subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=os.path.dirname(__file__), stderr=subprocess.DEVNULL,
    ).decode().strip())


def _pkg_version(name: str) -> str:
    return _safe(lambda: getattr(__import__(name), "__version__", "unknown"))


# Columns kept in every CSV record (the subset of metadata that is tabulated).
META_COLUMNS = (
    "git_sha", "hostname", "python_version", "numpy_version", "scipy_version",
    "dolfinx_version", "petsc4py_version", "omp_num_threads",
    "blas_num_threads",
)


@lru_cache(maxsize=1)
def collect_meta() -> dict[str, Any]:
    """Return a dict of provenance metadata (cached for the process)."""
    return {
        "git_sha": _git_sha(),
        "hostname": _safe(platform.node),
        "platform": _safe(platform.platform),
        "python_version": platform.python_version(),
        "numpy_version": _pkg_version("numpy"),
        "scipy_version": _pkg_version("scipy"),
        "dolfinx_version": _pkg_version("dolfinx"),
        "petsc4py_version": _pkg_version("petsc4py"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        "blas_num_threads": blas_num_threads(),
        "n_cpu": _safe(os.cpu_count, default=0),
    }


def run_timestamp() -> str:
    """Return the current time as an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()
