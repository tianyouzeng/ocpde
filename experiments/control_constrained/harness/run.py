"""Wire the shared sweep engine to this suite's catalog and driver.

Results live under this suite's ``results/<exp_id>/``, the layout the report
layer reads.
"""

from __future__ import annotations

from pathlib import Path

from experiments.common import sweep

from .catalog import CATALOG
from .driver import run_one
from .record import CSV_COLUMNS, config_hash

RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results"

# The sweep's progress line, as (label, record column) pairs.
PROGRESS_FIELDS = (
    ("", "solver_name"), ("L", "discret_level"), ("alpha", "alpha"),
    ("ub", "upper_bound"), ("precond", "precond"), ("iter", "n_iter"),
    ("conv", "converged"), ("kkt_rel", "kkt_rel"), ("err_u", "err_u_L2_rel"),
    ("t", "t_solve_s"),
)


def run_experiment(
    exp_id: str, *, results_root: str | Path = RESULTS_ROOT,
    workers: int = 1, limit: int | None = None,
) -> Path:
    """Run one catalog experiment and return the path to its ``master.csv``."""
    return sweep.run_experiment(
        exp_id, CATALOG, run_one=run_one, config_hash=config_hash,
        csv_columns=CSV_COLUMNS, progress_fields=PROGRESS_FIELDS,
        results_root=results_root, workers=workers, limit=limit,
    )
