"""Command line of the control-constrained suite (:mod:`experiments.common.cli`).

From the repo root, with ``src`` on the path::

    python -m experiments.control_constrained.cli {run,figures,tables,all} [-h]
"""

from __future__ import annotations

import sys

from experiments.common import cli

from .harness.catalog import all_exp_ids
from .harness.run import run_experiment
from .report import figures, tables


def main(argv: list[str] | None = None) -> int:
    return cli.main(argv, prog=f"python -m {__package__}.cli",
                    exp_ids=all_exp_ids, run_experiment=run_experiment,
                    make_figures=figures.make_all, make_tables=tables.make_all)


if __name__ == "__main__":
    sys.exit(main())
