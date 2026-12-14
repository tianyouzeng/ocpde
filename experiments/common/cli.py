"""The command line every suite exposes: ``run``, ``figures``, ``tables``, ``all``.

``run`` with no experiment id runs the whole catalog; ``all`` runs it, minus the
``--skip`` ids, and then builds every figure and table.  The builders skip an
experiment that has no results, so a skipped sweep yields no figure or table.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path


def main(
    argv: Sequence[str] | None,
    *,
    prog: str,
    exp_ids: Callable[[], list[str]],
    run_experiment: Callable[..., Path],
    make_figures: Callable[[], list[Path]],
    make_tables: Callable[[], list[Path]],
) -> int:
    """Run the command in ``argv`` on one suite and return the exit code."""
    parser = argparse.ArgumentParser(prog=prog)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="run experiment sweeps")
    p_run.add_argument("exp_ids", nargs="*", help="experiment ids (default: all)")
    p_run.add_argument("--workers", type=int, default=1)
    p_run.add_argument("--limit", type=int, default=None,
                       help="run only the first N configs (debugging)")

    sub.add_parser("figures", help="build all figures from existing results")
    sub.add_parser("tables", help="build all tables from existing results")

    p_all = sub.add_parser("all", help="run every sweep, then figures + tables")
    p_all.add_argument("--workers", type=int, default=1)
    p_all.add_argument("--skip", nargs="*", default=[],
                       help="experiment ids to skip")

    args = parser.parse_args(argv)

    if args.cmd == "run":
        for exp_id in (args.exp_ids or exp_ids()):
            run_experiment(exp_id, workers=args.workers, limit=args.limit)
    elif args.cmd == "figures":
        for p in make_figures():
            print(f"wrote {p}")
    elif args.cmd == "tables":
        for p in make_tables():
            print(f"wrote {p}")
    elif args.cmd == "all":
        skip = set(args.skip)
        if skip:
            print(f"[all] skipping: {sorted(skip)}")
        for exp_id in exp_ids():
            if exp_id in skip:
                continue
            run_experiment(exp_id, workers=args.workers)
        for p in make_figures() + make_tables():
            print(f"wrote {p}")
    return 0
