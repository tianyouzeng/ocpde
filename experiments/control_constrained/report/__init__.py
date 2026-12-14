"""Figures + tables for the control-constrained suite.

* :mod:`style`   -- solver colours / markers / labels + axis labels.
* :mod:`figures` -- the C1--C6 PDF figures (one builder per experiment family).
* :mod:`tables`  -- the C1--C5 LaTeX ``tabular`` snippets.

The output file names are the ones the survey's ``\\input`` /
``\\includegraphics`` paths name.
"""

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = _ROOT / "results"
FIGURES_ROOT = _ROOT / "figures"
TABLES_OUT = _ROOT / "tables" / "out"

__all__ = ["RESULTS_ROOT", "FIGURES_ROOT", "TABLES_OUT"]
