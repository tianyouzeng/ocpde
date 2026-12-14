"""Figures + tables for the unconstrained suite.

* :mod:`style`   -- solver colours / markers / labels, axis labels and the
  iteration count a solver's cells and points show.
* :mod:`figures` -- the e1--e6 PDF figures (one builder per experiment family).
* :mod:`tables`  -- the e1--e6 LaTeX ``tabular`` snippets.
"""

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = _ROOT / "results"
FIGURES_ROOT = _ROOT / "figures"
TABLES_OUT = _ROOT / "tables" / "out"

__all__ = ["RESULTS_ROOT", "FIGURES_ROOT", "TABLES_OUT"]
