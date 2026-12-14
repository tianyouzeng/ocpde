"""Figures + tables for the state-constrained suite.

* :mod:`style`   -- solver colours / markers / labels.
* :mod:`figures` -- the s1--s10 PDF figures (one builder per experiment family).
* :mod:`tables`  -- the s1/s2/s6/s10 LaTeX ``tabular`` snippets.

Figure PDFs land in ``figures/``, table snippets in ``tables/out/``.
"""

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = _ROOT / "results"
FIGURES_ROOT = _ROOT / "figures"
TABLES_OUT = _ROOT / "tables" / "out"

__all__ = ["RESULTS_ROOT", "FIGURES_ROOT", "TABLES_OUT"]
