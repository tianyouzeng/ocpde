"""Matplotlib defaults + small plotting helpers (vector PDF, serif).

Generic only -- solver-specific colours/markers/labels live in a suite's own
``report.style`` so the palette can differ per suite.  Importing this module
forces the headless ``Agg`` backend, so it is safe in a non-interactive sweep.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless / reproducible
import matplotlib.pyplot as plt  # noqa: E402


_RC = {
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8,
    "lines.linewidth": 1.6,
    "lines.markersize": 5,
    "figure.dpi": 120,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,  # embed TrueType (editable vector text)
    "axes.grid": True,
    "grid.alpha": 0.3,
}

# Standard convergence-curve figure size.
FIGSIZE = (5.0, 3.6)

# Legend handle length (font sizes) of a panel mixing dashed and solid curves:
# the default 2.0 leaves about one dash on either side of the marker.
DASHED_HANDLELENGTH = 3.0


def apply_style() -> None:
    """Install the shared rcParams (idempotent)."""
    plt.rcParams.update(_RC)


def markevery(n: int, n_marks: int = 12) -> int:
    """Return the marker stride that puts about ``n_marks`` markers on ``n`` points."""
    return max(1, n // n_marks)
