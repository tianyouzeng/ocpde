"""Solver colours / markers / labels for the suite's figures and tables."""

from __future__ import annotations

COLORS = {
    "my": "#1f77b4",     # blue
    "lav": "#2ca02c",    # green
    "alm": "#d62728",    # red
    "admm": "#9467bd",   # purple
}

MARKERS = {"my": "o", "lav": "s", "alm": "^", "admm": "D"}
# A solver's second, dashed series in one panel (s1's cold start, s3's SSN
# iteration count) takes its own marker: the dash pattern alone is hard to see
# in a legend handle.
DASHED_MARKERS = {"my": "v", "lav": "X"}

LABELS = {
    "my": "Moreau–Yosida",
    "lav": "Lavrentiev",
    "alm": "ALM",
    "admm": "ADMM",
}

# Presentation order everywhere.
ORDER = ("my", "lav", "alm", "admm")

# s1 splits the two regularization drivers by the eps-path start mode: a cold
# single stage at eps* vs. one preliminary stage at 1e-2 followed by eps*.
# Same solver colour, distinguished by line style and marker; "" is an
# unsplit row.
START_ORDER = ("cold", "warm", "")
START_LABELS = {"cold": "cold", "warm": "warm"}
START_LINESTYLES = {"cold": "--", "warm": "-", "": "-"}


def variant_marker(name: str, start_mode: str | None) -> str:
    """Return the solver marker, the dashed-series one for a dashed start mode."""
    if START_LINESTYLES.get(start_mode or "", "-") != "-":
        return DASHED_MARKERS.get(name, MARKERS[name])
    return MARKERS[name]


def variant_label(name: str, start_mode: str | None) -> str:
    """Return the solver label, with the eps-path start mode where s1 splits it."""
    tag = START_LABELS.get(start_mode or "")
    return f"{LABELS[name]} ({tag})" if tag else LABELS[name]


def variant_order(keys) -> list[tuple[str, str]]:
    """Return the ``(solver, start_mode)`` keys sorted into presentation order."""
    keys = set(keys)
    return [(name, start) for name in ORDER for start in START_ORDER
            if (name, start) in keys]

# Inner-iteration kind per solver (the s1 cost table's "inner" column).
INNER_KIND = {"my": "SSN Newton", "lav": "SSN Newton",
              "alm": "SSN Newton", "admm": "CG"}

# Resolution is an ordered key, so the s2 collapse panels colour it with a
# sequential map (one solver per panel there).  Dark = coarse, light = fine.
LEVEL_CMAP = "viridis"


def level_colors(values) -> dict:
    """Return one colour per resolution, sampled along :data:`LEVEL_CMAP` in order."""
    from matplotlib import colormaps

    vals = sorted(set(values))
    cmap = colormaps[LEVEL_CMAP]
    if len(vals) == 1:
        return {vals[0]: cmap(0.35)}
    # Stop short of the map's pale top end, which reads poorly on white.
    return {v: cmap(0.08 + 0.74 * i / (len(vals) - 1))
            for i, v in enumerate(vals)}
