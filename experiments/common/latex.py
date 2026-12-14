"""LaTeX ``tabular`` helpers for emitting ``\\input{}``-able snippets.

Only the ``\\begin{tabular}...\\end{tabular}`` block is written -- no
``table``/``caption`` wrapper -- so the survey keeps placement and
captioning control.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, Sequence


def fmt(value: Any, kind: str = "g") -> str:
    """Format one cell value for LaTeX.

    ``None`` / blank -> ``--``; non-finite floats -> ``$\\infty$`` / ``--``.
    ``kind`` selects ``int`` (rounded), ``sci`` (``$m\\times 10^{e}$``),
    ``2f`` (two decimals), or ``g`` (general).
    """
    if value is None or value == "":
        return "--"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(f):
        return "--"
    if math.isinf(f):
        return r"$\infty$" if f > 0 else r"$-\infty$"
    if kind == "int":
        return f"{int(round(f))}"
    if kind == "sci":
        mant, exp = f"{f:.2e}".split("e")
        return f"${mant}\\times 10^{{{int(exp)}}}$"
    if kind == "2f":
        return f"{f:.2f}"
    return f"{f:g}"


def write_tabular(
    out_path: str | Path,
    header: Sequence[str],
    rows: Iterable[Sequence[str]],
    col_spec: str | None = None,
) -> Path:
    """Write a standalone ``tabular`` snippet (``l`` + ``r...`` by default)."""
    header = list(header)
    col_spec = col_spec or ("l" + "r" * (len(header) - 1))
    lines = [f"\\begin{{tabular}}{{{col_spec}}}", "\\hline",
             " & ".join(header) + r" \\", "\\hline"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += ["\\hline", "\\end{tabular}"]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return out
