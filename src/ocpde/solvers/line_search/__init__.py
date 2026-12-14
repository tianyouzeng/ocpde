"""Stepsize rules for the line-search solvers.

:func:`make_stepsize_rule` resolves the names ``"fixed"``, ``"armijo"``,
``"wolfe"``, ``"bb1"`` and ``"bb2"`` to the four rules of this package, so the
solvers of :mod:`ocpde.solvers.linesearch` take a rule by name.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Union

from .armijo import ArmijoBacktracking
from .base import LineSearchResult, StepsizeHistory, StepsizeRule
from .bb import BarzilaiBorwein
from .fixed import FixedStep
from .wolfe import StrongWolfe


__all__ = [
    "StepsizeRule",
    "StepsizeHistory",
    "LineSearchResult",
    "FixedStep",
    "ArmijoBacktracking",
    "StrongWolfe",
    "BarzilaiBorwein",
    "make_stepsize_rule",
]


def make_stepsize_rule(
    spec: Union[str, StepsizeRule],
    opts: Optional[Mapping[str, Any]] = None,
) -> StepsizeRule:
    """Return ``spec`` as a :class:`StepsizeRule`.

    Parameters
    ----------
    spec : StepsizeRule | {"fixed", "armijo", "wolfe", "bb1", "bb2"}
        A rule instance, returned unchanged with ``opts`` ignored, or a
        case-insensitive rule name.
    opts : Mapping, optional
        Keyword arguments of the rule's constructor; ``None`` keeps its
        defaults.
    """
    if isinstance(spec, StepsizeRule):
        return spec
    if not isinstance(spec, str):
        raise TypeError(
            "stepsize_rule must be a StepsizeRule or a string; got "
            f"{type(spec).__name__}."
        )
    opts = dict(opts) if opts else {}
    key = spec.lower()
    if key == "fixed":
        return FixedStep(**opts)
    if key == "armijo":
        return ArmijoBacktracking(**opts)
    if key == "wolfe":
        return StrongWolfe(**opts)
    if key in ("bb1", "bb2"):
        return BarzilaiBorwein(variant=key, **opts)
    raise ValueError(
        f"Unknown stepsize_rule {spec!r}; expected one of "
        f"'fixed', 'armijo', 'wolfe', 'bb1', 'bb2'."
    )
