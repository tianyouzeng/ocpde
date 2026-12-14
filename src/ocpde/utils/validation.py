"""Small validation helpers shared across solver constructors."""

from __future__ import annotations

from math import isfinite
from typing import Any

__all__ = ["positive_finite", "nonnegative_finite"]


def positive_finite(value: Any, name: str) -> float:
    """Return ``value`` as a finite positive float."""
    result = float(value)
    if not isfinite(result) or result <= 0.0:
        raise ValueError(
            f"{name} must be finite and positive; got {value!r}."
        )
    return result


def nonnegative_finite(value: Any, name: str) -> float:
    """Return ``value`` as a finite non-negative float."""
    result = float(value)
    if not isfinite(result) or result < 0.0:
        raise ValueError(
            f"{name} must be finite and non-negative; got {value!r}."
        )
    return result
