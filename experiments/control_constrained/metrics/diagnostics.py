"""Active-set statistics of the reported control.

The status and count columns are the common ones of
:mod:`experiments.common.counts`; this module adds the box violation and the
active-set fractions.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ocpde.utils.vector import as_vector


def active_set_diagnostics(
    u: NDArray, problem: Any, tol: float = 1e-7,
) -> dict[str, float]:
    """Return the box violation and the active-set fractions of a control."""
    u = as_vector(u)
    cc = getattr(problem, "control_constraint", None)
    if cc is None:
        return {"feas_violation": 0.0, "active_frac_lower": 0.0,
                "active_frac_upper": 0.0, "active_frac_total": 0.0}
    lb = as_vector(cc.lower_bound)
    ub = as_vector(cc.upper_bound)
    feas = max(0.0, float(np.max(u - ub)), float(np.max(lb - u))) if u.size else 0.0
    span = np.maximum(ub - lb, 1e-30)
    at_lower = (u - lb) <= tol * span
    at_upper = (ub - u) <= tol * span
    return {
        "feas_violation": feas,
        "active_frac_lower": float(np.mean(at_lower)),
        "active_frac_upper": float(np.mean(at_upper)),
        "active_frac_total": float(np.mean(at_lower | at_upper)),
    }
