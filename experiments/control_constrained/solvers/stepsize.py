"""Chambolle--Pock stepsize: estimate ``||S||`` once on a coarse grid, reuse it.

CP's ``"enlarged"`` / ``"classical"`` stepsize rules need the norm of the
control-to-state solution operator ``S = K^{-1} M``.  ``||S||`` approximates
the continuous solution-operator norm (``1/lambda_min`` for the elliptic
problem) as ``h, tau -> 0`` and does not depend on ``alpha`` or the box bounds,
so CP's power iteration estimates it once per problem on a coarse
discretization and every CP run gets it as ``pdesol_op_norm``: the same
stepsize at every mesh level of the C2 sweep.
"""

from __future__ import annotations

import warnings
from functools import lru_cache
from time import perf_counter

from ocpde.solvers.cp import CPLinear

# Coarse discretizations on which ``||S||`` is estimated; alpha / bounds do not
# enter S and are set to representative values.
_COARSE = {
    "ccd1": {"problem": "ccd1", "discret_level": 4, "alpha": 1e-3},
    "ccd2": {"problem": "ccd2", "discret_level": 3, "n_t": 32, "alpha": 0.05},
}


@lru_cache(maxsize=None)
def cp_pdesol_op_norm(problem: str) -> tuple[float, float]:
    """Return ``(||S||, seconds)`` for ``problem``, estimated once on a coarse grid.

    Cached per process with its cost, so every run reports the estimate's
    ``seconds``, whichever run computed it.
    """
    if problem not in _COARSE:
        raise KeyError(f"no coarse config for problem {problem!r}.")
    from ..problems import build_case

    t0 = perf_counter()
    case = build_case(_COARSE[problem])
    oc = case.problem_for("cholmod")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the intended one-off power iteration
        cp = CPLinear(problem=oc, stepsize="enlarged", verbose=False, max_iter=1)
    return float(cp.pdesol_op_norm_used), perf_counter() - t0
