r"""The common state-box KKT metric and the per-solver multiplier readouts.

The post-hoc number reported for every solver is evaluated by the criterion
the drivers stop on -- ``kkt_residual_mode="linear"``'s
:class:`~ocpde.solvers.kkt_hilbert.KKTStopCritSCLinear` via
:func:`~ocpde.solvers.kkt_hilbert.make_state_kkt_criterion` -- with the
drivers' default control metric (``inner_product="mass"``) and the suite's
complementarity scale ``c = alpha``, so the tabulated ``kkt_rel`` coincides
with each solver's own stopping test by construction.  The s2 runs, which
stop on the drivers' own primal--dual residual instead, report the same
criterion at the iterate that residual stopped on.

The complementarity scale is ``c = alpha``, the problem's control-cost weight
(``case.alpha``: SCD1's swept ``alpha``, SCD2's ``gamma``).  Neither
problem carries a control box, so the block is ``r_c = -mu_c/c`` against
``Ref_c = max(||u||, ||u + mu_c/c||)``; with ``J_u = alpha M_c u`` and the
lumped control mass the pre-projection point at ``c = alpha`` is exactly
``p_c/alpha``, the unclipped reduced optimum, so

    r_c = u - p_c/alpha,    Ref_c ~ ||u||,

i.e. the reduced gradient measured relative to its own magnitude.
Lavrentiev's mixed constraint leaves an ``O(eps)`` bias in ``r_c``, of
relative size ``O(eps / alpha)``, which is its binding block: certifying at
``rtol`` needs ``eps`` of order ``rtol * alpha``, so the regularization
parameter must scale with the control cost.

The criterion is handed ``multiplier_covector=None`` for every solver: the
multiplier is recovered from the reported triple, ``mu = -(J_y + E_y^T p)``,
and its ``Ref_comp`` / ``Ref_dual`` mass factor is the TV-mass majorant.  No
solver's native dual enters the tabulated number, and each driver's own
``stop_criterion="kkt"`` gate evaluates the same, so the two agree at the
reported iterate.

``measure_covector`` returns the solver's native multiplier *measure* (nodal
masses) in the sign convention ``mu >= 0`` for an active lower bound, read by
the measure diagnostics and the s7 multiplier profile.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray

from ocpde.solvers.kkt_hilbert import KKTResultSC, make_state_kkt_criterion


def state_kkt_result(
    problem: Any, y: NDArray, u: NDArray, p: NDArray, weights: NDArray,
    rtol: float, atol: float, *, complementarity_scale: float,
) -> KKTResultSC:
    """Evaluate the common state-box KKT metric at ``(y, u, p)``."""
    criterion = make_state_kkt_criterion(
        "linear", problem, weights,
        complementarity_scale=complementarity_scale)
    return criterion.evaluate(np.asarray(y, dtype=np.float64),
                              np.asarray(u, dtype=np.float64),
                              np.asarray(p, dtype=np.float64),
                              None, rtol, atol)


def measure_covector(name: str, solver: Any) -> Optional[NDArray]:
    """Return the solver's native multiplier measure (``mu >= 0`` when active)."""
    if name == "my":
        reg = solver.regularized_problem
        if reg is None or solver.y_opt is None:
            return None
        return -np.asarray(reg.obj.multiplier_covector(solver.y_opt))
    cov = getattr(solver, "state_multiplier_covector_opt", None)
    return None if cov is None else -np.asarray(cov)
