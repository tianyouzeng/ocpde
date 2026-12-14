r"""The relative KKT metric of the unconstrained and control-constrained suites.

An adapter over the library criteria of :mod:`ocpde.solvers.kkt_hilbert`, the
ones the solvers stop on, so the post-hoc value of a run is its own stopping
quantity.  At an iterate ``(y, u, p)`` (code KKT sign convention)::

    r_y = J_y(y, u) + E_y(y, u)^T p           (state covector, lumped dual norm)
    r_p = E(y, u)                              (state covector, lumped dual norm)
    mu  = -M_{c,lump}^{-1} (J_u + E_u^T p)     (recovered multiplier)
    r_c = u - clip(u + mu/c)                   (control, M_c norm)

``kkt_rel`` is ``max_i ||r_i|| / Ref_i`` and ``kkt_abs`` is ``max_i ||r_i||``.
A linear PDE gets :class:`~ocpde.solvers.kkt_hilbert.KKTStopCritLinear`,
whose references ``Ref_p = ||K y|| + ||M u|| + ||f||`` and the affine ``Ref_y``
keep the test relative when the optimal state is large (small ``alpha``); a
nonlinear PDE gets :class:`~ocpde.solvers.kkt_hilbert.KKTStopCrit`,
whose ``Ref_p = 1`` is an absolute test and suits only data of order one.  Without
a control box the clip is the identity and ``r_c = -mu/c``.

The suites pass ``c = alpha`` and give the same ``c`` to the solvers.  With the
control cost ``alpha/2 ||u||^2`` the point ``u + mu/alpha`` is then
``M_{c,lump}^{-1} M^T p / alpha``, the control of the optimality condition, so
``r_c`` and ``Ref_c = max(||u||, ||u + mu/c||)`` are both in control units.
"""

from __future__ import annotations

from typing import Any

from numpy.typing import NDArray

from ocpde.problems import PDELinear
from ocpde.solvers.kkt_hilbert import (
    KKTResult,
    KKTStopCrit,
    KKTStopCritLinear,
)
from ocpde.utils.vector import as_vector


def kkt_result(
    problem: Any, y: NDArray, u: NDArray, p: NDArray, control_space: Any,
    rtol: float, atol: float, *, complementarity_scale: float,
) -> KKTResult:
    """Evaluate the KKT criterion for ``problem``'s PDE type at ``(y, u, p)``.

    ``control_space`` is the control inner product.  ``complementarity_scale``
    is the ``c`` of ``r_c``; it has no default, so that a caller cannot report
    the control block on another scale than the one the solvers stop on.
    """
    if isinstance(problem.pde, PDELinear):
        criterion: Any = KKTStopCritLinear(
            problem,
            inner_product=control_space,
            complementarity_scale=complementarity_scale,
        )
    else:
        criterion = KKTStopCrit(
            problem,
            inner_product=control_space,
            complementarity_scale=complementarity_scale,
        )
    return criterion.evaluate(
        as_vector(y), as_vector(u), as_vector(p), rtol, atol)
