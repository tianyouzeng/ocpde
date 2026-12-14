"""Unconstrained inner solvers for nonlinear-PDE ADMM subproblems.

A fresh solver is built every outer iteration, since BB, nonlinear-CG and
L-BFGS histories belong to one shifted objective.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray

from ...utils.vector import as_vector
from ..admm.subproblem import ADMMShiftState, make_subproblem_objective


__all__ = [
    "ADMMShiftState",
    "make_subproblem_objective",
    "make_inner_solver",
    "NL_INNER_SOLVER_NAMES",
]


NL_INNER_SOLVER_NAMES = ("gd", "ncg", "lbfgs")


def make_inner_solver(
    name: str,
    subproblem: Any,
    warm_start: Mapping[str, NDArray],
    *,
    tol: float,
    inner_product: Any,
    verbose: bool,
    opts: Optional[Mapping[str, Any]] = None,
    callbacks: Any = (),
):
    """Construct one first-order solver for the nonlinear ADMM subproblem.

    Parameters
    ----------
    name
        ``"gd"``, ``"ncg"`` or ``"lbfgs"``.
    subproblem
        Unconstrained problem carrying the shared shifted objective.
    warm_start
        Mapping with ``"u"`` and ``"y"``; ``"y"`` keeps the forward solve on
        the previous branch.
    tol
        Absolute stationarity target (``atol``, with ``rtol = 0``).
    opts
        Solver options; ``iter_init``, ``inner_product``, ``rtol``, ``atol``
        and ``callbacks`` are overridden.
    callbacks
        The driver's callbacks for the inner solver.

    Notes
    -----
    GD defaults to BB1 steps and 1000 iterations.
    """
    if not isinstance(name, str):
        raise TypeError(
            "subproblem_solver must be a string naming one of "
            f"{NL_INNER_SOLVER_NAMES}; got {type(name).__name__}."
        )
    solver_name = name.lower()
    if solver_name == "cg":
        raise ValueError(
            "subproblem_solver='cg' is for linear PDEs only; use "
            "'gd', 'ncg' or 'lbfgs'."
        )
    if solver_name not in NL_INNER_SOLVER_NAMES:
        raise ValueError(
            "subproblem_solver must be one of "
            f"{NL_INNER_SOLVER_NAMES}; got {name!r}."
        )
    if not isinstance(warm_start, Mapping):
        raise TypeError("make_inner_solver: warm_start must be a mapping.")
    missing = [key for key in ("u", "y") if key not in warm_start]
    if missing:
        quoted = ", ".join(repr(key) for key in missing)
        raise ValueError(
            "make_inner_solver: warm_start must contain keys 'u' and 'y'; "
            f"missing {quoted}."
        )

    epsilon = float(tol)
    if not np.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError(
            f"make_inner_solver: tol must be positive and finite; got {tol!r}."
        )

    kw: dict[str, Any] = dict(opts or {})
    # The inner solvers' private validation bypass is not a public option.
    kw.pop("_skip_validation", None)
    kw.setdefault("verbose", bool(verbose))

    # Set by ADMM, overriding ``opts``.
    kw["iter_init"] = {
        "u": as_vector(warm_start["u"]),
        "y": as_vector(warm_start["y"]),
    }
    kw["inner_product"] = inner_product
    kw["callbacks"] = callbacks
    kw["rtol"] = 0.0
    kw["atol"] = epsilon

    if solver_name == "gd":
        from ..linesearch import GradientDescent

        kw.setdefault("stepsize_rule", "bb1")
        kw.setdefault("max_iter", 1000)
        return GradientDescent(subproblem, **kw)
    elif solver_name == "ncg":
        from ..linesearch import NCG

        return NCG(subproblem, **kw)
    elif solver_name == "lbfgs":
        from ..linesearch import LBFGS

        return LBFGS(subproblem, **kw)
    else:
        raise ValueError(
            "subproblem_solver must be one of "
            f"{NL_INNER_SOLVER_NAMES}; got {name!r}."
        )
