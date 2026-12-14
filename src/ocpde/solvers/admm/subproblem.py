"""ADMM ``u``-subproblem objective wrapper and inner-solver factory.

The subproblem objective is

    J(y, u) - <lam, u - z>_{R_L} + (beta/2) ||u - z||_{R_L}^2,

with ``R_L`` the lumped control mass.  The shift involves only ``u``, so the
state derivatives and the adjoint are those of ``J``, for any PDE.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

import scipy.sparse as sp
from numpy.typing import NDArray

from ...problems.objective.base import Objective
from ...utils.vector import as_vector


__all__ = ["ADMMShiftState", "make_subproblem_objective", "make_inner_solver",
           "INNER_SOLVER_NAMES"]


INNER_SOLVER_NAMES = ("cg", "gd", "ncg", "lbfgs")


@dataclass
class ADMMShiftState:
    """Shift ``(z, lam, beta)`` that :class:`ADMMLinear` updates and the objective reads."""

    z: NDArray
    lam: NDArray
    beta: float


def make_subproblem_objective(
    orig_obj: Any,
    control_lump: NDArray,
    shift: ADMMShiftState,
) -> Objective:
    """Return the shifted ``u``-subproblem objective.

    Parameters
    ----------
    orig_obj
        The original ``Objective``.
    control_lump
        Lumped control-mass diagonal ``R_L``.
    shift
        The shared :class:`ADMMShiftState`.
    """
    R_L = as_vector(control_lump)

    def obj(y: NDArray, u: NDArray) -> float:
        u = as_vector(u)
        d = u - shift.z
        base = float(orig_obj.obj(y, u))
        return (
            base
            - float(shift.lam @ (R_L * d))
            + 0.5 * shift.beta * float(d @ (R_L * d))
        )

    def obj_grad_state(y: NDArray, u: NDArray) -> NDArray:
        return orig_obj.obj_grad_state(y, u)

    def obj_grad_control(y: NDArray, u: NDArray) -> NDArray:
        u = as_vector(u)
        d = u - shift.z
        g = as_vector(orig_obj.obj_grad_control(y, u))
        return g + shift.beta * (R_L * d) - (R_L * shift.lam)

    def obj_hess_state_state(y: NDArray, u: NDArray):
        return orig_obj.obj_hess_state_state(y, u)

    def obj_hess_state_control(y: NDArray, u: NDArray):
        return orig_obj.obj_hess_state_control(y, u)

    def obj_hess_control_control(y: NDArray, u: NDArray):
        H = orig_obj.obj_hess_control_control(y, u)
        return H + sp.diags(shift.beta * R_L, format="csr")

    orig_cc_lump = getattr(orig_obj, "obj_hess_control_control_lump", None)
    if orig_cc_lump is not None:
        def obj_hess_control_control_lump(y: NDArray, u: NDArray) -> NDArray:
            return as_vector(orig_cc_lump(y, u)) + shift.beta * R_L
    else:
        obj_hess_control_control_lump = None

    obj_ss_lump = getattr(orig_obj, "obj_hess_state_state_lump", None)

    return Objective(
        obj=obj,
        obj_grad_state=obj_grad_state,
        obj_grad_control=obj_grad_control,
        obj_hess_state_state=obj_hess_state_state,
        obj_hess_control_control=obj_hess_control_control,
        obj_hess_state_control=obj_hess_state_control,
        is_obj_hess_const=bool(getattr(orig_obj, "is_obj_hess_const", False)),
        is_obj_hess_block_diagonal=bool(
            getattr(orig_obj, "is_obj_hess_block_diagonal", False)
        ),
        obj_hess_precond=None,  # the inner solvers default to the Riesz precond
        obj_hess_control_control_lump=obj_hess_control_control_lump,
        obj_hess_state_state_lump=obj_ss_lump,
    )


def make_inner_solver(
    name: str,
    subproblem: Any,
    warm_start: Mapping[str, NDArray],
    *,
    sigma: float,
    inner_product: Any,
    verbose: bool,
    opts: Optional[Mapping[str, Any]] = None,
    reuse_state_adjoint: bool = False,
    callbacks: Any = (),
):
    """Build the inner solver, warm-started at the previous outer iterate.

    ``rtol = sigma`` and ``atol = 0`` are defaults that ``opts`` may override.

    Parameters
    ----------
    warm_start
        Previous iterate; ``"u"`` is required, an optional ``"y"`` seeds the
        state solve (it selects the branch for a nonlinear PDE).
    inner_product
        Shared control-space :class:`FEMSpaceHilbertOp`.
    reuse_state_adjoint
        Let ``"cg"`` reuse ``warm_start["y"]`` and ``["p"]``, which must be
        ``S(u)`` and ``p(u)``, to skip two PDE solves.
    callbacks
        The driver's callbacks for the inner solver; they override ``opts``.
    """
    name = str(name).lower()
    if name not in INNER_SOLVER_NAMES:
        raise ValueError(
            f"subproblem_solver must be one of {INNER_SOLVER_NAMES}; got {name!r}."
        )
    if "u" not in warm_start:
        raise ValueError("make_inner_solver: warm_start must contain key 'u'.")

    kw: dict[str, Any] = dict(opts or {})
    # The inner solvers' private validation bypass is not a public option.
    kw.pop("_skip_validation", None)
    kw.setdefault("verbose", bool(verbose))

    # Set by ADMM; rtol and atol are defaults only.
    iter_init: dict[str, NDArray] = {"u": as_vector(warm_start["u"])}
    if "y" in warm_start:
        iter_init["y"] = as_vector(warm_start["y"])
    kw["iter_init"] = iter_init
    kw["inner_product"] = inner_product
    kw["callbacks"] = callbacks
    kw.setdefault("rtol", float(sigma))
    kw.setdefault("atol", 0.0)

    if name == "cg":
        from ..cg import CG
        if reuse_state_adjoint and "y" in warm_start and "p" in warm_start:
            kw["warm_state"] = as_vector(warm_start["y"])
            kw["warm_adjoint"] = as_vector(warm_start["p"])
        return CG(subproblem, **kw)

    if name == "gd":
        from ..linesearch import GradientDescent
        kw.setdefault("stepsize_rule", "bb1")
        return GradientDescent(subproblem, **kw)
    if name == "ncg":
        from ..linesearch import NCG
        return NCG(subproblem, **kw)
    from ..linesearch import LBFGS
    return LBFGS(subproblem, **kw)
