"""ADMM-SC ``u``-subproblem objective wrapper and inner-solver factory.

The subproblem objective is

    J(y, u) + <lam, y - z>_W + (beta/2) ||y - z||_W^2,

with ``W`` the diagonal state metric; only ``obj_grad_state``,
``obj_hess_state_state`` and its lump change.  ``z`` is frozen during the
subproblem solve, so the added ``beta*W`` keeps a constant Hessian constant.
``J_y`` changes every outer iteration, so ``CG`` never gets a ``warm_adjoint``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

import scipy.sparse as sp
from numpy.typing import NDArray

from ...problems.objective.base import Objective
from ...utils.vector import as_vector


__all__ = ["ADMMSCShiftState", "make_subproblem_objective", "make_inner_solver",
           "INNER_SOLVER_NAMES", "DEFAULT_SUBPROBLEM_TOL"]


INNER_SOLVER_NAMES = ("cg", "gd", "ncg", "lbfgs")

DEFAULT_SUBPROBLEM_TOL = 1e-6


@dataclass
class ADMMSCShiftState:
    """Shift ``(z, lam, beta)`` that :class:`ADMMSC` updates and the objective reads.

    ``z`` and ``lam`` are state vectors.
    """

    z: NDArray
    lam: NDArray
    beta: float


def make_subproblem_objective(
    orig_obj: Any,
    penalty_weights: NDArray,
    shift: ADMMSCShiftState,
) -> Objective:
    """Return the shifted ``u``-subproblem objective.

    Parameters
    ----------
    orig_obj
        The original ``Objective``.
    penalty_weights
        Diagonal state metric ``W``.
    shift
        The shared :class:`ADMMSCShiftState`.
    """
    W = as_vector(penalty_weights)
    W_mat = sp.diags(W, format="csr")
    base_is_constant = bool(getattr(orig_obj, "is_obj_hess_const", False))

    def cached(callback):
        """Memoize a constant Hessian block (the state block is N_y x N_y)."""
        if not base_is_constant:
            return callback
        value: Any = None

        def evaluate(y: NDArray, u: NDArray):
            nonlocal value
            if value is None:
                value = callback(y, u)
            return value

        return evaluate

    base_yy = cached(orig_obj.obj_hess_state_state)

    def obj(y: NDArray, u: NDArray) -> float:
        d = as_vector(y) - shift.z
        return (
            float(orig_obj.obj(y, u))
            + float(shift.lam @ (W * d))
            + 0.5 * shift.beta * float(d @ (W * d))
        )

    def obj_grad_state(y: NDArray, u: NDArray) -> NDArray:
        d = as_vector(y) - shift.z
        g = as_vector(orig_obj.obj_grad_state(y, u))
        return g + W * (shift.lam + shift.beta * d)

    # Cache ``base_yy + beta*W`` per ``beta``; a state-dependent base is never
    # cached.
    shifted_yy: Any = None
    shifted_beta: Optional[float] = None

    def obj_hess_state_state(y: NDArray, u: NDArray):
        nonlocal shifted_yy, shifted_beta
        beta = float(shift.beta)
        if shifted_yy is not None and shifted_beta == beta:
            return shifted_yy
        mat = (sp.csr_matrix(base_yy(y, u)) + beta * W_mat).tocsr()
        if base_is_constant:
            shifted_yy, shifted_beta = mat, beta
        return mat

    orig_ss_lump = getattr(orig_obj, "obj_hess_state_state_lump", None)
    if orig_ss_lump is not None:
        orig_ss_lump = cached(orig_ss_lump)

        def obj_hess_state_state_lump(y: NDArray, u: NDArray) -> NDArray:
            return as_vector(orig_ss_lump(y, u)) + shift.beta * W
    else:
        obj_hess_state_state_lump = None

    return Objective(
        obj=obj,
        obj_grad_state=obj_grad_state,
        obj_grad_control=orig_obj.obj_grad_control,
        obj_hess_state_state=obj_hess_state_state,
        obj_hess_control_control=orig_obj.obj_hess_control_control,
        obj_hess_state_control=orig_obj.obj_hess_state_control,
        # ``beta*W`` is constant: ``z`` is frozen during the subproblem solve.
        is_obj_hess_const=base_is_constant,
        is_obj_hess_block_diagonal=bool(
            getattr(orig_obj, "is_obj_hess_block_diagonal", False)
        ),
        obj_hess_precond=None,  # the inner solvers default to the Riesz precond
        obj_hess_control_control_lump=getattr(
            orig_obj, "obj_hess_control_control_lump", None
        ),
        obj_hess_state_state_lump=obj_hess_state_state_lump,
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
    callbacks: Any = (),
    return_adjoint: bool = True,
):
    """Build the inner solver, warm-started at the previous outer iterate.

    ``rtol = sigma`` and ``atol = 0`` are defaults that ``opts`` may override.

    Parameters
    ----------
    warm_start
        Previous iterate; ``"u"`` is required.  An optional ``"y" = S(u)``
        replaces CG's initial state solve and seeds a nonlinear PDE's state
        solve, selecting its branch.
    inner_product
        Shared control-space :class:`FEMSpaceHilbertOp`.
    callbacks
        The driver's callbacks for the inner solver; they override ``opts``.
    return_adjoint
        CG's ``return_adjoint``, overriding ``opts``; the line-search solvers
        always return ``p``.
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

    # Set by ADMMSC; rtol and atol are defaults only.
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
        if "y" in iter_init:
            kw["warm_state"] = iter_init["y"]
        kw["return_adjoint"] = bool(return_adjoint)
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
