"""Stage objective and backend factory of the augmented Lagrangian method.

With ``q = y + lam/sigma`` and ``P_C`` the pointwise clip to the state box,
eliminating the split state ``z`` from the augmented Lagrangian leaves

    J_sigma(y, u) = J(y, u) + (sigma/2) ||q - P_C(q)||_W^2
                    - ||lam||_W^2 / (2 sigma),

whose state gradient gains ``sigma W (q - P_C(q))`` and whose state Hessian
gains ``sigma W`` where ``q`` lies outside the box or the bounds coincide.
That set depends on ``y``, so the stage Hessian is constant only when every
bound is an equality or absent.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from ...problems.constraint.state import StateConstraint
from ...problems.discrete import OCProblem
from ...problems.objective.base import Objective
from ...utils.vector import as_vector


@dataclass
class ALMShiftState:
    """Penalty and state multiplier, mutated by the driver between stages.

    The stage objective reads them at every evaluation.
    """

    sigma: float
    state_multiplier: NDArray


def _shifted_projection(
    y: NDArray,
    constraint: StateConstraint,
    shift: ALMShiftState,
) -> tuple[NDArray, NDArray, NDArray]:
    """Return ``q = y + lam/sigma``, ``P_C(q)`` and ``q - P_C(q)``."""
    q = as_vector(y) + shift.state_multiplier / shift.sigma
    z = np.clip(q, constraint.lower_bound, constraint.upper_bound)
    return q, z, q - z


def make_subproblem_objective(
    base: Objective,
    constraint: StateConstraint,
    shift: ALMShiftState,
    weights: NDArray,
    *,
    num_control_dof: int,
) -> Objective:
    """Return ``base`` plus the eliminated state-box term of the stage.

    A constant ``base`` Hessian is evaluated once and cached.  The Hessian
    preconditioner exists only for a block-diagonal ``base`` with both lumps,
    and returns ``None`` where a lump is not positive.
    """
    weights = as_vector(weights)
    n_y = constraint.num_state_dof
    n_u = int(num_control_dof)
    base_is_constant = bool(getattr(base, "is_obj_hess_const", False))
    unconstrained = (
        np.isneginf(constraint.lower_bound)
        & np.isposinf(constraint.upper_bound)
    )
    projection_hessian_is_constant = bool(
        np.all(constraint.equality_mask | unconstrained)
    )

    def cached(callback):
        if not base_is_constant:
            return callback
        value: Any = None

        def evaluate(y: NDArray, u: NDArray):
            nonlocal value
            if value is None:
                value = callback(y, u)
            return value

        return evaluate

    base_yy = cached(base.obj_hess_state_state)
    base_yu = cached(base.obj_hess_state_control)
    base_uu = cached(base.obj_hess_control_control)

    def augmented_diagonal(y: NDArray) -> NDArray:
        _, _, distance = _shifted_projection(y, constraint, shift)
        active = (distance != 0.0) | constraint.equality_mask
        return shift.sigma * weights * active

    def obj(y: NDArray, u: NDArray) -> float:
        _, _, distance = _shifted_projection(y, constraint, shift)
        distance_sq = float(np.sum(weights * distance * distance))
        multiplier_sq = float(
            np.sum(weights * shift.state_multiplier**2)
        )
        return (
            float(base.obj(y, u))
            + 0.5 * shift.sigma * distance_sq
            - 0.5 * multiplier_sq / shift.sigma
        )

    def obj_grad_state(y: NDArray, u: NDArray) -> NDArray:
        _, _, distance = _shifted_projection(y, constraint, shift)
        return (
            as_vector(base.obj_grad_state(y, u))
            + shift.sigma * weights * distance
        )

    def obj_hess_state_state(y: NDArray, u: NDArray):
        return (
            sp.csr_matrix(base_yy(y, u))
            + sp.diags(augmented_diagonal(y), format="csr")
        ).tocsr()

    base_state_lump = getattr(base, "obj_hess_state_state_lump", None)
    base_control_lump = getattr(
        base, "obj_hess_control_control_lump", None
    )
    if base_state_lump is not None:
        base_state_lump = cached(base_state_lump)

        def obj_hess_state_state_lump(
            y: NDArray, u: NDArray
        ) -> NDArray:
            return (
                as_vector(base_state_lump(y, u))
                + augmented_diagonal(y)
            )
    else:
        obj_hess_state_state_lump = None

    if base_control_lump is not None:
        base_control_lump = cached(base_control_lump)

        def obj_hess_control_control_lump(
            y: NDArray, u: NDArray
        ) -> NDArray:
            return as_vector(base_control_lump(y, u))
    else:
        obj_hess_control_control_lump = None

    obj_hess_precond = None
    if (
        bool(getattr(base, "is_obj_hess_block_diagonal", False))
        and obj_hess_state_state_lump is not None
        and obj_hess_control_control_lump is not None
    ):
        def obj_hess_precond(y: NDArray, u: NDArray):
            state_lump = obj_hess_state_state_lump(y, u)
            control_lump = obj_hess_control_control_lump(y, u)
            if np.any(state_lump <= 0.0) or np.any(control_lump <= 0.0):
                return None
            inv_state = 1.0 / state_lump
            inv_control = 1.0 / control_lump

            def solve(residual: NDArray) -> NDArray:
                residual = np.asarray(residual, dtype=np.float64).reshape(-1)
                return np.concatenate(
                    [
                        residual[:n_y] * inv_state,
                        residual[n_y:n_y + n_u] * inv_control,
                    ]
                )

            return solve

    return Objective(
        obj=obj,
        obj_grad_state=obj_grad_state,
        obj_grad_control=base.obj_grad_control,
        obj_hess_state_state=obj_hess_state_state,
        obj_hess_control_control=base_uu,
        obj_hess_state_control=base_yu,
        # A finite inequality bound makes the projection active set y-dependent.
        is_obj_hess_const=(
            base_is_constant and projection_hessian_is_constant
        ),
        is_obj_hess_block_diagonal=bool(
            getattr(base, "is_obj_hess_block_diagonal", False)
        ),
        obj_hess_precond=obj_hess_precond,
        obj_hess_control_control_lump=obj_hess_control_control_lump,
        obj_hess_state_state_lump=obj_hess_state_state_lump,
    )


def make_inner_solver(
    name: str,
    problem: OCProblem,
    iter_init: Any,
    *,
    stage_index: int,
    opts: Mapping[str, Any] | None = None,
    callbacks: Any = (),
):
    """Build the backend ``name`` for stage ``stage_index`` of an ALM solve.

    ALM sets ``iter_init``, ``clip_control=False`` (SSN, ADMM),
    ``subproblem_solver="cg"`` for ``"admm_cg"`` and ``init_state_solve=False``
    after the first stage of a nonlinear SSN or Uzawa backend.  ``opts``
    override the other defaults: quiet output, ``schur_factor_form="shifted"``
    for SSN, and ``"gd"`` with ``"bb1"`` steps for ADMM.  The backend gets the
    driver's ``callbacks``.
    """
    options = dict(opts or {})
    options["callbacks"] = callbacks

    if name in ("ssn_linear", "ssn_nonlinear"):
        kwargs: dict[str, Any] = {"verbose": False, "schur_factor_form": "shifted",}
        kwargs.update(options)
        kwargs.update(iter_init=iter_init, clip_control=False)
        if name == "ssn_linear":
            from ..ssn.solver import SSNLinear

            return SSNLinear(problem, **kwargs)

        from ..ssn_nonlinear import SSNNonlinear

        if stage_index > 0:
            kwargs["init_state_solve"] = False
        return SSNNonlinear(problem, **kwargs)

    if name in ("inuzawa_linear", "inuzawa_nonlinear"):
        kwargs = {"verbose": False}
        kwargs.update(options)
        kwargs["iter_init"] = iter_init
        if name == "inuzawa_linear":
            from ..inuzawa import InexactUzawaLinear

            return InexactUzawaLinear(problem, **kwargs)

        from ..inuzawa_nonlinear import InexactUzawaNonlinear

        if stage_index > 0:
            kwargs["init_state_solve"] = False
        return InexactUzawaNonlinear(problem, **kwargs)

    if name in ("admm", "admm_cg"):
        from ..admm import ADMMLinear

        kwargs = {"verbose": False, "inner_verbose": False}
        kwargs.update(options)
        if name == "admm_cg":
            kwargs["subproblem_solver"] = "cg"
        else:
            kwargs.setdefault("subproblem_solver", "gd")
            if str(kwargs["subproblem_solver"]).lower() == "gd":
                inner_opts = dict(
                    kwargs.get("subproblem_solver_opts") or {}
                )
                inner_opts.setdefault("stepsize_rule", "bb1")
                kwargs["subproblem_solver_opts"] = inner_opts
        kwargs.update(iter_init=iter_init, clip_control=False)
        return ADMMLinear(problem, **kwargs)

    if name == "cp":
        from ..cp import CPLinear

        kwargs = {"verbose": False}
        kwargs.update(options)
        kwargs["iter_init"] = iter_init
        return CPLinear(problem, **kwargs)

    raise ValueError(f"unsupported subproblem solver {name!r}.")
