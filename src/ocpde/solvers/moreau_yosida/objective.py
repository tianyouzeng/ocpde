"""Moreau--Yosida penalized objective for state-constrained OCPs.

For the state box ``y_lb <= y <= y_ub`` (entries may be ±inf), strictly
positive diagonal weights ``m`` and ``eps > 0``, the penalty is

    phi_eps(y) = 1/(2 eps) sum_i m_i [ v_plus_i(y)^2 + v_minus_i(y)^2 ],
    v_plus  = max(0, y - y_ub)   on finite-upper DOFs (else 0),
    v_minus = min(0, y - y_lb)   on finite-lower DOFs (else 0),

computed with boolean masks, never ±inf arithmetic.  Its gradient and
generalized Hessian are

    grad phi_eps(y) = eps^{-1} m ⊙ (v_plus + v_minus),
    D_eps(y)        = eps^{-1} diag(m ⊙ chi(y)),
    chi(y) = chi_{y > y_ub} ∨ chi_{y < y_lb} ∨ chi_eq,

with strict inequalities on finite bounds.  A coincident bound
``lb_i = ub_i`` (the equality mask ``chi_eq``) is always active: its penalty
is the smooth quadratic ``m_i/(2 eps)(y_i - b_i)^2`` with second derivative
``m_i/eps`` everywhere.  For ``lb_i < ub_i`` a DOF exactly at a bound is
inactive, a valid generalized derivative at the kink.

The weights must be diagonal: under an off-diagonal Gram the nodal penalty is
not ``C^1`` and the single-mask Hessian would carry spurious upper/lower cross
terms.

Only ``obj``, ``obj_grad_state``, ``obj_hess_state_state`` and its lump carry
the penalty; the other callables delegate to the base objective, and
``is_obj_hess_const`` is ``False``.  ``obj_hess_precond`` is rebuilt from the
penalized lumps, and only for a block-diagonal base with both lumps.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ...problems.constraint.state import StateConstraint
from ...problems.objective.base import Objective
from ...utils.vector import as_vector

from typing import Optional, Union
from numpy.typing import NDArray


__all__ = ["MYObjective"]


class MYObjective(Objective):
    '''Moreau--Yosida penalized objective ``J(y, u) + phi_eps(y)``.

    Wraps ``base_obj`` as an :class:`Objective` with the penalty in
    the value, the state gradient and the state Hessian and its lump.  The
    diagnostic methods evaluate the box violation, the active sets and the
    multiplier estimates at a state.

    Parameters
    ----------
    base_obj : Objective
        Objective ``J``.
    state_constraint : StateConstraint
        State box absorbed into the penalty.
    epsilon : float
        Penalty parameter ``eps > 0``.
    penalty_weights : "state_lump" | NDArray
        Finite, strictly positive weights ``m`` of length ``num_state_dof``;
        ``"state_lump"`` reads ``pde.state_lump_diag``.  The space-time facade
        tiles the spatial lump without a time-step weight, so a space-time
        ``L^2`` or terminal-time penalty needs an explicit vector.
    pde : PDELinear | PDENonlinear, optional
        Source of ``state_lump_diag`` for ``"state_lump"``, and of
        ``num_control_dof`` / ``control_block_sizes`` when ``base_obj`` lacks
        them.
    '''

    def __init__(
        self,
        base_obj: Objective,
        state_constraint: StateConstraint,
        epsilon: float,
        penalty_weights: Union[str, NDArray] = "state_lump",
        pde=None,
    ):
        if not isinstance(state_constraint, StateConstraint):
            raise TypeError(
                "state_constraint must be a StateConstraint; got "
                f"{type(state_constraint).__name__}."
            )
        eps = float(epsilon)
        if not np.isfinite(eps) or eps <= 0.0:
            raise ValueError(
                f"epsilon must be a finite positive number; got {epsilon!r}.")

        # ---- penalty weights ---------------------------------------------
        if isinstance(penalty_weights, str):
            if penalty_weights != "state_lump":
                raise ValueError(
                    "penalty_weights must be 'state_lump' or a positive "
                    f"vector; got {penalty_weights!r}."
                )
            if pde is None:
                raise ValueError(
                    "penalty_weights='state_lump' requires the pde argument."
                )
            weights = as_vector(pde.state_lump_diag).astype(
                np.float64, copy=True)
        else:
            weights = as_vector(penalty_weights).astype(np.float64, copy=True)
        N_y = state_constraint.num_state_dof
        if weights.shape[0] != N_y:
            raise ValueError(
                f"penalty_weights must have length num_state_dof={N_y}; "
                f"got {weights.shape[0]}."
            )
        if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
            raise ValueError(
                "penalty_weights must be finite and strictly positive; "
                "constrain a subregion with ±inf bounds, not zero weights."
            )

        self.base_obj = base_obj
        self.state_constraint = state_constraint
        self.epsilon = eps
        self.penalty_weight_diag = weights
        inv_eps = 1.0 / eps
        sc = state_constraint
        has_lower = sc.has_lower
        has_upper = sc.has_upper
        eq_mask = sc.equality_mask
        lb = sc.lower_bound
        ub = sc.upper_bound

        # ---- metadata read by the problem's layout cross-checks ----------
        self.num_state_dof = int(
            getattr(base_obj, "num_state_dof", None) or N_y)
        if self.num_state_dof != N_y:
            raise ValueError(
                f"base objective num_state_dof {self.num_state_dof} does not "
                f"match the state constraint's {N_y}."
            )
        num_control = getattr(base_obj, "num_control_dof", None)
        if num_control is None and pde is not None:
            num_control = getattr(pde, "num_control_dof", None)
        if num_control is not None:
            self.num_control_dof = int(num_control)
        block_sizes = getattr(base_obj, "control_block_sizes", None)
        if block_sizes is None and pde is not None:
            block_sizes = getattr(pde, "control_block_sizes", None)
        if block_sizes is not None:
            self.control_block_sizes = tuple(block_sizes)

        # ---- penalty (masks; see module docstring) -----------------------
        def _check_y(y: NDArray) -> NDArray:
            y_vec = as_vector(y)
            if y_vec.shape[0] != N_y:
                raise ValueError(
                    f"state length {y_vec.shape[0]} must equal num_state_dof "
                    f"{N_y}."
                )
            return y_vec

        def _hess_mask(y_vec: NDArray) -> NDArray:
            return ((has_upper & (y_vec > ub))
                    | (has_lower & (y_vec < lb))
                    | eq_mask)

        def _penalty_value(y_vec: NDArray) -> float:
            v_minus, v_plus = sc.violation(y_vec)
            return 0.5 * inv_eps * float(
                np.sum(weights * (v_plus * v_plus + v_minus * v_minus)))

        def _penalty_grad(y_vec: NDArray) -> NDArray:
            v_minus, v_plus = sc.violation(y_vec)
            return inv_eps * weights * (v_plus + v_minus)

        def _penalty_hess_diag(y_vec: NDArray) -> NDArray:
            return inv_eps * weights * _hess_mask(y_vec).astype(np.float64)

        self._check_y = _check_y
        self._hess_mask = _hess_mask
        self._penalty_value = _penalty_value
        self._penalty_grad = _penalty_grad
        self._penalty_hess_diag = _penalty_hess_diag

        # ---- constant-base caching ---------------------------------------
        # A constant base Hessian is evaluated once, lazily.  Nothing is
        # cached by ``y``: callers may mutate their arrays in place.
        const_base = bool(getattr(base_obj, "is_obj_hess_const", False))
        self._base_blocks_cache: Optional[tuple] = None
        self._base_state_lump_cache: Optional[NDArray] = None
        self._base_control_lump_cache: Optional[NDArray] = None

        def _base_blocks(y, u):
            if const_base:
                if self._base_blocks_cache is None:
                    self._base_blocks_cache = (
                        sp.csr_matrix(base_obj.obj_hess_state_state(y, u)),
                        base_obj.obj_hess_state_control(y, u),
                        base_obj.obj_hess_control_control(y, u),
                    )
                return self._base_blocks_cache
            return (
                base_obj.obj_hess_state_state(y, u),
                base_obj.obj_hess_state_control(y, u),
                base_obj.obj_hess_control_control(y, u),
            )

        base_state_lump_fn = base_obj.obj_hess_state_state_lump
        base_control_lump_fn = base_obj.obj_hess_control_control_lump

        def _base_state_lump(y, u) -> NDArray:
            if const_base:
                if self._base_state_lump_cache is None:
                    self._base_state_lump_cache = as_vector(
                        base_state_lump_fn(y, u)).astype(np.float64, copy=True)
                return self._base_state_lump_cache
            return as_vector(base_state_lump_fn(y, u))

        def _base_control_lump(y, u) -> NDArray:
            if const_base:
                if self._base_control_lump_cache is None:
                    self._base_control_lump_cache = as_vector(
                        base_control_lump_fn(y, u)).astype(
                            np.float64, copy=True)
                return self._base_control_lump_cache
            return as_vector(base_control_lump_fn(y, u))

        # ---- Objective callables ------------------------------
        def obj(y, u) -> float:
            y_vec = _check_y(y)
            return float(base_obj.obj(y_vec, u)) + _penalty_value(y_vec)

        def obj_grad_state(y, u) -> NDArray:
            y_vec = _check_y(y)
            return (as_vector(base_obj.obj_grad_state(y_vec, u))
                    + _penalty_grad(y_vec))

        def obj_hess_state_state(y, u):
            y_vec = _check_y(y)
            base_yy = _base_blocks(y_vec, u)[0]
            return (sp.csr_matrix(base_yy)
                    + sp.diags(_penalty_hess_diag(y_vec))).tocsr()

        self.obj = obj
        self.obj_grad_state = obj_grad_state
        self.obj_grad_control = base_obj.obj_grad_control
        self.obj_hess_state_state = obj_hess_state_state
        self.obj_hess_state_control = lambda y, u: _base_blocks(y, u)[1]
        self.obj_hess_control_control = lambda y, u: _base_blocks(y, u)[2]
        self.is_obj_hess_const = False
        self.is_obj_hess_block_diagonal = bool(
            getattr(base_obj, "is_obj_hess_block_diagonal", False))

        if base_state_lump_fn is not None:
            self.obj_hess_state_state_lump = (
                lambda y, u: _base_state_lump(y, u)
                + _penalty_hess_diag(_check_y(y)))
        else:
            self.obj_hess_state_state_lump = None
        if base_control_lump_fn is not None:
            self.obj_hess_control_control_lump = _base_control_lump
        else:
            self.obj_hess_control_control_lump = None

        # ---- penalized block-diagonal Hessian preconditioner -------------
        # The base's own closure would miss the eps^{-1} term.
        n_u = getattr(self, "num_control_dof", None)
        if (self.is_obj_hess_block_diagonal
                and base_state_lump_fn is not None
                and base_control_lump_fn is not None
                and n_u is not None):

            def obj_hess_precond(y, u):
                y_vec = _check_y(y)
                s_lump = (_base_state_lump(y_vec, u)
                          + _penalty_hess_diag(y_vec))
                c_lump = _base_control_lump(y_vec, u)
                if np.any(s_lump <= 0.0) or np.any(c_lump <= 0.0):
                    # A zero base lump is legitimate (subdomain observation):
                    # decline, as for obj_hess_precond=None, rather than raise.
                    return None
                inv_s = 1.0 / s_lump
                inv_c = 1.0 / c_lump
                n_y = N_y

                def solve(r: NDArray) -> NDArray:
                    r_vec = as_vector(r)
                    if r_vec.shape[0] != n_y + n_u:
                        raise ValueError(
                            "objective Hessian residual must have length "
                            f"{n_y + n_u}; got {r_vec.shape[0]}.")
                    return np.concatenate(
                        [r_vec[:n_y] * inv_s, r_vec[n_y:] * inv_c])

                return solve

            self.obj_hess_precond = obj_hess_precond
        else:
            self.obj_hess_precond = None

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def penalty_value(self, y: NDArray) -> float:
        '''Return the penalty ``phi_eps(y)``.'''
        return self._penalty_value(self._check_y(y))

    def violation(self, y: NDArray) -> tuple[NDArray, NDArray]:
        '''Return the signed violations ``(v_minus, v_plus)`` of ``y``.'''
        return self.state_constraint.violation(self._check_y(y))

    def violation_linf(self, y: NDArray) -> float:
        '''Return the largest pointwise violation ``max(|v_minus|, |v_plus|)``.'''
        v_minus, v_plus = self.violation(y)
        return float(max(np.max(-v_minus, initial=0.0),
                         np.max(v_plus, initial=0.0)))

    def violation_wnorm(self, y: NDArray) -> float:
        '''Return the weighted violation ``sqrt(sum m (v_plus^2 + v_minus^2))``.'''
        v_minus, v_plus = self.violation(y)
        w = self.penalty_weight_diag
        return float(np.sqrt(max(
            np.sum(w * (v_plus * v_plus + v_minus * v_minus)), 0.0)))

    def active_sets(self, y: NDArray) -> tuple[NDArray, NDArray, NDArray]:
        '''Return the strictly violated and the coincident-bound DOF indices.

        The tuple is ``(idx_lower, idx_upper, idx_eq)``.
        '''
        idx_lower, idx_upper = self.state_constraint.active_sets(
            self._check_y(y))
        idx_eq = np.where(self.state_constraint.equality_mask)[0]
        return idx_lower, idx_upper, idx_eq

    def multiplier_upper(self, y: NDArray) -> NDArray:
        '''Return the upper-bound multiplier estimate ``eps^{-1} v_plus >= 0``.'''
        _, v_plus = self.violation(y)
        return v_plus / self.epsilon

    def multiplier_lower(self, y: NDArray) -> NDArray:
        '''Return the lower-bound multiplier estimate ``-eps^{-1} v_minus >= 0``.'''
        v_minus, _ = self.violation(y)
        return -v_minus / self.epsilon

    def multiplier_covector(self, y: NDArray) -> NDArray:
        '''Return the multiplier covector ``eps^{-1} m ⊙ (v_plus + v_minus)``.

        It is the penalty gradient and enters ``r_y`` with a plus sign.
        '''
        return self._penalty_grad(self._check_y(y))
