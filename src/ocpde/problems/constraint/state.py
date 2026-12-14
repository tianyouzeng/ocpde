"""Pointwise box constraint on the discrete state, ``y_lb <= y <= y_ub``.

Entries of either bound may be ``-inf`` / ``+inf`` to express one-sided or
locally absent constraints; constraining only a subregion is expressed through
±inf bounds (never through zero penalty weights).  Coincident finite bounds
``lb_i == ub_i`` are allowed and mark a penalized state-pinning
(equality) DOF: the Moreau--Yosida penalty of such a DOF is the full quadratic
``m_i/(2 eps) (y_i - b_i)^2`` -- smooth, with curvature ``m_i/eps`` everywhere
-- so the generalized-Hessian mask must treat it as *always active*
(:attr:`equality_mask`; see the Moreau--Yosida objective).  All violation /
active-set helpers use boolean-mask arithmetic, never arithmetic with ±inf
(which would produce ``inf * 0 = NaN``).
"""

import numpy as np

from .base import Constraint
from ...utils.vector import as_vector

from numpy.typing import NDArray


class StateConstraint(Constraint):
    '''
    Pointwise box constraint on the discrete state vector.

    Parameters
    ----------
    lower_bound, upper_bound : NDArray
        Bound vectors of equal length ``N_y`` (the state-DOF dimension).
        Entries may be ``-inf`` (no lower bound) / ``+inf`` (no upper bound);
        ``NaN`` entries and wrong-signed infinities (``+inf`` in the lower
        bound, ``-inf`` in the upper bound: infeasible, not absent) are
        rejected.  Must satisfy ``lower_bound <= upper_bound`` entrywise
        (equality allowed: a penalized state-pinning DOF), and at least one
        entry of one bound must be finite.
    '''

    def __init__(self, lower_bound: NDArray, upper_bound: NDArray):
        lb = as_vector(lower_bound).astype(np.float64, copy=True)
        ub = as_vector(upper_bound).astype(np.float64, copy=True)
        if lb.shape[0] != ub.shape[0]:
            raise ValueError(
                f"lower_bound has length {lb.shape[0]} but upper_bound has "
                f"length {ub.shape[0]}; they must match."
            )
        if lb.shape[0] == 0:
            raise ValueError("StateConstraint bounds must be non-empty.")
        if np.any(np.isnan(lb)) or np.any(np.isnan(ub)):
            raise ValueError("StateConstraint bounds must not contain NaN.")
        # Wrong-signed infinities would pass lb <= ub (paired with an equal
        # infinity) and drop out of both finite masks: infeasible, not absent.
        if np.any(np.isposinf(lb)):
            raise ValueError(
                "lower_bound entries must be < +inf; use -inf for no lower "
                "bound."
            )
        if np.any(np.isneginf(ub)):
            raise ValueError(
                "upper_bound entries must be > -inf; use +inf for no upper "
                "bound."
            )
        if np.any(lb > ub):
            raise ValueError(
                "lower_bound must be <= upper_bound entrywise "
                "(equality allowed; use -inf/+inf for absent bounds)."
            )
        has_lower = np.isfinite(lb)
        has_upper = np.isfinite(ub)
        if not (np.any(has_lower) or np.any(has_upper)):
            raise ValueError(
                "StateConstraint requires at least one finite bound entry."
            )
        self.lower_bound: NDArray = lb
        self.upper_bound: NDArray = ub
        self.has_lower: NDArray = has_lower
        self.has_upper: NDArray = has_upper
        self.equality_mask: NDArray = has_lower & has_upper & (lb == ub)

    @property
    def num_state_dof(self) -> int:
        return int(self.lower_bound.shape[0])

    # ------------------------------------------------------------------
    # Helpers (mask arithmetic; no ±inf arithmetic)
    # ------------------------------------------------------------------
    def _check_state(self, y: NDArray) -> NDArray:
        y_vec = as_vector(y)
        if y_vec.shape[0] != self.num_state_dof:
            raise ValueError(
                f"state length {y_vec.shape[0]} must equal num_state_dof "
                f"{self.num_state_dof}."
            )
        return y_vec

    def violation(self, y: NDArray) -> tuple[NDArray, NDArray]:
        '''Signed bound violations ``(v_minus, v_plus)``.

        ``v_minus = min(0, y - lb) <= 0`` on finite-lower DOFs (else 0) and
        ``v_plus = max(0, y - ub) >= 0`` on finite-upper DOFs (else 0); both
        full-length vectors.
        '''
        y_vec = self._check_state(y)
        v_minus = np.zeros(self.num_state_dof, dtype=np.float64)
        v_plus = np.zeros(self.num_state_dof, dtype=np.float64)
        hl = self.has_lower
        hu = self.has_upper
        v_minus[hl] = np.minimum(y_vec[hl] - self.lower_bound[hl], 0.0)
        v_plus[hu] = np.maximum(y_vec[hu] - self.upper_bound[hu], 0.0)
        return v_minus, v_plus

    def active_sets(self, y: NDArray) -> tuple[NDArray, NDArray]:
        '''Strict-inequality active index sets ``(idx_lower, idx_upper)``.

        ``idx_lower = {i : lb_i finite, y_i < lb_i}``,
        ``idx_upper = {i : ub_i finite, y_i > ub_i}``.  A DOF exactly at a
        genuine (non-coincident) bound is *inactive* -- a valid generalized
        derivative at the kink; coincident-bound DOFs are handled separately
        through :attr:`equality_mask`.
        '''
        y_vec = self._check_state(y)
        idx_lower = np.where(self.has_lower & (y_vec < self.lower_bound))[0]
        idx_upper = np.where(self.has_upper & (y_vec > self.upper_bound))[0]
        return idx_lower, idx_upper
