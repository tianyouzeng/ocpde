import numpy as np
import scipy.sparse as sp

from dataclasses import dataclass
from collections.abc import Sequence
from typing import Optional
from numpy.typing import NDArray

from .base import Objective
from ...utils.vector import as_vector
from ...utils.typing import SparseMatrix


@dataclass
class StateQuadTerm:
    '''
    Single quadratic term over the state:
        (weight / 2) * (y - target_vec)^T mass_mat (y - target_vec).
    `mass_lump_diag` is an optional precomputed lumped diagonal of `mass_mat`;
    when omitted, it is approximated by row-summing `mass_mat`.
    '''
    weight: float
    mass_mat: SparseMatrix
    target_vec: NDArray
    mass_lump_diag: Optional[NDArray] = None


@dataclass
class ControlQuadTerm:
    '''
    Single quadratic term over one control block:
        (weight / 2) * u_k^T mass_mat u_k.
    Lives on a single control-block DOF space (size n_{c,k}).
    '''
    weight: float
    mass_mat: SparseMatrix
    mass_lump_diag: Optional[NDArray] = None


def _resolve_lump(mass_mat: SparseMatrix, lump: Optional[NDArray], size: int) -> NDArray:
    if lump is None:
        lump_vec = np.asarray(mass_mat.sum(axis=1)).reshape(-1)
    else:
        lump_vec = as_vector(lump)
    if lump_vec.shape[0] != size:
        raise ValueError(
            f"mass_lump_diag length {lump_vec.shape[0]} does not match mass_mat "
            f"dimension {size}."
        )
    return lump_vec


class QuadObjective(Objective):
    '''
    Additively composed discretized quadratic objective:

        J(y, u) = sum_i  (lambda_i / 2) (y - yd_i)^T M_state_i (y - yd_i)
                + sum_k  (alpha_k  / 2) u_k^T M_ctrl_k u_k

    where the state terms share the same state-DOF space and each control
    term lives on its own control-block DOF space.  Cross-Hessians J_yu are
    zero, so `is_obj_hess_block_diagonal=True`.

    Parameters
    ----------
    state_terms : sequence[StateQuadTerm]
        At least one state-tracking term.  All terms must share the same
        state DOF dimension.
    control_terms : sequence[ControlQuadTerm]
        One quadratic term per control block (matches the order of
        `pde.control_ops`).
    '''

    def __init__(
        self,
        state_terms: Sequence[StateQuadTerm],
        control_terms: Sequence[ControlQuadTerm],
    ):
        state_terms = list(state_terms)
        control_terms = list(control_terms)
        if len(state_terms) == 0:
            raise ValueError("QuadObjective requires at least one state term.")
        if len(control_terms) == 0:
            raise ValueError("QuadObjective requires at least one control term.")

        # ---------------- state-side aggregation ----------------
        n_state = int(state_terms[0].mass_mat.shape[0])
        for i, term in enumerate(state_terms):
            if term.mass_mat.shape != (n_state, n_state):
                raise ValueError(
                    f"state_terms[{i}].mass_mat must have shape "
                    f"({n_state}, {n_state}); got {term.mass_mat.shape}."
                )
            tv = as_vector(term.target_vec)
            if tv.shape[0] != n_state:
                raise ValueError(
                    f"state_terms[{i}].target_vec length must equal {n_state}."
                )

        # Aggregate state mass and weighted target.
        agg_state_mass = sp.csr_array((n_state, n_state))
        weighted_target = np.zeros(n_state, dtype=np.float64)
        agg_state_lump = np.zeros(n_state, dtype=np.float64)
        for term in state_terms:
            lam = float(term.weight)
            agg_state_mass = agg_state_mass + lam * sp.csr_array(term.mass_mat)
            tv = as_vector(term.target_vec)
            weighted_target = weighted_target + lam * np.asarray(term.mass_mat @ tv).reshape(-1)
            lump_vec = _resolve_lump(term.mass_mat, term.mass_lump_diag, n_state)
            agg_state_lump = agg_state_lump + lam * lump_vec
        agg_state_mass = agg_state_mass.tocsr()

        # Constant offset 1/2 sum_i lambda_i yd_i^T M_i yd_i (used by obj()).
        target_offset = 0.0
        for term in state_terms:
            tv = as_vector(term.target_vec)
            target_offset += 0.5 * float(term.weight) * float(tv @ (term.mass_mat @ tv))

        # ---------------- control-side aggregation ----------------
        block_sizes: list[int] = []
        block_mass: list[SparseMatrix] = []
        block_lump: list[NDArray] = []
        for k, term in enumerate(control_terms):
            n_c_k = int(term.mass_mat.shape[0])
            if term.mass_mat.shape != (n_c_k, n_c_k):
                raise ValueError(
                    f"control_terms[{k}].mass_mat must be square; "
                    f"got {term.mass_mat.shape}."
                )
            block_sizes.append(n_c_k)
            alpha = float(term.weight)
            block_mass.append(alpha * sp.csr_array(term.mass_mat))
            lump_vec = _resolve_lump(term.mass_mat, term.mass_lump_diag, n_c_k)
            block_lump.append(alpha * lump_vec)

        if len(block_mass) == 1:
            agg_control_mass = sp.csr_array(block_mass[0])
        else:
            agg_control_mass = sp.block_diag(block_mass, format="csr")
        agg_control_lump = np.concatenate(block_lump)
        n_ctrl_total = int(sum(block_sizes))
        zero_yu = sp.csr_array((n_state, n_ctrl_total))

        # Snapshot for diagnostic / external use.
        self.state_terms: tuple[StateQuadTerm, ...] = tuple(state_terms)
        self.control_terms: tuple[ControlQuadTerm, ...] = tuple(control_terms)
        self.num_state_dof = n_state
        self.control_block_sizes: tuple[int, ...] = tuple(block_sizes)
        self.num_control_dof = n_ctrl_total
        self.aggregate_state_mass = agg_state_mass
        self.aggregate_control_mass = agg_control_mass
        self.aggregate_state_lump = agg_state_lump
        self.aggregate_control_lump = agg_control_lump
        self.weighted_target = weighted_target
        self.target_offset = target_offset

        # ---------------- callable objective interface ----------------
        def _state_vec(y: NDArray) -> NDArray:
            y_vec = as_vector(y)
            if y_vec.shape[0] != n_state:
                raise ValueError("state length must match num_state_dof.")
            return y_vec

        def _control_vec(u: NDArray) -> NDArray:
            u_vec = as_vector(u)
            if u_vec.shape[0] != n_ctrl_total:
                raise ValueError("control length must match num_control_dof.")
            return u_vec

        def obj(y: NDArray, u: NDArray) -> float:
            y_vec = _state_vec(y)
            u_vec = _control_vec(u)
            state_quad = 0.5 * float(y_vec @ (agg_state_mass @ y_vec))
            state_lin = float(y_vec @ weighted_target)
            ctrl_quad = 0.5 * float(u_vec @ (agg_control_mass @ u_vec))
            return state_quad - state_lin + target_offset + ctrl_quad

        def obj_grad_state(y: NDArray, u: NDArray) -> NDArray:
            _ = u
            y_vec = _state_vec(y)
            return np.asarray(agg_state_mass @ y_vec).reshape(-1) - weighted_target

        def obj_grad_control(y: NDArray, u: NDArray) -> NDArray:
            _ = y
            u_vec = _control_vec(u)
            return np.asarray(agg_control_mass @ u_vec).reshape(-1)

        def obj_hess_precond(y: NDArray, u: NDArray):
            _ = y, u
            inv_state = 1.0 / agg_state_lump
            inv_ctrl = 1.0 / agg_control_lump

            def solve(r: NDArray) -> NDArray:
                r_vec = as_vector(r)
                if r_vec.shape[0] != n_state + n_ctrl_total:
                    raise ValueError("objective Hessian residual has invalid length.")
                return np.concatenate(
                    [r_vec[:n_state] * inv_state, r_vec[n_state:] * inv_ctrl]
                )
            return solve

        self.obj = obj
        self.obj_grad_state = obj_grad_state
        self.obj_grad_control = obj_grad_control
        self.obj_hess_state_state = lambda y, u: agg_state_mass
        self.obj_hess_control_control = lambda y, u: agg_control_mass
        self.obj_hess_state_control = lambda y, u: zero_yu
        self.is_obj_hess_const = True
        self.is_obj_hess_block_diagonal = True
        self.obj_hess_precond = obj_hess_precond
        self.obj_hess_state_state_lump = lambda y, u: agg_state_lump.copy()
        self.obj_hess_control_control_lump = lambda y, u: agg_control_lump.copy()

