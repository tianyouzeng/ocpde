"""Five-block KKT stopping criterion for state-constrained OCPs.

Measures how well an iterate ``(y, u, p)`` and a candidate state multiplier
``mu`` satisfy the KKT system of

    min J(y, u)   s.t.   E(y, u) = 0,   u in [a, b],   y_lb <= y <= y_ub,

with ``J_y + E_y^T p + mu = 0`` (``mu > 0`` at upper-active DOFs).  The
multiplier is in general a measure, so every ``mu``-dependent quantity is a TV
mass or a pairing against a continuous function, never a density.  Each block
passes ``||r_i|| <= max(rtol * Ref_i, atol)``, the complementarity block at
``comp_rtol`` (default ``sqrt(rtol)``)::

    r_y    = J_y + E_y^T p + mu                  dual ||.||_{M_s^{-1}}
    r_p    = E(y, u)                             dual ||.||_{M_s^{-1}}
    r_c    = u - clip(u + mu_c/c)                primal ||.||_{M_c}
    r_feas = ||v_plus + v_minus||_W              Ref_feas = ||y||_W
    r_comp = sqrt(<|mu|, dist(y)> + ||y||_inf * m_orphan)

``r_y``, ``r_p``, ``r_c`` and their references are those of
:func:`~.kkt_hilbert.make_kkt_criterion`, with the references read off the
blocks without ``mu``: the dual norm of a measure-type multiplier diverges
under mesh refinement and would loosen ``Ref_y``.  ``dist_i`` is the distance
of ``y_i`` to the bound the sign of ``mu_i`` points at, and ``m_orphan`` the
mass whose sign points at an infinite bound, charged the surrogate distance
``||y||_inf`` so that a wholly dual-infeasible ``mu`` scores exactly 1.  The
pairing is second order in the primal-dual error, hence the square root, and
``Ref_comp = sqrt(||mu||_TV * ||y||_inf)``.

``multiplier_covector=None`` recovers ``mu = -(J_y + E_y^T p)``, which zeroes
``r_y`` and depends on no penalty parameter.  The recovered ``mu`` does not
vanish off the active set, so ``Ref_comp`` then replaces ``||mu||_TV`` by the
majorant ``||J_y||_TV + ||E_y^T p||_TV``, or, under ``"linear"`` with a
constant objective Hessian, by ``||J_y(0,0)||_TV + ||A y||_TV + ||B u||_TV +
||K^T p||_TV`` with ``A y``, ``B u`` the affine parts of ``J_y``.  The
recovery cannot see correctly signed stationarity error on the active set,
which is a valid multiplier there.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Union

import numpy as np
from numpy.typing import NDArray

from ocpde.linalg.fem_hilbert_translater import FEMSpaceHilbertOp
from ocpde.utils.stopping import is_converged, relative_quantity
from ocpde.utils.vector import as_vector

from .kkt_hilbert import make_kkt_criterion


__all__ = ["StateBoxKKTCriterion", "StateKKTResult"]


def _tv(g: NDArray) -> float:
    """Return the total-variation mass ``sum_i |g_i|`` of a covector."""
    return float(np.sum(np.abs(g)))


@dataclass
class StateKKTResult:
    """Outcome of one :meth:`StateBoxKKTCriterion.evaluate` call.

    ``relative_residual`` is the largest block quotient ``||r_i|| / Ref_i``,
    the plain norm where ``Ref_i = 0``.
    """

    converged: bool
    relative_residual: float
    metrics: dict[str, float] = field(default_factory=dict)


class StateBoxKKTCriterion:
    """Five-block KKT test for a state-constrained problem.

    :meth:`evaluate` returns a :class:`StateKKTResult`, converged iff all five
    blocks of the module docstring pass.

    Parameters
    ----------
    problem : OCProblem
        Problem with a state box and a linear or nonlinear PDE; a control box
        enters through ``r_c``.
    penalty_weights : NDArray
        Strictly positive diagonal state metric ``W`` of ``r_feas``
        (tau-weighted for space-time problems).
    kkt_residual_mode : {"hilbert", "native", "linear"}
        Reference set of ``r_y``, ``r_p``, ``r_c`` and of the recovered
        ``Ref_comp`` majorant.  ``"native"`` maps to ``"hilbert"``, since no
        per-DOF test suits a measure-valued multiplier; ``"linear"`` needs a
        linear PDE.
    inner_product : {"mass", "euclidean"} | FEMSpaceHilbertOp
        Control inner product of ``r_c``.
    complementarity_scale : float
        Step ``c`` of ``r_c = u - clip(u + mu_c/c)``.
    comp_rtol : float, optional
        Relative tolerance of ``r_comp``; ``None`` uses ``sqrt(rtol)`` of each
        :meth:`evaluate` call.
    """

    def __init__(
        self,
        problem: Any,
        penalty_weights: NDArray,
        kkt_residual_mode: str = "hilbert",
        inner_product: Union[str, FEMSpaceHilbertOp] = "mass",
        complementarity_scale: float = 1.0,
        comp_rtol: Optional[float] = None,
    ) -> None:
        constraint = getattr(problem, "state_constraint", None)
        if constraint is None:
            raise ValueError(
                "StateBoxKKTCriterion requires problem.state_constraint to be "
                "set."
            )
        weights = as_vector(penalty_weights).astype(np.float64, copy=True)
        if weights.shape[0] != constraint.num_state_dof:
            raise ValueError(
                f"penalty_weights length {weights.shape[0]} must equal the "
                f"constraint's num_state_dof {constraint.num_state_dof}."
            )
        if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
            raise ValueError(
                "penalty_weights must be finite and strictly positive."
            )
        if comp_rtol is not None and not (
            np.isfinite(comp_rtol) and comp_rtol > 0.0
        ):
            raise ValueError(
                f"comp_rtol must be a positive float or None; got {comp_rtol!r}."
            )
        self.problem = problem
        self.state_constraint = constraint
        self.penalty_weights = weights
        self.comp_rtol = None if comp_rtol is None else float(comp_rtol)
        mode = "hilbert" if kkt_residual_mode == "native" else kkt_residual_mode
        self._smooth = make_kkt_criterion(
            mode, problem, inner_product, complementarity_scale
        )
        # Under "linear" with a constant Hessian, Ref_comp splits J_y affinely.
        self._affine_grad = mode == "linear" and bool(
            getattr(problem.obj, "is_obj_hess_const", False)
        )
        if self._affine_grad:
            pde = problem.pde
            self._zeros_state = np.zeros(pde.num_state_dof, dtype=np.float64)
            self._zeros_control = np.zeros(
                pde.num_control_dof, dtype=np.float64
            )
            self._jy00 = as_vector(
                problem.obj.obj_grad_state(self._zeros_state, self._zeros_control)
            )
            self._jy00_tv = _tv(self._jy00)

    def _recovered_mass_scale(
        self, y: NDArray, u: NDArray, r_y: NDArray
    ) -> float:
        """Return the TV-mass majorant of the recovered ``mu`` in ``Ref_comp``.

        ``r_y`` is the adjoint block without ``mu``, so ``E_y^T p = r_y - J_y``
        costs no PDE work.
        """
        obj = self.problem.obj
        jy = as_vector(obj.obj_grad_state(y, u))
        scale = _tv(as_vector(r_y) - jy)
        if not self._affine_grad:
            return scale + _tv(jy)
        a_y = as_vector(obj.obj_grad_state(y, self._zeros_control)) - self._jy00
        b_u = as_vector(obj.obj_grad_state(self._zeros_state, u)) - self._jy00
        return scale + self._jy00_tv + _tv(a_y) + _tv(b_u)

    def evaluate(
        self,
        y: NDArray,
        u: NDArray,
        p: NDArray,
        multiplier_covector: Optional[NDArray],
        rtol: float,
        atol: float,
    ) -> StateKKTResult:
        """Evaluate the five blocks at ``(y, u, p)`` with candidate ``mu``.

        ``multiplier_covector=None`` recovers ``mu = -(J_y + E_y^T p)``.
        """
        y = as_vector(y)
        u = as_vector(u)
        p = as_vector(p)
        constraint = self.state_constraint
        smooth = self._smooth

        blocks = smooth.residual_blocks(y, u, p)
        # References from the blocks without mu: Ref_y must not gain ||mu||.
        ref_y, ref_p, ref_c = smooth._references(y, u, p, blocks)
        recovered = multiplier_covector is None
        mu = -blocks["r_y"] if recovered else as_vector(multiplier_covector)
        r_y = blocks["r_y"] + mu
        norm_y = smooth._state_dual_norm(r_y)
        norm_p = smooth._state_dual_norm(blocks["r_p"])
        norm_c = smooth._control_norm(blocks["r_c"])

        v_minus, v_plus = constraint.violation(y)
        w = self.penalty_weights
        norm_feas = float(np.sqrt(max(
            np.sum(w * (v_plus * v_plus + v_minus * v_minus)), 0.0)))
        ref_feas = float(np.sqrt(max(np.sum(w * y * y), 0.0)))

        # The masks keep the +-inf bound entries out of the arithmetic.
        has_lower = constraint.has_lower
        has_upper = constraint.has_upper
        mu_upper = np.maximum(mu[has_upper], 0.0)
        mu_lower = np.minimum(mu[has_lower], 0.0)
        y_sup = float(np.max(np.abs(y), initial=0.0))
        mass_tv = float(np.sum(np.abs(mu)))
        # Each sign part of mu_i is claimed by at most one mask.
        mass_paired = float(np.sum(mu_upper) - np.sum(mu_lower))
        mass_orphan = max(mass_tv - mass_paired, 0.0)
        norm_comp = float(np.sqrt(
            np.sum(mu_upper * np.abs(constraint.upper_bound[has_upper]
                                     - y[has_upper]))
            - np.sum(mu_lower * np.abs(y[has_lower]
                                       - constraint.lower_bound[has_lower]))
            # Mass pointing at an absent bound is charged distance ||y||_inf.
            + y_sup * mass_orphan
        ))
        ref_comp = float(np.sqrt((
            self._recovered_mass_scale(y, u, blocks["r_y"]) if recovered
            else mass_tv
        ) * y_sup))

        comp_rtol = (
            float(np.sqrt(rtol)) if self.comp_rtol is None else self.comp_rtol
        )
        norms = (norm_y, norm_p, norm_c, norm_feas, norm_comp)
        references = (ref_y, ref_p, ref_c, ref_feas, ref_comp)
        rtols = (rtol, rtol, rtol, rtol, comp_rtol)
        converged = all(
            is_converged(norm, reference, block_rtol, atol)
            for norm, reference, block_rtol in zip(norms, references, rtols)
        )
        relative = tuple(
            relative_quantity(norm, reference)
            for norm, reference in zip(norms, references)
        )
        metrics: dict[str, float] = {"kkt_relative": float(max(relative))}
        for suffix, norm, reference, quotient in zip(
            ("y", "p", "c", "feas", "comp"), norms, references, relative
        ):
            metrics[f"kkt_{suffix}"] = float(norm)
            metrics[f"kkt_ref_{suffix}"] = float(reference)
            metrics[f"kkt_rel_{suffix}"] = float(quotient)
        return StateKKTResult(
            converged=bool(converged),
            relative_residual=float(max(relative)),
            metrics=metrics,
        )
