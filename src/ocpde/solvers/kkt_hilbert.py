"""Function-space KKT residual and per-block stopping test.

For ``min J(y, u)  s.t.  E(y, u) = 0,  a <= u <= b`` at an iterate
``(y, u, p)`` the signed blocks are

    r_y = J_y + E_y^T p,    r_u = J_u + E_u^T p,    r_p = E(y, u),

i.e. ``r_y = J_y + K^T p``, ``r_u = J_u - M^T p``, ``r_p = K y - M u - f``
for a linear PDE.  The control multiplier is recovered as
``mu = -M_{c,lump}^{-1} r_u``, so control stationarity holds by construction
and box optimality reduces to

    r_c = u - clip(u + mu / c, a, b) = 0,

for any ``c > 0``; ``(r_y, r_p, r_c) = 0`` iff the KKT system holds.  The
covectors ``r_y``, ``r_p`` are measured in the dual lumped state mass
``||g||_{M_s^{-1}} = sqrt(sum g_i^2 / m_{s,i})`` and the primal ``r_c`` in the
consistent control mass ``||.||_{M_c}``.  An iterate is converged iff
``||r_i|| <= max(rtol * Ref_i, atol)`` for every block, with

    Ref_y = ||p||_{M_s},    Ref_p = 1,
    Ref_c = max(||u||_{M_c}, ||u + mu/c||_{M_c}).

``mu`` is recovered in the lumped control mass so that ``clip`` is a
pointwise projection.  ``Ref_p = 1`` keeps the test valid for a nonlinear PDE,
which exposes no ``||K y||``-type scale; :class:`KKTStopCritLinear`
supplies one for a linear PDE.  ``atol`` is the only floor against
``Ref_i -> 0``.  A criterion caches only problem geometry (``rtol``/``atol``
are passed per call), and its defaults are solver-independent, so two solvers
report the same residual at a common iterate.  The state-box criteria extend
the three blocks to six.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Optional, Union

import numpy as np
from numpy.typing import NDArray

from ocpde.linalg.fem_hilbert_translater import FEMSpaceHilbertOp
from ocpde.problems.pde import PDENonlinear
from ocpde.utils.stopping import relative_quantity, stopping_target
from ocpde.utils.vector import as_vector

from .callback import Callback, CallbackList


__all__ = [
    "KKTStopCrit",
    "KKTStopCritLinear",
    "KKTResult",
    "KKTStopCritSC",
    "KKTStopCritSCLinear",
    "KKTResultSC",
    "kkt_residual",
    "make_kkt_criterion",
    "make_state_kkt_criterion",
]


def _tv(g: NDArray) -> float:
    """Return the total-variation mass ``sum_i |g_i|`` of a covector."""
    return float(np.sum(np.abs(g)))


def kkt_residual(
    problem: Any, y: NDArray, u: NDArray, p: NDArray
) -> tuple[NDArray, NDArray, NDArray]:
    """Return the signed KKT blocks ``(r_y, r_u, r_p)`` at ``(y, u, p)``.

    The blocks of the module docstring, from ``K``, ``M``, ``f`` for a linear
    PDE and from the PDE callables for a
    :class:`~ocpde.problems.pde.PDENonlinear`.  ``r_y``, ``r_p`` are
    state covectors and ``r_u`` a stacked control covector.  The criteria below
    share these signs.

    Parameters
    ----------
    problem : OCProblem
        Problem providing ``pde`` and ``obj``.
    y, u, p : NDArray
        State, control and adjoint.
    """
    if isinstance(problem.pde, PDENonlinear):
        return _nonlinear_signed_blocks(problem, y, u, p)
    return _linear_signed_blocks(problem, y, u, p)


def _linear_signed_blocks(
    problem: Any, y: NDArray, u: NDArray, p: NDArray
) -> tuple[NDArray, NDArray, NDArray]:
    """Return the signed blocks from the constant operators ``K``, ``M``, ``f``."""
    pde = problem.pde
    obj = problem.obj
    y_v = as_vector(y)
    u_v = as_vector(u)
    p_v = as_vector(p)
    r_y = (
        as_vector(obj.obj_grad_state(y_v, u_v))
        + as_vector(pde.adjoint_lhs_mat @ p_v)
    )
    r_u = (
        as_vector(obj.obj_grad_control(y_v, u_v))
        - as_vector(pde.apply_control_T(p_v))
    )
    r_p = (
        as_vector(pde.lhs_mat @ y_v)
        - as_vector(pde.apply_control(u_v))
        - as_vector(pde.rhs_vec)
    )
    return r_y, r_u, r_p


def _nonlinear_signed_blocks(
    problem: Any, y: NDArray, u: NDArray, p: NDArray
) -> tuple[NDArray, NDArray, NDArray]:
    """Return the signed blocks from the nonlinear PDE callables."""
    pde = problem.pde
    obj = problem.obj
    y_v, u_v, p_v = as_vector(y), as_vector(u), as_vector(p)

    r_y = (
        as_vector(obj.obj_grad_state(y_v, u_v))
        + as_vector(pde.apply_jac_state_T(y_v, u_v, p_v))
    )
    r_u = (
        as_vector(obj.obj_grad_control(y_v, u_v))
        + as_vector(pde.apply_jac_control_T(y_v, u_v, p_v))
    )
    r_p = pde.residual(y_v, u_v)
    return r_y, r_u, r_p


@dataclass
class KKTResult:
    """Outcome of one :meth:`KKTStopCrit.evaluate` call.

    ``residual = max(r_y_norm, r_p_norm, r_c_norm)`` mixes units and is for
    logging only; ``tol_i = max(rtol * ref_i, atol)``.
    """

    converged: bool
    residual: float
    r_y_norm: float
    r_p_norm: float
    r_c_norm: float
    ref_y: float
    ref_p: float
    ref_c: float
    tol_y: float = float("nan")
    tol_p: float = float("nan")
    tol_c: float = float("nan")

    @staticmethod
    def _component_relres(norm: float, ref: float) -> float:
        """Return ``norm / ref``, or infinity for a zero ``ref``."""
        return norm / ref if ref > 0.0 else float("inf")

    @property
    def relres_y(self) -> float:
        """Relative adjoint residual ``r_y_norm / ref_y``."""
        return self._component_relres(self.r_y_norm, self.ref_y)

    @property
    def relres_p(self) -> float:
        """Relative state-equation residual ``r_p_norm / ref_p``."""
        return self._component_relres(self.r_p_norm, self.ref_p)

    @property
    def relres_c(self) -> float:
        """Relative complementarity residual ``r_c_norm / ref_c``."""
        return self._component_relres(self.r_c_norm, self.ref_c)

    @property
    def relative_residual(self) -> float:
        """Relative optimality ``max_i ||r_i|| / Ref_i``.

        The quantity the ``rtol`` test bounds: at ``atol = 0`` the iterate is
        converged iff this is ``<= rtol``.  A zero ``Ref_i`` passes that
        block's absolute norm through.
        """
        def _rel(norm: float, ref: float) -> float:
            return norm / ref if ref > 0.0 else norm

        return max(
            _rel(self.r_y_norm, self.ref_y),
            _rel(self.r_p_norm, self.ref_p),
            _rel(self.r_c_norm, self.ref_c),
        )


class KKTStopCrit:
    """Function-space KKT residual and per-block stopping test for any PDE.

    :meth:`evaluate` returns a :class:`KKTResult` with the norms,
    references and thresholds of the module docstring.  The signed blocks come
    from :func:`kkt_residual`, so linear and nonlinear PDEs share everything
    downstream.  Without a control box ``clip`` is the identity and
    ``r_c = -mu / c``.

    Parameters
    ----------
    problem : OCProblem
        Problem providing ``pde``, ``obj`` and the optional
        ``control_constraint``.
    inner_product : {"mass", "euclidean"} | FEMSpaceHilbertOp
        Control inner product of the ``r_c`` and ``Ref_c`` norms; an instance
        is used as is.
    complementarity_scale : float
        Step ``c > 0`` of ``r_c = u - clip(u + mu/c)``; every ``c`` has the
        same root.
    callbacks : iterable of Callback, or CallbackList
        Notified around every :meth:`evaluate`
        (:mod:`ocpde.solvers.callback`).
    owner : object
        Passed as ``solver`` to those hooks, normally the solver that tests
        with this criterion.
    """

    def __init__(
        self,
        problem: Any,
        inner_product: Union[str, FEMSpaceHilbertOp] = "mass",
        complementarity_scale: float = 1.0,
        callbacks: Union[Iterable[Callback], CallbackList] = (),
        owner: Any = None,
    ) -> None:
        if complementarity_scale <= 0.0:
            raise ValueError(
                f"complementarity_scale (c) must be > 0; got "
                f"{complementarity_scale!r}."
            )

        self.problem = problem
        self.c = float(complementarity_scale)
        self._callbacks = CallbackList(callbacks)
        self._owner = owner

        pde = problem.pde
        self._control_space = FEMSpaceHilbertOp.from_spec(inner_product, pde)
        self._state_lump = as_vector(pde.state_lump_diag)
        # mu is recovered in this diagonal metric so that clip is pointwise.
        self._control_lump = as_vector(pde.control_lump_concat)

        cc = getattr(problem, "control_constraint", None)
        if cc is not None:
            self._lb: Optional[NDArray] = as_vector(cc.lower_bound)
            self._ub: Optional[NDArray] = as_vector(cc.upper_bound)
        else:
            self._lb = None
            self._ub = None

    # ------------------------------------------------------------------
    # Function-space norms
    # ------------------------------------------------------------------
    def _state_dual_norm(self, g: NDArray) -> float:
        """Return the dual norm ``||g||_{M_s^{-1}} = sqrt(sum g_i^2 / m_{s,i})``."""
        g = as_vector(g)
        return float(np.sqrt(max(np.sum(g * g / self._state_lump), 0.0)))

    def _state_primal_norm(self, v: NDArray) -> float:
        """Return the lumped norm ``||v||_{M_s} = sqrt(sum v_i^2 m_{s,i})``."""
        v = as_vector(v)
        return float(np.sqrt(max(np.sum(v * v * self._state_lump), 0.0)))

    def _control_norm(self, v: NDArray) -> float:
        """Return the primal control norm ``||v||_{M_c}``."""
        return self._control_space.norm(as_vector(v))

    # ------------------------------------------------------------------
    # References and residual blocks (override points)
    # ------------------------------------------------------------------
    def _references(
        self,
        y: NDArray,
        u: NDArray,
        p: NDArray,
        blocks: dict[str, NDArray],
    ) -> tuple[float, float, float]:
        """Return the references ``(Ref_y, Ref_p, Ref_c)`` of the module docstring."""
        p_norm = self._state_primal_norm(p)
        u_norm = self._control_norm(u)
        pre_prox_norm = self._control_norm(blocks["pre_prox"])
        return p_norm, 1.0, max(u_norm, pre_prox_norm)

    def _signed_kkt_blocks(
        self, y: NDArray, u: NDArray, p: NDArray
    ) -> tuple[NDArray, NDArray, NDArray]:
        """Return the signed blocks ``(r_y, r_u, r_p)`` of :func:`kkt_residual`."""
        return kkt_residual(self.problem, y, u, p)

    def residual_blocks(
        self, y: NDArray, u: NDArray, p: NDArray
    ) -> dict[str, NDArray]:
        """Return ``r_y, r_p, r_u, mu, pre_prox = u + mu/c, r_c`` keyed by name."""
        u = as_vector(u)
        r_y, r_u, r_p = self._signed_kkt_blocks(y, u, p)
        mu = -r_u / self._control_lump
        pre_prox = u + mu / self.c
        if self._lb is not None:
            r_c = u - np.clip(pre_prox, self._lb, self._ub)
        else:
            r_c = u - pre_prox  # = -mu / c
        return {
            "r_y": r_y,
            "r_p": r_p,
            "r_u": r_u,
            "mu": mu,
            "pre_prox": pre_prox,
            "r_c": r_c,
        }

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    def evaluate(
        self,
        y: NDArray,
        u: NDArray,
        p: NDArray,
        rtol: float,
        atol: float,
    ) -> KKTResult:
        """Return the block norms, references and decision at ``(y, u, p)``."""
        self._callbacks.test_begin(self._owner)
        blocks = self.residual_blocks(y, u, p)

        r_y_norm = self._state_dual_norm(blocks["r_y"])
        r_p_norm = self._state_dual_norm(blocks["r_p"])
        r_c_norm = self._control_norm(blocks["r_c"])

        ref_y, ref_p, ref_c = self._references(y, u, p, blocks)
        tol_y = stopping_target(ref_y, rtol, atol)
        tol_p = stopping_target(ref_p, rtol, atol)
        tol_c = stopping_target(ref_c, rtol, atol)

        converged = (
            r_y_norm <= tol_y
            and r_p_norm <= tol_p
            and r_c_norm <= tol_c
        )
        residual = max(r_y_norm, r_p_norm, r_c_norm)
        result = KKTResult(
            converged=converged,
            residual=residual,
            r_y_norm=r_y_norm,
            r_p_norm=r_p_norm,
            r_c_norm=r_c_norm,
            ref_y=ref_y,
            ref_p=ref_p,
            ref_c=ref_c,
            tol_y=tol_y,
            tol_p=tol_p,
            tol_c=tol_c,
        )
        self._callbacks.test_end(self._owner, (y, u, p), result)
        return result

    def is_converged(
        self,
        y: NDArray,
        u: NDArray,
        p: NDArray,
        rtol: float,
        atol: float,
    ) -> bool:
        """Return only the convergence flag of :meth:`evaluate`."""
        return self.evaluate(y, u, p, rtol, atol).converged


class KKTStopCritLinear(KKTStopCrit):
    r"""KKT criterion with references scaled by the data of a linear PDE.

    Blocks, norms and test are those of :class:`KKTStopCrit`.
    With ``||.||_*`` the dual lumped state norm the references are

        Ref_p = ||K y||_* + ||M u||_* + ||f||_*,
        Ref_y = ||g||_* + ||A y||_* + ||B u||_* + ||K^T p||_*,

    where ``J_y(y, u) = A y + B u - g`` for an objective flagged
    ``obj.is_obj_hess_const``.  The terms come from gradient probes,
    ``g = -J_y(0, 0)``, ``A y = J_y(y, 0) - J_y(0, 0)`` and
    ``B u = J_y(0, u) - J_y(0, 0)``; any other objective keeps
    ``Ref_y = ||p||_{M_s}``.  ``Ref_p`` bounds ``||r_p||_*``, which keeps the
    feasibility block attainable when the optimal control has a large norm.
    A nonlinear PDE is rejected.

    Parameters
    ----------
    problem : OCProblem
        Problem with a linear PDE.
    inner_product : {"mass", "euclidean"} | FEMSpaceHilbertOp
        As in :class:`KKTStopCrit`.
    complementarity_scale : float
        As in :class:`KKTStopCrit`.
    callbacks, owner
        As in :class:`KKTStopCrit`.
    """

    def __init__(
        self,
        problem: Any,
        inner_product: Union[str, FEMSpaceHilbertOp] = "mass",
        complementarity_scale: float = 1.0,
        callbacks: Union[Iterable[Callback], CallbackList] = (),
        owner: Any = None,
    ) -> None:
        if isinstance(problem.pde, PDENonlinear):
            raise ValueError(
                "KKTStopCritLinear is for linear PDEs only; use "
                "KKTStopCrit for a PDENonlinear."
            )
        super().__init__(
            problem, inner_product, complementarity_scale, callbacks, owner,
        )
        pde = problem.pde
        obj = problem.obj
        self._f_dual = self._state_dual_norm(as_vector(pde.rhs_vec))
        self._affine_grad = bool(getattr(obj, "is_obj_hess_const", False))
        if self._affine_grad:
            self._zeros_state = np.zeros(pde.num_state_dof, dtype=np.float64)
            self._zeros_control = np.zeros(pde.num_control_dof, dtype=np.float64)
            self._jy00 = as_vector(
                obj.obj_grad_state(self._zeros_state, self._zeros_control)
            )
            self._jy00_dual = self._state_dual_norm(self._jy00)

    def _references(
        self,
        y: NDArray,
        u: NDArray,
        p: NDArray,
        blocks: dict[str, NDArray],
    ) -> tuple[float, float, float]:
        """Return the linear-PDE references; ``Ref_c`` is the parent's."""
        ref_y_parent, _, ref_c = super()._references(y, u, p, blocks)
        pde = self.problem.pde
        nd = self._state_dual_norm
        y_v = as_vector(y)
        u_v = as_vector(u)
        p_v = as_vector(p)

        ref_p = nd(pde.lhs_mat @ y_v) + nd(pde.apply_control(u_v)) + self._f_dual

        if self._affine_grad:
            obj = self.problem.obj
            a_y = as_vector(obj.obj_grad_state(y_v, self._zeros_control)) - self._jy00
            b_u = as_vector(obj.obj_grad_state(self._zeros_state, u_v)) - self._jy00
            ref_y = (
                self._jy00_dual
                + nd(a_y)
                + nd(b_u)
                + nd(pde.adjoint_lhs_mat @ p_v)
            )
        else:
            ref_y = ref_y_parent

        return ref_y, ref_p, ref_c


def make_kkt_criterion(
    mode: str,
    problem: Any,
    inner_product: Union[str, FEMSpaceHilbertOp] = "mass",
    complementarity_scale: float = 1.0,
    callbacks: Union[Iterable[Callback], CallbackList] = (),
    owner: Any = None,
) -> KKTStopCrit:
    """Build the KKT stopping criterion selected by ``mode``.

    Parameters
    ----------
    mode : {"hilbert", "linear"}
        :class:`KKTStopCrit` (any PDE) or
        :class:`KKTStopCritLinear` (linear PDE only).  A solver's
        ``"native"`` test is not a criterion object and is rejected.
    problem : OCProblem
        Problem to measure.
    inner_product : {"mass", "euclidean"} | FEMSpaceHilbertOp
        Control inner product of the ``r_c`` and ``Ref_c`` norms.
    complementarity_scale : float
        Step ``c > 0`` of ``r_c = u - clip(u + mu/c)``.
    callbacks : iterable of Callback, or CallbackList
        Notified around every evaluation (:mod:`ocpde.solvers.callback`).
    owner : object
        Passed as ``solver`` to those hooks.
    """
    if mode == "hilbert":
        return KKTStopCrit(
            problem, inner_product, complementarity_scale, callbacks, owner,
        )
    if mode == "linear":
        return KKTStopCritLinear(
            problem, inner_product, complementarity_scale, callbacks, owner,
        )
    raise ValueError(
        f"unknown KKT residual mode {mode!r}; expected 'hilbert' or 'linear'."
    )


# ---------------------------------------------------------------------------
# State-constrained criteria
# ---------------------------------------------------------------------------
@dataclass
class KKTResultSC:
    """Outcome of one :meth:`KKTStopCritSC.evaluate` call.

    ``residual = max_i ||r_i||`` mixes units and is for logging only;
    ``tol_i = max(rtol * ref_i, atol)``.
    """

    converged: bool
    residual: float
    r_y_norm: float
    r_p_norm: float
    r_c_norm: float
    r_feas_norm: float
    r_comp_norm: float
    r_dual_norm: float
    ref_y: float
    ref_p: float
    ref_c: float
    ref_feas: float
    ref_comp: float
    ref_dual: float
    tol_y: float = float("nan")
    tol_p: float = float("nan")
    tol_c: float = float("nan")
    tol_feas: float = float("nan")
    tol_comp: float = float("nan")
    tol_dual: float = float("nan")

    _SUFFIXES = ("y", "p", "c", "feas", "comp", "dual")

    @staticmethod
    def _component_relres(norm: float, ref: float) -> float:
        """Return ``norm / ref``, or infinity for a zero ``ref``."""
        return norm / ref if ref > 0.0 else float("inf")

    @property
    def relres_y(self) -> float:
        """Relative adjoint residual ``r_y_norm / ref_y``."""
        return self._component_relres(self.r_y_norm, self.ref_y)

    @property
    def relres_p(self) -> float:
        """Relative state-equation residual ``r_p_norm / ref_p``."""
        return self._component_relres(self.r_p_norm, self.ref_p)

    @property
    def relres_c(self) -> float:
        """Relative control-complementarity residual ``r_c_norm / ref_c``."""
        return self._component_relres(self.r_c_norm, self.ref_c)

    @property
    def relres_feas(self) -> float:
        """Relative state-box violation ``r_feas_norm / ref_feas``."""
        return self._component_relres(self.r_feas_norm, self.ref_feas)

    @property
    def relres_comp(self) -> float:
        """Relative complementarity residual ``r_comp_norm / ref_comp``."""
        return self._component_relres(self.r_comp_norm, self.ref_comp)

    @property
    def relres_dual(self) -> float:
        """Relative dual-infeasible mass ``r_dual_norm / ref_dual``."""
        return self._component_relres(self.r_dual_norm, self.ref_dual)

    def _norms_and_refs(self) -> tuple[tuple[float, float], ...]:
        """Return the ``(norm, ref)`` pairs in ``_SUFFIXES`` order."""
        return (
            (self.r_y_norm, self.ref_y),
            (self.r_p_norm, self.ref_p),
            (self.r_c_norm, self.ref_c),
            (self.r_feas_norm, self.ref_feas),
            (self.r_comp_norm, self.ref_comp),
            (self.r_dual_norm, self.ref_dual),
        )

    @property
    def relative_residual(self) -> float:
        """Relative optimality ``max_i ||r_i|| / Ref_i``.

        The quantity the ``rtol`` test bounds.  Quotients come from
        :func:`~ocpde.utils.stopping.relative_quantity`: a zero ``Ref_i``
        passes the absolute norm through, and a non-finite block yields
        ``inf`` so the ``max`` cannot drop a ``nan`` in favour of a converged
        block.
        """
        return max(
            relative_quantity(norm, ref)
            for norm, ref in self._norms_and_refs()
        )

    @property
    def metrics(self) -> dict[str, float]:
        """Norms, references and quotients as flat ``kkt_*`` floats."""
        out: dict[str, float] = {"kkt_relative": float(self.relative_residual)}
        for suffix, (norm, ref) in zip(self._SUFFIXES, self._norms_and_refs()):
            out[f"kkt_{suffix}"] = float(norm)
            out[f"kkt_ref_{suffix}"] = float(ref)
            out[f"kkt_rel_{suffix}"] = float(relative_quantity(norm, ref))
        return out


class KKTStopCritSC(KKTStopCrit):
    r"""KKT criterion for a problem with a state box, any PDE.

    For ``min J(y, u)  s.t.  E(y, u) = 0,  a <= u <= b,  y_lb <= y <= y_ub``
    with a state multiplier ``mu``, in general a measure, the six blocks are

        r_y    = J_y + E_y^T p + mu                 dual ||.||_{M_s^{-1}}
        r_p    = E(y, u)                            dual ||.||_{M_s^{-1}}
        r_c    = u - clip(u + mu_c/c)               primal ||.||_{M_c}
        r_feas = max(||v_+||_inf, ||v_-||_inf)      sup-norm violation
        r_comp = sum_{H_u} mu_+ |y_ub - y| + sum_{H_l} mu_- |y - y_lb|
        r_dual = sum_{y_ub = +inf} mu_+ + sum_{y_lb = -inf} mu_-

    with ``H_u`` / ``H_l`` the DOFs with a finite upper / lower bound,
    ``mu_+ = max(mu, 0)`` and ``mu_- = max(-mu, 0)``.  The first three blocks,
    the control-multiplier recovery and ``Ref_y, Ref_p, Ref_c`` are those of
    :class:`KKTStopCrit`; ``mu`` is added to ``r_y`` only
    after the references are taken, because a ``||mu||`` term in ``Ref_y``
    grows under refinement for a measure-valued multiplier and would loosen
    the test.  The other references are ``Ref_feas = ||y||_inf``,
    ``Ref_comp = ||y||_inf * M`` and ``Ref_dual = M``, ``M`` a TV-mass majorant
    of ``mu``.

    The ``mu``-blocks are masses and pairings with continuous functions, never
    densities, which keeps them h-uniform when ``mu`` concentrates to a
    measure; a pointwise min/clip residual would diverge.  ``r_comp`` charges
    mass at a barely inactive bound continuously, without an active-set
    decision, and is second order in the primal-dual error: passing it at
    ``rtol`` certifies the error only to ``sqrt(rtol)``.  ``r_dual`` is mass
    pointing at an absent bound, so a wholly dual-infeasible ``mu`` scores 1.
    For a feasible ``y``, ``r_comp = r_dual = 0`` iff
    ``mu in N_[y_lb, y_ub](y)``.

    ``multiplier_covector=None`` in :meth:`evaluate` recovers
    ``mu = -(J_y + E_y^T p)``, which involves no penalty parameter and makes
    ``r_y`` vanish; the adjoint stays certified through ``r_c`` when ``E_u^T``
    is injective (distributed control).  This candidate cannot detect
    correctly signed stationarity error on the active set.

    Parameters
    ----------
    problem : OCProblem
        Problem carrying a
        :class:`~ocpde.problems.constraint.state.StateConstraint`.
    penalty_weights : NDArray
        Strictly positive diagonal state metric ``W`` of the calling driver;
        validated and stored, read by no block.
    inner_product : {"mass", "euclidean"} | FEMSpaceHilbertOp
        As in :class:`KKTStopCrit`.
    complementarity_scale : float
        As in :class:`KKTStopCrit`.
    callbacks, owner
        As in :class:`KKTStopCrit`.
    """

    def __init__(
        self,
        problem: Any,
        penalty_weights: NDArray,
        inner_product: Union[str, FEMSpaceHilbertOp] = "mass",
        complementarity_scale: float = 1.0,
        callbacks: Union[Iterable[Callback], CallbackList] = (),
        owner: Any = None,
    ) -> None:
        constraint = getattr(problem, "state_constraint", None)
        if constraint is None:
            raise ValueError(
                f"{type(self).__name__} requires problem.state_constraint to "
                "be set (a StateConstraint)."
            )
        super().__init__(
            problem, inner_product, complementarity_scale, callbacks, owner,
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
        self.state_constraint = constraint
        self.penalty_weights = weights

    def _multiplier_mass_scale(
        self, y: NDArray, u: NDArray, blocks: dict[str, NDArray]
    ) -> float:
        """Return the mass factor ``M = ||J_y||_TV + ||E_y^T p||_TV``.

        ``E_y^T p = r_y - J_y`` needs no PDE operator.  ``||mu||_TV`` would not
        do: where the constraint is inactive the recovered ``mu`` is
        stationarity noise, and scaling it by its own mass leaves an O(1)
        quotient.
        """
        j_y = as_vector(self.problem.obj.obj_grad_state(y, u))
        return _tv(j_y) + _tv(blocks["r_y"] - j_y)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    def evaluate(
        self,
        y: NDArray,
        u: NDArray,
        p: NDArray,
        multiplier_covector: Optional[NDArray],
        rtol: float,
        atol: float,
    ) -> KKTResultSC:
        """Return the six block norms, references and decision.

        ``multiplier_covector=None`` recovers ``mu = -(J_y + E_y^T p)`` with
        the mass factor of :meth:`_multiplier_mass_scale`; a supplied
        candidate uses its own TV mass as the factor.
        """
        self._callbacks.test_begin(self._owner)
        y = as_vector(y)
        u = as_vector(u)
        p = as_vector(p)
        constraint = self.state_constraint

        blocks = self.residual_blocks(y, u, p)
        # References come from the unshifted blocks (see the class docstring).
        ref_y, ref_p, ref_c = self._references(y, u, p, blocks)

        recovered = multiplier_covector is None
        mu = -blocks["r_y"] if recovered else as_vector(multiplier_covector)

        r_y_norm = self._state_dual_norm(blocks["r_y"] + mu)
        r_p_norm = self._state_dual_norm(blocks["r_p"])
        r_c_norm = self._control_norm(blocks["r_c"])

        # v_minus <= 0 <= v_plus.
        v_minus, v_plus = constraint.violation(y)
        r_feas_norm = float(max(np.max(v_plus, initial=0.0),
                                np.max(-v_minus, initial=0.0)))
        y_sup = float(np.max(np.abs(y), initial=0.0))
        ref_feas = y_sup

        # The masks keep the +-inf bounds out of the arithmetic.
        has_lower = constraint.has_lower
        has_upper = constraint.has_upper
        mu_upper = np.maximum(mu[has_upper], 0.0)
        mu_lower = np.minimum(mu[has_lower], 0.0)
        mass_tv = _tv(mu)
        # Each sign part of mu_i is claimed by at most one mask, so
        # paired + orphan = ||mu||_TV.
        mass_paired = float(np.sum(mu_upper) - np.sum(mu_lower))
        r_dual_norm = max(mass_tv - mass_paired, 0.0)
        r_comp_norm = float(
            np.sum(mu_upper * np.abs(constraint.upper_bound[has_upper]
                                     - y[has_upper]))
            - np.sum(mu_lower * np.abs(y[has_lower]
                                       - constraint.lower_bound[has_lower]))
        )
        mass_scale = (
            self._multiplier_mass_scale(y, u, blocks) if recovered
            else mass_tv
        )
        ref_comp = y_sup * mass_scale
        ref_dual = mass_scale

        tol_y = stopping_target(ref_y, rtol, atol)
        tol_p = stopping_target(ref_p, rtol, atol)
        tol_c = stopping_target(ref_c, rtol, atol)
        tol_feas = stopping_target(ref_feas, rtol, atol)
        tol_comp = stopping_target(ref_comp, rtol, atol)
        tol_dual = stopping_target(ref_dual, rtol, atol)

        converged = (
            r_y_norm <= tol_y
            and r_p_norm <= tol_p
            and r_c_norm <= tol_c
            and r_feas_norm <= tol_feas
            and r_comp_norm <= tol_comp
            and r_dual_norm <= tol_dual
        )
        residual = max(
            r_y_norm, r_p_norm, r_c_norm, r_feas_norm, r_comp_norm,
            r_dual_norm,
        )
        result = KKTResultSC(
            converged=converged,
            residual=residual,
            r_y_norm=r_y_norm,
            r_p_norm=r_p_norm,
            r_c_norm=r_c_norm,
            r_feas_norm=r_feas_norm,
            r_comp_norm=r_comp_norm,
            r_dual_norm=r_dual_norm,
            ref_y=ref_y,
            ref_p=ref_p,
            ref_c=ref_c,
            ref_feas=ref_feas,
            ref_comp=ref_comp,
            ref_dual=ref_dual,
            tol_y=tol_y,
            tol_p=tol_p,
            tol_c=tol_c,
            tol_feas=tol_feas,
            tol_comp=tol_comp,
            tol_dual=tol_dual,
        )
        self._callbacks.test_end(self._owner, (y, u, p), result)
        return result

    def is_converged(
        self,
        y: NDArray,
        u: NDArray,
        p: NDArray,
        multiplier_covector: Optional[NDArray],
        rtol: float,
        atol: float,
    ) -> bool:
        """Return only the convergence flag of :meth:`evaluate`."""
        return self.evaluate(
            y, u, p, multiplier_covector, rtol, atol
        ).converged


class KKTStopCritSCLinear(
    KKTStopCritSC, KKTStopCritLinear
):
    r"""State-box KKT criterion with the references of a linear PDE.

    :class:`KKTStopCritSC` with the ``Ref_y``, ``Ref_p`` of
    :class:`KKTStopCritLinear` and, for an objective flagged
    ``obj.is_obj_hess_const``, the mass factor

        M = ||J_y(0,0)||_TV + ||A y||_TV + ||B u||_TV + ||K^T p||_TV,

    the ``Ref_y`` split restated in the TV mass (``mu = -(J_y + K^T p)``).
    Any other objective keeps the two-term factor.  A nonlinear PDE is
    rejected.

    Parameters
    ----------
    problem : OCProblem
        Problem with a linear PDE carrying a
        :class:`~ocpde.problems.constraint.state.StateConstraint`.
    penalty_weights : NDArray
        As in :class:`KKTStopCritSC`.
    inner_product : {"mass", "euclidean"} | FEMSpaceHilbertOp
        As in :class:`KKTStopCrit`.
    complementarity_scale : float
        As in :class:`KKTStopCrit`.
    callbacks, owner
        As in :class:`KKTStopCrit`.
    """

    def __init__(
        self,
        problem: Any,
        penalty_weights: NDArray,
        inner_product: Union[str, FEMSpaceHilbertOp] = "mass",
        complementarity_scale: float = 1.0,
        callbacks: Union[Iterable[Callback], CallbackList] = (),
        owner: Any = None,
    ) -> None:
        # By the MRO, the parent's super() runs KKTStopCritLinear.__init__
        # (rejection, probes).
        super().__init__(
            problem, penalty_weights, inner_product, complementarity_scale,
            callbacks, owner,
        )
        self._jy00_tv = _tv(self._jy00) if self._affine_grad else 0.0

    def _multiplier_mass_scale(
        self, y: NDArray, u: NDArray, blocks: dict[str, NDArray]
    ) -> float:
        """Return the affine-split mass factor ``M`` of the class docstring."""
        if not self._affine_grad:
            return super()._multiplier_mass_scale(y, u, blocks)
        obj = self.problem.obj
        j_y = as_vector(obj.obj_grad_state(y, u))
        a_y = as_vector(obj.obj_grad_state(y, self._zeros_control)) - self._jy00
        b_u = as_vector(obj.obj_grad_state(self._zeros_state, u)) - self._jy00
        # blocks["r_y"] - J_y = K^T p.
        return (
            self._jy00_tv + _tv(a_y) + _tv(b_u) + _tv(blocks["r_y"] - j_y)
        )


def make_state_kkt_criterion(
    mode: str,
    problem: Any,
    penalty_weights: NDArray,
    inner_product: Union[str, FEMSpaceHilbertOp] = "mass",
    complementarity_scale: float = 1.0,
    callbacks: Union[Iterable[Callback], CallbackList] = (),
    owner: Any = None,
) -> KKTStopCritSC:
    """Build the state-box KKT stopping criterion selected by ``mode``.

    Parameters
    ----------
    mode : {"hilbert", "linear"}
        :class:`KKTStopCritSC` (any PDE) or
        :class:`KKTStopCritSCLinear` (linear PDE only).
    problem : OCProblem
        Problem carrying a state box.
    penalty_weights : NDArray
        Strictly positive diagonal state metric ``W`` of the calling driver.
    inner_product : {"mass", "euclidean"} | FEMSpaceHilbertOp
        Control inner product of the ``r_c`` and ``Ref_c`` norms.
    complementarity_scale : float
        Step ``c > 0`` of ``r_c = u - clip(u + mu/c)``.
    callbacks : iterable of Callback, or CallbackList
        Notified around every evaluation (:mod:`ocpde.solvers.callback`).
    owner : object
        Passed as ``solver`` to those hooks.
    """
    if mode == "hilbert":
        return KKTStopCritSC(
            problem, penalty_weights, inner_product, complementarity_scale,
            callbacks, owner,
        )
    if mode == "linear":
        return KKTStopCritSCLinear(
            problem, penalty_weights, inner_product, complementarity_scale,
            callbacks, owner,
        )
    raise ValueError(
        f"unknown KKT residual mode {mode!r}; expected 'hilbert' or 'linear'."
    )
