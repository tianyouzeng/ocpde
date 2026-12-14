r"""CCD3 -- control-constrained semilinear parabolic problem.

On :math:`Q = (0,1)^2 \times (0,1]`::

    min  1/2 \int_Q (y - y_d)^2 + alpha/2 \int_Q u^2 + \int_Q e_z u
    s.t. y_t - Delta y + R(y) = u + f,   y = 0 on dOmega x (0,T),  y(.,0) = 0,
         R(y) = y (y - 0.25)(y + 1)      (Schloegl reaction),
         lb <= u <= ub  a.e. in Q        (two-sided box; headline lb=-1, ub=+1).

The objective carries a fixed linear functional ``e_z`` and the state equation
a fixed source ``f``, both constructed so a prescribed triple solves the
continuous optimality system.  With ``s(x) = sin(pi x_1) sin(pi x_2)``,
``a = -(2 pi^2 + 1)/(2 pi^2 + 2)``, ``b = 1``, ``theta(t) = a t^2 + b t``,
``q(t) = theta'(t) + 2 pi^2 theta(t)`` (so ``q(T) = 0``) and the plane
``w(x) = 2(x_1 + x_2) - 2``::

    y*(x,t) = s theta(t),  u*(x) = clip(w, lb, ub)  (time-independent),
    p*(x,t) = alpha s q(t).

Because ``dt y* - Delta y* = s q`` identically, inserting the triple into the
optimality system determines the data for any ``alpha > 0`` and any box
``-2 <= lb < ub <= 2`` (alpha- and box-parametric: the C3/C4 sweeps stay exact
benchmarks)::

    f(x,t)   = R(y*) + s q(t) - u*(x),
    y_d(x,t) = (1 + 4 pi^4 alpha) y* - 2 a alpha s + alpha s q(t) R'(y*),
    e_z(x,t) =  alpha max(0, s q - lb)   on {w <= lb}   (lower-active),
                alpha (s q - w)          on {lb < w < ub},
               -alpha max(0, ub - s q)   on {w >= ub}   (upper-active),

with ``R'(y) = 3 y^2 + 1.5 y - 0.25``; then ``u* = clip((p* - e_z)/alpha)``
with ``(p* - e_z)/alpha = w`` on the inactive band.  The reference objective
``J(y*, u*) = 5.2451e-4`` holds only at the headline
``(alpha, lb, ub) = (1e-3, -1, +1)``.

Two caveats the report layer relies on:

* The triple is an exact optimum of the continuous problem only -- its nodal
  interpolant is not a discrete KKT point, so the discrete optima carry
  O(h^2) + O(tau) offsets (what C6 measures).
* The construction is degenerate: the multiplier vanishes on the whole
  lower-active set and on the ``{s q <= ub}`` part of the upper one (strict
  complementarity fails), so the detected at-bound fraction of a discrete
  control under-reports -- ``u_h`` stays within O(err(p)/alpha) of the bound
  instead of on it.  The exact active measures in the meta therefore come
  from the plane geometry in closed form (``_exact_active_areas``).

The per-slab PDE is a ``PDENonlinear`` in partial-linear form
(``lhs_mat=K`` / ``control_ops=[M]`` split out, reaction remainder ``m R(y)``;
source ``f`` in ``rhs_vec`` only), stacked by ``discretize``.  The linear
``e_z``-term puts the slab functional outside ``QuadObjective``, so
the objective is a hand-built per-slab ``Objective`` lifted by
``TimeIntObjective`` (drop-tau weights: the physical value is
``J_h = tau * obj``).  Every solver family lowers with ``SemiImplicitEuler``
(IMEX): the reaction is lagged one step, so the state equation is one linear
system per slab with the constant SPD operator ``M/tau + K``, and the stacked
state Jacobian carries the reaction derivative on its sub-diagonal blocks.  The
family selects the linear algebra (``time_scheme`` is recorded per run):

* ``"multigrid"`` (SSN / ssn_exact / Inexact Uzawa) installs the
  forward/transpose block-bidiagonal V-cycle preconditioner pair, which sets up
  a V-cycle for each diagonal block of the matched-Schur factor it is given.
* ``"cholmod"`` (ADMM / admm_exact / CP) installs the exact time-marching
  closures: the forward and the adjoint sweep each factor ``M/tau + K`` once by
  CHOLMOD and reuse it across all slabs and outer iterations.

``PDESOL_OP_NORM`` is CP's global bound on ``||S'(u)||``: the coercivity
argument for the continuous problem gives ``||S'(u)|| <= 1/(2 pi^2 - 7/16)
< 0.052`` (the reaction derivative is bounded below by ``R' >= -7/16`` and the
first Dirichlet eigenvalue of ``-Delta`` on the unit square is ``2 pi^2``).
For the IMEX map, where the reaction is lagged, the bound is not proven; the
configured ``0.06`` rounds it up, and an overestimate only shrinks CP's steps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp

from ocpde.linalg.fem_hilbert_translater import FEMSpaceHilbertOp
from ocpde.problems import (
    ControlConstraint, Objective, PDENonlinear,
)
from ocpde.spacetime import (
    SemiImplicitEuler,
    TDPDENonlinear,
    TimeIntObjective,
)

from experiments.common.errors import stacked_blockdiag
from experiments.common.spatial import build_spatial

from .analytic import make_errors_fn, make_trace_errors_fn
from .case import ProblemCase

A_COEF = -(2.0 * np.pi**2 + 1.0) / (2.0 * np.pi**2 + 2.0)
B_COEF = 1.0
J_STAR_HEADLINE = 5.2451e-4      # J(y*, u*) at (alpha, lb, ub) = (1e-3, -1, 1)

# Global bound on ||S'(u)|| for CP's classical step sizes (see module doc).
PDESOL_OP_NORM = 0.06


@dataclass(frozen=True)
class CCD3Config:
    discret_level: int = 6           # spatial mesh refinements
    n_t: int = 256                   # time steps
    t_final: float = 1.0
    alpha: float = 1e-3              # control regularization
    lower_bound: float = -1.0        # box [lb, ub]; the e_z construction
    upper_bound: float = 1.0         # requires -2 <= lb < ub <= 2
    use_lumped_mass: bool = True     # structural: the slab block is M_lump/tau + K

    def __post_init__(self) -> None:
        if not (self.alpha > 0.0):
            raise ValueError("CCD3 needs alpha > 0.")
        if self.n_t < 1:
            raise ValueError("CCD3 needs n_t >= 1.")
        if self.t_final != 1.0:
            raise ValueError("CCD3 requires t_final = 1.")
        if not (-2.0 <= self.lower_bound < self.upper_bound <= 2.0):
            raise ValueError("CCD3 needs -2 <= lower_bound < upper_bound <= 2.")


def _reaction():
    """Return the Schloegl reaction and its derivatives (vectorized)."""
    R_fn = lambda y: y * (y - 0.25) * (y + 1.0)          # noqa: E731
    Rp_fn = lambda y: 3.0 * y**2 + 1.5 * y - 0.25        # noqa: E731
    Rpp_fn = lambda y: 6.0 * y + 1.5                     # noqa: E731
    return R_fn, Rp_fn, Rpp_fn


def _make_fields(alpha: float, lb: float, ub: float):
    """Return the manufactured fields as ``func(coords, t) -> (n_space,)``."""
    R_fn, Rp_fn, _ = _reaction()

    def s(coords):
        c = np.asarray(coords)
        return np.sin(np.pi * c[:, 0]) * np.sin(np.pi * c[:, 1])

    def theta(t):
        return A_COEF * t**2 + B_COEF * t

    def q_poly(t):
        return (2.0 * A_COEF * t + B_COEF) + 2.0 * np.pi**2 * theta(t)

    def w_plane(coords):
        c = np.asarray(coords)
        return 2.0 * (c[:, 0] + c[:, 1]) - 2.0

    def y_star(coords, t):
        return s(coords) * theta(t)

    def u_star(coords, t):
        return np.clip(w_plane(coords), lb, ub) + 0.0 * t

    def p_star(coords, t):
        return alpha * s(coords) * q_poly(t)

    def f(coords, t):
        return R_fn(y_star(coords, t)) + s(coords) * q_poly(t) - u_star(coords, t)

    def yd(coords, t):
        ys = y_star(coords, t)
        return ((1.0 + 4.0 * np.pi**4 * alpha) * ys
                - 2.0 * A_COEF * alpha * s(coords)
                + alpha * s(coords) * q_poly(t) * Rp_fn(ys))

    def e_z(coords, t):
        w = w_plane(coords)
        sq = s(coords) * q_poly(t)
        lower = alpha * np.maximum(0.0, sq - lb)         # (p* - alpha lb)_+
        inner = alpha * (sq - w)                         # p* - alpha u*
        upper = -alpha * np.maximum(0.0, ub - sq)        # -(alpha ub - p*)_+
        return np.where(w <= lb, lower, np.where(w >= ub, upper, inner))

    return y_star, u_star, p_star, yd, f, e_z


def _area_below(c: float) -> float:
    """Return the area of ``{x_1 + x_2 <= c}`` inside the unit square."""
    if c <= 0.0:
        return 0.0
    if c <= 1.0:
        return 0.5 * c * c
    if c < 2.0:
        return 1.0 - 0.5 * (2.0 - c) * (2.0 - c)
    return 1.0


def _exact_active_areas(lb: float, ub: float) -> dict[str, float]:
    """Return the exact active-set measures of ``u* = clip(2(x1+x2)-2, lb, ub)``.

    ``{w <= lb} = {x1+x2 <= 1 + lb/2}`` and ``{w >= ub} = {x1+x2 >= 1 + ub/2}``
    are triangles/trapezoids with closed-form areas; ``u*`` is time-independent
    so the space-time fraction of ``Q`` equals the spatial fraction.  These
    Lebesgue measures are the C4 x-axis (see module doc), under the meta keys
    of :func:`analytic.exact_active_fractions`.
    """
    act_lo = _area_below(1.0 + 0.5 * lb)
    act_hi = 1.0 - _area_below(1.0 + 0.5 * ub)
    return {
        "active_frac_exact_lower": float(act_lo),
        "active_frac_exact_upper": float(act_hi),
        "active_frac_exact": float(act_lo + act_hi),
    }


def build_case(run_cfg: dict[str, Any]) -> ProblemCase:
    cfg = CCD3Config(
        discret_level=int(run_cfg.get("discret_level", 6)),
        n_t=int(run_cfg.get("n_t", 256)),
        t_final=float(run_cfg.get("t_final", 1.0)),
        alpha=float(run_cfg.get("alpha", 1e-3)),
        lower_bound=float(run_cfg.get("lower_bound", -1.0)),
        upper_bound=float(run_cfg.get("upper_bound", 1.0)),
        use_lumped_mass=bool(run_cfg.get("use_lumped_mass", True)),
    )
    if not cfg.use_lumped_mass:
        raise ValueError("CCD3 uses lumped mass; consistent mass unsupported.")

    sp_fem = build_spatial(cfg.discret_level, domain="unit_square")
    K = sp_fem.K
    m = sp_fem.M_lump_diag
    M_lump_op = sp.diags(m, format="csr")
    coords = sp_fem.coords
    n_sp = m.shape[0]
    a, lb, ub = cfg.alpha, cfg.lower_bound, cfg.upper_bound
    t_final, n_t = cfg.t_final, cfg.n_t

    R_fn, Rp_fn, Rpp_fn = _reaction()
    y_star_f, u_star_f, p_star_f, yd_f, f_f, e_z_f = _make_fields(a, lb, ub)

    # Spatial (per-slab) PDE in partial-linear form: affine part K y - M u
    # split out (lhs_mat / control_ops), nonlinear remainder e(y) = m R(y); the
    # source f lives in rhs_vec.  The adjoint-contracted state Hessian hooks
    # (R''(y) p) supply the Lagrangian curvature of SSN and Uzawa.
    _dg_idx = np.arange(n_sp, dtype=np.int32)
    _dg_ptr = np.arange(n_sp + 1, dtype=np.int32)

    def _diag_csr(vals: np.ndarray) -> sp.csr_matrix:
        return sp.csr_matrix(
            (np.asarray(vals, dtype=np.float64), _dg_idx, _dg_ptr),
            shape=(n_sp, n_sp))

    spatial_pde = PDENonlinear(
        num_state_dof=n_sp,
        residual=lambda y, u: m * R_fn(y),               # nonlinear remainder
        jac_state=lambda y, u: _diag_csr(m * Rp_fn(y)),  # e_y
        jac_control=None,                                # control enters via -M
        control_block_sizes=[n_sp], state_lump_diag=m,
        control_lump_diags=[m], control_mass_mat=[M_lump_op],
        lhs_mat=K, control_ops=[M_lump_op],
        hess_state_state=lambda y, u, p: _diag_csr(m * Rpp_fn(y) * p),
        hess_state_state_lump=lambda y, u, p: m * Rpp_fn(y) * p,
    )
    tdpde = TDPDENonlinear(
        M_lump_op, spatial_pde,
        rhs_vec=lambda t: m * np.asarray(f_f(coords, t)).reshape(-1),
        initial=np.zeros(n_sp), free_coords=coords,
    )
    # One time scheme, IMEX, for every solver family (see module doc).
    scheme = SemiImplicitEuler(n_t=n_t, t_final=t_final)
    tau = scheme.tau

    # A bare lowering (no solver/precond wiring) supplies the layout + the
    # control Gram for the metric; the two families re-lower with their wiring.
    bare_pde, layout = tdpde.discretize(scheme)
    N_total = layout.num_state_dof

    # The slab functional J(., .; t) as a general Objective, lifted by
    # TimeIntObjective at t_n = n tau (the grid rhs_vec and nodal_interpolation
    # use).
    alpha_m = a * m
    hess_y = M_lump_op.tocsr()
    hess_u = sp.csr_matrix(sp.diags(alpha_m))
    zero_yu = sp.csr_matrix((n_sp, n_sp))

    def slab_objective(t: float) -> Objective:
        """Return the slab functional at time ``t``.

        ``1/2||y - yd(t)||_M^2 + alpha/2||u||_M^2 + (M e_z(t), u)``.
        """
        yd_vec = np.asarray(yd_f(coords, t)).reshape(-1)
        wyd = m * yd_vec                                   # M yd (covector)
        ez_cov = m * np.asarray(e_z_f(coords, t)).reshape(-1)
        offset = 0.5 * float(yd_vec @ wyd)
        return Objective(
            obj=lambda y, u: (0.5 * float(y @ (m * y)) - float(y @ wyd)
                              + offset + 0.5 * float(u @ (alpha_m * u))
                              + float(u @ ez_cov)),
            obj_grad_state=lambda y, u: m * y - wyd,
            obj_grad_control=lambda y, u: alpha_m * u + ez_cov,
            obj_hess_state_state=lambda y, u: hess_y,
            obj_hess_control_control=lambda y, u: hess_u,
            obj_hess_state_control=lambda y, u: zero_yu,
            is_obj_hess_const=True, is_obj_hess_block_diagonal=True,
            obj_hess_precond=lambda y, u: lambda r: np.concatenate(
                [r[:n_sp] / m, r[n_sp:] / alpha_m]),
            obj_hess_control_control_lump=lambda y, u: alpha_m,
            obj_hess_state_state_lump=lambda y, u: m)

    objective = TimeIntObjective(layout, slab_objective)

    def pde_builder(family: str):
        if family == "cholmod":
            # IMEX exact time-marching closures (forward = one linear solve per
            # slab, adjoint = block back-substitution), every slab solve
            # reusing its sweep's CHOLMOD factor of the constant D = M/tau + K.
            pde, _ = tdpde.discretize(
                scheme, spatial_default_solver="cholmod",
                install_as="solver", adjoint_precond=True,
                default_solver="cholmod")
        else:  # multigrid: block-bidiagonal V-cycle pair for SSN / Uzawa
            pde, _ = tdpde.discretize(
                scheme, spatial_precond=sp_fem.multigrid(),
                install_as="precond", adjoint_precond=True,
                default_solver="direct")
        return pde

    control_space = FEMSpaceHilbertOp.from_spec("mass", bare_pde)

    constraint = ControlConstraint(
        lower_bounds=[np.full((N_total,), lb)],
        upper_bounds=[np.full((N_total,), ub)],
    )

    y_star = layout.nodal_interpolation(y_star_f)
    u_star = layout.nodal_interpolation(u_star_f)
    p_star = layout.nodal_interpolation(p_star_f)

    M_cons_stacked = stacked_blockdiag(sp_fem.M_cons, n_t)
    K_stacked_sp = stacked_blockdiag(K, n_t)
    errors_fn = make_errors_fn(y_star, u_star, p_star, M_cons_stacked,
                               K_stacked_sp, time_weight=tau)
    trace_errors_fn = make_trace_errors_fn(y_star, u_star, p_star,
                                           M_cons_stacked, time_weight=tau)

    meta = {
        "problem_name": "ccd3", "backend": "native",
        "discret_level": cfg.discret_level,
        "n_dof_state": int(N_total), "n_dof_control": int(N_total),
        "n_t": int(n_t), "dim": 2, "t_final": float(t_final),
        "alpha": a, "lower_bound": lb, "upper_bound": ub,
        "use_lumped_mass": cfg.use_lumped_mass,
        "J_star": (J_STAR_HEADLINE
                   if (a == 1e-3 and lb == -1.0 and ub == 1.0)
                   else float("nan")),
        "pdesol_op_norm": PDESOL_OP_NORM,
        **_exact_active_areas(lb, ub),
    }
    return ProblemCase(
        name="ccd3", objective=objective, constraint=constraint,
        control_space=control_space, y_star=y_star, u_star=u_star,
        p_star=p_star, errors_fn=errors_fn, meta=meta,
        _pde_builder=pde_builder, trace_errors_fn=trace_errors_fn,
        scheme_by_family={"multigrid": "imex", "cholmod": "imex"},
        spatial=sp_fem, objective_weight=tau,
    )
