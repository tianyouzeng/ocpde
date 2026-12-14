r"""UCD3 -- semilinear parabolic distributed-control problem (unconstrained).

On :math:`Q = (0,1)^2 \times (0,1]`::

    min  1/2 \int_Q (y - y_d)^2 + alpha/2 \int_Q u^2
    s.t. y_t - Delta y + R(y) = u + f,   y = 0 on dOmega x (0,T),  y(.,0) = 0,
         R(y) = y (y - 0.25)(y + 1)      (Schloegl reaction).

Exact optimality triple, with ``s(x) = sin(pi x_1) sin(pi x_2)``,
``a = -(2 pi^2 + 1)/(2 pi^2 + 2)``, ``b = 1``, ``theta(t) = a t^2 + b t`` and
``q(t) = theta'(t) + 2 pi^2 theta(t)`` (chosen so ``q(T) = 0``)::

    y*(x,t) = s theta(t),   u*(x,t) = s q(t),   p*(x,t) = alpha s q(t).

The construction holds for every ``alpha``: since
``dt y* - Delta y* = s (theta' + 2 pi^2 theta) = u*`` identically, inserting the
triple into the optimality system determines the data::

    f(x,t)   = R(y*(x,t)),
    y_d(x,t) = (1 + 4 pi^4 alpha) y* - 2 a alpha s + alpha s q(t) R'(y*),

with ``R'(y) = 3 y^2 + 1.5 y - 0.25``.  At ``alpha = 1e-4`` the optimal
objective is ``J* = J(y*, u*) = 1.98837e-4``; the discrete
``J_h = tau * obj(y_h, u_h)`` is compared against it (the stacked
``TimeHomoQuadObjective`` omits the ``tau`` quadrature weight).

Assembled through the :mod:`ocpde.spacetime` nonlinear front-end
``TDPDENonlinear``: the spatial PDE is described once, in
partial-linear form, as a per-slab ``PDENonlinear`` -- affine
part ``lhs_mat=K`` / ``control_ops=[M]`` split out, nonlinear remainder
``e(y) = m R(y)`` -- and ``discretize`` stacks it (source convention: ``f``
lives in ``rhs_vec`` only).  Every solver family lowers with
``SemiImplicitEuler`` (IMEX): the affine part is implicit at ``t_n``, the
reaction explicit at the previous state, so the state equation is one linear
system per slab with the constant SPD operator ``M/tau + K``.  The family
selects the linear algebra:

* ``"cholmod"`` (gd / ncg / lbfgs) installs the exact time-marching closures:
  the forward and the adjoint march each factor ``M/tau + K`` once by CHOLMOD
  and reuse it across all slabs and outer iterations.
* ``"multigrid"`` (``NewtonNonlinear``) installs the forward/transpose
  block-bidiagonal V-cycle preconditioner pair, which sets up a V-cycle for each
  diagonal block of the matched-Schur factor it is given.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp

from ocpde.linalg.fem_hilbert_translater import FEMSpaceHilbertOp
from ocpde.problems import PDENonlinear
from ocpde.spacetime import (
    SemiImplicitEuler,
    TDPDENonlinear,
    TimeHomoQuadObjective,
)

from experiments.common.errors import stacked_blockdiag
from experiments.common.spatial import build_spatial

from .analytic import make_errors_fn
from .case import ProblemCase

A_COEF = -(2.0 * np.pi**2 + 1.0) / (2.0 * np.pi**2 + 2.0)
B_COEF = 1.0
J_STAR_ALPHA_1E4 = 1.98837e-4        # J(y*, u*) at alpha = 1e-4


@dataclass(frozen=True)
class UCD3Config:
    discret_level: int = 5           # spatial mesh refinements
    n_t: int = 64                    # time steps
    t_final: float = 1.0
    alpha: float = 1e-4              # control regularisation
    use_lumped_mass: bool = True     # structural: the slab block is M_lump/tau + K


def _reaction():
    """Return the Schloegl reaction and its first two derivatives (vectorised)."""
    R_fn = lambda y: y * (y - 0.25) * (y + 1.0)          # noqa: E731
    Rp_fn = lambda y: 3.0 * y**2 + 1.5 * y - 0.25        # noqa: E731
    Rpp_fn = lambda y: 6.0 * y + 1.5                     # noqa: E731
    return R_fn, Rp_fn, Rpp_fn


def _make_fields(alpha: float):
    """Return the manufactured fields as ``func(coords, t) -> (n_space,)``."""
    R_fn, Rp_fn, _ = _reaction()

    def s(coords):
        c = np.asarray(coords)
        return np.sin(np.pi * c[:, 0]) * np.sin(np.pi * c[:, 1])

    def theta(t):
        return A_COEF * t**2 + B_COEF * t

    def q_poly(t):
        return (2.0 * A_COEF * t + B_COEF) + 2.0 * np.pi**2 * theta(t)

    def y_star(coords, t):
        return s(coords) * theta(t)

    def u_star(coords, t):
        return s(coords) * q_poly(t)

    def p_star(coords, t):
        return alpha * s(coords) * q_poly(t)             # KKT sign: p = alpha u

    def f(coords, t):
        return R_fn(y_star(coords, t))

    def yd(coords, t):
        ys = y_star(coords, t)
        return ((1.0 + 4.0 * np.pi**4 * alpha) * ys
                - 2.0 * A_COEF * alpha * s(coords)
                + alpha * s(coords) * q_poly(t) * Rp_fn(ys))

    return y_star, u_star, p_star, yd, f


def build_case(run_cfg: dict[str, Any]) -> ProblemCase:
    cfg = UCD3Config(
        discret_level=int(run_cfg.get("discret_level", 5)),
        n_t=int(run_cfg.get("n_t", 64)),
        t_final=float(run_cfg.get("t_final", 1.0)),
        alpha=float(run_cfg.get("alpha", 1e-4)),
        use_lumped_mass=bool(run_cfg.get("use_lumped_mass", True)),
    )
    if not cfg.use_lumped_mass:
        raise ValueError("UCD3 uses lumped mass; consistent mass unsupported.")

    sp_fem = build_spatial(cfg.discret_level, domain="unit_square")
    K = sp_fem.K
    m = sp_fem.M_lump_diag
    M_lump_op = sp.diags(m, format="csr")
    coords = sp_fem.coords
    n_sp = m.shape[0]
    a, t_final, n_t = cfg.alpha, cfg.t_final, cfg.n_t

    R_fn, Rp_fn, Rpp_fn = _reaction()
    y_star_f, u_star_f, p_star_f, yd_f, f_f = _make_fields(a)

    # Spatial (per-slab) PDE in partial-linear form: affine part K y - M u
    # split out (lhs_mat / control_ops), nonlinear remainder e(y) = m R(y);
    # the class collapses them to the same E(y,u) = K y + m R(y) - M u the
    # solvers consume, while the split records let SemiImplicitEuler build the
    # IMEX lowering.  The source f lives in rhs_vec (the front-end's additive-
    # source convention: each physical source term in exactly one of the two).
    # The adjoint-contracted state Hessian hooks (R''(y) p) are what Newton
    # consumes; gd, ncg and lbfgs never call them.
    spatial_pde = PDENonlinear(
        num_state_dof=n_sp,
        residual=lambda y, u: m * R_fn(y),               # nonlinear remainder
        jac_state=lambda y, u: sp.diags(m * Rp_fn(y)).tocsr(),  # e_y
        jac_control=None,                                # control enters via -M
        control_block_sizes=[n_sp], state_lump_diag=m,
        control_lump_diags=[m], control_mass_mat=[M_lump_op],
        lhs_mat=K, control_ops=[M_lump_op],
        hess_state_state=lambda y, u, p: sp.diags(m * Rpp_fn(y) * p).tocsr(),
        hess_state_state_lump=lambda y, u, p: m * Rpp_fn(y) * p,
    )
    tdpde = TDPDENonlinear(
        M_lump_op, spatial_pde,
        rhs_vec=lambda t: m * np.asarray(f_f(coords, t)).reshape(-1),
        initial=np.zeros(n_sp), free_coords=coords,
    )
    # One time scheme, IMEX, for every solver family.
    scheme = SemiImplicitEuler(n_t=n_t, t_final=t_final)
    tau = scheme.tau

    # A bare lowering (no solver/precond wiring) supplies the layout + the
    # control Gram for the metric; the two families re-lower with their own
    # wiring.
    bare_pde, layout = tdpde.discretize(scheme)
    N_total = layout.num_state_dof

    objective = TimeHomoQuadObjective(
        layout, state_hess=M_lump_op, control_hess=M_lump_op, state_target=yd_f,
        state_weight=1.0, control_weight=a,
        state_hess_lump=m, control_hess_lump=m,
    )

    def pde_builder(family: str):
        if family == "cholmod":
            # IMEX exact time-marching closures (forward = one linear solve
            # per slab, adjoint = block back-substitution), every slab solve
            # reusing its march's CHOLMOD factor of the constant D = M/tau + K.
            pde, _ = tdpde.discretize(
                scheme, spatial_default_solver="cholmod",
                install_as="solver", adjoint_precond=True,
                default_solver="cholmod")
        else:  # multigrid: block-bidiagonal V-cycle pair for NewtonNonlinear
            pde, _ = tdpde.discretize(
                scheme, spatial_precond=sp_fem.multigrid(),
                install_as="precond", adjoint_precond=True,
                default_solver="direct")
        return pde

    control_space = FEMSpaceHilbertOp.from_spec("mass", bare_pde)

    y_star = layout.nodal_interpolation(y_star_f)
    u_star = layout.nodal_interpolation(u_star_f)
    p_star = layout.nodal_interpolation(p_star_f)

    M_cons_stacked = stacked_blockdiag(sp_fem.M_cons, n_t)
    K_stacked_sp = stacked_blockdiag(K, n_t)
    errors_fn = make_errors_fn(y_star, u_star, p_star, M_cons_stacked,
                               K_stacked_sp, time_weight=tau)

    meta = {
        "problem_name": "ucd3", "backend": "native",
        "discret_level": cfg.discret_level,
        "n_dof_state": int(N_total), "n_dof_control": int(N_total),
        "n_t": int(n_t), "dim": 2, "t_final": float(t_final),
        "alpha": a, "use_lumped_mass": cfg.use_lumped_mass,
        "J_star": J_STAR_ALPHA_1E4 if a == 1e-4 else float("nan"),
    }
    return ProblemCase(
        name="ucd3", objective=objective, control_space=control_space,
        y_star=y_star, u_star=u_star, p_star=p_star,
        errors_fn=errors_fn, meta=meta, _pde_builder=pde_builder,
        spatial=sp_fem, objective_weight=tau,
    )
