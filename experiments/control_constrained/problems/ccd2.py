r"""CCD2 -- control-constrained parabolic heat-equation problem.

On :math:`Q = (-1,1)^d \times (0,T)`::

    min  1/2 \int_0^T ||y - y_d||_{L2}^2 dt + alpha/2 \int_0^T ||u||_{L2}^2 dt
    s.t. y_t - Delta y = u + f,  y = 0 on dOmega x (0,T),  y(.,0) = y_0,
         u <= u_b  a.e. in Q   (one-sided box).

With ``c(x) = prod_k cos(pi x_k / 2)``, ``z(x,t) = (1/alpha)(e^T - e^t) c``,
``A = 4/(d pi^2 alpha)``, ``B = 4/((4 + d pi^2) alpha)``::

    u*(x,t) = min(z, u_b)              (= proj_{(-inf, u_b]}(z))
    f(x,t)  = z - u*  = max(z - u_b, 0)
    y*(x,t) = (A e^T - B e^t) c
    p*(x,t) = (e^T - e^t) c            (code KKT convention p = alpha u interior)
    y_d     = ((d pi^2/4 + A) e^T + (1 - d pi^2/4 - B) e^t) c
    y_0     = y*(.,0).

Holds for any ``alpha > 0`` and any ``u_b``.  Assembled through the
:mod:`ocpde.spacetime` backward-Euler facade -- ``lhs_mat_1 = M_lump`` (lumped
state mass), ``lhs_mat_0 = K`` (stiffness), distributed control coupled by
``M_lump``, control time-weights left at the drop-tau default.  Native ``d = 2``
backend only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp

from ocpde.linalg.fem_hilbert_translater import FEMSpaceHilbertOp
from ocpde.problems import ControlConstraint
from ocpde.spacetime import BackwardEuler, TDPDELinear, TimeHomoQuadObjective

from experiments.common.errors import stacked_blockdiag
from experiments.common.spatial import build_spatial

from .analytic import (
    exact_active_fractions, make_errors_fn, make_trace_errors_fn,
)
from .case import ProblemCase

_LOWER_SENTINEL = -1.0e6  # one-sided box: effectively -inf lower bound


@dataclass(frozen=True)
class CCD2Config:
    discret_level: int = 5           # spatial mesh refinements
    n_t: int = 32                    # backward-Euler time steps
    t_final: float = 1.0
    alpha: float = 0.05              # control regularization
    dim: int = 2                     # native backend: d = 2 only
    upper_bound: float = 20.0        # u_b (one-sided; varied in C4)
    use_lumped_mass: bool = True


def _make_fields(dim: int, alpha: float, t_final: float, u_b: float):
    """Return the manufactured fields as ``func(coords, t) -> (n_space,)``."""
    A = 4.0 / (dim * np.pi**2 * alpha)
    B = 4.0 / ((4.0 + dim * np.pi**2) * alpha)
    C1 = (dim * np.pi**2 / 4.0) + A
    C2 = 1.0 - (dim * np.pi**2 / 4.0) - B
    eT = np.exp(t_final)

    def cosprod(coords):
        return np.prod(np.cos(0.5 * np.pi * np.asarray(coords)), axis=-1)

    def z(coords, t):                       # unconstrained control amplitude
        return (1.0 / alpha) * (eT - np.exp(t)) * cosprod(coords)

    def u_star(coords, t):
        return np.minimum(z(coords, t), u_b)

    def force_f(coords, t):
        return np.maximum(z(coords, t) - u_b, 0.0)   # = z - min(z, u_b)

    def y_star(coords, t):
        return (A * eT - B * np.exp(t)) * cosprod(coords)

    def p_star(coords, t):
        return (eT - np.exp(t)) * cosprod(coords)

    def yd(coords, t):
        return (C1 * eT + C2 * np.exp(t)) * cosprod(coords)

    def y0(coords):
        return y_star(coords, 0.0)

    return y_star, u_star, p_star, yd, y0, force_f


def build_case(run_cfg: dict[str, Any]) -> ProblemCase:
    cfg = CCD2Config(
        discret_level=int(run_cfg.get("discret_level", 5)),
        n_t=int(run_cfg.get("n_t", 32)),
        t_final=float(run_cfg.get("t_final", 1.0)),
        alpha=float(run_cfg.get("alpha", 0.05)),
        dim=int(run_cfg.get("dim", 2)),
        upper_bound=float(run_cfg.get("upper_bound", 20.0)),
        use_lumped_mass=bool(run_cfg.get("use_lumped_mass", True)),
    )
    if cfg.dim != 2:
        raise ValueError("native CCD2 backend supports dim=2 only.")
    if not cfg.use_lumped_mass:
        raise ValueError("CCD2 uses lumped mass; consistent mass unsupported.")

    sp_fem = build_spatial(cfg.discret_level, domain="square_m1p1")
    K = sp_fem.K
    M_lump_diag = sp_fem.M_lump_diag
    M_lump_op = sp.diags(M_lump_diag, format="csr")
    coords = sp_fem.coords
    a, ub, t_final, n_t = cfg.alpha, cfg.upper_bound, cfg.t_final, cfg.n_t

    y_star_f, u_star_f, p_star_f, yd_f, y0_f, force_f = _make_fields(
        cfg.dim, a, t_final, ub)

    # Semi-discrete PDE: lumped-mass load per slab + initial condition.
    load = lambda t: M_lump_diag * np.asarray(force_f(coords, t)).reshape(-1)
    y0_vec = np.asarray(y0_f(coords), dtype=np.float64).reshape(-1)
    tdpde = TDPDELinear(
        lhs_mat_1=M_lump_op, lhs_mat_0=K, control_ops=[M_lump_op],
        state_mass_lump=M_lump_diag, rhs_vec=load, initial=y0_vec,
        free_coords=coords,
    )
    scheme = BackwardEuler(n_t=n_t, t_final=t_final)
    tau = scheme.tau

    # A bare lowering (no solver/precond wiring) supplies the layout + the
    # control Gram for the metric; the two families re-lower with their wiring.
    bare_pde, layout = tdpde.discretize(scheme)
    N_total = layout.num_state_dof

    objective = TimeHomoQuadObjective(
        layout, state_hess=M_lump_op, control_hess=M_lump_op, state_target=yd_f,
        state_weight=1.0, control_weight=a,
        state_hess_lump=M_lump_diag, control_hess_lump=M_lump_diag,
    )

    def pde_builder(family: str):
        if family == "cholmod":
            pde, _ = tdpde.discretize(
                scheme, spatial_default_solver="cholmod",
                install_as="solver", adjoint_precond=True)
        else:  # multigrid: block-bidiagonal V-cycle precond for SSN/Uzawa
            pde, _ = tdpde.discretize(
                scheme, spatial_precond=sp_fem.multigrid(),
                install_as="precond", adjoint_precond=True)
        return pde

    control_space = FEMSpaceHilbertOp.from_spec("mass", bare_pde)

    constraint = ControlConstraint(
        lower_bounds=[np.full((N_total,), _LOWER_SENTINEL)],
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
        "problem_name": "ccd2", "backend": "native",
        "discret_level": cfg.discret_level,
        "n_dof_state": int(N_total), "n_dof_control": int(N_total),
        "n_t": int(n_t), "dim": int(cfg.dim), "t_final": float(t_final),
        "alpha": a, "lower_bound": _LOWER_SENTINEL, "upper_bound": ub,
        "use_lumped_mass": cfg.use_lumped_mass,
        **exact_active_fractions(u_star, _LOWER_SENTINEL, ub),
    }
    return ProblemCase(
        name="ccd2", objective=objective, constraint=constraint,
        control_space=control_space, y_star=y_star, u_star=u_star, p_star=p_star,
        errors_fn=errors_fn, meta=meta, _pde_builder=pde_builder,
        trace_errors_fn=trace_errors_fn,
        scheme_by_family={"multigrid": "backward_euler",
                          "cholmod": "backward_euler"},
        spatial=sp_fem, objective_weight=tau,
    )
