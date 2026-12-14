r"""SCD2 -- parabolic state-constrained problem with a two-sided state bound.

Distributed control on the whole domain, control cost ``gamma = 1e-7``.  On
``Q = (0,1)^2 x (0,1)``::

    min  1/2 ||y - y_d||^2_{L2(Q)} + gamma/2 ||u||^2_{L2(Q)}
    s.t. y_t - Delta y + y = u   in Q,   y = 0 on the boundary,
         y(0) = sin(2 pi x_1) sin(2 pi x_2),
         -b <= y <= b            a.e. in Q,

with ``y_d(x, t) = e^t y(0)(x)`` and the bound ``b`` configurable
(``state_bound``, default 2).  The target grows to amplitude ``e ~ 2.72``
while the state is capped, so the two-sided box binds on the late time slabs
(``t > ln b``); shrinking ``b`` grows the active set (the constraint-activity
sweep).

Discretized through the :mod:`ocpde.spacetime` facade: P1 FEM in space
(lumped state/control masses, the reaction ``a_0 = 1`` lumped too), backward
Euler in time.  The ``L^2(Q)`` metric is the tau-weighted tiled spatial lump
``w = tau * state_lump_diag``; it enters the quadratic objective (so
``phi_final`` is the physical ``J_h``, no tau-rescale) and is passed to every
driver as ``penalty_weights``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from ocpde.problems import (
    ControlQuadTerm,
    QuadObjective,
    StateConstraint,
    StateQuadTerm,
)
from ocpde.spacetime import BackwardEuler, TDPDELinear

from .case import StateConstrainedCase
from .spatial import build_dirichlet

T_FINAL = 1.0
GAMMA = 1e-7

PAPER_REFERENCE = {
    "rel_dist_yd": 5.097e-2, "J": 1.337e-3, "u_norm": 7.556e1,
    "N1": 11, "N2": 110.73,
}


@dataclass(frozen=True)
class SCD2Config:
    discret_level: int = 5           # h = 1/32 at L=5
    n_t: int = 128
    state_bound: float = 2.0


def build_case(run_cfg: dict[str, Any]) -> StateConstrainedCase:
    cfg = SCD2Config(
        discret_level=int(run_cfg.get("discret_level", 5)),
        n_t=int(run_cfg.get("n_t", 128)),
        state_bound=float(run_cfg.get("state_bound", 2.0)),
    )
    dfem = build_dirichlet(cfg.discret_level)
    phi = (np.sin(2.0 * np.pi * dfem.free_coords[:, 0])
           * np.sin(2.0 * np.pi * dfem.free_coords[:, 1]))

    tdpde = TDPDELinear(
        lhs_mat_1=dfem.M_x, lhs_mat_0=dfem.reaction_diffusion,
        control_ops=[dfem.M_x], initial=phi,
    )
    scheme = BackwardEuler(n_t=cfg.n_t, t_final=T_FINAL)
    # A bare lowering supplies the layout + the tiled state lump for the
    # objective/weights; the two families re-lower with their wiring.
    bare_pde, layout = tdpde.discretize(scheme)
    tau = float(layout.tau)
    n = int(layout.num_state_dof)

    # Physical L^2(Q) weights: the facade's state lump is tiled in time without
    # the time-step weight.
    w_st = tau * np.asarray(bare_pde.state_lump_diag, dtype=np.float64)
    M_st = sp.diags(w_st).tocsr()
    yd_st = np.concatenate([np.exp(t_n) * phi for t_n in layout.time_grid])

    objective = QuadObjective(
        state_terms=[StateQuadTerm(1.0, M_st, yd_st, w_st)],
        control_terms=[ControlQuadTerm(GAMMA, M_st, w_st)],
    )
    state_constraint = StateConstraint(
        np.full(n, -cfg.state_bound), np.full(n, cfg.state_bound))

    def pde_builder(family: str):
        if family == "cholmod":
            # Block-bidiagonal time sweeps as pde.state_solver /
            # pde.adjoint_solver, each slab one substitution against its
            # sweep's reused CHOLMOD factor of the constant D = M/tau + K + M.
            pde, _ = tdpde.discretize(
                scheme, spatial_default_solver="cholmod",
                install_as="solver", adjoint_precond=True)
        else:
            # Preconditioner sweeps: exact in the time coupling, but each
            # diagonal block gets Chebyshev-GMG V-cycles, not an exact solve
            # (forward + transpose pair auto-wired).
            pde, _ = tdpde.discretize(
                scheme, spatial_precond=dfem.multigrid(),
                install_as="precond")
        return pde

    def wnorm(v: NDArray) -> float:
        return float(np.sqrt(np.dot(w_st * v, v)))

    yd_norm = wnorm(yd_st)

    def extra_diagnostics(y_h, u_h, p_h, measure: Optional[NDArray]):
        cols = {
            "rel_dist_yd": wnorm(np.asarray(y_h) - yd_st) / yd_norm,
            "u_norm_W": wnorm(np.asarray(u_h)),
        }
        return cols, None

    meta = {
        "problem_name": "scd2", "backend": "native",
        "discret_level": cfg.discret_level,
        "n_dof_state": n, "n_dof_control": n,
        "n_t": cfg.n_t, "dim": 2, "t_final": T_FINAL, "alpha": GAMMA,
        "state_bound": cfg.state_bound,
        "h": 2.0 ** -cfg.discret_level, "tau": tau,
    }
    return StateConstrainedCase(
        name="scd2", objective=objective,
        state_constraint=state_constraint, meta=meta,
        _pde_builder=pde_builder,
        penalty_weights=w_st,
        extra_diagnostics_fn=extra_diagnostics,
        spatial=dfem,
    )
