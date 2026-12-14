r"""CCD1 -- control-constrained elliptic problem.

On :math:`\Omega = (0,1)^2`::

    min  1/2 ||y - y_d||_{L2}^2 + alpha/2 ||u||_{L2}^2
    s.t. -Delta y = u + f  in Omega,   y = 0 on dOmega,
         u_a <= u <= u_b   a.e. in Omega.

Manufactured solution with ``S(x) = sin(pi x1) sin(pi x2)``::

    u*(x) = clip_{[u_a,u_b]}(2 S)
    y*(x) = pi^2 alpha S
    p*(x) = 2 alpha S            (code KKT convention -Delta p = y_d - y*)
    y_d(x) = 5 pi^2 alpha S
    f(x)   = 2 pi^4 alpha S - clip_{[u_a,u_b]}(2 S).

Valid for every ``alpha > 0`` and every box ``[u_a, u_b]`` (the active set is
alpha-independent), so CCD1 drives both the regularization (C3) and the
constraint-activity (C4) sweeps.  Native P1-triangle backend only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ocpde.linalg.fem_hilbert_translater import FEMSpaceHilbertOp
from ocpde.problems import (
    ControlConstraint,
    ControlQuadTerm,
    PDELinear,
    QuadObjective,
    StateQuadTerm,
)

from experiments.common.spatial import build_spatial

from .analytic import (
    exact_active_fractions, make_errors_fn, make_trace_errors_fn,
)
from .case import ProblemCase


@dataclass(frozen=True)
class CCD1Config:
    discret_level: int = 7           # mesh refinements (~16k free DOFs at L=7)
    alpha: float = 1e-3              # control regularization
    lower_bound: float = 0.3         # u_a
    upper_bound: float = 1.0         # u_b (varied in C4)
    use_lumped_mass: bool = True     # operator/objective mass; errors stay consistent


# --- analytic fields (coordinate columns x1, x2) ---------------------------
def _S(x1, x2):
    return np.sin(np.pi * x1) * np.sin(np.pi * x2)


def _exact_control(x1, x2, lb, ub):
    return np.clip(2.0 * _S(x1, x2), lb, ub)


def _force(x1, x2, alpha, lb, ub):
    return 2.0 * np.pi**4 * alpha * _S(x1, x2) - _exact_control(x1, x2, lb, ub)


def build_case(run_cfg: dict[str, Any]) -> ProblemCase:
    cfg = CCD1Config(
        discret_level=int(run_cfg.get("discret_level", 7)),
        alpha=float(run_cfg.get("alpha", 1e-3)),
        lower_bound=float(run_cfg.get("lower_bound", 0.3)),
        upper_bound=float(run_cfg.get("upper_bound", 1.0)),
        use_lumped_mass=bool(run_cfg.get("use_lumped_mass", True)),
    )
    sp_fem = build_spatial(cfg.discret_level, domain="unit_square")
    N = sp_fem.n_dof
    K = sp_fem.K
    M_cons = sp_fem.M_cons
    M_lump_diag = sp_fem.M_lump_diag
    M_op = sp_fem.mass(cfg.use_lumped_mass)
    x1, x2 = sp_fem.coords[:, 0], sp_fem.coords[:, 1]
    a, lb, ub = cfg.alpha, cfg.lower_bound, cfg.upper_bound

    # Data vectors (load of f; nodal target y_d).
    rhs_vec = sp_fem.load_vector(
        lambda node: _force(node[:, 0], node[:, 1], a, lb, ub).reshape(-1, 1))
    yd_free = (5.0 * np.pi**2 * a * _S(x1, x2)).reshape(-1, 1)

    objective = QuadObjective(
        state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_op, target_vec=yd_free,
                                   mass_lump_diag=M_lump_diag)],
        control_terms=[ControlQuadTerm(weight=a, mass_mat=M_op,
                                       mass_lump_diag=M_lump_diag)],
    )

    common = dict(
        num_state_dof=N, lhs_mat=K, control_ops=[M_op], rhs_vec=rhs_vec,
        state_lump_diag=M_lump_diag, control_lump_diags=[M_lump_diag],
        control_mass_mat=[M_op],
    )

    def pde_builder(family: str):
        if family == "cholmod":
            # No preconditioner => solve/state_solve/adjoint_solve fall back to a
            # single cached CHOLMOD factor of the SPD K (one factor for K and K^T).
            return PDELinear(**common, default_solver="cholmod")
        # multigrid: SSN/Uzawa read pde.precond as their Newton/Schur V-cycle.
        return PDELinear(**common, precond=sp_fem.multigrid())

    control_space = FEMSpaceHilbertOp.from_spec("mass", pde_builder("cholmod"))

    constraint = ControlConstraint(
        lower_bounds=[np.full((N,), lb)], upper_bounds=[np.full((N,), ub)])

    y_star = (np.pi**2 * a * _S(x1, x2)).reshape(-1)
    u_star = _exact_control(x1, x2, lb, ub).reshape(-1)
    p_star = (2.0 * a * _S(x1, x2)).reshape(-1)
    errors_fn = make_errors_fn(y_star, u_star, p_star, M_cons, K, time_weight=1.0)
    trace_errors_fn = make_trace_errors_fn(y_star, u_star, p_star, M_cons)

    meta = {
        "problem_name": "ccd1", "backend": "native",
        "discret_level": cfg.discret_level,
        "n_dof_state": int(N), "n_dof_control": int(N),
        "n_t": 0, "dim": 2, "t_final": 0.0, "alpha": a,
        "lower_bound": lb, "upper_bound": ub,
        "use_lumped_mass": cfg.use_lumped_mass,
        **exact_active_fractions(u_star, lb, ub),
    }
    return ProblemCase(
        name="ccd1", objective=objective, constraint=constraint,
        control_space=control_space, y_star=y_star, u_star=u_star, p_star=p_star,
        errors_fn=errors_fn, meta=meta, _pde_builder=pde_builder,
        trace_errors_fn=trace_errors_fn, spatial=sp_fem,
    )
