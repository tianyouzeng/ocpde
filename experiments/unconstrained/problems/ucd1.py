r"""UCD1 -- elliptic distributed-control "mother" problem (unconstrained).

On :math:`\Omega = (0,1)^2`::

    min  1/2 ||y - y_d||_{L2}^2 + alpha/2 ||u||_{L2}^2
    s.t. -Delta y = u + f  in Omega,   y = 0 on dOmega.

Analytic solution (the manufactured reference)::

    y*(x) =  sin(pi x1) sin(pi x2)
    p*(x) = -1/(128 pi^2) sin(8 pi x1) sin(8 pi x2)
    u*(x) =  p*/alpha          (optimality condition alpha u - p = 0)

with desired state  ``y_d = -sin(8 pi x1) sin(8 pi x2) + sin(pi x1) sin(pi x2)``
and force  ``f = 2 pi^2 sin(pi x1) sin(pi x2)
+ alpha^{-1}/(128 pi^2) sin(8 pi x1) sin(8 pi x2)``.

The returned adjoint ``p*`` is in the solver KKT convention (``p = alpha u``).

Two PDE wirings are produced by ``pde_builder(family)`` (see
:mod:`.case`): ``"cholmod"`` (direct, for cg / gd / ncg / lbfgs) and
``"multigrid"`` (geometric-multigrid V-cycle ``precond``, for MINRES's
matched-Schur factor).  Native P1 triangles only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ocpde.linalg.fem_hilbert_translater import FEMSpaceHilbertOp
from ocpde.problems import (
    ControlQuadTerm,
    PDELinear,
    QuadObjective,
    StateQuadTerm,
)

from experiments.common.spatial import build_spatial

from .analytic import make_errors_fn
from .case import ProblemCase


@dataclass(frozen=True)
class UCD1Config:
    discret_level: int = 5           # mesh refinements
    alpha: float = 1e-2              # control regularisation
    use_lumped_mass: bool = True     # operator/objective mass (errors use consistent)


# ---------------------------------------------------------------------------
# Analytic fields (coordinate columns x1, x2)
# ---------------------------------------------------------------------------
def _sin1(x1, x2):
    return np.sin(np.pi * x1) * np.sin(np.pi * x2)


def _sin8(x1, x2):
    return np.sin(8.0 * np.pi * x1) * np.sin(8.0 * np.pi * x2)


def _exact_state(x1, x2):
    return _sin1(x1, x2)


def _exact_adjoint(x1, x2):
    return -1.0 / (128.0 * np.pi**2) * _sin8(x1, x2)


def _exact_control(x1, x2, alpha):
    return _exact_adjoint(x1, x2) / alpha


def _desired_state(x1, x2):
    return -_sin8(x1, x2) + _sin1(x1, x2)


def _force(x1, x2, alpha):
    return 2.0 * np.pi**2 * _sin1(x1, x2) + (1.0 / alpha) / (128.0 * np.pi**2) * _sin8(x1, x2)


def build_case(run_cfg: dict[str, Any]) -> ProblemCase:
    cfg = UCD1Config(
        discret_level=int(run_cfg.get("discret_level", 5)),
        alpha=float(run_cfg.get("alpha", 1e-2)),
        use_lumped_mass=bool(run_cfg.get("use_lumped_mass", True)),
    )

    sp_fem = build_spatial(cfg.discret_level, domain="unit_square")
    N = sp_fem.n_dof
    K = sp_fem.K
    M_cons = sp_fem.M_cons
    M_lump_diag = sp_fem.M_lump_diag
    M_op = sp_fem.mass(cfg.use_lumped_mass)
    coords = sp_fem.coords
    a = cfg.alpha

    rhs_vec = sp_fem.load_vector(
        lambda node: _force(node[:, 0], node[:, 1], a).reshape(-1, 1)
    )
    yd_free = sp_fem.nodal_interpolation(
        lambda node: _desired_state(node[:, 0], node[:, 1]).reshape(-1, 1)
    ).reshape(-1, 1)

    objective = QuadObjective(
        state_terms=[StateQuadTerm(weight=1.0, mass_mat=M_op,
                                   target_vec=yd_free, mass_lump_diag=M_lump_diag)],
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
            return PDELinear(**common, default_solver="cholmod")
        # multigrid: MINRES reads pde.precond as the Schur factor's K-solve.
        return PDELinear(**common, precond=sp_fem.multigrid())

    control_space = FEMSpaceHilbertOp.from_spec("mass", pde_builder("cholmod"))

    x1, x2 = coords[:, 0], coords[:, 1]
    y_star = _exact_state(x1, x2)
    u_star = _exact_control(x1, x2, a)
    p_star = _exact_adjoint(x1, x2)
    errors_fn = make_errors_fn(y_star, u_star, p_star, M_cons, K, time_weight=1.0)

    meta = {
        "problem_name": "ucd1", "backend": "native",
        "discret_level": cfg.discret_level,
        "n_dof_state": int(N), "n_dof_control": int(N),
        "n_t": 0, "dim": 2, "t_final": 0.0, "alpha": a,
        "use_lumped_mass": cfg.use_lumped_mass,
    }
    return ProblemCase(
        name="ucd1", objective=objective, control_space=control_space,
        y_star=y_star, u_star=u_star, p_star=p_star,
        errors_fn=errors_fn, meta=meta, _pde_builder=pde_builder,
        spatial=sp_fem,
    )
