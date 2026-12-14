"""Construct a configured solver instance from a name + options.

The ``precond`` meta-knob (``"default"`` | ``"none"``) drives the C5 experiment:
``"none"`` swaps in an identity preconditioner for SSN's Newton-system
preconditioner or Inexact Uzawa's Schur preconditioner.  It is consumed here
(never passed to a constructor verbatim) and participates in the config hash so
``default`` / ``none`` fork as distinct runs.

``complementarity_scale`` (required, keyword-only) is the ``c`` of the shared
KKT criterion's control block ``r_c = u - clip(u + mu/c)``, on which all six
solver keys stop.  The suite passes the run's ``alpha`` (see
:mod:`experiments.common.kkt`) and the post-hoc metric uses the same value, so
each solver's own stop and its tabulated ``kkt_rel`` are the same number.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from ocpde.problems import PDENonlinear
from ocpde.solvers import Callback
from ocpde.solvers.admm import ADMMLinear
from ocpde.solvers.admm_nonlinear import ADMMNonlinear
from ocpde.solvers.cp import CPLinear
from ocpde.solvers.cp_nonlinear import CPNonlinear
from ocpde.solvers.inuzawa import InexactUzawaLinear
from ocpde.solvers.inuzawa_nonlinear import InexactUzawaNonlinear
from ocpde.solvers.ssn.solver import SSNLinear
from ocpde.solvers.ssn_nonlinear import SSNNonlinear

from .specs import is_ssn, merged_opts, ssn_prox

# admm_exact: each outer iteration solves its CG u-subproblem to the relative
# tolerance ``subproblem_tol``, under an inner cap (``subproblem_solver_opts``)
# that lets CG reach it.
_ADMM_EXACT_INNER_RTOL = 1e-10
_ADMM_EXACT_INNER_MAXITER = 2000

# admm_exact on a nonlinear PDE: ADMMNonlinear certifies each u-subproblem
# against an absolute dual-norm target eps_k (its line-search inner solver has
# no relative rule), so "exact" is the floor of the adaptive schedule (see the
# specs overlay) from the first iteration, under an inner cap that lets GD
# reach it.
_NL_ADMM_EXACT_TOL = 1e-10
_NL_ADMM_EXACT_INNER_MAXITER = 2000


def build_solver(
    name: str, problem: Any, opts: dict[str, Any] | None = None,
    *, complementarity_scale: float, alpha: float | None = None,
    pdesol_op_norm: float | None = None,
    callbacks: Iterable[Callback] = (),
):
    """Build a configured solver.

    ``complementarity_scale`` is the shared KKT criterion's ``c`` (see the
    module docstring).  ``alpha`` supplies SSN's default ``prox_param``;
    ``pdesol_op_norm`` (when given) is the precomputed ``||S||`` (or, for a
    nonlinear PDE, the global ``||S'(u)||`` bound from the problem case) handed
    to CP so it skips the per-run power iteration (see
    :mod:`solvers.stepsize`).  ``callbacks`` go to the solver unchanged; they
    observe the run and are not part of its configuration.

    A :class:`PDENonlinear` problem dispatches to the *Nonlinear
    solver classes under the same six solver keys (with the nonlinear default
    overlays from :mod:`solvers.specs`), so the catalog/report layers are
    problem-kind agnostic.
    """
    nonlinear = isinstance(problem.pde, PDENonlinear)
    o = merged_opts(name, opts, nonlinear=nonlinear)
    precond = o.pop("precond", "default")
    c = float(complementarity_scale)
    if nonlinear:
        return _build_nonlinear(name, problem, o, precond, alpha=alpha,
                                pdesol_op_norm=pdesol_op_norm,
                                complementarity_scale=c, callbacks=callbacks)

    if is_ssn(name):
        prox = o.pop("prox_param", None)
        if prox is None:
            prox = ssn_prox(alpha)
        newton_precond = (lambda r, w: r) if precond == "none" else None
        # ``linear_solver="auto"`` selects MINRES with the block-diagonal SPD
        # preconditioner whenever the Newton system is symmetric (it is here:
        # the control mass is lumped).  The identity of precond="none" is SPD
        # too, so C5's unpreconditioned branch also runs MINRES.
        return SSNLinear(problem=problem, prox_param=float(prox),
                       newton_precond=newton_precond,
                       complementarity_scale=c, verbose=False,
                       callbacks=callbacks, **o)
    if name == "uzawa":
        schur_precond = (lambda r: r) if precond == "none" else None
        return InexactUzawaLinear(problem=problem, schur_precond=schur_precond,
                            complementarity_scale=c, verbose=False,
                            callbacks=callbacks, **o)
    if name in ("admm", "admm_exact"):
        if name == "admm_exact":
            o["subproblem_tol"] = _ADMM_EXACT_INNER_RTOL
            o["subproblem_solver_opts"] = {"max_iter": _ADMM_EXACT_INNER_MAXITER}
        return ADMMLinear(problem=problem, beta=o.pop("beta_rule"), verbose=False,
                          complementarity_scale=c, callbacks=callbacks, **o)
    if name == "cp":
        if pdesol_op_norm is not None:
            o["pdesol_op_norm"] = float(pdesol_op_norm)
        return CPLinear(problem=problem, verbose=False,
                  complementarity_scale=c, callbacks=callbacks, **o)
    raise ValueError(f"unknown solver {name!r}.")


def _build_nonlinear(
    name: str, problem: Any, o: dict[str, Any], precond: str,
    *, alpha: float | None, pdesol_op_norm: float | None,
    complementarity_scale: float, callbacks: Iterable[Callback],
):
    """Build the *Nonlinear solver class of ``name`` (CCD3 branch).

    Constructors take explicit kwargs (not ``**o``): the nonlinear option
    surfaces differ.  All solvers run the shared function-space stop
    (``kkt_residual_mode="hilbert"``; ADMM/CP via ``stop_criterion="kkt"``) at
    the common ``(rtol, atol)`` and ``complementarity_scale``.
    """
    common = dict(max_iter=int(o["max_iter"]), rtol=float(o["rtol"]),
                  atol=float(o["atol"]),
                  complementarity_scale=float(complementarity_scale),
                  callbacks=callbacks)
    if is_ssn(name):
        prox = o.get("prox_param")
        if prox is None:
            prox = ssn_prox(alpha)
        # precond="none" (C5): identity Newton preconditioner + MINRES.  The
        # Newton saddle is symmetric here (lumped control mass, the class gate
        # verifies) and the identity is SPD; unpreconditioned restarted GMRES
        # stagnates on the symmetric-indefinite system.  The default branch
        # runs GMRES with the class's indefinite block-factorization
        # preconditioner.
        newton_precond = (lambda r, w: r) if precond == "none" else None
        return SSNNonlinear(
            problem=problem, prox_param=float(prox), **common,
            gmres_sigma=float(o["gmres_sigma"]),
            linear_solver=("minres" if precond == "none" else "gmres"),
            linear_max_iter=int(o["linear_max_iter"]),
            newton_precond=newton_precond,
            clip_control=bool(o["clip_control"]),
            kkt_residual_mode=o["kkt_residual_mode"], verbose=False)
    if name == "uzawa":
        schur_precond = (lambda r: r) if precond == "none" else None
        return InexactUzawaNonlinear(
            problem=problem, **common,
            control_step_size=float(o["control_step_size"]),
            state_step_size=float(o["state_step_size"]),
            adjoint_step_size=float(o["adjoint_step_size"]),
            schur_precond=schur_precond,
            stop_criterion=o["stop_criterion"],
            kkt_residual_mode=o["kkt_residual_mode"],
            precond_refresh_period=o.get("precond_refresh_period"),
            verbose=False)
    if name in ("admm", "admm_exact"):
        subproblem_tol: Any
        if name == "admm_exact":
            subproblem_tol = _NL_ADMM_EXACT_TOL
            inner_max = _NL_ADMM_EXACT_INNER_MAXITER
        else:
            tol0 = float(o["subproblem_tol0"])
            decay = float(o["subproblem_tol_decay"])
            floor = float(o["subproblem_tol_floor"])
            subproblem_tol = lambda k: max(tol0 * decay**k, floor)  # noqa: E731
            inner_max = int(o["subproblem_max_iter"])
        return ADMMNonlinear(
            problem=problem, **common, beta=o["beta_rule"],
            subproblem_tol=subproblem_tol,
            subproblem_solver=o["subproblem_solver"],
            subproblem_solver_opts={"max_iter": inner_max},
            inner_product=o["inner_product"],
            stop_criterion=o["stop_criterion"],
            kkt_residual_mode=o["kkt_residual_mode"],
            clip_control=bool(o["clip_control"]),
            verbose=False)
    if name == "cp":
        if pdesol_op_norm is None:
            raise ValueError(
                "nonlinear CP needs a global ||S'(u)|| bound (pdesol_op_norm); "
                "the problem case supplies it via meta['pdesol_op_norm'].")
        return CPNonlinear(
            problem=problem, **common, stepsize=o["stepsize"],
            pdesol_op_norm=float(pdesol_op_norm), theta=float(o["theta"]),
            dual_state_mode=o["dual_state_mode"], pde_tol=float(o["pde_tol"]),
            inner_product=o["inner_product"],
            stop_criterion=o["stop_criterion"],
            kkt_residual_mode=o["kkt_residual_mode"],
            clip_control=bool(o["clip_control"]),
            verbose=False)
    raise ValueError(f"unknown solver {name!r}.")
