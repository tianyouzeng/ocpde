"""Construct a configured state-constraint driver from a name + options.

All four drivers get the same outer gate, the state-box KKT criterion in
``kkt_residual_mode="linear"``.  ``stop_criterion`` is handed to alm and admm
unchanged, so ``"residual"`` (the s2 sweeps) stops them on their own relative
primal--dual residual at the same ``(rtol, atol)`` instead.  The inner solves
run at ``(inner_rtol, inner_atol)`` of :mod:`.specs`, which each driver gets
through ``subproblem_solver_opts``:

* **my**  -- the stage pair, decoupling the SSN stages from the outer gate.
* **lav** -- the stage pair, which overrides the driver-forwarded one for the
  ``LavrentievSSN`` stages, and the suite's ``prox_param``.
* **alm** -- the stage pair of the SSNLinear backend.
* **admm** -- the CG pair.

The my/lav eps schedule has three forms, in precedence order:

* ``eps_fixed`` -- the fixed-eps mode of s4, s7 and s9: solve that eps cold
  (single stage) or, with ``warm_path``, via the decade continuation ending at
  it; both run under ``stop_criterion="path"`` (the catalog sets it for those
  specs, and the run's ``converged`` means every stage's backend converged).
* ``start_mode in ("cold", "warm")`` -- the s1 start-mode comparison at the
  calibrated ``eps_target = eps*``: one stage at ``eps*`` from zero, or one
  preliminary stage at the path's opening eps followed directly by
  ``eps*``.  No intermediate decade is solved, and the outer gate still ends
  the run, so ``converged`` keeps its usual meaning.
* otherwise -- the full decade continuation under the outer gate.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from ocpde.solvers import Callback
from ocpde.solvers.admm_sc import ADMMSC
from ocpde.solvers.alm import ALM
from ocpde.solvers.lavrentiev import Lavrentiev
from ocpde.solvers.moreau_yosida import MoreauYosida

from .specs import merged_opts


def _target_stages(o: dict[str, Any], eps_first: float) -> list[float]:
    """Return the cold / warm stage list at ``eps_target``.

    ``eps_first`` is the continuation's opening eps -- my's ``eps_path[0]``,
    lav's ``eps_init`` -- which the warm mode uses as its preliminary stage.
    """
    target = o["eps_target"]
    if target is None or target == "auto":
        raise ValueError(
            f"start_mode={o['start_mode']!r} needs a resolved eps_target; the "
            "harness calibrates it (solvers.calibrate.resolve_eps_target) "
            "before building the reported solver."
        )
    eps_star = float(target)
    if o["start_mode"] == "warm" and eps_first > eps_star * 1.0001:
        return [eps_first, eps_star]
    return [eps_star]


def _my_eps_path(o: dict[str, Any]) -> tuple[list[float], str]:
    """Return the eps schedule and stop criterion of the my driver."""
    if o["eps_fixed"] is None:
        if o["start_mode"] in ("cold", "warm"):
            return _target_stages(o, float(o["eps_path"][0])), o["stop_criterion"]
        return [float(e) for e in o["eps_path"]], o["stop_criterion"]
    eps_f = float(o["eps_fixed"])
    if o["warm_path"]:
        path = [float(e) for e in o["eps_path"] if e > eps_f * 1.0001]
        path.append(eps_f)
    else:
        path = [eps_f]
    return path, "path"


def build_solver(name: str, problem: Any, opts: dict[str, Any] | None,
                 *, penalty_weights: Any, complementarity_scale: float,
                 callbacks: Iterable[Callback] = ()):
    """Build a configured driver (``penalty_weights`` comes from the case).

    ``complementarity_scale`` is the ``c`` of the outer gate's control block
    and is the problem's control-cost weight ``alpha`` suite-wide (see
    :mod:`..metrics.kkt`), so every driver stops on the number the record
    tabulates.  ``callbacks`` go to the driver unchanged; they observe the run
    and are not part of its configuration.
    """
    o = merged_opts(name, opts)
    c = float(complementarity_scale)

    if name == "my":
        path, stop = _my_eps_path(o)
        sub_opts: dict[str, Any] = {
            "rtol": float(o["inner_rtol"]),
            "atol": float(o["inner_atol"]),
            "max_iter": int(o["inner_max_iter"]),
        }
        if o["gmres_sigma"] is not None:
            sub_opts["gmres_sigma"] = float(o["gmres_sigma"])
        if o["linear_solver"] is not None:
            sub_opts["linear_solver"] = str(o["linear_solver"])
        return MoreauYosida(
            problem, path,
            max_iter=len(path),
            rtol=float(o["rtol"]), atol=float(o["atol"]),
            kkt_residual_mode=o["kkt_residual_mode"],
            complementarity_scale=c,
            stop_criterion=stop,
            penalty_weights=penalty_weights,
            subproblem_solver_opts=sub_opts,
            verbose=False,
            callbacks=callbacks,
        )

    if name == "lav":
        eps_arg: Any
        eps_param: Any = None
        max_iter = int(o["max_iter"])
        if o["eps_fixed"] is None:
            stop = o["stop_criterion"]
            if o["start_mode"] in ("cold", "warm"):
                path = _target_stages(o, float(o["eps_init"]))
                # A single stage goes in as a plain float (the driver's
                # "one stage, no continuation" form).
                eps_arg = tuple(path) if len(path) > 1 else path[0]
                max_iter = max(max_iter, len(path))
            else:
                eps_arg = "geometric"
                eps_param = {"init": float(o["eps_init"]),
                             "decay": float(o["eps_decay"]),
                             "min": float(o["eps_min"])}
        else:
            eps_f = float(o["eps_fixed"])
            if o["warm_path"]:
                path = []
                e = float(o["eps_init"])
                while e > eps_f * 1.0001:
                    path.append(e)
                    e /= float(o["eps_decay"])
                path.append(eps_f)
                eps_arg = tuple(path)
                max_iter = max(max_iter, len(path))
            else:
                eps_arg = eps_f
            stop = "path"
        lav_opts: dict[str, Any] = {
            "rtol": float(o["inner_rtol"]),
            "atol": float(o["inner_atol"]),
            "max_iter": int(o["inner_max_iter"]),
            "prox_param": float(o["prox_param"]),
        }
        if o["linear_solver"] is not None:
            lav_opts["linear_solver"] = str(o["linear_solver"])
        return Lavrentiev(
            problem, eps=eps_arg, eps_update_param=eps_param,
            max_iter=max_iter,
            rtol=float(o["rtol"]), atol=float(o["atol"]),
            subproblem_solver_opts=lav_opts,
            penalty_weights=penalty_weights,
            stop_criterion=stop,
            kkt_residual_mode=o["kkt_residual_mode"],
            complementarity_scale=c,
            verbose=False,
            callbacks=callbacks,
        )

    if name == "alm":
        sub_opts: dict[str, Any] = {
            "rtol": float(o["inner_rtol"]),
            "atol": float(o["inner_atol"]),
            "max_iter": int(o["inner_max_iter"]),
        }
        if o["gmres_sigma"] is not None:
            sub_opts["gmres_sigma"] = float(o["gmres_sigma"])
        # The numeric schedule parameters belong to the built-in rules only;
        # a pinned float sigma rejects them (ALM warns and ignores).
        sigma_param = (
            {"init": float(o["sigma_init"]), "growth": float(o["sigma_growth"])}
            if o["sigma_rule"] in ("adaptive", "geometric") else None
        )
        return ALM(
            problem,
            sigma=o["sigma_rule"],
            sigma_update_param=sigma_param,
            max_iter=int(o["max_iter"]),
            rtol=float(o["rtol"]), atol=float(o["atol"]),
            subproblem_solver="auto",
            subproblem_solver_opts=sub_opts,
            penalty_weights=penalty_weights,
            stop_criterion=o["stop_criterion"],
            kkt_residual_mode=o["kkt_residual_mode"],
            complementarity_scale=c,
            verbose=False,
            callbacks=callbacks,
        )

    if name == "admm":
        return ADMMSC(
            problem,
            beta=o["beta_rule"],
            max_iter=int(o["max_iter"]),
            rtol=float(o["rtol"]), atol=float(o["atol"]),
            subproblem_solver="cg",
            subproblem_solver_opts={
                "rtol": float(o["inner_rtol"]),
                "atol": float(o["inner_atol"]),
                "max_iter": int(o["inner_max_iter"]),
            },
            penalty_weights=penalty_weights,
            stop_criterion=o["stop_criterion"],
            kkt_residual_mode=o["kkt_residual_mode"],
            complementarity_scale=c,
            verbose=False,
            callbacks=callbacks,
        )

    raise ValueError(f"unknown solver {name!r}.")
