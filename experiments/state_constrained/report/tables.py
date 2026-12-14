"""LaTeX ``tabular`` snippets for the suite's experiments.

Builders read ``master.csv`` rows via :mod:`experiments.common.loaders` and
emit ``\\input``-able snippets through :func:`experiments.common.latex.
write_tabular`.  A builder whose experiment has no results yet is silently
skipped by :func:`make_all`.

Every "rel. err." column is the relative ``L^2(Omega)`` distance to the
solution of the continuous problem (``err_*_L2cont_rel``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from experiments.common.latex import fmt, write_tabular
from experiments.common.loaders import fit_loglog_slope, load_rows

from . import RESULTS_ROOT, TABLES_OUT
from .style import INNER_KIND, LABELS, variant_label, variant_order


def _start_of(r: dict[str, Any]) -> str:
    return str(r.get("start_mode") or "")


def _by_variant(rows: list[dict[str, Any]]
                ) -> list[tuple[tuple[str, str], dict[str, Any]]]:
    """Return ``[((solver, start_mode), row)]`` in presentation order (s1)."""
    by = {(r["solver_name"], _start_of(r)): r
          for r in rows if r.get("solver_name")}
    return [(key, by[key]) for key in variant_order(by)]


def _final_param(name: str, r: dict[str, Any]) -> str:
    if name in ("my", "lav"):
        return fmt(r.get("eps_final"), "sci")
    if name == "alm":
        return fmt(r.get("sigma_final"), "sci")
    return fmt(r.get("beta_final"), "sci")


def _mark_unconverged(cell: str, r: dict[str, Any]) -> str:
    return cell if r.get("converged") else cell + r"$^{\dagger}$"


# --- s1: cost + accuracy ----------------------------------------------------
# One row per variant: my and lav appear twice, cold and warm, at the same
# calibrated eps*.  The eps* calibration cost (``t_calib_s``) is not in
# "time [s]" -- it is the harness's, shared by both start modes.
def s1_cost_table(results_root: Path, out_dir: Path, exp_id: str,
                  out_name: str) -> Path | None:
    variants = _by_variant(load_rows(results_root, exp_id))
    if not variants:
        return None
    header = ["Method", "outer", "inner", "inner kind",
              "final param.", "time [s]"]
    body = []
    for (name, start), r in variants:
        body.append([
            variant_label(name, start),
            _mark_unconverged(fmt(r.get("n_iter"), "int"), r),
            fmt(r.get("inner_iter_total"), "int"),
            INNER_KIND[name],
            _final_param(name, r),
            fmt(r.get("t_solve_net_s"), "2f"),
        ])
    return write_tabular(out_dir / out_name, header, body)


def s1_accuracy_table_scd1(results_root: Path, out_dir: Path) -> Path | None:
    variants = _by_variant(load_rows(results_root, "s1_method_comparison_scd1"))
    if not variants:
        return None
    header = ["Method", r"rel.\ err.\ $u$", r"rel.\ err.\ $y$",
              r"rel.\ err.\ $p$", r"rel.\ KKT", r"$\mu(\Omega_R\cup\Gamma)$"]
    body = []
    for (name, start), r in variants:
        body.append([
            variant_label(name, start),
            fmt(r.get("err_u_L2cont_rel"), "sci"),
            fmt(r.get("err_y_L2cont_rel"), "sci"),
            fmt(r.get("err_p_L2cont_rel"), "sci"),
            fmt(r.get("kkt_rel"), "sci"),
            fmt(r.get("mu_mass_total"), "g"),
        ])
    return write_tabular(out_dir / "s1_accuracy_scd1.tex", header, body)


def s1_accuracy_table_scd2(results_root: Path,
                           out_dir: Path) -> Path | None:
    variants = _by_variant(
        load_rows(results_root, "s1_method_comparison_scd2"))
    if not variants:
        return None
    header = ["Method", r"$J_h$", r"rel.\ dist.\ to $y_d$",
              r"$\|u\|_{L^2(Q)}$", r"viol$_\infty$", r"rel.\ KKT"]
    body = []
    for (name, start), r in variants:
        body.append([
            variant_label(name, start),
            fmt(r.get("J_h"), "sci"),
            fmt(r.get("rel_dist_yd"), "sci"),
            fmt(r.get("u_norm_W"), "g"),
            fmt(r.get("feas_violation"), "sci"),
            fmt(r.get("kkt_rel"), "sci"),
        ])
    return write_tabular(out_dir / "s1_accuracy_scd2.tex", header, body)


# --- s1: what the start-mode comparison costs -------------------------------
def s1_start_mode_table(results_root: Path, out_dir: Path, exp_id: str,
                        out_name: str) -> Path | None:
    """Write the my/lav cold vs. warm SSN iterations and time at the same eps*.

    ``calib.`` is the continuation that measured ``eps*`` -- the price of
    knowing which eps suffices, paid once and shared by both rows.
    """
    variants = [(key, r) for key, r in _by_variant(load_rows(results_root, exp_id))
                if key[0] in ("my", "lav") and key[1]]
    if not variants:
        return None
    header = ["Method", "start", r"$\varepsilon^\ast$", "stages",
              "SSN it.", "time [s]", "calib. SSN it.", "calib. time [s]"]
    body = []
    for (name, start), r in variants:
        body.append([
            LABELS[name], start,
            fmt(r.get("eps_target") or r.get("eps_final"), "sci"),
            _mark_unconverged(fmt(r.get("n_iter"), "int"), r),
            fmt(r.get("inner_iter_total"), "int"),
            fmt(r.get("t_solve_net_s"), "2f"),
            fmt(r.get("n_calib_inner"), "int"),
            fmt(r.get("t_calib_s"), "2f"),
        ])
    return write_tabular(out_dir / out_name, header, body)


# --- s2: mesh/time-independence pivots --------------------------------------
def _iter_pivot(results_root: Path, out_dir: Path, exp_id: str, axis: str,
                axis_header: str, out_name: str,
                solvers: tuple[str, ...] = ("alm", "admm")) -> Path | None:
    rows = load_rows(results_root, exp_id)
    if not rows:
        return None
    values = sorted({r[axis] for r in rows if r.get(axis) is not None})
    header = [axis_header] + [LABELS[s] for s in solvers]
    body = []
    for v in values:
        line = [fmt(v, "int" if axis in ("discret_level", "n_t") else "g")]
        for s in solvers:
            match = [r for r in rows
                     if r.get("solver_name") == s and r.get(axis) == v]
            if match:
                line.append(_mark_unconverged(
                    fmt(match[0].get("n_iter"), "int"), match[0]))
            else:
                line.append("--")
        body.append(line)
    return write_tabular(out_dir / out_name, header, body)


# --- s6: discretization-error rates ----------------------------------------
def s6_rate_table(results_root: Path, out_dir: Path) -> Path | None:
    rows = [r for r in load_rows(results_root, "s6_discretization_error_scd1")
            if r.get("solver_name") == "alm"]
    if not rows:
        return None
    rows.sort(key=lambda r: r["discret_level"])
    header = [r"$h$", r"$\|y-y_h\|_{L^2}$", r"$\|u-u_h\|_{L^2}$",
              r"$\|p-p_h\|_{L^2}$"]
    body = []
    for r in rows:
        body.append([
            fmt(r.get("h"), "sci"),
            fmt(r.get("err_y_L2cont_abs"), "sci"),
            fmt(r.get("err_u_L2cont_abs"), "sci"),
            fmt(r.get("err_p_L2cont_abs"), "sci"),
        ])
    hs = [r["h"] for r in rows]
    rates = []
    for col in ("err_y_L2cont_abs", "err_u_L2cont_abs", "err_p_L2cont_abs"):
        ys = [r[col] for r in rows]
        ok = [(x, y) for x, y in zip(hs, ys) if y and y > 0]
        rates.append(fit_loglog_slope([x for x, _ in ok], [y for _, y in ok])
                     if len(ok) >= 2 else float("nan"))
    body.append(["rate"] + [fmt(v, "2f") for v in rates])
    return write_tabular(out_dir / "s6_rates_scd1.tex", header, body)


# --- s10: terminal accuracy per penalty at a fixed outer budget --------------
# One table per (problem, solver); rows are the penalty grid, numeric ascending
# with the adaptive rule last.  Every run spends the same outer budget with the
# stop disabled (rtol = 0), so the accuracy columns compare at equal outer work
# and the usual non-convergence dagger would mark every row -- it is omitted.
# The inner-iteration and time columns are the caveat to "equal work": a fixed
# outer budget is not a fixed cost, since the penalty scales the inner solves.
_S10_COLS = {"alm": ("sigma_rule", "sigma_final", r"$\sigma$", "SSN it."),
             "admm": ("beta_rule", "beta_final", r"$\beta$", "CG it.")}


def s10_penalty_table(results_root: Path, out_dir: Path, problem: str,
                      solver: str, out_name: str) -> Path | None:
    key, final_key, sym, inner_label = _S10_COLS[solver]
    rows = [r for r in load_rows(results_root, f"s10_penalty_sensitivity_{problem}")
            if r.get("solver_name") == solver and r.get(key) not in (None, "")]
    if not rows:
        return None
    rows.sort(key=lambda r: (1, 0.0) if r.get(key) == "adaptive"
              else (0, float(r[key])))
    scd1 = problem == "scd1"
    header = [sym, "final"]
    if scd1:
        header += [r"rel.\ err.\ $y$", r"rel.\ err.\ $u$", r"rel.\ err.\ $p$"]
    header += [r"rel.\ KKT", r"rel.\ $r_p$", r"rel.\ $r_d$",
               inner_label, "time [s]"]
    body = []
    for r in rows:
        v = r.get(key)
        line = ["adaptive" if v == "adaptive" else fmt(v, "g"),
                fmt(r.get(final_key), "g")]
        if scd1:
            line += [fmt(r.get("err_y_L2cont_rel"), "sci"),
                     fmt(r.get("err_u_L2cont_rel"), "sci"),
                     fmt(r.get("err_p_L2cont_rel"), "sci")]
        line += [fmt(r.get("kkt_rel"), "sci"),
                 fmt(r.get("primal_rel_final"), "sci"),
                 fmt(r.get("dual_rel_final"), "sci"),
                 fmt(r.get("inner_iter_total"), "int"),
                 fmt(r.get("t_solve_net_s"), "2f")]
        body.append(line)
    return write_tabular(out_dir / out_name, header, body)


def make_all(
    results_root: Optional[Any] = None, out_dir: Optional[Any] = None,
) -> list[Path]:
    """Build every table that has data; return the written paths."""
    root = Path(results_root or RESULTS_ROOT)
    out_dir = Path(out_dir or TABLES_OUT)
    out = [
        s1_cost_table(root, out_dir, "s1_method_comparison_scd1",
                      "s1_cost_scd1.tex"),
        s1_cost_table(root, out_dir, "s1_method_comparison_scd2",
                      "s1_cost_scd2.tex"),
        s1_accuracy_table_scd1(root, out_dir),
        s1_accuracy_table_scd2(root, out_dir),
        s1_start_mode_table(root, out_dir, "s1_method_comparison_scd1",
                            "s1_start_mode_scd1.tex"),
        s1_start_mode_table(root, out_dir, "s1_method_comparison_scd2",
                            "s1_start_mode_scd2.tex"),
        _iter_pivot(root, out_dir, "s2_mesh_independence_scd1",
                    "discret_level", r"$L$", "s2_iters_scd1.tex"),
        _iter_pivot(root, out_dir, "s2_mesh_independence_scd2",
                    "discret_level", r"$L$", "s2_iters_scd2.tex"),
        _iter_pivot(root, out_dir, "s2_time_independence_scd2", "n_t",
                    r"$n_t$", "s2_iters_tau_scd2.tex"),
        s6_rate_table(root, out_dir),
        s10_penalty_table(root, out_dir, "scd1", "alm",
                          "s10_penalty_alm_scd1.tex"),
        s10_penalty_table(root, out_dir, "scd1", "admm",
                          "s10_penalty_admm_scd1.tex"),
        s10_penalty_table(root, out_dir, "scd2", "alm",
                          "s10_penalty_alm_scd2.tex"),
        s10_penalty_table(root, out_dir, "scd2", "admm",
                          "s10_penalty_admm_scd2.tex"),
    ]
    return [p for p in out if p is not None]
