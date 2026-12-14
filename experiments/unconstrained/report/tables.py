"""The e1--e6 LaTeX ``tabular`` snippets (one builder per experiment family).

File names match the experiment ids (``<exp_id>*.tex``).  ``fmt`` (from
:mod:`experiments.common.latex`) renders non-finite cells as ``$\\infty$`` /
``--`` (diverged / stalled runs).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from experiments.common.latex import fmt, write_tabular
from experiments.common.loaders import fit_loglog_slope, load_rows

from . import RESULTS_ROOT, TABLES_OUT
from .style import (
    NL_SOLVERS, PRECOND_LABEL, RULE_LABEL, SOLVERS, iterations, label_for,
)


def _step(r: dict) -> str:
    s = r.get("stepsize_rule")
    return RULE_LABEL.get(s, s) if s else "--"


def _work(value) -> str:
    """Return an integer work cell, ``--`` for a method that does none of that work."""
    return fmt(value, "int") if value else "--"


def _vcycles(r: dict) -> str:
    """Return the V-cycles per sweep over the time slabs (the record counts slabs)."""
    n = r.get("n_vcycles")
    return _work(n / (r.get("n_t") or 1) if n else n)


# --- e1: method comparison -------------------------------------------------
# The work columns of experiments.common.counts: outer and inner iterations
# (the Krylov steps of MINRES, CG and a Newton step), V-cycles per sweep over
# the time slabs (``n_vcycles / n_t``) and exact PDE solves; ``--`` where a
# method does none of that work.
_E1_COST_HEADER = ["Method", "step", "outer it.", "inner it.", "V-cycles",
                   "PDE solves", "time (s)"]
_E1_ACC_HEADER = ["Method", "rel.\\,err.\\,$u$", "rel.\\,err.\\,$y$",
                  "rel.\\,err.\\,$p$", "rel.\\,KKT"]


def e1(results_root, out_dir) -> list[Path]:
    paths = []
    for stem, exp_id in (("elliptic", "e1_method_comparison_elliptic"),
                         ("parabolic", "e1_method_comparison_parabolic")):
        rows = {r.get("solver_name"): r for r in load_rows(results_root, exp_id)}
        if not rows:
            continue
        cost_body, acc_body = [], []
        for s in SOLVERS:
            r = rows.get(s)
            if r is None:
                continue
            star = "" if r.get("converged") else r"\,*"
            cost_body.append([
                label_for(s), _step(r),
                fmt(r.get("n_iter"), "int") + star,
                _work(r.get("inner_iter_total")), _vcycles(r),
                _work(r.get("n_pde_solves")),
                fmt(r.get("t_solve_net_s"), "2f"),
            ])
            acc_body.append([
                label_for(s),
                fmt(r.get("err_u_L2_rel"), "sci"), fmt(r.get("err_y_L2_rel"), "sci"),
                fmt(r.get("err_p_L2_rel"), "sci"), fmt(r.get("kkt_rel"), "sci"),
            ])
        paths.append(write_tabular(out_dir / f"e1_method_comparison_{stem}_cost.tex",
                                   _E1_COST_HEADER, cost_body))
        paths.append(write_tabular(out_dir / f"e1_method_comparison_{stem}_accuracy.tex",
                                   _E1_ACC_HEADER, acc_body))
    return paths


# --- e2 / e3: iterations vs a swept axis -----------------------------------
def _iter_table(results_root, exp_id, out_dir, *, axis_label, axis_key,
                axis_fmt, sort_reverse, extra_cols, solvers=SOLVERS):
    """Write a table with a row per swept value and a column per solver."""
    rows = load_rows(results_root, exp_id)
    if not rows:
        return None
    vals = sorted({float(r[axis_key]) for r in rows if r.get(axis_key) is not None},
                  reverse=sort_reverse)
    by = {(r.get("solver_name"), float(r[axis_key])): r
          for r in rows if r.get(axis_key) is not None}

    header = [axis_label] + [h for h, _ in extra_cols] + [label_for(s) for s in solvers]
    body = []
    for v in vals:
        any_row = next((by[(s, v)] for s in solvers if (s, v) in by), None)
        line = [axis_fmt(v)] + [vfn(any_row) for _, vfn in extra_cols]
        for s in solvers:
            r = by.get((s, v))
            if r is None:
                line.append("--")
            else:
                star = "" if r.get("converged") else r"\,*"
                line.append(fmt(iterations(r), "int") + star)
        body.append(line)
    return write_tabular(out_dir / f"{exp_id}.tex", header, body)


def e2(results_root, out_dir) -> list[Path]:
    def _h(L_row):
        return f"$2^{{-{int(L_row['discret_level'])}}}$" if L_row else "--"

    def _n(any_row):
        return fmt(any_row.get("n_dof_state"), "int") if any_row else "--"

    out = []
    for exp_id in ("e2_mesh_independence_elliptic", "e2_mesh_independence_parabolic"):
        p = _iter_table(results_root, exp_id, out_dir, axis_label="$L$",
                        axis_key="discret_level",
                        axis_fmt=lambda v: str(int(v)), sort_reverse=False,
                        extra_cols=[("$h$", _h), ("$N$", _n)])
        if p is not None:
            out.append(p)
    return out


def _tau_cell(any_row):
    """``tau = T / n_t`` of a summary row, as a scientific-notation cell."""
    if not any_row or not any_row.get("n_t"):
        return "--"
    t_final = float(any_row.get("t_final") or 1.0)
    return fmt(t_final / int(any_row["n_t"]), "sci")


def e2_time(results_root, out_dir, *, exp_id="e2_time_independence_parabolic",
            solvers=SOLVERS) -> list[Path]:
    """Write the temporal e2 table: a row per n_t (with tau), a column per solver."""
    p = _iter_table(results_root, exp_id, out_dir, axis_label="$n_t$",
                    axis_key="n_t", axis_fmt=lambda v: str(int(v)),
                    sort_reverse=False, extra_cols=[(r"$\tau$", _tau_cell)],
                    solvers=solvers)
    return [p] if p is not None else []


def e3(results_root, out_dir) -> list[Path]:
    out = []
    for exp_id in ("e3_regularization_elliptic", "e3_regularization_parabolic"):
        p = _iter_table(results_root, exp_id, out_dir, axis_label=r"$\alpha$",
                        axis_key="alpha", axis_fmt=lambda v: fmt(v, "sci"),
                        sort_reverse=True, extra_cols=[])
        if p is not None:
            out.append(p)
    return out


# --- e4: MINRES preconditioning on/off -------------------------------------
# No PDE-solves column: e4's solvers iterate on the coupled KKT / Newton system
# and run no exact forward or adjoint solve.
_E4_HEADER = ["precond.", "inner it.", "time (s)",
              "rel.\\,err.\\,$u$", "rel.\\,KKT", "conv."]


def e4(results_root, out_dir) -> list[Path]:
    paths = []
    for stem, exp_id in (("elliptic", "e4_preconditioning_elliptic"),
                         ("parabolic", "e4_preconditioning_parabolic")):
        rows = {r.get("precond"): r for r in load_rows(results_root, exp_id)}
        if not rows:
            continue
        body = []
        for pre in ("default", "none"):
            r = rows.get(pre)
            if r is None:
                continue
            body.append([
                PRECOND_LABEL[pre], fmt(r.get("inner_iter_total"), "int"),
                fmt(r.get("t_solve_net_s"), "2f"),
                fmt(r.get("err_u_L2_rel"), "sci"), fmt(r.get("kkt_rel"), "sci"),
                r"\checkmark" if r.get("converged") else r"$\times$",
            ])
        if body:
            paths.append(write_tabular(out_dir / f"{exp_id}.tex", _E4_HEADER, body))
    return paths


# --- e5: line-search step-size comparison ----------------------------------
_E5_HEADER = ["Method", "step", "outer it.", "time (s)"]


def e5(results_root, out_dir) -> list[Path]:
    paths = []
    for stem, exp_id in (("elliptic", "e5_linesearch_elliptic"),
                         ("parabolic", "e5_linesearch_parabolic")):
        rows = load_rows(results_root, exp_id)
        if not rows:
            continue
        body = []
        for s in ("gd", "ncg", "lbfgs"):
            for rule in ("armijo", "wolfe", "bb1", "bb2"):
                m = [r for r in rows if r.get("solver_name") == s
                     and r.get("stepsize_rule") == rule]
                if not m:
                    continue
                r = m[0]
                star = "" if r.get("converged") else r"\,*"
                body.append([label_for(s), RULE_LABEL.get(rule, rule),
                             fmt(r.get("n_iter"), "int") + star,
                             fmt(r.get("t_solve_net_s"), "2f")])
        if body:
            paths.append(write_tabular(out_dir / f"e5_linesearch_{stem}.tex",
                                       _E5_HEADER, body))
    return paths


# --- e6: discretization rates (rows = field, cols = L, last col = slope) ----
_E6_FIELDS = (("u", "err_u_L2_rel"), ("y", "err_y_L2_rel"), ("p", "err_p_L2_rel"))


def _e6_table(results_root, exp_id, out_dir, *, axis_key, axis_is_level,
              solver="cg", extra_fields=()):
    """Write a table: a row per field, a column per resolution, the fitted rate last.

    ``extra_fields`` appends additional ``(symbol, column)`` rows -- e.g. the
    semilinear objective gap ``|J_h - J^*|``.
    """
    rows = [r for r in load_rows(results_root, exp_id)
            if r.get("solver_name") == solver and r.get(axis_key) is not None]
    if not rows:
        return None
    vals = sorted({int(r[axis_key]) for r in rows})
    if axis_is_level:
        hs = [2.0 ** (-v) for v in vals]
        head_vals = [f"$2^{{-{v}}}$" for v in vals]
    else:  # temporal: tau = T / n_t
        t_final = float(rows[0].get("t_final", 1.0))
        hs = [t_final / v for v in vals]
        head_vals = [fmt(t_final / v, "sci") for v in vals]
    by = {(r.get("solver_name"), int(r[axis_key])): r for r in rows}

    header = ["field"] + head_vals + ["rate"]
    body = []
    for sym, col in tuple(_E6_FIELDS) + tuple(extra_fields):
        cells, errs, xs = [], [], []
        for h, v in zip(hs, vals):
            r = by.get((solver, v))
            e = r.get(col) if r else None
            cells.append(fmt(e, "sci") if e is not None else "--")
            if e is not None and e > 0:
                errs.append(float(e)); xs.append(h)
        slope = fit_loglog_slope(xs, errs) if len(xs) >= 2 else float("nan")
        body.append([f"${sym}$"] + cells + [fmt(slope, "2f")])
    return write_tabular(out_dir / f"{exp_id}.tex", header, body)


def e6(results_root, out_dir) -> list[Path]:
    paths = []
    for exp_id in ("e6_discretization_error_elliptic",
                   "e6_discretization_error_parabolic"):
        p = _e6_table(results_root, exp_id, out_dir,
                      axis_key="discret_level", axis_is_level=True)
        if p is not None:
            paths.append(p)
    p = _e6_table(results_root, "e6_temporal_error_parabolic", out_dir,
                  axis_key="n_t", axis_is_level=False)
    if p is not None:
        paths.append(p)
    return paths


# ===========================================================================
# Semilinear (UCD3) companions -- same families, solvers newton/gd/ncg/lbfgs.
# ===========================================================================
# Accuracy gains the discrete objective ``J_h = \tau\,J(y_h,u_h)`` and its gap
# to the reference optimum ``J^*`` (the record's ``J_star``).
_E1S_ACC_HEADER = ["Method", "rel.\\,err.\\,$u$", "rel.\\,err.\\,$y$",
                   "rel.\\,err.\\,$p$", "rel.\\,KKT", "$J_h$",
                   "$|J_h - J^\\ast|$"]


def e1_semilinear(results_root, out_dir) -> list[Path]:
    rows = {r.get("solver_name"): r
            for r in load_rows(results_root, "e1_method_comparison_semilinear")}
    if not rows:
        return []
    cost_body, acc_body = [], []
    for s in NL_SOLVERS:
        r = rows.get(s)
        if r is None:
            continue
        star = "" if r.get("converged") else r"\,*"
        cost_body.append([
            label_for(s), _step(r),
            fmt(r.get("n_iter"), "int") + star,
            _work(r.get("inner_iter_total")), _vcycles(r),
            _work(r.get("n_pde_solves")),
            fmt(r.get("t_solve_net_s"), "2f"),
        ])
        acc_body.append([
            label_for(s),
            fmt(r.get("err_u_L2_rel"), "sci"), fmt(r.get("err_y_L2_rel"), "sci"),
            fmt(r.get("err_p_L2_rel"), "sci"), fmt(r.get("kkt_rel"), "sci"),
            fmt(r.get("J_h"), "sci"), fmt(r.get("J_gap"), "sci"),
        ])
    return [
        write_tabular(out_dir / "e1_method_comparison_semilinear_cost.tex",
                      _E1_COST_HEADER, cost_body),
        write_tabular(out_dir / "e1_method_comparison_semilinear_accuracy.tex",
                      _E1S_ACC_HEADER, acc_body),
    ]


def e2_semilinear(results_root, out_dir) -> list[Path]:
    def _h(L_row):
        return f"$2^{{-{int(L_row['discret_level'])}}}$" if L_row else "--"

    def _n(any_row):
        return fmt(any_row.get("n_dof_state"), "int") if any_row else "--"

    p = _iter_table(results_root, "e2_mesh_independence_semilinear", out_dir,
                    axis_label="$L$", axis_key="discret_level",
                    axis_fmt=lambda v: str(int(v)), sort_reverse=False,
                    extra_cols=[("$h$", _h), ("$N$", _n)], solvers=NL_SOLVERS)
    return [p] if p is not None else []


def e2_time_semilinear(results_root, out_dir) -> list[Path]:
    return e2_time(results_root, out_dir,
                   exp_id="e2_time_independence_semilinear", solvers=NL_SOLVERS)


def e3_semilinear(results_root, out_dir) -> list[Path]:
    p = _iter_table(results_root, "e3_regularization_semilinear", out_dir,
                    axis_label=r"$\alpha$", axis_key="alpha",
                    axis_fmt=lambda v: fmt(v, "sci"), sort_reverse=True,
                    extra_cols=[], solvers=NL_SOLVERS)
    return [p] if p is not None else []


_E4S_HEADER = ["precond.", "outer it.", "$\\Sigma$ inner it.",
               "time (s)", "rel.\\,err.\\,$u$", "rel.\\,KKT", "conv."]


def e4_semilinear(results_root, out_dir) -> list[Path]:
    rows = {r.get("precond"): r
            for r in load_rows(results_root, "e4_preconditioning_semilinear")
            if r.get("solver_name") == "newton"}
    if not rows:
        return []
    body = []
    for pre in ("default", "none"):
        r = rows.get(pre)
        if r is None:
            continue
        body.append([
            PRECOND_LABEL[pre], fmt(r.get("n_iter"), "int"),
            fmt(r.get("inner_iter_total"), "int"),
            fmt(r.get("t_solve_net_s"), "2f"),
            fmt(r.get("err_u_L2_rel"), "sci"), fmt(r.get("kkt_rel"), "sci"),
            r"\checkmark" if r.get("converged") else r"$\times$",
        ])
    if not body:
        return []
    return [write_tabular(out_dir / "e4_preconditioning_semilinear.tex",
                          _E4S_HEADER, body)]


def e5_semilinear(results_root, out_dir) -> list[Path]:
    rows = load_rows(results_root, "e5_linesearch_semilinear")
    if not rows:
        return []
    body = []
    for s in ("gd", "ncg", "lbfgs"):
        for rule in ("armijo", "wolfe", "bb1", "bb2"):
            m = [r for r in rows if r.get("solver_name") == s
                 and r.get("stepsize_rule") == rule]
            if not m:
                continue
            r = m[0]
            star = "" if r.get("converged") else r"\,*"
            body.append([label_for(s), RULE_LABEL.get(rule, rule),
                         fmt(r.get("n_iter"), "int") + star,
                         fmt(r.get("t_solve_net_s"), "2f")])
    if not body:
        return []
    return [write_tabular(out_dir / "e5_linesearch_semilinear.tex",
                          _E5_HEADER, body)]


def e6_semilinear(results_root, out_dir) -> list[Path]:
    paths = []
    j_row = (("|J_h - J^\\ast|", "J_gap"),)
    p = _e6_table(results_root, "e6_discretization_error_semilinear", out_dir,
                  axis_key="discret_level", axis_is_level=True,
                  solver="newton", extra_fields=j_row)
    if p is not None:
        paths.append(p)
    p = _e6_table(results_root, "e6_temporal_error_semilinear", out_dir,
                  axis_key="n_t", axis_is_level=False,
                  solver="newton", extra_fields=j_row)
    if p is not None:
        paths.append(p)
    return paths


_BUILDERS = (e1, e2, e2_time, e3, e4, e5, e6,
             e1_semilinear, e2_semilinear, e2_time_semilinear, e3_semilinear,
             e4_semilinear, e5_semilinear, e6_semilinear)


def make_all(
    results_root: Optional[Any] = None, out_dir: Optional[Any] = None,
) -> list[Path]:
    """Build every table that has data; return the written paths."""
    results_root = Path(results_root or RESULTS_ROOT)
    out_dir = Path(out_dir or TABLES_OUT)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for builder in _BUILDERS:
        paths.extend(builder(results_root, out_dir))
    return paths
