"""The C1--C5 LaTeX ``tabular`` snippets (one builder per experiment family).

File names match the experiment ids (``<exp_id>*.tex``).  ``fmt`` (from
:mod:`experiments.common.latex`) renders non-finite cells as ``$\\infty$`` /
``--`` (diverged / stalled runs).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from experiments.common.latex import fmt, write_tabular
from experiments.common.loaders import load_rows

from . import RESULTS_ROOT, TABLES_OUT
from .style import PRECOND_LABEL, SOLVERS, label_for


# --- C1: method comparison -------------------------------------------------
# Emitted as two tabular snippets per problem, both keyed on the Method column:
#   <exp_id>_cost.tex      -- outer and inner iterations + wall time; inner
#                             iterations are SSN's Krylov steps and ADMM's
#                             u-subproblem iterations, none for Uzawa and CP
#   <exp_id>_accuracy.tex  -- relative errors, KKT residual, active fraction
# The semilinear CCD3 additionally gets a "scheme" column in the cost table
# (the recorded time scheme) and the reference-objective columns
# J_h / |J_h - J*| in the accuracy table.  CCD3's "active" column is the
# detected at-bound fraction, which under-reports there by construction (see
# problems/ccd3.py).
_C1_COST_HEADER = ["Method", "outer it.", "inner it.", "time (s)"]
_C1_ACC_HEADER = ["Method", "rel.\\,err.\\,$u$", "rel.\\,err.\\,$y$",
                  "rel.\\,err.\\,$p$", "rel.\\,KKT", "active"]
_SCHEME_LABEL = {"backward_euler": "BE", "imex": "IMEX"}


def c1(results_root, out_dir) -> list[Path]:
    paths = []
    for exp_id in ("c1_method_comparison_ccd1", "c1_method_comparison_ccd2",
                   "c1_method_comparison_ccd3"):
        rows = {r.get("solver_name"): r for r in load_rows(results_root, exp_id)}
        if not rows:
            continue
        is_semi = exp_id.endswith("_ccd3")
        cost_header = list(_C1_COST_HEADER)
        acc_header = list(_C1_ACC_HEADER)
        if is_semi:
            cost_header.insert(1, "scheme")
            acc_header += ["$J_h$", "$|J_h - J^\\ast|$"]
        cost_body, acc_body = [], []
        for s in SOLVERS:
            r = rows.get(s)
            if r is None:
                continue
            cost_row = [
                label_for(s), fmt(r.get("n_iter"), "int"),
                fmt(r.get("inner_iter_total"), "int"),
                fmt(r.get("t_solve_net_s"), "2f"),
            ]
            acc_row = [
                label_for(s),
                fmt(r.get("err_u_L2_rel"), "sci"), fmt(r.get("err_y_L2_rel"), "sci"),
                fmt(r.get("err_p_L2_rel"), "sci"),
                fmt(r.get("kkt_rel"), "sci"), fmt(r.get("active_frac_total"), "2f"),
            ]
            if is_semi:
                cost_row.insert(1, _SCHEME_LABEL.get(r.get("time_scheme"), "--"))
                acc_row += [fmt(r.get("J_h"), "sci"), fmt(r.get("J_gap"), "sci")]
            cost_body.append(cost_row)
            acc_body.append(acc_row)
        paths.append(write_tabular(out_dir / f"{exp_id}_cost.tex",
                                   cost_header, cost_body))
        paths.append(write_tabular(out_dir / f"{exp_id}_accuracy.tex",
                                   acc_header, acc_body))
    return paths


# --- C2 / C3 / C4: outer iterations vs a swept axis ------------------------
def _iter_table(results_root, exp_id, out_dir, *, axis_label, axis_key,
                axis_fmt, sort_reverse, extra_cols):
    """Write the table with one row per swept value and one n_iter column per solver.

    ``extra_cols`` is a list of ``(header, value_fn(any_row) -> cell)`` columns
    inserted before the solver columns (e.g. h and N for C2, active for C4).
    """
    rows = load_rows(results_root, exp_id)
    if not rows:
        return None
    vals = sorted({float(r[axis_key]) for r in rows if r.get(axis_key) is not None},
                  reverse=sort_reverse)
    by = {(r.get("solver_name"), float(r[axis_key])): r
          for r in rows if r.get(axis_key) is not None}

    header = [axis_label] + [h for h, _ in extra_cols] + [label_for(s) for s in SOLVERS]
    body = []
    for v in vals:
        any_row = next((by[(s, v)] for s in SOLVERS if (s, v) in by), None)
        line = [axis_fmt(v)] + [vfn(any_row) for _, vfn in extra_cols]
        for s in SOLVERS:
            r = by.get((s, v))
            if r is None:
                line.append("--")
            else:
                star = "" if r.get("converged") else r"\,*"
                line.append(fmt(r.get("n_iter"), "int") + star)
        body.append(line)
    return write_tabular(out_dir / f"{exp_id}.tex", header, body)


def c2(results_root, out_dir) -> list[Path]:
    def _h(L_row):
        return f"$2^{{-{int(L_row['discret_level'])}}}$" if L_row else "--"

    def _n(any_row):
        return fmt(any_row.get("n_dof_state"), "int") if any_row else "--"

    out = []
    for exp_id in ("c2_mesh_independence", "c2_mesh_independence_ccd2",
                   "c2_mesh_independence_ccd3"):
        p = _iter_table(results_root, exp_id, out_dir, axis_label="$L$",
                        axis_key="discret_level",
                        axis_fmt=lambda v: str(int(v)), sort_reverse=False,
                        extra_cols=[("$h$", _h), ("$N$", _n)])
        if p is not None:
            out.append(p)
    return out


def c3(results_root, out_dir) -> list[Path]:
    out = []
    for exp_id in ("c3_regularization", "c3_regularization_ccd2",
                   "c3_regularization_ccd3"):
        p = _iter_table(results_root, exp_id, out_dir, axis_label=r"$\alpha$",
                        axis_key="alpha", axis_fmt=lambda v: fmt(v, "sci"),
                        sort_reverse=True, extra_cols=[])
        if p is not None:
            out.append(p)
    return out


def c4(results_root, out_dir) -> list[Path]:
    def _act(any_row):
        return fmt(any_row.get("active_frac_exact"), "2f") if any_row else "--"

    out = []
    for exp_id in ("c4_constraint_activity", "c4_constraint_activity_ccd2",
                   "c4_constraint_activity_ccd3"):
        p = _iter_table(results_root, exp_id, out_dir, axis_label="$u_b$",
                        axis_key="upper_bound", axis_fmt=lambda v: fmt(v, "2f"),
                        sort_reverse=True, extra_cols=[("active", _act)])
        if p is not None:
            out.append(p)
    return out


# --- C5: preconditioning on/off --------------------------------------------
_C5_SOLVERS = ("ssn_exact", "uzawa")
_C5_PRECONDS = ("default", "none")
_C5_HEADER = ["Method", "precond.", "outer it.", "inner it.", "time (s)",
              "rel.\\,err.\\,$u$", "rel.\\,KKT", "conv."]


def c5(results_root, out_dir) -> list[Path]:
    paths = []
    for exp_id in ("c5_preconditioning", "c5_preconditioning_ccd2",
                   "c5_preconditioning_ccd3"):
        rows = load_rows(results_root, exp_id)
        if not rows:
            continue
        by = {(r.get("solver_name"), r.get("precond")): r for r in rows}
        body = []
        for s in _C5_SOLVERS:
            for pre in _C5_PRECONDS:
                r = by.get((s, pre))
                if r is None:
                    continue
                body.append([
                    label_for(s), PRECOND_LABEL[pre],
                    fmt(r.get("n_iter"), "int"),
                    fmt(r.get("inner_iter_total"), "int"),
                    fmt(r.get("t_solve_net_s"), "2f"), fmt(r.get("err_u_L2_rel"), "sci"),
                    fmt(r.get("kkt_rel"), "sci"),
                    r"\checkmark" if r.get("converged") else r"$\times$",
                ])
        if body:
            paths.append(write_tabular(out_dir / f"{exp_id}.tex", _C5_HEADER, body))
    return paths


_BUILDERS = (c1, c2, c3, c4, c5)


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
