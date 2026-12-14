"""The s1--s10 PDF figures.

One builder per experiment family; each reads its experiment's ``master.csv``
(and, where per-iteration traces or multiplier profiles are needed, the run
JSONs) and writes a vector PDF into ``figures/``.  A builder whose experiment
has no results yet returns ``None`` and is skipped by :func:`make_all`.
Non-converged runs are drawn with hollow markers.

The s1 convergence curves come from the per-run ``convergence_trace`` and are
grouped by iteration unit -- the two regularization drivers over their inner
SSN steps (``s1_inner_*``), the two multiplier drivers over their outer
iterations (``s1_outer_*``) -- so no panel mixes iteration semantics.  The
``s1_inner_*`` panels carry two curves per driver, its cold and warm start at
the same ``eps*``, in the solver's colour and distinguished by line style and
marker.  The multiplier drivers' ``s1_outer_*_iter`` panels are log--log;
every other panel keeps a linear abscissa.

The ``s2_kkt_*`` figures read the s2 traces the same way, but colour by
resolution instead of by solver (one figure per solver, one curve per mesh /
time level): mesh independence shows as the collapse of those histories onto
a single curve.  The companion ``s2_pd_*`` panels put the same runs' own
primal--dual gap ``max(r_p, r_d)`` on that abscissa.  The s2 sweeps stop on
that gap, so it is the ``s2_pd_*`` panels that carry the tolerance line as the
gate; the ``s2_kkt_*`` panels draw the same level for reference.  The terminal
counts themselves are tabulated (``s2_iters_*``), not plotted.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np

from experiments.common.loaders import load_rows, load_run_jsons, load_traces
from experiments.common.plotstyle import (
    DASHED_HANDLELENGTH, FIGSIZE, apply_style, markevery,
)

from . import FIGURES_ROOT, RESULTS_ROOT
from .style import (
    COLORS, DASHED_MARKERS, LABELS, MARKERS, ORDER, START_LINESTYLES,
    level_colors, variant_label, variant_marker, variant_order,
)

apply_style()

import matplotlib.pyplot as plt  # noqa: E402  (after apply_style)
from matplotlib.lines import Line2D  # noqa: E402


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _split_conv(pts: list[tuple[float, float, bool]]):
    """Return the (x, y) arrays of the line and of the (non-)converged markers."""
    pts = sorted(pts, key=lambda t: t[0])
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    conv = [(x, y) for x, y, c in pts if c]
    nonc = [(x, y) for x, y, c in pts if not c]
    return xs, ys, conv, nonc


def _series_plot(ax, rows: list[dict[str, Any]], solvers, x_key: str,
                 y_key: str, *, linestyle: str = "-", markers=MARKERS,
                 label_suffix: str = "") -> None:
    for name in solvers:
        pts = [(float(r[x_key]), float(r[y_key]), bool(r.get("converged")))
               for r in rows
               if r.get("solver_name") == name
               and r.get(x_key) is not None and r.get(y_key) is not None]
        if not pts:
            continue
        xs, ys, conv, nonc = _split_conv(pts)
        marker = markers[name]
        ax.plot(xs, ys, linestyle, color=COLORS[name])
        # The legend entry carries the line and the marker together.
        ax.plot([], [], linestyle, marker=marker, color=COLORS[name],
                label=LABELS[name] + label_suffix)
        if conv:
            ax.plot(*zip(*conv), linestyle="none", marker=marker,
                    color=COLORS[name])
        if nonc:
            ax.plot(*zip(*nonc), linestyle="none", marker=marker,
                    markerfacecolor="none", color=COLORS[name])


def _dyadic_xticks(ax, values) -> None:
    """Put the major x ticks on the dyadic ``values``, labelled ``2^{-k}``."""
    vals = sorted({float(v) for v in values})
    ax.set_xticks(vals)
    ax.set_xticklabels([rf"$2^{{-{int(round(-np.log2(v)))}}}$" for v in vals])
    ax.xaxis.set_minor_locator(plt.NullLocator())


# --- s1: convergence of the reported quantities -----------------------------
# Grouped by iteration unit: my/lav advance by inner SSN Newton steps along
# their eps-path (its terminal stage is the eps that reaches the outer
# tolerance), alm/admm by outer multiplier updates.  The last field selects a
# log iteration axis; the net-time axis stays linear for both groups.
_S1_GROUPS = (
    ("inner", ("my", "lav"), "SSN iteration", False),
    ("outer", ("alm", "admm"), "iteration", True),
)
_S1_METRICS = (
    ("err_u_rel", r"$\|u^k - u^\ast\|/\|u^\ast\|$", "erru"),
    ("err_y_rel", r"$\|y^k - y^\ast\|/\|y^\ast\|$", "erry"),
    ("err_p_rel", r"$\|p^k - p^\ast\|/\|p^\ast\|$", "errp"),
    ("kkt_rel", "relative KKT residual", "kkt"),
)
_S1_XAXES = (("iter", "iter"), ("t_s", "time"))


def _trace_series(trace: list[dict[str, Any]], x_key: str, y_key: str, *,
                  positive_x: bool = False):
    """Return ``(xs, ys)`` without non-positive / non-finite points (log y axis).

    ``positive_x`` drops a non-positive abscissa as well, for a log ``x``.
    """
    xs, ys = [], []
    for rec in trace:
        x, y = rec.get(x_key), rec.get(y_key)
        if x is None or y is None:
            continue
        x, y = float(x), float(y)
        if not np.isfinite(x) or not np.isfinite(y) or y <= 0.0:
            continue
        if positive_x and x <= 0.0:
            continue
        xs.append(x)
        ys.append(y)
    return xs, ys


def _log_markevery(xs, n_marks: int = 12) -> list[int]:
    """Return marker indices spaced evenly in ``log x``.

    Picks the point nearest each of ``n_marks`` geometric targets; marks every
    point on a short curve or a non-positive abscissa.
    """
    arr = np.asarray(xs, dtype=float)
    if arr.size <= n_marks or arr[0] <= 0.0 or arr[-1] <= 0.0:
        return list(range(arr.size))
    targets = np.geomspace(arr[0], arr[-1], n_marks)
    return sorted({int(np.argmin(np.abs(arr - t))) for t in targets})


def _trace_label(solver: str, start: str, trace: list[dict[str, Any]]) -> str:
    """Return the variant label, with the eps-path's terminal value if there is one."""
    base = variant_label(solver, start)
    eps = trace[-1].get("eps") if trace else None
    if eps is None or not np.isfinite(eps) or eps <= 0.0:
        return base
    exponent = int(round(np.log10(float(eps))))
    return rf"{base}, $\varepsilon^\ast = 10^{{{exponent}}}$"


def _stage_bounds(trace: list[dict[str, Any]], x_key: str) -> list[float]:
    """Return ``x`` at the last step of every eps-stage but the last (my / lav)."""
    bounds = []
    for prev, rec in zip(trace, trace[1:]):
        if rec.get("stage") is not None and rec["stage"] != prev.get("stage"):
            bounds.append(float(prev[x_key]))
    return bounds


def _s1_panel(traces: dict[tuple[str, str], list[dict[str, Any]]], solvers, *,
              x_key: str, y_key: str, x_label: str, y_label: str, path: Path,
              log_x: bool = False) -> Optional[Path]:
    """Draw one log-y panel of ``y_key`` vs ``x_key``, one curve per solver variant.

    ``log_x`` makes it log--log.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE)
    plotted = False
    for solver, start in variant_order(traces):
        if solver not in solvers:
            continue
        trace = traces[(solver, start)]
        xs, ys = _trace_series(trace, x_key, y_key, positive_x=log_x)
        if not xs:
            continue
        ls = START_LINESTYLES.get(start, "-")
        ax.semilogy(xs, ys, ls, marker=variant_marker(solver, start),
                    color=COLORS[solver],
                    markevery=(_log_markevery(xs) if log_x
                               else markevery(len(xs))),
                    label=_trace_label(solver, start, trace))
        # Stage boundaries of the eps-path, in the solver's own colour.
        for xb in _stage_bounds(trace, x_key):
            ax.axvline(xb, color=COLORS[solver], ls=":", lw=0.6, alpha=0.45)
        plotted = True
    if not plotted:
        plt.close(fig)
        return None
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.legend()
    return _save(fig, path)


def s1_convergence(results_root: Path, out_dir: Path, problem: str) -> list[Path]:
    """Draw the ``s1_{inner,outer}_<problem>_{erru,erry,errp,kkt}_{iter,time}`` set.

    Panels whose quantity has no data are skipped, so SCD2 -- which has
    no analytic solution and hence no trace errors -- contributes only its
    relative-KKT pair per group.
    """
    traces = {(rec.get("solver_name"), str(rec.get("start_mode") or "")): trace
              for rec, trace
              in load_traces(results_root, f"s1_method_comparison_{problem}")}
    if not traces:
        return []
    out: list[Path] = []
    for tag, solvers, iter_label, log_iter in _S1_GROUPS:
        for y_key, y_label, m_tag in _S1_METRICS:
            for x_key, x_tag in _S1_XAXES:
                path = _s1_panel(
                    traces, solvers, x_key=x_key, y_key=y_key,
                    x_label=(iter_label if x_key == "iter" else "time"),
                    y_label=y_label,
                    log_x=(log_iter and x_key == "iter"),
                    path=out_dir / f"s1_{tag}_{problem}_{m_tag}_{x_tag}.pdf")
                if path is not None:
                    out.append(path)
    return out


# --- s2: the residual history per resolution (collapse test) ----------------
# One curve per resolution over the driver's own outer iteration: a
# mesh-independent driver's curves collapse onto one another, a mesh-dependent
# one fans out.  One figure per solver.
def _collapse_styles(levels: list) -> tuple[dict, dict, dict]:
    """Return the per-level ``(colour, line width, marker size)`` of a collapse panel.

    A plain overlay of coincident curves hides all but the last drawn; drawing
    coarse-to-fine with shrinking line and marker size turns an exact overlap
    into a halo around the finest curve.
    """
    span = max(len(levels) - 1, 1)
    return (
        level_colors(levels),
        {lv: 3.0 - 2.0 * i / span for i, lv in enumerate(levels)},
        {lv: 9.0 - 5.0 * i / span for i, lv in enumerate(levels)},
    )


def _collapse_panels(out_dir: Path, items: list[tuple[dict[str, Any], Any]],
                     level_key: str, level_fmt: str, name_fmt: str, solvers,
                     series_fn, y_label: str,
                     hline: Optional[float] = None) -> list[Path]:
    """Draw one log-y panel per solver, one curve per resolution.

    ``items`` are ``(record, payload)`` pairs and ``series_fn(solver, payload)``
    turns one payload into ``(xs, ys)``; the two s2 families differ only in
    which quantity that is and where it is stored.
    """
    levels = sorted({rec[level_key] for rec, _ in items
                     if rec.get(level_key) is not None})
    if not levels:
        return []
    colors, widths, sizes = _collapse_styles(levels)

    out: list[Path] = []
    for solver in solvers:
        fig, ax = plt.subplots(figsize=FIGSIZE)
        plotted = False
        for level in levels:
            for rec, payload in items:
                if rec.get("solver_name") != solver or rec.get(level_key) != level:
                    continue
                xs, ys = series_fn(solver, payload)
                if not xs:
                    continue
                ax.semilogy(
                    xs, ys, "-", color=colors[level], lw=widths[level],
                    marker=MARKERS[solver], markersize=sizes[level],
                    markevery=markevery(len(xs)),
                    markerfacecolor=(colors[level] if rec.get("converged")
                                     else "none"),
                    label=level_fmt.format(level))
                plotted = True
        if not plotted:
            plt.close(fig)
            continue
        if hline is not None:
            ax.axhline(hline, color="0.35", ls=":", lw=0.8)
        ax.set_xlabel("iteration")
        ax.set_ylabel(y_label)
        ax.set_title(LABELS[solver], fontsize=10)
        ax.legend(fontsize=7)
        out.append(_save(fig, out_dir / name_fmt.format(solver)))
    return out


def _s2_kkt_collapse(results_root: Path, out_dir: Path, exp_id: str,
                     level_key: str, level_fmt: str, name_fmt: str,
                     solvers=("alm", "admm")) -> list[Path]:
    """Draw the relative KKT residual per resolution, from the s2 traces.

    The horizontal line is the sweep's tolerance, drawn where it holds a
    single one: the gate itself on a KKT-stopped sweep, and on a sweep that
    stops on the primal--dual gap (s2) the same level for reference, against
    which the curves' end points read off the KKT residual at that stop.
    """
    traces = load_traces(results_root, exp_id)
    if not traces:
        return []
    rtols = {float(rec["tol_value"]) for rec, _ in traces if rec.get("tol_value")}
    return _collapse_panels(
        out_dir, traces, level_key, level_fmt, name_fmt, solvers,
        lambda _solver, trace: _trace_series(trace, "iter", "kkt_rel"),
        "relative KKT residual",
        hline=(next(iter(rtols)) if len(rtols) == 1 else None))


# The merit each driver's ``stop_criterion="residual"`` test gates on --
# ``max(r_p, r_d)``, the pair of ..metrics.diagnostics -- from the recorder's
# per-iteration pairs (the run JSON's ``pd_residuals``).  The s2 sweeps stop on
# this gap, so its panels draw that tolerance as the gate.
def _pd_gap_series(pairs: list[list[float]]):
    """Return ``(iters, max(primal, dual))``, 1-based, positive-finite points only."""
    xs, ys = [], []
    for i, pair in enumerate(pairs, start=1):
        vals = [float(v) for v in pair if v is not None and np.isfinite(v)]
        if not vals or max(vals) <= 0.0:
            continue
        xs.append(i)
        ys.append(max(vals))
    return xs, ys


def _s2_pd_collapse(results_root: Path, out_dir: Path, exp_id: str,
                    level_key: str, level_fmt: str, name_fmt: str,
                    solvers=("alm", "admm")) -> list[Path]:
    """Draw the splitting drivers' own primal--dual gap of the s2 runs.

    The horizontal line is the tolerance the runs stop at, drawn when every
    run of the sweep stops on its primal--dual residual at one common value.
    """
    runs = [(run["record"], run.get("pd_residuals") or [])
            for run in load_run_jsons(results_root, exp_id) if "record" in run]
    items = [(rec, pairs) for rec, pairs in runs if pairs]
    rtols = {float(rec["tol_value"]) for rec, _ in items
             if rec.get("tol_value")}
    pd_gated = bool(items) and all(rec.get("stop_criterion") == "residual"
                                   for rec, _ in items)
    return _collapse_panels(
        out_dir, items, level_key, level_fmt, name_fmt, solvers,
        lambda _solver, pairs: _pd_gap_series(pairs),
        "relative PD residual",
        hline=(next(iter(rtols)) if pd_gated and len(rtols) == 1 else None))


# --- s3 / s5: eps_final vs. resolution / alpha ------------------------------
def _eps_vs_axis(results_root: Path, out_dir: Path, exp_id: str, x_key: str,
                 x_label: str, name: str, log_x: bool = True,
                 with_inner: bool = False, dyadic_x: bool = False,
                 legend_loc: str = "best") -> Optional[Path]:
    """Draw ``eps_final`` vs. one resolution / parameter axis.

    ``with_inner`` overlays the cumulative SSN Newton count on a right-hand
    linear axis, so the eps a driver needs and what reaching it costs are read
    off the same figure.  Colour stays the solver's; the two axes are told
    apart by line style and marker, the line style named in both axis labels.
    ``dyadic_x`` labels the x ticks ``2^{-k}`` at the swept values.  The
    legend sits on the top (twin) axes, so no curve is drawn across it, and
    ``legend_loc`` pins its corner: ``"best"`` sees the curves of one axes only.
    """
    rows = load_rows(results_root, exp_id)
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=FIGSIZE)
    _series_plot(ax, rows, ("my", "lav"), x_key, "eps_final")
    ax.set_xlabel(x_label)
    eps_label = r"$\varepsilon$ at KKT rtol $10^{-5}$"
    ax.set_ylabel(f"{eps_label} (solid)" if with_inner else eps_label)
    ax.set_yscale("log")
    if log_x:
        ax.set_xscale("log")
    handles, labels = ax.get_legend_handles_labels()
    if with_inner:
        ax_it = ax.twinx()
        _series_plot(ax_it, rows, ("my", "lav"), x_key, "inner_iter_total",
                     linestyle="--", markers=DASHED_MARKERS,
                     label_suffix=" (SSN it.)")
        ax_it.set_ylabel("cumulative SSN iterations (dashed)")
        ax_it.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax_it.grid(False)
        it_handles, it_labels = ax_it.get_legend_handles_labels()
        handles += it_handles
        labels += it_labels
    if dyadic_x:
        _dyadic_xticks(ax, [r[x_key] for r in rows if r.get(x_key) is not None])
    top = ax_it if with_inner else ax
    top.legend(handles, labels, loc=legend_loc,
               fontsize=7 if with_inner else None,
               handlelength=DASHED_HANDLELENGTH if with_inner else None)
    return _save(fig, out_dir / name)


# --- s4: regularization error / KKT vs. eps ---------------------------------
# One figure per reported quantity; the eps-rate is the point of s4.  Every
# panel carries dashed O(eps^{1/2}) and O(eps) slope guides -- references, not
# fits -- each placed a factor 3 under every data point of the panel, so a
# guide never crosses a curve.  The errors are distances to the optimum of the
# run's own discrete problem (``err_*_L2disc_rel``), which every eps-solution
# approaches on that mesh, so the curves carry the regularization error alone.
_S4_QUANTITIES = (
    ("err_u_L2disc_rel", r"$\|u^k - u^\ast\|/\|u^\ast\|$", "u"),
    ("err_y_L2disc_rel", r"$\|y^k - y^\ast\|/\|y^\ast\|$", "y"),
    ("err_p_L2disc_rel", r"$\|p^k - p^\ast\|/\|p^\ast\|$", "p"),
    ("kkt_rel", "relative KKT residual", "kkt"),
)
# (exponent k of O(eps^k), legend label, dash pattern, grey level)
_S4_GUIDES = (
    (1.0, r"$O(\varepsilon)$", (0, (6, 3)), "0.25"),
    (0.5, r"$O(\varepsilon^{1/2})$", (0, (2, 2)), "0.45"),
)
_S4_GUIDE_GAP = 3.0


def _s4_panel(rows: list[dict[str, Any]], field: str, y_label: str,
              path: Path) -> Optional[Path]:
    """Plot ``field`` vs. the fixed eps, one curve per regularization driver.

    The :data:`_S4_GUIDES` slope references are drawn underneath.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE)
    data: list[tuple[float, float]] = []
    for solver in ("my", "lav"):
        pts = [(float(r["eps_fixed"]), float(r[field]), bool(r.get("converged")))
               for r in rows if r.get("solver_name") == solver
               and r.get(field) is not None and r.get(field) > 0]
        if not pts:
            continue
        xs, ys, conv, nonc = _split_conv(pts)
        ax.plot(xs, ys, "-", color=COLORS[solver], label=LABELS[solver])
        if conv:
            ax.plot(*zip(*conv), linestyle="none", marker=MARKERS[solver],
                    color=COLORS[solver])
        if nonc:
            ax.plot(*zip(*nonc), linestyle="none", marker=MARKERS[solver],
                    markerfacecolor="none", color=COLORS[solver])
        data.extend(zip(xs, ys))
    if not data:
        plt.close(fig)
        return None
    span = np.array([min(x for x, _ in data), max(x for x, _ in data)])
    for k, label, dashes, grey in _S4_GUIDES:
        c = min(y / x ** k for x, y in data) / _S4_GUIDE_GAP
        ax.plot(span, c * span ** k, linestyle=dashes, color=grey, lw=1.0,
                label=label, zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\varepsilon$")
    ax.set_ylabel(y_label)
    ax.legend(fontsize=7)
    return _save(fig, path)


def s4_regularization_error(results_root: Path, out_dir: Path,
                            problem: str) -> list[Path]:
    """Draw the eps panels one problem can report.

    A quantity the problem does not measure has no points, so its panel is not
    drawn (SCD2 has no analytic solution and reports the KKT residual
    alone).
    """
    rows = load_rows(results_root, f"s4_regularization_error_{problem}")
    if not rows:
        return []
    out = [_s4_panel(rows, field, label,
                     out_dir / f"s4_regularization_{problem}_{tag}.pdf")
           for field, label, tag in _S4_QUANTITIES]
    return [p for p in out if p is not None]


# --- s6: discretization error vs. h ----------------------------------------
_S6_CURVES = (
    ("err_y_L2cont_rel", "$y$", "#1f77b4", "o"),
    ("err_u_L2cont_rel", "$u$", "#2ca02c", "s"),
    ("err_p_L2cont_rel", "$p$", "#d62728", "^"),
)


def s6_discretization_error(results_root: Path, out_dir: Path) -> Optional[Path]:
    rows = [r for r in load_rows(results_root, "s6_discretization_error_scd1")
            if r.get("solver_name") == "alm"]
    if not rows:
        return None
    rows.sort(key=lambda r: r["h"])
    hs = [float(r["h"]) for r in rows]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    coarse = []
    for field, label, color, marker in _S6_CURVES:
        ys = [float(r[field]) for r in rows]
        ax.loglog(hs, ys, "-", marker=marker, color=color, label=label)
        coarse.append(ys[-1])
    # A slope-2 guide, not a fit; the fitted rates are the s6 table's.  It is
    # anchored at the geometric centre of the data band at the coarsest h, so
    # it runs beside the curves rather than through one.
    anchor = float(np.sqrt(min(coarse) * max(coarse)))
    ax.loglog(hs, [anchor * (h / hs[-1]) ** 2 for h in hs], "--",
              color="0.35", lw=1.0, label=r"$O(h^2)$")
    # The mesh family is dyadic, so label the ticks by their exponent.
    _dyadic_xticks(ax, hs)
    ax.set_xlabel(r"$h$")
    ax.set_ylabel("relative error")
    ax.legend()
    return _save(fig, out_dir / "s6_discretization_error_scd1.pdf")


# --- s7: the multiplier's singular component on Gamma -----------------------
# A line load (~ sigma h) over a lumped mass (~ h^2) diverges like sigma/h in
# the nodal density under refinement, while the Lebesgue part stays at 1 on
# Omega_R.  Both components are properties of the measure, not of the grid, so
# each multiplier is redrawn on a display mesh far finer than the one that
# produced it.  The reference is the multiplier of the discrete problem's own
# optimum on the solve mesh, which every driver approaches (the P1 load of the
# continuous nu is not that limit: the data are the continuous f and y_d as
# loads).

# Every sweep that stores an SCD1 multiplier profile, preferred source first:
# s7 is the sweep run for this figure, the rest are fallbacks that let it be
# drawn (at another alpha or level) from whatever the suite has already run.
_S7_PROFILE_SOURCES = (
    "s7_multiplier_scd1",
    "s1_method_comparison_scd1", "s2_mesh_independence_scd1",
    "s6_discretization_error_scd1", "s4_regularization_error_scd1",
    "s9_continuation_ablation_scd1", "s5_eps_vs_alpha_scd1",
)


def _psi(x2: float) -> float:
    """Return SCD1's ``psi(x_2) = sin(pi x_2) + sin(3 pi x_2)/10``."""
    return float(np.sin(np.pi * x2) + np.sin(3.0 * np.pi * x2) / 10.0)


def _profile_cut_psi(prof: dict, alpha: float, h: float) -> float:
    """Return ``psi(x_2)`` of the cut a stored profile sits on.

    The profile dict carries no coordinate, but the exact interface density it
    records does: ``gamma_density_exact = 1/2 + alpha psi(x_2) / (5 h)``
    inverts to ``psi(x_2)``, which identifies the cut (``psi(1/4) = 0.7778``
    vs. ``psi(1/2) = 0.9``) and so keeps profiles measured on different cuts
    out of one figure.
    """
    return 5.0 * (float(prof["gamma_density_exact"]) - 0.5) * h / alpha


def _profile_rank(rec: dict[str, Any]) -> tuple[int, float]:
    """Return a sort key preferring a headline run, then the smallest fixed eps."""
    eps = rec.get("eps_fixed")
    if eps in (None, ""):
        return (0, 0.0)
    return (1, float(eps))


def _profiles_at_level(results_root: Path, alpha: float, level: int, x2: float
                       ) -> dict[str, tuple[dict, dict]]:
    """Return ``{solver: (record, profile)}`` at one alpha, level and cut.

    Every curve is forced onto the same grid and the same profile cut.  A
    solver is taken from the first source in :data:`_S7_PROFILE_SOURCES` that
    holds it, so the s7 runs are never displaced by another sweep's (s1's
    headline my/lav runs sit at their calibrated eps*, not at s7's fixed eps);
    within that source :func:`_profile_rank` decides.
    """
    out: dict[str, tuple[dict, dict]] = {}
    for exp_id in _S7_PROFILE_SOURCES:
        found: dict[str, tuple[dict, dict]] = {}
        ranks: dict[str, tuple[int, float]] = {}
        for run in load_run_jsons(results_root, exp_id):
            rec = run.get("record", {})
            prof = run.get("multiplier_profile")
            if not prof or rec.get("alpha") is None or rec.get("h") is None:
                continue
            name = rec.get("solver_name")
            if name in out:
                continue
            a = float(rec["alpha"])
            if abs(a - alpha) > 1e-12 * max(alpha, 1.0):
                continue
            if int(rec["discret_level"]) != level:
                continue
            psi_cut = _profile_cut_psi(prof, a, float(rec["h"]))
            if abs(psi_cut - _psi(x2)) > 1e-3:
                continue
            rank = _profile_rank(rec)
            if name not in found or rank < ranks[name]:
                found[name] = (rec, prof)
                ranks[name] = rank
        out.update(found)
    return out


def _profile_label(name: str, rec: dict[str, Any]) -> str:
    """Return the solver label, with the regularization parameter if there is one."""
    eps = rec.get("eps_fixed") or rec.get("eps_final")
    if eps in (None, "") or not float(eps) > 0.0:
        return LABELS[name]
    exponent = int(round(np.log10(float(eps))))
    return rf"{LABELS[name]}, $\varepsilon = 10^{{{exponent}}}$"


def _fine_profile(x_c: np.ndarray, d_c: np.ndarray, h_c: float,
                  x_f: np.ndarray, h_f: float) -> np.ndarray:
    """Redraw one nodal multiplier density along the cut on the grid ``x_f``.

    ``g`` is the Lebesgue level of ``Omega_R`` (the mean density right of
    ``Gamma``), and the line load per unit length is the excess over the
    Lebesgue part within one cell of ``Gamma``,
    ``sigma = sum_{|x_j - 1/2| <= h_c} (d_j - v_j) h_c`` with
    ``v_j = 0, g/2, g`` left of, on and right of ``Gamma``.  One cell is
    where a P1 nodal measure deposits a line load: the discrete optimum
    splits it between the interface node and its neighbour in ``Omega_R``.
    The Lebesgue part is resampled on each side of ``Gamma`` separately, with
    the excess inside that cell removed, and the display node on ``Gamma``
    carries ``g/2 + sigma / h_f``.
    """
    j = int(np.argmin(np.abs(x_c - 0.5)))
    left, right = x_c < 0.5 - 1e-12, x_c > 0.5 + 1e-12
    g = float(np.mean(d_c[right]))
    vol = np.where(right, g, 0.0)
    vol[j] = 0.5 * g
    near = np.abs(x_c - 0.5) <= h_c * (1.0 + 1e-9)
    sigma = float(np.sum((d_c - vol)[near])) * h_c
    lebesgue = np.where(near, vol, d_c)
    y_f = np.zeros_like(x_f)
    left_f, right_f = x_f < 0.5 - 1e-12, x_f > 0.5 + 1e-12
    y_f[left_f] = np.interp(x_f[left_f], x_c[left], lebesgue[left])
    y_f[right_f] = np.interp(x_f[right_f], x_c[right], lebesgue[right])
    y_f[int(np.argmin(np.abs(x_f - 0.5)))] = 0.5 * g + sigma / h_f
    return y_f


def s7_multiplier_fine_render(results_root: Path, out_dir: Path,
                              alpha: float = 0.01, level_fine: int = 12,
                              level_source: int = 7, x2: float = 0.5,
                              zoom: tuple[float, float] = (0.46, 0.60)
                              ) -> list[Path]:
    """Draw the multipliers re-discretized on a finer mesh, without re-solving.

    Every profile -- the four drivers' and the discrete optimum's, solved on
    the source mesh by ``problems.scd1.discrete_multiplier_profile`` --
    goes through :func:`_fine_profile` onto the ``level_fine`` display grid.
    Moreau--Yosida and Lavrentiev are read at the s7 fixed eps, where their
    interface layers (widths ``(alpha eps)^(1/4)`` and ``sqrt(eps)``) lie
    inside one cell of the source mesh, so on that mesh their nodal
    multipliers are measures like the others'.  The same curves are drawn
    twice: over the whole cut (``s7_multiplier_scd1.pdf``) and over the
    ``x_1``-window ``zoom`` around ``Gamma``
    (``s7_multiplier_scd1_zoom.pdf``).
    """
    from ..problems.scd1 import discrete_multiplier_profile

    sources = _profiles_at_level(results_root, alpha, level_source, x2)
    if not sources:
        return []
    h_c = 2.0 ** -level_source
    h_f = 2.0 ** -level_fine
    x_f = np.arange(1, 2 ** level_fine) * h_f

    # Every spike sits on the same node, so a uniform width would leave only
    # the last drawn visible; grade them into a halo instead.  The peak of
    # each curve carries its solver's open marker, graded in size the same
    # way, so coinciding peaks read as concentric symbols.
    drawn = [n for n in ORDER if n in sources]
    span = max(len(drawn) - 1, 1)
    widths = {n: 3.2 - 2.2 * i / span for i, n in enumerate(drawn)}
    sizes = {n: 9.0 - 3.0 * i / span for i, n in enumerate(drawn)}
    curves = []     # (density on x_f, line style, peak-marker style, label)
    for name in drawn:
        rec, prof = sources[name]
        y_f = _fine_profile(np.asarray(prof["x1"], dtype=float),
                            np.asarray(prof["density"], dtype=float),
                            h_c, x_f, h_f)
        curves.append((y_f, dict(color=COLORS[name], lw=widths[name], ls="-"),
                       dict(color=COLORS[name], marker=MARKERS[name],
                            ms=sizes[name], mfc="none", mew=1.2),
                       _profile_label(name, rec)))
    ref = discrete_multiplier_profile(level_source, alpha, x2)
    y_ref = _fine_profile(np.asarray(ref["x1"], dtype=float),
                          np.asarray(ref["density"], dtype=float),
                          h_c, x_f, h_f)
    curves.append((y_ref, dict(color="k", lw=1.0, ls="--"),
                   dict(color="k", marker="x", ms=5.0, mew=1.0),
                   "discrete optimum"))

    # One legend entry per curve, showing its line and its peak marker
    # together; the halo widths are a drawing device and stay off the legend.
    handles = [Line2D([], [], color=line["color"], ls=line["ls"],
                      lw=min(line["lw"], 1.4), marker=mark["marker"],
                      ms=mark["ms"], mfc=mark.get("mfc", mark["color"]),
                      mew=mark["mew"], label=label)
               for _, line, mark, label in curves]

    out = []
    for xlim, suffix in (((0.0, 1.0), ""), (zoom, "_zoom")):
        fig, ax = plt.subplots(figsize=FIGSIZE)
        for y_f, line, mark, _ in curves:
            ax.plot(x_f, y_f, **line)
        # Markers after every line, so no spike is drawn across a symbol.
        for y_f, _, mark, _ in curves:
            k = int(np.argmax(y_f))
            ax.plot(x_f[k], y_f[k], ls="none", zorder=5, **mark)
        ax.set_xlabel(r"$x_1$")
        ax.set_ylabel("multiplier density")
        ax.set_xlim(*xlim)
        ax.set_ylim(bottom=0.0)
        # The top right is the corner the curves leave free (in the zoom too).
        ax.legend(handles=handles, fontsize=6, loc="upper right")
        out.append(_save(fig, out_dir / f"s7_multiplier_scd1{suffix}.pdf"))
    return out


# --- s8: outer iterations vs. the state bound -------------------------------
def s8_constraint_activity(results_root: Path, out_dir: Path) -> Optional[Path]:
    rows = load_rows(results_root, "s8_constraint_activity_scd2")
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=FIGSIZE)
    _series_plot(ax, rows, ORDER, "state_bound", "n_iter")
    ax.set_xlabel("state bound $b$")
    ax.set_ylabel("outer iterations")
    ax.set_yscale("log")
    ax.legend()
    return _save(fig, out_dir / "s8_constraint_activity_scd2.pdf")


# --- s9: continuation ablation ----------------------------------------------
def s9_continuation_ablation(results_root: Path, out_dir: Path) -> Optional[Path]:
    rows = load_rows(results_root, "s9_continuation_ablation_scd1")
    if not rows:
        return None
    # Error rows (e.g. a crashed cold start) carry no eps_fixed cell; they
    # surface as missing bars, not as a crash of the figure.
    eps_vals = sorted({float(r["eps_fixed"]) for r in rows
                       if r.get("eps_fixed") is not None}, reverse=True)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    width = 0.2
    xpos = np.arange(len(eps_vals))
    slot = 0
    for name in ("my", "lav"):
        for warm, hatch in ((False, ""), (True, "//")):
            ys, convs = [], []
            for e in eps_vals:
                match = [r for r in rows
                         if r.get("solver_name") == name
                         and float(r.get("eps_fixed") or np.nan) == e
                         and bool(r.get("warm_path")) == warm]
                it = match[0].get("inner_iter_total") if match else None
                ys.append(float(it) if it is not None else np.nan)
                convs.append(bool(match[0].get("converged")) if match
                             else False)
            label = f"{LABELS[name]} ({'warm' if warm else 'cold'})"
            bars = ax.bar(xpos + (slot - 1.5) * width, ys, width,
                          color=COLORS[name], hatch=hatch,
                          alpha=0.9 if warm else 0.55, label=label)
            for bar, c in zip(bars, convs):
                if not c:
                    bar.set_edgecolor("k")
                    bar.set_linewidth(1.4)
            slot += 1
    ax.set_xticks(xpos)
    ax.set_xticklabels([f"$10^{{{int(np.log10(e))}}}$" for e in eps_vals])
    ax.set_xlabel(r"fixed $\varepsilon$")
    ax.set_ylabel("total SSN iterations")
    ax.legend(fontsize=7)
    return _save(fig, out_dir / "s9_continuation_ablation_scd1.pdf")


# --- s10: penalty sensitivity at a fixed outer budget ------------------------
# One panel per (problem, solver): the residual history at every penalty in the
# grid, coloured small-to-large along the sequential map, with the adaptive
# rule's run in dashed black as the reference.  The runs hold rtol = 0 and
# spend a fixed outer budget, so a curve's terminal height is the accuracy that
# penalty buys at equal outer work; the dotted line is the suite's common KKT
# gate, which no run stops on -- it is drawn for reference.
_S10_PENALTY_KEY = {"alm": "sigma_rule", "admm": "beta_rule"}
_S10_SYMBOL = {"alm": r"\sigma", "admm": r"\beta"}


def _s10_label(solver: str, value) -> str:
    if value == "adaptive":
        return "adaptive"
    v = float(value)
    sym = _S10_SYMBOL[solver]
    if solver == "alm":                     # the sigma grid is pure decades
        return rf"${sym} = 10^{{{int(round(np.log10(v)))}}}$"
    return rf"${sym} = {v:g}$"


def s10_penalty_sensitivity(results_root: Path, out_dir: Path,
                            problem: str) -> list[Path]:
    """Draw the ``s10_penalty_<problem>_{alm,admm}_{kkt,erru}`` panels.

    SCD2 has no analytic solution, so its trace errors are NaN and only
    its KKT panels are drawn (the erru series comes back empty).
    """
    traces = load_traces(results_root, f"s10_penalty_sensitivity_{problem}")
    if not traces:
        return []
    quantities = [("kkt_rel", "relative KKT residual", "kkt", 1e-5),
                  ("err_u_rel", r"$\|u^k - u^\ast\|/\|u^\ast\|$", "erru", None)]
    out: list[Path] = []
    for solver in ("alm", "admm"):
        key = _S10_PENALTY_KEY[solver]
        items = [(rec, trace) for rec, trace in traces
                 if rec.get("solver_name") == solver
                 and rec.get(key) not in (None, "")]
        numeric = sorted({float(rec[key]) for rec, _ in items
                          if rec.get(key) != "adaptive"})
        colors = level_colors(numeric)
        for y_key, y_label, tag, hline in quantities:
            fig, ax = plt.subplots(figsize=FIGSIZE)
            plotted = False
            for value in [*numeric, "adaptive"]:
                for rec, trace in items:
                    if value == "adaptive":
                        if rec.get(key) != "adaptive":
                            continue
                        color, ls = "k", "--"
                    else:
                        if rec.get(key) == "adaptive" \
                                or float(rec[key]) != value:
                            continue
                        color, ls = colors[value], "-"
                    xs, ys = _trace_series(trace, "iter", y_key)
                    if not xs:
                        continue
                    ax.semilogy(xs, ys, ls, color=color, lw=1.2,
                                marker=MARKERS[solver], markersize=3.5,
                                markevery=markevery(len(xs)),
                                label=_s10_label(solver, value))
                    plotted = True
            if not plotted:
                plt.close(fig)
                continue
            if hline is not None:
                ax.axhline(hline, color="0.35", ls=":", lw=0.8)
            ax.set_xlabel("iteration")
            ax.set_ylabel(y_label)
            ax.set_title(LABELS[solver], fontsize=10)
            ax.legend(fontsize=6)
            out.append(_save(
                fig, out_dir / f"s10_penalty_{problem}_{solver}_{tag}.pdf"))
    return out


def make_all(
    results_root: Optional[Any] = None, out_dir: Optional[Any] = None,
) -> list[Path]:
    """Build every figure that has data; return the written paths."""
    root = Path(results_root or RESULTS_ROOT)
    out_dir = Path(out_dir or FIGURES_ROOT)
    out: list[Optional[Path]] = [
        *s1_convergence(root, out_dir, "scd1"),
        *s1_convergence(root, out_dir, "scd2"),
        *_s2_kkt_collapse(root, out_dir, "s2_mesh_independence_scd1",
                          "discret_level", "$L = {}$",
                          "s2_kkt_mesh_scd1_{}.pdf"),
        *_s2_kkt_collapse(root, out_dir, "s2_mesh_independence_scd2",
                          "discret_level", "$L = {}$",
                          "s2_kkt_mesh_scd2_{}.pdf"),
        *_s2_kkt_collapse(root, out_dir, "s2_time_independence_scd2",
                          "n_t", "$n_t = {}$", "s2_kkt_time_scd2_{}.pdf"),
        *_s2_pd_collapse(root, out_dir, "s2_mesh_independence_scd1",
                         "discret_level", "$L = {}$", "s2_pd_mesh_scd1_{}.pdf"),
        *_s2_pd_collapse(root, out_dir, "s2_mesh_independence_scd2",
                         "discret_level", "$L = {}$",
                         "s2_pd_mesh_scd2_{}.pdf"),
        *_s2_pd_collapse(root, out_dir, "s2_time_independence_scd2",
                         "n_t", "$n_t = {}$", "s2_pd_time_scd2_{}.pdf"),
        _eps_vs_axis(root, out_dir, "s3_eps_vs_h_scd1", "h", "$h$",
                     "s3_eps_vs_h_scd1.pdf", with_inner=True, dyadic_x=True,
                     legend_loc="upper right"),
        _eps_vs_axis(root, out_dir, "s3_eps_vs_h_scd2", "h", "$h$",
                     "s3_eps_vs_h_scd2.pdf", with_inner=True, dyadic_x=True,
                     legend_loc="center left"),
        _eps_vs_axis(root, out_dir, "s3_eps_vs_tau_scd2", "tau",
                     r"$\tau$", "s3_eps_vs_tau_scd2.pdf",
                     with_inner=True, dyadic_x=True, legend_loc="center left"),
        *s4_regularization_error(root, out_dir, "scd1"),
        *s4_regularization_error(root, out_dir, "scd2"),
        _eps_vs_axis(root, out_dir, "s5_eps_vs_alpha_scd1", "alpha",
                     r"$\alpha$", "s5_eps_vs_alpha_scd1.pdf"),
        s6_discretization_error(root, out_dir),
        *s7_multiplier_fine_render(root, out_dir),
        s8_constraint_activity(root, out_dir),
        s9_continuation_ablation(root, out_dir),
        *s10_penalty_sensitivity(root, out_dir, "scd1"),
        *s10_penalty_sensitivity(root, out_dir, "scd2"),
    ]
    return [p for p in out if p is not None]
