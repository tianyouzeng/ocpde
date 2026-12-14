"""The C1--C6 PDF figures (one builder per experiment family).

File names, with the stem ``<p>`` one of ``elliptic`` / ``parabolic`` /
``semilinear`` (CCD1 / CCD2 / CCD3)::

    c1_method_comparison_<p>_{erru,erry,errp,kkt}_{iter,time}.pdf
    c2_mesh_independence_<p>.pdf
    c2_time_independence_{parabolic,semilinear}.pdf  (fixed space, refine time)
    c3_regularization_<p>.pdf       (iterations vs alpha)
    c3_regularization_<p>_time.pdf  (wall-clock time vs alpha)
    c4_constraint_activity_<p>.pdf
    c5_preconditioning_<p>_{ssn_exact,uzawa}_{err,kkt}.pdf
    c6_discretization_error_<p>.pdf
    c6_temporal_error_{parabolic,semilinear}.pdf   (fixed space, refine time only)

Convergence curves (C1, C5) come from the per-iteration ``convergence_trace``;
the rest read the per-run summary rows from ``master.csv``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from experiments.common.loaders import load_rows, load_traces
from experiments.common.plotstyle import (
    DASHED_HANDLELENGTH, FIGSIZE, apply_style, markevery,
)

from . import FIGURES_ROOT, RESULTS_ROOT
from .style import (
    SOLVERS, XLABEL_ITER, XLABEL_TIME, YLABEL_ERR, YLABEL_ERRP, YLABEL_ERRU,
    YLABEL_ERRY, YLABEL_ITERS, YLABEL_KKT, YLABEL_WALLTIME, label_for, style_for,
)

# Wall-clock column used for the cross-solver time comparisons: the net solve
# time of experiments.common.timing, without the stopping tests, the solver's
# parameter choice and the trace.  This is the same column the cost tables
# report as "time (s)".
TIME_COLUMN = "t_solve_net_s"


def _series(trace, xkey: str, ykey: str):
    """Return ``(xs, ys)`` without non-positive / non-finite values (log axes)."""
    xs, ys = [], []
    for rec in trace:
        x, y = rec.get(xkey), rec.get(ykey)
        if x is None or y is None or y <= 0.0 or y != y or x != x:
            continue
        xs.append(float(x))
        ys.append(float(y))
    return xs, ys


def _converged_split(xs, ys, conv):
    on = [(x, y) for x, y, c in zip(xs, ys, conv) if c]
    off = [(x, y) for x, y, c in zip(xs, ys, conv) if not c]
    return on, off


# ===========================================================================
# C1 -- method-comparison convergence curves.
# ===========================================================================
_C1 = (("elliptic", "c1_method_comparison_ccd1"),
       ("parabolic", "c1_method_comparison_ccd2"),
       ("semilinear", "c1_method_comparison_ccd3"))
# Errors at the exact tuple each method's stopping criterion tests, never a
# re-solved forward state.  CP: y_k = S(u_k) (PDE solved exactly per step).
# SSN/Uzawa: their coupled iterate.  ADMM: the u-subproblem's coherent triple
# (S(u_k), u_k, p(u_k)) at the unprojected control u_k.
_C1_METRICS = (("err_u_rel", YLABEL_ERRU, "erru"),
               ("err_y_rel", YLABEL_ERRY, "erry"),
               ("err_p_rel", YLABEL_ERRP, "errp"),
               ("kkt_rel", YLABEL_KKT, "kkt"))
_C1_XAXES = (("iter", XLABEL_ITER, "iter"), ("t_s", XLABEL_TIME, "time"))


def _c1_panel(traces, *, xkey, ykey, xlabel, ylabel, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=FIGSIZE)
    plotted = False
    for s in SOLVERS:
        tr = traces.get(s)
        if not tr:
            continue
        xs, ys = _series(tr, xkey, ykey)
        if not xs:
            continue
        color, marker = style_for(s)
        ax.semilogy(xs, ys, marker=marker, color=color,
                    markevery=markevery(len(xs)), label=label_for(s))
        plotted = True
    if not plotted:
        plt.close(fig)
        return None
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def c1(results_root, out_dir) -> list[Path]:
    paths: list[Path] = []
    for prob, exp_id in _C1:
        traces = {r.get("solver_name"): tr for r, tr in load_traces(results_root, exp_id)}
        if not traces:
            continue
        for ykey, ylabel, mtag in _C1_METRICS:
            for xkey, xlabel, xtag in _C1_XAXES:
                p = out_dir / f"c1_method_comparison_{prob}_{mtag}_{xtag}.pdf"
                if _c1_panel(traces, xkey=xkey, ykey=ykey, xlabel=xlabel,
                             ylabel=ylabel, path=p) is not None:
                    paths.append(p)
    return paths


# ===========================================================================
# C2 / C3 / C4 -- a per-run metric vs a swept axis
#                 (filled=converged, hollow=capped).
# ===========================================================================
def _metric_vs_axis(results_root, exp_id, *, getx, xlabel, xscale,
                    gety, ylabel, yscale, out_path):
    """Plot one line per solver of ``gety`` vs the swept axis ``getx``.

    Generic over the plotted quantity (``gety``): iterations (C3/C4), or the
    wall-clock time (C3).  Markers are filled where the run converged and hollow
    where it hit its iteration budget, so a capped run still contributes its
    point (its time/iterations until the budget was exhausted).
    """
    import matplotlib.pyplot as plt

    rows = load_rows(results_root, exp_id)
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for s in SOLVERS:
        pts = sorted(
            ((getx(r), gety(r), bool(r.get("converged")))
             for r in rows if r.get("solver_name") == s
             and gety(r) is not None and getx(r) is not None),
            key=lambda t: t[0])
        if not pts:
            continue
        color, marker = style_for(s)
        xs = [x for x, _, _ in pts]
        ys = [y for _, y, _ in pts]
        conv = [c for _, _, c in pts]
        ax.plot(xs, ys, "-", color=color, label=label_for(s), zorder=2)
        on, off = _converged_split(xs, ys, conv)
        if on:
            ax.scatter(*zip(*on), marker=marker, c=[color], zorder=3)
        if off:
            ax.scatter(*zip(*off), marker=marker, facecolors="none",
                       edgecolors=color, zorder=3)
    if xscale:
        ax.set_xscale(*xscale)
    ax.set_yscale(yscale)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _iter_vs_axis(results_root, exp_id, *, getx, xlabel, xscale, out_path):
    """Plot iterations vs a swept axis (log y) -- the C3/C4 specialization."""
    return _metric_vs_axis(
        results_root, exp_id, getx=getx, xlabel=xlabel, xscale=xscale,
        gety=lambda r: r.get("n_iter"), ylabel=YLABEL_ITERS, yscale="log",
        out_path=out_path)


def c2(results_root, out_dir) -> list[Path]:
    # iterations vs h = 2^-L (linear y-scale; log x base 2).
    out = []
    for stem, exp_id in (("elliptic", "c2_mesh_independence"),
                         ("parabolic", "c2_mesh_independence_ccd2"),
                         ("semilinear", "c2_mesh_independence_ccd3")):
        p = _iter_vs_h(results_root, exp_id,
                       out_dir / f"c2_mesh_independence_{stem}.pdf")
        if p is not None:
            out.append(p)
    return out


def _iter_vs_h(results_root, exp_id, out_path):
    """Plot iterations vs h = 2^-L on a base-2 log x-axis and a linear y-axis."""
    import matplotlib.pyplot as plt

    rows = load_rows(results_root, exp_id)
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for s in SOLVERS:
        pts = sorted(((int(r["discret_level"]), r.get("n_iter"),
                       bool(r.get("converged")))
                      for r in rows if r.get("solver_name") == s
                      and r.get("n_iter") is not None
                      and r.get("discret_level") is not None),
                     key=lambda t: t[0])
        if not pts:
            continue
        hs = [2.0 ** (-L) for L, _, _ in pts]
        its = [n for _, n, _ in pts]
        conv = [c for _, _, c in pts]
        color, marker = style_for(s)
        ax.plot(hs, its, "-", color=color, label=label_for(s), zorder=2)
        on, off = _converged_split(hs, its, conv)
        if on:
            ax.scatter(*zip(*on), marker=marker, c=[color], zorder=3)
        if off:
            ax.scatter(*zip(*off), marker=marker, facecolors="none",
                       edgecolors=color, zorder=3)
    ax.set_xscale("log", base=2)
    ax.set_xlabel(r"$h = 2^{-L}$")
    ax.set_ylabel(YLABEL_ITERS)
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def c2_time(results_root, out_dir) -> list[Path]:
    # Temporal complement of c2: iterations vs tau = T/n_t at a fixed spatial
    # mesh.
    out = []
    for stem, exp_id in (("parabolic", "c2_time_independence_ccd2"),
                         ("semilinear", "c2_time_independence_ccd3")):
        p = _iter_vs_tau(results_root, exp_id,
                         out_dir / f"c2_time_independence_{stem}.pdf")
        if p is not None:
            out.append(p)
    return out


def _iter_vs_tau(results_root, exp_id, out_path):
    """Plot iterations vs ``tau = T/n_t``, as :func:`_iter_vs_h` does vs h
    (base-2 log x, linear y)."""
    import matplotlib.pyplot as plt

    rows = [r for r in load_rows(results_root, exp_id)
            if r.get("n_t") is not None and r.get("t_final") is not None]
    if not rows:
        return None
    t_final = float(rows[0]["t_final"])
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for s in SOLVERS:
        pts = sorted(((int(r["n_t"]), r.get("n_iter"),
                       bool(r.get("converged")))
                      for r in rows if r.get("solver_name") == s
                      and r.get("n_iter") is not None),
                     key=lambda t: t[0])
        if not pts:
            continue
        taus = [t_final / nt for nt, _, _ in pts]
        its = [n for _, n, _ in pts]
        conv = [c for _, _, c in pts]
        color, marker = style_for(s)
        ax.plot(taus, its, "-", color=color, label=label_for(s), zorder=2)
        on, off = _converged_split(taus, its, conv)
        if on:
            ax.scatter(*zip(*on), marker=marker, c=[color], zorder=3)
        if off:
            ax.scatter(*zip(*off), marker=marker, facecolors="none",
                       edgecolors=color, zorder=3)
    ax.set_xscale("log", base=2)
    ax.set_xlabel(r"$\tau = T / n_t$")
    ax.set_ylabel(YLABEL_ITERS)
    # Pin the legend to the upper right: "best" placement can drop it mid-axes.
    ax.legend(loc="upper right")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def c3(results_root, out_dir) -> list[Path]:
    # Two views per problem: iterations vs alpha and wall-clock time vs alpha,
    # since an iteration of one method need not cost the same as another's.
    out = []
    getx = lambda r: float(r["alpha"]) if r.get("alpha") is not None else None
    for stem, exp_id in (("elliptic", "c3_regularization"),
                         ("parabolic", "c3_regularization_ccd2"),
                         ("semilinear", "c3_regularization_ccd3")):
        p = _iter_vs_axis(
            results_root, exp_id, getx=getx,
            xlabel=r"$\alpha$", xscale=("log",),
            out_path=out_dir / f"c3_regularization_{stem}.pdf")
        if p is not None:
            out.append(p)
        p = _metric_vs_axis(
            results_root, exp_id, getx=getx,
            xlabel=r"$\alpha$", xscale=("log",),
            gety=lambda r: r.get(TIME_COLUMN), ylabel=YLABEL_WALLTIME,
            yscale="log", out_path=out_dir / f"c3_regularization_{stem}_time.pdf")
        if p is not None:
            out.append(p)
    return out


def c4(results_root, out_dir) -> list[Path]:
    out = []
    for stem, exp_id in (("elliptic", "c4_constraint_activity"),
                         ("parabolic", "c4_constraint_activity_ccd2"),
                         ("semilinear", "c4_constraint_activity_ccd3")):
        p = _iter_vs_axis(
            results_root, exp_id,
            getx=lambda r: r.get("active_frac_exact"),
            xlabel="active-set fraction", xscale=None,
            out_path=out_dir / f"c4_constraint_activity_{stem}.pdf")
        if p is not None:
            out.append(p)
    return out


# ===========================================================================
# C5 -- preconditioning on/off (ssn_exact, uzawa), wall-clock x-axis.
# ===========================================================================
_C5 = (("elliptic", "c5_preconditioning"),
       ("parabolic", "c5_preconditioning_ccd2"),
       ("semilinear", "c5_preconditioning_ccd3"))
_C5_SOLVERS = ("ssn_exact", "uzawa")
_C5_KKT_PRECOND = (("default", ("#1f77b4", "-", "o", "preconditioned")),
                   ("none", ("#d62728", "--", "s", "unpreconditioned")))
_C5_ERR_COMPONENTS = (("err_u_rel", "u", "#1f77b4"),
                      ("err_y_rel", "y", "#2ca02c"),
                      ("err_p_rel", "p", "#d62728"))
_C5_ERR_PRECOND = (("default", ("-", "o", "pre")), ("none", ("--", "x", "unpre")))
_SLOW_ITER_S = 200.0      # plot sparsely only if a single outer iter is this slow
_DIVERGE_FACTOR = 1e3     # cap the y-range once a curve climbs this far


def _c5_markevery(ts) -> int:
    if len(ts) >= 2 and (ts[-1] - ts[0]) / (len(ts) - 1) > _SLOW_ITER_S:
        return markevery(len(ts))
    return 1


def _c5_kkt(traces, solver, *, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=FIGSIZE)
    plotted, starts, all_y = False, [], []
    for pre, (color, ls, marker, lab) in _C5_KKT_PRECOND:
        tr = traces.get((solver, pre))
        if not tr:
            continue
        ts, ys = _series(tr, "t_s", "kkt_rel")
        if not ts:
            continue
        ax.semilogy(ts, ys, ls=ls, marker=marker, color=color,
                    markevery=_c5_markevery(ts), label=lab)
        plotted = True
        starts.append(ys[0])
        all_y.extend(ys)
    if not plotted:
        plt.close(fig)
        return None
    if starts and all_y and max(all_y) > _DIVERGE_FACTOR * max(starts):
        ax.set_ylim(bottom=min(all_y) * 0.3, top=max(starts) * 10.0)
    ax.set_xlabel(XLABEL_TIME)
    ax.set_ylabel(YLABEL_KKT)
    ax.legend(handlelength=DASHED_HANDLELENGTH)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def _c5_err(traces, solver, *, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=FIGSIZE)
    plotted = False
    for ykey, comp, color in _C5_ERR_COMPONENTS:
        for pre, (ls, marker, plab) in _C5_ERR_PRECOND:
            tr = traces.get((solver, pre))
            if not tr:
                continue
            ts, ys = _series(tr, "t_s", ykey)
            if not ts:
                continue
            ax.semilogy(ts, ys, ls=ls, marker=marker, color=color,
                        markevery=_c5_markevery(ts), label=f"${comp}$ ({plab})")
            plotted = True
    if not plotted:
        plt.close(fig)
        return None
    ax.set_xlabel(XLABEL_TIME)
    ax.set_ylabel(YLABEL_ERR)
    ax.legend(ncol=2, fontsize=7, handlelength=DASHED_HANDLELENGTH)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def c5(results_root, out_dir) -> list[Path]:
    paths: list[Path] = []
    for stem, exp_id in _C5:
        traces = {(r.get("solver_name"), r.get("precond")): tr
                  for r, tr in load_traces(results_root, exp_id)}
        if not traces:
            continue
        for solver in _C5_SOLVERS:
            # Only emit when both branches exist (the catalog runs no
            # unpreconditioned Uzawa branch, so Uzawa is skipped here).
            if sum(1 for pre, _ in _C5_KKT_PRECOND if (solver, pre) in traces) < 2:
                continue
            ep = out_dir / f"c5_preconditioning_{stem}_{solver}_err.pdf"
            if _c5_err(traces, solver, path=ep) is not None:
                paths.append(ep)
            kp = out_dir / f"c5_preconditioning_{stem}_{solver}_kkt.pdf"
            if _c5_kkt(traces, solver, path=kp) is not None:
                paths.append(kp)
    return paths


# ===========================================================================
# C6 -- discretization error vs h (SSN only), with an order reference line.
# ===========================================================================
_C6 = (("elliptic", "c6_discretization_error", 2),
       ("parabolic", "c6_discretization_error_ccd2", 2),
       ("semilinear", "c6_discretization_error_ccd3", 2))
_C6_COMPONENTS = (("err_u_L2_rel", "u", "#1f77b4"),
                  ("err_y_L2_rel", "y", "#2ca02c"),
                  ("err_p_L2_rel", "p", "#d62728"))
_C6_SSN = ("ssn_exact", "ssn")


def _c6_fig(results_root, stem, exp_id, ref_order, out_dir):
    """Plot the error vs h, one curve per component.

    A row's error is a *discretization* error only if the optimizer
    converged -- a capped SSN run would contribute its optimization error to
    the rate curve.  Per level the converged run is preferred; a level whose
    only run is non-converged is still shown, but hollow (the suite-wide
    filled=converged / hollow=capped convention) and excluded from the
    reference-line anchor, so it is never read as a rate point.
    """
    import matplotlib.pyplot as plt

    rows = [r for r in load_rows(results_root, exp_id)
            if r.get("solver_name") in _C6_SSN
            and r.get("discret_level") is not None]
    if not rows:
        return None
    levels = sorted({int(r["discret_level"]) for r in rows})
    fig, ax = plt.subplots(figsize=FIGSIZE)
    first_errs = []
    for col, sym, color in _C6_COMPONENTS:
        pts = []
        for L in levels:
            cand = [r for r in rows if int(r["discret_level"]) == L
                    and r.get(col) is not None]
            if cand:
                best = next((r for r in cand if bool(r.get("converged"))),
                            cand[0])
                pts.append((2.0 ** (-L), float(best[col]),
                            bool(best.get("converged"))))
        if not pts:
            continue
        hs_c = [h for h, _, _ in pts]
        es_c = [e for _, e, _ in pts]
        conv = [c for _, _, c in pts]
        ax.loglog(hs_c, es_c, color=color, label=f"${sym}$", zorder=3)
        on, off = _converged_split(hs_c, es_c, conv)
        if on:
            ax.scatter(*zip(*on), marker="o", c=[color], zorder=4)
        if off:
            ax.scatter(*zip(*off), marker="o", facecolors="none",
                       edgecolors=color, zorder=4)
        conv_errs = [e for e, c in zip(es_c, conv) if c]
        if conv_errs:
            first_errs.append(max(conv_errs))
    if first_errs:
        hs = sorted((2.0 ** (-L) for L in levels), reverse=True)
        anchor = max(first_errs) * 1.6
        ref = [anchor * (h / hs[0]) ** ref_order for h in hs]
        olabel = r"$O(h)$" if ref_order == 1 else rf"$O(h^{ref_order})$"
        ax.loglog(hs, ref, ls=":", color="0.4", label=olabel, zorder=2)
    ax.set_xscale("log", base=2)
    ax.set_xlabel(r"$h = 2^{-L}$")
    ax.set_ylabel(YLABEL_ERR)
    ax.legend()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"c6_discretization_error_{stem}.pdf"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


# C6 (temporal) -- error vs tau at fixed space, with an O(tau) line.
_C6_TEMPORAL = (("parabolic", "c6_temporal_error_ccd2"),
                ("semilinear", "c6_temporal_error_ccd3"))


def _c6_temporal_fig(results_root, out_dir, exp_id, stem):
    """Plot the error vs tau, with the converged-row preference and the
    hollow-marker rule of :func:`_c6_fig`."""
    import matplotlib.pyplot as plt

    rows = [r for r in load_rows(results_root, exp_id)
            if r.get("solver_name") in _C6_SSN
            and r.get("n_t") is not None and r.get("t_final") is not None]
    if not rows:
        return None
    n_ts = sorted({int(r["n_t"]) for r in rows})
    t_final = float(rows[0]["t_final"])
    fig, ax = plt.subplots(figsize=FIGSIZE)
    top_errs = []
    for col, sym, color in _C6_COMPONENTS:
        pts = []
        for nt in n_ts:
            cand = [r for r in rows if int(r["n_t"]) == nt and r.get(col) is not None]
            if cand:
                best = next((r for r in cand if bool(r.get("converged"))),
                            cand[0])
                pts.append((t_final / nt, float(best[col]),
                            bool(best.get("converged"))))
        if not pts:
            continue
        ts_c = [t for t, _, _ in pts]
        es_c = [e for _, e, _ in pts]
        conv = [c for _, _, c in pts]
        ax.loglog(ts_c, es_c, color=color, label=f"${sym}$", zorder=3)
        on, off = _converged_split(ts_c, es_c, conv)
        if on:
            ax.scatter(*zip(*on), marker="o", c=[color], zorder=4)
        if off:
            ax.scatter(*zip(*off), marker="o", facecolors="none",
                       edgecolors=color, zorder=4)
        conv_errs = [e for e, c in zip(es_c, conv) if c]
        if conv_errs:
            top_errs.append(max(conv_errs))
    if top_errs:
        taus = sorted((t_final / nt for nt in n_ts), reverse=True)
        anchor = max(top_errs) * 1.6
        ref = [anchor * (t / taus[0]) for t in taus]      # slope-1 in tau
        ax.loglog(taus, ref, ls=":", color="0.4", label=r"$O(\tau)$", zorder=2)
    ax.set_xscale("log", base=2)
    ax.set_xlabel(r"$\tau = T / n_t$")
    ax.set_ylabel(YLABEL_ERR)
    ax.legend()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"c6_temporal_error_{stem}.pdf"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def c6(results_root, out_dir) -> list[Path]:
    paths = [p for stem, exp_id, order in _C6
             if (p := _c6_fig(results_root, stem, exp_id, order, out_dir)) is not None]
    for stem, exp_id in _C6_TEMPORAL:
        p = _c6_temporal_fig(results_root, out_dir, exp_id, stem)
        if p is not None:
            paths.append(p)
    return paths


# ===========================================================================
# Driver
# ===========================================================================
_BUILDERS = (c1, c2, c2_time, c3, c4, c5, c6)


def make_all(
    results_root: Optional[Any] = None, out_dir: Optional[Any] = None,
) -> list[Path]:
    """Build every figure that has data; return the written paths."""
    results_root = Path(results_root or RESULTS_ROOT)
    out_dir = Path(out_dir or FIGURES_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_style()
    paths: list[Path] = []
    for builder in _BUILDERS:
        paths.extend(builder(results_root, out_dir))
    return paths
