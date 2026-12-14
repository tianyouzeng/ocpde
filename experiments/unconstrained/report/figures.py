"""The e1--e6 PDF figures (one builder per experiment family).

File names, with ``{p}`` = ``elliptic`` / ``parabolic`` and ``{e}`` = ``erru`` /
``erry`` / ``errp``; a ``_minres`` file shows MINRES alone::

    e1_method_comparison_{p}_{e}_iter.pdf          cg, gd, ncg, lbfgs vs iteration
    e1_method_comparison_{p}_{e}_iter_minres.pdf   erry: the error of MINRES's y^k
    e1_method_comparison_{p}_{e}_time.pdf          all methods, outer steps vs time
    e1_method_comparison_{p}_{e}_time_minres.pdf   MINRES's Krylov steps vs time
    e1_method_comparison_{p}_erruyp_{iter,time}_minres.pdf     u/y/p overlaid
    e1_method_comparison_{p}_grad_{iter,time}.pdf  relative gradient norm
    e1_method_comparison_{p}_kkt_{iter,time}_minres.pdf        KKT residual
    e2_mesh_independence_{p}{,_minres}.pdf         iterations vs h
    e2_time_independence_parabolic{,_minres}.pdf   iterations vs tau, fixed mesh
    e3_regularization_{p}{,_minres}.pdf            iterations vs alpha
    e3_regularization_{p}_time.pdf                 time vs alpha, all methods
    e4_preconditioning_{p}_{kkt,err}.pdf
    e5_linesearch_{p}_{gd,ncg,lbfgs}_{iter,time}.pdf  a curve per step-size rule
    e6_discretization_error_{p}.pdf
    e6_temporal_error_parabolic.pdf

Semilinear (UCD3) companions, same families with a ``semilinear`` stem and
the solvers newton / gd / ncg / lbfgs::

    e1_method_comparison_semilinear_{e}_{iter,time}.pdf     all four methods
    e1_method_comparison_semilinear_erruyp_{iter,time}_newton.pdf
    e1_method_comparison_semilinear_grad_{iter,time}.pdf
    e1_method_comparison_semilinear_kkt_iter_newton.pdf
    e1_method_comparison_semilinear_kkt_time.pdf      all four methods, Hilbert KKT
    e2_mesh_independence_semilinear.pdf               all four methods
    e2_time_independence_semilinear.pdf               all four methods
    e3_regularization_semilinear{,_time}.pdf          all four methods
    e4_preconditioning_semilinear_{kkt,err}.pdf       vs time, a marker per step
    e5_linesearch_semilinear_{gd,ncg,lbfgs}_{iter,time}.pdf
    e6_discretization_error_semilinear.pdf
    e6_temporal_error_semilinear.pdf

MINRES solves the KKT saddle system in one outer iteration; its iteration
panels show its Krylov steps, which are not commensurable with the other
methods' iterations (each about one forward and one adjoint solve) -- hence the
e1/e2/e3 iteration figures put MINRES on separate panels (the ``_minres``
files).  The time (e1/e3 ``_time``) figures keep all methods together.  A Newton
iteration is an outer step (one inner MINRES solve), so the semilinear e1 error
panels and the e2/e3 iteration panels put all four methods on one axis; only
the convergence-metric panels stay split, because the metrics differ (the
relative reduced-gradient norm of gd, ncg and lbfgs, Newton's Hilbert KKT
residual).  Every semilinear trace is already an outer trace, so the ``_time``
panels draw them directly, and the ``kkt_time`` panel shows all four methods on
the Hilbert relative KKT residual, which every trace records.

Convergence curves (e1, e4, e5) come from the per-iteration
``convergence_trace``; the rest read the per-run summary rows from
``master.csv``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from experiments.common.loaders import load_run_jsons, load_rows, load_traces
from experiments.common.plotstyle import (
    DASHED_HANDLELENGTH, FIGSIZE, apply_style, markevery,
)

from . import FIGURES_ROOT, RESULTS_ROOT
from .style import (
    ALLATONCE_SOLVERS, NL_ALLATONCE_SOLVERS, NL_REDUCED_SOLVERS, NL_SOLVERS,
    PRECOND_LABEL, REDUCED_SOLVERS, RULE_LABEL, RULE_STYLE,
    SOLVERS, XLABEL_ITER, XLABEL_TIME, YLABEL_ERR, YLABEL_ERRP,
    YLABEL_ERRU, YLABEL_ERRY, YLABEL_GRAD, YLABEL_ITERS, YLABEL_KKT,
    YLABEL_WALLTIME, iterations, legend_label, style_for,
)

# Net solve time: wiring, construction and solve, less the stopping tests and the
# trace cost.
TIME_COLUMN = "t_solve_net_s"


def _int_xaxis(ax) -> None:
    """Restrict the x-axis major ticks to integers (iteration-count axes)."""
    from matplotlib.ticker import MaxNLocator

    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def _series(trace, xkey: str, ykey: str):
    """``(xs, ys)`` dropping non-positive / non-finite y (for log axes)."""
    xs, ys = [], []
    for rec in trace:
        x, y = rec.get(xkey), rec.get(ykey)
        if x is None or y is None or y <= 0.0 or y != y or x != x:
            continue
        xs.append(float(x))
        ys.append(float(y))
    return xs, ys


# ===========================================================================
# e1 -- method-comparison convergence curves.
# ===========================================================================
_E1 = (("elliptic", "e1_method_comparison_elliptic"),
       ("parabolic", "e1_method_comparison_parabolic"))
# Accuracy metrics common to every method (all axes).  The state-error panel
# (stem ``erry``, parallel to ``erru`` / ``errp``) plots the *iterate's own*
# state error ``err_y_rel = ||y_k - y*||/||y*||`` for every method: for cg, gd,
# ncg and lbfgs ``y_k`` is the reconstructed exact state ``S(u_k)``, for MINRES
# its own state iterate ``y_k`` (which differs from ``S(u_k)`` until
# convergence).
_E1_ACC_METRICS = (("err_u_rel", YLABEL_ERRU, "erru"),
                   ("err_y_rel", YLABEL_ERRY, "erry"),
                   ("err_p_rel", YLABEL_ERRP, "errp"))
_E1_XAXES = (("iter", XLABEL_ITER, "iter"), ("t_s", XLABEL_TIME, "time"))
# MINRES-only time companions (``_time_minres``): its Krylov convergence plotted
# against time, which the shared outer-iteration ``_time`` panels reduce to one
# segment.
_E1_MINRES_TIME_SOLO = (("err_u_rel", YLABEL_ERRU, "erru"),
                        ("err_y_rel", YLABEL_ERRY, "erry"),
                        ("err_p_rel", YLABEL_ERRP, "errp"))
# x-tick spacing (seconds) of the MINRES Krylov time panels.
_E1_MINRES_TIME_XTICK = {"elliptic": 0.05, "parabolic": 2.0}
# The three error components for the combined u/y/p overlay panels (colour-keyed).
_E1_ERR_COMPONENTS = (("err_u_rel", "u", "#1f77b4"),
                      ("err_y_rel", "y", "#2ca02c"),
                      ("err_p_rel", "p", "#d62728"))


def _e1_panel(traces, *, xkey, ykey, xlabel, ylabel, path, solvers=SOLVERS,
              ylim=None, xtick_step=None, rules=None):
    """Plot ``ykey`` vs ``xkey`` on one semilogy panel, a curve per solver.

    The caller chooses which trace family to pass: the native per-iteration
    ``convergence_trace`` (outer steps; MINRES's Krylov steps) for the iteration
    and ``_minres`` panels, or the ``convergence_trace_outer`` family for the
    all-methods time panel (where MINRES contributes its single outer iteration
    -- the initial->final segment).  ``xtick_step`` pins the x-axis major ticks
    to that spacing (used to thin a dense time axis); ``rules`` maps solver ->
    recorded step-size rule for the legends.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=FIGSIZE)
    plotted = False
    for s in solvers:
        tr = traces.get(s)
        if not tr:
            continue
        xs, ys = _series(tr, xkey, ykey)
        if not xs:
            continue
        color, marker = style_for(s)
        ax.semilogy(xs, ys, marker=marker, color=color,
                    markevery=markevery(len(xs)),
                    label=legend_label(s, (rules or {}).get(s)))
        plotted = True
    if not plotted:
        plt.close(fig)
        return None
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if ylim is not None:  # (bottom, top); either may be None to keep autoscale
        ax.set_ylim(*ylim)
    if xtick_step is not None:
        from matplotlib.ticker import MultipleLocator
        ax.xaxis.set_major_locator(MultipleLocator(xtick_step))
    elif xkey == "iter":
        _int_xaxis(ax)  # iteration counts: integer tick labels only
    _decade_only_yaxis(ax)  # semilogy: keep only 10^{-k} decade labels
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def _e1_minres_components_panel(traces, *, xkey, xlabel, path, xtick_step=None,
                                solver="minres"):
    """Overlay the err_u / err_y / err_p curves of MINRES or Newton on one panel.

    Reads the solver's native trace: MINRES's Krylov steps, Newton's outer
    steps.  The other methods keep their per-component panels, since an
    overlay of four methods x three components is unreadable."""
    import matplotlib.pyplot as plt

    tr = traces.get(solver)
    if not tr:
        return None
    fig, ax = plt.subplots(figsize=FIGSIZE)
    plotted = False
    for ykey, comp, color in _E1_ERR_COMPONENTS:
        xs, ys = _series(tr, xkey, ykey)
        if not xs:
            continue
        ax.semilogy(xs, ys, marker="o", color=color,
                    markevery=markevery(len(xs)), label=f"${comp}$")
        plotted = True
    if not plotted:
        plt.close(fig)
        return None
    ax.set_xlabel(xlabel)
    ax.set_ylabel(YLABEL_ERR)
    if xtick_step is not None:
        from matplotlib.ticker import MultipleLocator
        ax.xaxis.set_major_locator(MultipleLocator(xtick_step))
    elif xkey == "iter":
        _int_xaxis(ax)  # iteration counts: integer tick labels only
    _decade_only_yaxis(ax)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def e1(results_root, out_dir) -> list[Path]:
    paths: list[Path] = []
    for prob, exp_id in _E1:
        # Two trace families per solver: the native per-iteration
        # ``convergence_trace`` (outer steps; MINRES's Krylov steps) and the
        # ``convergence_trace_outer`` series (MINRES's single outer iteration;
        # the other methods fall back to their native trace, which is already
        # outer).
        traces: dict[str, Any] = {}
        traces_outer: dict[str, Any] = {}
        rules: dict[str, str] = {}  # recorded step-size rule, for the legends
        for run in load_run_jsons(results_root, exp_id):
            rec = run.get("record", {})
            s = rec.get("solver_name")
            if s is None:
                continue
            if rec.get("stepsize_rule"):
                rules[s] = rec["stepsize_rule"]
            tr = run.get("convergence_trace")
            if tr:
                traces[s] = tr
            tro = run.get("convergence_trace_outer") or tr
            if tro:
                traces_outer[s] = tro
        if not traces:
            continue
        # --- accuracy metrics (err_u, err_y, err_p): common to every method --
        for ykey, ylabel, mtag in _E1_ACC_METRICS:
            # Iteration axis: MINRES's Krylov steps on the KKT saddle system are
            # not commensurable with the other methods' steps, so the two groups
            # go on separate panels.
            for tag, group in (("iter", REDUCED_SOLVERS),
                               ("iter_minres", ALLATONCE_SOLVERS)):
                p = out_dir / f"e1_method_comparison_{prob}_{mtag}_{tag}.pdf"
                # Pin the lower y-limit of the elliptic err_p panel without
                # MINRES so the converged (flat) tail does not sit on the floor.
                ylim = ((9e-4, None) if prob == "elliptic" and mtag == "errp"
                        and tag == "iter" else None)
                if _e1_panel(traces, xkey="iter", ykey=ykey, xlabel=XLABEL_ITER,
                             ylabel=ylabel, path=p, solvers=group,
                             ylim=ylim, rules=rules) is not None:
                    paths.append(p)
            # Time axis (outer iteration vs time): a common axis with all methods
            # on one panel, driven by the *outer* trace.  MINRES takes one outer
            # iteration, so its outer trace is the segment from its initial point
            # to its final one; its Krylov steps vs time are on the
            # ``_time_minres`` companion below.
            p = out_dir / f"e1_method_comparison_{prob}_{mtag}_time.pdf"
            if _e1_panel(traces_outer, xkey="t_s", ykey=ykey, xlabel=XLABEL_TIME,
                         ylabel=ylabel, path=p, solvers=SOLVERS,
                         rules=rules) is not None:
                paths.append(p)
        # MINRES-only time companions (err_u / err_y / err_p vs time): its Krylov
        # convergence over time, which the shared ``_time`` panels above reduce
        # to one segment.  ``xtick_step`` thins the time axis.
        xstep = _E1_MINRES_TIME_XTICK.get(prob)
        for ykey, ylabel, mtag in _E1_MINRES_TIME_SOLO:
            pm = out_dir / f"e1_method_comparison_{prob}_{mtag}_time_minres.pdf"
            if _e1_panel(traces, xkey="t_s", ykey=ykey, xlabel=XLABEL_TIME,
                         ylabel=ylabel, path=pm, solvers=ALLATONCE_SOLVERS,
                         xtick_step=xstep) is not None:
                paths.append(pm)
        # Combined-component MINRES panels (err_u / err_y / err_p overlaid) vs
        # Krylov step and time.
        pci = out_dir / f"e1_method_comparison_{prob}_erruyp_iter_minres.pdf"
        if _e1_minres_components_panel(traces, xkey="iter", xlabel=XLABEL_ITER,
                                       path=pci) is not None:
            paths.append(pci)
        pcm = out_dir / f"e1_method_comparison_{prob}_erruyp_time_minres.pdf"
        if _e1_minres_components_panel(traces, xkey="t_s", xlabel=XLABEL_TIME,
                                       path=pcm, xtick_step=xstep) is not None:
            paths.append(pcm)
        # --- convergence metric: relative reduced-gradient norm
        # ``||grad phi(u_k)|| / ||grad phi(u_0)||`` for cg, gd, ncg and lbfgs
        # (their stopping quantity), the KKT residual for MINRES (which has no
        # reduced gradient).  Iteration and time axes.
        for xkey, xlabel, xtag in _E1_XAXES:
            pg = out_dir / f"e1_method_comparison_{prob}_grad_{xtag}.pdf"
            if _e1_panel(traces, xkey=xkey, ykey="grad_rel", xlabel=xlabel,
                         ylabel=YLABEL_GRAD, path=pg,
                         solvers=REDUCED_SOLVERS, rules=rules) is not None:
                paths.append(pg)
            pk = out_dir / f"e1_method_comparison_{prob}_kkt_{xtag}_minres.pdf"
            if _e1_panel(traces, xkey=xkey, ykey="kkt_rel", xlabel=xlabel,
                         ylabel=YLABEL_KKT, path=pk,
                         solvers=ALLATONCE_SOLVERS) is not None:
                paths.append(pk)
    return paths


# ===========================================================================
# e2 / e3 -- a per-run metric vs a swept axis.
# ===========================================================================
def _plain_int_yaxis(ax) -> None:
    """Label the y-axis with plain integers (no ``10^k`` / scientific ticks).

    Used for the linear iteration-count axes: the values are small integers, so
    ``25`` reads better than ``2.5e1``.
    """
    from matplotlib.ticker import FuncFormatter

    fmt = FuncFormatter(lambda v, _pos: f"{v:g}")  # 25 not 2.5e1, 10 not 10.0
    ax.yaxis.set_major_formatter(fmt)
    ax.yaxis.set_minor_formatter(fmt)


def _decade_only_yaxis(ax) -> None:
    """Keep only the decade (``10^{-k}``) labels on a log y-axis.

    Matplotlib's default ``LogFormatterSciNotation`` also labels a few minor
    ticks (e.g. ``3 x 10^{-3}``) whenever the axis spans only a couple of
    decades; blank the minor labels so the axis carries the bare ``10^{-k}``
    decade labels only (the minor ticks themselves are kept).
    """
    from matplotlib.ticker import NullFormatter

    ax.yaxis.set_minor_formatter(NullFormatter())


def _decade_plain_yaxis(ax) -> None:
    """Label only the decade ticks of a log y-axis, as plain integers.

    Forces the major ticks to the powers of ten (``10, 100, ...``) labelled as
    plain integers, and blanks every intra-decade (minor) label -- so a
    cluttered iteration-count axis reduces to just its decade marks.
    """
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v:g}"))
    ax.yaxis.set_minor_locator(
        LogLocator(base=10.0, subs=tuple(float(i) for i in range(2, 10)))
    )
    ax.yaxis.set_minor_formatter(NullFormatter())


def _metric_vs_axis(results_root, exp_id, *, getx, xlabel, xscale,
                    gety, ylabel, yscale, out_path,
                    solvers=SOLVERS, ylim=None, y_plain=False, y_decade=False,
                    legend_loc=None):
    """Plot ``gety`` vs the swept axis, a line per solver; filled = converged.

    ``ylim`` pins the y-range; ``y_plain`` labels a (linear or log) y-axis with
    plain integers; ``y_decade`` labels a log y-axis at the decade ticks only
    (plain integers, intra-decade labels dropped); ``legend_loc`` pins the
    legend corner (default matplotlib "best" placement).
    """
    import matplotlib.pyplot as plt

    rows = load_rows(results_root, exp_id)
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for s in solvers:
        srows = [r for r in rows if r.get("solver_name") == s]
        pts = sorted(
            ((getx(r), gety(r), bool(r.get("converged")))
             for r in srows
             if gety(r) is not None and getx(r) is not None),
            key=lambda t: t[0])
        if not pts:
            continue
        rule = next((r.get("stepsize_rule") for r in srows
                     if r.get("stepsize_rule")), None)
        color, marker = style_for(s)
        xs = [x for x, _, _ in pts]
        ys = [y for _, y, _ in pts]
        conv = [c for _, _, c in pts]
        ax.plot(xs, ys, "-", color=color, label=legend_label(s, rule), zorder=2)
        on = [(x, y) for x, y, c in zip(xs, ys, conv) if c]
        off = [(x, y) for x, y, c in zip(xs, ys, conv) if not c]
        if on:
            ax.scatter(*zip(*on), marker=marker, c=[color], zorder=3)
        if off:
            ax.scatter(*zip(*off), marker=marker, facecolors="none",
                       edgecolors=color, zorder=3)
    if xscale:
        if len(xscale) == 2:
            ax.set_xscale(xscale[0], base=xscale[1])
        else:
            ax.set_xscale(*xscale)
    ax.set_yscale(yscale)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if y_decade:
        _decade_plain_yaxis(ax)  # log axis: label decade ticks only (10, 100)
    elif y_plain:
        _plain_int_yaxis(ax)
    elif yscale == "log":
        _decade_only_yaxis(ax)  # keep only 10^{-k} decade labels
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(**({"loc": legend_loc} if legend_loc else {}))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def e2(results_root, out_dir) -> list[Path]:
    out = []
    getx = lambda r: 2.0 ** (-int(r["discret_level"])) if r.get("discret_level") is not None else None
    # MINRES (Krylov steps) and the other methods are plotted on separate
    # panels -- their iteration counts are not commensurable.
    for stem, exp_id in (("elliptic", "e2_mesh_independence_elliptic"),
                         ("parabolic", "e2_mesh_independence_parabolic")):
        for suffix, group in (("", REDUCED_SOLVERS), ("_minres", ALLATONCE_SOLVERS)):
            # Linear iteration axis; the MINRES panel pins a wide y-range.
            ylim = (0, 50) if suffix == "_minres" else None
            p = _metric_vs_axis(
                results_root, exp_id, getx=getx, xlabel=r"$h = 2^{-L}$",
                xscale=("log", 2), gety=iterations,
                ylabel=YLABEL_ITERS, yscale="linear",
                out_path=out_dir / f"e2_mesh_independence_{stem}{suffix}.pdf",
                solvers=group, ylim=ylim, y_plain=True)
            if p is not None:
                out.append(p)
    return out


def _tau_getx(r):
    """``tau = T / n_t`` from a summary row (None when either field is absent)."""
    nt, tf = r.get("n_t"), r.get("t_final")
    if nt is None or tf is None or not int(nt):
        return None
    return float(tf) / int(nt)


def e2_time(results_root, out_dir) -> list[Path]:
    # Temporal complement of e2: iterations vs tau = T/n_t on a fixed mesh, with
    # the same MINRES panel split (its Krylov count is not commensurable with
    # the other methods' iterations).
    out = []
    exp_id = "e2_time_independence_parabolic"
    for suffix, group in (("", REDUCED_SOLVERS), ("_minres", ALLATONCE_SOLVERS)):
        ylim = (0, 50) if suffix == "_minres" else None
        p = _metric_vs_axis(
            results_root, exp_id, getx=_tau_getx, xlabel=r"$\tau = T / n_t$",
            xscale=("log", 2), gety=iterations,
            ylabel=YLABEL_ITERS, yscale="linear",
            out_path=out_dir / f"e2_time_independence_parabolic{suffix}.pdf",
            solvers=group, ylim=ylim, y_plain=True, legend_loc="upper right")
        if p is not None:
            out.append(p)
    return out


def e3(results_root, out_dir) -> list[Path]:
    out = []
    getx = lambda r: float(r["alpha"]) if r.get("alpha") is not None else None
    for stem, exp_id in (("elliptic", "e3_regularization_elliptic"),
                         ("parabolic", "e3_regularization_parabolic")):
        # Iteration vs alpha: split MINRES (Krylov steps) from the other
        # methods -- their counts are not commensurable.
        for suffix, group in (("", REDUCED_SOLVERS), ("_minres", ALLATONCE_SOLVERS)):
            if suffix == "_minres":
                # The wide linear y-range of the e2 MINRES panels.
                kw = dict(yscale="linear", ylim=(0, 50), y_plain=True)
            else:
                # The other methods: log axis labelled at the decade ticks only
                # (10, 100, ...) as plain integers; intra-decade labels dropped.
                kw = dict(yscale="log", y_decade=True)
            p = _metric_vs_axis(
                results_root, exp_id, getx=getx, xlabel=r"$\alpha$",
                xscale=("log",), gety=iterations,
                ylabel=YLABEL_ITERS,
                out_path=out_dir / f"e3_regularization_{stem}{suffix}.pdf",
                solvers=group, **kw)
            if p is not None:
                out.append(p)
        # Time vs alpha: a common axis -- all methods on one panel.
        p = _metric_vs_axis(
            results_root, exp_id, getx=getx, xlabel=r"$\alpha$", xscale=("log",),
            gety=lambda r: r.get(TIME_COLUMN), ylabel=YLABEL_WALLTIME,
            yscale="log", out_path=out_dir / f"e3_regularization_{stem}_time.pdf",
            solvers=SOLVERS)
        if p is not None:
            out.append(p)
    return out


# ===========================================================================
# e4 -- MINRES preconditioning on/off (convergence traces).
# ===========================================================================
_E4 = (("elliptic", "e4_preconditioning_elliptic"),
       ("parabolic", "e4_preconditioning_parabolic"))
_E4_PRECOND = (("default", ("#1f77b4", "-", "o")),
               ("none", ("#d62728", "--", "s")))
_E4_ERR_COMPONENTS = (("err_u_rel", "u", "#1f77b4"),
                      ("err_y_rel", "y", "#2ca02c"),
                      ("err_p_rel", "p", "#d62728"))


def _e4_kkt(traces, *, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=FIGSIZE)
    plotted = False
    for pre, (color, ls, marker) in _E4_PRECOND:
        tr = traces.get(("minres", pre))
        if not tr:
            continue
        xs, ys = _series(tr, "iter", "kkt_rel")
        if not xs:
            continue
        ax.semilogy(xs, ys, ls=ls, marker=marker, color=color,
                    markevery=markevery(len(xs)), label=PRECOND_LABEL[pre])
        plotted = True
    if not plotted:
        plt.close(fig)
        return None
    ax.set_xlabel(XLABEL_ITER)
    ax.set_ylabel(YLABEL_KKT)
    _decade_only_yaxis(ax)  # semilogy: keep only 10^{-k} decade labels
    ax.legend(handlelength=DASHED_HANDLELENGTH)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def _e4_err(traces, *, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=FIGSIZE)
    plotted = False
    for ykey, comp, color in _E4_ERR_COMPONENTS:
        for pre, (_c, ls, marker) in _E4_PRECOND:
            tr = traces.get(("minres", pre))
            if not tr:
                continue
            xs, ys = _series(tr, "iter", ykey)
            if not xs:
                continue
            ax.semilogy(xs, ys, ls=ls, marker=marker, color=color,
                        markevery=markevery(len(xs)),
                        label=f"${comp}$ ({PRECOND_LABEL[pre][:5]}.)")
            plotted = True
    if not plotted:
        plt.close(fig)
        return None
    ax.set_xlabel(XLABEL_ITER)
    ax.set_ylabel(YLABEL_ERR)
    _decade_only_yaxis(ax)  # semilogy: keep only 10^{-k} decade labels
    ax.legend(ncol=2, fontsize=7, handlelength=DASHED_HANDLELENGTH)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def e4(results_root, out_dir) -> list[Path]:
    paths: list[Path] = []
    for stem, exp_id in _E4:
        traces = {(r.get("solver_name"), r.get("precond")): tr
                  for r, tr in load_traces(results_root, exp_id)}
        if not traces:
            continue
        kp = out_dir / f"e4_preconditioning_{stem}_kkt.pdf"
        if _e4_kkt(traces, path=kp) is not None:
            paths.append(kp)
        ep = out_dir / f"e4_preconditioning_{stem}_err.pdf"
        if _e4_err(traces, path=ep) is not None:
            paths.append(ep)
    return paths


# ===========================================================================
# e5 -- line-search step-size comparison (one figure per method x axis).
# ===========================================================================
# Two single-panel PDFs per line-search method -- one vs iteration, one vs time
# -- each showing every step-size rule's relative reduced-gradient norm
# ``||grad phi(u_k)|| / ||grad phi(u_0)||`` (the quantity of the methods'
# stopping test).  Only the rules present in a method's data are drawn
# (``bb1`` / ``bb2`` are gd-only).
_E5 = (("elliptic", "e5_linesearch_elliptic"),
       ("parabolic", "e5_linesearch_parabolic"))
_E5_METHODS = ("gd", "ncg", "lbfgs")
_E5_RULES = ("armijo", "wolfe", "bb1", "bb2")
# (trace x-key, axis label, filename tag) for the two separate panels.
_E5_XAXES = (("iter", XLABEL_ITER, "iter"), ("t_s", XLABEL_TIME, "time"))


def _e5_traces_by_method(results_root, exp_id):
    """Return ``{solver: {rule: trace}}`` for one e5 line-search experiment."""
    by_method: dict[str, dict[str, Any]] = {}
    for run in load_run_jsons(results_root, exp_id):
        rec = run.get("record", {})
        s, rule = rec.get("solver_name"), rec.get("stepsize_rule")
        tr = run.get("convergence_trace")
        if s is None or not rule or not tr:
            continue
        by_method.setdefault(s, {})[rule] = tr
    return by_method


def _e5_panel(rule_traces, *, xkey, xlabel, path):
    """Plot ``grad_rel`` vs ``xkey``, a curve per rule in ``rule_traces``."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=FIGSIZE)
    plotted = False
    for rule in _E5_RULES:
        tr = rule_traces.get(rule)
        if not tr:
            continue
        color, marker = RULE_STYLE.get(rule, ("grey", "o"))
        xs, ys = _series(tr, xkey, "grad_rel")
        if not xs:
            continue
        ax.semilogy(xs, ys, marker=marker, color=color,
                    markevery=markevery(len(xs)), label=RULE_LABEL.get(rule, rule))
        plotted = True
    if not plotted:
        plt.close(fig)
        return None
    ax.set_xlabel(xlabel)
    ax.set_ylabel(YLABEL_GRAD)
    _decade_only_yaxis(ax)  # semilogy: keep only 10^{-k} decade labels
    ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def e5(results_root, out_dir) -> list[Path]:
    paths: list[Path] = []
    for stem, exp_id in _E5:
        by_method = _e5_traces_by_method(results_root, exp_id)
        if not by_method:
            continue
        for method in _E5_METHODS:
            rule_traces = by_method.get(method)
            if not rule_traces:
                continue
            for xkey, xlabel, xtag in _E5_XAXES:
                p = out_dir / f"e5_linesearch_{stem}_{method}_{xtag}.pdf"
                if _e5_panel(rule_traces, xkey=xkey, xlabel=xlabel,
                             path=p) is not None:
                    paths.append(p)
    return paths


# ===========================================================================
# e6 -- discretization error vs h (and tau), with an order reference line.
# ===========================================================================
_E6_COMPONENTS = (("err_u_L2_rel", "u", "#1f77b4"),
                  ("err_y_L2_rel", "y", "#2ca02c"),
                  ("err_p_L2_rel", "p", "#d62728"))
_E6_SOLVER = "cg"


def _e6_spatial(results_root, stem, exp_id, ref_order, out_dir,
                solver=_E6_SOLVER):
    import matplotlib.pyplot as plt

    rows = [r for r in load_rows(results_root, exp_id)
            if r.get("solver_name") == solver
            and r.get("discret_level") is not None]
    if not rows:
        return None
    levels = sorted({int(r["discret_level"]) for r in rows})
    fig, ax = plt.subplots(figsize=FIGSIZE)
    top = []
    for col, sym, color in _E6_COMPONENTS:
        pts = []
        for L in levels:
            cand = [r for r in rows if int(r["discret_level"]) == L
                    and r.get(col) is not None]
            if cand:
                pts.append((2.0 ** (-L), float(cand[0][col])))
        if not pts:
            continue
        ax.loglog([h for h, _ in pts], [e for _, e in pts],
                  marker="o", color=color, label=f"${sym}$", zorder=3)
        top.append(max(e for _, e in pts))
    if top:
        hs = sorted((2.0 ** (-L) for L in levels), reverse=True)
        anchor = max(top) * 1.6
        ref = [anchor * (h / hs[0]) ** ref_order for h in hs]
        olabel = r"$O(h)$" if ref_order == 1 else rf"$O(h^{ref_order})$"
        ax.loglog(hs, ref, ls=":", color="0.4", label=olabel, zorder=2)
    ax.set_xscale("log", base=2)
    ax.set_xlabel(r"$h = 2^{-L}$")
    ax.set_ylabel(YLABEL_ERR)
    _decade_only_yaxis(ax)  # loglog: keep only 10^{-k} decade labels on y
    ax.legend()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"e6_discretization_error_{stem}.pdf"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def _e6_temporal(results_root, out_dir, *, exp_id="e6_temporal_error_parabolic",
                 stem="parabolic", solver=_E6_SOLVER):
    import matplotlib.pyplot as plt

    rows = [r for r in load_rows(results_root, exp_id)
            if r.get("solver_name") == solver
            and r.get("n_t") is not None and r.get("t_final") is not None]
    if not rows:
        return None
    n_ts = sorted({int(r["n_t"]) for r in rows})
    t_final = float(rows[0]["t_final"])
    fig, ax = plt.subplots(figsize=FIGSIZE)
    top = []
    for col, sym, color in _E6_COMPONENTS:
        pts = []
        for nt in n_ts:
            cand = [r for r in rows if int(r["n_t"]) == nt and r.get(col) is not None]
            if cand:
                pts.append((t_final / nt, float(cand[0][col])))
        if not pts:
            continue
        ax.loglog([t for t, _ in pts], [e for _, e in pts],
                  marker="o", color=color, label=f"${sym}$", zorder=3)
        top.append(max(e for _, e in pts))
    if top:
        taus = sorted((t_final / nt for nt in n_ts), reverse=True)
        anchor = max(top) * 1.6
        ref = [anchor * (t / taus[0]) for t in taus]
        ax.loglog(taus, ref, ls=":", color="0.4", label=r"$O(\tau)$", zorder=2)
    ax.set_xscale("log", base=2)
    ax.set_xlabel(r"$\tau = T / n_t$")
    ax.set_ylabel(YLABEL_ERR)
    _decade_only_yaxis(ax)  # loglog: keep only 10^{-k} decade labels on y
    ax.legend()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"e6_temporal_error_{stem}.pdf"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def e6(results_root, out_dir) -> list[Path]:
    paths = []
    for stem, exp_id in (("elliptic", "e6_discretization_error_elliptic"),
                         ("parabolic", "e6_discretization_error_parabolic")):
        p = _e6_spatial(results_root, stem, exp_id, 2, out_dir)
        if p is not None:
            paths.append(p)
    p = _e6_temporal(results_root, out_dir)
    if p is not None:
        paths.append(p)
    return paths


# ===========================================================================
# Semilinear (UCD3) companions -- same six families, ``semilinear`` stem,
# solvers newton / gd / ncg / lbfgs.  Every native trace is an outer trace here
# (Newton's recorded iteration = one outer Newton step), so the ``_time`` panels
# draw the native traces directly and no ``convergence_trace_outer`` is needed.
# ===========================================================================
_E1S_EXP = "e1_method_comparison_semilinear"


def e1_semilinear(results_root, out_dir) -> list[Path]:
    traces: dict[str, Any] = {}
    rules: dict[str, str] = {}  # recorded step-size rule, for the legends
    for run in load_run_jsons(results_root, _E1S_EXP):
        rec = run.get("record", {})
        s = rec.get("solver_name")
        tr = run.get("convergence_trace")
        if s is None or not tr:
            continue
        traces[s] = tr
        if rec.get("stepsize_rule"):
            rules[s] = rec["stepsize_rule"]
    if not traces:
        return []
    paths: list[Path] = []
    stem = "semilinear"
    # --- accuracy metrics (err_u, err_y, err_p): common to every method ------
    for ykey, ylabel, mtag in _E1_ACC_METRICS:
        # Iteration axis: Newton's recorded iteration is an outer step, like
        # the others' -- so all four methods share one panel (as on the time
        # axis); the ``_time`` panels show the different cost per step (each
        # Newton step is a full inner MINRES solve).
        p = out_dir / f"e1_method_comparison_{stem}_{mtag}_iter.pdf"
        if _e1_panel(traces, xkey="iter", ykey=ykey, xlabel=XLABEL_ITER,
                     ylabel=ylabel, path=p, solvers=NL_SOLVERS,
                     rules=rules) is not None:
            paths.append(p)
        # Time axis: all four methods on one panel (native traces).
        p = out_dir / f"e1_method_comparison_{stem}_{mtag}_time.pdf"
        if _e1_panel(traces, xkey="t_s", ykey=ykey, xlabel=XLABEL_TIME,
                     ylabel=ylabel, path=p, solvers=NL_SOLVERS,
                     rules=rules) is not None:
            paths.append(p)
    # Combined-component Newton panels (err_u / err_y / err_p overlaid) vs
    # outer iteration and time.
    pci = out_dir / f"e1_method_comparison_{stem}_erruyp_iter_newton.pdf"
    if _e1_minres_components_panel(traces, xkey="iter", xlabel=XLABEL_ITER,
                                   path=pci, solver="newton") is not None:
        paths.append(pci)
    pcm = out_dir / f"e1_method_comparison_{stem}_erruyp_time_newton.pdf"
    if _e1_minres_components_panel(traces, xkey="t_s", xlabel=XLABEL_TIME,
                                   path=pcm, solver="newton") is not None:
        paths.append(pcm)
    # --- convergence metrics: relative reduced-gradient norm for gd, ncg and
    # lbfgs (their stopping quantity); the Hilbert relative KKT residual for
    # Newton (its stopping quantity) -- plus the ``kkt_time`` panel overlaying
    # all four methods on the one metric they share (the Hilbert KKT residual,
    # computed at every trace point of every solver).
    for xkey, xlabel, xtag in _E1_XAXES:
        pg = out_dir / f"e1_method_comparison_{stem}_grad_{xtag}.pdf"
        if _e1_panel(traces, xkey=xkey, ykey="grad_rel", xlabel=xlabel,
                     ylabel=YLABEL_GRAD, path=pg,
                     solvers=NL_REDUCED_SOLVERS, rules=rules) is not None:
            paths.append(pg)
    pk = out_dir / f"e1_method_comparison_{stem}_kkt_iter_newton.pdf"
    if _e1_panel(traces, xkey="iter", ykey="kkt_rel", xlabel=XLABEL_ITER,
                 ylabel=YLABEL_KKT, path=pk,
                 solvers=NL_ALLATONCE_SOLVERS) is not None:
        paths.append(pk)
    pkt = out_dir / f"e1_method_comparison_{stem}_kkt_time.pdf"
    if _e1_panel(traces, xkey="t_s", ykey="kkt_rel", xlabel=XLABEL_TIME,
                 ylabel=YLABEL_KKT, path=pkt, solvers=NL_SOLVERS,
                 rules=rules) is not None:
        paths.append(pkt)
    return paths


def e2_semilinear(results_root, out_dir) -> list[Path]:
    # One shared panel for all four methods: Newton's recorded iteration is an
    # outer step like the others'.
    getx = lambda r: 2.0 ** (-int(r["discret_level"])) if r.get("discret_level") is not None else None
    p = _metric_vs_axis(
        results_root, "e2_mesh_independence_semilinear", getx=getx,
        xlabel=r"$h = 2^{-L}$", xscale=("log", 2),
        gety=iterations, ylabel=YLABEL_ITERS, yscale="linear",
        out_path=out_dir / "e2_mesh_independence_semilinear.pdf",
        solvers=NL_SOLVERS, ylim=(0, None), y_plain=True)
    return [p] if p is not None else []


def e2_time_semilinear(results_root, out_dir) -> list[Path]:
    # One shared panel for all four methods, as in e2_semilinear (Newton's
    # recorded iteration is an outer step like the others').
    p = _metric_vs_axis(
        results_root, "e2_time_independence_semilinear", getx=_tau_getx,
        xlabel=r"$\tau = T / n_t$", xscale=("log", 2),
        gety=iterations, ylabel=YLABEL_ITERS, yscale="linear",
        out_path=out_dir / "e2_time_independence_semilinear.pdf",
        solvers=NL_SOLVERS, ylim=(0, None), y_plain=True,
        legend_loc="upper right")
    return [p] if p is not None else []


def e3_semilinear(results_root, out_dir) -> list[Path]:
    out = []
    getx = lambda r: float(r["alpha"]) if r.get("alpha") is not None else None
    exp_id = "e3_regularization_semilinear"
    # One shared outer-iteration panel for all four methods (see the e2 note),
    # on a log axis labelled at the decades so counts of different magnitude
    # share one readable scale.
    p = _metric_vs_axis(
        results_root, exp_id, getx=getx, xlabel=r"$\alpha$",
        xscale=("log",), gety=iterations,
        ylabel=YLABEL_ITERS,
        out_path=out_dir / "e3_regularization_semilinear.pdf",
        solvers=NL_SOLVERS, yscale="log", y_decade=True)
    if p is not None:
        out.append(p)
    p = _metric_vs_axis(
        results_root, exp_id, getx=getx, xlabel=r"$\alpha$", xscale=("log",),
        gety=lambda r: r.get(TIME_COLUMN), ylabel=YLABEL_WALLTIME,
        yscale="log", out_path=out_dir / "e3_regularization_semilinear_time.pdf",
        solvers=NL_SOLVERS)
    if p is not None:
        out.append(p)
    return out


def _e4s_panel(traces, *, ykey, ylabel, path, per_component=False):
    """Plot one semilinear e4 panel vs time, a marker per outer Newton iteration.

    One curve per precond setting (per error component when ``per_component``).
    Time is the cost axis here: the inner MINRES work per Newton step differs
    between the two arms, and the companion table reports it instead."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=FIGSIZE)
    plotted = False
    if per_component:
        series = [(ck, f"${comp}$", color, None)
                  for ck, comp, color in _E4_ERR_COMPONENTS]
    else:
        series = [(ykey, None, None, None)]
    for pre, (pcolor, ls, marker) in _E4_PRECOND:
        tr = traces.get(pre)
        if not tr:
            continue
        for ck, comp_label, ccolor, _ in series:
            xs, ys = _series(tr, "t_s", ck)
            if not xs:
                continue
            color = ccolor or pcolor
            label = (f"{comp_label} ({PRECOND_LABEL[pre][:5]}.)"
                     if comp_label else PRECOND_LABEL[pre])
            ax.semilogy(xs, ys, ls=ls, marker=marker, color=color,
                        markevery=1, label=label)
            plotted = True
    if not plotted:
        plt.close(fig)
        return None
    ax.set_xlabel(XLABEL_TIME)
    ax.set_ylabel(ylabel)
    _decade_only_yaxis(ax)
    ax.legend(handlelength=DASHED_HANDLELENGTH,
              **({"ncol": 2, "fontsize": 7} if per_component else {}))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def e4_semilinear(results_root, out_dir) -> list[Path]:
    traces: dict[str, Any] = {}
    for r, tr in load_traces(results_root, "e4_preconditioning_semilinear"):
        if r.get("solver_name") == "newton" and tr:
            traces[r.get("precond")] = tr
    if not traces:
        return []
    paths: list[Path] = []
    kp = out_dir / "e4_preconditioning_semilinear_kkt.pdf"
    if _e4s_panel(traces, ykey="kkt_rel", ylabel=YLABEL_KKT, path=kp) is not None:
        paths.append(kp)
    ep = out_dir / "e4_preconditioning_semilinear_err.pdf"
    if _e4s_panel(traces, ykey=None, ylabel=YLABEL_ERR, path=ep,
                  per_component=True) is not None:
        paths.append(ep)
    return paths


def e5_semilinear(results_root, out_dir) -> list[Path]:
    paths: list[Path] = []
    by_method = _e5_traces_by_method(results_root, "e5_linesearch_semilinear")
    for method in _E5_METHODS:
        rule_traces = by_method.get(method)
        if not rule_traces:
            continue
        for xkey, xlabel, xtag in _E5_XAXES:
            p = out_dir / f"e5_linesearch_semilinear_{method}_{xtag}.pdf"
            if _e5_panel(rule_traces, xkey=xkey, xlabel=xlabel,
                         path=p) is not None:
                paths.append(p)
    return paths


def e6_semilinear(results_root, out_dir) -> list[Path]:
    paths = []
    p = _e6_spatial(results_root, "semilinear",
                    "e6_discretization_error_semilinear", 2, out_dir,
                    solver="newton")
    if p is not None:
        paths.append(p)
    p = _e6_temporal(results_root, out_dir,
                     exp_id="e6_temporal_error_semilinear",
                     stem="semilinear", solver="newton")
    if p is not None:
        paths.append(p)
    return paths


# ===========================================================================
# Driver
# ===========================================================================
_BUILDERS = (e1, e2, e2_time, e3, e4, e5, e6,
             e1_semilinear, e2_semilinear, e2_time_semilinear, e3_semilinear,
             e4_semilinear, e5_semilinear, e6_semilinear)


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
