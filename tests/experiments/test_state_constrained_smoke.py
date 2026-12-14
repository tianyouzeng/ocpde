"""Wiring smoke test for the state-constrained experiment suite.

One tiny elliptic run per driver through the real ``run_one`` pipeline
(L=3, 49 free DOFs), asserting the shared record contract: convergence under the
common state-box KKT stop (and under s2's primal-dual stop), the post-hoc
metric agreeing with the gate, the error references, and the bookkeeping
columns being populated.
"""

from __future__ import annotations

import numpy as np
import pytest

from experiments.state_constrained.harness.driver import run_one
from experiments.state_constrained.harness.record import CSV_COLUMNS, config_hash
from experiments.state_constrained.problems import scd1

# The suite's headline alpha.  The data are the continuous problem's, so the
# discrete multiplier only approaches the exact one under refinement.
_BASE = {"problem": "scd1", "discret_level": 3, "alpha": 0.01}


@pytest.mark.parametrize("solver", ["my", "lav", "alm", "admm"])
def test_run_one_converges(solver):
    rec, full = run_one({**_BASE, "solver": solver}, "pytest_smoke")
    assert rec["converged"], rec["stop_reason"]
    # All six KKT blocks gate at the single outer rtol.
    assert rec["kkt_rel"] <= 1e-5
    assert rec["n_iter"] > 0
    assert rec["inner_iter_total"] > 0
    # The reference is the continuous solution, so the error is floored by
    # the L=3 finite-element error.
    assert rec["err_u_L2cont_rel"] < 0.25
    # The multiplier's exact Lebesgue density on Omega_R is 1; its total mass
    # is h-dependent through the boundary strip the free-DOF hats cannot carry.
    assert abs(rec["mu_density_omega_r"] - 1.0) < 0.05
    assert 0.0 <= rec["t_kkt_s"] <= rec["t_solve_s"]
    assert 0.0 <= rec["t_ctor_s"] <= rec["t_solve_s"]
    assert rec["t_solve_net_s"] == pytest.approx(
        rec["t_wiring_s"] + rec["t_solve_s"] - rec["t_kkt_s"] - rec["t_tune_s"])
    # Only admm chooses a parameter itself (its curvature-based beta).
    assert (rec["t_tune_s"] > 0.0) == (solver == "admm")
    log = full["outer_log"]
    assert len(log) == rec["n_iter"]
    assert sum(entry["inner"] for entry in log) == rec["inner_iter_total"]
    # Measured work: V-cycles for the multigrid family, exact solves for the
    # cholmod one, whose inner CG steps are its Krylov iterations.
    if solver == "admm":
        assert rec["n_vcycles"] == 0 and rec["n_pde_solves"] > 0
        assert rec["lin_iter"] == rec["inner_iter_total"]
    else:
        assert rec["n_pde_solves"] == 0 and rec["n_vcycles"] > 0
        assert rec["lin_iter"] > 0


@pytest.mark.parametrize("solver", ["my", "lav", "alm"])
def test_convergence_trace(solver):
    """The s1 trace: one snapshot per iteration, ending at the reported tuple.

    ``admm`` is covered by ``alm``: both snapshot inside the shared outer-gate
    ``evaluate`` hook.
    """
    rec, full = run_one(
        {**_BASE, "solver": solver, "convergence_trace": True}, "pytest_smoke")
    trace = full["convergence_trace"]
    assert trace, "trace requested but empty"
    assert [r["iter"] for r in trace] == list(range(1, len(trace) + 1))
    # Iteration unit: inner SSN steps for the regularization drivers (each
    # snapshot tagged with its eps-stage), outer updates for the multiplier
    # drivers.
    if solver in ("my", "lav"):
        assert len(trace) == rec["inner_iter_total"]
        assert [r["stage"] for r in trace] == sorted(r["stage"] for r in trace)
        assert trace[-1]["eps"] == pytest.approx(rec["eps_final"])
    else:
        assert len(trace) == rec["n_iter"]
        assert "stage" not in trace[-1]
    # The last snapshot is the reported solution, judged by the same criterion;
    # its error is the record's continuous-L2 one (expanded vs. quadrature).
    assert trace[-1]["kkt_rel"] == pytest.approx(rec["kkt_rel"], rel=1e-8)
    assert trace[-1]["err_u_rel"] == pytest.approx(
        rec["err_u_L2cont_rel"], rel=1e-6)
    assert all(t["t_s"] <= s["t_s"] for t, s in zip(trace, trace[1:]))
    # Trace cost is measured and excluded from the published net time.
    assert rec["t_trace_s"] > 0.0
    assert rec["t_solve_net_s"] == pytest.approx(
        rec["t_wiring_s"] + rec["t_solve_s"] - rec["t_kkt_s"] - rec["t_tune_s"]
        - rec["t_trace_s"])
    # The trace's time axis starts at the reported pre-solve time.
    assert trace[0]["t_s"] >= (rec["t_wiring_s"] + rec["t_ctor_s"]
                               - rec["t_tune_s"])


@pytest.mark.parametrize("solver", ["my", "lav"])
def test_start_mode_cold_vs_warm(solver):
    """s1's two settings: one stage at eps*, or a preliminary stage then eps*."""
    cold, cold_full = run_one(
        {**_BASE, "solver": solver, "start_mode": "cold"}, "pytest_smoke")
    warm, _ = run_one(
        {**_BASE, "solver": solver, "start_mode": "warm"}, "pytest_smoke")
    # Both settings terminate at the same calibrated eps*, whose cost sits
    # outside the reported solve.
    assert cold["eps_target"] == warm["eps_target"]
    assert cold["eps_final"] == pytest.approx(cold["eps_target"])
    assert cold_full["eps_calibration"]["calib_converged"]
    assert cold["t_calib_s"] > 0.0
    assert cold["n_calib_inner"] > 0
    # cold: the single eps* stage.  warm: the 1e-2 preliminary stage and eps*,
    # with no intermediate decade in between.
    assert cold["n_iter"] == 1
    assert warm["n_iter"] == 2
    for rec in (cold, warm):
        assert rec["converged"], rec["stop_reason"]
        assert rec["kkt_rel"] <= 1e-5


@pytest.mark.parametrize("solver", ["alm", "admm"])
def test_residual_stop_trace(solver):
    """s2's stop: the driver's own primal-dual residual, KKT still traced.

    Neither penalty rule reads the KKT gate, so the iterates are those of the
    KKT-gated run and only the exit moves: the two traces share their common
    prefix exactly.
    """
    cfg = {**_BASE, "solver": solver, "convergence_trace": True}
    rec, full = run_one({**cfg, "stop_criterion": "residual"}, "pytest_smoke")
    _, kkt_full = run_one(cfg, "pytest_smoke")
    assert rec["converged"], rec["stop_reason"]
    assert rec["stop_reason"] == "converged"
    assert rec["tol_kind"] == "pd_rel"
    # The gate is the pair itself (alm's dual member is its stage solve,
    # certified at the inner tolerance).
    assert rec["primal_rel_final"] <= 1e-5
    assert rec["dual_rel_final"] <= 1e-5
    # No KKT gate is evaluated, so there is no stopping cost to subtract; the
    # trace's own evaluations are booked to t_trace_s.
    assert rec["t_kkt_s"] == 0.0
    assert rec["t_trace_s"] > 0.0
    trace, kkt_trace = full["convergence_trace"], kkt_full["convergence_trace"]
    assert len(trace) == rec["n_iter"]
    assert trace[-1]["kkt_rel"] == pytest.approx(rec["kkt_rel"], rel=1e-8)
    # Loose enough for threaded reductions to reorder; a moved iterate would
    # differ at O(1).
    n = min(len(trace), len(kkt_trace))
    assert [t["kkt_rel"] for t in trace[:n]] == pytest.approx(
        [t["kkt_rel"] for t in kkt_trace[:n]], rel=1e-6)


def test_discrete_reference():
    """s4's reference: the discrete optimum, so only the eps-error is left.

    At a fixed small eps Lavrentiev is ``O(eps)`` from the discrete optimum,
    while its distance to the continuous solution stays at the L=3
    finite-element error.
    """
    rec, _ = run_one(
        {**_BASE, "solver": "lav", "discrete_reference": True,
         "stop_criterion": "path", "eps_fixed": 1e-10, "warm_path": True},
        "pytest_smoke")
    assert rec["converged"], rec["stop_reason"]
    for field in "yup":
        for norm in ("L2", "H1", "Linf"):
            assert f"err_{field}_{norm}disc_rel" in CSV_COLUMNS
            assert np.isfinite(rec[f"err_{field}_{norm}disc_rel"])
    assert rec["err_u_L2disc_rel"] < 1e-7
    assert rec["err_u_L2cont_rel"] > 0.1
    # Off unless asked for: the columns stay blank.
    plain, _ = run_one({**_BASE, "solver": "alm"}, "pytest_smoke")
    assert "err_u_L2disc_rel" not in plain


def test_continuous_data_closed_forms():
    """f and y_d agree with the rates study's independent implementation.

    The rates side study is kept out of version control, so the check runs
    only where it is present.
    """
    fields = pytest.importorskip("experiments.state_constrained.rates.fields")
    rng = np.random.default_rng(0)
    x = rng.random((4000, 2))
    np.testing.assert_allclose(scd1.source_exact(x),
                               fields.source(x, 0.5), rtol=0, atol=1e-12)
    for alpha in (1.0, 1e-2, 1e-4):
        np.testing.assert_allclose(scd1.desired_exact(x, alpha),
                                   fields.desired(x, 0.5, alpha),
                                   rtol=0, atol=1e-12)


def test_solver_irrelevant_axes_do_not_fork_hashes():
    base = {**_BASE, "solver": "admm"}
    # eps_fixed / start_mode are my/lav knobs; admm's hash must ignore them, so
    # s1's start-mode axis collapses to one alm/admm run.
    assert config_hash(base) == config_hash({**base, "eps_fixed": 1e-4})
    assert config_hash(base) == config_hash({**base, "start_mode": "cold"})
    # convergence_trace is a pure diagnostic: toggling it must not fork the run.
    assert config_hash(base) == config_hash({**base, "convergence_trace": True})


def test_csv_columns_unique():
    assert len(CSV_COLUMNS) == len(set(CSV_COLUMNS))
