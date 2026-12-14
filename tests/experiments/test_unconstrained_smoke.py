"""Smoke test for the unconstrained suite (``experiments.unconstrained``).

Runs the ``smoke`` catalog spec (``discret_level=4``, alpha=1e-2, all five
solvers, native backend) and checks that every run produced a re-loadable
result and that the solvers agree on the discrete minimiser.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from experiments.common.loaders import load_rows
from experiments.unconstrained.harness.run import run_experiment

_SOLVERS = {"minres", "cg", "gd", "ncg", "lbfgs"}


@pytest.fixture(scope="module")
def smoke_results(tmp_path_factory):
    results_dir = tmp_path_factory.mktemp("uc_smoke")
    run_experiment("smoke", results_root=results_dir, workers=1)
    return results_dir, "smoke"


def test_all_runs_present_and_loadable(smoke_results):
    results_dir, exp_id = smoke_results
    rows = load_rows(results_dir, exp_id)
    assert len(rows) == 5
    assert {r["solver_name"] for r in rows} == _SOLVERS
    json_files = list((Path(results_dir) / exp_id).glob("run_*.json"))
    assert len(json_files) == 5


def test_cross_solver_agreement(smoke_results):
    results_dir, exp_id = smoke_results
    rows = load_rows(results_dir, exp_id)
    # All solvers reach the same discrete minimiser.
    err_u = {r["solver_name"]: float(r["err_u_L2_rel"]) for r in rows}
    vals = np.array(list(err_u.values()))
    assert np.all(np.isfinite(vals))
    assert (vals.max() - vals.min()) / vals.mean() < 1e-2, err_u
    phis = np.array([float(r["phi_final"]) for r in rows])
    assert (phis.max() - phis.min()) / abs(phis.mean()) < 1e-3, phis


def test_kkt_residual_small(smoke_results):
    results_dir, exp_id = smoke_results
    rows = load_rows(results_dir, exp_id)
    # Converged relative to the (large, coarse-mesh) discretisation error.
    for r in rows:
        assert float(r["kkt_rel"]) < 1e-2, (r["solver_name"], r["kkt_rel"])


def test_work_columns(smoke_results):
    results_dir, exp_id = smoke_results
    for r in load_rows(results_dir, exp_id):
        name = r["solver_name"]
        n = {k: int(float(r[k])) for k in (
            "n_iter", "inner_iter_total", "lin_iter", "n_vcycles", "n_pde_solves")}
        if name in ("minres", "cg"):
            # One outer iteration; its Krylov steps are the inner iterations.
            assert n["n_iter"] == 1, name
            assert n["inner_iter_total"] == n["lin_iter"] > 0, name
        else:
            assert n["inner_iter_total"] == n["lin_iter"] == 0, name
        # MINRES runs V-cycles only, cg, gd, ncg and lbfgs exact solves only.
        if name == "minres":
            assert n["n_pde_solves"] == 0 and n["n_vcycles"] > 0
        else:
            assert n["n_vcycles"] == 0 and n["n_pde_solves"] > 0, name


def test_timing_columns(smoke_results):
    results_dir, exp_id = smoke_results
    rows = load_rows(results_dir, exp_id)
    for r in rows:
        t = {k: float(r[k]) for k in (
            "t_wiring_s", "t_ctor_s", "t_solve_s", "t_kkt_s", "t_tune_s",
            "t_trace_s", "t_solve_net_s")}
        assert 0.0 <= t["t_ctor_s"] <= t["t_solve_s"], r["solver_name"]
        assert t["t_tune_s"] == 0.0
        assert t["t_solve_net_s"] == pytest.approx(
            t["t_wiring_s"] + t["t_solve_s"] - t["t_kkt_s"] - t["t_trace_s"])
        # minres, cg and lbfgs book stopping cost; gd and ncg reuse their step's solve.
        if r["solver_name"] in ("minres", "cg", "lbfgs"):
            assert t["t_kkt_s"] > 0.0
        else:
            assert t["t_kkt_s"] == 0.0
        assert int(float(r["n_workers"])) == 1
