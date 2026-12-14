"""Smoke test for the semilinear CCD3 benchmark (``experiments.control_constrained``).

Runs the ``smoke_ccd3`` catalog spec (``discret_level=2``, ``n_t=4``,
alpha=1e-3, box [-1, 1], all six solver keys) into a tmp results root and
checks that every run produced a re-loadable result, that the controls are
box-feasible with a small common KKT residual, and that the solvers agree on
the discrete minimiser.  Both PDE families (multigrid for ssn/ssn_exact/uzawa,
CHOLMOD for admm/admm_exact/cp) lower the IMEX scheme, so all six solvers
share one discrete OCP.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from experiments.common.loaders import load_rows
from experiments.control_constrained.harness.run import run_experiment

_MULTIGRID_FAMILY = {"ssn", "ssn_exact", "uzawa"}
_CHOLMOD_FAMILY = {"admm", "admm_exact", "cp"}
_SOLVERS = _MULTIGRID_FAMILY | _CHOLMOD_FAMILY


@pytest.fixture(scope="module")
def smoke_results(tmp_path_factory):
    results_dir = tmp_path_factory.mktemp("cc_ccd3_smoke")
    run_experiment("smoke_ccd3", results_root=results_dir, workers=1)
    return results_dir, "smoke_ccd3"


def test_all_runs_present_and_loadable(smoke_results):
    results_dir, exp_id = smoke_results
    rows = load_rows(results_dir, exp_id)
    assert len(rows) == 6
    assert {r["solver_name"] for r in rows} == _SOLVERS
    json_files = list((Path(results_dir) / exp_id).glob("run_*.json"))
    assert len(json_files) == 6


def test_family_and_scheme_recorded(smoke_results):
    results_dir, exp_id = smoke_results
    rows = load_rows(results_dir, exp_id)
    for r in rows:
        fam = "multigrid" if r["solver_name"] in _MULTIGRID_FAMILY else "cholmod"
        assert r["pde_family"] == fam, (r["solver_name"], r["pde_family"])
        assert r["time_scheme"] == "imex", (r["solver_name"], r["time_scheme"])


def test_converged_feasible_and_kkt_small(smoke_results):
    results_dir, exp_id = smoke_results
    rows = load_rows(results_dir, exp_id)
    for r in rows:
        s = r["solver_name"]
        assert bool(r["converged"]), (s, r.get("stop_reason"), r.get("kkt_rel"))
        assert float(r["kkt_rel"]) < 1e-5, (s, r["kkt_rel"])
        # Uzawa and CP project inside their control updates (exactly
        # box-feasible).  Under the suite's clip_control=False (see
        # solvers/specs.py) SSN reports its unclipped Newton iterate and ADMM
        # its unprojected u-subproblem iterate, whose box infeasibility
        # vanishes with the KKT residual.
        tol = 1e-10 if s in ("uzawa", "cp") else 1e-5
        assert float(r["feas_violation"]) <= tol, (s, r["feas_violation"])
        # J* is finite at the headline (alpha, lb, ub) the smoke uses.
        assert np.isfinite(float(r["J_h"])) and float(r["J_h"]) > 0.0, (s, r["J_h"])
        assert np.isfinite(float(r["J_gap"])), (s, r["J_gap"])


def _spread(rows, col):
    vals = np.array([float(r[col]) for r in rows])
    assert np.all(np.isfinite(vals)), (col, vals)
    return (vals.max() - vals.min()) / max(abs(vals.mean()), 1e-30)


def test_all_solvers_agree(smoke_results):
    results_dir, exp_id = smoke_results
    rows = load_rows(results_dir, exp_id)
    # One discrete OCP for all six solvers -> one minimiser.
    assert _spread(rows, "err_u_L2_rel") < 1e-4
    assert _spread(rows, "phi_final") < 1e-5
