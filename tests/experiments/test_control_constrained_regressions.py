"""Regressions for the control-constrained suite (``experiments.control_constrained``).

On the semilinear CCD3 harness:

* A capped tight-rtol SSN run is recorded as not converged: the record's
  ``converged``, ``stop_reason`` and ``n_iter`` are the solver's own, at the
  run's ``rtol``; SSN's active-set-stabilization iteration is a diagnostic
  column only, since on a nonlinear PDE the residual keeps contracting after
  the active set settles.
* A convergence trace ends at ``n_iter``.
* CCD3 rejects ``t_final != 1``: the fixed ``A_COEF`` enforces the
  manufactured adjoint's terminal condition ``q(1) = 0`` only at ``T = 1``.
"""

from __future__ import annotations

import pytest

from experiments.control_constrained.harness.driver import run_one
from experiments.control_constrained.problems import build_case

_TINY_CCD3 = {
    "problem": "ccd3", "discret_level": 2, "n_t": 4, "alpha": 1e-3,
    "lower_bound": -1.0, "upper_bound": 1.0, "t_final": 1.0,
    "use_lumped_mass": True,
}


def test_capped_tight_rtol_ssn_stays_nonconverged():
    # A stop above the configured rtol but below the suite's default 1e-6
    # must still read as not converged.
    cfg = {**_TINY_CCD3, "solver": "ssn",
           "solver_opts": {"rtol": 1e-8, "atol": 1e-11, "max_iter": 3}}
    rec, _ = run_one(cfg, "adhoc")
    assert 1e-8 < float(rec["kkt_rel"]) < 1e-6, rec["kkt_rel"]
    assert rec["converged"] is False
    assert rec["stop_reason"] == "max_iter"
    assert rec["n_iter"] == 3
    # The active set settles before the residual meets the tolerance.
    assert rec["active_set_stable_iter"] == 2


def test_uncapped_tight_rtol_ssn_converges():
    # A larger cap reaches the tight tolerance, so the previous test's
    # non-convergence comes from the cap, not from an unreachable tolerance.
    cfg = {**_TINY_CCD3, "solver": "ssn",
           "solver_opts": {"rtol": 1e-8, "atol": 1e-11, "max_iter": 10}}
    rec, _ = run_one(cfg, "adhoc")
    assert rec["converged"] is True
    assert rec["stop_reason"] == "converged"
    assert float(rec["kkt_rel"]) <= 1e-8
    assert rec["n_iter"] > rec["active_set_stable_iter"]


@pytest.mark.parametrize("solver, first", [("ssn", 0), ("uzawa", 1)])
def test_trace_ends_at_n_iter(solver, first):
    # SSNNonlinear also tests its initial iterate, traced as iteration 0.
    cfg = {**_TINY_CCD3, "solver": solver, "convergence_trace": True}
    rec, run = run_one(cfg, "adhoc")
    iters = [p["iter"] for p in run["convergence_trace"]]
    assert iters == list(range(first, rec["n_iter"] + 1))


def test_ccd3_rejects_t_final_not_one():
    with pytest.raises(ValueError, match="t_final = 1"):
        build_case({**_TINY_CCD3, "t_final": 2.0, "solver": "ssn"})
