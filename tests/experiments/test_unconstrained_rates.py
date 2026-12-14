"""Discretisation-rate sanity of the unconstrained suite.

Runs MINRES on UCD1 for a few mesh levels and checks the fitted
log-log slope of the relative L2 errors lies in the P1 band [1.8, 2.2].
"""

from __future__ import annotations

import pytest

from experiments.common.loaders import fit_loglog_slope
from experiments.unconstrained.harness.driver import run_one


@pytest.fixture(scope="module")
def rate_data():
    levels = [5, 6, 7, 8]
    recs = []
    for L in levels:
        rec, _ = run_one(
            {"problem": "ucd1", "backend": "native", "discret_level": L,
             "alpha": 1e-2, "use_lumped_mass": False, "solver": "minres"},
            exp_id="test_rates",
        )
        recs.append(rec)
    hs = [2.0 ** (-L) for L in levels]
    return hs, recs


@pytest.mark.parametrize("field", ["err_y_L2_rel", "err_u_L2_rel", "err_p_L2_rel"])
def test_l2_slope_in_band(rate_data, field):
    hs, recs = rate_data
    ys = [float(r[field]) for r in recs]
    slope = fit_loglog_slope(hs, ys)
    assert 1.8 <= slope <= 2.2, f"{field} slope {slope:.3f} outside [1.8, 2.2]"


def test_h1_state_slope(rate_data):
    hs, recs = rate_data
    ys = [float(r["err_y_H1_rel"]) for r in recs]
    slope = fit_loglog_slope(hs, ys)
    # On the structured mesh the optimal state is superclose to the nodal
    # interpolant, so the H1 rate exceeds the generic P1 first order; the band
    # only checks a sane, clearly converging rate.
    assert 1.3 <= slope <= 2.3, f"H1 y slope {slope:.3f} unexpected"
