"""Degenerate-input conventions of the shared stopping primitives.

These cover the two defensive branches that no solver run reaches.
"""

import numpy as np

from ocpde.diagnostics import _as_meta_value
from ocpde.utils.stopping import is_converged, relative_quantity, stopping_target


def test_relative_quantity_conventions():
    assert relative_quantity(1.0, 4.0) == 0.25
    # A zero reference has no scale: the absolute value passes through, which
    # is what ``is_converged`` then compares against ``atol`` alone.
    assert relative_quantity(3.0, 0.0) == 3.0
    assert stopping_target(0.0, 1e-6, 0.0) == 0.0
    assert not is_converged(3.0, 0.0, 1e-6, 0.0)
    # Non-finite / negative inputs cannot be reduced with ``max`` safely.
    for value, reference in ((np.nan, 1.0), (np.inf, 1.0), (-1.0, 1.0),
                             (1.0, np.nan), (1.0, -1.0)):
        assert relative_quantity(value, reference) == float("inf")


def test_diagnostic_meta_values_are_json_native():
    assert _as_meta_value(None) is None
    assert _as_meta_value("kkt") == "kkt"
    assert _as_meta_value(np.bool_(True)) is True
    # Anything else is stringified rather than escaping into json.dumps.
    assert _as_meta_value(np.str_("hilbert")) == "hilbert"
    assert _as_meta_value(np.float64(1.5)) == "1.5"
