import math

import pytest

from ocpde.utils.validation import nonnegative_finite, positive_finite


def test_positive_finite():
    assert positive_finite("2.5", "value") == 2.5
    for value in (0.0, -1.0, math.inf, -math.inf, math.nan):
        with pytest.raises(
            ValueError, match="value must be finite and positive"
        ):
            positive_finite(value, "value")


def test_nonnegative_finite():
    assert nonnegative_finite(0, "value") == 0.0
    assert nonnegative_finite("2.5", "value") == 2.5
    for value in (-1.0, math.inf, -math.inf, math.nan):
        with pytest.raises(
            ValueError, match="value must be finite and non-negative"
        ):
            nonnegative_finite(value, "value")
