"""Tests for MovingAverageTransformer."""

import pandas as pd
import pytest

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.series.moving_average import MovingAverageTransformer

pytestmark = pytest.mark.skipif(
    not run_test_for_class(MovingAverageTransformer),
    reason="run test only if MovingAverageTransformer is available",
)


def test_trailing_average():
    """Partial and full windows end at the current point and keep its index."""
    index = pd.date_range("2026-01-01", periods=5)
    series = pd.Series([6, 9, 12, 15, 18], index=index, name="value")
    result = MovingAverageTransformer(window_length=3).fit_transform(series)
    expected = pd.Series([6.0, 7.5, 9.0, 12.0, 15.0], index=index, name="value")
    pd.testing.assert_series_equal(result, expected)


def test_short_segment():
    """A new segment starts fresh, even when shorter than the window."""
    transformer = MovingAverageTransformer(window_length=5)
    transformer.fit(pd.DataFrame({"a": [90, 80, 70], "b": [40, 50, 60]}))
    segment = pd.DataFrame({"a": [2, 6], "b": [9, 3]}, index=[10, 11])
    expected = pd.DataFrame({"a": [2.0, 4.0], "b": [9.0, 6.0]}, index=segment.index)
    pd.testing.assert_frame_equal(transformer.transform(segment), expected)


def test_future_values_do_not_affect_past():
    """Changing a later value leaves all previous outputs unchanged."""
    series = pd.Series([1, 2, 3, 4, 5])
    transformer = MovingAverageTransformer(window_length=4)
    original = transformer.fit_transform(series)
    series.iloc[-1] = 1000
    changed = transformer.transform(series)
    pd.testing.assert_series_equal(original.iloc[:-1], changed.iloc[:-1])


@pytest.mark.parametrize("window_length", [1, 2.5])
def test_invalid_window_length(window_length):
    """Reject window lengths outside the integer range."""
    with pytest.raises(ValueError, match="window_length"):
        MovingAverageTransformer(window_length=window_length)
