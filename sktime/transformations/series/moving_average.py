#!/usr/bin/env python3 -u
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Trailing moving average for time series."""

__author__ = ["wannabtl"]
__all__ = ["MovingAverageTransformer"]

from numbers import Integral

from sktime.transformations.base import BaseTransformer


class MovingAverageTransformer(BaseTransformer):
    """Average the current and preceding observations in a trailing window.

    Each input segment starts with a partial window. The first output equals
    the first observation, and the window grows until it reaches the specified
    length. The output retains the input time index.

    Parameters
    ----------
    window_length : int
        Maximum number of consecutive time points to average. Must be at least 2.

    Examples
    --------
    >>> import pandas as pd
    >>> from sktime.transformations.series.moving_average import MovingAverageTransformer
    >>> y = pd.Series([6, 9, 12, 15, 18])
    >>> MovingAverageTransformer(window_length=3).fit_transform(y).tolist()
    [6.0, 7.5, 9.0, 12.0, 15.0]
    """

    _tags = {
        "authors": ["wannabtl"],
        "scitype:transform-input": "Series",
        "scitype:transform-output": "Series",
        "scitype:instancewise": True,
        "X_inner_mtype": ["pd.DataFrame", "pd.Series"],
        "y_inner_mtype": "None",
        "fit_is_empty": True,
        "transform-returns-same-time-index": True,
        "capability:multivariate": True,
        "capability:inverse_transform": False,
    }

    def __init__(self, window_length):
        if not isinstance(window_length, Integral) or window_length < 2:
            raise ValueError(f"window_length must be an integer >= 2, got {window_length}")
        self.window_length = window_length
        super().__init__()

    def _transform(self, X, y=None):
        """Compute the trailing mean independently for each column."""
        return X.rolling(window=self.window_length, min_periods=1).mean()

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        return [{"window_length": 7}, {"window_length": 2}]
