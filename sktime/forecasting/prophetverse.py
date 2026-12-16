# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Interfaces to estimators from prophetverse with native fallback."""

__author__ = ["felipeangelimvieira"]  # fkiraly for adapter

import numpy as np
import pandas as pd

from sktime.forecasting.base import BaseForecaster
from sktime.forecasting.base._delegate import _DelegatedForecaster
from sktime.utils.dependencies import _check_soft_dependencies


def _has_prophetverse() -> bool:
    return bool(_check_soft_dependencies("prophetverse>=0.8.0", severity="none"))


def _time_coord(index: pd.Index, t0=None, span=None):
    """Convert Datetime/Period/numeric index to normalized float coordinates."""
    if isinstance(index, pd.PeriodIndex):
        raw = index.to_timestamp().asi8.astype(np.float64) / 86400e9
    elif isinstance(index, pd.DatetimeIndex):
        raw = index.asi8.astype(np.float64) / 86400e9
    else:
        raw = np.asarray(index, dtype=np.float64)
    if t0 is None:
        t0 = float(raw[0]) if len(raw) else 0.0
    if span is None:
        span = float(raw[-1] - raw[0]) if len(raw) > 1 else 1.0
        if abs(span) < 1e-12:
            span = 1.0
    return (raw - t0) / span, t0, span


def _infer_seasonal_periods(index: pd.Index, n_obs: int) -> list[float]:
    """Infer reasonable seasonal periods in normalized time units."""
    if isinstance(index, pd.PeriodIndex):
        freq = (index.freqstr or "").upper()
    elif isinstance(index, pd.DatetimeIndex):
        freq = (index.freqstr or pd.infer_freq(index) or "").upper()
    else:
        freq = ""
    if freq.startswith(("M", "MS", "ME")):
        sp = 12
    elif freq.startswith(("Q", "QS", "QE")):
        sp = 4
    elif freq.startswith("W"):
        sp = 52
    elif freq.startswith("D"):
        sp = 7
    elif freq.startswith(("H", "h")):
        sp = 24
    else:
        sp = 12 if n_obs >= 24 else max(2, n_obs // 4)
    return [float(sp)] if n_obs >= 2 * sp else []


class _NativeProphetverseForecaster(BaseForecaster):
    """Pure numpy/scipy/sklearn MAP additive Prophet-like forecaster.

    Implements piecewise linear/logistic trend + Fourier seasonality +
    optional sktime ``feature_transformer`` + ridge MAP inference.
    """

    _tags = {
        "capability:pred_int": True,
        "capability:pred_int:insample": True,
        "capability:exogenous": True,
        "requires-fh-in-fit": False,
        "y_inner_mtype": "pd.DataFrame",
        "X_inner_mtype": "pd.DataFrame",
        "scitype:y": "univariate",
    }

    def __init__(
        self,
        trend="linear",
        exogenous_effects=None,
        default_effect=None,
        feature_transformer=None,
        noise_scale=None,
        likelihood="normal",
        scale=None,
        rng_key=None,
        inference_engine=None,
        broadcast_mode="estimator",
    ):
        self.trend = trend
        self.exogenous_effects = exogenous_effects
        self.default_effect = default_effect
        self.feature_transformer = feature_transformer
        self.noise_scale = noise_scale
        self.likelihood = likelihood
        self.scale = scale
        self.rng_key = rng_key
        self.inference_engine = inference_engine
        self.broadcast_mode = broadcast_mode
        super().__init__()

    def _design_matrix(self, index: pd.Index, X: pd.DataFrame | None, fit: bool):
        t_norm, t0, span = _time_coord(
            index,
            None if fit else self._t0,
            None if fit else self._span,
        )
        if fit:
            self._t0 = t0
            self._span = span
            n_cp = min(10, max(1, len(index) // 12))
            self._changepoints = np.linspace(0.1, 0.8, n_cp)
            self._step_scale = max(float(len(index) - 1), 1.0)
            self._sps = _infer_seasonal_periods(index, len(index))

        cols = [np.ones_like(t_norm)]
        if str(self.trend).lower() == "logistic":
            cols.append(1.0 / (1.0 + np.exp(-np.clip(4.0 * (t_norm - 0.5), -20, 20))))
        else:
            cols.append(t_norm)
            for cp in self._changepoints:
                cols.append(np.maximum(0.0, t_norm - cp))

        t_steps = t_norm * self._step_scale
        for sp in self._sps:
            for k in range(1, 4):
                angle = 2.0 * np.pi * k * t_steps / sp
                cols.append(np.sin(angle))
                cols.append(np.cos(angle))

        if self.feature_transformer is not None:
            from sklearn.base import clone

            src = X if X is not None else pd.DataFrame(index=index)
            if fit:
                self._ft = clone(self.feature_transformer)
                ft_out = self._ft.fit_transform(src)
            else:
                ft_out = self._ft.transform(src)
            if isinstance(ft_out, (pd.DataFrame, pd.Series)):
                arr = ft_out.to_numpy(dtype=np.float64)
            else:
                arr = np.asarray(ft_out, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[:, None]
            if arr.shape[0] == len(index) and arr.shape[1] > 0:
                cols.append(np.nan_to_num(arr, nan=0.0))
        elif X is not None and X.shape[1] > 0:
            x_num = X.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)
            if x_num.shape[1] > 0:
                cols.append(np.nan_to_num(x_num, nan=0.0))

        mat = np.column_stack(cols)
        if fit:
            self._feat_mean = mat[:, 1:].mean(axis=0)
            self._feat_std = mat[:, 1:].std(axis=0)
            self._feat_std[self._feat_std < 1e-8] = 1.0
        if mat.shape[1] > 1:
            mat[:, 1:] = (mat[:, 1:] - self._feat_mean) / self._feat_std
        return mat

    def _fit(self, y, X=None, fh=None):
        from sklearn.linear_model import Ridge

        self._col_name = y.columns[0]
        y_arr = y.iloc[:, 0].to_numpy(dtype=np.float64)
        self._y_scale = float(self.scale) if self.scale else (float(np.max(np.abs(y_arr))) or 1.0)
        y_scaled = y_arr / self._y_scale

        # Optional multiplicative log transform for positive gamma/negbinomial
        self._log_link = str(self.likelihood).lower() in ("gamma", "negbinomial") and np.all(
            y_arr > 0
        )
        target = np.log(np.maximum(y_scaled, 1e-6)) if self._log_link else y_scaled

        Phi = self._design_matrix(y.index, X, fit=True)
        alpha = float(self.noise_scale) if self.noise_scale is not None else 0.05
        self._reg = Ridge(alpha=max(alpha, 1e-4), fit_intercept=False)
        self._reg.fit(Phi, target)
        fitted = self._reg.predict(Phi)
        self._resid_std = float(np.std(target - fitted)) if len(target) > 1 else 0.05
        return self

    def _predict_target(self, index, X=None):
        Phi = self._design_matrix(index, X, fit=False)
        raw = self._reg.predict(Phi)
        if self._log_link:
            return np.exp(np.clip(raw, -20.0, 20.0)) * self._y_scale
        return raw * self._y_scale

    def _predict(self, fh, X=None):
        abs_idx = fh.to_absolute_index(self.cutoff)
        preds = self._predict_target(abs_idx, X)
        return pd.DataFrame({self._col_name: preds}, index=abs_idx)

    def _predict_quantiles(self, fh, X=None, alpha=None):
        from scipy.stats import norm

        alpha = alpha or [0.5]
        abs_idx = fh.to_absolute_index(self.cutoff)
        Phi = self._design_matrix(abs_idx, X, fit=False)
        raw = self._reg.predict(Phi)
        cols = pd.MultiIndex.from_product([[self._col_name], alpha])
        q_cols = []
        for q in alpha:
            z = float(norm.ppf(np.clip(q, 1e-6, 1.0 - 1e-6)))
            val = raw + z * self._resid_std
            if self._log_link:
                val = np.exp(np.clip(val, -20.0, 20.0)) * self._y_scale
            else:
                val = val * self._y_scale
            q_cols.append(val)
        return pd.DataFrame(np.column_stack(q_cols), index=abs_idx, columns=cols)


class Prophetverse(_DelegatedForecaster):
    """Univariate prophetverse forecaster (delegates to prophetverse or native MAP).

    When ``prophetverse>=0.8.0`` is installed, delegates directly to
    ``prophetverse.sktime.Prophetverse``. Otherwise falls back to a native
    numpy/scipy/sklearn piecewise-trend + Fourier-seasonality MAP forecaster
    compatible with LibraryTS's fixed environment.
    """

    _tags = {
        # packaging info
        # --------------
        "authors": "felipeangelimvieira",
        "maintainers": "felipeangelimvieira",
        # estimator type
        # --------------
        "capability:pred_int": True,
        "capability:pred_int:insample": True,
        "capability:exogenous": True,
        "requires-fh-in-fit": False,
        "y_inner_mtype": "pd.DataFrame",
        "X_inner_mtype": "pd.DataFrame",
        # testing configuration
        # ---------------------
        "tests:vm": True,
    }

    _delegate_name = "_delegate"

    def __init__(
        self,
        trend="linear",
        exogenous_effects=None,
        default_effect=None,
        feature_transformer=None,
        noise_scale=None,
        likelihood="normal",
        scale=None,
        rng_key=None,
        inference_engine=None,
        broadcast_mode="estimator",
    ):
        self.noise_scale = noise_scale
        self.feature_transformer = feature_transformer
        self.trend = trend
        self.exogenous_effects = exogenous_effects
        self.default_effect = default_effect
        self.rng_key = rng_key
        self.scale = scale
        self.likelihood = likelihood
        self.inference_engine = inference_engine
        self.broadcast_mode = broadcast_mode
        super().__init__()

        if _has_prophetverse():
            from prophetverse.sktime import Prophetverse as _UpstreamProphetverse

            self._delegate = _UpstreamProphetverse(**self.get_params())
        else:
            self._delegate = _NativeProphetverseForecaster(**self.get_params())

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        return [
            {"trend": "linear"},
            {"trend": "logistic", "noise_scale": 0.1},
        ]


class _NativeHierarchicalProphetForecaster(BaseForecaster):
    """Native fallback for HierarchicalProphet over single or MultiIndex hierarchies."""

    _tags = {
        "scitype:y": "univariate",
        "capability:exogenous": True,
        "capability:missing_values": False,
        "y_inner_mtype": [
            "pd.DataFrame",
            "pd-multiindex",
            "pd_multiindex_hier",
        ],
        "X_inner_mtype": [
            "pd.DataFrame",
            "pd-multiindex",
            "pd_multiindex_hier",
        ],
        "requires-fh-in-fit": False,
        "X-y-must-have-same-index": False,
        "fit_is_empty": False,
        "capability:pred_int": True,
        "capability:pred_int:insample": True,
    }

    def __init__(
        self,
        trend="linear",
        feature_transformer=None,
        exogenous_effects=None,
        default_effect=None,
        shared_features=None,
        noise_scale=0.05,
        correlation_matrix_concentration=1.0,
        rng_key=None,
        inference_engine=None,
        likelihood=None,
    ):
        self.trend = trend
        self.feature_transformer = feature_transformer
        self.exogenous_effects = exogenous_effects
        self.default_effect = default_effect
        self.shared_features = shared_features
        self.noise_scale = noise_scale
        self.correlation_matrix_concentration = correlation_matrix_concentration
        self.rng_key = rng_key
        self.inference_engine = inference_engine
        self.likelihood = likelihood
        super().__init__()

    def _make_sub(self):
        return _NativeProphetverseForecaster(
            trend=self.trend,
            exogenous_effects=self.exogenous_effects,
            default_effect=self.default_effect,
            feature_transformer=self.feature_transformer,
            noise_scale=self.noise_scale,
            likelihood=self.likelihood or "normal",
        )

    def _fit(self, y, X=None, fh=None):
        self._is_multi = isinstance(y.index, pd.MultiIndex)
        self._index_names = y.index.names
        if not self._is_multi:
            self._single = self._make_sub()
            self._single.fit(y, X=X, fh=fh)
            return self

        self._models = {}
        levels = list(range(y.index.nlevels - 1))
        for key, grp in y.groupby(level=levels, sort=False):
            sub_y = grp.droplevel(levels)
            sub_X = None
            if X is not None and isinstance(X.index, pd.MultiIndex):
                try:
                    sub_X = X.loc[key]
                except KeyError:
                    sub_X = None
            est = self._make_sub()
            est.fit(sub_y, X=sub_X, fh=fh)
            self._models[key] = est
        return self

    def _predict(self, fh, X=None):
        if not self._is_multi:
            return self._single.predict(fh=fh, X=X)

        frames = []
        for key, est in self._models.items():
            sub_X = None
            if X is not None and isinstance(X.index, pd.MultiIndex):
                try:
                    sub_X = X.loc[key]
                except KeyError:
                    sub_X = None
            pred = est.predict(fh=fh, X=sub_X)
            key_tup = key if isinstance(key, tuple) else (key,)
            mi = pd.MultiIndex.from_tuples(
                [key_tup + (t,) for t in pred.index], names=self._index_names
            )
            pred.index = mi
            frames.append(pred)
        return pd.concat(frames)

    def _predict_quantiles(self, fh, X=None, alpha=None):
        if not self._is_multi:
            return self._single.predict_quantiles(fh=fh, X=X, alpha=alpha)

        frames = []
        for key, est in self._models.items():
            sub_X = None
            if X is not None and isinstance(X.index, pd.MultiIndex):
                try:
                    sub_X = X.loc[key]
                except KeyError:
                    sub_X = None
            pred = est.predict_quantiles(fh=fh, X=sub_X, alpha=alpha)
            key_tup = key if isinstance(key, tuple) else (key,)
            mi = pd.MultiIndex.from_tuples(
                [key_tup + (t,) for t in pred.index], names=self._index_names
            )
            pred.index = mi
            frames.append(pred)
        return pd.concat(frames)


class HierarchicalProphet(_DelegatedForecaster):
    """Bayesian hierarchical Prophet forecaster (delegates to prophetverse or native)."""

    _delegate_name = "_delegate"

    _tags = {
        # packaging info
        # --------------
        "authors": "felipeangelimvieira",
        "maintainers": "felipeangelimvieira",
        # estimator type
        # --------------
        "scitype:y": "univariate",
        "capability:exogenous": True,
        "capability:missing_values": False,
        "y_inner_mtype": [
            "pd.DataFrame",
            "pd-multiindex",
            "pd_multiindex_hier",
        ],
        "X_inner_mtype": [
            "pd.DataFrame",
            "pd-multiindex",
            "pd_multiindex_hier",
        ],
        "requires-fh-in-fit": False,
        "X-y-must-have-same-index": False,
        "fit_is_empty": False,
        "capability:pred_int": True,
        "capability:pred_int:insample": True,
        # testing configuration
        # ---------------------
        "tests:vm": True,
    }

    def __init__(
        self,
        trend="linear",
        feature_transformer=None,
        exogenous_effects=None,
        default_effect=None,
        shared_features=None,
        noise_scale=0.05,
        correlation_matrix_concentration=1.0,
        rng_key=None,
        inference_engine=None,
        likelihood=None,
    ):
        self.trend = trend
        self.feature_transformer = feature_transformer
        self.exogenous_effects = exogenous_effects
        self.default_effect = default_effect
        self.shared_features = shared_features
        self.noise_scale = noise_scale
        self.correlation_matrix_concentration = correlation_matrix_concentration
        self.rng_key = rng_key
        self.inference_engine = inference_engine
        self.likelihood = likelihood

        super().__init__()

        if _has_prophetverse():
            from prophetverse.sktime import (
                HierarchicalProphet as _UpstreamHierarchicalProphet,
            )

            self._delegate = _UpstreamHierarchicalProphet(**self.get_params())
        else:
            self._delegate = _NativeHierarchicalProphetForecaster(**self.get_params())

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        return [
            {"trend": "linear"},
            {"trend": "linear", "noise_scale": 0.1},
        ]
