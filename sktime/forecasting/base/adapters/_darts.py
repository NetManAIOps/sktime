# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Implements adapter for Darts models."""

import abc

import numpy as np
import pandas as pd

from sktime.forecasting.base import BaseForecaster, ForecastingHorizon
from sktime.utils.dependencies import _check_soft_dependencies
from sktime.utils.warnings import warn


def _has_darts() -> bool:
    """Return True if either u8darts>=0.29 or darts>=0.29 is installed."""
    return bool(
        _check_soft_dependencies("u8darts>=0.29", severity="none")
        or _check_soft_dependencies("darts>=0.29", severity="none")
    )


def _normalize_target_lags(lags) -> list[int]:
    """Normalize Darts-style target lags to a sorted list of negative ints."""
    if lags is None:
        return []
    if isinstance(lags, dict):
        vals = next(iter(lags.values()), [])
        return _normalize_target_lags(vals)
    if isinstance(lags, (int, np.integer)):
        n = int(lags)
        return list(range(-n, 0)) if n > 0 else []
    return sorted(int(x) for x in lags)


def _normalize_future_lags(lags) -> list[int]:
    """Normalize Darts-style future covariate lags."""
    if lags is None:
        return []
    if isinstance(lags, dict):
        vals = next(iter(lags.values()), [])
        return _normalize_future_lags(vals)
    if isinstance(lags, tuple) and len(lags) == 2:
        past, fut = int(lags[0]), int(lags[1])
        return list(range(-past, 0)) + list(range(0, fut))
    if isinstance(lags, (int, np.integer)):
        n = int(lags)
        return list(range(-n, 0)) if n > 0 else []
    return sorted(int(x) for x in lags)


class _NativeDartsLaggedModel:
    """Pure scikit-learn lagged autoregression fallback matching Darts RegressionModel API."""

    def __init__(
        self,
        backend_kind: str = "generic",
        base_model=None,
        lags=None,
        lags_past_covariates=None,
        lags_future_covariates=None,
        output_chunk_length: int = 1,
        output_chunk_shift: int = 0,
        multi_models: bool = True,
        likelihood: str | None = None,
        quantiles: list[float] | None = None,
        random_state: int | None = None,
        kwargs: dict | None = None,
    ):
        self.backend_kind = backend_kind
        self.base_model = base_model
        self.lags = lags
        self.lags_past_covariates = lags_past_covariates
        self.lags_future_covariates = lags_future_covariates
        self.output_chunk_length = max(1, int(output_chunk_length or 1))
        self.output_chunk_shift = max(0, int(output_chunk_shift or 0))
        self.multi_models = bool(multi_models) if multi_models is not None else True
        self.likelihood = likelihood
        self.quantiles = quantiles
        self.random_state = random_state
        self.kwargs = dict(kwargs or {})

    def _make_base_estimator(self, quantile: float | None = None):
        from sklearn.base import clone
        from sklearn.linear_model import (
            LinearRegression,
            PoissonRegressor,
            QuantileRegressor,
        )

        if self.backend_kind == "generic":
            if self.base_model is not None:
                return clone(self.base_model)
            return LinearRegression()

        if self.backend_kind == "linear":
            if quantile is not None:
                q_kw = {
                    k: v
                    for k, v in self.kwargs.items()
                    if k in ("alpha", "fit_intercept")
                }
                q_kw.setdefault("alpha", 1e-4)
                return QuantileRegressor(quantile=float(quantile), **q_kw)
            if self.likelihood == "poisson":
                p_kw = {
                    k: v
                    for k, v in self.kwargs.items()
                    if k in ("alpha", "fit_intercept", "max_iter")
                }
                return PoissonRegressor(**p_kw)
            lr_kw = {
                k: v
                for k, v in self.kwargs.items()
                if k in ("fit_intercept", "positive")
            }
            return LinearRegression(**lr_kw)

        if self.backend_kind == "xgb":
            if _check_soft_dependencies("xgboost", severity="none"):
                from xgboost import XGBRegressor

                xgb_kw = dict(self.kwargs)
                if self.random_state is not None:
                    xgb_kw.setdefault("random_state", self.random_state)
                if quantile is not None:
                    xgb_kw["objective"] = "reg:quantileerror"
                    xgb_kw["quantile_alpha"] = float(quantile)
                elif self.likelihood == "poisson":
                    xgb_kw["objective"] = "count:poisson"
                return XGBRegressor(**xgb_kw)

            from sklearn.ensemble import HistGradientBoostingRegressor

            hgb_kw = {}
            for key in (
                "learning_rate",
                "max_iter",
                "max_depth",
                "max_leaf_nodes",
                "min_samples_leaf",
                "l2_regularization",
            ):
                if key in self.kwargs:
                    hgb_kw[key] = self.kwargs[key]
            if "n_estimators" in self.kwargs and "max_iter" not in hgb_kw:
                hgb_kw["max_iter"] = int(self.kwargs["n_estimators"])
            if self.random_state is not None:
                hgb_kw["random_state"] = self.random_state
            if quantile is not None:
                hgb_kw["loss"] = "quantile"
                hgb_kw["quantile"] = float(quantile)
            elif self.likelihood == "poisson":
                hgb_kw["loss"] = "poisson"
            hgb_kw.setdefault("min_samples_leaf", 5)
            return HistGradientBoostingRegressor(**hgb_kw)

        return LinearRegression()

    def _resolve_lags(self, has_past: bool, has_future: bool):
        y_lags = _normalize_target_lags(self.lags)
        p_lags = _normalize_target_lags(self.lags_past_covariates) if has_past else []
        f_lags = _normalize_future_lags(self.lags_future_covariates) if has_future else []
        if not y_lags and not p_lags and not f_lags:
            y_lags = [-1]
        return y_lags, p_lags, f_lags

    def _build_feature_row(
        self,
        t: int,
        y_vals: np.ndarray,
        past_vals: np.ndarray | None,
        fut_vals: np.ndarray | None,
    ) -> np.ndarray:
        feats = []
        for lag in self._y_lags:
            idx = max(0, min(len(y_vals) - 1, t + lag))
            feats.append(y_vals[idx])
        if past_vals is not None and self._p_lags:
            for lag in self._p_lags:
                idx = max(0, min(len(past_vals) - 1, t + lag))
                feats.append(past_vals[idx])
        if fut_vals is not None and self._f_lags:
            for lag in self._f_lags:
                idx = max(0, min(len(fut_vals) - 1, t + lag))
                feats.append(fut_vals[idx])
        return np.concatenate([np.atleast_1d(f).ravel() for f in feats]).astype(
            np.float64
        )

    def fit(
        self,
        y_df: pd.DataFrame,
        past_cov: pd.DataFrame | None = None,
        future_cov: pd.DataFrame | None = None,
    ):
        y_vals = y_df.to_numpy(dtype=np.float64)
        if y_vals.ndim == 1:
            y_vals = y_vals[:, None]
        self._y_hist = y_vals.copy()
        self._past_hist = (
            past_cov.to_numpy(dtype=np.float64) if past_cov is not None else None
        )
        self._fut_hist = (
            future_cov.to_numpy(dtype=np.float64) if future_cov is not None else None
        )
        self._y_lags, self._p_lags, self._f_lags = self._resolve_lags(
            self._past_hist is not None, self._fut_hist is not None
        )
        n_obs = len(y_vals)
        max_back = max(
            [0]
            + [-lag for lag in self._y_lags if lag < 0]
            + [-lag for lag in self._p_lags if lag < 0]
            + [-lag for lag in self._f_lags if lag < 0]
        )
        max_fwd = max([0] + [lag for lag in self._f_lags if lag >= 0])
        shift = self.output_chunk_shift
        chunk_len = self.output_chunk_length
        effective_chunk = min(chunk_len, max(1, n_obs - max_back - shift))
        self._effective_chunk = effective_chunk

        start_t = min(max_back, max(0, n_obs - effective_chunk - shift - 1))
        end_t = n_obs - shift - effective_chunk - max(0, max_fwd - effective_chunk + 1)
        if end_t <= start_t:
            end_t = max(start_t + 1, n_obs - effective_chunk)

        X_rows = []
        Y_rows = []
        for t in range(start_t, max(start_t + 1, end_t)):
            X_rows.append(
                self._build_feature_row(t, y_vals, self._past_hist, self._fut_hist)
            )
            tgt = []
            for h in range(effective_chunk):
                idx = min(n_obs - 1, t + shift + h)
                tgt.append(y_vals[idx, 0])
            Y_rows.append(tgt)
        X_mat = np.asarray(X_rows, dtype=np.float64)
        Y_mat = np.asarray(Y_rows, dtype=np.float64)

        self._models = []
        n_steps_fit = effective_chunk if self.multi_models else 1
        residuals = []
        for h in range(n_steps_fit):
            target_h = Y_mat[:, h]
            if self.likelihood == "poisson":
                target_h = np.maximum(target_h, 0.0)
            est = self._make_base_estimator(quantile=None)
            est.fit(X_mat, target_h)
            preds_h = np.asarray(est.predict(X_mat), dtype=np.float64).ravel()
            residuals.append(target_h - preds_h)
            self._models.append(est)

        res_arr = np.concatenate(residuals) if residuals else np.array([0.0])
        self._resid_std = float(np.std(res_arr)) if len(res_arr) > 1 else 0.0
        self._X_fit = X_mat
        self._Y_fit = Y_mat
        self._quantile_models = {}
        return self

    def _fit_quantile_models(self, q: float):
        q_key = round(float(q), 6)
        if q_key in self._quantile_models:
            return self._quantile_models[q_key]
        models_q = []
        for h in range(len(self._models)):
            est = self._make_base_estimator(quantile=float(q))
            est.fit(self._X_fit, self._Y_fit[:, h])
            models_q.append(est)
        self._quantile_models[q_key] = models_q
        return models_q

    def _rollout(
        self,
        horizon: int,
        models: list,
        past_cov: pd.DataFrame | None = None,
        future_cov: pd.DataFrame | None = None,
    ) -> np.ndarray:
        y_buf = self._y_hist.copy()
        past_buf = self._past_hist
        if past_cov is not None:
            p_new = past_cov.to_numpy(dtype=np.float64)
            past_buf = np.vstack([past_buf, p_new]) if past_buf is not None else p_new
        fut_buf = self._fut_hist
        if future_cov is not None:
            f_new = future_cov.to_numpy(dtype=np.float64)
            fut_buf = np.vstack([fut_buf, f_new]) if fut_buf is not None else f_new

        preds = []
        n_hist = len(y_buf)
        chunk_len = len(models)
        while len(preds) < horizon:
            t = len(y_buf)
            feat = self._build_feature_row(t, y_buf, past_buf, fut_buf).reshape(1, -1)
            step_preds = [float(np.asarray(m.predict(feat)).ravel()[0]) for m in models]
            if self.likelihood == "poisson":
                step_preds = [max(0.0, v) for v in step_preds]
            preds.extend(step_preds)
            arr = np.asarray(step_preds, dtype=np.float64).reshape(-1, 1)
            y_buf = np.vstack([y_buf, arr])
            if len(y_buf) > n_hist + horizon + chunk_len:
                break
        return np.asarray(preds[:horizon], dtype=np.float64)

    def predict(
        self,
        horizon: int,
        past_cov: pd.DataFrame | None = None,
        future_cov: pd.DataFrame | None = None,
    ) -> np.ndarray:
        return self._rollout(horizon, self._models, past_cov, future_cov)

    def predict_quantiles(
        self,
        horizon: int,
        alpha: list[float],
        past_cov: pd.DataFrame | None = None,
        future_cov: pd.DataFrame | None = None,
    ) -> dict[float, np.ndarray]:
        from scipy.stats import norm

        point = self.predict(horizon, past_cov, future_cov)
        out = {}
        for q in alpha:
            if self.likelihood == "quantile":
                q_models = self._fit_quantile_models(q)
                out[q] = self._rollout(horizon, q_models, past_cov, future_cov)
            else:
                z = float(norm.ppf(np.clip(q, 1e-6, 1.0 - 1e-6)))
                scale = np.sqrt(np.arange(1, horizon + 1, dtype=np.float64))
                out[q] = point + z * self._resid_std * scale
        return out

__author__ = ["yarnabrina", "fnhirwa"]

LAGS_TYPE = int | list[int] | dict[str, int | list[int]] | None
PAST_LAGS_TYPE = int | list[int] | dict[str, int | list[int]] | None
FUTURE_LAGS_TYPE = (
    tuple[int, int] | list[int] | dict[str, tuple[int, int] | list[int]] | None
)


class _DartsRegressionAdapter(BaseForecaster):
    """Base adapter class for Darts Regression Model.

    Parameters
    ----------
    lags
        Lagged target values used to predict the next time step. If an integer is given
        the last `lags` past lags are used (from -1 backward). Otherwise a list of
        integers with lags is required (each lag must be < 0). If a dictionary is given,
        keys correspond to the component names
        (of first series when using multiple series) and
        the values correspond to the component lags(integer or list of integers).
    lags_past_covariates
        Number of lagged past_covariates values used to predict the next time step. If
        an integer is given the last `lags_past_covariates` past lags are used
        (inclusive, starting from lag -1). Otherwise a list of integers
        with lags < 0 is required. If a dictionary is given, keys correspond to the
        past_covariates component names(of first series when using multiple series)
        and the values correspond to the component lags(integer or list of integers).
    lags_future_covariates
        Number of lagged future_covariates values used to predict the next time step. If
        a tuple (past, future) is given the last `past` lags in the past are used
        (inclusive, starting from lag -1) along with the first `future` future lags
        (starting from 0 - the prediction time - up to `future - 1` included). Otherwise
        a list of integers with lags is required. If dictionary is given,
        keys correspond to the future_covariates component names
        (of first series when using multiple series) and the values
        correspond to the component lags(integer or list of integers).
    output_chunk_shift
        Optional, the number of steps to shift the start of the output chunk into the
        future (relative to the input chunk end). This will create a gap between the
        input (history of target and past covariates) and output. If the model supports
        future_covariates, the lags_future_covariates are relative to the first step in
        the shifted output chunk. Predictions will start output_chunk_shift steps after
        the end of the target series. If output_chunk_shift is set, the model cannot
        generate autoregressive predictions (n > output_chunk_length).
    output_chunk_length
        Number of time steps predicted at once by the internal regression model. Does
        not have to equal the forecast horizon `n` used in `predict()`. However, setting
        `output_chunk_length` equal to the forecast horizon may be useful if the
        covariates don't extend far enough into the future.
    add_encoders
        A large number of past and future covariates can be automatically generated with
        `add_encoders`. This can be done by adding multiple pre-defined index encoders
        and/or custom user-made functions that will be used as index encoders.
        Additionally, a transformer such as Darts' :class:`Scaler` can be added to
        transform the generated covariates. This happens all under one hood and only
        needs to be specified at model creation. Read
        :meth:`SequentialEncoder <darts.dataprocessing.encoders.SequentialEncoder>`
        to find out more about ``add_encoders``. Default: ``None``. An example showing
        some of ``add_encoders`` features:

        .. highlight:: python
        .. code-block:: python

            add_encoders={
                'cyclic': {'future': ['month']},
                'datetime_attribute': {'future': ['hour', 'dayofweek']},
                'position': {'past': ['relative'], 'future': ['relative']},
                'custom': {'past': [lambda idx: (idx.year - 1950) / 50]},
                'transformer': Scaler()
            }
        ..
    model
        Scikit-learn-like model with ``fit()`` and ``predict()`` methods. Also possible
        to use model that doesn't support multi-output regression for multivariate
        timeseries, in which case one regressor will be used per component in the
        multivariate series. If None, defaults to:
        ``sklearn.linear_model.LinearRegression(n_jobs=-1)``.
    multi_models
        If True, a separate model will be trained for each future lag to predict. If
        False, a single model is trained to predict at step 'output_chunk_length' in the
        future. Default: True.
    use_static_covariates
        Whether the model should use static covariate information in case the input
        `series` passed to ``fit()`` contain static covariates. If ``True``, and static
        covariates are available at fitting time, will enforce that all target `series`
        have the same static covariate dimensionality in ``fit()`` and ``predict()``.

    past_covariates : Optional[List[str]], optional
        column names in ``X`` which are known only for historical data, by default None
    num_samples : Optional[int], optional
        Number of times a prediction is sampled from a probabilistic model, by default
        1000

    Notes
    -----
    If unspecified, all columns will be assumed to be known during prediction duration.
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["yarnabrina", "fnhirwa"],
        "maintainers": ["yarnabrina", "fnhirwa"],
        "python_version": ">=3.9",
        # Native scikit-learn fallback runs when u8darts/darts is not installed.
        #
        # estimator type
        # --------------
        "y_inner_mtype": "pd.DataFrame",
        "X_inner_mtype": "pd.DataFrame",
        "requires-fh-in-fit": False,
        "capability:missing_values": False,
        "capability:insample": False,
        "capability:pred_int": False,
        # testing configuration
        # ---------------------
        "tests:vm": True,
        # libs tag is set so child classes get tested if this file changes
        "tests:libs": ["sktime.forecasting.base.adapters._darts"],
    }

    def __init__(
        self: "_DartsRegressionAdapter",
        lags: LAGS_TYPE = None,
        lags_past_covariates: PAST_LAGS_TYPE = None,
        lags_future_covariates: FUTURE_LAGS_TYPE = None,
        output_chunk_length: int | None = 1,
        output_chunk_shift: int | None = 0,
        add_encoders: dict | None = None,
        model=None,
        multi_models: bool | None = True,
        use_static_covariates: bool | None = True,
        past_covariates: list[str] | None = None,
        num_samples: int | None = 1000,
    ) -> None:
        self.lags = lags
        self.lags_past_covariates = lags_past_covariates
        self.lags_future_covariates = lags_future_covariates
        self.output_chunk_length = output_chunk_length
        self.output_chunk_shift = output_chunk_shift
        self.add_encoders = add_encoders
        self.model = model
        self.multi_models = multi_models
        self.use_static_covariates = use_static_covariates

        if past_covariates is not None and not isinstance(past_covariates, list):
            raise TypeError(
                f"Expected past_covariates to be a list, found {type(past_covariates)}."
            )
        self.past_covariates = past_covariates
        if num_samples is not None and not isinstance(num_samples, int):
            raise TypeError(
                f"Expected num_samples to be an integer, found {type(num_samples)}."
            )
        self.num_samples = num_samples

        super().__init__()

        # initialize internal variables to avoid AttributeError
        self._forecaster = None

    @staticmethod
    def convert_dataframe_to_timeseries(dataset: pd.DataFrame):
        """Convert dataset for compatibility with ``darts``.

        Parameters
        ----------
        dataset : pandas.DataFrame
            source dataset to convert from

        Returns
        -------
        darts.TimeSeries
            converted target dataset
        """
        import darts

        dataset_copy = _handle_input_index(dataset)
        return darts.TimeSeries.from_dataframe(dataset_copy)

    def convert_exogenous_dataset(
        self: "_DartsRegressionModelsAdapter", dataset: pd.DataFrame | None
    ):
        """Make exogenous features to ``darts`` compatible, if available.

        Parameters
        ----------
        dataset : Optional[pandas.DataFrame]
            available data on exogenous features

        Returns
        -------
        Tuple[darts.TimeSeries, darts.TimeSeries]
            converted data on future known and future unknown exogenous features
        """
        if dataset is None and self.past_covariates:
            raise ValueError(
                f"Expected following exogenous features: {self.past_covariates}."
            )

        if dataset is None:
            future_known_dataset = None
            future_unknown_dataset = None

        elif self.past_covariates is not None and self.lags_past_covariates is not None:
            future_unknown_dataset = self.convert_dataframe_to_timeseries(
                dataset[self.past_covariates]
            )
            future_known_dataset = self.convert_dataframe_to_timeseries(
                dataset.drop(columns=self.past_covariates)
            )
        elif self.lags_future_covariates is not None:
            future_unknown_dataset = None
            future_known_dataset = self.convert_dataframe_to_timeseries(dataset)
        else:
            future_known_dataset = None
            future_unknown_dataset = None

        return future_known_dataset, future_unknown_dataset

    @classmethod
    @abc.abstractmethod
    def _create_forecaster(self: "_DartsRegressionModelsAdapter"):
        """Create Darts model."""

    def _split_exogenous_frames(self, dataset: pd.DataFrame | None):
        """Split exogenous DataFrame into (future_known, past_unknown) frames."""
        if dataset is None and self.past_covariates:
            raise ValueError(
                f"Expected following exogenous features: {self.past_covariates}."
            )
        if dataset is None:
            return None, None
        if self.past_covariates is not None and self.lags_past_covariates is not None:
            past_df = dataset[self.past_covariates]
            rem_cols = [c for c in dataset.columns if c not in self.past_covariates]
            fut_df = dataset[rem_cols] if rem_cols else None
            return fut_df, past_df
        if self.lags_future_covariates is not None:
            return dataset, None
        return None, None

    def _create_native_forecaster(self):
        """Create pure scikit-learn lagged regression fallback."""
        return _NativeDartsLaggedModel(
            backend_kind="generic",
            base_model=self.model,
            lags=self.lags,
            lags_past_covariates=self.lags_past_covariates,
            lags_future_covariates=self.lags_future_covariates,
            output_chunk_length=self.output_chunk_length,
            output_chunk_shift=self.output_chunk_shift,
            multi_models=self.multi_models,
        )

    def _fit(
        self: "_DartsRegressionModelsAdapter",
        y: pd.DataFrame,
        X: pd.DataFrame | None,
        fh: ForecastingHorizon | None,
    ):
        del fh  # avoid being detected as unused by ``vulture`` like tools
        if y.shape[1] > 1 and self.get_tag("scitype:y") == "univariate":
            raise ValueError(
                "Multi-target prediction is not supported by the quantile loss."
                " Please provide a single-target variable."
            )
        self._use_native = not _has_darts()
        if self._use_native:
            known_exog, unknown_exog = self._split_exogenous_frames(X)
            self._forecaster = self._create_native_forecaster()
            self._forecaster.fit(y, past_cov=unknown_exog, future_cov=known_exog)
            return self

        endogenous_actuals = self.convert_dataframe_to_timeseries(y)
        unknown_exogenous, known_exogenous = self.convert_exogenous_dataset(X)
        self._forecaster = self._create_forecaster()
        self._forecaster.fit(
            endogenous_actuals,
            past_covariates=unknown_exogenous,
            future_covariates=known_exogenous,
        )

        return self

    def _predict(
        self: "_DartsRegressionModelsAdapter",
        fh: ForecastingHorizon | None,
        X: pd.DataFrame | None,
    ):
        """Forecast time series at future horizon.

        private _predict containing the core logic, called from predict

        State required:
            Requires state to be "fitted".

        Accesses in self:
            Fitted model attributes ending in "_"
            self.cutoff

        Parameters
        ----------
        fh : guaranteed to be ForecastingHorizon or None, optional (default=None)
            The forecasting horizon with the steps ahead to to predict.
            The forecasting horizon value should be less than the value
            of ``output_chunk_length`` fitted to the model, otherwise the prediction
            result will be from auto-regression.
        X : pd.DataFrame, optional (default=None)
            Exogenous time series

        Returns
        -------
        y_pred : pd.DataFrame
            Point predictions
        """
        if not fh.is_all_out_of_sample(cutoff=self.cutoff):
            raise NotImplementedError("in-sample prediction is currently not supported")
        non_auto_regressive_fh = ForecastingHorizon(
            [i for i in range(1, self.output_chunk_length + 1)]
        )
        # warning for fh out of range of output_chunk_length
        if max(fh.to_indexer(cutoff=self.cutoff)) > max(
            non_auto_regressive_fh.to_indexer(cutoff=self.cutoff)
        ):
            warn(
                f"Forecasting horizon values: {fh} are out of range of"
                " output_chunk_length. The prediction will be auto-regression based.",
                obj=self,
                stacklevel=2,
            )
        self.check_is_fitted()
        if getattr(self, "_use_native", False):
            known_exog, unknown_exog = self._split_exogenous_frames(X)
            rel_fh = fh.to_relative(self.cutoff)
            max_h = int(rel_fh[-1])
            preds = self._forecaster.predict(
                max_h, past_cov=unknown_exog, future_cov=known_exog
            )
            positions = np.asarray(rel_fh.to_indexer(self.cutoff), dtype=int)
            selected = preds[positions]
            abs_idx = fh.to_absolute_index(self.cutoff)
            return pd.DataFrame(selected, index=abs_idx, columns=self._y.columns)

        unknown_exogenous, known_exogenous = self.convert_exogenous_dataset(X)
        absolute_fh = fh.to_absolute(self.cutoff)
        maximum_forecast_horizon = fh.to_relative(self.cutoff)[-1]

        endogenous_point_predictions = self._forecaster.predict(
            maximum_forecast_horizon,
            past_covariates=unknown_exogenous,
            future_covariates=known_exogenous,
            num_samples=1,
        )
        expected_index = fh.get_expected_pred_idx(self.cutoff)
        abs_idx = absolute_fh.to_pandas().astype(expected_index.dtype)

        darts_ge_035 = [
            _check_soft_dependencies("darts>=0.35", severity="none")
            or _check_soft_dependencies("u8darts>=0.35", severity="none")
        ]

        # darts changed the name of the method converting "TimeSeries" to "DataFrame"
        # in version 0.35, so we need to check the version
        # also, darts is distributed as "darts" and "u8darts", so we need to check both
        if darts_ge_035:
            to_df_name = "to_dataframe"
        else:
            to_df_name = "pd_dataframe"

        end_pp_to_df_method = getattr(endogenous_point_predictions, to_df_name)
        endogenous_point_predictions = end_pp_to_df_method()

        if _is_int64_type(expected_index):
            if X is not None:
                from pandas.core.indexes.numeric import Int64Index

                endogenous_point_predictions.index = Int64Index(
                    endogenous_point_predictions.index
                )

        if isinstance(expected_index, pd.PeriodIndex):
            endogenous_point_predictions.index = (
                endogenous_point_predictions.index.to_period(expected_index.freqstr)
            )
        if isinstance(expected_index, pd.RangeIndex):
            endogenous_point_predictions.index = pd.RangeIndex(
                start=0, stop=len(endogenous_point_predictions)
            )
        if isinstance(expected_index, pd.DatetimeIndex):
            endogenous_point_predictions.index = pd.date_range(
                start=expected_index[0],
                periods=len(endogenous_point_predictions),
                freq=expected_index.freq,
            )

        if (
            len(endogenous_point_predictions.columns) > 1
            and self._y.columns.dtype != "object"
        ):
            endogenous_point_predictions.columns = pd.RangeIndex(
                start=0, stop=len(endogenous_point_predictions.columns), step=1
            )
        else:
            endogenous_point_predictions.columns = [
                "c" + str(i) for i in range(endogenous_point_predictions.shape[1])
            ]
        return endogenous_point_predictions.loc[abs_idx]


def _get_darts_quantiles(obj, q):
    """Get quantiles from Darts object."""
    # darts changed the name of the method converting "TimeSeries" to quantiles
    # data frames multiple times in succession
    # pre version 0.35, it was called pd_quantiles
    # post version 0.35, on needs to call quantile_timeseries first
    # in version 0.37, quantile_timeseries was renamed to quantiles
    # also, darts is distributed as "darts" and "u8darts", so we need to check both
    darts_ge_035 = [
        _check_soft_dependencies("darts>=0.35", severity="none")
        or _check_soft_dependencies("u8darts>=0.35", severity="none")
    ]
    darts_ge_037 = [
        _check_soft_dependencies("darts>=0.37", severity="none")
        or _check_soft_dependencies("u8darts>=0.37", severity="none")
    ]
    if darts_ge_037:
        return obj.quantile(q).to_dataframe()
    elif darts_ge_035:
        return obj.quantile_timeseries(q).to_dataframe()
    else:
        return obj.pd_quantiles(q)


class _DartsRegressionModelsAdapter(_DartsRegressionAdapter):
    """Adapter class for Darts Regression models.

    Parameters
    ----------
    lags
        Lagged target values used to predict the next time step. If an integer is given
        the last `lags` past lags are used (from -1 backward). Otherwise a list of
        integers with lags is required (each lag must be < 0). If a dictionary is given,
        keys correspond to the component names
        (of first series when using multiple series) and
        the values correspond to the component lags(integer or list of integers).
    lags_past_covariates
        Number of lagged past_covariates values used to predict the next time step. If
        an integer is given the last `lags_past_covariates` past lags are used
        (inclusive, starting from lag -1). Otherwise a list of integers
        with lags < 0 is required. If a dictionary is given, keys correspond to the
        past_covariates component names(of first series when using multiple series)
        and the values correspond to the component lags(integer or list of integers).
    lags_future_covariates
        Number of lagged future_covariates values used to predict the next time step. If
        a tuple (past, future) is given the last `past` lags in the past are used
        (inclusive, starting from lag -1) along with the first `future` future lags
        (starting from 0 - the prediction time - up to `future - 1` included). Otherwise
        a list of integers with lags is required. If dictionary is given,
        keys correspond to the future_covariates component names
        (of first series when using multiple series) and the values
        correspond to the component lags(integer or list of integers).
    output_chunk_length
        Number of time steps predicted at once by the internal regression model. Does
        not have to equal the forecast horizon `n` used in `predict()`. However, setting
        `output_chunk_length` equal to the forecast horizon may be useful if the
        covariates don't extend far enough into the future.
    add_encoders
        A large number of past and future covariates can be automatically generated with
        `add_encoders`. This can be done by adding multiple pre-defined index encoders
        and/or custom user-made functions that will be used as index encoders.
        Additionally, a transformer such as Darts' :class:`Scaler` can be added to
        transform the generated covariates. This happens all under one hood and only
        needs to be specified at model creation. Read
        :meth:`SequentialEncoder <darts.dataprocessing.encoders.SequentialEncoder>`
        to find out more about ``add_encoders``. Default: ``None``. An example showing
        some of ``add_encoders`` features:

        .. highlight:: python
        .. code-block:: python

            add_encoders={
                'cyclic': {'future': ['month']},
                'datetime_attribute': {'future': ['hour', 'dayofweek']},
                'position': {'past': ['relative'], 'future': ['relative']},
                'custom': {'past': [lambda idx: (idx.year - 1950) / 50]},
                'transformer': Scaler()
            }
        ..
    model
        Scikit-learn-like model with ``fit()`` and ``predict()`` methods. Also possible
        to use model that doesn't support multi-output regression for multivariate
        timeseries, in which case one regressor will be used per component in the
        multivariate series. If None, defaults to:
        ``sklearn.linear_model.LinearRegression(n_jobs=-1)``.
    multi_models
        If True, a separate model will be trained for each future lag to predict. If
        False, a single model is trained to predict at step 'output_chunk_length' in the
        future. Default: True.
    use_static_covariates
        Whether the model should use static covariate information in case the input
        `series` passed to ``fit()`` contain static covariates. If ``True``, and static
        covariates are available at fitting time, will enforce that all target `series`
        have the same static covariate dimensionality in ``fit()`` and ``predict()``.

    past_covariates : Optional[List[str]], optional
        column names in ``X`` which are known only for historical data, by default None
    num_samples : Optional[int], optional
        Number of times a prediction is sampled from a probabilistic model, by default
        1000

    Notes
    -----
    If unspecified, all columns will be assumed to be known during prediction duration.
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["yarnabrina", "fnhirwa"],
        "maintainers": ["yarnabrina", "fnhirwa"],
        "python_version": ">=3.9",
        # estimator type
        # --------------
        "y_inner_mtype": "pd.DataFrame",
        "X_inner_mtype": "pd.DataFrame",
        "requires-fh-in-fit": False,
        "capability:missing_values": False,
        "capability:insample": False,
    }

    def __init__(
        self: "_DartsRegressionModelsAdapter",
        lags: LAGS_TYPE = None,
        lags_past_covariates: PAST_LAGS_TYPE = None,
        lags_future_covariates: FUTURE_LAGS_TYPE = None,
        output_chunk_length: int | None = 1,
        output_chunk_shift: int | None = 0,
        add_encoders: dict | None = None,
        multi_models: bool | None = True,
        use_static_covariates: bool | None = True,
        past_covariates: list[str] | None = None,
        num_samples: int | None = 1000,
    ) -> None:
        self.lags = lags
        self.lags_past_covariates = lags_past_covariates
        self.lags_future_covariates = lags_future_covariates
        self.output_chunk_length = output_chunk_length
        self.output_chunk_shift = output_chunk_shift
        self.add_encoders = add_encoders
        self.multi_models = multi_models
        self.use_static_covariates = use_static_covariates
        self.past_covariates = past_covariates
        self.num_samples = num_samples
        super().__init__(
            lags=lags,
            lags_past_covariates=lags_past_covariates,
            lags_future_covariates=lags_future_covariates,
            output_chunk_length=output_chunk_length,
            output_chunk_shift=output_chunk_shift,
            add_encoders=add_encoders,
            model=None,
            multi_models=multi_models,
            use_static_covariates=use_static_covariates,
            past_covariates=past_covariates,
            num_samples=num_samples,
        )

        # initialize internal variables to avoid AttributeError
        self._forecaster = None

    def _predict_quantiles(
        self,
        fh: ForecastingHorizon | None,
        X: pd.DataFrame | None,
        alpha: list[float],
    ):
        """Compute/return prediction quantiles for a forecast.

        private _predict_quantiles containing the core logic,
            called from predict_quantiles and default _predict_interval

        Parameters
        ----------
        fh : guaranteed to be ForecastingHorizon
            The forecasting horizon with the steps ahead to to predict.
        X : optional (default=None)
            guaranteed to be of a type in self.get_tag("X_inner_mtype")
            Exogeneous time series to predict from.
        alpha : list of float, optional (default=[0.5])
            A list of probabilities at which quantile forecasts are computed.

        Returns
        -------
        quantiles : pd.DataFrame
            Column has multi-index: first level is variable name from y in fit,
                second level being the values of alpha passed to the function.
            Row index is fh, with additional (upper) levels equal to instance levels,
                    from y seen in fit, if y_inner_mtype is Panel or Hierarchical.
            Entries are quantile forecasts, for var in col index,
                at quantile probability in second col index, for the row index.
        """
        non_auto_regressive_fh = ForecastingHorizon(
            [i for i in range(1, self.output_chunk_length + 1)]
        )
        # warning for fh out of range of output_chunk_length
        if max(fh.to_indexer(cutoff=self.cutoff)) > max(
            non_auto_regressive_fh.to_indexer(cutoff=self.cutoff)
        ):
            warn(
                f"Forecasting horizon values: {fh} are out of range of"
                " output_chunk_length. The prediction will be auto-regression based.",
                obj=self,
                stacklevel=2,
            )
        if getattr(self, "_use_native", False):
            known_exog, unknown_exog = self._split_exogenous_frames(X)
            rel_fh = fh.to_relative(self.cutoff)
            max_h = int(rel_fh[-1])
            positions = np.asarray(rel_fh.to_indexer(self.cutoff), dtype=int)
            q_preds = self._forecaster.predict_quantiles(
                max_h, alpha=alpha, past_cov=unknown_exog, future_cov=known_exog
            )
            var_names = self._get_varnames()
            multi_index = pd.MultiIndex.from_product(
                [var_names, alpha], names=["variable", "quantile"]
            )
            abs_idx = fh.to_absolute_index(self.cutoff)
            cols = [q_preds[q][positions] for q in alpha]
            return pd.DataFrame(
                np.column_stack(cols), index=abs_idx, columns=multi_index
            )

        unknown_exogenous, known_exogenous = self.convert_exogenous_dataset(X)
        maximum_forecast_horizon = fh.to_relative(self.cutoff)[-1]
        absolute_fh = fh.to_absolute(self.cutoff)

        endogenous_quantile_predictions = self._forecaster.predict(
            maximum_forecast_horizon,
            past_covariates=unknown_exogenous,
            future_covariates=known_exogenous,
            num_samples=self.num_samples,
        )
        endogenous_quantile_predictions = _get_darts_quantiles(
            endogenous_quantile_predictions, q=alpha
        )
        variable_names = self._get_varnames()
        multi_index = pd.MultiIndex.from_product(
            [variable_names, alpha], names=["variable", "quantile"]
        )
        expected_index = fh.get_expected_pred_idx(self.cutoff)
        endogenous_quantile_predictions.index = (
            endogenous_quantile_predictions.index.astype(expected_index.dtype)
        )

        abs_idx = absolute_fh.to_pandas().astype(expected_index.dtype)
        endogenous_quantile_predictions.columns = multi_index
        return endogenous_quantile_predictions.loc[abs_idx]


def _handle_input_index(dataset: pd.DataFrame) -> pd.DataFrame:
    """Convert input dataset index to the compatible type for ``darts``.

    Parameters
    ----------
    dataset: pandas.DataFrame
        dataset with index to be converted

    Returns
    -------
    pandas.DataFrame
        converted dataset
    """
    if isinstance(dataset.index, pd.RangeIndex):
        return dataset
    dataset_copy = dataset.copy(deep=True)

    if isinstance(dataset_copy.index, (pd.DatetimeIndex, pd.RangeIndex)):
        dataset_copy.index = pd.date_range(
            start=dataset_copy.index[0],
            periods=len(dataset_copy),
            freq=dataset_copy.index.freq,
        )
        return dataset_copy

    if isinstance(dataset_copy.index, pd.PeriodIndex):
        dataset_copy.index = dataset_copy.index.to_timestamp()
        return dataset_copy

    if _is_int64_type(dataset_copy.index):
        dataset_copy.index = pd.RangeIndex(
            start=dataset_copy.index.min(),
            stop=dataset_copy.index.max() + 1,
            step=dataset_copy.index[1] - dataset_copy.index[0],
        )
        return dataset_copy

    return dataset_copy


def _is_int64_type(index: pd.Index) -> bool:
    """Check if the index is an Int64Index type for pandas older versions.

    Parameters
    ----------
    index : pd.Index
        Index to check

    Returns
    -------
    bool
        True if the index is numeric, False otherwise
    """
    try:
        from pandas.core.indexes.numeric import Int64Index

        return isinstance(index, Int64Index)
    except ImportError:
        return False


__all__ = ["_DartsRegressionAdapter", "_DartsRegressionModelsAdapter"]
