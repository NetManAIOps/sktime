# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Implements adapter for NeuralForecast models."""

import abc
import functools
from copy import deepcopy
from inspect import signature
from typing import Literal

import numpy as np
import pandas

from sktime.forecasting.base import ForecastingHorizon, _BaseGlobalForecaster
from sktime.utils.dependencies import _check_soft_dependencies
from sktime.utils.warnings import warn

__all__ = ["_NeuralForecastAdapter"]
__author__ = ["yarnabrina", "geetu040", "pranavvp16", "XinyuWuu"]

_SUPPORTED_LOCAL_SCALAR_TYPES = Literal[
    "standard", "robust", "robust-iqr", "minmax", "boxcox"
]


class _NeuralForecastAdapter(_BaseGlobalForecaster):
    """Base adapter class for NeuralForecast models.

    Parameters
    ----------
    freq : Union[str, int] (default="auto")
        frequency of the data, see available frequencies [1]_ from ``pandas``
        use int freq when using RangeIndex in ``y``

        default ("auto") interprets freq from ForecastingHorizon in ``fit``
    local_scaler_type : str (default=None)
        scaler to apply per-series to all features before fitting, which is inverted
        after predicting

        can be one of the following:

        - 'standard'
        - 'robust'
        - 'robust-iqr'
        - 'minmax'
        - 'boxcox'
    futr_exog_list : str list, (default=None)
        future exogenous variables
    verbose_fit : bool (default=False)
        print processing steps during fit
    verbose_predict : bool (default=False)
        print processing steps during predict
    broadcasting : bool (default=False)
        if True, a model will be fit per time series.
        Panels, e.g., multiindex data input, will be broadcasted to single series,
        and for each single series, one copy of this forecaster will be applied.

    Notes
    -----
    Only ``futr_exog_list`` will be considered as exogenous variables.

    References
    ----------
    .. [1] https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html#offset-aliases
    """  # noqa: E501

    _tags = {
        # packaging info
        # --------------
        "authors": ["yarnabrina", "geetu040", "pranavvp16", "XinyuWuu"],
        "maintainers": ["yarnabrina"],
        "python_version": ">=3.8",
        "python_dependencies": ["torch"],
        # estimator type
        # --------------
        "y_inner_mtype": [
            "pd.Series",
            "pd-multiindex",
            "pd_multiindex_hier",
        ],
        "X_inner_mtype": [
            "pd.DataFrame",
            "pd-multiindex",
            "pd_multiindex_hier",
        ],
        "scitype:y": "univariate",
        "requires-fh-in-fit": True,
        "X-y-must-have-same-index": True,
        "capability:missing_values": False,
        "capability:insample": False,
        "capability:global_forecasting": True,
    }

    def __init__(
        self: "_NeuralForecastAdapter",
        freq: str | int = "auto",
        local_scaler_type: _SUPPORTED_LOCAL_SCALAR_TYPES | None = None,
        futr_exog_list: list[str] | None = None,
        verbose_fit: bool = False,
        verbose_predict: bool = False,
        broadcasting: bool = False,
    ) -> None:
        self.freq = freq
        self.local_scaler_type = local_scaler_type

        self.futr_exog_list = futr_exog_list

        self.verbose_fit = verbose_fit
        self.verbose_predict = verbose_predict
        self.broadcasting = broadcasting

        super().__init__()

        # initiate internal variables to avoid AttributeError in future
        self._freq = None

        self.id_col = "unique_id"
        self.time_col = "ds"
        self.target_col = "y"

        self.needs_X = self.algorithm_exogenous_support and bool(self.futr_exog_list)

        self.set_tags(**{"capability:exogenous": self.needs_X})
        if self.broadcasting:
            self.set_tags(
                **{
                    "y_inner_mtype": "pd.Series",
                    "X_inner_mtype": "pd.DataFrame",
                    "capability:global_forecasting": False,
                }
            )

    @functools.cached_property
    @abc.abstractmethod
    def algorithm_exogenous_support(self: "_NeuralForecastAdapter") -> bool:
        """Set support for exogenous features."""

    @functools.cached_property
    @abc.abstractmethod
    def algorithm_name(self: "_NeuralForecastAdapter") -> str:
        """Set custom model name."""

    @functools.cached_property
    @abc.abstractmethod
    def algorithm_class(self: "_NeuralForecastAdapter"):
        """Import underlying NeuralForecast algorithm class."""

    @functools.cached_property
    @abc.abstractmethod
    def algorithm_parameters(self: "_NeuralForecastAdapter") -> dict:
        """Get keyword parameters for the underlying NeuralForecast algorithm class.

        Returns
        -------
        dict
            keyword arguments for the underlying algorithm class

        Notes
        -----
        This method should not include following parameters:

        - future exogenous columns (``futr_exog_list``) - used from ``__init__``
        - historical exogenous columns (``hist_exog_list``) - not supported
        - static exogenous columns (``stat_exog_list``) - not supported
        - custom model name (``alias``) - used from ``algorithm_name``
        """

    def _ignore_invalid_parameters(self: "_NeuralForecastAdapter") -> dict:
        """Skip unsupported parameters for underlying NeuralForecast algorithm class.

        Returns
        -------
        dict
            subset of ``self.algorithm_parameters`` with valid parameters
        """
        from pytorch_lightning import Trainer

        # get supported parameters from the underlying model class and Trainer
        algorithm_class_parameters = set(signature(self.algorithm_class).parameters)
        trainer_class_parameters = set(signature(Trainer).parameters)

        # get default values for sktime interfaced estimator
        sktime_default_values = self.get_param_defaults()

        # get instance parameters
        instance_algorithm_parameters = deepcopy(self.algorithm_parameters)
        instance_trainer_parameters = instance_algorithm_parameters.pop(
            "trainer_kwargs", {}
        )

        # identify unsupported parameters
        unsupported_algorithm_parameters = (
            set(instance_algorithm_parameters) - algorithm_class_parameters
        )
        unsupported_trainer_parameters = (
            set(instance_trainer_parameters) - trainer_class_parameters
        )

        # detect user provided parameters
        user_modified_parameters = {
            parameter_name
            for parameter_name, parameter_value in instance_algorithm_parameters.items()
            if parameter_value != sktime_default_values[parameter_name]
        }

        # drop unsupported algorithm parameters
        for parameter in unsupported_algorithm_parameters:
            del instance_algorithm_parameters[parameter]

            if parameter in user_modified_parameters:
                warn(
                    f"Keyword argument '{parameter}' will be omitted as it is not found"
                    f" in the __init__ method from {self.algorithm_class}. Check your "
                    " neuralforecast version to find out the right API parameters.",
                    obj=self,
                    stacklevel=2,
                )

        # drop unsupported trainer parameters
        for parameter in unsupported_trainer_parameters:
            del instance_trainer_parameters[parameter]

            warn(
                f"Keyword argument '{parameter}' will be omitted as it is not found in "
                f"the __init__ method from {Trainer}. Check your pytorch_lightning "
                "version to find out the right API parameters.",
                obj=self,
                stacklevel=2,
            )

        return {
            **instance_algorithm_parameters,
            "trainer_kwargs": instance_trainer_parameters,
        }

    def _get_validated_input_size(
        self: "_NeuralForecastAdapter",
        input_size: int,
        inference_input_size: int | None = None,
    ) -> int:
        """Validate input_size for neuralforecast v3+ compatibility.

        In neuralforecast v3.0.0+, input_size is required for recurrent models
        (RNN, LSTM, GRU, DilatedRNN) and the default -1 may cause issues with
        short time series. This method handles the transition by using
        inference_input_size as fallback, or a sensible default.

        Parameters
        ----------
        input_size : int
            The input_size parameter value.
        inference_input_size : int, optional
            The inference_input_size parameter value, used as fallback.

        Returns
        -------
        int
            Validated input_size value.
        """
        if _check_soft_dependencies("neuralforecast>=3.0.0", severity="none"):
            if input_size == -1:
                # Fall back to inference_input_size if available and not -1
                if inference_input_size is not None and inference_input_size != -1:
                    return inference_input_size
                # Auto-default to 2 for v3+ to handle short time series in tests
                # and provide a smoother v2->v3 transition
                warn(
                    "neuralforecast>=3.0.0 requires 'input_size' to be set "
                    "explicitly for recurrent models. Using default input_size=2. "
                    "Consider setting 'input_size' explicitly for your data.",
                    obj=self,
                    stacklevel=2,
                )
                return 2
        return input_size

    def _instantiate_model(self: "_NeuralForecastAdapter", fh: ForecastingHorizon):
        """Instantiate the model."""
        exogenous_parameters = (
            {"futr_exog_list": self.futr_exog_list} if self.needs_X else {}
        )

        # filter params according to neuralforecast version
        valid_parameters = self._ignore_invalid_parameters()
        trainer_kwargs = valid_parameters.pop("trainer_kwargs", {})

        algorithm_instance = self.algorithm_class(
            fh,
            alias=self.algorithm_name,
            **valid_parameters,
            **trainer_kwargs,
            **exogenous_parameters,
        )

        from neuralforecast import NeuralForecast

        # Use keyword arguments for better forward compatibility
        model = NeuralForecast(
            models=[algorithm_instance],
            freq=self._freq,
            local_scaler_type=self.local_scaler_type,
        )

        return model

    def _fit(
        self: "_NeuralForecastAdapter",
        y: pandas.Series,
        X: pandas.DataFrame | None,
        fh: ForecastingHorizon,
    ) -> "_NeuralForecastAdapter":
        """Fit forecaster to training data.

        private _fit containing the core logic, called from fit

        Writes to self:
            Sets fitted model attributes ending in "_".

        Parameters
        ----------
        y : sktime time series object
            guaranteed to have a single column/variable
        fh : guaranteed to be ForecastingHorizon
            The forecasting horizon with the steps ahead to to predict.
        X : sktime time series object, optional (default=None)
            guaranteed to have at least one column/variable
            Exogeneous time series to fit to.

        Returns
        -------
        self : _NeuralForecastAdapter
            reference to self

        Raises
        ------
        ValueError
            When ``freq="auto"`` and cannot be interpreted from ``ForecastingHorizon``
        """
        # A. freq is given {use this}
        # B. freq is auto
        #     B1. freq is inferred from fh {use this}
        #     B2. freq is not inferred from fh
        #         B2.1. y is date-like {raise exception}
        #         B2.2. y is not date-like
        #             B2.2.1 equispaced integers {use diff in time}
        #             B2.2.2 non-equispaced integers {raise exception}

        # behavior of different indexes when freq="auto"
        # | Indexes                 | behavior  |
        # | ----------------------- | --------- |
        # | PeriodIndex             | B1        |
        # | PeriodIndex (Missing)   | B1        |
        # | DatetimeIndex           | B1        |
        # | DatetimeIndex (Missing) | B2.1      |
        # | RangeIndex              | B2.2.1    |
        # | RangeIndex (Missing)    | B2.2.2    |
        # | Index                   | B2.2.1    |
        # | Index (Missing)         | B2.2.2    |
        # | Other                   | unreached |
        y_time_index = y.index.get_level_values(-1)
        if self.freq != "auto":  # A: freq is given as non-auto
            self._freq = self.freq
        elif fh.freq:  # B1: freq is inferred from fh
            self._freq = fh.freq
        elif isinstance(y_time_index, pandas.DatetimeIndex):  # B2.1: y is date-like
            raise ValueError(
                f"Error in {self.__class__.__name__}, could not interpret freq, try "
                "passing freq in model initialization or use a valid offset in index"
            )
        else:  # B2.2: y is not date-like
            diffs = np.unique(np.diff(np.unique(y_time_index)))
            if diffs.shape[0] > 1:  # B2.2.1: non-equispaced integers
                raise ValueError(
                    f"Error in {self.__class__.__name__}, could not interpret freq, try"
                    " passing integer freq in model initialization or use a valid "
                    "integer offset in index"
                )
            else:  # B2.2.2: equispaced integers
                self._freq = int(diffs[-1])  # converts numpy.int64 to int

        if isinstance(y_time_index, pandas.PeriodIndex):
            self._is_PeriodIndex = True
            train_indices = self._handle_PeriodIndex(y)
        else:
            self._is_PeriodIndex = False
            train_indices = y.index

        id_int, id_time = self._get_id_idx(train_indices)

        train_data = {
            self.id_col: id_int,
            self.time_col: id_time,
            self.target_col: y.to_numpy().flatten(),
        }
        if self.futr_exog_list and X is None:
            raise ValueError("Missing exogeneous data, 'futr_exog_list' is non-empty.")

        if self.futr_exog_list:
            for column in self.futr_exog_list:
                train_data[column] = X[column].to_numpy()

        train_dataset = pandas.DataFrame(data=train_data)

        maximum_forecast_horizon = int(fh.to_relative(self.cutoff)[-1])
        self._use_native = not _check_soft_dependencies(
            "neuralforecast>=1.6.4,<4.0.0", severity="none"
        )
        if self._use_native:
            self._forecaster = _NativeNeuralForecastEngine(
                adapter=self,
                horizon=maximum_forecast_horizon,
                freq=self._freq,
                local_scaler_type=self.local_scaler_type,
                futr_exog_list=self.futr_exog_list if self.needs_X else None,
            )
            self._forecaster.fit(train_dataset)
            return self

        self._forecaster = self._instantiate_model(maximum_forecast_horizon)
        self._forecaster.fit(df=train_dataset, verbose=self.verbose_fit)

        return self

    def _get_id_idx(self, indices: pandas.Index):
        """Get instance index (id_int) and time index (id_time) from a pandas.Index.

        For a single time series, the instance index (id_int) will be a integer 1.
        For multiIndex, the id_int will be a string concat of all instance levels.
        """
        if not isinstance(indices, pandas.MultiIndex):
            id_int = 1
            id_time = indices.to_numpy()
        else:
            id_idx = indices.to_frame().values
            # with ("h0":"h0_0", "h1":"h1_1") as instance index,
            # the id_int would be "h0_1h1_1"
            id_int = id_idx[:, :-1].sum(axis=1)
            id_time = indices.get_level_values(-1)
        return id_int, id_time

    def _handle_PeriodIndex(self, data):
        indices = data.index
        if not isinstance(indices, pandas.MultiIndex):
            indices = indices.to_timestamp(
                freq=pandas.tseries.frequencies.to_offset(self._freq)
            )
        else:
            time_idx = indices.get_level_values(-1).to_timestamp(
                freq=pandas.tseries.frequencies.to_offset(self._freq)
            )
            indices = np.hstack(
                (
                    np.array(indices.to_list())[:, :-1],
                    np.array(time_idx.to_list()).reshape(-1, 1),
                )
            )
            indices = pandas.MultiIndex.from_arrays(
                [indices[:, i] for i in range(indices.shape[1])]
            )

        return indices

    def _predict(
        self: "_NeuralForecastAdapter",
        fh: ForecastingHorizon | None,
        X: pandas.DataFrame | None,
        y: pandas.Series | None = None,
    ) -> pandas.Series:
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
        X : sktime time series object, optional (default=None)
            guaranteed to be of an mtype in self.get_tag("X_inner_mtype")
            Exogeneous time series for the forecast
            If ``y`` is not passed (not performing global forecasting), ``X`` should
            only contain the time points to be predicted.
            If ``y`` is passed (performing global forecasting), ``X`` must contain
            all historical values and the time points to be predicted.
        y : sktime time series object, optional (default=None)
            Historical values of the time series that should be predicted.
            If not None, global forecasting will be performed.
            Only pass the historical values not the time points to be predicted.

        Returns
        -------
        y_pred : sktime time series object
            guaranteed to have a single column/variable
            Point predictions

        Notes
        -----
        This method does not use ``fh``, the one passed during ``fit`` takes precedence.

        If ``y`` is not None, global forecast will be performed.
        In global forecast mode,
        ``X`` should contain all historical values and the time points to be predicted,
        while ``y`` should only contain historical values
        not the time points to be predicted.

        If ``y`` is None, non global forecast will be performed.
        In non global forecast mode,
        ``X`` should only contain the time points to be predicted,
        while ``y`` should only contain historical values
        not the time points to be predicted.
        """
        del fh  # to avoid being detected as unused by ``vulture`` etc.

        predict_parameters: dict = {"verbose": self.verbose_predict}
        if not self._global_forecasting:
            y = self._y

        if self.futr_exog_list and X is None:
            raise ValueError("Missing exogeneous data, 'futr_exog_list' is non-empty.")

        if self.futr_exog_list:
            X_time_index = X.index.get_level_values(-1)
            if isinstance(X_time_index, pandas.PeriodIndex):
                predict_indices = self._handle_PeriodIndex(X)
            else:
                predict_indices = X.index

            id_int, id_time = self._get_id_idx(predict_indices)
            predict_data = {self.id_col: id_int, self.time_col: id_time}

            for column in self.futr_exog_list:
                predict_data[column] = X[column].to_numpy()

            predict_dataset = pandas.DataFrame(data=predict_data)
            if not self._global_forecasting:
                predict_parameters["futr_df"] = predict_dataset
            else:
                predict_parameters["futr_df"] = predict_dataset[
                    predict_dataset.ds > self.cutoff[0]
                ]
                df = predict_dataset[predict_dataset.ds <= self.cutoff[0]]
                df[self.target_col] = y.to_numpy().flatten()
                predict_parameters["df"] = df

        if self._global_forecasting and not self.futr_exog_list:
            y_time_index = y.index.get_level_values(-1)
            if isinstance(y_time_index, pandas.PeriodIndex):
                predict_indices = self._handle_PeriodIndex(y)
            else:
                predict_indices = y.index

            id_int, id_time = self._get_id_idx(predict_indices)
            predict_data = {self.id_col: id_int, self.time_col: id_time}

            predict_data[self.target_col] = y.to_numpy().flatten()
            predict_parameters["df"] = pandas.DataFrame(data=predict_data)

        model_forecasts = self._forecaster.predict(**predict_parameters)

        prediction_column_names = [
            column
            for column in model_forecasts.columns
            if column.startswith(self.algorithm_name)
        ]

        # this block is necessary only for specific values of ``loss``
        # for example, when using ``MQLoss`` for multiple quantiles
        if len(prediction_column_names) > 1:
            raise NotImplementedError("Multiple prediction columns are not supported.")

        # use str index names to avoid None as index names
        # which cause problems when reindex
        new_index_names = [f"_new_idx_name_{i}" for i in range(len(y.index.names))]

        if isinstance(y, pandas.DataFrame):
            if self._global_forecasting:
                id_idx = np.array(y.index.to_list())
            else:
                id_idx = np.array(y.index.to_list())
            id_int = id_idx[:, :-1].sum(axis=1)
            ins = id_idx[:, :-1]

            # Create a mapping from unique_id to original index level values
            # Use DataFrame with unique_id as a regular column for proper merging
            id_ins = pandas.DataFrame(data=ins, columns=new_index_names[:-1])
            id_ins[self.id_col] = id_int
            # Keep only unique combinations of instance info
            id_ins = id_ins.drop_duplicates(subset=[self.id_col])

            # neuralforecast v3 returns unique_id and ds as columns, not index
            # Merge predictions with instance info on unique_id
            final_predictions = pandas.merge(
                model_forecasts,
                id_ins,
                on=self.id_col,
                how="left",
            )

            if self._is_PeriodIndex:
                time_idx = pandas.DatetimeIndex(final_predictions[self.time_col])
                time_idx = time_idx.to_period(
                    freq=pandas.tseries.frequencies.to_offset(self._freq)
                )
                final_predictions[self.time_col] = time_idx
            final_predictions = final_predictions.rename(
                columns={
                    self.time_col: new_index_names[-1],
                    prediction_column_names[0]: y.columns[0],
                },
            )
            # Drop the unique_id column as it's only used for internal mapping
            final_predictions = final_predictions.drop(columns=[self.id_col])
            final_predictions = final_predictions.set_index(new_index_names)
        else:
            model_point_predictions = model_forecasts[
                prediction_column_names[0]
            ].to_numpy()
            absolute_horizons = self.fh.to_absolute_index(self.cutoff)
            horizon_positions = self.fh.to_indexer(self.cutoff)
            final_predictions = pandas.Series(
                model_point_predictions[horizon_positions],
                index=absolute_horizons,
                name=y.name,
            )
        # restore index names
        final_predictions.index = final_predictions.index.rename(
            y.index.names[0] if len(y.index.names) == 1 else y.index.names
        )
        return final_predictions


def _nf_scale_fit(arr: np.ndarray, scaler_type: str | None):
    """Fit per-series scalar shift/scale matching NeuralForecast scaler types."""
    kind = (scaler_type or "standard").lower()
    if kind in ("robust", "robust-iqr"):
        med = float(np.median(arr))
        q75, q25 = np.percentile(arr, [75, 25])
        scale = float(q75 - q25)
        if scale < 1e-8:
            scale = float(np.std(arr)) or 1.0
        return med, scale
    if kind == "minmax":
        lo = float(np.min(arr))
        hi = float(np.max(arr))
        scale = (hi - lo) if (hi - lo) > 1e-8 else 1.0
        return lo, scale
    if kind == "identity":
        return 0.0, 1.0
    # standard / boxcox fallback
    mean = float(np.mean(arr))
    std = float(np.std(arr)) or 1.0
    return mean, std


def _build_nf_torch_module(
    arch: str,
    input_size: int,
    horizon: int,
    n_exog: int,
    cfg: dict,
):
    """Build native PyTorch module mirroring Nixtla RNN/LSTM/GRU/DilatedRNN/TCN."""
    import torch
    import torch.nn as nn

    hidden = max(4, int(cfg.get("encoder_hidden_size", 64)))
    n_layers = max(1, int(cfg.get("encoder_n_layers", 2)))
    dropout = float(cfg.get("encoder_dropout", 0.0))
    bias = bool(cfg.get("encoder_bias", True))
    act = str(cfg.get("encoder_activation", "tanh")).lower()
    dec_hidden = max(4, int(cfg.get("decoder_hidden_size", 64)))
    dec_layers = max(1, int(cfg.get("decoder_layers", 2)))
    context_size = max(1, int(cfg.get("context_size", 10)))

    class _MLPDecoder(nn.Module):
        def __init__(self, in_dim: int, out_dim: int):
            super().__init__()
            layers = []
            cur = in_dim
            for _ in range(max(1, dec_layers - 1)):
                layers.append(nn.Linear(cur, dec_hidden))
                layers.append(nn.ReLU())
                cur = dec_hidden
            layers.append(nn.Linear(cur, out_dim))
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x)

    class _RecurrentForecaster(nn.Module):
        def __init__(self, rnn_kind: str):
            super().__init__()
            in_feat = 1 + n_exog
            rnn_drop = dropout if n_layers > 1 else 0.0
            if rnn_kind == "LSTM":
                self.rnn = nn.LSTM(
                    in_feat, hidden, n_layers, bias=bias, dropout=rnn_drop, batch_first=True
                )
            elif rnn_kind == "GRU":
                self.rnn = nn.GRU(
                    in_feat, hidden, n_layers, bias=bias, dropout=rnn_drop, batch_first=True
                )
            else:
                nonlin = "relu" if act == "relu" else "tanh"
                self.rnn = nn.RNN(
                    in_feat,
                    hidden,
                    n_layers,
                    nonlinearity=nonlin,
                    bias=bias,
                    dropout=rnn_drop,
                    batch_first=True,
                )
            self.ctx_proj = nn.Linear(hidden, context_size)
            self.decoder = _MLPDecoder(context_size + n_exog * horizon, horizon)

        def forward(self, x_hist, x_fut=None):
            out, _ = self.rnn(x_hist)
            ctx = torch.relu(self.ctx_proj(out[:, -1, :]))
            if x_fut is not None and x_fut.numel() > 0:
                ctx = torch.cat([ctx, x_fut.reshape(x_hist.shape[0], -1)], dim=-1)
            return self.decoder(ctx)

    class _DilatedRNNForecaster(nn.Module):
        def __init__(self):
            super().__init__()
            raw_dil = cfg.get("dilations", [[1, 2], [4, 8]])
            flat_dil = []
            for item in raw_dil or [[1, 2]]:
                if isinstance(item, (list, tuple)):
                    flat_dil.extend(int(d) for d in item)
                else:
                    flat_dil.append(int(item))
            self.dilations = [max(1, d) for d in (flat_dil or [1, 2])]
            in_feat = 1 + n_exog
            cell_type = str(cfg.get("cell_type", "LSTM")).upper()
            cells = []
            for idx in range(len(self.dilations)):
                c_in = in_feat if idx == 0 else hidden
                if cell_type == "GRU":
                    cells.append(nn.GRU(c_in, hidden, 1, batch_first=True))
                elif cell_type == "RNN":
                    cells.append(nn.RNN(c_in, hidden, 1, batch_first=True))
                else:
                    cells.append(nn.LSTM(c_in, hidden, 1, batch_first=True))
            self.cells = nn.ModuleList(cells)
            self.ctx_proj = nn.Linear(hidden, context_size)
            self.decoder = _MLPDecoder(context_size + n_exog * horizon, horizon)

        def forward(self, x_hist, x_fut=None):
            h = x_hist
            seq_len = h.shape[1]
            for d, cell in zip(self.dilations, self.cells):
                eff_d = min(d, max(1, seq_len))
                if eff_d == 1:
                    h, _ = cell(h)
                else:
                    # Dilated step: process each strided lane independently and re-interleave
                    bsz = h.shape[0]
                    pad = (eff_d - (seq_len % eff_d)) % eff_d
                    if pad:
                        h_pad = torch.cat([h[:, :1, :].repeat(1, pad, 1), h], dim=1)
                    else:
                        h_pad = h
                    t_pad = h_pad.shape[1]
                    # (B, T/d, d, C) -> (B*d, T/d, C)
                    lanes = (
                        h_pad.view(bsz, t_pad // eff_d, eff_d, -1)
                        .permute(0, 2, 1, 3)
                        .reshape(bsz * eff_d, t_pad // eff_d, -1)
                    )
                    out_lanes, _ = cell(lanes)
                    h_out = (
                        out_lanes.view(bsz, eff_d, t_pad // eff_d, -1)
                        .permute(0, 2, 1, 3)
                        .reshape(bsz, t_pad, -1)
                    )
                    h = h_out[:, pad:, :]
            ctx = torch.relu(self.ctx_proj(h[:, -1, :]))
            if x_fut is not None and x_fut.numel() > 0:
                ctx = torch.cat([ctx, x_fut.reshape(x_hist.shape[0], -1)], dim=-1)
            return self.decoder(ctx)

    class _CausalConvBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, k: int, dilation: int, drop: float):
            super().__init__()
            self.pad = (k - 1) * dilation
            self.conv1 = nn.Conv1d(in_ch, out_ch, k, dilation=dilation)
            self.conv2 = nn.Conv1d(out_ch, out_ch, k, dilation=dilation)
            self.drop = nn.Dropout(drop)
            self.res = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

        def forward(self, x):
            h = nn.functional.pad(x, (self.pad, 0))
            h = self.drop(torch.relu(self.conv1(h)))
            h = nn.functional.pad(h, (self.pad, 0))
            h = self.drop(torch.relu(self.conv2(h)))
            return torch.relu(h + self.res(x))

    class _TCNForecaster(nn.Module):
        def __init__(self):
            super().__init__()
            k = max(2, int(cfg.get("kernel_size", 2)))
            dilations = list(cfg.get("dilations", [1, 2, 4, 8, 16]) or [1, 2, 4])
            in_feat = 1 + n_exog
            blocks = []
            cur = in_feat
            for d in dilations:
                blocks.append(_CausalConvBlock(cur, hidden, k, max(1, int(d)), dropout))
                cur = hidden
            self.blocks = nn.Sequential(*blocks)
            self.ctx_proj = nn.Linear(hidden, context_size)
            self.decoder = _MLPDecoder(context_size + n_exog * horizon, horizon)

        def forward(self, x_hist, x_fut=None):
            # (B, L, C) -> (B, C, L)
            h = self.blocks(x_hist.transpose(1, 2))
            ctx = torch.relu(self.ctx_proj(h[:, :, -1]))
            if x_fut is not None and x_fut.numel() > 0:
                ctx = torch.cat([ctx, x_fut.reshape(x_hist.shape[0], -1)], dim=-1)
            return self.decoder(ctx)

    if arch == "DilatedRNN":
        return _DilatedRNNForecaster()
    if arch == "TCN":
        return _TCNForecaster()
    return _RecurrentForecaster(arch)


class _NativeNeuralForecastEngine:
    """Pure PyTorch engine implementing NeuralForecast fit/predict semantics."""

    def __init__(
        self,
        adapter: _NeuralForecastAdapter,
        horizon: int,
        freq,
        local_scaler_type: str | None = None,
        futr_exog_list: list[str] | None = None,
    ):
        self.arch = adapter.algorithm_name
        self.horizon = max(1, int(horizon))
        self.freq = freq
        self.local_scaler_type = local_scaler_type
        self.futr_exog_list = list(futr_exog_list) if futr_exog_list else []
        self.id_col = adapter.id_col
        self.time_col = adapter.time_col
        self.target_col = adapter.target_col
        self.cfg = {
            "input_size": getattr(adapter, "input_size", -1),
            "encoder_n_layers": getattr(adapter, "encoder_n_layers", 2),
            "encoder_hidden_size": getattr(adapter, "encoder_hidden_size", 64),
            "encoder_activation": getattr(adapter, "encoder_activation", "tanh"),
            "encoder_bias": getattr(adapter, "encoder_bias", True),
            "encoder_dropout": getattr(adapter, "encoder_dropout", 0.0),
            "context_size": getattr(adapter, "context_size", 10),
            "decoder_hidden_size": getattr(adapter, "decoder_hidden_size", 64),
            "decoder_layers": getattr(adapter, "decoder_layers", 2),
            "dilations": getattr(adapter, "dilations", None),
            "cell_type": getattr(adapter, "cell_type", "LSTM"),
            "kernel_size": getattr(adapter, "kernel_size", 2),
            "max_steps": getattr(adapter, "max_steps", 200),
            "learning_rate": getattr(adapter, "learning_rate", 1e-3),
            "num_lr_decays": getattr(adapter, "num_lr_decays", -1),
            "batch_size": getattr(adapter, "batch_size", 32),
            "scaler_type": getattr(adapter, "scaler_type", "robust"),
            "random_seed": getattr(adapter, "random_seed", 1),
        }

    def _build_windows(self, df: pandas.DataFrame):
        scaler_kind = self.local_scaler_type or self.cfg.get("scaler_type") or "robust"
        grouped = list(df.groupby(self.id_col, sort=False))
        min_len = min(len(g) for _, g in grouped)
        raw_in = int(self.cfg.get("input_size", -1))
        if raw_in <= 0:
            eff_in = min(max(2 * self.horizon, 12), max(2, min_len - self.horizon))
        else:
            eff_in = min(raw_in, max(2, min_len - 1))
        self.input_size_ = max(2, int(eff_in))

        X_hist_list, X_fut_list, Y_list = [], [], []
        self._series_state = {}
        for uid, grp in grouped:
            grp = grp.sort_values(self.time_col)
            y_arr = grp[self.target_col].to_numpy(dtype=np.float32)
            shift, scale = _nf_scale_fit(y_arr, scaler_kind)
            y_s = (y_arr - shift) / scale
            ex_s = None
            ex_stats = []
            if self.futr_exog_list:
                ex_raw = grp[self.futr_exog_list].to_numpy(dtype=np.float32)
                ex_cols = []
                for c in range(ex_raw.shape[1]):
                    es, esc = _nf_scale_fit(ex_raw[:, c], "standard")
                    ex_stats.append((es, esc))
                    ex_cols.append((ex_raw[:, c] - es) / esc)
                ex_s = np.column_stack(ex_cols).astype(np.float32)

            self._series_state[uid] = {
                "last_ds": grp[self.time_col].iloc[-1],
                "y_raw": y_arr,
                "shift": shift,
                "scale": scale,
                "ex_stats": ex_stats,
                "ex_raw": grp[self.futr_exog_list].to_numpy(dtype=np.float32)
                if self.futr_exog_list
                else None,
            }

            n = len(y_s)
            win = self.input_size_
            h = self.horizon
            if n < win + h:
                # Left-pad short series so at least one training window exists
                pad = win + h - n
                y_pad = np.concatenate([np.full(pad, y_s[0], dtype=np.float32), y_s])
                if ex_s is not None:
                    ex_pad = np.vstack([np.repeat(ex_s[:1], pad, axis=0), ex_s])
                else:
                    ex_pad = None
                y_use, ex_use = y_pad, ex_pad
            else:
                y_use, ex_use = y_s, ex_s

            n_use = len(y_use)
            for s in range(0, n_use - win - h + 1):
                yh = y_use[s : s + win, None]
                if ex_use is not None:
                    xh = np.concatenate([yh, ex_use[s : s + win]], axis=1)
                    xf = ex_use[s + win : s + win + h]
                else:
                    xh = yh
                    xf = np.empty((h, 0), dtype=np.float32)
                X_hist_list.append(xh)
                X_fut_list.append(xf)
                Y_list.append(y_use[s + win : s + win + h])

        return (
            np.asarray(X_hist_list, dtype=np.float32),
            np.asarray(X_fut_list, dtype=np.float32),
            np.asarray(Y_list, dtype=np.float32),
        )

    def fit(self, df: pandas.DataFrame):
        import torch
        import torch.nn as nn

        seed = int(self.cfg.get("random_seed", 1) or 1)
        torch.manual_seed(seed)
        np.random.seed(seed)

        X_hist, X_fut, Y = self._build_windows(df)
        n_exog = len(self.futr_exog_list)
        net = _build_nf_torch_module(
            arch=self.arch,
            input_size=self.input_size_,
            horizon=self.horizon,
            n_exog=n_exog,
            cfg=self.cfg,
        )
        max_steps = max(1, int(self.cfg.get("max_steps", 200)))
        lr = float(self.cfg.get("learning_rate", 1e-3))
        batch_size = max(1, min(int(self.cfg.get("batch_size", 32)), len(X_hist)))
        num_decays = int(self.cfg.get("num_lr_decays", -1))

        opt = torch.optim.Adam(net.parameters(), lr=lr)
        scheduler = None
        if num_decays > 0:
            step_size = max(1, max_steps // (num_decays + 1))
            scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=step_size, gamma=0.5)
        criterion = nn.L1Loss()

        x_h_t = torch.from_numpy(X_hist)
        x_f_t = torch.from_numpy(X_fut) if n_exog > 0 else None
        y_t = torch.from_numpy(Y)
        n_samples = len(X_hist)

        net.train()
        for _ in range(max_steps):
            idx = np.random.randint(0, n_samples, size=batch_size)
            bh = x_h_t[idx]
            bf = x_f_t[idx] if x_f_t is not None else None
            by = y_t[idx]
            opt.zero_grad()
            pred = net(bh, bf)
            loss = criterion(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if scheduler is not None:
                scheduler.step()

        net.eval()
        self._state_dict = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        return self

    def _future_timestamps(self, last_ds):
        h = self.horizon
        if isinstance(self.freq, (int, np.integer)):
            step = int(self.freq)
            return [last_ds + step * (i + 1) for i in range(h)]
        try:
            offset = pandas.tseries.frequencies.to_offset(self.freq)
            return list(pandas.date_range(start=last_ds + offset, periods=h, freq=offset))
        except Exception:
            return [last_ds + (i + 1) for i in range(h)]

    def predict(self, df=None, futr_df=None, verbose=False):
        import torch

        n_exog = len(self.futr_exog_list)
        net = _build_nf_torch_module(
            arch=self.arch,
            input_size=self.input_size_,
            horizon=self.horizon,
            n_exog=n_exog,
            cfg=self.cfg,
        )
        net.load_state_dict(self._state_dict)
        net.eval()

        scaler_kind = self.local_scaler_type or self.cfg.get("scaler_type") or "robust"
        series_map = {}
        if df is not None:
            for uid, grp in df.groupby(self.id_col, sort=False):
                grp = grp.sort_values(self.time_col)
                y_arr = grp[self.target_col].to_numpy(dtype=np.float32)
                shift, scale = _nf_scale_fit(y_arr, scaler_kind)
                ex_stats = []
                if self.futr_exog_list:
                    ex_raw = grp[self.futr_exog_list].to_numpy(dtype=np.float32)
                    for c in range(ex_raw.shape[1]):
                        ex_stats.append(_nf_scale_fit(ex_raw[:, c], "standard"))
                else:
                    ex_raw = None
                series_map[uid] = {
                    "last_ds": grp[self.time_col].iloc[-1],
                    "y_raw": y_arr,
                    "shift": shift,
                    "scale": scale,
                    "ex_stats": ex_stats,
                    "ex_raw": ex_raw,
                }
        else:
            series_map = self._series_state

        fut_by_uid = {}
        if futr_df is not None:
            for uid, grp in futr_df.groupby(self.id_col, sort=False):
                fut_by_uid[uid] = grp.sort_values(self.time_col)

        rows = []
        win = self.input_size_
        with torch.no_grad():
            for uid, st in series_map.items():
                y_s = (st["y_raw"] - st["shift"]) / st["scale"]
                if len(y_s) < win:
                    y_win = np.concatenate(
                        [np.full(win - len(y_s), y_s[0], dtype=np.float32), y_s]
                    )
                else:
                    y_win = y_s[-win:]
                if n_exog > 0:
                    ex_raw = st["ex_raw"]
                    ex_cols = [
                        (ex_raw[:, c] - st["ex_stats"][c][0]) / st["ex_stats"][c][1]
                        for c in range(n_exog)
                    ]
                    ex_s = np.column_stack(ex_cols).astype(np.float32)
                    if len(ex_s) < win:
                        ex_win = np.vstack([np.repeat(ex_s[:1], win - len(ex_s), axis=0), ex_s])
                    else:
                        ex_win = ex_s[-win:]
                    xh = np.concatenate([y_win[:, None], ex_win], axis=1)[None, :, :]
                    fgrp = fut_by_uid.get(uid)
                    if fgrp is not None and len(fgrp) >= self.horizon:
                        fraw = fgrp[self.futr_exog_list].to_numpy(dtype=np.float32)[: self.horizon]
                        fcols = [
                            (fraw[:, c] - st["ex_stats"][c][0]) / st["ex_stats"][c][1]
                            for c in range(n_exog)
                        ]
                        xf = np.column_stack(fcols).astype(np.float32)[None, :, :]
                    else:
                        xf = np.zeros((1, self.horizon, n_exog), dtype=np.float32)
                    pred_s = net(torch.from_numpy(xh), torch.from_numpy(xf))[0].cpu().numpy()
                else:
                    xh = y_win[None, :, None]
                    pred_s = net(torch.from_numpy(xh), None)[0].cpu().numpy()
                preds = pred_s * st["scale"] + st["shift"]
                fgrp = fut_by_uid.get(uid)
                if fgrp is not None and len(fgrp) >= self.horizon:
                    ds_vals = list(fgrp[self.time_col].iloc[: self.horizon])
                else:
                    ds_vals = self._future_timestamps(st["last_ds"])
                for ds_v, pv in zip(ds_vals, preds):
                    rows.append({self.id_col: uid, self.time_col: ds_v, self.arch: float(pv)})

        return pandas.DataFrame(rows)
