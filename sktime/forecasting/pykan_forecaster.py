# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Dummy forecasters."""

__author__ = ["benheid"]

import numpy as np
import pandas as pd

from sktime.forecasting.base import BaseForecaster
from sktime.split import temporal_train_test_split
from sktime.utils.dependencies import _check_soft_dependencies

if _check_soft_dependencies("torch", severity="none"):
    import torch
    from torch.utils.data import Dataset
else:

    class Dataset:
        """Dummy class if torch is unavailable."""


def _make_kan_model(width, grid, device="cpu", **model_params):
    """Instantiate pykan.KAN if installed, else pure-PyTorch B-spline/RBF KAN."""
    if _check_soft_dependencies("pykan", severity="none"):
        from kan import KAN

        return KAN(width=width, grid=grid, device=device, **model_params), False
    k = int(model_params.get("k", 3))
    seed = int(model_params.get("seed", 0))
    return _NativeKAN(width=width, grid=grid, k=k, seed=seed, device=device), True


class _NativeKANLayer(torch.nn.Module if _check_soft_dependencies("torch", severity="none") else object):
    """Kolmogorov-Arnold layer: per-edge SiLU residual + Cox-de Boor B-spline basis."""

    def __init__(self, in_dim: int, out_dim: int, grid: int = 3, k: int = 3):
        super().__init__()
        import torch.nn as nn

        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.grid = max(1, int(grid))
        self.k = max(1, int(k))
        # Uniform knot grid covering [-2, 2] extended by k knots on each side
        h = 4.0 / self.grid
        knots = torch.linspace(
            -2.0 - self.k * h, 2.0 + self.k * h, self.grid + 2 * self.k + 1
        )
        self.register_buffer("knots", knots)
        self.n_basis = self.grid + self.k
        self.base_weight = nn.Parameter(
            torch.randn(out_dim, in_dim) * (1.0 / max(in_dim, 1) ** 0.5)
        )
        self.spline_weight = nn.Parameter(
            torch.randn(out_dim, in_dim, self.n_basis) * 0.1
        )
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def _b_splines(self, x):
        # x: (B, in_dim) -> (B, in_dim, n_basis)
        grid = self.knots  # (G + 2k + 1,)
        x_u = x.unsqueeze(-1)
        bases = ((x_u >= grid[:-1]) & (x_u < grid[1:])).to(x.dtype)
        for deg in range(1, self.k + 1):
            left_num = x_u - grid[: -(deg + 1)]
            left_den = grid[deg:-1] - grid[: -(deg + 1)]
            right_num = grid[deg + 1 :] - x_u
            right_den = grid[deg + 1 :] - grid[1:-deg]
            bases = (left_num / torch.clamp(left_den, min=1e-8)) * bases[:, :, :-1] + (
                right_num / torch.clamp(right_den, min=1e-8)
            ) * bases[:, :, 1:]
        return bases

    def forward(self, x):
        import torch.nn.functional as F

        base_out = F.linear(F.silu(x), self.base_weight, self.bias)
        spl = self._b_splines(torch.clamp(x, -2.0, 2.0))
        spline_out = torch.einsum("bin,oin->bo", spl, self.spline_weight)
        return base_out + spline_out


class _NativeKAN(torch.nn.Module if _check_soft_dependencies("torch", severity="none") else object):
    """Pure-PyTorch KAN network matching pykan's fit/refine API."""

    def __init__(self, width, grid: int = 3, k: int = 3, seed: int = 0, device="cpu"):
        super().__init__()
        import torch.nn as nn

        torch.manual_seed(seed)
        self.width = [int(w) for w in width]
        self.grid = max(1, int(grid))
        self.k = max(1, int(k))
        self._device = device
        self.layers = nn.ModuleList(
            [
                _NativeKANLayer(self.width[i], self.width[i + 1], grid=self.grid, k=self.k)
                for i in range(len(self.width) - 1)
            ]
        )
        self.to(device)

    def forward(self, x):
        h = x
        for layer in self.layers:
            h = layer(h)
        return h

    def initialize_from_another_model(self, other, x_sample):
        # Warm-start base weights and biases from coarser grid model
        with torch.no_grad():
            for l_new, l_old in zip(self.layers, other.layers):
                l_new.base_weight.copy_(l_old.base_weight)
                l_new.bias.copy_(l_old.bias)
        return self

    def fit(self, dataset, steps: int = 20, lr: float = 0.05, **kwargs):
        del kwargs
        train_x = dataset["train_input"]
        train_y = dataset["train_label"]
        test_x = dataset["test_input"]
        test_y = dataset["test_label"]
        opt = torch.optim.Adam(self.parameters(), lr=float(lr))
        train_losses, test_losses = [], []
        n_steps = max(1, int(steps))
        for _ in range(n_steps):
            self.train()
            opt.zero_grad()
            pred = self(train_x)
            loss = torch.mean((pred - train_y) ** 2)
            loss.backward()
            opt.step()
            train_losses.append(float(torch.sqrt(loss.detach()).cpu()))
            self.eval()
            with torch.no_grad():
                tpred = self(test_x)
                tloss = torch.sqrt(torch.mean((tpred - test_y) ** 2))
                test_losses.append(float(tloss.cpu()))
        return {"train_loss": train_losses, "test_loss": test_losses}


class PyKANForecaster(BaseForecaster):
    """
    PyKANForecaster uses Kolmogorov Arnold Network [1] to forecast time series data.

    This forecaster uses the pykan library to create a KAN model to forecast
    time series data. The model is trained on the training data and then used to
    forecast the future values of the time series.
    **Note** This forecaster is experimental and the used library for implementing
    the KANs may be exchanged in the future to a more stable and efficient library.

    Parameters
    ----------
    hidden_layers : tuple, optional (default=(1, 1))
        The number of hidden layers in the network.
    input_layer_size : int, optional (default=2)
        The size of the input layer.
    k : int, optional (default=3)
        The number of nearest neighbors to consider.
    grids : np.array, optional (default=np.array([2, 3]))
        The grid sizes to use in the model.
    model_params : dict, optional (default={"k": 2})
        The parameters to pass to the model. See pykan documentation for more details.
    fit_params : dict, optional (default={"steps": 1})
        The parameters to pass to the fit method. See pykan documentation
        for more details.
    val_size : float, optional (default=0.5)
        The size of the validation set to use in the training.
    device : str, optional (default="cpu")
        The device to use for training the model.

    References
    ----------
    .. [1] Liu, Ziming, et al. "KAN: Kolmogorov-Arnold Networks."
      arXiv preprint arXiv:2404.19756 (2024).
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["benheid"],
        "maintainers": ["benheid"],
        "python_dependencies": ["torch"],
        # estimator type
        # --------------
        "y_inner_mtype": "pd.Series",
        "X_inner_mtype": "pd.DataFrame",
        "scitype:y": "univariate",
        "capability:exogenous": True,
        "requires-fh-in-fit": True,
        "X-y-must-have-same-index": True,
        "enforce_index_type": None,
        "capability:missing_values": False,
        "capability:pred_int": False,
        "capability:pred_int:insample": False,
        "capability:insample": False,
        # CI and test flags
        # -----------------
        "tests:vm": True,  # run tests on vm in GHA
        "tests:skip_by_name": ["test_predict_time_index_in_sample_full"],
    }

    def __init__(
        self,
        hidden_layers=(1, 1),
        input_layer_size=2,
        grids=None,
        model_params=None,
        fit_params=None,
        val_size=0.5,
        device="cpu",
    ):
        self.hidden_layers = hidden_layers
        self.input_layer_size = input_layer_size
        self.grids = grids
        self._grids = grids if grids is not None else [2, 3]
        self.val_size = val_size
        self.model_params = model_params
        self._model_params = model_params if model_params is not None else {"k": 2}
        self.fit_params = fit_params
        self._fit_params = fit_params if fit_params is not None else {"steps": 1}
        self.device = device
        super().__init__()

    def _fit(self, y, X, fh):
        """Fit forecaster to training data.

        private _fit containing the core logic, called from fit

        Writes to self:
            Sets fitted model attributes ending in "_".

        Parameters
        ----------
        y : sktime time series object
            guaranteed to be of an mtype in self.get_tag("y_inner_mtype")
            Time series to which to fit the forecaster.
            if self.get_tag("scitype:y")=="univariate":
                guaranteed to have a single column/variable
            if self.get_tag("scitype:y")=="multivariate":
                guaranteed to have 2 or more columns
            if self.get_tag("scitype:y")=="both": no restrictions apply
        fh : guaranteed to be ForecastingHorizon or None, optional (default=None)
            The forecasting horizon with the steps ahead to to predict.
            guaranteed to be passed in _predict
        X :  sktime time series object, optional (default=None)
            guaranteed to be of an mtype in self.get_tag("X_inner_mtype")
            Exogeneous time series to fit to.

        Returns
        -------
        self : reference to self
        """
        output_size = int(max(fh.to_relative(self.cutoff)._values))
        y_vals = y.to_numpy(dtype=np.float64)
        self._y_mean = float(np.mean(y_vals))
        self._y_std = float(np.std(y_vals)) or 1.0
        y_norm = pd.Series((y_vals - self._y_mean) / self._y_std, index=y.index, name=y.name)

        if X is not None:
            y_train, y_test, X_train, X_test = temporal_train_test_split(
                y_norm, X=X, test_size=self.val_size
            )
            ds_train = PyTorchTrainDataset(
                y_train, self.input_layer_size, output_size, X=X_train
            )
            ds_test = PyTorchTrainDataset(
                y_test, self.input_layer_size, output_size, X=X_test
            )
            if len(ds_train) == 0 or len(ds_test) == 0:
                ds_full = PyTorchTrainDataset(
                    y_norm, self.input_layer_size, output_size, X=X
                )
                ds_train = ds_full
                ds_test = ds_full
            self._input_layer_size = (
                self.input_layer_size + X.shape[1] * output_size
            )
        else:
            y_train, y_test = temporal_train_test_split(y_norm, test_size=self.val_size)
            ds_train = PyTorchTrainDataset(y_train, self.input_layer_size, output_size)
            ds_test = PyTorchTrainDataset(y_test, self.input_layer_size, output_size)
            if len(ds_train) == 0 or len(ds_test) == 0:
                ds_full = PyTorchTrainDataset(y_norm, self.input_layer_size, output_size)
                ds_train = ds_full
                ds_test = ds_full
            self._input_layer_size = self.input_layer_size
        train_input = [ds_train[i][0] for i in range(len(ds_train))]
        train_target = [ds_train[i][1] for i in range(len(ds_train))]
        test_input = [ds_test[i][0] for i in range(len(ds_test))]
        test_target = [ds_test[i][1] for i in range(len(ds_test))]

        ds_new = {
            "train_input": torch.stack(train_input).type(torch.float32).to(self.device),
            "train_label": torch.stack(train_target)
            .type(torch.float32)
            .to(self.device),
            "test_input": torch.stack(test_input).type(torch.float32).to(self.device),
            "test_label": torch.stack(test_target).type(torch.float32).to(self.device),
        }

        self.train_losses = []
        self.test_losses = []

        self._layer_sizes = [self._input_layer_size, *self.hidden_layers, output_size]
        model = None
        for i in range(len(self._grids)):
            if i == 0:
                model, self._use_native_kan = _make_kan_model(
                    width=self._layer_sizes,
                    grid=self._grids[i],
                    device=self.device,
                    **self._model_params,
                )
            else:
                next_model, self._use_native_kan = _make_kan_model(
                    width=self._layer_sizes,
                    grid=self._grids[i],
                    device=self.device,
                    **self._model_params,
                )
                model = next_model.initialize_from_another_model(
                    model, ds_new["train_input"]
                )
            results = model.fit(ds_new, **self._fit_params)
            if len(self.test_losses) == 0 or results["test_loss"][-1] < min(
                self.test_losses
            ):
                self._state_dict = {
                    k: v.detach().cpu() for k, v in model.state_dict().items()
                }
                self._best_grid = self._grids[i]
            self.train_losses += results["train_loss"]
            self.test_losses += results["test_loss"]
        return self

    def _predict(self, fh, X):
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

        Returns
        -------
        y_pred : sktime time series object
            should be of the same type as seen in _fit, as in "y_inner_mtype" tag
            Point predictions
        """
        model, _ = _make_kan_model(
            width=self._layer_sizes,
            grid=self._best_grid,
            device=self.device,
            **self._model_params,
        )
        model.load_state_dict(self._state_dict)
        model.eval()
        y_hist = (self._y.to_numpy(dtype=np.float64) - self._y_mean) / self._y_std
        hist_tail = y_hist[-self.input_layer_size :]
        if X is not None:
            input_ = torch.cat(
                [
                    torch.from_numpy(hist_tail).reshape((1, -1)),
                    torch.from_numpy(X.to_numpy(dtype=np.float64)).reshape((1, -1)),
                ],
                dim=-1,
            ).type(torch.float32).to(self.device)
        else:
            input_ = (
                torch.from_numpy(hist_tail)
                .reshape((1, -1))
                .type(torch.float32)
                .to(self.device)
            )

        with torch.no_grad():
            prediction = (
                model(input_).detach().cpu().numpy().reshape((-1,)) * self._y_std
                + self._y_mean
            )
        index = fh.to_absolute_index(self.cutoff)
        return pd.Series(
            prediction[fh.to_relative(self._cutoff)._values - 1],
            index=index,
            name=self._y.name,
        )

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return `"default"` set.
            There are currently no reserved values for forecasters.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            `MyClass(**params)` or `MyClass(**params[i])` creates a valid test instance.
            `create_test_instance` uses the first (or only) dictionary in `params`
        """
        params = [
            {},  # default parameters
            {
                "grids": [2, 3],
                "model_params": {"k": 2},
                "fit_params": {"steps": 1},
                "input_layer_size": 2,
                "hidden_layers": (1,),
            },
            {
                "input_layer_size": 2,
                "grids": [3],
                "model_params": {"k": 2},
                "fit_params": {"steps": 1},
                "hidden_layers": (1, 1),
            },
        ]
        return params


class PyTorchTrainDataset(Dataset):
    """Dataset for use in sktime deep learning forecasters."""

    def __init__(self, y, seq_len, fh=None, X=None):
        self.y = y.values
        self.X = X.values if X is not None else X
        self.seq_len = seq_len
        self.fh = fh

    def __len__(self):
        """Return length of dataset."""
        return max(len(self.y) - self.seq_len - self.fh + 1, 0)

    def __getitem__(self, i):
        """Return data point."""
        from torch import from_numpy, tensor

        hist_y = tensor(self.y[i : i + self.seq_len]).type(torch.float32)
        if self.X is not None:
            exog_data = (
                tensor(self.X[i + self.seq_len : i + self.seq_len + self.fh])
                .type(torch.float32)
                .flatten()
            )
        else:
            exog_data = tensor([])
        return (
            torch.cat([hist_y, exog_data]),
            from_numpy(self.y[i + self.seq_len : i + self.seq_len + self.fh]).type(
                torch.float32
            ),
        )
