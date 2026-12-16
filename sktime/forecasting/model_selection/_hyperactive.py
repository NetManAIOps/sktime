# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Hyperactive / native grid-search tuner for sktime forecasters."""

import numpy as np

from sktime.forecasting.base._delegate import _DelegatedForecaster
from sktime.utils.dependencies import _check_soft_dependencies


class ForecastingOptCV(_DelegatedForecaster):
    """Tune an sktime forecaster via hyperactive or a native grid-search fallback.

    When ``hyperactive>=5`` is installed and ``optimizer`` is a hyperactive
    optimizer, delegates to ``hyperactive.integrations.sktime.ForecastingOptCV``.
    Otherwise, natively runs ``ForecastingGridSearchCV`` when ``optimizer`` is
    a parameter-grid ``dict`` (or object exposing ``search_space`` / ``param_grid``).
    """

    _tags = {
        "authors": "fkiraly",
        "maintainers": "fkiraly",
        # testing configuration
        # ---------------------
        "tests:vm": True,
    }

    _delegate_name = "_delegate"

    def __init__(
        self,
        forecaster,
        optimizer,
        cv,
        strategy="refit",
        update_behaviour="full_refit",
        scoring=None,
        refit=True,
        error_score=np.nan,
        cv_X=None,
        backend=None,
        backend_params=None,
    ):
        self.forecaster = forecaster
        self.optimizer = optimizer
        self.cv = cv
        self.strategy = strategy
        self.update_behaviour = update_behaviour
        self.scoring = scoring
        self.refit = refit
        self.error_score = error_score
        self.cv_X = cv_X
        self.backend = backend
        self.backend_params = backend_params
        super().__init__()

        if _check_soft_dependencies("hyperactive>=5", severity="none") and not isinstance(
            optimizer, (dict, list)
        ):
            from hyperactive.integrations.sktime import (
                ForecastingOptCV as _HyperactiveForecastingOptCV,
            )

            self._delegate = _HyperactiveForecastingOptCV(
                forecaster=forecaster,
                optimizer=optimizer,
                cv=cv,
                strategy=strategy,
                update_behaviour=update_behaviour,
                scoring=scoring,
                refit=refit,
                error_score=error_score,
                cv_X=cv_X,
                backend=backend,
                backend_params=backend_params,
            )
        else:
            from sktime.forecasting.model_selection import ForecastingGridSearchCV

            param_grid = self._extract_param_grid(optimizer)
            self._delegate = ForecastingGridSearchCV(
                forecaster=forecaster,
                cv=cv,
                param_grid=param_grid,
                scoring=scoring,
                strategy=strategy,
                update_behaviour=update_behaviour,
                refit=refit,
                error_score=error_score,
                backend=backend,
                backend_params=backend_params,
            )

    @staticmethod
    def _extract_param_grid(optimizer):
        if isinstance(optimizer, (dict, list)):
            return optimizer
        if hasattr(optimizer, "param_grid"):
            return optimizer.param_grid
        if hasattr(optimizer, "search_space"):
            return optimizer.search_space
        return {}

    @property
    def best_params_(self):
        return getattr(self._delegate, "best_params_", {})

    @property
    def best_forecaster_(self):
        return getattr(self._delegate, "best_forecaster_", None)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        from sktime.forecasting.naive import NaiveForecaster
        from sktime.split import ExpandingWindowSplitter

        return {
            "forecaster": NaiveForecaster(),
            "optimizer": {"strategy": ["mean", "last"]},
            "cv": ExpandingWindowSplitter(
                initial_window=12, step_length=6, fh=[1, 2, 3]
            ),
        }
