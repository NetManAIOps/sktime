# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Hyperactive / native grid-search tuner for sktime classifiers."""

import numpy as np

from sktime.classification._delegate import _DelegatedClassifier
from sktime.utils.dependencies import _check_soft_dependencies


class TSCOptCV(_DelegatedClassifier):
    """Tune an sktime classifier via hyperactive or a native grid-search fallback.

    When ``hyperactive>=5`` is installed and ``optimizer`` is a hyperactive
    optimizer, delegates to ``hyperactive.integrations.sktime.TSCOptCV``.
    Otherwise, natively runs ``TSCGridSearchCV`` when ``optimizer`` is a
    parameter-grid ``dict`` (or object exposing ``search_space`` / ``param_grid``).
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
        estimator,
        optimizer,
        cv=None,
        scoring=None,
        refit=True,
        error_score=np.nan,
        backend=None,
        backend_params=None,
    ):
        self.estimator = estimator
        self.optimizer = optimizer
        self.cv = cv
        self.scoring = scoring
        self.refit = refit
        self.error_score = error_score
        self.backend = backend
        self.backend_params = backend_params
        super().__init__()

        if _check_soft_dependencies("hyperactive>=5", severity="none") and not isinstance(
            optimizer, (dict, list)
        ):
            from hyperactive.integrations.sktime import (
                TSCOptCV as _HyperactiveTSCOptCV,
            )

            self._delegate = _HyperactiveTSCOptCV(
                estimator=estimator,
                optimizer=optimizer,
                cv=cv,
                scoring=scoring,
                refit=refit,
                error_score=error_score,
                backend=backend,
                backend_params=backend_params,
            )
        else:
            from sktime.classification.model_selection import TSCGridSearchCV

            param_grid = self._extract_param_grid(optimizer)
            self._delegate = TSCGridSearchCV(
                estimator=estimator,
                param_grid=param_grid,
                cv=cv,
                scoring=scoring,
                refit=refit,
                error_score=error_score,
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
    def best_estimator_(self):
        return getattr(self._delegate, "best_estimator_", None)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        from sktime.classification.dummy import DummyClassifier

        return {
            "estimator": DummyClassifier(),
            "optimizer": {"strategy": ["most_frequent", "prior"]},
            "cv": 2,
        }
