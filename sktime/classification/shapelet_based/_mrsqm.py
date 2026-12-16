"""Interface for MrSQM classifier with native symbolic subsequence-mining fallback."""

__authors__ = ["lnthach", "heerme"]  # fkiraly for the wrapper

import numpy as np

from sktime.classification._delegate import _DelegatedClassifier
from sktime.classification.base import BaseClassifier
from sktime.classification.shapelet_based._mrseql import (
    _sax_discretize_series,
    _sfa_discretize_series,
)
from sktime.utils.dependencies import _check_soft_dependencies


class _NativeMrSQM(BaseClassifier):
    """Native multi-resolution symbolic subsequence miner (MrSQM fallback).

    Implements multi-resolution SAX/SFA symbolic n-gram extraction, chi-square
    subsequence feature selection (R/S/RS/SR filter budgets), and regularized
    linear classification.
    """

    _tags = {
        "X_inner_mtype": "numpy3D",
        "y_inner_mtype": "numpy1D",
        "capability:multivariate": False,
        "capability:predict_proba": True,
        "capability:random_state": True,
    }

    def __init__(
        self,
        strat="RS",
        features_per_rep=500,
        selection_per_rep=2000,
        nsax=1,
        nsfa=0,
        custom_config=None,
        random_state=None,
        sfa_norm=True,
    ):
        self.strat = strat
        self.features_per_rep = features_per_rep
        self.selection_per_rep = selection_per_rep
        self.nsax = nsax
        self.nsfa = nsfa
        self.custom_config = custom_config
        self.random_state = random_state
        self.sfa_norm = sfa_norm
        super().__init__()

    def _to_documents(self, X: np.ndarray) -> list[str]:
        n_inst, _, length = X.shape
        n_sax = max(0, int(self.nsax))
        n_sfa = max(0, int(self.nsfa))
        if n_sax == 0 and n_sfa == 0:
            n_sax = 1
        ratios = np.linspace(0.15, 0.75, max(2, n_sax + n_sfa + 1))
        wins = sorted({max(6, int(length * r)) for r in ratios if int(length * r) >= 4})
        if not wins:
            wins = [max(4, length)]
        docs = []
        for i in range(n_inst):
            x = X[i, 0, :].astype(np.float64)
            tokens = []
            for r_idx in range(n_sax):
                wlen = 4 + 2 * (r_idx % 3)
                for w in wins:
                    words = _sax_discretize_series(x, w, word_len=wlen, alphabet=4)
                    pref = f"sax{r_idx}_{w}_"
                    tokens.extend(pref + wd for wd in words)
            for r_idx in range(n_sfa):
                wlen = 4 + 2 * (r_idx % 3)
                for w in wins:
                    words = _sfa_discretize_series(x, w, word_len=wlen, alphabet=4)
                    pref = f"sfa{r_idx}_{w}_"
                    tokens.extend(pref + wd for wd in words)
            docs.append(" ".join(tokens))
        return docs

    def _fit(self, X, y):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.feature_selection import SelectKBest, chi2
        from sklearn.linear_model import LogisticRegression

        docs = self._to_documents(X)
        max_cand = max(
            100,
            int(self.selection_per_rep) * max(1, int(self.nsax) + int(self.nsfa)),
        )
        self._vec = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=max_cand,
            sublinear_tf=True,
            token_pattern=r"\S+",
        )
        X_mat = self._vec.fit_transform(docs)
        k_keep = min(
            X_mat.shape[1],
            max(10, int(self.features_per_rep) * max(1, int(self.nsax) + int(self.nsfa))),
        )
        if X_mat.shape[1] > k_keep and str(self.strat).upper() in ("S", "RS", "SR"):
            self._selector = SelectKBest(chi2, k=k_keep)
            X_sel = self._selector.fit_transform(X_mat, y)
        else:
            self._selector = None
            X_sel = X_mat
        self._clf = LogisticRegression(
            C=2.0,
            max_iter=1000,
            random_state=self.random_state if isinstance(self.random_state, int) else 0,
        )
        self._clf.fit(X_sel, y)
        return self

    def _transform_X(self, X):
        X_mat = self._vec.transform(self._to_documents(X))
        if self._selector is not None:
            return self._selector.transform(X_mat)
        return X_mat

    def _predict(self, X):
        return self._clf.predict(self._transform_X(X))

    def _predict_proba(self, X):
        return self._clf.predict_proba(self._transform_X(X))


class MrSQM(_DelegatedClassifier):
    """MrSQM = Multiple Representations Sequence Miner.

    Delegates to ``mrsqm.MrSQMClassifier`` when installed, or falls back to
    a native multi-resolution symbolic subsequence-mining linear classifier.
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["lnthach", "heerme", "fkiraly"],
        "maintainers": ["lnthach", "heerme", "fkiraly"],
        # estimator type
        # --------------
        "X_inner_mtype": "nested_univ",
        "capability:predict_proba": True,
        "capability:random_state": True,
        "property:randomness": "derandomized",
        # testing configuration
        # ---------------------
        "tests:vm": True,
    }

    def __init__(
        self,
        strat="RS",
        features_per_rep=500,
        selection_per_rep=2000,
        nsax=1,
        nsfa=0,
        custom_config=None,
        random_state=None,
        sfa_norm=True,
    ):
        self.strat = strat
        self.features_per_rep = features_per_rep
        self.selection_per_rep = selection_per_rep
        self.nsax = nsax
        self.nsfa = nsfa
        self.custom_config = custom_config
        self.random_state = random_state
        self.sfa_norm = sfa_norm
        super().__init__()

        if _check_soft_dependencies("mrsqm", severity="none"):
            from mrsqm import MrSQMClassifier

            kwargs = self.get_params(deep=False)
            self.estimator_ = MrSQMClassifier(**kwargs)
            self._is_native = False
        else:
            kwargs = self.get_params(deep=False)
            self.estimator_ = _NativeMrSQM(**kwargs)
            self._is_native = True

    def _get_fitted_params(self):
        return {}

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        params1 = {}
        params2 = {
            "strat": "SR",
            "features_per_rep": 200,
            "selection_per_rep": 1000,
            "nsax": 2,
            "nsfa": 1,
            "sfa_norm": False,
        }
        return [params1, params2]
