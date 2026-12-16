"""Interface for MrSEQL classifier with native multi-resolution symbolic fallback."""

__authors__ = ["lnthach", "heerme"]  # fkiraly for the wrapper

import numpy as np

from sktime.classification._delegate import _DelegatedClassifier
from sktime.classification.base import BaseClassifier
from sktime.utils.dependencies import _check_soft_dependencies


def _sax_discretize_series(x: np.ndarray, win: int, word_len: int, alphabet: int) -> list[str]:
    """Extract z-normalized PAA/SAX words from a 1D series."""
    from scipy.stats import norm

    n = len(x)
    win = max(word_len, min(win, n))
    bp = norm.ppf(np.linspace(0, 1, alphabet + 1)[1:-1])
    chars = [chr(ord("a") + i) for i in range(alphabet)]
    step = max(1, win // 4)
    words = []
    prev = None
    for s in range(0, n - win + 1, step):
        seg = x[s : s + win]
        mu = float(np.mean(seg))
        sd = float(np.std(seg))
        seg_n = (seg - mu) / sd if sd > 1e-8 else np.zeros_like(seg)
        # PAA via mean over word_len splits
        splits = np.array_split(seg_n, word_len)
        paa = np.array([float(np.mean(sp)) for sp in splits])
        idx = np.searchsorted(bp, paa)
        w = "".join(chars[i] for i in idx)
        if w != prev:  # numerosity reduction
            words.append(w)
            prev = w
    return words or ["a" * word_len]


def _sfa_discretize_series(x: np.ndarray, win: int, word_len: int, alphabet: int) -> list[str]:
    """Extract Fourier-coefficient symbolic words (SFA-style) from a 1D series."""
    n = len(x)
    win = max(word_len * 2, min(win, n))
    step = max(1, win // 4)
    chars = [chr(ord("a") + i) for i in range(alphabet)]
    n_coeffs = max(1, word_len // 2)
    words = []
    prev = None
    for s in range(0, n - win + 1, step):
        seg = x[s : s + win]
        mu = float(np.mean(seg))
        sd = float(np.std(seg))
        seg_n = (seg - mu) / sd if sd > 1e-8 else np.zeros_like(seg)
        fft_v = np.fft.rfft(seg_n)[1 : 1 + n_coeffs]
        feats = np.empty(2 * len(fft_v), dtype=np.float64)
        feats[0::2] = fft_v.real
        feats[1::2] = fft_v.imag
        feats = feats[:word_len]
        # Quantize via Gaussian-scaled thresholds
        scale = float(np.std(feats)) or 1.0
        z = feats / scale
        from scipy.stats import norm

        bp = norm.ppf(np.linspace(0, 1, alphabet + 1)[1:-1])
        idx = np.searchsorted(bp, z)
        w = "f" + "".join(chars[i] for i in idx)
        if w != prev:
            words.append(w)
            prev = w
    return words or ["f" + "a" * word_len]


class _NativeMrSEQL(BaseClassifier):
    """Native multi-resolution symbolic sequence classifier (MrSEQL fallback)."""

    _tags = {
        "X_inner_mtype": "numpy3D",
        "y_inner_mtype": "numpy1D",
        "capability:multivariate": False,
        "capability:predict_proba": True,
    }

    def __init__(self, seql_mode="fs", symrep=("sax",), custom_config=None):
        self.seql_mode = seql_mode
        self.symrep = symrep
        self.custom_config = custom_config
        super().__init__()

    def _to_documents(self, X: np.ndarray) -> list[str]:
        n_inst, _, length = X.shape
        reps = [self.symrep] if isinstance(self.symrep, str) else list(self.symrep)
        # Multi-resolution window sizes
        wins = sorted({max(8, int(length * r)) for r in (0.15, 0.3, 0.5, 0.75) if int(length * r) >= 4})
        if not wins:
            wins = [max(4, length)]
        docs = []
        for i in range(n_inst):
            x = X[i, 0, :].astype(np.float64)
            tokens = []
            for rep in reps:
                for w in wins:
                    if rep == "sfa":
                        words = _sfa_discretize_series(x, w, word_len=6, alphabet=4)
                    else:
                        words = _sax_discretize_series(x, w, word_len=6, alphabet=4)
                    prefix = f"{rep}{w}_"
                    tokens.extend(prefix + wd for wd in words)
            docs.append(" ".join(tokens))
        return docs

    def _fit(self, X, y):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        docs = self._to_documents(X)
        self._vec = TfidfVectorizer(
            ngram_range=(1, 2), max_features=4000, sublinear_tf=True, token_pattern=r"\S+"
        )
        X_mat = self._vec.fit_transform(docs)
        self._clf = LogisticRegression(
            C=2.0, max_iter=1000, random_state=0
        )
        self._clf.fit(X_mat, y)
        return self

    def _predict(self, X):
        X_mat = self._vec.transform(self._to_documents(X))
        return self._clf.predict(X_mat)

    def _predict_proba(self, X):
        X_mat = self._vec.transform(self._to_documents(X))
        return self._clf.predict_proba(X_mat)


class MrSEQL(_DelegatedClassifier):
    """MrSEQL = Multiple Representations Sequence Learning classification model.

    Delegates to ``mrseql.MrSEQLClassifier`` when installed, or falls back to
    a native multi-resolution SAX/SFA symbolic n-gram linear classifier.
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
        # testing configuration
        # ---------------------
        "tests:vm": True,
    }

    def __init__(
        self,
        seql_mode="fs",
        symrep="sax",
        custom_config=None,
    ):
        self.seql_mode = seql_mode
        self.symrep = symrep
        self.custom_config = custom_config

        if not isinstance(symrep, (list, tuple)):
            self._symrep = [symrep]
        else:
            self._symrep = list(symrep)

        super().__init__()

        if _check_soft_dependencies("mrseql", severity="none"):
            from mrseql import MrSEQLClassifier

            kwargs = self.get_params(deep=False)
            kwargs["symrep"] = self._symrep
            self.estimator_ = MrSEQLClassifier(**kwargs)
            self._is_native = False
        else:
            self.estimator_ = _NativeMrSEQL(
                seql_mode=self.seql_mode,
                symrep=tuple(self._symrep),
                custom_config=self.custom_config,
            )
            self._is_native = True

    def _get_fitted_params(self):
        return {}

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        params1 = {}
        params2 = {
            "seql_mode": "fs",
            "symrep": ["sax", "sfa"],
        }
        return [params1, params2]
