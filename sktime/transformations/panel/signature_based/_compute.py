"""Class for signature computation over windows."""

import numpy as np

from sktime.transformations.base import BaseTransformer
from sktime.transformations.panel.signature_based._rescaling import (
    _rescale_path,
    _rescale_signature,
)
from sktime.transformations.panel.signature_based._window import _window_getter
from sktime.utils.dependencies import _check_soft_dependencies


def _stream2sig_numpy(path: np.ndarray, depth: int) -> np.ndarray:
    """Compute exact truncated path signature via Chen's identity (pure NumPy).

    Matches ``esig.stream2sig(path, depth)[1:]`` (levels 1..depth).
    """
    path = np.asarray(path, dtype=np.float64)
    if path.ndim != 2:
        path = path.reshape(-1, 1)
    n_steps, dim = path.shape
    depth = int(depth)
    levels = [np.zeros(dim**k, dtype=np.float64) for k in range(1, depth + 1)]
    if n_steps < 2:
        return np.concatenate(levels)
    diffs = np.diff(path, axis=0)
    for delta in diffs:
        seg = [delta]
        for k in range(2, depth + 1):
            seg.append(np.outer(seg[-1], delta).ravel() / k)
        for k in range(depth, 0, -1):
            acc = levels[k - 1] + seg[k - 1]
            for j in range(1, k):
                acc = acc + np.outer(levels[j - 1], seg[k - j - 1]).ravel()
            levels[k - 1] = acc
    return np.concatenate(levels)


def _tensor_mul_trunc(a: list[np.ndarray], b: list[np.ndarray], depth: int) -> list[np.ndarray]:
    """Multiply two zero-constant-term truncated tensor series up to ``depth``."""
    out = [np.zeros_like(a[k]) for k in range(depth)]
    for i in range(1, depth):
        for j in range(1, depth - i + 1):
            out[i + j - 1] += np.outer(a[i - 1], b[j - 1]).ravel()
    return out


def _lyndon_words(dim: int, max_len: int) -> list[tuple[int, ...]]:
    """Generate Lyndon words over alphabet {0..dim-1} up to length max_len."""
    words = []
    w = [-1]
    while w:
        w[-1] += 1
        m = len(w)
        if m <= max_len:
            words.append(tuple(w))
        while len(w) < max_len:
            w.append(w[-m])
        while w and w[-1] == dim - 1:
            w.pop()
    words.sort(key=lambda t: (len(t), t))
    return words


def _stream2logsig_numpy(path: np.ndarray, depth: int) -> np.ndarray:
    """Compute truncated log-signature projected onto Lyndon basis (pure NumPy)."""
    path = np.asarray(path, dtype=np.float64)
    if path.ndim != 2:
        path = path.reshape(-1, 1)
    dim = path.shape[1]
    depth = int(depth)
    sig_flat = _stream2sig_numpy(path, depth)
    levels = []
    pos = 0
    for k in range(1, depth + 1):
        sz = dim**k
        levels.append(sig_flat[pos : pos + sz])
        pos += sz
    # log(1 + S) = sum_{r=1..depth} (-1)^(r-1) / r * S^{tensor r}
    log_levels = [lvl.copy() for lvl in levels]
    power = levels
    for r in range(2, depth + 1):
        power = _tensor_mul_trunc(power, levels, depth)
        coeff = ((-1.0) ** (r - 1)) / r
        for k in range(r - 1, depth):
            log_levels[k] += coeff * power[k]
    # Extract Lyndon-word coordinates from the truncated tensor logarithm
    lyndon = _lyndon_words(dim, depth)
    coords = []
    for word in lyndon:
        k = len(word)
        idx = 0
        for ch in word:
            idx = idx * dim + ch
        coords.append(log_levels[k - 1][idx])
    return np.asarray(coords, dtype=np.float64)


class _WindowSignatureTransform(BaseTransformer):
    """Perform the signature transform over given windows.

    Given data of shape [N, L, C] and specification of a window method from the
    signatures window module, this class will compute the signatures over
    each window (for the given signature options) and concatenate the results
    into a tensor of shape [N, num_sig_features * num_windows].

    Parameters
    ----------
    num_intervals: int, dimension of the transformed data (default 8)
    """

    # default tag values for "Series-to-Primitives"
    _tags = {
        "scitype:transform-input": "Series",
        # what is the scitype of X: Series, or Panel
        "scitype:transform-output": "Primitives",
        # what scitype is returned: Primitives, Series, Panel
        "scitype:instancewise": True,  # is this an instance-wise transform?
        "X_inner_mtype": "numpy3D",  # which mtypes do _fit/_predict support for X?
        "y_inner_mtype": "None",  # which mtypes do _fit/_predict support for X?
        "fit_is_empty": True,
    }

    def __init__(
        self,
        window_name=None,
        window_depth=None,
        window_length=None,
        window_step=None,
        sig_tfm=None,
        sig_depth=None,
        rescaling=None,
        backend=None,
    ):
        super().__init__()
        self.window_name = window_name
        self.window_depth = window_depth
        self.window_length = window_length
        self.window_step = window_step
        self.sig_tfm = sig_tfm
        self.sig_depth = sig_depth
        self.rescaling = rescaling
        self.backend = backend

        self.window = _window_getter(
            self.window_name, self.window_depth, self.window_length, self.window_step
        )

    def _transform(self, X, y=None):
        depth = self.sig_depth
        data = np.swapaxes(X, 1, 2)

        # Path rescaling
        if self.rescaling == "pre":
            data = _rescale_path(data, depth)

        use_esig = self.backend != "numpy" and _check_soft_dependencies(
            "esig", severity="none"
        )
        if use_esig:
            import esig

            if self.backend == "iisignature":
                esig.set_backend("iisignature")

            if self.sig_tfm == "signature":

                def transform(x):
                    return esig.stream2sig(x, depth)[1:].reshape(-1, 1)

            else:

                def transform(x):
                    return esig.stream2logsig(x, depth).reshape(1, -1)
        else:
            if self.sig_tfm == "signature":

                def transform(x):
                    return _stream2sig_numpy(x, depth).reshape(-1, 1)

            else:

                def transform(x):
                    return _stream2logsig_numpy(x, depth).reshape(1, -1)

        length = data.shape[1]

        # Compute signatures in each window returning the grouped structure
        signatures = []
        for window_group in self.window(length):
            signature_group = []
            for window in window_group:
                # Signature computation step
                signature = np.stack(
                    [transform(x[window.start : window.end]) for x in data]
                ).reshape(data.shape[0], -1)
                # Rescale if specified
                if self.rescaling == "post":
                    signature = _rescale_signature(signature, data.shape[2], depth)

                signature_group.append(signature)
            signatures.append(signature_group)

        # We are currently not considering deep models and so return all the
        # features concatenated together
        signatures = np.concatenate([x for lst in signatures for x in lst], axis=1)

        return signatures
