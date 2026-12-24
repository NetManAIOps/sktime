"""Course-aligned runners for Transformation/Decomposition (Lec 2) and Pairwise Distance (Lec 3)."""

from __future__ import annotations

import math
import textwrap

import numpy as np
import pandas as pd

from runners import PlaygroundError, _clean_number


# ---------------------------------------------------------------------------
# Built-in causal macroeconomic helper (Lec 9)
# ---------------------------------------------------------------------------

def load_macroeconomic_causal(return_true_graph: bool = False):
    """Load the standardized 5-column US macroeconomic subset used in Lec 9."""
    from sktime.datasets import load_macroeconomic

    cols = ["realgdp", "realcons", "realinv", "unemp", "infl"]
    macro = load_macroeconomic()
    X = macro[cols].dropna().copy()
    X = ((X - X.mean()) / X.std(ddof=0)).reset_index(drop=True)
    if return_true_graph:
        return X, []
    return X


# ---------------------------------------------------------------------------
# Task: transformation (Lecture 2 — Preprocessing, Decomposition, Fitting, Spectrum)
# ---------------------------------------------------------------------------

def _load_transformation_series(dataset: dict, log: list[str]) -> tuple[pd.Series, str]:
    ds_id = dataset["id"]
    if ds_id == "tx-airline-60":
        from sktime.datasets import load_airline

        y = pd.Series(load_airline().values[:60], name="Passengers", dtype=float)
        code = "from sktime.datasets import load_airline\ny = load_airline().iloc[:60].astype(float)"
    elif ds_id == "tx-airline-80":
        from sktime.datasets import load_airline

        y = pd.Series(load_airline().values[:80], name="Passengers", dtype=float)
        code = "from sktime.datasets import load_airline\ny = load_airline().iloc[:80].astype(float)"
    elif ds_id == "tx-airline":
        from sktime.datasets import load_airline

        y = pd.Series(load_airline().values, name="Passengers", dtype=float)
        code = "from sktime.datasets import load_airline\ny = load_airline().astype(float)"
    elif ds_id == "tx-etth-display":
        from sktime.datasets import load_etth_display

        df = load_etth_display()
        y = pd.Series(df["Best_Subsequence"].to_numpy(dtype=float), name="Best_Subsequence")
        code = (
            "from sktime.datasets import load_etth_display\n"
            "y = load_etth_display()['Best_Subsequence'].astype(float)"
        )
    elif ds_id == "tx-oil-display":
        from sktime.datasets import load_oil_display

        y = pd.Series(load_oil_display().astype(float), name="DCOILWTICO")
        code = "from sktime.datasets import load_oil_display\ny = load_oil_display().astype(float)"
    elif ds_id == "tx-co2-monthly":
        from sktime.datasets import load_co2_monthly

        y = load_co2_monthly().astype(float)
        code = "from sktime.datasets import load_co2_monthly\ny = load_co2_monthly()"
    else:
        raise PlaygroundError(f"Unknown transformation dataset: {ds_id}")
    log.append(f"Loaded {dataset['name']} ({len(y)} points)")
    return y, code


def run_transformation(spec: dict, dataset: dict, algorithm: dict, log: list[str]) -> dict:
    """Run standalone preprocessing, decomposition, curve fitting, or spectral diagnostics."""
    from runners import _apply_series_slice

    y, _ = _load_transformation_series(dataset, log)
    params = {**(algorithm.get("params") or {}), **(spec.get("params") or {})}
    y, _, _slice_meta = _apply_series_slice(y, params, log, min_len=4, reset_index=True)
    vals = y.to_numpy(dtype=float)
    n = len(vals)
    algo_id = algorithm["id"]

    if algo_id in {"tx-minmax", "tx-standard", "tx-l2", "tx-log"}:
        if algo_id == "tx-minmax":
            from sktime.transformations.series.scale import MinMaxScaler

            tf = MinMaxScaler()
            out = tf.fit_transform(pd.Series(vals)).to_numpy(dtype=float).ravel()
            label = "Min-Max Scaled"
        elif algo_id == "tx-standard":
            from sktime.transformations.series.scale import StandardScaler

            tf = StandardScaler()
            out = tf.fit_transform(pd.Series(vals)).to_numpy(dtype=float).ravel()
            label = "Standard Scaled"
        elif algo_id == "tx-l2":
            norm = float(np.linalg.norm(vals))
            out = vals / norm if norm > 0 else vals.copy()
            label = "L2 Normalized"
        else:
            from sktime.transformations.series.boxcox import LogTransformer

            offset = float(params.get("offset", 0.0))
            tf = LogTransformer(offset=offset)
            out = tf.fit_transform(pd.Series(vals)).to_numpy(dtype=float).ravel()
            label = "Log Transformed"

        metrics = {
            "Original Mean": float(np.mean(vals)),
            "Original Std": float(np.std(vals)),
            "Transformed Mean": float(np.mean(out)),
            "Transformed Std": float(np.std(out)),
            "Transformed Min": float(np.min(out)),
            "Transformed Max": float(np.max(out)),
        }
        points = [
            {"x": i, "original": _clean_number(vals[i]), "transformed": _clean_number(out[i])}
            for i in range(n)
        ]
        return {
            "status": "ok",
            "metrics": metrics,
            "series": {
                "kind": "transform_compare",
                "label": label,
                "points": points,
                "meta": {"total": n},
            },
            "tables": {
                "preview": [
                    {"t": i, "original": _clean_number(vals[i]), "transformed": _clean_number(out[i])}
                    for i in range(min(30, n))
                ]
            },
            "summary": f"Applied {label} to {dataset['name']} ({n} points).",
        }

    if algo_id == "tx-moving-average":
        w = max(2, int(float(params.get("window_length", 5))))
        kernel = np.ones(w, dtype=float) / w
        backward = np.convolve(vals, kernel, mode="full")[:n]
        forward = np.convolve(vals[::-1], kernel, mode="full")[:n][::-1]
        centered = np.convolve(vals, kernel, mode="same")
        metrics = {
            "Window": w,
            "Original Std": float(np.std(vals)),
            "Centered MA Std": float(np.std(centered)),
            "MAE (Orig vs Centered)": float(np.mean(np.abs(vals - centered))),
        }
        points = [
            {
                "x": i,
                "original": _clean_number(vals[i]),
                "backward": _clean_number(backward[i]),
                "forward": _clean_number(forward[i]),
                "centered": _clean_number(centered[i]),
            }
            for i in range(n)
        ]
        return {
            "status": "ok",
            "metrics": metrics,
            "series": {
                "kind": "transform_overlay",
                "title": f"Moving Averages Comparison (window={w})",
                "curves": [
                    {"key": "original", "label": "Original", "color": "#2b1f17", "dash": True},
                    {"key": "backward", "label": "Backward MA", "color": "#1565c0"},
                    {"key": "forward", "label": "Forward MA", "color": "#2e7d32"},
                    {"key": "centered", "label": "Centered MA", "color": "#ff6f00"},
                ],
                "points": points,
                "meta": {"total": n},
            },
            "tables": {
                "preview": [
                    {
                        "t": i,
                        "original": _clean_number(vals[i]),
                        "backward": _clean_number(backward[i]),
                        "forward": _clean_number(forward[i]),
                        "centered": _clean_number(centered[i]),
                    }
                    for i in range(min(30, n))
                ]
            },
            "summary": f"Computed Backward, Forward, and Centered Moving Averages (w={w}).",
        }

    if algo_id == "tx-differencer":
        lags = max(1, int(float(params.get("lags", 1))))
        d1 = np.diff(vals, n=1)
        d2 = np.diff(d1, n=1) if len(d1) > 1 else np.array([], dtype=float)
        out = np.concatenate([np.full(lags, np.nan), vals[lags:] - vals[:-lags]])
        finite_out = out[np.isfinite(out)]
        metrics = {
            "Lag": lags,
            "Original Std": float(np.std(vals)),
            "Diff Mean": float(np.mean(finite_out)) if len(finite_out) else 0.0,
            "Diff Std": float(np.std(finite_out)) if len(finite_out) else 0.0,
            "2nd Diff Std": float(np.std(d2)) if len(d2) else 0.0,
        }
        points = [
            {"x": i, "original": _clean_number(vals[i]), "transformed": _clean_number(out[i])}
            for i in range(n)
        ]
        return {
            "status": "ok",
            "metrics": metrics,
            "series": {
                "kind": "transform_compare",
                "label": f"Differenced (lag={lags})",
                "points": points,
                "meta": {"total": n},
            },
            "tables": {
                "preview": [
                    {"t": i, "original": _clean_number(vals[i]), "diff": _clean_number(out[i])}
                    for i in range(min(30, n))
                ]
            },
            "summary": f"Differenced {dataset['name']} with lag={lags}.",
        }

    if algo_id == "tx-classical-decomp":
        w = max(2, int(float(params.get("window_size", 8))))
        trend = np.convolve(vals, np.ones(w, dtype=float) / w, mode="same")
        detrended = vals - trend
        seasonal = np.zeros_like(vals)
        for i in range(w):
            seasonal[i::w] = np.mean(detrended[i::w])
        resid = detrended - seasonal
        metrics = {
            "Period / Window": w,
            "Trend Std": float(np.std(trend)),
            "Seasonal Std": float(np.std(seasonal)),
            "Residual Std": float(np.std(resid)),
        }
        points = [
            {
                "x": i,
                "original": _clean_number(vals[i]),
                "trend": _clean_number(trend[i]),
                "seasonal": _clean_number(seasonal[i]),
                "resid": _clean_number(resid[i]),
            }
            for i in range(n)
        ]
        return {
            "status": "ok",
            "metrics": metrics,
            "series": {"kind": "decomposition", "points": points, "meta": {"total": n}},
            "tables": {
                "components": [
                    {
                        "t": i,
                        "original": _clean_number(vals[i]),
                        "trend": _clean_number(trend[i]),
                        "seasonal": _clean_number(seasonal[i]),
                        "resid": _clean_number(resid[i]),
                    }
                    for i in range(min(30, n))
                ]
            },
            "summary": f"Classical moving-average decomposition (window={w}) on {dataset['name']}.",
        }

    if algo_id == "tx-stl-decomp":
        from sktime.transformations.series.detrend import STLTransformer

        sp = max(2, int(float(params.get("sp", 12))))
        stl = STLTransformer(sp=sp, return_components=True)
        comps = stl.fit_transform(y.reset_index(drop=True))
        trend = comps["trend"].to_numpy(dtype=float)
        seasonal = comps["seasonal"].to_numpy(dtype=float)
        resid = comps["resid"].to_numpy(dtype=float)
        metrics = {
            "Seasonal Period (sp)": sp,
            "Trend Std": float(np.std(trend)),
            "Seasonal Std": float(np.std(seasonal)),
            "Residual Std": float(np.std(resid)),
        }
        points = [
            {
                "x": i,
                "original": _clean_number(vals[i]),
                "trend": _clean_number(trend[i]),
                "seasonal": _clean_number(seasonal[i]),
                "resid": _clean_number(resid[i]),
            }
            for i in range(n)
        ]
        return {
            "status": "ok",
            "metrics": metrics,
            "series": {"kind": "decomposition", "points": points, "meta": {"total": n}},
            "tables": {
                "components": [
                    {
                        "t": i,
                        "original": _clean_number(vals[i]),
                        "trend": _clean_number(trend[i]),
                        "seasonal": _clean_number(seasonal[i]),
                        "resid": _clean_number(resid[i]),
                    }
                    for i in range(min(30, n))
                ]
            },
            "summary": f"STL decomposition (sp={sp}) on {dataset['name']}.",
        }

    if algo_id in {"tx-poly-fit", "tx-power-fit"}:
        t = np.arange(n, dtype=float)
        if algo_id == "tx-poly-fit":
            degree = max(1, int(float(params.get("degree", 1))))
            coeffs = np.polyfit(t, vals, degree)
            fitted = np.polyval(coeffs, t)
            valid_mask = np.ones(n, dtype=bool)
            title = f"Polynomial Fitting (degree={degree})"
        else:
            start_idx = max(1, int(float(params.get("start_idx", 3))))
            log_t = np.log(t[start_idx:])
            pos_y = np.maximum(vals[start_idx:], 1e-9)
            coeffs = np.polyfit(log_t, np.log(pos_y), 1)
            fitted = np.full(n, np.nan)
            fitted[start_idx:] = np.exp(np.polyval(coeffs, log_t))
            valid_mask = np.isfinite(fitted)
            title = f"Power Function Fitting (t >= {start_idx})"
        err = vals[valid_mask] - fitted[valid_mask]
        rmse = float(np.sqrt(np.mean(err**2)))
        mae = float(np.mean(np.abs(err)))
        ss_tot = float(np.sum((vals[valid_mask] - np.mean(vals[valid_mask])) ** 2))
        r2 = 1.0 - float(np.sum(err**2)) / ss_tot if ss_tot > 0 else 1.0
        metrics = {"R²": r2, "RMSE": rmse, "MAE": mae}
        points = [
            {
                "x": i,
                "actual": _clean_number(vals[i]),
                "fitted": _clean_number(fitted[i]) if valid_mask[i] else None,
            }
            for i in range(n)
        ]
        return {
            "status": "ok",
            "metrics": metrics,
            "series": {"kind": "fitting", "title": title, "points": points, "meta": {"total": n}},
            "tables": {
                "coefficients": [
                    {"term": f"c[{k}]", "value": _clean_number(c)}
                    for k, c in enumerate(coeffs)
                ]
            },
            "summary": f"{title} on {dataset['name']}: R²={r2:.4f}, RMSE={rmse:.4f}.",
        }

    if algo_id == "tx-fft":
        fs = float(params.get("sampling_rate", 1.0))
        if fs <= 0:
            fs = 1.0
        centered = vals - np.mean(vals)
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        amp = (2.0 / max(n, 1)) * np.abs(np.fft.rfft(centered))
        power = amp**2
        total_p = float(np.sum(power)) or 1.0
        peak_idx = int(np.argmax(amp[1:]) + 1) if len(amp) > 1 else 0
        peak_freq = float(freqs[peak_idx])
        centroid = float(np.sum(freqs * power) / total_p)
        bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * power) / total_p))
        cdf = np.cumsum(power) / total_p
        rolloff_idx = int(np.searchsorted(cdf, 0.85))
        rolloff_freq = float(freqs[min(rolloff_idx, len(freqs) - 1)])
        metrics = {
            "Peak Freq": peak_freq,
            "Spectral Centroid": centroid,
            "Bandwidth": bandwidth,
            "Roll-Off (85%)": rolloff_freq,
        }
        return {
            "status": "ok",
            "metrics": metrics,
            "series": {
                "kind": "spectrum",
                "time_points": [{"x": i, "value": _clean_number(vals[i])} for i in range(n)],
                "freq_points": [
                    {"freq": _clean_number(freqs[i]), "amplitude": _clean_number(amp[i])}
                    for i in range(len(freqs))
                ],
                "meta": {"total": n, "peak_freq": peak_freq},
            },
            "tables": {
                "top_frequencies": [
                    {
                        "rank": r + 1,
                        "frequency": _clean_number(freqs[idx]),
                        "period": _clean_number(1.0 / freqs[idx]) if freqs[idx] > 0 else None,
                        "amplitude": _clean_number(amp[idx]),
                    }
                    for r, idx in enumerate(np.argsort(amp[1:])[::-1][:10] + 1)
                ]
            },
            "summary": f"FFT spectrum of {dataset['name']}: peak frequency={peak_freq:.4f}.",
        }

    if algo_id == "tx-acf":
        nlags = min(max(1, int(float(params.get("nlags", 36)))), max(1, n - 2))
        centered = vals - np.mean(vals)
        denom = float(np.dot(centered, centered)) or 1.0
        acf_vals = [1.0] + [
            float(np.dot(centered[:-k], centered[k:]) / denom) for k in range(1, nlags + 1)
        ]
        ci = 1.96 / math.sqrt(max(n, 1))
        metrics = {
            "Lag-1 ACF": acf_vals[1] if len(acf_vals) > 1 else 0.0,
            "Max |ACF| (k>=1)": float(max(abs(v) for v in acf_vals[1:])) if len(acf_vals) > 1 else 0.0,
            "95% CI Bound": ci,
        }
        try:
            from statsmodels.tsa.stattools import adfuller

            adf_stat, adf_p, *_ = adfuller(vals)
            metrics["ADF Statistic"] = float(adf_stat)
            metrics["ADF p-value"] = float(adf_p)
        except Exception:
            pass
        return {
            "status": "ok",
            "metrics": metrics,
            "series": {
                "kind": "acf",
                "time_points": [{"x": i, "value": _clean_number(vals[i])} for i in range(n)],
                "lags": [{"lag": k, "acf": _clean_number(acf_vals[k])} for k in range(len(acf_vals))],
                "ci": ci,
                "meta": {"total": n},
            },
            "tables": {
                "acf": [
                    {"lag": k, "acf": _clean_number(acf_vals[k])}
                    for k in range(min(25, len(acf_vals)))
                ]
            },
            "summary": f"ACF diagnostics (nlags={nlags}) on {dataset['name']}.",
        }

    raise PlaygroundError(f"Unknown transformation algorithm: {algo_id}")


def transformation_script(result: dict) -> str:
    from runners import _slice_code_expr

    spec = result["spec"]
    dataset = result["dataset"]
    algorithm = result["algorithm"]
    params = {**(algorithm.get("params") or {}), **(spec.get("params") or {})}
    _, load_code = _load_transformation_series(dataset, [])
    slice_expr = _slice_code_expr(params)
    if slice_expr:
        load_code = f"{load_code}\ny = y.iloc{slice_expr}.reset_index(drop=True)"
    algo_id = algorithm["id"]
    if algo_id == "tx-minmax":
        body = (
            "from sktime.transformations.series.scale import MinMaxScaler\n"
            "y_out = MinMaxScaler().fit_transform(y)\nprint(y_out.describe())"
        )
    elif algo_id == "tx-standard":
        body = (
            "from sktime.transformations.series.scale import StandardScaler\n"
            "y_out = StandardScaler().fit_transform(y)\nprint(y_out.describe())"
        )
    elif algo_id == "tx-l2":
        body = (
            "import numpy as np\n"
            "arr = np.asarray(y, dtype=float)\n"
            "y_out = arr / np.linalg.norm(arr)\nprint('L2 norm:', np.linalg.norm(y_out))"
        )
    elif algo_id == "tx-moving-average":
        w = int(float(params.get("window_length", 5)))
        body = (
            "from sktime.transformations.series.moving_average import MovingAverageTransformer\n"
            f"y_out = MovingAverageTransformer(window_length={w}, mode='same').fit_transform(y)\n"
            "print(y_out.head())"
        )
    elif algo_id == "tx-differencer":
        lags = int(float(params.get("lags", 1)))
        body = (
            "from sktime.transformations.series.difference import Differencer\n"
            f"y_out = Differencer(lags={lags}).fit_transform(y)\nprint(y_out.head())"
        )
    elif algo_id == "tx-classical-decomp":
        w = int(float(params.get("window_size", 8)))
        body = (
            "import numpy as np\n"
            f"w = {w}\n"
            "arr = np.asarray(y, dtype=float)\n"
            "trend = np.convolve(arr, np.ones(w) / w, mode='same')\n"
            "detrended = arr - trend\n"
            "seasonal = np.zeros_like(arr)\n"
            "for i in range(w):\n"
            "    seasonal[i::w] = np.mean(detrended[i::w])\n"
            "resid = detrended - seasonal\n"
            "print('Residual std:', resid.std())"
        )
    elif algo_id == "tx-stl-decomp":
        sp = int(float(params.get("sp", 12)))
        body = (
            "from sktime.transformations.series.detrend import STLTransformer\n"
            f"components = STLTransformer(sp={sp}, return_components=True).fit_transform(y)\n"
            "print(components.head())"
        )
    elif algo_id == "tx-poly-fit":
        deg = int(float(params.get("degree", 1)))
        body = (
            "import numpy as np\n"
            "t = np.arange(len(y), dtype=float)\n"
            f"coeffs = np.polyfit(t, np.asarray(y, dtype=float), {deg})\n"
            "fitted = np.polyval(coeffs, t)\nprint('Coefficients:', coeffs)"
        )
    elif algo_id == "tx-power-fit":
        s = int(float(params.get("start_idx", 3)))
        body = (
            "import numpy as np\n"
            "t = np.arange(len(y), dtype=float)\n"
            f"coeffs = np.polyfit(np.log(t[{s}:]), np.log(np.asarray(y, dtype=float)[{s}:]), 1)\n"
            f"fitted = np.exp(np.polyval(coeffs, np.log(t[{s}:])))\nprint('Log-log coeffs:', coeffs)"
        )
    elif algo_id == "tx-fft":
        fs = float(params.get("sampling_rate", 1.0))
        body = (
            "import numpy as np\n"
            "arr = np.asarray(y, dtype=float) - np.mean(y)\n"
            f"freqs = np.fft.rfftfreq(len(arr), d=1.0 / {fs})\n"
            "amp = (2.0 / len(arr)) * np.abs(np.fft.rfft(arr))\n"
            "print('Peak freq:', freqs[1 + np.argmax(amp[1:])])"
        )
    else:
        nlags = int(float(params.get("nlags", 36)))
        body = (
            "import numpy as np\n"
            "arr = np.asarray(y, dtype=float) - np.mean(y)\n"
            f"acf = [1.0] + [float(np.dot(arr[:-k], arr[k:]) / np.dot(arr, arr)) for k in range(1, {nlags}+1)]\n"
            "print('Lag-1 ACF:', acf[1])"
        )
    return f"{load_code}\n\n{body}\n"


# ---------------------------------------------------------------------------
# Task: pairwise_distance (Lecture 3 — DTW, SBD, SAX, CORT, dCOR, Granger, Kendall, SMETS, Smoothing, Dot)
# ---------------------------------------------------------------------------

def _load_pairwise_dataset(dataset: dict, log: list[str]) -> dict:
    ds_id = dataset["id"]
    if ds_id == "pw-dtw-shift":
        from sktime.datasets import load_dtw_shift_pair

        df = load_dtw_shift_pair()
        payload = {
            "x1": df["x1"].to_numpy(dtype=float),
            "x2": df["x2"].to_numpy(dtype=float),
            "name1": "x_ref",
            "name2": "x_shifted",
            "code": (
                "from sktime.datasets import load_dtw_shift_pair\n"
                "df = load_dtw_shift_pair()\nx1, x2 = df['x1'].to_numpy(), df['x2'].to_numpy()"
            ),
        }
    elif ds_id in {"pw-sbd-shift", "pw-sbd-flip"}:
        from sktime.datasets import load_sbd_shift_pair

        df = load_sbd_shift_pair()
        c1, c2 = ("y1", "y2") if ds_id == "pw-sbd-shift" else ("y2", "y3")
        payload = {
            "x1": df[c1].to_numpy(dtype=float),
            "x2": df[c2].to_numpy(dtype=float),
            "name1": c1,
            "name2": c2,
            "code": (
                "from sktime.datasets import load_sbd_shift_pair\n"
                f"df = load_sbd_shift_pair()\nx1, x2 = df['{c1}'].to_numpy(), df['{c2}'].to_numpy()"
            ),
        }
    elif ds_id == "pw-sax-sincos":
        from sktime.datasets import load_sax_sincos_pair

        df = load_sax_sincos_pair()
        payload = {
            "x1": df["x1"].to_numpy(dtype=float),
            "x2": df["x2"].to_numpy(dtype=float),
            "name1": "sin(t) + noise",
            "name2": "cos(t) + noise",
            "code": (
                "from sktime.datasets import load_sax_sincos_pair\n"
                "df = load_sax_sincos_pair()\nx1, x2 = df['x1'].to_numpy(), df['x2'].to_numpy()"
            ),
        }
    elif ds_id == "pw-cort-step":
        from sktime.datasets import load_cort_step_pair

        df = load_cort_step_pair()
        payload = {
            "x1": df["x1"].to_numpy(dtype=float),
            "x2": df["x2"].to_numpy(dtype=float),
            "name1": "x1 (down step at t=20)",
            "name2": "x2 (up step at t=20)",
            "code": (
                "from sktime.datasets import load_cort_step_pair\n"
                "df = load_cort_step_pair()\nx1, x2 = df['x1'].to_numpy(), df['x2'].to_numpy()"
            ),
        }
    elif ds_id == "pw-dcor-linear":
        from sktime.datasets import load_dcor_linear_pair

        df = load_dcor_linear_pair()
        payload = {
            "x1": df["x1"].to_numpy(dtype=float),
            "x2": df["x2"].to_numpy(dtype=float),
            "name1": "x1",
            "name2": "x2",
            "code": (
                "from sktime.datasets import load_dcor_linear_pair\n"
                "df = load_dcor_linear_pair()\nx1, x2 = df['x1'].to_numpy(), df['x2'].to_numpy()"
            ),
        }
    elif ds_id == "pw-chicken-egg":
        from sktime.datasets import load_chicken_egg

        df = load_chicken_egg()
        diff = df[["chicken", "egg"]].diff().dropna().reset_index(drop=True)
        payload = {
            "x1": diff["chicken"].to_numpy(dtype=float),
            "x2": diff["egg"].to_numpy(dtype=float),
            "name1": "Δ Chicken",
            "name2": "Δ Egg",
            "code": (
                "from sktime.datasets import load_chicken_egg\n"
                "df_diff = load_chicken_egg()[['chicken', 'egg']].diff().dropna()\n"
                "x1, x2 = df_diff['chicken'].to_numpy(), df_diff['egg'].to_numpy()"
            ),
        }
    elif ds_id == "pw-delhi-climate":
        from sktime.datasets import load_daily_delhi_climate

        df = load_daily_delhi_climate()
        t_arr = df["meantemp"].to_numpy(dtype=float)
        p_arr = df["meanpressure"].to_numpy(dtype=float)
        t_arr = (t_arr - t_arr.mean()) / (t_arr.std() or 1.0)
        p_arr = (p_arr - p_arr.mean()) / (p_arr.std() or 1.0)
        payload = {
            "x1": t_arr,
            "x2": p_arr,
            "name1": "Temperature (z)",
            "name2": "Pressure (z)",
            "code": (
                "from sktime.datasets import load_daily_delhi_climate\n"
                "df = load_daily_delhi_climate()\n"
                "x1 = (df['meantemp'].to_numpy() - df['meantemp'].mean()) / df['meantemp'].std()\n"
                "x2 = (df['meanpressure'].to_numpy() - df['meanpressure'].mean()) / df['meanpressure'].std()"
            ),
        }
    elif ds_id == "pw-smoothing-noise":
        from sktime.datasets import load_smoothing_noise_pair

        df = load_smoothing_noise_pair()
        payload = {
            "x1": df["x1"].to_numpy(dtype=float),
            "x2": df["x2"].to_numpy(dtype=float),
            "name1": "Series 1",
            "name2": "Series 2",
            "code": (
                "from sktime.datasets import load_smoothing_noise_pair\n"
                "df = load_smoothing_noise_pair()\nx1, x2 = df['x1'].to_numpy(), df['x2'].to_numpy()"
            ),
        }
    elif ds_id == "pw-vector-5pt":
        from sktime.datasets import load_vector_similarity_pair

        df = load_vector_similarity_pair()
        payload = {
            "x1": df["x1"].to_numpy(dtype=float),
            "x2": df["x2"].to_numpy(dtype=float),
            "name1": "Curve 1",
            "name2": "Curve 2",
            "code": (
                "from sktime.datasets import load_vector_similarity_pair\n"
                "df = load_vector_similarity_pair()\nx1, x2 = df['x1'].to_numpy(), df['x2'].to_numpy()"
            ),
        }
    elif ds_id == "pw-smets-mts":
        from sktime.datasets import load_smets_mts_pair

        df = load_smets_mts_pair()
        mts1 = np.vstack([df[f"mts1_{i}"].to_numpy(dtype=float) for i in range(3)])
        mts2 = np.vstack([df[f"mts2_{i}"].to_numpy(dtype=float) for i in range(4)])
        payload = {
            "x1": mts1[0],
            "x2": mts2[0],
            "mts1": mts1,
            "mts2": mts2,
            "name1": "MTS1 (3D)",
            "name2": "MTS2 (4D)",
            "code": (
                "import numpy as np\nfrom sktime.datasets import load_smets_mts_pair\n"
                "df = load_smets_mts_pair()\n"
                "mts1 = np.vstack([df[f'mts1_{i}'].to_numpy() for i in range(3)])\n"
                "mts2 = np.vstack([df[f'mts2_{i}'].to_numpy() for i in range(4)])"
            ),
        }
    else:
        raise PlaygroundError(f"Unknown pairwise dataset: {ds_id}")
    log.append(f"Loaded pairwise dataset {dataset['name']} (len={len(payload['x1'])})")
    return payload


def run_pairwise_distance(spec: dict, dataset: dict, algorithm: dict, log: list[str]) -> dict:
    """Compute pairwise distance / alignment diagnostics matching Lecture 3 notebooks."""
    from runners import _parse_slice_bounds

    data = _load_pairwise_dataset(dataset, log)
    params = {**(algorithm.get("params") or {}), **(spec.get("params") or {})}
    s, e = _parse_slice_bounds(params)
    x1, x2 = data["x1"], data["x2"]
    if s is not None or e is not None:
        x1 = x1[s:e]
        x2 = x2[s:e]
        if len(x1) < 3 or len(x2) < 3:
            raise PlaygroundError(
                f"Slice [{'' if s is None else s}:{'' if e is None else e}] leaves too few points for pairwise distance (need >= 3)."
            )
        if "mts1" in data:
            data = {**data, "mts1": data["mts1"][:, s:e], "mts2": data["mts2"][:, s:e]}
        log.append(f"Sliced pairwise series [{'' if s is None else s}:{'' if e is None else e}]: len={len(x1)}")
    n1, n2 = len(x1), len(x2)
    algo_id = algorithm["id"]

    if algo_id == "pw-dtw":
        from sktime.distances import dtw_alignment_path, euclidean_distance

        path, dtw_dist = dtw_alignment_path(x1, x2)
        euc = float(euclidean_distance(x1, x2)) if n1 == n2 else float("nan")
        metrics = {
            "DTW Distance": float(dtw_dist),
            "Euclidean Distance": euc,
            "Alignment Path Length": int(len(path)),
        }
        return {
            "status": "ok",
            "metrics": metrics,
            "series": {
                "kind": "dtw_alignment",
                "name1": data["name1"],
                "name2": data["name2"],
                "x1": [_clean_number(v) for v in x1],
                "x2": [_clean_number(v) for v in x2],
                "path": [[int(i), int(j)] for i, j in path],
            },
            "tables": {
                "alignment_sample": [
                    {"step": k, "i": int(i), "j": int(j), "x1[i]": _clean_number(x1[i]), "x2[j]": _clean_number(x2[j])}
                    for k, (i, j) in enumerate(path[:40])
                ]
            },
            "summary": f"DTW distance={dtw_dist:.4f} (path length={len(path)}) vs Euclidean={euc:.4f}.",
        }

    if algo_id == "pw-sbd":
        from sktime.distances import sbd_distance
        from sktime.dists_kernels import NCCKernel

        sbd = float(sbd_distance(x1, x2))
        ncc = np.asarray(NCCKernel.ncc_profile(x1, x2), dtype=float).ravel()
        peak_idx = int(np.argmax(ncc))
        lag_shift = peak_idx - (len(x1) - 1)
        stride_s = max(1, len(x1) // 400)
        stride_n = max(1, len(ncc) // 500)
        metrics = {
            "SBD Distance": sbd,
            "Max NCC": float(np.max(ncc)),
            "Best Lag Shift": int(lag_shift),
        }
        return {
            "status": "ok",
            "metrics": metrics,
            "series": {
                "kind": "sbd_ncc",
                "name1": data["name1"],
                "name2": data["name2"],
                "points": [
                    {"x": i, "x1": _clean_number(x1[i]), "x2": _clean_number(x2[i])}
                    for i in range(0, min(n1, n2), stride_s)
                ],
                "ncc": [
                    {"x": i, "value": _clean_number(ncc[i])}
                    for i in range(0, len(ncc), stride_n)
                ],
            },
            "tables": {
                "summary": [
                    {"metric": "SBD", "value": _clean_number(sbd)},
                    {"metric": "Max NCC", "value": _clean_number(float(np.max(ncc)))},
                    {"metric": "Optimal Shift", "value": int(lag_shift)},
                ]
            },
            "summary": f"SBD={sbd:.4f}, peak NCC={float(np.max(ncc)):.4f} at lag={lag_shift}.",
        }

    if algo_id == "pw-sax":
        from sktime.distances import sax_distance

        word_size = max(2, int(float(params.get("word_size", 10))))
        alphabet_size = max(2, int(float(params.get("alphabet_size", 5))))
        z1 = (x1 - np.mean(x1)) / (np.std(x1) or 1.0)
        z2 = (x2 - np.mean(x2)) / (np.std(x2) or 1.0)
        seg_len = max(1, len(z1) // word_size)
        paa1 = [float(np.mean(z1[i : i + seg_len])) for i in range(0, len(z1), seg_len)][:word_size]
        paa2 = [float(np.mean(z2[i : i + seg_len])) for i in range(0, len(z2), seg_len)][:word_size]
        dist = float(sax_distance(x1, x2, word_size=word_size, alphabet_size=alphabet_size))
        metrics = {
            "SAX Distance": dist,
            "Word Size": word_size,
            "Alphabet Size": alphabet_size,
        }
        return {
            "status": "ok",
            "metrics": metrics,
            "series": {
                "kind": "sax_segments",
                "name1": data["name1"],
                "name2": data["name2"],
                "z1": [_clean_number(v) for v in z1],
                "z2": [_clean_number(v) for v in z2],
                "paa1": [_clean_number(v) for v in paa1],
                "paa2": [_clean_number(v) for v in paa2],
            },
            "tables": {
                "paa_segments": [
                    {"segment": i, "paa_x1": _clean_number(paa1[i]), "paa_x2": _clean_number(paa2[i])}
                    for i in range(min(len(paa1), len(paa2)))
                ]
            },
            "summary": f"SAX distance (w={word_size}, a={alphabet_size}) = {dist:.4f}.",
        }

    if algo_id == "pw-cort":
        from sktime.distances import cort_coefficient

        cort_val = float(cort_coefficient(x1, x2))
        pearson_val = float(np.corrcoef(x1, x2)[0, 1])
        return {
            "status": "ok",
            "metrics": {"CORT": cort_val, "Pearson r": pearson_val},
            "series": {
                "kind": "pair_series",
                "layout": "stacked",
                "name1": data["name1"],
                "name2": data["name2"],
                "points": [
                    {"x": i, "x1": _clean_number(x1[i]), "x2": _clean_number(x2[i])}
                    for i in range(min(n1, n2))
                ],
            },
            "tables": {
                "correlations": [
                    {"metric": "CORT (first-order temporal correlation)", "value": _clean_number(cort_val)},
                    {"metric": "Pearson r", "value": _clean_number(pearson_val)},
                ]
            },
            "summary": f"CORT={cort_val:.4f} vs Pearson r={pearson_val:.4f}.",
        }

    if algo_id == "pw-dcor":
        from sktime.distances import dcor1_distance, dcor2_distance, pearson_correlation

        beta = float(params.get("beta", 1.0))
        p_val = float(pearson_correlation(x1, x2))
        d1 = float(dcor1_distance(x1, x2))
        d2 = float(dcor2_distance(x1, x2, beta=beta))
        return {
            "status": "ok",
            "metrics": {"Pearson r": p_val, "dCOR1": d1, f"dCOR2 (beta={beta:g})": d2},
            "series": {
                "kind": "pair_series",
                "layout": "stacked",
                "name1": data["name1"],
                "name2": data["name2"],
                "points": [
                    {"x": i, "x1": _clean_number(x1[i]), "x2": _clean_number(x2[i])}
                    for i in range(min(n1, n2))
                ],
            },
            "tables": {
                "metrics": [
                    {"metric": "Pearson", "value": _clean_number(p_val)},
                    {"metric": "dCOR1", "value": _clean_number(d1)},
                    {"metric": f"dCOR2 (beta={beta:g})", "value": _clean_number(d2)},
                ]
            },
            "summary": f"Pearson={p_val:.4f}, dCOR1={d1:.4f}, dCOR2={d2:.4f}.",
        }

    if algo_id == "pw-granger":
        from statsmodels.tsa.stattools import grangercausalitytests
        from sktime.distances import granger_distance

        maxlag = max(1, min(int(float(params.get("maxlag", 4))), max(1, min(n1, n2) // 4)))
        g_dist = float(granger_distance(x1, x2, maxlag=maxlag))
        df_12 = pd.DataFrame({"target": x1, "cause": x2})
        df_21 = pd.DataFrame({"target": x2, "cause": x1})
        res_2to1 = grangercausalitytests(df_12[["target", "cause"]], maxlag=maxlag, verbose=False)
        res_1to2 = grangercausalitytests(df_21[["target", "cause"]], maxlag=maxlag, verbose=False)
        rows = []
        min_p_2to1, min_p_1to2 = 1.0, 1.0
        for lag in range(1, maxlag + 1):
            f21, p21 = res_2to1[lag][0]["ssr_ftest"][0], res_2to1[lag][0]["ssr_ftest"][1]
            f12, p12 = res_1to2[lag][0]["ssr_ftest"][0], res_1to2[lag][0]["ssr_ftest"][1]
            min_p_2to1 = min(min_p_2to1, float(p21))
            min_p_1to2 = min(min_p_1to2, float(p12))
            rows.append(
                {
                    "lag": lag,
                    f"{data['name2']} -> {data['name1']} F": _clean_number(float(f21)),
                    f"{data['name2']} -> {data['name1']} p": _clean_number(float(p21)),
                    f"{data['name1']} -> {data['name2']} F": _clean_number(float(f12)),
                    f"{data['name1']} -> {data['name2']} p": _clean_number(float(p12)),
                }
            )
        return {
            "status": "ok",
            "metrics": {
                "Granger Distance": g_dist,
                f"Min p ({data['name2']} -> {data['name1']})": min_p_2to1,
                f"Min p ({data['name1']} -> {data['name2']})": min_p_1to2,
            },
            "series": {
                "kind": "pair_series",
                "layout": "stacked",
                "name1": data["name1"],
                "name2": data["name2"],
                "points": [
                    {"x": i, "x1": _clean_number(x1[i]), "x2": _clean_number(x2[i])}
                    for i in range(min(n1, n2))
                ],
            },
            "tables": {"granger_tests": rows},
            "summary": (
                f"Granger causality (maxlag={maxlag}): "
                f"{data['name2']}->{data['name1']} min p={min_p_2to1:.4f}, "
                f"{data['name1']}->{data['name2']} min p={min_p_1to2:.4f}."
            ),
        }

    if algo_id == "pw-kendall":
        from sktime.dists_kernels import ScipyKernel

        k_tau = float(ScipyKernel(metric="kendalltau")(x1.reshape(1, -1), x2.reshape(1, -1))[0][0])
        p_val = float(ScipyKernel(metric="pearson")(x1.reshape(1, -1), x2.reshape(1, -1))[0][0])
        return {
            "status": "ok",
            "metrics": {"Kendall's Tau": k_tau, "Pearson r": p_val},
            "series": {
                "kind": "pair_series",
                "layout": "overlay",
                "name1": data["name1"],
                "name2": data["name2"],
                "points": [
                    {"x": i, "x1": _clean_number(x1[i]), "x2": _clean_number(x2[i])}
                    for i in range(min(n1, n2))
                ],
            },
            "tables": {
                "correlations": [
                    {"metric": "Kendall's Tau", "value": _clean_number(k_tau)},
                    {"metric": "Pearson r", "value": _clean_number(p_val)},
                ]
            },
            "summary": f"Kendall's Tau={k_tau:.4f} vs Pearson r={p_val:.4f}.",
        }

    if algo_id == "pw-smoothing":
        from sktime.distances import euclidean_distance
        from sktime.transformations.series.moving_average import MovingAverageTransformer

        w = max(2, int(float(params.get("window_length", 7))))
        orig_dist = float(euclidean_distance(x1.reshape(-1, 1), x2.reshape(-1, 1)))
        ma = MovingAverageTransformer(window_length=w, mode="valid")
        s1 = ma.fit_transform(pd.Series(x1)).to_numpy(dtype=float).ravel()
        s2 = ma.fit_transform(pd.Series(x2)).to_numpy(dtype=float).ravel()
        sm_dist = float(euclidean_distance(s1.reshape(-1, 1), s2.reshape(-1, 1)))
        return {
            "status": "ok",
            "metrics": {
                "Original Euclidean": orig_dist,
                f"Smoothed Euclidean ({w}-MA)": sm_dist,
                "Distance Reduction (%)": (1.0 - sm_dist / orig_dist) * 100.0 if orig_dist > 0 else 0.0,
            },
            "series": {
                "kind": "pair_smoothing",
                "window_length": w,
                "name1": data["name1"],
                "name2": data["name2"],
                "original": [
                    {"x": i, "x1": _clean_number(x1[i]), "x2": _clean_number(x2[i])}
                    for i in range(min(n1, n2))
                ],
                "smoothed": [
                    {"x": i, "x1": _clean_number(s1[i]), "x2": _clean_number(s2[i])}
                    for i in range(min(len(s1), len(s2)))
                ],
            },
            "tables": {
                "comparison": [
                    {"stage": "Original", "euclidean_distance": _clean_number(orig_dist)},
                    {"stage": f"Smoothed ({w}-MA)", "euclidean_distance": _clean_number(sm_dist)},
                ]
            },
            "summary": f"Euclidean distance dropped from {orig_dist:.3f} to {sm_dist:.3f} after {w}-MA smoothing.",
        }

    if algo_id == "pw-vector":
        from sktime.distances import dot_distance

        dot_prod = float(np.dot(x1, x2))
        norm_p = float(np.linalg.norm(x1) * np.linalg.norm(x2))
        cos_sim = 0.0 if norm_p == 0 else dot_prod / norm_p
        dot_dist = float(dot_distance(x1, x2))
        return {
            "status": "ok",
            "metrics": {
                "Dot Product": dot_prod,
                "Cosine Similarity": cos_sim,
                "dot_distance (1 - cos)": dot_dist,
            },
            "series": {
                "kind": "pair_series",
                "layout": "overlay",
                "name1": data["name1"],
                "name2": data["name2"],
                "points": [
                    {"x": i, "x1": _clean_number(x1[i]), "x2": _clean_number(x2[i])}
                    for i in range(min(n1, n2))
                ],
            },
            "tables": {
                "metrics": [
                    {"metric": "Dot Product", "value": _clean_number(dot_prod)},
                    {"metric": "Cosine Similarity", "value": _clean_number(cos_sim)},
                    {"metric": "dot_distance", "value": _clean_number(dot_dist)},
                ]
            },
            "summary": f"Dot={dot_prod:.2f}, Cosine={cos_sim:.4f}, dot_distance={dot_dist:.4f}.",
        }

    if algo_id == "pw-smets":
        from sktime.distances import smets_distance

        p_norm = int(float(params.get("p_norm", 2)))
        uts_metric = str(params.get("uts_metric") or "linear")
        mts1 = data.get("mts1")
        mts2 = data.get("mts2")
        if mts1 is None or mts2 is None:
            mts1 = x1.reshape(1, -1)
            mts2 = x2.reshape(1, -1)
        d1, d2 = mts1.shape[0], mts2.shape[0]
        dist_matrix = np.zeros((d1, d2), dtype=float)
        for i in range(d1):
            for j in range(d2):
                dist_matrix[i, j] = float(np.linalg.norm(mts1[i] - mts2[j]))
        used_i, used_j, matched_pairs, matched_dists = set(), set(), [], []
        for _ in range(min(d1, d2)):
            tmp = dist_matrix.copy()
            for i in used_i:
                tmp[i, :] = np.inf
            for j in used_j:
                tmp[:, j] = np.inf
            i_min, j_min = np.unravel_index(np.argmin(tmp), tmp.shape)
            used_i.add(int(i_min))
            used_j.add(int(j_min))
            matched_pairs.append((int(i_min), int(j_min)))
            matched_dists.append(float(dist_matrix[i_min, j_min]))
        norm_d = float(np.sum(np.abs(matched_dists) ** p_norm) ** (1.0 / p_norm)) if matched_dists else 0.0
        unmatched = [mts1[i] for i in range(d1) if i not in used_i] + [
            mts2[j] for j in range(d2) if j not in used_j
        ]
        entropies = []
        for s in unmatched:
            hist, _ = np.histogram(s, bins=20, density=False)
            p = hist.astype(float) / (hist.sum() + 1e-12)
            p = p[p > 0]
            entropies.append(float(-np.sum(p * np.log(p))))
        ep = float(np.mean(entropies)) if entropies else 0.0
        dim_pen = float((max(d1, d2) - min(d1, d2)) / (d1 + d2)) if (d1 + d2) else 0.0
        d_smets = float(smets_distance(mts1, mts2, p_norm=p_norm, uts_metric=uts_metric))
        return {
            "status": "ok",
            "metrics": {
                "SMETS Distance": d_smets,
                f"||d||_{p_norm}": norm_d,
                "Entropy Penalty (EP)": ep,
                "Dim Penalty (P)": dim_pen,
            },
            "series": {
                "kind": "smets_breakdown",
                "name1": data["name1"],
                "name2": data["name2"],
                "dist_matrix": [[_clean_number(v) for v in row] for row in dist_matrix],
                "components": [
                    {"label": f"||d||_{p_norm}", "value": _clean_number(norm_d)},
                    {"label": "EP", "value": _clean_number(ep)},
                    {"label": "P", "value": _clean_number(dim_pen)},
                    {"label": "d_SMETS", "value": _clean_number(d_smets)},
                ],
            },
            "tables": {
                "matched_pairs": [
                    {"mts1_dim": i, "mts2_dim": j, "uts_distance": _clean_number(d)}
                    for (i, j), d in zip(matched_pairs, matched_dists)
                ]
            },
            "summary": f"SMETS ({uts_metric}, p={p_norm}) = {d_smets:.4f} (||d||={norm_d:.4f}, EP={ep:.4f}, P={dim_pen:.4f}).",
        }

    raise PlaygroundError(f"Unknown pairwise distance algorithm: {algo_id}")


def pairwise_distance_script(result: dict) -> str:
    from runners import _slice_code_expr

    spec = result["spec"]
    dataset = result["dataset"]
    algorithm = result["algorithm"]
    params = {**(algorithm.get("params") or {}), **(spec.get("params") or {})}
    data = _load_pairwise_dataset(dataset, [])
    load_code = data["code"]
    slice_expr = _slice_code_expr(params)
    if slice_expr:
        if "mts1" in data:
            load_code = f"{load_code}\nmts1, mts2 = mts1[:, {slice_expr[1:-1]}], mts2[:, {slice_expr[1:-1]}]"
        else:
            load_code = f"{load_code}\nx1, x2 = x1{slice_expr}, x2{slice_expr}"
    algo_id = algorithm["id"]
    if algo_id == "pw-dtw":
        body = (
            "from sktime.distances import dtw_alignment_path\n"
            "path, dist = dtw_alignment_path(x1, x2)\n"
            "print(f'DTW distance={dist:.4f}, path_len={len(path)}')"
        )
    elif algo_id == "pw-sbd":
        body = (
            "from sktime.distances import sbd_distance\n"
            "from sktime.dists_kernels import NCCKernel\n"
            "sbd = sbd_distance(x1, x2)\n"
            "ncc = NCCKernel.ncc_profile(x1, x2)\n"
            "print(f'SBD={sbd:.4f}, max_NCC={ncc.max():.4f}')"
        )
    elif algo_id == "pw-sax":
        w = int(float(params.get("word_size", 10)))
        a = int(float(params.get("alphabet_size", 5)))
        body = (
            "from sktime.distances import sax_distance\n"
            f"dist = sax_distance(x1, x2, word_size={w}, alphabet_size={a})\n"
            "print(f'SAX distance={dist:.4f}')"
        )
    elif algo_id == "pw-cort":
        body = (
            "import numpy as np\n"
            "from sktime.distances import cort_coefficient\n"
            "print('CORT:', cort_coefficient(x1, x2), 'Pearson:', np.corrcoef(x1, x2)[0, 1])"
        )
    elif algo_id == "pw-dcor":
        beta = float(params.get("beta", 1.0))
        body = (
            "from sktime.distances import dcor1_distance, dcor2_distance, pearson_correlation\n"
            f"print('Pearson:', pearson_correlation(x1, x2), 'dCOR1:', dcor1_distance(x1, x2), 'dCOR2:', dcor2_distance(x1, x2, beta={beta}))"
        )
    elif algo_id == "pw-granger":
        maxlag = int(float(params.get("maxlag", 4)))
        body = (
            "import pandas as pd\n"
            "from statsmodels.tsa.stattools import grangercausalitytests\n"
            "df = pd.DataFrame({'x1': x1, 'x2': x2})\n"
            f"grangercausalitytests(df[['x1', 'x2']], maxlag={maxlag})"
        )
    elif algo_id == "pw-kendall":
        body = (
            "from sktime.dists_kernels import ScipyKernel\n"
            "tau = ScipyKernel(metric='kendalltau')(x1.reshape(1, -1), x2.reshape(1, -1))[0][0]\n"
            "r = ScipyKernel(metric='pearson')(x1.reshape(1, -1), x2.reshape(1, -1))[0][0]\n"
            "print(f'Kendall tau={tau:.4f}, Pearson r={r:.4f}')"
        )
    elif algo_id == "pw-smoothing":
        w = int(float(params.get("window_length", 7)))
        body = (
            "import pandas as pd\n"
            "from sktime.distances import euclidean_distance\n"
            "from sktime.transformations.series.moving_average import MovingAverageTransformer\n"
            "d0 = euclidean_distance(x1.reshape(-1, 1), x2.reshape(-1, 1))\n"
            f"ma = MovingAverageTransformer(window_length={w}, mode='valid')\n"
            "s1 = ma.fit_transform(pd.Series(x1)).to_numpy().ravel()\n"
            "s2 = ma.fit_transform(pd.Series(x2)).to_numpy().ravel()\n"
            "d1 = euclidean_distance(s1.reshape(-1, 1), s2.reshape(-1, 1))\n"
            "print(f'Original={d0:.4f}, Smoothed={d1:.4f}')"
        )
    elif algo_id == "pw-vector":
        body = (
            "import numpy as np\n"
            "from sktime.distances import dot_distance\n"
            "print('Dot:', np.dot(x1, x2), 'dot_distance:', dot_distance(x1, x2))"
        )
    else:
        p_norm = int(float(params.get("p_norm", 2)))
        uts_metric = str(params.get("uts_metric") or "linear")
        body = (
            "from sktime.distances import smets_distance\n"
            f"print('SMETS:', smets_distance(mts1, mts2, p_norm={p_norm}, uts_metric={uts_metric!r}))"
        )
    return textwrap.dedent(f"{load_code}\n\n{body}\n")
