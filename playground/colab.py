"""Google Colab & Jupyter Studio helpers for LibraryTS Playground."""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def make_synthetic_series(
    length: int = 200,
    trend: float = 0.05,
    seasonal_amp: float = 2.0,
    seasonal_period: int = 24,
    noise: float = 0.3,
    anomaly_count: int = 5,
    level_shift: float = 0.0,
    seed: int = 42,
) -> tuple[pd.Series, np.ndarray]:
    """Generate a deterministic synthetic time series with optional anomalies.

    Parameters
    ----------
    length : int, default=200
        Number of time steps (clamped to >= 10).
    trend : float, default=0.05
        Linear slope per step.
    seasonal_amp : float, default=2.0
        Amplitude of the sinusoidal seasonal wave.
    seasonal_period : int, default=24
        Number of steps per seasonal cycle (clamped to >= 2).
    noise : float, default=0.3
        Standard deviation of additive Gaussian noise.
    anomaly_count : int, default=5
        Number of injected point anomalies (spikes/dips).
    level_shift : float, default=0.0
        Step shift added to the second half of the series.
    seed : int, default=42
        Random seed for ``np.random.default_rng``.

    Returns
    -------
    tuple[pd.Series, np.ndarray]
        ``(series, labels)`` where ``series`` is a float ``pd.Series`` with a
        ``RangeIndex`` and ``labels`` is a binary 1-D integer ``np.ndarray``
        marking injected point anomalies.
    """
    n = max(10, int(length))
    sp = max(2, int(seasonal_period))
    noise_std = max(0.0, float(noise))
    n_anom = max(0, min(int(anomaly_count), n // 3))
    rng = np.random.default_rng(int(seed))

    t = np.arange(n, dtype=float)
    base = 10.0
    seasonal = float(seasonal_amp) * np.sin(2.0 * np.pi * t / float(sp))
    eps = rng.normal(0.0, noise_std, size=n) if noise_std > 0.0 else np.zeros(n)
    values = base + float(trend) * t + seasonal + eps

    if float(level_shift) != 0.0:
        values[n // 2 :] += float(level_shift)

    labels = np.zeros(n, dtype=int)
    if n_anom > 0:
        margin = max(2, min(10, n // 10))
        candidates = (
            np.arange(margin, n - margin)
            if (n - 2 * margin) >= n_anom
            else np.arange(n)
        )
        anom_idx = np.sort(rng.choice(candidates, size=n_anom, replace=False))
        scale = max(noise_std, abs(float(seasonal_amp)) * 0.5, 1.0)
        signs = rng.choice(np.array([-1.0, 1.0]), size=n_anom)
        magnitudes = rng.uniform(5.0, 8.0, size=n_anom) * scale
        values[anom_idx] += signs * magnitudes
        labels[anom_idx] = 1

    series = pd.Series(
        values,
        index=pd.RangeIndex(start=0, stop=n, step=1),
        name="value",
        dtype=float,
    )
    return series, labels


def _wait_for_health(base_url: str, timeout: float = 15.0) -> None:
    """Poll ``/api/health`` until the background server responds with ok."""
    health_url = f"{base_url.rstrip('/')}/api/health"
    deadline = time.monotonic() + max(0.5, float(timeout))
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.0) as resp:
                if resp.status == 200:
                    payload = json.loads(resp.read().decode("utf-8"))
                    if payload.get("status") == "ok":
                        return
        except Exception as exc:
            last_err = exc
        time.sleep(0.1)
    raise RuntimeError(
        f"LibraryTS Playground server at {health_url} did not become healthy "
        f"within {timeout:.1f}s: {last_err}"
    )


def launch_studio(
    port: int = 8765,
    preset: str | None = None,
    mode: str = "window",
    height: int = 860,
    host: str = "127.0.0.1",
    timeout: float = 15.0,
    autorun: bool = True,
    *,
    task: str | None = None,
    dataset: str | None = None,
    algorithm: str | None = None,
    params: dict | None = None,
    preprocessors: list | None = None,
    eval_params: dict | None = None,
    context_window: int | None = None,
) -> str:
    """Start the LibraryTS Playground Studio server and open it in Colab or Jupyter.

    Idempotent: calling ``launch_studio`` repeatedly on the same port reuses
    the existing in-process background HTTP server. Optional ``task``,
    ``dataset``, ``algorithm``, ``params``, ``preprocessors``, and
    ``eval_params`` deep-link directly to an exact lecture case.
    """
    from server import start_background_server

    httpd, base_url = start_background_server(host=host, port=port)
    actual_port = int(httpd.server_address[1])
    _wait_for_health(base_url, timeout=timeout)

    query_params: dict[str, str] = {}
    if preset:
        query_params["preset"] = str(preset)
    if task:
        query_params["task"] = str(task)
    if dataset:
        query_params["dataset"] = str(dataset)
    if algorithm:
        query_params["algorithm"] = str(algorithm)
    merged_params = dict(params or {})
    if context_window is not None:
        merged_params["context_window"] = int(context_window)
    if merged_params:
        query_params["params"] = json.dumps(merged_params, separators=(",", ":"))
    if preprocessors:
        query_params["preprocessors"] = json.dumps(preprocessors, separators=(",", ":"))
    if eval_params:
        query_params["eval_params"] = json.dumps(eval_params, separators=(",", ":"))
    if not autorun:
        query_params["autorun"] = "0"
    elif any(k in query_params for k in ("task", "dataset", "algorithm")):
        query_params["autorun"] = "1"
    query = f"?{urllib.parse.urlencode(query_params)}" if query_params else ""
    rel_path = f"/{query}"
    full_url = f"{base_url}{rel_path}"

    colab_output = None
    try:
        from google.colab import output as colab_output  # type: ignore
    except ImportError:
        colab_output = None

    if colab_output is not None:
        if mode == "iframe":
            colab_output.serve_kernel_port_as_iframe(
                actual_port, path=rel_path, height=str(height)
            )
        else:
            try:
                colab_output.serve_kernel_port_as_window(
                    actual_port,
                    path=rel_path,
                    anchor_text="Open LibraryTS Studio ->",
                )
            except TypeError:
                colab_output.serve_kernel_port_as_window(actual_port, path=rel_path)
        return full_url

    displayed = False
    try:
        from IPython import get_ipython  # type: ignore
        from IPython.display import HTML, display  # type: ignore

        ip = get_ipython()
        if ip is not None and getattr(ip, "kernel", None) is not None:
            display(
                HTML(
                    f'<div style="padding:10px 14px;border-radius:10px;'
                    f'background:#fff7ed;border:1px solid #fdba74;font-family:system-ui,sans-serif;">'
                    f'<strong>LibraryTS Playground Studio</strong> is ready: '
                    f'<a href="{full_url}" target="_blank" rel="noopener noreferrer" '
                    f'style="color:#ea580c;font-weight:600;">{full_url}</a>'
                    f"</div>"
                )
            )
            displayed = True
    except Exception:
        displayed = False

    if not displayed:
        print(f"LibraryTS Playground Studio running at {full_url}")
    return full_url


# ---------------------------------------------------------------------------
# Interactive Colab Mini-Labs (Forecasting Arena & Anomaly Arena)
# ---------------------------------------------------------------------------


def _available_forecasting_preprocessors() -> list[str]:
    preprocessors = ["LogTransformer", "Detrender"]
    if importlib.util.find_spec("statsmodels") is not None:
        preprocessors.append("Deseasonalizer")
    return preprocessors


def _available_anomaly_preprocessors() -> list[str]:
    preprocessors = ["Detrender"]
    if importlib.util.find_spec("statsmodels") is not None:
        preprocessors.append("Deseasonalizer")
    return preprocessors


def _available_forecasting_models() -> list[str]:
    models = [
        "NaiveForecaster (seasonal)",
        "PolynomialTrendForecaster",
        "NaiveForecaster (drift)",
    ]
    if importlib.util.find_spec("statsmodels") is not None:
        models.append("ThetaForecaster")
    return models


def _available_anomaly_models() -> list[str]:
    models = ["ThresholdDetector", "SubPCA", "IForest"]
    if importlib.util.find_spec("pyod") is not None:
        models.append("ECOD")
    return models


def _load_forecasting_arena_series(
    dataset_name: str,
    synth_params: dict | None = None,
) -> tuple[pd.Series, str]:
    if dataset_name == "Synthetic":
        p = {
            "length": 180,
            "trend": 0.05,
            "seasonal_amp": 2.0,
            "seasonal_period": 12,
            "noise": 0.3,
            "anomaly_count": 0,
            "level_shift": 0.0,
            "seed": 42,
            **(synth_params or {}),
        }
        y, _ = make_synthetic_series(**p)
        code = (
            "from playground.colab import make_synthetic_series\n"
            f"y, _ = make_synthetic_series(length={p['length']}, trend={p['trend']}, "
            f"seasonal_amp={p['seasonal_amp']}, seasonal_period={p['seasonal_period']}, "
            f"noise={p['noise']}, anomaly_count={p['anomaly_count']}, "
            f"level_shift={p['level_shift']}, seed={p['seed']})"
        )
        return y, code

    from sktime.datasets import load_airline, load_lynx, load_shampoo_sales

    loaders = {
        "Airline": (load_airline, "load_airline"),
        "ShampooSales": (load_shampoo_sales, "load_shampoo_sales"),
        "Lynx": (load_lynx, "load_lynx"),
    }
    fn, fn_name = loaders.get(dataset_name, (load_airline, "load_airline"))
    y = pd.Series(fn()).dropna()
    return y, f"from sktime.datasets import {fn_name}\ny = {fn_name}().dropna()"


def _run_forecasting_arena_comparison(
    dataset_name: str = "Airline",
    preprocessors: list[str] | None = None,
    models: list[str] | None = None,
    horizon: int = 12,
    sp: int = 12,
    synth_params: dict | None = None,
) -> dict:
    """Run a multi-model forecasting comparison and generate clean sktime code."""
    from sktime.forecasting.naive import NaiveForecaster
    from sktime.forecasting.trend import PolynomialTrendForecaster
    from sktime.performance_metrics.forecasting import (
        mean_absolute_error,
        mean_absolute_percentage_error,
        mean_squared_error,
    )

    preprocessors = list(preprocessors or [])
    models = list(models or ["NaiveForecaster (seasonal)", "PolynomialTrendForecaster"])
    horizon = max(1, int(horizon))
    sp = max(1, int(sp))

    y, load_code = _load_forecasting_arena_series(dataset_name, synth_params=synth_params)
    if len(y) <= horizon + 2:
        horizon = max(1, len(y) // 4)
    y_train, y_test = y.iloc[:-horizon], y.iloc[-horizon:]

    pre_imports: list[str] = []
    pre_exprs: list[str] = []
    for pname in preprocessors:
        if pname == "LogTransformer":
            from sktime.transformations.series.boxcox import LogTransformer

            step = LogTransformer()
            pre_imports.append("from sktime.transformations.series.boxcox import LogTransformer")
            pre_exprs.append("LogTransformer()")
        elif pname == "Detrender":
            from sktime.transformations.series.detrend import Detrender

            step = Detrender()
            pre_imports.append("from sktime.transformations.series.detrend import Detrender")
            pre_exprs.append("Detrender()")
        elif pname == "Deseasonalizer" and importlib.util.find_spec("statsmodels") is not None:
            from sktime.transformations.series.detrend import Deseasonalizer

            step = Deseasonalizer(sp=sp)
            pre_imports.append("from sktime.transformations.series.detrend import Deseasonalizer")
            pre_exprs.append(f"Deseasonalizer(sp={sp})")
        else:
            continue
        y_train = step.fit_transform(y_train)
        y_test = step.transform(y_test)

    fh = list(range(1, len(y_test) + 1))
    predictions: dict[str, pd.Series] = {}
    metrics_rows: list[dict] = []
    model_imports: list[str] = []
    model_defs: list[str] = []

    for mname in models:
        if mname == "NaiveForecaster (seasonal)":
            est = NaiveForecaster(strategy="last", sp=min(sp, max(1, len(y_train))))
            model_imports.append("from sktime.forecasting.naive import NaiveForecaster")
            model_defs.append(f'    "Naive (seasonal)": NaiveForecaster(strategy="last", sp={sp}),')
        elif mname == "NaiveForecaster (drift)":
            est = NaiveForecaster(strategy="drift")
            model_imports.append("from sktime.forecasting.naive import NaiveForecaster")
            model_defs.append('    "Naive (drift)": NaiveForecaster(strategy="drift"),')
        elif mname == "PolynomialTrendForecaster":
            est = PolynomialTrendForecaster(degree=2)
            model_imports.append("from sktime.forecasting.trend import PolynomialTrendForecaster")
            model_defs.append('    "PolynomialTrend(deg=2)": PolynomialTrendForecaster(degree=2),')
        elif mname == "ThetaForecaster" and importlib.util.find_spec("statsmodels") is not None:
            from sktime.forecasting.theta import ThetaForecaster

            est = ThetaForecaster(sp=min(sp, max(1, len(y_train))))
            model_imports.append("from sktime.forecasting.theta import ThetaForecaster")
            model_defs.append(f'    "ThetaForecaster": ThetaForecaster(sp={sp}),')
        else:
            continue
        est.fit(y_train)
        y_pred = est.predict(fh=fh)
        y_pred.index = y_test.index
        predictions[mname] = y_pred
        metrics_rows.append(
            {
                "model": mname,
                "MAE": float(mean_absolute_error(y_test, y_pred)),
                "RMSE": float(mean_squared_error(y_test, y_pred) ** 0.5),
                "MAPE": float(mean_absolute_percentage_error(y_test, y_pred)),
            }
        )

    dedup_imports = list(
        dict.fromkeys(
            [
                *pre_imports,
                *model_imports,
                "from sktime.performance_metrics.forecasting import mean_absolute_error, mean_squared_error",
            ]
        )
    )
    code_lines = [
        load_code,
        *dedup_imports,
        "",
        f"horizon = {horizon}",
        "y_train, y_test = y.iloc[:-horizon], y.iloc[-horizon:]",
    ]
    if pre_exprs:
        code_lines.extend(
            [
                f"for step in [{', '.join(pre_exprs)}]:",
                "    y_train = step.fit_transform(y_train)",
                "    y_test = step.transform(y_test)",
            ]
        )
    code_lines.extend(
        [
            "models = {",
            *model_defs,
            "}",
            "fh = list(range(1, len(y_test) + 1))",
            "for name, est in models.items():",
            "    y_pred = est.fit(y_train).predict(fh=fh)",
            "    y_pred.index = y_test.index",
            '    print(f"{name:24s} MAE={mean_absolute_error(y_test, y_pred):.3f}  RMSE={mean_squared_error(y_test, y_pred)**0.5:.3f}")',
        ]
    )
    return {
        "y_train": y_train,
        "y_test": y_test,
        "predictions": predictions,
        "metrics": metrics_rows,
        "code": "\n".join(code_lines) + "\n",
    }


def _load_anomaly_arena_series(
    dataset_name: str,
    synth_params: dict | None = None,
) -> tuple[pd.Series, np.ndarray, str]:
    if dataset_name == "Synthetic":
        p = {
            "length": 240,
            "trend": 0.03,
            "seasonal_amp": 2.0,
            "seasonal_period": 24,
            "noise": 0.3,
            "anomaly_count": 6,
            "level_shift": 0.0,
            "seed": 42,
            **(synth_params or {}),
        }
        raw, y_true = make_synthetic_series(**p)
        code = (
            "from playground.colab import make_synthetic_series\n"
            f"raw, y_true = make_synthetic_series(length={p['length']}, trend={p['trend']}, "
            f"seasonal_amp={p['seasonal_amp']}, seasonal_period={p['seasonal_period']}, "
            f"noise={p['noise']}, anomaly_count={p['anomaly_count']}, "
            f"level_shift={p['level_shift']}, seed={p['seed']})"
        )
        return raw, y_true, code

    from catalog import REPO_ROOT

    paths = {
        "Yahoo Anomaly": "sktime/datasets/data/yahoo/yahoo.csv",
        "MIT-BIH ECG Anomaly": "sktime/datasets/data/mitdb/mitdb.csv",
    }
    rel_path = paths.get(dataset_name, "sktime/datasets/data/yahoo/yahoo.csv")
    frame = pd.read_csv(REPO_ROOT / rel_path)
    raw = frame["data"].astype(float).reset_index(drop=True)
    y_true = frame["label"].astype(int).to_numpy()
    code = (
        "import pandas as pd\n"
        f'frame = pd.read_csv("{rel_path}")\n'
        'raw = frame["data"].astype(float)\n'
        'y_true = frame["label"].astype(int).to_numpy()'
    )
    return raw, y_true, code


def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Detected": int(y_pred.sum()),
    }


def _run_anomaly_arena_comparison(
    dataset_name: str = "Synthetic",
    preprocessors: list[str] | None = None,
    models: list[str] | None = None,
    threshold: float = 2.5,
    window: int = 24,
    synth_params: dict | None = None,
) -> dict:
    """Run a multi-detector anomaly comparison and generate clean sktime code."""
    from runners import _extract_sparse_ilocs, predict_anomaly_with_score_fallback
    from sktime.detection.naive import ThresholdDetector

    preprocessors = list(preprocessors or [])
    models = list(models or ["ThresholdDetector", "SubPCA"])
    threshold = float(threshold)
    window = max(2, int(window))

    raw, y_true, load_code = _load_anomaly_arena_series(
        dataset_name, synth_params=synth_params
    )

    pre_imports: list[str] = []
    pre_exprs: list[str] = []
    for pname in preprocessors:
        if pname == "Detrender":
            from sktime.transformations.series.detrend import Detrender

            step = Detrender()
            pre_imports.append("from sktime.transformations.series.detrend import Detrender")
            pre_exprs.append("Detrender()")
        elif pname == "Deseasonalizer" and importlib.util.find_spec("statsmodels") is not None:
            from sktime.transformations.series.detrend import Deseasonalizer

            step = Deseasonalizer(sp=window)
            pre_imports.append("from sktime.transformations.series.detrend import Deseasonalizer")
            pre_exprs.append(f"Deseasonalizer(sp={window})")
        else:
            continue
        raw = pd.Series(step.fit_transform(raw)).reset_index(drop=True)

    detections: dict[str, np.ndarray] = {}
    metrics_rows: list[dict] = []
    model_imports: list[str] = ["import numpy as np"]
    model_snippets: list[str] = []

    for mname in models:
        y_pred = np.zeros(len(raw), dtype=int)
        if mname == "ThresholdDetector":
            baseline = raw.rolling(window, center=True, min_periods=1).median()
            residual = raw - baseline
            zscore = (residual - residual.mean()) / (residual.std(ddof=0) or 1.0)
            det = ThresholdDetector(upper=threshold, lower=-threshold, mode="points")
            sparse = det.fit_predict(zscore.to_frame("data"))
            idx = _extract_sparse_ilocs(sparse)
            y_pred[idx[(idx >= 0) & (idx < len(raw))]] = 1
            model_imports.append("from sktime.detection.naive import ThresholdDetector")
            model_snippets.append(
                f"baseline = raw.rolling({window}, center=True, min_periods=1).median()\n"
                "zscore = (raw - baseline) / ((raw - baseline).std(ddof=0) or 1.0)\n"
                f'thr_det = ThresholdDetector(upper={threshold}, lower=-{threshold}, mode="points")\n'
                'thr_out = thr_det.fit_predict(zscore.to_frame("data"))'
            )
        elif mname == "SubPCA":
            from sktime.detection.sub_pca import SubPCA

            det = SubPCA()
            sparse, _scores = predict_anomaly_with_score_fallback(det, raw, fitted=False)
            arr = np.asarray(sparse).ravel()
            idx = np.where(arr != 0)[0] if arr.size == len(raw) else _extract_sparse_ilocs(sparse)
            y_pred[idx[(idx >= 0) & (idx < len(raw))]] = 1
            model_imports.append("from sktime.detection.sub_pca import SubPCA")
            model_snippets.append('subpca_scores = SubPCA().fit(raw.to_frame("data")).transform_scores(raw.to_frame("data"))')
        elif mname == "IForest":
            from sktime.detection.iforest import IForest

            det = IForest()
            sparse, _scores = predict_anomaly_with_score_fallback(det, raw, fitted=False)
            arr = np.asarray(sparse).ravel()
            idx = np.where(arr != 0)[0] if arr.size == len(raw) else _extract_sparse_ilocs(sparse)
            y_pred[idx[(idx >= 0) & (idx < len(raw))]] = 1
            model_imports.append("from sktime.detection.iforest import IForest")
            model_snippets.append('iforest_scores = IForest().fit(raw.to_frame("data")).transform_scores(raw.to_frame("data"))')
        elif mname == "ECOD" and importlib.util.find_spec("pyod") is not None:
            from sktime.detection.ecod import ECOD

            det = ECOD()
            sparse, _scores = predict_anomaly_with_score_fallback(det, raw, fitted=False)
            arr = np.asarray(sparse).ravel()
            idx = np.where(arr != 0)[0] if arr.size == len(raw) else _extract_sparse_ilocs(sparse)
            y_pred[idx[(idx >= 0) & (idx < len(raw))]] = 1
            model_imports.append("from sktime.detection.ecod import ECOD")
            model_snippets.append('ecod_out = ECOD().fit_predict(raw.to_frame("data"))')
        else:
            continue

        detections[mname] = y_pred
        metrics_rows.append({"model": mname, **_binary_metrics(y_true, y_pred)})

    dedup_imports = list(dict.fromkeys([*model_imports, *pre_imports]))
    code_lines = [load_code, *dedup_imports, ""]
    if pre_exprs:
        code_lines.extend(
            [
                f"for step in [{', '.join(pre_exprs)}]:",
                "    raw = step.fit_transform(raw)",
            ]
        )
    code_lines.extend(model_snippets)
    return {
        "raw": raw,
        "y_true": y_true,
        "detections": detections,
        "metrics": metrics_rows,
        "code": "\n".join(code_lines) + "\n",
    }


def forecasting_arena():
    """Interactive ipywidgets Forecasting Arena (falls back cleanly if absent)."""
    try:
        import ipywidgets as widgets  # type: ignore
        import matplotlib.pyplot as plt
        from IPython.display import clear_output, display  # type: ignore
    except ImportError:
        result = _run_forecasting_arena_comparison()
        print(
            "ipywidgets is not installed — showing static Forecasting Arena summary.\n"
            "Install interactive controls with: pip install ipywidgets matplotlib\n"
        )
        for row in result["metrics"]:
            print(
                f"  {row['model']:28s}  MAE={row['MAE']:.3f}  "
                f"RMSE={row['RMSE']:.3f}  MAPE={row['MAPE']:.3f}"
            )
        print("\nGenerated sktime code:\n")
        print(result["code"])
        return result

    dataset_dd = widgets.Dropdown(
        options=["Airline", "ShampooSales", "Lynx", "Synthetic"],
        value="Airline",
        description="Dataset:",
    )
    horizon_sl = widgets.IntSlider(value=12, min=4, max=36, description="Horizon:")
    sp_sl = widgets.IntSlider(value=12, min=2, max=24, description="Season sp:")
    trend_sl = widgets.FloatSlider(value=0.05, min=-0.2, max=0.3, step=0.01, description="Trend:")
    noise_sl = widgets.FloatSlider(value=0.3, min=0.0, max=2.0, step=0.1, description="Noise:")
    avail_pre = _available_forecasting_preprocessors()
    pre_select = widgets.SelectMultiple(
        options=avail_pre,
        value=(),
        description="Preprocess:",
        rows=min(3, len(avail_pre)),
    )
    avail_models = _available_forecasting_models()
    model_select = widgets.SelectMultiple(
        options=avail_models,
        value=tuple(avail_models[:2]),
        description="Models:",
        rows=min(4, len(avail_models)),
    )
    plot_out = widgets.Output()
    code_box = widgets.Textarea(
        description="Code:",
        layout=widgets.Layout(width="100%", height="210px"),
    )

    def _render(_change=None):
        selected_models = list(model_select.value) or [avail_models[0]]
        res = _run_forecasting_arena_comparison(
            dataset_name=dataset_dd.value,
            preprocessors=list(pre_select.value),
            models=selected_models,
            horizon=horizon_sl.value,
            sp=sp_sl.value,
            synth_params={
                "trend": trend_sl.value,
                "noise": noise_sl.value,
                "seasonal_period": sp_sl.value,
            },
        )
        code_box.value = res["code"]
        with plot_out:
            clear_output(wait=True)
            fig, ax = plt.subplots(figsize=(9, 3.6))
            y_train = res["y_train"]
            y_test = res["y_test"]
            x_train = np.arange(len(y_train))
            x_test = np.arange(len(y_train), len(y_train) + len(y_test))
            ax.plot(x_train, y_train.to_numpy(dtype=float), color="#475569", label="Train")
            ax.plot(x_test, y_test.to_numpy(dtype=float), color="#111827", lw=2, label="Actual (test)")
            palette = ["#ea580c", "#2563eb", "#16a34a", "#9333ea"]
            for idx, (mname, y_pred) in enumerate(res["predictions"].items()):
                ax.plot(
                    x_test,
                    y_pred.to_numpy(dtype=float),
                    "--",
                    lw=2,
                    color=palette[idx % len(palette)],
                    label=mname,
                )
            ax.set_title(f"Forecasting Arena — {dataset_dd.value}")
            ax.legend(loc="best", frameon=False)
            ax.grid(alpha=0.25)
            plt.tight_layout()
            plt.show()
            for row in res["metrics"]:
                print(
                    f"{row['model']:28s} | MAE={row['MAE']:.3f} | "
                    f"RMSE={row['RMSE']:.3f} | MAPE={row['MAPE']:.3f}"
                )

    for ctrl in (dataset_dd, horizon_sl, sp_sl, trend_sl, noise_sl, pre_select, model_select):
        ctrl.observe(_render, names="value")

    controls = widgets.VBox(
        [
            widgets.HBox([dataset_dd, horizon_sl, sp_sl]),
            widgets.HBox([trend_sl, noise_sl]),
            widgets.HBox([pre_select, model_select]),
        ]
    )
    ui = widgets.VBox([controls, plot_out, code_box])
    _render()
    display(ui)
    return ui


def anomaly_arena():
    """Interactive ipywidgets Anomaly Detection Arena (falls back cleanly if absent)."""
    try:
        import ipywidgets as widgets  # type: ignore
        import matplotlib.pyplot as plt
        from IPython.display import clear_output, display  # type: ignore
    except ImportError:
        result = _run_anomaly_arena_comparison()
        print(
            "ipywidgets is not installed — showing static Anomaly Arena summary.\n"
            "Install interactive controls with: pip install ipywidgets matplotlib\n"
        )
        for row in result["metrics"]:
            print(
                f"  {row['model']:22s}  Precision={row['Precision']:.3f}  "
                f"Recall={row['Recall']:.3f}  F1={row['F1']:.3f}  Detected={row['Detected']}"
            )
        print("\nGenerated sktime code:\n")
        print(result["code"])
        return result

    dataset_dd = widgets.Dropdown(
        options=["Synthetic", "Yahoo Anomaly", "MIT-BIH ECG Anomaly"],
        value="Synthetic",
        description="Dataset:",
    )
    thr_sl = widgets.FloatSlider(value=2.5, min=1.0, max=5.0, step=0.1, description="Threshold:")
    win_sl = widgets.IntSlider(value=24, min=6, max=64, description="Window:")
    anom_sl = widgets.IntSlider(value=6, min=1, max=20, description="Anomalies:")
    shift_sl = widgets.FloatSlider(value=0.0, min=-5.0, max=5.0, step=0.5, description="Level shift:")
    avail_pre = _available_anomaly_preprocessors()
    pre_select = widgets.SelectMultiple(
        options=avail_pre,
        value=(),
        description="Preprocess:",
        rows=min(2, len(avail_pre)),
    )
    avail_models = _available_anomaly_models()
    model_select = widgets.SelectMultiple(
        options=avail_models,
        value=tuple(avail_models[:2]),
        description="Detectors:",
        rows=min(4, len(avail_models)),
    )
    plot_out = widgets.Output()
    code_box = widgets.Textarea(
        description="Code:",
        layout=widgets.Layout(width="100%", height="210px"),
    )

    def _render(_change=None):
        selected_models = list(model_select.value) or [avail_models[0]]
        res = _run_anomaly_arena_comparison(
            dataset_name=dataset_dd.value,
            preprocessors=list(pre_select.value),
            models=selected_models,
            threshold=thr_sl.value,
            window=win_sl.value,
            synth_params={
                "anomaly_count": anom_sl.value,
                "level_shift": shift_sl.value,
            },
        )
        code_box.value = res["code"]
        with plot_out:
            clear_output(wait=True)
            fig, ax = plt.subplots(figsize=(9, 3.6))
            raw = res["raw"].to_numpy(dtype=float)
            y_true = res["y_true"]
            x = np.arange(len(raw))
            ax.plot(x, raw, color="#334155", lw=1.2, label="Signal")
            gt_idx = np.where(y_true == 1)[0]
            if len(gt_idx):
                ax.scatter(gt_idx, raw[gt_idx], color="#dc2626", s=50, zorder=4, label="Ground truth")
            markers = ["o", "s", "^", "D"]
            palette = ["#ea580c", "#2563eb", "#16a34a", "#9333ea"]
            for idx, (mname, y_pred) in enumerate(res["detections"].items()):
                p_idx = np.where(y_pred == 1)[0]
                if len(p_idx):
                    ax.scatter(
                        p_idx,
                        raw[p_idx],
                        facecolors="none",
                        edgecolors=palette[idx % len(palette)],
                        marker=markers[idx % len(markers)],
                        s=85 + idx * 20,
                        linewidths=1.8,
                        zorder=5,
                        label=mname,
                    )
            ax.set_title(f"Anomaly Detection Arena — {dataset_dd.value}")
            ax.legend(loc="best", frameon=False)
            ax.grid(alpha=0.25)
            plt.tight_layout()
            plt.show()
            for row in res["metrics"]:
                print(
                    f"{row['model']:22s} | Precision={row['Precision']:.3f} | "
                    f"Recall={row['Recall']:.3f} | F1={row['F1']:.3f} | Detected={row['Detected']}"
                )

    for ctrl in (dataset_dd, thr_sl, win_sl, anom_sl, shift_sl, pre_select, model_select):
        ctrl.observe(_render, names="value")

    controls = widgets.VBox(
        [
            widgets.HBox([dataset_dd, thr_sl, win_sl]),
            widgets.HBox([anom_sl, shift_sl]),
            widgets.HBox([pre_select, model_select]),
        ]
    )
    ui = widgets.VBox([controls, plot_out, code_box])
    _render()
    display(ui)
    return ui
