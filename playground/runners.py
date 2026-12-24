"""Experiment runners for the LibraryTS Playground."""

from __future__ import annotations

import io
import json
import math
import numpy as np
import textwrap
import time
import traceback
import uuid
from collections import OrderedDict
from contextlib import redirect_stdout
from catalog import (
    REPO_ROOT,
    curated_param_error,
    get_dataset,
    get_enabled_algorithm,
    get_enabled_preprocessor,
    import_estimator_class,
    public_dataset_entry,
    split_params,
)
from metrics import MetricError, compute_metric, resolve_metrics


MAX_RUNS = 64
RUNS: OrderedDict[str, dict] = OrderedDict()


def store_run(run_id: str, result: dict) -> dict:
    """Persist a run result in the bounded LRU RUNS cache."""
    if not run_id:
        return result
    if run_id in RUNS:
        RUNS.move_to_end(run_id)
    RUNS[run_id] = result
    while len(RUNS) > MAX_RUNS:
        RUNS.popitem(last=False)
    return result


class PlaygroundError(Exception):
    """Structured user-facing runtime error."""


def run_experiment(spec: dict) -> dict:
    """Validate and run an experiment spec."""
    started = time.perf_counter()
    spec = _normalize_spec(spec)
    algorithm = get_enabled_algorithm(spec["algorithm_id"])
    dataset = get_dataset(spec["dataset_id"])
    chain = _resolve_preprocessor_chain(spec)

    if algorithm is None or not algorithm.get("enabled"):
        raise PlaygroundError(f"Algorithm is not enabled: {spec['algorithm_id']}")
    if dataset is None or not dataset.get("enabled"):
        raise PlaygroundError(f"Dataset is not enabled: {spec['dataset_id']}")
    # Backward compatibility: old deep links/scripts that invoked a segmentation
    # detector + segmentation dataset under task="anomaly_detection".
    if (
        spec["task"] == "anomaly_detection"
        and algorithm.get("task") == "segmentation"
        and dataset.get("task") == "segmentation"
    ):
        spec = {**spec, "task": "segmentation", "algorithm_id": algorithm["id"]}
    for step in chain:
        compat = step["entry"].get("compatible_tasks")
        if compat and spec["task"] not in compat and "all" not in compat:
            raise PlaygroundError(
                f"Preprocessor `{step['entry']['name']}` is not compatible with task "
                f"`{spec['task']}`. Compatible tasks: {', '.join(compat)}."
            )
    if algorithm["task"] != spec["task"] or dataset["task"] != spec["task"]:
        raise PlaygroundError("Selected task, algorithm, and dataset are incompatible.")

    bad_params = curated_param_error(algorithm, spec["params"])
    if bad_params:
        raise PlaygroundError(bad_params)

    preprocessor = chain[0]["entry"] if chain else get_enabled_preprocessor("none")
    log = [
        f"Selected task: {spec['task']}",
        f"Selected dataset: {dataset['name']}",
        f"Selected preprocessor: {_chain_label(chain)}",
        f"Selected algorithm: {algorithm['name']}",
    ]
    try:
        with io.StringIO() as buffer, redirect_stdout(buffer):
            curated = algorithm.get("curated", False)
            if spec["task"] == "forecasting":
                result = (
                    _run_forecasting(spec, dataset, chain, log)
                    if curated
                    else _run_forecasting_generic(spec, dataset, algorithm, chain, log)
                )
            elif spec["task"] == "classification":
                result = (
                    _run_classification(spec, dataset, chain, log)
                    if curated
                    else _run_classification_generic(spec, dataset, algorithm, chain, log)
                )
            elif spec["task"] == "regression":
                result = (
                    _run_regression(spec, dataset, chain, log)
                    if curated
                    else _run_regression_generic(spec, dataset, algorithm, chain, log)
                )
            elif spec["task"] == "clustering":
                result = (
                    _run_clustering(spec, dataset, chain, log)
                    if curated
                    else _run_clustering_generic(spec, dataset, algorithm, chain, log)
                )
            elif spec["task"] == "anomaly_detection":
                result = (
                    _run_anomaly(spec, dataset, chain, log)
                    if curated
                    else _run_anomaly_generic(spec, dataset, algorithm, chain, log)
                )
            elif spec["task"] == "segmentation":
                result = _run_segmentation(spec, dataset, algorithm, chain, log)
            elif spec["task"] == "causal":
                from domain_runners import run_causal

                result = run_causal(spec, dataset, algorithm, log)
            elif spec["task"] == "transformation":
                from course_runners import run_transformation

                result = run_transformation(spec, dataset, algorithm, log)
            elif spec["task"] == "pairwise_distance":
                from course_runners import run_pairwise_distance

                result = run_pairwise_distance(spec, dataset, algorithm, log)
            else:
                raise PlaygroundError(f"Unknown task: {spec['task']}")
            captured = buffer.getvalue().strip()
            if captured:
                log.append(captured)
    except PlaygroundError:
        raise
    except MetricError as exc:
        raise PlaygroundError(str(exc)) from exc
    except Exception as exc:
        raise PlaygroundError(_dependency_or_trace_error(exc)) from exc

    context = result.pop("_metric_context", {})
    _apply_requested_metrics(result, spec, context)

    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    run_id = uuid.uuid4().hex[:12]
    result.update(
        {
            "run_id": run_id,
            "spec": spec,
            "task": spec["task"],
            "dataset": public_dataset_entry(dataset),
            "algorithm": algorithm,
            "preprocessor": preprocessor,
            "preprocessors": [step["entry"] for step in chain],
            "duration_ms": elapsed_ms,
            "log": log + [f"Finished in {elapsed_ms} ms"],
        }
    )
    result["code"] = generate_script(result)
    result["report"] = generate_report(result)
    store_run(run_id, result)
    return result


def _chain_label(chain: list[dict]) -> str:
    if not chain:
        return "Identity / none"
    return " -> ".join(step["entry"]["name"] for step in chain)


def _apply_requested_metrics(result: dict, spec: dict, context: dict) -> None:
    """Compute extra registry metrics requested via spec["metrics"]."""
    metric_ids = spec.get("metrics") or []
    if not metric_ids:
        return
    try:
        entries = resolve_metrics(metric_ids, spec["task"])
        existing = {
            str(k).lower().replace("_", "-"): v
            for k, v in (result.get("metrics") or {}).items()
        }
        for entry in entries:
            key = entry["name"].lower().replace("_", "-")
            if key in existing:
                continue  # domain runner already computed it (e.g. rolling aggregates)
            result["metrics"][entry["name"]] = compute_metric(entry, spec["task"], context)
    except MetricError as exc:
        raise PlaygroundError(str(exc)) from exc


def _normalize_spec(spec: dict) -> dict:
    task = spec.get("task") or "forecasting"
    defaults = {
        "forecasting": ("airline", "naive-seasonal-last"),
        "classification": ("unit-test", "summary-random-forest"),
        "regression": ("covid-3month", "summary-random-forest-regressor"),
        "clustering": ("unit-test-cl", "ts-kmeans"),
        "anomaly_detection": ("yahoo", "threshold-detector"),
        "segmentation": ("lec5-square-trend", "registered-segmentation-MLEBinSeg"),
        "causal": ("causal-sachs", "causal-notears"),
        "transformation": ("tx-airline-60", "tx-minmax"),
        "pairwise_distance": ("pw-dtw-shift", "pw-dtw"),
    }
    dataset_id, algorithm_id = defaults.get(task, defaults["forecasting"])
    steps = _normalize_preprocessor_steps(spec)
    preprocessor_id = spec.get("preprocessor_id") or (steps[0]["id"] if steps else "none")
    normalized = {
        "task": task,
        "dataset_id": spec.get("dataset_id") or dataset_id,
        "algorithm_id": spec.get("algorithm_id") or algorithm_id,
        "preprocessor_id": preprocessor_id,
        "preprocessors": steps,
        "params": spec.get("params") or {},
        "preprocessor_params": spec.get("preprocessor_params") or {},
    }
    if spec.get("metrics"):
        normalized["metrics"] = list(spec["metrics"])
    return normalized


def _normalize_preprocessor_steps(spec: dict) -> list[dict]:
    """Normalize the preprocessing config to a list of {"id", "params"} steps.

    Accepts the new `preprocessors` list (entries as ids or objects) and the
    legacy single `preprocessor_id` + `preprocessor_params` pair.
    """
    raw = spec.get("preprocessors")
    if raw:
        steps = []
        for step in raw:
            if isinstance(step, str):
                steps.append({"id": step, "params": {}})
            else:
                steps.append({"id": step.get("id"), "params": step.get("params") or {}})
        return steps
    pid = spec.get("preprocessor_id")
    if pid and pid != "none":
        return [{"id": pid, "params": spec.get("preprocessor_params") or {}}]
    return []


def _resolve_preprocessor_chain(spec: dict) -> list[dict]:
    """Resolve normalized preprocessor steps to catalog entries.

    Returns a list of {"entry": <catalog entry>, "params": {...}} in order.
    """
    chain = []
    for step in spec.get("preprocessors") or []:
        entry = get_enabled_preprocessor(step.get("id"))
        if entry is None or not entry.get("enabled"):
            raise PlaygroundError(f"Preprocessor is not enabled: {step.get('id')}")
        if not entry.get("module"):
            continue  # the "none" identity entry
        chain.append({"entry": entry, "params": step.get("params") or {}})
    return chain


def _naive_benchmark(y_train, horizon: int, sp: int = 1):
    """Seasonal-naive benchmark predictions (tiles the train tail)."""
    tail = np.asarray(y_train, dtype=float)[-max(1, int(sp)):]
    reps = int(np.ceil(horizon / len(tail))) if len(tail) else 1
    return np.tile(tail, max(1, reps))[:horizon]


def _forecasting_context(y_train, y_test, y_pred, sp: int = 1) -> dict:
    return {
        "values": np.asarray(y_test, dtype=float),
        "predictions": np.asarray(y_pred, dtype=float),
        "y_train": np.asarray(y_train, dtype=float),
        "y_pred_benchmark": _naive_benchmark(y_train, len(y_test), sp),
    }


def _parse_optional_int(value, name: str) -> int | None:
    if value in (None, ""):
        return None
    if isinstance(value, bool):
        raise PlaygroundError(f"`{name}` must be an integer, got boolean {value!r}.")
    try:
        fval = float(value)
    except (TypeError, ValueError) as exc:
        raise PlaygroundError(f"`{name}` must be an integer, got {value!r}.") from exc
    if not math.isfinite(fval) or int(fval) != fval:
        raise PlaygroundError(f"`{name}` must be an integer, got {value!r}.")
    return int(fval)


def _parse_optional_fraction(value, name: str, *, allow_one: bool = False) -> float | None:
    if value in (None, ""):
        return None
    try:
        fval = float(value)
    except (TypeError, ValueError) as exc:
        raise PlaygroundError(f"`{name}` must be a float in (0, 1), got {value!r}.") from exc
    upper_ok = fval <= 1.0 if allow_one else fval < 1.0
    if not (math.isfinite(fval) and 0.0 < fval and upper_ok):
        bound = "(0, 1]" if allow_one else "(0, 1)"
        raise PlaygroundError(f"`{name}` must be in {bound}, got {fval!r}.")
    return fval


def _parse_slice_bounds(params: dict | None) -> tuple[int | None, int | None]:
    params = params or {}
    return (
        _parse_optional_int(params.get("slice_start"), "slice_start"),
        _parse_optional_int(params.get("slice_end"), "slice_end"),
    )


def _slice_code_expr(params: dict | None) -> str | None:
    s, e = _parse_slice_bounds(params)
    if s is None and e is None:
        return None
    left = "" if s is None else str(s)
    right = "" if e is None else str(e)
    return f"[{left}:{right}]"


def _apply_series_slice(
    series,
    params: dict | None,
    log: list[str],
    *,
    min_len: int = 3,
    labels=None,
    reset_index: bool = False,
):
    """Apply optional Python iloc[slice_start:slice_end] to a series/DataFrame (+ optional labels)."""
    orig_n = int(len(series))
    s, e = _parse_slice_bounds(params)
    if s is None and e is None:
        return series, labels, {"original_length": orig_n, "sliced_length": orig_n}
    sliced = series.iloc[s:e] if hasattr(series, "iloc") else series[s:e]
    sliced_labels = labels[s:e] if labels is not None else None
    new_n = int(len(sliced))
    if new_n < min_len:
        raise PlaygroundError(
            f"Data slice [{'' if s is None else s}:{'' if e is None else e}] "
            f"leaves only {new_n} row(s) out of {orig_n} (minimum required: {min_len})."
        )
    if reset_index and hasattr(sliced, "reset_index"):
        sliced = sliced.reset_index(drop=True)
    log.append(
        f"Sliced series [{'' if s is None else s}:{'' if e is None else e}]: "
        f"{orig_n} -> {new_n} rows"
    )
    meta = {
        "original_length": orig_n,
        "sliced_length": new_n,
        "slice": [s, e],
    }
    return sliced, sliced_labels, meta


def _split_forecast_series(y, eval_params: dict, log: list[str]):
    """Split a forecasting series into (y_train, y_test, horizon, split_meta).

    Supports ``test_start_fraction``/``test_end_fraction``, ``test_fraction``,
    ``train_fraction``, or classic fixed ``horizon`` in all forecasting modes.
    """
    n = int(len(y))
    if n < 3:
        raise PlaygroundError("Forecasting dataset needs at least 3 numeric rows.")

    tsf = _parse_optional_fraction(eval_params.get("test_start_fraction"), "test_start_fraction")
    tef = _parse_optional_fraction(eval_params.get("test_end_fraction"), "test_end_fraction", allow_one=True)
    tf = _parse_optional_fraction(eval_params.get("test_fraction"), "test_fraction")
    trf = _parse_optional_fraction(eval_params.get("train_fraction"), "train_fraction")

    if tsf is not None:
        end_frac = tef if tef is not None else 1.0
        if end_frac <= tsf:
            raise PlaygroundError(
                f"test_end_fraction ({end_frac}) must be greater than test_start_fraction ({tsf})."
            )
        test_start = max(2, min(n - 1, int(round(n * tsf))))
        test_end = max(test_start + 1, min(n, int(round(n * end_frac))))
        train_end = (
            max(2, min(test_start, int(round(n * trf))))
            if trf is not None
            else test_start
        )
        y_train = y.iloc[:train_end]
        y_test = y.iloc[test_start:test_end]
        split_label = f"train[:{train_end}] / test[{test_start}:{test_end}]"
        log.append(
            f"Forecasting region split: train={len(y_train)} ([:{train_end}]), "
            f"test={len(y_test)} ([{test_start}:{test_end}])"
        )
    elif tf is not None:
        test_len = max(1, min(n - 2, int(round(n * tf))))
        test_start = n - test_len
        train_end = (
            max(2, min(test_start, int(round(n * trf))))
            if trf is not None
            else test_start
        )
        y_train = y.iloc[:train_end]
        y_test = y.iloc[test_start:]
        split_label = f"test_fraction={tf:g} ({len(y_train)}/{len(y_test)})"
        log.append(
            f"Forecasting fraction split (test_fraction={tf:g}): "
            f"train={len(y_train)}, test={len(y_test)}"
        )
    elif trf is not None:
        train_end = max(2, min(n - 1, int(round(n * trf))))
        y_train = y.iloc[:train_end]
        y_test = y.iloc[train_end:]
        split_label = f"train_fraction={trf:g} ({len(y_train)}/{len(y_test)})"
        log.append(
            f"Forecasting fraction split (train_fraction={trf:g}): "
            f"train={len(y_train)}, test={len(y_test)}"
        )
    else:
        horizon = max(1, int(eval_params.get("horizon") or 12))
        if n <= horizon + 1:
            horizon = max(1, min(6, n // 4)) if n >= 8 else max(1, n // 4)
            log.append(f"Adjusted horizon to {horizon} for short series (n={n})")
        y_train = y.iloc[:-horizon]
        y_test = y.iloc[-horizon:]
        split_label = f"horizon={len(y_test)} ({len(y_train)}/{len(y_test)})"

    meta = {
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "horizon": int(len(y_test)),
        "split_label": split_label,
    }
    return y_train, y_test, int(len(y_test)), meta


def _slice_panel_time(X, s: int | None, e: int | None, log: list[str]):
    """Slice each time series in a panel (nested DataFrame or numpy3D) along the time axis."""
    if s is None and e is None:
        return X
    import pandas as pd

    if isinstance(X, pd.DataFrame):
        out = {}
        for col in X.columns:
            sliced_col = []
            for cell in X[col]:
                part = cell.iloc[s:e] if hasattr(cell, "iloc") else cell[s:e]
                if len(part) < 2:
                    raise PlaygroundError(
                        f"Time-axis slice [{'' if s is None else s}:{'' if e is None else e}] "
                        f"leaves a series with only {len(part)} point(s) (minimum required: 2)."
                    )
                sliced_col.append(part.reset_index(drop=True) if hasattr(part, "reset_index") else part)
            out[col] = sliced_col
        res = pd.DataFrame(out, index=X.index)
    else:
        arr = np.asarray(X)
        if arr.ndim == 3:
            res = arr[:, :, s:e]
            if res.shape[2] < 2:
                raise PlaygroundError(
                    f"Time-axis slice [{'' if s is None else s}:{'' if e is None else e}] "
                    f"leaves only {res.shape[2]} time step(s) (minimum required: 2)."
                )
        elif arr.ndim == 2:
            res = arr[:, s:e]
            if res.shape[1] < 2:
                raise PlaygroundError(
                    f"Time-axis slice [{'' if s is None else s}:{'' if e is None else e}] "
                    f"leaves only {res.shape[1]} time step(s) (minimum required: 2)."
                )
        else:
            res = arr
    log.append(f"Sliced panel series time axis [{'' if s is None else s}:{'' if e is None else e}]")
    return res


def _index_panel(X, indices):
    import pandas as pd

    if isinstance(X, pd.DataFrame):
        return X.iloc[indices].reset_index(drop=True)
    return np.asarray(X)[indices]


def _load_and_prepare_panel(
    dataset: dict, eval_params: dict, log: list[str], *, stratify: bool = True
):
    """Load a panel dataset and apply optional time slicing, subsampling, and custom train/test split."""
    X_train, y_train, X_test, y_test = _load_panel_xy(dataset, log)
    s, e = _parse_slice_bounds(eval_params)
    if s is not None or e is not None:
        X_train = _slice_panel_time(X_train, s, e, log)
        X_test = _slice_panel_time(X_test, s, e, log)

    split_mode = str(eval_params.get("split_mode") or "official").strip().lower()
    tf = _parse_optional_fraction(eval_params.get("test_fraction"), "test_fraction")
    if tf is not None:
        split_mode = "custom"
    seed = _parse_optional_int(eval_params.get("seed"), "seed")
    if seed is None:
        seed = 42
    max_samples = _parse_optional_int(eval_params.get("max_samples"), "max_samples")
    if max_samples is not None and max_samples < 4:
        raise PlaygroundError("`max_samples` must be >= 4 for panel datasets.")

    orig_train = int(len(y_train))
    orig_test = int(len(y_test))
    y_train_arr = np.asarray(y_train)
    y_test_arr = np.asarray(y_test)

    if split_mode == "custom":
        from sklearn.model_selection import train_test_split

        test_ratio = tf if tf is not None else 0.2
        if dataset.get("single_split"):
            X_all = X_train
            y_all = y_train_arr
        else:
            X_all = _concat_panels(X_train, X_test)
            y_all = np.concatenate([y_train_arr, y_test_arr])

        n_all = len(y_all)
        idx_all = np.arange(n_all)
        if max_samples is not None and n_all > max_samples:
            rng = np.random.default_rng(seed)
            idx_all = np.sort(rng.choice(idx_all, size=max_samples, replace=False))
            X_all = _index_panel(X_all, idx_all)
            y_all = y_all[idx_all]
            log.append(f"Subsampled panel to {len(y_all)} series (seed={seed})")

        idx = np.arange(len(y_all))
        strat = None
        if stratify:
            _, counts = np.unique(y_all, return_counts=True)
            n_test = max(1, int(round(len(y_all) * test_ratio)))
            if len(counts) >= 2 and int(counts.min()) >= 2 and n_test >= len(counts):
                strat = y_all
        try:
            tr_idx, te_idx = train_test_split(
                idx, test_size=test_ratio, random_state=seed, stratify=strat
            )
        except ValueError:
            tr_idx, te_idx = train_test_split(
                idx, test_size=test_ratio, random_state=seed, stratify=None
            )
        X_train = _index_panel(X_all, tr_idx)
        y_train = y_all[tr_idx]
        X_test = _index_panel(X_all, te_idx)
        y_test = y_all[te_idx]
        log.append(
            f"Custom train/test split (test_fraction={test_ratio:g}, seed={seed}): "
            f"train={len(y_train)}, test={len(y_test)}"
        )
        split_label = f"custom {1 - test_ratio:.0%}/{test_ratio:.0%} (seed={seed})"
    else:
        if max_samples is not None and (orig_train + orig_test) > max_samples and not dataset.get("single_split"):
            rng = np.random.default_rng(seed)
            tr_cap = max(2, int(round(max_samples * (orig_train / max(1, orig_train + orig_test)))))
            te_cap = max(2, max_samples - tr_cap)
            if orig_train > tr_cap:
                tr_idx = np.sort(rng.choice(orig_train, size=tr_cap, replace=False))
                X_train = _index_panel(X_train, tr_idx)
                y_train = y_train_arr[tr_idx]
            if orig_test > te_cap:
                te_idx = np.sort(rng.choice(orig_test, size=te_cap, replace=False))
                X_test = _index_panel(X_test, te_idx)
                y_test = y_test_arr[te_idx]
            log.append(
                f"Subsampled official split to train={len(y_train)}, test={len(y_test)} (seed={seed})"
            )
        split_label = f"official ({len(y_train)}/{len(y_test)})"

    summary = {
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "split_mode": split_mode,
        "split_label": split_label,
    }
    if s is not None or e is not None:
        summary["slice"] = [s, e]
    if max_samples is not None:
        summary["max_samples"] = int(max_samples)
    return X_train, y_train, X_test, y_test, summary


def _run_forecasting(spec: dict, dataset: dict, preprocessor, log: list[str]) -> dict:
    import pandas as pd
    from sktime.forecasting.naive import NaiveForecaster
    from sktime.performance_metrics.forecasting import (
        mean_absolute_error,
        mean_absolute_percentage_error,
        mean_squared_error,
    )

    params = {"horizon": 12, "seasonal_period": 12, "context_window": 0, "window": 5}
    params.update(spec.get("params") or {})
    seasonal_period = max(1, int(params.get("seasonal_period") or 12))
    raw_cw = params.get("context_window")
    context_window = int(raw_cw) if raw_cw not in (None, "") else 0

    y = _load_forecasting_series(dataset, log)
    y = pd.Series(y).dropna()
    y, _, slice_meta = _apply_series_slice(y, params, log, min_len=3)
    if dataset["source"] == "huggingface" or (
        hasattr(y.index, "freq") and y.index.freq is None and not isinstance(y.index, pd.RangeIndex)
    ):
        y.index = pd.RangeIndex(start=0, stop=len(y), step=1)
        log.append("Normalized time index to RangeIndex for reproducible forecasting")

    y_train, y_test, horizon, split_meta = _split_forecast_series(y, params, log)
    if len(y_train) < seasonal_period:
        seasonal_period = max(1, len(y_train))
        log.append(f"Adjusted seasonal_period to {seasonal_period} for short training split")
    y_train, y_test = _apply_series_preprocessor(y_train, y_test, preprocessor, spec, log)
    y = pd.concat([y_train, y_test]).sort_index()
    if spec.get("algorithm_id") == "recursive-sma":
        win = max(1, min(int(params.get("window") or 5), len(y_train)))
        history = [float(v) for v in y_train.to_numpy(dtype=float)]
        preds = []
        for _ in range(len(y_test)):
            nxt = float(sum(history[-win:]) / win)
            preds.append(nxt)
            history.append(nxt)
        y_pred = pd.Series(preds, index=y_test.index, name=y_test.name)
        summary = f"Forecasted {len(y_test)} steps with Recursive SMA (w={win})."
    else:
        forecaster = NaiveForecaster(strategy="last", sp=seasonal_period)
        forecaster.fit(y_train)
        y_pred = forecaster.predict(fh=list(range(1, len(y_test) + 1)))
        y_pred.index = y_test.index
        summary = f"Forecasted {len(y_test)} steps with seasonal naive baseline."

    mae = float(mean_absolute_error(y_test, y_pred))
    mse = float(mean_squared_error(y_test, y_pred))
    mape = float(mean_absolute_percentage_error(y_test, y_pred))
    residual = (y_test - y_pred).astype(float)

    chart = {
        "kind": "forecast",
        "points": [
            {
                "x": _index_to_label(index),
                "actual": _clean_number(y.loc[index]),
                "prediction": _clean_number(y_pred.loc[index])
                if index in y_pred.index
                else None,
                "split": "test" if index in y_test.index else "train",
            }
            for index in y.index
        ],
        "meta": {
            "total": int(len(y)),
            "test_start": int(len(y_train)),
            "context_window": int(context_window),
            "horizon": int(horizon),
        },
    }
    return {
        "status": "ok",
        "metrics": {"MAE": mae, "MSE": mse, "MAPE": mape},
        "data_summary": {**slice_meta, **split_meta},
        "series": chart,
        "tables": {
            "forecast": [
                {
                    "time": _index_to_label(index),
                    "actual": _clean_number(y_test.loc[index]),
                    "prediction": _clean_number(y_pred.loc[index]),
                    "residual": _clean_number(residual.loc[index]),
                }
                for index in y_test.index
            ],
        },
        "summary": summary,
        "_metric_context": _forecasting_context(y_train, y_test, y_pred, seasonal_period),
    }


def _run_classification(spec: dict, dataset: dict, preprocessor, log: list[str]) -> dict:
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from sktime.classification.feature_based import SummaryClassifier

    eval_params, est_params = split_params("classification", spec.get("params") or {})
    params = {"n_estimators": 25, "random_state": 7}
    params.update(est_params)
    X_train, y_train, X_test, y_test, data_summary = _load_and_prepare_panel(
        dataset, eval_params, log, stratify=True
    )
    X_train, X_test = _apply_panel_preprocessor(X_train, X_test, preprocessor, spec, log)

    estimator = RandomForestClassifier(
        n_estimators=int(params["n_estimators"]),
        random_state=int(params["random_state"]),
    )
    classifier = SummaryClassifier(estimator=estimator, random_state=int(params["random_state"]))
    classifier.fit(X_train, y_train)
    y_pred = classifier.predict(X_test)

    labels = sorted({str(x) for x in list(y_test) + list(y_pred)})
    cm = confusion_matrix([str(x) for x in y_test], [str(x) for x in y_pred], labels=labels)
    accuracy = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))

    counts = {}
    for label in labels:
        counts[label] = {
            "actual": int(sum(str(x) == label for x in y_test)),
            "predicted": int(sum(str(x) == label for x in y_pred)),
        }

    return {
        "status": "ok",
        "metrics": {"Accuracy": accuracy, "Macro F1": macro_f1},
        "data_summary": data_summary,
        "series": {
            "kind": "classification",
            "points": [
                {"x": i, "actual": str(actual), "prediction": str(pred)}
                for i, (actual, pred) in enumerate(zip(y_test, y_pred))
            ],
        },
        "tables": {
            "predictions": [
                {"row": i, "actual": str(actual), "prediction": str(pred)}
                for i, (actual, pred) in enumerate(zip(y_test[:30], y_pred[:30]))
            ],
            "confusion_matrix": {
                "labels": labels,
                "matrix": cm.astype(int).tolist(),
                "class_counts": counts,
            },
        },
        "summary": f"Classified {len(y_test)} held-out time series.",
        "_metric_context": {"labels": list(y_test), "predictions": list(y_pred)},
    }


def _regression_result(y_test, y_pred, summary: str) -> dict:
    import numpy as np
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    y_true = np.asarray(y_test, dtype=float)
    y_hat = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_hat))
    rmse = float(mean_squared_error(y_true, y_hat) ** 0.5)
    r2 = float(r2_score(y_true, y_hat)) if len(y_true) > 1 else 0.0
    residual = y_true - y_hat

    return {
        "status": "ok",
        "metrics": {"MAE": mae, "RMSE": rmse, "R²": r2},
        "series": {
            "kind": "regression",
            "points": [
                {"x": i, "actual": _clean_number(a), "prediction": _clean_number(p)}
                for i, (a, p) in enumerate(zip(y_true, y_hat))
            ],
        },
        "tables": {
            "predictions": [
                {
                    "row": i,
                    "actual": _clean_number(a),
                    "prediction": _clean_number(p),
                    "residual": _clean_number(r),
                }
                for i, (a, p, r) in enumerate(zip(y_true[:30], y_hat[:30], residual[:30]))
            ],
        },
        "summary": summary,
        "_metric_context": {"values": y_true, "predictions": y_hat},
    }


def _run_regression(spec: dict, dataset: dict, preprocessor, log: list[str]) -> dict:
    from sklearn.ensemble import RandomForestRegressor
    from sktime.regression.compose import SklearnRegressorPipeline
    from sktime.transformations.series.summarize import SummaryTransformer

    eval_params, est_params = split_params("regression", spec.get("params") or {})
    params = {"n_estimators": 25, "random_state": 7}
    params.update(est_params)
    X_train, y_train, X_test, y_test, data_summary = _load_and_prepare_panel(
        dataset, eval_params, log, stratify=False
    )
    X_train, X_test = _apply_panel_preprocessor(X_train, X_test, preprocessor, spec, log)

    regressor = SklearnRegressorPipeline(
        regressor=RandomForestRegressor(
            n_estimators=int(params["n_estimators"]),
            random_state=int(params["random_state"]),
        ),
        transformers=[SummaryTransformer()],
    )
    regressor.fit(X_train, y_train)
    y_pred = regressor.predict(X_test)

    res = _regression_result(
        y_test,
        y_pred,
        f"Regressed {len(y_test)} held-out time series targets with summary features + random forest.",
    )
    res["data_summary"] = data_summary
    return res


def _extract_panel_waveforms(X, max_instances: int = 60, max_points: int = 160) -> list[list[float]]:
    """Extract 1-D waveform arrays per instance for clustering visualization."""
    import pandas as pd

    waveforms: list[list[float]] = []
    if isinstance(X, pd.DataFrame):
        n = min(len(X), max_instances)
        for i in range(n):
            cell = X.iloc[i, 0]
            arr = np.asarray(cell, dtype=float).ravel()
            stride = max(1, len(arr) // max_points) if len(arr) > max_points else 1
            waveforms.append([_clean_number(v) for v in arr[::stride]])
    else:
        arr3 = np.asarray(X, dtype=float)
        if arr3.ndim == 3:
            n = min(arr3.shape[0], max_instances)
            for i in range(n):
                row = arr3[i, 0, :].ravel()
                stride = max(1, len(row) // max_points) if len(row) > max_points else 1
                waveforms.append([_clean_number(v) for v in row[::stride]])
        elif arr3.ndim == 2:
            n = min(arr3.shape[0], max_instances)
            for i in range(n):
                row = arr3[i].ravel()
                stride = max(1, len(row) // max_points) if len(row) > max_points else 1
                waveforms.append([_clean_number(v) for v in row[::stride]])
    return waveforms


def _clustering_result(y_test, y_pred, summary: str, X_eval=None) -> dict:
    import numpy as np
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    y_true = np.asarray([str(x) for x in y_test])
    y_hat = np.asarray(y_pred, dtype=int)
    ari = float(adjusted_rand_score(y_true, y_hat))
    nmi = float(normalized_mutual_info_score(y_true, y_hat))
    clusters, sizes = np.unique(y_hat, return_counts=True)
    waveforms = _extract_panel_waveforms(X_eval) if X_eval is not None else []

    return {
        "status": "ok",
        "metrics": {
            "ARI": ari,
            "NMI": nmi,
            "Clusters": int(len(clusters)),
            "Largest Cluster": int(sizes.max()) if len(sizes) else 0,
        },
        "series": {
            "kind": "clustering",
            "points": [
                {"x": i, "cluster": int(c), "actual": str(a)}
                for i, (a, c) in enumerate(zip(y_true, y_hat))
            ],
            "waveforms": [
                {"index": i, "cluster": int(y_hat[i]), "actual": str(y_true[i]), "values": wf}
                for i, wf in enumerate(waveforms)
                if i < len(y_hat)
            ],
        },
        "tables": {
            "predictions": [
                {"row": i, "actual": str(a), "cluster": int(c)}
                for i, (a, c) in enumerate(zip(y_true[:30], y_hat[:30]))
            ],
            "cluster_sizes": {
                "labels": [str(c) for c in clusters.tolist()],
                "sizes": sizes.astype(int).tolist(),
            },
        },
        "summary": summary,
        "_metric_context": {"labels": y_true, "predictions": y_hat},
    }


def _run_clustering(spec: dict, dataset: dict, preprocessor, log: list[str]) -> dict:
    from sktime.clustering.k_means import TimeSeriesKMeans

    eval_params, est_params = split_params("clustering", spec.get("params") or {})
    params = {"n_clusters": 2, "random_state": 7}
    params.update(est_params)
    X_train, y_train, X_test, y_test, data_summary = _load_and_prepare_panel(
        dataset, eval_params, log, stratify=True
    )
    X_train, X_test = _apply_panel_preprocessor(X_train, X_test, preprocessor, spec, log)

    clusterer = TimeSeriesKMeans(
        n_clusters=int(params["n_clusters"]),
        random_state=int(params["random_state"]),
    )

    if str(eval_params.get("fit_on") or "") == "all" or dataset.get("single_split"):
        if dataset.get("single_split"):
            X_all, y_all = X_train, np.asarray(y_train)
        else:
            X_all = _concat_panels(X_train, X_test)
            y_all = np.concatenate([np.asarray(y_train), np.asarray(y_test)])
        log.append(f"Clustering all {len(y_all)} series")
        clusterer.fit(X_all)
        y_pred = getattr(clusterer, "labels_", None)
        if y_pred is None:
            y_pred = clusterer.predict(X_all)
        res = _clustering_result(
            y_all,
            y_pred,
            f"Clustered all {len(y_all)} series into {params['n_clusters']} clusters.",
            X_eval=X_all,
        )
        res["data_summary"] = {**data_summary, "fit_on": "all"}
        return res

    clusterer.fit(X_train)
    y_pred = clusterer.predict(X_test)
    log.append(f"Fitted TimeSeriesKMeans on {len(y_train)} train series")

    res = _clustering_result(
        y_test,
        y_pred,
        f"Clustered {len(y_test)} held-out time series into {params['n_clusters']} clusters.",
        X_eval=X_test,
    )
    res["data_summary"] = data_summary
    return res


def _anomaly_split_train_test(raw, y_true, eval_params: dict, log: list[str]):
    """Optional semi-supervised split for anomaly detection when train_fraction in (0, 1)."""
    trf = _parse_optional_fraction(
        (eval_params or {}).get("train_fraction"), "train_fraction", allow_one=True
    )
    if trf is None or trf >= 1.0:
        return None, raw, y_true, 0
    if trf < 0.05 or trf > 0.95:
        raise PlaygroundError(
            f"`train_fraction` for anomaly detection must be in [0.05, 0.95] (or blank/1.0 for full series), got {trf}."
        )
    split = max(4, min(len(raw) - 2, int(round(len(raw) * trf))))
    raw_train = raw.iloc[:split].reset_index(drop=True)
    raw_test = raw.iloc[split:].reset_index(drop=True)
    y_test = y_true[split:]
    log.append(
        f"Anomaly semi-supervised split (train_fraction={trf:g}): "
        f"fit on {len(raw_train)} rows, evaluate on tail {len(raw_test)} rows"
    )
    return raw_train, raw_test, y_test, split


def _run_anomaly(spec: dict, dataset: dict, preprocessor, log: list[str]) -> dict:
    import numpy as np
    import pandas as pd
    from sktime.detection.naive import ThresholdDetector

    params = {"threshold": 2.0, "window": 24}
    params.update(spec.get("params") or {})
    threshold = float(params["threshold"])
    window = max(2, int(params.get("window") or 24))

    raw_all, y_all, slice_meta = _load_anomaly_series_raw(dataset, params, log)
    raw_train, raw_eval, y_true, split_idx = _anomaly_split_train_test(raw_all, y_all, params, log)

    if raw_train is not None:
        raw_train, raw_eval = _apply_series_preprocessor(raw_train, raw_eval, preprocessor, spec, log)
        base_tr = raw_train.rolling(window, center=True, min_periods=1).median()
        res_tr = raw_train - base_tr
        mu = float(res_tr.mean())
        sigma = float(res_tr.std(ddof=0) or 1.0)
        base_te = raw_eval.rolling(window, center=True, min_periods=1).median()
        zscore = (raw_eval - base_te - mu) / sigma
        detector = ThresholdDetector(upper=threshold, lower=-threshold, mode="points")
        detector.fit(((res_tr - mu) / sigma).to_frame("data"))
        sparse = detector.predict(zscore.to_frame("data"))
        raw = raw_eval
    else:
        raw = _apply_series_preprocessor(raw_all, None, preprocessor, spec, log)[0]
        baseline = raw.rolling(window, center=True, min_periods=1).median()
        residual = raw - baseline
        zscore = (residual - residual.mean()) / (residual.std(ddof=0) or 1.0)
        detector = ThresholdDetector(upper=threshold, lower=-threshold, mode="points")
        sparse = detector.fit_predict(zscore.to_frame("data"))

    pred_indices = _extract_sparse_ilocs(sparse)
    y_pred = np.zeros(len(raw), dtype=int)
    y_pred[pred_indices[(pred_indices >= 0) & (pred_indices < len(raw))]] = 1

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    log.append(
        f"Loaded {dataset['name']} rows={len(raw)} threshold={threshold} window={window}"
    )

    scores = np.abs(zscore.to_numpy(dtype=float))

    max_points = 30000
    stride = max(1, len(raw) // max_points) if len(raw) > max_points else 1
    points = []
    for i in range(0, len(raw), stride):
        points.append(
            {
                "x": i + split_idx,
                "value": _clean_number(raw.iloc[i]),
                "actual_anomaly": int(y_true[i]),
                "predicted_anomaly": int(y_pred[i]),
            }
        )

    data_summary = {
        **slice_meta,
        "train_size": int(len(raw_train)) if raw_train is not None else int(len(raw)),
        "test_size": int(len(raw)),
        "split_label": (
            f"fit[:{split_idx}] / test[{split_idx}:]"
            if raw_train is not None
            else f"full series ({len(raw)} pts)"
        ),
    }
    return {
        "status": "ok",
        "metrics": {
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "Detected": int(y_pred.sum()),
            "Ground Truth": int(y_true.sum()),
        },
        "data_summary": data_summary,
        "scores": [_clean_number(s) for s in scores],
        "evaluation": {
            "labels": y_true.astype(int).tolist(),
            "predictions": y_pred.astype(int).tolist(),
        },
        "series": {
            "kind": "anomaly",
            "points": points,
            "meta": {"total": int(len(raw)), "stride": int(stride), "split_offset": int(split_idx)},
        },
        "tables": {
            "detections": [
                {
                    "iloc": int(i + split_idx),
                    "value": _clean_number(raw.iloc[i]),
                    "ground_truth": int(y_true[i]),
                }
                for i in np.where(y_pred == 1)[0][:40]
            ]
        },
        "summary": f"Detected {int(y_pred.sum())} anomalies against {int(y_true.sum())} labels.",
        "_metric_context": {
            "labels": y_true,
            "predictions": y_pred,
            "scores": scores,
        },
    }


def _extract_sparse_ilocs(sparse):
    import numpy as np
    import pandas as pd

    if sparse is None:
        return np.array([], dtype=int)
    if isinstance(sparse, pd.DataFrame):
        if "ilocs" in sparse.columns:
            values = sparse["ilocs"].to_list()
        else:
            values = sparse.iloc[:, 0].to_list()
    elif isinstance(sparse, pd.Series):
        values = sparse.to_list()
    else:
        values = list(sparse)
    clean = []
    for value in values:
        if hasattr(value, "left") and hasattr(value, "right"):
            clean.extend(range(int(value.left), int(value.right)))
        else:
            clean.append(int(value))
    return np.array(clean, dtype=int)


def _load_forecasting_series(dataset: dict, log: list[str]):
    import pandas as pd

    if dataset.get("source") in {"synthetic", "custom"}:
        values = dataset.get("values")
        if values is None:
            values = dataset.get("series")
        if values is None:
            raise PlaygroundError(f"Custom dataset `{dataset['id']}` has no series values.")
        if isinstance(values, pd.Series):
            y = values.astype(float).copy()
        else:
            arr = np.asarray(values, dtype=float).ravel()
            y = pd.Series(
                arr,
                index=pd.RangeIndex(start=0, stop=len(arr), step=1),
                name="value",
            )
        log.append(
            f"Loaded {dataset['source']} forecasting dataset {dataset['name']} ({len(y)} rows)"
        )
        return y
    if dataset["source"] == "huggingface":
        from hf_data import load_hf_series

        y = load_hf_series(dataset["hf_config"])
        log.append(f"Loaded Hugging Face config {dataset['hf_config']} ({len(y)} rows)")
        return y
    from sktime.datasets import load_airline, load_lynx, load_shampoo_sales

    loaders = {
        "airline": load_airline,
        "shampoo-sales": load_shampoo_sales,
        "lynx": load_lynx,
    }
    y = loaders[dataset["id"]]()
    log.append(f"Loaded local forecasting dataset {dataset['name']} ({len(y)} rows)")
    return y


def _load_panel_xy(dataset: dict, log: list[str]):
    """Load a panel (X_train, y_train, X_test, y_test) for classification,
    regression, and clustering datasets."""
    if dataset.get("source") == "ucr_uea":
        from sktime.datasets import load_UCR_UEA_dataset

        name = dataset["ucr_name"]
        X_train, y_train = load_UCR_UEA_dataset(name=name, split="TRAIN", return_X_y=True)
        X_test, y_test = load_UCR_UEA_dataset(name=name, split="TEST", return_X_y=True)
        log.append(f"Loaded UCR/UEA {name} train={len(y_train)} test={len(y_test)}")
        return X_train, y_train, X_test, y_test

    loader_path = dataset.get("loader")
    if not loader_path:
        raise PlaygroundError(f"Dataset {dataset['id']} has no panel loader.")
    loader = import_estimator_class(loader_path)
    if dataset.get("single_split"):
        X_all, y_all = loader(return_X_y=True)
        log.append(f"Loaded {dataset['name']} ({len(y_all)} series)")
        return X_all, y_all, X_all, y_all
    X_train, y_train = loader(split="train", return_X_y=True)
    X_test, y_test = loader(split="test", return_X_y=True)
    log.append(f"Loaded {dataset['name']} train={len(y_train)} test={len(y_test)}")
    return X_train, y_train, X_test, y_test


def _coerce_steps(preprocessor_or_chain, spec: dict) -> list[dict]:
    """Normalize the preprocessor argument of the apply helpers to a chain.

    Accepts the new chain form (list of {"entry", "params"}) and the legacy
    single catalog entry (params taken from spec["preprocessor_params"], the
    form trainer.py uses).
    """
    if not preprocessor_or_chain:
        return []
    if isinstance(preprocessor_or_chain, list):
        return [
            step
            for step in preprocessor_or_chain
            if step.get("entry", {}).get("module")
        ]
    entry = preprocessor_or_chain
    if not entry or entry.get("id") == "none" or not entry.get("module"):
        return []
    return [{"entry": entry, "params": (spec or {}).get("preprocessor_params") or {}}]


def _coerce_series_output(value, index):
    import numpy as np
    import pandas as pd

    if isinstance(value, pd.Series):
        return value
    if isinstance(value, pd.DataFrame):
        if value.shape[1] < 1:
            raise ValueError("Preprocessor returned an empty DataFrame")
        return value.iloc[:, 0]
    arr = np.asarray(value).ravel()
    if len(arr) != len(index):
        raise ValueError(f"Preprocessor changed series length from {len(index)} to {len(arr)}")
    return pd.Series(arr, index=index)


def _apply_series_preprocessor(y_train, y_test, preprocessor, spec: dict, log: list[str]):
    """Apply the preprocessing chain to a (train, test) series pair, in order.

    Every step must preserve the series length; a step that does not is
    rejected with a clear error naming the step.
    """
    for position, step in enumerate(_coerce_steps(preprocessor, spec), start=1):
        entry = step["entry"]
        name = entry.get("name", "preprocessor")
        est = _build_estimator(entry, step["params"])
        try:
            if hasattr(est, "fit_transform"):
                y_train_t = est.fit_transform(y_train)
            else:
                y_train_t = est.fit(y_train).transform(y_train)
            y_test_t = y_test
            if y_test is not None:
                y_test_t = est.transform(y_test)
        except Exception as exc:
            raise PlaygroundError(
                f"Preprocessor step {position} `{name}` cannot be applied to this "
                f"univariate series: {type(exc).__name__}: {exc}. Pick a "
                f"series-to-series transformer (e.g. Detrender, Deseasonalizer, "
                f"BoxCox, Log, Imputer)."
            ) from exc
        try:
            y_train_t = _coerce_series_output(y_train_t, y_train.index)
            if y_test is not None:
                y_test_t = _coerce_series_output(y_test_t, y_test.index)
        except (ValueError, TypeError) as exc:
            raise PlaygroundError(
                f"Preprocessor step {position} `{name}` changed the series "
                f"shape/length and cannot be used in this pipeline: {exc}. "
                "Choose a length-preserving transformer."
            ) from exc
        log.append(f"Applied preprocessor step {position}: {name}")
        y_train, y_test = y_train_t, y_test_t
    return y_train, y_test


def _apply_panel_preprocessor(X_train, X_test, preprocessor, spec: dict, log: list[str]):
    """Apply the preprocessing chain to a (train, test) panel pair, in order."""
    for position, step in enumerate(_coerce_steps(preprocessor, spec), start=1):
        entry = step["entry"]
        name = entry.get("name", "preprocessor")
        est = _build_estimator(entry, step["params"])
        try:
            if hasattr(est, "fit_transform"):
                X_train_t = est.fit_transform(X_train)
            else:
                X_train_t = est.fit(X_train).transform(X_train)
            X_test_t = est.transform(X_test)
        except Exception as exc:
            raise PlaygroundError(
                f"Preprocessor step {position} `{name}` cannot be applied to this "
                f"panel: {type(exc).__name__}: {exc}. Pick a panel-to-panel transformer."
            ) from exc
        try:
            if len(X_train_t) != len(X_train) or len(X_test_t) != len(X_test):
                raise PlaygroundError(
                    f"Preprocessor step {position} `{name}` changed the number of "
                    f"instances ({len(X_train)} -> {len(X_train_t)}); choose an "
                    "instance-preserving transformer."
                )
        except TypeError:
            pass
        log.append(f"Applied preprocessor step {position}: {name}")
        X_train, X_test = X_train_t, X_test_t
    return X_train, X_test


_TASK_SCITYPES = {
    "forecasting": {"forecaster", "transformer", "splitter", "param_est", "regressor"},
    "classification": {"classifier", "transformer", "splitter"},
    "regression": {"regressor", "transformer", "splitter"},
    "clustering": {"clusterer", "transformer", "splitter"},
    "anomaly_detection": {"detector", "transformer", "clusterer", "splitter"},
    "segmentation": {"detector", "transformer", "clusterer", "splitter"},
    "causal": {"causal_discoverer"},
}


def _contains_nested_estimator(value) -> bool:
    if isinstance(value, dict):
        return "estimator" in value or any(
            _contains_nested_estimator(v) for v in value.values()
        )
    if isinstance(value, (list, tuple)):
        return any(_contains_nested_estimator(v) for v in value)
    return False


def _parent_estimator_scitype(parent_algorithm: dict | None) -> str | None:
    module = (parent_algorithm or {}).get("module")
    if not module:
        return None
    try:
        klass = import_estimator_class(module)
    except Exception:
        return None
    return getattr(klass, "_estimator_scitype", None)


def _allowed_sub_tasks(parent_algorithm: dict | None) -> set[str]:
    parent_task = (parent_algorithm or {}).get("task")
    allowed = {parent_task, "all"} if parent_task else {"all"}
    if parent_task in {"anomaly_detection", "segmentation"}:
        allowed.add("clustering")
    if (
        parent_task == "forecasting"
        and _parent_estimator_scitype(parent_algorithm) == "time-series-regressor"
    ):
        allowed.add("regression")
    return allowed


def _validate_sub_estimator_scitype(
    klass: type, parent_task: str | None, parent_algorithm: dict | None = None
) -> None:
    """A nested estimator must match the parent task (or be a transformer)."""
    allowed = set(_TASK_SCITYPES.get(parent_task or "") or ())
    if not allowed:
        return
    if (
        parent_task == "forecasting"
        and _parent_estimator_scitype(parent_algorithm) == "time-series-regressor"
    ):
        allowed.add("regressor")
    try:
        scitype = klass.get_class_tag("object_type")
    except Exception:
        scitype = None
    if isinstance(scitype, (list, tuple)):
        scitype = scitype[0] if scitype else None
    if scitype and scitype not in allowed:
        raise PlaygroundError(
            f"Nested estimator `{klass.__name__}` (scitype `{scitype}`) cannot be "
            f"used inside a `{parent_task}` pipeline (allowed scitypes: "
            f"{', '.join(sorted(allowed))})."
        )


def _build_sub_estimator(sub_spec: dict, parent_algorithm: dict):
    """Build one nested estimator from {"algorithm_id"|"module", "params"}."""
    if not isinstance(sub_spec, dict):
        raise PlaygroundError(
            "Nested estimator entries must be objects like "
            '{"name": "x", "estimator": {"algorithm_id": "...", "params": {...}}}.'
        )
    params = sub_spec.get("params") or {}
    parent_task = parent_algorithm.get("task")
    if sub_spec.get("algorithm_id"):
        sub = get_enabled_algorithm(sub_spec["algorithm_id"])
        if sub is None:
            sub = _curated_entry_for_registered_id(sub_spec["algorithm_id"])
        if sub is None or not sub.get("enabled"):
            raise PlaygroundError(
                f"Nested estimator is not enabled: {sub_spec['algorithm_id']}"
            )
        sub_task = sub.get("task")
        if sub_task not in _allowed_sub_tasks(parent_algorithm):
            raise PlaygroundError(
                f"Nested estimator `{sub['name']}` is a `{sub_task}` algorithm and "
                f"cannot be used inside a `{parent_task}` pipeline."
            )
        return _build_estimator(sub, params)
    if sub_spec.get("module"):
        klass = import_estimator_class(sub_spec["module"])
        _validate_sub_estimator_scitype(klass, parent_task, parent_algorithm)
        return _build_estimator(
            {"module": sub_spec["module"], "name": klass.__name__, "params": {}},
            params,
        )
    raise PlaygroundError(
        "Nested estimator spec needs `algorithm_id` or `module`: "
        f"{json.dumps(sub_spec)[:120]}"
    )


def _curated_entry_for_registered_id(algorithm_id: str) -> dict | None:
    """Resolve `registered-<task>-<Class>` to a curated entry of that class.

    Curated classes are skipped during registry discovery (their curated entry
    takes their place), so the registered-style id does not exist for them —
    map it back to the curated entry so nested specs can reference either.
    """
    if not algorithm_id.startswith("registered-"):
        return None
    from catalog import ENABLED_ALGORITHMS

    rest = algorithm_id[len("registered-"):]
    task, _, class_name = rest.partition("-")
    if not class_name:
        return None
    for entry in ENABLED_ALGORITHMS:
        if entry.get("task") == task and entry.get("class_name") == class_name:
            return entry
    return None


def _resolve_nested_params(value, parent_algorithm: dict):
    """Recursively resolve nested estimator specs inside a param value.

    Contract: a dict with an ``estimator`` key holds a sub-estimator spec
    (``{"algorithm_id"|"module": ..., "params": {...}}``); an optional ``name``
    sibling produces the ``(name, estimator)`` tuple sktime pipelines expect.
    Lists/dicts are walked recursively, so e.g. ``steps``/``forecasters`` take
    lists of such entries.
    """
    if isinstance(value, dict):
        if "estimator" in value:
            est = _build_sub_estimator(value["estimator"], parent_algorithm)
            if value.get("name") is not None:
                if "columns" in value:
                    return (str(value["name"]), est, value["columns"])
                if "level" in value:
                    return (str(value["name"]), est, value["level"])
                return (str(value["name"]), est)
            return est
        return {k: _resolve_nested_params(v, parent_algorithm) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_resolve_nested_params(v, parent_algorithm) for v in value]
    return value


_TRUE_STRINGS = {"true", "1", "yes", "on"}
_FALSE_STRINGS = {"false", "0", "no", "off"}


def _coerce_bool(key: str, value):
    """Coerce a bool param; `bool("False")` would be True, so parse strings."""
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _TRUE_STRINGS:
            return True
        if lowered in _FALSE_STRINGS:
            return False
        raise PlaygroundError(f"Param `{key}` expects a boolean, got {value!r}.")
    return bool(value)


def _build_estimator(algorithm: dict, est_params: dict):
    """Instantiate a discovered estimator, coercing param types to its defaults.

    Param values may contain nested estimator specs (see
    ``_resolve_nested_params``); they are built recursively and task-checked.
    """
    klass = import_estimator_class(algorithm["module"])
    defaults = algorithm.get("params") or {}
    if algorithm.get("user"):
        # plugin PARAMS are the declared defaults; apply them under the
        # run's params (excluding per-task eval params)
        from catalog import EVAL_PARAMS

        eval_keys = EVAL_PARAMS.get(algorithm.get("task"), set())
        est_params = {
            **{k: v for k, v in defaults.items() if k not in eval_keys},
            **est_params,
        }
    coerced = {}
    for key, value in est_params.items():
        default = defaults.get(key)
        # Handle optional blank / "none" values (e.g. ExponentialSmoothing trend/smoothing_level)
        if isinstance(value, str):
            stripped = value.strip()
            if stripped == "" or stripped.lower() == "none":
                if key in {"smoothing_level", "smoothing_trend", "smoothing_seasonal", "trend", "seasonal"}:
                    coerced[key] = None
                    continue
                if default is None:
                    continue
            # Handle tuple integer specs like StatsModelsARIMA order="8,2,8" or seasonal_order="1,1,1,12"
            if key in {"order", "seasonal_order"}:
                parts = [p.strip() for p in stripped.strip("()[]").split(",") if p.strip()]
                if parts and all(p.lstrip("-").isdigit() for p in parts):
                    coerced[key] = tuple(int(p) for p in parts)
                    continue
            if key in {"smoothing_level", "smoothing_trend", "smoothing_seasonal"}:
                try:
                    coerced[key] = float(stripped)
                    continue
                except ValueError:
                    pass
            if not isinstance(default, str) and stripped.startswith(("{", "[")):
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError:
                    pass
                else:
                    if isinstance(parsed, (dict, list)):
                        value = parsed
        if isinstance(value, list) and key in {"order", "seasonal_order"}:
            coerced[key] = tuple(int(v) for v in value)
            continue
        if _contains_nested_estimator(value):
            coerced[key] = _resolve_nested_params(value, algorithm)
        elif isinstance(default, bool):
            coerced[key] = _coerce_bool(key, value)
        elif isinstance(default, int) and not isinstance(default, bool):
            coerced[key] = int(value)
        elif isinstance(default, float):
            coerced[key] = float(value)
        else:
            coerced[key] = value
    missing = [p for p in (algorithm.get("required_params") or []) if p not in coerced]
    if missing:
        raise PlaygroundError(
            f"Algorithm `{algorithm['name']}` requires constructor params "
            f"{missing}. Pass them in spec.params; sub-estimators use the nested "
            'form {"<param>": [{"name": "x", "estimator": {"algorithm_id": '
            '"registered-<task>-<Class>", "params": {...}}}]} '
            "(see `libraryts.py ls algorithms --all` for entries marked "
            "required_params/accepts_estimators)."
        )
    return klass(**coerced)


def _load_forecasting_frame(dataset: dict, log: list[str]):
    """Load the forecasting series as a float DataFrame (all channels)."""
    import pandas as pd

    if dataset["source"] == "huggingface":
        from hf_data import load_hf_frame

        y = load_hf_frame(dataset["hf_config"])
        log.append(
            f"Loaded Hugging Face config {dataset['hf_config']} "
            f"({len(y)} rows x {y.shape[1]} channels)"
        )
    else:
        y = pd.DataFrame(_load_forecasting_series(dataset, log))
    y = y.astype(float).dropna()
    if (
        isinstance(y.index, pd.DatetimeIndex)
        and y.index.is_monotonic_increasing
        and not y.index.has_duplicates
    ):
        # Preserve calendar timestamps so temporal-embedding forecasters
        # (Autoformer, FEDformer, TimesNet, iTransformer) get real time features.
        if y.index.freq is None:
            inferred = pd.infer_freq(y.index[: min(len(y), 100)])
            if inferred:
                try:
                    y.index = pd.DatetimeIndex(y.index, freq=inferred)
                except ValueError:
                    pass
    elif not isinstance(y.index, pd.RangeIndex):
        y.index = pd.RangeIndex(start=0, stop=len(y), step=1)
        log.append("Normalized time index to RangeIndex for reproducible forecasting")
    return y


def _rolling_split(n: int, horizon: int, eval_params: dict) -> tuple[int, int, int]:
    """(train_end, test_start, test_end) for the rolling-origin protocol."""
    test_fraction = float(eval_params.get("test_fraction") or 0.2)
    if not 0.05 <= test_fraction <= 0.5:
        raise PlaygroundError("test_fraction must be between 0.05 and 0.5")
    tsf = eval_params.get("test_start_fraction")
    tef = eval_params.get("test_end_fraction")
    if tsf:
        # explicit test region, e.g. the ETT protocol (test is NOT the tail)
        test_start = int(n * float(tsf))
        test_end = int(n * float(tef)) if tef else n
    else:
        test_start = int(n * (1 - test_fraction))
        test_end = n
    train_fraction = eval_params.get("train_fraction")
    train_end = min(int(n * float(train_fraction)), test_start) if train_fraction else test_start
    if not (horizon + 1 < train_end <= test_start < test_end <= n):
        raise PlaygroundError(
            f"Invalid rolling-eval split: n={n}, train_end={train_end}, "
            f"test=[{test_start}, {test_end}), horizon={horizon}"
        )
    return train_end, test_start, test_end


def _run_forecasting_rolling(
    spec: dict,
    dataset: dict,
    algorithm: dict,
    preprocessor,
    log: list[str],
    eval_params: dict,
    est_params: dict,
) -> dict:
    """Rolling-origin evaluation (LTSF paper protocol).

    Train once on the first (1 - test_fraction) of the series, then slide a
    (context -> horizon) window over the test segment and average the error
    over all windows and channels — no refit between windows. Requires a
    forecaster with refit-free windowed prediction (tslib adapters).
    """
    horizon = max(1, int(eval_params.get("horizon") or 12))
    if preprocessor and preprocessor.get("id") not in (None, "none"):
        raise PlaygroundError("rolling evaluation does not support preprocessors yet")

    y = _load_forecasting_frame(dataset, log)
    y, _, slice_meta = _apply_series_slice(y, eval_params, log, min_len=horizon + 4)
    train_end, test_start, test_end = _rolling_split(len(y), horizon, eval_params)

    forecaster = _build_estimator(algorithm, est_params)
    log.append(f"Estimator: {algorithm['name']} params={est_params or 'defaults'}")
    if not hasattr(forecaster, "predict_windows"):
        raise PlaygroundError(
            f"{algorithm['name']} does not support rolling evaluation (needs "
            "refit-free windowed prediction; tslib adapters provide it). "
            "Use the default single-origin eval instead."
        )

    if test_start > train_end and hasattr(forecaster, "set_rolling_validation"):
        forecaster.set_rolling_validation(y.iloc[:test_start], train_end)
    forecaster.fit(y.iloc[:train_end])
    res = _rolling_forecast_result(
        forecaster, algorithm["name"], y, train_end, test_start, test_end, horizon, log
    )
    res["data_summary"] = {
        **slice_meta,
        "train_size": int(train_end),
        "test_size": int(test_end - test_start),
        "horizon": int(horizon),
        "split_label": f"rolling train[:{train_end}] / test[{test_start}:{test_end}]",
    }
    return res


def _rolling_forecast_result(
    forecaster,
    name: str,
    y,
    train_end: int,
    test_start: int,
    test_end: int,
    horizon: int,
    log: list[str],
) -> dict:
    """Windowed predictions + averaged metrics for a fitted rolling forecaster.

    Shared by the one-shot rolling runner and `trainer` predict (persisted
    model, no refit). ``forecaster`` must already be fitted on y[:train_end].
    """
    import pandas as pd

    n = len(y)
    y_train = y.iloc[:train_end]
    starts = list(range(test_start, test_end - horizon + 1))
    log.append(
        f"Rolling eval: fit on {train_end} rows, {len(starts)} windows "
        f"(test region [{test_start}, {test_end}) of {n}, horizon={horizon})"
    )
    preds = forecaster.predict_windows(y, starts, horizon)  # (W, h, c)
    values = y.to_numpy(dtype=float)
    actual = np.stack([values[s : s + horizon] for s in starts])
    # papers report errors on the z-scored scale (train statistics), which
    # also makes channels with heterogeneous units (e.g. Weather) comparable
    mean = getattr(forecaster, "_mean", None)
    scale = getattr(forecaster, "_std", None)
    if mean is not None and scale is not None:
        mean = np.asarray(mean, dtype=float).reshape(1, 1, -1)
        scale = np.asarray(scale, dtype=float).reshape(1, 1, -1)
        scale = np.where(scale == 0, 1.0, scale)
        err = (preds - actual) / scale
        actual_n = (actual - mean) / scale
        preds_n = (preds - mean) / scale
        y_train_n = (y_train.to_numpy(dtype=float) - mean.reshape(-1)) / scale.reshape(-1)
    else:
        err = preds - actual
        actual_n, preds_n = actual, preds
        y_train_n = y_train.to_numpy(dtype=float)
    mse = float(np.mean(err**2))
    mae = float(np.mean(np.abs(err)))
    denom = np.where(np.abs(actual_n) < 1e-8, 1e-8, np.abs(actual_n))
    mape = float(np.mean(np.abs(err) / denom))
    per_window_mse = np.mean(err**2, axis=(1, 2))

    # lightweight chart: sampled actuals + the last window's predictions
    stride = max(1, n // 400)
    last = starts[-1]
    points = [
        {
            "x": i,
            "actual": _clean_number(values[i, 0]),
            "prediction": None,
            "split": "train" if i < test_start else ("test" if i < test_end else "unused"),
        }
        for i in range(0, n, stride)
    ]
    for k in range(horizon):
        points.append(
            {
                "x": last + k,
                "actual": _clean_number(values[last + k, 0]),
                "prediction": _clean_number(preds[-1, k, 0]),
                "split": "test",
            }
        )
    return {
        "status": "ok",
        "metrics": {
            "MAE": mae,
            "MSE": mse,
            "MAPE": mape,
            "Windows": int(len(starts)),
        },
        "series": {
            "kind": "forecast",
            "points": points,
            "meta": {
                "total": int(n),
                "test_start": int(test_start),
                "test_end": int(test_end),
                "horizon": int(horizon),
                "eval_mode": "rolling",
                "windows": int(len(starts)),
            },
        },
        "tables": {
            "rolling": [
                {"start": int(s), "mse": _clean_number(m)}
                for s, m in list(zip(starts, per_window_mse))[:10]
            ]
        },
        "summary": (
            f"Rolling eval over {len(starts)} windows with {name}: "
            f"MSE={mse:.4f}, MAE={mae:.4f}."
        ),
        # stacked windows flattened (normalized scale): registry metrics
        # (MSE/MAE/...) then equal the window-aggregates reported above
        "_metric_context": {
            "values": actual_n.ravel(),
            "predictions": preds_n.ravel(),
            "y_train": y_train_n.ravel(),
            "y_pred_benchmark": _naive_benchmark(
                pd.Series(y_train_n[:, 0]), int(actual_n.size), 1
            ),
        },
    }


def _run_forecasting_generic(spec: dict, dataset: dict, algorithm: dict, preprocessor, log: list[str]) -> dict:
    import pandas as pd
    from sktime.performance_metrics.forecasting import (
        mean_absolute_error,
        mean_absolute_percentage_error,
        mean_squared_error,
    )

    eval_params, est_params = split_params("forecasting", spec.get("params") or {})
    eval_mode = str(eval_params.get("eval_mode") or "single")
    if eval_mode == "rolling":
        return _run_forecasting_rolling(
            spec, dataset, algorithm, preprocessor, log, eval_params, est_params
        )
    raw_cw = eval_params.get("context_window")
    context_window = int(raw_cw) if raw_cw not in (None, "") else 0
    forecaster = _build_estimator(algorithm, est_params)
    log.append(f"Estimator: {algorithm['name']} params={est_params or 'defaults'}")

    y = pd.Series(_load_forecasting_series(dataset, log)).dropna()
    y, _, slice_meta = _apply_series_slice(y, eval_params, log, min_len=3)
    if hasattr(y.index, "freq") and y.index.freq is None and not isinstance(y.index, pd.RangeIndex):
        y.index = pd.RangeIndex(start=0, stop=len(y), step=1)
        log.append("Normalized time index to RangeIndex for reproducible forecasting")

    y_train, y_test, horizon, split_meta = _split_forecast_series(y, eval_params, log)
    y_train, y_test = _apply_series_preprocessor(y_train, y_test, preprocessor, spec, log)
    y = pd.concat([y_train, y_test]).sort_index()
    if algorithm.get("user") and not callable(getattr(forecaster, "get_params", None)):
        # simple plugin contract: fit(y) + predict(steps)
        forecaster.fit(y_train)
        y_pred = pd.Series(
            np.asarray(forecaster.predict(len(y_test)), dtype=float).ravel(),
            index=y_test.index,
        )
    elif eval_mode == "walk_forward":
        # 1-step walk-forward update loop without refitting (matches Lec 7 Transformer / Seq2Seq)
        train_pred_len = max(1, int(est_params.get("pred_len") or 1))
        fit_fh = list(range(1, train_pred_len + 1))
        forecaster.fit(y_train, fh=fit_fh)
        wf_vals = []
        for idx in y_test.index:
            step_pred = forecaster.predict(fh=fit_fh)
            wf_vals.append(float(np.asarray(step_pred.iloc[0]).ravel()[0]))
            obs = y_test.loc[[idx]]
            try:
                forecaster.update(obs, update_params=False)
            except Exception:
                pass
        y_pred = pd.Series(wf_vals, index=y_test.index, name=y_test.name)
        log.append(f"Walk-forward 1-step rolling evaluation across {len(y_test)} test steps")
    else:
        fh = list(range(1, len(y_test) + 1))
        if callable(getattr(forecaster, "get_tag", None)) and forecaster.get_tag(
            "requires-fh-in-fit", False
        ):
            forecaster.fit(y_train, fh=fh)
        else:
            forecaster.fit(y_train)
        y_pred = forecaster.predict(fh=fh)
        y_pred.index = y_test.index

    residual = (y_test - y_pred).astype(float)
    chart = {
        "kind": "forecast",
        "points": [
            {
                "x": _index_to_label(index),
                "actual": _clean_number(y.loc[index]),
                "prediction": _clean_number(y_pred.loc[index]) if index in y_pred.index else None,
                "split": "test" if index in y_test.index else "train",
            }
            for index in y.index
        ],
        "meta": {
            "total": int(len(y)),
            "test_start": int(len(y_train)),
            "context_window": int(context_window),
            "horizon": int(horizon),
        },
    }
    return {
        "status": "ok",
        "metrics": {
            "MAE": float(mean_absolute_error(y_test, y_pred)),
            "MSE": float(mean_squared_error(y_test, y_pred)),
            "MAPE": float(mean_absolute_percentage_error(y_test, y_pred)),
        },
        "data_summary": {**slice_meta, **split_meta},
        "series": chart,
        "tables": {
            "forecast": [
                {
                    "time": _index_to_label(index),
                    "actual": _clean_number(y_test.loc[index]),
                    "prediction": _clean_number(y_pred.loc[index]),
                    "residual": _clean_number(residual.loc[index]),
                }
                for index in y_test.index
            ],
        },
        "summary": f"Forecasted {len(y_test)} steps with {algorithm['name']}.",
        "_metric_context": _forecasting_context(y_train, y_test, y_pred),
    }


def _run_classification_generic(spec: dict, dataset: dict, algorithm: dict, preprocessor, log: list[str]) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    eval_params, est_params = split_params("classification", spec.get("params") or {})
    classifier = _build_estimator(algorithm, est_params)
    log.append(f"Estimator: {algorithm['name']} params={est_params or 'defaults'}")

    X_train, y_train, X_test, y_test, data_summary = _load_and_prepare_panel(
        dataset, eval_params, log, stratify=True
    )
    X_train, X_test = _apply_panel_preprocessor(X_train, X_test, preprocessor, spec, log)
    if algorithm.get("flatten_panel") or algorithm.get("class_name") in {
        "RotationForest",
        "ContinuousIntervalTree",
    }:
        from sktime.datatypes import convert_to

        X_train = convert_to(X_train, to_type="numpy3D")
        X_test = convert_to(X_test, to_type="numpy3D")
        if algorithm.get("flatten_panel") or algorithm.get("class_name") == "RotationForest":
            X_train = X_train.reshape(X_train.shape[0], -1)
            X_test = X_test.reshape(X_test.shape[0], -1)
    classifier.fit(X_train, y_train)
    y_pred = classifier.predict(X_test)

    labels = sorted({str(x) for x in list(y_test) + list(y_pred)})
    cm = confusion_matrix([str(x) for x in y_test], [str(x) for x in y_pred], labels=labels)
    counts = {
        label: {
            "actual": int(sum(str(x) == label for x in y_test)),
            "predicted": int(sum(str(x) == label for x in y_pred)),
        }
        for label in labels
    }
    return {
        "status": "ok",
        "metrics": {
            "Accuracy": float(accuracy_score(y_test, y_pred)),
            "Macro F1": float(f1_score(y_test, y_pred, average="macro")),
        },
        "data_summary": data_summary,
        "series": {
            "kind": "classification",
            "points": [
                {"x": i, "actual": str(actual), "prediction": str(pred)}
                for i, (actual, pred) in enumerate(zip(y_test, y_pred))
            ],
        },
        "tables": {
            "predictions": [
                {"row": i, "actual": str(actual), "prediction": str(pred)}
                for i, (actual, pred) in enumerate(zip(y_test[:30], y_pred[:30]))
            ],
            "confusion_matrix": {
                "labels": labels,
                "matrix": cm.astype(int).tolist(),
                "class_counts": counts,
            },
        },
        "summary": f"Classified {len(y_test)} held-out time series with {algorithm['name']}.",
        "_metric_context": {"labels": list(y_test), "predictions": list(y_pred)},
    }


def _run_regression_generic(spec: dict, dataset: dict, algorithm: dict, preprocessor, log: list[str]) -> dict:
    eval_params, est_params = split_params("regression", spec.get("params") or {})
    regressor = _build_estimator(algorithm, est_params)
    log.append(f"Estimator: {algorithm['name']} params={est_params or 'defaults'}")

    X_train, y_train, X_test, y_test, data_summary = _load_and_prepare_panel(
        dataset, eval_params, log, stratify=False
    )
    X_train, X_test = _apply_panel_preprocessor(X_train, X_test, preprocessor, spec, log)
    regressor.fit(X_train, y_train)
    y_pred = regressor.predict(X_test)

    res = _regression_result(
        y_test,
        y_pred,
        f"Regressed {len(y_test)} held-out time series targets with {algorithm['name']}.",
    )
    res["data_summary"] = data_summary
    return res


def _concat_panels(a, b):
    """Concatenate two sktime panels (numpy3d or nested DataFrame) row-wise."""
    import pandas as pd

    if isinstance(a, pd.DataFrame):
        return pd.concat([a, b], axis=0, ignore_index=True)
    return np.concatenate([a, b], axis=0)


def _run_clustering_generic(spec: dict, dataset: dict, algorithm: dict, preprocessor, log: list[str]) -> dict:
    eval_params, est_params = split_params("clustering", spec.get("params") or {})
    clusterer = _build_estimator(algorithm, est_params)
    log.append(f"Estimator: {algorithm['name']} params={est_params or 'defaults'}")

    X_train, y_train, X_test, y_test, data_summary = _load_and_prepare_panel(
        dataset, eval_params, log, stratify=True
    )
    X_train, X_test = _apply_panel_preprocessor(X_train, X_test, preprocessor, spec, log)

    if str(eval_params.get("fit_on") or "") == "all" or dataset.get("single_split"):
        if dataset.get("single_split"):
            X_all, y_all = X_train, np.asarray(y_train)
        else:
            # Unsupervised clustering papers (e.g. k-Shape) evaluate on the fused
            # train+test set — there is no held-out split in this task.
            X_all = _concat_panels(X_train, X_test)
            y_all = np.concatenate([np.asarray(y_train), np.asarray(y_test)])
        log.append(f"Clustering all {len(y_all)} series")
        clusterer.fit(X_all)
        y_pred = getattr(clusterer, "labels_", None)
        if y_pred is None:
            y_pred = clusterer.predict(X_all)
        res = _clustering_result(
            y_all,
            y_pred,
            f"Clustered all {len(y_all)} series with {algorithm['name']}.",
            X_eval=X_all,
        )
        res["data_summary"] = {**data_summary, "fit_on": "all"}
        return res

    if hasattr(clusterer, "predict"):
        clusterer.fit(X_train)
        y_pred = clusterer.predict(X_test)
    else:
        y_pred = clusterer.fit_predict(X_test)

    res = _clustering_result(
        y_test,
        y_pred,
        f"Clustered {len(y_test)} held-out time series with {algorithm['name']}.",
        X_eval=X_test,
    )
    res["data_summary"] = data_summary
    return res


def _load_anomaly_series_raw(dataset: dict, params: dict | None, log: list[str]):
    """Load and optionally slice (values, labels, slice_meta) without preprocessing."""
    import pandas as pd

    if dataset.get("source") in {"synthetic", "custom"}:
        values = dataset.get("values")
        if values is None:
            values = dataset.get("series")
        if values is None:
            raise PlaygroundError(f"Custom dataset `{dataset['id']}` has no series values.")
        if isinstance(values, pd.Series):
            raw = values.astype(float).reset_index(drop=True)
        else:
            raw = pd.Series(np.asarray(values, dtype=float).ravel(), name="data")
        labels = dataset.get("labels")
        if labels is None:
            y_true = np.zeros(len(raw), dtype=int)
        else:
            y_true = np.asarray(labels, dtype=int).ravel()
            if len(y_true) != len(raw):
                raise PlaygroundError(
                    f"Custom dataset `{dataset['id']}` label length ({len(y_true)}) "
                    f"does not match value length ({len(raw)})."
                )
    elif dataset.get("segmentation_loader"):
        loader = import_estimator_class(dataset["segmentation_loader"])
        ts, _period_size, true_cps = loader()
        raw = pd.Series(ts.to_numpy(dtype=float), name="data")
        y_true = np.zeros(len(raw), dtype=int)
        for cp in np.asarray(true_cps, dtype=int).ravel():
            if 0 <= cp < len(raw):
                y_true[cp] = 1
    else:
        frame = pd.read_csv(REPO_ROOT / dataset["path"])
        y_true = frame["label"].astype(int).to_numpy()
        raw = frame["data"].astype(float)
    raw, y_true, slice_meta = _apply_series_slice(
        raw, params, log, min_len=4, labels=y_true, reset_index=True
    )
    log.append(f"Loaded {dataset['name']} rows={len(raw)}")
    return raw, y_true, slice_meta


def load_anomaly_series(dataset: dict, preprocessor, spec: dict, log: list[str]):
    """Load (values, labels) of an anomaly_detection/segmentation dataset, with optional slice & preprocessing.

    `preprocessor` accepts a chain (list of {"entry", "params"}) or a single
    catalog entry (legacy trainer.py form).
    """
    raw, y_true, _slice_meta = _load_anomaly_series_raw(
        dataset, (spec or {}).get("params"), log
    )
    raw = _apply_series_preprocessor(raw, None, preprocessor, spec, log)[0]
    return raw, y_true


def _extract_anomaly_scores(detector, raw, y_pred) -> np.ndarray:
    """Best-effort continuous anomaly scores for a fitted detector.

    Order: (1) the detector's native ``transform_scores``; (2) DevAD adapters
    (windowed scores + ``start_pos`` offset, padded to full length); (3) PyOD
    adapters (``decision_scores_``); (4) the binary predictions as a fallback
    so score-based metrics always have something to rank.
    """
    X = raw.to_frame("data")
    try:
        scores = detector.transform_scores(X)
        arr = np.asarray(scores, dtype=float).ravel()
        if arr.size == len(raw):
            return arr
    except Exception:
        pass
    model = getattr(detector, "_model", None)
    detect = getattr(model, "detect", None)
    if callable(detect):
        try:
            result = detect(raw.to_numpy(dtype=np.float32))
            s = np.asarray(result.scores, dtype=float).ravel()
            start = int(getattr(result, "start_pos", 0))
            start = min(max(start, 0), len(raw))
            out = np.zeros(len(raw), dtype=float)
            out[:start] = s[0] if s.size else 0.0
            take = min(s.size, len(raw) - start)
            out[start : start + take] = s[:take]
            if start + take < len(raw):
                out[start + take :] = s[take - 1] if take else 0.0
            return out
        except Exception:
            pass
    decision_scores = getattr(getattr(detector, "estimator_", None), "decision_scores_", None)
    if decision_scores is not None:
        arr = np.asarray(decision_scores, dtype=float).ravel()
        if arr.size == len(raw):
            return arr
    return np.asarray(y_pred, dtype=float)


def build_anomaly_result(raw, y_true, pred_indices, detector_name: str, scores=None) -> dict:
    """Shared metrics/series/tables payload for point-anomaly detections."""
    import numpy as np

    y_pred = np.zeros(len(raw), dtype=int)
    pred_indices = pred_indices[(pred_indices >= 0) & (pred_indices < len(raw))]
    y_pred[pred_indices] = 1

    if scores is None:
        scores = y_pred.astype(float)
    scores = np.asarray(scores, dtype=float).ravel()
    if scores.size != len(raw):
        scores = y_pred.astype(float)
    elif not np.isfinite(scores).all():
        finite = np.isfinite(scores)
        fill = float(np.min(scores[finite])) if finite.any() else 0.0
        scores = np.where(finite, scores, fill)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    max_points = 30000
    stride = max(1, len(raw) // max_points) if len(raw) > max_points else 1
    points = [
        {
            "x": i,
            "value": _clean_number(raw.iloc[i]),
            "actual_anomaly": int(y_true[i]),
            "predicted_anomaly": int(y_pred[i]),
        }
        for i in range(0, len(raw), stride)
    ]
    return {
        "status": "ok",
        "metrics": {
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "Detected": int(y_pred.sum()),
            "Ground Truth": int(y_true.sum()),
        },
        "scores": [_clean_number(s) for s in scores],
        "evaluation": {
            "labels": y_true.astype(int).tolist(),
            "predictions": y_pred.astype(int).tolist(),
        },
        "series": {"kind": "anomaly", "points": points, "meta": {"total": int(len(raw)), "stride": int(stride)}},
        "tables": {
            "detections": [
                {"iloc": int(i), "value": _clean_number(raw.iloc[i]), "ground_truth": int(y_true[i])}
                for i in np.where(y_pred == 1)[0][:40]
            ]
        },
        "summary": (
            f"Detected {int(y_pred.sum())} anomalies against "
            f"{int(y_true.sum())} labels with {detector_name}."
        ),
        "_metric_context": {
            "labels": y_true,
            "predictions": y_pred,
            "scores": scores,
        },
    }


def resolve_series_dir(dataset: dict) -> Path:
    """Resolve a multi-series anomaly dataset dir (TSB-UAD layout).

    Root is $TSB_UAD_HOME or <playground cache>/tsb-uad; download hint on miss.
    """
    import os
    from pathlib import Path

    from hf_data import cache_dir

    root = Path(
        os.environ.get("TSB_UAD_HOME") or (cache_dir() / "tsb-uad")
    )
    path = root / dataset["series_dir"]
    if not path.is_dir():
        raise PlaygroundError(
            f"Multi-series dataset dir not found: {path}. Download "
            "https://www.thedatum.org/datasets/TSB-UAD-Public.zip and extract "
            f"it under {root}, or set TSB_UAD_HOME."
        )
    return path


def predict_anomaly_with_score_fallback(
    detector,
    raw,
    fitted: bool = True,
    quantile: float = 0.99,
) -> tuple[object, np.ndarray | None]:
    """Run ``predict``/``fit_predict``, falling back to ``transform_scores`` on NotImplementedError.

    Detectors that only produce continuous anomaly scores (e.g. ``FITS``, ``TimesNet``,
    ``SubLOF``, ``MCD``) intentionally raise ``NotImplementedError`` in ``_predict``.
    For those, compute continuous scores via ``transform_scores`` and threshold them at
    ``quantile`` (returning an all-zero mask when scores are empty or constant).
    """
    X = raw.to_frame("data")
    try:
        sparse = detector.predict(X) if fitted else detector.fit_predict(X)
        return sparse, None
    except NotImplementedError:
        if not fitted and not getattr(detector, "is_fitted", False):
            detector.fit(X)
        scores = None
        try:
            raw_scores = detector.transform_scores(X)
            arr = np.asarray(raw_scores, dtype=float).ravel()
            if arr.size == len(raw):
                scores = arr
        except Exception:
            scores = None
        if scores is None:
            scores = _extract_anomaly_scores(
                detector, raw, np.zeros(len(raw), dtype=int)
            )
        if scores.size == 0:
            return np.zeros(len(raw), dtype=int), scores
        finite = np.isfinite(scores)
        if not finite.any():
            return np.zeros(len(raw), dtype=int), np.zeros(len(raw), dtype=float)
        finite_vals = scores[finite]
        if np.all(finite_vals == finite_vals[0]):
            return np.zeros(len(raw), dtype=int), scores
        thr = float(np.nanquantile(scores, quantile))
        mask = (np.isfinite(scores) & (scores > thr)).astype(int)
        return mask, scores


def _anomaly_series_row(
    detector, sparse, raw, y_true, auc_entry, series_name: str, scores=None
) -> dict:
    """Per-series metrics row from a fitted detector's sparse output.

    Shared by the multi-series runner and `trainer` predict (persisted
    per-series models). ``raw``/``y_true`` are the series values/labels.
    """
    import numpy as np

    arr = np.asarray(sparse).ravel() if sparse is not None else np.array([])
    if arr.size == len(raw) and arr.size > 0:
        pred_indices = np.where(arr != 0)[0]
    else:
        pred_indices = _extract_sparse_ilocs(sparse)
    y_pred = np.zeros(len(raw), dtype=int)
    valid = pred_indices[(pred_indices >= 0) & (pred_indices < len(raw))]
    y_pred[valid] = 1
    if scores is None:
        scores = _extract_anomaly_scores(detector, raw, y_pred)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    row = {
        "series": series_name,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "anomalies": int(y_true.sum()),
        "points": int(len(raw)),
    }
    if 0 < y_true.sum() < len(y_true):
        from metrics import compute_metric

        context = {"labels": y_true, "predictions": y_pred, "scores": scores}
        row["auc_roc"] = float(
            compute_metric(auc_entry, "anomaly_detection", context)
        )
    return row


def multiseries_anomaly_payload(per_series: list[dict], name: str, log: list[str]) -> dict:
    """Dataset-level averaged payload for multi-series anomaly evaluation."""
    import numpy as np

    def avg(key):
        vals = [r[key] for r in per_series if key in r]
        return float(np.mean(vals)) if vals else None

    metrics = {
        "AUC-ROC": avg("auc_roc"),
        "Precision": avg("precision"),
        "Recall": avg("recall"),
        "F1": avg("f1"),
        "Series": int(len(per_series)),
    }
    auc_txt = f", AUC-ROC={metrics['AUC-ROC']:.4f}" if metrics["AUC-ROC"] else ""
    log.append(f"Multi-series eval: {len(per_series)} series{auc_txt}")
    return {
        "status": "ok",
        "metrics": metrics,
        "series": {"kind": "none"},
        "tables": {
            "per_series": [
                {k: (_clean_number(v) if isinstance(v, float) else v) for k, v in row.items()}
                for row in per_series
            ]
        },
        "summary": (
            f"Scored {len(per_series)} series with {name}: "
            f"AUC-ROC={metrics['AUC-ROC']:.4f}, F1={metrics['F1']:.4f}."
        ),
        "_metric_context": None,
    }


def _run_anomaly_multiseries(
    spec: dict, dataset: dict, algorithm: dict, preprocessor, log: list[str], est_params: dict
) -> dict:
    """Dataset-level anomaly evaluation: run the detector per series and
    average metrics across all series (TSB-UAD benchmark protocol)."""
    import pandas as pd

    series_dir = resolve_series_dir(dataset)
    files = sorted(series_dir.glob("*.out"))
    if not files:
        raise PlaygroundError(f"No .out series files under {series_dir}")
    if preprocessor and preprocessor.get("id") not in (None, "none"):
        raise PlaygroundError("multi-series evaluation does not support preprocessors yet")

    from metrics import resolve_metrics

    auc_entry = resolve_metrics(["auc_roc"], "anomaly_detection")[0]
    per_series = []
    for i, path in enumerate(files):
        frame = pd.read_csv(path, header=None, names=["data", "label"])
        raw = frame["data"].astype(float)
        y_true = frame["label"].astype(int).to_numpy()
        detector = _build_estimator(algorithm, est_params)
        sparse, scores = predict_anomaly_with_score_fallback(detector, raw, fitted=False)
        per_series.append(
            _anomaly_series_row(
                detector, sparse, raw, y_true, auc_entry, path.name, scores=scores
            )
        )
        if (i + 1) % 50 == 0:
            log.append(f"Scored {i + 1}/{len(files)} series")

    return multiseries_anomaly_payload(per_series, algorithm["name"], log)


def _run_anomaly_generic(spec: dict, dataset: dict, algorithm: dict, preprocessor, log: list[str]) -> dict:
    import numpy as np

    eval_params, est_params = split_params(
        "anomaly_detection", spec.get("params") or {}, algorithm=algorithm
    )
    if dataset.get("series_dir"):
        log.append(f"Estimator: {algorithm['name']} params={est_params or 'defaults'}")
        return _run_anomaly_multiseries(
            spec, dataset, algorithm, preprocessor, log, est_params
        )
    detector = _build_estimator(algorithm, est_params)
    log.append(f"Estimator: {algorithm['name']} params={est_params or 'defaults'}")

    raw_all, y_all, slice_meta = _load_anomaly_series_raw(dataset, eval_params, log)
    raw_train, raw_eval, y_true, split_idx = _anomaly_split_train_test(
        raw_all, y_all, eval_params, log
    )
    if raw_train is not None:
        raw_train, raw_eval = _apply_series_preprocessor(
            raw_train, raw_eval, preprocessor, spec, log
        )
        detector.fit(raw_train.to_frame("data"))
        sparse, scores = predict_anomaly_with_score_fallback(
            detector, raw_eval, fitted=True
        )
        raw = raw_eval
    else:
        raw = _apply_series_preprocessor(raw_all, None, preprocessor, spec, log)[0]
        sparse, scores = predict_anomaly_with_score_fallback(detector, raw, fitted=False)

    arr = np.asarray(sparse).ravel() if sparse is not None else np.array([])
    if arr.size == len(raw) and arr.size > 0:
        pred_indices = np.where(arr != 0)[0]
    else:
        pred_indices = _extract_sparse_ilocs(sparse)
    y_pred = np.zeros(len(raw), dtype=int)
    valid = pred_indices[(pred_indices >= 0) & (pred_indices < len(raw))]
    y_pred[valid] = 1
    if scores is None:
        scores = _extract_anomaly_scores(detector, raw, y_pred)
    res = build_anomaly_result(raw, y_true, pred_indices, algorithm["name"], scores=scores)
    if split_idx > 0:
        for pt in res["series"]["points"]:
            pt["x"] = int(pt["x"]) + split_idx
        res["series"]["meta"]["split_offset"] = int(split_idx)
        for row in res["tables"].get("detections", []):
            row["iloc"] = int(row["iloc"]) + split_idx
    res["data_summary"] = {
        **slice_meta,
        "train_size": int(len(raw_train)) if raw_train is not None else int(len(raw)),
        "test_size": int(len(raw)),
        "split_label": (
            f"fit[:{split_idx}] / test[{split_idx}:]"
            if raw_train is not None
            else f"full series ({len(raw)} pts)"
        ),
    }
    return res


def _extract_change_points(sparse, n: int) -> list[int]:
    """Extract sorted internal change-point indices (0 < cp < n) from any detector output.

    Supports all three sktime detector return conventions:
      1. Sparse integer ``ilocs`` (e.g. MLEBinSeg, OptimalPartitioning, ClaSP, PELT, BinarySegmentation).
      2. Sparse ``pd.Interval`` segments (e.g. WindowSegmenter, skchange interval detectors).
      3. Dense per-point segment IDs of length ``n`` (e.g. GreedyGaussianSegmentation, ClusterSegmenter, HMM).
    """
    import pandas as pd

    if sparse is None:
        return []
    if isinstance(sparse, pd.DataFrame):
        if sparse.empty:
            return []
        col = sparse["ilocs"] if "ilocs" in sparse.columns else sparse.iloc[:, 0]
        values = col.to_list()
    elif isinstance(sparse, pd.Series):
        if sparse.empty:
            return []
        values = sparse.to_list()
    else:
        values = list(sparse)

    if not values:
        return []

    first = values[0]
    if hasattr(first, "left") and hasattr(first, "right"):
        cps: set[int] = set()
        for iv in values:
            left = int(iv.left)
            right = int(iv.right)
            if 0 < left < n:
                cps.add(left)
            if 0 < right < n - 1:
                cps.add(right)
        return sorted(cps)

    arr = np.asarray(values).ravel()
    if arr.size == n and n > 1:
        # Dense per-timestep segment labels: change points occur where segment ID changes.
        transitions = np.where(arr[1:] != arr[:-1])[0] + 1
        return sorted(int(i) for i in transitions if 0 < int(i) < n)

    return sorted({int(v) for v in arr if 0 < int(v) < n})


def build_segmentation_result(
    raw, y_true, detected_cps: list[int], detector_name: str, detector=None
) -> dict:
    """Build a unified metrics/series/tables payload for segmentation & change-point runs."""
    from metrics import _compute_covering, _compute_cp_prf

    n = int(len(raw))
    detected_cps = sorted({int(i) for i in detected_cps if 0 < int(i) < n})
    true_cps = sorted(int(i) for i in np.where(np.asarray(y_true, dtype=int) != 0)[0])

    y_pred = np.zeros(n, dtype=int)
    for cp in detected_cps:
        y_pred[cp] = 1
    y_true_arr = np.asarray(y_true, dtype=int).ravel()

    covering = _compute_covering(true_cps, detected_cps, n)
    cp_p, cp_r, cp_f1 = _compute_cp_prf(true_cps, detected_cps, n)

    max_points = 30000
    stride = max(1, n // max_points) if n > max_points else 1
    points = [
        {
            "x": int(i),
            "value": _clean_number(raw.iloc[i]),
            "actual_anomaly": int(y_true_arr[i]),
            "predicted_anomaly": int(y_pred[i]),
        }
        for i in range(0, n, stride)
    ]

    series_payload: dict = {
        "kind": "changepoint",
        "points": points,
        "change_points": detected_cps,
        "true_change_points": true_cps,
        "meta": {"total": n, "stride": int(stride)},
    }

    profiles = getattr(detector, "profiles", None) if detector is not None else None
    if profiles is not None and len(profiles) > 0:
        padded = []
        for prof in profiles:
            arr_p = np.asarray(prof, dtype=float).ravel()
            buf = np.full(n, np.nan, dtype=float)
            take = min(len(arr_p), n)
            buf[:take] = arr_p[:take]
            padded.append(buf)
        stacked = np.vstack(padded)
        with np.errstate(all="ignore"):
            prof_arr = np.nanmax(stacked, axis=0)
        p_stride = max(1, len(prof_arr) // 1200) if len(prof_arr) > 1200 else 1
        series_payload["profile"] = [
            {"x": int(i), "score": _clean_number(prof_arr[i])}
            for i in range(0, len(prof_arr), p_stride)
        ]

    cp_rows = []
    for cp in detected_cps[:50]:
        row = {"change_point": int(cp), "value": _clean_number(raw.iloc[cp])}
        if true_cps:
            nearest = min(true_cps, key=lambda t: abs(t - cp))
            row["nearest_true_cp"] = int(nearest)
            row["abs_error"] = int(abs(nearest - cp))
        cp_rows.append(row)

    metrics_dict: dict = {
        "Covering": covering,
        "CP F1": cp_f1,
        "Detected Change Points": int(len(detected_cps)),
        "True Change Points": int(len(true_cps)),
        "Segments": int(len(detected_cps) + 1),
    }

    return {
        "status": "ok",
        "metrics": metrics_dict,
        "evaluation": {
            "labels": y_true_arr.astype(int).tolist(),
            "predictions": y_pred.astype(int).tolist(),
        },
        "series": series_payload,
        "tables": {"change_points": cp_rows},
        "summary": (
            f"Detected {len(detected_cps)} change points {detected_cps[:10]} "
            f"(Covering={covering:.3f}, CP F1={cp_f1:.3f}) with {detector_name}."
        ),
        "_metric_context": {
            "labels": y_true_arr,
            "predictions": y_pred,
        },
    }


def _run_segmentation(
    spec: dict, dataset: dict, algorithm: dict, preprocessor, log: list[str]
) -> dict:
    eval_params, est_params = split_params(
        "segmentation", spec.get("params") or {}, algorithm=algorithm
    )
    detector = _build_estimator(algorithm, est_params)
    log.append(f"Estimator: {algorithm['name']} params={est_params or 'defaults'}")

    raw, y_true, slice_meta = _load_anomaly_series_raw(dataset, eval_params, log)
    raw = _apply_series_preprocessor(raw, None, preprocessor, spec, log)[0]
    X = raw.to_frame("data")
    if hasattr(detector, "fit_predict"):
        sparse = detector.fit_predict(X)
    else:
        detector.fit(X)
        sparse = detector.predict(X)
    detected_cps = _extract_change_points(sparse, len(raw))
    res = build_segmentation_result(
        raw, y_true, detected_cps, algorithm["name"], detector=detector
    )
    res["data_summary"] = {
        **slice_meta,
        "split_label": f"full series ({len(raw)} pts)",
    }
    return res


def get_run(run_id: str) -> dict | None:
    result = RUNS.get(run_id)
    if result is not None:
        RUNS.move_to_end(run_id)
    return result


def evaluate_saved_run(data: dict, metric_ids: list[str]) -> dict:
    """Re-score a saved run result with registry metrics (no re-fit).

    Uses the payloads persisted by `run --out`: continuous ``scores`` plus the
    ``evaluation`` labels/predictions for anomaly runs, the forecast table and
    series points for forecasting, and the (full) series points for
    regression/classification/clustering. Runs saved without those payloads
    (e.g. captured from `--compact` stdout) are rejected with a pointer to
    `libraryts evaluate --spec`, which re-runs the experiment instead.
    """
    task = data.get("task")
    try:
        entries = resolve_metrics(metric_ids, task)
        context = _saved_run_context(data, task)
        metrics = {}
        for entry in entries:
            metrics[entry["name"]] = compute_metric(entry, task, context)
    except MetricError as exc:
        raise PlaygroundError(str(exc)) from exc
    return {
        "status": "ok",
        "task": task,
        "run_id": data.get("run_id"),
        "dataset_id": (data.get("dataset") or {}).get("id"),
        "algorithm_id": (data.get("algorithm") or {}).get("id"),
        "metric_ids": [entry["id"] for entry in entries],
        "metrics": metrics,
        "source": "saved run payload (no re-fit)",
    }


def _saved_run_context(data: dict, task: str) -> dict:
    def _missing(what: str):
        raise PlaygroundError(
            f"Saved run has no {what}; it was probably captured from `--compact` "
            "stdout. Re-save with `run --out`, or use `libraryts evaluate --spec` "
            "to re-run the experiment with metrics."
        )

    if task == "anomaly_detection":
        evaluation = data.get("evaluation") or {}
        scores = data.get("scores")
        if not evaluation.get("labels") or scores is None:
            _missing("scores/evaluation payload")
        return {
            "labels": evaluation.get("labels"),
            "predictions": evaluation.get("predictions"),
            "scores": scores,
        }
    if task == "segmentation":
        evaluation = data.get("evaluation") or {}
        if not evaluation.get("labels") or evaluation.get("predictions") is None:
            _missing("evaluation labels/predictions payload")
        return {
            "labels": evaluation.get("labels"),
            "predictions": evaluation.get("predictions"),
        }
    if task == "forecasting":
        table = (data.get("tables") or {}).get("forecast")
        if not table:
            _missing("forecast table")
        context = {
            "values": [row["actual"] for row in table],
            "predictions": [row["prediction"] for row in table],
        }
        points = (data.get("series") or {}).get("points") or []
        train = [p["actual"] for p in points if p.get("split") == "train"]
        if train:
            context["y_train"] = train
            context["y_pred_benchmark"] = _naive_benchmark(train, len(table))
        return context
    if task == "regression":
        points = (data.get("series") or {}).get("points") or []
        if not points:
            _missing("series points")
        return {
            "values": [p["actual"] for p in points],
            "predictions": [p["prediction"] for p in points],
        }
    if task in ("classification", "clustering"):
        points = (data.get("series") or {}).get("points") or []
        if not points:
            _missing("series points")
        pred_key = "prediction" if task == "classification" else "cluster"
        return {
            "labels": [p["actual"] for p in points],
            "predictions": [p[pred_key] for p in points],
        }
    raise PlaygroundError(
        f"`libraryts evaluate --from` is not supported for task `{task}`; "
        "use `libraryts evaluate --spec` to re-run with metrics."
    )


def preview_script(spec: dict) -> str:
    """Resolve a spec without fitting/running and return runnable Python code."""
    normalized = _normalize_spec(spec or {})
    algorithm = get_enabled_algorithm(normalized["algorithm_id"])
    if algorithm is None or not algorithm.get("enabled"):
        raise PlaygroundError(f"Algorithm is not enabled: {normalized['algorithm_id']}")
    dataset = get_dataset(normalized["dataset_id"])
    if dataset is None or not dataset.get("enabled"):
        raise PlaygroundError(f"Dataset is not enabled: {normalized['dataset_id']}")
    if (
        normalized["task"] == "anomaly_detection"
        and algorithm.get("task") == "segmentation"
        and dataset.get("task") == "segmentation"
    ):
        normalized = {**normalized, "task": "segmentation", "algorithm_id": algorithm["id"]}
    if algorithm["task"] != normalized["task"] or dataset["task"] != normalized["task"]:
        raise PlaygroundError("Selected task, algorithm, and dataset are incompatible.")
    chain = _resolve_preprocessor_chain(normalized)
    pseudo_result = {
        "spec": normalized,
        "task": normalized["task"],
        "dataset": public_dataset_entry(dataset),
        "algorithm": algorithm,
        "preprocessors": [step["entry"] for step in chain],
    }
    return generate_script(pseudo_result)


def generate_script(result: dict) -> str:
    """Generate a self-contained reproduction script for a spec or completed run."""
    spec = result["spec"]
    algorithm = result["algorithm"]
    dataset_id = spec["dataset_id"]
    dataset = result.get("dataset") or get_dataset(dataset_id)
    params = spec.get("params") or {}
    if spec["task"] == "causal":
        from domain_runners import causal_script

        return causal_script(result)
    if spec["task"] == "transformation":
        from course_runners import transformation_script

        return transformation_script(result)
    if spec["task"] == "pairwise_distance":
        from course_runners import pairwise_distance_script

        return pairwise_distance_script(result)
    if algorithm.get("curated"):
        if spec["task"] == "forecasting":
            return _forecasting_script(dataset, dataset_id, params, spec)
        if spec["task"] == "classification":
            return _classification_script(dataset, dataset_id, params, spec)
        if spec["task"] == "regression":
            return _regression_script(dataset, dataset_id, params, spec)
        if spec["task"] == "clustering":
            return _clustering_script(dataset, dataset_id, params, spec)
        return _anomaly_script(dataset, dataset_id, params, spec)
    return _generic_script(result)


def _safe_int(value, default: int, minimum: int | None = None) -> int:
    try:
        parsed = int(float(value)) if value not in (None, "") else default
    except (TypeError, ValueError):
        parsed = default
    if minimum is not None:
        parsed = max(minimum, parsed)
    return parsed


def _safe_float(value, default: float) -> float:
    try:
        return float(value) if value not in (None, "") else default
    except (TypeError, ValueError):
        return default


def _dedupe_lines(lines: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for line in lines:
        if not line:
            continue
        if line not in seen:
            seen.add(line)
            out.append(line)
    return out


def _split_imports_and_body(code: str) -> tuple[list[str], str]:
    """Split leading import lines from the remaining executable snippet."""
    imports: list[str] = []
    body_lines: list[str] = []
    in_header = True
    for line in code.strip().splitlines():
        stripped = line.strip()
        if in_header and (
            stripped.startswith("import ")
            or stripped.startswith("from ")
            or stripped == ""
        ):
            if stripped:
                imports.append(stripped)
            continue
        in_header = False
        body_lines.append(line)
    return imports, "\n".join(body_lines).strip()


def _script_preprocessor_blocks(spec: dict, target_kind: str) -> tuple[list[str], list[str]]:
    """Render imports and apply lines for any configured preprocessor chain."""
    try:
        chain = _resolve_preprocessor_chain(spec)
    except PlaygroundError:
        chain = []
    if not chain:
        return [], []
    imports: list[str] = []
    nested_imports: set[str] = set()
    step_exprs: list[str] = []
    for step in chain:
        entry = step["entry"]
        module_name, _, class_name = entry["module"].rpartition(".")
        imports.append(f"from {module_name} import {class_name}")
        step_params = step.get("params") or {}
        args = ", ".join(
            f"{k}={_render_param_value(v, nested_imports)}"
            for k, v in step_params.items()
            if v != ""
        )
        step_exprs.append(f"{class_name}({args})")
    imports.extend(sorted(nested_imports))
    steps_literal = ", ".join(step_exprs)
    if target_kind == "forecasting":
        apply_lines = [
            f"for _step in [{steps_literal}]:",
            "    y_train = _step.fit_transform(y_train)",
            "    y_test = _step.transform(y_test)",
        ]
    elif target_kind == "anomaly_split":
        apply_lines = [
            f"for _step in [{steps_literal}]:",
            "    raw_train = _step.fit_transform(raw_train)",
            "    raw = _step.transform(raw)",
        ]
    elif target_kind == "anomaly":
        apply_lines = [
            f"for _step in [{steps_literal}]:",
            "    raw = _step.fit_transform(raw)",
        ]
    else:
        apply_lines = [
            f"for _step in [{steps_literal}]:",
            "    X_train = _step.fit_transform(X_train)",
            "    X_test = _step.transform(X_test)",
        ]
    return _dedupe_lines(imports), apply_lines


def _forecasting_load_block(dataset: dict | None, dataset_id: str) -> tuple[list[str], str]:
    if dataset and dataset.get("source") in {"synthetic", "custom"} and dataset.get("code"):
        return _split_imports_and_body(dataset["code"])
    if dataset and dataset.get("source") == "huggingface":
        config = dataset.get("hf_config") or dataset_id
        return (
            ["from playground.hf_data import load_hf_series"],
            f'y = load_hf_series("{config}").dropna()',
        )
    loaders = {
        "airline": ("load_airline", "sktime.datasets"),
        "shampoo-sales": ("load_shampoo_sales", "sktime.datasets"),
        "lynx": ("load_lynx", "sktime.datasets"),
    }
    if dataset_id in loaders:
        fn, mod = loaders[dataset_id]
        return ([f"from {mod} import {fn}"], f"y = {fn}().dropna()")
    return (
        [],
        f"# dataset {dataset_id!r} needs an online/custom loader\ny = None  # TODO: load a pandas Series",
    )


def _anomaly_load_block(dataset: dict | None, dataset_id: str) -> tuple[list[str], str]:
    if dataset and dataset.get("source") in {"synthetic", "custom"} and dataset.get("code"):
        return _split_imports_and_body(dataset["code"])
    if dataset and dataset.get("segmentation_loader"):
        mod, _, fn = dataset["segmentation_loader"].rpartition(".")
        return (
            [f"from {mod} import {fn}"],
            f"raw, period_length, true_cps = {fn}()\n"
            "y_true = np.zeros(len(raw), dtype=int)\n"
            "y_true[true_cps] = 1",
        )
    path = (dataset or {}).get("path") or "sktime/datasets/data/yahoo/yahoo.csv"
    return (
        [],
        f'frame = pd.read_csv("{path}")\n'
        f'y_true = frame["label"].astype(int).to_numpy()\n'
        f'raw = frame["data"].astype(float)',
    )


def _panel_load_block(dataset: dict | None, default_loader: str) -> tuple[list[str], str]:
    if dataset and dataset.get("source") == "ucr_uea":
        ucr_name = dataset["ucr_name"]
        return (
            ["from sktime.datasets import load_UCR_UEA_dataset"],
            f'X_train, y_train = load_UCR_UEA_dataset(name="{ucr_name}", split="TRAIN", return_X_y=True)\n'
            f'X_test, y_test = load_UCR_UEA_dataset(name="{ucr_name}", split="TEST", return_X_y=True)',
        )
    loader_path = (dataset or {}).get("loader") or default_loader
    mod, _, fn = loader_path.rpartition(".")
    return (
        [f"from {mod} import {fn}"],
        f'X_train, y_train = {fn}(split="train", return_X_y=True)\n'
        f'X_test, y_test = {fn}(split="test", return_X_y=True)',
    )


def _render_param_value(value, imports: set) -> str:
    """Render a (possibly nested-spec) param value as Python code."""
    if isinstance(value, dict) and "estimator" in value:
        code = _render_sub_estimator(value["estimator"], imports)
        if value.get("name") is not None:
            if "columns" in value:
                return f"({value['name']!r}, {code}, {value['columns']!r})"
            if "level" in value:
                return f"({value['name']!r}, {code}, {value['level']!r})"
            return f"({value['name']!r}, {code})"
        return code
    if isinstance(value, (list, tuple)):
        open_, close_ = ("[", "]") if isinstance(value, list) else ("(", ")")
        inner = ", ".join(_render_param_value(v, imports) for v in value)
        if isinstance(value, tuple) and len(value) == 1:
            inner += ","
        return f"{open_}{inner}{close_}"
    if isinstance(value, dict):
        inner = ", ".join(
            f"{k!r}: {_render_param_value(v, imports)}" for k, v in value.items()
        )
        return "{" + inner + "}"
    return repr(value)


def _render_sub_estimator(sub_spec: dict, imports: set) -> str:
    module = sub_spec.get("module")
    if not module and sub_spec.get("algorithm_id"):
        algorithm = get_enabled_algorithm(sub_spec["algorithm_id"]) or _curated_entry_for_registered_id(
            sub_spec["algorithm_id"]
        )
        if algorithm is None:
            return f"# unresolved nested estimator {sub_spec['algorithm_id']!r}"
        module = algorithm["module"]
    if not module:
        return "# unresolved nested estimator"
    module_name, _, class_name = module.rpartition(".")
    imports.add(f"from {module_name} import {class_name}")
    args = ", ".join(
        f"{k}={_render_param_value(v, imports)}"
        for k, v in (sub_spec.get("params") or {}).items()
    )
    return f"{class_name}({args})"


def generate_report(result: dict) -> str:
    # Assembled line by line: dedent on an f-string breaks as soon as an
    # interpolated value spans several lines (e.g. more than one metric).
    lines = [
        "# LibraryTS Experiment Report",
        "",
        f"- Task: {result['task']}",
        f"- Dataset: {result['dataset']['name']}",
        f"- Algorithm: {result['algorithm']['name']}",
        f"- Duration: {result['duration_ms']} ms",
        "",
        "## Metrics",
        "",
        *(f"- {name}: {_format_metric(value)}" for name, value in result["metrics"].items()),
        "",
        "## Summary",
        "",
        str(result["summary"]),
    ]
    return "\n".join(lines) + "\n"


def _forecasting_split_code_lines(params: dict) -> list[str]:
    """Emit Python split lines matching `_split_forecast_series`."""
    slice_expr = _slice_code_expr(params)
    lines: list[str] = []
    if slice_expr:
        lines.append(f"y = y.iloc{slice_expr}")
    tsf = _parse_optional_fraction(params.get("test_start_fraction"), "test_start_fraction")
    tef = _parse_optional_fraction(params.get("test_end_fraction"), "test_end_fraction", allow_one=True)
    tf = _parse_optional_fraction(params.get("test_fraction"), "test_fraction")
    trf = _parse_optional_fraction(params.get("train_fraction"), "train_fraction")
    if tsf is not None:
        end_frac = tef if tef is not None else 1.0
        lines.append(f"test_start = int(round(len(y) * {tsf!r}))")
        lines.append(f"test_end = int(round(len(y) * {end_frac!r}))")
        if trf is not None:
            lines.append(f"train_end = min(int(round(len(y) * {trf!r})), test_start)")
        else:
            lines.append("train_end = test_start")
        lines.append("y_train, y_test = y.iloc[:train_end], y.iloc[test_start:test_end]")
        lines.append("horizon = len(y_test)")
    elif tf is not None:
        lines.append(f"horizon = max(1, int(round(len(y) * {tf!r})))")
        if trf is not None:
            lines.append(f"train_end = min(int(round(len(y) * {trf!r})), len(y) - horizon)")
            lines.append("y_train, y_test = y.iloc[:train_end], y.iloc[-horizon:]")
        else:
            lines.append("y_train, y_test = y.iloc[:-horizon], y.iloc[-horizon:]")
    elif trf is not None:
        lines.append(f"train_end = max(2, min(len(y) - 1, int(round(len(y) * {trf!r}))))")
        lines.append("y_train, y_test = y.iloc[:train_end], y.iloc[train_end:]")
        lines.append("horizon = len(y_test)")
    else:
        horizon = _safe_int(params.get("horizon"), 12, minimum=1)
        lines.append(f"horizon = {horizon}")
        lines.append("y_train, y_test = y.iloc[:-horizon], y.iloc[-horizon:]")
    return lines


def _panel_prep_code_blocks(params: dict, *, stratify: bool) -> tuple[list[str], list[str]]:
    """Emit optional time-axis slice, max_samples, and custom train/test split code."""
    imports: list[str] = []
    lines: list[str] = []
    slice_expr = _slice_code_expr(params)
    if slice_expr:
        lines.extend(
            [
                f"X_train = X_train.apply(lambda col: [s.iloc{slice_expr}.reset_index(drop=True) for s in col])",
                f"X_test = X_test.apply(lambda col: [s.iloc{slice_expr}.reset_index(drop=True) for s in col])",
            ]
        )
    split_mode = str(params.get("split_mode") or "official").strip().lower()
    tf = _parse_optional_fraction(params.get("test_fraction"), "test_fraction")
    if tf is not None:
        split_mode = "custom"
    seed = _parse_optional_int(params.get("seed"), "seed")
    if seed is None:
        seed = 42
    max_samples = _parse_optional_int(params.get("max_samples"), "max_samples")

    if split_mode == "custom":
        test_ratio = tf if tf is not None else 0.2
        imports.extend(
            [
                "import numpy as np",
                "import pandas as pd",
                "from sklearn.model_selection import train_test_split",
            ]
        )
        lines.append("X_all = pd.concat([X_train, X_test], axis=0, ignore_index=True)")
        lines.append("y_all = np.concatenate([np.asarray(y_train), np.asarray(y_test)])")
        if max_samples is not None:
            lines.extend(
                [
                    f"if len(y_all) > {max_samples}:",
                    f"    _idx = np.sort(np.random.default_rng({seed}).choice(len(y_all), size={max_samples}, replace=False))",
                    "    X_all, y_all = X_all.iloc[_idx].reset_index(drop=True), y_all[_idx]",
                ]
            )
        strat_arg = ", stratify=y_all" if stratify else ""
        lines.append(
            f"X_train, X_test, y_train, y_test = train_test_split("
            f"X_all, y_all, test_size={test_ratio!r}, random_state={seed}{strat_arg})"
        )
    elif max_samples is not None:
        imports.append("import numpy as np")
        lines.extend(
            [
                f"# Subsample official split to at most {max_samples} total series",
                f"_rng = np.random.default_rng({seed})",
                f"_tr_cap = min(len(y_train), max(2, int(round({max_samples} * len(y_train) / (len(y_train) + len(y_test))))))",
                f"_te_cap = min(len(y_test), max(2, {max_samples} - _tr_cap))",
                "_tr_idx = np.sort(_rng.choice(len(y_train), size=_tr_cap, replace=False))",
                "_te_idx = np.sort(_rng.choice(len(y_test), size=_te_cap, replace=False))",
                "X_train, y_train = X_train.iloc[_tr_idx].reset_index(drop=True), np.asarray(y_train)[_tr_idx]",
                "X_test, y_test = X_test.iloc[_te_idx].reset_index(drop=True), np.asarray(y_test)[_te_idx]",
            ]
        )
    return _dedupe_lines(imports), lines


def _anomaly_slice_code_lines(params: dict) -> list[str]:
    slice_expr = _slice_code_expr(params)
    if not slice_expr:
        return []
    return [
        f"raw = raw.iloc{slice_expr}.reset_index(drop=True)",
        f"y_true = y_true{slice_expr}",
    ]


def _forecasting_script(
    dataset: dict | None, dataset_id: str, params: dict, spec: dict
) -> str:
    sp = _safe_int(params.get("seasonal_period"), 12, minimum=1)
    load_imports, load_body = _forecasting_load_block(dataset, dataset_id)
    split_lines = _forecasting_split_code_lines(params)
    pre_imports, pre_lines = _script_preprocessor_blocks(spec, "forecasting")
    if spec.get("algorithm_id") == "recursive-sma":
        win = _safe_int(params.get("window"), 5, minimum=1)
        imports = _dedupe_lines(
            [
                *load_imports,
                *pre_imports,
                "import pandas as pd",
                "from sktime.performance_metrics.forecasting import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error",
            ]
        )
        body = [
            load_body,
            *split_lines,
            f"window = {win}",
            *pre_lines,
            "history = list(y_train.values)",
            "preds = []",
            "for _ in range(len(y_test)):",
            "    nxt = sum(history[-window:]) / window",
            "    preds.append(nxt)",
            "    history.append(nxt)",
            "y_pred = pd.Series(preds, index=y_test.index)",
            'print("MAE", mean_absolute_error(y_test, y_pred))',
            'print("MSE", mean_squared_error(y_test, y_pred))',
            'print("MAPE", mean_absolute_percentage_error(y_test, y_pred))',
        ]
        return "\n".join(imports) + "\n\n" + "\n".join(body) + "\n"
    imports = _dedupe_lines(
        [
            *load_imports,
            *pre_imports,
            "from sktime.forecasting.naive import NaiveForecaster",
            "from sktime.performance_metrics.forecasting import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error",
        ]
    )
    body = [
        load_body,
        *split_lines,
        *pre_lines,
        f'forecaster = NaiveForecaster(strategy="last", sp={sp})',
        "forecaster.fit(y_train)",
        "y_pred = forecaster.predict(fh=list(range(1, len(y_test) + 1)))",
        "y_pred.index = y_test.index",
        'print("MAE", mean_absolute_error(y_test, y_pred))',
        'print("MSE", mean_squared_error(y_test, y_pred))',
        'print("MAPE", mean_absolute_percentage_error(y_test, y_pred))',
        "print(y_pred)",
    ]
    return "\n".join(imports) + "\n\n" + "\n".join(body) + "\n"


def _classification_script(
    dataset: dict | None, dataset_id: str, params: dict, spec: dict
) -> str:
    n_estimators = _safe_int(params.get("n_estimators"), 25, minimum=1)
    random_state = _safe_int(params.get("random_state"), 7)
    load_imports, load_body = _panel_load_block(
        dataset, "sktime.datasets._single_problem_loaders.load_unit_test"
    )
    split_imports, split_lines = _panel_prep_code_blocks(params, stratify=True)
    pre_imports, pre_lines = _script_preprocessor_blocks(spec, "panel")
    imports = _dedupe_lines(
        [
            "from sklearn.ensemble import RandomForestClassifier",
            "from sklearn.metrics import accuracy_score, f1_score",
            "from sktime.classification.feature_based import SummaryClassifier",
            *load_imports,
            *split_imports,
            *pre_imports,
        ]
    )
    body = [
        load_body,
        *split_lines,
        *pre_lines,
        "clf = SummaryClassifier(",
        f"    estimator=RandomForestClassifier(n_estimators={n_estimators}, random_state={random_state}),",
        f"    random_state={random_state},",
        ")",
        "clf.fit(X_train, y_train)",
        "y_pred = clf.predict(X_test)",
        'print("accuracy", accuracy_score(y_test, y_pred))',
        'print("macro_f1", f1_score(y_test, y_pred, average="macro"))',
        "print(y_pred[:20])",
    ]
    return "\n".join(imports) + "\n\n" + "\n".join(body) + "\n"


def _regression_script(
    dataset: dict | None, dataset_id: str, params: dict, spec: dict
) -> str:
    n_estimators = _safe_int(params.get("n_estimators"), 25, minimum=1)
    random_state = _safe_int(params.get("random_state"), 7)
    load_imports, load_body = _panel_load_block(
        dataset, "sktime.datasets.load_covid_3month"
    )
    split_imports, split_lines = _panel_prep_code_blocks(params, stratify=False)
    pre_imports, pre_lines = _script_preprocessor_blocks(spec, "panel")
    imports = _dedupe_lines(
        [
            "from sklearn.ensemble import RandomForestRegressor",
            "from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score",
            "from sktime.regression.compose import SklearnRegressorPipeline",
            "from sktime.transformations.series.summarize import SummaryTransformer",
            *load_imports,
            *split_imports,
            *pre_imports,
        ]
    )
    body = [
        load_body,
        *split_lines,
        *pre_lines,
        "reg = SklearnRegressorPipeline(",
        f"    regressor=RandomForestRegressor(n_estimators={n_estimators}, random_state={random_state}),",
        "    transformers=[SummaryTransformer()],",
        ")",
        "reg.fit(X_train, y_train)",
        "y_pred = reg.predict(X_test)",
        'print("mae", mean_absolute_error(y_test, y_pred))',
        'print("rmse", mean_squared_error(y_test, y_pred) ** 0.5)',
        'print("r2", r2_score(y_test, y_pred))',
        "print(y_pred[:20])",
    ]
    return "\n".join(imports) + "\n\n" + "\n".join(body) + "\n"


def _clustering_script(
    dataset: dict | None, dataset_id: str, params: dict, spec: dict
) -> str:
    n_clusters = _safe_int(params.get("n_clusters"), 2, minimum=2)
    random_state = _safe_int(params.get("random_state"), 7)
    load_imports, load_body = _panel_load_block(
        dataset, "sktime.datasets._single_problem_loaders.load_unit_test"
    )
    split_imports, split_lines = _panel_prep_code_blocks(params, stratify=True)
    pre_imports, pre_lines = _script_preprocessor_blocks(spec, "panel")
    imports = _dedupe_lines(
        [
            "from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score",
            "from sktime.clustering.k_means import TimeSeriesKMeans",
            *load_imports,
            *split_imports,
            *pre_imports,
        ]
    )
    body = [
        load_body,
        *split_lines,
        *pre_lines,
        f"clusterer = TimeSeriesKMeans(n_clusters={n_clusters}, random_state={random_state})",
        "clusterer.fit(X_train)",
        "y_pred = clusterer.predict(X_test)",
        'print("ari", adjusted_rand_score(y_test, y_pred))',
        'print("nmi", normalized_mutual_info_score(y_test, y_pred))',
        "print(y_pred[:20])",
    ]
    return "\n".join(imports) + "\n\n" + "\n".join(body) + "\n"


def _anomaly_script(
    dataset: dict | None, dataset_id: str, params: dict, spec: dict
) -> str:
    threshold = _safe_float(params.get("threshold"), 2.0)
    window = _safe_int(params.get("window"), 24, minimum=2)
    load_imports, load_body = _anomaly_load_block(dataset, dataset_id)
    slice_lines = _anomaly_slice_code_lines(params)
    trf = _parse_optional_fraction(params.get("train_fraction"), "train_fraction", allow_one=True)
    pre_imports, pre_lines = _script_preprocessor_blocks(
        spec, "anomaly_split" if (trf is not None and trf < 1.0) else "anomaly"
    )
    imports = _dedupe_lines(
        [
            "import numpy as np",
            "import pandas as pd",
            "from sktime.detection.naive import ThresholdDetector",
            *load_imports,
            *pre_imports,
        ]
    )
    if trf is not None and trf < 1.0:
        fit_predict_lines = [
            f"split = max(4, min(len(raw) - 2, int(round(len(raw) * {trf!r}))))",
            "raw_train, raw = raw.iloc[:split].reset_index(drop=True), raw.iloc[split:].reset_index(drop=True)",
            "y_true = y_true[split:]",
            *pre_lines,
            f"res_tr = raw_train - raw_train.rolling({window}, center=True, min_periods=1).median()",
            "mu, sigma = float(res_tr.mean()), float(res_tr.std(ddof=0) or 1.0)",
            f"zscore = (raw - raw.rolling({window}, center=True, min_periods=1).median() - mu) / sigma",
            f'detector = ThresholdDetector(upper={threshold}, lower=-{threshold}, mode="points")',
            'detector.fit(((res_tr - mu) / sigma).to_frame("data"))',
            'sparse = detector.predict(zscore.to_frame("data"))',
        ]
    else:
        fit_predict_lines = [
            *pre_lines,
            f"baseline = raw.rolling({window}, center=True, min_periods=1).median()",
            "residual = raw - baseline",
            "zscore = (residual - residual.mean()) / (residual.std(ddof=0) or 1.0)",
            f'detector = ThresholdDetector(upper={threshold}, lower=-{threshold}, mode="points")',
            'sparse = detector.fit_predict(zscore.to_frame("data"))',
        ]
    body = [
        load_body,
        *slice_lines,
        *fit_predict_lines,
        'pred_indices = sparse["ilocs"].to_numpy(dtype=int) if hasattr(sparse, "columns") and "ilocs" in sparse.columns else np.array(sparse, dtype=int)',
        "y_pred = np.zeros(len(raw), dtype=int)",
        "y_pred[pred_indices[(pred_indices >= 0) & (pred_indices < len(raw))]] = 1",
        "tp = int(((y_true == 1) & (y_pred == 1)).sum())",
        "fp = int(((y_true == 0) & (y_pred == 1)).sum())",
        "fn = int(((y_true == 1) & (y_pred == 0)).sum())",
        "precision = tp / (tp + fp) if tp + fp else 0.0",
        "recall = tp / (tp + fn) if tp + fn else 0.0",
        "f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0",
        'print("precision", precision)',
        'print("recall", recall)',
        'print("f1", f1)',
        'print("detected", int(y_pred.sum()))',
    ]
    return "\n".join(imports) + "\n\n" + "\n".join(body) + "\n"


def _generic_script(result: dict) -> str:
    spec = result["spec"]
    algorithm = result["algorithm"]
    task = spec["task"]
    dataset_id = spec["dataset_id"]
    dataset = result.get("dataset") or get_dataset(dataset_id)
    eval_params, est_params = split_params(
        task, spec.get("params") or {}, algorithm=algorithm
    )
    module_name, _, class_name = algorithm["module"].rpartition(".")
    if algorithm.get("user"):
        from catalog import EVAL_PARAMS

        eval_keys = EVAL_PARAMS.get(task, set())
        est_params = {
            **{k: v for k, v in (algorithm.get("params") or {}).items() if k not in eval_keys},
            **est_params,
        }
    imports: set = set()
    args = ", ".join(
        f"{k}={_render_param_value(v, imports)}"
        for k, v in est_params.items()
        if v != ""
    )
    base_imports: list[str] = []
    if algorithm.get("user"):
        base_imports.extend(
            [
                "import sys",
                'sys.path.insert(0, "playground")  # user plugins live in playground/experiments',
                f"from {module_name} import {class_name}",
            ]
        )
    else:
        base_imports.append(f"from {module_name} import {class_name}")
    base_imports.extend(sorted(imports))

    if task == "forecasting":
        load_imports, load_body = _forecasting_load_block(dataset, dataset_id)
        split_lines = _forecasting_split_code_lines(eval_params)
        pre_imports, pre_lines = _script_preprocessor_blocks(spec, "forecasting")
        if algorithm.get("user"):
            _klass = import_estimator_class(algorithm["module"])
            _simple_contract = not callable(getattr(_klass, "get_params", None))
        else:
            _simple_contract = False
        if _simple_contract:
            predict_block = (
                "y_pred = est.predict(len(y_test))\n"
                "import pandas as pd\n"
                "y_pred = pd.Series(y_pred, index=y_test.index)"
            )
        else:
            predict_block = (
                "y_pred = est.predict(fh=list(range(1, len(y_test) + 1)))"
            )
        all_imports = _dedupe_lines([*base_imports, *load_imports, *pre_imports])
        body = [
            load_body,
            *split_lines,
            *pre_lines,
            f"est = {class_name}({args})",
            "est.fit(y_train)",
            predict_block,
            "print(y_pred)",
        ]
        return "\n".join(all_imports) + "\n\n" + "\n".join(body) + "\n"

    if task == "classification":
        load_imports, load_body = _panel_load_block(
            dataset, "sktime.datasets._single_problem_loaders.load_unit_test"
        )
        split_imports, split_lines = _panel_prep_code_blocks(eval_params, stratify=True)
        pre_imports, pre_lines = _script_preprocessor_blocks(spec, "panel")
        all_imports = _dedupe_lines(
            [
                *base_imports,
                *load_imports,
                *split_imports,
                *pre_imports,
                "from sklearn.metrics import accuracy_score, f1_score",
            ]
        )
        body = [
            load_body,
            *split_lines,
            *pre_lines,
            f"est = {class_name}({args})",
            "est.fit(X_train, y_train)",
            "y_pred = est.predict(X_test)",
            'print("accuracy", accuracy_score(y_test, y_pred))',
            'print("macro_f1", f1_score(y_test, y_pred, average="macro"))',
        ]
        return "\n".join(all_imports) + "\n\n" + "\n".join(body) + "\n"

    if task == "regression":
        load_imports, load_body = _panel_load_block(
            dataset, "sktime.datasets.load_covid_3month"
        )
        split_imports, split_lines = _panel_prep_code_blocks(eval_params, stratify=False)
        pre_imports, pre_lines = _script_preprocessor_blocks(spec, "panel")
        all_imports = _dedupe_lines(
            [
                *base_imports,
                *load_imports,
                *split_imports,
                *pre_imports,
                "from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score",
            ]
        )
        body = [
            load_body,
            *split_lines,
            *pre_lines,
            f"est = {class_name}({args})",
            "est.fit(X_train, y_train)",
            "y_pred = est.predict(X_test)",
            'print("mae", mean_absolute_error(y_test, y_pred))',
            'print("rmse", mean_squared_error(y_test, y_pred) ** 0.5)',
            'print("r2", r2_score(y_test, y_pred))',
        ]
        return "\n".join(all_imports) + "\n\n" + "\n".join(body) + "\n"

    if task == "clustering":
        load_imports, load_body = _panel_load_block(
            dataset, "sktime.datasets._single_problem_loaders.load_unit_test"
        )
        split_imports, split_lines = _panel_prep_code_blocks(eval_params, stratify=True)
        pre_imports, pre_lines = _script_preprocessor_blocks(spec, "panel")
        all_imports = _dedupe_lines(
            [
                *base_imports,
                *load_imports,
                *split_imports,
                *pre_imports,
                "from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score",
            ]
        )
        body = [
            load_body,
            *split_lines,
            *pre_lines,
            f"est = {class_name}({args})",
            "est.fit(X_train)",
            "y_pred = est.predict(X_test)",
            'print("ari", adjusted_rand_score(y_test, y_pred))',
            'print("nmi", normalized_mutual_info_score(y_test, y_pred))',
        ]
        return "\n".join(all_imports) + "\n\n" + "\n".join(body) + "\n"

    if task == "segmentation":
        load_imports, load_body = _anomaly_load_block(dataset, dataset_id)
        slice_lines = _anomaly_slice_code_lines(eval_params)
        pre_imports, pre_lines = _script_preprocessor_blocks(spec, "anomaly")
        all_imports = _dedupe_lines(
            [
                "import numpy as np",
                "import pandas as pd",
                *base_imports,
                *load_imports,
                *pre_imports,
            ]
        )
        body = [
            load_body,
            *slice_lines,
            *pre_lines,
            f"est = {class_name}({args})",
            'out = est.fit_predict(raw.to_frame("data"))',
            'print("detected change points / segments:")',
            "print(out)",
        ]
        return "\n".join(all_imports) + "\n\n" + "\n".join(body) + "\n"

    load_imports, load_body = _anomaly_load_block(dataset, dataset_id)
    slice_lines = _anomaly_slice_code_lines(eval_params)
    trf = _parse_optional_fraction(eval_params.get("train_fraction"), "train_fraction", allow_one=True)
    pre_imports, pre_lines = _script_preprocessor_blocks(
        spec, "anomaly_split" if (trf is not None and trf < 1.0) else "anomaly"
    )
    all_imports = _dedupe_lines(
        [
            "import numpy as np",
            "import pandas as pd",
            *base_imports,
            *load_imports,
            *pre_imports,
        ]
    )
    if trf is not None and trf < 1.0:
        run_lines = [
            f"split = max(4, min(len(raw) - 2, int(round(len(raw) * {trf!r}))))",
            "raw_train, raw = raw.iloc[:split].reset_index(drop=True), raw.iloc[split:].reset_index(drop=True)",
            "y_true = y_true[split:]",
            *pre_lines,
            f"est = {class_name}({args})",
            'est.fit(raw_train.to_frame("data"))',
            'out = est.predict(raw.to_frame("data"))',
        ]
    else:
        run_lines = [
            *pre_lines,
            f"est = {class_name}({args})",
            'out = est.fit_predict(raw.to_frame("data"))',
        ]
    body = [
        load_body,
        *slice_lines,
        *run_lines,
        "arr = np.asarray(out).ravel()",
        "pred = np.where(arr != 0)[0] if arr.size == len(raw) else np.array(arr, dtype=int)",
        "y_pred = np.zeros(len(raw), dtype=int)",
        "y_pred[pred[(pred >= 0) & (pred < len(raw))]] = 1",
        'print("detected", int(y_pred.sum()))',
    ]
    return "\n".join(all_imports) + "\n\n" + "\n".join(body) + "\n"


def _index_to_label(index) -> str:
    return str(index)


def _clean_number(value):
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        return None
    return round(value, 6)


def _format_metric(value) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _dependency_or_trace_error(exc: Exception) -> str:
    if isinstance(exc, ModuleNotFoundError):
        import re

        match = re.search(r"No module named ['\"]([^'\"]+)['\"]", str(exc))
        package = exc.name or (match.group(1) if match else str(exc))
        return (
            f"Missing dependency `{package}`. Install it in the playground environment, "
            f"e.g. `python3 -m pip install {package}` "
            f"(or `uv pip install --python .venv/bin/python {package}`)."
        )
    return f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=4)}"
