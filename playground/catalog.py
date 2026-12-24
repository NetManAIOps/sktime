"""Catalog and compatibility matrix for the local LibraryTS Playground."""

from __future__ import annotations

import ast
import datetime
import hashlib
import importlib
import importlib.util
import json
import math
import numbers
import os
import sys
import time
import urllib.request
import warnings
from collections import OrderedDict
from pathlib import Path


def _repo_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents):
        if (candidate / "sktime").is_dir() and (candidate / "pyproject.toml").exists():
            return candidate
    return here.parent


REPO_ROOT = _repo_root()

# Task-level evaluation parameters are not estimator hyperparameters; they
# configure the experiment (holdout size, anomaly threshold/window). Anything
# not listed here is forwarded to the selected estimator's constructor.
EVAL_PARAMS = {
    "forecasting": {
        "slice_start",
        "slice_end",
        "horizon",
        "context_window",
        "eval_mode",
        "rolling_window",
        "rolling_stride",
        "test_fraction",
        "train_fraction",
        "test_start_fraction",
        "test_end_fraction",
    },
    "classification": {
        "split_mode",
        "test_fraction",
        "cv_folds",
        "seed",
        "max_samples",
        "slice_start",
        "slice_end",
    },
    "regression": {
        "split_mode",
        "test_fraction",
        "cv_folds",
        "seed",
        "max_samples",
        "slice_start",
        "slice_end",
    },
    "clustering": {
        "fit_on",
        "split_mode",
        "test_fraction",
        "seed",
        "max_samples",
        "slice_start",
        "slice_end",
    },
    "anomaly_detection": {
        "threshold",
        "window",
        "slice_start",
        "slice_end",
        "eval_mode",
        "train_fraction",
        "test_fraction",
        "test_start_fraction",
        "test_end_fraction",
        "rolling_window",
        "rolling_step",
        "rolling_stride",
    },
    "segmentation": {
        "slice_start",
        "slice_end",
        "eval_mode",
        "rolling_window",
        "rolling_stride",
    },
    "causal": {
        "slice_start",
        "slice_end",
        "max_samples",
        "seed",
        "eval_mode",
        "rolling_window",
        "rolling_stride",
    },
    "transformation": {"slice_start", "slice_end"},
    "pairwise_distance": {"slice_start", "slice_end"},
}

# Typed descriptions of EVAL_PARAMS for UIs (the web form renders these).
# `group` controls placement in Playground Studio: "slice" | "split" | "eval".
EVAL_PARAM_SPECS = {
    "forecasting": [
        {"name": "slice_start", "group": "slice", "type": "int", "default": None,
         "help": "Start index (supports negative, e.g. -500 for last 500 rows; blank = start)"},
        {"name": "slice_end", "group": "slice", "type": "int", "default": None,
         "help": "End index exclusive (blank = end of series)"},
        {"name": "eval_mode", "group": "split", "type": "choice", "choices": ["single", "rolling", "walk_forward"], "default": "single",
         "help": "single = one-shot split; rolling = sliding/fixed lookback windows across test region; walk_forward = 1-step rolling update"},
        {"name": "horizon", "group": "split", "type": "int", "default": 12,
         "help": "Forecast steps per origin (overridden by test_fraction/train_fraction in single mode; per-window H in rolling mode)"},
        {"name": "rolling_window", "group": "split", "type": "int", "default": None,
         "help": "Rolling mode lookback window L (e.g. 36 = fixed 36-step input; 0/blank = expanding window or model seq_len)"},
        {"name": "rolling_stride", "group": "split", "type": "int", "default": None,
         "help": "Rolling mode step size S between origins (blank = horizon for non-overlapping, or 1 for batched LTSF models)"},
        {"name": "test_fraction", "group": "split", "type": "float", "default": None,
         "help": "Fraction of rows held out for test (e.g. 0.2 = 80/20 split; works in all eval modes)"},
        {"name": "train_fraction", "group": "split", "type": "float", "default": None,
         "help": "Fraction of rows used for training (e.g. 0.7; works in all eval modes)"},
        {"name": "test_start_fraction", "group": "split", "type": "float", "default": None,
         "help": "Start of explicit test region (fraction of rows, e.g. 0.6)"},
        {"name": "test_end_fraction", "group": "split", "type": "float", "default": None,
         "help": "End of explicit test region (fraction of rows, e.g. 0.8)"},
        {"name": "context_window", "group": "eval", "type": "int", "default": 0,
         "help": "Chart history zoom window (0 = full series; does not truncate training data)"},
    ],
    "classification": [
        {"name": "split_mode", "group": "split", "type": "choice", "choices": ["official", "custom", "kfold"], "default": "official",
         "help": "official = dataset's original train/test split; custom = stratified random re-split; kfold = stratified K-Fold CV"},
        {"name": "test_fraction", "group": "split", "type": "float", "default": None,
         "help": "Test split ratio when split_mode=custom (e.g. 0.2 or 0.3)"},
        {"name": "cv_folds", "group": "split", "type": "int", "default": 5,
         "help": "Number of CV folds K when split_mode=kfold (e.g. 3, 5, 10)"},
        {"name": "seed", "group": "split", "type": "int", "default": 42,
         "help": "Random seed for custom split, K-Fold CV, or subsampling"},
        {"name": "max_samples", "group": "slice", "type": "int", "default": None,
         "help": "Optional cap on total series instances (faster experiments on large UCR sets)"},
        {"name": "slice_start", "group": "slice", "type": "int", "default": None,
         "help": "Start time-step index inside each series (blank = 0)"},
        {"name": "slice_end", "group": "slice", "type": "int", "default": None,
         "help": "End time-step index inside each series (blank = full length)"},
    ],
    "regression": [
        {"name": "split_mode", "group": "split", "type": "choice", "choices": ["official", "custom", "kfold"], "default": "official",
         "help": "official = dataset's original train/test split; custom = random re-split; kfold = K-Fold CV"},
        {"name": "test_fraction", "group": "split", "type": "float", "default": None,
         "help": "Test split ratio when split_mode=custom (e.g. 0.2 or 0.3)"},
        {"name": "cv_folds", "group": "split", "type": "int", "default": 5,
         "help": "Number of CV folds K when split_mode=kfold (e.g. 3, 5, 10)"},
        {"name": "seed", "group": "split", "type": "int", "default": 42,
         "help": "Random seed for custom split, K-Fold CV, or subsampling"},
        {"name": "max_samples", "group": "slice", "type": "int", "default": None,
         "help": "Optional cap on total series instances"},
        {"name": "slice_start", "group": "slice", "type": "int", "default": None,
         "help": "Start time-step index inside each series"},
        {"name": "slice_end", "group": "slice", "type": "int", "default": None,
         "help": "End time-step index inside each series"},
    ],
    "clustering": [
        {"name": "fit_on", "group": "split", "type": "choice", "choices": ["train", "all"], "default": "train",
         "help": "train = fit on train and predict test; all = cluster train+test fused (paper protocol)"},
        {"name": "split_mode", "group": "split", "type": "choice", "choices": ["official", "custom"], "default": "official",
         "help": "official = original train/test split; custom = stratified random re-split"},
        {"name": "test_fraction", "group": "split", "type": "float", "default": None,
         "help": "Test split ratio when split_mode=custom"},
        {"name": "seed", "group": "split", "type": "int", "default": 42,
         "help": "Random seed for custom split or subsampling"},
        {"name": "max_samples", "group": "slice", "type": "int", "default": None,
         "help": "Optional cap on total series instances"},
        {"name": "slice_start", "group": "slice", "type": "int", "default": None,
         "help": "Start time-step index inside each series"},
        {"name": "slice_end", "group": "slice", "type": "int", "default": None,
         "help": "End time-step index inside each series"},
    ],
    "anomaly_detection": [
        {"name": "slice_start", "group": "slice", "type": "int", "default": None,
         "help": "Start index (supports negative, e.g. -500 for last 500 points)"},
        {"name": "slice_end", "group": "slice", "type": "int", "default": None,
         "help": "End index exclusive (blank = end of series)"},
        {"name": "eval_mode", "group": "split", "type": "choice", "choices": ["full", "split", "rolling"], "default": "full",
         "help": "full = unsupervised fit_predict on whole slice; split = fit prefix / score held-out region; rolling = sliding-window fit & score"},
        {"name": "train_fraction", "group": "split", "type": "float", "default": None,
         "help": "Fit prefix fraction in split/rolling mode (e.g. 0.5 = fit first 50%, score tail 50%)"},
        {"name": "test_fraction", "group": "split", "type": "float", "default": None,
         "help": "Held-out evaluation region fraction (e.g. 0.3 = score last 30%)"},
        {"name": "test_start_fraction", "group": "split", "type": "float", "default": None,
         "help": "Optional explicit start fraction of evaluation region (e.g. 0.5)"},
        {"name": "test_end_fraction", "group": "split", "type": "float", "default": None,
         "help": "Optional explicit end fraction of evaluation region (e.g. 0.9)"},
        {"name": "rolling_window", "group": "split", "type": "int", "default": None,
         "help": "Rolling mode fit lookback window L (e.g. 120; 0/blank = expanding fit window)"},
        {"name": "rolling_step", "group": "split", "type": "int", "default": None,
         "help": "Rolling mode scoring chunk size H per window (e.g. 60)"},
        {"name": "rolling_stride", "group": "split", "type": "int", "default": None,
         "help": "Rolling mode slide step S between windows (blank = H non-overlapping)"},
        {"name": "threshold", "group": "eval", "type": "float", "default": None,
         "help": "z-score threshold (threshold-detector)"},
        {"name": "window", "group": "eval", "type": "int", "default": None,
         "help": "rolling window (threshold-detector)"},
    ],
    "segmentation": [
        {"name": "slice_start", "group": "slice", "type": "int", "default": None,
         "help": "Start index (supports negative; ground-truth CPs shift automatically)"},
        {"name": "slice_end", "group": "slice", "type": "int", "default": None,
         "help": "End index exclusive (blank = end of series)"},
        {"name": "eval_mode", "group": "split", "type": "choice", "choices": ["full", "rolling"], "default": "full",
         "help": "full = segment entire slice; rolling = slide fixed window W across series and aggregate change points"},
        {"name": "rolling_window", "group": "split", "type": "int", "default": None,
         "help": "Rolling mode sliding window width W (e.g. 120)"},
        {"name": "rolling_stride", "group": "split", "type": "int", "default": None,
         "help": "Rolling mode slide step S between windows (blank = W/2)"},
    ],
    "causal": [
        {"name": "slice_start", "group": "slice", "type": "int", "default": None,
         "help": "Start row index before subsampling"},
        {"name": "slice_end", "group": "slice", "type": "int", "default": None,
         "help": "End row index exclusive before subsampling"},
        {"name": "eval_mode", "group": "split", "type": "choice", "choices": ["full", "rolling"], "default": "full",
         "help": "full = discover static DAG on slice; rolling = time-varying causal discovery across sliding windows"},
        {"name": "rolling_window", "group": "split", "type": "int", "default": None,
         "help": "Rolling mode sliding window width W rows (e.g. 300)"},
        {"name": "rolling_stride", "group": "split", "type": "int", "default": None,
         "help": "Rolling mode slide step S rows (blank = W/2)"},
        {"name": "max_samples", "group": "slice", "type": "int", "default": 2000,
         "help": "Subsample size (use full n for paper runs)"},
        {"name": "seed", "group": "slice", "type": "int", "default": 7,
         "help": "Subsampling seed"},
    ],
    "transformation": [
        {"name": "slice_start", "group": "slice", "type": "int", "default": None,
         "help": "Start index (e.g. 0; supports negative indices)"},
        {"name": "slice_end", "group": "slice", "type": "int", "default": None,
         "help": "End index exclusive (e.g. 60 for first 60 points)"},
    ],
    "pairwise_distance": [
        {"name": "slice_start", "group": "slice", "type": "int", "default": None,
         "help": "Start time-step index for both series"},
        {"name": "slice_end", "group": "slice", "type": "int", "default": None,
         "help": "End time-step index exclusive for both series"},
    ],
}

_ESTIMATOR_TYPES = {
    "forecaster": "forecasting",
    "classifier": "classification",
    "regressor": "regression",
    "clusterer": "clustering",
    "detector": "anomaly_detection",
}

_DISCOVERED_CACHE: list[dict] | None = None
_PREPROCESSOR_CACHE: list[dict] | None = None
_UCR_DATASETS_CACHE: list[dict] | None = None
_BUNDLED_SNAPSHOT_CACHE: dict | None = None
_CLASS_CACHE: dict[str, type] = {}

# Registry discovery (constructing every estimator, probing every transformer)
# costs ~50 s per process, so its results are also cached on disk, keyed by a
# fingerprint of everything they depend on. LIBRARYTS_NO_CACHE=1 disables it;
# LIBRARYTS_CACHE_DIR overrides the location.
_DISK_CACHE_SCHEMA = 3
_FINGERPRINT: str | None = None

BUNDLED_SNAPSHOT_PATH = Path(__file__).resolve().parent / "catalog_snapshot.json"
_SEGMENTATION_SUBTYPES = frozenset({"change_point", "segmentation"})

MAX_CUSTOM_DATASETS = 20
CUSTOM_DATASETS: OrderedDict[str, dict] = OrderedDict()
_RAW_DATASET_KEYS = frozenset(
    {"values", "labels", "series", "y", "y_true", "raw", "dataframe", "timestamps"}
)


def public_dataset_entry(entry: dict) -> dict:
    """Return a JSON-safe dataset metadata dict without raw array payloads."""
    return {
        k: v
        for k, v in entry.items()
        if not str(k).startswith("_") and k not in _RAW_DATASET_KEYS
    }


def register_custom_dataset(entry: dict) -> dict:
    """Register an in-memory custom or synthetic dataset (bounded LRU, max 20)."""
    if not isinstance(entry, dict):
        raise ValueError("Custom dataset entry must be a dict.")
    dataset_id = str(entry.get("id") or "").strip()
    if not dataset_id:
        raise ValueError("Custom dataset entry requires a non-empty `id`.")
    task = str(entry.get("task") or "").strip()
    if not task:
        raise ValueError("Custom dataset entry requires a non-empty `task`.")
    stored = dict(entry)
    stored["id"] = dataset_id
    stored.setdefault("name", dataset_id)
    stored.setdefault("source", "custom")
    stored.setdefault("enabled", True)
    stored.setdefault("online", False)
    if dataset_id in CUSTOM_DATASETS:
        CUSTOM_DATASETS.move_to_end(dataset_id)
    CUSTOM_DATASETS[dataset_id] = stored
    while len(CUSTOM_DATASETS) > MAX_CUSTOM_DATASETS:
        CUSTOM_DATASETS.popitem(last=False)
    return public_dataset_entry(stored)


def get_custom_dataset(dataset_id: str) -> dict | None:
    """Fetch a registered custom/synthetic dataset (including raw arrays)."""
    entry = CUSTOM_DATASETS.get(dataset_id)
    if entry is not None:
        CUSTOM_DATASETS.move_to_end(dataset_id)
    return entry


def list_custom_datasets(*, public: bool = True) -> list[dict]:
    """List registered custom/synthetic datasets."""
    entries = list(CUSTOM_DATASETS.values())
    if public:
        return [public_dataset_entry(entry) for entry in entries]
    return [dict(entry) for entry in entries]


def _disk_cache_dir() -> Path | None:
    if os.environ.get("LIBRARYTS_NO_CACHE"):
        return None
    override = os.environ.get("LIBRARYTS_CACHE_DIR")
    if override:
        return Path(override)
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "libraryts"


def _discovery_fingerprint() -> str:
    """Hash of what discovery depends on: Python, installed distributions,
    this file, and the sktime source tree (editable installs keep the same
    version while estimators change)."""
    global _FINGERPRINT
    if _FINGERPRINT is not None:
        return _FINGERPRINT
    import sysconfig

    digest = hashlib.sha256()
    digest.update(f"{_DISK_CACHE_SCHEMA}|{sys.version}|{sys.prefix}".encode())
    # Installed distributions = the *.dist-info / *.egg-info directory names
    # (they embed name and version). Listing them is ~1000x cheaper than
    # importlib.metadata.distributions(), which parses every METADATA file.
    names: set[str] = set()
    for key in ("purelib", "platlib"):
        root = sysconfig.get_paths().get(key)
        if root and os.path.isdir(root):
            with os.scandir(root) as entries:
                names.update(
                    entry.name
                    for entry in entries
                    if entry.name.endswith((".dist-info", ".egg-info"))
                )
    digest.update("\n".join(sorted(names)).encode())
    digest.update(Path(__file__).read_bytes())
    spec = importlib.util.find_spec("sktime")
    for root in (spec.submodule_search_locations or []) if spec else []:
        count, latest = 0, 0
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            for filename in filenames:
                if filename.endswith(".py"):
                    count += 1
                    latest = max(latest, os.stat(os.path.join(dirpath, filename)).st_mtime_ns)
        digest.update(f"{root}|{count}|{latest}".encode())
    _FINGERPRINT = digest.hexdigest()[:16]
    return _FINGERPRINT


def _disk_cache_path(name: str) -> Path | None:
    cache_dir = _disk_cache_dir()
    if cache_dir is None:
        return None
    return cache_dir / f"{name}-{_discovery_fingerprint()}.json"


def _read_disk_cache(name: str) -> list[dict] | None:
    try:
        path = _disk_cache_path(name)
        if path is None or not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, list) else None


def _write_disk_cache(name: str, rows: list[dict]) -> None:
    try:
        path = _disk_cache_path(name)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        for stale in path.parent.glob(f"{name}-*.json"):
            stale.unlink(missing_ok=True)
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(rows), encoding="utf-8")
        tmp.replace(path)
    except Exception:
        pass  # caching is best-effort; discovery results are still returned


def split_params(
    task: str, params: dict, algorithm: dict | None = None
) -> tuple[dict, dict]:
    """Split a flat param dict into (eval_params, estimator_params)."""
    eval_keys = set(EVAL_PARAMS.get(task, set()))
    if (
        task == "anomaly_detection"
        and algorithm is not None
        and not algorithm.get("curated")
    ):
        # `threshold` / `window` are eval params only for the curated
        # `threshold-detector`; registered detectors (e.g. BinarySegmentation)
        # use them as estimator constructor parameters.
        eval_keys.discard("threshold")
        eval_keys.discard("window")
    eval_params = {k: v for k, v in params.items() if k in eval_keys}
    est_params = {k: v for k, v in params.items() if k not in eval_keys}
    return eval_params, est_params


def curated_param_error(algorithm: dict, params: dict) -> str | None:
    """Message for params a curated algorithm would silently ignore, else None.

    Curated runners only read their advertised params plus the task's eval
    params; anything else (e.g. ``strategy`` for NaiveForecaster) used to be
    dropped without notice.
    """
    if not algorithm.get("curated"):
        return None
    allowed = (
        set(algorithm.get("params") or {})
        | set(algorithm.get("extra_params") or {})
        | EVAL_PARAMS.get(algorithm.get("task"), set())
    )
    unknown = sorted(k for k in (params or {}) if k not in allowed)
    if not unknown:
        return None
    return (
        f"{algorithm.get('class_name') or algorithm['name']} (curated) does not support "
        f"param(s) {unknown}; supported: {sorted(allowed)}."
    )


def import_estimator_class(module_path: str) -> type:
    """Import and cache an estimator class from a fully-qualified module path."""
    cached = _CLASS_CACHE.get(module_path)
    if cached is not None:
        return cached
    module_name, _, class_name = module_path.rpartition(".")
    klass = getattr(importlib.import_module(module_name), class_name)
    _CLASS_CACHE[module_path] = klass
    return klass


def _try_construct(klass: type) -> tuple[dict[str, float] | None, str | None]:
    """Return (numeric_params, None) or (None, error_message).

    An estimator is usable only if it can be constructed with its defaults
    (soft dependencies satisfied, no mandatory constructor argument).
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            instance = klass()
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    try:
        params = instance.get_params(deep=False)
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    numeric = {
        name: value
        for name, value in params.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }
    return numeric, None


HF_DATASET_ID = "Skyoung13/THU-ANM-DATASET"
HF_CONFIGS_FALLBACK = ["ETTm1", "ETTh1", "Exchange", "ILI", "NASDAQ", "Weather"]
# Backward-compatible alias for older imports.
HF_CONFIGS = HF_CONFIGS_FALLBACK
_HF_METADATA_CACHE: dict | None = None
_HF_CACHE_TTL_S = 7 * 24 * 3600


def hf_dataset_configs(allow_network: bool = True) -> list[str]:
    """Return THU-ANM configs discovered from Hugging Face, with fallback."""
    metadata = hf_metadata(allow_network=allow_network)
    configs = metadata.get("configs") or HF_CONFIGS_FALLBACK
    clean = sorted({str(config) for config in configs if str(config).strip()})
    return clean or list(HF_CONFIGS_FALLBACK)


def hf_datasets(allow_network: bool = True) -> list[dict]:
    """Build dataset entries for all discovered THU-ANM Hugging Face configs."""
    return [
        {
            "id": f"hf-{config.lower()}",
            "name": f"THU-ANM {config}",
            "task": "forecasting",
            "source": "huggingface",
            "hf_dataset": HF_DATASET_ID,
            "hf_config": config,
            "enabled": True,
            "online": True,
        }
        for config in hf_dataset_configs(allow_network=allow_network)
    ]


def all_datasets(allow_network: bool = True, include_ucr: bool = True) -> list[dict]:
    """Return local, session custom/synthetic, and dynamically discovered online datasets."""
    datasets = (
        list(DATASETS)
        + list_custom_datasets(public=True)
        + hf_datasets(allow_network=allow_network)
    )
    if include_ucr:
        datasets.extend(ucr_classification_datasets())
    return datasets

TASKS = [
    {
        "id": "forecasting",
        "label": "Forecasting",
        "description": "Forecast held-out future values and evaluate errors.",
    },
    {
        "id": "classification",
        "label": "Classification",
        "description": "Train a time-series classifier and evaluate test labels.",
    },
    {
        "id": "regression",
        "label": "Regression",
        "description": "Train a time-series regressor and evaluate numeric test targets.",
    },
    {
        "id": "clustering",
        "label": "Clustering",
        "description": "Cluster time series and compare clusters with known labels.",
    },
    {
        "id": "anomaly_detection",
        "label": "Anomaly Detection",
        "description": "Detect point, deep, and collective anomalies and compare with known labels.",
    },
    {
        "id": "segmentation",
        "label": "Segmentation & Change-Point",
        "description": "Detect regime change points and partition time series into homogeneous segments.",
    },
    {
        "id": "causal",
        "label": "Causal Discovery",
        "description": "Discover a causal graph from tabular/time-series data and "
        "score it against a ground-truth graph (SHD, edge precision/recall/F1).",
    },
    {
        "id": "transformation",
        "label": "Transform & Decompose",
        "description": "Inspect scaling, smoothing, differencing, decomposition, curve fitting, FFT, and ACF.",
    },
    {
        "id": "pairwise_distance",
        "label": "Pairwise Distance",
        "description": "Compare two time series with DTW alignment, SBD/NCC, SAX, CORT, dCOR, Granger, Kendall, or SMETS.",
    },
]

ENABLED_ALGORITHMS = [
    {
        "id": "naive-seasonal-last",
        "name": "NaiveForecaster",
        "task": "forecasting",
        "module": "sktime.forecasting.naive.NaiveForecaster",
        "enabled": True,
        "template": "NaiveForecaster(strategy='last', sp=seasonal_period)",
        "params": {"horizon": 12, "seasonal_period": 12, "context_window": 0},
    },
    {
        "id": "recursive-sma",
        "name": "RecursiveSMA",
        "task": "forecasting",
        "module": "sktime.transformations.series.summarize.WindowSummarizer",
        "enabled": True,
        "template": "RecursiveSMA(window=window)",
        "params": {"horizon": 24, "window": 5, "context_window": 0},
    },
    {
        "id": "summary-random-forest",
        "name": "SummaryClassifier",
        "task": "classification",
        "module": "sktime.classification.feature_based.SummaryClassifier",
        "enabled": True,
        "template": "SummaryClassifier(RandomForestClassifier(n_estimators=25))",
        "params": {"n_estimators": 25, "random_state": 7},
    },
    {
        "id": "summary-random-forest-regressor",
        "name": "SklearnRegressorPipeline",
        "task": "regression",
        "module": "sktime.regression.compose.SklearnRegressorPipeline",
        "enabled": True,
        "template": "SklearnRegressorPipeline(RandomForestRegressor(n_estimators=25), SummaryTransformer())",
        "params": {"n_estimators": 25, "random_state": 7},
    },
    {
        "id": "ts-kmeans",
        "name": "TimeSeriesKMeans",
        "task": "clustering",
        "module": "sktime.clustering.k_means.TimeSeriesKMeans",
        "enabled": True,
        "template": "TimeSeriesKMeans(n_clusters=n_clusters)",
        "params": {"n_clusters": 2, "random_state": 7},
    },
    {
        "id": "threshold-detector",
        "name": "ThresholdDetector",
        "task": "anomaly_detection",
        "module": "sktime.detection.naive.ThresholdDetector",
        "enabled": True,
        "subtype": "point_anomaly",
        "template": "ThresholdDetector(upper=threshold, lower=-threshold, mode='points')",
        "params": {"threshold": 2.0, "window": 24},
    },
]

_CAUSAL_ALGORITHMS = [
    {
        "id": "causal-notears",
        "name": "NOTEARS",
        "task": "causal",
        "module": "sktime.causal_discovery.notears.NOTEARS",
        "enabled": True,
        "template": "NOTEARS(lambda1=lambda1, w_threshold=w_threshold)",
        "params": {"lambda1": 0.05, "max_iter": 20, "w_threshold": 0.2, "max_samples": 10000},
    },
    {
        "id": "causal-pc",
        "name": "PC",
        "task": "causal",
        "module": "sktime.causal_discovery.pc.PC",
        "enabled": True,
        "python_dependencies": ["causal-learn"],
        "template": "PC(alpha=alpha)",
        "params": {"alpha": 0.01, "max_samples": 10000},
    },
    {
        "id": "causal-ges",
        "name": "GES",
        "task": "causal",
        "module": "sktime.causal_discovery.ges.GES",
        "enabled": True,
        "python_dependencies": ["causal-learn"],
        "template": "GES(score_func=score_func)",
        "params": {"max_samples": 10000},
        "extra_params": {"score_func": {"type": "str", "default": "local_score_BIC"}},
    },
    {
        "id": "causal-pcmci",
        "name": "PCMCI",
        "task": "causal",
        "module": "sktime.causal_discovery.pcmci.PCMCI",
        "enabled": True,
        "python_dependencies": ["tigramite"],
        "template": "PCMCI(max_lag=max_lag, alpha_level=alpha_level, pc_alpha=pc_alpha)",
        "params": {"max_lag": 3, "alpha_level": 0.01, "pc_alpha": 0.01, "max_samples": 2000},
    },
]

_COURSE_SPECIAL_ALGORITHMS = [
    # --- Lecture 2: Transform & Decompose ---
    {
        "id": "tx-minmax",
        "name": "MinMaxScaler",
        "task": "transformation",
        "module": "sktime.transformations.series.scale.MinMaxScaler",
        "enabled": True,
        "params": {},
    },
    {
        "id": "tx-standard",
        "name": "StandardScaler",
        "task": "transformation",
        "module": "sktime.transformations.series.scale.StandardScaler",
        "enabled": True,
        "params": {},
    },
    {
        "id": "tx-l2",
        "name": "L2 Normalizer",
        "task": "transformation",
        "module": "numpy.linalg.norm",
        "enabled": True,
        "params": {},
    },
    {
        "id": "tx-moving-average",
        "name": "MovingAverage (Backward/Forward/Centered)",
        "task": "transformation",
        "module": "sktime.transformations.series.moving_average.MovingAverageTransformer",
        "enabled": True,
        "params": {"window_length": 5},
    },
    {
        "id": "tx-differencer",
        "name": "Differencer",
        "task": "transformation",
        "module": "sktime.transformations.series.difference.Differencer",
        "enabled": True,
        "params": {"lags": 1},
    },
    {
        "id": "tx-log",
        "name": "LogTransformer",
        "task": "transformation",
        "module": "sktime.transformations.series.boxcox.LogTransformer",
        "enabled": True,
        "params": {"offset": 0.0},
    },
    {
        "id": "tx-classical-decomp",
        "name": "Classical Decomposition (Moving Average)",
        "task": "transformation",
        "module": "numpy.convolve",
        "enabled": True,
        "params": {"window_size": 8},
    },
    {
        "id": "tx-stl-decomp",
        "name": "STLTransformer (Decomposition)",
        "task": "transformation",
        "module": "sktime.transformations.series.detrend.STLTransformer",
        "enabled": True,
        "python_dependencies": ["statsmodels"],
        "params": {"sp": 12},
    },
    {
        "id": "tx-poly-fit",
        "name": "Polynomial Curve Fitting",
        "task": "transformation",
        "module": "numpy.polyfit",
        "enabled": True,
        "params": {"degree": 1},
    },
    {
        "id": "tx-power-fit",
        "name": "Power Curve Fitting (Log-Log)",
        "task": "transformation",
        "module": "numpy.polyfit",
        "enabled": True,
        "params": {"start_idx": 3},
    },
    {
        "id": "tx-fft",
        "name": "FFT Spectrum & Frequency Features",
        "task": "transformation",
        "module": "numpy.fft.rfft",
        "enabled": True,
        "params": {"sampling_rate": 1.0},
    },
    {
        "id": "tx-acf",
        "name": "Autocorrelation (ACF) & Stationarity",
        "task": "transformation",
        "module": "numpy.correlate",
        "enabled": True,
        "params": {"nlags": 36},
    },
    # --- Lecture 3: Pairwise Distance & Alignment ---
    {
        "id": "pw-dtw",
        "name": "DTW Alignment Path",
        "task": "pairwise_distance",
        "module": "sktime.distances.dtw_alignment_path",
        "enabled": True,
        "params": {},
    },
    {
        "id": "pw-sbd",
        "name": "SBD & NCC Profile",
        "task": "pairwise_distance",
        "module": "sktime.distances.sbd_distance",
        "enabled": True,
        "params": {},
    },
    {
        "id": "pw-sax",
        "name": "SAX Symbolic Distance",
        "task": "pairwise_distance",
        "module": "sktime.distances.sax_distance",
        "enabled": True,
        "params": {"word_size": 10, "alphabet_size": 5},
    },
    {
        "id": "pw-cort",
        "name": "CORT vs Pearson Correlation",
        "task": "pairwise_distance",
        "module": "sktime.distances.cort_coefficient",
        "enabled": True,
        "params": {},
    },
    {
        "id": "pw-dcor",
        "name": "Distance Correlation (dCOR1 / dCOR2)",
        "task": "pairwise_distance",
        "module": "sktime.distances.dcor1_distance",
        "enabled": True,
        "params": {"beta": 1.0},
    },
    {
        "id": "pw-granger",
        "name": "Granger Causality Test",
        "task": "pairwise_distance",
        "module": "sktime.distances.granger_distance",
        "enabled": True,
        "python_dependencies": ["statsmodels"],
        "params": {"maxlag": 4},
    },
    {
        "id": "pw-kendall",
        "name": "Kendall's Tau vs Pearson",
        "task": "pairwise_distance",
        "module": "sktime.dists_kernels.ScipyKernel",
        "enabled": True,
        "params": {},
    },
    {
        "id": "pw-smoothing",
        "name": "Smoothing Before/After Euclidean",
        "task": "pairwise_distance",
        "module": "sktime.transformations.series.moving_average.MovingAverageTransformer",
        "enabled": True,
        "params": {"window_length": 7},
    },
    {
        "id": "pw-vector",
        "name": "Dot Product & Cosine Similarity",
        "task": "pairwise_distance",
        "module": "sktime.distances.dot_distance",
        "enabled": True,
        "params": {},
    },
    {
        "id": "pw-smets",
        "name": "SMETS Unequal-Dimension MTS Distance",
        "task": "pairwise_distance",
        "module": "sktime.distances.smets_distance",
        "enabled": True,
        "params": {"p_norm": 2},
        "extra_params": {"uts_metric": {"type": "str", "default": "linear"}},
    },
]

_DEP_IMPORT_ALIASES = {
    "scikit-learn": "sklearn",
    "scikit-base": "skbase",
    "scikit-optimize": "skopt",
    "scikit-posthocs": "scikit_posthocs",
    "hydra-core": "hydra",
    "pytorch-forecasting": "pytorch_forecasting",
    "dtw-python": "dtw",
    "pyyaml": "yaml",
    "python-dateutil": "dateutil",
    "causal-learn": "causallearn",
    "pykan": "kan",
}

for _entry in [*_CAUSAL_ALGORITHMS, *_COURSE_SPECIAL_ALGORITHMS]:
    _deps = _entry.get("python_dependencies") or []
    _missing = next(
        (
            dep
            for dep in _deps
            if importlib.util.find_spec(
                _DEP_IMPORT_ALIASES.get(dep, dep.replace("-", "_"))
            )
            is None
        ),
        None,
    )
    if _missing is not None:
        _entry["enabled"] = False
        _entry["disabled_reason"] = f"Missing dependency `{_missing}`"

ENABLED_ALGORITHMS.extend(_CAUSAL_ALGORITHMS)
ENABLED_ALGORITHMS.extend(_COURSE_SPECIAL_ALGORITHMS)

for _entry in ENABLED_ALGORITHMS:
    _entry.setdefault("curated", True)
    _entry.setdefault("class_name", _entry["module"].rsplit(".", 1)[1])

PREPROCESSORS = [
    {
        "id": "none",
        "name": "Identity / none",
        "task": "all",
        "module": None,
        "enabled": True,
        "curated": True,
        "params": {},
    }
]

DATASETS = [
    {
        "id": "airline",
        "name": "Airline",
        "task": "forecasting",
        "source": "local",
        "loader": "sktime.datasets.load_airline",
        "enabled": True,
        "default": True,
    },
    {
        "id": "shampoo-sales",
        "name": "ShampooSales",
        "task": "forecasting",
        "source": "local",
        "loader": "sktime.datasets.load_shampoo_sales",
        "enabled": True,
    },
    {
        "id": "lynx",
        "name": "Lynx",
        "task": "forecasting",
        "source": "local",
        "loader": "sktime.datasets.load_lynx",
        "enabled": True,
    },
    {
        "id": "unit-test",
        "name": "UnitTest",
        "task": "classification",
        "source": "local",
        "loader": "sktime.datasets._single_problem_loaders.load_unit_test",
        "enabled": True,
        "default": True,
    },
    {
        "id": "arrow-head",
        "name": "ArrowHead",
        "task": "classification",
        "source": "local",
        "loader": "sktime.datasets.load_arrow_head",
        "enabled": True,
    },
    {
        "id": "italy-power-demand",
        "name": "ItalyPowerDemand",
        "task": "classification",
        "source": "local",
        "loader": "sktime.datasets.load_italy_power_demand",
        "enabled": True,
    },
    {
        "id": "gunpoint",
        "name": "GunPoint",
        "task": "classification",
        "source": "local",
        "loader": "sktime.datasets.load_gunpoint",
        "enabled": True,
    },
    {
        "id": "basic-motions",
        "name": "BasicMotions (multivariate 6D)",
        "task": "classification",
        "source": "local",
        "loader": "sktime.datasets.load_basic_motions",
        "enabled": True,
    },
    {
        "id": "osu-leaf",
        "name": "OSULeaf",
        "task": "classification",
        "source": "local",
        "loader": "sktime.datasets.load_osuleaf",
        "enabled": True,
    },
    {
        "id": "japanese-vowels",
        "name": "JapaneseVowels (12D, unequal length)",
        "task": "classification",
        "source": "local",
        "loader": "sktime.datasets.load_japanese_vowels",
        "enabled": True,
    },
    {
        "id": "acsf1",
        "name": "ACSF1",
        "task": "classification",
        "source": "local",
        "loader": "sktime.datasets.load_acsf1",
        "enabled": True,
    },
    {
        "id": "plaid",
        "name": "PLAID (unequal length)",
        "task": "classification",
        "source": "local",
        "loader": "sktime.datasets.load_plaid",
        "enabled": True,
    },
    {
        "id": "covid-3month",
        "name": "Covid3Month",
        "task": "regression",
        "source": "local",
        "loader": "sktime.datasets.load_covid_3month",
        "enabled": True,
        "default": True,
    },
    {
        "id": "tecator",
        "name": "Tecator",
        "task": "regression",
        "source": "local",
        "loader": "sktime.datasets.load_tecator",
        "enabled": True,
    },
    {
        "id": "unit-test-cl",
        "name": "UnitTest (labels for ARI)",
        "task": "clustering",
        "source": "local",
        "loader": "sktime.datasets._single_problem_loaders.load_unit_test",
        "enabled": True,
        "default": True,
    },
    {
        "id": "arrow-head-cl",
        "name": "ArrowHead (labels for ARI)",
        "task": "clustering",
        "source": "local",
        "loader": "sktime.datasets.load_arrow_head",
        "enabled": True,
    },
    {
        "id": "gunpoint-cl",
        "name": "GunPoint (labels for ARI)",
        "task": "clustering",
        "source": "local",
        "loader": "sktime.datasets.load_gunpoint",
        "enabled": True,
    },
    {
        "id": "lec4-kshape-shapes",
        "name": "k-Shape 3-Cluster Shapes (12×32)",
        "task": "clustering",
        "source": "local",
        "loader": "sktime.datasets.load_kshape_shapes",
        "single_split": True,
        "enabled": True,
    },
    {
        "id": "yahoo",
        "name": "Yahoo Anomaly",
        "task": "anomaly_detection",
        "source": "local",
        "path": "sktime/datasets/data/yahoo/yahoo.csv",
        "enabled": True,
        "default": True,
    },
    {
        "id": "mitdb",
        "name": "MIT-BIH ECG Anomaly",
        "task": "anomaly_detection",
        "source": "local",
        "path": "sktime/datasets/data/mitdb/mitdb.csv",
        "enabled": True,
    },
    {
        "id": "lec5-square-trend",
        "name": "Square Wave + Trend Segmentation (336 pts, 7 CPs)",
        "task": "segmentation",
        "source": "local",
        "segmentation_loader": "sktime.datasets.load_square_trend_segmentation",
        "enabled": True,
        "default": True,
    },
    {
        "id": "gunpoint-seg",
        "name": "GunPoint Segmentation (1,875 pts, 1 CP)",
        "task": "segmentation",
        "source": "local",
        "segmentation_loader": "sktime.datasets.load_gun_point_segmentation",
        "enabled": True,
    },
    {
        "id": "electric-devices-seg",
        "name": "Electric Devices Segmentation (11,532 pts, 4 CPs)",
        "task": "segmentation",
        "source": "local",
        "segmentation_loader": "sktime.datasets.load_electric_devices_segmentation",
        "enabled": True,
    },
    {
        "id": "tsb-yahoo",
        "name": "TSB-UAD YAHOO (367 series)",
        "task": "anomaly_detection",
        "source": "tsb_uad",
        "series_dir": "TSB-UAD-Public/YAHOO",
        "enabled": True,
    },
    {
        "id": "tsb-mitdb",
        "name": "TSB-UAD MITDB (32 series)",
        "task": "anomaly_detection",
        "source": "tsb_uad",
        "series_dir": "TSB-UAD-Public/MITDB",
        "enabled": True,
    },
    {
        "id": "tsb-nab",
        "name": "TSB-UAD NAB (58 series)",
        "task": "anomaly_detection",
        "source": "tsb_uad",
        "series_dir": "TSB-UAD-Public/NAB",
        "enabled": True,
    },
    {
        "id": "tsb-dodgers",
        "name": "TSB-UAD Dodgers (1 series)",
        "task": "anomaly_detection",
        "source": "tsb_uad",
        "series_dir": "TSB-UAD-Public/Dodgers",
        "enabled": True,
    },
    {
        "id": "tsb-occupancy",
        "name": "TSB-UAD Occupancy (10 series)",
        "task": "anomaly_detection",
        "source": "tsb_uad",
        "series_dir": "TSB-UAD-Public/Occupancy",
        "enabled": True,
    },
    {
        "id": "tsb-mgab",
        "name": "TSB-UAD MGAB (10 series)",
        "task": "anomaly_detection",
        "source": "tsb_uad",
        "series_dir": "TSB-UAD-Public/MGAB",
        "enabled": True,
    },
    {
        "id": "tsb-genesis",
        "name": "TSB-UAD Genesis (6 series)",
        "task": "anomaly_detection",
        "source": "tsb_uad",
        "series_dir": "TSB-UAD-Public/Genesis",
        "enabled": True,
    },
    {
        "id": "causal-sachs",
        "name": "Sachs (bnlearn, true DAG)",
        "task": "causal",
        "source": "local",
        "loader": "sktime.datasets.load_sachs",
        "true_graph": True,
        "enabled": True,
        "default": True,
    },
    {
        "id": "causal-sachs-cont",
        "name": "Sachs continuous (7466×11, 20-edge DAG)",
        "task": "causal",
        "source": "local",
        "loader": "domain_runners.load_sachs_continuous",
        "true_graph": True,
        "enabled": True,
    },
    {
        "id": "causal-alarm",
        "name": "ALARM (bnlearn, true DAG)",
        "task": "causal",
        "source": "local",
        "loader": "sktime.datasets.load_alarm",
        "true_graph": True,
        "enabled": True,
    },
    {
        "id": "causal-asia",
        "name": "Asia (bnlearn, true DAG)",
        "task": "causal",
        "source": "local",
        "loader": "sktime.datasets.load_asia",
        "true_graph": True,
        "enabled": True,
    },
    {
        "id": "causal-macroeconomic",
        "name": "US Macroeconomic 5-Var (standardized)",
        "task": "causal",
        "source": "local",
        "loader": "course_runners.load_macroeconomic_causal",
        "true_graph": False,
        "enabled": importlib.util.find_spec("statsmodels") is not None,
    },
    {
        "id": "lec9-pc-collider",
        "name": "PC Collider (AdSpend -> Demand <- Weather)",
        "task": "causal",
        "source": "local",
        "loader": "sktime.datasets.load_pc_collider",
        "true_graph": True,
        "enabled": True,
    },
    {
        "id": "lec9-ges-5node",
        "name": "GES 5-Node Small Sample (n=80)",
        "task": "causal",
        "source": "local",
        "loader": "sktime.datasets.load_ges_demo",
        "true_graph": True,
        "enabled": True,
    },
    {
        "id": "lec9-pcmci-chain",
        "name": "PCMCI Lagged Propagation Chain (n=210)",
        "task": "causal",
        "source": "local",
        "loader": "sktime.datasets.load_pcmci_chain",
        "true_graph": True,
        "lagged": True,
        "enabled": True,
    },
    # --- Lecture 2: Transform & Decompose built-in datasets ---
    {
        "id": "tx-airline-60",
        "name": "Airline (first 60 months)",
        "task": "transformation",
        "source": "local",
        "loader": "sktime.datasets.load_airline",
        "enabled": True,
        "default": True,
    },
    {
        "id": "tx-airline-80",
        "name": "Airline (first 80 months)",
        "task": "transformation",
        "source": "local",
        "loader": "sktime.datasets.load_airline",
        "enabled": True,
    },
    {
        "id": "tx-airline",
        "name": "Airline (full 144 months)",
        "task": "transformation",
        "source": "local",
        "loader": "sktime.datasets.load_airline",
        "enabled": True,
    },
    {
        "id": "tx-etth-display",
        "name": "ETTh Display Subsequence (112 pts)",
        "task": "transformation",
        "source": "local",
        "loader": "sktime.datasets.load_etth_display",
        "enabled": True,
    },
    {
        "id": "tx-oil-display",
        "name": "Oil Price Segment (oil[810:850], 40 pts)",
        "task": "transformation",
        "source": "local",
        "loader": "sktime.datasets.load_oil_display",
        "enabled": True,
    },
    {
        "id": "tx-co2-monthly",
        "name": "Mauna Loa CO2 Monthly",
        "task": "transformation",
        "source": "local",
        "loader": "sktime.datasets.load_co2_monthly",
        "enabled": importlib.util.find_spec("statsmodels") is not None,
    },
    # --- Lecture 3: Pairwise Distance built-in datasets ---
    {
        "id": "pw-dtw-shift",
        "name": "Shifted Sine Pulse Pair (DTW, len=40)",
        "task": "pairwise_distance",
        "source": "local",
        "loader": "sktime.datasets.load_dtw_shift_pair",
        "enabled": True,
        "default": True,
    },
    {
        "id": "pw-sbd-shift",
        "name": "Scaled & Shifted Shape Pair (y1 vs y2, len=1024)",
        "task": "pairwise_distance",
        "source": "local",
        "loader": "sktime.datasets.load_sbd_shift_pair",
        "enabled": True,
    },
    {
        "id": "pw-sbd-flip",
        "name": "Inverted Shape Pair (y2 vs y3, len=1024)",
        "task": "pairwise_distance",
        "source": "local",
        "loader": "sktime.datasets.load_sbd_shift_pair",
        "enabled": True,
    },
    {
        "id": "pw-sax-sincos",
        "name": "Noisy Sine vs Cosine Pair (SAX, len=100)",
        "task": "pairwise_distance",
        "source": "local",
        "loader": "sktime.datasets.load_sax_sincos_pair",
        "enabled": True,
    },
    {
        "id": "pw-cort-step",
        "name": "Opposing Step Pair (CORT vs Pearson, len=50)",
        "task": "pairwise_distance",
        "source": "local",
        "loader": "sktime.datasets.load_cort_step_pair",
        "enabled": True,
    },
    {
        "id": "pw-dcor-linear",
        "name": "Linearly Correlated Pair (dCOR, len=50)",
        "task": "pairwise_distance",
        "source": "local",
        "loader": "sktime.datasets.load_dcor_linear_pair",
        "enabled": True,
    },
    {
        "id": "pw-chicken-egg",
        "name": "Chicken & Egg First-Diff (Granger, len=39)",
        "task": "pairwise_distance",
        "source": "local",
        "loader": "sktime.datasets.load_chicken_egg",
        "enabled": True,
    },
    {
        "id": "pw-delhi-climate",
        "name": "Daily Delhi Climate Temp vs Pressure (len=114)",
        "task": "pairwise_distance",
        "source": "local",
        "loader": "sktime.datasets.load_daily_delhi_climate",
        "enabled": True,
    },
    {
        "id": "pw-smoothing-noise",
        "name": "Impulsive Noise Pair (7-MA Smoothing, len=128)",
        "task": "pairwise_distance",
        "source": "local",
        "loader": "sktime.datasets.load_smoothing_noise_pair",
        "enabled": True,
    },
    {
        "id": "pw-vector-5pt",
        "name": "5-Point Vector Pair (Dot / Cosine)",
        "task": "pairwise_distance",
        "source": "local",
        "loader": "sktime.datasets.load_vector_similarity_pair",
        "enabled": True,
    },
    {
        "id": "pw-smets-mts",
        "name": "Unequal-Dim MTS Pair (3D vs 4D, len=200)",
        "task": "pairwise_distance",
        "source": "local",
        "loader": "sktime.datasets.load_smets_mts_pair",
        "enabled": True,
    },
]


# UCR/UEA datasets exposed for clustering (full dataset, labels for ARI/NMI).
_UCR_CLUSTERING_NAMES = ["Adiac", "BME", "Beef", "BeetleFly", "BirdChicken", "CBF", "Car", "Chinatown", "Coffee", "Computers", "CricketX", "DiatomSizeReduction", "ECG200", "ECGFiveDays", "Earthquakes", "FaceFour", "FiftyWords", "Fish", "Ham", "Herring", "ItalyPowerDemand", "Lightning2", "Lightning7", "Meat", "MedicalImages", "MiddlePhalanxOutlineCorrect", "MoteStrain", "OSULeaf", "OliveOil", "Plane", "ProximalPhalanxOutlineCorrect", "ShapeletSim", "SonyAIBORobotSurface1", "Strawberry", "SwedishLeaf", "Symbols", "SyntheticControl", "ToeSegmentation1", "Trace", "TwoLeadECG", "Wine"]
DATASETS.extend(
    {
        "id": f"{name.lower()}-cl",
        "name": f"{name} (labels for ARI)",
        "task": "clustering",
        "source": "ucr_uea",
        "loader": "sktime.datasets.load_UCR_UEA_dataset",
        "ucr_name": name,
        "enabled": True,
        "online": True,
    }
    for name in _UCR_CLUSTERING_NAMES
)


def _load_ucr_tags_fast() -> dict[str, dict] | None:
    """Read UCR/UEA static tags without importing heavy sktime modules (<3 ms)."""
    tags_file = (
        REPO_ROOT
        / "sktime"
        / "datasets"
        / "classification"
        / "ucr_uea_archive"
        / "_tags.py"
    )
    if not tags_file.is_file():
        spec = importlib.util.find_spec("sktime")
        for loc in (spec.submodule_search_locations or []) if spec else []:
            cand = (
                Path(loc)
                / "datasets"
                / "classification"
                / "ucr_uea_archive"
                / "_tags.py"
            )
            if cand.is_file():
                tags_file = cand
                break
    if not tags_file.is_file():
        return None
    try:
        tree = ast.parse(tags_file.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "DATASET_TAGS":
                        parsed = ast.literal_eval(node.value)
                        if isinstance(parsed, dict) and parsed:
                            return parsed
    except Exception:
        return None
    return None


def ucr_classification_datasets() -> list[dict]:
    """Discover all 162 UCR/UEA classification datasets without heavy imports."""
    global _UCR_DATASETS_CACHE
    if _UCR_DATASETS_CACHE is not None:
        return [dict(item) for item in _UCR_DATASETS_CACHE]

    tags_map = _load_ucr_tags_fast()
    if tags_map:
        names = sorted(tags_map.keys())
    else:
        snap = _load_bundled_snapshot()
        snap_ucr = snap.get("ucr_datasets") if isinstance(snap, dict) else None
        if isinstance(snap_ucr, list) and snap_ucr:
            _UCR_DATASETS_CACHE = [dict(item) for item in snap_ucr]
            return [dict(item) for item in _UCR_DATASETS_CACHE]
        names = _read_disk_cache("ucr-names")
        if names is None:
            try:
                from sktime.datasets import UCRUEADataset

                names = sorted(UCRUEADataset.list_all())
            except Exception:
                return []
            _write_disk_cache("ucr-names", names)
        tags_map = {}

    rows = []
    for name in names:
        meta = tags_map.get(name) or {}
        entry = {
            "id": f"ucr-{name.lower()}",
            "name": f"UCR/UEA {name}",
            "task": "classification",
            "source": "ucr_uea",
            "loader": "sktime.datasets.load_UCR_UEA_dataset",
            "ucr_name": name,
            "enabled": True,
            "online": True,
        }
        if meta:
            entry["n_classes"] = meta.get("n_classes")
            entry["n_instances_train"] = meta.get("n_instances_train")
            entry["n_instances_test"] = meta.get("n_instances_test")
            entry["is_univariate"] = meta.get("is_univariate")
        rows.append(entry)
    _UCR_DATASETS_CACHE = rows
    return [dict(item) for item in rows]


def dependency_status() -> dict:
    """Return availability of runtime dependencies."""
    modules = {
        "numpy": "numpy",
        "pandas": "pandas",
        "scipy": "scipy",
        "scikit-base": "skbase",
        "scikit-learn": "sklearn",
        "huggingface-hub": "huggingface_hub",
        "pyarrow": "pyarrow",
    }
    status = {}
    for package, module_name in modules.items():
        found = importlib.util.find_spec(module_name) is not None
        status[package] = {"available": found}
        if not found:
            status[package]["install_hint"] = _install_hint(package)
    return status


def _install_hint(package: str) -> str:
    if package in {"huggingface-hub", "pyarrow"}:
        return "python3 -m pip install huggingface-hub pyarrow"
    return "python3 -m pip install -e ."


def _dep_distribution_name(spec: str) -> str:
    import re

    return re.split(r"[>=<!~;\[\s]", spec.strip(), 1)[0].strip()


def _dep_marker_applies(spec: str) -> bool:
    if ";" not in spec:
        return True
    try:
        from packaging.markers import Marker

        return Marker(spec.split(";", 1)[1].strip()).evaluate()
    except Exception:
        return True


def _missing_python_dependency(deps, _spec_cache: dict | None = None) -> str | None:
    """Return the first declared dependency that is not importable, or None."""
    if not deps:
        return None
    if isinstance(deps, str):
        deps = [deps]

    def _has_module(mod: str) -> bool:
        if _spec_cache is not None and mod in _spec_cache:
            return _spec_cache[mod]
        found = importlib.util.find_spec(mod) is not None
        if _spec_cache is not None:
            _spec_cache[mod] = found
        return found

    for spec in deps:
        if isinstance(spec, (list, tuple)):
            candidates = [s for s in spec if isinstance(s, str) and _dep_marker_applies(s)]
            if candidates and not any(
                _has_module(
                    _DEP_IMPORT_ALIASES.get(_dep_distribution_name(s), _dep_distribution_name(s).replace("-", "_"))
                )
                for s in candidates
            ):
                return _dep_distribution_name(candidates[0])
            continue
        if not isinstance(spec, str) or not _dep_marker_applies(spec):
            continue
        name = _dep_distribution_name(spec)
        module = _DEP_IMPORT_ALIASES.get(name, name.replace("-", "_"))
        if not _has_module(module):
            return name
    return None


def _detector_subtype(name: str, module: str) -> str:
    """Classify a detector into a task-aligned subtype.

    Subtypes ``change_point`` and ``segmentation`` route to the dedicated
    ``segmentation`` task; ``point_anomaly``, ``deep_anomaly``,
    ``collective_anomaly``, and ``other`` stay in ``anomaly_detection``.
    """
    text = f"{name} {module}".lower()
    if any(
        k in text
        for k in (
            "changepoint",
            "change_point",
            "binseg",
            "binarysegmentation",
            "pelt",
            "clasp",
            "mle_binseg",
            "optimal_partition",
            "moving_window",
            "seeded",
            "_zero_cp",
            "_dummy_regular_cp",
        )
    ):
        return "change_point"
    if any(
        k in text
        for k in (
            "segment",
            "ggs",
            "hmm",
            "fluss",
            "clust",
            "wclust",
            "_zero_seg",
            "igts",
        )
    ):
        return "segmentation"
    if any(k in text for k in ("capa", "mvcapa")):
        return "collective_anomaly"
    if "adapters.devad" not in text and any(
        k in text
        for k in (
            "anomalytransformer",
            "anomaly_transformer",
            "beatgan",
            "couta",
            "dagmm",
            "donut",
            "fcvae",
            "fits",
            "kanad",
            "kan_ad",
            "lstmad",
            "lstm_ad",
            "moderntcn",
            "modern_tcn",
            "omnianomaly",
            "omni_anomaly",
            "timesnet",
            "tranad",
            "usad",
        )
    ):
        return "deep_anomaly"
    if any(
        k in text
        for k in (
            "threshold",
            "outlier",
            "anomal",
            "stray",
            "lof",
            "iforest",
            "isolation",
            "pyod",
            "devad",
            "knn",
            "mcd",
            "cblof",
            "cof",
            "abod",
            "sod",
            "subsequence",
            "sub_pca",
            "subpca",
            "kmeansad",
            "kmeans_ad",
            "matrixprofile",
            "stumpy",
            "sigma",
            "ecod",
            "copod",
            "hbos",
            "ocsvm",
        )
    ):
        return "point_anomaly"
    return "other"


def _detector_task_for_subtype(subtype: str) -> str:
    return "segmentation" if subtype in _SEGMENTATION_SUBTYPES else "anomaly_detection"


def _is_missing_args_error(err: str) -> bool:
    """True when construction failed only due to missing required arguments."""
    return "required positional argument" in err


_ESTIMATOR_PARAM_HINTS = (
    "forecaster",
    "forecasters",
    "classifier",
    "classifiers",
    "regressor",
    "regressors",
    "clusterer",
    "clusterers",
    "detector",
    "detectors",
    "transformer",
    "transformers",
    "estimator",
    "estimators",
    "steps",
    "base_estimator",
)


def _looks_like_estimator_param(name: str) -> bool:
    n = name.lower()
    return any(
        n == hint or n.endswith("_" + hint) or n.endswith(hint + "s")
        for hint in _ESTIMATOR_PARAM_HINTS
    )


def _constructor_param_info(klass) -> tuple[list[str], dict, list[str]]:
    """Inspect ``__init__``: (required params, numeric defaults, estimator params).

    Estimator-typed params (by name heuristic) are the ones a nested spec can
    fill with ``{"estimator": {...}}`` — see runners._build_estimator.
    """
    import inspect

    try:
        sig = inspect.signature(klass.__init__)
    except (TypeError, ValueError):
        return [], {}, []
    required: list[str] = []
    numeric: dict = {}
    est_names: list[str] = []
    for pname, param in sig.parameters.items():
        if pname == "self" or param.kind in (param.VAR_KEYWORD, param.VAR_POSITIONAL):
            continue
        if _looks_like_estimator_param(pname):
            est_names.append(pname)
        if param.default is inspect.Parameter.empty:
            required.append(pname)
        elif isinstance(param.default, (int, float)) and not isinstance(param.default, bool):
            numeric[pname] = param.default
    return required, numeric, est_names


def _extra_param_specs(klass) -> dict:
    """Non-numeric scalar constructor defaults (bool/str/None) for typed UIs.

    ``params`` only carries numeric defaults; these are the knobs it hides,
    e.g. ``kernel='rbf'``, ``rocket_transform='minirocket'``, ``distance``.
    Estimator-typed params are excluded (they need nested specs).
    """
    import inspect

    try:
        sig = inspect.signature(klass.__init__)
    except (TypeError, ValueError):
        return {}
    extra: dict = {}
    for pname, param in sig.parameters.items():
        if pname == "self" or pname.startswith("_"):
            continue
        if param.kind in (param.VAR_KEYWORD, param.VAR_POSITIONAL):
            continue
        if _looks_like_estimator_param(pname):
            continue
        default = param.default
        if default is inspect.Parameter.empty:
            continue
        if isinstance(default, bool):
            extra[pname] = {"type": "bool", "default": default}
        elif isinstance(default, str):
            extra[pname] = {"type": "str", "default": default}
        elif default is None:
            extra[pname] = {"type": "optional", "default": None}
    return extra


def discover_registered_algorithms() -> list[dict]:
    """Discover sktime estimators and enable the default-constructible ones.

    An estimator is enabled when it can be constructed with its defaults
    (soft dependencies satisfied, no mandatory argument). Enabled estimators
    expose their numeric scalar hyperparameters for the UI to render; the rest
    are reported as disabled with a reason. Results are cached per process.
    """
    global _DISCOVERED_CACHE
    if _DISCOVERED_CACHE is not None:
        return _DISCOVERED_CACHE
    cached = _read_disk_cache("algorithms")
    if cached is not None:
        _DISCOVERED_CACHE = cached
        return cached

    try:
        from sktime.registry import all_estimators
    except Exception as exc:
        _DISCOVERED_CACHE = [
            {
                "id": "registry-unavailable",
                "name": "sktime registry unavailable",
                "task": "all",
                "enabled": False,
                "disabled_reason": f"{type(exc).__name__}: {exc}",
            }
        ]
        return _DISCOVERED_CACHE

    curated_names = {item["name"] for item in ENABLED_ALGORITHMS}
    discovered: list[dict] = []

    for estimator_type, task in _ESTIMATOR_TYPES.items():
        try:
            rows = all_estimators(
                estimator_types=estimator_type,
                return_tags=["python_dependencies"],
            )
        except Exception as exc:
            discovered.append(
                {
                    "id": f"{estimator_type}-registry-error",
                    "name": f"{estimator_type} registry error",
                    "task": task,
                    "enabled": False,
                    "disabled_reason": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        native_detectors: dict[str, str] = {}
        if estimator_type == "detector":
            for r in rows:
                r_name, r_klass = r[0], r[1]
                r_mod = getattr(r_klass, "__module__", "")
                if r_mod.startswith("sktime.detection.") and not r_mod.startswith(
                    "sktime.detection.adapters."
                ):
                    native_detectors[r_name.lower()] = r_name

        for row in rows:
            name, klass = row[0], row[1]
            if name in curated_names:
                continue
            deps = row[2] if len(row) > 2 else None
            module_path = f"{klass.__module__}.{klass.__name__}"
            params, err = _try_construct(klass)
            subtype = None
            actual_task = task
            if estimator_type == "detector":
                subtype = _detector_subtype(name, module_path)
                actual_task = _detector_task_for_subtype(subtype)
            base = {
                "id": f"registered-{actual_task}-{name}",
                "name": name,
                "task": actual_task,
                "module": module_path,
                "class_name": klass.__name__,
                "curated": False,
                "python_dependencies": deps,
            }
            if estimator_type == "detector":
                base["subtype"] = subtype
                if klass.__module__ == "sktime.detection.adapters.devad":
                    base["legacy"] = True
                    stem = name
                    if stem.startswith("DevAD"):
                        stem = stem[len("DevAD"):]
                    if stem.endswith("Detector"):
                        stem = stem[:-len("Detector")]
                    native_name = native_detectors.get(stem.lower())
                    if native_name:
                        native_sub = _detector_subtype(native_name, "")
                        native_task = _detector_task_for_subtype(native_sub)
                        base["superseding_algorithm"] = (
                            f"registered-{native_task}-{native_name}"
                        )
            if err is not None:
                required, sig_numeric, est_names = _constructor_param_info(klass)
                missing = _missing_python_dependency(deps)
                if required and _is_missing_args_error(err) and missing is None:
                    # Meta-estimator/compositor: constructible once the required
                    # (typically sub-estimator) params are passed through nested
                    # spec params. Enable it and advertise what it needs.
                    if task == "forecasting":
                        sig_numeric = {"horizon": 12, "context_window": 36, **sig_numeric}
                    base.update(
                        enabled=True,
                        params=sig_numeric,
                        required_params=required,
                        requires_constructor_params=True,
                    )
                    if est_names:
                        base["accepts_estimators"] = est_names
                else:
                    base.update(enabled=False, disabled_reason=err, params={})
                discovered.append(base)
                continue
            missing = _missing_python_dependency(deps)
            if missing is not None:
                base.update(
                    enabled=False,
                    disabled_reason=f"Missing dependency `{missing}`",
                    params={},
                )
                discovered.append(base)
                continue
            params = params or {}
            if task == "forecasting":
                params = {"horizon": 12, "context_window": 36, **params}
            base.update(enabled=True, params=params)
            base["extra_params"] = _extra_param_specs(klass)
            _required, _numeric, est_names = _constructor_param_info(klass)
            if est_names:
                base["accepts_estimators"] = est_names
            discovered.append(base)

    _DISCOVERED_CACHE = discovered
    if not any(row["id"].endswith("-registry-error") for row in discovered):
        _write_disk_cache("algorithms", discovered)
    return discovered


def _tiny_series_fixtures():
    import numpy as np
    import pandas as pd

    # Strictly positive so positivity-requiring transformers (BoxCox/Log/Sqrt)
    # are not falsely rejected during the compatibility probe.
    values = np.arange(1, 61, dtype=float)
    return [
        pd.Series(values),
        pd.Series(values, index=pd.date_range("2000-01-01", periods=60, freq="D")),
    ]


def _tiny_panel_fixture():
    import numpy as np
    import pandas as pd

    return pd.DataFrame({"dim_0": [pd.Series(np.arange(30.0) + i) for i in range(8)]})


def _is_same_length_series(value, n):
    import pandas as pd

    if isinstance(value, pd.Series):
        return len(value) == n
    if isinstance(value, pd.DataFrame):
        return value.shape[1] == 1 and len(value) == n
    return False


def _probe_series_preprocessor(klass) -> bool:
    for fixture in _tiny_series_fixtures():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                transformed = klass().fit_transform(fixture)
        except Exception:
            continue
        if _is_same_length_series(transformed, len(fixture)):
            return True
    return False


def _probe_panel_preprocessor(klass) -> bool:
    fixture = _tiny_panel_fixture()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            transformed = klass().fit_transform(fixture)
    except Exception:
        return False
    try:
        return len(transformed) == len(fixture)
    except Exception:
        return False


def discover_registered_preprocessors() -> list[dict]:
    """Discover default-constructible sktime transformers as preprocessors.

    A transformer is only offered for the tasks whose data it can round-trip
    without changing shape: same-length single-series output for
    forecasting/anomaly_detection, and the same number of instances for the
    panel tasks (classification, regression, clustering). Transformers that
    need ``y``, change length/columns, or rely on pairwise/feature extraction
    are filtered out per task.
    """
    global _PREPROCESSOR_CACHE
    if _PREPROCESSOR_CACHE is not None:
        return _PREPROCESSOR_CACHE
    cached = _read_disk_cache("preprocessors")
    if cached is not None:
        _PREPROCESSOR_CACHE = cached
        return cached

    try:
        from sktime.registry import all_estimators
    except Exception as exc:
        _PREPROCESSOR_CACHE = [
            {
                "id": "preprocessor-registry-unavailable",
                "name": "sktime transformer registry unavailable",
                "task": "all",
                "enabled": False,
                "compatible_tasks": [],
                "disabled_reason": f"{type(exc).__name__}: {exc}",
            }
        ]
        return _PREPROCESSOR_CACHE

    discovered: list[dict] = []
    try:
        rows = all_estimators(estimator_types="transformer", return_tags=["python_dependencies"])
    except Exception as exc:
        _PREPROCESSOR_CACHE = [
            {
                "id": "preprocessor-registry-error",
                "name": "transformer registry error",
                "task": "all",
                "enabled": False,
                "compatible_tasks": [],
                "disabled_reason": f"{type(exc).__name__}: {exc}",
            }
        ]
        return _PREPROCESSOR_CACHE

    for row in rows:
        name, klass = row[0], row[1]
        deps = row[2] if len(row) > 2 else None
        module_path = f"{klass.__module__}.{klass.__name__}"
        params, _err = _try_construct(klass)
        if params is None and _err is not None:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    klass()
            except Exception:
                continue
        compatible_tasks: list[str] = []
        if _probe_series_preprocessor(klass):
            compatible_tasks.extend(["forecasting", "anomaly_detection", "segmentation"])
        if _probe_panel_preprocessor(klass):
            compatible_tasks.extend(["classification", "regression", "clustering"])
        if not compatible_tasks:
            continue
        discovered.append(
            {
                "id": f"registered-preprocessor-{name}",
                "name": name,
                "task": "all",
                "module": module_path,
                "class_name": klass.__name__,
                "curated": False,
                "python_dependencies": deps,
                "enabled": True,
                "compatible_tasks": compatible_tasks,
                "params": params or {},
            }
        )

    _PREPROCESSOR_CACHE = discovered
    _write_disk_cache("preprocessors", discovered)
    return discovered


# Lightweight static catalog of course / lecture algorithms & preprocessors.
# Checked via importlib.util.find_spec ONLY (zero heavy torch/numba/statsmodels
# imports), so cold Colab Studio page loads finish in <50 ms instead of timing
# out on the full 500-class sktime registry walk.
FAST_REGISTERED_ALGORITHMS: list[dict] = [
    # --- Forecasting (Lectures 2 & 7) ---
    {
        "id": "registered-forecasting-PolynomialTrendForecaster",
        "name": "PolynomialTrendForecaster",
        "task": "forecasting",
        "module": "sktime.forecasting.trend.PolynomialTrendForecaster",
        "class_name": "PolynomialTrendForecaster",
        "curated": False,
        "python_dependencies": None,
        "params": {"horizon": 12, "context_window": 36, "degree": 2},
        "extra_params": {"with_intercept": {"type": "bool", "default": True}},
    },
    {
        "id": "registered-forecasting-STLForecaster",
        "name": "STLForecaster",
        "task": "forecasting",
        "module": "sktime.forecasting.trend.STLForecaster",
        "class_name": "STLForecaster",
        "curated": False,
        "python_dependencies": ["statsmodels"],
        "params": {"horizon": 29, "context_window": 0, "sp": 12, "seasonal": 13},
        "extra_params": {"robust": {"type": "bool", "default": False}},
    },
    {
        "id": "registered-forecasting-StatsModelsARIMA",
        "name": "StatsModelsARIMA",
        "task": "forecasting",
        "module": "sktime.forecasting.arima.StatsModelsARIMA",
        "class_name": "StatsModelsARIMA",
        "curated": False,
        "python_dependencies": ["statsmodels"],
        "params": {"horizon": 36, "context_window": 0},
        "extra_params": {
            "order": {"type": "str", "default": "1,1,1"},
            "seasonal_order": {"type": "str", "default": "0,0,0,0"},
        },
    },
    {
        "id": "registered-forecasting-ExponentialSmoothing",
        "name": "ExponentialSmoothing",
        "task": "forecasting",
        "module": "sktime.forecasting.exp_smoothing.ExponentialSmoothing",
        "class_name": "ExponentialSmoothing",
        "curated": False,
        "python_dependencies": ["statsmodels"],
        "params": {"horizon": 24, "context_window": 0, "sp": 12},
        "extra_params": {
            "trend": {"type": "str", "default": "add"},
            "seasonal": {"type": "str", "default": "add"},
            "smoothing_level": {"type": "str", "default": ""},
            "smoothing_trend": {"type": "str", "default": ""},
            "damped_trend": {"type": "bool", "default": False},
        },
    },
    {
        "id": "registered-forecasting-ThetaForecaster",
        "name": "ThetaForecaster",
        "task": "forecasting",
        "module": "sktime.forecasting.theta.ThetaForecaster",
        "class_name": "ThetaForecaster",
        "curated": False,
        "python_dependencies": ["statsmodels"],
        "params": {"horizon": 12, "context_window": 36, "sp": 12},
        "extra_params": {"deseasonalize": {"type": "bool", "default": True}},
    },
    {
        "id": "registered-forecasting-LTSFLinearForecaster",
        "name": "LTSFLinearForecaster",
        "task": "forecasting",
        "module": "sktime.forecasting.ltsf.LTSFLinearForecaster",
        "class_name": "LTSFLinearForecaster",
        "curated": False,
        "python_dependencies": ["torch"],
        "params": {
            "horizon": 12,
            "context_window": 36,
            "seq_len": 24,
            "pred_len": 12,
            "num_epochs": 15,
            "batch_size": 8,
            "lr": 0.001,
        },
        "extra_params": {},
    },
    {
        "id": "registered-forecasting-LTSFDLinearForecaster",
        "name": "LTSFDLinearForecaster",
        "task": "forecasting",
        "module": "sktime.forecasting.ltsf.LTSFDLinearForecaster",
        "class_name": "LTSFDLinearForecaster",
        "curated": False,
        "python_dependencies": ["torch"],
        "params": {
            "horizon": 12,
            "context_window": 36,
            "seq_len": 24,
            "pred_len": 12,
            "num_epochs": 15,
            "batch_size": 8,
            "lr": 0.001,
        },
        "extra_params": {},
    },
    {
        "id": "registered-forecasting-LTSFTransformerForecaster",
        "name": "LTSFTransformerForecaster",
        "task": "forecasting",
        "module": "sktime.forecasting.ltsf.LTSFTransformerForecaster",
        "class_name": "LTSFTransformerForecaster",
        "curated": False,
        "python_dependencies": ["torch"],
        "params": {
            "horizon": 12,
            "context_window": 36,
            "seq_len": 24,
            "context_len": 12,
            "pred_len": 12,
            "d_model": 64,
            "n_heads": 4,
            "d_ff": 128,
            "e_layers": 2,
            "d_layers": 1,
            "num_epochs": 10,
            "batch_size": 8,
            "lr": 0.001,
        },
        "extra_params": {},
    },
    {
        "id": "registered-forecasting-DLinearForecaster",
        "name": "DLinearForecaster",
        "task": "forecasting",
        "module": "sktime.forecasting.tslib.DLinearForecaster",
        "class_name": "DLinearForecaster",
        "curated": False,
        "python_dependencies": ["torch"],
        "params": {
            "horizon": 12,
            "context_window": 36,
            "seq_len": 36,
            "pred_len": 12,
            "num_epochs": 5,
            "batch_size": 16,
            "lr": 0.001,
        },
        "extra_params": {},
    },
    {
        "id": "registered-forecasting-TimesNetForecaster",
        "name": "TimesNetForecaster",
        "task": "forecasting",
        "module": "sktime.forecasting.tslib.TimesNetForecaster",
        "class_name": "TimesNetForecaster",
        "curated": False,
        "python_dependencies": ["torch"],
        "params": {
            "horizon": 12,
            "context_window": 36,
            "seq_len": 36,
            "pred_len": 12,
            "d_model": 32,
            "d_ff": 64,
            "e_layers": 1,
            "num_epochs": 3,
            "batch_size": 16,
            "lr": 0.001,
        },
        "extra_params": {},
    },
    {
        "id": "registered-forecasting-ITransformerForecaster",
        "name": "ITransformerForecaster",
        "task": "forecasting",
        "module": "sktime.forecasting.tslib.ITransformerForecaster",
        "class_name": "ITransformerForecaster",
        "curated": False,
        "python_dependencies": ["torch"],
        "params": {
            "horizon": 12,
            "context_window": 36,
            "seq_len": 36,
            "pred_len": 12,
            "d_model": 32,
            "d_ff": 64,
            "e_layers": 1,
            "num_epochs": 3,
            "batch_size": 16,
            "lr": 0.001,
        },
        "extra_params": {},
    },
    # --- Clustering (Lecture 4) ---
    {
        "id": "registered-clustering-TimeSeriesKShapes",
        "name": "TimeSeriesKShapes",
        "task": "clustering",
        "module": "sktime.clustering.k_shapes.TimeSeriesKShapes",
        "class_name": "TimeSeriesKShapes",
        "curated": False,
        "python_dependencies": ["tslearn"],
        "params": {"n_clusters": 3, "max_iter": 50, "n_init": 1, "random_state": 42},
        "extra_params": {},
    },
    # --- Segmentation & Change-Point Detection (Lecture 5) ---
    {
        "id": "registered-segmentation-ClaSPSegmentation",
        "name": "ClaSPSegmentation",
        "task": "segmentation",
        "subtype": "change_point",
        "module": "sktime.detection.clasp.ClaSPSegmentation",
        "class_name": "ClaSPSegmentation",
        "curated": False,
        "python_dependencies": ["numba"],
        "params": {"period_length": 24, "n_cps": 3, "exclusion_radius": 0.05},
        "extra_params": {},
    },
    {
        "id": "registered-segmentation-MLEBinSeg",
        "name": "MLEBinSeg",
        "task": "segmentation",
        "subtype": "change_point",
        "module": "sktime.detection.mle_binseg.MLEBinSeg",
        "class_name": "MLEBinSeg",
        "curated": False,
        "python_dependencies": None,
        "params": {"beta": 40},
        "extra_params": {},
    },
    {
        "id": "registered-segmentation-OptimalPartitioning",
        "name": "OptimalPartitioning",
        "task": "segmentation",
        "subtype": "change_point",
        "module": "sktime.detection.optimal_partitioning.OptimalPartitioning",
        "class_name": "OptimalPartitioning",
        "curated": False,
        "python_dependencies": None,
        "params": {"beta": 40},
        "extra_params": {},
    },
    # --- Anomaly Detection (Lecture 8) ---
    {
        "id": "registered-anomaly_detection-SubPCA",
        "name": "SubPCA",
        "task": "anomaly_detection",
        "subtype": "point_anomaly",
        "module": "sktime.detection.sub_pca.SubPCA",
        "class_name": "SubPCA",
        "curated": False,
        "python_dependencies": ["scikit-learn"],
        "params": {"win_len": 16, "seed": 42},
        "extra_params": {},
    },
    {
        "id": "registered-anomaly_detection-IForest",
        "name": "IForest",
        "task": "anomaly_detection",
        "subtype": "point_anomaly",
        "module": "sktime.detection.iforest.IForest",
        "class_name": "IForest",
        "curated": False,
        "python_dependencies": ["scikit-learn"],
        "params": {"win_len": 16, "n_estimators": 50, "contamination": 0.1, "seed": 42},
        "extra_params": {},
    },
    {
        "id": "registered-anomaly_detection-FITS",
        "name": "FITS",
        "task": "anomaly_detection",
        "subtype": "deep_anomaly",
        "module": "sktime.detection.fits.FITS",
        "class_name": "FITS",
        "curated": False,
        "python_dependencies": ["torch"],
        "params": {
            "win_len": 32,
            "downsample_rate": 2,
            "cut_freq": 8,
            "epochs": 5,
            "batch_size": 64,
            "lr": 0.0001,
            "seed": 42,
        },
        "extra_params": {"device": {"type": "str", "default": "cpu"}},
    },
    {
        "id": "registered-anomaly_detection-ECOD",
        "name": "ECOD",
        "task": "anomaly_detection",
        "subtype": "point_anomaly",
        "module": "sktime.detection.ecod.ECOD",
        "class_name": "ECOD",
        "curated": False,
        "python_dependencies": ["pyod"],
        "params": {"contamination": 0.05},
        "extra_params": {},
    },
    {
        "id": "registered-anomaly_detection-COPOD",
        "name": "COPOD",
        "task": "anomaly_detection",
        "subtype": "point_anomaly",
        "module": "sktime.detection.copod.COPOD",
        "class_name": "COPOD",
        "curated": False,
        "python_dependencies": ["pyod"],
        "params": {"contamination": 0.05},
        "extra_params": {},
    },
    {
        "id": "registered-anomaly_detection-LOF",
        "name": "LOF",
        "task": "anomaly_detection",
        "subtype": "point_anomaly",
        "module": "sktime.detection.lof.LOF",
        "class_name": "LOF",
        "curated": False,
        "python_dependencies": ["pyod"],
        "params": {"n_neighbors": 20, "contamination": 0.05},
        "extra_params": {},
    },
    # --- Classification (Lecture 6) ---
    {
        "id": "registered-classification-KNeighborsTimeSeriesClassifier",
        "name": "KNeighborsTimeSeriesClassifier",
        "task": "classification",
        "module": "sktime.classification.distance_based.KNeighborsTimeSeriesClassifier",
        "class_name": "KNeighborsTimeSeriesClassifier",
        "curated": False,
        "python_dependencies": None,
        "params": {"n_neighbors": 1},
        "extra_params": {
            "distance": {"type": "str", "default": "dtw"},
            "weights": {"type": "str", "default": "uniform"},
        },
    },
    {
        "id": "registered-classification-TimeSeriesForestClassifier",
        "name": "TimeSeriesForestClassifier",
        "task": "classification",
        "module": "sktime.classification.interval_based.TimeSeriesForestClassifier",
        "class_name": "TimeSeriesForestClassifier",
        "curated": False,
        "python_dependencies": ["joblib"],
        "params": {"min_interval": 3, "n_estimators": 25, "random_state": 42},
        "extra_params": {},
    },
    {
        "id": "registered-classification-DrCIF",
        "name": "DrCIF",
        "task": "classification",
        "module": "sktime.classification.interval_based.DrCIF",
        "class_name": "DrCIF",
        "curated": False,
        "python_dependencies": ["numba", "joblib"],
        "params": {"n_estimators": 10, "min_interval": 4, "random_state": 42},
        "extra_params": {},
    },
    {
        "id": "registered-classification-ContinuousIntervalTree",
        "name": "ContinuousIntervalTree",
        "task": "classification",
        "module": "sktime.classification.sklearn.ContinuousIntervalTree",
        "class_name": "ContinuousIntervalTree",
        "curated": False,
        "python_dependencies": ["numba", "scikit-learn"],
        "params": {"max_depth": 10, "random_state": 42},
        "extra_params": {},
    },
    {
        "id": "registered-classification-RotationForest",
        "name": "RotationForest",
        "task": "classification",
        "module": "sktime.classification.sklearn.RotationForest",
        "class_name": "RotationForest",
        "curated": False,
        "flatten_panel": True,
        "python_dependencies": ["scikit-learn", "joblib"],
        "params": {"n_estimators": 50, "random_state": 42},
        "extra_params": {},
    },
    {
        "id": "registered-classification-RocketClassifier",
        "name": "RocketClassifier",
        "task": "classification",
        "module": "sktime.classification.kernel_based.RocketClassifier",
        "class_name": "RocketClassifier",
        "curated": False,
        "python_dependencies": ["numba"],
        "params": {"num_kernels": 500, "random_state": 42},
        "extra_params": {"rocket_transform": {"type": "str", "default": "rocket"}},
    },
    # --- Regression ---
    {
        "id": "registered-regression-KNeighborsTimeSeriesRegressor",
        "name": "KNeighborsTimeSeriesRegressor",
        "task": "regression",
        "module": "sktime.regression.distance_based.KNeighborsTimeSeriesRegressor",
        "class_name": "KNeighborsTimeSeriesRegressor",
        "curated": False,
        "python_dependencies": None,
        "params": {"n_neighbors": 3},
        "extra_params": {"distance": {"type": "str", "default": "dtw"}},
    },
    {
        "id": "registered-regression-RocketRegressor",
        "name": "RocketRegressor",
        "task": "regression",
        "module": "sktime.regression.kernel_based.RocketRegressor",
        "class_name": "RocketRegressor",
        "curated": False,
        "python_dependencies": ["numba"],
        "params": {"num_kernels": 500, "random_state": 42},
        "extra_params": {"rocket_transform": {"type": "str", "default": "rocket"}},
    },
]

FAST_REGISTERED_PREPROCESSORS: list[dict] = [
    {
        "id": "registered-preprocessor-LogTransformer",
        "name": "LogTransformer",
        "task": "all",
        "module": "sktime.transformations.series.boxcox.LogTransformer",
        "class_name": "LogTransformer",
        "curated": False,
        "python_dependencies": None,
        "compatible_tasks": ["forecasting", "anomaly_detection", "segmentation", "classification", "regression", "clustering"],
        "params": {"offset": 0, "scale": 1},
    },
    {
        "id": "registered-preprocessor-BoxCoxTransformer",
        "name": "BoxCoxTransformer",
        "task": "all",
        "module": "sktime.transformations.series.boxcox.BoxCoxTransformer",
        "class_name": "BoxCoxTransformer",
        "curated": False,
        "python_dependencies": ["scipy"],
        "compatible_tasks": ["forecasting", "anomaly_detection", "segmentation"],
        "params": {},
    },
    {
        "id": "registered-preprocessor-Detrender",
        "name": "Detrender",
        "task": "all",
        "module": "sktime.transformations.series.detrend.Detrender",
        "class_name": "Detrender",
        "curated": False,
        "python_dependencies": None,
        "compatible_tasks": ["forecasting", "anomaly_detection", "segmentation"],
        "params": {},
    },
    {
        "id": "registered-preprocessor-Deseasonalizer",
        "name": "Deseasonalizer",
        "task": "all",
        "module": "sktime.transformations.series.detrend.Deseasonalizer",
        "class_name": "Deseasonalizer",
        "curated": False,
        "python_dependencies": ["statsmodels"],
        "compatible_tasks": ["forecasting", "anomaly_detection", "segmentation"],
        "params": {"sp": 12},
    },
    {
        "id": "registered-preprocessor-Differencer",
        "name": "Differencer",
        "task": "all",
        "module": "sktime.transformations.series.difference.Differencer",
        "class_name": "Differencer",
        "curated": False,
        "python_dependencies": None,
        "compatible_tasks": ["forecasting", "anomaly_detection", "segmentation"],
        "params": {"lags": 1},
    },
    {
        "id": "registered-preprocessor-MovingAverageTransformer",
        "name": "MovingAverageTransformer",
        "task": "all",
        "module": "sktime.transformations.series.moving_average.MovingAverageTransformer",
        "class_name": "MovingAverageTransformer",
        "curated": False,
        "python_dependencies": None,
        "compatible_tasks": ["forecasting", "anomaly_detection", "segmentation"],
        "params": {"window_length": 5, "mode": "same"},
    },
    {
        "id": "registered-preprocessor-Imputer",
        "name": "Imputer",
        "task": "all",
        "module": "sktime.transformations.series.impute.Imputer",
        "class_name": "Imputer",
        "curated": False,
        "python_dependencies": None,
        "compatible_tasks": ["forecasting", "anomaly_detection", "segmentation", "classification", "regression", "clustering"],
        "params": {},
    },
    {
        "id": "registered-preprocessor-StandardScaler",
        "name": "StandardScaler",
        "task": "all",
        "module": "sktime.transformations.series.scale.StandardScaler",
        "class_name": "StandardScaler",
        "curated": False,
        "python_dependencies": None,
        "compatible_tasks": ["forecasting", "anomaly_detection", "segmentation", "classification", "regression", "clustering"],
        "params": {},
    },
    {
        "id": "registered-preprocessor-MinMaxScaler",
        "name": "MinMaxScaler",
        "task": "all",
        "module": "sktime.transformations.series.scale.MinMaxScaler",
        "class_name": "MinMaxScaler",
        "curated": False,
        "python_dependencies": None,
        "compatible_tasks": ["forecasting", "anomaly_detection", "segmentation", "classification", "regression", "clustering"],
        "params": {},
    },
]


def fast_registered_algorithms() -> list[dict]:
    """Return course/core registered algorithms without importing heavy modules."""
    rows: list[dict] = []
    for template in FAST_REGISTERED_ALGORITHMS:
        entry = {
            **template,
            "params": dict(template.get("params") or {}),
            "extra_params": dict(template.get("extra_params") or {}),
        }
        missing = _missing_python_dependency(entry.get("python_dependencies"))
        if missing is not None:
            entry["enabled"] = False
            entry["disabled_reason"] = f"Missing dependency `{missing}`"
            entry["params"] = {}
        else:
            entry["enabled"] = True
        rows.append(entry)
    return rows


def fast_registered_preprocessors() -> list[dict]:
    """Return core lecture preprocessors without probing the full transformer registry."""
    rows: list[dict] = []
    for template in FAST_REGISTERED_PREPROCESSORS:
        entry = {
            **template,
            "params": dict(template.get("params") or {}),
            "compatible_tasks": list(template.get("compatible_tasks") or []),
        }
        missing = _missing_python_dependency(entry.get("python_dependencies"))
        if missing is not None:
            entry["enabled"] = False
            entry["disabled_reason"] = f"Missing dependency `{missing}`"
        else:
            entry["enabled"] = True
        rows.append(entry)
    return rows


def is_full_catalog_warm() -> bool:
    """True when full sktime registry discovery is already cached in memory."""
    return _DISCOVERED_CACHE is not None and _PREPROCESSOR_CACHE is not None


def hf_metadata(allow_network: bool = True) -> dict:
    """Fetch lightweight Hugging Face dataset metadata without optional deps."""
    global _HF_METADATA_CACHE
    if _HF_METADATA_CACHE is not None:
        return _HF_METADATA_CACHE

    # The config list changes rarely: reuse an on-disk copy for a week so a
    # cold start does not wait on the network (a stale copy still beats the
    # offline fallback when the refresh fails).
    cache_dir = _disk_cache_dir()
    cache_file = cache_dir / "hf-metadata.json" if cache_dir else None
    stale = None
    if cache_file is not None and cache_file.is_file():
        try:
            stale = json.loads(cache_file.read_text(encoding="utf-8"))
            if time.time() - cache_file.stat().st_mtime < _HF_CACHE_TTL_S and stale.get("configs"):
                _HF_METADATA_CACHE = stale
                return stale
        except (OSError, ValueError):
            stale = None

    if not allow_network:
        if stale and stale.get("configs"):
            return {**stale, "available": True, "stale": True}
        return {
            "available": False,
            "dataset": HF_DATASET_ID,
            "configs": list(HF_CONFIGS_FALLBACK),
        }

    url = f"https://datasets-server.huggingface.co/splits?dataset={HF_DATASET_ID}"
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            payload = json.loads(response.read().decode("utf-8"))
        configs = sorted({row["config"] for row in payload.get("splits", []) if row.get("config")})
        _HF_METADATA_CACHE = {"available": True, "dataset": HF_DATASET_ID, "configs": configs}
        if cache_file is not None and configs:
            try:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_file.with_suffix(f".tmp{os.getpid()}")
                tmp.write_text(json.dumps(_HF_METADATA_CACHE), encoding="utf-8")
                tmp.replace(cache_file)
            except OSError:
                pass
    except Exception as exc:
        if stale and stale.get("configs"):
            _HF_METADATA_CACHE = {**stale, "available": True, "stale": True}
        else:
            _HF_METADATA_CACHE = {
                "available": False,
                "dataset": HF_DATASET_ID,
                "error": f"{type(exc).__name__}: {exc}",
                "configs": list(HF_CONFIGS_FALLBACK),
            }
    return _HF_METADATA_CACHE


def _load_bundled_snapshot() -> dict | None:
    """Load the lightweight bundled catalog snapshot shipped inside playground/."""
    global _BUNDLED_SNAPSHOT_CACHE
    if _BUNDLED_SNAPSHOT_CACHE is not None:
        return _BUNDLED_SNAPSHOT_CACHE
    if not BUNDLED_SNAPSHOT_PATH.is_file():
        return None
    try:
        data = json.loads(BUNDLED_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None
    if isinstance(data, dict) and isinstance(data.get("algorithms"), list):
        _BUNDLED_SNAPSHOT_CACHE = data
        return data
    return None


def _snapshot_missing_dependency(entry: dict, spec_cache: dict | None = None) -> str | None:
    """Live find_spec check for a snapshot entry (zero heavy imports)."""
    missing = _missing_python_dependency(entry.get("python_dependencies"), _spec_cache=spec_cache)
    if missing is not None:
        return missing
    module = str(entry.get("module") or "")
    top = module.split(".", 1)[0]
    if top and top not in {"sktime", "playground", "experiments", "numpy", "scipy", "pandas"}:
        if spec_cache is not None and top in spec_cache:
            if not spec_cache[top]:
                return top
        else:
            found = importlib.util.find_spec(top) is not None
            if spec_cache is not None:
                spec_cache[top] = found
            if not found:
                return top
    return None


def _merge_fast_algo_overrides(items: list[dict]) -> list[dict]:
    """Overlay curated course params/extra_params (e.g. ARIMA order) onto catalog entries."""
    fast_list = fast_registered_algorithms()
    fast_by_id = {fa["id"]: fa for fa in fast_list}
    merged: list[dict] = []
    seen: set[str] = set()
    for item in items:
        override = fast_by_id.get(item["id"])
        if override is not None:
            item = {
                **item,
                "params": {**(item.get("params") or {}), **(override.get("params") or {})},
                "extra_params": {
                    **(item.get("extra_params") or {}),
                    **(override.get("extra_params") or {}),
                },
            }
            if override.get("flatten_panel"):
                item["flatten_panel"] = True
        merged.append(item)
        seen.add(item["id"])
    for fa in fast_list:
        if fa["id"] not in seen and fa.get("enabled"):
            merged.append(fa)
    return merged


def _hydrate_snapshot_algorithms() -> list[dict] | None:
    """Hydrate ALL 300+ registered algorithms from bundled snapshot with live dep checks (<30 ms)."""
    snap = _load_bundled_snapshot()
    if snap is None:
        return None
    curated_ids = {item["id"] for item in ENABLED_ALGORITHMS}
    spec_cache: dict[str, bool] = {}
    rows: list[dict] = []
    for raw in snap.get("algorithms") or []:
        if raw.get("id") in curated_ids:
            continue
        entry = {
            **raw,
            "params": dict(raw.get("params") or {}),
            "extra_params": dict(raw.get("extra_params") or {}),
        }
        # If the snapshot recorded a hard non-dependency failure (not soft dep), keep it disabled.
        if raw.get("enabled") is False and raw.get("disabled_reason") and not str(
            raw.get("disabled_reason")
        ).startswith("Missing dependency"):
            rows.append(entry)
            continue
        missing = _snapshot_missing_dependency(entry, spec_cache=spec_cache)
        if missing is not None:
            entry["enabled"] = False
            entry["disabled_reason"] = f"Missing dependency `{missing}`"
            entry["params"] = {}
        else:
            entry["enabled"] = True
            entry.pop("disabled_reason", None)
        rows.append(entry)
    return _merge_fast_algo_overrides(rows)


def _hydrate_snapshot_preprocessors() -> list[dict] | None:
    """Hydrate ALL 90+ registered preprocessors from bundled snapshot with live dep checks (<10 ms)."""
    snap = _load_bundled_snapshot()
    if snap is None:
        return None
    rows: list[dict] = []
    seen: set[str] = set()
    spec_cache: dict[str, bool] = {}
    for raw in snap.get("preprocessors") or []:
        if raw.get("curated"):
            continue
        entry = {
            **raw,
            "params": dict(raw.get("params") or {}),
            "compatible_tasks": list(raw.get("compatible_tasks") or []),
        }
        missing = _snapshot_missing_dependency(entry, spec_cache=spec_cache)
        if missing is not None:
            entry["enabled"] = False
            entry["disabled_reason"] = f"Missing dependency `{missing}`"
        else:
            entry["enabled"] = True
            entry.pop("disabled_reason", None)
        rows.append(entry)
        seen.add(entry["id"])
    for fp in fast_registered_preprocessors():
        if fp["id"] not in seen and fp.get("enabled"):
            rows.append(fp)
    return rows


def build_catalog(include_registered: bool = True, fast: bool = False) -> dict:
    """Return the Playground catalog consumed by the front end and CLI.

    When ``fast=True`` and full live registry discovery is not yet cached in
    memory, hydrates ALL 300+ registered algorithms, 90+ preprocessors, and all
    162 UCR/UEA classification datasets from the bundled snapshot with LIVE
    ``importlib.util.find_spec`` dependency checks (~30 ms, zero heavy imports)
    so Playground Studio and the CLI expose the exact same full catalog on
    first paint — even on cold Google Colab runtimes.
    """
    from metrics import all_metrics

    use_fast = fast and not is_full_catalog_warm()
    allow_network = not use_fast
    catalog_source = "live"
    catalog_mode = "full"

    algorithms = list(ENABLED_ALGORITHMS)
    if use_fast and include_registered:
        hydrated = _hydrate_snapshot_algorithms()
        if hydrated is not None:
            algorithms.extend(hydrated)
            catalog_source = "snapshot"
            catalog_mode = "full"
        else:
            algorithms.extend(fast_registered_algorithms())
            catalog_source = "fast_fallback"
            catalog_mode = "fast"
    elif include_registered:
        discovered_algos = discover_registered_algorithms()
        algorithms.extend(_merge_fast_algo_overrides(discovered_algos))
        from user_algos import discover_user_algorithms

        algorithms.extend(discover_user_algorithms())

    preprocessors = list(PREPROCESSORS)
    if use_fast and include_registered:
        hydrated_pre = _hydrate_snapshot_preprocessors()
        if hydrated_pre is not None:
            preprocessors.extend(hydrated_pre)
        else:
            preprocessors.extend(fast_registered_preprocessors())
    elif include_registered:
        discovered_pre = discover_registered_preprocessors()
        seen_pre = {p["id"] for p in preprocessors} | {p["id"] for p in discovered_pre}
        preprocessors.extend(discovered_pre)
        for fp in fast_registered_preprocessors():
            if fp["id"] not in seen_pre and fp.get("enabled"):
                preprocessors.append(fp)

    # Always include all 162 UCR/UEA classification datasets (static metadata, <2 ms, zero network).
    datasets = all_datasets(allow_network=allow_network, include_ucr=True)

    compatibility = []
    for algorithm in algorithms:
        if not algorithm.get("enabled"):
            continue
        for dataset in datasets:
            if algorithm["task"] == dataset["task"]:
                compatibility.append(
                    {
                        "task": algorithm["task"],
                        "algorithm_id": algorithm["id"],
                        "dataset_id": dataset["id"],
                    }
                )

    return {
        "catalog_mode": catalog_mode,
        "catalog_source": catalog_source,
        "tasks": TASKS,
        "algorithms": algorithms,
        "preprocessors": preprocessors,
        "datasets": datasets,
        "metrics": all_metrics(),
        "eval_param_specs": EVAL_PARAM_SPECS,
        "analyzers": _analyzers_section(),
        "distances": _distances_section(),
        "compatibility": compatibility,
        "dependencies": dependency_status(),
        "hf": hf_metadata(allow_network=allow_network),
    }


def _analyzers_section() -> list[dict]:
    """Param-estimation algorithms backing `libraryts analyze` (lazy import)."""
    try:
        from analyzer import ANALYZERS

        return [dict(entry) for entry in ANALYZERS]
    except Exception as exc:
        return [{"id": "analyzers-unavailable", "enabled": False, "disabled_reason": str(exc)}]


def _distances_section() -> list[dict]:
    """Distance metrics backing `libraryts dist` (lazy import)."""
    try:
        from domain_runners import DISTANCES

        return [dict(entry) for entry in DISTANCES]
    except Exception as exc:
        return [{"id": "distances-unavailable", "enabled": False, "disabled_reason": str(exc)}]


def _all_enabled_algorithms() -> list[dict]:
    items = list(ENABLED_ALGORITHMS)
    if _DISCOVERED_CACHE is not None:
        pool = _merge_fast_algo_overrides(_DISCOVERED_CACHE)
    else:
        pool = _hydrate_snapshot_algorithms()
        if pool is None:
            pool = _merge_fast_algo_overrides(discover_registered_algorithms())
    items.extend(item for item in pool if item.get("enabled"))
    return items


def _legacy_segmentation_alias(algorithm_id: str) -> str | None:
    """Map legacy `registered-anomaly_detection-<SegClass>` to `registered-segmentation-<SegClass>`."""
    prefix = "registered-anomaly_detection-"
    if algorithm_id.startswith(prefix):
        return "registered-segmentation-" + algorithm_id[len(prefix) :]
    return None


def get_enabled_algorithm(algorithm_id: str) -> dict | None:
    if not algorithm_id:
        return None
    alias_id = _legacy_segmentation_alias(algorithm_id)
    candidate_ids = (algorithm_id, alias_id) if alias_id else (algorithm_id,)

    for item in ENABLED_ALGORITHMS:
        if item["id"] in candidate_ids:
            return item
    # Fast-path course/core registered estimators (also covers sklearn vector
    # classifiers such as ContinuousIntervalTree / RotationForest).
    for item in fast_registered_algorithms():
        if item["id"] in candidate_ids and item.get("enabled"):
            return item
    # Bundled snapshot fast-path: resolves all 300+ registered estimators in <20 ms
    # without triggering a 45s cold sktime registry walk.
    if _DISCOVERED_CACHE is None:
        hydrated = _hydrate_snapshot_algorithms()
        if hydrated is not None:
            for item in hydrated:
                if item["id"] in candidate_ids and item.get("enabled"):
                    return item
    if algorithm_id.startswith("user-"):
        from user_algos import get_user_algorithm

        user = get_user_algorithm(algorithm_id)
        if user is not None:
            return user
    for item in _merge_fast_algo_overrides(discover_registered_algorithms()):
        if item["id"] in candidate_ids and item.get("enabled"):
            return item
    from user_algos import get_user_algorithm

    user = get_user_algorithm(algorithm_id)
    if user is not None:
        return user
    return _resolve_short_name(algorithm_id)


def _resolve_short_name(query: str) -> dict | None:
    """Resolve a short algorithm reference to a catalog entry.

    Accepts a class name (``DLinearForecaster``), a catalog display name
    (``DLinear``), or a task-qualified form (``forecasting/DLinearForecaster``).
    Class names are unique across tasks in the registry, so the unqualified
    form is unambiguous in practice; ambiguous or unknown queries return None.
    A bare user-fork stem (``my_ecod`` for ``user-my_ecod``) also resolves.
    """
    task_filter, sep, short = query.partition("/")
    if not sep:
        task_filter, short = "", task_filter
    items = [
        item
        for item in _all_enabled_algorithms()
        if not task_filter or item.get("task") == task_filter
    ]
    for key in ("class_name", "name"):
        exact = [item for item in items if item.get(key) == short]
        if len(exact) == 1:
            return exact[0]
        lowered = short.lower()
        folded = [item for item in items if str(item.get(key, "")).lower() == lowered]
        if len(folded) == 1:
            return folded[0]
        if exact or folded:
            return None  # ambiguous
    if not task_filter:
        from user_algos import get_user_algorithm

        return get_user_algorithm(f"user-{short}")
    return None


def get_enabled_preprocessor(preprocessor_id: str | None) -> dict | None:
    if not preprocessor_id or preprocessor_id == "none":
        return PREPROCESSORS[0]
    for item in PREPROCESSORS:
        if item["id"] == preprocessor_id:
            return item
    # Check fast-path lecture preprocessors first (including MovingAverageTransformer
    # which needs default window_length/mode and avoids a cold 50s scan).
    for item in fast_registered_preprocessors():
        if item["id"] == preprocessor_id and item.get("enabled"):
            return item
    if _PREPROCESSOR_CACHE is None:
        hydrated_pre = _hydrate_snapshot_preprocessors()
        if hydrated_pre is not None:
            for item in hydrated_pre:
                if item["id"] == preprocessor_id and item.get("enabled"):
                    return item
    for item in discover_registered_preprocessors():
        if item["id"] == preprocessor_id and item.get("enabled"):
            return item
    return None


def get_dataset(dataset_id: str) -> dict | None:
    # Static and session custom datasets first: no network or archive discovery.
    for item in DATASETS:
        if item["id"] == dataset_id:
            return item
    custom = get_custom_dataset(dataset_id)
    if custom is not None:
        return custom
    if dataset_id.startswith("hf-"):
        pool = hf_datasets()
    elif dataset_id.startswith("ucr-"):
        pool = ucr_classification_datasets()
    else:
        pool = []
    found = next((item for item in pool if item["id"] == dataset_id), None)
    if found is not None:
        return found
    return next((item for item in all_datasets() if item["id"] == dataset_id), None)


def _sanitize_for_json(obj):
    """Replace non-finite floats and numpy scalars/arrays with JSON-safe values."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        if isinstance(obj, np.ndarray):
            return [_sanitize_for_json(v) for v in obj.tolist()]
        if isinstance(obj, np.generic):
            return _sanitize_for_json(obj.item())
    return obj


# Static, read-only mirror of `/api/catalog` for tools that should not start
# the HTTP server (coding agents, CI, docs). Kept next to the sandbox skill so
# it is easy to discover.
SNAPSHOT_PATH = (
    REPO_ROOT / ".agent" / "skills" / "time-series-sandbox" / "catalog_snapshot.json"
)


def write_snapshot(path: Path | None = None) -> Path:
    """Build the catalog and write it as a JSON snapshot.

    Best-effort view: network-backed entries (Hugging Face configs) fall back to
    defaults when offline, and the sktime registry degrades gracefully when soft
    dependencies are missing. Returns the path written.
    """
    target = Path(path) if path is not None else SNAPSHOT_PATH
    catalog = build_catalog(include_registered=True)
    payload = {
        "_meta": {
            "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "source": "playground.catalog.build_catalog",
            "refresh": "python playground/catalog.py (also refreshed on playground/server.py startup)",
            "note": "Static snapshot; may lag behind a running server. Regenerate to refresh.",
        },
        **catalog,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(_sanitize_for_json(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return target


if __name__ == "__main__":
    out = write_snapshot()
    print(f"Wrote catalog snapshot to {out}")
