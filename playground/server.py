#!/usr/bin/env python3
"""Local HTTP server for the LibraryTS Playground."""

from __future__ import annotations

import io
import json
import math
import mimetypes
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

# Serialize catalog builds and API computations so Numba's workqueue backend
# cannot be entered concurrently by the warm-up thread and request handlers.
COMPUTE_LOCK = threading.Lock()
_CATALOG_BUILD_LOCK = threading.Lock()
_SERVER_LOCK = threading.Lock()
_WARM_LOCK = threading.Lock()
_FULL_CATALOG_STATUS = "idle"  # idle | loading | ready
_BACKGROUND_SERVERS: dict[tuple[str, int], tuple[ThreadingHTTPServer, str, threading.Thread]] = {}

HERE = Path(__file__).resolve().parent
STATIC_ROOT = HERE / "static"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from catalog import (
    REPO_ROOT,
    build_catalog,
    get_dataset,
    is_full_catalog_warm,
    register_custom_dataset,
    write_snapshot,
)
from runners import (
    RUNS,
    PlaygroundError,
    _clean_number,
    get_run,
    preview_script,
    run_experiment,
    store_run,
)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


MAX_CSV_ROWS = 50_000


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _normalize_route_path(raw_path: str) -> str:
    """Normalize duplicate and trailing slashes for proxy-safe routing."""
    path = raw_path or "/"
    while "//" in path:
        path = path.replace("//", "/")
    if len(path) > 1:
        path = path.rstrip("/")
    return path or "/"


def _handle_synthetic_dataset(spec: dict) -> dict:
    import numpy as np
    from colab import make_synthetic_series

    task = str(spec.get("task") or "forecasting").strip()
    if task not in {"forecasting", "anomaly_detection", "segmentation"}:
        raise PlaygroundError(
            f"Synthetic datasets support `forecasting`, `anomaly_detection`, or `segmentation`, got `{task}`."
        )
    try:
        length = int(spec.get("length") if spec.get("length") is not None else 200)
        trend = float(spec.get("trend") if spec.get("trend") is not None else 0.05)
        seasonal_amp = float(
            spec.get("seasonal_amp") if spec.get("seasonal_amp") is not None else 2.0
        )
        seasonal_period = int(
            spec.get("seasonal_period") if spec.get("seasonal_period") is not None else 24
        )
        noise = float(spec.get("noise") if spec.get("noise") is not None else 0.3)
        anomaly_count = int(
            spec.get("anomaly_count") if spec.get("anomaly_count") is not None else 5
        )
        level_shift = float(
            spec.get("level_shift") if spec.get("level_shift") is not None else 0.0
        )
        seed = int(spec.get("seed") if spec.get("seed") is not None else 42)
    except (TypeError, ValueError) as exc:
        raise PlaygroundError(f"Invalid synthetic parameter: {exc}") from exc

    if length < 10 or length > MAX_CSV_ROWS:
        raise PlaygroundError(f"length must be between 10 and {MAX_CSV_ROWS}.")
    if seasonal_period < 2:
        raise PlaygroundError("seasonal_period must be >= 2.")
    if noise < 0:
        raise PlaygroundError("noise must be >= 0.")
    if anomaly_count < 0:
        raise PlaygroundError("anomaly_count must be >= 0.")

    series, labels = make_synthetic_series(
        length=length,
        trend=trend,
        seasonal_amp=seasonal_amp,
        seasonal_period=seasonal_period,
        noise=noise,
        anomaly_count=0 if task == "segmentation" else anomaly_count,
        level_shift=(level_shift if level_shift != 0.0 else 5.0) if task == "segmentation" else level_shift,
        seed=seed,
    )
    if task == "segmentation":
        eff_shift = level_shift if level_shift != 0.0 else 5.0
        labels = np.zeros(len(series), dtype=int)
        labels[len(series) // 2] = 1
        level_shift = eff_shift
        anomaly_count = 0
    name = str(spec.get("name") or "").strip() or f"Synthetic ({task}, n={length}, seed={seed})"
    dataset_id = f"synthetic-{uuid.uuid4().hex[:8]}"
    lhs = "y, _" if task == "forecasting" else "raw, y_true"
    code = (
        "from playground.colab import make_synthetic_series\n\n"
        f"{lhs} = make_synthetic_series(\n"
        f"    length={length}, trend={trend!r}, seasonal_amp={seasonal_amp!r},\n"
        f"    seasonal_period={seasonal_period}, noise={noise!r},\n"
        f"    anomaly_count={anomaly_count}, level_shift={level_shift!r}, seed={seed},\n"
        ")"
    )
    vals = series.to_numpy(dtype=float)
    public_entry = register_custom_dataset(
        {
            "id": dataset_id,
            "name": name,
            "task": task,
            "source": "synthetic",
            "enabled": True,
            "online": False,
            "rows": int(len(vals)),
            "has_labels": bool(labels.sum() > 0),
            "code": code,
            "params": {
                "length": length,
                "trend": trend,
                "seasonal_amp": seasonal_amp,
                "seasonal_period": seasonal_period,
                "noise": noise,
                "anomaly_count": anomaly_count,
                "level_shift": level_shift,
                "seed": seed,
            },
            "values": vals.tolist(),
            "labels": labels.astype(int).tolist(),
        }
    )
    stride = max(1, len(vals) // 2000) if len(vals) > 2000 else 1
    preview = [
        {
            "x": int(i),
            "value": _clean_number(vals[i]),
            "label": int(labels[i]),
        }
        for i in range(0, len(vals), stride)
    ]
    return {
        "status": "ok",
        "dataset": public_entry,
        "preview": preview,
        "code": code,
    }


def _looks_headerless_csv(csv_text: str) -> bool:
    for raw_line in csv_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        cells = [cell.strip() for cell in line.split(",")]
        if not cells:
            return False
        try:
            for cell in cells:
                float(cell)
            return True
        except ValueError:
            return False
    return False


def _handle_upload_dataset(spec: dict) -> dict:
    import numpy as np
    import pandas as pd

    task = str(spec.get("task") or "forecasting").strip()
    if task not in {"forecasting", "anomaly_detection", "segmentation"}:
        raise PlaygroundError(
            f"CSV upload supports `forecasting`, `anomaly_detection`, or `segmentation`, got `{task}`."
        )
    csv_text = spec.get("csv_text")
    if not isinstance(csv_text, str) or not csv_text.strip():
        raise PlaygroundError("`csv_text` must be a non-empty CSV string.")

    raw_name = str(spec.get("name") or "uploaded.csv").strip()
    safe_name = Path(raw_name).name or "uploaded.csv"

    headerless = _looks_headerless_csv(csv_text)
    try:
        frame = pd.read_csv(
            io.StringIO(csv_text),
            header=None if headerless else "infer",
            nrows=MAX_CSV_ROWS,
        )
    except Exception as exc:
        raise PlaygroundError(f"Failed to parse CSV `{safe_name}`: {exc}") from exc

    if frame.empty or frame.shape[1] == 0:
        raise PlaygroundError("Uploaded CSV contains no rows or columns.")

    label_col = None
    value_col = None
    if headerless:
        value_col = 0
        if task in {"anomaly_detection", "segmentation"} and frame.shape[1] >= 2:
            col1 = pd.to_numeric(frame.iloc[:, 1], errors="coerce").dropna()
            if len(col1) and set(col1.unique()).issubset({0, 1, 0.0, 1.0}):
                label_col = 1
    else:
        lower_to_col = {str(col).strip().lower(): col for col in frame.columns}
        for candidate in ("label", "anomaly", "is_anomaly", "y_true"):
            if candidate in lower_to_col:
                label_col = lower_to_col[candidate]
                break
        skip_names = {"timestamp", "time", "date", "datetime", "ds", "index", "unnamed: 0"}
        preferred = ("data", "value", "y", "target", "metric", "ot")
        for candidate in preferred:
            col = lower_to_col.get(candidate)
            if col is not None and col != label_col:
                numeric = pd.to_numeric(frame[col], errors="coerce")
                if int(numeric.notna().sum()) >= 4:
                    value_col = col
                    break
        if value_col is None:
            for col in frame.columns:
                if col == label_col or str(col).strip().lower() in skip_names:
                    continue
                numeric = pd.to_numeric(frame[col], errors="coerce")
                if int(numeric.notna().sum()) >= 4:
                    value_col = col
                    break
        if value_col is None:
            for col in frame.columns:
                if col == label_col:
                    continue
                numeric = pd.to_numeric(frame[col], errors="coerce")
                if int(numeric.notna().sum()) >= 4:
                    value_col = col
                    break

    if value_col is None:
        raise PlaygroundError("Could not locate a numeric value column with at least 4 rows.")

    val_series = pd.to_numeric(frame[value_col], errors="coerce")
    val_arr = val_series.to_numpy(dtype=float)
    valid_mask = np.isfinite(val_arr)
    values = val_arr[valid_mask]
    if len(values) < 4:
        raise PlaygroundError("Uploaded CSV must contain at least 4 finite numeric values.")

    if label_col is not None:
        lab_series = pd.to_numeric(frame.loc[valid_mask, label_col], errors="coerce").fillna(0)
        labels = (lab_series.to_numpy(dtype=float) != 0).astype(int)
    else:
        labels = np.zeros(len(values), dtype=int)

    if headerless:
        read_expr = f"frame = pd.read_csv({safe_name!r}, header=None)"
        val_expr = "frame.iloc[:, 0].astype(float).dropna().reset_index(drop=True)"
        lab_expr = (
            "frame.iloc[:, 1].astype(int).to_numpy()"
            if label_col is not None
            else "np.zeros(len(raw), dtype=int)"
        )
    else:
        read_expr = f"frame = pd.read_csv({safe_name!r})"
        val_expr = f"frame[{value_col!r}].astype(float).dropna().reset_index(drop=True)"
        lab_expr = (
            f"frame[{label_col!r}].astype(int).to_numpy()"
            if label_col is not None
            else "np.zeros(len(raw), dtype=int)"
        )

    if task == "forecasting":
        code = f"import pandas as pd\n\n{read_expr}\ny = {val_expr}"
    else:
        code = (
            "import numpy as np\n"
            "import pandas as pd\n\n"
            f"{read_expr}\n"
            f"raw = {val_expr}\n"
            f"y_true = {lab_expr}"
        )

    dataset_id = f"custom-{uuid.uuid4().hex[:8]}"
    public_entry = register_custom_dataset(
        {
            "id": dataset_id,
            "name": safe_name,
            "task": task,
            "source": "custom",
            "enabled": True,
            "online": False,
            "rows": int(len(values)),
            "has_labels": bool(label_col is not None),
            "code": code,
            "values": values.tolist(),
            "labels": labels.tolist(),
        }
    )
    return {
        "status": "ok",
        "dataset": public_entry,
        "rows": int(len(values)),
        "code": code,
    }


def start_background_server(
    host: str = "127.0.0.1",
    port: int = 8765,
) -> tuple[ThreadingHTTPServer, str]:
    """Start the Playground server in a background daemon thread (idempotent)."""
    with _SERVER_LOCK:
        if port != 0 and (host, port) in _BACKGROUND_SERVERS:
            httpd, url, thread = _BACKGROUND_SERVERS[(host, port)]
            if thread.is_alive() and httpd.fileno() != -1:
                return httpd, url
            _BACKGROUND_SERVERS.pop((host, port), None)
        httpd = _ReusableThreadingHTTPServer((host, port), PlaygroundHandler)
        actual_port = int(httpd.server_address[1])
        url = f"http://{host}:{actual_port}"
        thread = threading.Thread(
            target=httpd.serve_forever,
            kwargs={"poll_interval": 0.2},
            daemon=True,
            name=f"libraryts-playground-{actual_port}",
        )
        thread.start()
        _BACKGROUND_SERVERS[(host, actual_port)] = (httpd, url, thread)
        return httpd, url


def _catalog_status() -> str:
    global _FULL_CATALOG_STATUS
    if is_full_catalog_warm():
        _FULL_CATALOG_STATUS = "ready"
    return _FULL_CATALOG_STATUS


def _start_full_catalog_warmup(refresh_snapshot: bool = False) -> str:
    """Trigger full 300+ catalog discovery in a background thread without blocking HTTP."""
    global _FULL_CATALOG_STATUS
    with _WARM_LOCK:
        if is_full_catalog_warm():
            _FULL_CATALOG_STATUS = "ready"
            return _FULL_CATALOG_STATUS
        if _FULL_CATALOG_STATUS == "loading":
            return _FULL_CATALOG_STATUS
        _FULL_CATALOG_STATUS = "loading"

    def _worker():
        global _FULL_CATALOG_STATUS
        try:
            with _CATALOG_BUILD_LOCK:
                build_catalog(include_registered=True)
                if refresh_snapshot:
                    sys.stderr.write(f"Catalog snapshot refreshed: {write_snapshot()}\n")
            _FULL_CATALOG_STATUS = "ready"
        except Exception as exc:
            _FULL_CATALOG_STATUS = "idle"
            sys.stderr.write(f"Catalog warm-up skipped: {type(exc).__name__}: {exc}\n")

    threading.Thread(target=_worker, daemon=True, name="libraryts-catalog-warm").start()
    return _FULL_CATALOG_STATUS


def _downsample_preview(values, labels=None, max_points: int = 260) -> dict:
    """Downsample a 1-D series for the interactive Split & Range sparkline."""
    import numpy as np

    arr = np.asarray(values, dtype=float).ravel()
    n = int(arr.size)
    if n == 0:
        return {"preview": [], "preview_x": []}
    if n <= max_points:
        idxs = np.arange(n, dtype=int)
    else:
        idxs = np.linspace(0, n - 1, num=max_points, dtype=int)
        idxs = np.unique(idxs)
    out: dict = {
        "preview": [_clean_number(arr[i]) for i in idxs],
        "preview_x": [int(i) for i in idxs],
    }
    if labels is not None:
        lab = np.asarray(labels, dtype=int).ravel()
        if lab.size == n:
            markers = np.where(lab != 0)[0]
            if markers.size > 120:
                step = max(1, markers.size // 120)
                markers = markers[::step]
            out["preview_markers"] = [int(i) for i in markers]
    return out


def _dataset_info(dataset_id: str) -> dict:
    """Return lightweight shape metadata + sparkline preview without triggering downloads."""
    ds = get_dataset(dataset_id)
    if ds is None:
        return {"status": "error", "error": f"Unknown dataset: {dataset_id}"}
    task = ds.get("task")
    source = ds.get("source")
    info: dict = {
        "status": "ok",
        "dataset_id": ds["id"],
        "name": ds.get("name"),
        "task": task,
        "source": source,
        "online": bool(ds.get("online")),
    }
    if source == "ucr_uea":
        for k in ("n_instances_train", "n_instances_test", "n_classes", "is_univariate"):
            if ds.get(k) is not None:
                info[k] = ds[k]
        if ds.get("n_instances_train") is not None and ds.get("n_instances_test") is not None:
            info["train_instances"] = int(ds["n_instances_train"])
            info["test_instances"] = int(ds["n_instances_test"])
            info["total_instances"] = int(ds["n_instances_train"]) + int(ds["n_instances_test"])
        return info
    if source in {"synthetic", "custom"}:
        vals = ds.get("values") or ds.get("series") or []
        labs = ds.get("labels")
        info["length"] = int(len(vals))
        if labs is not None:
            info["positives"] = int(sum(1 for v in labs if v))
        info.update(_downsample_preview(vals, labs))
        return info
    if source in {"huggingface", "tsb_uad"}:
        return info
    try:
        if task == "forecasting":
            from runners import _load_forecasting_series

            y = _load_forecasting_series(ds, [])
            vals = y.dropna().to_numpy(dtype=float)
            info["length"] = int(len(vals))
            info.update(_downsample_preview(vals))
        elif task in {"anomaly_detection", "segmentation"}:
            from runners import _load_anomaly_series_raw

            raw, y_true, _ = _load_anomaly_series_raw(ds, {}, [])
            info["length"] = int(len(raw))
            info["positives"] = int(y_true.sum())
            info.update(_downsample_preview(raw.to_numpy(dtype=float), y_true))
        elif task in {"classification", "regression", "clustering"}:
            from runners import _load_panel_xy

            X_tr, y_tr, X_te, y_te = _load_panel_xy(ds, [])
            info["train_instances"] = int(len(y_tr))
            info["test_instances"] = int(len(y_te))
            info["total_instances"] = (
                int(len(y_tr)) if ds.get("single_split") else int(len(y_tr) + len(y_te))
            )
            try:
                cell = X_tr.iloc[0, 0] if hasattr(X_tr, "iloc") else X_tr[0, 0]
                info["series_length"] = int(len(cell))
            except Exception:
                pass
        elif task == "transformation":
            from course_runners import _load_transformation_series

            y, _ = _load_transformation_series(ds, [])
            vals = y.to_numpy(dtype=float)
            info["length"] = int(len(vals))
            info.update(_downsample_preview(vals))
        elif task == "pairwise_distance":
            from course_runners import _load_pairwise_dataset

            data = _load_pairwise_dataset(ds, [])
            info["length"] = int(len(data["x1"]))
            info.update(_downsample_preview(data["x1"]))
        elif task == "causal":
            from domain_runners import _load_causal_dataset

            X, edges = _load_causal_dataset(ds, [])
            info["length"] = int(len(X))
            info["n_vars"] = int(X.shape[1])
            info["true_edges"] = int(len(edges))
            try:
                first_col = X.iloc[:, 0].to_numpy(dtype=float)
                info.update(_downsample_preview(first_col))
            except Exception:
                pass
    except Exception:
        pass
    return info


class PlaygroundHandler(BaseHTTPRequestHandler):
    server_version = "LibraryTSPlayground/1.0"

    def do_GET(self):
        parsed = urlparse(self.path)
        path = _normalize_route_path(parsed.path)
        if path == "/api/health":
            self._json({"status": "ok", "full_catalog_status": _catalog_status()})
            return
        if path == "/api/catalog":
            qs = parse_qs(parsed.query)
            fast = qs.get("fast", [""])[0] in {"1", "true", "yes"}
            if fast:
                # Never block behind COMPUTE_LOCK for the fast course/core catalog:
                # returns in <50 ms even on a cold Colab VM so the page is never blank.
                # Once full discovery is warm in memory, returns the full 300+ catalog immediately.
                catalog = build_catalog(include_registered=True, fast=True)
                catalog["full_catalog_status"] = _catalog_status()
                self._json(catalog)
                return
            with _CATALOG_BUILD_LOCK:
                catalog = build_catalog(include_registered=True)
            catalog["full_catalog_status"] = _catalog_status()
            self._json(catalog)
            return
        if path == "/api/export/script":
            self._export(parsed.query, "code", "text/x-python", "experiment.py")
            return
        if path == "/api/export/report":
            self._export(parsed.query, "report", "text/markdown", "experiment.md")
            return
        if path == "/api/models":
            from trainer import list_trained_models

            self._json({"status": "ok", "models": list_trained_models()})
            return
        if path == "/api/dataset/info":
            ds_id = parse_qs(parsed.query).get("dataset_id", [""])[0]
            self._json(_dataset_info(ds_id))
            return
        if path in {"/", "/index.html"}:
            self._file(STATIC_ROOT / "index.html")
            return
        if parsed.path == "/cases":
            self.send_response(301)
            self.send_header("Location", "/cases/")
            self.end_headers()
            return
        if path == "/cases/benchmark":
            self.send_response(301)
            self.send_header("Location", "/benchmark")
            self.end_headers()
            return
        if path == "/cases/course":
            self.send_response(301)
            self.send_header("Location", "/course")
            self.end_headers()
            return
        if path in {"/cases", "/cases/index.html"}:
            cases_html = (HERE / "cases" / "index.html").resolve()
            if cases_html.is_file():
                self._raw_file(cases_html)
            else:
                self._json(
                    {"status": "error", "error": "playground/cases/index.html not found"},
                    status=404,
                )
            return
        if path == "/cases/cases.json":
            cases_json = (HERE / "cases" / "cases.json").resolve()
            if cases_json.is_file():
                self._raw_file(cases_json)
            else:
                self._json({"status": "error", "error": "cases.json not found"}, status=404)
            return
        if path.startswith("/cases/figures/"):
            fig_root = (HERE / "cases" / "figures").resolve()
            fig_file = (fig_root / path[len("/cases/figures/"):]).resolve()
            if fig_root in fig_file.parents and fig_file.is_file():
                self._raw_file(fig_file)
            else:
                self._json({"status": "error", "error": "Figure not found"}, status=404)
            return
        if path in {"/course", "/course/index.html"}:
            course_html = (HERE / "course" / "index.html").resolve()
            if course_html.is_file():
                self._raw_file(course_html)
            else:
                self._json(
                    {"status": "error", "error": "playground/course/index.html not found"},
                    status=404,
                )
            return
        if path in {"/benchmark", "/benchmark.html", "/benchmark/index.html"}:
            leaderboard = (HERE / "benchmark" / "leaderboard.html").resolve()
            if leaderboard.is_file():
                self._raw_file(leaderboard)
            else:
                self._json(
                    {
                        "status": "error",
                        "error": "leaderboard.html not built; run "
                        "`python playground/benchmark/build_state.py` first",
                    },
                    status=404,
                )
            return
        if path == "/api/benchmark":
            state = HERE / "benchmark" / "state.json"
            if not state.is_file():
                self._json(
                    {
                        "status": "error",
                        "error": "state.json not built; run "
                        "`python playground/benchmark/build_state.py` first",
                    },
                    status=404,
                )
                return
            self._json(json.loads(state.read_text(encoding="utf-8")))
            return
        self._file(STATIC_ROOT / path.lstrip("/"))

    def do_POST(self):
        parsed = urlparse(self.path)
        path = _normalize_route_path(parsed.path)
        if path == "/api/catalog/warm":
            status = _start_full_catalog_warmup(refresh_snapshot=False)
            self._json({"status": "ok", "full_catalog_status": status})
            return
        if path not in {
            "/api/run",
            "/api/train",
            "/api/analyze",
            "/api/dist",
            "/api/evaluate",
            "/api/preview/code",
            "/api/datasets/synthetic",
            "/api/datasets/upload",
        }:
            self._json({"status": "error", "error": "Not found"}, status=404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8")
            spec = json.loads(body) if body else {}
            if path == "/api/preview/code":
                result = self._compute(path, spec)
            else:
                with COMPUTE_LOCK:
                    result = self._compute(path, spec)
            self._json(result)
        except PlaygroundError as exc:
            self._json({"status": "blocked", "error": str(exc)}, status=200)
        except Exception as exc:
            self._json(
                {"status": "error", "error": f"{type(exc).__name__}: {exc}"},
                status=500,
            )

    @staticmethod
    def _compute(path: str, spec: dict):
        if path == "/api/preview/code":
            return {"status": "ok", "code": preview_script(spec)}
        if path == "/api/datasets/synthetic":
            return _handle_synthetic_dataset(spec)
        if path == "/api/datasets/upload":
            return _handle_upload_dataset(spec)
        if path == "/api/analyze":
            from analyzer import run_analysis

            return run_analysis(spec)
        if path == "/api/dist":
            from domain_runners import distance_report

            max_instances = int(spec.get("max_instances") or 20)
            if max_instances < 2:
                raise PlaygroundError("max_instances must be >= 2.")
            return {
                "status": "ok",
                **distance_report(
                    spec.get("dataset_id"),
                    list(spec.get("metrics") or []),
                    spec.get("params") or {},
                    max_instances,
                ),
            }
        if path == "/api/evaluate":
            from runners import evaluate_saved_run

            saved = get_run(spec.get("run_id") or "")
            if saved is None:
                raise PlaygroundError(
                    f"Unknown run_id: {spec.get('run_id')!r}; run an experiment first."
                )
            metric_ids = list(spec.get("metrics") or [])
            if not metric_ids:
                raise PlaygroundError("Pick at least one metric to evaluate.")
            return evaluate_saved_run(saved, metric_ids)
        if path == "/api/train":
            from trainer import train as train_model

            return train_model(spec)
        if spec.get("model_id"):
            # Same code path as `libraryts run --model-id`.
            from trainer import run_trained_model

            result = run_trained_model(
                spec["model_id"],
                spec.get("dataset_id"),
                spec.get("params") or {},
                spec.get("metrics") or [],
            )
            if result.get("run_id"):
                store_run(result["run_id"], result)
            return result
        return run_experiment(spec)

    def log_message(self, fmt, *args):
        sys.stderr.write("[%s] %s\n" % (self.log_date_time_string(), fmt % args))

    def _export(self, query: str, key: str, content_type: str, filename: str):
        run_id = parse_qs(query).get("run_id", [""])[0]
        result = get_run(run_id)
        if result is None:
            self._json({"status": "error", "error": f"Unknown run_id: {run_id}"}, status=404)
            return
        payload = result[key].encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Content-Disposition", f'inline; filename="{filename}"')
        self.end_headers()
        self.wfile.write(payload)

    def _json(self, payload, status: int = 200):
        try:
            import numpy as np
        except ImportError:
            np = None

        def sanitize(obj):
            if isinstance(obj, float):
                return obj if math.isfinite(obj) else None
            if isinstance(obj, dict):
                return {k: sanitize(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [sanitize(v) for v in obj]
            if np is not None:
                if isinstance(obj, np.ndarray):
                    return [sanitize(v) for v in obj.tolist()]
                if isinstance(obj, np.generic):
                    return sanitize(obj.item())
            return obj

        body = json.dumps(sanitize(payload), indent=2, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path):
        try:
            resolved = path.resolve(strict=True)
            resolved.relative_to(STATIC_ROOT.resolve())
        except (OSError, ValueError):
            self._json({"status": "error", "error": "Not found"}, status=404)
            return
        self._raw_file(resolved)

    def _raw_file(self, path: Path):
        """Serve a trusted file without the STATIC_ROOT containment check."""
        if not path.is_file():
            self._json({"status": "error", "error": "Not found"}, status=404)
            return
        body = path.read_bytes()
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.end_headers()
        self.wfile.write(body)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--refresh-snapshot",
        action="store_true",
        help="also rewrite the tracked agent catalog snapshot "
        "(.agent/skills/time-series-sandbox/catalog_snapshot.json); off by default "
        "so starting the server never dirties the working tree",
    )
    args = parser.parse_args()

    httpd = _ReusableThreadingHTTPServer((args.host, args.port), PlaygroundHandler)
    url = f"http://{args.host}:{args.port}"

    _start_full_catalog_warmup(refresh_snapshot=bool(args.refresh_snapshot))

    print(f"LibraryTS Playground running at {url}")
    print("Press Ctrl+C to stop.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping LibraryTS Playground GUI.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
