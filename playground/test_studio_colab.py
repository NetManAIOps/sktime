"""Tests for Playground Studio backend, Colab helpers, and custom/synthetic data APIs."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import catalog
import colab
import libraryts
import runners
import server


class BoundedCachesAndCatalogTests(unittest.TestCase):
    def tearDown(self):
        runners.RUNS.clear()
        catalog.CUSTOM_DATASETS.clear()

    def test_runs_lru_cap(self):
        runners.RUNS.clear()
        total = runners.MAX_RUNS + 10
        for i in range(runners.MAX_RUNS):
            runners.store_run(f"run-{i}", {"run_id": f"run-{i}", "idx": i})
        self.assertEqual(len(runners.RUNS), runners.MAX_RUNS)

        # Touch run-0 so it becomes most-recently-used and survives eviction.
        hit = runners.get_run("run-0")
        self.assertIsNotNone(hit)
        self.assertEqual(hit["idx"], 0)

        for i in range(runners.MAX_RUNS, total):
            runners.store_run(f"run-{i}", {"run_id": f"run-{i}", "idx": i})

        self.assertEqual(len(runners.RUNS), runners.MAX_RUNS)
        self.assertIn("run-0", runners.RUNS)
        # run-1..run-10 should have been evicted.
        self.assertNotIn("run-1", runners.RUNS)
        self.assertNotIn("run-10", runners.RUNS)
        self.assertIn(f"run-{total - 1}", runners.RUNS)

    def test_custom_datasets_lru_and_catalog_integration(self):
        catalog.CUSTOM_DATASETS.clear()
        for i in range(catalog.MAX_CUSTOM_DATASETS + 5):
            pub = catalog.register_custom_dataset(
                {
                    "id": f"custom-ds-{i}",
                    "name": f"Custom {i}",
                    "task": "forecasting",
                    "source": "custom",
                    "values": [1.0, 2.0, 3.0, 4.0, 5.0],
                    "labels": [0, 0, 0, 0, 0],
                    "code": "y = None",
                }
            )
            self.assertNotIn("values", pub)
            self.assertNotIn("labels", pub)

        self.assertEqual(len(catalog.CUSTOM_DATASETS), catalog.MAX_CUSTOM_DATASETS)
        self.assertIsNone(catalog.get_custom_dataset("custom-ds-0"))
        latest_id = f"custom-ds-{catalog.MAX_CUSTOM_DATASETS + 4}"
        full = catalog.get_dataset(latest_id)
        self.assertIsNotNone(full)
        self.assertEqual(full["values"], [1.0, 2.0, 3.0, 4.0, 5.0])

        cat = catalog.build_catalog(include_registered=False)
        ds_by_id = {d["id"]: d for d in cat["datasets"]}
        self.assertIn(latest_id, ds_by_id)
        self.assertNotIn("values", ds_by_id[latest_id])
        self.assertNotIn("labels", ds_by_id[latest_id])
        compat_pairs = {(c["algorithm_id"], c["dataset_id"]) for c in cat["compatibility"]}
        self.assertIn(("naive-seasonal-last", latest_id), compat_pairs)

    def test_devad_legacy_tagging_and_cli_no_legacy_flag(self):
        self.assertEqual(catalog._DISK_CACHE_SCHEMA, 3)
        discovered = catalog.discover_registered_algorithms()
        devad_rows = [
            row
            for row in discovered
            if str(row.get("module", "")).startswith("sktime.detection.adapters.devad.")
        ]
        self.assertTrue(devad_rows, "Expected DevAD detectors in registry discovery")
        all_ids = {row["id"] for row in discovered}
        for row in devad_rows:
            self.assertTrue(row.get("legacy"), f"{row['id']} should have legacy=True")
            superseding = row.get("superseding_algorithm")
            self.assertIsNotNone(superseding, f"{row['id']} should link to native counterpart")
            self.assertIn(superseding, all_ids)

        def run_cli(argv):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = libraryts.main(argv)
            return rc, json.loads(buf.getvalue())

        rc_all, env_all = run_cli(["ls", "algorithms", "--task", "anomaly_detection", "--all"])
        self.assertEqual(rc_all, 0)
        legacy_in_all = [r for r in env_all["data"]["rows"] if r.get("legacy")]
        self.assertTrue(legacy_in_all)

        rc_clean, env_clean = run_cli(
            ["ls", "algorithms", "--task", "anomaly_detection", "--all", "--no-legacy"]
        )
        self.assertEqual(rc_clean, 0)
        self.assertFalse([r for r in env_clean["data"]["rows"] if r.get("legacy")])
        self.assertLess(env_clean["data"]["count"], env_all["data"]["count"])


class SyntheticAndPreviewScriptTests(unittest.TestCase):
    def tearDown(self):
        catalog.CUSTOM_DATASETS.clear()

    def test_make_synthetic_series_deterministic_and_shaped(self):
        s1, l1 = colab.make_synthetic_series(
            length=150,
            trend=0.1,
            seasonal_amp=2.5,
            seasonal_period=12,
            noise=0.2,
            anomaly_count=4,
            level_shift=5.0,
            seed=123,
        )
        s2, l2 = colab.make_synthetic_series(
            length=150,
            trend=0.1,
            seasonal_amp=2.5,
            seasonal_period=12,
            noise=0.2,
            anomaly_count=4,
            level_shift=5.0,
            seed=123,
        )
        s3, _l3 = colab.make_synthetic_series(length=150, seed=999)

        self.assertIsInstance(s1, pd.Series)
        self.assertIsInstance(l1, np.ndarray)
        self.assertEqual(len(s1), 150)
        self.assertEqual(len(l1), 150)
        self.assertEqual(int(l1.sum()), 4)
        np.testing.assert_allclose(s1.to_numpy(), s2.to_numpy())
        np.testing.assert_array_equal(l1, l2)
        self.assertFalse(np.allclose(s1.to_numpy(), s3.to_numpy()))
        # Positive trend + level shift should make second half higher than first half.
        self.assertGreater(s1.iloc[75:].mean(), s1.iloc[:75].mean() + 5.0)

    def test_preview_script_matches_generate_script_without_fitting(self):
        spec = {
            "task": "forecasting",
            "dataset_id": "airline",
            "algorithm_id": "naive-seasonal-last",
            "preprocessors": [
                {"id": "registered-preprocessor-LogTransformer", "params": {}},
                {"id": "registered-preprocessor-Detrender", "params": {}},
            ],
            "params": {"horizon": 6, "seasonal_period": 12},
        }
        code = runners.preview_script(spec)
        self.assertIn("LogTransformer()", code)
        self.assertIn("Detrender()", code)
        self.assertIn("NaiveForecaster", code)
        self.assertIn("horizon = 6", code)

        result = runners.run_experiment(spec)
        self.assertEqual(code, result["code"])

        # Registered estimator preview works without fitting
        reg_code = runners.preview_script(
            {
                "task": "forecasting",
                "dataset_id": "airline",
                "algorithm_id": "registered-forecasting-PolynomialTrendForecaster",
                "params": {"horizon": 8, "degree": 2},
            }
        )
        self.assertIn("PolynomialTrendForecaster(degree=2)", reg_code)
        self.assertIn("horizon = 8", reg_code)

        # User plugin preview works cleanly
        user_code = runners.preview_script(
            {
                "task": "forecasting",
                "dataset_id": "airline",
                "algorithm_id": "user-seasonal_ma",
                "params": {"horizon": 6},
            }
        )
        self.assertIn("experiments.seasonal_ma", user_code)

        # Causal preview works cleanly
        causal_code = runners.preview_script(
            {
                "task": "causal",
                "dataset_id": "causal-sachs",
                "algorithm_id": "causal-notears",
                "params": {"max_samples": 500},
            }
        )
        self.assertIn("NOTEARS", causal_code)
        self.assertIn("load_sachs", causal_code)

    def test_synthetic_dataset_end_to_end_and_executable_script(self):
        # Forecasting synthetic
        fc_payload = server._handle_synthetic_dataset(
            {
                "task": "forecasting",
                "name": "Lab Signal",
                "length": 120,
                "trend": 0.05,
                "seasonal_amp": 2.0,
                "seasonal_period": 12,
                "noise": 0.2,
                "anomaly_count": 0,
                "seed": 7,
            }
        )
        ds_id = fc_payload["dataset"]["id"]
        spec = {
            "task": "forecasting",
            "dataset_id": ds_id,
            "algorithm_id": "naive-seasonal-last",
            "params": {"horizon": 12, "seasonal_period": 12},
        }
        preview_code = runners.preview_script(spec)
        result = runners.run_experiment(spec)
        self.assertEqual(result["status"], "ok")
        self.assertIn("MAE", result["metrics"])
        self.assertEqual(preview_code, result["code"])
        self.assertIn("make_synthetic_series", result["code"])
        self.assertNotIn("values", result["dataset"])

        # Execute the generated script to verify it is genuinely runnable Python!
        ns: dict = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(result["code"], "<generated-fc>", "exec"), ns)
        self.assertIn("y_pred", ns)
        self.assertEqual(len(ns["y_pred"]), 12)

        # Anomaly synthetic
        ad_payload = server._handle_synthetic_dataset(
            {
                "task": "anomaly_detection",
                "name": "Lab Spikes",
                "length": 160,
                "anomaly_count": 5,
                "seed": 11,
            }
        )
        ad_id = ad_payload["dataset"]["id"]
        ad_spec = {
            "task": "anomaly_detection",
            "dataset_id": ad_id,
            "algorithm_id": "threshold-detector",
            "params": {"threshold": 2.5, "window": 24},
        }
        ad_result = runners.run_experiment(ad_spec)
        self.assertEqual(ad_result["status"], "ok")
        self.assertGreater(ad_result["metrics"]["Detected"], 0)
        self.assertEqual(ad_result["metrics"]["Ground Truth"], 5)
        self.assertIn("make_synthetic_series", ad_result["code"])

        ad_ns: dict = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(ad_result["code"], "<generated-ad>", "exec"), ad_ns)
        self.assertEqual(len(ad_ns["y_pred"]), 160)


class ColabHelpersTests(unittest.TestCase):
    def test_launch_studio_idempotent_and_colab_hook(self):
        httpd1, url1 = server.start_background_server(host="127.0.0.1", port=0)
        port = httpd1.server_address[1]
        try:
            httpd2, url2 = server.start_background_server(host="127.0.0.1", port=port)
            self.assertIs(httpd1, httpd2)
            self.assertEqual(url1, url2)

            # Local fallback mode
            with contextlib.redirect_stdout(io.StringIO()):
                returned_url = colab.launch_studio(port=port, preset="lec7-forecasting")
            self.assertEqual(returned_url, f"http://127.0.0.1:{port}/?preset=lec7-forecasting")

            # Deep-link query mode (exact task + dataset + algorithm + params + preprocessors)
            with contextlib.redirect_stdout(io.StringIO()):
                deep_url = colab.launch_studio(
                    port=port,
                    task="forecasting",
                    dataset="airline",
                    algorithm="recursive-sma",
                    preprocessors=["registered-preprocessor-LogTransformer"],
                    params={"horizon": 24, "window": 5, "context_window": 0},
                )
            self.assertIn("task=forecasting", deep_url)
            self.assertIn("dataset=airline", deep_url)
            self.assertIn("algorithm=recursive-sma", deep_url)
            self.assertIn("autorun=1", deep_url)
            self.assertIn("params=", deep_url)
            self.assertIn("preprocessors=", deep_url)

            # Simulated Google Colab mode (window + iframe)
            calls: list[tuple] = []
            fake_output = types.SimpleNamespace(
                serve_kernel_port_as_window=lambda p, path="/": calls.append(("window", p, path)),
                serve_kernel_port_as_iframe=lambda p, path="/", height="860": calls.append(
                    ("iframe", p, path, height)
                ),
            )
            fake_colab = types.ModuleType("google.colab")
            fake_colab.output = fake_output
            fake_google = types.ModuleType("google")
            fake_google.colab = fake_colab

            with mock.patch.dict(
                sys.modules,
                {
                    "google": fake_google,
                    "google.colab": fake_colab,
                    "google.colab.output": fake_output,
                },
            ):
                colab.launch_studio(port=port, preset="lec8-anomaly", mode="window")
                colab.launch_studio(port=port, preset="lec2-preprocessing", mode="iframe", height=720)

            self.assertEqual(
                calls,
                [
                    ("window", port, "/?preset=lec8-anomaly"),
                    ("iframe", port, "/?preset=lec2-preprocessing", "720"),
                ],
            )
        finally:
            httpd1.shutdown()
            httpd1.server_close()

    def test_arenas_fallback_without_ipywidgets(self):
        with mock.patch.dict(sys.modules, {"ipywidgets": None}):
            with contextlib.redirect_stdout(io.StringIO()):
                fc_res = colab.forecasting_arena()
                ad_res = colab.anomaly_arena()
        self.assertGreaterEqual(len(fc_res["metrics"]), 2)
        self.assertIn("NaiveForecaster", fc_res["code"])
        self.assertGreaterEqual(len(ad_res["metrics"]), 2)
        self.assertIn("ThresholdDetector", ad_res["code"])

    def test_arenas_guard_deseasonalizer_without_statsmodels(self):
        with mock.patch("importlib.util.find_spec", return_value=None):
            self.assertNotIn("Deseasonalizer", colab._available_forecasting_preprocessors())
            self.assertNotIn("Deseasonalizer", colab._available_anomaly_preprocessors())
            fc_res = colab._run_forecasting_arena_comparison(
                dataset_name="Airline",
                preprocessors=["LogTransformer", "Deseasonalizer"],
                models=["NaiveForecaster (seasonal)"],
            )
            ad_res = colab._run_anomaly_arena_comparison(
                dataset_name="Synthetic",
                preprocessors=["Detrender", "Deseasonalizer"],
                models=["ThresholdDetector"],
            )
        self.assertIn("LogTransformer()", fc_res["code"])
        self.assertNotIn("Deseasonalizer", fc_res["code"])
        self.assertIn("Detrender()", ad_res["code"])
        self.assertNotIn("Deseasonalizer", ad_res["code"])


class PlaygroundHttpEndpointsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd, cls.base_url = server.start_background_server(host="127.0.0.1", port=0)

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def tearDown(self):
        catalog.CUSTOM_DATASETS.clear()

    def _get(self, path: str) -> tuple[int, str, bytes]:
        req = urllib.request.Request(f"{self.base_url}{path}", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, resp.headers.get("Content-Type", ""), resp.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.headers.get("Content-Type", ""), exc.read()

    def _post_json(self, path: str, payload: dict) -> tuple[int, dict]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_health_and_trailing_slash(self):
        for route in ("/api/health", "/api/health/"):
            status, _ct, body = self._get(route)
            self.assertEqual(status, 200, route)
            payload = json.loads(body.decode("utf-8"))
            self.assertEqual(payload["status"], "ok")
            self.assertIn(payload.get("full_catalog_status"), {"idle", "loading", "ready"})

    def test_fast_catalog_endpoint(self):
        status, _ct, body = self._get("/api/catalog?fast=1")
        self.assertEqual(status, 200)
        payload = json.loads(body.decode("utf-8"))
        self.assertIn(payload.get("catalog_mode"), {"fast", "full"})
        task_ids = {t["id"] for t in payload.get("tasks", [])}
        self.assertIn("anomaly_detection", task_ids)
        self.assertIn("segmentation", task_ids)

        algos = payload.get("algorithms", [])
        algo_ids = {a["id"] for a in algos}
        pre_ids = {p["id"] for p in payload.get("preprocessors", [])}

        # Unified full catalog hydrated immediately from bundled snapshot
        self.assertGreaterEqual(len(algos), 300)
        self.assertIn("registered-forecasting-PolynomialTrendForecaster", algo_ids)
        self.assertIn("registered-segmentation-MLEBinSeg", algo_ids)
        self.assertIn("registered-segmentation-ClaSPSegmentation", algo_ids)
        self.assertIn("registered-segmentation-BinarySegmentation", algo_ids)
        self.assertIn("registered-segmentation-PELT", algo_ids)
        self.assertIn("registered-anomaly_detection-FITS", algo_ids)
        self.assertIn("registered-anomaly_detection-AnomalyTransformer", algo_ids)
        self.assertIn("registered-classification-KNeighborsTimeSeriesClassifier", algo_ids)
        self.assertIn("registered-classification-RocketClassifier", algo_ids)
        self.assertIn("registered-preprocessor-MovingAverageTransformer", pre_ids)
        self.assertIn("registered-preprocessor-LogTransformer", pre_ids)

        # Clean task separation: zero segmentation/CP detectors in anomaly_detection
        ad_subtypes = {
            a.get("subtype") for a in algos if a.get("task") == "anomaly_detection"
        }
        self.assertNotIn("change_point", ad_subtypes)
        self.assertNotIn("segmentation", ad_subtypes)
        seg_algos = [a for a in algos if a.get("task") == "segmentation"]
        self.assertGreaterEqual(len(seg_algos), 15)
        self.assertTrue(
            all(a.get("subtype") in {"change_point", "segmentation"} for a in seg_algos)
        )

        # Classification datasets: all 9 built-in local + 162 UCR/UEA archive datasets
        cls_ds = [d for d in payload.get("datasets", []) if d.get("task") == "classification"]
        cls_ids = {d["id"] for d in cls_ds}
        for local_id in (
            "unit-test",
            "arrow-head",
            "italy-power-demand",
            "gunpoint",
            "basic-motions",
            "osu-leaf",
            "japanese-vowels",
            "acsf1",
            "plaid",
        ):
            self.assertIn(local_id, cls_ids)
        ucr_cls = [d for d in cls_ds if d.get("source") == "ucr_uea"]
        self.assertGreaterEqual(len(ucr_cls), 160)
        self.assertIn("ucr-ecg200", cls_ids)
        self.assertIn("ucr-coffee", cls_ids)

        # Segmentation datasets cleanly separated from anomaly_detection datasets
        seg_ds_ids = {d["id"] for d in payload.get("datasets", []) if d.get("task") == "segmentation"}
        ad_ds_ids = {d["id"] for d in payload.get("datasets", []) if d.get("task") == "anomaly_detection"}
        self.assertEqual(seg_ds_ids, {"lec5-square-trend", "gunpoint-seg", "electric-devices-seg"})
        self.assertFalse(seg_ds_ids & ad_ds_ids)

    def test_course_route(self):
        course_html = HERE / "course" / "index.html"
        for route in ("/course", "/course/"):
            status, ct, body = self._get(route)
            if course_html.is_file():
                self.assertEqual(status, 200, route)
                self.assertIn("text/html", ct)
            else:
                self.assertEqual(status, 404, route)
                self.assertEqual(json.loads(body.decode("utf-8"))["status"], "error")

    def test_cases_route_and_figures(self):
        for route in ("/cases", "/cases/", "/cases/index.html"):
            status, ct, body = self._get(route)
            self.assertEqual(status, 200, route)
            self.assertIn("text/html", ct)
            self.assertIn(b"Time series intelligence, verified and agent-ready.", body)
        st_j, ct_j, body_j = self._get("/cases/cases.json")
        self.assertEqual(st_j, 200)
        self.assertIn("application/json", ct_j)
        cases = json.loads(body_j.decode("utf-8"))
        self.assertEqual(len(cases), 36)
        st_f, ct_f, body_f = self._get(f"/cases/{cases[0]['figure']}")
        self.assertEqual(st_f, 200)
        self.assertIn("image/png", ct_f)
        self.assertTrue(body_f.startswith(b"\x89PNG"))

    def test_preview_code_endpoint(self):
        status, payload = self._post_json(
            "/api/preview/code/",
            {
                "task": "forecasting",
                "dataset_id": "airline",
                "algorithm_id": "naive-seasonal-last",
                "params": {"horizon": 9, "seasonal_period": 12},
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "ok")
        self.assertIn("horizon = 9", payload["code"])
        self.assertIn("NaiveForecaster", payload["code"])

    def test_synthetic_endpoint_and_run(self):
        status, payload = self._post_json(
            "/api/datasets/synthetic",
            {
                "task": "anomaly_detection",
                "name": "HTTP Synthetic",
                "length": 150,
                "anomaly_count": 4,
                "seed": 42,
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "ok")
        ds = payload["dataset"]
        self.assertEqual(ds["source"], "synthetic")
        self.assertNotIn("values", ds)
        self.assertNotIn("labels", ds)
        self.assertEqual(len(payload["preview"]), 150)
        self.assertIn("make_synthetic_series", payload["code"])

        run_status, run_payload = self._post_json(
            "/api/run",
            {
                "task": "anomaly_detection",
                "dataset_id": ds["id"],
                "algorithm_id": "threshold-detector",
                "params": {"threshold": 2.5, "window": 24},
            },
        )
        self.assertEqual(run_status, 200)
        self.assertEqual(run_payload["status"], "ok")
        self.assertEqual(run_payload["metrics"]["Ground Truth"], 4)
        self.assertGreater(run_payload["metrics"]["Detected"], 0)

    def test_csv_upload_endpoint_variants_and_run(self):
        # 1) timestamp,value for forecasting
        fc_csv = "timestamp,value\n" + "\n".join(
            f"2024-01-{i+1:02d},{10.0 + 0.5 * i + np.sin(i):.4f}" for i in range(30)
        )
        status, payload = self._post_json(
            "/api/datasets/upload",
            {"task": "forecasting", "name": "sensor.csv", "csv_text": fc_csv},
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["rows"], 30)
        self.assertNotIn("values", payload["dataset"])
        self.assertIn("sensor.csv", payload["code"])

        run_status, run_payload = self._post_json(
            "/api/run",
            {
                "task": "forecasting",
                "dataset_id": payload["dataset"]["id"],
                "algorithm_id": "naive-seasonal-last",
                "params": {"horizon": 5, "seasonal_period": 4},
            },
        )
        self.assertEqual(run_status, 200)
        self.assertEqual(run_payload["status"], "ok")
        self.assertIn("MAE", run_payload["metrics"])

        # 2) data,label for anomaly_detection
        ad_rows = []
        for i in range(60):
            val = 100.0 if i in (20, 45) else (10.0 + np.sin(i / 4.0))
            lab = 1 if i in (20, 45) else 0
            ad_rows.append(f"{val:.4f},{lab}")
        ad_csv = "data,label\n" + "\n".join(ad_rows)
        status2, payload2 = self._post_json(
            "/api/datasets/upload",
            {"task": "anomaly_detection", "name": "anoms.csv", "csv_text": ad_csv},
        )
        self.assertEqual(status2, 200)
        self.assertEqual(payload2["status"], "ok")
        self.assertEqual(payload2["rows"], 60)
        self.assertTrue(payload2["dataset"]["has_labels"])

        run_status2, run_payload2 = self._post_json(
            "/api/run",
            {
                "task": "anomaly_detection",
                "dataset_id": payload2["dataset"]["id"],
                "algorithm_id": "threshold-detector",
                "params": {"threshold": 2.5, "window": 12},
            },
        )
        self.assertEqual(run_status2, 200)
        self.assertEqual(run_payload2["status"], "ok")
        self.assertEqual(run_payload2["metrics"]["Ground Truth"], 2)
        self.assertGreaterEqual(run_payload2["metrics"]["Recall"], 0.5)

        # 3) headerless single numeric column
        headerless_csv = "\n".join(f"{5.0 + i * 0.2:.2f}" for i in range(25))
        status3, payload3 = self._post_json(
            "/api/datasets/upload",
            {"task": "forecasting", "name": "bare.csv", "csv_text": headerless_csv},
        )
        self.assertEqual(status3, 200)
        self.assertEqual(payload3["rows"], 25)
        self.assertIn("header=None", payload3["code"])

    def test_course_transformation_pairwise_changepoint_and_clustering_waveforms(self):
        # 1) Transformation & Decomposition task
        st_tx, res_tx = self._post_json(
            "/api/run",
            {
                "task": "transformation",
                "dataset_id": "tx-etth-display",
                "algorithm_id": "tx-classical-decomp",
                "params": {"window_size": 24},
            },
        )
        self.assertEqual(st_tx, 200)
        self.assertEqual(res_tx["status"], "ok")
        self.assertEqual(res_tx["series"]["kind"], "decomposition")
        self.assertIn("seasonal", res_tx["series"]["points"][0])
        self.assertIn("trend", res_tx["series"]["points"][0])

        # 2) Pairwise Distance task (DTW + SBD + SMETS)
        st_pw, res_pw = self._post_json(
            "/api/run",
            {
                "task": "pairwise_distance",
                "dataset_id": "pw-dtw-shift",
                "algorithm_id": "pw-dtw",
                "params": {},
            },
        )
        self.assertEqual(st_pw, 200)
        self.assertEqual(res_pw["status"], "ok")
        self.assertEqual(res_pw["series"]["kind"], "dtw_alignment")
        self.assertGreater(len(res_pw["series"]["path"]), 10)

        st_smets, res_smets = self._post_json(
            "/api/run",
            {
                "task": "pairwise_distance",
                "dataset_id": "pw-smets-mts",
                "algorithm_id": "pw-smets",
                "params": {"p_norm": 2, "uts_metric": "linear"},
            },
        )
        self.assertEqual(st_smets, 200)
        self.assertEqual(res_smets["series"]["kind"], "smets_breakdown")

        # 3) Change-Point & Segmentation task (Lec 5 SquareTrend + MLEBinSeg + BinarySegmentation + GGS)
        st_cp, res_cp = self._post_json(
            "/api/run",
            {
                "task": "segmentation",
                "dataset_id": "lec5-square-trend",
                "algorithm_id": "registered-segmentation-MLEBinSeg",
                "params": {"beta": 40},
            },
        )
        self.assertEqual(st_cp, 200)
        self.assertEqual(res_cp["status"], "ok")
        self.assertEqual(res_cp["task"], "segmentation")
        self.assertEqual(res_cp["series"]["kind"], "changepoint")
        self.assertEqual(res_cp["series"]["change_points"], [42, 84, 126, 168, 210, 252, 294])
        self.assertAlmostEqual(res_cp["metrics"]["Covering"], 1.0, places=3)
        self.assertAlmostEqual(res_cp["metrics"]["CP F1"], 1.0, places=3)

        # Dense segmenter (GreedyGaussianSegmentation) extracts transition change points cleanly
        st_ggs, res_ggs = self._post_json(
            "/api/run",
            {
                "task": "segmentation",
                "dataset_id": "lec5-square-trend",
                "algorithm_id": "registered-segmentation-GreedyGaussianSegmentation",
                "params": {"k_max": 5},
            },
        )
        self.assertEqual(st_ggs, 200)
        self.assertEqual(res_ggs["status"], "ok")
        self.assertEqual(res_ggs["series"]["kind"], "changepoint")
        self.assertLessEqual(len(res_ggs["series"]["change_points"]), 10)
        self.assertGreater(len(res_ggs["series"]["change_points"]), 0)

        # Backward-compatible legacy alias still resolves seamlessly
        st_legacy, res_legacy = self._post_json(
            "/api/run",
            {
                "task": "anomaly_detection",
                "dataset_id": "lec5-square-trend",
                "algorithm_id": "registered-anomaly_detection-MLEBinSeg",
                "params": {"beta": 40},
            },
        )
        self.assertEqual(st_legacy, 200)
        self.assertEqual(res_legacy["status"], "ok")
        self.assertEqual(res_legacy["task"], "segmentation")
        self.assertEqual(res_legacy["series"]["change_points"], [42, 84, 126, 168, 210, 252, 294])

        # Synthetic segmentation dataset with level-shift ground-truth CP
        st_syn_seg, syn_seg = self._post_json(
            "/api/datasets/synthetic",
            {"task": "segmentation", "name": "Step Shift", "length": 120, "level_shift": 6.0, "seed": 7},
        )
        self.assertEqual(st_syn_seg, 200)
        self.assertEqual(syn_seg["status"], "ok")
        self.assertEqual(syn_seg["dataset"]["task"], "segmentation")
        st_seg_run, res_seg_run = self._post_json(
            "/api/run",
            {
                "task": "segmentation",
                "dataset_id": syn_seg["dataset"]["id"],
                "algorithm_id": "registered-segmentation-MLEBinSeg",
                "params": {"beta": 20},
            },
        )
        self.assertEqual(st_seg_run, 200)
        self.assertEqual(res_seg_run["status"], "ok")
        self.assertEqual(res_seg_run["series"]["true_change_points"], [60])

        # Newly exposed built-in classification dataset runs cleanly
        st_bm, res_bm = self._post_json(
            "/api/run",
            {
                "task": "classification",
                "dataset_id": "basic-motions",
                "algorithm_id": "summary-random-forest",
                "params": {"n_estimators": 10, "random_state": 7},
            },
        )
        self.assertEqual(st_bm, 200)
        self.assertEqual(res_bm["status"], "ok")
        self.assertIn("Accuracy", res_bm["metrics"])

        # 4) Clustering waveform grid payload (Lec 4 3-shape dataset)
        st_cl, res_cl = self._post_json(
            "/api/run",
            {
                "task": "clustering",
                "dataset_id": "lec4-kshape-shapes",
                "algorithm_id": "ts-kmeans",
                "params": {"n_clusters": 3},
            },
        )
        self.assertEqual(st_cl, 200)
        self.assertEqual(res_cl["series"]["kind"], "clustering")
        self.assertEqual(len(res_cl["series"]["waveforms"]), 12)
        self.assertAlmostEqual(res_cl["metrics"]["ARI"], 1.0, places=3)

    def test_dataset_info_and_unified_slice_split_endpoints(self):
        # 1) Lightweight /api/dataset/info metadata + downsampled waveform preview without network downloads
        st_fc, _, body_fc = self._get("/api/dataset/info?dataset_id=airline")
        self.assertEqual(st_fc, 200)
        info_fc = json.loads(body_fc.decode("utf-8"))
        self.assertEqual(info_fc["length"], 144)
        self.assertEqual(len(info_fc.get("preview", [])), 144)
        self.assertEqual(len(info_fc.get("preview_x", [])), 144)

        st_gp, _, body_gp = self._get("/api/dataset/info?dataset_id=gunpoint")
        self.assertEqual(st_gp, 200)
        info_gp = json.loads(body_gp.decode("utf-8"))
        self.assertEqual(info_gp["train_instances"], 50)
        self.assertEqual(info_gp["test_instances"], 150)

        st_ucr, _, body_ucr = self._get("/api/dataset/info?dataset_id=ucr-ecg200")
        self.assertEqual(st_ucr, 200)
        info_ucr = json.loads(body_ucr.decode("utf-8"))
        self.assertEqual(info_ucr["n_classes"], 2)
        self.assertEqual(info_ucr["train_instances"], 100)
        self.assertEqual(info_ucr["test_instances"], 100)

        st_seg, _, body_seg = self._get("/api/dataset/info?dataset_id=lec5-square-trend")
        self.assertEqual(st_seg, 200)
        info_seg = json.loads(body_seg.decode("utf-8"))
        self.assertEqual(info_seg["length"], 336)
        self.assertEqual(info_seg["positives"], 7)
        self.assertGreaterEqual(len(info_seg.get("preview", [])), 200)
        self.assertEqual(info_seg.get("preview_markers"), [42, 84, 126, 168, 210, 252, 294])

        # 2) Forecasting slice + test_fraction in single mode (curated + registered) + executable code
        for algo_id in (
            "naive-seasonal-last",
            "registered-forecasting-PolynomialTrendForecaster",
        ):
            st, res = self._post_json(
                "/api/run",
                {
                    "task": "forecasting",
                    "dataset_id": "airline",
                    "algorithm_id": algo_id,
                    "params": {
                        "slice_start": 20,
                        "slice_end": 120,
                        "test_fraction": 0.2,
                    },
                },
            )
            self.assertEqual(st, 200)
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["data_summary"]["original_length"], 144)
            self.assertEqual(res["data_summary"]["sliced_length"], 100)
            self.assertEqual(res["data_summary"]["train_size"], 80)
            self.assertEqual(res["data_summary"]["test_size"], 20)
            self.assertEqual(res["series"]["meta"]["total"], 100)
            self.assertEqual(res["series"]["meta"]["horizon"], 20)
            self.assertIn("y = y.iloc[20:120]", res["code"])
            self.assertIn("len(y) * 0.2", res["code"])
            ns: dict = {}
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(res["code"], f"<gen-{algo_id}>", "exec"), ns)
            self.assertEqual(len(ns["y_test"]), 20)

        # Negative slice_start + train_fraction
        st_neg, res_neg = self._post_json(
            "/api/run",
            {
                "task": "forecasting",
                "dataset_id": "airline",
                "algorithm_id": "naive-seasonal-last",
                "params": {"slice_start": -60, "train_fraction": 0.7},
            },
        )
        self.assertEqual(st_neg, 200)
        self.assertEqual(res_neg["data_summary"]["sliced_length"], 60)
        self.assertEqual(res_neg["data_summary"]["train_size"], 42)
        self.assertEqual(res_neg["data_summary"]["test_size"], 18)

        # 3) Classification custom split + max_samples + time-axis slice + executable code
        st_cls, res_cls = self._post_json(
            "/api/run",
            {
                "task": "classification",
                "dataset_id": "gunpoint",
                "algorithm_id": "summary-random-forest",
                "params": {
                    "split_mode": "custom",
                    "test_fraction": 0.3,
                    "seed": 7,
                    "max_samples": 100,
                    "slice_start": 10,
                    "slice_end": 90,
                    "n_estimators": 5,
                },
            },
        )
        self.assertEqual(st_cls, 200)
        self.assertEqual(res_cls["status"], "ok")
        self.assertEqual(res_cls["data_summary"]["train_size"], 70)
        self.assertEqual(res_cls["data_summary"]["test_size"], 30)
        self.assertIn("train_test_split", res_cls["code"])
        self.assertIn(".iloc[10:90]", res_cls["code"])
        cls_ns: dict = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(res_cls["code"], "<gen-cls-custom>", "exec"), cls_ns)
        self.assertEqual(len(cls_ns["y_test"]), 30)

        # 4) Anomaly detection slice + semi-supervised train_fraction + preprocessor
        st_ad, res_ad = self._post_json(
            "/api/run",
            {
                "task": "anomaly_detection",
                "dataset_id": "yahoo",
                "algorithm_id": "registered-anomaly_detection-SubPCA",
                "preprocessors": [{"id": "registered-preprocessor-StandardScaler", "params": {}}],
                "params": {
                    "slice_start": 100,
                    "slice_end": 600,
                    "train_fraction": 0.6,
                    "win_len": 16,
                },
            },
        )
        self.assertEqual(st_ad, 200)
        self.assertEqual(res_ad["status"], "ok")
        self.assertEqual(res_ad["data_summary"]["sliced_length"], 500)
        self.assertEqual(res_ad["data_summary"]["train_size"], 300)
        self.assertEqual(res_ad["data_summary"]["test_size"], 200)
        self.assertIn("raw = raw.iloc[100:600]", res_ad["code"])
        self.assertIn("raw_train, raw =", res_ad["code"])

        # 5) Segmentation slice automatically shifts true change points
        st_seg_s, res_seg_s = self._post_json(
            "/api/run",
            {
                "task": "segmentation",
                "dataset_id": "lec5-square-trend",
                "algorithm_id": "registered-segmentation-MLEBinSeg",
                "params": {"slice_start": 0, "slice_end": 200, "beta": 40},
            },
        )
        self.assertEqual(st_seg_s, 200)
        self.assertEqual(res_seg_s["status"], "ok")
        self.assertEqual(res_seg_s["data_summary"]["sliced_length"], 200)
        self.assertEqual(res_seg_s["series"]["true_change_points"], [42, 84, 126, 168])
        self.assertEqual(res_seg_s["series"]["change_points"], [42, 84, 126, 168])
        self.assertAlmostEqual(res_seg_s["metrics"]["Covering"], 1.0, places=3)

        # 6) Transformation & Pairwise distance slice
        st_tx_s, res_tx_s = self._post_json(
            "/api/run",
            {
                "task": "transformation",
                "dataset_id": "tx-airline",
                "algorithm_id": "tx-standard",
                "params": {"slice_start": 0, "slice_end": 60},
            },
        )
        self.assertEqual(st_tx_s, 200)
        self.assertEqual(len(res_tx_s["series"]["points"]), 60)
        self.assertIn("y = y.iloc[0:60]", res_tx_s["code"])

        st_pw_s, res_pw_s = self._post_json(
            "/api/run",
            {
                "task": "pairwise_distance",
                "dataset_id": "pw-dtw-shift",
                "algorithm_id": "pw-dtw",
                "params": {"slice_start": 5, "slice_end": 30},
            },
        )
        self.assertEqual(st_pw_s, 200)
        self.assertEqual(len(res_pw_s["series"]["x1"]), 25)
        self.assertIn("x1[5:30]", res_pw_s["code"])

        # 7) CLI flag parity check
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = libraryts.main(
                [
                    "run",
                    "--task",
                    "forecasting",
                    "--dataset",
                    "airline",
                    "--algorithm",
                    "naive-seasonal-last",
                    "--param",
                    "slice_start=20",
                    "--param",
                    "slice_end=120",
                    "--param",
                    "test_fraction=0.2",
                    "--compact",
                ]
            )
        self.assertEqual(rc, 0)
        cli_env = json.loads(buf.getvalue())
        self.assertEqual(cli_env["status"], "ok")
        self.assertEqual(cli_env["data"]["data_summary"]["train_size"], 80)
        self.assertEqual(cli_env["data"]["data_summary"]["test_size"], 20)

    def test_universal_rolling_window_forecasting_and_codegen(self):
        # 1) Curated Seasonal Naive + fixed rolling_window=36, horizon=12, stride=6
        st_naive, res_naive = self._post_json(
            "/api/run",
            {
                "task": "forecasting",
                "dataset_id": "airline",
                "algorithm_id": "naive-seasonal-last",
                "params": {
                    "eval_mode": "rolling",
                    "test_fraction": 0.3,
                    "rolling_window": 36,
                    "horizon": 12,
                    "rolling_stride": 6,
                    "seasonal_period": 12,
                },
            },
        )
        self.assertEqual(st_naive, 200)
        self.assertEqual(res_naive["status"], "ok")
        self.assertEqual(res_naive["series"]["kind"], "rolling_forecast")
        meta = res_naive["series"]["meta"]
        self.assertEqual(meta["window_length"], 36)
        self.assertEqual(meta["horizon"], 12)
        self.assertEqual(meta["step_length"], 6)
        self.assertFalse(meta["is_expanding"])
        wins = res_naive["series"]["windows"]
        self.assertGreaterEqual(len(wins), 5)
        self.assertEqual(wins[0]["origin"] - wins[0]["context_start"], 36)
        self.assertEqual(len(wins[0]["preds"]), 12)
        self.assertEqual(len(wins[0]["actuals"]), 12)
        self.assertIn("rolling", res_naive["tables"])
        self.assertEqual(res_naive["metrics"]["Windows"], len(wins))
        # Generated Python code is runnable and matches rolling loop
        self.assertIn("rolling_window = 36", res_naive["code"])
        self.assertIn("rolling_stride = 6", res_naive["code"])
        ns_naive: dict = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(res_naive["code"], "<gen-roll-naive>", "exec"), ns_naive)
        self.assertEqual(len(ns_naive["origins"]), len(wins))

        # 2) Registered sktime forecaster (PolynomialTrendForecaster) with expanding window + preprocessor
        st_poly, res_poly = self._post_json(
            "/api/run",
            {
                "task": "forecasting",
                "dataset_id": "airline",
                "algorithm_id": "registered-forecasting-PolynomialTrendForecaster",
                "preprocessors": [{"id": "registered-preprocessor-LogTransformer", "params": {}}],
                "params": {
                    "eval_mode": "rolling",
                    "test_fraction": 0.25,
                    "rolling_window": 0,
                    "horizon": 12,
                    "degree": 1,
                },
            },
        )
        self.assertEqual(st_poly, 200)
        self.assertEqual(res_poly["status"], "ok")
        self.assertEqual(res_poly["series"]["kind"], "rolling_forecast")
        self.assertTrue(res_poly["series"]["meta"]["is_expanding"])
        self.assertEqual(res_poly["series"]["windows"][0]["context_start"], 0)
        self.assertEqual(res_poly["series"]["meta"]["step_length"], 12)
        ns_poly: dict = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(res_poly["code"], "<gen-roll-poly>", "exec"), ns_poly)
        self.assertGreaterEqual(len(ns_poly["origins"]), 2)

        # 3) Curated Recursive SMA in rolling mode + CLI flag parity
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = libraryts.main(
                [
                    "run",
                    "--task",
                    "forecasting",
                    "--dataset",
                    "airline",
                    "--algorithm",
                    "recursive-sma",
                    "--param",
                    "eval_mode=rolling",
                    "--param",
                    "test_fraction=0.3",
                    "--param",
                    "rolling_window=24",
                    "--param",
                    "horizon=12",
                    "--param",
                    "rolling_stride=12",
                    "--compact",
                ]
            )
        self.assertEqual(rc, 0)
        env = json.loads(buf.getvalue())
        self.assertEqual(env["status"], "ok")
        self.assertEqual(env["data"]["data_summary"]["rolling_window"], 24)
        self.assertEqual(env["data"]["data_summary"]["rolling_stride"], 12)
        self.assertGreaterEqual(env["data"]["metrics"]["Windows"], 3)

    def test_cross_task_split_rolling_and_kfold_modes(self):
        # 1) Anomaly Detection: Split mode shows full series (train + test points) + Rolling mode (curated & registered)
        st_ads, res_ads = self._post_json(
            "/api/run",
            {
                "task": "anomaly_detection",
                "dataset_id": "yahoo",
                "algorithm_id": "threshold-detector",
                "params": {
                    "slice_start": 0,
                    "slice_end": 400,
                    "eval_mode": "split",
                    "train_fraction": 0.5,
                },
            },
        )
        self.assertEqual(st_ads, 200)
        self.assertEqual(res_ads["status"], "ok")
        self.assertEqual(res_ads["data_summary"]["train_size"], 200)
        self.assertEqual(res_ads["data_summary"]["test_size"], 200)
        splits_present = {p.get("split") for p in res_ads["series"]["points"]}
        self.assertIn("train", splits_present)
        self.assertIn("test", splits_present)

        for algo_id, extra in (
            ("threshold-detector", {"threshold": 2.5, "window": 24}),
            ("registered-anomaly_detection-SubPCA", {"win_len": 16}),
        ):
            st_adr, res_adr = self._post_json(
                "/api/run",
                {
                    "task": "anomaly_detection",
                    "dataset_id": "yahoo",
                    "algorithm_id": algo_id,
                    "params": {
                        "slice_start": 0,
                        "slice_end": 480,
                        "eval_mode": "rolling",
                        "train_fraction": 0.25,
                        "rolling_window": 120,
                        "rolling_step": 90,
                        "rolling_stride": 90,
                        **extra,
                    },
                },
            )
            self.assertEqual(st_adr, 200)
            self.assertEqual(res_adr["status"], "ok")
            self.assertEqual(res_adr["series"]["kind"], "rolling_anomaly")
            self.assertEqual(res_adr["series"]["meta"]["window_length"], 120)
            self.assertEqual(res_adr["series"]["meta"]["rolling_step"], 90)
            self.assertGreaterEqual(len(res_adr["series"]["windows"]), 4)
            self.assertIn("rolling", res_adr["tables"])
            self.assertIn("rolling_window", res_adr["code"])
            if algo_id == "threshold-detector":
                ns_ad: dict = {}
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(compile(res_adr["code"], "<gen-roll-ad>", "exec"), ns_ad)
                self.assertGreaterEqual(len(ns_ad["origins"]), 4)

        # 2) Segmentation: Rolling Window mode on lec5-square-trend
        st_segr, res_segr = self._post_json(
            "/api/run",
            {
                "task": "segmentation",
                "dataset_id": "lec5-square-trend",
                "algorithm_id": "registered-segmentation-MLEBinSeg",
                "params": {
                    "eval_mode": "rolling",
                    "rolling_window": 120,
                    "rolling_stride": 60,
                    "beta": 40,
                },
            },
        )
        self.assertEqual(st_segr, 200)
        self.assertEqual(res_segr["status"], "ok")
        self.assertEqual(res_segr["series"]["kind"], "rolling_segmentation")
        self.assertGreaterEqual(len(res_segr["series"]["windows"]), 4)
        self.assertGreaterEqual(len(res_segr["series"]["change_points"]), 5)
        self.assertGreaterEqual(res_segr["metrics"]["Covering"], 0.85)
        ns_seg: dict = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(res_segr["code"], "<gen-roll-seg>", "exec"), ns_seg)
        self.assertGreater(len(ns_seg["detected"]), 0)

        # 3) Classification & Regression: K-Fold CV + executable codegen
        st_kcls, res_kcls = self._post_json(
            "/api/run",
            {
                "task": "classification",
                "dataset_id": "unit-test",
                "algorithm_id": "summary-random-forest",
                "params": {"split_mode": "kfold", "cv_folds": 4, "seed": 7, "n_estimators": 8},
            },
        )
        self.assertEqual(st_kcls, 200)
        self.assertEqual(res_kcls["status"], "ok")
        self.assertEqual(res_kcls["series"]["kind"], "kfold_classification")
        self.assertEqual(len(res_kcls["series"]["folds"]), 4)
        self.assertEqual(res_kcls["metrics"]["Folds"], 4)
        self.assertIn("Accuracy ±", res_kcls["metrics"])
        self.assertIn("StratifiedKFold", res_kcls["code"])
        ns_kc: dict = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(res_kcls["code"], "<gen-kfold-cls>", "exec"), ns_kc)
        self.assertEqual(len(ns_kc["fold_scores"]), 4)

        st_kreg, res_kreg = self._post_json(
            "/api/run",
            {
                "task": "regression",
                "dataset_id": "covid-3month",
                "algorithm_id": "summary-random-forest-regressor",
                "params": {
                    "split_mode": "kfold",
                    "cv_folds": 3,
                    "seed": 7,
                    "max_samples": 45,
                    "n_estimators": 8,
                },
            },
        )
        self.assertEqual(st_kreg, 200)
        self.assertEqual(res_kreg["status"], "ok")
        self.assertEqual(res_kreg["series"]["kind"], "kfold_regression")
        self.assertEqual(len(res_kreg["series"]["folds"]), 3)
        self.assertIn("MAE ±", res_kreg["metrics"])
        self.assertIn("KFold", res_kreg["code"])
        ns_kr: dict = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(res_kreg["code"], "<gen-kfold-reg>", "exec"), ns_kr)
        self.assertEqual(len(ns_kr["fold_scores"]), 3)

        # 4) Causal Discovery: Rolling Window + /api/dataset/info preview
        st_ci, _, body_ci = self._get("/api/dataset/info?dataset_id=lec9-pc-collider")
        self.assertEqual(st_ci, 200)
        info_ci = json.loads(body_ci.decode("utf-8"))
        self.assertGreater(len(info_ci.get("preview", [])), 50)

        st_cr, res_cr = self._post_json(
            "/api/run",
            {
                "task": "causal",
                "dataset_id": "lec9-pc-collider",
                "algorithm_id": "causal-notears",
                "params": {
                    "slice_start": 0,
                    "slice_end": 600,
                    "eval_mode": "rolling",
                    "rolling_window": 200,
                    "rolling_stride": 200,
                },
            },
        )
        self.assertEqual(st_cr, 200)
        self.assertEqual(res_cr["status"], "ok")
        self.assertEqual(res_cr["series"]["kind"], "rolling_causal")
        self.assertEqual(len(res_cr["series"]["windows"]), 3)
        self.assertIn("Mean Edge F1", res_cr["metrics"])
        self.assertIn("win_w, stride = 200, 200", res_cr["code"])


if __name__ == "__main__":
    unittest.main()
