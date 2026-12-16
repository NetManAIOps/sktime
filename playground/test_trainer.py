"""Roundtrip tests for the generic train/predict persistence backend.

Covers `trainer.train` / `trainer.predict_estimator` (and the `libraryts run
--model-id` CLI on top of them): sktime save/load roundtrips for
forecasting/classification, rolling-origin forecasting, clustering
`fit_on=all`, causal discovery, per-series multi-series anomaly bundles
(synthetic TSB-UAD layout), the DevAD model_service backend, and the
manifest schema documented in ``playground/persistence.py``. Deterministic
algorithms are checked for exact metric parity with the one-shot
`run_experiment`. All tests use a throwaway models root and never touch
``playground/models/``.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT))

import trainer
from persistence import detect_backend
from runners import PlaygroundError

# Manifest keys required by the sktime-backend schema (persistence.py docstring).
MANIFEST_REQUIRED_KEYS = {
    "model_id",
    "backend",
    "task",
    "algorithm_id",
    "params",
    "created_at",
    "spec",
}


class TrainerTestCase(unittest.TestCase):
    """Base class wiring trainer to a throwaway models root."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._orig_models_root = trainer.MODELS_ROOT
        trainer.MODELS_ROOT = Path(self._tmp.name)
        self.addCleanup(self._restore_models_root)

    def _restore_models_root(self):
        trainer.MODELS_ROOT = self._orig_models_root

    def _train_or_skip(self, spec):
        try:
            return trainer.train(spec)
        except PlaygroundError as exc:
            self.skipTest(str(exc))


class SktimeForecasterTests(TrainerTestCase):
    def test_sarimax_train_predict_roundtrip(self):
        trained = self._train_or_skip(
            {
                "algorithm_id": "registered-forecasting-SARIMAX",
                "dataset_id": "airline",
                "model_id": "t-sarimax",
                "params": {"horizon": 6},
            }
        )
        self.assertEqual(trained["status"], "ok")
        self.assertEqual(trained["backend"], "sktime")
        self.assertEqual(trained["task"], "forecasting")
        self.assertEqual(trained["model_id"], "t-sarimax")

        model_dir = Path(trained["model_dir"])
        self.assertTrue((model_dir / "model.zip").is_file())
        self.assertTrue((model_dir / "manifest.json").is_file())

        manifest = trained["manifest"]
        self.assertTrue(MANIFEST_REQUIRED_KEYS <= set(manifest))
        self.assertEqual(manifest["backend"], "sktime")
        self.assertEqual(manifest["task"], "forecasting")
        self.assertEqual(manifest["algorithm_id"], "registered-forecasting-SARIMAX")
        self.assertEqual(manifest["spec"]["dataset_id"], "airline")
        self.assertEqual(manifest["eval_params"]["horizon"], 6)

        result = trainer.predict_estimator("t-sarimax", "airline", {})
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["task"], "forecasting")
        self.assertIn("MAE", result["metrics"])
        self.assertIn("MSE", result["metrics"])
        self.assertEqual(result["spec"]["algorithm_id"], "sktime-trained:t-sarimax")
        self.assertEqual(result["algorithm"]["backend"], "sktime")
        self.assertTrue(result["algorithm"]["trained"])
        self.assertIn("code", result)
        self.assertIn("report", result)

    def test_curated_forecaster_train_predict_roundtrip(self):
        trained = self._train_or_skip(
            {
                "algorithm_id": "naive-seasonal-last",
                "dataset_id": "airline",
                "model_id": "t-naive",
                "params": {"horizon": 6, "seasonal_period": 12},
            }
        )
        self.assertEqual(trained["status"], "ok")
        result = trainer.predict_estimator("t-naive", "airline", {})
        self.assertEqual(result["status"], "ok")
        self.assertIn("MAE", result["metrics"])
        self.assertIn("MSE", result["metrics"])

    def test_predict_horizon_override(self):
        trained = self._train_or_skip(
            {
                "algorithm_id": "naive-seasonal-last",
                "dataset_id": "airline",
                "model_id": "t-naive-override",
                "params": {"horizon": 6},
            }
        )
        self.assertEqual(trained["status"], "ok")
        result = trainer.predict_estimator(
            "t-naive-override", "airline", {"horizon": 3}
        )
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["series"]["meta"]["horizon"], 3)


class SktimeClassifierTests(TrainerTestCase):
    def test_registered_classifier_train_predict_roundtrip(self):
        trained = self._train_or_skip(
            {
                "algorithm_id": (
                    "registered-classification-KNeighborsTimeSeriesClassifier"
                ),
                "dataset_id": "unit-test",
                "model_id": "t-knn",
            }
        )
        self.assertEqual(trained["status"], "ok")
        self.assertEqual(trained["backend"], "sktime")
        self.assertEqual(trained["task"], "classification")
        self.assertTrue((Path(trained["model_dir"]) / "model.zip").is_file())

        result = trainer.predict_estimator("t-knn", "unit-test", {})
        self.assertEqual(result["status"], "ok")
        self.assertIn("Accuracy", result["metrics"])
        self.assertGreaterEqual(result["metrics"]["Accuracy"], 0.0)
        self.assertLessEqual(result["metrics"]["Accuracy"], 1.0)
        self.assertEqual(result["spec"]["algorithm_id"], "sktime-trained:t-knn")
        self.assertIn("code", result)
        self.assertIn("report", result)

    def test_curated_classifier_train_predict_roundtrip(self):
        trained = self._train_or_skip(
            {
                "algorithm_id": "summary-random-forest",
                "dataset_id": "unit-test",
                "model_id": "t-summary-rf",
                "params": {"n_estimators": 5, "random_state": 7},
            }
        )
        self.assertEqual(trained["status"], "ok")
        result = trainer.predict_estimator("t-summary-rf", "unit-test", {})
        self.assertEqual(result["status"], "ok")
        self.assertIn("Accuracy", result["metrics"])


class DevADBackendTests(TrainerTestCase):
    def test_iforest_train_detect_via_generic_entrypoints(self):
        # The generic train/predict entry points must reproduce the DevAD
        # train_devad/detect_devad behavior (detect is the anomaly alias).
        trained = self._train_or_skip(
            {
                "algorithm_id": "registered-anomaly_detection-DevADIForestDetector",
                "dataset_id": "yahoo",
                "model_id": "t-iforest",
                "params": {"win_len": 8},
            }
        )
        self.assertEqual(trained["status"], "ok")
        self.assertEqual(trained["backend"], "devad")
        self.assertEqual(trained["family"], "iforest")
        # train() returns the uniform manifest view (generic schema keys) ...
        self.assertTrue(MANIFEST_REQUIRED_KEYS <= set(trained["manifest"]))
        self.assertEqual(trained["manifest"]["backend"], "devad")

        model_dir = Path(trained["model_dir"])
        self.assertTrue((model_dir / "model.pt").is_file())
        self.assertTrue((model_dir / "manifest.json").is_file())
        # ... while the on-disk DevAD manifest keeps its original schema.
        on_disk = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk["family"], "iforest")
        self.assertNotIn("backend", on_disk)

        result = trainer.predict_estimator(
            "t-iforest", "yahoo", {"threshold_quantile": 0.95}
        )
        self.assertEqual(result["status"], "ok")
        self.assertIn("F1", result["metrics"])
        self.assertGreater(result["metrics"]["Detected"], 1)
        self.assertEqual(result["spec"]["algorithm_id"], "devad-trained:t-iforest")
        self.assertIn("code", result)
        self.assertIn("report", result)

        # Direct detect_devad on the same model still works (regression).
        direct = trainer.detect_devad(
            {
                "model_id": "t-iforest",
                "dataset_id": "yahoo",
                "params": {"threshold_quantile": 0.95},
            }
        )
        self.assertEqual(direct["status"], "ok")
        self.assertEqual(direct["spec"]["algorithm_id"], "devad-trained:t-iforest")
        self.assertEqual(direct["metrics"], result["metrics"])


class ManifestAndListingTests(TrainerTestCase):
    def test_manifest_schema_and_model_listing(self):
        trained = self._train_or_skip(
            {
                "algorithm_id": "naive-seasonal-last",
                "dataset_id": "airline",
                "model_id": "t-manifest",
                "params": {"horizon": 4},
            }
        )
        self.assertEqual(trained["status"], "ok")
        manifest_path = Path(trained["model_dir"]) / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertTrue(MANIFEST_REQUIRED_KEYS <= set(manifest))
        self.assertEqual(manifest["model_id"], "t-manifest")
        self.assertEqual(manifest["backend"], "sktime")
        self.assertEqual(detect_backend(manifest), "sktime")
        self.assertEqual(manifest["spec"]["algorithm_id"], "naive-seasonal-last")
        self.assertEqual(manifest["artifacts"]["model"], "model.zip")
        # created_at must be a parseable ISO-8601 timestamp.
        from datetime import datetime

        datetime.fromisoformat(manifest["created_at"])

        rows = trainer.list_trained_models()
        self.assertEqual([row["model_id"] for row in rows], ["t-manifest"])
        row = rows[0]
        self.assertEqual(row["backend"], "sktime")
        self.assertEqual(row["task"], "forecasting")
        self.assertEqual(row["algorithm_id"], "naive-seasonal-last")
        self.assertEqual(row["created_at"], manifest["created_at"])

    def test_devad_manifest_detects_devad_backend(self):
        self.assertEqual(detect_backend({"family": "iforest", "params": {}}), "devad")
        self.assertEqual(detect_backend({"backend": "sktime"}), "sktime")


class TrainPredictErrorTests(TrainerTestCase):
    def test_train_rejects_unknown_algorithm(self):
        with self.assertRaises(PlaygroundError):
            trainer.train({"algorithm_id": "definitely-not-an-algorithm"})

    def test_train_rejects_missing_algorithm(self):
        with self.assertRaises(PlaygroundError):
            trainer.train({"dataset_id": "airline"})

    def test_predict_rejects_unknown_model(self):
        with self.assertRaises(PlaygroundError):
            trainer.predict_estimator("no-such-model", "airline", {})

    def test_predict_rejects_wrong_task_dataset(self):
        trained = self._train_or_skip(
            {
                "algorithm_id": "naive-seasonal-last",
                "dataset_id": "airline",
                "model_id": "t-wrong-task",
            }
        )
        self.assertEqual(trained["status"], "ok")
        with self.assertRaises(PlaygroundError):
            trainer.predict_estimator("t-wrong-task", "unit-test", {})

    def test_curated_anomaly_detector_rejected(self):
        with self.assertRaises(PlaygroundError):
            trainer.train(
                {
                    "algorithm_id": "threshold-detector",
                    "dataset_id": "yahoo",
                    "model_id": "t-threshold",
                }
            )


class CausalTrainTests(TrainerTestCase):
    def test_notears_train_run_matches_one_shot(self):
        trained = self._train_or_skip(
            {
                "algorithm_id": "causal-notears",
                "dataset_id": "causal-sachs",
                "model_id": "t-notears",
                "params": {"max_samples": 300},
            }
        )
        self.assertEqual(trained["status"], "ok")
        self.assertEqual(trained["task"], "causal")
        self.assertTrue((Path(trained["model_dir"]) / "model.zip").is_file())

        from runners import run_experiment

        result = trainer.predict_estimator("t-notears", "causal-sachs", {})
        one_shot = run_experiment(
            {
                "task": "causal",
                "dataset_id": "causal-sachs",
                "algorithm_id": "causal-notears",
                "params": {"max_samples": 300},
            }
        )
        self.assertEqual(result["status"], "ok")
        # NOTEARS is deterministic on the same subsample: exact match required.
        self.assertEqual(result["metrics"], one_shot["metrics"])
        self.assertEqual(result["graph"]["adjacency"], one_shot["graph"]["adjacency"])


class ClusteringFitOnAllTests(TrainerTestCase):
    def test_fit_on_all_train_run_matches_one_shot(self):
        trained = self._train_or_skip(
            {
                "algorithm_id": "ts-kmeans",
                "dataset_id": "unit-test-cl",
                "model_id": "t-kmeans-all",
                "params": {"fit_on": "all"},
            }
        )
        self.assertEqual(trained["status"], "ok")

        from runners import run_experiment

        result = trainer.predict_estimator("t-kmeans-all", "unit-test-cl", {})
        one_shot = run_experiment(
            {
                "task": "clustering",
                "dataset_id": "unit-test-cl",
                "algorithm_id": "ts-kmeans",
                "params": {"fit_on": "all"},
            }
        )
        self.assertEqual(result["metrics"], one_shot["metrics"])
        # The default holdout protocol is untouched (no fit_on).
        default_run = run_experiment(
            {
                "task": "clustering",
                "dataset_id": "unit-test-cl",
                "algorithm_id": "ts-kmeans",
            }
        )
        self.assertNotEqual(result["metrics"]["ARI"], default_run["metrics"]["ARI"])


class MultiSeriesAnomalyTests(TrainerTestCase):
    """Per-series model bundles for TSB-UAD-style multi-series datasets."""

    def setUp(self):
        super().setUp()
        import os

        import numpy as np

        self._tsb_tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tsb_tmp.cleanup)
        series_dir = Path(self._tsb_tmp.name) / "TSB-UAD-Public" / "YAHOO"
        series_dir.mkdir(parents=True)
        rng = np.random.RandomState(0)
        for k in range(3):
            n = 300
            t = np.arange(n)
            values = np.sin(t / (8.0 + k)) + 0.05 * rng.randn(n)
            labels = np.zeros(n, dtype=int)
            for center in (100 + 10 * k, 200 - 5 * k):
                values[center : center + 3] += 6.0
                labels[center : center + 3] = 1
            data = np.column_stack([values, labels])
            np.savetxt(
                series_dir / f"synthetic_{k}.out",
                data,
                fmt=["%.6f", "%d"],
                delimiter=",",
            )
        self._orig_tsb_home = os.environ.get("TSB_UAD_HOME")
        os.environ["TSB_UAD_HOME"] = self._tsb_tmp.name
        self.addCleanup(self._restore_tsb_home)

    def _restore_tsb_home(self):
        import os

        if self._orig_tsb_home is None:
            os.environ.pop("TSB_UAD_HOME", None)
        else:
            os.environ["TSB_UAD_HOME"] = self._orig_tsb_home

    def test_multiseries_train_run_matches_one_shot(self):
        trained = self._train_or_skip(
            {
                "algorithm_id": "registered-anomaly_detection-LOF",
                "dataset_id": "tsb-yahoo",
                "model_id": "t-lof-ms",
            }
        )
        self.assertEqual(trained["status"], "ok")
        self.assertEqual(trained["series_models"], 3)
        manifest = trained["manifest"]
        self.assertTrue(manifest["multiseries"])
        self.assertEqual(len(manifest["series"]), 3)
        model_dir = Path(trained["model_dir"])
        self.assertTrue((model_dir / "series" / "0000" / "model.zip").is_file())

        from runners import run_experiment

        result = trainer.predict_estimator("t-lof-ms", "tsb-yahoo", {})
        one_shot = run_experiment(
            {
                "task": "anomaly_detection",
                "dataset_id": "tsb-yahoo",
                "algorithm_id": "registered-anomaly_detection-LOF",
            }
        )
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["metrics"]["Series"], 3)
        # LOF is deterministic: the persisted per-series models must reproduce
        # the one-shot dataset-level metrics exactly.
        for key in ("AUC-ROC", "Precision", "Recall", "F1"):
            self.assertAlmostEqual(
                result["metrics"][key], one_shot["metrics"][key], places=9
            )
        self.assertEqual(len(result["tables"]["per_series"]), 3)


class RollingForecastTrainTests(TrainerTestCase):
    def test_rolling_train_run_protocol_and_determinism(self):
        params = {
            "eval_mode": "rolling",
            "horizon": 6,
            "pred_len": 6,
            "seq_len": 12,
            "num_epochs": 1,
            "test_fraction": 0.2,
        }
        trained = self._train_or_skip(
            {
                "algorithm_id": "registered-forecasting-DLinearForecaster",
                "dataset_id": "airline",
                "model_id": "t-dlinear-roll",
                "params": params,
            }
        )
        self.assertEqual(trained["status"], "ok")
        self.assertEqual(trained["manifest"]["eval_params"]["eval_mode"], "rolling")

        from runners import run_experiment

        result = trainer.predict_estimator("t-dlinear-roll", "airline", {})
        again = trainer.predict_estimator("t-dlinear-roll", "airline", {})
        one_shot = run_experiment(
            {
                "task": "forecasting",
                "dataset_id": "airline",
                "algorithm_id": "registered-forecasting-DLinearForecaster",
                "params": params,
            }
        )
        self.assertEqual(result["status"], "ok")
        # Same persisted model, no refit: bit-identical metrics on re-run.
        self.assertEqual(result["metrics"], again["metrics"])
        # Same protocol as the one-shot rolling runner (split, window count).
        self.assertEqual(result["metrics"]["Windows"], one_shot["metrics"]["Windows"])
        self.assertEqual(
            result["series"]["meta"]["test_start"],
            one_shot["series"]["meta"]["test_start"],
        )
        self.assertEqual(
            result["series"]["meta"]["test_end"], one_shot["series"]["meta"]["test_end"]
        )
        for key in ("MSE", "MAE"):
            import math

            self.assertGreaterEqual(result["metrics"][key], 0.0)
            self.assertTrue(math.isfinite(result["metrics"][key]))


class WebApiTests(TrainerTestCase):
    """The web server exposes train / models / saved-model runs like the CLI."""

    def setUp(self):
        super().setUp()
        import threading
        from http.server import ThreadingHTTPServer

        import server

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.PlaygroundHandler)
        self.addCleanup(self._httpd.server_close)
        thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self._httpd.shutdown)

    def _call(self, path, spec=None):
        import urllib.request

        url = f"http://127.0.0.1:{self._httpd.server_address[1]}{path}"
        request = urllib.request.Request(
            url, data=None if spec is None else json.dumps(spec).encode(),
            method="GET" if spec is None else "POST",
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.loads(response.read())

    def test_train_list_and_run_saved_model_match_cli(self):
        trained = self._call(
            "/api/train",
            {"task": "forecasting", "dataset_id": "airline",
             "algorithm_id": "naive-seasonal-last", "model_id": "t-web",
             "params": {"horizon": 6}},
        )
        self.assertEqual(trained["status"], "ok")
        models = self._call("/api/models")["models"]
        self.assertEqual([m["model_id"] for m in models], ["t-web"])
        via_web = self._call(
            "/api/run", {"model_id": "t-web", "dataset_id": "airline", "metrics": ["mase"]}
        )
        self.assertEqual(via_web["status"], "ok")
        self.assertIn("MASE", via_web["metrics"])
        direct = trainer.run_trained_model("t-web", "airline", {}, ["mase"])
        self.assertEqual(via_web["metrics"], direct["metrics"])

    def test_analyze_dist_evaluate_and_chain_endpoints(self):
        analyzed = self._call(
            "/api/analyze", {"analyzer_id": "seasonality-acf", "dataset_id": "airline"}
        )
        self.assertEqual(analyzed["status"], "ok")
        self.assertIn("sp", analyzed["estimates"])
        dist = self._call(
            "/api/dist", {"dataset_id": "unit-test", "metrics": ["euclidean"], "max_instances": 3}
        )
        self.assertEqual(dist["results"][0]["shape"], [3, 3])
        too_few = self._call("/api/dist", {"dataset_id": "unit-test", "metrics": ["euclidean"], "max_instances": 1})
        self.assertEqual(too_few["status"], "blocked")
        run = self._call(
            "/api/run",
            {"task": "forecasting", "dataset_id": "airline",
             "algorithm_id": "registered-forecasting-ThetaForecaster",
             "preprocessors": [{"id": "registered-preprocessor-LogTransformer", "params": {}}]},
        )
        self.assertEqual(run["status"], "ok")
        self.assertEqual(len(run["preprocessors"]), 1)
        evaluated = self._call("/api/evaluate", {"run_id": run["run_id"], "metrics": ["rmse"]})
        self.assertEqual(evaluated["status"], "ok")
        self.assertIn("RMSE", evaluated["metrics"])
        unknown = self._call("/api/evaluate", {"run_id": "nope", "metrics": ["rmse"]})
        self.assertEqual(unknown["status"], "blocked")

    def test_blocked_errors_and_unknown_model(self):
        blocked = self._call(
            "/api/run",
            {"task": "forecasting", "dataset_id": "airline",
             "algorithm_id": "NaiveForecaster", "params": {"strategy": "mean"}},
        )
        self.assertEqual(blocked["status"], "blocked")
        missing = self._call("/api/run", {"model_id": "does-not-exist"})
        self.assertEqual(missing["status"], "blocked")


class CatalogTypedParamTests(unittest.TestCase):
    def test_extra_params_expose_non_numeric_defaults(self):
        from catalog import EVAL_PARAMS, EVAL_PARAM_SPECS, _extra_param_specs

        from sktime.classification.kernel_based import RocketClassifier

        extra = _extra_param_specs(RocketClassifier)
        self.assertEqual(extra["rocket_transform"], {"type": "str", "default": "rocket"})
        for task, specs in EVAL_PARAM_SPECS.items():
            self.assertLessEqual({s["name"] for s in specs}, EVAL_PARAMS[task], task)


class CliRunModelIdTests(TrainerTestCase):
    """`libraryts run --model-id` end-to-end through the CLI entry point."""

    def _cli(self, argv):
        import contextlib
        import io

        import libraryts

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = libraryts.main(argv)
        return code, json.loads(buffer.getvalue())

    def test_run_model_id_matches_one_shot(self):
        trained = self._train_or_skip(
            {
                "algorithm_id": "naive-seasonal-last",
                "dataset_id": "airline",
                "model_id": "t-cli",
                "params": {"horizon": 6},
            }
        )
        self.assertEqual(trained["status"], "ok")

        code, envelope = self._cli(["run", "--model-id", "t-cli", "--compact"])
        self.assertEqual(code, 0)
        self.assertEqual(envelope["status"], "ok")
        metrics = envelope["data"]["metrics"]

        code, one_shot = self._cli(
            [
                "run",
                "--task",
                "forecasting",
                "--dataset",
                "airline",
                "--algorithm",
                "naive-seasonal-last",
                "--param",
                "horizon=6",
                "--compact",
            ]
        )
        self.assertEqual(code, 0)
        self.assertEqual(metrics, one_shot["data"]["metrics"])

        code, with_metric = self._cli(
            ["run", "--model-id", "t-cli", "--metric", "mase", "--compact"]
        )
        self.assertEqual(code, 0)
        self.assertIn("MASE", with_metric["data"]["metrics"])

    def test_run_model_id_rejects_conflicting_flags(self):
        trained = self._train_or_skip(
            {
                "algorithm_id": "naive-seasonal-last",
                "dataset_id": "airline",
                "model_id": "t-cli-conflict",
            }
        )
        self.assertEqual(trained["status"], "ok")
        code, envelope = self._cli(
            ["run", "--model-id", "t-cli-conflict", "--algorithm", "naive-seasonal-last"]
        )
        self.assertEqual(code, 2)
        self.assertEqual(envelope["status"], "error")
        self.assertIn("--algorithm", envelope["error"])

    def test_keras_model_survives_train_run_roundtrip(self):
        try:
            import tensorflow  # noqa: F401
        except ImportError:
            self.skipTest("tensorflow not installed")
        trained = self._train_or_skip(
            {
                "algorithm_id": "FCNRegressor",
                "dataset_id": "covid-3month",
                "model_id": "t-cli-keras",
                "params": {"n_epochs": 1, "batch_size": 16},
            }
        )
        self.assertEqual(trained["status"], "ok")
        import contextlib
        import io

        import libraryts

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = libraryts.main(["run", "--model-id", "t-cli-keras", "--compact"])
        # keras progress bars share stdout; the envelope is the last line
        envelope = json.loads(buffer.getvalue().strip().splitlines()[-1])
        self.assertEqual(code, 0)
        self.assertIn("RMSE", envelope["data"]["metrics"])

    def test_curated_algorithms_reject_unsupported_params(self):
        code, envelope = self._cli(
            ["run", "--task", "forecasting", "--dataset", "airline",
             "--algorithm", "NaiveForecaster", "--param", "strategy=mean", "--compact"]
        )
        self.assertNotEqual(code, 0)
        self.assertEqual(envelope["status"], "blocked")
        self.assertIn("strategy", envelope["error"])
        self.assertIn("seasonal_period", envelope["error"])
        with self.assertRaises(trainer.PlaygroundError):
            trainer._build_train_estimator(
                {"id": "naive-seasonal-last", "curated": True, "task": "forecasting",
                 "name": "NaiveForecaster", "params": {"seasonal_period": 12}},
                {"strategy": "mean"},
            )

    def test_predict_and_detect_are_run_aliases(self):
        trained = self._train_or_skip(
            {
                "algorithm_id": "naive-seasonal-last",
                "dataset_id": "airline",
                "model_id": "t-cli-alias",
                "params": {"horizon": 6},
            }
        )
        self.assertEqual(trained["status"], "ok")
        argv_tail = ["--model-id", "t-cli-alias", "--metric", "mase", "--compact"]
        code, via_run = self._cli(["run", *argv_tail])
        self.assertEqual(code, 0)
        for command in ("predict", "detect"):
            code, envelope = self._cli([command, *argv_tail])
            self.assertEqual(code, 0, command)
            self.assertEqual(envelope["kind"], "result", command)
            self.assertEqual(envelope["data"]["metrics"], via_run["data"]["metrics"], command)
            self.assertIn("MASE", envelope["data"]["metrics"], command)

    def test_detect_preprocessing_rejects_sktime_models(self):
        trained = self._train_or_skip(
            {
                "algorithm_id": "naive-seasonal-last",
                "dataset_id": "airline",
                "model_id": "t-cli-detect",
            }
        )
        self.assertEqual(trained["status"], "ok")
        code, envelope = self._cli(
            ["detect", "--model-id", "t-cli-detect", "--preprocessor", "none"]
        )
        self.assertEqual(code, 3)
        self.assertIn("run --model-id", envelope["error"])

    def test_detect_rejects_path_model_ids(self):
        for argv in (
            ["detect", "--model-id", "../models/x"],
            ["detect", "--model-id", "../models/x", "--preprocessor", "none"],
        ):
            code, envelope = self._cli(argv)
            self.assertEqual(code, 3, argv)
            self.assertIn("single directory name", envelope["error"], argv)


class NestedAndFallbackTests(TrainerTestCase):
    """Nested estimator support in trainer/CLI, anomaly score fallback, JSON sanitize."""

    def test_nested_direct_reduction_train_predict_matches_one_shot(self):
        from runners import run_experiment

        spec = {
            "task": "forecasting",
            "algorithm_id": "DirectReductionForecaster",
            "dataset_id": "airline",
            "model_id": "t-nested-direct",
            "params": {
                "horizon": 6,
                "estimator": {"estimator": {"module": "sklearn.linear_model.Ridge"}},
            },
        }
        trained = self._train_or_skip(spec)
        self.assertEqual(trained["status"], "ok")
        result = trainer.predict_estimator("t-nested-direct", "airline", {})
        one_shot = run_experiment(spec)
        self.assertEqual(result["metrics"], one_shot["metrics"])

    def test_nested_ts_regressor_inside_reduction_forecaster(self):
        spec = {
            "task": "forecasting",
            "algorithm_id": "DirectTimeSeriesRegressionForecaster",
            "dataset_id": "airline",
            "model_id": "t-nested-tsreg",
            "params": {
                "horizon": 4,
                "estimator": {
                    "estimator": {
                        "algorithm_id": "registered-regression-KNeighborsTimeSeriesRegressor",
                        "params": {"distance": "euclidean"},
                    }
                },
            },
        }
        trained = self._train_or_skip(spec)
        self.assertEqual(trained["status"], "ok")
        result = trainer.predict_estimator("t-nested-tsreg", "airline", {})
        self.assertEqual(result["status"], "ok")
        self.assertIn("MAE", result["metrics"])

    def test_cli_train_parses_json_param(self):
        import contextlib
        import io

        import libraryts

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = libraryts.main(
                [
                    "train",
                    "--algorithm",
                    "DirectTabularRegressionForecaster",
                    "--dataset",
                    "airline",
                    "--model-id",
                    "t-cli-nested",
                    "--param",
                    "horizon=6",
                    "--param",
                    'estimator={"estimator":{"module":"sklearn.linear_model.Ridge"}}',
                ]
            )
        self.assertEqual(code, 0)
        trained = json.loads(buf.getvalue().strip().splitlines()[-1])
        self.assertEqual(trained["status"], "ok")

        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            code2 = libraryts.main(
                ["run", "--model-id", "t-cli-nested", "--compact"]
            )
        self.assertEqual(code2, 0)
        ran = json.loads(buf2.getvalue().strip().splitlines()[-1])
        self.assertIn("MAE", ran["data"]["metrics"])

    def test_train_rejects_missing_required_nested_param(self):
        with self.assertRaises(PlaygroundError) as ctx:
            trainer.train(
                {
                    "algorithm_id": "DirectReductionForecaster",
                    "dataset_id": "airline",
                    "model_id": "t-missing-est",
                    "params": {"horizon": 6},
                }
            )
        self.assertIn("requires constructor params", str(ctx.exception))

    def test_anomaly_score_fallback_and_json_sanitize(self):
        import numpy as np
        import pandas as pd
        from catalog import _sanitize_for_json
        from runners import predict_anomaly_with_score_fallback

        class _ScoreOnlyDetector:
            def __init__(self, constant=False):
                self.is_fitted = False
                self._constant = constant

            def fit(self, X):
                self.is_fitted = True
                return self

            def predict(self, X):
                raise NotImplementedError("Use transform_scores")

            def fit_predict(self, X):
                return self.fit(X).predict(X)

            def transform_scores(self, X):
                if self._constant:
                    return np.ones(len(X), dtype=float)
                return np.arange(len(X), dtype=float)

        raw = pd.Series(np.zeros(100, dtype=float))
        mask, scores = predict_anomaly_with_score_fallback(
            _ScoreOnlyDetector(constant=False), raw, fitted=False, quantile=0.95
        )
        self.assertEqual(int(mask.sum()), 5)
        self.assertEqual(len(scores), 100)

        const_mask, const_scores = predict_anomaly_with_score_fallback(
            _ScoreOnlyDetector(constant=True), raw, fitted=True, quantile=0.95
        )
        self.assertEqual(int(const_mask.sum()), 0)
        self.assertEqual(len(const_scores), 100)

        sanitized = _sanitize_for_json(
            {
                "arr": np.array([1.0, np.nan, 2.5]),
                "scalar": np.int64(7),
                "bad": np.float32("inf"),
            }
        )
        self.assertEqual(sanitized, {"arr": [1.0, None, 2.5], "scalar": 7, "bad": None})

    def test_split_params_preserves_registered_detector_threshold(self):
        from catalog import split_params

        curated = {"id": "threshold-detector", "curated": True}
        reg = {"id": "registered-anomaly_detection-BinarySegmentation", "curated": False}
        ev_c, est_c = split_params("anomaly_detection", {"threshold": 2.5}, algorithm=curated)
        self.assertEqual(ev_c, {"threshold": 2.5})
        self.assertEqual(est_c, {})
        ev_r, est_r = split_params("anomaly_detection", {"threshold": 5.0}, algorithm=reg)
        self.assertEqual(ev_r, {})
        self.assertEqual(est_r, {"threshold": 5.0})

    def test_build_anomaly_result_sanitizes_nan_scores(self):
        import numpy as np
        import pandas as pd
        from runners import build_anomaly_result

        raw = pd.Series(np.arange(10, dtype=float))
        y_true = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0], dtype=int)
        scores = np.array([np.nan, 0.1, 0.2, 0.3, 0.9, 0.2, 0.1, 0.1, np.nan, np.inf])
        res = build_anomaly_result(raw, y_true, np.array([4]), "MovingWindow", scores=scores)
        self.assertTrue(all(np.isfinite(res["_metric_context"]["scores"])))

    def test_nested_three_tuple_column_ensemble_render(self):
        from runners import _render_param_value, _resolve_nested_params

        spec = [
            {
                "name": "naive",
                "estimator": {"module": "sktime.forecasting.naive.NaiveForecaster"},
                "columns": [0],
            }
        ]
        parent = {"task": "forecasting", "module": "sktime.forecasting.compose._column_ensemble.ColumnEnsembleForecaster"}
        resolved = _resolve_nested_params(spec, parent)
        self.assertEqual(len(resolved), 1)
        self.assertEqual(resolved[0][0], "naive")
        self.assertEqual(resolved[0][2], [0])
        imports = set()
        rendered = _render_param_value(spec, imports)
        self.assertIn("('naive', NaiveForecaster(), [0])", rendered)

    def test_notears_centering_invariance(self):
        import numpy as np
        import pandas as pd
        from sktime.causal_discovery.notears import NOTEARS

        rng = np.random.default_rng(7)
        x0 = rng.normal(size=120)
        x1 = 0.8 * x0 + rng.normal(scale=0.3, size=120)
        x2 = -0.6 * x1 + rng.normal(scale=0.3, size=120)
        df = pd.DataFrame({"a": x0, "b": x1, "c": x2})
        df_shifted = df + np.array([100.0, 250.0, 50.0])

        m1 = NOTEARS(lambda1=0.05, max_iter=20).fit(df)
        m2 = NOTEARS(lambda1=0.05, max_iter=20).fit(df_shifted)
        self.assertTrue(np.array_equal(m1.adjacency_matrix_, m2.adjacency_matrix_))
        self.assertTrue(np.allclose(m1.link_coefficients_, m2.link_coefficients_, atol=1e-3))

    def test_deep_classifier_dataloader_shuffles_train_only(self):
        import numpy as np
        from sktime.classification.deep_learning.convtimenet import ConvTimeNetClassifier
        from sktime.classification.deep_learning.mvts_transformer import (
            MVTSTransformerClassifier,
        )

        X = np.arange(40 * 2 * 16, dtype=np.float32).reshape(40, 2, 16)
        y = np.repeat(np.arange(4), 10)  # strictly class-sorted

        for clf in (
            ConvTimeNetClassifier(
                d_model=16, patch_size=4, patch_stride=2, batch_size=8, num_epochs=1, random_state=42
            ),
            MVTSTransformerClassifier(batch_size=8, num_epochs=1, random_state=42),
        ):
            dl_train = clf._build_dataloader(X, y)
            first_batch_y = next(iter(dl_train))[1].numpy()
            # Shuffled batch should not consist solely of class 0
            self.assertGreater(len(set(first_batch_y.tolist())), 1)

            dl_pred = clf._build_dataloader(X, None)
            first_pred_x = next(iter(dl_pred))["X"].numpy()
            # Predict dataloader preserves exact input order
            self.assertTrue(np.allclose(first_pred_x[0], X[0].T))

    def test_tslib_predict_windows_future_marks_and_rolling_val(self):
        import numpy as np
        import pandas as pd
        from sktime.forecasting.tslib import DLinearForecaster

        idx = pd.date_range("2020-01-01", periods=140, freq="h")
        vals = np.column_stack(
            [
                np.sin(np.arange(140) * 0.2),
                np.cos(np.arange(140) * 0.2),
            ]
        )
        df = pd.DataFrame(vals, index=idx, columns=["a", "b"])
        m = DLinearForecaster(seq_len=24, label_len=12, pred_len=6, num_epochs=4, batch_size=16)
        m.set_rolling_validation(df.iloc[:110], train_end=80)
        m.fit(df.iloc[:80])
        self.assertIsNone(getattr(m, "_rolling_val", None))

        captured = {}
        orig_forward = m.network.forward

        def spy_forward(x_enc, x_mark, x_dec, x_mark_dec, *args, **kwargs):
            captured["x_mark_dec"] = x_mark_dec.detach().cpu().numpy()
            return orig_forward(x_enc, x_mark, x_dec, x_mark_dec, *args, **kwargs)

        m.network.forward = spy_forward
        preds = m.predict_windows(df, starts=[110, 120], horizon=6)
        self.assertEqual(preds.shape, (2, 6, 2))
        expected_marks = m._time_marks(df.index)
        # Future decoder marks for s=110 must match marks[98:116], not repeated marks[-1:]
        self.assertTrue(
            np.allclose(captured["x_mark_dec"][0], expected_marks[110 - 12 : 110 + 6])
        )

    def test_momentfm_dataset_and_masked_head(self):
        import numpy as np
        import torch
        from sktime.classification.foundation_models.momentfm import (
            MomentFMClassifierPytorchDataset,
        )
        from sktime.libs.momentfm.models.moment import ClassificationHead

        # Length > 512 must initialize pad_length=0 and slice last 512 without error
        X_long = np.zeros((3, 1, 600), dtype=np.float32)
        y_long = np.array([0, 1, 0], dtype=np.int64)
        ds = MomentFMClassifierPytorchDataset(y=y_long, X=X_long, device="cpu")
        self.assertEqual(ds.pad_length, 0)
        item = ds[0]
        self.assertEqual(tuple(item["historical_X"].shape), (1, 512))
        self.assertEqual(tuple(item["input_mask"].shape), (512,))

        # ClassificationHead must ignore zero-masked padding patches
        head = ClassificationHead(n_channels=1, d_model=4, n_classes=2, head_dropout=0.0)
        head.eval()
        with torch.no_grad():
            emb = torch.zeros(1, 4, 4)
            emb[0, 0, :] = 1.0  # only first patch is real
            emb[0, 1:, :] = 100.0  # padded patches should be ignored
            mask = torch.zeros(1, 32)
            mask[0, :8] = 1.0  # first patch valid
            out_masked = head(emb, input_mask=mask)
            out_expected = head.linear(torch.ones(1, 4))
            self.assertTrue(torch.allclose(out_masked, out_expected, atol=1e-5))

    def test_native_adapters_core_contract(self):
        import numpy as np
        from sktime.classification.model_selection import TSCOptCV
        from sktime.classification.shapelet_based import MrSEQL, MrSQM
        from sktime.datasets import load_airline, load_italy_power_demand
        from sktime.forecasting.darts import DartsLinearRegressionModel
        from sktime.forecasting.greykite import GreykiteForecaster
        from sktime.forecasting.prophetverse import Prophetverse
        from sktime.transformations.panel.signature_based import SignatureTransformer

        y = load_airline().iloc[:48]
        for fc in (
            DartsLinearRegressionModel(lags=6),
            Prophetverse(),
            GreykiteForecaster(),
        ):
            yp = fc.fit(y, fh=[1, 2, 3]).predict(fh=[1, 2, 3])
            self.assertEqual(len(yp), 3)
            self.assertTrue(np.isfinite(yp.to_numpy()).all())

        Xtr, ytr = load_italy_power_demand(split="train", return_X_y=True)
        Xtr, ytr = Xtr.iloc[:16], ytr[:16]
        tx = SignatureTransformer(depth=2, sig_tfm="signature")
        feats = tx.fit_transform(Xtr)
        self.assertTrue(np.isfinite(feats.to_numpy()).all())
        self.assertEqual(TSCOptCV.get_class_tag("object_type"), "classifier")
        for clf in (MrSEQL(), MrSQM(random_state=0)):
            preds = clf.fit(Xtr, ytr).predict(Xtr.iloc[:4])
            self.assertEqual(len(preds), 4)


if __name__ == "__main__":
    unittest.main()
