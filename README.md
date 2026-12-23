<p align="center">
  <img src="docs/source/images/libraryts-banner.jpg" alt="LibraryTS — Agent-Ready Time Series Sandbox · CLI · Benchmark Suite" width="100%" />
</p>

<h1 align="center">LibraryTS</h1>

<p align="center">
  <strong>An Agent-Ready Time Series Sandbox, Unified CLI, Web Playground &amp; Reproducibility Benchmark Suite</strong><br/>
  <em>Built on <a href="https://github.com/sktime/sktime">sktime</a> · Maintained by <a href="https://github.com/NetManAIOps">NetManAIOps</a></em>
</p>

<p align="center">
  <a href="https://netmanaiops.github.io/libraryts/course/"><img src="https://img.shields.io/badge/Course%20Hub-Free%20Google%20Colab%20Studio-ff6f00?style=flat-square" alt="Course Hub & Colab Studio" /></a>
  <a href="https://netmanaiops.github.io/libraryts/benchmark/"><img src="https://img.shields.io/badge/Benchmark%20Leaderboard-910%20claims%20%C2%B7%2092.2%25%20reproduced-10b981?style=flat-square" alt="Benchmark Leaderboard" /></a>
  <a href="playground/benchmark/state.json"><img src="https://img.shields.io/badge/Catalog-315%2F327%20covered%20(96.3%25)%20%C2%B7%206%20tasks-3b82f6?style=flat-square" alt="Catalog Algorithms" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%20%E2%80%93%203.13-6366f1?style=flat-square" alt="Python Versions" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-BSD%203--Clause-0f172a?style=flat-square" alt="BSD 3-Clause License" /></a>
</p>

---

**LibraryTS** transforms the [`sktime`](https://github.com/sktime/sktime) ecosystem into an end-to-end **Time Series Sandbox** engineered for both human researchers and autonomous AI agents. It unifies algorithm discovery, standardized `train` / `run` / `evaluate` lifecycles, a native deep & statistical time-series anomaly detection suite (`LibraryTS-AD`), an interactive Web Playground, and a paper-verified reproducibility leaderboard across **6 core time-series tasks**.

## Architecture Overview

<p align="center">
  <img src="docs/source/images/libraryts-architecture.jpg" alt="LibraryTS Architecture" width="100%" />
</p>

## Why LibraryTS?

- **One Unified Interface Across 6 Tasks & 327 Algorithms** — Discover and execute **Forecasting**, **Anomaly Detection**, **Classification**, **Regression**, **Clustering**, and **Causal Discovery** models through one consistent JSON-envelope CLI, interactive web UI, or Python API.
- **Native `LibraryTS-AD` Detection Zoo & Metrics** — Ships 15 native deep anomaly detectors (`AnomalyTransformer`, `BeatGAN`, `COUTA`, `DAGMM`, `Donut`, `FCVAE`, `FITS`, `KANAD`, `KMeansAD`, `LSTMAD`, `ModernTCN`, `OmniAnomaly`, `TimesNet`, `TranAD`, `USAD`), PyOD/subspace wrappers, changepoint & HMM detectors, and score/affiliation evaluation metrics (`AUC-ROC`, `VUS-ROC`, `PA-F1`, `Affiliation F1`).
- **Deep & Foundation Models Ready to Run** — Includes `TSLib` forecasting adapters (`DLinear`, `NLinear`, `FEDformer`, `SCINet`, `PatchTST`, `TimesNet`, `iTransformer`), zero-shot foundation models (`Chronos-Bolt`, `TinyTimeMixer`, `MOMENT`, `Time-MoE`, `Time-LLM`), and ensemble/compositor support with nested specs.
- **Train Once, Evaluate Everywhere** — `libraryts train` persists fitted estimators, preprocessors, and evaluation protocols to `playground/models/<model_id>/`; `libraryts run --model-id` reloads and scores without refitting, and exports standalone Python scripts (`script`) and Markdown reports (`report`).
- **Reproducible by Design** — Every benchmark claim pairs exact paper citations with explicit CLI commands in [`playground/benchmark/`](playground/benchmark/README.md) and deploys automatically to the static **[Benchmark Leaderboard](https://netmanaiops.github.io/libraryts/benchmark/)**.
- **Agent-Native Skills & Cloud Sandboxes** — Built-in [`.agent/skills/`](.agent/skills/time-series-sandbox/SKILL.md) specs for local coding agents, OpenClaw harnesses, and [Alibaba Cloud Agent Sandbox](.agent/skills/aliyun-agent-sandbox/SKILL.md) E2B rollouts.

---

## Interactive Teaching & Free Google Colab Studio

Explore *Time Series Intelligence* with zero local setup through the static **[Course Hub](https://netmanaiops.github.io/libraryts/course/)** and free **Google Colab Studio** notebooks (fast ~10-second bootstrap via the prebuilt [`colab-latest`](https://github.com/NetManAIOps/libraryts/releases/tag/colab-latest) wheel, running the live Playground Studio right inside your Colab CPU/GPU VM):

- **Flagship Free-Colab Studio:** [`examples/course/00_LibraryTS_Studio_Colab.ipynb`](examples/course/00_LibraryTS_Studio_Colab.ipynb) — [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NetManAIOps/libraryts/blob/main/examples/course/00_LibraryTS_Studio_Colab.ipynb)
- **Interactive Forecasting Arena:** [`examples/course/01_Forecasting_Arena_Colab.ipynb`](examples/course/01_Forecasting_Arena_Colab.ipynb) — [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NetManAIOps/libraryts/blob/main/examples/course/01_Forecasting_Arena_Colab.ipynb)
- **Interactive Anomaly Detection & Change-Point Arena:** [`examples/course/02_Anomaly_Detection_Arena_Colab.ipynb`](examples/course/02_Anomaly_Detection_Arena_Colab.ipynb) — [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NetManAIOps/libraryts/blob/main/examples/course/02_Anomaly_Detection_Arena_Colab.ipynb)
- **Distances, Clustering, Classification & Causal Discovery Lab:** [`examples/course/03_Distances_Clustering_Classification_Causal_Colab.ipynb`](examples/course/03_Distances_Clustering_Classification_Causal_Colab.ipynb) — [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NetManAIOps/libraryts/blob/main/examples/course/03_Distances_Clustering_Classification_Causal_Colab.ipynb)

See [`examples/course/README.md`](examples/course/README.md) for the bilingual course guide and **[https://netmanaiops.github.io/libraryts/course/](https://netmanaiops.github.io/libraryts/course/)** for the filterable recipe gallery. All legacy course notebooks under [`lectures/`](lectures/) remain preserved for backward compatibility.

---

## Reproducibility Leaderboard (`benchmarkts`)

View the live interactive leaderboard at **[https://netmanaiops.github.io/libraryts/benchmark/](https://netmanaiops.github.io/libraryts/benchmark/)** or open [`playground/benchmark/leaderboard.html`](playground/benchmark/leaderboard.html) locally.

| Task | Tracked Claims | Reproduced | Deviation | Catalog Coverage | Highlights |
| --- | ---: | ---: | ---: | :---: | --- |
| **Forecasting** | 242 | 228 | 14 | 132 / 139 (95.0%) | `DLinear`, `NLinear`, `FEDformer`, `Autoformer`, `SCINet`, `ConvTimeNet`, `PatchTST`, `TimesNet`, `iTransformer`, `TinyTimeMixer`, `Chronos-Bolt`, `MOMENT`, `Time-MoE`, `Time-LLM`, `AutoARIMA`, `AutoETS`, `BATS`/`TBATS`, `AutoTS`, `EnbPI`, `CINN`, natively adapted Darts / NeuralForecast / PyTorch Forecasting / Prophetverse / Greykite / PyKAN / Skforecast / HCrystalBall / OptCV |
| **Classification** | 270 | 252 | 18 | 67 / 67 (100.0%) | All 67 catalog classifiers: `ROCKET`, `MiniRocket`, `HIVE-COTE v1/v2`, `Arsenal`, `DrCIF`, `CIF`, `MUSE`, `ProximityForest`, `ElasticEnsemble`, `ShapeletTransform`, `InceptionTime`, `ResNet`, `TapNet`, `CNTC`, `ConvTimeNet`, `MOMENT`, `FreshPRINCE`, `SignatureClassifier`, `MrSEQL`, `MrSQM`, `TSCOptCV`, all pipelines/ensembles/CV |
| **Clustering** | 224 | 200 | 24 | 10 / 11 (90.9%) | `k-Shape`, `TimeSeriesKMeans` (Holder et al. 2024 & Javed et al. 2020), `k-Medoids`, `Agglomerative`, `TimeSeriesDBSCAN`, `TimeSeriesKernelKMeans`, `TimeSeriesKvisibility`, `ClustererPipeline`, `SklearnClustererPipeline` |
| **Anomaly Detection** | 141 | 128 | 13 | 80 / 84 (95.2%) | All 15 native `LibraryTS-AD` deep models + all 19 `DevAD*` adapters + PyOD/subspace/changepoint/HMM detectors (`CAPA`, `MVCAPA`, `ClaSP`, `PELT`, `CircularBinarySegmentation`, `MovingWindow`, `BinarySegmentation`, `DetectorPipeline`, `StatThresholdAnomaliser`, etc.) |
| **Regression** | 25 | 24 | 1 | 22 / 22 (100.0%) | All 22 catalog regressors including all 17 standalone regressors + `DummyRegressor`, `MultiplexRegressor`, `RegressorPipeline`, `TSRGridSearchCV` |
| **Causal Discovery** | 8 | 7 | 1 | 4 / 4 (100.0%) | All 4 causal discoverers: `NOTEARS`, `PC`, `GES`, `PCMCI` on continuous Sachs (n=7466, 20-edge DAG) |
| **Total** | **910** | **839** | **71** | **315 / 327 (96.3%)** | **92.2% claim reproduction · 97.5% (315/323) enabled algorithms covered · all 6 tasks ≥ 90%** |

---

## Quickstart

### 1. Installation

Requires **Python 3.10 – 3.13** (64-bit). Recommended full Playground & Benchmark environment (Python 3.12 + [`uv`](https://docs.astral.sh/uv/)):

```bash
git clone https://github.com/NetManAIOps/libraryts.git
cd libraryts

uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r playground/requirements.txt
```

> **Note:** `playground/requirements.txt` pins the CPU PyTorch wheel (`+cpu`) for compact installs; see [`Dockerfile`](Dockerfile) for GPU CUDA builds or install `pip install -e ".[all_extras]"` for a standard `sktime` setup.

<details>
<summary>Docker quickstart</summary>

```bash
docker build -t libraryts-playground:latest .
docker run --rm -p 8765:8765 libraryts-playground:latest
# Headless unified CLI via Docker:
docker run --rm libraryts-playground:latest libraryts catalog --compact
```

</details>

---

### 2. Unified 6-Task CLI (`libraryts`)

Installing the package exposes the unified **`libraryts`** console script (`playground.libraryts:main`, zero extra dependencies beyond core `sktime`; also runnable directly as `python playground/libraryts.py`). Designed for automated research harnesses, CI verification, and agent tool calls across all 6 tasks — every invocation returns a single-line JSON envelope on `stdout`:

```bash
# Discover tasks, algorithms, datasets, metrics, and preprocessors
libraryts ls tasks
libraryts ls algorithms --task anomaly_detection
libraryts ls datasets --task forecasting

# Train once & persist model + preprocessor under playground/models/<model_id>/
libraryts train \
  --algorithm DLinearForecaster \
  --dataset hf-etth1 \
  --model-id dlinear-etth1-96 \
  --param seq_len=336 --param pred_len=96 --param horizon=96 --param eval_mode=rolling

# Score persisted model without refitting & save full output
libraryts run --model-id dlinear-etth1-96 --compact --out run.json

# Re-score a saved run with extra metrics, or export Python / Markdown reproduction artifacts
libraryts evaluate --from run.json --metric rmse --metric smape
libraryts script --from run.json > reproduce.py
libraryts report --from run.json > report.md

# Fork any catalog algorithm into an editable single-file plugin and validate it
libraryts fork registered-anomaly_detection-ECOD --name custom_ecod
libraryts check playground/experiments/custom_ecod.py
```

---

### 3. Typer Anomaly Detection Service CLI (`libraryts-ad`)

For dedicated anomaly-detection experiment specs and artifact directories, install with `pip install -e ".[cli]"` and use the **`libraryts-ad`** console script (`playground.cli.app:app`, also runnable via `python -m playground.cli`):

```bash
libraryts-ad ls algorithms --task anomaly_detection
libraryts-ad train --spec experiment.json --output-dir ./artifacts/model1
libraryts-ad predict --spec experiment.json --model-dir ./artifacts/model1 --output-dir ./artifacts/pred1
libraryts-ad evaluate --spec experiment.json --prediction-dir ./artifacts/pred1 --output-dir ./artifacts/eval1
libraryts-ad run --spec experiment.json --output-dir ./artifacts/run1
```

See [`.agent/skills/libraryts-cli/SKILL.md`](.agent/skills/libraryts-cli/SKILL.md) and [`.agent/skills/libraryts-cli/references/official-configs.md`](.agent/skills/libraryts-cli/references/official-configs.md) for detector presets and preprocessing pipelines.

---

### 4. Web Playground Studio, Course Hub & Benchmark Leaderboard

```bash
# Launch interactive Playground Studio (http://127.0.0.1:8765), Course Hub (/course), and Benchmark (/benchmark)
python playground/server.py

# Re-run benchmark claims and rebuild the static self-contained leaderboard
python playground/benchmark/reproduce.py --task forecasting
python playground/benchmark/build_state.py
```

---

### 5. Python API (`sktime` Unified Interface)

All estimators remain 100% compatible with the standard `sktime` Python API:

```python
from sktime.datasets import load_airline
from sktime.forecasting.base import ForecastingHorizon
from sktime.forecasting.theta import ThetaForecaster
from sktime.performance_metrics.forecasting import mean_absolute_percentage_error
from sktime.split import temporal_train_test_split

y = load_airline()
y_train, y_test = temporal_train_test_split(y)
fh = ForecastingHorizon(y_test.index, is_relative=False)

forecaster = ThetaForecaster(sp=12)
forecaster.fit(y_train)
y_pred = forecaster.predict(fh)
print("MAPE:", mean_absolute_percentage_error(y_test, y_pred))
```

Native `LibraryTS-AD` anomaly detectors expose `fit` / `transform_scores` alongside score-based metrics:

```python
import numpy as np
import pandas as pd
from sktime.detection.fits import FITS
from sktime.performance_metrics.detection import evaluate_anomaly_scores

frame = pd.read_csv("sktime/datasets/data/yahoo/yahoo.csv")
X = frame[["data"]]
y_true = frame["label"].to_numpy()

detector = FITS(win_len=64, downsample_rate=2, cut_freq=16, epochs=5)
detector.fit(X)
scores = np.asarray(detector.transform_scores(X)).ravel()
print(evaluate_anomaly_scores(y_true, scores, {"AUC-ROC": {}, "PA-F1": {}, "VUS-ROC": {"sliding_window": 100}}))
```

---

## Agent Skills & Ecosystem Integration

LibraryTS ships structured skill definitions under `.agent/skills/` for autonomous coding agents and cloud evaluation runners:

| Resource | Purpose |
| --- | --- |
| [`time-series-sandbox`](.agent/skills/time-series-sandbox/SKILL.md) | Repository map, catalog-first workflow, runnable `user_cases/`, and Playground overview |
| [`libraryts-api`](.agent/skills/libraryts-api/SKILL.md) | Unified 6-task `libraryts` JSON-envelope CLI reference (`playground.libraryts:main`) for agent harnesses |
| [`libraryts-cli`](.agent/skills/libraryts-cli/SKILL.md) | Typer `libraryts-ad` AD service CLI (`playground.cli.app:app` / `python -m playground.cli`) and official TSAD configs |
| [`aliyun-agent-sandbox`](.agent/skills/aliyun-agent-sandbox/SKILL.md) | Alibaba Cloud Agent Sandbox Flash Edition template creation & E2B trace rollouts with [TSAgentRuntime](https://github.com/NetManAIOps/TSAgentRuntime) |
| [`REPO_METHODS_AND_DATASETS.md`](REPO_METHODS_AND_DATASETS.md) | Complete index of implemented estimators, modules, and datasets |
| [`OPENCLAW_INSTALL.md`](OPENCLAW_INSTALL.md) | One-line setup and validation guide for OpenClaw integrations |

---

## Repository Structure

```text
sktime/                     Core sktime estimators + native TSAD zoo, TSLib & foundation adapters
playground/
├── server.py               Lightweight HTTP server for Web Playground Studio, /course & /benchmark
├── colab.py                Google Colab Studio launcher, synthetic signal lab & ipywidgets arenas
├── libraryts.py            Unified 6-task `libraryts` JSON-envelope CLI (`playground.libraryts:main`)
├── cli/ & service/         Typer `libraryts-ad` AD service CLI (`playground.cli.app:app`) & services
├── static/ & course/       Playground Studio web assets & static GitHub Pages Course Hub
├── catalog.py              Dynamic estimator/dataset/preprocessor discovery & snapshot generator
├── runners.py & trainer.py Experiment execution, rolling eval, nested specs & persistence
├── benchmark/              Paper groundtruth claims (910), reproduction runner & static leaderboard
└── requirements.txt        Pinned Playground runtime dependencies
.agent/skills/              Agent-readable skill specifications, user cases & catalog snapshot
examples/course/            Free Google Colab Studio & interactive Arena course notebooks
lectures/                   Preserved legacy Time Series Intelligence lecture notebooks
```

---

## Acknowledgements & License

LibraryTS is developed on top of the open-source [**sktime**](https://github.com/sktime/sktime) framework and integrates community contributions from `TSLib`, `TSB-UAD`, `PyOD`, `statsforecast`, `skchange`, `tslearn`, `Chronos`, `Granite TTM`, `MOMENT`, and the broader time-series research ecosystem.

Distributed under the **[BSD 3-Clause License](LICENSE)**.
