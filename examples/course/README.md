# Time Series Intelligence · Interactive Free-Colab Course Labs
# 时间序列智能 · 免费 Google Colab 交互式课程实验

[![Course Hub](https://img.shields.io/badge/Course%20Hub-GitHub%20Pages-ff6f00?style=flat-square)](https://netmanaiops.github.io/libraryts/course/)
[![Benchmark Leaderboard](https://img.shields.io/badge/Benchmark%20Leaderboard-910%20claims-10b981?style=flat-square)](https://netmanaiops.github.io/libraryts/benchmark/)
[![Open Flagship Studio in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NetManAIOps/libraryts/blob/main/examples/course/00_LibraryTS_Studio_Colab.ipynb)

Welcome to the interactive **Google Colab** companion labs for **Time Series Intelligence (时间序列智能)**, powered by **[LibraryTS (`NetManAIOps/libraryts`)](https://github.com/NetManAIOps/libraryts)**.

Instead of installing heavy environments locally or opening 35 separate static notebooks, every lab below runs in **~10 seconds** on a **free Google Colab CPU/GPU** (reusing Colab's preinstalled PyTorch, NumPy, Pandas, SciPy, and scikit-learn) and teaches one unified mental model across all 6 time-series tasks:

> **`Load / Synthesize` → `Preprocess Chain (*)` → `Estimator (fit / predict / transform_scores)` → `Evaluate & Compare`**

Visit the **[Interactive Course Hub (课程主页 & 代码配方库)](https://netmanaiops.github.io/libraryts/course/)** to browse filterable recipes across Lectures 1–9, copy runnable snippets, and launch any lab with one click.

---

## Course Notebooks · 交互式实验目录

| # | Notebook / 实验笔记本 | Covers / 对应课程模块 | Highlights / 核心亮点 | Launch / 一键运行 |
| :---: | --- | --- | --- | :---: |
| **00** | [`00_LibraryTS_Studio_Colab.ipynb`](00_LibraryTS_Studio_Colab.ipynb) | **All Lectures (Lec 1–9)**<br>全课程通用交互实验台 | **Flagship Universal Colab Studio**: 1-click launch of the full **LibraryTS Playground Studio** web UI inside Colab (course presets, synthetic signal lab, CSV upload, live highlighted Python code, Pin-to-Compare overlay, `.ipynb` export) + Python scratchpad & `libraryts` CLI / `fork` homework preview. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NetManAIOps/libraryts/blob/main/examples/course/00_LibraryTS_Studio_Colab.ipynb) |
| **01** | [`01_Forecasting_Arena_Colab.ipynb`](01_Forecasting_Arena_Colab.ipynb) | **Lec 1, 2, 7**<br>仿真、预处理与预测 | **Interactive Forecasting Arena**: widget-driven model comparison, **Pipeline X-Ray** (`Raw → Log → Detrend → Deseasonalize`), multi-model MAE/RMSE/MAPE benchmark (`NaiveForecaster`, `PolynomialTrendForecaster`, `ThetaForecaster`/pipelines), and custom synthetic/CSV forecasting. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NetManAIOps/libraryts/blob/main/examples/course/01_Forecasting_Arena_Colab.ipynb) |
| **02** | [`02_Anomaly_Detection_Arena_Colab.ipynb`](02_Anomaly_Detection_Arena_Colab.ipynb) | **Lec 5, 8**<br>变点检测与异常检测 | **Interactive Anomaly & Change-Point Arena**: synthetic spike + level-shift injection lab, side-by-side comparison of `ThresholdDetector`, `SubPCA`, `ClaSPSegmentation`, and native PyTorch **`FITS` (`LibraryTS-AD`)** on CPU/GPU, scored with `evaluate_anomaly_scores` (`AUC-ROC`, `PA-F1`, `VUS-ROC`). | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NetManAIOps/libraryts/blob/main/examples/course/02_Anomaly_Detection_Arena_Colab.ipynb) |
| **03** | [`03_Distances_Clustering_Classification_Causal_Colab.ipynb`](03_Distances_Clustering_Classification_Causal_Colab.ipynb) | **Lec 3, 4, 6, 9**<br>距离、聚类、分类与因果发现 | **Distances, Clustering, Classification & Causal Lab**: Euclidean vs DTW vs SBD pairwise distance heatmaps, `TimeSeriesKMeans` centroids & ARI/NMI on `ArrowHead`, `SummaryClassifier` vs `KNeighborsTimeSeriesClassifier` on `UnitTest`, `NOTEARS` causal discovery on a 3-node SEM + `Sachs` (SHD & Edge-F1), and a unified cheat sheet. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NetManAIOps/libraryts/blob/main/examples/course/03_Distances_Clustering_Classification_Causal_Colab.ipynb) |

---

## Quickstart · 快速上手

### Option A: Google Colab (Recommended · Zero Local Install / 推荐 · 零本地配置)

1. Click any **Open in Colab** badge above (start with **`00_LibraryTS_Studio_Colab.ipynb`**!).
2. Run **Cell 1 (Fast Colab Bootstrap)** — installs the prebuilt `colab-latest` wheel (`sktime-0.40.1-py3-none-any.whl`) with `--no-deps` plus only lightweight missing packages (`scikit-base`, `ipywidgets`), completing in **~10 seconds** without reinstalling `torch`/`numpy`/`pandas`/`scipy`/`scikit-learn`.
3. *(Optional for deep models like `FITS` or TSLib)*: Switch Colab runtime to **Runtime → Change runtime type → T4 GPU**.
4. Run **Cell 2** to launch the interactive **LibraryTS Playground Studio** (or the `ipywidgets` Arena) directly inside your Colab VM.

### Option B: Local Clone / 本地运行

```bash
git clone https://github.com/NetManAIOps/libraryts.git
cd libraryts

# Launch Playground Studio locally (http://127.0.0.1:8765)
python playground/server.py

# Or run the unified 6-task CLI directly
python playground/libraryts.py ls tasks
python playground/libraryts.py run --task forecasting --dataset airline \
  --algorithm naive-seasonal-last --param horizon=12 --compact
```

Every notebook in `examples/course/` automatically detects a local clone of `NetManAIOps/libraryts` and skips network installation when opened locally in JupyterLab / VS Code.

---

## Course Preset Mapping · 课程章节与实验台预设对照

In **`00_LibraryTS_Studio_Colab.ipynb`**, select a `preset` from the dropdown to jump straight into a lecture scenario:

| Lecture / 章节 | Studio Preset ID | Primary Task / 任务 | Recommended Interactive Lab |
| --- | --- | --- | --- |
| **Lec 1–2** Signal Simulation & Preprocessing (信号仿真与预处理) | `lec2-preprocessing` | Forecasting + Transformer Chain | `01_Forecasting_Arena_Colab.ipynb` |
| **Lec 3–4** Distances & Clustering (距离度量与聚类) | `lec4-clustering` | Distances & Clustering | `03_Distances_Clustering_Classification_Causal_Colab.ipynb` |
| **Lec 5** Change-Point Detection (变点检测) | `lec5-changepoint` | Change-Point / Segmentation | `02_Anomaly_Detection_Arena_Colab.ipynb` |
| **Lec 6** Time-Series Classification (时间序列分类) | `lec6-classification` | Classification | `03_Distances_Clustering_Classification_Causal_Colab.ipynb` |
| **Lec 7** Time-Series Forecasting (时间序列预测) | `lec7-forecasting` | Forecasting | `01_Forecasting_Arena_Colab.ipynb` |
| **Lec 8** Anomaly Detection (异常检测) | `lec8-anomaly` | Anomaly Detection (`LibraryTS-AD`) | `02_Anomaly_Detection_Arena_Colab.ipynb` |
| **Lec 9** Causal Discovery (因果发现) | `lec9-causal` | Causal Discovery (`NOTEARS`) | `03_Distances_Clustering_Classification_Causal_Colab.ipynb` |

---

## Legacy `lectures/` Notebooks · 原有课程笔记本说明

> **Note / 说明:** All original static course notebooks under [`lectures/`](../../lectures/) (`lec1/`–`lec7/`, `lec9/`) remain **100% preserved** for archival reference and step-by-step mathematical derivations. The new `examples/course/` notebooks complement them with an interactive, zero-setup Google Colab workflow built on the unified LibraryTS API.
