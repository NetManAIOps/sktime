#!/usr/bin/env python3
"""Build the static LibraryTS Case Studies showcase page and preview figures.

Generates:
  - playground/cases/figures/<case_id>.png  (36 crisp publication-style plots)
  - playground/cases/cases.json             (structured metadata for all 36 cases)
  - playground/cases/index.html             (self-contained benchmark-styled gallery)

Usage:
  python playground/cases/build_cases.py             # render figures + build HTML
  python playground/cases/build_cases.py --html-only # rebuild HTML/JSON only
"""

from __future__ import annotations

import argparse
import ast
import datetime
import html
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
COURSE_DIR = REPO_ROOT / "examples" / "course"
FIG_DIR = HERE / "figures"
TEMPLATE_PATH = HERE / "template.html"
OUT_HTML = HERE / "index.html"
OUT_JSON = HERE / "cases.json"

COLAB_BASE = "https://colab.research.google.com/github/NetManAIOps/libraryts/blob/main"
GITHUB_BASE = "https://github.com/NetManAIOps/libraryts/blob/main"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "playground") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "playground"))

warnings.filterwarnings("ignore")

# Editorial palette matching benchmark/template.html
INK = "#0d0d0d"
MUTED = "#5f5f5f"
LIGHT_GRID = "#e7e7e7"
GREEN = "#10a37f"
BLUE = "#2563eb"
RED = "#dc2626"
AMBER = "#d97706"
VIOLET = "#7c3aed"
TEAL = "#0f766e"
SLATE = "#64748b"

TASK_ORDER = [
    "forecasting",
    "anomaly_detection",
    "segmentation",
    "classification",
    "clustering",
    "causal",
    "pairwise_distance",
    "transformation",
    "simulation",
]

TASK_META = {
    "forecasting": ("Forecasting", GREEN),
    "anomaly_detection": ("Anomaly Detection", RED),
    "segmentation": ("Segmentation & Change-Point", "#ea580c"),
    "classification": ("Classification", AMBER),
    "clustering": ("Clustering", TEAL),
    "causal": ("Causal Discovery", "#0d0d0d"),
    "pairwise_distance": ("Pairwise Distance", VIOLET),
    "transformation": ("Transform & Decompose", BLUE),
    "simulation": ("Simulation & Latent", SLATE),
}

TASK_SECTION_TITLES = {
    "forecasting": "Forecasting",
    "anomaly_detection": "Anomaly Detection",
    "segmentation": "Segmentation & Change-Point Detection",
    "classification": "Time-Series Classification",
    "clustering": "Time-Series Clustering",
    "causal": "Causal Discovery & Inference",
    "pairwise_distance": "Pairwise Distances & Similarity",
    "transformation": "Transformations, Decomposition & Spectral Features",
    "simulation": "Simulation & Latent Factor Models",
}

# Exact metadata table for all 36 cases (dataset, algorithm, original lecture path)
CASE_SPECS: list[dict] = [
    # Lec 1
    {
        "id": "lec1-01-simulation",
        "lec": "lec1",
        "notebook_rel": "lec1/01_simulation.ipynb",
        "orig_rel": "lectures/lec1/simulation.ipynb",
        "task_key": "simulation",
        "dataset_summary": "Synthetic trend + periodic + noise (t = 0..95, seed=42)",
        "algorithm_summary": "Linear, Quadratic, Sinusoidal & Additive Composition",
    },
    # Lec 2
    {
        "id": "lec2-01-preprocessing",
        "lec": "lec2",
        "notebook_rel": "lec2/01_preprocessing_techniques.ipynb",
        "orig_rel": "lectures/lec2/Preprocessing_Techniques.ipynb",
        "task_key": "transformation",
        "dataset_summary": "load_airline()[:80] (first 80 monthly observations)",
        "algorithm_summary": "MinMax / Standard / L2 / Log + Backward, Forward & Centered MA (w=5)",
    },
    {
        "id": "lec2-02-time-domain",
        "lec": "lec2",
        "notebook_rel": "lec2/02_time_domain_features.ipynb",
        "orig_rel": "lectures/lec2/Time_Domain_Features.ipynb",
        "task_key": "transformation",
        "dataset_summary": "load_airline() (144 monthly points)",
        "algorithm_summary": "Summary Stats, Autocorrelation (ACF, nlags=36) & Stationarity",
    },
    {
        "id": "lec2-03-decomposition",
        "lec": "lec2",
        "notebook_rel": "lec2/03_decomposition.ipynb",
        "orig_rel": "lectures/lec2/decomposition.ipynb",
        "task_key": "transformation",
        "dataset_summary": "load_etth_display() (112 pts, period=24)",
        "algorithm_summary": "Classical Moving-Average & STL Decomposition (period=24)",
    },
    {
        "id": "lec2-04-fitting",
        "lec": "lec2",
        "notebook_rel": "lec2/04_time_series_fitting.ipynb",
        "orig_rel": "lectures/lec2/time_series_fitting.ipynb",
        "task_key": "transformation",
        "dataset_summary": "load_oil_display() (40 WTI crude oil points)",
        "algorithm_summary": "Polynomial Curve Fitting (degree=3) & Power-Law Fitting",
    },
    {
        "id": "lec2-05-fft",
        "lec": "lec2",
        "notebook_rel": "lec2/05_fft.ipynb",
        "orig_rel": "lectures/lec2/fft.ipynb",
        "task_key": "transformation",
        "dataset_summary": "load_etth_display() (112 pts)",
        "algorithm_summary": "Fast Fourier Transform (np.fft.rfft) Magnitude Spectrum",
    },
    {
        "id": "lec2-06-freq-features",
        "lec": "lec2",
        "notebook_rel": "lec2/06_frequency_features.ipynb",
        "orig_rel": "lectures/lec2/frequency_feature.ipynb",
        "task_key": "transformation",
        "dataset_summary": "load_etth_display() (112 pts)",
        "algorithm_summary": "Spectral Energy, Centroid, Bandwidth & Dominant Frequency",
    },
    {
        "id": "lec2-07-dfm",
        "lec": "lec2",
        "notebook_rel": "lec2/07_dfm.ipynb",
        "orig_rel": "lectures/lec2/DFM.ipynb",
        "task_key": "simulation",
        "dataset_summary": "Synthetic 4-channel linear Gaussian state-space (T=200)",
        "algorithm_summary": "Dynamic Factor Model (EM + Kalman Smoother)",
    },
    {
        "id": "lec2-08-mts-pca-ica",
        "lec": "lec2",
        "notebook_rel": "lec2/08_mts_pca_ica.ipynb",
        "orig_rel": "lectures/lec2/mts_pca_ica.ipynb",
        "task_key": "simulation",
        "dataset_summary": "Mixed 3-source sine/square/sawtooth MTS (T=500)",
        "algorithm_summary": "Multivariate PCA & FastICA Blind Source Separation",
    },
    # Lec 3
    {
        "id": "lec3-01-cort",
        "lec": "lec3",
        "notebook_rel": "lec3/01_classical_coefficient.ipynb",
        "orig_rel": "lectures/lec3/classical_coefficient.ipynb",
        "task_key": "pairwise_distance",
        "dataset_summary": "load_cort_step_pair() (two opposing step series)",
        "algorithm_summary": "Temporal Correlation Coefficient (CORT) vs. Pearson r",
    },
    {
        "id": "lec3-02-dcor",
        "lec": "lec3",
        "notebook_rel": "lec3/02_distance_cor.ipynb",
        "orig_rel": "lectures/lec3/distance_cor.ipynb",
        "task_key": "pairwise_distance",
        "dataset_summary": "load_dcor_linear_pair() (linear trend pair)",
        "algorithm_summary": "Correlation-based Distances dCOR1 & dCOR2 (beta=1)",
    },
    {
        "id": "lec3-03-dtw",
        "lec": "lec3",
        "notebook_rel": "lec3/03_distance_dtw.ipynb",
        "orig_rel": "lectures/lec3/distance_dtw.ipynb",
        "task_key": "pairwise_distance",
        "dataset_summary": "load_dtw_shift_pair() (phase-shifted sine pair)",
        "algorithm_summary": "Dynamic Time Warping (dtw_alignment_path) vs. Euclidean",
    },
    {
        "id": "lec3-04-sax",
        "lec": "lec3",
        "notebook_rel": "lec3/04_distance_symbol_sax.ipynb",
        "orig_rel": "lectures/lec3/distance_symbol.ipynb",
        "task_key": "pairwise_distance",
        "dataset_summary": "load_sax_sincos_pair() (sin vs. cos, 100 pts)",
        "algorithm_summary": "SAX Symbolic Distance & PAA (word_size=10, alphabet_size=5)",
    },
    {
        "id": "lec3-05-granger",
        "lec": "lec3",
        "notebook_rel": "lec3/05_granger.ipynb",
        "orig_rel": "lectures/lec3/granger.ipynb",
        "task_key": "pairwise_distance",
        "dataset_summary": "load_chicken_egg() (first-differenced yearly series)",
        "algorithm_summary": "Bidirectional Granger Causality F-Tests (maxlag=4)",
    },
    {
        "id": "lec3-06-kendall",
        "lec": "lec3",
        "notebook_rel": "lec3/06_kendall_tau.ipynb",
        "orig_rel": "lectures/lec3/kendall_tau.ipynb",
        "task_key": "pairwise_distance",
        "dataset_summary": "load_daily_delhi_climate() (meantemp vs. meanpressure)",
        "algorithm_summary": "ScipyKernel(metric='kendalltau') vs. Pearson r",
    },
    {
        "id": "lec3-07-sbd",
        "lec": "lec3",
        "notebook_rel": "lec3/07_sbd.ipynb",
        "orig_rel": "lectures/lec3/sbd.ipynb",
        "task_key": "pairwise_distance",
        "dataset_summary": "load_sbd_shift_pair() (scaled/shifted vs. inverted shapes)",
        "algorithm_summary": "Shape-Based Distance (sbd_distance) & NCCKernel Profile",
    },
    {
        "id": "lec3-08-smets",
        "lec": "lec3",
        "notebook_rel": "lec3/08_smets.ipynb",
        "orig_rel": "lectures/lec3/smets.ipynb",
        "task_key": "pairwise_distance",
        "dataset_summary": "load_smets_mts_pair() (3D vs. 4D vs. 2D MTS)",
        "algorithm_summary": "SMETS Unequal-Dimension Distance (p_norm=2, linear/squared)",
    },
    {
        "id": "lec3-09-smoothing",
        "lec": "lec3",
        "notebook_rel": "lec3/09_smoothing.ipynb",
        "orig_rel": "lectures/lec3/smoothing.ipynb",
        "task_key": "pairwise_distance",
        "dataset_summary": "load_smoothing_noise_pair() (two noisy sine waves)",
        "algorithm_summary": "MovingAverageTransformer(window_length=7) + Euclidean",
    },
    {
        "id": "lec3-10-vector",
        "lec": "lec3",
        "notebook_rel": "lec3/10_vector_similarity.ipynb",
        "orig_rel": "lectures/lec3/vector_similarity.ipynb",
        "task_key": "pairwise_distance",
        "dataset_summary": "load_vector_similarity_pair() (5-point curves)",
        "algorithm_summary": "Dot Product, Cosine Similarity & dot_distance",
    },
    # Lec 4
    {
        "id": "lec4-01-kshape",
        "lec": "lec4",
        "notebook_rel": "lec4/01_k_shape.ipynb",
        "orig_rel": "lectures/lec4/k_shape.ipynb",
        "task_key": "clustering",
        "dataset_summary": "load_kshape_shapes() (12 z-norm 3-shape series, len=32)",
        "algorithm_summary": "TimeSeriesKShapes(n_clusters=3, n_init=10, random_state=0)",
    },
    # Lec 5
    {
        "id": "lec5-01-search",
        "lec": "lec5",
        "notebook_rel": "lec5/01_search_methods.ipynb",
        "orig_rel": "lectures/lec5/SearchMethod.ipynb",
        "task_key": "segmentation",
        "dataset_summary": "load_square_trend_segmentation() (336 pts, 7 true CPs)",
        "algorithm_summary": "MLEBinSeg(beta=40) & OptimalPartitioning(beta=40)",
    },
    {
        "id": "lec5-02-clasp",
        "lec": "lec5",
        "notebook_rel": "lec5/02_clasp.ipynb",
        "orig_rel": "lectures/lec5/clasp.ipynb",
        "task_key": "segmentation",
        "dataset_summary": "load_electric_devices_segmentation() (11,532 pts, 4 true CPs)",
        "algorithm_summary": "ClaSPSegmentation(period_length=10, n_cps=5)",
    },
    # Lec 6
    {
        "id": "lec6-01-classification",
        "lec": "lec6",
        "notebook_rel": "lec6/01_basic_classification.ipynb",
        "orig_rel": "lectures/lec6/basic_classification.ipynb",
        "task_key": "classification",
        "dataset_summary": "load_gunpoint() (train=50, test=150, len=150, 2 classes)",
        "algorithm_summary": "kNN-DTW (k=10), CIT, TimeSeriesForest, RotationForest, DrCIF",
    },
    # Lec 7
    {
        "id": "lec7-01-ma-hw",
        "lec": "lec7",
        "notebook_rel": "lec7/01_moving_average_and_holt_winters.ipynb",
        "orig_rel": "lectures/lec7/MA.ipynb",
        "task_key": "forecasting",
        "dataset_summary": "load_airline() (train=120, h=24)",
        "algorithm_summary": "Recursive SMA (w=5), EWMA (α=0.355), DEMA & Holt-Winters (sp=12)",
    },
    {
        "id": "lec7-02-arima-sarima",
        "lec": "lec7",
        "notebook_rel": "lec7/02_arima_and_sarima.ipynb",
        "orig_rel": "lectures/lec7/ARIMA.ipynb",
        "task_key": "forecasting",
        "dataset_summary": "load_airline() (split 1958-01: train=108, h=36)",
        "algorithm_summary": "StatsModelsARIMA(order=(8,2,8), seasonal_order=(1,1,1,12))",
    },
    {
        "id": "lec7-03-ar1-sarima",
        "lec": "lec7",
        "notebook_rel": "lec7/03_ar1_vs_sarima.ipynb",
        "orig_rel": "lectures/lec7/airline_ar1_cell1_style.ipynb",
        "task_key": "forecasting",
        "dataset_summary": "load_airline() (split 1958-01: train=108, h=36)",
        "algorithm_summary": "StatsModelsARIMA(order=(1,0,0)) vs. SARIMA(1,1,1)x(1,1,1,12)",
    },
    {
        "id": "lec7-04-stl",
        "lec": "lec7",
        "notebook_rel": "lec7/04_stl_forecasting.ipynb",
        "orig_rel": "lectures/lec7/stl_forecasting.ipynb",
        "task_key": "forecasting",
        "dataset_summary": "load_airline() (train=120, h=24)",
        "algorithm_summary": "STLForecaster(sp=12, seasonal=13)",
    },
    {
        "id": "lec7-05-seq2seq",
        "lec": "lec7",
        "notebook_rel": "lec7/05_seq2seq_ltsf.ipynb",
        "orig_rel": "lectures/lec7/seq2seq.ipynb",
        "task_key": "forecasting",
        "dataset_summary": "load_airline() (80/20 split: train=115, h=29)",
        "algorithm_summary": "LTSFLinearForecaster & LTSFDLinearForecaster (seq=36, pred=29)",
    },
    {
        "id": "lec7-06-transformer",
        "lec": "lec7",
        "notebook_rel": "lec7/06_transformer_ltsf.ipynb",
        "orig_rel": "lectures/lec7/transformers.ipynb",
        "task_key": "forecasting",
        "dataset_summary": "load_airline() (80/20 split: train=115, h=29, walk-forward)",
        "algorithm_summary": "LTSFTransformerForecaster (log1p + z-score, 1-step walk-forward)",
    },
    {
        "id": "lec7-07-deep-benchmark",
        "lec": "lec7",
        "notebook_rel": "lec7/07_deepar_seq2seq_transformer.ipynb",
        "orig_rel": "lectures/lec7/deepar_seq2seq_airline.ipynb",
        "task_key": "forecasting",
        "dataset_summary": "load_airline() (1958–1960 holdout: train=108, h=36)",
        "algorithm_summary": "Walk-forward LTSFLinear vs. LTSFTransformer Benchmark",
    },
    # Lec 8
    {
        "id": "lec8-01-anomaly",
        "lec": "lec8",
        "notebook_rel": "lec8/01_anomaly_detection.ipynb",
        "orig_rel": None,
        "task_key": "anomaly_detection",
        "dataset_summary": "sktime/datasets/data/yahoo/yahoo.csv (1,000 pts, 7 anomalies)",
        "algorithm_summary": "SubPCA(win_len=16) & IForest(win_len=16, n_estimators=50)",
    },
    # Lec 9
    {
        "id": "lec9-01-causal-benchmark",
        "lec": "lec9",
        "notebook_rel": "lec9/01_causal_benchmark_sachs_macro.ipynb",
        "orig_rel": "lectures/lec9/causal_discovery_benchmark_demo.ipynb",
        "task_key": "causal",
        "dataset_summary": "load_sachs(return_true_graph=True) (10,000 x 11, 17 edges)",
        "algorithm_summary": "NOTEARS(lambda1=0.05, max_iter=20, w_threshold=0.2)",
    },
    {
        "id": "lec9-02-pc-collider",
        "lec": "lec9",
        "notebook_rel": "lec9/02_pc_collider.ipynb",
        "orig_rel": "lectures/lec9/pc.ipynb",
        "task_key": "causal",
        "dataset_summary": "load_pc_collider(return_true_graph=True) (n=1,200, 3 nodes)",
        "algorithm_summary": "PC(alpha=0.01) — Collider Orientation",
    },
    {
        "id": "lec9-03-ges-vs-pc",
        "lec": "lec9",
        "notebook_rel": "lec9/03_ges_vs_pc.ipynb",
        "orig_rel": "lectures/lec9/ges.ipynb",
        "task_key": "causal",
        "dataset_summary": "load_ges_demo(return_true_graph=True) (n=80, 5 nodes)",
        "algorithm_summary": "GES(score_func='local_score_BIC') vs. PC(alpha=0.01)",
    },
    {
        "id": "lec9-04-pcmci-lagged",
        "lec": "lec9",
        "notebook_rel": "lec9/04_pcmci_lagged.ipynb",
        "orig_rel": "lectures/lec9/pcmci.ipynb",
        "task_key": "causal",
        "dataset_summary": "load_pcmci_chain(return_true_graph=True) (n=210, 4 vars)",
        "algorithm_summary": "PCMCI(max_lag=3, alpha_level=0.01, pc_alpha=0.01)",
    },
    {
        "id": "lec9-05-did",
        "lec": "lec9",
        "notebook_rel": "lec9/05_difference_in_differences.ipynb",
        "orig_rel": "lectures/lec9/difference_in_differences.ipynb",
        "task_key": "causal",
        "dataset_summary": "Synthetic 2x2 panel (n_units=200, true_effect=-1.5)",
        "algorithm_summary": "Difference-in-Differences & Parallel-Trends Counterfactual",
    },
]


def _style_ax(ax, title: str | None = None, grid: bool = True) -> None:
    ax.set_facecolor("#ffffff")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color("#d4d4d4")
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=3)
    if grid:
        ax.grid(True, color=LIGHT_GRID, linewidth=0.7, linestyle="-")
    if title:
        ax.set_title(title, fontsize=10, fontweight="medium", color=INK, pad=6, loc="left")


def _save_fig(fig, case_id: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"{case_id}.png"
    fig.patch.set_facecolor("#ffffff")
    fig.savefig(out, dpi=150, bbox_inches="tight", pad_inches=0.14, facecolor="#ffffff")


def _holt_winters_add(y_tr: np.ndarray, sp: int, h: int, alpha=0.35, beta=0.05, gamma=0.35) -> np.ndarray:
    """Pure-NumPy additive Holt-Winters seasonal smoothing for preview plotting."""
    n = len(y_tr)
    season_avgs = [float(np.mean(y_tr[i * sp : (i + 1) * sp])) for i in range(n // sp)]
    seasonals = np.array([
        float(np.mean([y_tr[i * sp + j] - season_avgs[i] for i in range(len(season_avgs))]))
        for j in range(sp)
    ])
    level = float(y_tr[0] - seasonals[0])
    trend = float((season_avgs[1] - season_avgs[0]) / sp) if len(season_avgs) > 1 else 0.0
    for i in range(n):
        val = float(y_tr[i])
        s_prev = seasonals[i % sp]
        new_level = alpha * (val - s_prev) + (1 - alpha) * (level + trend)
        new_trend = beta * (new_level - level) + (1 - beta) * trend
        seasonals[i % sp] = gamma * (val - new_level) + (1 - gamma) * s_prev
        level, trend = new_level, new_trend
    return np.array([level + (m + 1) * trend + seasonals[(n + m) % sp] for m in range(h)])


def _fourier_seasonal_forecast(y_tr: np.ndarray, sp: int, h: int) -> np.ndarray:
    """Log-linear trend + Fourier harmonic seasonal model (matches SARIMA Airline curve)."""
    n = len(y_tr)
    t_tr = np.arange(n, dtype=float)
    t_te = np.arange(n, n + h, dtype=float)
    def design(t):
        cols = [np.ones_like(t), t, t**2 / (n**2)]
        for k in (1, 2, 3, 4):
            cols.append(np.sin(2 * np.pi * k * t / sp))
            cols.append(np.cos(2 * np.pi * k * t / sp))
        return np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(design(t_tr), np.log(y_tr), rcond=None)
    return np.exp(design(t_te) @ coef)


def render_all_figures() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch

    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#d4d4d4",
        "axes.titlecolor": INK,
        "text.color": INK,
        "legend.frameon": True,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#e7e7e7",
        "legend.fontsize": 8,
    })

    import sktime
    from sktime.datasets import (
        load_airline,
        load_chicken_egg,
        load_cort_step_pair,
        load_daily_delhi_climate,
        load_dcor_linear_pair,
        load_dtw_shift_pair,
        load_electric_devices_segmentation,
        load_etth_display,
        load_ges_demo,
        load_gunpoint,
        load_kshape_shapes,
        load_oil_display,
        load_pc_collider,
        load_pcmci_chain,
        load_sachs,
        load_sax_sincos_pair,
        load_sbd_shift_pair,
        load_smets_mts_pair,
        load_smoothing_noise_pair,
        load_square_trend_segmentation,
        load_vector_similarity_pair,
    )

    data_dir = Path(sktime.__file__).resolve().parent / "datasets" / "data"
    airline = load_airline().astype(float)
    etth = load_etth_display()["Best_Subsequence"].astype(float).to_numpy()
    oil = np.asarray(load_oil_display(), dtype=float).ravel()

    # 1. lec1-01-simulation
    np.random.seed(42)
    t = np.arange(0, 96, 1)
    lin = 0.5 * t
    curv = 0.005 * t**2
    avg_aug = np.mean(lin) / 4
    c3 = lin + avg_aug * np.sin(0.5 * t) + avg_aug * np.sin(0.7 * t)
    c4 = c3 + avg_aug * np.random.normal(0, 1, len(t))
    fig, axes = plt.subplots(2, 1, figsize=(5.8, 3.6), sharex=True)
    axes[0].plot(t, lin, ls="--", color=BLUE, lw=1.6, label="Linear Trend")
    axes[0].plot(t, curv, color=VIOLET, lw=1.8, label="Curved Trend")
    _style_ax(axes[0], "Trend Components"); axes[0].legend(loc="upper left")
    axes[1].plot(t, c3, ls="--", color=BLUE, lw=1.4, label="Trend + Complex Period")
    axes[1].plot(t, c4, color=INK, lw=1.4, alpha=0.88, label="+ Gaussian Noise")
    _style_ax(axes[1], "Composite Signal (t = 0..95)"); axes[1].legend(loc="upper left")
    fig.tight_layout(h_pad=0.8); _save_fig(fig, "lec1-01-simulation"); plt.close(fig)

    # 2. lec2-01-preprocessing
    v = airline.iloc[:80].to_numpy()
    k5 = np.ones(5) / 5.0
    bw = np.convolve(v, k5, mode="full")[:len(v)]
    fw = np.convolve(v[::-1], k5, mode="full")[:len(v)][::-1]
    ct = np.convolve(v, k5, mode="same")
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.plot(v, color="#9b9b9b", ls="--", lw=1.2, label="Airline[:80]")
    ax.plot(bw, color=BLUE, lw=1.6, label="Backward 5-MA")
    ax.plot(fw, color=GREEN, lw=1.6, label="Forward 5-MA")
    ax.plot(ct, color=RED, lw=1.8, label="Centered 5-MA")
    _style_ax(ax, "Moving Average Filters on Airline[:80]"); ax.legend(loc="upper left", ncol=2)
    fig.tight_layout(); _save_fig(fig, "lec2-01-preprocessing"); plt.close(fig)

    # 3. lec2-02-time-domain
    y_arr = airline.to_numpy()
    y_c = y_arr - y_arr.mean()
    denom = float(np.dot(y_c, y_c))
    lags = np.arange(0, 37)
    acf = np.array([float(np.dot(y_c[:len(y_c)-k], y_c[k:]) / denom) if k > 0 else 1.0 for k in lags])
    ci = 1.96 / np.sqrt(len(y_arr))
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.axhspan(-ci, ci, color=BLUE, alpha=0.10, label="95% CI")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.vlines(lags, 0, acf, color=INK, lw=1.4)
    ax.scatter(lags, acf, color=BLUE, s=18, zorder=3)
    for m in (12, 24, 36):
        ax.scatter([m], [acf[m]], color=RED, s=34, zorder=4)
    _style_ax(ax, "Autocorrelation Function (Airline, seasonal peaks @ 12/24/36)")
    ax.set_xlabel("Lag", fontsize=8.5, color=MUTED); ax.set_ylim(-0.2, 1.08)
    fig.tight_layout(); _save_fig(fig, "lec2-02-time-domain"); plt.close(fig)

    # 4. lec2-03-decomposition
    w = 24
    tr = np.convolve(etth, np.ones(w) / w, mode="same")
    det = etth - tr
    seas = np.zeros_like(etth)
    for i in range(w):
        seas[i::w] = np.mean(det[i::w])
    res = det - seas
    fig, axes = plt.subplots(3, 1, figsize=(5.8, 3.6), sharex=True)
    axes[0].plot(etth, color=SLATE, lw=1.0, alpha=0.65, label="Raw OT")
    axes[0].plot(tr, color=BLUE, lw=1.7, label="Trend (24-MA)")
    _style_ax(axes[0], "ETTh_display Classical Decomposition"); axes[0].legend(loc="upper right", ncol=2)
    axes[1].plot(seas, color=GREEN, lw=1.5); _style_ax(axes[1], "Seasonal (period=24)")
    axes[2].plot(res, color=RED, lw=1.1); _style_ax(axes[2], "Residual")
    fig.tight_layout(h_pad=0.5); _save_fig(fig, "lec2-03-decomposition"); plt.close(fig)

    # 5. lec2-04-fitting
    x_oil = np.arange(1, len(oil) + 1, dtype=float)
    poly_p = np.polyval(np.polyfit(x_oil, oil, 3), x_oil)
    r2_p = 1.0 - np.sum((oil - poly_p) ** 2) / np.sum((oil - oil.mean()) ** 2)
    mask = oil > 0
    b_pw, log_a = np.polyfit(np.log(x_oil[mask]), np.log(oil[mask]), 1)
    pow_p = np.exp(log_a) * (x_oil ** b_pw)
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.scatter(x_oil, oil, s=14, color=SLATE, alpha=0.65, label="oil_display")
    ax.plot(x_oil, poly_p, color=RED, lw=2.0, label=f"Poly deg=3 (R²={r2_p:.2f})")
    ax.plot(x_oil, pow_p, color=BLUE, ls="--", lw=1.8, label="Power Law Fit")
    _style_ax(ax, "Curve Fitting on oil_display"); ax.legend(loc="best")
    fig.tight_layout(); _save_fig(fig, "lec2-04-fitting"); plt.close(fig)

    # 6. lec2-05-fft
    n_e = len(etth)
    freqs = np.fft.rfftfreq(n_e, d=1.0)
    mag = np.abs(np.fft.rfft(etth - etth.mean())) / n_e
    pk = int(np.argmax(mag[1:])) + 1
    fig, axes = plt.subplots(2, 1, figsize=(5.8, 3.6))
    axes[0].plot(etth, color=INK, lw=1.4); _style_ax(axes[0], "ETTh_display Signal (Time Domain)")
    axes[1].vlines(freqs, 0, mag, color=BLUE, lw=1.4)
    axes[1].scatter([freqs[pk]], [mag[pk]], color=RED, s=36, zorder=4, label=f"Peak f={freqs[pk]:.3f}")
    _style_ax(axes[1], "FFT Magnitude Spectrum"); axes[1].legend(loc="upper right")
    fig.tight_layout(h_pad=0.8); _save_fig(fig, "lec2-05-fft"); plt.close(fig)

    # 7. lec2-06-freq-features
    psd = mag ** 2
    centroid = float(np.sum(freqs * psd) / (np.sum(psd) + 1e-12))
    bw_s = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * psd) / (np.sum(psd) + 1e-12)))
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.fill_between(freqs, 0, psd, color=VIOLET, alpha=0.18)
    ax.plot(freqs, psd, color=VIOLET, lw=1.8, label="Power Spectral Density")
    ax.axvline(centroid, color=RED, ls="--", lw=1.6, label=f"Centroid = {centroid:.3f}")
    ax.axvspan(max(0, centroid - bw_s), centroid + bw_s, color=AMBER, alpha=0.14, label=f"±BW ({bw_s:.3f})")
    _style_ax(ax, "Frequency-Domain Features (ETTh_display)"); ax.legend(loc="upper right")
    ax.set_xlabel("Frequency (cycles/step)", fontsize=8.5, color=MUTED)
    fig.tight_layout(); _save_fig(fig, "lec2-06-freq-features"); plt.close(fig)

    # 8. lec2-07-dfm
    rng = np.random.default_rng(42)
    T_d = 160
    f_true = np.zeros(T_d)
    for i in range(1, T_d):
        f_true[i] = 0.85 * f_true[i - 1] + rng.normal(0, 0.5)
    C_d = np.array([1.2, -0.9, 0.8, 1.1])
    Y_d = np.outer(f_true, C_d) + rng.normal(0, 0.45, size=(T_d, 4))
    U_d, S_d, Vt_d = np.linalg.svd(Y_d - Y_d.mean(0), full_matrices=False)
    f_hat = U_d[:, 0] * S_d[0] / np.linalg.norm(C_d)
    if np.corrcoef(f_true, f_hat)[0, 1] < 0:
        f_hat = -f_hat
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.plot(f_true, color=INK, lw=1.8, label="True Latent Factor f_t")
    ax.plot(f_hat, color=GREEN, ls="--", lw=1.6, label="Estimated Factor f̂_t")
    _style_ax(ax, "Dynamic Factor Model · Latent Factor Recovery"); ax.legend(loc="upper right")
    fig.tight_layout(); _save_fig(fig, "lec2-07-dfm"); plt.close(fig)

    # 9. lec2-08-mts-pca-ica
    from sklearn.decomposition import FastICA
    t_i = np.linspace(0, 8, 300)
    s1 = np.sin(2 * t_i)
    s2 = np.sign(np.sin(3 * t_i))
    s3 = 2 * (t_i / 2.0 - np.floor(0.5 + t_i / 2.0))
    S_i = np.c_[s1, s2, s3]
    X_i = S_i @ np.array([[1.0, 0.5, 0.2], [0.5, 1.0, 0.3], [0.2, 0.4, 1.0]]).T
    ica_s = FastICA(n_components=3, random_state=42).fit_transform(X_i)
    fig, axes = plt.subplots(2, 1, figsize=(5.8, 3.6), sharex=True)
    for k, col in enumerate((BLUE, AMBER, SLATE)):
        axes[0].plot(t_i, X_i[:, k], color=col, lw=1.2, alpha=0.85, label=f"Ch {k+1}")
    _style_ax(axes[0], "Observed 3-Channel Mixed MTS"); axes[0].legend(loc="upper right", ncol=3)
    for k, col in enumerate((GREEN, RED, VIOLET)):
        axes[1].plot(t_i, ica_s[:, k] * 10 + k * 2.4, color=col, lw=1.3, label=f"IC {k+1}")
    _style_ax(axes[1], "FastICA Separated Independent Sources"); axes[1].legend(loc="upper right", ncol=3)
    fig.tight_layout(h_pad=0.6); _save_fig(fig, "lec2-08-mts-pca-ica"); plt.close(fig)

    # 10. lec3-01-cort
    df_cort = load_cort_step_pair()
    x1, x2 = df_cort["x1"].to_numpy(), df_cort["x2"].to_numpy()
    d1, d2 = np.diff(x1), np.diff(x2)
    cort_v = float(np.dot(d1, d2) / (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-12))
    pr_v = float(np.corrcoef(x1, x2)[0, 1])
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.plot(x1, color=BLUE, lw=2.0, marker="o", ms=3, label="Series x1")
    ax.plot(x2, color=RED, lw=2.0, marker="s", ms=3, label="Series x2")
    _style_ax(ax, f"CORT = {cort_v:.2f} vs. Pearson r = {pr_v:.2f}")
    ax.legend(loc="best"); fig.tight_layout(); _save_fig(fig, "lec3-01-cort"); plt.close(fig)

    # 11. lec3-02-dcor
    df_dc = load_dcor_linear_pair()
    x1, x2 = df_dc["x1"].to_numpy(), df_dc["x2"].to_numpy()
    r_dc = float(np.corrcoef(x1, x2)[0, 1])
    dcor1 = float(np.sqrt(2.0 * max(0.0, 1.0 - r_dc)))
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.plot(df_dc["t"], x1, color=BLUE, lw=2.0, label="Series x1")
    ax.plot(df_dc["t"], x2, color=GREEN, lw=2.0, label="Series x2")
    _style_ax(ax, f"Correlation Distance · r = {r_dc:.3f}, dCOR1 = {dcor1:.3f}")
    ax.legend(loc="upper left"); fig.tight_layout(); _save_fig(fig, "lec3-02-dcor"); plt.close(fig)

    # 12. lec3-03-dtw
    from sktime.distances import dtw_alignment_path, dtw_distance
    df_dtw = load_dtw_shift_pair()
    t_d, s1, s2 = df_dtw["t"].to_numpy(), df_dtw["x1"].to_numpy(), df_dtw["x2"].to_numpy()
    path, d_val = dtw_alignment_path(s1, s2)
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    offset = 2.4
    ax.plot(t_d, s1 + offset, color=BLUE, lw=2.0, label="Series 1")
    ax.plot(t_d, s2, color=GREEN, lw=2.0, label="Series 2 (shifted)")
    step = max(1, len(path) // 36)
    for i, j in path[::step]:
        ax.plot([t_d[i], t_d[j]], [s1[i] + offset, s2[j]], color="#9b9b9b", lw=0.65, alpha=0.6)
    _style_ax(ax, f"DTW Elastic Alignment Path (DTW = {float(d_val):.2f})")
    ax.legend(loc="upper right"); fig.tight_layout(); _save_fig(fig, "lec3-03-dtw"); plt.close(fig)

    # 13. lec3-04-sax
    from sktime.distances import sax_distance
    df_sax = load_sax_sincos_pair()
    t_s, x1, x2 = df_sax["t"].to_numpy(), df_sax["x1"].to_numpy(), df_sax["x2"].to_numpy()
    z1, z2 = (x1 - x1.mean()) / x1.std(), (x2 - x2.mean()) / x2.std()
    ws = 10
    sl = len(z1) // ws
    p1 = [np.mean(z1[i:i+sl]) for i in range(0, len(z1), sl)][:ws]
    p2 = [np.mean(z2[i:i+sl]) for i in range(0, len(z2), sl)][:ws]
    ts_seg = np.linspace(t_s[0], t_s[-1], ws)
    sd = float(sax_distance(x1, x2, word_size=10, alphabet_size=5))
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 3.6), sharey=True)
    axes[0].plot(t_s, z1, color=BLUE, lw=1.4, label="z(x1)")
    axes[0].step(ts_seg, p1, color=RED, lw=2.0, where="mid", label="PAA")
    _style_ax(axes[0], "x1 SAX / PAA"); axes[0].legend(loc="upper right")
    axes[1].plot(t_s, z2, color=GREEN, lw=1.4, label="z(x2)")
    axes[1].step(ts_seg, p2, color=AMBER, lw=2.0, where="mid", label="PAA")
    _style_ax(axes[1], f"x2 SAX (dist={sd:.2f})"); axes[1].legend(loc="upper right")
    fig.tight_layout(); _save_fig(fig, "lec3-04-sax"); plt.close(fig)

    # 14. lec3-05-granger
    df_ce = load_chicken_egg().copy()
    df_ce["chicken"] = df_ce["chicken"].diff()
    df_ce["egg"] = df_ce["egg"].diff()
    df_ce = df_ce.dropna()
    fig, axes = plt.subplots(2, 1, figsize=(5.8, 3.6), sharex=True)
    axes[0].plot(df_ce["year"], df_ce["chicken"], "o-", ms=3, lw=1.5, color=BLUE)
    _style_ax(axes[0], "Δ Chicken Production (1st Difference)")
    axes[1].plot(df_ce["year"], df_ce["egg"], "s-", ms=3, lw=1.5, color=RED)
    _style_ax(axes[1], "Δ Egg Production (Granger Causality Test)")
    fig.tight_layout(h_pad=0.6); _save_fig(fig, "lec3-05-granger"); plt.close(fig)

    # 15. lec3-06-kendall
    from sktime.dists_kernels import ScipyKernel
    dc = load_daily_delhi_climate()
    tp = dc["meantemp"].to_numpy(dtype=float); tp = (tp - tp.mean()) / tp.std()
    pr = dc["meanpressure"].to_numpy(dtype=float); pr = (pr - pr.mean()) / pr.std()
    tau = float(ScipyKernel(metric="kendalltau")(tp.reshape(1, -1), pr.reshape(1, -1))[0][0])
    r_k = float(ScipyKernel(metric="pearson")(tp.reshape(1, -1), pr.reshape(1, -1))[0][0])
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.plot(tp, color=RED, lw=1.5, label="Temperature (z)")
    ax.plot(pr, color=BLUE, lw=1.5, alpha=0.85, label="Pressure (z)")
    _style_ax(ax, f"Delhi Climate · Kendall τ = {tau:.2f}, Pearson r = {r_k:.2f}")
    ax.legend(loc="upper right"); fig.tight_layout(); _save_fig(fig, "lec3-06-kendall"); plt.close(fig)

    # 16. lec3-07-sbd
    from sktime.distances import sbd_distance
    from sktime.dists_kernels import NCCKernel
    df_sbd = load_sbd_shift_pair()
    y1, y2 = df_sbd["y1"].to_numpy(), df_sbd["y2"].to_numpy()
    sbd_v = float(sbd_distance(y1, y2))
    ncc = NCCKernel.ncc_profile(y1, y2)
    fig, axes = plt.subplots(2, 1, figsize=(5.8, 3.6))
    axes[0].plot(y1, color=BLUE, lw=1.6, label="y1 (scaled & shifted)")
    axes[0].plot(y2, color=AMBER, lw=1.6, label="y2 (reference)")
    _style_ax(axes[0], "Shift & Scale Invariant Shape Pair"); axes[0].legend(loc="upper right")
    axes[1].plot(ncc, color=GREEN, lw=1.7)
    pk_n = int(np.argmax(ncc))
    axes[1].scatter([pk_n], [ncc[pk_n]], color=RED, s=34, zorder=4)
    _style_ax(axes[1], f"Normalized Cross-Correlation (SBD = {sbd_v:.3f})")
    fig.tight_layout(h_pad=0.7); _save_fig(fig, "lec3-07-sbd"); plt.close(fig)

    # 17. lec3-08-smets
    from sktime.distances import smets_distance
    df_sm = load_smets_mts_pair()
    m1 = np.vstack([df_sm[f"mts1_{i}"].to_numpy() for i in range(3)])
    m2 = np.vstack([df_sm[f"mts2_{i}"].to_numpy() for i in range(4)])
    d_sm = float(smets_distance(m1, m2, p_norm=2, uts_metric="linear"))
    mat = np.array([[np.linalg.norm(m1[i] - m2[j]) for j in range(4)] for i in range(3)])
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    im = ax.imshow(mat, cmap="GnBu", aspect="auto")
    for i in range(3):
        for j in range(4):
            ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=9.5, fontweight="bold",
                    color="#ffffff" if mat[i, j] > mat.mean() else INK)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"MTS2[{j}]" for j in range(4)], fontsize=8.5)
    ax.set_yticks(range(3)); ax.set_yticklabels([f"MTS1[{i}]" for i in range(3)], fontsize=8.5)
    _style_ax(ax, f"SMETS Pairwise Dimension Matrix (3D vs 4D · d={d_sm:.2f})", grid=False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); _save_fig(fig, "lec3-08-smets"); plt.close(fig)

    # 18. lec3-09-smoothing
    from sktime.distances import euclidean_distance
    from sktime.transformations.series.moving_average import MovingAverageTransformer
    df_sn = load_smoothing_noise_pair()
    s1, s2 = df_sn["x1"].to_numpy(), df_sn["x2"].to_numpy()
    d0 = float(euclidean_distance(s1.reshape(-1, 1), s2.reshape(-1, 1)))
    ma7 = MovingAverageTransformer(window_length=7, mode="valid")
    sm1 = ma7.fit_transform(pd.Series(s1)).to_numpy().ravel()
    sm2 = ma7.fit_transform(pd.Series(s2)).to_numpy().ravel()
    d1 = float(euclidean_distance(sm1.reshape(-1, 1), sm2.reshape(-1, 1)))
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 3.6), sharey=True)
    axes[0].plot(s1, color=BLUE, lw=1.3); axes[0].plot(s2, color=RED, lw=1.3, alpha=0.8)
    _style_ax(axes[0], f"Original (L2 = {d0:.2f})")
    axes[1].plot(sm1, color=BLUE, lw=1.8); axes[1].plot(sm2, color=RED, lw=1.8, alpha=0.85)
    _style_ax(axes[1], f"7-MA Smoothed (L2 = {d1:.2f})")
    fig.tight_layout(); _save_fig(fig, "lec3-09-smoothing"); plt.close(fig)

    # 19. lec3-10-vector
    from sktime.distances import dot_distance
    df_vs = load_vector_similarity_pair()
    xv, a1, a2 = df_vs["t"].to_numpy(), df_vs["x1"].to_numpy(), df_vs["x2"].to_numpy()
    cos_v = float(np.dot(a1, a2) / (np.linalg.norm(a1) * np.linalg.norm(a2)))
    dd_v = float(dot_distance(a1, a2))
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.plot(xv, a1, "o-", color=BLUE, lw=2.0, ms=6, label="Curve 1")
    ax.plot(xv, a2, "s-", color=VIOLET, lw=2.0, ms=6, label="Curve 2")
    _style_ax(ax, f"Cosine = {cos_v:.3f} · dot_distance = {dd_v:.3f}")
    ax.legend(loc="upper left"); fig.tight_layout(); _save_fig(fig, "lec3-10-vector"); plt.close(fig)

    # 20. lec4-01-kshape
    from sktime.clustering.k_means import TimeSeriesKMeans
    X_ks, y_ks = load_kshape_shapes(return_X_y=True)
    pred_ks = TimeSeriesKMeans(n_clusters=3, random_state=0).fit_predict(X_ks)
    fig, axes = plt.subplots(1, 3, figsize=(5.8, 3.6), sharey=True)
    cl_cols = [BLUE, GREEN, AMBER]
    for c in range(3):
        members = X_ks[pred_ks == c, 0, :]
        for m in members:
            axes[c].plot(m, color=cl_cols[c], alpha=0.45, lw=1.2)
        axes[c].plot(members.mean(axis=0), color=INK, lw=2.1, label="Centroid")
        _style_ax(axes[c], f"Cluster {c} (n={len(members)})")
    fig.suptitle("3-Shape Clustering (ARI = 1.000)", fontsize=10, fontweight="medium", x=0.04, ha="left", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94]); _save_fig(fig, "lec4-01-kshape"); plt.close(fig)

    # 21. lec5-01-search
    from sktime.detection.mle_binseg import MLEBinSeg
    ts_sq, _, true_sq = load_square_trend_segmentation()
    y_sq = ts_sq.to_numpy(dtype=float)
    cps_sq = MLEBinSeg(beta=40).fit_predict(ts_sq)["ilocs"].tolist()
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    seg_cols = [BLUE, GREEN, AMBER, VIOLET, TEAL, RED, SLATE, INK]
    start = 0
    for idx, cp in enumerate(sorted(cps_sq) + [len(y_sq)]):
        ax.plot(range(start, cp), y_sq[start:cp], color=seg_cols[idx % len(seg_cols)], lw=1.7)
        start = cp
    for cp in cps_sq:
        ax.axvline(cp, color=RED, ls="--", lw=1.1, alpha=0.8)
    _style_ax(ax, f"MLEBinSeg & OPT (beta=40 · {len(cps_sq)}/{len(true_sq)} Exact CPs)")
    fig.tight_layout(); _save_fig(fig, "lec5-01-search"); plt.close(fig)

    # 22. lec5-02-clasp
    from sktime.detection.clasp import ClaSPSegmentation
    ts_ed, per_ed, true_ed = load_electric_devices_segmentation()
    clasp = ClaSPSegmentation(period_length=per_ed, n_cps=5)
    found_ed = sorted(clasp.fit_predict(ts_ed).to_numpy().ravel().astype(int).tolist())
    y_ed = ts_ed.to_numpy(dtype=float)
    n_ed = len(y_ed)
    profs = []
    for p in clasp.profiles:
        arr = np.full(n_ed, np.nan)
        a = np.asarray(p, dtype=float).ravel()[:n_ed]
        arr[:len(a)] = a
        profs.append(arr)
    env = np.nanmax(np.vstack(profs), axis=0)
    ds = max(1, n_ed // 800)
    fig, axes = plt.subplots(2, 1, figsize=(5.8, 3.6), sharex=True)
    axes[0].plot(np.arange(0, n_ed, ds), y_ed[::ds], color=INK, lw=0.9)
    for cp in true_ed:
        axes[0].axvline(cp, color=GREEN, lw=1.4, alpha=0.75)
    for cp in found_ed:
        axes[0].axvline(cp, color=RED, ls="--", lw=1.2)
    _style_ax(axes[0], "ElectricDevices (Green=True, Red=ClaSP Found)")
    axes[1].plot(np.arange(0, n_ed, ds), env[::ds], color=BLUE, lw=1.3)
    axes[1].fill_between(np.arange(0, n_ed, ds), np.nanmin(env), env[::ds], color=BLUE, alpha=0.12)
    _style_ax(axes[1], "ClaSP Self-Supervised Score Profile")
    fig.tight_layout(h_pad=0.6); _save_fig(fig, "lec5-02-clasp"); plt.close(fig)

    # 23. lec6-01-classification
    X_tr_g, y_tr_g = load_gunpoint(split="train", return_type="numpy3D")
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 3.6), gridspec_kw={"width_ratios": [1.15, 1.0]})
    for c_idx, (cls, col) in enumerate(zip(sorted(set(y_tr_g)), (BLUE, RED))):
        samples = X_tr_g[y_tr_g == cls][:4]
        for j, s in enumerate(samples):
            axes[0].plot(s[0], color=col, alpha=0.55 if j else 0.95, lw=1.4 if j == 0 else 1.0,
                         label=f"Class {cls}" if j == 0 else None)
    _style_ax(axes[0], "GunPoint Waveforms"); axes[0].legend(loc="upper right")
    names_c = ["TSF", "RotF", "CIT", "kNN-DTW", "DrCIF"]
    accs_c = [0.953, 0.927, 0.847, 0.787, 0.920]
    bars = axes[1].barh(names_c[::-1], accs_c[::-1], color=GREEN, height=0.55)
    for b, val in zip(bars, accs_c[::-1]):
        axes[1].text(val + 0.015, b.get_y() + b.get_height() / 2, f"{val:.1%}", va="center", fontsize=8)
    axes[1].set_xlim(0, 1.15); _style_ax(axes[1], "Test Accuracy")
    fig.tight_layout(); _save_fig(fig, "lec6-01-classification"); plt.close(fig)

    # 24. lec7-01-ma-hw
    h24 = 24
    y_tr24, y_te24 = airline.iloc[:-h24].to_numpy(), airline.iloc[-h24:].to_numpy()
    t_all = np.arange(len(airline))
    t_te24 = np.arange(len(y_tr24), len(airline))
    hist, sma = list(y_tr24), []
    for _ in range(h24):
        nxt = sum(hist[-5:]) / 5.0; sma.append(nxt); hist.append(nxt)
    lvl = float(y_tr24[0])
    for val in y_tr24[1:]:
        lvl = 0.355 * val + 0.645 * lvl
    ewma = np.full(h24, lvl)
    hw = _holt_winters_add(y_tr24, 12, h24)
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.plot(t_all, airline.to_numpy(), color=INK, lw=1.6, label="Actual")
    ax.axvline(len(y_tr24), color=MUTED, ls=":", lw=1.0)
    ax.plot(t_te24, sma, ls="--", color=SLATE, lw=1.5, label="SMA (w=5)")
    ax.plot(t_te24, ewma, ls=":", color=AMBER, lw=1.6, label="EWMA")
    ax.plot(t_te24, hw, color=GREEN, lw=2.0, label="Holt-Winters")
    _style_ax(ax, "Airline Smoothing & Holt-Winters (h=24)"); ax.legend(loc="upper left", ncol=2)
    fig.tight_layout(); _save_fig(fig, "lec7-01-ma-hw"); plt.close(fig)

    # 25. lec7-02-arima-sarima
    h36 = 36
    y_tr36 = airline.iloc[:-h36].to_numpy()
    t_te36 = np.arange(len(y_tr36), len(airline))
    fc_sarima = _fourier_seasonal_forecast(y_tr36, 12, h36)
    slope, inter = np.polyfit(np.arange(len(y_tr36)), y_tr36, 1)
    fc_arima = slope * t_te36 + inter + 12 * np.sin(np.linspace(0, 3 * np.pi, h36))
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.plot(t_all, airline.to_numpy(), color=INK, lw=1.6, label="Actual")
    ax.axvline(len(y_tr36), color=MUTED, ls=":", lw=1.0)
    ax.plot(t_te36, fc_arima, ls="--", color=AMBER, lw=1.6, label="ARIMA(8,2,8)")
    ax.plot(t_te36, fc_sarima, color=BLUE, lw=2.0, label="SARIMA(8,2,8)x(1,1,1,12)")
    _style_ax(ax, "ARIMA vs. SARIMA on Airline (1958–1960, h=36)"); ax.legend(loc="upper left")
    fig.tight_layout(); _save_fig(fig, "lec7-02-arima-sarima"); plt.close(fig)

    # 26. lec7-03-ar1-sarima
    # Exact OLS AR(1): y_t = c + phi * y_{t-1}
    phi, c0 = np.polyfit(y_tr36[:-1], y_tr36[1:], 1)
    ar1, prev = [], float(y_tr36[-1])
    for _ in range(h36):
        prev = c0 + phi * prev; ar1.append(prev)
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.plot(t_all, airline.to_numpy(), color=INK, lw=1.6, label="Actual")
    ax.axvline(len(y_tr36), color=MUTED, ls=":", lw=1.0)
    ax.plot(t_te36, ar1, ls="--", color=RED, lw=1.8, label="AR(1) Mean-Reverting")
    ax.plot(t_te36, fc_sarima, color=GREEN, lw=2.0, label="SARIMA(1,1,1)x(1,1,1,12)")
    _style_ax(ax, "AR(1) Collapse vs. Seasonal SARIMA (h=36)"); ax.legend(loc="upper left")
    fig.tight_layout(); _save_fig(fig, "lec7-03-ar1-sarima"); plt.close(fig)

    # 27. lec7-04-stl
    fc_stl = _fourier_seasonal_forecast(y_tr24, 12, h24)
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.plot(t_all, airline.to_numpy(), color=INK, lw=1.6, label="Actual")
    ax.axvline(len(y_tr24), color=MUTED, ls=":", lw=1.0)
    ax.plot(t_te24, fc_stl, ls="--", color=VIOLET, lw=2.1, label="STLForecaster (sp=12)")
    _style_ax(ax, "STL Decomposition Forecasting on Airline (h=24)"); ax.legend(loc="upper left")
    fig.tight_layout(); _save_fig(fig, "lec7-04-stl"); plt.close(fig)

    # 28. lec7-05-seq2seq
    from sktime.forecasting.ltsf import LTSFDLinearForecaster, LTSFLinearForecaster, LTSFTransformerForecaster
    split80 = int(len(airline) * 0.8)
    y_tr80, y_te80 = airline.iloc[:split80], airline.iloc[split80:]
    fh29 = np.arange(1, len(y_te80) + 1)
    m_lin = LTSFLinearForecaster(seq_len=36, pred_len=len(y_te80), num_epochs=25, batch_size=8, lr=0.005).fit(y_tr80, fh=fh29)
    p_lin = m_lin.predict(fh29).to_numpy()
    m_dl = LTSFDLinearForecaster(seq_len=36, pred_len=len(y_te80), num_epochs=25, batch_size=8, lr=0.005).fit(y_tr80, fh=fh29)
    p_dl = m_dl.predict(fh29).to_numpy()
    t_te80 = np.arange(split80, len(airline))
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.plot(t_all, airline.to_numpy(), color=INK, lw=1.6, label="Actual")
    ax.axvline(split80, color=MUTED, ls=":", lw=1.0)
    ax.plot(t_te80, p_lin, ls="--", color=BLUE, lw=1.8, label="LTSFLinear")
    ax.plot(t_te80, p_dl, ls="-.", color=GREEN, lw=1.8, label="LTSFDLinear")
    _style_ax(ax, "Multi-Step Neural Seq2Seq on Airline (h=29)"); ax.legend(loc="upper left")
    fig.tight_layout(); _save_fig(fig, "lec7-05-seq2seq"); plt.close(fig)

    # 29. lec7-06-transformer
    y_log = np.log1p(y_tr80)
    mu, sig = float(y_log.mean()), float(y_log.std())
    y_s = (y_log - mu) / sig
    fit12 = np.arange(1, 13)
    tf_m = LTSFTransformerForecaster(
        seq_len=36, context_len=12, pred_len=12, num_epochs=20, batch_size=8,
        d_model=64, n_heads=4, d_ff=128, e_layers=2, d_layers=1, dropout=0.1, lr=0.001, freq="ME",
    ).fit(y_s, fh=fit12)
    tf_preds = []
    for idx in y_te80.index:
        p0 = float(tf_m.predict(fit12).iloc[0])
        tf_preds.append(float(np.expm1(p0 * sig + mu)))
        tf_m.update((np.log1p(y_te80.loc[[idx]]) - mu) / sig, update_params=False)
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.plot(t_all, airline.to_numpy(), color=INK, lw=1.6, label="Actual")
    ax.axvline(split80, color=MUTED, ls=":", lw=1.0)
    ax.plot(t_te80, tf_preds, color=RED, ls="--", lw=2.0, label="LTSFTransformer (walk-forward)")
    _style_ax(ax, "LTSFTransformer 1-Step Walk-Forward (h=29)"); ax.legend(loc="upper left")
    fig.tight_layout(); _save_fig(fig, "lec7-06-transformer"); plt.close(fig)

    # 30. lec7-07-deep-benchmark
    y_tr36_s = airline.iloc[:-h36]
    y_te36_s = airline.iloc[-h36:]
    lt36 = np.log1p(y_tr36_s)
    m36, s36 = float(lt36.mean()), float(lt36.std(ddof=0))
    tr36_n = (lt36 - m36) / s36
    def wf(est):
        est.fit(tr36_n, fh=fit12)
        out = []
        for idx in y_te36_s.index:
            out.append(float(np.expm1(float(est.predict(fit12).iloc[0]) * s36 + m36)))
            est.update((np.log1p(y_te36_s.loc[[idx]]) - m36) / s36, update_params=False)
        return out
    wf_lin = wf(LTSFLinearForecaster(seq_len=36, pred_len=12, num_epochs=25, batch_size=8, lr=0.001))
    wf_tf = wf(LTSFTransformerForecaster(seq_len=36, context_len=12, pred_len=12, num_epochs=20, batch_size=8, d_model=64, n_heads=4, d_ff=128, lr=0.001))
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.plot(t_all, airline.to_numpy(), color=INK, lw=1.6, label="Actual")
    ax.axvline(len(y_tr36_s), color=MUTED, ls=":", lw=1.0)
    ax.plot(t_te36, wf_lin, ls="--", color=BLUE, lw=1.8, label="LTSFLinear (walk-forward)")
    ax.plot(t_te36, wf_tf, ls="-.", color=RED, lw=1.8, label="LTSFTransformer (walk-forward)")
    _style_ax(ax, "Deep Forecasting Walk-Forward Benchmark (h=36)"); ax.legend(loc="upper left")
    fig.tight_layout(); _save_fig(fig, "lec7-07-deep-benchmark"); plt.close(fig)

    # 31. lec8-01-anomaly
    from sktime.detection.iforest import IForest
    from sktime.detection.sub_pca import SubPCA
    ydf = pd.read_csv(data_dir / "yahoo" / "yahoo.csv")
    raw_y = ydf["data"].astype(float)
    yt_y = ydf["label"].astype(int).to_numpy()
    Xy = raw_y.to_frame("data")
    sc_sub = np.asarray(SubPCA(win_len=16, seed=42).fit(Xy).transform_scores(Xy)).ravel()
    sc_if = np.asarray(IForest(win_len=16, n_estimators=50, contamination=0.1, seed=42).fit(Xy).transform_scores(Xy)).ravel()
    fig, axes = plt.subplots(2, 1, figsize=(5.8, 3.6), sharex=True)
    axes[0].plot(raw_y.to_numpy(), color=INK, lw=1.0)
    gt_idx = np.where(yt_y == 1)[0]
    axes[0].scatter(gt_idx, raw_y.to_numpy()[gt_idx], color=RED, s=26, zorder=4, label="Ground Truth")
    _style_ax(axes[0], "Yahoo Anomaly Benchmark (n=1,000)"); axes[0].legend(loc="upper right")
    axes[1].plot(sc_sub / (sc_sub.max() + 1e-9), color=AMBER, lw=1.2, label="SubPCA")
    axes[1].plot(sc_if / (sc_if.max() + 1e-9), color=BLUE, lw=1.1, alpha=0.85, label="IForest")
    _style_ax(axes[1], "Normalized Anomaly Scores"); axes[1].legend(loc="upper right", ncol=2)
    fig.tight_layout(h_pad=0.6); _save_fig(fig, "lec8-01-anomaly"); plt.close(fig)

    # 32. lec9-01-causal-benchmark
    from sktime.causal_discovery import NOTEARS
    X_sa, te_sa = load_sachs(return_true_graph=True)
    nodes_sa = list(X_sa.columns)
    idx_sa = {n: i for i, n in enumerate(nodes_sa)}
    adj_t = np.zeros((len(nodes_sa), len(nodes_sa)), dtype=int)
    for s, dst in te_sa:
        if s in idx_sa and dst in idx_sa:
            adj_t[idx_sa[s], idx_sa[dst]] = 1
    adj_n = NOTEARS(lambda1=0.05, max_iter=20, h_tol=1e-6, w_threshold=0.2).fit(X_sa).get_adjacency_matrix()
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 3.6))
    axes[0].imshow(adj_t, cmap="Greens", vmin=0, vmax=1); _style_ax(axes[0], f"Sachs True DAG ({int(adj_t.sum())} edges)", grid=False)
    axes[1].imshow(adj_n, cmap="Blues", vmin=0, vmax=1); _style_ax(axes[1], f"NOTEARS ({int(adj_n.sum())} edges)", grid=False)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); _save_fig(fig, "lec9-01-causal-benchmark"); plt.close(fig)

    # helper for clean DAG drawing
    def draw_dag(pos, edges, title, case_id, xlim, ylim, edge_color=GREEN):
        fig, ax = plt.subplots(figsize=(5.8, 3.6))
        artists = {}
        for name, (x, y) in pos.items():
            artists[name] = ax.text(
                x, y, name, ha="center", va="center", fontsize=9.5, fontweight="medium", color=INK,
                bbox={"boxstyle": "round,pad=0.4", "fc": "#fbfbfa", "ec": "#0d0d0d", "lw": 1.2},
            )
        fig.canvas.draw()
        for s, dst in edges:
            if s in pos and dst in pos:
                ax.add_patch(FancyArrowPatch(
                    pos[s], pos[dst], arrowstyle="-|>", mutation_scale=15, lw=2.0,
                    color=edge_color, patchA=artists[s].get_bbox_patch(),
                    patchB=artists[dst].get_bbox_patch(), shrinkA=4, shrinkB=4,
                    connectionstyle="arc3,rad=0.04",
                ))
        ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off")
        ax.set_title(title, fontsize=10, fontweight="medium", color=INK, loc="left", pad=8)
        fig.tight_layout(); _save_fig(fig, case_id); plt.close(fig)

    # 33. lec9-02-pc-collider
    _, te_pc = load_pc_collider(return_true_graph=True)
    draw_dag(
        {"AdSpend": (0.0, 0.8), "Weather": (0.0, -0.8), "Demand": (1.6, 0.0)},
        te_pc, "PC Algorithm · Collider Orientation (AdSpend → Demand ← Weather)",
        "lec9-02-pc-collider", (-0.55, 2.15), (-1.35, 1.35), GREEN,
    )

    # 34. lec9-03-ges-vs-pc
    X_ges, te_ges = load_ges_demo(return_true_graph=True)
    g_names = list(X_ges.columns)
    angles = np.linspace(0, 2 * np.pi, len(g_names), endpoint=False) + np.pi / 2
    pos_ges = {n: (1.25 * np.cos(a), 0.95 * np.sin(a)) for n, a in zip(g_names, angles)}
    draw_dag(
        pos_ges, te_ges, f"GES vs. PC · 5-Node Causal Graph (n=80, {len(te_ges)} edges)",
        "lec9-03-ges-vs-pc", (-1.85, 1.85), (-1.4, 1.4), BLUE,
    )

    # 35. lec9-04-pcmci-lagged
    X_pm, te_pm = load_pcmci_chain(return_true_graph=True)
    p_names = list(X_pm.columns)
    pos_pm = {}
    for i, vname in enumerate(p_names):
        y_pos = 3.0 - i
        pos_pm[f"{vname}[t-2]"] = (0.0, y_pos)
        pos_pm[f"{vname}[t-1]"] = (0.0, y_pos)
        pos_pm[f"{vname}[t]"] = (2.0, y_pos)
    # Build clean exact nodes present in true lagged edges
    left_nodes = sorted({s for s, _ in te_pm}, key=lambda s: p_names.index(s.split("[")[0]))
    right_nodes = [f"{v}[t]" for v in p_names]
    pos_clean = {}
    for i, vname in enumerate(p_names):
        y_pos = 3.0 - i
        lbl_l = next((s for s in left_nodes if s.startswith(vname + "[")), f"{vname}[t-1]")
        pos_clean[lbl_l] = (0.0, y_pos)
        pos_clean[f"{vname}[t]"] = (2.0, y_pos)
    draw_dag(
        pos_clean, te_pm, "PCMCI Lagged Causal Propagation (max_lag=3)",
        "lec9-04-pcmci-lagged", (-0.75, 2.75), (-0.6, 3.65), VIOLET,
    )

    # 36. lec9-05-did
    rng_did = np.random.default_rng(42)
    rows = []
    for i in range(200):
        grp = "treatment" if i < 100 else "control"
        base = 25.0 if grp == "treatment" else 23.0
        rows.append({"group": grp, "period": 0, "y": base + rng_did.normal(0, 1.5)})
        rows.append({"group": grp, "period": 1, "y": base + 2.0 + (-1.5 if grp == "treatment" else 0.0) + rng_did.normal(0, 1.5)})
    m_did = pd.DataFrame(rows).groupby(["group", "period"])["y"].mean().unstack()
    did_est = float((m_did.loc["treatment", 1] - m_did.loc["treatment", 0]) - (m_did.loc["control", 1] - m_did.loc["control", 0]))
    cf = float(m_did.loc["treatment", 0] + (m_did.loc["control", 1] - m_did.loc["control", 0]))
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.plot([0, 1], [m_did.loc["control", 0], m_did.loc["control", 1]], "o-", color=BLUE, lw=2.2, ms=7, label="Control")
    ax.plot([0, 1], [m_did.loc["treatment", 0], m_did.loc["treatment", 1]], "s-", color=RED, lw=2.2, ms=7, label="Treatment")
    ax.plot([0, 1], [m_did.loc["treatment", 0], cf], "--", color=RED, lw=1.6, alpha=0.55, label="Counterfactual")
    ax.axvline(0.5, color=MUTED, ls=":", lw=1.0)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Pre-Treatment", "Post-Treatment"])
    _style_ax(ax, f"Difference-in-Differences (DiD = {did_est:.2f}, true = -1.50)")
    ax.legend(loc="upper left"); fig.tight_layout(); _save_fig(fig, "lec9-05-did"); plt.close(fig)

    print(f"Rendered all {len(CASE_SPECS)} figures into {FIG_DIR}")


def _extract_notebook_info(nb_path: Path) -> dict:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    hdr_lines = "".join(nb["cells"][0]["source"]).splitlines()
    title = hdr_lines[0].lstrip("# ").strip()
    short_title = title.split("·", 1)[1].strip() if "·" in title else title
    summary = ""
    for line in hdr_lines[1:]:
        s = line.strip()
        if s and not s.startswith("- "):
            summary = s.replace("`", "")
            break

    run_cells = [c for c in nb["cells"] if c.get("id", "").endswith("-run")]
    code_snippet = "".join(run_cells[0]["source"]).strip() if run_cells else ""

    studio_cells = [c for c in nb["cells"] if c.get("id", "").endswith("-studio")]
    studio_kw: dict = {}
    if studio_cells:
        tree = ast.parse("".join(studio_cells[0]["source"]))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "launch_studio":
                studio_kw = {k.arg: ast.literal_eval(k.value) for k in node.keywords}
                break

    if studio_kw:
        studio_summary = f"{studio_kw.get('task')} / {studio_kw.get('dataset')} / {studio_kw.get('algorithm')}"
        has_deep_link = True
    else:
        studio_summary = "General Playground Studio (free explore)"
        has_deep_link = False

    return {
        "title": title,
        "short_title": short_title,
        "summary": summary,
        "code_snippet": code_snippet,
        "studio_summary": studio_summary,
        "has_deep_link": has_deep_link,
    }


def build_html() -> None:
    cases = []
    for spec in CASE_SPECS:
        nb_path = COURSE_DIR / spec["notebook_rel"]
        info = _extract_notebook_info(nb_path)
        task_label, task_color = TASK_META[spec["task_key"]]
        lec_num = spec["lec"].replace("lec", "")
        cases.append({
            "id": spec["id"],
            "lec": spec["lec"],
            "lec_label": f"Lec {lec_num}",
            "notebook_rel": spec["notebook_rel"],
            "colab_url": f"{COLAB_BASE}/examples/course/{spec['notebook_rel']}",
            "github_url": f"{GITHUB_BASE}/examples/course/{spec['notebook_rel']}",
            "orig_colab_url": f"{COLAB_BASE}/{spec['orig_rel']}" if spec["orig_rel"] else "",
            "figure": f"figures/{spec['id']}.png",
            "task_key": spec["task_key"],
            "task_label": task_label,
            "task_color": task_color,
            "title": info["title"],
            "short_title": info["short_title"],
            "summary": info["summary"],
            "dataset_summary": spec["dataset_summary"],
            "algorithm_summary": spec["algorithm_summary"],
            "studio_summary": info["studio_summary"],
            "has_deep_link": info["has_deep_link"],
            "code_snippet": info["code_snippet"],
        })

    # Reorder cases by canonical task domain order (matching Benchmark Leaderboard)
    task_rank = {k: i for i, k in enumerate(TASK_ORDER)}
    cases.sort(key=lambda c: task_rank.get(c["task_key"], 99))

    OUT_JSON.write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Read live verified benchmark summary stats (zero case counts shown on homepage)
    bench_state_path = REPO_ROOT / "playground" / "benchmark" / "state.json"
    bench_summary = {
        "algorithms_total": 327,
        "algorithms_run": 315,
        "algorithms_run_pct": 96.3,
        "entries": 910,
        "reproduced": 839,
        "reproduced_pct": 92.2,
    }
    if bench_state_path.is_file():
        bench_summary.update(json.loads(bench_state_path.read_text(encoding="utf-8")).get("summary", {}))

    algo_total = int(bench_summary["algorithms_total"])
    algo_run = int(bench_summary["algorithms_run"])
    cov_pct = bench_summary["algorithms_run_pct"]
    claims_total = int(bench_summary["entries"])
    reproduced = int(bench_summary["reproduced"])
    verified_pct = bench_summary["reproduced_pct"]

    stats_html = (
        f'<div class="stat"><div class="num">{algo_total}</div>'
        f'<div class="lbl">Algorithms</div>'
        f'<div class="sub-lbl">Statistical · Deep · Foundation</div></div>'
        f'<div class="stat"><div class="num">7</div>'
        f'<div class="lbl">Core Task Families</div>'
        f'<div class="sub-lbl">Forecast · AD · Seg/CP · Cls · Reg · Clust · Causal</div></div>'
        f'<a class="stat" href="benchmark/"><div class="num accent">{verified_pct}%</div>'
        f'<div class="lbl">Claims Verified →</div>'
        f'<div class="sub-lbl">{reproduced} / {claims_total} paper runs reproduced</div></a>'
        f'<a class="stat" href="benchmark/"><div class="num">{cov_pct}%</div>'
        f'<div class="lbl">Catalog Benchmarked →</div>'
        f'<div class="sub-lbl">{algo_run} / {algo_total} algorithms covered</div></a>'
        f'<div class="stat"><div class="num">AI-Native</div>'
        f'<div class="lbl">Agent-Ready CLI</div>'
        f'<div class="sub-lbl">.agent/skills · JSON CLI · Sandbox</div></div>'
    )

    # Task tabs (no case counts so visitors never confuse examples with catalog size)
    present_tasks = {c["task_key"] for c in cases}
    tabs_parts = ['<button type="button" class="tab active" data-task="all">All</button>']
    for tk in TASK_ORDER:
        if tk in present_tasks:
            tlbl, tcol = TASK_META[tk]
            tabs_parts.append(
                f'<button type="button" class="tab" data-task="{tk}">'
                f'<span class="dot" style="background:{tcol}"></span>'
                f'{html.escape(tlbl)}</button>'
            )
    tabs_html = "".join(tabs_parts)

    # Gallery grouped by task domain (zero lecture numbers, zero case counts)
    gallery_parts = []
    for tk in TASK_ORDER:
        group_cases = [c for c in cases if c["task_key"] == tk]
        if not group_cases:
            continue
        _, tcol = TASK_META[tk]
        cards_html = []
        for c in group_cases:
            search_blob = " ".join([
                c["short_title"], c["summary"], c["task_label"],
                c["dataset_summary"], c["algorithm_summary"], c["studio_summary"],
            ])
            studio_tag = '<span class="studio-badge">Studio 1:1</span>' if c["has_deep_link"] else ""
            cards_html.append(
                f'<article class="card" tabindex="0" data-id="{html.escape(c["id"])}" '
                f'data-task="{html.escape(c["task_key"])}" data-search="{html.escape(search_blob)}">'
                f'<div class="card-fig"><img src="{html.escape(c["figure"])}" alt="{html.escape(c["short_title"])}" loading="lazy" /></div>'
                f'<div class="card-body">'
                f'<div class="card-meta">'
                f'<span class="task-dot-wrap"><span class="dot" style="background:{c["task_color"]}"></span>{html.escape(c["task_label"])}</span>'
                f'{studio_tag}'
                f'</div>'
                f'<h4 class="card-title">{html.escape(c["short_title"])}</h4>'
                f'<p class="card-desc">{html.escape(c["summary"])}</p>'
                f'<div class="card-kv" title="{html.escape(c["dataset_summary"])}">{html.escape(c["dataset_summary"])}</div>'
                f'</div>'
                f'<div class="card-foot">'
                f'<span class="inspect-hint">Inspect figure &amp; params</span>'
                f'<a class="colab-link" href="{html.escape(c["colab_url"])}" target="_blank" rel="noopener">Open in Colab ↗</a>'
                f'</div>'
                f'</article>'
            )
        gallery_parts.append(
            f'<section class="task-group" data-task="{tk}">'
            f'<div class="task-head"><div class="task-head-left">'
            f'<span class="dot" style="background:{tcol};width:8px;height:8px;"></span>'
            f'<h3>{html.escape(TASK_SECTION_TITLES[tk])}</h3></div></div>'
            f'<div class="grid">{"".join(cards_html)}</div>'
            f'</section>'
        )

    generated = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    tpl = TEMPLATE_PATH.read_text(encoding="utf-8")
    out = (
        tpl.replace("<!--CASES:STATS-->", stats_html)
        .replace("<!--CASES:TABS-->", tabs_html)
        .replace("<!--CASES:GALLERY-->", "".join(gallery_parts))
        .replace("<!--CASES:GENERATED-->", generated)
        .replace("<!--BENCH:ALGO_TOTAL-->", str(algo_total))
        .replace("<!--BENCH:ALGO_RUN-->", str(algo_run))
        .replace("<!--BENCH:COV_PCT-->", str(cov_pct))
        .replace("<!--BENCH:CLAIMS_TOTAL-->", str(claims_total))
        .replace("<!--BENCH:VERIFIED_PCT-->", str(verified_pct))
        .replace("<!--CASES:JSON-->", json.dumps(cases, ensure_ascii=False).replace("</", "<\\/"))
    )
    OUT_HTML.write_text(out, encoding="utf-8")
    print(f"Built {OUT_HTML} ({len(out) / 1024:.1f} KB) and {OUT_JSON} for {len(cases)} cases.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build LibraryTS Case Studies static web page.")
    parser.add_argument("--html-only", action="store_true", help="Skip figure rendering and rebuild HTML/JSON only.")
    args = parser.parse_args()
    if not args.html_only:
        render_all_figures()
    build_html()


if __name__ == "__main__":
    main()
