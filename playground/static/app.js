const COURSE_PRESETS = [
  // Lecture 2: Preprocessing & Fitting
  {
    id: "lec2-preprocessing",
    group: "Lec 2 · Preprocessing & Fitting",
    label: "Lec 2 · Log + Detrend + Naive",
    quick: true,
    task: "forecasting",
    dataset: "airline",
    algorithm: "naive-seasonal-last",
    preprocessors: [
      "registered-preprocessor-LogTransformer",
      "registered-preprocessor-Detrender",
    ],
    params: { horizon: 12, seasonal_period: 12 },
  },
  {
    id: "lec2-poly-fitting",
    group: "Lec 2 · Preprocessing & Fitting",
    label: "Lec 2 · Polynomial Trend Fitting",
    task: "forecasting",
    dataset: "airline",
    algorithm: "registered-forecasting-PolynomialTrendForecaster",
    fallbackAlgorithm: "naive-seasonal-last",
    params: { horizon: 12, degree: 2 },
  },
  {
    id: "lec2-smoothing",
    group: "Lec 2 · Preprocessing & Fitting",
    label: "Lec 2 · Moving Average Smoothing",
    task: "forecasting",
    dataset: "airline",
    algorithm: "naive-seasonal-last",
    preprocessors: ["registered-preprocessor-MovingAverageTransformer"],
    params: { horizon: 12, seasonal_period: 12 },
  },
  // Lecture 3: Distances
  {
    id: "lec3-distances",
    group: "Lec 3 · Time-Series Distances",
    label: "Lec 3 · DTW / SBD / Euclidean",
    quick: true,
    tool: "dist",
    task: "classification",
    dataset: "unit-test",
    algorithm: "summary-random-forest",
    distanceMetrics: ["euclidean", "dtw", "sbd"],
    maxInstances: 10,
  },
  // Lecture 4: Clustering
  {
    id: "lec4-clustering",
    group: "Lec 4 · Clustering",
    label: "Lec 4 · TimeSeriesKMeans",
    quick: true,
    task: "clustering",
    dataset: "unit-test-cl",
    algorithm: "ts-kmeans",
    params: { n_clusters: 2, random_state: 42 },
  },
  {
    id: "lec4-kshape",
    group: "Lec 4 · Clustering",
    label: "Lec 4 · k-Shape (TimeSeriesKShapes)",
    task: "clustering",
    dataset: "unit-test-cl",
    algorithm: "registered-clustering-TimeSeriesKShapes",
    fallbackAlgorithm: "ts-kmeans",
    params: { n_clusters: 2, max_iter: 30, n_init: 1, random_state: 42 },
  },
  // Lecture 5: Change-Point & Segmentation
  {
    id: "lec5-changepoint",
    group: "Lec 5 · Change-Point & Segmentation",
    label: "Lec 5 · ClaSP Change-Point",
    quick: true,
    task: "anomaly_detection",
    dataset: "yahoo",
    algorithm: "registered-anomaly_detection-ClaSPSegmentation",
    fallbackAlgorithm: "threshold-detector",
    params: { period_length: 24, n_cps: 3 },
  },
  {
    id: "lec5-mle-binseg",
    group: "Lec 5 · Change-Point & Segmentation",
    label: "Lec 5 · MLE Binary Segmentation",
    task: "anomaly_detection",
    dataset: "yahoo",
    algorithm: "registered-anomaly_detection-MLEBinSeg",
    fallbackAlgorithm: "threshold-detector",
    params: { beta: 40 },
  },
  {
    id: "lec5-opt-part",
    group: "Lec 5 · Change-Point & Segmentation",
    label: "Lec 5 · Optimal Partitioning",
    task: "anomaly_detection",
    dataset: "yahoo",
    algorithm: "registered-anomaly_detection-OptimalPartitioning",
    fallbackAlgorithm: "threshold-detector",
    params: { beta: 40 },
  },
  // Lecture 6: Classification
  {
    id: "lec6-classification",
    group: "Lec 6 · Classification",
    label: "Lec 6 · 1-NN DTW Classifier",
    quick: true,
    task: "classification",
    dataset: "unit-test",
    algorithm: "registered-classification-KNeighborsTimeSeriesClassifier",
    fallbackAlgorithm: "summary-random-forest",
    params: { n_neighbors: 1, distance: "dtw" },
  },
  {
    id: "lec6-tsf",
    group: "Lec 6 · Classification",
    label: "Lec 6 · TimeSeriesForest",
    task: "classification",
    dataset: "unit-test",
    algorithm: "registered-classification-TimeSeriesForestClassifier",
    fallbackAlgorithm: "summary-random-forest",
    params: { n_estimators: 25, min_interval: 3, random_state: 42 },
  },
  {
    id: "lec6-drcif",
    group: "Lec 6 · Classification",
    label: "Lec 6 · DrCIF",
    task: "classification",
    dataset: "unit-test",
    algorithm: "registered-classification-DrCIF",
    fallbackAlgorithm: "summary-random-forest",
    params: { n_estimators: 3, n_intervals: 3, min_interval: 4, random_state: 42 },
  },
  {
    id: "lec6-summary",
    group: "Lec 6 · Classification",
    label: "Lec 6 · SummaryClassifier (RF)",
    task: "classification",
    dataset: "unit-test",
    algorithm: "summary-random-forest",
    params: { n_estimators: 25, random_state: 42 },
  },
  // Lecture 7: Forecasting (Statistical & Deep Learning)
  {
    id: "lec7-forecasting",
    group: "Lec 7 · Forecasting",
    label: "Lec 7 · Polynomial Trend",
    quick: true,
    task: "forecasting",
    dataset: "airline",
    algorithm: "registered-forecasting-PolynomialTrendForecaster",
    fallbackAlgorithm: "naive-seasonal-last",
    params: { horizon: 12, degree: 2 },
  },
  {
    id: "lec7-stl",
    group: "Lec 7 · Forecasting",
    label: "Lec 7 · STL Forecaster",
    task: "forecasting",
    dataset: "airline",
    algorithm: "registered-forecasting-STLForecaster",
    fallbackAlgorithm: "naive-seasonal-last",
    params: { horizon: 12, sp: 12 },
  },
  {
    id: "lec7-arima",
    group: "Lec 7 · Forecasting",
    label: "Lec 7 · StatsModels ARIMA",
    task: "forecasting",
    dataset: "airline",
    algorithm: "registered-forecasting-StatsModelsARIMA",
    fallbackAlgorithm: "naive-seasonal-last",
    params: { horizon: 12 },
  },
  {
    id: "lec7-ets",
    group: "Lec 7 · Forecasting",
    label: "Lec 7 · Exponential Smoothing",
    task: "forecasting",
    dataset: "airline",
    algorithm: "registered-forecasting-ExponentialSmoothing",
    fallbackAlgorithm: "naive-seasonal-last",
    params: { horizon: 12, sp: 12, trend: "add", seasonal: "mul" },
  },
  {
    id: "lec7-theta",
    group: "Lec 7 · Forecasting",
    label: "Lec 7 · Theta Forecaster",
    task: "forecasting",
    dataset: "airline",
    algorithm: "registered-forecasting-ThetaForecaster",
    fallbackAlgorithm: "naive-seasonal-last",
    params: { horizon: 12, sp: 12 },
  },
  {
    id: "lec7-ltsf-linear",
    group: "Lec 7 · Forecasting",
    label: "Lec 7 · LTSF-Linear (PyTorch)",
    task: "forecasting",
    dataset: "airline",
    algorithm: "registered-forecasting-LTSFLinearForecaster",
    fallbackAlgorithm: "naive-seasonal-last",
    params: { horizon: 12, seq_len: 24, pred_len: 12, num_epochs: 15, batch_size: 8 },
  },
  {
    id: "lec7-ltsf-dlinear",
    group: "Lec 7 · Forecasting",
    label: "Lec 7 · LTSF-DLinear (PyTorch)",
    task: "forecasting",
    dataset: "airline",
    algorithm: "registered-forecasting-LTSFDLinearForecaster",
    fallbackAlgorithm: "naive-seasonal-last",
    params: { horizon: 12, seq_len: 24, pred_len: 12, num_epochs: 15, batch_size: 8 },
  },
  {
    id: "lec7-ltsf-transformer",
    group: "Lec 7 · Forecasting",
    label: "Lec 7 · LTSF-Transformer (PyTorch)",
    task: "forecasting",
    dataset: "airline",
    algorithm: "registered-forecasting-LTSFTransformerForecaster",
    fallbackAlgorithm: "naive-seasonal-last",
    params: {
      horizon: 12,
      seq_len: 24,
      context_len: 12,
      pred_len: 12,
      d_model: 64,
      n_heads: 4,
      d_ff: 128,
      e_layers: 2,
      d_layers: 1,
      num_epochs: 10,
      batch_size: 8,
    },
  },
  {
    id: "lec7-dlinear",
    group: "Lec 7 · Forecasting",
    label: "Lec 7 · TSLib DLinear (PyTorch)",
    task: "forecasting",
    dataset: "airline",
    algorithm: "registered-forecasting-DLinearForecaster",
    fallbackAlgorithm: "naive-seasonal-last",
    params: { horizon: 12, seq_len: 36, pred_len: 12, num_epochs: 5, batch_size: 16 },
  },
  // Lecture 8: Anomaly Detection
  {
    id: "lec8-anomaly",
    group: "Lec 8 · Anomaly Detection",
    label: "Lec 8 · ThresholdDetector",
    quick: true,
    task: "anomaly_detection",
    dataset: "yahoo",
    algorithm: "threshold-detector",
    params: { threshold: 2.5, window: 24 },
  },
  {
    id: "lec8-subpca",
    group: "Lec 8 · Anomaly Detection",
    label: "Lec 8 · SubPCA (Subspace)",
    task: "anomaly_detection",
    dataset: "yahoo",
    algorithm: "registered-anomaly_detection-SubPCA",
    fallbackAlgorithm: "threshold-detector",
    params: { win_len: 16, seed: 42 },
  },
  {
    id: "lec8-iforest",
    group: "Lec 8 · Anomaly Detection",
    label: "Lec 8 · IForest (Windowed)",
    task: "anomaly_detection",
    dataset: "yahoo",
    algorithm: "registered-anomaly_detection-IForest",
    fallbackAlgorithm: "threshold-detector",
    params: { win_len: 16, n_estimators: 50, contamination: 0.1, seed: 42 },
  },
  {
    id: "lec8-fits",
    group: "Lec 8 · Anomaly Detection",
    label: "Lec 8 · FITS (PyTorch AD)",
    task: "anomaly_detection",
    dataset: "yahoo",
    algorithm: "registered-anomaly_detection-FITS",
    fallbackAlgorithm: "threshold-detector",
    params: { win_len: 32, downsample_rate: 2, cut_freq: 8, epochs: 5, batch_size: 64, seed: 42 },
  },
  {
    id: "lec8-ecod",
    group: "Lec 8 · Anomaly Detection",
    label: "Lec 8 · ECOD (PyOD)",
    task: "anomaly_detection",
    dataset: "yahoo",
    algorithm: "registered-anomaly_detection-ECOD",
    fallbackAlgorithm: "threshold-detector",
    params: { contamination: 0.05 },
  },
  // Lecture 9: Causal Discovery
  {
    id: "lec9-causal",
    group: "Lec 9 · Causal Discovery",
    label: "Lec 9 · NOTEARS (Sachs)",
    quick: true,
    task: "causal",
    dataset: "causal-sachs",
    algorithm: "causal-notears",
    params: { max_samples: 1000 },
  },
  {
    id: "lec9-pc",
    group: "Lec 9 · Causal Discovery",
    label: "Lec 9 · PC Algorithm",
    task: "causal",
    dataset: "causal-sachs",
    algorithm: "causal-pc",
    fallbackAlgorithm: "causal-notears",
    params: { max_samples: 1000 },
  },
  {
    id: "lec9-ges",
    group: "Lec 9 · Causal Discovery",
    label: "Lec 9 · GES Algorithm",
    task: "causal",
    dataset: "causal-sachs",
    algorithm: "causal-ges",
    fallbackAlgorithm: "causal-notears",
    params: { max_samples: 1000 },
  },
  {
    id: "lec9-pcmci",
    group: "Lec 9 · Causal Discovery",
    label: "Lec 9 · PCMCI (Lagged)",
    task: "causal",
    dataset: "causal-sachs",
    algorithm: "causal-pcmci",
    fallbackAlgorithm: "causal-notears",
    params: { max_samples: 500 },
  },
];

const COMPARE_PALETTE = [
  "#ff6f00",
  "#1565c0",
  "#2e7d32",
  "#7b1fa2",
  "#c62828",
  "#00838f",
  "#d81b60",
  "#455a64",
];

const CLUSTER_PALETTE = [
  "#ff6f00",
  "#2e7d32",
  "#1565c0",
  "#6a1b9a",
  "#c62828",
  "#00838f",
  "#5d4037",
  "#ad1457",
];

const state = {
  catalog: null,
  chain: [],
  models: [],
  result: null,
  lastRunId: null,
  view: { start: 0, length: 0 },
  viewKey: null,
  activePreset: null,
  currentCode: "",
  previousCode: null,
  previewTimer: null,
  previewSeq: 0,
  pinnedRuns: [],
  pinnedKey: null,
  pinnedLabel: "",
};

const el = (id) => document.getElementById(id);

async function init() {
  if ("scrollRestoration" in history) {
    history.scrollRestoration = "manual";
  }
  window.scrollTo(0, 0);
  setStatus("Loading studio");
  const response = await fetch("api/catalog?fast=1");
  if (!response.ok) {
    throw new Error(`Failed to load catalog (HTTP ${response.status})`);
  }
  state.catalog = await response.json();
  updateCatalogPill();
  renderPresets();
  renderCatalog();
  renderTools();
  await refreshModels();
  window.scrollTo(0, 0);
  setTimeout(() => window.scrollTo(0, 0), 0);
  bindEvents();
  const { shouldAutorun, activePresetObj } = applyUrlParams();
  updateCompareControls();
  await fetchCodePreview({ highlightDiff: false });
  if (shouldAutorun) {
    if (activePresetObj?.tool === "dist") {
      await runDistancePreset(activePresetObj);
    } else {
      await runExperiment();
    }
  } else {
    setStatus("Ready");
  }
  if (state.catalog?.catalog_mode === "fast" && state.catalog?.full_catalog_status === "loading") {
    pollFullCatalogUntilReady();
  }
}

function updateCatalogPill() {
  const pill = el("catalogPill");
  if (!pill || !state.catalog) return;
  const enabledCount = (state.catalog.algorithms || []).filter((a) => a.enabled && !a.legacy).length;
  pill.hidden = false;
  if (state.catalog.catalog_mode === "full") {
    pill.textContent = `${enabledCount} models ready`;
    pill.disabled = true;
    pill.title = "Full estimator catalog loaded";
  } else if (state.catalog.full_catalog_status === "loading") {
    pill.textContent = `${enabledCount} core models · loading full catalog…`;
    pill.disabled = true;
    pill.title = "Discovering full 300+ sktime estimator catalog in the background";
  } else {
    pill.textContent = `${enabledCount} core models · Load all 300+`;
    pill.disabled = false;
    pill.title = "Click to load all 300+ sktime estimators (~45s on Colab)";
  }
}

let _catalogPollTimer = null;

function pollFullCatalogUntilReady() {
  if (_catalogPollTimer) return;
  _catalogPollTimer = setInterval(async () => {
    try {
      const res = await fetch("api/health");
      if (!res.ok) return;
      const payload = await res.json();
      if (payload.full_catalog_status === "ready") {
        clearInterval(_catalogPollTimer);
        _catalogPollTimer = null;
        await upgradeToFullCatalog();
      }
    } catch (_err) {
      // Retry silently on transient network blips
    }
  }, 3000);
}

async function warmFullCatalogInBackground() {
  try {
    if (state.catalog) {
      state.catalog.full_catalog_status = "loading";
      updateCatalogPill();
    }
    const warmResp = await fetch("api/catalog/warm", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    if (!warmResp.ok) return;
    const warm = await warmResp.json();
    if (state.catalog) {
      state.catalog.full_catalog_status = warm.full_catalog_status || "loading";
      updateCatalogPill();
    }
    if (warm.full_catalog_status === "ready") {
      await upgradeToFullCatalog();
      return;
    }
    pollFullCatalogUntilReady();
  } catch (_err) {
    // Keep using the fast catalog smoothly
  }
}

async function upgradeToFullCatalog() {
  try {
    const response = await fetch("api/catalog");
    if (!response.ok) return;
    const fullCatalog = await response.json();
    const prevTask = el("taskSelect").value;
    const prevDataset = el("datasetSelect").value;
    const prevAlgorithm = el("algorithmSelect").value;
    const prevSource = el("sourceSelect").value;
    state.catalog = fullCatalog;
    updateCatalogPill();
    renderDependencies();
    renderPreprocessorOptions();
    el("taskSelect").value = prevTask;
    el("sourceSelect").value = prevSource;
    refreshOptions();
    if ([...el("algorithmSelect").options].some((o) => o.value === prevAlgorithm && !o.disabled)) {
      el("algorithmSelect").value = prevAlgorithm;
      refreshOptions();
    }
    if ([...el("datasetSelect").options].some((o) => o.value === prevDataset)) {
      el("datasetSelect").value = prevDataset;
    }
    renderPipeline(state.result);
  } catch (_err) {
    // Keep current catalog if upgrade fails
  }
}

function bindEvents() {
  el("catalogPill")?.addEventListener("click", () => {
    if (state.catalog?.catalog_mode === "fast" && state.catalog?.full_catalog_status !== "loading") {
      warmFullCatalogInBackground();
    }
  });
  ["taskSelect", "sourceSelect", "datasetSelect", "preprocessorSelect", "algorithmSelect"].forEach((id) => {
    el(id).addEventListener("change", () => {
      if (id !== "preprocessorSelect") {
        setActivePreset(null);
      }
      if (id === "taskSelect") el("algoSearch").value = "";
      if (id === "taskSelect" || id === "sourceSelect" || id === "algorithmSelect") {
        refreshOptions();
      }
      if (id === "taskSelect") {
        state.chain = [];
        renderChain();
        renderPreprocessorOptions();
        renderModelOptions();
        const nextTask = el("taskSelect").value;
        if (nextTask === "forecasting" || nextTask === "anomaly_detection") {
          if (el("synTask")) el("synTask").value = nextTask;
          if (el("csvTask")) el("csvTask").value = nextTask;
        }
      }
      if (id !== "datasetSelect" && id !== "preprocessorSelect") {
        renderParams();
      }
      renderPipeline();
      if (id === "taskSelect" || id === "datasetSelect") {
        checkCompareContextWarning();
      }
      if (id !== "preprocessorSelect") {
        scheduleCodePreview();
      }
    });
  });

  el("showLegacyToggle").addEventListener("change", () => {
    refreshOptions();
    renderParams();
    renderPipeline();
    scheduleCodePreview();
  });

  el("params").addEventListener("input", () => scheduleCodePreview());
  el("params").addEventListener("change", () => scheduleCodePreview());
  el("evalParams").addEventListener("input", () => scheduleCodePreview());
  el("evalParams").addEventListener("change", () => scheduleCodePreview());
  el("metricsSelect").addEventListener("change", () => scheduleCodePreview());

  el("runButton").addEventListener("click", runExperiment);
  el("trainButton").addEventListener("click", trainModel);
  el("addStepButton").addEventListener("click", addChainStep);
  el("evaluateButton").addEventListener("click", evaluateLastRun);
  el("analyzeButton").addEventListener("click", analyzeDataset);
  el("distButton").addEventListener("click", computeDistances);
  el("analyzerSelect").addEventListener("change", renderAnalyzerParams);
  el("chain").addEventListener("input", onChainInput);
  el("chain").addEventListener("click", onChainClick);
  el("runModelButton").addEventListener("click", runSavedModel);

  el("algoSearch").addEventListener("input", () => {
    refreshOptions();
    renderParams();
    renderPipeline();
    scheduleCodePreview();
  });
  el("detectorSubtypeSelect").addEventListener("change", () => {
    refreshOptions();
    renderParams();
    renderPipeline();
    scheduleCodePreview();
  });

  el("presetChips").addEventListener("click", (event) => {
    const button = event.target.closest("[data-preset]");
    if (!button) return;
    applyPreset(button.dataset.preset, { preview: true, run: true });
  });

  if (el("presetSelect")) {
    el("presetSelect").addEventListener("change", () => {
      const id = el("presetSelect").value;
      if (id) applyPreset(id, { preview: true, run: true });
    });
  }

  el("copyCodeButton").addEventListener("click", copyCurrentCode);
  el("downloadIpynbButton").addEventListener("click", downloadNotebook);

  el("pinCompareButton").addEventListener("click", pinCurrentRun);
  el("clearCompareButton").addEventListener("click", () => clearPinnedRuns());
  el("compareTableWrap").addEventListener("click", (event) => {
    const btn = event.target.closest("[data-unpin]");
    if (!btn) return;
    unpinRun(btn.dataset.unpin);
  });

  el("generateSyntheticButton").addEventListener("click", generateSyntheticDataset);
  el("uploadCsvButton").addEventListener("click", uploadCsvDataset);

  document.querySelectorAll(".tab").forEach((button) => {
    button.addEventListener("click", () => showTab(button.dataset.tab));
  });

  el("viewStart").addEventListener("input", () => {
    state.view.start = Number(el("viewStart").value);
    renderChart();
  });
  el("viewLength").addEventListener("input", () => {
    const total = state.result?.series?.points?.length || 1;
    state.view.length = Math.max(1, Math.min(Number(el("viewLength").value) || 1, total));
    state.view.start = Math.min(state.view.start, total - state.view.length);
    renderChart();
  });

  let resizeTimer;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      if (state.result) renderChart();
    }, 120);
  });
}

function renderPresets() {
  const select = el("presetSelect");
  if (select) {
    const groups = new Map();
    COURSE_PRESETS.forEach((preset) => {
      const group = preset.group || "Presets";
      if (!groups.has(group)) groups.set(group, []);
      groups.get(group).push(preset);
    });
    select.innerHTML =
      `<option value="">— Select any lecture algorithm preset (auto-runs) —</option>` +
      [...groups.entries()]
        .map(
          ([group, items]) =>
            `<optgroup label="${escapeHtml(group)}">${items
              .map((p) => `<option value="${escapeHtml(p.id)}">${escapeHtml(p.label)}</option>`)
              .join("")}</optgroup>`
        )
        .join("");
  }
  const wrap = el("presetChips");
  if (!wrap) return;
  wrap.innerHTML = COURSE_PRESETS.filter((preset) => preset.quick)
    .map(
      (preset) =>
        `<button type="button" class="preset-chip" data-preset="${escapeHtml(preset.id)}">${escapeHtml(preset.label)}</button>`
    )
    .join("");
}

function setActivePreset(presetId) {
  state.activePreset = presetId || null;
  document.querySelectorAll(".preset-chip").forEach((chip) => {
    chip.classList.toggle("active", chip.dataset.preset === state.activePreset);
  });
  if (el("presetSelect")) {
    el("presetSelect").value = state.activePreset || "";
  }
}

async function runDistancePreset(preset) {
  const select = el("distanceSelect");
  if (select && Array.isArray(preset.distanceMetrics)) {
    const wanted = new Set(preset.distanceMetrics);
    [...select.options].forEach((opt) => {
      opt.selected = wanted.has(opt.value);
    });
  }
  if (el("distMaxInstances") && preset.maxInstances) {
    el("distMaxInstances").value = String(preset.maxInstances);
  }
  if (el("toolsPanel")) el("toolsPanel").open = true;
  await computeDistances();
}

function resolveEnabledAlgorithm(primaryId, fallbackId = null) {
  const algos = state.catalog?.algorithms || [];
  const primary = algos.find((a) => a.id === primaryId && a.enabled);
  if (primary) return primary;
  if (fallbackId) {
    const fallback = algos.find((a) => a.id === fallbackId && a.enabled);
    if (fallback) return fallback;
  }
  return null;
}

function escapeSelectorValue(value) {
  if (typeof CSS !== "undefined" && typeof CSS.escape === "function") {
    return CSS.escape(value);
  }
  return String(value).replace(/["\\]/g, "\\$&");
}

function applyParamValues(paramMap) {
  if (!paramMap || typeof paramMap !== "object") return;
  Object.entries(paramMap).forEach(([key, value]) => {
    const escaped = escapeSelectorValue(key);
    const target =
      document.querySelector(`[data-param="${escaped}"]`) ||
      document.querySelector(`[data-extra="${escaped}"]`) ||
      document.querySelector(`[data-eval="${escaped}"]`);
    if (!target) return;
    target.value = value === null || value === undefined ? "" : String(value);
  });
}

function applyPreset(presetId, { preview = true, run = false } = {}) {
  const preset = COURSE_PRESETS.find((item) => item.id === presetId);
  if (!preset) return null;

  setActivePreset(preset.id);
  el("algoSearch").value = "";
  if (el("detectorSubtypeSelect")) el("detectorSubtypeSelect").value = "all";
  el("sourceSelect").value = "all";

  if ([...el("taskSelect").options].some((opt) => opt.value === preset.task)) {
    el("taskSelect").value = preset.task;
  }

  renderPreprocessorOptions();
  renderModelOptions();

  const resolvedAlgo = resolveEnabledAlgorithm(preset.algorithm, preset.fallbackAlgorithm);
  if (resolvedAlgo?.legacy && el("showLegacyToggle")) {
    el("showLegacyToggle").checked = true;
  }

  refreshOptions();
  if (resolvedAlgo && [...el("algorithmSelect").options].some((opt) => opt.value === resolvedAlgo.id && !opt.disabled)) {
    el("algorithmSelect").value = resolvedAlgo.id;
    refreshOptions();
  }

  const datasetTarget = preset.dataset;
  if (datasetTarget && [...el("datasetSelect").options].some((opt) => opt.value === datasetTarget)) {
    el("datasetSelect").value = datasetTarget;
  } else if (
    preset.fallbackDataset &&
    [...el("datasetSelect").options].some((opt) => opt.value === preset.fallbackDataset)
  ) {
    el("datasetSelect").value = preset.fallbackDataset;
  }

  state.chain = [];
  if (Array.isArray(preset.preprocessors)) {
    preset.preprocessors.forEach((pid) => {
      const entry = chainEntry(pid);
      if (entry && entry.enabled) {
        state.chain.push({ id: entry.id, params: { ...(entry.params || {}) } });
      }
    });
  }
  renderChain();
  renderParams();
  if (preset.params) {
    applyParamValues(preset.params);
  }
  renderPipeline();
  checkCompareContextWarning();
  if (preview) {
    scheduleCodePreview(true);
  }
  if (run) {
    if (preset.tool === "dist") {
      runDistancePreset(preset);
    } else {
      runExperiment();
    }
  }
  return preset;
}

function applyUrlParams() {
  const qs = new URLSearchParams(window.location.search);
  const presetId = qs.get("preset");
  const task = qs.get("task");
  const dataset = qs.get("dataset");
  const algorithm = qs.get("algorithm");
  const pre = qs.get("pre");
  const autorun = qs.get("autorun");

  let activePresetObj = null;
  if (presetId) {
    activePresetObj = applyPreset(presetId, { preview: false, run: false });
  } else if (!task && !dataset && !algorithm) {
    // Default initial experience: load Lec 7 Forecasting preset so Studio is never blank.
    activePresetObj = applyPreset("lec7-forecasting", { preview: false, run: false });
  }

  let algorithmOrTaskChanged = false;
  let customOverride = false;
  if (task && [...el("taskSelect").options].some((opt) => opt.value === task)) {
    el("taskSelect").value = task;
    el("algoSearch").value = "";
    state.chain = [];
    renderChain();
    renderPreprocessorOptions();
    renderModelOptions();
    refreshOptions();
    algorithmOrTaskChanged = true;
    customOverride = true;
  }

  if (algorithm) {
    const entry = (state.catalog.algorithms || []).find((a) => a.id === algorithm && a.enabled);
    if (entry) {
      if (entry.task !== el("taskSelect").value) {
        el("taskSelect").value = entry.task;
        state.chain = [];
        renderChain();
        renderPreprocessorOptions();
        renderModelOptions();
      }
      if (entry.legacy && el("showLegacyToggle")) {
        el("showLegacyToggle").checked = true;
      }
      refreshOptions();
      if ([...el("algorithmSelect").options].some((opt) => opt.value === entry.id && !opt.disabled)) {
        el("algorithmSelect").value = entry.id;
        refreshOptions();
        algorithmOrTaskChanged = true;
        customOverride = true;
      }
    }
  }

  if (dataset) {
    el("sourceSelect").value = "all";
    refreshOptions();
    if ([...el("datasetSelect").options].some((opt) => opt.value === dataset)) {
      el("datasetSelect").value = dataset;
      customOverride = true;
    }
  }

  if (pre !== null) {
    const ids = pre
      .split(",")
      .map((s) => s.trim())
      .filter((s) => s && s !== "none");
    state.chain = [];
    ids.forEach((pid) => {
      const entry = chainEntry(pid);
      if (entry && entry.enabled) {
        state.chain.push({ id: entry.id, params: { ...(entry.params || {}) } });
      }
    });
    renderChain();
    customOverride = true;
  }

  if (customOverride) {
    if (!presetId) setActivePreset(null);
    if (algorithmOrTaskChanged) renderParams();
    renderPipeline();
  }

  // Auto-run by default so students immediately see a live chart and Python code
  // unless explicitly disabled with ?autorun=0.
  const shouldAutorun = autorun !== "0" && autorun !== "false";
  return { shouldAutorun, activePresetObj };
}

function renderCatalog() {
  const taskSelect = el("taskSelect");
  taskSelect.innerHTML = state.catalog.tasks
    .map((task) => `<option value="${escapeHtml(task.id)}">${escapeHtml(task.label)}</option>`)
    .join("");
  renderDependencies();
  renderPreprocessorOptions();
  refreshOptions();
  renderParams();
  renderPipeline();
  renderEmptyState();
}

function renderDependencies() {
  const deps = state.catalog.dependencies || {};
  const critical = ["pandas", "scikit-base", "scikit-learn", "scipy"];
  const optional = ["huggingface-hub", "pyarrow"];
  const lines = [...critical, ...optional].map((name) => {
    const item = deps[name] || { available: false };
    const cls = item.available ? "dep-ok" : "dep-missing";
    const suffix = item.available ? "available" : "missing";
    return `<div class="dep-line ${cls}">${escapeHtml(name)}: ${suffix}</div>`;
  });
  const hf = state.catalog.hf || {};
  const hfConfigs = Array.isArray(hf.configs) ? hf.configs.length : 0;
  lines.push(`<div class="dep-line ${hf.available ? "dep-ok" : "dep-missing"}">HF metadata: ${hf.available ? "available" : "offline"}</div>`);
  lines.push(`<div class="dep-line ${hfConfigs ? "dep-ok" : "dep-missing"}">HF datasets: ${hfConfigs} configs</div>`);
  el("dependencies").innerHTML = lines.join("");
}

function renderPreprocessorOptions() {
  const task = el("taskSelect")?.value;
  const previous = el("preprocessorSelect").value;
  const preprocessors = (state.catalog.preprocessors || []).filter((item) => {
    if (!item.enabled) return false;
    const compat = item.compatible_tasks;
    if (!compat || compat.includes("all") || !task) return true;
    return compat.includes(task);
  });
  el("preprocessorSelect").innerHTML = preprocessors
    .map((item) => `<option value="${escapeHtml(item.id)}">${escapeHtml(item.name)}</option>`)
    .join("");
  if ([...el("preprocessorSelect").options].some((option) => option.value === previous)) {
    el("preprocessorSelect").value = previous;
  } else {
    el("preprocessorSelect").value = "none";
  }
}

function refreshOptions() {
  const task = el("taskSelect").value;
  const source = el("sourceSelect").value;
  const previousAlgorithm = el("algorithmSelect").value;
  const previousDataset = el("datasetSelect").value;
  const showLegacy = Boolean(el("showLegacyToggle")?.checked);

  const taskAlgorithms = state.catalog.algorithms.filter((algorithm) => algorithm.task === task);
  const hiddenLegacyCount = showLegacy ? 0 : taskAlgorithms.filter((algorithm) => algorithm.legacy === true).length;
  const legacyText = el("legacyToggleText");
  if (legacyText) {
    legacyText.textContent = hiddenLegacyCount > 0
      ? `Show legacy DevAD wrappers (${hiddenLegacyCount} hidden)`
      : "Show legacy DevAD wrappers";
  }

  let visibleAlgorithms = showLegacy
    ? taskAlgorithms
    : taskAlgorithms.filter((algorithm) => algorithm.legacy !== true);

  const subtypeWrap = el("subtypeWrap");
  if (subtypeWrap) subtypeWrap.hidden = task !== "anomaly_detection";
  if (task === "anomaly_detection") {
    const subtype = el("detectorSubtypeSelect")?.value || "all";
    if (subtype !== "all") {
      visibleAlgorithms = visibleAlgorithms.filter((algorithm) => (algorithm.subtype || "other") === subtype);
    }
  }
  const query = (el("algoSearch")?.value || "").trim().toLowerCase();
  if (query) {
    visibleAlgorithms = visibleAlgorithms.filter((algorithm) => algorithm.name.toLowerCase().includes(query));
  }
  const enabledAlgorithms = visibleAlgorithms.filter((algorithm) => algorithm.enabled);
  el("algorithmSelect").innerHTML = [
    ...enabledAlgorithms.map((algorithm) => `<option value="${escapeHtml(algorithm.id)}">${escapeHtml(algorithm.name)}</option>`),
    ...visibleAlgorithms
      .filter((algorithm) => !algorithm.enabled)
      .slice(0, 20)
      .map((algorithm) => `<option value="${escapeHtml(algorithm.id)}" disabled>${escapeHtml(algorithm.name)} - ${escapeHtml(algorithm.disabled_reason || "unavailable")}</option>`),
  ].join("");
  if ([...el("algorithmSelect").options].some((option) => option.value === previousAlgorithm && !option.disabled)) {
    el("algorithmSelect").value = previousAlgorithm;
  }

  const algorithmId = el("algorithmSelect").value;
  const compatibleIds = new Set(
    state.catalog.compatibility
      .filter((row) => row.task === task && row.algorithm_id === algorithmId)
      .map((row) => row.dataset_id)
  );
  let datasets = state.catalog.datasets.filter((dataset) => dataset.task === task && compatibleIds.has(dataset.id));
  if (source !== "all") {
    datasets = datasets.filter((dataset) => dataset.source === source);
  }
  el("datasetSelect").innerHTML = datasets
    .map((dataset) => {
      const badge =
        dataset.source === "huggingface"
          ? " (online)"
          : dataset.source === "synthetic"
          ? " (synthetic)"
          : dataset.source === "custom"
          ? " (CSV)"
          : "";
      return `<option value="${escapeHtml(dataset.id)}">${escapeHtml(dataset.name)}${badge}</option>`;
    })
    .join("");
  if (previousDataset && [...el("datasetSelect").options].some((option) => option.value === previousDataset)) {
    el("datasetSelect").value = previousDataset;
  }
  el("compatHint").textContent = `${datasets.length} compatible datasets for this task and algorithm.`;
  renderPipeline();
}

function renderParams() {
  const algorithm = currentAlgorithm();
  const algorithmParams = algorithm?.params || {};
  const algorithmInputs = Object.entries(algorithmParams).map(([key, value]) => {
    const label = key.replaceAll("_", " ");
    return `<label>${escapeHtml(label)}<input data-param="${escapeHtml(key)}" data-default="${escapeHtml(value)}" type="number" step="any" value="${escapeHtml(value)}"></label>`;
  });
  const extraInputs = Object.entries(algorithm?.extra_params || {}).map(([key, spec]) => {
    const label = key.replaceAll("_", " ");
    const shown = spec.default === null || spec.default === undefined ? "" : spec.default;
    if (spec.type === "bool") {
      return `<label>${escapeHtml(label)}<select data-extra="${escapeHtml(key)}" data-type="bool" data-default="${spec.default}">`
        + `<option value="true"${spec.default ? " selected" : ""}>true</option>`
        + `<option value="false"${spec.default ? "" : " selected"}>false</option></select></label>`;
    }
    const placeholder = spec.type === "optional" ? "unset (None)" : "";
    return `<label>${escapeHtml(label)}<input data-extra="${escapeHtml(key)}" data-type="${escapeHtml(spec.type)}" data-default="${escapeHtml(shown)}" type="text" value="${escapeHtml(shown)}" placeholder="${placeholder}"></label>`;
  });
  el("params").innerHTML = [...algorithmInputs, ...extraInputs].join("");
  renderEvalParams(algorithm);
  renderMetricOptions();
}

function renderEvalParams(algorithm) {
  const task = el("taskSelect").value;
  const known = new Set(Object.keys(algorithm?.params || {}));
  const specs = ((state.catalog.eval_param_specs || {})[task] || []).filter((spec) => !known.has(spec.name));
  el("evalDetails").hidden = specs.length === 0;
  el("evalParams").innerHTML = specs
    .map((spec) => {
      const label = spec.name.replaceAll("_", " ");
      const title = escapeHtml(spec.help || "");
      if (spec.type === "choice") {
        const options = spec.choices
          .map((choice) => `<option value="${escapeHtml(choice)}"${choice === spec.default ? " selected" : ""}>${escapeHtml(choice)}</option>`)
          .join("");
        return `<label title="${title}">${escapeHtml(label)}<select data-eval="${escapeHtml(spec.name)}" data-default="${escapeHtml(spec.default)}">${options}</select></label>`;
      }
      const shown = spec.default === null || spec.default === undefined ? "" : spec.default;
      return `<label title="${title}">${escapeHtml(label)}<input data-eval="${escapeHtml(spec.name)}" data-default="${escapeHtml(shown)}" type="number" step="any" value="${escapeHtml(shown)}" placeholder="unset"></label>`;
    })
    .join("");
}

function renderMetricOptions() {
  const task = el("taskSelect").value;
  const previous = new Set([...el("metricsSelect").selectedOptions].map((option) => option.value));
  el("metricsSelect").innerHTML = (state.catalog.metrics || [])
    .filter((metric) => metric.task === task)
    .map((metric) => `<option value="${escapeHtml(metric.id)}"${previous.has(metric.id) ? " selected" : ""}>${escapeHtml(metric.name)}${metric.default ? " (default)" : ""}</option>`)
    .join("");
}

function parseLoose(text) {
  const value = text.trim();
  if (value === "") return undefined;
  if (/^(none|null)$/i.test(value)) return null;
  if (/^true$/i.test(value)) return true;
  if (/^false$/i.test(value)) return false;
  if (!Number.isNaN(Number(value))) return Number(value);
  return value;
}

function collectEvalParams() {
  const out = {};
  document.querySelectorAll("[data-eval]").forEach((input) => {
    if (input.value === "" || input.value === input.dataset.default) return;
    if (input.tagName === "SELECT") {
      out[input.dataset.eval] = input.value;
    } else {
      const num = Number(input.value);
      if (!Number.isNaN(num)) out[input.dataset.eval] = num;
    }
  });
  return out;
}

function collectParams() {
  const params = {};
  document.querySelectorAll("[data-param]").forEach((input) => {
    if (input.value === "") return;
    const num = Number(input.value);
    if (!Number.isNaN(num)) params[input.dataset.param] = num;
  });
  document.querySelectorAll("[data-extra]").forEach((input) => {
    if (input.value === input.dataset.default) return;
    if (input.dataset.type === "bool") {
      params[input.dataset.extra] = input.value === "true";
    } else {
      const parsed = parseLoose(input.value);
      if (parsed !== undefined) params[input.dataset.extra] = parsed;
    }
  });
  return { ...params, ...collectEvalParams() };
}

function selectedMetrics() {
  return [...el("metricsSelect").selectedOptions].map((option) => option.value);
}

function buildCurrentSpec() {
  const spec = {
    task: el("taskSelect").value,
    dataset_id: el("datasetSelect").value,
    algorithm_id: el("algorithmSelect").value,
    params: collectParams(),
  };
  if (state.chain.length) {
    spec.preprocessors = state.chain.map((step) => ({ id: step.id, params: step.params }));
  }
  const metrics = selectedMetrics();
  if (metrics.length) {
    spec.metrics = metrics;
  }
  return spec;
}

// ---------------------------------------------------------------------------
// Live Code Preview + Changed-Line Highlighting + Copy + Download .ipynb
// ---------------------------------------------------------------------------

function scheduleCodePreview(immediate = false) {
  if (state.previewTimer) {
    clearTimeout(state.previewTimer);
    state.previewTimer = null;
  }
  state.previewTimer = setTimeout(() => {
    state.previewTimer = null;
    fetchCodePreview({ highlightDiff: true });
  }, immediate ? 0 : 180);
}

async function fetchCodePreview({ highlightDiff = true } = {}) {
  const spec = buildCurrentSpec();
  if (!spec.task || !spec.dataset_id || !spec.algorithm_id) {
    renderCode("# Select an enabled algorithm and compatible dataset to preview Python code.", {
      highlightDiff: false,
      badge: "Live preview",
    });
    return;
  }
  const seq = ++state.previewSeq;
  try {
    const response = await fetch("api/preview/code", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(spec),
    });
    const payload = await response.json();
    if (seq !== state.previewSeq) return;
    if (payload.status === "ok" && typeof payload.code === "string") {
      renderCode(payload.code, { highlightDiff, badge: "Live preview" });
    } else if (payload.error) {
      renderCode(`# Code preview note:\n# ${payload.error}`, {
        highlightDiff: false,
        badge: "Preview note",
      });
    }
  } catch (error) {
    if (seq !== state.previewSeq) return;
    renderCode(`# Live preview unavailable: ${error}`, {
      highlightDiff: false,
      badge: "Offline",
    });
  }
}

function diffChangedLineIndices(prevLines, nextLines) {
  const m = prevLines.length;
  const n = nextLines.length;
  const changed = new Set();

  if (m === 0) return changed;
  if (m * n > 250000) {
    const prevSet = new Set(prevLines);
    nextLines.forEach((line, idx) => {
      if (!prevSet.has(line)) changed.add(idx);
    });
    return changed;
  }

  const dp = Array.from({ length: m + 1 }, () => new Int32Array(n + 1));
  for (let i = m - 1; i >= 0; i--) {
    for (let j = n - 1; j >= 0; j--) {
      if (prevLines[i] === nextLines[j]) {
        dp[i][j] = dp[i + 1][j + 1] + 1;
      } else {
        dp[i][j] = dp[i + 1][j] >= dp[i][j + 1] ? dp[i + 1][j] : dp[i][j + 1];
      }
    }
  }

  const matchedNext = new Set();
  let i = 0;
  let j = 0;
  while (i < m && j < n) {
    if (prevLines[i] === nextLines[j]) {
      matchedNext.add(j);
      i++;
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      i++;
    } else {
      j++;
    }
  }

  for (let idx = 0; idx < n; idx++) {
    if (!matchedNext.has(idx)) changed.add(idx);
  }
  return changed;
}

function renderCode(code, { highlightDiff = true, badge = "Live preview" } = {}) {
  const normalized = String(code || "").replace(/\r\n/g, "\n");
  const prev = state.currentCode;
  const lines = normalized.split("\n");
  let changed = new Set();

  if (highlightDiff && state.previousCode !== null && prev && prev !== normalized) {
    changed = diffChangedLineIndices(prev.split("\n"), lines);
  }

  state.previousCode = prev || normalized;
  state.currentCode = normalized;

  el("codeBlock").innerHTML = lines
    .map((line, idx) => {
      const cls = changed.has(idx) ? "code-line changed" : "code-line";
      const content = line.length > 0 ? escapeHtml(line) : " ";
      return `<span class="${cls}">${content}</span>`;
    })
    .join("");

  const badgeEl = el("codePreviewBadge");
  if (badgeEl) {
    badgeEl.textContent = changed.size > 0 ? `${badge} · ${changed.size} line${changed.size === 1 ? "" : "s"} changed` : badge;
  }
}

async function copyCurrentCode() {
  const code = state.currentCode || el("codeBlock").textContent || "";
  if (!code) return;
  const button = el("copyCodeButton");
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(code);
    } else {
      throw new Error("clipboard api unavailable");
    }
  } catch {
    const area = document.createElement("textarea");
    area.value = code;
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    document.execCommand("copy");
    document.body.removeChild(area);
  }
  const orig = button.textContent;
  button.textContent = "Copied!";
  setTimeout(() => {
    button.textContent = orig;
  }, 1500);
}

function toNotebookSource(code) {
  const lines = String(code || "").replace(/\r\n/g, "\n").split("\n");
  return lines.map((line, idx) => (idx < lines.length - 1 ? `${line}\n` : line));
}

function downloadNotebook() {
  const code = state.currentCode || el("codeBlock").textContent || "";
  const installCell = [
    "#@title Setup",
    "import importlib.util, subprocess, sys",
    "",
    'if importlib.util.find_spec("playground.colab") is None:',
    '    wheel_url = "https://github.com/NetManAIOps/libraryts/releases/download/colab-latest/sktime-0.40.1-py3-none-any.whl"',
    '    rc = subprocess.call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", wheel_url])',
    "    if rc != 0:",
    '        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/NetManAIOps/libraryts.git"])',
    '    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "scikit-base>=0.6.1,<0.14.0"])',
    'print("LibraryTS ready.")',
  ].join("\n");

  const notebook = {
    nbformat: 4,
    nbformat_minor: 5,
    metadata: {
      kernelspec: {
        display_name: "Python 3",
        language: "python",
        name: "python3",
      },
      language_info: {
        name: "python",
        version: "3.10",
      },
      colab: {
        provenance: [],
      },
    },
    cells: [
      {
        cell_type: "code",
        id: "libraryts-colab-install",
        execution_count: null,
        metadata: { cellView: "form" },
        outputs: [],
        source: toNotebookSource(installCell),
      },
      {
        cell_type: "code",
        id: "libraryts-experiment-code",
        execution_count: null,
        metadata: {},
        outputs: [],
        source: toNotebookSource(code),
      },
    ],
  };

  const task = (el("taskSelect")?.value || "experiment").replace(/[^a-z0-9_-]+/gi, "_");
  const dataset = (el("datasetSelect")?.value || "data").replace(/[^a-z0-9_-]+/gi, "_");
  const algo = (el("algorithmSelect")?.value || "model").replace(/[^a-z0-9_-]+/gi, "_");
  const filename = `libraryts_${task}_${dataset}_${algo}.ipynb`;

  const blob = new Blob([JSON.stringify(notebook, null, 2)], { type: "application/x-ipynb+json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ---------------------------------------------------------------------------
// Synthetic Signal Lab & Custom CSV Upload
// ---------------------------------------------------------------------------

function registerDatasetInCatalog(dataset) {
  if (!dataset || !dataset.id) return;
  const idx = state.catalog.datasets.findIndex((item) => item.id === dataset.id);
  if (idx >= 0) {
    state.catalog.datasets[idx] = dataset;
  } else {
    state.catalog.datasets.push(dataset);
  }

  const existingCompat = new Set(
    state.catalog.compatibility
      .filter((row) => row.task === dataset.task && row.dataset_id === dataset.id)
      .map((row) => row.algorithm_id)
  );
  state.catalog.algorithms
    .filter((algo) => algo.task === dataset.task && algo.enabled)
    .forEach((algo) => {
      if (!existingCompat.has(algo.id)) {
        state.catalog.compatibility.push({
          task: dataset.task,
          algorithm_id: algo.id,
          dataset_id: dataset.id,
        });
      }
    });

  const taskChanged = el("taskSelect").value !== dataset.task;
  setActivePreset(null);
  el("taskSelect").value = dataset.task;
  el("sourceSelect").value = "all";
  if (taskChanged) {
    el("algoSearch").value = "";
    state.chain = [];
    renderChain();
    renderPreprocessorOptions();
    renderModelOptions();
  }
  refreshOptions();
  el("datasetSelect").value = dataset.id;
  renderParams();
  renderPipeline();
  checkCompareContextWarning();
  scheduleCodePreview(true);
}

function numInput(id, fallback) {
  const raw = el(id)?.value;
  if (raw === undefined || raw === null || String(raw).trim() === "") return fallback;
  const parsed = Number(raw);
  return Number.isFinite(parsed) ? parsed : fallback;
}

async function generateSyntheticDataset() {
  const button = el("generateSyntheticButton");
  const hint = el("customDataHint");
  const payload = {
    task: el("synTask").value,
    name: el("synName").value.trim() || "Synthetic Signal",
    length: Math.max(20, Math.round(numInput("synLength", 200))),
    trend: numInput("synTrend", 0.05),
    seasonal_amp: numInput("synSeasonalAmp", 2.0),
    seasonal_period: Math.max(2, Math.round(numInput("synSeasonalPeriod", 24))),
    noise: Math.max(0, numInput("synNoise", 0.3)),
    anomaly_count: Math.max(0, Math.round(numInput("synAnomalyCount", 5))),
    level_shift: numInput("synLevelShift", 0.0),
    seed: Math.round(numInput("synSeed", 42)),
  };

  showProgress("Generating synthetic signal");
  button.disabled = true;
  try {
    const response = await fetch("api/datasets/synthetic", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (data.status !== "ok" || !data.dataset) {
      hint.textContent = data.error || "Could not generate synthetic dataset.";
      setStatus("Blocked");
      return;
    }
    registerDatasetInCatalog(data.dataset);
    const count = Array.isArray(data.preview) ? data.preview.length : payload.length;
    hint.textContent = `Generated "${data.dataset.name}" (${count} points) and selected it for ${data.dataset.task}.`;
    setStatus("Ready");
  } catch (error) {
    hint.textContent = `Failed to generate dataset: ${error}`;
    setStatus("Error");
  } finally {
    hideProgress();
    button.disabled = false;
  }
}

function readFileAsText(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(reader.error || new Error("Could not read file."));
    reader.readAsText(file);
  });
}

async function uploadCsvDataset() {
  const input = el("csvUploadInput");
  const button = el("uploadCsvButton");
  const hint = el("customDataHint");
  const file = input?.files?.[0];
  if (!file) {
    hint.textContent = "Choose a .csv file first.";
    return;
  }

  showProgress("Uploading CSV");
  button.disabled = true;
  try {
    const csvText = await readFileAsText(file);
    if (!csvText.trim()) {
      hint.textContent = "Selected CSV file is empty.";
      setStatus("Blocked");
      return;
    }
    const response = await fetch("api/datasets/upload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        task: el("csvTask").value,
        name: file.name,
        csv_text: csvText,
      }),
    });
    const data = await response.json();
    if (data.status !== "ok" || !data.dataset) {
      hint.textContent = data.error || "Could not parse uploaded CSV.";
      setStatus("Blocked");
      return;
    }
    registerDatasetInCatalog(data.dataset);
    hint.textContent = `Uploaded "${data.dataset.name}" (${data.rows ?? "?"} rows) and selected it for ${data.dataset.task}.`;
    setStatus("Ready");
  } catch (error) {
    hint.textContent = `CSV upload failed: ${error}`;
    setStatus("Error");
  } finally {
    hideProgress();
    button.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Multi-Model Comparison Mode ("Pin to Compare")
// ---------------------------------------------------------------------------

function compareKeyFor(task, datasetId) {
  if (!task || !datasetId) return null;
  return `${task}::${datasetId}`;
}

function compareKeyForResult(result) {
  if (!result || result.status !== "ok") return null;
  return compareKeyFor(result.task, result.dataset?.id || result.spec?.dataset_id);
}

function selectedCompareKey() {
  return compareKeyFor(el("taskSelect")?.value, el("datasetSelect")?.value);
}

function buildRunLabel(result, existingEntries = []) {
  const algoName = result.algorithm?.name || result.spec?.algorithm_id || "Model";
  const preNames = (result.preprocessors || []).map((step) => step.name || step.id).filter(Boolean);
  let base = preNames.length ? `${algoName} (${preNames.join("→")})` : algoName;
  const duplicates = existingEntries.filter((entry) => entry.baseLabel === base).length;
  return {
    baseLabel: base,
    label: duplicates > 0 ? `${base} #${duplicates + 1}` : base,
  };
}

function setCompareNotice(message) {
  const notice = el("compareNotice");
  if (!notice) return;
  if (message) {
    notice.textContent = message;
    notice.hidden = false;
  } else {
    notice.textContent = "";
    notice.hidden = true;
  }
}

function checkCompareContextWarning() {
  if (state.pinnedRuns.length === 0) {
    setCompareNotice("");
    return;
  }
  const currentKey = selectedCompareKey();
  if (currentKey && state.pinnedKey && currentKey !== state.pinnedKey) {
    setCompareNotice(
      `Pinned comparison (${state.pinnedRuns.length} model${state.pinnedRuns.length === 1 ? "" : "s"}) is for ${state.pinnedLabel}. Run or pin on the new dataset to start a fresh comparison, or click Clear Compare.`
    );
  } else {
    setCompareNotice("");
  }
}

function pinCurrentRun() {
  const result = state.result;
  if (!result || result.status !== "ok") return;

  const key = compareKeyForResult(result);
  const labelContext = `${result.dataset?.name || result.spec?.dataset_id} (${result.task})`;
  let clearedMsg = "";

  if (state.pinnedRuns.length > 0 && state.pinnedKey && state.pinnedKey !== key) {
    const oldLabel = state.pinnedLabel;
    state.pinnedRuns = [];
    clearedMsg = `Cleared previous comparison from ${oldLabel} and pinned current run.`;
  }

  if (state.pinnedRuns.some((entry) => entry.run_id && entry.run_id === result.run_id)) {
    const btn = el("pinCompareButton");
    const orig = btn.textContent;
    btn.textContent = "Already pinned";
    setTimeout(() => {
      btn.textContent = orig;
    }, 1200);
    return;
  }

  const { baseLabel, label } = buildRunLabel(result, state.pinnedRuns);
  state.pinnedKey = key;
  state.pinnedLabel = labelContext;
  state.pinnedRuns.push({
    run_id: result.run_id || `pin-${Date.now()}`,
    key,
    label,
    baseLabel,
    task: result.task,
    dataset_id: result.dataset?.id || result.spec?.dataset_id,
    dataset_name: result.dataset?.name || result.spec?.dataset_id,
    preprocessors: (result.preprocessors || []).map((step) => step.name || step.id),
    duration_ms: result.duration_ms,
    metrics: { ...(result.metrics || {}) },
    series: result.series,
  });

  setCompareNotice(clearedMsg);
  updateCompareControls();
  renderComparisonTable();
  renderChart();
}

function unpinRun(runId) {
  state.pinnedRuns = state.pinnedRuns.filter((entry) => entry.run_id !== runId);
  if (state.pinnedRuns.length === 0) {
    state.pinnedKey = null;
    state.pinnedLabel = "";
    setCompareNotice("");
  }
  updateCompareControls();
  renderComparisonTable();
  renderChart();
}

function clearPinnedRuns(notice = "") {
  state.pinnedRuns = [];
  state.pinnedKey = null;
  state.pinnedLabel = "";
  setCompareNotice(notice);
  updateCompareControls();
  renderComparisonTable();
  if (state.result) renderChart();
}

function updateCompareControls() {
  const count = state.pinnedRuns.length;
  const badge = el("compareBadge");
  const clearBtn = el("clearCompareButton");
  const pinBtn = el("pinCompareButton");
  if (badge) {
    badge.textContent = `${count} pinned`;
    badge.hidden = count === 0;
  }
  if (clearBtn) {
    clearBtn.hidden = count === 0;
  }
  if (pinBtn) {
    pinBtn.disabled = !(state.result && state.result.status === "ok");
  }
}

function activeCompareRuns() {
  if (state.pinnedRuns.length === 0) return [];
  const result = state.result;
  const resultKey = compareKeyForResult(result);
  if (result && resultKey && state.pinnedKey && resultKey !== state.pinnedKey) {
    return [];
  }

  const entries = state.pinnedRuns.map((entry, idx) => ({
    ...entry,
    color: COMPARE_PALETTE[idx % COMPARE_PALETTE.length],
    isCurrent: Boolean(result?.run_id && entry.run_id === result.run_id),
    isPinned: true,
  }));

  if (result && result.status === "ok" && resultKey === state.pinnedKey) {
    const alreadyIn = entries.some((entry) => entry.run_id && entry.run_id === result.run_id);
    if (!alreadyIn) {
      const { label } = buildRunLabel(result, entries);
      entries.push({
        run_id: result.run_id || "current",
        key: resultKey,
        label,
        task: result.task,
        dataset_id: result.dataset?.id || result.spec?.dataset_id,
        dataset_name: result.dataset?.name || result.spec?.dataset_id,
        preprocessors: (result.preprocessors || []).map((step) => step.name || step.id),
        duration_ms: result.duration_ms,
        metrics: { ...(result.metrics || {}) },
        series: result.series,
        color: COMPARE_PALETTE[entries.length % COMPARE_PALETTE.length],
        isCurrent: true,
        isPinned: false,
      });
    }
  }
  return entries;
}

function metricDirection(metricName) {
  const key = String(metricName || "").toLowerCase().trim();
  const neutral = ["detected", "edges", "true edges", "clusters", "anomalies", "ground truth", "support"];
  if (neutral.includes(key)) return null;

  const lowerTokens = ["mae", "mse", "rmse", "mape", "smape", "mase", "rmsse", "medae", "wape", "shd", "loss", "error", "pinball", "crps"];
  if (lowerTokens.some((token) => key === token || key.includes(token))) {
    return "min";
  }

  const higherTokens = ["f1", "precision", "recall", "accuracy", "r²", "r2", "ari", "nmi", "auc", "roc", "ap", "vus", "homogeneity", "completeness", "v-measure", "v_measure", "silhouette", "kappa", "mcc"];
  if (higherTokens.some((token) => key === token || key.includes(token))) {
    return "max";
  }
  return null;
}

function renderComparisonTable() {
  const panel = el("comparePanel");
  const wrap = el("compareTableWrap");
  const title = el("compareTitle");
  if (!panel || !wrap) return;

  const runs = activeCompareRuns();
  if (runs.length === 0) {
    panel.hidden = true;
    wrap.innerHTML = "";
    return;
  }

  panel.hidden = false;
  if (title) {
    title.textContent = `Multi-Model Comparison · ${state.pinnedLabel}`;
  }

  const metricKeys = [];
  const seen = new Set();
  runs.forEach((run) => {
    Object.keys(run.metrics || {}).forEach((key) => {
      if (!seen.has(key)) {
        seen.add(key);
        metricKeys.push(key);
      }
    });
  });

  const bestByMetric = {};
  metricKeys.forEach((key) => {
    const dir = metricDirection(key);
    if (!dir) return;
    const nums = runs
      .map((run) => run.metrics?.[key])
      .filter((val) => typeof val === "number" && Number.isFinite(val));
    if (nums.length < 2) return;
    bestByMetric[key] = dir === "min" ? Math.min(...nums) : Math.max(...nums);
  });

  const headerCells = [
    "<th>Model</th>",
    "<th>Preprocessors</th>",
    "<th>Time</th>",
    ...metricKeys.map((key) => {
      const dir = metricDirection(key);
      const arrow = dir === "min" ? " ↓" : dir === "max" ? " ↑" : "";
      return `<th>${escapeHtml(key)}${arrow}</th>`;
    }),
    "<th></th>",
  ].join("");

  const bodyRows = runs
    .map((run) => {
      const preText = run.preprocessors?.length ? run.preprocessors.join(" → ") : "none";
      const metricCells = metricKeys
        .map((key) => {
          const val = run.metrics?.[key];
          if (val === undefined || val === null) return "<td>—</td>";
          const best = bestByMetric[key];
          const isBest =
            typeof val === "number" &&
            typeof best === "number" &&
            Math.abs(val - best) <= 1e-9;
          return `<td class="${isBest ? "best-metric" : ""}">${escapeHtml(formatValue(val))}${isBest ? " ★" : ""}</td>`;
        })
        .join("");

      const currentBadge = run.isCurrent ? `<span class="current-tag">current</span>` : "";
      const actionCell = run.isPinned
        ? `<td><button type="button" class="secondary unpin-btn" data-unpin="${escapeHtml(run.run_id)}" title="Remove from comparison">×</button></td>`
        : "<td></td>";

      return `<tr>
        <td><span class="compare-model-cell"><span class="color-dot" style="background:${run.color}"></span>${escapeHtml(run.label)} ${currentBadge}</span></td>
        <td>${escapeHtml(preText)}</td>
        <td>${run.duration_ms !== undefined ? `${escapeHtml(formatValue(run.duration_ms))} ms` : "—"}</td>
        ${metricCells}
        ${actionCell}
      </tr>`;
    })
    .join("");

  wrap.innerHTML = `<table class="compare-table"><thead><tr>${headerCells}</tr></thead><tbody>${bodyRows}</tbody></table>`;
}

// ---------------------------------------------------------------------------
// Pipeline, Execution & Results
// ---------------------------------------------------------------------------

function renderPipeline(result = null) {
  const task = result?.task || el("taskSelect").value;
  const dataset = result?.dataset || currentDataset();
  const algorithm = result?.algorithm || currentAlgorithm();
  const chainNames = result?.preprocessors?.length
    ? result.preprocessors.map((step) => step.name || step.id)
    : state.chain.map((step) => chainEntry(step.id)?.name || step.id);
  const selectedPreprocessor = chainNames.length
    ? { id: "chain", name: chainNames.join(" → "), module: `${chainNames.length} step(s)` }
    : null;
  const preprocessor = preprocessorFor(task, algorithm, dataset, selectedPreprocessor);
  const steps = [
    {
      stage: "Dataset",
      title: dataset?.name || "Select dataset",
      detail: dataset ? `${dataset.source}${dataset.online ? " · online" : ""}` : "No dataset selected",
    },
    {
      stage: "Preprocessor",
      title: preprocessor.name,
      detail: preprocessor.detail,
    },
    {
      stage: "Algorithm",
      title: algorithm?.name || "Select algorithm",
      detail: algorithm?.module || "No algorithm selected",
    },
    {
      stage: "Evaluation",
      title: evaluationTitle(result),
      detail: evaluationDetail(result),
    },
  ];
  el("pipeline").innerHTML = steps
    .map(
      (step) => `<div class="pipeline-step">
        <span class="stage">${escapeHtml(step.stage)}</span>
        <strong>${escapeHtml(step.title)}</strong>
        <small>${escapeHtml(step.detail)}</small>
      </div>`
    )
    .join("");
}

function preprocessorFor(task, algorithm, dataset, selectedPreprocessor = null) {
  if (selectedPreprocessor && selectedPreprocessor.id !== "none") {
    return {
      name: selectedPreprocessor.name,
      detail: selectedPreprocessor.module || "Dynamic sktime transformer preprocessor.",
    };
  }
  if (task === "anomaly_detection" && algorithm?.id === "threshold-detector") {
    return {
      name: "Rolling median + z-score",
      detail: "Detrend strong trend/seasonality before ThresholdDetector.",
    };
  }
  if (task === "classification" && algorithm?.name === "SummaryClassifier") {
    return {
      name: "SummaryTransformer",
      detail: "sktime feature-based classifier preprocessing summary features.",
    };
  }
  if (task === "forecasting") {
    if (dataset?.source === "huggingface") {
      return {
        name: "dropna + RangeIndex",
        detail: "Clean values and normalize HF timestamps to a reproducible index.",
      };
    }
    return {
      name: "dropna",
      detail: "Minimal forecasting preprocessing before fit/predict.",
    };
  }
  return {
    name: "Identity / none",
    detail: "No task-specific preprocessor is applied in this run.",
  };
}

function evaluationTitle(result) {
  if (!result) return "Pending";
  if (result.status !== "ok") return "Blocked";
  return "Metrics + table + log";
}

function evaluationDetail(result) {
  if (!result) return "Run an experiment to populate this stage.";
  if (result.status !== "ok") return result.error || "Runtime returned a blocked result.";
  const metrics = Object.entries(result.metrics || {})
    .slice(0, 3)
    .map(([name, value]) => `${name}=${formatValue(value)}`)
    .join(" · ");
  return metrics || result.summary || "Experiment finished.";
}

async function runExperiment() {
  const spec = buildCurrentSpec();
  const result = await submitRun("api/run", spec, "Running", "runButton");
  if (result) {
    renderResult(result);
    setStatus("Complete");
  }
}

async function submitRun(url, spec, label, buttonId) {
  showProgress(label);
  el(buttonId).disabled = true;
  try {
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(spec),
    });
    const result = await response.json();
    state.result = result;
    if (result.status !== "ok") {
      renderError(result.error || "Unknown error");
      renderPipeline(result);
      updateCompareControls();
      setStatus("Blocked");
      return null;
    }
    return result;
  } catch (error) {
    renderError(String(error));
    updateCompareControls();
    setStatus("Error");
    return null;
  } finally {
    hideProgress();
    el(buttonId).disabled = false;
  }
}

async function trainModel() {
  const modelId = el("modelIdInput").value.trim();
  if (state.chain.length > 1) {
    renderError("Training supports a single preprocessor; remove extra chain steps (a chain works for plain runs).");
    return;
  }
  const spec = {
    task: el("taskSelect").value,
    dataset_id: el("datasetSelect").value,
    algorithm_id: el("algorithmSelect").value,
    params: collectParams(),
  };
  if (state.chain.length === 1) {
    spec.preprocessor_id = state.chain[0].id;
    spec.preprocessor_params = state.chain[0].params;
  }
  if (modelId) spec.model_id = modelId;
  const result = await submitRun("api/train", spec, "Training", "trainButton");
  if (!result) return;
  await refreshModels(result.model_id);
  el("modelHint").textContent = `Saved model ${result.model_id}. Pick it above and press "Run saved model".`;
  el("logBlock").textContent = JSON.stringify(result, null, 2);
  showTab("log");
  setStatus("Trained");
}

async function runSavedModel() {
  const modelId = el("modelSelect").value;
  if (!modelId) {
    el("modelHint").textContent = "No saved model selected; train one first.";
    return;
  }
  const spec = { model_id: modelId, dataset_id: el("datasetSelect").value, params: collectEvalParams() };
  const metrics = selectedMetrics();
  if (metrics.length) spec.metrics = metrics;
  const result = await submitRun("api/run", spec, "Running saved model", "runModelButton");
  if (result) {
    renderResult(result);
    setStatus("Complete");
  }
}

async function refreshModels(select = null) {
  try {
    const response = await fetch("api/models");
    const payload = await response.json();
    state.models = payload.models || [];
  } catch (error) {
    state.models = [];
  }
  renderModelOptions(select);
}

function renderModelOptions(select = null) {
  const task = el("taskSelect").value;
  const previous = select || el("modelSelect").value;
  el("modelSelect").innerHTML = (state.models || [])
    .filter((model) => !model.task || model.task === task)
    .map((model) => `<option value="${escapeHtml(model.model_id)}">${escapeHtml(model.model_id)} · ${escapeHtml(model.task || "?")} · ${escapeHtml(model.algorithm_id || model.family || "")}</option>`)
    .join("");
  if (previous && [...el("modelSelect").options].some((option) => option.value === previous)) {
    el("modelSelect").value = previous;
  }
}

function renderResult(result) {
  state.lastRunId = result.run_id || null;
  const resultKey = compareKeyForResult(result);
  if (state.pinnedRuns.length > 0 && state.pinnedKey && resultKey && state.pinnedKey !== resultKey) {
    const oldLabel = state.pinnedLabel;
    state.pinnedRuns = [];
    state.pinnedKey = null;
    state.pinnedLabel = "";
    setCompareNotice(`Auto-cleared pinned runs from ${oldLabel} after switching to ${result.dataset?.name || result.task}.`);
  } else {
    setCompareNotice("");
  }

  el("runMeta").textContent = `${result.dataset.name} / ${result.algorithm.name} / ${result.duration_ms} ms`;
  renderMetrics(result.metrics);
  renderTable(result.tables);
  state.view = { start: 0, length: 0 };
  state.viewKey = null;
  updateCompareControls();
  renderComparisonTable();
  renderChart();
  renderPipeline(result);
  if (result.code) {
    renderCode(result.code, { highlightDiff: true, badge: "Synced with run" });
  }
  el("reportBlock").textContent = result.report || "";
  el("logBlock").textContent = (result.log || []).join("\n");
  el("scriptLink").href = `api/export/script?run_id=${encodeURIComponent(result.run_id)}`;
  el("reportLink").href = `api/export/report?run_id=${encodeURIComponent(result.run_id)}`;
}

function renderMetrics(metrics) {
  el("metrics").innerHTML = Object.entries(metrics || {})
    .map(([name, value]) => `<div class="metric"><span>${escapeHtml(name)}</span><strong>${escapeHtml(formatValue(value))}</strong></div>`)
    .join("");
}

function renderTable(tables) {
  const wrap = el("tableWrap");
  if (!tables) {
    wrap.innerHTML = "";
    return;
  }
  if (tables.forecast) {
    wrap.innerHTML = htmlTable(tables.forecast);
  } else if (tables.predictions) {
    const cm = tables.confusion_matrix;
    wrap.innerHTML = htmlTable(tables.predictions) + confusionMatrix(cm);
  } else if (tables.detections) {
    wrap.innerHTML = htmlTable(tables.detections);
  } else if (tables.edges) {
    const truth = tables.true_edges
      ? `<h3 style="margin-top:18px">Ground-Truth Edges</h3>${htmlTable(tables.true_edges)}`
      : "";
    wrap.innerHTML = htmlTable(tables.edges) + truth;
  } else {
    wrap.innerHTML = "<p>No table output.</p>";
  }
}

function htmlTable(rows) {
  if (!rows || rows.length === 0) return "<p>No rows.</p>";
  const columns = Object.keys(rows[0]);
  return `<table><thead><tr>${columns.map((col) => `<th>${escapeHtml(col)}</th>`).join("")}</tr></thead><tbody>${rows
    .map((row) => `<tr>${columns.map((col) => `<td>${escapeHtml(formatValue(row[col]))}</td>`).join("")}</tr>`)
    .join("")}</tbody></table>`;
}

function confusionMatrix(cm) {
  if (!cm) return "";
  const header = `<tr><th>actual \\ predicted</th>${cm.labels.map((label) => `<th>${escapeHtml(label)}</th>`).join("")}</tr>`;
  const rows = cm.matrix
    .map((row, i) => `<tr><th>${escapeHtml(cm.labels[i])}</th>${row.map((value) => `<td>${escapeHtml(value)}</td>`).join("")}</tr>`)
    .join("");
  return `<h3 style="margin-top:18px">Confusion Matrix</h3><table><thead>${header}</thead><tbody>${rows}</tbody></table>`;
}

// ---------------------------------------------------------------------------
// Canvas Charting (including Overlay Compare + Causal Graph)
// ---------------------------------------------------------------------------

function setupCanvas() {
  const canvas = el("chart");
  const dpr = window.devicePixelRatio || 1;
  const cssW = Math.max(320, canvas.clientWidth || canvas.parentElement?.clientWidth || 960);
  const cssH = Math.max(220, canvas.clientHeight || 360);
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: cssW, h: cssH };
}

function renderChart() {
  const { ctx, w, h } = setupCanvas();
  ctx.fillStyle = "#fffaf5";
  ctx.fillRect(0, 0, w, h);
  const result = state.result;
  const series = result?.series;
  if (!series) {
    drawLabel(ctx, "Run an experiment to render a chart.", 30, 50);
    toggleChartControls(false);
    return;
  }
  if (series.kind === "causal_graph") {
    toggleChartControls(false);
    drawCausalGraph(ctx, series, w, h);
    return;
  }
  if (!series.points || series.points.length === 0) {
    drawLabel(ctx, "Run an experiment to render a chart.", 30, 50);
    toggleChartControls(false);
    return;
  }
  if (series.kind === "classification") {
    toggleChartControls(false);
    drawConfusionHeatmap(ctx, result.tables?.confusion_matrix, w, h);
    return;
  }
  if (series.kind === "clustering") {
    toggleChartControls(false);
    drawClustering(ctx, series.points, w, h);
    return;
  }
  toggleChartControls(true);
  ensureView(series);
  const { start, length } = state.view;
  const slice = series.points.slice(start, start + length);
  const compareRuns = activeCompareRuns();

  if (series.kind === "forecast" || series.kind === "regression") {
    if (compareRuns.length >= 1) {
      drawForecastOverlay(ctx, slice, compareRuns, start, w, h);
    } else {
      drawForecastWindow(ctx, slice, w, h);
    }
  } else {
    if (compareRuns.length >= 1) {
      drawAnomalyOverlay(ctx, slice, compareRuns, start, w, h);
    } else {
      drawAnomalyWindow(ctx, slice, w, h);
    }
  }
  syncChartControls(series);
}

function ensureView(series) {
  const key = state.result?.run_id;
  if (state.viewKey === key && state.view.length > 0) return;
  const meta = series.meta || {};
  const total = series.points.length;
  let start = 0;
  let length = total;
  if (series.kind === "forecast") {
    const cw = Number(state.result.spec?.params?.context_window) || meta.context_window || 36;
    const hz = meta.horizon || 1;
    length = Math.min(total, cw + hz);
    const testStart = meta.test_start ?? total;
    start = Math.max(0, Math.min(testStart - cw, total - length));
  } else {
    length = Math.min(total, 600);
    const firstHit = series.points.findIndex((p) => p.predicted_anomaly);
    if (firstHit >= 0) {
      start = Math.max(0, Math.min(firstHit - Math.floor(length / 3), total - length));
    } else {
      start = Math.max(0, total - length);
    }
  }
  state.view = { start, length };
  state.viewKey = key;
}

function syncChartControls(series) {
  const total = series.points.length;
  const startInput = el("viewStart");
  const lenInput = el("viewLength");
  startInput.min = 0;
  startInput.max = Math.max(0, total - state.view.length);
  startInput.value = state.view.start;
  lenInput.min = 1;
  lenInput.max = total;
  lenInput.value = state.view.length;
  const end = Math.min(state.view.start + state.view.length, total);
  el("viewHint").textContent = `showing ${state.view.start}\u2013${end} of ${total}`;
}

function toggleChartControls(show) {
  const controls = el("chartControls");
  if (controls) controls.hidden = !show;
}

function drawForecastWindow(ctx, points, w, h) {
  const values = [];
  points.forEach((p) => {
    if (typeof p.actual === "number") values.push(p.actual);
    if (typeof p.prediction === "number") values.push(p.prediction);
  });
  const min = Math.min(...values);
  const max = Math.max(...values);
  const pad = 38;
  const firstTest = points.findIndex((p) => p.split === "test");
  if (firstTest >= 0) {
    const x0 = pad + (firstTest / Math.max(points.length - 1, 1)) * (w - pad * 2);
    ctx.fillStyle = "rgba(255, 111, 0, 0.07)";
    ctx.fillRect(x0, pad, w - pad - x0, h - pad * 2);
  }
  drawAxes(ctx, w, h, pad);
  drawLine(ctx, points, "actual", "#5d4037", min, max, w, h, pad);
  drawLine(ctx, points, "prediction", "#ff6f00", min, max, w, h, pad);
  drawLegend(ctx, [["actual", "#5d4037"], ["prediction", "#ff6f00"], ["test region", "rgba(255,111,0,0.35)"]], w);
}

function drawForecastOverlay(ctx, baseSlice, runs, startIdx, w, h) {
  const firstTest = baseSlice.findIndex((p) => p.split === "test");
  const legendItems = [
    ["actual", "#5d4037"],
    ...runs.map((run) => [run.label, run.color]),
    ...(firstTest >= 0 ? [["test region", "rgba(255,111,0,0.35)"]] : []),
  ];
  const legendHeight = drawLegend(ctx, legendItems, w);
  const topPad = Math.max(42, legendHeight + 12);
  const sidePad = 38;
  const bottomPad = 32;

  const alignedSeries = runs.map((run) => {
    const pts = run.series?.points || [];
    const byX = new Map(pts.map((p) => [String(p.x), p]));
    const predPoints = baseSlice.map((basePt, idx) => {
      const matched = byX.get(String(basePt.x)) || pts[startIdx + idx];
      return {
        x: basePt.x,
        prediction: typeof matched?.prediction === "number" ? matched.prediction : null,
      };
    });
    return { run, predPoints };
  });

  const values = [];
  baseSlice.forEach((p) => {
    if (typeof p.actual === "number") values.push(p.actual);
  });
  alignedSeries.forEach(({ predPoints }) => {
    predPoints.forEach((p) => {
      if (typeof p.prediction === "number") values.push(p.prediction);
    });
  });

  const min = values.length ? Math.min(...values) : 0;
  const max = values.length ? Math.max(...values) : 1;

  if (firstTest >= 0) {
    const x0 = sidePad + (firstTest / Math.max(baseSlice.length - 1, 1)) * (w - sidePad * 2);
    ctx.fillStyle = "rgba(255, 111, 0, 0.06)";
    ctx.fillRect(x0, topPad, w - sidePad - x0, h - topPad - bottomPad);
  }

  drawAxesBox(ctx, w, h, sidePad, topPad, bottomPad);
  drawLineBox(ctx, baseSlice, "actual", "#5d4037", min, max, w, h, sidePad, topPad, bottomPad, 2.2);
  alignedSeries.forEach(({ run, predPoints }) => {
    drawLineBox(
      ctx,
      predPoints,
      "prediction",
      run.color,
      min,
      max,
      w,
      h,
      sidePad,
      topPad,
      bottomPad,
      run.isCurrent ? 2.4 : 1.9
    );
  });
}

function drawAnomalyWindow(ctx, points, w, h) {
  const values = points.map((p) => p.value).filter((v) => typeof v === "number");
  const min = Math.min(...values);
  const max = Math.max(...values);
  const pad = 38;
  drawAxes(ctx, w, h, pad);
  drawLine(ctx, points, "value", "#5d4037", min, max, w, h, pad);
  drawAnomalies(ctx, points, min, max, w, h, pad);
  drawLegend(ctx, [["signal", "#5d4037"], ["predicted anomaly", "#ff6f00"], ["ground truth", "#2e7d32"]], w);
}

function drawAnomalyOverlay(ctx, baseSlice, runs, startIdx, w, h) {
  const legendItems = [
    ["signal", "#5d4037"],
    ["ground truth", "#2e7d32"],
    ...runs.map((run) => [run.label, run.color]),
  ];
  const legendHeight = drawLegend(ctx, legendItems, w);
  const topPad = Math.max(42, legendHeight + 12);
  const sidePad = 38;
  const bottomPad = 32;

  const values = baseSlice.map((p) => p.value).filter((v) => typeof v === "number");
  const min = values.length ? Math.min(...values) : 0;
  const max = values.length ? Math.max(...values) : 1;

  drawAxesBox(ctx, w, h, sidePad, topPad, bottomPad);
  drawLineBox(ctx, baseSlice, "value", "#5d4037", min, max, w, h, sidePad, topPad, bottomPad, 1.8);

  baseSlice.forEach((point, i) => {
    if (!point.actual_anomaly) return;
    const x = sidePad + (i / Math.max(baseSlice.length - 1, 1)) * (w - sidePad * 2);
    const y = scaleBox(point.value, min, max, h, topPad, bottomPad);
    ctx.fillStyle = "rgba(46, 125, 50, 0.7)";
    ctx.fillRect(x - 2, y - 10, 4, 20);
  });

  runs.forEach((run, runIdx) => {
    const pts = run.series?.points || [];
    const byX = new Map(pts.map((p) => [String(p.x), p]));
    const yOffset = (runIdx - (runs.length - 1) / 2) * 5;
    ctx.fillStyle = run.color;
    baseSlice.forEach((basePt, i) => {
      const matched = byX.get(String(basePt.x)) || pts[startIdx + i];
      if (!matched?.predicted_anomaly) return;
      const x = sidePad + (i / Math.max(baseSlice.length - 1, 1)) * (w - sidePad * 2);
      const y = scaleBox(basePt.value, min, max, h, topPad, bottomPad) + yOffset;
      ctx.beginPath();
      if (runIdx % 3 === 0) {
        ctx.arc(x, y, 4.2, 0, Math.PI * 2);
      } else if (runIdx % 3 === 1) {
        ctx.moveTo(x, y - 5);
        ctx.lineTo(x + 5, y);
        ctx.lineTo(x, y + 5);
        ctx.lineTo(x - 5, y);
        ctx.closePath();
      } else {
        ctx.moveTo(x, y - 5);
        ctx.lineTo(x + 5, y + 4);
        ctx.lineTo(x - 5, y + 4);
        ctx.closePath();
      }
      ctx.fill();
    });
  });
}

function drawCausalGraph(ctx, series, w, h) {
  const nodes = series.nodes || [];
  const edges = series.edges || [];
  if (nodes.length === 0) {
    drawLabel(ctx, "No causal graph nodes available.", 30, 50);
    return;
  }
  const legendH = drawLegend(
    ctx,
    [
      ["in true graph", "#2e7d32"],
      ["discovered edge", "#ff6f00"],
      ["undirected", "#1565c0"],
    ],
    w
  );
  const cx = w / 2;
  const cy = legendH + (h - legendH) / 2;
  const radius = Math.max(54, Math.min(w, h - legendH) * 0.36);
  const nodeR = nodes.length > 12 ? 14 : 18;
  const pos = new Map();

  nodes.forEach((name, idx) => {
    const angle = -Math.PI / 2 + (idx / nodes.length) * Math.PI * 2;
    pos.set(String(name), {
      x: cx + Math.cos(angle) * radius,
      y: cy + Math.sin(angle) * radius,
    });
  });

  edges.forEach((edge) => {
    const p1 = pos.get(String(edge.source));
    const p2 = pos.get(String(edge.target));
    if (!p1 || !p2) return;
    const dx = p2.x - p1.x;
    const dy = p2.y - p1.y;
    const dist = Math.hypot(dx, dy) || 1;
    const sx = p1.x + (dx / dist) * nodeR;
    const sy = p1.y + (dy / dist) * nodeR;
    const ex = p2.x - (dx / dist) * (nodeR + 4);
    const ey = p2.y - (dy / dist) * (nodeR + 4);

    const color =
      edge.type === "undirected"
        ? "#1565c0"
        : edge.in_true_graph
        ? "#2e7d32"
        : "#ff6f00";
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = edge.in_true_graph ? 2.2 : 1.6;
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(ex, ey);
    ctx.stroke();

    if (edge.type !== "undirected") {
      const ang = Math.atan2(ey - sy, ex - sx);
      const head = 7;
      ctx.beginPath();
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - head * Math.cos(ang - Math.PI / 6), ey - head * Math.sin(ang - Math.PI / 6));
      ctx.lineTo(ex - head * Math.cos(ang + Math.PI / 6), ey - head * Math.sin(ang + Math.PI / 6));
      ctx.closePath();
      ctx.fill();
    }
  });

  nodes.forEach((name) => {
    const p = pos.get(String(name));
    ctx.fillStyle = "#ffffff";
    ctx.strokeStyle = "#b84700";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(p.x, p.y, nodeR, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#2b1f17";
    ctx.font = "600 11px system-ui";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(truncateLabel(String(name), 7), p.x, p.y);
  });
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
}

function drawConfusionHeatmap(ctx, cm, w, h) {
  if (!cm || !cm.labels || cm.labels.length === 0) {
    drawLabel(ctx, "No confusion matrix available.", 30, 50);
    return;
  }
  const { labels, matrix } = cm;
  const n = labels.length;
  let maxCount = 1;
  matrix.forEach((row) => row.forEach((v) => { if (v > maxCount) maxCount = v; }));
  const leftPad = 72;
  const topPad = 40;
  const bottomPad = 66;
  const rightPad = 20;
  const cellW = (w - leftPad - rightPad) / n;
  const cellH = (h - topPad - bottomPad) / n;
  const showCounts = n <= 12;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const v = matrix[i][j];
      const t = v / maxCount;
      const x = leftPad + j * cellW;
      const y = topPad + i * cellH;
      if (i === j) {
        const g = Math.round(232 - t * 120);
        ctx.fillStyle = `rgb(${g}, 245, ${g})`;
      } else if (v > 0) {
        ctx.fillStyle = `rgb(255, ${Math.round(205 - t * 130)}, ${Math.round(175 - t * 120)})`;
      } else {
        ctx.fillStyle = "#fff7ef";
      }
      ctx.fillRect(x, y, cellW - 1, cellH - 1);
      if (showCounts) {
        ctx.fillStyle = t > 0.55 ? "#ffffff" : "#5d4037";
        ctx.font = `${Math.max(10, Math.min(14, cellW / 3))}px system-ui`;
        ctx.textAlign = "center";
        ctx.fillText(String(v), x + cellW / 2, y + cellH / 2 + 4);
        ctx.textAlign = "left";
      }
    }
  }
  ctx.fillStyle = "#5d4037";
  ctx.font = "11px system-ui";
  labels.forEach((label, i) => {
    ctx.save();
    ctx.translate(leftPad - 8, topPad + i * cellH + cellH / 2 + 4);
    ctx.textAlign = "right";
    ctx.fillText(truncateLabel(String(label), 10), 0, 0);
    ctx.restore();
    ctx.save();
    ctx.translate(leftPad + i * cellW + cellW / 2, h - bottomPad + 16);
    ctx.rotate(-Math.PI / 6);
    ctx.textAlign = "right";
    ctx.fillText(truncateLabel(String(label), 10), 0, 0);
    ctx.restore();
  });
  ctx.textAlign = "left";
  drawLabel(ctx, "rows = actual \u00b7 cols = predicted \u00b7 darker = more \u00b7 green diagonal = correct", leftPad, 24);
}

function truncateLabel(text, max) {
  return text.length > max ? `${text.slice(0, max - 1)}\u2026` : text;
}

function drawLine(ctx, points, key, color, min, max, width, height, pad) {
  drawLineBox(ctx, points, key, color, min, max, width, height, pad, pad, pad, 2);
}

function drawLineBox(ctx, points, key, color, min, max, width, height, sidePad, topPad, bottomPad, lineWidth = 2) {
  ctx.beginPath();
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  let started = false;
  points.forEach((point, i) => {
    if (typeof point[key] !== "number") {
      started = false;
      return;
    }
    const x = sidePad + (i / Math.max(points.length - 1, 1)) * (width - sidePad * 2);
    const y = scaleBox(point[key], min, max, height, topPad, bottomPad);
    if (!started) {
      ctx.moveTo(x, y);
      started = true;
    } else {
      ctx.lineTo(x, y);
    }
  });
  ctx.stroke();
}

function drawAnomalies(ctx, points, min, max, width, height, pad) {
  points.forEach((point, i) => {
    const x = pad + (i / Math.max(points.length - 1, 1)) * (width - pad * 2);
    const y = scale(point.value, min, max, height, pad);
    if (point.actual_anomaly) {
      ctx.fillStyle = "#2e7d32";
      ctx.fillRect(x - 2, y - 9, 4, 18);
    }
    if (point.predicted_anomaly) {
      ctx.fillStyle = "#ff6f00";
      ctx.beginPath();
      ctx.arc(x, y, 4, 0, Math.PI * 2);
      ctx.fill();
    }
  });
}

function drawClustering(ctx, points, w, h) {
  const clusters = [...new Set(points.map((p) => p.cluster))].sort((a, b) => a - b);
  const pad = 38;
  drawAxes(ctx, w, h, pad);
  const barW = Math.max(2, (w - pad * 2) / Math.max(points.length, 1));
  points.forEach((p, i) => {
    const x = pad + (i / Math.max(points.length, 1)) * (w - pad * 2);
    ctx.fillStyle = CLUSTER_PALETTE[clusters.indexOf(p.cluster) % CLUSTER_PALETTE.length];
    ctx.fillRect(x, pad, barW, h - pad * 2);
  });
  drawLegend(
    ctx,
    clusters.slice(0, 6).map((c) => [`cluster ${c}`, CLUSTER_PALETTE[clusters.indexOf(c) % CLUSTER_PALETTE.length]]),
    w
  );
  drawLabel(ctx, "Each bar is a test instance colored by predicted cluster.", pad, h - 12);
}

function drawClassification(ctx, points, width, height) {
  const labels = [...new Set(points.flatMap((p) => [p.actual, p.prediction]))];
  const pad = 42;
  drawAxes(ctx, width, height, pad);
  points.forEach((point, i) => {
    const x = pad + (i / Math.max(points.length - 1, 1)) * (width - pad * 2);
    const actualY = pad + labels.indexOf(point.actual) * 28;
    const predY = actualY + 12;
    ctx.fillStyle = point.actual === point.prediction ? "#2e7d32" : "#c62828";
    ctx.fillRect(x, predY, 5, 14);
  });
  drawLabel(ctx, "Each bar is a test prediction; red marks mismatch.", pad, height - 18);
}

function drawAxes(ctx, width, height, pad) {
  drawAxesBox(ctx, width, height, pad, pad, pad);
}

function drawAxesBox(ctx, width, height, sidePad, topPad, bottomPad) {
  ctx.strokeStyle = "#ead8c8";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(sidePad, topPad);
  ctx.lineTo(sidePad, height - bottomPad);
  ctx.lineTo(width - sidePad, height - bottomPad);
  ctx.stroke();
}

function drawLegend(ctx, items, maxWidth = 900) {
  ctx.font = "12px system-ui";
  let x = 38;
  let y = 16;
  const rowHeight = 18;
  const rightLimit = Math.max(240, maxWidth - 20);

  items.forEach(([rawLabel, color]) => {
    const label = truncateLabel(String(rawLabel), 28);
    const textW = ctx.measureText(label).width;
    const itemW = 14 + 6 + textW + 16;
    if (x > 38 && x + itemW > rightLimit) {
      x = 38;
      y += rowHeight;
    }
    ctx.fillStyle = color;
    ctx.fillRect(x, y, 12, 8);
    ctx.fillStyle = "#6e5544";
    ctx.fillText(label, x + 17, y + 8);
    x += itemW;
  });

  return y + 14;
}

function drawLabel(ctx, text, x, y) {
  ctx.fillStyle = "#8a6f5d";
  ctx.font = "13px system-ui";
  ctx.fillText(text, x, y);
}

function scale(value, min, max, height, pad) {
  return scaleBox(value, min, max, height, pad, pad);
}

function scaleBox(value, min, max, height, topPad, bottomPad) {
  if (max === min) return topPad + (height - topPad - bottomPad) / 2;
  return height - bottomPad - ((value - min) / (max - min)) * (height - topPad - bottomPad);
}

function renderEmptyState() {
  state.result = null;
  renderChart();
  el("metrics").innerHTML = "";
  el("tableWrap").innerHTML = "<p>Select a task, dataset, and algorithm, then run an experiment.</p>";
  renderCode("# Loading live Python code preview...", { highlightDiff: false, badge: "Live preview" });
  el("reportBlock").textContent = "Experiment report appears after a successful run.";
  el("logBlock").textContent = "Execution log appears after a successful run.";
}

function renderError(message) {
  el("metrics").innerHTML = `<div class="metric"><span>Status</span><strong>Blocked</strong></div>`;
  el("tableWrap").innerHTML = `<p>${escapeHtml(message)}</p>`;
  el("logBlock").textContent = message;
  showTab("log");
}

function showTab(name) {
  document.querySelectorAll(".tab").forEach((button) => button.classList.toggle("active", button.dataset.tab === name));
  el("codeBlock").hidden = name !== "code";
  const toolbar = el("codeToolbar");
  if (toolbar) toolbar.hidden = name !== "code";
  el("reportBlock").hidden = name !== "report";
  el("logBlock").hidden = name !== "log";
}

function currentAlgorithm() {
  return state.catalog.algorithms.find((algorithm) => algorithm.id === el("algorithmSelect").value);
}

function currentDataset() {
  return state.catalog.datasets.find((dataset) => dataset.id === el("datasetSelect").value);
}

function chainEntry(id) {
  return (state.catalog.preprocessors || []).find((item) => item.id === id);
}

function addChainStep() {
  const id = el("preprocessorSelect").value;
  if (!id || id === "none") return;
  const entry = chainEntry(id);
  state.chain.push({ id, params: { ...(entry?.params || {}) } });
  renderChain();
  renderPipeline();
  scheduleCodePreview();
}

function renderChain() {
  el("chain").innerHTML = state.chain
    .map((step, index) => {
      const entry = chainEntry(step.id);
      const inputs = Object.entries(step.params)
        .map(([key, value]) => {
          const isNum = typeof value === "number";
          const inputType = isNum ? 'type="number" step="any"' : 'type="text"';
          return `<label>${escapeHtml(key.replaceAll("_", " "))}<input data-step="${index}" data-key="${escapeHtml(key)}" data-ptype="${isNum ? "number" : "text"}" ${inputType} value="${escapeHtml(value)}"></label>`;
        })
        .join("");
      return `<div class="chain-step"><header><span>${index + 1}. ${escapeHtml(entry?.name || step.id)}</span>`
        + `<button type="button" class="secondary" data-remove="${index}" title="remove step">×</button></header>`
        + `<div class="param-grid">${inputs}</div></div>`;
    })
    .join("");
}

function onChainInput(event) {
  const input = event.target;
  if (input.dataset.step === undefined) return;
  if (input.dataset.ptype === "number") {
    const num = Number(input.value);
    if (!Number.isNaN(num)) {
      state.chain[Number(input.dataset.step)].params[input.dataset.key] = num;
      scheduleCodePreview();
    }
  } else {
    state.chain[Number(input.dataset.step)].params[input.dataset.key] = input.value;
    scheduleCodePreview();
  }
}

function onChainClick(event) {
  const button = event.target.closest("[data-remove]");
  if (!button) return;
  state.chain.splice(Number(button.dataset.remove), 1);
  renderChain();
  renderPipeline();
  scheduleCodePreview();
}

function renderTools() {
  el("analyzerSelect").innerHTML = (state.catalog.analyzers || [])
    .filter((item) => item.enabled !== false)
    .map((item) => `<option value="${escapeHtml(item.id)}">${escapeHtml(item.name)}</option>`)
    .join("");
  renderAnalyzerParams();
  el("distanceSelect").innerHTML = (state.catalog.distances || [])
    .filter((item) => item.enabled !== false)
    .map((item) => `<option value="${escapeHtml(item.id)}">${escapeHtml(item.name || item.id)}</option>`)
    .join("");
}

function renderAnalyzerParams() {
  const analyzer = (state.catalog.analyzers || []).find((item) => item.id === el("analyzerSelect").value);
  el("analyzerParams").innerHTML = Object.entries(analyzer?.params || {})
    .map(([key, value]) => `<label>${escapeHtml(key.replaceAll("_", " "))}<input data-analyzer-param="${escapeHtml(key)}" type="number" step="any" value="${escapeHtml(value)}"></label>`)
    .join("");
}

function showToolResult(title, summary, tableHtml, raw) {
  state.result = null;
  updateCompareControls();
  el("runMeta").textContent = title;
  el("metrics").innerHTML = summary;
  el("tableWrap").innerHTML = tableHtml;
  el("logBlock").textContent = JSON.stringify(raw, null, 2);
  showTab("log");
}

function metricCards(metrics) {
  return Object.entries(metrics || {})
    .map(([name, value]) => `<div class="metric"><span>${escapeHtml(name)}</span><strong>${escapeHtml(formatValue(value))}</strong></div>`)
    .join("");
}

function kvTable(rows) {
  return `<table class="kv-table"><tbody>${rows
    .map(([key, value]) => `<tr><th>${escapeHtml(key)}</th><td>${escapeHtml(compactValue(value))}</td></tr>`)
    .join("")}</tbody></table>`;
}

function compactValue(value) {
  if (Array.isArray(value)) {
    const shown = value.slice(0, 12).map((item) => (typeof item === "number" ? formatValue(item) : JSON.stringify(item)));
    return `[${shown.join(", ")}${value.length > 12 ? `, … (${value.length} values)` : ""}]`;
  }
  if (typeof value === "number") return formatValue(value);
  if (value && typeof value === "object") return JSON.stringify(value);
  return String(value);
}

async function evaluateLastRun() {
  const runId = state.lastRunId;
  const metrics = selectedMetrics();
  if (!runId) {
    renderError("Run an experiment first; Evaluate re-scores that run.");
    return;
  }
  const result = await submitRun("api/evaluate", { run_id: runId, metrics }, "Evaluating", "evaluateButton");
  if (!result) return;
  showToolResult(`Evaluate · ${result.task || ""}`, metricCards(result.metrics), `<p>${escapeHtml(result.source || "saved run")}</p>`, result);
  setStatus("Complete");
}

async function analyzeDataset() {
  const params = {};
  document.querySelectorAll("[data-analyzer-param]").forEach((input) => {
    params[input.dataset.analyzerParam] = Number(input.value);
  });
  const spec = { analyzer_id: el("analyzerSelect").value, dataset_id: el("datasetSelect").value, params };
  const result = await submitRun("api/analyze", spec, "Analyzing", "analyzeButton");
  if (!result) return;
  const estimates = result.estimates || {};
  const scalars = Object.entries(estimates).filter(([, value]) => !Array.isArray(value) && typeof value !== "object");
  showToolResult(
    `Analyze · ${result.analyzer?.name} on ${result.dataset?.name}`,
    metricCards(Object.fromEntries(scalars)),
    kvTable(Object.entries(estimates)),
    result
  );
  setStatus("Complete");
}

async function computeDistances() {
  const metrics = [...el("distanceSelect").selectedOptions].map((option) => option.value);
  const spec = { dataset_id: el("datasetSelect").value, metrics, max_instances: Number(el("distMaxInstances").value) || 10 };
  const result = await submitRun("api/dist", spec, "Computing distances", "distButton");
  if (!result) return;
  const summary = (result.results || [])
    .map((row) => `<div class="metric"><span>${escapeHtml(row.metric)} (mean)</span><strong>${escapeHtml(formatValue(row.mean))}</strong></div>`)
    .join("");
  const tables = (result.results || [])
    .map((row) => {
      const body = (row.matrix || [])
        .map((line, i) => `<tr><th>${escapeHtml(row.instance_ids?.[i] ?? i)}</th>${line.map((value) => `<td>${escapeHtml(formatValue(value))}</td>`).join("")}</tr>`)
        .join("");
      return `<h4>${escapeHtml(row.metric)} · ${escapeHtml(row.shape?.join("×"))}</h4><div style="overflow:auto"><table class="kv-table matrix"><tbody>${body}</tbody></table></div>`;
    })
    .join("");
  showToolResult(`Distances · ${result.dataset_name}`, summary, tables, result);
  setStatus("Complete");
}

function currentPreprocessor() {
  return (state.catalog.preprocessors || []).find((item) => item.id === el("preprocessorSelect").value);
}

function setStatus(text) {
  el("statusPill").textContent = text;
}

function showProgress(text) {
  const bar = el("progressBar");
  if (bar) bar.hidden = false;
  if (text) setStatus(text);
}

function hideProgress() {
  const bar = el("progressBar");
  if (bar) bar.hidden = true;
}

function formatValue(value) {
  if (typeof value === "number") {
    if (!Number.isFinite(value)) return "—";
    if (Math.abs(value) >= 100) return value.toFixed(2);
    if (Math.abs(value) >= 1) return value.toFixed(4);
    return value.toPrecision(4);
  }
  return String(value);
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (char) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    "\"": "&quot;",
    "'": "&#039;",
  }[char]));
}

init().catch((error) => {
  setStatus("Error");
  renderError(String(error));
});
