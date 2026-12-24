const COMPARE_PALETTE = [
  "#10a37f",
  "#2563eb",
  "#dc2626",
  "#d97706",
  "#7c3aed",
  "#0f766e",
  "#db2777",
  "#475569",
];

const CLUSTER_PALETTE = [
  "#2563eb",
  "#10a37f",
  "#d97706",
  "#7c3aed",
  "#dc2626",
  "#0f766e",
  "#0d0d0d",
  "#db2777",
];

const SUBTYPE_OPTIONS_BY_TASK = {
  anomaly_detection: {
    label: "Detector type",
    options: [
      { value: "all", label: "All anomaly detectors" },
      { value: "point_anomaly", label: "Point & statistical" },
      { value: "deep_anomaly", label: "Deep learning" },
      { value: "collective_anomaly", label: "Collective anomaly" },
    ],
  },
  segmentation: {
    label: "Method type",
    options: [
      { value: "all", label: "All segmentation & CP" },
      { value: "change_point", label: "Change-point detection" },
      { value: "segmentation", label: "Time-series segmentation" },
    ],
  },
};

const DATASET_SOURCE_GROUPS = [
  { key: "local", label: "Built-in (Offline)" },
  { key: "synthetic", label: "Synthetic Lab" },
  { key: "custom", label: "Uploaded CSV" },
  { key: "ucr_uea", label: "UCR/UEA Archive (Online)" },
  { key: "huggingface", label: "Hugging Face (Online)" },
  { key: "tsb_uad", label: "TSB-UAD Benchmark" },
];

const state = {
  catalog: null,
  chain: [],
  models: [],
  result: null,
  lastRunId: null,
  datasetInfo: null,
  datasetInfoCache: {},
  chartDisplayStart: 0,
  splitDirty: false,
  dragActive: null,
  rollingActiveIdx: 0,
  rollingViewMode: "inspect",
  rollingPlayTimer: null,
  rollingBarHitRects: [],
  view: { start: 0, length: 0 },
  viewKey: null,
  extraParamOverrides: {},
  currentCode: "",
  previousCode: null,
  previewTimer: null,
  previewSeq: 0,
  pinnedRuns: [],
  pinnedKey: null,
  pinnedLabel: "",
  busy: false,
  progressTimer: null,
  progressStartMs: 0,
  progressLabel: "",
  progressButtonId: null,
};

const el = (id) => document.getElementById(id);

async function init() {
  if ("scrollRestoration" in history) {
    history.scrollRestoration = "manual";
  }
  window.scrollTo(0, 0);
  showProgress("Loading Studio", "Loading full estimator catalog and datasets…");
  const response = await fetch("api/catalog?fast=1");
  if (!response.ok) {
    hideProgress();
    throw new Error(`Failed to load catalog (HTTP ${response.status})`);
  }
  state.catalog = await response.json();
  updateCatalogPill();
  renderCatalog();
  renderTools();
  await refreshModels();
  window.scrollTo(0, 0);
  setTimeout(() => window.scrollTo(0, 0), 0);
  bindEvents();
  const { shouldAutorun } = applyUrlParams();
  updateCompareControls();
  fetchDatasetInfo(el("datasetSelect").value);
  updateDataConfigSummary();
  await fetchCodePreview({ highlightDiff: false });
  if (shouldAutorun) {
    await runExperiment();
  } else {
    hideProgress();
    setStatus("Ready", "ok");
    updateEmptyOverlay();
  }
  if (state.catalog?.catalog_mode === "fast" && state.catalog?.full_catalog_status === "loading") {
    pollFullCatalogUntilReady();
  }
}

function updateCatalogPill() {
  const pill = el("catalogPill");
  if (!pill || !state.catalog) return;
  const nonLegacy = (state.catalog.algorithms || []).filter((a) => !a.legacy);
  const enabledCount = nonLegacy.filter((a) => a.enabled).length;
  const totalCount = nonLegacy.length;
  pill.hidden = false;
  if (state.catalog.catalog_mode === "full") {
    const isLive = state.catalog.catalog_source === "live";
    pill.textContent = `${enabledCount} / ${totalCount} models`;
    pill.disabled = isLive || state.catalog.full_catalog_status === "loading";
    pill.title = isLive
      ? `Full live sktime catalog loaded (${enabledCount} enabled of ${totalCount})`
      : `Full catalog ready (${enabledCount} enabled of ${totalCount} via live env check). Click to re-scan sktime registry.`;
  } else if (state.catalog.full_catalog_status === "loading") {
    pill.textContent = `${enabledCount} models · loading full catalog…`;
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
    if (
      state.catalog?.catalog_source !== "live" &&
      state.catalog?.full_catalog_status !== "loading"
    ) {
      warmFullCatalogInBackground();
    }
  });
  ["taskSelect", "sourceSelect", "datasetSelect", "preprocessorSelect", "algorithmSelect"].forEach((id) => {
    el(id).addEventListener("change", () => {
      if (id === "taskSelect" || id === "algorithmSelect") {
        state.extraParamOverrides = {};
      }
      if (id === "taskSelect") {
        el("algoSearch").value = "";
        if (el("datasetSearch")) el("datasetSearch").value = "";
      }
      if (id === "taskSelect" || id === "sourceSelect" || id === "algorithmSelect") {
        refreshOptions();
      }
      if (id === "taskSelect") {
        state.chain = [];
        renderChain();
        renderPreprocessorOptions();
        renderModelOptions();
        const nextTask = el("taskSelect").value;
        if (nextTask === "forecasting" || nextTask === "anomaly_detection" || nextTask === "segmentation") {
          if (el("synTask")) el("synTask").value = nextTask;
          if (el("csvTask")) el("csvTask").value = nextTask;
        }
      }
      if (id !== "datasetSelect" && id !== "preprocessorSelect") {
        renderParams();
      }
      if (id === "taskSelect" || id === "datasetSelect") {
        stopRollingPlay();
        state.rollingActiveIdx = 0;
        state.chartDisplayStart = 0;
        state.splitDirty = false;
        updateApplyButton();
      }
      if (id === "taskSelect" || id === "datasetSelect" || id === "sourceSelect") {
        fetchDatasetInfo(el("datasetSelect").value);
      }
      updateDataConfigSummary();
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
    updateDataConfigSummary();
    renderPipeline();
    scheduleCodePreview();
  });

  ["params", "sliceParams", "splitParams", "evalParams"].forEach((id) => {
    const container = el(id);
    if (!container) return;
    const onFieldChange = (ev) => {
      if (id === "sliceParams" || id === "splitParams") {
        state.splitDirty = Boolean(state.result);
      }
      if (ev.target?.dataset?.eval === "context_window") {
        const g = getSplitStudioGeometry();
        const cw = Number(ev.target.value || 0);
        if (g.mode === "series") {
          state.chartDisplayStart = cw > 0 ? Math.max(0, g.splitIdx - cw - g.sliceStart) : 0;
        }
        updateDataConfigSummary();
        applyLiveChartDisplayStart();
        renderPipeline();
        scheduleCodePreview();
        return;
      }
      updateDataConfigSummary();
      renderPipeline();
      scheduleCodePreview();
    };
    container.addEventListener("input", onFieldChange);
    container.addEventListener("change", onFieldChange);
  });
  el("slicePresets")?.addEventListener("click", onSlicePresetClick);
  el("splitPresets")?.addEventListener("click", onSplitPresetClick);
  el("resetDataConfigButton")?.addEventListener("click", resetDataConfig);
  el("studioQuickPresets")?.addEventListener("click", onStudioQuickPresetClick);
  el("studioResetSplitBtn")?.addEventListener("click", resetDataConfig);
  el("studioApplyRunBtn")?.addEventListener("click", () => {
    state.splitDirty = false;
    updateApplyButton();
    runExperiment();
  });
  el("studioEvalModeTabs")?.addEventListener("click", onStudioEvalModeClick);
  el("kfoldTrack")?.addEventListener("click", (ev) => {
    const cell = ev.target.closest("[data-fold-idx]");
    if (!cell) return;
    stopRollingPlay();
    const fIdx = Number(cell.dataset.foldIdx);
    const kind = state.result?.series?.kind;
    if (kind === "kfold_classification" || kind === "kfold_regression") {
      setRollingWindowIndex(fIdx);
    } else {
      state.rollingActiveIdx = fIdx;
      renderSplitStudio();
    }
  });
  ["studioRollingWindow", "studioRollingHorizon", "studioRollingStride"].forEach((id) => {
    el(id)?.addEventListener("input", onStudioRollingInput);
    el(id)?.addEventListener("change", onStudioRollingInput);
  });
  el("rollPrevBtn")?.addEventListener("click", () => stepRollingWindow(-1));
  el("rollNextBtn")?.addEventListener("click", () => stepRollingWindow(1));
  el("rollPlayBtn")?.addEventListener("click", toggleRollingPlay);
  el("rollWindowRange")?.addEventListener("input", (ev) => {
    stopRollingPlay();
    setRollingWindowIndex(Number(ev.target.value));
  });
  el("rollViewModes")?.addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-roll-view]");
    if (!btn) return;
    state.rollingViewMode = btn.dataset.rollView;
    syncRollingBar();
    renderChart();
  });
  el("chart")?.addEventListener("click", onChartCanvasClick);
  el("tableWrap")?.addEventListener("click", (ev) => {
    const row = ev.target.closest("tr[data-rolling-idx]");
    if (!row) return;
    stopRollingPlay();
    setRollingWindowIndex(Number(row.dataset.rollingIdx));
  });
  el("chartStartInput")?.addEventListener("input", onChartStartInput);
  el("viewStartFullBtn")?.addEventListener("click", () => setChartViewStartMode("full"));
  el("viewStartFocusBtn")?.addEventListener("click", () => setChartViewStartMode("focus"));
  bindSplitStudioDragHandles();
  el("metricsSelect").addEventListener("change", () => scheduleCodePreview());

  el("runButton").addEventListener("click", runExperiment);
  el("emptyRunButton")?.addEventListener("click", runExperiment);
  el("dismissErrorBtn")?.addEventListener("click", () => {
    const banner = el("errorBanner");
    if (banner) banner.hidden = true;
  });
  el("toggleCodeButton")?.addEventListener("click", () => {
    const shell = el("studioShell");
    const btn = el("toggleCodeButton");
    if (!shell || !btn) return;
    const hidden = shell.classList.toggle("code-hidden");
    btn.setAttribute("aria-pressed", hidden ? "false" : "true");
    setTimeout(() => renderChart(), 40);
  });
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
  el("datasetSearch")?.addEventListener("input", () => {
    refreshOptions();
    fetchDatasetInfo(el("datasetSelect").value);
    updateDataConfigSummary();
    renderPipeline();
    scheduleCodePreview();
  });
  el("detectorSubtypeSelect").addEventListener("change", () => {
    refreshOptions();
    renderParams();
    renderPipeline();
    scheduleCodePreview();
  });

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
    syncViewStartFromMainChart();
    renderChart();
    renderSplitStudio();
  });
  el("viewLength").addEventListener("input", () => {
    const total = state.result?.series?.points?.length || 1;
    state.view.length = Math.max(1, Math.min(Number(el("viewLength").value) || 1, total));
    state.view.start = Math.min(state.view.start, total - state.view.length);
    syncViewStartFromMainChart();
    renderChart();
    renderSplitStudio();
  });

  let resizeTimer;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      renderSplitStudio();
      if (state.result) renderChart();
    }, 120);
  });
}

function escapeSelectorValue(value) {
  if (typeof CSS !== "undefined" && typeof CSS.escape === "function") {
    return CSS.escape(value);
  }
  return String(value).replace(/["\\]/g, "\\$&");
}

function applyParamValues(paramMap) {
  if (!paramMap || typeof paramMap !== "object") return;
  const unmatched = {};
  Object.entries(paramMap).forEach(([key, value]) => {
    const escaped = escapeSelectorValue(key);
    const target =
      document.querySelector(`[data-param="${escaped}"]`) ||
      document.querySelector(`[data-extra="${escaped}"]`) ||
      document.querySelector(`[data-eval="${escaped}"]`);
    if (!target) {
      unmatched[key] = value;
      return;
    }
    const strVal =
      Array.isArray(value)
        ? value.join(",")
        : value === null || value === undefined
        ? ""
        : String(value);
    target.value = strVal;
  });
  state.extraParamOverrides = { ...state.extraParamOverrides, ...unmatched };
}

function parseJsonQueryParam(raw) {
  if (!raw) return null;
  try {
    return JSON.parse(raw);
  } catch (_err) {
    return null;
  }
}

function applyUrlParams() {
  const qs = new URLSearchParams(window.location.search);
  const task = qs.get("task");
  const dataset = qs.get("dataset");
  const algorithm = qs.get("algorithm");
  const pre = qs.get("pre");
  const preprocessorsRaw = qs.get("preprocessors");
  const paramsRaw = qs.get("params");
  const evalParamsRaw = qs.get("eval_params");
  const autorun = qs.get("autorun");

  state.extraParamOverrides = {};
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
    const legacySegId = algorithm.startsWith("registered-anomaly_detection-")
      ? "registered-segmentation-" + algorithm.slice("registered-anomaly_detection-".length)
      : null;
    const entry = (state.catalog.algorithms || []).find(
      (a) => (a.id === algorithm || (legacySegId && a.id === legacySegId)) && a.enabled
    );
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

  const parsedPre = parseJsonQueryParam(preprocessorsRaw);
  if (Array.isArray(parsedPre)) {
    state.chain = [];
    parsedPre.forEach((step) => {
      const pid = typeof step === "string" ? step : step?.id;
      const pparams = typeof step === "object" && step?.params ? step.params : {};
      const entry = chainEntry(pid);
      if (entry && entry.enabled) {
        state.chain.push({ id: entry.id, params: { ...(entry.params || {}), ...pparams } });
      }
    });
    renderChain();
    customOverride = true;
  } else if (pre !== null) {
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

  if (algorithmOrTaskChanged || customOverride) {
    renderParams();
  }

  const parsedParams = parseJsonQueryParam(paramsRaw);
  if (parsedParams && typeof parsedParams === "object") {
    applyParamValues(parsedParams);
    customOverride = true;
  }
  const parsedEval = parseJsonQueryParam(evalParamsRaw);
  if (parsedEval && typeof parsedEval === "object") {
    applyParamValues(parsedEval);
    customOverride = true;
  }

  if (customOverride) {
    updateDataConfigSummary();
    renderPipeline();
  }

  // Always auto-run on deep links or default open unless explicitly ?autorun=0
  const shouldAutorun = autorun !== "0" && autorun !== "false";
  return { shouldAutorun };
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
  const preSec = el("preprocessSection");
  if (preSec) {
    preSec.hidden = preprocessors.length <= 1;
  }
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
  const legacyWrap = el("legacyToggleWrap");
  if (legacyWrap) {
    legacyWrap.hidden = task !== "anomaly_detection" || (!showLegacy && hiddenLegacyCount === 0);
  }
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
  const subtypeSelect = el("detectorSubtypeSelect");
  const subtypeCfg = SUBTYPE_OPTIONS_BY_TASK[task] || null;
  if (subtypeWrap && subtypeSelect) {
    subtypeWrap.hidden = !subtypeCfg;
    if (subtypeCfg) {
      if (el("subtypeLabel")) el("subtypeLabel").textContent = subtypeCfg.label;
      if (subtypeSelect.dataset.task !== task) {
        const prevSub = subtypeSelect.value;
        subtypeSelect.innerHTML = subtypeCfg.options
          .map((opt) => `<option value="${escapeHtml(opt.value)}">${escapeHtml(opt.label)}</option>`)
          .join("");
        subtypeSelect.dataset.task = task;
        subtypeSelect.value = subtypeCfg.options.some((o) => o.value === prevSub) ? prevSub : "all";
      }
      const subtype = subtypeSelect.value || "all";
      if (subtype !== "all") {
        visibleAlgorithms = visibleAlgorithms.filter((algorithm) => (algorithm.subtype || "other") === subtype);
      }
    }
  }
  const query = (el("algoSearch")?.value || "").trim().toLowerCase();
  if (query) {
    visibleAlgorithms = visibleAlgorithms.filter((algorithm) => algorithm.name.toLowerCase().includes(query));
  }
  const enabledAlgorithms = visibleAlgorithms.filter((algorithm) => algorithm.enabled);
  const disabledAlgorithms = visibleAlgorithms.filter((algorithm) => !algorithm.enabled);
  const algoParts = enabledAlgorithms.map(
    (algorithm) => `<option value="${escapeHtml(algorithm.id)}">${escapeHtml(algorithm.name)}</option>`
  );
  if (disabledAlgorithms.length) {
    const shownDisabled = query ? disabledAlgorithms : disabledAlgorithms.slice(0, 40);
    const disabledOpts = shownDisabled
      .map(
        (algorithm) =>
          `<option value="${escapeHtml(algorithm.id)}" disabled>${escapeHtml(algorithm.name)} — ${escapeHtml(algorithm.disabled_reason || "unavailable")}</option>`
      )
      .join("");
    algoParts.push(
      `<optgroup label="Requires optional package (${disabledAlgorithms.length})">${disabledOpts}</optgroup>`
    );
  }
  el("algorithmSelect").innerHTML = algoParts.join("");
  if ([...el("algorithmSelect").options].some((option) => option.value === previousAlgorithm && !option.disabled)) {
    el("algorithmSelect").value = previousAlgorithm;
  }

  const algorithmId = el("algorithmSelect").value;
  const compatibleIds = new Set(
    state.catalog.compatibility
      .filter((row) => row.task === task && row.algorithm_id === algorithmId)
      .map((row) => row.dataset_id)
  );
  let allTaskDatasets = state.catalog.datasets.filter(
    (dataset) => dataset.task === task && (compatibleIds.size === 0 || compatibleIds.has(dataset.id))
  );
  if (source !== "all") {
    allTaskDatasets = allTaskDatasets.filter((dataset) => dataset.source === source);
  }
  const dsSearchInput = el("datasetSearch");
  if (dsSearchInput) {
    dsSearchInput.hidden = allTaskDatasets.length <= 8;
    if (dsSearchInput.hidden) dsSearchInput.value = "";
  }
  const dsQuery = (dsSearchInput?.value || "").trim().toLowerCase();
  const datasets = dsQuery
    ? allTaskDatasets.filter(
        (dataset) =>
          dataset.name.toLowerCase().includes(dsQuery) ||
          dataset.id.toLowerCase().includes(dsQuery) ||
          String(dataset.ucr_name || "").toLowerCase().includes(dsQuery)
      )
    : allTaskDatasets;

  const formatDatasetOption = (dataset) => {
    const badge =
      dataset.source === "huggingface"
        ? " (HF online)"
        : dataset.source === "ucr_uea" && dataset.n_classes
        ? ` (${dataset.n_classes} cls · ${dataset.n_instances_train}/${dataset.n_instances_test})`
        : dataset.source === "synthetic"
        ? " (synthetic)"
        : dataset.source === "custom"
        ? " (CSV)"
        : "";
    return `<option value="${escapeHtml(dataset.id)}">${escapeHtml(dataset.name)}${badge}</option>`;
  };

  const sourcesPresent = new Set(datasets.map((d) => d.source || "local"));
  if (sourcesPresent.size > 1) {
    const grouped = [];
    const seenIds = new Set();
    DATASET_SOURCE_GROUPS.forEach((grp) => {
      const members = datasets.filter((d) => (d.source || "local") === grp.key);
      if (members.length) {
        members.forEach((m) => seenIds.add(m.id));
        grouped.push(
          `<optgroup label="${escapeHtml(grp.label)} (${members.length})">${members.map(formatDatasetOption).join("")}</optgroup>`
        );
      }
    });
    const rest = datasets.filter((d) => !seenIds.has(d.id));
    if (rest.length) {
      grouped.push(
        `<optgroup label="Other (${rest.length})">${rest.map(formatDatasetOption).join("")}</optgroup>`
      );
    }
    el("datasetSelect").innerHTML = grouped.join("");
  } else {
    el("datasetSelect").innerHTML = datasets.map(formatDatasetOption).join("");
  }

  if (previousDataset && [...el("datasetSelect").options].some((option) => option.value === previousDataset)) {
    el("datasetSelect").value = previousDataset;
  }
  const localCount = allTaskDatasets.filter((d) => d.source === "local").length;
  const ucrCount = allTaskDatasets.filter((d) => d.source === "ucr_uea").length;
  const dsBreakdown =
    ucrCount > 0 ? ` (${localCount} built-in, ${ucrCount} UCR/UEA)` : "";
  el("compatHint").textContent = `${datasets.length}${dsQuery ? ` / ${allTaskDatasets.length}` : ""} datasets${dsBreakdown} · ${enabledAlgorithms.length} enabled models.`;
  renderPipeline();
}

async function fetchDatasetInfo(datasetId) {
  if (!datasetId) {
    state.datasetInfo = null;
    renderDatasetInfoBar();
    updateDataConfigSummary();
    return;
  }
  if (state.datasetInfoCache[datasetId]) {
    state.datasetInfo = state.datasetInfoCache[datasetId];
    renderDatasetInfoBar();
    renderDataPresets();
    updateDataConfigSummary();
    return;
  }
  try {
    const resp = await fetch(`api/dataset/info?dataset_id=${encodeURIComponent(datasetId)}`);
    if (!resp.ok) return;
    const payload = await resp.json();
    if (el("datasetSelect")?.value !== datasetId) return;
    if (payload.status === "ok") {
      state.datasetInfoCache[datasetId] = payload;
      state.datasetInfo = payload;
      renderDatasetInfoBar();
      renderDataPresets();
      updateDataConfigSummary();
      renderPipeline(state.result);
    }
  } catch (_err) {
    // Non-fatal metadata lookup
  }
}

function renderDatasetInfoBar() {
  const box = el("datasetSizeInfo");
  if (!box) return;
  const info = state.datasetInfo;
  if (!info) {
    box.hidden = true;
    return;
  }
  const parts = [];
  if (info.length !== undefined) {
    parts.push(`Length: ${info.length.toLocaleString()} pts`);
  }
  if (info.positives !== undefined) {
    parts.push(info.task === "segmentation" ? `True CPs: ${info.positives}` : `Anomalies: ${info.positives}`);
  }
  if (info.train_instances !== undefined && info.test_instances !== undefined) {
    parts.push(`Official: ${info.train_instances} train / ${info.test_instances} test`);
  }
  if (info.series_length !== undefined) {
    parts.push(`Series len: ${info.series_length}`);
  }
  if (info.n_classes !== undefined) {
    parts.push(`Classes: ${info.n_classes}`);
  }
  if (info.n_vars !== undefined) {
    parts.push(`Vars: ${info.n_vars}`);
  }
  if (info.online && !parts.length) {
    parts.push("Online dataset (fetched on run)");
  }
  box.textContent = parts.join(" · ");
  box.hidden = parts.length === 0;
}

function renderEvalSpecInput(spec, algorithm) {
  const label = spec.name.replaceAll("_", " ");
  const title = escapeHtml(spec.help || "");
  if (spec.type === "choice") {
    const options = spec.choices
      .map(
        (choice) =>
          `<option value="${escapeHtml(choice)}"${choice === spec.default ? " selected" : ""}>${escapeHtml(choice)}</option>`
      )
      .join("");
    return `<label title="${title}">${escapeHtml(label)}<select data-eval="${escapeHtml(spec.name)}" data-default="${escapeHtml(spec.default)}">${options}</select></label>`;
  }
  let defVal = spec.default;
  if (
    algorithm?.params &&
    Object.prototype.hasOwnProperty.call(algorithm.params, spec.name) &&
    algorithm.params[spec.name] !== null &&
    algorithm.params[spec.name] !== undefined
  ) {
    defVal = algorithm.params[spec.name];
  }
  const shown = defVal === null || defVal === undefined ? "" : defVal;
  const placeholder = spec.name === "slice_start" ? "0" : spec.name === "slice_end" ? "end" : "unset";
  return `<label title="${title}">${escapeHtml(label)}<input data-eval="${escapeHtml(spec.name)}" data-default="${escapeHtml(shown)}" type="number" step="any" value="${escapeHtml(shown)}" placeholder="${placeholder}"></label>`;
}

function renderParams() {
  const task = el("taskSelect").value;
  const algorithm = currentAlgorithm();
  const algorithmParams = algorithm?.params || {};
  // Keep slice & split knobs (e.g. horizon, context_window) in their dedicated Data Config
  // / View panels so they are never duplicated inside Algorithm hyperparameters.
  const dedicatedEvalNames = new Set(
    ((state.catalog.eval_param_specs || {})[task] || [])
      .filter((spec) => spec.group === "slice" || spec.group === "split" || spec.name === "context_window")
      .map((spec) => spec.name)
  );
  const algorithmInputs = Object.entries(algorithmParams)
    .filter(([key]) => !dedicatedEvalNames.has(key))
    .map(([key, value]) => {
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
  renderDataPresets();
  updateDataConfigSummary();
}

function renderEvalParams(algorithm) {
  const task = el("taskSelect").value;
  const knownAlgoParams = new Set(
    [...document.querySelectorAll("#params [data-param]")].map((inp) => inp.dataset.param)
  );
  const allSpecs = (state.catalog.eval_param_specs || {})[task] || [];
  const sliceSpecs = allSpecs.filter((s) => s.group === "slice");
  const splitSpecs = allSpecs.filter((s) => s.group === "split");
  const extraEvalSpecs = allSpecs.filter(
    (s) => s.group !== "slice" && s.group !== "split" && !knownAlgoParams.has(s.name)
  );

  // Preserve user-entered slice/split values when switching algorithms within the same task
  const prevValues = {};
  if (el("dataConfigPanel")?.dataset.task === task) {
    document.querySelectorAll("#sliceParams [data-eval], #splitParams [data-eval]").forEach((inp) => {
      if (inp.value !== inp.dataset.default) {
        prevValues[inp.dataset.eval] = inp.value;
      }
    });
  }
  if (el("dataConfigPanel")) el("dataConfigPanel").dataset.task = task;

  if (el("sliceSection")) el("sliceSection").hidden = sliceSpecs.length === 0;
  if (el("sliceParams")) {
    el("sliceParams").innerHTML = sliceSpecs.map((s) => renderEvalSpecInput(s, algorithm)).join("");
  }

  if (el("splitSection")) el("splitSection").hidden = splitSpecs.length === 0;
  if (el("splitParams")) {
    el("splitParams").innerHTML = splitSpecs.map((s) => renderEvalSpecInput(s, algorithm)).join("");
  }

  Object.entries(prevValues).forEach(([key, val]) => {
    const inp = document.querySelector(`[data-eval="${escapeSelectorValue(key)}"]`);
    if (inp) inp.value = val;
  });

  if (el("evalParams")) {
    el("evalParams").innerHTML = extraEvalSpecs.map((s) => renderEvalSpecInput(s, algorithm)).join("");
  }
  const hasMetrics = (state.catalog.metrics || []).some((m) => m.task === task);
  if (el("evalDetails")) el("evalDetails").hidden = extraEvalSpecs.length === 0 && !hasMetrics;
}

function renderDataPresets() {
  const task = el("taskSelect")?.value;
  const info = state.datasetInfo;
  const sliceWrap = el("slicePresets");
  if (sliceWrap) {
    if (task === "classification" || task === "regression" || task === "clustering") {
      sliceWrap.innerHTML = [
        `<button type="button" class="chip-btn" data-slice-preset="full">All</button>`,
        `<button type="button" class="chip-btn" data-slice-preset="cap:100">100</button>`,
        `<button type="button" class="chip-btn" data-slice-preset="cap:300">300</button>`,
      ].join("");
    } else {
      const len = info?.length || 0;
      const buttons = [`<button type="button" class="chip-btn" data-slice-preset="full">Full</button>`];
      if (!len || len > 100) {
        const half = len ? Math.floor(len / 2) : 200;
        buttons.push(`<button type="button" class="chip-btn" data-slice-preset="first:${half}">First ${len ? "50%" : "200"}</button>`);
        buttons.push(`<button type="button" class="chip-btn" data-slice-preset="last:${Math.min(500, half || 500)}">Last ${len ? Math.min(500, half) : 500}</button>`);
      }
      sliceWrap.innerHTML = buttons.join("");
    }
  }
  const splitWrap = el("splitPresets");
  if (splitWrap) {
    if (task === "forecasting") {
      splitWrap.innerHTML = [
        `<button type="button" class="chip-btn" data-split-preset="fc:h12">h=12</button>`,
        `<button type="button" class="chip-btn" data-split-preset="fc:h24">h=24</button>`,
        `<button type="button" class="chip-btn" data-split-preset="fc:80/20">80/20</button>`,
        `<button type="button" class="chip-btn" data-split-preset="fc:70/30">70/30</button>`,
      ].join("");
    } else if (task === "classification" || task === "regression" || task === "clustering") {
      splitWrap.innerHTML = [
        `<button type="button" class="chip-btn" data-split-preset="panel:official">Official</button>`,
        `<button type="button" class="chip-btn" data-split-preset="panel:80/20">80/20</button>`,
        `<button type="button" class="chip-btn" data-split-preset="panel:70/30">70/30</button>`,
      ].join("");
    } else if (task === "anomaly_detection") {
      splitWrap.innerHTML = [
        `<button type="button" class="chip-btn" data-split-preset="ad:full">Full</button>`,
        `<button type="button" class="chip-btn" data-split-preset="ad:50/50">50/50</button>`,
        `<button type="button" class="chip-btn" data-split-preset="ad:70/30">70/30</button>`,
      ].join("");
    } else {
      splitWrap.innerHTML = "";
    }
  }
}

function setEvalInput(name, value) {
  const inp = document.querySelector(`[data-eval="${escapeSelectorValue(name)}"]`);
  if (inp) inp.value = value === null || value === undefined ? "" : String(value);
}

function onSlicePresetClick(event) {
  const btn = event.target.closest("[data-slice-preset]");
  if (!btn) return;
  const preset = btn.dataset.slicePreset;
  if (preset === "full") {
    setEvalInput("slice_start", "");
    setEvalInput("slice_end", "");
    setEvalInput("max_samples", "");
  } else if (preset.startsWith("first:")) {
    setEvalInput("slice_start", 0);
    setEvalInput("slice_end", preset.split(":")[1]);
  } else if (preset.startsWith("last:")) {
    setEvalInput("slice_start", `-${preset.split(":")[1]}`);
    setEvalInput("slice_end", "");
  } else if (preset.startsWith("cap:")) {
    setEvalInput("max_samples", preset.split(":")[1]);
  }
  state.splitDirty = Boolean(state.result);
  updateDataConfigSummary();
  renderPipeline();
  scheduleCodePreview();
}

function onSplitPresetClick(event) {
  const btn = event.target.closest("[data-split-preset]");
  if (!btn) return;
  const preset = btn.dataset.splitPreset;
  if (preset === "roll:fixed36" || preset === "roll:fixed24") {
    const L = preset === "roll:fixed36" ? 36 : 24;
    setEvalInput("eval_mode", "rolling");
    setEvalInput("rolling_window", L);
  } else if (preset === "roll:expanding") {
    setEvalInput("eval_mode", "rolling");
    setEvalInput("rolling_window", "");
  } else if (preset === "roll:nonoverlap") {
    setEvalInput("eval_mode", "rolling");
    setEvalInput("rolling_stride", "");
  } else if (preset === "roll:stride1") {
    setEvalInput("eval_mode", "rolling");
    setEvalInput("rolling_stride", 1);
  } else if (preset === "fc:h12" || preset === "fc:h24") {
    setEvalInput("horizon", preset === "fc:h12" ? 12 : 24);
    setEvalInput("test_fraction", "");
    setEvalInput("train_fraction", "");
    setEvalInput("test_start_fraction", "");
    setEvalInput("test_end_fraction", "");
  } else if (preset === "fc:80/20" || preset === "fc:70/30") {
    setEvalInput("test_fraction", preset === "fc:80/20" ? 0.2 : 0.3);
    setEvalInput("train_fraction", "");
    setEvalInput("test_start_fraction", "");
    setEvalInput("test_end_fraction", "");
  } else if (preset === "panel:official") {
    setEvalInput("split_mode", "official");
    setEvalInput("test_fraction", "");
  } else if (preset === "panel:80/20" || preset === "panel:70/30") {
    setEvalInput("split_mode", "custom");
    setEvalInput("test_fraction", preset === "panel:80/20" ? 0.2 : 0.3);
  } else if (preset === "ad:full") {
    setEvalInput("train_fraction", "");
  } else if (preset === "ad:50/50" || preset === "ad:70/30") {
    setEvalInput("train_fraction", preset === "ad:50/50" ? 0.5 : 0.7);
  }
  state.splitDirty = Boolean(state.result);
  updateDataConfigSummary();
  renderPipeline();
  scheduleCodePreview();
}

function resetDataConfig() {
  document.querySelectorAll("#sliceParams [data-eval], #splitParams [data-eval]").forEach((inp) => {
    inp.value = inp.dataset.default ?? "";
  });
  setEvalInput("context_window", 0);
  stopRollingPlay();
  state.rollingActiveIdx = 0;
  state.chartDisplayStart = 0;
  state.chain = [];
  state.splitDirty = Boolean(state.result);
  renderChain();
  updateDataConfigSummary();
  applyLiveChartDisplayStart();
  renderPipeline();
  scheduleCodePreview();
}

function computeEffectiveSplitSummary() {
  const task = el("taskSelect")?.value;
  const ev = collectEvalParams();
  const info = state.datasetInfo;
  const parts = [];
  let customized = false;

  const s = ev.slice_start;
  const e = ev.slice_end;
  let effLen = info?.length ?? null;
  if (s !== undefined || e !== undefined) {
    customized = true;
    parts.push(`[${s ?? ""}:${e ?? ""}]`);
    if (effLen !== null) {
      const startIdx = s === undefined ? 0 : s < 0 ? Math.max(0, effLen + s) : Math.min(effLen, s);
      const endIdx = e === undefined ? effLen : e < 0 ? Math.max(0, effLen + e) : Math.min(effLen, e);
      effLen = Math.max(0, endIdx - startIdx);
    }
  }
  if (ev.max_samples !== undefined && task !== "causal") {
    customized = true;
    parts.push(`n≤${ev.max_samples}`);
  }

  let previewText = "";
  if (task === "forecasting") {
    const evalMode = String(document.querySelector('[data-eval="eval_mode"]')?.value || ev.eval_mode || "single");
    if (evalMode === "rolling") {
      customized = true;
      const h = ev.horizon ?? Number(document.querySelector('[data-eval="horizon"]')?.value || 12);
      const rw = ev.rolling_window;
      const rs = ev.rolling_stride;
      parts.push(`rolling${rw ? ` L=${rw}` : ""} H=${h}${rs ? ` S=${rs}` : ""}`);
      if (effLen) {
        const tf = ev.test_fraction ?? (ev.train_fraction ? 1 - ev.train_fraction : 0.2);
        const testLen = Math.round(effLen * tf);
        const stride = rs || h;
        const nWins = testLen >= h ? Math.floor((testLen - h) / Math.max(1, stride)) + 1 : 0;
        previewText = `Rolling (${rw ? `fixed L=${rw}` : "expanding"}) → H=${h}, S=${stride} · ${nWins} window${nWins === 1 ? "" : "s"}`;
      }
    } else if (ev.test_start_fraction !== undefined) {
      customized = true;
      parts.push(`region ${Math.round(ev.test_start_fraction * 100)}–${Math.round((ev.test_end_fraction || 1) * 100)}%`);
      if (effLen) {
        const ts = Math.round(effLen * ev.test_start_fraction);
        const te = Math.round(effLen * (ev.test_end_fraction || 1));
        const tr = ev.train_fraction ? Math.min(ts, Math.round(effLen * ev.train_fraction)) : ts;
        previewText = `Effective split → Train ${tr} pts · Test ${Math.max(0, te - ts)} pts (of ${effLen})`;
      }
    } else if (ev.test_fraction !== undefined) {
      customized = true;
      const pct = Math.round(ev.test_fraction * 100);
      parts.push(`${100 - pct}/${pct}`);
      if (effLen) {
        const te = Math.max(1, Math.min(effLen - 2, Math.round(effLen * ev.test_fraction)));
        const tr = ev.train_fraction ? Math.min(effLen - te, Math.round(effLen * ev.train_fraction)) : effLen - te;
        previewText = `Effective split → Train ${tr} pts · Test ${te} pts (of ${effLen})`;
      }
    } else if (ev.train_fraction !== undefined) {
      customized = true;
      const pct = Math.round(ev.train_fraction * 100);
      parts.push(`${pct}/${100 - pct}`);
      if (effLen) {
        const tr = Math.max(2, Math.min(effLen - 1, Math.round(effLen * ev.train_fraction)));
        previewText = `Effective split → Train ${tr} pts · Test ${effLen - tr} pts (of ${effLen})`;
      }
    } else {
      const h = ev.horizon ?? Number(document.querySelector('[data-eval="horizon"]')?.value || 12);
      parts.push(`h=${h}`);
      if (effLen) {
        const effH = effLen <= h + 1 ? Math.max(1, Math.floor(effLen / 4)) : h;
        previewText = `Effective split → Train ${effLen - effH} pts · Test ${effH} pts (of ${effLen})`;
      }
    }
  } else if (task === "classification" || task === "regression" || task === "clustering") {
    const sm = String(document.querySelector('[data-eval="split_mode"]')?.value || ev.split_mode || "official");
    if (sm === "kfold" && task !== "clustering") {
      customized = true;
      const k = ev.cv_folds ?? Number(document.querySelector('[data-eval="cv_folds"]')?.value || 5);
      parts.push(`${k}-Fold CV`);
      if (info?.total_instances) {
        const tot = ev.max_samples ? Math.min(info.total_instances, ev.max_samples) : info.total_instances;
        const va = Math.max(1, Math.round(tot / Math.max(2, k)));
        previewText = `${k}-Fold CV → ~${tot - va} train / ~${va} val per fold (seed=${ev.seed ?? 42})`;
      }
    } else if (sm === "custom" || ev.test_fraction !== undefined) {
      customized = true;
      const tf = ev.test_fraction ?? 0.2;
      const pct = Math.round(tf * 100);
      parts.push(`${100 - pct}/${pct}`);
      if (info?.total_instances) {
        const tot = ev.max_samples ? Math.min(info.total_instances, ev.max_samples) : info.total_instances;
        const te = Math.max(1, Math.round(tot * tf));
        previewText = `Custom split → Train ${tot - te} · Test ${te} (seed=${ev.seed ?? 42})`;
      }
    } else if (task === "clustering" && ev.fit_on === "all") {
      customized = true;
      parts.push("fit_on=all");
      previewText = "Fused train + test unsupervised clustering";
    } else if (info?.train_instances !== undefined) {
      parts.push(`${info.train_instances}/${info.test_instances}`);
      previewText = `Official split → Train ${info.train_instances} · Test ${info.test_instances}`;
    } else {
      parts.push("Official");
    }
  } else if (task === "anomaly_detection") {
    const adMode = String(document.querySelector('[data-eval="eval_mode"]')?.value || ev.eval_mode || "full");
    if (adMode === "rolling") {
      customized = true;
      const rw = ev.rolling_window;
      const rs = ev.rolling_step;
      parts.push(`rolling${rw ? ` L=${rw}` : ""}${rs ? ` H=${rs}` : ""}`);
      previewText = `Rolling anomaly (${rw ? `fixed L=${rw}` : "expanding"} → score chunks)`;
    } else if (adMode === "split" || (ev.train_fraction !== undefined && ev.train_fraction < 1) || ev.test_fraction !== undefined) {
      customized = true;
      const trf = ev.train_fraction ?? (ev.test_fraction !== undefined ? 1 - ev.test_fraction : 0.5);
      const pct = Math.round(trf * 100);
      parts.push(`fit ${pct}%`);
      if (effLen) {
        const sp = Math.max(4, Math.min(effLen - 2, Math.round(effLen * trf)));
        previewText = `Semi-supervised → Fit on ${sp} pts · Score tail ${effLen - sp} pts`;
      }
    } else {
      parts.push(effLen ? `${effLen} pts` : "Full");
      if (effLen) previewText = `Full series (${effLen} pts) unsupervised fit_predict`;
    }
  } else if (task === "segmentation" || task === "causal") {
    const m = String(document.querySelector('[data-eval="eval_mode"]')?.value || ev.eval_mode || "full");
    if (m === "rolling") {
      customized = true;
      const rw = ev.rolling_window || (task === "causal" ? 300 : 120);
      parts.push(`rolling W=${rw}`);
      previewText = `Rolling sliding window (W=${rw}) across ${effLen || "series"}`;
    } else if (effLen) {
      parts.push(`${effLen} pts`);
    }
  } else if (effLen) {
    parts.push(`${effLen} pts`);
  }

  if (state.chain.length) {
    customized = true;
    parts.push(`${state.chain.length} pre`);
  }
  return {
    pillText: parts.join(" · ") || "Default",
    previewText,
    customized,
  };
}

function updateDataConfigSummary() {
  const pill = el("dataConfigSummary");
  const preview = el("splitPreviewHint");
  const { pillText, previewText, customized } = computeEffectiveSplitSummary();
  if (pill) {
    pill.textContent = pillText;
    pill.classList.toggle("customized", customized);
  }
  if (preview) {
    preview.textContent = previewText;
    preview.hidden = !previewText;
  }
  renderSplitStudio();
}

// ---------------------------------------------------------------------------
// Prominent Interactive Draggable Data Range & Train/Test Split Studio Bar
// ---------------------------------------------------------------------------

function updateApplyButton() {
  const btn = el("studioApplyRunBtn");
  if (!btn) return;
  btn.hidden = !state.splitDirty;
}

function getSplitStudioGeometry() {
  const task = el("taskSelect")?.value || "forecasting";
  const info = state.datasetInfo;
  const isPanel = task === "classification" || task === "regression" || task === "clustering";
  const isSeries =
    task === "forecasting" ||
    task === "anomaly_detection" ||
    task === "segmentation" ||
    task === "causal" ||
    task === "transformation" ||
    task === "pairwise_distance";

  const ev = collectEvalParams();
  if (isPanel) {
    const officialTrain = info?.train_instances ?? 80;
    const officialTest = info?.test_instances ?? 20;
    const total = info?.total_instances ?? officialTrain + officialTest;
    const splitSel = String(document.querySelector('[data-eval="split_mode"]')?.value || ev.split_mode || "official");
    const fitAll = task === "clustering" && String(document.querySelector('[data-eval="fit_on"]')?.value || ev.fit_on || "train") === "all";
    const isKFold = !fitAll && task !== "clustering" && splitSel === "kfold";
    const isCustom = !fitAll && !isKFold && (splitSel === "custom" || ev.test_fraction !== undefined);
    const cvFolds = Math.max(2, Math.min(10, Number(document.querySelector('[data-eval="cv_folds"]')?.value || ev.cv_folds || 5)));
    const seed = Number(document.querySelector('[data-eval="seed"]')?.value || ev.seed || 42);
    const cappedTotal = ev.max_samples ? Math.min(total, ev.max_samples) : total;
    let trainCount = officialTrain;
    let testCount = officialTest;
    let trainRatio = total > 0 ? officialTrain / total : 0.8;
    if (fitAll) {
      trainCount = cappedTotal;
      testCount = 0;
      trainRatio = 1.0;
    } else if (isKFold) {
      testCount = Math.max(1, Math.round(cappedTotal / cvFolds));
      trainCount = Math.max(1, cappedTotal - testCount);
      trainRatio = trainCount / Math.max(1, cappedTotal);
    } else if (isCustom) {
      const tf = ev.test_fraction ?? 0.2;
      trainRatio = Math.max(0.05, Math.min(0.95, 1 - tf));
      testCount = Math.max(1, Math.round(cappedTotal * tf));
      trainCount = Math.max(1, cappedTotal - testCount);
    } else if (ev.max_samples && total > ev.max_samples) {
      trainCount = Math.max(2, Math.round(cappedTotal * trainRatio));
      testCount = Math.max(1, cappedTotal - trainCount);
    }
    const panelMode = fitAll ? "all" : isKFold ? "kfold" : isCustom ? "custom" : "official";
    return {
      mode: "panel",
      task,
      panelMode,
      total: cappedTotal,
      officialTotal: total,
      trainCount,
      testCount,
      trainRatio,
      isCustom,
      isKFold,
      cvFolds,
      seed,
      fitAll,
    };
  }

  if (!isSeries) {
    return { mode: "hidden", task };
  }

  // Fallback length for uncached online HF datasets until first run provides actual points
  const runOrig =
    state.result?.dataset?.id === el("datasetSelect")?.value
      ? state.result?.data_summary?.original_length || state.result?.series?.meta?.total
      : null;
  const total = info?.length || runOrig || 100;
  const isNormalized = !(info?.length || runOrig);

  const rawS = ev.slice_start;
  const rawE = ev.slice_end;
  const sliceStart =
    rawS === undefined
      ? 0
      : rawS < 0
      ? Math.max(0, total + rawS)
      : Math.min(Math.max(0, total - 4), rawS);
  const sliceEnd =
    rawE === undefined
      ? total
      : rawE < 0
      ? Math.max(sliceStart + 4, total + rawE)
      : Math.min(total, Math.max(sliceStart + 4, rawE));
  const activeLen = Math.max(4, sliceEnd - sliceStart);

  const defaultMode = task === "forecasting" ? "single" : "full";
  let evalMode = String(document.querySelector('[data-eval="eval_mode"]')?.value || ev.eval_mode || defaultMode);
  if (
    task === "anomaly_detection" &&
    evalMode === "full" &&
    ((ev.train_fraction !== undefined && ev.train_fraction < 1) || ev.test_fraction !== undefined || ev.test_start_fraction !== undefined)
  ) {
    evalMode = "split";
  }

  const hasSplit =
    task === "forecasting" ||
    (task === "anomaly_detection" && evalMode !== "full");
  let splitIdx = sliceEnd;
  let splitModeLabel = "Full";

  let rollingHorizon = Math.max(1, Number(document.querySelector('[data-eval="horizon"]')?.value || ev.horizon || 12));
  let rollingWindow = 0;
  let rollingStride = rollingHorizon;
  let rollingOrigins = [];

  if (task === "forecasting") {
    if (evalMode === "rolling") {
      const rwRaw = document.querySelector('[data-eval="rolling_window"]')?.value;
      rollingWindow = rwRaw !== undefined && rwRaw !== "" ? Math.max(0, Math.round(Number(rwRaw))) : 0;
      const rsRaw = document.querySelector('[data-eval="rolling_stride"]')?.value;
      rollingStride = rsRaw !== undefined && rsRaw !== "" && Number(rsRaw) > 0 ? Math.round(Number(rsRaw)) : rollingHorizon;

      if (ev.test_start_fraction !== undefined) {
        const ts = Math.max(2, Math.min(activeLen - 1, Math.round(activeLen * ev.test_start_fraction)));
        splitIdx = sliceStart + ts;
      } else if (ev.test_fraction !== undefined) {
        const te = Math.max(1, Math.min(activeLen - 2, Math.round(activeLen * ev.test_fraction)));
        splitIdx = sliceEnd - te;
      } else if (ev.train_fraction !== undefined) {
        const tr = Math.max(2, Math.min(activeLen - 1, Math.round(activeLen * ev.train_fraction)));
        splitIdx = sliceStart + tr;
      } else {
        const te = Math.max(rollingHorizon, Math.min(activeLen - 2, Math.round(activeLen * 0.2)));
        splitIdx = sliceEnd - te;
      }
      const maxOrigin = sliceEnd - rollingHorizon;
      if (maxOrigin >= splitIdx) {
        for (let o = splitIdx; o <= maxOrigin && rollingOrigins.length < 400; o += Math.max(1, rollingStride)) {
          rollingOrigins.push(o);
        }
      }
      splitModeLabel = `rolling (${rollingOrigins.length}w)`;
    } else if (ev.test_start_fraction !== undefined) {
      const ts = Math.max(2, Math.min(activeLen - 1, Math.round(activeLen * ev.test_start_fraction)));
      splitIdx = sliceStart + ts;
      splitModeLabel = "Region";
    } else if (ev.test_fraction !== undefined) {
      const te = Math.max(1, Math.min(activeLen - 2, Math.round(activeLen * ev.test_fraction)));
      splitIdx = sliceEnd - te;
      splitModeLabel = `${Math.round((1 - ev.test_fraction) * 100)}/${Math.round(ev.test_fraction * 100)}`;
    } else if (ev.train_fraction !== undefined) {
      const tr = Math.max(2, Math.min(activeLen - 1, Math.round(activeLen * ev.train_fraction)));
      splitIdx = sliceStart + tr;
      splitModeLabel = `${Math.round(ev.train_fraction * 100)}/${Math.round((1 - ev.train_fraction) * 100)}`;
    } else {
      const hInput = Number(document.querySelector('[data-eval="horizon"]')?.value || 12);
      const effH = activeLen <= hInput + 1 ? Math.max(1, Math.floor(activeLen / 4)) : Math.max(1, hInput);
      splitIdx = Math.max(sliceStart + 2, sliceEnd - effH);
      splitModeLabel = `h=${sliceEnd - splitIdx}`;
    }
  } else if (task === "anomaly_detection") {
    if (evalMode === "rolling") {
      const rwRaw = document.querySelector('[data-eval="rolling_window"]')?.value;
      rollingWindow = rwRaw !== undefined && rwRaw !== "" ? Math.max(0, Math.round(Number(rwRaw))) : 0;
      const trf = ev.train_fraction ?? (ev.test_fraction !== undefined ? 1 - ev.test_fraction : 0.3);
      const tr = Math.max(6, Math.min(activeLen - 4, Math.round(activeLen * trf)));
      splitIdx = sliceStart + tr;
      const evalLen = Math.max(4, sliceEnd - splitIdx);
      const stepRaw = document.querySelector('[data-eval="rolling_step"]')?.value;
      rollingHorizon = stepRaw !== undefined && stepRaw !== "" && Number(stepRaw) > 0
        ? Math.max(4, Math.min(evalLen, Math.round(Number(stepRaw))))
        : Math.max(8, Math.min(120, Math.max(8, Math.floor(evalLen / 5))));
      const rsRaw = document.querySelector('[data-eval="rolling_stride"]')?.value;
      rollingStride = rsRaw !== undefined && rsRaw !== "" && Number(rsRaw) > 0 ? Math.round(Number(rsRaw)) : rollingHorizon;
      const maxOrigin = sliceEnd - rollingHorizon;
      if (maxOrigin >= splitIdx) {
        for (let o = splitIdx; o <= maxOrigin && rollingOrigins.length < 400; o += Math.max(1, rollingStride)) {
          rollingOrigins.push(o);
        }
      }
      splitModeLabel = `rolling (${rollingOrigins.length}w)`;
    } else if (evalMode === "split") {
      const trf = ev.train_fraction ?? (ev.test_fraction !== undefined ? 1 - ev.test_fraction : 0.5);
      const tr = Math.max(4, Math.min(activeLen - 2, Math.round(activeLen * trf)));
      splitIdx = sliceStart + tr;
      splitModeLabel = `fit ${Math.round(trf * 100)}%`;
    } else {
      splitIdx = sliceEnd;
      splitModeLabel = "Full unsupervised";
    }
  } else if ((task === "segmentation" || task === "causal") && evalMode === "rolling") {
    const rwRaw = document.querySelector('[data-eval="rolling_window"]')?.value;
    const defW = task === "causal" ? Math.max(30, Math.min(400, Math.floor(activeLen / 3))) : Math.max(24, Math.min(140, Math.floor(activeLen / 2)));
    rollingWindow = rwRaw !== undefined && rwRaw !== "" && Number(rwRaw) > 0 ? Math.max(12, Math.min(activeLen, Math.round(Number(rwRaw)))) : defW;
    rollingHorizon = rollingWindow;
    const rsRaw = document.querySelector('[data-eval="rolling_stride"]')?.value;
    rollingStride = rsRaw !== undefined && rsRaw !== "" && Number(rsRaw) > 0 ? Math.round(Number(rsRaw)) : Math.max(8, Math.floor(rollingWindow / 2));
    for (let o = sliceStart; o <= sliceEnd - rollingWindow && rollingOrigins.length < 200; o += Math.max(1, rollingStride)) {
      rollingOrigins.push(o);
    }
    if (!rollingOrigins.length) rollingOrigins.push(sliceStart);
    splitModeLabel = `rolling (${rollingOrigins.length}w)`;
  }

  // Resolve chart display start index inside [sliceStart, maxView]
  const maxViewIdx =
    task === "forecasting"
      ? Math.max(sliceStart, splitIdx - 1)
      : Math.max(sliceStart, sliceEnd - Math.min(10, Math.floor(activeLen / 4)));
  let viewIdx = sliceStart;
  if (task === "forecasting") {
    const cwRaw = document.querySelector('[data-eval="context_window"]')?.value;
    const cw = cwRaw !== undefined && cwRaw !== "" ? Number(cwRaw) : 0;
    if (cw > 0) {
      viewIdx = Math.max(sliceStart, Math.min(maxViewIdx, splitIdx - cw));
    } else {
      viewIdx = sliceStart + Math.max(0, Math.min(maxViewIdx - sliceStart, state.chartDisplayStart || 0));
    }
  } else {
    viewIdx = sliceStart + Math.max(0, Math.min(maxViewIdx - sliceStart, state.chartDisplayStart || 0));
  }

  return {
    mode: "series",
    task,
    evalMode,
    total,
    isNormalized,
    sliceStart,
    sliceEnd,
    activeLen,
    hasSplit,
    splitIdx,
    trainLen: Math.max(0, splitIdx - sliceStart),
    testLen: Math.max(0, sliceEnd - splitIdx),
    viewIdx,
    maxViewIdx,
    splitModeLabel,
    rollingWindow,
    rollingHorizon,
    rollingStride,
    rollingOrigins,
  };
}

function renderSplitStudio() {
  const card = el("splitStudioCard");
  if (!card) return;
  const g = getSplitStudioGeometry();
  if (g.mode === "hidden") {
    card.hidden = true;
    return;
  }
  card.hidden = false;

  const seriesWrap = el("seriesTimelineWrap");
  const panelWrap = el("panelSplitWrap");
  const viewControls = el("viewStartControls");
  const legend = el("splitLegend");
  const presets = el("studioQuickPresets");
  const modeTabs = el("studioEvalModeTabs");
  const rollRow = el("rollingConfigRow");

  // Universal task mode switcher pills
  const modeDefsByTask = {
    forecasting: [
      ["single", "Single Split"],
      ["rolling", "Rolling Window"],
      ["walk_forward", "Walk-Forward"],
    ],
    anomaly_detection: [
      ["full", "Full Series"],
      ["split", "Train / Test"],
      ["rolling", "Rolling Window"],
    ],
    segmentation: [
      ["full", "Full Series"],
      ["rolling", "Rolling Window"],
    ],
    causal: [
      ["full", "Static DAG"],
      ["rolling", "Rolling Window"],
    ],
    classification: [
      ["official", "Official"],
      ["custom", "Custom Split"],
      ["kfold", "K-Fold CV"],
    ],
    regression: [
      ["official", "Official"],
      ["custom", "Custom Split"],
      ["kfold", "K-Fold CV"],
    ],
    clustering: [
      ["official", "Official"],
      ["custom", "Custom Split"],
      ["all", "Cluster All"],
    ],
  };
  const taskModes = modeDefsByTask[g.task];
  const activeModeVal = g.mode === "panel" ? g.panelMode : g.evalMode;
  if (modeTabs) {
    modeTabs.hidden = !taskModes;
    if (taskModes) {
      modeTabs.innerHTML = taskModes
        .map(
          ([val, lbl]) =>
            `<button type="button" class="seg-btn${val === activeModeVal ? " active" : ""}" data-studio-mode="${val}" role="tab" aria-selected="${val === activeModeVal ? "true" : "false"}">${lbl}</button>`
        )
        .join("");
    }
  }

  // Universal mode-specific inline config bar (Rolling L/H/S or W/S, or K-Fold K/Seed)
  if (rollRow) {
    const isSeriesRoll = g.mode === "series" && g.evalMode === "rolling";
    const isKFold = g.mode === "panel" && g.isKFold;
    rollRow.hidden = !(isSeriesRoll || isKFold);
    const rwInp = el("studioRollingWindow");
    const rhInp = el("studioRollingHorizon");
    const rsInp = el("studioRollingStride");
    const lblA = el("cfgLabelA");
    const lblB = el("cfgLabelB");
    const lblC = el("cfgLabelC");
    const badge = el("rollingSummaryBadge");

    if (isKFold) {
      if (lblA) lblA.hidden = false;
      if (lblB) lblB.hidden = false;
      if (lblC) lblC.hidden = true;
      if (el("cfgNameA")) el("cfgNameA").textContent = "Folds K";
      if (el("cfgNameB")) el("cfgNameB").textContent = "Seed";
      if (rwInp && document.activeElement !== rwInp) {
        rwInp.min = 2;
        rwInp.max = 10;
        rwInp.placeholder = "5";
        rwInp.value = String(g.cvFolds);
      }
      if (rhInp && document.activeElement !== rhInp) {
        rhInp.min = 0;
        rhInp.value = String(g.seed);
      }
      if (badge) {
        badge.textContent = `${g.cvFolds}-Fold ${g.task === "classification" ? "Stratified " : ""}CV · ~${g.trainCount} train / ~${g.testCount} val per fold`;
      }
    } else if (isSeriesRoll) {
      const twoKnob = g.task === "segmentation" || g.task === "causal";
      if (lblA) lblA.hidden = false;
      if (lblB) lblB.hidden = twoKnob;
      if (lblC) lblC.hidden = false;
      if (el("cfgNameA")) el("cfgNameA").textContent = twoKnob ? "Window W" : g.task === "anomaly_detection" ? "Fit Lookback L" : "Lookback L";
      if (el("cfgNameB")) el("cfgNameB").textContent = g.task === "anomaly_detection" ? "Score Chunk H" : "Horizon H";
      if (el("cfgNameC")) el("cfgNameC").textContent = "Stride S";
      if (rwInp && document.activeElement !== rwInp) {
        rwInp.min = twoKnob ? 12 : 0;
        rwInp.removeAttribute("max");
        rwInp.placeholder = twoKnob ? String(g.rollingWindow) : "expanding";
        rwInp.value = g.rollingWindow > 0 ? String(g.rollingWindow) : "";
      }
      if (!twoKnob && rhInp && document.activeElement !== rhInp) {
        rhInp.min = 1;
        rhInp.value = String(g.rollingHorizon);
      }
      if (rsInp && document.activeElement !== rsInp) {
        rsInp.value = document.querySelector('[data-eval="rolling_stride"]')?.value || "";
      }
      if (badge) {
        const winCount = g.rollingOrigins.length;
        if (twoKnob) {
          badge.textContent = `${winCount} window${winCount === 1 ? "" : "s"} · W=${g.rollingWindow}, Stride S=${g.rollingStride}`;
        } else {
          const winMode = g.rollingWindow > 0 ? `Fixed L=${g.rollingWindow}` : "Expanding";
          badge.textContent =
            winCount > 0
              ? `${winCount} window${winCount === 1 ? "" : "s"} · ${winMode} → H=${g.rollingHorizon} (S=${g.rollingStride})`
              : `Eval region (${g.testLen}) < H=${g.rollingHorizon} — widen green region or reduce H`;
        }
      }
    }
  }

  if (g.mode === "panel") {
    if (seriesWrap) seriesWrap.hidden = true;
    if (panelWrap) panelWrap.hidden = false;
    if (viewControls) viewControls.hidden = true;

    const splitTrack = el("panelSplitTrack");
    const kfoldTrack = el("kfoldTrack");
    if (splitTrack) splitTrack.hidden = g.isKFold;
    if (kfoldTrack) kfoldTrack.hidden = !g.isKFold;

    if (legend) {
      legend.innerHTML = g.isKFold
        ? `<span class="legend-chip"><span class="legend-swatch train"></span>Train (K−1 folds)</span>` +
          `<span class="legend-chip"><span class="legend-swatch test"></span>Validation fold</span>`
        : `<span class="legend-chip"><span class="legend-swatch train"></span>Train</span>` +
          `<span class="legend-chip"><span class="legend-swatch test"></span>Test</span>`;
    }
    if (presets) {
      if (g.isKFold) {
        presets.innerHTML = [3, 5, 10]
          .map(
            (k) =>
              `<button type="button" class="chip-btn${g.cvFolds === k ? " active" : ""}" data-studio-preset="panel:k${k}">${k}-Fold</button>`
          )
          .join("");
      } else {
        presets.innerHTML = [
          `<button type="button" class="chip-btn${g.panelMode === "official" ? " active" : ""}" data-studio-preset="panel:official">Official</button>`,
          `<button type="button" class="chip-btn${g.isCustom && Math.round(g.trainRatio * 100) === 80 ? " active" : ""}" data-studio-preset="panel:80/20">80 / 20</button>`,
          `<button type="button" class="chip-btn${g.isCustom && Math.round(g.trainRatio * 100) === 70 ? " active" : ""}" data-studio-preset="panel:70/30">70 / 30</button>`,
          `<button type="button" class="chip-btn${g.isCustom && Math.round(g.trainRatio * 100) === 60 ? " active" : ""}" data-studio-preset="panel:60/40">60 / 40</button>`,
        ].join("");
      }
    }

    if (g.isKFold && kfoldTrack) {
      const activeFold = Math.max(0, Math.min(state.rollingActiveIdx || 0, g.cvFolds - 1));
      const foldSize = Math.max(1, Math.round(g.total / g.cvFolds));
      kfoldTrack.innerHTML = Array.from({ length: g.cvFolds }, (_, i) => {
        const isVal = i === activeFold;
        return `<button type="button" class="kfold-cell${isVal ? " val" : ""}" data-fold-idx="${i}" title="Click to preview/inspect Fold ${i + 1}"><strong>Fold ${i + 1}</strong><small>${isVal ? `Val (~${foldSize})` : "Train"}</small></button>`;
      }).join("");
      if (el("splitReadout")) {
        el("splitReadout").innerHTML =
          `<span>Mode: <strong>${g.cvFolds}-Fold CV</strong> (total ${g.total} series, seed=${g.seed})</span>` +
          `<span>· Inspecting <strong>Fold ${activeFold + 1}</strong> (click any fold block)</span>`;
      }
      updateApplyButton();
      return;
    }

    const pctTrain = Math.round(g.trainRatio * 100);
    const pctTest = 100 - pctTrain;
    const trEl = el("panelSplitTrain");
    const teEl = el("panelSplitTest");
    const handle = el("handlePanelSplit");
    if (trEl) {
      trEl.style.width = `${pctTrain}%`;
      trEl.textContent = g.fitAll
        ? `All ${g.trainCount} series (unsupervised)`
        : `Train · ${g.trainCount} (${pctTrain}%)`;
    }
    if (teEl) {
      teEl.hidden = g.fitAll;
      teEl.textContent = `Test · ${g.testCount} (${pctTest}%)`;
    }
    if (handle) {
      handle.hidden = g.fitAll;
      handle.style.left = `${pctTrain}%`;
    }
    if (el("splitReadout")) {
      el("splitReadout").innerHTML = g.fitAll
        ? `<span><strong>Cluster all ${g.trainCount} series</strong> (fit_on=all)</span>`
        : `<span>Mode: <strong>${g.isCustom ? "Custom split" : "Official split"}</strong></span>` +
          `<span>· Train <strong>${g.trainCount}</strong> (${pctTrain}%)</span>` +
          `<span>· Test <strong>${g.testCount}</strong> (${pctTest}%)</span>`;
    }
    updateApplyButton();
    return;
  }

  // Mode A: Series waveform timeline
  const supportsViewStart = g.task !== "pairwise_distance" && g.task !== "causal";
  if (seriesWrap) seriesWrap.hidden = false;
  if (panelWrap) panelWrap.hidden = true;
  if (viewControls) viewControls.hidden = !supportsViewStart;

  if (legend) {
    const items = [`<span class="legend-chip"><span class="legend-swatch excluded"></span>Excluded</span>`];
    if (g.task === "forecasting") {
      items.push(`<span class="legend-chip"><span class="legend-swatch train"></span>Train</span>`);
      items.push(`<span class="legend-chip"><span class="legend-swatch test"></span>Test / Forecast</span>`);
    } else if (g.task === "anomaly_detection") {
      items.push(`<span class="legend-chip"><span class="legend-swatch train"></span>Fit</span>`);
      items.push(`<span class="legend-chip"><span class="legend-swatch test"></span>Score / Eval</span>`);
    } else {
      items.push(`<span class="legend-chip"><span class="legend-swatch train"></span>Active slice</span>`);
    }
    if (supportsViewStart) {
      items.push(`<span class="legend-chip"><span class="legend-swatch view"></span>Curve display start</span>`);
    }
    legend.innerHTML = items.join("");
  }

  if (presets) {
    if (g.task === "forecasting" && g.evalMode === "rolling") {
      presets.innerHTML = [
        `<button type="button" class="chip-btn" data-studio-preset="roll:fixed36">Fixed L=36</button>`,
        `<button type="button" class="chip-btn" data-studio-preset="roll:fixed24">Fixed L=24</button>`,
        `<button type="button" class="chip-btn" data-studio-preset="roll:expanding">Expanding</button>`,
        `<button type="button" class="chip-btn" data-studio-preset="roll:nonoverlap">Non-overlap</button>`,
        `<button type="button" class="chip-btn" data-studio-preset="roll:stride1">Stride 1</button>`,
      ].join("");
    } else if (g.task === "forecasting") {
      presets.innerHTML = [
        `<button type="button" class="chip-btn" data-studio-preset="fc:h12">h=12</button>`,
        `<button type="button" class="chip-btn" data-studio-preset="fc:h24">h=24</button>`,
        `<button type="button" class="chip-btn" data-studio-preset="fc:80/20">80 / 20</button>`,
        `<button type="button" class="chip-btn" data-studio-preset="fc:70/30">70 / 30</button>`,
        `<button type="button" class="chip-btn" data-studio-preset="slice:last50">Last 50%</button>`,
      ].join("");
    } else if (g.task === "anomaly_detection" && g.evalMode === "rolling") {
      presets.innerHTML = [
        `<button type="button" class="chip-btn" data-studio-preset="adroll:fixed200">Fixed L=200</button>`,
        `<button type="button" class="chip-btn" data-studio-preset="adroll:fixed100">Fixed L=100</button>`,
        `<button type="button" class="chip-btn" data-studio-preset="adroll:expanding">Expanding</button>`,
        `<button type="button" class="chip-btn" data-studio-preset="adroll:overlap50">50% Overlap</button>`,
      ].join("");
    } else if (g.task === "anomaly_detection") {
      presets.innerHTML = [
        `<button type="button" class="chip-btn" data-studio-preset="ad:full">Full series</button>`,
        `<button type="button" class="chip-btn" data-studio-preset="ad:50/50">50 / 50</button>`,
        `<button type="button" class="chip-btn" data-studio-preset="ad:70/30">70 / 30</button>`,
        `<button type="button" class="chip-btn" data-studio-preset="slice:last50">Last 50%</button>`,
      ].join("");
    } else if ((g.task === "segmentation" || g.task === "causal") && g.evalMode === "rolling") {
      presets.innerHTML = [
        `<button type="button" class="chip-btn" data-studio-preset="winroll:w100">W=100</button>`,
        `<button type="button" class="chip-btn" data-studio-preset="winroll:w200">W=200</button>`,
        `<button type="button" class="chip-btn" data-studio-preset="winroll:nonoverlap">Non-overlap</button>`,
        `<button type="button" class="chip-btn" data-studio-preset="winroll:overlap50">50% Overlap</button>`,
      ].join("");
    } else {
      presets.innerHTML = [
        `<button type="button" class="chip-btn" data-studio-preset="slice:full">Full</button>`,
        `<button type="button" class="chip-btn" data-studio-preset="slice:first50">First 50%</button>`,
        `<button type="button" class="chip-btn" data-studio-preset="slice:last50">Last 50%</button>`,
      ].join("");
    }
  }

  const pct = (idx) => `${Math.max(0, Math.min(100, (idx / Math.max(1, g.total)) * 100))}%`;
  const hStart = el("handleSliceStart");
  const hEnd = el("handleSliceEnd");
  const hSplit = el("handleSplit");
  const hView = el("handleViewStart");

  if (hStart) {
    hStart.style.left = pct(g.sliceStart);
    if (el("tagSliceStart")) el("tagSliceStart").textContent = g.isNormalized ? `${g.sliceStart}%` : String(g.sliceStart);
  }
  if (hEnd) {
    hEnd.style.left = pct(g.sliceEnd);
    if (el("tagSliceEnd")) el("tagSliceEnd").textContent = g.isNormalized ? `${g.sliceEnd}%` : String(g.sliceEnd);
  }
  if (hSplit) {
    hSplit.hidden = !g.hasSplit;
    if (g.hasSplit) {
      hSplit.style.left = pct(g.splitIdx);
    }
  }
  if (hView) {
    hView.hidden = !supportsViewStart;
    if (supportsViewStart) {
      hView.style.left = pct(g.viewIdx);
      if (el("tagViewStart")) {
        el("tagViewStart").textContent = g.viewIdx <= g.sliceStart ? "VIEW 0" : `VIEW ${g.viewIdx}`;
      }
    }
  }

  // Update inline Curve starts at input
  const startInp = el("chartStartInput");
  if (startInp && document.activeElement !== startInp) {
    startInp.min = g.sliceStart;
    startInp.max = g.maxViewIdx;
    startInp.value = g.viewIdx;
  }
  if (el("viewStartFocusBtn")) {
    el("viewStartFocusBtn").hidden = g.task !== "forecasting";
  }

  // Draw sparkline canvas
  drawSplitSparkline(g);

  // Update readout line
  if (el("splitReadout")) {
    const unit = g.isNormalized ? "%" : " pts";
    const sliceText = `Slice <strong>[${g.sliceStart} : ${g.sliceEnd}]</strong> (${g.activeLen}${unit})`;
    let splitText = "";
    if (g.task === "forecasting") {
      const trPct = Math.round((g.trainLen / Math.max(1, g.activeLen)) * 100);
      const tePct = 100 - trPct;
      splitText =
        ` · Train <strong>${g.trainLen}</strong> (${trPct}%)` +
        ` · Test <strong>${g.testLen}</strong> (${tePct}%)`;
    } else if (g.task === "anomaly_detection") {
      if (g.testLen > 0) {
        const trPct = Math.round((g.trainLen / Math.max(1, g.activeLen)) * 100);
        splitText = ` · Fit <strong>${g.trainLen}</strong> (${trPct}%) · Score <strong>${g.testLen}</strong> (${100 - trPct}%)`;
      } else {
        splitText = ` · <strong>Full unsupervised</strong> (drag ⇄ left for train/test split)`;
      }
    }
    const viewNote = !supportsViewStart
      ? ""
      : g.viewIdx > g.sliceStart
      ? ` · Showing from <strong>idx ${g.viewIdx}</strong>`
      : ` · Showing <strong>full slice</strong>`;
    el("splitReadout").innerHTML = `${sliceText}${splitText}${viewNote}`;
  }
  updateApplyButton();
}

function drawSplitSparkline(g) {
  const canvas = el("splitSparkline");
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const cssW = Math.max(240, canvas.clientWidth || canvas.parentElement?.clientWidth || 720);
  const cssH = 86;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const toX = (idx) => (idx / Math.max(1, g.total)) * cssW;
  const xStart = toX(g.sliceStart);
  const xEnd = toX(g.sliceEnd);
  const xSplit = toX(g.splitIdx);
  const xView = toX(g.viewIdx);

  // Base background
  ctx.fillStyle = "#fbfbfa";
  ctx.fillRect(0, 0, cssW, cssH);

  // Excluded left/right regions (subtle hatched gray)
  ctx.fillStyle = "#efefef";
  if (xStart > 0) ctx.fillRect(0, 0, xStart, cssH);
  if (xEnd < cssW) ctx.fillRect(xEnd, 0, cssW - xEnd, cssH);

  // Active regions: Train (blue) + Test (emerald)
  if (g.hasSplit && g.testLen > 0) {
    ctx.fillStyle = "rgba(37, 99, 235, 0.11)";
    ctx.fillRect(xStart, 0, Math.max(0, xSplit - xStart), cssH);
    ctx.fillStyle = "rgba(16, 163, 127, 0.14)";
    ctx.fillRect(xSplit, 0, Math.max(0, xEnd - xSplit), cssH);
  } else {
    ctx.fillStyle = "rgba(37, 99, 235, 0.09)";
    ctx.fillRect(xStart, 0, Math.max(0, xEnd - xStart), cssH);
  }

  // Subtle highlight showing curve display window [viewIdx .. sliceEnd]
  if (xView > xStart + 1) {
    ctx.fillStyle = "rgba(255, 255, 255, 0.45)";
    ctx.fillRect(xStart, 0, xView - xStart, cssH);
  }

  // Get preview waveform (from /api/dataset/info or fallback to latest run's points)
  let vals = state.datasetInfo?.preview;
  let xs = state.datasetInfo?.preview_x;
  const markers = state.datasetInfo?.preview_markers || [];
  if ((!vals || vals.length < 2) && state.result?.dataset?.id === el("datasetSelect")?.value) {
    const pts = state.result?.series?.points || [];
    if (pts.length >= 2) {
      const stride = Math.max(1, Math.floor(pts.length / 240));
      vals = [];
      xs = [];
      for (let i = 0; i < pts.length; i += stride) {
        const v = pts[i].actual ?? pts[i].value;
        if (typeof v === "number") {
          vals.push(v);
          xs.push(i);
        }
      }
    }
  }

  if (vals && vals.length >= 2) {
    const finite = vals.filter((v) => typeof v === "number" && Number.isFinite(v));
    const mn = finite.length ? Math.min(...finite) : 0;
    const mx = finite.length ? Math.max(...finite) : 1;
    const span = mx - mn || 1;
    const padY = 12;
    const drawH = cssH - padY * 2;
    const toY = (v) => padY + drawH - ((v - mn) / span) * drawH;

    // Draw muted full waveform first
    ctx.beginPath();
    ctx.strokeStyle = "#bdbdbd";
    ctx.lineWidth = 1.25;
    vals.forEach((v, i) => {
      if (typeof v !== "number") return;
      const px = toX(xs ? xs[i] : (i / (vals.length - 1)) * g.total);
      const py = toY(v);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();

    // Draw active slice waveform clipped to [xStart, xEnd]
    ctx.save();
    ctx.beginPath();
    ctx.rect(xStart, 0, Math.max(0, xEnd - xStart), cssH);
    ctx.clip();
    ctx.beginPath();
    ctx.strokeStyle = "#0d0d0d";
    ctx.lineWidth = 1.55;
    vals.forEach((v, i) => {
      if (typeof v !== "number") return;
      const px = toX(xs ? xs[i] : (i / (vals.length - 1)) * g.total);
      const py = toY(v);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
    ctx.restore();

    // Draw anomaly / change-point markers on sparkline
    if (markers.length) {
      markers.forEach((mIdx) => {
        const mxPos = toX(mIdx);
        if (g.task === "segmentation") {
          ctx.strokeStyle = "rgba(220, 38, 38, 0.55)";
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(mxPos, 6);
          ctx.lineTo(mxPos, cssH - 6);
          ctx.stroke();
        } else {
          ctx.fillStyle = "rgba(220, 38, 38, 0.72)";
          ctx.beginPath();
          ctx.arc(mxPos, cssH - 9, 2.3, 0, Math.PI * 2);
          ctx.fill();
        }
      });
    }
  } else {
    ctx.fillStyle = "#8e8e93";
    ctx.font = '11px ui-monospace, "SF Mono", Menlo, monospace';
    ctx.fillText(
      g.isNormalized
        ? "Online series — drag handles by percentage (waveform renders after first run)"
        : "Drag handles to configure data slice, train/test split, and chart display start",
      14,
      cssH / 2 + 4
    );
  }

  // Inline subtle zone labels
  ctx.font = '600 10px ui-monospace, "SF Mono", Menlo, monospace';
  if (g.hasSplit && g.testLen > 0) {
    if (xSplit - xStart > 64) {
      ctx.fillStyle = "#1d4ed8";
      ctx.fillText(g.task === "forecasting" ? "TRAIN" : "FIT", xStart + 8, 15);
    }
    if (xEnd - xSplit > 54) {
      ctx.fillStyle = "#0b7a5e";
      ctx.fillText(
        g.task === "forecasting" && g.evalMode === "rolling"
          ? `ROLLING (${g.rollingOrigins.length}w)`
          : g.task === "forecasting"
          ? "TEST"
          : "SCORE",
        xSplit + 8,
        15
      );
    }
  } else if (xEnd - xStart > 80) {
    ctx.fillStyle = "#1d4ed8";
    ctx.fillText("ACTIVE SLICE", xStart + 8, 15);
  }

  // Rolling-window preview overlay on sparkline: works for Forecasting, Anomaly Detection, Segmentation & Causal!
  if (g.evalMode === "rolling" && g.rollingOrigins.length > 0) {
    const origins = g.rollingOrigins;
    const isSelfWindow = g.task === "segmentation" || g.task === "causal";
    ctx.save();
    ctx.strokeStyle = "rgba(16, 163, 127, 0.35)";
    ctx.lineWidth = 1;
    const tickStride = Math.max(1, Math.floor(origins.length / 80));
    for (let i = 0; i < origins.length; i += tickStride) {
      const ox = toX(origins[i]);
      ctx.beginPath();
      ctx.moveTo(ox, cssH - 14);
      ctx.lineTo(ox, cssH - 4);
      ctx.stroke();
    }

    let activeOrigin = origins[0];
    let activeCtxStart = isSelfWindow
      ? activeOrigin
      : g.rollingWindow > 0
      ? Math.max(g.sliceStart, activeOrigin - g.rollingWindow)
      : g.sliceStart;
    let activeH = g.rollingHorizon;
    const curSeries = state.result?.series;
    if (
      (curSeries?.kind === "rolling_forecast" ||
        curSeries?.kind === "rolling_anomaly" ||
        curSeries?.kind === "rolling_segmentation" ||
        curSeries?.kind === "rolling_causal") &&
      curSeries.windows?.length
    ) {
      const wIdx = Math.max(0, Math.min(state.rollingActiveIdx || 0, curSeries.windows.length - 1));
      const wObj = curSeries.windows[wIdx];
      if (isSelfWindow) {
        activeOrigin = g.sliceStart + (wObj.start ?? 0);
        activeCtxStart = activeOrigin;
        activeH = Math.max(1, (wObj.end ?? activeOrigin + g.rollingWindow) - (wObj.start ?? 0));
      } else {
        activeOrigin = g.sliceStart + (wObj.origin ?? 0);
        activeCtxStart = g.sliceStart + (wObj.context_start ?? 0);
        activeH = wObj.horizon ?? wObj.step ?? g.rollingHorizon;
      }
    }

    const xCtx = toX(activeCtxStart);
    const xOrig = toX(activeOrigin);
    const xHorEnd = toX(Math.min(g.sliceEnd, activeOrigin + activeH));

    if (!isSelfWindow && xOrig > xCtx) {
      ctx.fillStyle = "rgba(37, 99, 235, 0.22)";
      ctx.fillRect(xCtx, cssH - 11, Math.max(2, xOrig - xCtx), 7);
      ctx.fillStyle = "#2563eb";
      ctx.fillRect(xCtx, cssH - 11, Math.max(2, xOrig - xCtx), 2);
    }

    ctx.fillStyle = "rgba(16, 163, 127, 0.36)";
    ctx.fillRect(xOrig, cssH - 11, Math.max(2, xHorEnd - xOrig), 7);
    ctx.fillStyle = "#10a37f";
    ctx.fillRect(xOrig, cssH - 11, Math.max(2, xHorEnd - xOrig), 2);

    ctx.fillStyle = "#0d0d0d";
    ctx.beginPath();
    ctx.arc(xOrig, cssH - 7.5, 3, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
}

function bindSplitStudioDragHandles() {
  const handles = [
    el("handleSliceStart"),
    el("handleSliceEnd"),
    el("handleSplit"),
    el("handleViewStart"),
    el("handlePanelSplit"),
  ].filter(Boolean);

  handles.forEach((handle) => {
    handle.addEventListener("pointerdown", (ev) => {
      ev.preventDefault();
      const kind = handle.dataset.handle;
      state.dragActive = { kind, handle, pointerId: ev.pointerId };
      handle.classList.add("dragging");
      try {
        handle.setPointerCapture(ev.pointerId);
      } catch (_err) {
        // Fallback when synthetic events are dispatched
      }
      onSplitPointerMove(ev);
    });
    handle.addEventListener("pointermove", (ev) => {
      if (!state.dragActive || state.dragActive.handle !== handle) return;
      onSplitPointerMove(ev);
    });
    const finish = (ev) => {
      if (!state.dragActive || state.dragActive.handle !== handle) return;
      handle.classList.remove("dragging");
      try {
        handle.releasePointerCapture(ev.pointerId);
      } catch (_err) {
        // ignore
      }
      const kind = state.dragActive.kind;
      state.dragActive = null;
      if (el("dragTooltip")) el("dragTooltip").hidden = true;
      if (el("panelDragTooltip")) el("panelDragTooltip").hidden = true;
      if (kind !== "viewStart") {
        scheduleCodePreview(true);
      }
    };
    handle.addEventListener("pointerup", finish);
    handle.addEventListener("pointercancel", finish);
    handle.addEventListener("keydown", (ev) => {
      if (ev.key !== "ArrowLeft" && ev.key !== "ArrowRight") return;
      ev.preventDefault();
      const kind = handle.dataset.handle;
      const g = getSplitStudioGeometry();
      const dir = ev.key === "ArrowRight" ? 1 : -1;
      const step = ev.shiftKey ? 10 : 1;
      if (kind === "panelSplit" && g.mode === "panel") {
        const nextTrainPct = Math.max(20, Math.min(95, Math.round(g.trainRatio * 100) + dir * (ev.shiftKey ? 5 : 1)));
        setEvalInput("split_mode", "custom");
        setEvalInput("test_fraction", Number(((100 - nextTrainPct) / 100).toFixed(2)));
        state.splitDirty = true;
        updateDataConfigSummary();
        renderPipeline();
        scheduleCodePreview();
        return;
      }
      if (g.mode !== "series") return;
      const delta = dir * Math.max(1, Math.round((g.total / 100) * step));
      if (kind === "sliceStart") {
        const maxStart = Math.min(g.sliceEnd - 6, g.hasSplit && g.testLen > 0 ? g.splitIdx - 2 : g.sliceEnd - 6);
        const nextStart = Math.max(0, Math.min(Math.max(0, maxStart), g.sliceStart + delta));
        setEvalInput("slice_start", nextStart === 0 ? "" : nextStart);
        state.chartDisplayStart = Math.max(0, Math.min(state.chartDisplayStart || 0, Math.max(0, g.sliceEnd - nextStart - 4)));
        state.splitDirty = true;
        updateDataConfigSummary();
        renderPipeline();
        scheduleCodePreview();
      } else if (kind === "sliceEnd") {
        const minEnd = Math.max(g.sliceStart + 6, g.hasSplit && g.testLen > 0 ? g.splitIdx + 1 : g.sliceStart + 6);
        const nextEnd = Math.max(Math.min(g.total, minEnd), Math.min(g.total, g.sliceEnd + delta));
        setEvalInput("slice_end", nextEnd >= g.total ? "" : nextEnd);
        state.chartDisplayStart = Math.max(0, Math.min(state.chartDisplayStart || 0, Math.max(0, nextEnd - g.sliceStart - 4)));
        state.splitDirty = true;
        updateDataConfigSummary();
        renderPipeline();
        scheduleCodePreview();
      } else if (kind === "split" && g.task === "forecasting" && g.evalMode === "rolling") {
        const maxSplit = Math.max(g.sliceStart + 4, g.sliceEnd - g.rollingHorizon);
        const nextSplit = Math.max(g.sliceStart + 4, Math.min(maxSplit, g.splitIdx + delta));
        const tf = Number(Math.max(0.05, Math.min(0.8, (g.sliceEnd - nextSplit) / Math.max(1, g.activeLen))).toFixed(2));
        setEvalInput("test_fraction", tf);
        setEvalInput("train_fraction", "");
        setEvalInput("test_start_fraction", "");
        setEvalInput("test_end_fraction", "");
        state.splitDirty = true;
        updateDataConfigSummary();
        renderPipeline();
        scheduleCodePreview();
      } else if (kind === "split" && g.task === "forecasting") {
        const nextSplit = Math.max(g.sliceStart + 2, Math.min(g.sliceEnd - 1, g.splitIdx + delta));
        setEvalInput("horizon", g.sliceEnd - nextSplit);
        setEvalInput("test_fraction", "");
        setEvalInput("train_fraction", "");
        setEvalInput("test_start_fraction", "");
        setEvalInput("test_end_fraction", "");
        state.splitDirty = true;
        updateDataConfigSummary();
        renderPipeline();
        scheduleCodePreview();
      } else if (kind === "split" && g.task === "anomaly_detection") {
        const nextSplit = Math.max(g.sliceStart + 4, Math.min(g.sliceEnd, g.splitIdx + delta));
        setEvalInput("train_fraction", nextSplit >= g.sliceEnd ? "" : Number(((nextSplit - g.sliceStart) / Math.max(1, g.activeLen)).toFixed(2)));
        state.splitDirty = true;
        updateDataConfigSummary();
        renderPipeline();
        scheduleCodePreview();
      } else if (kind === "viewStart") {
        applyViewStartIndex(g.viewIdx + delta, g);
      }
    });
  });
}

function onSplitPointerMove(ev) {
  if (!state.dragActive) return;
  const kind = state.dragActive.kind;
  const g = getSplitStudioGeometry();

  if (kind === "panelSplit") {
    const track = el("panelSplitTrack");
    if (!track) return;
    const rect = track.getBoundingClientRect();
    const frac = Math.max(0.2, Math.min(0.95, (ev.clientX - rect.left) / Math.max(1, rect.width)));
    const trainPct = Math.round(frac * 100);
    const testFrac = Number(((100 - trainPct) / 100).toFixed(2));
    setEvalInput("split_mode", "custom");
    setEvalInput("test_fraction", testFrac);
    state.splitDirty = true;
    updateDataConfigSummary();
    renderPipeline();
    const tip = el("panelDragTooltip");
    if (tip) {
      const updated = getSplitStudioGeometry();
      tip.hidden = false;
      tip.style.left = `${trainPct}%`;
      tip.textContent = `Train ${updated.trainCount} (${trainPct}%) / Test ${updated.testCount} (${100 - trainPct}%)`;
    }
    return;
  }

  const stage = el("splitTimelineStage");
  if (!stage || g.mode !== "series") return;
  const rect = stage.getBoundingClientRect();
  const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width)));
  const idx = Math.round(frac * g.total);
  const tip = el("dragTooltip");

  if (kind === "sliceStart") {
    const maxStart = Math.min(g.sliceEnd - 6, g.hasSplit && g.testLen > 0 ? g.splitIdx - 2 : g.sliceEnd - 6);
    const nextStart = Math.max(0, Math.min(Math.max(0, maxStart), idx));
    setEvalInput("slice_start", nextStart === 0 ? "" : nextStart);
    state.chartDisplayStart = Math.max(0, Math.min(state.chartDisplayStart || 0, Math.max(0, g.sliceEnd - nextStart - 4)));
    state.splitDirty = true;
    updateDataConfigSummary();
    renderPipeline();
    if (tip) {
      tip.hidden = false;
      tip.style.left = `${(nextStart / Math.max(1, g.total)) * 100}%`;
      tip.textContent = `Slice Start: ${nextStart}`;
    }
  } else if (kind === "sliceEnd") {
    const minEnd = Math.max(g.sliceStart + 6, g.hasSplit && g.testLen > 0 ? g.splitIdx + 1 : g.sliceStart + 6);
    const nextEnd = Math.max(Math.min(g.total, minEnd), Math.min(g.total, idx));
    setEvalInput("slice_end", nextEnd >= g.total ? "" : nextEnd);
    state.chartDisplayStart = Math.max(0, Math.min(state.chartDisplayStart || 0, Math.max(0, nextEnd - g.sliceStart - 4)));
    state.splitDirty = true;
    updateDataConfigSummary();
    renderPipeline();
    if (tip) {
      tip.hidden = false;
      tip.style.left = `${(nextEnd / Math.max(1, g.total)) * 100}%`;
      tip.textContent = `Slice End: ${nextEnd}`;
    }
  } else if (kind === "split") {
    if (g.task === "forecasting" && g.evalMode === "rolling") {
      const maxSplit = Math.max(g.sliceStart + 4, g.sliceEnd - g.rollingHorizon);
      const nextSplit = Math.max(g.sliceStart + 4, Math.min(maxSplit, idx));
      const newTestLen = g.sliceEnd - nextSplit;
      const newTrainLen = nextSplit - g.sliceStart;
      const tf = Number(Math.max(0.05, Math.min(0.8, newTestLen / Math.max(1, g.activeLen))).toFixed(2));
      setEvalInput("test_fraction", tf);
      setEvalInput("train_fraction", "");
      setEvalInput("test_start_fraction", "");
      setEvalInput("test_end_fraction", "");
      state.splitDirty = true;
      updateDataConfigSummary();
      renderPipeline();
      if (tip) {
        const updated = getSplitStudioGeometry();
        const pctTr = Math.round((newTrainLen / Math.max(1, g.activeLen)) * 100);
        tip.hidden = false;
        tip.style.left = `${(nextSplit / Math.max(1, g.total)) * 100}%`;
        tip.textContent = `Train ${pctTr}% | Test region ${100 - pctTr}% · ${updated.rollingOrigins.length} windows`;
      }
    } else if (g.task === "forecasting") {
      const nextSplit = Math.max(g.sliceStart + 2, Math.min(g.sliceEnd - 1, idx));
      const newTestLen = g.sliceEnd - nextSplit;
      const newTrainLen = nextSplit - g.sliceStart;
      if (g.isNormalized) {
        const tf = Number((newTestLen / Math.max(1, g.activeLen)).toFixed(2));
        setEvalInput("test_fraction", Math.max(0.05, Math.min(0.8, tf)));
        setEvalInput("train_fraction", "");
      } else {
        setEvalInput("horizon", newTestLen);
        setEvalInput("test_fraction", "");
        setEvalInput("train_fraction", "");
        setEvalInput("test_start_fraction", "");
        setEvalInput("test_end_fraction", "");
      }
      state.splitDirty = true;
      updateDataConfigSummary();
      renderPipeline();
      if (tip) {
        const pctTr = Math.round((newTrainLen / Math.max(1, g.activeLen)) * 100);
        tip.hidden = false;
        tip.style.left = `${(nextSplit / Math.max(1, g.total)) * 100}%`;
        tip.textContent = `Train ${newTrainLen} (${pctTr}%) | Test ${newTestLen} (${100 - pctTr}%)`;
      }
    } else if (g.task === "anomaly_detection") {
      const nextSplit = Math.max(g.sliceStart + 4, Math.min(g.sliceEnd - (g.evalMode === "rolling" ? g.rollingHorizon : 0), idx));
      const snapFull = g.evalMode !== "rolling" && nextSplit >= g.sliceEnd - Math.max(2, Math.round(g.activeLen * 0.03));
      if (snapFull) {
        setEvalInput("eval_mode", "full");
        setEvalInput("train_fraction", "");
        setEvalInput("test_fraction", "");
      } else {
        if (g.evalMode === "full") setEvalInput("eval_mode", "split");
        const trf = Number(((nextSplit - g.sliceStart) / Math.max(1, g.activeLen)).toFixed(2));
        setEvalInput("train_fraction", Math.max(0.05, Math.min(0.95, trf)));
        setEvalInput("test_fraction", "");
      }
      state.splitDirty = true;
      updateDataConfigSummary();
      renderPipeline();
      if (tip) {
        const updated = getSplitStudioGeometry();
        tip.hidden = false;
        tip.style.left = `${((snapFull ? g.sliceEnd : nextSplit) / Math.max(1, g.total)) * 100}%`;
        tip.textContent = snapFull
          ? "Full series (100% unsupervised)"
          : g.evalMode === "rolling"
          ? `Fit prefix ${nextSplit - g.sliceStart} / Rolling region ${g.sliceEnd - nextSplit} · ${updated.rollingOrigins.length}w`
          : `Fit ${nextSplit - g.sliceStart} / Score ${g.sliceEnd - nextSplit}`;
      }
    }
  } else if (kind === "viewStart") {
    const nextView = Math.max(g.sliceStart, Math.min(g.maxViewIdx, idx));
    applyViewStartIndex(nextView, g);
    if (tip) {
      tip.hidden = false;
      tip.style.left = `${(nextView / Math.max(1, g.total)) * 100}%`;
      tip.textContent =
        nextView <= g.sliceStart
          ? "Curve starts at beginning (Full)"
          : `Curve starts at idx ${nextView}`;
    }
  }
}

function applyViewStartIndex(absIdx, gOverride = null) {
  const g = gOverride || getSplitStudioGeometry();
  if (g.mode !== "series") return;
  const clamped = Math.max(g.sliceStart, Math.min(g.maxViewIdx, Math.round(absIdx)));
  state.chartDisplayStart = Math.max(0, clamped - g.sliceStart);
  if (g.task === "forecasting") {
    if (clamped <= g.sliceStart) {
      setEvalInput("context_window", 0);
    } else {
      setEvalInput("context_window", Math.max(1, g.splitIdx - clamped));
    }
  }
  updateDataConfigSummary();
  applyLiveChartDisplayStart();
}

function applyLiveChartDisplayStart() {
  const series = state.result?.series;
  if (!series) return;
  const g = getSplitStudioGeometry();
  const relStart = Math.max(0, state.chartDisplayStart || 0);
  if (series.kind === "forecast" || series.kind === "anomaly" || series.kind === "regression") {
    const totalPts = (series.points || []).length;
    if (totalPts > 1) {
      const start = Math.max(0, Math.min(totalPts - 2, relStart));
      state.view = { start, length: Math.max(2, totalPts - start) };
      state.viewKey = state.result.run_id;
    }
  }
  renderChart();
}

function syncViewStartFromMainChart() {
  const g = getSplitStudioGeometry();
  if (g.mode !== "series") return;
  state.chartDisplayStart = Math.max(0, state.view.start || 0);
  if (g.task === "forecasting") {
    const absIdx = g.sliceStart + state.chartDisplayStart;
    setEvalInput("context_window", absIdx <= g.sliceStart ? 0 : Math.max(1, g.splitIdx - absIdx));
  }
}

function onChartStartInput(ev) {
  const val = Number(ev.target.value);
  if (Number.isNaN(val)) return;
  applyViewStartIndex(val);
}

function setChartViewStartMode(mode) {
  const g = getSplitStudioGeometry();
  if (g.mode !== "series") return;
  if (mode === "full") {
    applyViewStartIndex(g.sliceStart, g);
  } else if (mode === "focus") {
    const focusContext = Math.max(12, Math.min(g.trainLen, g.testLen * 2));
    applyViewStartIndex(Math.max(g.sliceStart, g.splitIdx - focusContext), g);
  }
}

function onStudioQuickPresetClick(event) {
  const btn = event.target.closest("[data-studio-preset]");
  if (!btn) return;
  const preset = btn.dataset.studioPreset;
  const g = getSplitStudioGeometry();
  if (preset === "roll:fixed36" || preset === "roll:fixed24") {
    const L = preset === "roll:fixed36" ? 36 : 24;
    setEvalInput("eval_mode", "rolling");
    setEvalInput("rolling_window", L);
  } else if (preset === "roll:expanding") {
    setEvalInput("eval_mode", "rolling");
    setEvalInput("rolling_window", "");
  } else if (preset === "roll:nonoverlap") {
    setEvalInput("eval_mode", "rolling");
    setEvalInput("rolling_stride", "");
  } else if (preset === "roll:stride1") {
    setEvalInput("eval_mode", "rolling");
    setEvalInput("rolling_stride", 1);
  } else if (preset === "fc:h12" || preset === "fc:h24") {
    setEvalInput("horizon", preset === "fc:h12" ? 12 : 24);
    setEvalInput("test_fraction", "");
    setEvalInput("train_fraction", "");
    setEvalInput("test_start_fraction", "");
    setEvalInput("test_end_fraction", "");
  } else if (preset === "fc:80/20" || preset === "fc:70/30") {
    setEvalInput("test_fraction", preset === "fc:80/20" ? 0.2 : 0.3);
    setEvalInput("train_fraction", "");
    setEvalInput("test_start_fraction", "");
    setEvalInput("test_end_fraction", "");
  } else if (preset === "ad:full") {
    setEvalInput("eval_mode", "full");
    setEvalInput("train_fraction", "");
    setEvalInput("test_fraction", "");
  } else if (preset === "ad:50/50" || preset === "ad:70/30") {
    setEvalInput("eval_mode", "split");
    setEvalInput("train_fraction", preset === "ad:50/50" ? 0.5 : 0.7);
    setEvalInput("test_fraction", "");
  } else if (preset === "adroll:fixed200" || preset === "adroll:fixed100") {
    setEvalInput("eval_mode", "rolling");
    setEvalInput("rolling_window", preset === "adroll:fixed200" ? 200 : 100);
  } else if (preset === "adroll:expanding") {
    setEvalInput("eval_mode", "rolling");
    setEvalInput("rolling_window", "");
  } else if (preset === "adroll:overlap50") {
    setEvalInput("eval_mode", "rolling");
    setEvalInput("rolling_stride", Math.max(4, Math.floor(g.rollingHorizon / 2)));
  } else if (preset === "winroll:w100" || preset === "winroll:w200") {
    setEvalInput("eval_mode", "rolling");
    setEvalInput("rolling_window", preset === "winroll:w100" ? 100 : 200);
  } else if (preset === "winroll:nonoverlap") {
    setEvalInput("eval_mode", "rolling");
    setEvalInput("rolling_stride", g.rollingWindow);
  } else if (preset === "winroll:overlap50") {
    setEvalInput("eval_mode", "rolling");
    setEvalInput("rolling_stride", Math.max(8, Math.floor(g.rollingWindow / 2)));
  } else if (preset === "panel:k3" || preset === "panel:k5" || preset === "panel:k10") {
    setEvalInput("split_mode", "kfold");
    setEvalInput("cv_folds", Number(preset.slice(7)));
  } else if (preset === "panel:official") {
    setEvalInput("split_mode", "official");
    setEvalInput("test_fraction", "");
    if (g.task === "clustering") setEvalInput("fit_on", "train");
  } else if (preset.startsWith("panel:")) {
    const ratio = preset === "panel:80/20" ? 0.2 : preset === "panel:70/30" ? 0.3 : 0.4;
    setEvalInput("split_mode", "custom");
    setEvalInput("test_fraction", ratio);
    if (g.task === "clustering") setEvalInput("fit_on", "train");
  } else if (preset === "slice:full") {
    setEvalInput("slice_start", "");
    setEvalInput("slice_end", "");
  } else if (preset === "slice:first50") {
    const half = Math.max(10, Math.floor(g.total / 2));
    setEvalInput("slice_start", 0);
    setEvalInput("slice_end", half);
  } else if (preset === "slice:last50") {
    const half = Math.max(10, Math.floor(g.total / 2));
    setEvalInput("slice_start", g.total - half);
    setEvalInput("slice_end", "");
  }
  state.splitDirty = true;
  updateDataConfigSummary();
  renderPipeline();
  scheduleCodePreview(true);
}

function onStudioEvalModeClick(event) {
  const btn = event.target.closest("[data-studio-mode]");
  if (!btn) return;
  const mode = btn.dataset.studioMode;
  const task = el("taskSelect")?.value;
  const ev = collectEvalParams();
  const g = getSplitStudioGeometry();

  if (task === "classification" || task === "regression") {
    setEvalInput("split_mode", mode);
    if (mode === "official") {
      setEvalInput("test_fraction", "");
    } else if (mode === "custom" && ev.test_fraction === undefined) {
      setEvalInput("test_fraction", 0.2);
    } else if (mode === "kfold") {
      setEvalInput("test_fraction", "");
      if (!document.querySelector('[data-eval="cv_folds"]')?.value) {
        setEvalInput("cv_folds", 5);
      }
    }
  } else if (task === "clustering") {
    if (mode === "all") {
      setEvalInput("fit_on", "all");
    } else {
      setEvalInput("fit_on", "train");
      setEvalInput("split_mode", mode);
      if (mode === "official") setEvalInput("test_fraction", "");
      else if (mode === "custom" && ev.test_fraction === undefined) setEvalInput("test_fraction", 0.2);
    }
  } else if (task === "forecasting") {
    setEvalInput("eval_mode", mode);
    if (mode === "rolling") {
      if (ev.test_fraction === undefined && ev.train_fraction === undefined && ev.test_start_fraction === undefined) {
        setEvalInput("test_fraction", 0.3);
      }
      if (ev.rolling_window === undefined && g.activeLen >= 36) {
        setEvalInput("rolling_window", Math.min(48, Math.max(12, Math.round(g.activeLen * 0.25))));
      }
    }
  } else if (task === "anomaly_detection") {
    setEvalInput("eval_mode", mode);
    if (mode === "full") {
      setEvalInput("train_fraction", "");
      setEvalInput("test_fraction", "");
      setEvalInput("test_start_fraction", "");
      setEvalInput("test_end_fraction", "");
    } else if (mode === "split") {
      if (ev.train_fraction === undefined && ev.test_fraction === undefined) {
        setEvalInput("train_fraction", 0.5);
      }
    } else if (mode === "rolling") {
      if (ev.train_fraction === undefined && ev.test_fraction === undefined) {
        setEvalInput("train_fraction", 0.3);
      }
      if (ev.rolling_window === undefined && g.activeLen >= 40) {
        setEvalInput("rolling_window", Math.min(200, Math.max(24, Math.round(g.activeLen * 0.25))));
      }
    }
  } else if (task === "segmentation" || task === "causal") {
    setEvalInput("eval_mode", mode);
    if (mode === "rolling" && ev.rolling_window === undefined) {
      const defW = task === "causal"
        ? Math.max(40, Math.min(400, Math.round((g.activeLen || 400) / 3)))
        : Math.max(32, Math.min(120, Math.round((g.activeLen || 240) / 3)));
      setEvalInput("rolling_window", defW);
    }
  }

  state.splitDirty = true;
  updateDataConfigSummary();
  renderPipeline();
  scheduleCodePreview(true);
}

function onStudioRollingInput() {
  const g = getSplitStudioGeometry();
  const aVal = el("studioRollingWindow")?.value;
  const bVal = el("studioRollingHorizon")?.value;
  const cVal = el("studioRollingStride")?.value;
  if (g.mode === "panel" && g.isKFold) {
    if (aVal !== undefined && aVal !== "") setEvalInput("cv_folds", Math.max(2, Math.min(10, Number(aVal))));
    if (bVal !== undefined && bVal !== "") setEvalInput("seed", Number(bVal));
  } else if (g.task === "anomaly_detection") {
    if (aVal !== undefined) setEvalInput("rolling_window", aVal);
    if (bVal !== undefined) setEvalInput("rolling_step", bVal);
    if (cVal !== undefined) setEvalInput("rolling_stride", cVal);
  } else if (g.task === "segmentation" || g.task === "causal") {
    if (aVal !== undefined) setEvalInput("rolling_window", aVal);
    if (cVal !== undefined) setEvalInput("rolling_stride", cVal);
  } else {
    if (aVal !== undefined) setEvalInput("rolling_window", aVal);
    if (bVal !== undefined && bVal !== "") setEvalInput("horizon", bVal);
    if (cVal !== undefined) setEvalInput("rolling_stride", cVal);
  }
  state.splitDirty = true;
  updateDataConfigSummary();
  renderPipeline();
  scheduleCodePreview();
}

function stopRollingPlay() {
  if (state.rollingPlayTimer) {
    clearInterval(state.rollingPlayTimer);
    state.rollingPlayTimer = null;
  }
  const btn = el("rollPlayBtn");
  if (btn) {
    btn.classList.remove("playing");
    btn.textContent = "▶ Play";
  }
}

function _activeInteractiveItems(series) {
  if (!series) return null;
  if (
    series.kind === "rolling_forecast" ||
    series.kind === "rolling_anomaly" ||
    series.kind === "rolling_segmentation" ||
    series.kind === "rolling_causal"
  ) {
    return Array.isArray(series.windows) && series.windows.length ? series.windows : null;
  }
  if (series.kind === "kfold_classification" || series.kind === "kfold_regression") {
    return Array.isArray(series.folds) && series.folds.length ? series.folds : null;
  }
  return null;
}

function toggleRollingPlay() {
  if (state.rollingPlayTimer) {
    stopRollingPlay();
    return;
  }
  const items = _activeInteractiveItems(state.result?.series);
  if (!items || items.length <= 1) return;
  const btn = el("rollPlayBtn");
  if (btn) {
    btn.classList.add("playing");
    btn.textContent = "❚❚ Pause";
  }
  state.rollingPlayTimer = setInterval(() => {
    const cur = _activeInteractiveItems(state.result?.series);
    if (!cur || cur.length <= 1) {
      stopRollingPlay();
      return;
    }
    setRollingWindowIndex(((state.rollingActiveIdx || 0) + 1) % cur.length);
  }, 460);
}

function stepRollingWindow(delta) {
  stopRollingPlay();
  const items = _activeInteractiveItems(state.result?.series);
  if (!items) return;
  setRollingWindowIndex(Math.max(0, Math.min(items.length - 1, (state.rollingActiveIdx || 0) + delta)));
}

function setRollingWindowIndex(idx) {
  const items = _activeInteractiveItems(state.result?.series);
  if (!items) return;
  state.rollingActiveIdx = Math.max(0, Math.min(items.length - 1, Math.round(idx || 0)));
  syncRollingBar();
  highlightActiveRollingRow();
  renderSplitStudio();
  renderChart();
}

function highlightActiveRollingRow() {
  const wrap = el("tableWrap");
  if (!wrap) return;
  wrap.querySelectorAll("tr[data-rolling-idx]").forEach((tr) => {
    tr.classList.toggle("rolling-row-active", Number(tr.dataset.rollingIdx) === state.rollingActiveIdx);
  });
}

function syncRollingBar() {
  const bar = el("rollingBar");
  const series = state.result?.series;
  const items = _activeInteractiveItems(series);
  if (!bar) return;
  bar.hidden = !items;
  if (!items) {
    stopRollingPlay();
    return;
  }
  const idx = Math.max(0, Math.min(state.rollingActiveIdx || 0, items.length - 1));
  state.rollingActiveIdx = idx;
  const item = items[idx];
  const slider = el("rollWindowRange");
  if (slider) {
    slider.min = 0;
    slider.max = Math.max(0, items.length - 1);
    slider.value = idx;
  }

  // Configure view-mode pills per interactive series kind
  const viewModeDefs = {
    rolling_forecast: [
      ["inspect", "Inspect Window"],
      ["all", "All Windows"],
      ["band", "Mean & Band"],
    ],
    rolling_anomaly: [
      ["inspect", "Inspect Window"],
      ["all", "All Detections"],
      ["band", "Score Ribbon"],
    ],
    rolling_segmentation: [
      ["inspect", "Inspect Window"],
      ["all", "Aggregated CPs"],
    ],
    kfold_classification: [
      ["inspect", "Selected Fold"],
      ["all", "Pooled OOF"],
    ],
    kfold_regression: [
      ["inspect", "Selected Fold"],
      ["all", "All Folds"],
    ],
    rolling_causal: [["inspect", "Window DAG"]],
  };
  const defs = viewModeDefs[series.kind] || [["inspect", "Inspect"]];
  if (!defs.some(([v]) => v === state.rollingViewMode)) {
    state.rollingViewMode = defs[0][0];
  }
  const modeWrap = el("rollViewModes");
  if (modeWrap) {
    modeWrap.hidden = defs.length <= 1;
    modeWrap.innerHTML = defs
      .map(
        ([v, lbl]) =>
          `<button type="button" class="seg-btn${v === state.rollingViewMode ? " active" : ""}" data-roll-view="${v}" role="tab" aria-selected="${v === state.rollingViewMode ? "true" : "false"}">${lbl}</button>`
      )
      .join("");
  }

  const badge = el("rollWindowBadge");
  if (badge) {
    if (series.kind === "rolling_forecast") {
      const totalW = series.meta?.windows || items.length;
      badge.innerHTML =
        `Window <strong>#${item.window_num || idx + 1}/${totalW}</strong> · ` +
        `origin <strong>${item.origin}</strong> · ` +
        `L=${item.origin - item.context_start} → H=${item.horizon} · ` +
        `MAE <strong>${formatValue(item.mae)}</strong>`;
    } else if (series.kind === "rolling_anomaly") {
      badge.innerHTML =
        `Window <strong>#${item.window_num}/${items.length}</strong> · ` +
        `Fit [${item.context_start}:${item.origin}] → Score [${item.origin}:${item.origin + item.step}] · ` +
        `Detected <strong>${item.detected}</strong> · F1 <strong>${formatValue(item.f1)}</strong>`;
    } else if (series.kind === "rolling_segmentation") {
      badge.innerHTML =
        `Window <strong>#${item.window_num}/${items.length}</strong> · ` +
        `range <strong>[${item.start}:${item.end}]</strong> · ` +
        `CPs <strong>${(item.detected_cps || []).length}</strong> · CP F1 <strong>${formatValue(item.cp_f1)}</strong>`;
    } else if (series.kind === "kfold_classification") {
      badge.innerHTML =
        `Fold <strong>#${item.fold_num}/${items.length}</strong> · ` +
        `Train ${item.train_size} / Val ${item.val_size} · ` +
        `Acc <strong>${formatValue(item.accuracy)}</strong> · F1 <strong>${formatValue(item.macro_f1)}</strong>`;
    } else if (series.kind === "kfold_regression") {
      badge.innerHTML =
        `Fold <strong>#${item.fold_num}/${items.length}</strong> · ` +
        `Train ${item.train_size} / Val ${item.val_size} · ` +
        `MAE <strong>${formatValue(item.mae)}</strong> · R² <strong>${formatValue(item.r2)}</strong>`;
    } else if (series.kind === "rolling_causal") {
      badge.innerHTML =
        `Window <strong>#${item.window_num}/${items.length}</strong> · ` +
        `rows <strong>[${item.start}:${item.end}]</strong> · ` +
        `Edges <strong>${item.edges_count}</strong> · F1 <strong>${formatValue(item.edge_f1)}</strong> · SHD <strong>${item.shd}</strong>`;
    }
  }
}

function onChartCanvasClick(ev) {
  if (!_activeInteractiveItems(state.result?.series)) return;
  const rects = state.rollingBarHitRects || [];
  if (!rects.length) return;
  const canvas = el("chart");
  if (!canvas) return;
  const bounds = canvas.getBoundingClientRect();
  const x = ev.clientX - bounds.left;
  const y = ev.clientY - bounds.top;
  const hit = rects.find((r) => x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h);
  if (hit) {
    stopRollingPlay();
    setRollingWindowIndex(hit.idx);
  }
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
    const key = input.dataset.eval;
    const isHorizon = key === "horizon";
    if (input.value === "" || (!isHorizon && input.value === input.dataset.default)) return;
    if (input.tagName === "SELECT") {
      out[key] = input.value;
    } else {
      const num = Number(input.value);
      if (!Number.isNaN(num)) out[key] = num;
    }
  });
  return out;
}

function collectParams() {
  const params = { ...(state.extraParamOverrides || {}) };
  document.querySelectorAll("[data-param]").forEach((input) => {
    if (input.value === "") return;
    const num = Number(input.value);
    if (!Number.isNaN(num)) params[input.dataset.param] = num;
  });
  document.querySelectorAll("[data-extra]").forEach((input) => {
    if (input.dataset.type === "bool") {
      if (input.value !== input.dataset.default) {
        params[input.dataset.extra] = input.value === "true";
      }
    } else if (input.dataset.type === "str") {
      const trimmed = input.value.trim();
      if (trimmed !== "") {
        params[input.dataset.extra] = trimmed;
      } else if (input.dataset.default !== "") {
        params[input.dataset.extra] = null;
      }
    } else {
      if (input.value === input.dataset.default) return;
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
    "import importlib, importlib.util, subprocess, sys, urllib.request",
    "from pathlib import Path",
    "",
    'wheel_url = "https://github.com/NetManAIOps/libraryts/releases/download/colab-latest/sktime-0.40.1-py3-none-any.whl"',
    '_etag_file = Path("/tmp/.libraryts_wheel_etag")',
    '_remote_etag = ""',
    "try:",
    '    _req = urllib.request.Request(wheel_url, method="HEAD", headers={"User-Agent": "libraryts-colab"})',
    "    with urllib.request.urlopen(_req, timeout=8) as _resp:",
    '        _remote_etag = (_resp.headers.get("ETag") or _resp.headers.get("Last-Modified") or "").strip()',
    "except Exception:",
    "    pass",
    '_installed = importlib.util.find_spec("playground.colab") is not None',
    '_local_etag = _etag_file.read_text().strip() if _etag_file.is_file() else ""',
    "if (not _installed) or (_remote_etag and _remote_etag != _local_etag):",
    '    _pip = [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", "--no-cache-dir"]',
    "    if subprocess.call([*_pip, wheel_url]) != 0:",
    '        subprocess.check_call([*_pip, "git+https://github.com/NetManAIOps/libraryts.git"])',
    "    if _remote_etag:",
    "        _etag_file.write_text(_remote_etag)",
    "    importlib.invalidate_caches()",
    'if importlib.util.find_spec("skbase") is None:',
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
  delete state.datasetInfoCache[dataset.id];
  fetchDatasetInfo(dataset.id);
  renderParams();
  updateDataConfigSummary();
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
  const ev = collectEvalParams();
  const sliceDetail =
    ev.slice_start !== undefined || ev.slice_end !== undefined
      ? ` · slice [${ev.slice_start ?? ""}:${ev.slice_end ?? ""}]`
      : "";
  const lenDetail =
    state.datasetInfo?.length !== undefined
      ? ` · ${state.datasetInfo.length.toLocaleString()} pts`
      : state.datasetInfo?.train_instances !== undefined
      ? ` · ${state.datasetInfo.train_instances}/${state.datasetInfo.test_instances}`
      : "";
  const steps = [
    {
      stage: "Dataset",
      title: dataset?.name || "Select dataset",
      detail: dataset
        ? `${dataset.source}${dataset.online ? " · online" : ""}${lenDetail}${sliceDetail}`
        : "No dataset selected",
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
  if (!result) return computeEffectiveSplitSummary().pillText || "Pending";
  if (result.status !== "ok") return "Blocked";
  return result.data_summary?.split_label || "Metrics + table + log";
}

function evaluationDetail(result) {
  if (!result) {
    return computeEffectiveSplitSummary().previewText || "Run an experiment to populate this stage.";
  }
  if (result.status !== "ok") return result.error || "Runtime returned a blocked result.";
  const metrics = Object.entries(result.metrics || {})
    .slice(0, 3)
    .map(([name, value]) => `${name}=${formatValue(value)}`)
    .join(" · ");
  return metrics || result.summary || "Experiment finished.";
}

async function runExperiment() {
  const spec = buildCurrentSpec();
  const algoName = currentAlgorithm()?.name || spec.algorithm_id;
  const dsName = currentDataset()?.name || spec.dataset_id;
  const result = await submitRun(
    "api/run",
    spec,
    "Running",
    "runButton",
    `Running ${algoName} on ${dsName}…`,
    "Fitting estimator and computing evaluation metrics — first PyTorch or Numba run may take 10–30s."
  );
  if (result) {
    renderResult(result);
    const ms = result.duration_ms !== undefined ? ` · ${result.duration_ms} ms` : "";
    setStatus(`Complete${ms}`, "ok");
  }
}

async function submitRun(url, spec, label, buttonId, overlayTitle = "", overlayHint = "") {
  showProgress(label, overlayHint || "Executing on the LibraryTS backend…", buttonId, overlayTitle || `${label}…`);
  if (el(buttonId)) el(buttonId).disabled = true;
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
      setStatus("Blocked", "blocked");
      return null;
    }
    return result;
  } catch (error) {
    renderError(String(error));
    updateCompareControls();
    setStatus("Error", "error");
    return null;
  } finally {
    hideProgress();
    if (el(buttonId)) el(buttonId).disabled = false;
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
  const banner = el("errorBanner");
  if (banner) banner.hidden = true;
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

  el("runMeta").textContent = `${result.dataset.name} · ${result.algorithm.name} · ${result.duration_ms} ms`;
  stopRollingPlay();
  state.rollingActiveIdx = 0;
  state.splitDirty = false;
  updateApplyButton();
  renderMetrics(result.metrics);
  renderTable(result.tables);
  state.view = { start: 0, length: 0 };
  state.viewKey = null;
  updateCompareControls();
  renderComparisonTable();
  syncRollingBar();
  highlightActiveRollingRow();
  renderSplitStudio();
  renderChart();
  updateEmptyOverlay();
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
  const panel = el("tablePanel");
  if (!tables) {
    wrap.innerHTML = "";
    if (panel) panel.hidden = true;
    return;
  }
  let html = "";
  if (tables.forecast) {
    html = htmlTable(tables.forecast);
  } else if (tables.rolling) {
    html = rollingHtmlTable(tables.rolling);
  } else if (tables.predictions) {
    const cm = tables.confusion_matrix;
    html = htmlTable(tables.predictions) + confusionMatrix(cm);
  } else if (tables.detections) {
    html = htmlTable(tables.detections);
  } else if (tables.edges) {
    const truth = tables.true_edges
      ? `<h3 style="margin-top:18px">Ground-Truth Edges</h3>${htmlTable(tables.true_edges)}`
      : "";
    html = htmlTable(tables.edges) + truth;
  } else {
    const firstKey = Object.keys(tables).find((k) => Array.isArray(tables[k]) && tables[k].length > 0);
    if (firstKey) {
      html = htmlTable(tables[firstKey]);
    }
  }
  wrap.innerHTML = html;
  if (panel) panel.hidden = !html;
}

function htmlTable(rows) {
  if (!rows || rows.length === 0) return "<p>No rows.</p>";
  const columns = Object.keys(rows[0]);
  return `<table><thead><tr>${columns.map((col) => `<th>${escapeHtml(col)}</th>`).join("")}</tr></thead><tbody>${rows
    .map((row) => `<tr>${columns.map((col) => `<td>${escapeHtml(formatValue(row[col]))}</td>`).join("")}</tr>`)
    .join("")}</tbody></table>`;
}

function rollingHtmlTable(rows) {
  if (!rows || rows.length === 0) return "<p>No rolling windows.</p>";
  const columns = Object.keys(rows[0]);
  return `<table><thead><tr>${columns.map((col) => `<th>${escapeHtml(col)}</th>`).join("")}</tr></thead><tbody>${rows
    .map(
      (row, idx) =>
        `<tr class="rolling-row${idx === state.rollingActiveIdx ? " rolling-row-active" : ""}" data-rolling-idx="${idx}" title="Click to inspect this rolling window on the chart">${columns
          .map((col) => `<td>${escapeHtml(formatValue(row[col]))}</td>`)
          .join("")}</tr>`
    )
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
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, w, h);
  const result = state.result;
  const series = result?.series;
  if (!series) {
    updateEmptyOverlay();
    toggleChartControls(false);
    if (el("rollingBar")) el("rollingBar").hidden = true;
    return;
  }
  if (series.kind === "rolling_forecast") {
    toggleChartControls(false);
    syncRollingBar();
    drawRollingForecastChart(ctx, series, w, h);
    return;
  }
  if (series.kind === "rolling_anomaly") {
    toggleChartControls(false);
    syncRollingBar();
    drawRollingAnomalyChart(ctx, series, w, h);
    return;
  }
  if (series.kind === "rolling_segmentation") {
    toggleChartControls(false);
    syncRollingBar();
    drawRollingSegmentationChart(ctx, series, w, h);
    return;
  }
  if (series.kind === "kfold_classification") {
    toggleChartControls(false);
    syncRollingBar();
    drawKFoldClassificationChart(ctx, series, w, h);
    return;
  }
  if (series.kind === "kfold_regression") {
    toggleChartControls(false);
    syncRollingBar();
    drawKFoldRegressionChart(ctx, series, w, h);
    return;
  }
  if (series.kind === "rolling_causal") {
    toggleChartControls(false);
    syncRollingBar();
    drawRollingCausalChart(ctx, series, w, h);
    return;
  }
  if (el("rollingBar")) el("rollingBar").hidden = true;
  if (series.kind === "causal_graph") {
    toggleChartControls(false);
    drawCausalGraph(ctx, series, w, h);
    return;
  }
  if (series.kind === "changepoint") {
    toggleChartControls(false);
    drawChangePointChart(ctx, series, w, h);
    return;
  }
  if (series.kind === "transform_compare") {
    toggleChartControls(false);
    drawTransformCompare(ctx, series, w, h);
    return;
  }
  if (series.kind === "transform_overlay") {
    toggleChartControls(false);
    drawTransformOverlay(ctx, series, w, h);
    return;
  }
  if (series.kind === "decomposition") {
    toggleChartControls(false);
    drawDecomposition(ctx, series, w, h);
    return;
  }
  if (series.kind === "fitting") {
    toggleChartControls(false);
    drawFitting(ctx, series, w, h);
    return;
  }
  if (series.kind === "spectrum") {
    toggleChartControls(false);
    drawSpectrum(ctx, series, w, h);
    return;
  }
  if (series.kind === "acf") {
    toggleChartControls(false);
    drawAcfChart(ctx, series, w, h);
    return;
  }
  if (series.kind === "dtw_alignment") {
    toggleChartControls(false);
    drawDtwAlignment(ctx, series, w, h);
    return;
  }
  if (series.kind === "sbd_ncc") {
    toggleChartControls(false);
    drawSbdNcc(ctx, series, w, h);
    return;
  }
  if (series.kind === "sax_segments") {
    toggleChartControls(false);
    drawSaxSegments(ctx, series, w, h);
    return;
  }
  if (series.kind === "pair_series") {
    toggleChartControls(false);
    drawPairSeries(ctx, series, w, h);
    return;
  }
  if (series.kind === "pair_smoothing") {
    toggleChartControls(false);
    drawPairSmoothing(ctx, series, w, h);
    return;
  }
  if (series.kind === "smets_breakdown") {
    toggleChartControls(false);
    drawSmetsBreakdown(ctx, series, w, h);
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
    drawClustering(ctx, series, w, h);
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
    const rawCw = state.result.spec?.params?.context_window ?? meta.context_window;
    const cw = rawCw === undefined || rawCw === null || rawCw === "" ? 0 : Number(rawCw);
    if (cw > 0) {
      const hz = meta.horizon || 1;
      length = Math.min(total, cw + hz);
      const testStart = meta.test_start ?? total;
      start = Math.max(0, Math.min(testStart - cw, total - length));
    } else if (state.chartDisplayStart > 0 && state.chartDisplayStart < total - 2) {
      start = state.chartDisplayStart;
      length = total - start;
    } else {
      start = 0;
      length = total;
    }
  } else if (state.chartDisplayStart > 0 && state.chartDisplayStart < total - 2) {
    start = state.chartDisplayStart;
    length = total - start;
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
    ctx.fillStyle = "rgba(37, 99, 235, 0.04)";
    ctx.fillRect(pad, pad, Math.max(0, x0 - pad), h - pad * 2);
    ctx.fillStyle = "rgba(16, 163, 127, 0.09)";
    ctx.fillRect(x0, pad, Math.max(0, w - pad - x0), h - pad * 2);
    ctx.save();
    ctx.strokeStyle = "#10a37f";
    ctx.lineWidth = 1.4;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(x0, pad);
    ctx.lineTo(x0, h - pad);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.font = '600 10.5px ui-monospace, "SF Mono", Menlo, monospace';
    if (x0 - pad > 55) {
      ctx.fillStyle = "#1d4ed8";
      ctx.fillText("Train", pad + 6, pad + 14);
    }
    if (w - pad - x0 > 46) {
      ctx.fillStyle = "#0b7a5e";
      ctx.fillText("Test", x0 + 6, pad + 14);
    }
    ctx.restore();
  }
  drawAxes(ctx, w, h, pad);
  drawLine(ctx, points, "actual", "#0d0d0d", min, max, w, h, pad);
  drawLine(ctx, points, "prediction", "#10a37f", min, max, w, h, pad);
  if (points.length) {
    ctx.fillStyle = "#8e8e93";
    ctx.font = '10.5px ui-monospace, "SF Mono", Menlo, monospace';
    ctx.fillText(String(points[0].x ?? 0), pad, h - 12);
    const endLbl = String(points[points.length - 1].x ?? points.length - 1);
    ctx.fillText(endLbl, Math.max(pad + 60, w - pad - ctx.measureText(endLbl).width), h - 12);
  }
  drawLegend(ctx, [["actual", "#0d0d0d"], ["prediction", "#10a37f"], ["train", "rgba(37,99,235,0.28)"], ["test", "rgba(16,163,127,0.34)"]], w);
}

function drawRollingForecastChart(ctx, series, w, h) {
  const points = series.points || [];
  const windows = series.windows || [];
  const meta = series.meta || {};
  const total = Math.max(1, meta.total || points.length);
  const viewStart = Math.max(0, Math.min(state.chartDisplayStart || 0, Math.max(0, total - 4)));
  const viewMode = state.rollingViewMode || "inspect";
  const activeIdx = Math.max(0, Math.min(state.rollingActiveIdx || 0, Math.max(0, windows.length - 1)));
  const activeWin = windows[activeIdx] || null;

  const legendItems =
    viewMode === "band"
      ? [
          ["actual", "#0d0d0d"],
          ["rolling mean", "#10a37f"],
          ["min–max band", "rgba(16,163,127,0.26)"],
          ["test region", "rgba(16,163,127,0.14)"],
        ]
      : viewMode === "all"
      ? [
          ["actual", "#0d0d0d"],
          ["rolling forecasts", "#10a37f"],
          ["selected window", "#2563eb"],
        ]
      : [
          ["actual", "#0d0d0d"],
          [meta.is_expanding ? "expanding lookback" : `lookback L=${meta.window_length}`, "#2563eb"],
          [`forecast H=${meta.horizon}`, "#10a37f"],
          ["other windows", "rgba(16,163,127,0.30)"],
        ];
  const legendH = drawLegend(ctx, legendItems, w);

  const padL = 42;
  const padR = 18;
  const pw = Math.max(120, w - padL - padR);
  const topY = legendH + 10;
  const hasBarStrip = windows.length > 0;
  const mainH = hasBarStrip ? Math.floor((h - topY - 34) * 0.70) : h - topY - 26;
  const barTop = topY + mainH + 24;
  const barH = Math.max(46, h - barTop - 16);

  const visiblePts = points.filter((p) => p.x >= viewStart);
  const yVals = [];
  visiblePts.forEach((p) => {
    if (typeof p.actual === "number") yVals.push(p.actual);
  });
  windows.forEach((win) => {
    if (win.origin + win.horizon < viewStart) return;
    (win.preds || []).forEach((v) => {
      if (typeof v === "number") yVals.push(v);
    });
    (win.actuals || []).forEach((v) => {
      if (typeof v === "number") yVals.push(v);
    });
  });
  const rawMin = yVals.length ? Math.min(...yVals) : 0;
  const rawMax = yVals.length ? Math.max(...yVals) : 1;
  const yPad = (rawMax - rawMin || 1) * 0.06;
  const minY = rawMin - yPad;
  const maxY = rawMax + yPad;
  const ySpan = maxY - minY || 1;

  const xDenom = Math.max(1, total - 1 - viewStart);
  const toX = (xVal) => padL + ((xVal - viewStart) / xDenom) * pw;
  const toY = (val) => topY + mainH - ((val - minY) / ySpan) * mainH;

  // Clip main chart drawing cleanly to plot area
  ctx.save();
  ctx.beginPath();
  ctx.rect(padL, topY, pw, mainH);
  ctx.clip();

  // Subtle Train / Test background zones
  const testStart = meta.test_start ?? total;
  const testEnd = meta.test_end ?? total;
  const xTestStart = Math.max(padL, Math.min(padL + pw, toX(testStart)));
  const xTestEnd = Math.max(padL, Math.min(padL + pw, toX(testEnd)));
  if (xTestStart > padL) {
    ctx.fillStyle = "rgba(37, 99, 235, 0.03)";
    ctx.fillRect(padL, topY, xTestStart - padL, mainH);
  }
  if (xTestEnd > xTestStart) {
    ctx.fillStyle = "rgba(16, 163, 127, 0.055)";
    ctx.fillRect(xTestStart, topY, xTestEnd - xTestStart, mainH);
  }

  // Selected window highlight shading in Inspect mode
  if (viewMode === "inspect" && activeWin) {
    const xCtx0 = Math.max(padL, toX(activeWin.context_start));
    const xOrig = Math.max(padL, Math.min(padL + pw, toX(activeWin.origin)));
    const xHor1 = Math.min(padL + pw, toX(activeWin.origin + activeWin.horizon - 1));
    if (xOrig > xCtx0) {
      ctx.fillStyle = "rgba(37, 99, 235, 0.13)";
      ctx.fillRect(xCtx0, topY, xOrig - xCtx0, mainH);
    }
    if (xHor1 > xOrig) {
      ctx.fillStyle = "rgba(16, 163, 127, 0.14)";
      ctx.fillRect(xOrig, topY, xHor1 - xOrig, mainH);
    }
  }

  // Test region divider line
  if (testStart >= viewStart && testStart <= total) {
    ctx.save();
    ctx.strokeStyle = "rgba(16, 163, 127, 0.55)";
    ctx.lineWidth = 1.2;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(xTestStart, topY);
    ctx.lineTo(xTestStart, topY + mainH);
    ctx.stroke();
    ctx.restore();
  }

  // Full actual curve
  ctx.beginPath();
  ctx.strokeStyle = "#0d0d0d";
  ctx.lineWidth = 1.75;
  let startedActual = false;
  visiblePts.forEach((p) => {
    if (typeof p.actual !== "number") {
      startedActual = false;
      return;
    }
    const px = toX(p.x);
    const py = toY(p.actual);
    if (!startedActual) {
      ctx.moveTo(px, py);
      startedActual = true;
    } else {
      ctx.lineTo(px, py);
    }
  });
  ctx.stroke();

  if (viewMode === "band" && windows.length > 0) {
    // Aggregate per-timestamp mean / min / max across all overlapping rolling windows
    const buckets = new Map();
    windows.forEach((win) => {
      (win.preds || []).forEach((val, k) => {
        if (typeof val !== "number") return;
        const t = win.origin + k;
        if (t < viewStart) return;
        let b = buckets.get(t);
        if (!b) {
          b = { sum: 0, count: 0, min: val, max: val };
          buckets.set(t, b);
        }
        b.sum += val;
        b.count += 1;
        if (val < b.min) b.min = val;
        if (val > b.max) b.max = val;
      });
    });
    const ts = [...buckets.keys()].sort((a, b) => a - b);
    if (ts.length >= 2) {
      ctx.beginPath();
      ts.forEach((t, i) => {
        const px = toX(t);
        const py = toY(buckets.get(t).max);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      for (let i = ts.length - 1; i >= 0; i--) {
        const t = ts[i];
        ctx.lineTo(toX(t), toY(buckets.get(t).min));
      }
      ctx.closePath();
      ctx.fillStyle = "rgba(16, 163, 127, 0.20)";
      ctx.fill();

      ctx.beginPath();
      ctx.strokeStyle = "#10a37f";
      ctx.lineWidth = 2.2;
      ts.forEach((t, i) => {
        const b = buckets.get(t);
        const px = toX(t);
        const py = toY(b.sum / b.count);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
    }
  } else if (viewMode === "all") {
    const palette = ["#10a37f", "#2563eb", "#d97706", "#7c3aed"];
    const nonOverlap = (meta.step_length || 1) >= (meta.horizon || 1);
    windows.forEach((win, idx) => {
      const preds = win.preds || [];
      if (!preds.length) return;
      const isSel = idx === activeIdx;
      ctx.beginPath();
      ctx.strokeStyle = isSel
        ? "#0d0d0d"
        : nonOverlap
        ? palette[idx % palette.length]
        : "rgba(16, 163, 127, 0.45)";
      ctx.lineWidth = isSel ? 2.6 : nonOverlap ? 2.0 : 1.35;
      let st = false;
      preds.forEach((val, k) => {
        const t = win.origin + k;
        if (typeof val !== "number" || t < viewStart) {
          st = false;
          return;
        }
        const px = toX(t);
        const py = toY(val);
        if (!st) {
          ctx.moveTo(px, py);
          st = true;
        } else {
          ctx.lineTo(px, py);
        }
      });
      ctx.stroke();
      // Subtle origin dot
      if (win.origin >= viewStart && typeof preds[0] === "number") {
        ctx.fillStyle = isSel ? "#0d0d0d" : "#10a37f";
        ctx.beginPath();
        ctx.arc(toX(win.origin), toY(preds[0]), isSel ? 3.5 : 2.1, 0, Math.PI * 2);
        ctx.fill();
      }
    });
  } else {
    // Inspect Window mode: ghost fan of all windows + bold active Lookback & Forecast
    windows.forEach((win, idx) => {
      if (idx === activeIdx) return;
      const preds = win.preds || [];
      if (!preds.length) return;
      ctx.beginPath();
      ctx.strokeStyle = "rgba(16, 163, 127, 0.22)";
      ctx.lineWidth = 1.2;
      let st = false;
      preds.forEach((val, k) => {
        const t = win.origin + k;
        if (typeof val !== "number" || t < viewStart) {
          st = false;
          return;
        }
        const px = toX(t);
        const py = toY(val);
        if (!st) {
          ctx.moveTo(px, py);
          st = true;
        } else {
          ctx.lineTo(px, py);
        }
      });
      ctx.stroke();
    });

    if (activeWin) {
      // Bold blue highlight over active Lookback actual curve
      ctx.beginPath();
      ctx.strokeStyle = "#2563eb";
      ctx.lineWidth = 2.4;
      let stCtx = false;
      visiblePts.forEach((p) => {
        if (p.x < activeWin.context_start || p.x > activeWin.origin || typeof p.actual !== "number") {
          stCtx = false;
          return;
        }
        const px = toX(p.x);
        const py = toY(p.actual);
        if (!stCtx) {
          ctx.moveTo(px, py);
          stCtx = true;
        } else {
          ctx.lineTo(px, py);
        }
      });
      ctx.stroke();

      // Translucent error ribbon between actuals and preds in active horizon
      const preds = activeWin.preds || [];
      const acts = activeWin.actuals || [];
      if (preds.length >= 2 && acts.length === preds.length) {
        ctx.beginPath();
        preds.forEach((v, k) => {
          const px = toX(activeWin.origin + k);
          const py = toY(v);
          if (k === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        for (let k = acts.length - 1; k >= 0; k--) {
          ctx.lineTo(toX(activeWin.origin + k), toY(acts[k]));
        }
        ctx.closePath();
        ctx.fillStyle = "rgba(16, 163, 127, 0.18)";
        ctx.fill();
      }

      // Bold emerald forecast trajectory for active window
      ctx.beginPath();
      ctx.strokeStyle = "#10a37f";
      ctx.lineWidth = 2.6;
      preds.forEach((val, k) => {
        if (typeof val !== "number") return;
        const px = toX(activeWin.origin + k);
        const py = toY(val);
        if (k === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Markers on short horizons
      if (preds.length <= 36) {
        ctx.fillStyle = "#10a37f";
        preds.forEach((val, k) => {
          if (typeof val !== "number") return;
          ctx.beginPath();
          ctx.arc(toX(activeWin.origin + k), toY(val), 2.8, 0, Math.PI * 2);
          ctx.fill();
        });
      }

      // Crisp vertical origin line + inline labels
      const xOrig = toX(activeWin.origin);
      if (xOrig >= padL && xOrig <= padL + pw) {
        ctx.save();
        ctx.strokeStyle = "#0d0d0d";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(xOrig, topY);
        ctx.lineTo(xOrig, topY + mainH);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.font = '600 10px ui-monospace, "SF Mono", Menlo, monospace';
        const lookLbl = meta.is_expanding
          ? `Lookback [0:${activeWin.origin}]`
          : `Lookback L=${activeWin.origin - activeWin.context_start}`;
        const xCtx0 = Math.max(padL, toX(activeWin.context_start));
        if (xOrig - xCtx0 > 74) {
          ctx.fillStyle = "#1d4ed8";
          ctx.fillText(lookLbl, xCtx0 + 5, topY + 13);
        }
        const fcLbl = `#${activeWin.window_num || activeIdx + 1} H=${activeWin.horizon}`;
        if (padL + pw - xOrig > 56) {
          ctx.fillStyle = "#0b7a5e";
          ctx.fillText(fcLbl, xOrig + 5, topY + 13);
        }
        ctx.restore();
      }
    }
  }
  ctx.restore();

  // Plot frame + X ticks
  ctx.strokeStyle = "#e7e7e7";
  ctx.lineWidth = 1;
  ctx.strokeRect(padL, topY, pw, mainH);
  ctx.fillStyle = "#8e8e93";
  ctx.font = '10px ui-monospace, "SF Mono", Menlo, monospace';
  ctx.fillText(String(viewStart), padL, topY + mainH + 12);
  const endLbl = String(total - 1);
  ctx.fillText(endLbl, Math.max(padL + 60, padL + pw - ctx.measureText(endLbl).width), topY + mainH + 12);
  ctx.fillText(formatValue(maxY), 4, topY + 9);
  ctx.fillText(formatValue(minY), 4, topY + mainH - 2);

  // Bottom Tier: Clickable Per-Window MAE Bar Chart
  state.rollingBarHitRects = [];
  if (hasBarStrip) {
    ctx.strokeStyle = "#e7e7e7";
    ctx.fillStyle = "#fbfbfa";
    ctx.fillRect(padL, barTop, pw, barH);
    ctx.strokeRect(padL, barTop, pw, barH);

    const maes = windows.map((win) => (typeof win.mae === "number" ? win.mae : 0));
    const maxMae = Math.max(...maes, 1e-9);
    const meanMae = maes.reduce((a, b) => a + b, 0) / Math.max(1, maes.length);
    const slotW = pw / windows.length;
    const barW = Math.max(2, Math.min(28, slotW - (windows.length > 40 ? 1 : 3)));
    const innerTop = barTop + 14;
    const innerH = Math.max(16, barH - 18);

    windows.forEach((win, idx) => {
      const m = maes[idx];
      const bh = Math.max(2, (m / maxMae) * innerH);
      const bx = padL + idx * slotW + (slotW - barW) / 2;
      const by = innerTop + innerH - bh;
      const isSel = idx === activeIdx;
      ctx.fillStyle = isSel ? "#10a37f" : "rgba(13, 13, 13, 0.24)";
      ctx.fillRect(bx, by, barW, bh);
      if (isSel) {
        ctx.strokeStyle = "#0b7a5e";
        ctx.lineWidth = 1.2;
        ctx.strokeRect(bx, by, barW, bh);
      }
      state.rollingBarHitRects.push({
        idx,
        x: padL + idx * slotW,
        y: barTop,
        w: slotW,
        h: barH,
      });
    });

    // Mean MAE horizontal dashed line
    const meanY = innerTop + innerH - (meanMae / maxMae) * innerH;
    ctx.save();
    ctx.strokeStyle = "#d97706";
    ctx.lineWidth = 1.2;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(padL, meanY);
    ctx.lineTo(padL + pw, meanY);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = "#525252";
    ctx.font = '600 10px ui-monospace, "SF Mono", Menlo, monospace';
    ctx.fillText(
      `Per-window MAE (click any bar to inspect) · Mean=${formatValue(meanMae)}`,
      padL + 6,
      barTop + 11
    );
  }
}

function drawForecastOverlay(ctx, baseSlice, runs, startIdx, w, h) {
  const firstTest = baseSlice.findIndex((p) => p.split === "test");
  const legendItems = [
    ["actual", "#0d0d0d"],
    ...runs.map((run) => [run.label, run.color]),
    ...(firstTest >= 0 ? [["test region", "rgba(16,163,127,0.32)"]] : []),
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
    ctx.fillStyle = "rgba(37, 99, 235, 0.035)";
    ctx.fillRect(sidePad, topPad, Math.max(0, x0 - sidePad), h - topPad - bottomPad);
    ctx.fillStyle = "rgba(16, 163, 127, 0.08)";
    ctx.fillRect(x0, topPad, Math.max(0, w - sidePad - x0), h - topPad - bottomPad);
    ctx.save();
    ctx.strokeStyle = "#10a37f";
    ctx.lineWidth = 1.3;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(x0, topPad);
    ctx.lineTo(x0, h - bottomPad);
    ctx.stroke();
    ctx.restore();
  }

  drawAxesBox(ctx, w, h, sidePad, topPad, bottomPad);
  drawLineBox(ctx, baseSlice, "actual", "#0d0d0d", min, max, w, h, sidePad, topPad, bottomPad, 2.2);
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
  if (baseSlice.length) {
    ctx.fillStyle = "#8e8e93";
    ctx.font = '10.5px ui-monospace, "SF Mono", Menlo, monospace';
    ctx.fillText(String(baseSlice[0].x ?? 0), sidePad, h - 10);
    const endLbl = String(baseSlice[baseSlice.length - 1].x ?? baseSlice.length - 1);
    ctx.fillText(endLbl, Math.max(sidePad + 60, w - sidePad - ctx.measureText(endLbl).width), h - 10);
  }
}

function drawAnomalyWindow(ctx, points, w, h) {
  const values = points.map((p) => p.value).filter((v) => typeof v === "number");
  const min = Math.min(...values);
  const max = Math.max(...values);
  const pad = 38;
  const hasTrain = points.some((p) => p.split === "train");
  const firstTest = hasTrain ? points.findIndex((p) => p.split === "test") : -1;
  if (firstTest >= 0) {
    const x0 = pad + (firstTest / Math.max(points.length - 1, 1)) * (w - pad * 2);
    ctx.fillStyle = "rgba(37, 99, 235, 0.045)";
    ctx.fillRect(pad, pad, Math.max(0, x0 - pad), h - pad * 2);
    ctx.fillStyle = "rgba(16, 163, 127, 0.08)";
    ctx.fillRect(x0, pad, Math.max(0, w - pad - x0), h - pad * 2);
    ctx.save();
    ctx.strokeStyle = "#10a37f";
    ctx.lineWidth = 1.4;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(x0, pad);
    ctx.lineTo(x0, h - pad);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.font = '600 10.5px ui-monospace, "SF Mono", Menlo, monospace';
    if (x0 - pad > 52) {
      ctx.fillStyle = "#1d4ed8";
      ctx.fillText("Fit", pad + 6, pad + 14);
    }
    if (w - pad - x0 > 56) {
      ctx.fillStyle = "#0b7a5e";
      ctx.fillText("Score", x0 + 6, pad + 14);
    }
    ctx.restore();
  }
  drawAxes(ctx, w, h, pad);
  drawLine(ctx, points, "value", "#0d0d0d", min, max, w, h, pad);
  drawAnomalies(ctx, points, min, max, w, h, pad);
  if (points.length) {
    ctx.fillStyle = "#8e8e93";
    ctx.font = '10.5px ui-monospace, "SF Mono", Menlo, monospace';
    ctx.fillText(String(points[0].x ?? 0), pad, h - 12);
    const endLbl = String(points[points.length - 1].x ?? points.length - 1);
    ctx.fillText(endLbl, Math.max(pad + 60, w - pad - ctx.measureText(endLbl).width), h - 12);
  }
  const legendItems = [
    ["signal", "#0d0d0d"],
    ["predicted anomaly", "#dc2626"],
    ["ground truth", "#10a37f"],
  ];
  if (firstTest >= 0) {
    legendItems.push(["fit", "rgba(37,99,235,0.28)"], ["score", "rgba(16,163,127,0.34)"]);
  }
  drawLegend(ctx, legendItems, w);
}

function _drawClickableMetricStrip(ctx, values, activeIdx, padL, barTop, pw, barH, title, { showLabels = false, labels = null } = {}) {
  state.rollingBarHitRects = [];
  if (!values.length) return;
  ctx.strokeStyle = "#e7e7e7";
  ctx.fillStyle = "#fbfbfa";
  ctx.fillRect(padL, barTop, pw, barH);
  ctx.strokeRect(padL, barTop, pw, barH);

  const safeVals = values.map((v) => (typeof v === "number" && Number.isFinite(v) ? Math.max(0, v) : 0));
  const maxV = Math.max(...safeVals, 1e-6);
  const meanV = safeVals.reduce((a, b) => a + b, 0) / Math.max(1, safeVals.length);
  const slotW = pw / safeVals.length;
  const barW = Math.max(3, Math.min(46, slotW - (safeVals.length > 30 ? 1.5 : 8)));
  const innerTop = barTop + 16;
  const innerBottomPad = showLabels ? 14 : 4;
  const innerH = Math.max(14, barH - 16 - innerBottomPad);

  safeVals.forEach((v, idx) => {
    const bh = Math.max(2, (v / maxV) * innerH);
    const bx = padL + idx * slotW + (slotW - barW) / 2;
    const by = innerTop + innerH - bh;
    const isSel = idx === activeIdx;
    ctx.fillStyle = isSel ? "#10a37f" : "rgba(13, 13, 13, 0.24)";
    ctx.fillRect(bx, by, barW, bh);
    if (isSel) {
      ctx.strokeStyle = "#0b7a5e";
      ctx.lineWidth = 1.2;
      ctx.strokeRect(bx, by, barW, bh);
    }
    if (showLabels && safeVals.length <= 12) {
      ctx.fillStyle = isSel ? "#0b7a5e" : "#525252";
      ctx.font = '600 9.5px ui-monospace, "SF Mono", Menlo, monospace';
      ctx.textAlign = "center";
      ctx.fillText(labels ? labels[idx] : `#${idx + 1}`, padL + idx * slotW + slotW / 2, barTop + barH - 3);
      ctx.textAlign = "left";
    }
    state.rollingBarHitRects.push({ idx, x: padL + idx * slotW, y: barTop, w: slotW, h: barH });
  });

  const meanY = innerTop + innerH - (meanV / maxV) * innerH;
  ctx.save();
  ctx.strokeStyle = "#d97706";
  ctx.lineWidth = 1.2;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(padL, meanY);
  ctx.lineTo(padL + pw, meanY);
  ctx.stroke();
  ctx.restore();

  ctx.fillStyle = "#525252";
  ctx.font = '600 10px ui-monospace, "SF Mono", Menlo, monospace';
  ctx.fillText(`${title} · Mean=${formatValue(meanV)}`, padL + 6, barTop + 11);
}

function drawRollingAnomalyChart(ctx, series, w, h) {
  const points = series.points || [];
  const windows = series.windows || [];
  const meta = series.meta || {};
  const total = Math.max(1, meta.total || points.length);
  const viewStart = Math.max(0, Math.min(state.chartDisplayStart || 0, Math.max(0, total - 4)));
  const viewMode = state.rollingViewMode || "inspect";
  const activeIdx = Math.max(0, Math.min(state.rollingActiveIdx || 0, Math.max(0, windows.length - 1)));
  const activeWin = windows[activeIdx] || null;

  const legendItems =
    viewMode === "band"
      ? [["signal", "#0d0d0d"], ["anomaly score", "#2563eb"], ["predicted", "#dc2626"], ["ground truth", "#10a37f"]]
      : [
          ["signal", "#0d0d0d"],
          ["fit lookback", "#2563eb"],
          ["score chunk", "#10a37f"],
          ["predicted anomaly", "#dc2626"],
          ["ground truth", "#2e7d32"],
        ];
  const legendH = drawLegend(ctx, legendItems, w);
  const padL = 42;
  const padR = 18;
  const pw = Math.max(120, w - padL - padR);
  const topY = legendH + 10;
  const mainH = Math.floor((h - topY - 34) * (viewMode === "band" ? 0.50 : 0.70));
  const scoreTop = topY + mainH + 10;
  const scoreH = viewMode === "band" ? Math.max(36, Math.floor((h - topY - 34) * 0.20)) : 0;
  const barTop = viewMode === "band" ? scoreTop + scoreH + 16 : topY + mainH + 24;
  const barH = Math.max(44, h - barTop - 14);

  const visPts = points.filter((p) => p.x >= viewStart);
  const vals = visPts.map((p) => p.value).filter((v) => typeof v === "number");
  const mn = vals.length ? Math.min(...vals) : 0;
  const mx = vals.length ? Math.max(...vals) : 1;
  const yPad = (mx - mn || 1) * 0.08;
  const minY = mn - yPad;
  const maxY = mx + yPad;
  const ySpan = maxY - minY || 1;
  const xDenom = Math.max(1, total - 1 - viewStart);
  const toX = (xVal) => padL + ((xVal - viewStart) / xDenom) * pw;
  const toY = (v) => topY + mainH - ((v - minY) / ySpan) * mainH;

  ctx.save();
  ctx.beginPath();
  ctx.rect(padL, topY, pw, mainH);
  ctx.clip();

  const xTs = Math.max(padL, Math.min(padL + pw, toX(meta.test_start ?? 0)));
  if (xTs > padL) {
    ctx.fillStyle = "rgba(37, 99, 235, 0.03)";
    ctx.fillRect(padL, topY, xTs - padL, mainH);
  }
  ctx.fillStyle = "rgba(16, 163, 127, 0.045)";
  ctx.fillRect(xTs, topY, Math.max(0, padL + pw - xTs), mainH);

  if (activeWin) {
    const xCtx = Math.max(padL, toX(activeWin.context_start));
    const xOrig = Math.max(padL, Math.min(padL + pw, toX(activeWin.origin)));
    const xEnd = Math.min(padL + pw, toX(activeWin.origin + activeWin.step));
    if (viewMode === "inspect") {
      if (xOrig > xCtx) {
        ctx.fillStyle = "rgba(37, 99, 235, 0.14)";
        ctx.fillRect(xCtx, topY, xOrig - xCtx, mainH);
      }
      if (xEnd > xOrig) {
        ctx.fillStyle = "rgba(16, 163, 127, 0.16)";
        ctx.fillRect(xOrig, topY, xEnd - xOrig, mainH);
      }
    } else {
      ctx.strokeStyle = "rgba(16, 163, 127, 0.7)";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(xOrig, topY + 1, Math.max(2, xEnd - xOrig), mainH - 2);
    }
  }

  // Signal line
  ctx.beginPath();
  ctx.strokeStyle = "#0d0d0d";
  ctx.lineWidth = 1.5;
  visPts.forEach((p, i) => {
    const px = toX(p.x);
    const py = toY(p.value);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.stroke();

  // Highlight active lookback curve in blue during Inspect mode
  if (viewMode === "inspect" && activeWin) {
    ctx.beginPath();
    ctx.strokeStyle = "#2563eb";
    ctx.lineWidth = 2.2;
    let st = false;
    visPts.forEach((p) => {
      if (p.x < activeWin.context_start || p.x > activeWin.origin) {
        st = false;
        return;
      }
      const px = toX(p.x);
      const py = toY(p.value);
      if (!st) {
        ctx.moveTo(px, py);
        st = true;
      } else {
        ctx.lineTo(px, py);
      }
    });
    ctx.stroke();
  }

  // Ground truth & predicted anomaly markers
  const activePredSet = new Set(activeWin?.pred_indices || []);
  visPts.forEach((p) => {
    const px = toX(p.x);
    const py = toY(p.value);
    if (p.actual_anomaly) {
      ctx.fillStyle = "rgba(46, 125, 50, 0.78)";
      ctx.fillRect(px - 1.5, py - 9, 3, 18);
    }
    if (p.predicted_anomaly) {
      const inActive = viewMode !== "inspect" || activePredSet.has(p.x);
      ctx.fillStyle = inActive ? "#dc2626" : "rgba(220, 38, 38, 0.25)";
      ctx.beginPath();
      ctx.arc(px, py, inActive ? 4.2 : 2.6, 0, Math.PI * 2);
      ctx.fill();
    }
  });

  // Origin divider
  if (activeWin) {
    const xOrig = toX(activeWin.origin);
    ctx.save();
    ctx.strokeStyle = "#0d0d0d";
    ctx.lineWidth = 1.4;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(xOrig, topY);
    ctx.lineTo(xOrig, topY + mainH);
    ctx.stroke();
    ctx.restore();
  }
  ctx.restore();

  ctx.strokeStyle = "#e7e7e7";
  ctx.strokeRect(padL, topY, pw, mainH);

  // Optional Score Ribbon sub-panel
  if (viewMode === "band" && scoreH > 0) {
    const scPts = (series.stitched_scores || []).filter((p) => p.x >= viewStart);
    ctx.strokeStyle = "#e7e7e7";
    ctx.fillStyle = "#fbfbfa";
    ctx.fillRect(padL, scoreTop, pw, scoreH);
    ctx.strokeRect(padL, scoreTop, pw, scoreH);
    if (scPts.length >= 2) {
      const sVals = scPts.map((p) => p.score || 0);
      const sMin = Math.min(...sVals);
      const sMax = Math.max(...sVals);
      const sSpan = sMax - sMin || 1;
      ctx.beginPath();
      ctx.strokeStyle = "#2563eb";
      ctx.lineWidth = 1.6;
      scPts.forEach((pt, i) => {
        const px = toX(pt.x);
        const py = scoreTop + scoreH - 4 - (((pt.score || 0) - sMin) / sSpan) * (scoreH - 12);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      drawLabel(ctx, "Stitched anomaly score", padL + 6, scoreTop + 11);
    }
  }

  ctx.fillStyle = "#8e8e93";
  ctx.font = '10px ui-monospace, "SF Mono", Menlo, monospace';
  ctx.fillText(String(viewStart), padL, topY + mainH + 11);
  const endLbl = String(total - 1);
  ctx.fillText(endLbl, Math.max(padL + 60, padL + pw - ctx.measureText(endLbl).width), topY + mainH + 11);

  const hasAnyF1 = windows.some((win) => (win.f1 || 0) > 0);
  _drawClickableMetricStrip(
    ctx,
    windows.map((win) => (hasAnyF1 ? win.f1 || 0 : win.detected || 0)),
    activeIdx,
    padL,
    barTop,
    pw,
    barH,
    hasAnyF1 ? "Per-window F1 (click bar to inspect)" : "Per-window Detected anomalies (click bar to inspect)"
  );
}

function drawRollingSegmentationChart(ctx, series, w, h) {
  const points = series.points || [];
  const windows = series.windows || [];
  const aggCps = (series.change_points || []).slice().sort((a, b) => a - b);
  const trueCps = (series.true_change_points || []).slice().sort((a, b) => a - b);
  const total = Math.max(1, series.meta?.total || points.length);
  const viewStart = Math.max(0, Math.min(state.chartDisplayStart || 0, Math.max(0, total - 4)));
  const viewMode = state.rollingViewMode || "inspect";
  const activeIdx = Math.max(0, Math.min(state.rollingActiveIdx || 0, Math.max(0, windows.length - 1)));
  const activeWin = windows[activeIdx] || null;

  const legendH = drawLegend(
    ctx,
    [
      ["active window", "rgba(16,163,127,0.28)"],
      ["detected CP", "#dc2626"],
      ...(trueCps.length ? [["true CP", "#2e7d32"]] : []),
    ],
    w
  );
  const padL = 42;
  const padR = 18;
  const pw = Math.max(120, w - padL - padR);
  const topY = legendH + 10;
  const mainH = Math.floor((h - topY - 34) * 0.70);
  const barTop = topY + mainH + 24;
  const barH = Math.max(44, h - barTop - 14);

  const visPts = points.filter((p) => p.x >= viewStart);
  const vals = visPts.map((p) => p.value).filter((v) => typeof v === "number");
  const mn = vals.length ? Math.min(...vals) : 0;
  const mx = vals.length ? Math.max(...vals) : 1;
  const span = mx - mn || 1;
  const toX = (xVal) => padL + ((xVal - viewStart) / Math.max(1, total - 1 - viewStart)) * pw;
  const toY = (v) => topY + mainH - ((v - mn) / span) * mainH;

  ctx.save();
  ctx.beginPath();
  ctx.rect(padL, topY, pw, mainH);
  ctx.clip();

  if (activeWin) {
    const x0 = Math.max(padL, toX(activeWin.start));
    const x1 = Math.min(padL + pw, toX(activeWin.end));
    ctx.fillStyle = viewMode === "inspect" ? "rgba(16, 163, 127, 0.14)" : "rgba(16, 163, 127, 0.08)";
    ctx.fillRect(x0, topY, Math.max(2, x1 - x0), mainH);
    ctx.strokeStyle = "#10a37f";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(x0, topY + 1, Math.max(2, x1 - x0), mainH - 2);
  }

  // Colored segments using aggregated CPs
  const bounds = [0, ...aggCps, total];
  for (let s = 0; s < bounds.length - 1; s++) {
    const lo = Math.max(bounds[s], viewStart);
    const hi = bounds[s + 1];
    if (hi <= viewStart) continue;
    ctx.beginPath();
    ctx.strokeStyle = COMPARE_PALETTE[s % COMPARE_PALETTE.length];
    ctx.lineWidth = 1.8;
    let st = false;
    visPts.forEach((p) => {
      if (p.x < lo || p.x > hi || typeof p.value !== "number") return;
      const px = toX(p.x);
      const py = toY(p.value);
      if (!st) {
        ctx.moveTo(px, py);
        st = true;
      } else {
        ctx.lineTo(px, py);
      }
    });
    ctx.stroke();
  }

  trueCps.forEach((cp) => {
    if (cp < viewStart) return;
    ctx.save();
    ctx.strokeStyle = "rgba(46, 125, 50, 0.55)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(toX(cp), topY);
    ctx.lineTo(toX(cp), topY + mainH);
    ctx.stroke();
    ctx.restore();
  });

  const shownCps = viewMode === "inspect" && activeWin ? activeWin.detected_cps || [] : aggCps;
  if (viewMode === "inspect") {
    aggCps.forEach((cp) => {
      if (cp < viewStart) return;
      ctx.save();
      ctx.strokeStyle = "rgba(220, 38, 38, 0.22)";
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(toX(cp), topY);
      ctx.lineTo(toX(cp), topY + mainH);
      ctx.stroke();
      ctx.restore();
    });
  }
  shownCps.forEach((cp) => {
    if (cp < viewStart) return;
    ctx.save();
    ctx.strokeStyle = "#dc2626";
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(toX(cp), topY);
    ctx.lineTo(toX(cp), topY + mainH);
    ctx.stroke();
    ctx.restore();
  });
  ctx.restore();

  ctx.strokeStyle = "#e7e7e7";
  ctx.strokeRect(padL, topY, pw, mainH);
  ctx.fillStyle = "#8e8e93";
  ctx.font = '10px ui-monospace, "SF Mono", Menlo, monospace';
  ctx.fillText(String(viewStart), padL, topY + mainH + 11);
  const endLbl = String(total - 1);
  ctx.fillText(endLbl, Math.max(padL + 60, padL + pw - ctx.measureText(endLbl).width), topY + mainH + 11);

  _drawClickableMetricStrip(
    ctx,
    windows.map((win) => (typeof win.covering === "number" ? win.covering : win.cp_f1 || 0)),
    activeIdx,
    padL,
    barTop,
    pw,
    barH,
    "Per-window Covering score (click bar to inspect)"
  );
}

function drawKFoldClassificationChart(ctx, series, w, h) {
  const folds = series.folds || [];
  const activeIdx = Math.max(0, Math.min(state.rollingActiveIdx || 0, Math.max(0, folds.length - 1)));
  const activeFold = folds[activeIdx] || null;
  const viewMode = state.rollingViewMode || "inspect";
  const topH = Math.floor(h * 0.67);
  const cm = viewMode === "all" ? series.pooled_cm : activeFold?.confusion_matrix || series.pooled_cm;
  if (cm) {
    drawConfusionHeatmap(ctx, cm, w, topH);
  }
  ctx.fillStyle = "#0b7a5e";
  ctx.font = '600 11px ui-monospace, "SF Mono", Menlo, monospace';
  ctx.fillText(
    viewMode === "all"
      ? `Pooled Out-of-Fold Confusion Matrix (${folds.length} folds)`
      : `Fold #${activeFold?.fold_num || 1} Confusion Matrix (Acc=${formatValue(activeFold?.accuracy)})`,
    w - 310,
    18
  );

  const barTop = topH + 8;
  const barH = Math.max(54, h - barTop - 10);
  _drawClickableMetricStrip(
    ctx,
    folds.map((f) => f.accuracy || 0),
    activeIdx,
    42,
    barTop,
    Math.max(120, w - 60),
    barH,
    "Per-fold Accuracy (click any fold bar to inspect)",
    { showLabels: true, labels: folds.map((f) => `F${f.fold_num}`) }
  );
}

function drawKFoldRegressionChart(ctx, series, w, h) {
  const folds = series.folds || [];
  const activeIdx = Math.max(0, Math.min(state.rollingActiveIdx || 0, Math.max(0, folds.length - 1)));
  const activeFold = folds[activeIdx] || null;
  const viewMode = state.rollingViewMode || "inspect";
  const topH = Math.floor(h * 0.67);
  const pts =
    viewMode === "all"
      ? folds.flatMap((f) => f.points || []).map((p, idx) => ({ ...p, x: idx }))
      : activeFold?.points || [];
  if (pts.length) {
    drawForecastWindow(ctx, pts, w, topH);
  }
  const barTop = topH + 8;
  const barH = Math.max(54, h - barTop - 10);
  _drawClickableMetricStrip(
    ctx,
    folds.map((f) => f.mae || 0),
    activeIdx,
    42,
    barTop,
    Math.max(120, w - 60),
    barH,
    "Per-fold MAE (click any fold bar to inspect)",
    { showLabels: true, labels: folds.map((f) => `F${f.fold_num}`) }
  );
}

function drawRollingCausalChart(ctx, series, w, h) {
  const windows = series.windows || [];
  const activeIdx = Math.max(0, Math.min(state.rollingActiveIdx || 0, Math.max(0, windows.length - 1)));
  const activeWin = windows[activeIdx] || null;
  const topH = Math.floor(h * 0.72);
  if (activeWin?.graph) {
    drawCausalGraph(ctx, activeWin.graph, w, topH);
    ctx.fillStyle = "#0b7a5e";
    ctx.font = '600 11px ui-monospace, "SF Mono", Menlo, monospace';
    ctx.fillText(
      `Window #${activeWin.window_num} [${activeWin.start}:${activeWin.end}] · Edge F1=${formatValue(activeWin.edge_f1)} · SHD=${activeWin.shd}`,
      14,
      topH - 6
    );
  }
  const barTop = topH + 6;
  const barH = Math.max(50, h - barTop - 10);
  _drawClickableMetricStrip(
    ctx,
    windows.map((win) => win.edge_f1 || 0),
    activeIdx,
    42,
    barTop,
    Math.max(120, w - 60),
    barH,
    "Per-window Edge F1 (click bar or press Play to animate DAG)",
    { showLabels: windows.length <= 12, labels: windows.map((win) => `W${win.window_num}`) }
  );
}

function drawAnomalyOverlay(ctx, baseSlice, runs, startIdx, w, h) {
  const legendItems = [
    ["signal", "#0d0d0d"],
    ["ground truth", "#10a37f"],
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
  drawLineBox(ctx, baseSlice, "value", "#0d0d0d", min, max, w, h, sidePad, topPad, bottomPad, 1.8);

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
  const missed = series.missed_edges || [];
  if (nodes.length === 0) {
    drawLabel(ctx, "No causal graph nodes available.", 30, 50);
    return;
  }
  const legendH = drawLegend(
    ctx,
    [
      ["correct", "#2e7d32"],
      ["ambiguous / undirected", "#ff8f00"],
      ["discovered / FP", "#c62828"],
      ["missed true edge", "#8c8c8c"],
    ],
    w
  );
  const pos = new Map();
  const isLagged = series.layout === "lagged";
  const boxW = isLagged ? 96 : 0;
  const boxH = 26;
  const nodeR = nodes.length > 12 ? 14 : 20;

  if (isLagged) {
    const leftNodes = nodes.filter((n) => String(n).includes("[t-"));
    const rightNodes = nodes.filter((n) => !String(n).includes("[t-"));
    const lx = w * 0.24;
    const rx = w * 0.76;
    const topY = legendH + 26;
    const availH = Math.max(80, h - topY - 24);
    leftNodes.forEach((name, idx) => {
      const y = topY + ((idx + 0.5) / Math.max(leftNodes.length, 1)) * availH;
      pos.set(String(name), { x: lx, y });
    });
    rightNodes.forEach((name, idx) => {
      const y = topY + ((idx + 0.5) / Math.max(rightNodes.length, 1)) * availH;
      pos.set(String(name), { x: rx, y });
    });
  } else {
    const cx = w / 2;
    const cy = legendH + (h - legendH) / 2;
    const radius = Math.max(58, Math.min(w, h - legendH) * 0.36);
    nodes.forEach((name, idx) => {
      const angle = -Math.PI / 2 + (idx / nodes.length) * Math.PI * 2;
      pos.set(String(name), {
        x: cx + Math.cos(angle) * radius,
        y: cy + Math.sin(angle) * radius,
      });
    });
  }

  const drawArrowEdge = (edge, color, dashed = false) => {
    const p1 = pos.get(String(edge.source));
    const p2 = pos.get(String(edge.target));
    if (!p1 || !p2) return;
    const dx = p2.x - p1.x;
    const dy = p2.y - p1.y;
    const dist = Math.hypot(dx, dy) || 1;
    const offStart = isLagged ? boxW / 2 + 2 : nodeR;
    const offEnd = isLagged ? boxW / 2 + 6 : nodeR + 5;
    const sx = p1.x + (dx / dist) * offStart;
    const sy = p1.y + (dy / dist) * (isLagged ? 0 : offStart);
    const ex = p2.x - (dx / dist) * offEnd;
    const ey = p2.y - (dy / dist) * (isLagged ? 0 : offEnd);

    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = dashed ? 1.8 : edge.in_true_graph ? 2.4 : 1.8;
    if (dashed) ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(ex, ey);
    ctx.stroke();
    ctx.setLineDash([]);
    if (edge.type !== "undirected") {
      const ang = Math.atan2(ey - sy, ex - sx);
      const head = 8;
      ctx.beginPath();
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - head * Math.cos(ang - Math.PI / 6), ey - head * Math.sin(ang - Math.PI / 6));
      ctx.lineTo(ex - head * Math.cos(ang + Math.PI / 6), ey - head * Math.sin(ang + Math.PI / 6));
      ctx.closePath();
      ctx.fill();
    }
    ctx.restore();
  };

  missed.forEach((edge) => drawArrowEdge(edge, "#8c8c8c", true));
  edges.forEach((edge) => {
    const st = edge.status;
    const color =
      st === "correct" || (!st && edge.in_true_graph && edge.type !== "undirected")
        ? "#2e7d32"
        : st === "ambiguous" || edge.type === "undirected"
        ? "#ff8f00"
        : "#c62828";
    drawArrowEdge(edge, color, false);
  });

  nodes.forEach((name) => {
    const p = pos.get(String(name));
    if (!p) return;
    ctx.fillStyle = "#ffffff";
    ctx.strokeStyle = "#0d0d0d";
    ctx.lineWidth = 1.8;
    if (isLagged) {
      ctx.fillRect(p.x - boxW / 2, p.y - boxH / 2, boxW, boxH);
      ctx.strokeRect(p.x - boxW / 2, p.y - boxH / 2, boxW, boxH);
    } else {
      ctx.beginPath();
      ctx.arc(p.x, p.y, nodeR, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
    ctx.fillStyle = "#2b1f17";
    ctx.font = "600 11px system-ui";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(truncateLabel(String(name), isLagged ? 13 : 8), p.x, p.y);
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
        ctx.fillStyle = t > 0.55 ? "#ffffff" : "#0d0d0d";
        ctx.font = `${Math.max(10, Math.min(14, cellW / 3))}px system-ui`;
        ctx.textAlign = "center";
        ctx.fillText(String(v), x + cellW / 2, y + cellH / 2 + 4);
        ctx.textAlign = "left";
      }
    }
  }
  ctx.fillStyle = "#0d0d0d";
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
      ctx.fillStyle = "#dc2626";
      ctx.beginPath();
      ctx.arc(x, y, 4, 0, Math.PI * 2);
      ctx.fill();
    }
  });
}

function drawClustering(ctx, series, w, h) {
  const points = series.points || [];
  const waveforms = series.waveforms || [];
  const clusters = [...new Set(points.map((p) => p.cluster))].sort((a, b) => a - b);

  if (waveforms.length > 0 && clusters.length > 0) {
    const cols = Math.min(clusters.length, 4);
    const padX = 16;
    const topPad = 34;
    const bottomPad = 24;
    const gap = 12;
    const cellW = (w - padX * 2 - gap * (cols - 1)) / cols;
    const cellH = h - topPad - bottomPad;

    drawLabel(ctx, `Waveforms grouped by predicted cluster (${waveforms.length} series across ${clusters.length} clusters)`, padX, 20);
    clusters.slice(0, cols).forEach((cid, colIdx) => {
      const members = waveforms.filter((item) => item.cluster === cid);
      const color = CLUSTER_PALETTE[colIdx % CLUSTER_PALETTE.length];
      const x0 = padX + colIdx * (cellW + gap);
      const y0 = topPad;
      ctx.fillStyle = "#fbfbfa";
      ctx.strokeStyle = "#e7e7e7";
      ctx.lineWidth = 1;
      ctx.fillRect(x0, y0, cellW, cellH);
      ctx.strokeRect(x0, y0, cellW, cellH);

      ctx.fillStyle = color;
      ctx.font = "600 12px system-ui";
      ctx.fillText(`Cluster ${cid} (n=${members.length})`, x0 + 8, y0 + 18);

      const allVals = members.flatMap((m) => m.values).filter((v) => typeof v === "number");
      if (allVals.length === 0) return;
      const mn = Math.min(...allVals);
      const mx = Math.max(...allVals);
      const span = mx - mn || 1;
      const innerTop = y0 + 26;
      const innerH = Math.max(20, cellH - 36);
      const innerW = Math.max(20, cellW - 16);

      members.slice(0, 12).forEach((m) => {
        ctx.beginPath();
        ctx.strokeStyle = color;
        ctx.globalAlpha = members.length > 5 ? 0.45 : 0.85;
        ctx.lineWidth = 1.6;
        m.values.forEach((v, idx) => {
          const px = x0 + 8 + (idx / Math.max(m.values.length - 1, 1)) * innerW;
          const py = innerTop + innerH - ((v - mn) / span) * innerH;
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
      });
      ctx.globalAlpha = 1.0;
    });
    return;
  }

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

// ---------------------------------------------------------------------------
// 1:1 Course-Matched Renderers (Change-Point, Transform/Decompose, Pairwise)
// ---------------------------------------------------------------------------

function _plotSubSeries(ctx, xs, ys, x0, y0, pw, ph, color, { dash = false, markers = false, zeroLine = false, fixedMin = null, fixedMax = null } = {}) {
  const valid = ys.filter((v) => typeof v === "number" && Number.isFinite(v));
  if (valid.length === 0) return;
  const mn = fixedMin !== null ? fixedMin : Math.min(...valid);
  const mx = fixedMax !== null ? fixedMax : Math.max(...valid);
  const span = mx - mn || 1;
  ctx.strokeStyle = "#e7e7e7";
  ctx.lineWidth = 1;
  ctx.strokeRect(x0, y0, pw, ph);
  if (zeroLine && mn < 0 && mx > 0) {
    const zy = y0 + ph - ((0 - mn) / span) * ph;
    ctx.save();
    ctx.strokeStyle = "#b8a394";
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(x0, zy);
    ctx.lineTo(x0 + pw, zy);
    ctx.stroke();
    ctx.restore();
  }
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.9;
  if (dash) ctx.setLineDash([5, 4]);
  ctx.beginPath();
  let started = false;
  ys.forEach((v, idx) => {
    if (typeof v !== "number" || !Number.isFinite(v)) {
      started = false;
      return;
    }
    const px = x0 + (idx / Math.max(ys.length - 1, 1)) * pw;
    const py = y0 + ph - ((v - mn) / span) * ph;
    if (!started) {
      ctx.moveTo(px, py);
      started = true;
    } else {
      ctx.lineTo(px, py);
    }
  });
  ctx.stroke();
  ctx.setLineDash([]);
  if (markers && ys.length <= 120) {
    ctx.fillStyle = color;
    ys.forEach((v, idx) => {
      if (typeof v !== "number" || !Number.isFinite(v)) return;
      const px = x0 + (idx / Math.max(ys.length - 1, 1)) * pw;
      const py = y0 + ph - ((v - mn) / span) * ph;
      ctx.beginPath();
      ctx.arc(px, py, 2.7, 0, Math.PI * 2);
      ctx.fill();
    });
  }
  ctx.restore();
}

function drawChangePointChart(ctx, series, w, h) {
  const points = series.points || [];
  const cps = (series.change_points || []).slice().sort((a, b) => a - b);
  const trueCps = (series.true_change_points || []).slice().sort((a, b) => a - b);
  const profile = series.profile || [];
  const total = series.meta?.total || points.length || 1;
  const viewStart = Math.max(0, Math.min(state.chartDisplayStart || 0, Math.max(0, total - 4)));
  const hasProfile = profile.length > 1;

  const legendItems = [
    ["segments", "#1565c0"],
    ["detected change point", "#d32f2f"],
    ...(trueCps.length ? [["true change point", "#2e7d32"]] : []),
    ...(hasProfile ? [["ClaSP score profile", "#2563eb"]] : []),
  ];
  const legendH = drawLegend(ctx, legendItems, w);
  const padL = 38;
  const padR = 18;
  const pw = w - padL - padR;
  const topY = legendH + 10;
  const mainH = hasProfile ? Math.floor((h - topY - 28) * 0.62) : h - topY - 24;

  const visiblePoints = points.filter((p) => p.x >= viewStart);
  const vals = visiblePoints.map((p) => p.value).filter((v) => typeof v === "number");
  const mn = vals.length ? Math.min(...vals) : 0;
  const mx = vals.length ? Math.max(...vals) : 1;
  const span = mx - mn || 1;
  const toX = (xVal) => padL + ((xVal - viewStart) / Math.max(total - 1 - viewStart, 1)) * pw;
  const toY = (v) => topY + mainH - ((v - mn) / span) * mainH;

  ctx.strokeStyle = "#e7e7e7";
  ctx.lineWidth = 1;
  ctx.strokeRect(padL, topY, pw, mainH);

  // Colored segments between detected change points
  const bounds = [0, ...cps, total];
  for (let s = 0; s < bounds.length - 1; s++) {
    const lo = Math.max(bounds[s], viewStart);
    const hi = bounds[s + 1];
    if (hi <= viewStart) continue;
    ctx.beginPath();
    ctx.strokeStyle = COMPARE_PALETTE[s % COMPARE_PALETTE.length];
    ctx.lineWidth = 1.9;
    let started = false;
    for (let i = 0; i < points.length; i++) {
      const p = points[i];
      if (p.x < lo || p.x > hi || typeof p.value !== "number") continue;
      const px = toX(p.x);
      const py = toY(p.value);
      if (!started) {
        ctx.moveTo(px, py);
        started = true;
      } else {
        ctx.lineTo(px, py);
      }
    }
    ctx.stroke();
  }

  // True change points (green solid subtle line)
  trueCps.forEach((cp) => {
    if (cp < viewStart) return;
    const px = toX(cp);
    ctx.save();
    ctx.strokeStyle = "rgba(46, 125, 50, 0.55)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, topY);
    ctx.lineTo(px, topY + mainH);
    ctx.stroke();
    ctx.restore();
  });

  // Detected change points (red dashed line matching Lec 5 plots)
  cps.forEach((cp) => {
    if (cp < viewStart) return;
    const px = toX(cp);
    ctx.save();
    ctx.strokeStyle = "#d32f2f";
    ctx.lineWidth = 1.8;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(px, topY);
    ctx.lineTo(px, topY + mainH);
    ctx.stroke();
    ctx.restore();
  });

  if (hasProfile) {
    const pTop = topY + mainH + 16;
    const pH = Math.max(48, h - pTop - 20);
    const visProfile = profile.filter((p) => p.x >= viewStart);
    const pVals = visProfile.map((p) => p.score).filter((v) => typeof v === "number");
    const pMin = pVals.length ? Math.min(...pVals) : 0;
    const pMax = pVals.length ? Math.max(...pVals) : 1;
    const pSpan = pMax - pMin || 1;
    ctx.strokeStyle = "#e7e7e7";
    ctx.strokeRect(padL, pTop, pw, pH);
    ctx.beginPath();
    ctx.strokeStyle = "#2563eb";
    ctx.lineWidth = 1.8;
    let started = false;
    visProfile.forEach((pt) => {
      if (typeof pt.score !== "number") {
        started = false;
        return;
      }
      const px = toX(pt.x);
      const py = pTop + pH - ((pt.score - pMin) / pSpan) * pH;
      if (!started) {
        ctx.moveTo(px, py);
        started = true;
      } else {
        ctx.lineTo(px, py);
      }
    });
    ctx.stroke();
    cps.forEach((cp) => {
      if (cp < viewStart) return;
      const px = toX(cp);
      ctx.save();
      ctx.strokeStyle = "#d32f2f";
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(px, pTop);
      ctx.lineTo(px, pTop + pH);
      ctx.stroke();
      ctx.restore();
    });
    drawLabel(ctx, "ClaSP Profile", padL + 6, pTop + 14);
  }
  ctx.fillStyle = "#8e8e93";
  ctx.font = '10.5px ui-monospace, "SF Mono", Menlo, monospace';
  ctx.fillText(String(viewStart), padL, h - 6);
  const endLbl = String(Math.max(0, total - 1));
  ctx.fillText(endLbl, Math.max(padL + 60, padL + pw - ctx.measureText(endLbl).width), h - 6);
}

function drawTransformCompare(ctx, series, w, h) {
  const allPts = series.points || [];
  const viewStart = Math.max(0, Math.min(state.chartDisplayStart || 0, Math.max(0, allPts.length - 4)));
  const pts = allPts.slice(viewStart);
  const padL = 40;
  const padR = 16;
  const pw = w - padL - padR;
  const panelH = Math.floor((h - 68) / 2);
  drawLabel(ctx, viewStart > 0 ? `Original Series (from idx ${viewStart})` : "Original Series", padL, 18);
  _plotSubSeries(ctx, pts.map((p) => p.x), pts.map((p) => p.original), padL, 24, pw, panelH, "#1565c0");
  const y2 = 24 + panelH + 26;
  drawLabel(ctx, series.label || "Transformed Series", padL, y2 - 6);
  _plotSubSeries(ctx, pts.map((p) => p.x), pts.map((p) => p.transformed), padL, y2, pw, panelH, "#10a37f", { zeroLine: true });
}

function drawTransformOverlay(ctx, series, w, h) {
  const allPts = series.points || [];
  const viewStart = Math.max(0, Math.min(state.chartDisplayStart || 0, Math.max(0, allPts.length - 4)));
  const pts = allPts.slice(viewStart);
  const curves = series.curves || [];
  const legendH = drawLegend(ctx, curves.map((c) => [c.label, c.color]), w);
  const padL = 40;
  const padR = 16;
  const topY = legendH + 12;
  const pw = w - padL - padR;
  const ph = h - topY - 20;
  const allVals = curves.flatMap((c) => pts.map((p) => p[c.key])).filter((v) => typeof v === "number");
  const mn = Math.min(...allVals);
  const mx = Math.max(...allVals);
  curves.forEach((c) => {
    _plotSubSeries(ctx, pts.map((p) => p.x), pts.map((p) => p[c.key]), padL, topY, pw, ph, c.color, {
      dash: Boolean(c.dash),
      fixedMin: mn,
      fixedMax: mx,
    });
  });
}

function drawDecomposition(ctx, series, w, h) {
  const allPts = series.points || [];
  const viewStart = Math.max(0, Math.min(state.chartDisplayStart || 0, Math.max(0, allPts.length - 4)));
  const pts = allPts.slice(viewStart);
  const panels = [
    ["Original", "original", "#1565c0", false],
    ["Trend", "trend", "#2563eb", false],
    ["Seasonal", "seasonal", "#2e7d32", true],
    ["Residual", "resid", "#7b1fa2", true],
  ];
  const padL = 72;
  const padR = 16;
  const gap = 10;
  const topY = 12;
  const pw = w - padL - padR;
  const ph = Math.floor((h - topY - 12 - gap * 3) / 4);
  panels.forEach(([title, key, color, zeroLine], idx) => {
    const y0 = topY + idx * (ph + gap);
    drawLabel(ctx, title, 8, y0 + ph / 2 + 4);
    _plotSubSeries(ctx, pts.map((p) => p.x), pts.map((p) => p[key]), padL, y0, pw, ph, color, { zeroLine });
  });
}

function drawFitting(ctx, series, w, h) {
  const allPts = series.points || [];
  const viewStart = Math.max(0, Math.min(state.chartDisplayStart || 0, Math.max(0, allPts.length - 4)));
  const pts = allPts.slice(viewStart);
  const legendH = drawLegend(ctx, [["Data", "#d32f2f"], ["Fitted", "#1565c0"]], w);
  const padL = 40;
  const padR = 16;
  const topY = legendH + 12;
  const pw = w - padL - padR;
  const ph = h - topY - 22;
  const vals = pts.flatMap((p) => [p.actual, p.fitted]).filter((v) => typeof v === "number");
  const mn = Math.min(...vals);
  const mx = Math.max(...vals);
  _plotSubSeries(ctx, pts.map((p) => p.x), pts.map((p) => p.actual), padL, topY, pw, ph, "#d32f2f", {
    dash: true,
    markers: true,
    fixedMin: mn,
    fixedMax: mx,
  });
  _plotSubSeries(ctx, pts.map((p) => p.x), pts.map((p) => p.fitted), padL, topY, pw, ph, "#1565c0", {
    fixedMin: mn,
    fixedMax: mx,
  });
}

function drawSpectrum(ctx, series, w, h) {
  const tPts = series.time_points || [];
  const fPts = series.freq_points || [];
  const pad = 28;
  const gap = 24;
  const pw = (w - pad * 2 - gap) / 2;
  const ph = h - 52;
  drawLabel(ctx, "Time Domain", pad, 20);
  _plotSubSeries(ctx, tPts.map((p) => p.x), tPts.map((p) => p.value), pad, 28, pw, ph, "#1565c0");

  const x2 = pad + pw + gap;
  drawLabel(ctx, "Frequency Spectrum (FFT Amplitude)", x2, 20);
  ctx.strokeStyle = "#e7e7e7";
  ctx.strokeRect(x2, 28, pw, ph);
  const amps = fPts.map((p) => p.amplitude).filter((v) => typeof v === "number");
  const mx = Math.max(...amps, 1e-9);
  ctx.strokeStyle = "#2563eb";
  ctx.fillStyle = "#2563eb";
  ctx.lineWidth = 1.5;
  fPts.forEach((pt, idx) => {
    const px = x2 + (idx / Math.max(fPts.length - 1, 1)) * pw;
    const py = 28 + ph - ((pt.amplitude || 0) / mx) * (ph - 8);
    ctx.beginPath();
    ctx.moveTo(px, 28 + ph);
    ctx.lineTo(px, py);
    ctx.stroke();
    if (fPts.length <= 90) {
      ctx.beginPath();
      ctx.arc(px, py, 2.4, 0, Math.PI * 2);
      ctx.fill();
    }
  });
}

function drawAcfChart(ctx, series, w, h) {
  const tPts = series.time_points || [];
  const lags = series.lags || [];
  const ci = Number(series.ci) || 0.2;
  const pad = 28;
  const gap = 24;
  const pw = (w - pad * 2 - gap) / 2;
  const ph = h - 52;
  drawLabel(ctx, "Time Series", pad, 20);
  _plotSubSeries(ctx, tPts.map((p) => p.x), tPts.map((p) => p.value), pad, 28, pw, ph, "#1565c0");

  const x2 = pad + pw + gap;
  drawLabel(ctx, "Autocorrelation (ACF ± 95% CI)", x2, 20);
  ctx.strokeStyle = "#e7e7e7";
  ctx.strokeRect(x2, 28, pw, ph);
  const toY = (v) => 28 + ph - ((v + 1) / 2) * ph;
  const y0 = toY(0);
  ctx.fillStyle = "rgba(21, 101, 192, 0.08)";
  ctx.fillRect(x2, toY(ci), pw, toY(-ci) - toY(ci));
  ctx.strokeStyle = "#b8a394";
  ctx.beginPath();
  ctx.moveTo(x2, y0);
  ctx.lineTo(x2 + pw, y0);
  ctx.stroke();
  ctx.strokeStyle = "#2563eb";
  ctx.fillStyle = "#2563eb";
  ctx.lineWidth = 2;
  lags.forEach((pt, idx) => {
    const px = x2 + 6 + (idx / Math.max(lags.length - 1, 1)) * (pw - 12);
    const py = toY(pt.acf || 0);
    ctx.beginPath();
    ctx.moveTo(px, y0);
    ctx.lineTo(px, py);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(px, py, 2.5, 0, Math.PI * 2);
    ctx.fill();
  });
}

function drawDtwAlignment(ctx, series, w, h) {
  const x1 = series.x1 || [];
  const x2 = series.x2 || [];
  const path = series.path || [];
  const legendH = drawLegend(ctx, [[series.name1 || "x1", "#2563eb"], [series.name2 || "x2 (offset)", "#10a37f"], ["DTW alignment path", "#9b9b9b"]], w);
  const padL = 32;
  const padR = 18;
  const pw = w - padL - padR;
  const topY = legendH + 14;
  const bandH = (h - topY - 26) * 0.38;
  const y2Top = topY + (h - topY - 26) * 0.60;

  const mn1 = Math.min(...x1), mx1 = Math.max(...x1), sp1 = mx1 - mn1 || 1;
  const mn2 = Math.min(...x2), mx2 = Math.max(...x2), sp2 = mx2 - mn2 || 1;
  const p1 = (i) => ({ x: padL + (i / Math.max(x1.length - 1, 1)) * pw, y: topY + bandH - ((x1[i] - mn1) / sp1) * bandH });
  const p2 = (j) => ({ x: padL + (j / Math.max(x2.length - 1, 1)) * pw, y: y2Top + bandH - ((x2[j] - mn2) / sp2) * bandH });

  // Draw warping lines
  ctx.strokeStyle = "rgba(93, 64, 55, 0.28)";
  ctx.lineWidth = 1.2;
  path.forEach(([i, j]) => {
    const a = p1(i);
    const b = p2(j);
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  });

  // Draw curves + markers
  [
    [x1, p1, "#1565c0"],
    [x2, p2, "#10a37f"],
  ].forEach(([arr, fn, color]) => {
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    arr.forEach((_, idx) => {
      const pt = fn(idx);
      if (idx === 0) ctx.moveTo(pt.x, pt.y);
      else ctx.lineTo(pt.x, pt.y);
    });
    ctx.stroke();
    if (arr.length <= 80) {
      arr.forEach((_, idx) => {
        const pt = fn(idx);
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 2.8, 0, Math.PI * 2);
        ctx.fill();
      });
    }
  });
}

function drawSbdNcc(ctx, series, w, h) {
  const pts = series.points || [];
  const ncc = series.ncc || [];
  const legendH = drawLegend(ctx, [[series.name1 || "y1", "#2563eb"], [series.name2 || "y2", "#d97706"], ["NCC profile", "#10a37f"]], w);
  const padL = 38;
  const padR = 16;
  const pw = w - padL - padR;
  const panelH = Math.floor((h - legendH - 46) / 2);
  const vals = pts.flatMap((p) => [p.x1, p.x2]).filter((v) => typeof v === "number");
  const mn = Math.min(...vals), mx = Math.max(...vals);
  _plotSubSeries(ctx, pts.map((p) => p.x), pts.map((p) => p.x1), padL, legendH + 8, pw, panelH, "#1565c0", { fixedMin: mn, fixedMax: mx });
  _plotSubSeries(ctx, pts.map((p) => p.x), pts.map((p) => p.x2), padL, legendH + 8, pw, panelH, "#d97706", { fixedMin: mn, fixedMax: mx });

  const y2 = legendH + 8 + panelH + 22;
  drawLabel(ctx, "Normalized Cross-Correlation (NCC) Profile", padL, y2 - 5);
  _plotSubSeries(ctx, ncc.map((p) => p.x), ncc.map((p) => p.value), padL, y2, pw, panelH, "#2e7d32", { zeroLine: true });
}

function drawSaxSegments(ctx, series, w, h) {
  const z1 = series.z1 || [], z2 = series.z2 || [];
  const paa1 = series.paa1 || [], paa2 = series.paa2 || [];
  const pad = 28;
  const gap = 22;
  const pw = (w - pad * 2 - gap) / 2;
  const ph = h - 54;
  const all = [...z1, ...z2].filter((v) => typeof v === "number");
  const mn = Math.min(...all), mx = Math.max(...all), span = mx - mn || 1;

  const drawOne = (z, paa, x0, title, curveColor, stepColor) => {
    drawLabel(ctx, title, x0, 20);
    _plotSubSeries(ctx, z.map((_, i) => i), z, x0, 28, pw, ph, curveColor, { fixedMin: mn, fixedMax: mx });
    if (!paa.length) return;
    ctx.strokeStyle = stepColor;
    ctx.lineWidth = 2.4;
    const segW = pw / paa.length;
    ctx.beginPath();
    paa.forEach((v, idx) => {
      const sx = x0 + idx * segW;
      const sy = 28 + ph - ((v - mn) / span) * ph;
      if (idx === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
      ctx.lineTo(sx + segW, sy);
    });
    ctx.stroke();
  };
  drawOne(z1, paa1, pad, `${series.name1 || "x1"} (Normalized + PAA)`, "#1565c0", "#d32f2f");
  drawOne(z2, paa2, pad + pw + gap, `${series.name2 || "x2"} (Normalized + PAA)`, "#10a37f", "#d97706");
}

function drawPairSeries(ctx, series, w, h) {
  const pts = series.points || [];
  const padL = 40;
  const padR = 16;
  const pw = w - padL - padR;
  if (series.layout === "overlay") {
    const legendH = drawLegend(ctx, [[series.name1 || "x1", "#2563eb"], [series.name2 || "x2", "#10a37f"]], w);
    const vals = pts.flatMap((p) => [p.x1, p.x2]).filter((v) => typeof v === "number");
    const mn = Math.min(...vals), mx = Math.max(...vals);
    const topY = legendH + 10;
    const ph = h - topY - 20;
    _plotSubSeries(ctx, pts.map((p) => p.x), pts.map((p) => p.x1), padL, topY, pw, ph, "#1565c0", { markers: true, fixedMin: mn, fixedMax: mx });
    _plotSubSeries(ctx, pts.map((p) => p.x), pts.map((p) => p.x2), padL, topY, pw, ph, "#10a37f", { markers: true, fixedMin: mn, fixedMax: mx });
    return;
  }
  const panelH = Math.floor((h - 64) / 2);
  drawLabel(ctx, series.name1 || "Series 1", padL, 18);
  _plotSubSeries(ctx, pts.map((p) => p.x), pts.map((p) => p.x1), padL, 24, pw, panelH, "#1565c0", { markers: pts.length <= 60 });
  const y2 = 24 + panelH + 24;
  drawLabel(ctx, series.name2 || "Series 2", padL, y2 - 6);
  _plotSubSeries(ctx, pts.map((p) => p.x), pts.map((p) => p.x2), padL, y2, pw, panelH, "#d32f2f", { markers: pts.length <= 60 });
}

function drawPairSmoothing(ctx, series, w, h) {
  const orig = series.original || [];
  const sm = series.smoothed || [];
  const pad = 28;
  const gap = 22;
  const pw = (w - pad * 2 - gap) / 2;
  const ph = h - 56;
  const vals = [...orig, ...sm].flatMap((p) => [p.x1, p.x2]).filter((v) => typeof v === "number");
  const mn = Math.min(...vals), mx = Math.max(...vals);

  drawLabel(ctx, "Original Pair", pad, 20);
  _plotSubSeries(ctx, orig.map((p) => p.x), orig.map((p) => p.x1), pad, 28, pw, ph, "#1565c0", { fixedMin: mn, fixedMax: mx });
  _plotSubSeries(ctx, orig.map((p) => p.x), orig.map((p) => p.x2), pad, 28, pw, ph, "#d32f2f", { fixedMin: mn, fixedMax: mx });

  const x2 = pad + pw + gap;
  drawLabel(ctx, `Smoothed Pair (${series.window_length || 7}-MA)`, x2, 20);
  _plotSubSeries(ctx, sm.map((p) => p.x), sm.map((p) => p.x1), x2, 28, pw, ph, "#1565c0", { fixedMin: mn, fixedMax: mx });
  _plotSubSeries(ctx, sm.map((p) => p.x), sm.map((p) => p.x2), x2, 28, pw, ph, "#d32f2f", { fixedMin: mn, fixedMax: mx });
}

function drawSmetsBreakdown(ctx, series, w, h) {
  const mat = series.dist_matrix || [];
  const comps = series.components || [];
  const pad = 32;
  const gap = 28;
  const leftW = Math.floor((w - pad * 2 - gap) * 0.48);
  const rightW = w - pad * 2 - gap - leftW;
  const topY = 30;
  const ph = h - 62;

  // Left: Pairwise dimension UTS distance heatmap
  drawLabel(ctx, `Pairwise Dim Distance (${series.name1} vs ${series.name2})`, pad, 20);
  const rows = mat.length || 1;
  const cols = (mat[0] || []).length || 1;
  const flat = mat.flat().filter((v) => typeof v === "number");
  const mx = Math.max(...flat, 1e-9);
  const cw = leftW / cols;
  const ch = ph / rows;
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      const v = mat[i][j] || 0;
      const t = v / mx;
      ctx.fillStyle = `rgb(${Math.round(255 - t * 140)}, ${Math.round(240 - t * 145)}, ${Math.round(220 - t * 160)})`;
      ctx.fillRect(pad + j * cw, topY + i * ch, cw - 2, ch - 2);
      ctx.fillStyle = t > 0.55 ? "#ffffff" : "#2b1f17";
      ctx.font = "600 12px system-ui";
      ctx.textAlign = "center";
      ctx.fillText(v.toFixed(1), pad + j * cw + cw / 2, topY + i * ch + ch / 2 + 4);
    }
  }
  ctx.textAlign = "left";

  // Right: Component bar chart (||d||_p, EP, P, d_SMETS)
  const rx = pad + leftW + gap;
  drawLabel(ctx, "SMETS Distance Components", rx, 20);
  ctx.strokeStyle = "#e7e7e7";
  ctx.strokeRect(rx, topY, rightW, ph);
  const maxC = Math.max(...comps.map((c) => c.value || 0), 1e-9);
  const barSlot = rightW / Math.max(comps.length, 1);
  comps.forEach((c, idx) => {
    const bw = Math.max(24, barSlot * 0.56);
    const bx = rx + idx * barSlot + (barSlot - bw) / 2;
    const bh = ((c.value || 0) / maxC) * (ph - 34);
    const by = topY + ph - bh;
    ctx.fillStyle = idx === comps.length - 1 ? "#10a37f" : "#2563eb";
    ctx.fillRect(bx, by, bw, bh);
    ctx.fillStyle = "#2b1f17";
    ctx.font = "600 11px system-ui";
    ctx.textAlign = "center";
    ctx.fillText((c.value || 0).toFixed(2), bx + bw / 2, Math.max(topY + 14, by - 5));
    ctx.fillText(c.label, bx + bw / 2, topY + ph + 16);
  });
  ctx.textAlign = "left";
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
  ctx.strokeStyle = "#e7e7e7";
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
  ctx.fillStyle = "#5f5f5f";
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
  el("tableWrap").innerHTML = "";
  if (el("tablePanel")) el("tablePanel").hidden = true;
  renderCode("# Loading live Python code preview...", { highlightDiff: false, badge: "Live preview" });
  el("reportBlock").textContent = "Experiment report appears after a successful run.";
  el("logBlock").textContent = "Execution log appears after a successful run.";
  updateEmptyOverlay();
}

function updateEmptyOverlay() {
  const empty = el("chartEmptyOverlay");
  if (!empty) return;
  const hasSeries = Boolean(state.result && state.result.series);
  const hasError = Boolean(el("errorBanner") && !el("errorBanner").hidden);
  empty.hidden = state.busy || hasSeries || hasError;
}

function renderError(message) {
  const banner = el("errorBanner");
  const msgEl = el("errorBannerMsg");
  if (banner && msgEl) {
    msgEl.textContent = message;
    banner.hidden = false;
  }
  el("metrics").innerHTML = "";
  if (el("tablePanel")) el("tablePanel").hidden = true;
  el("logBlock").textContent = message;
  updateEmptyOverlay();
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
  const badge = el("chainCountBadge");
  if (badge) {
    badge.textContent = String(state.chain.length);
    badge.hidden = state.chain.length === 0;
  }
  const panel = el("dataConfigPanel");
  if (panel && state.chain.length > 0) {
    panel.open = true;
  }
  updateDataConfigSummary();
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
  if (el("tablePanel")) el("tablePanel").hidden = !tableHtml;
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

function inferStatusTone(text) {
  const s = String(text || "").toLowerCase();
  if (s.includes("loading") || s.includes("running") || s.includes("training") || s.includes("evaluating") || s.includes("analyzing") || s.includes("computing") || s.includes("generating") || s.includes("uploading")) {
    return "running";
  }
  if (s.includes("error")) return "error";
  if (s.includes("blocked")) return "blocked";
  if (s.includes("complete") || s.includes("ready") || s.includes("trained")) return "ok";
  return "idle";
}

function setStatus(text, tone = null) {
  const pill = el("statusPill");
  const textEl = el("statusText");
  if (textEl) {
    textEl.textContent = text;
  } else if (pill) {
    pill.textContent = text;
  }
  if (pill) {
    pill.dataset.state = tone || inferStatusTone(text);
  }
}

function showProgress(label, detail = "", buttonId = null, overlayTitle = "") {
  state.busy = true;
  state.progressLabel = label || "Running";
  state.progressStartMs = performance.now();
  state.progressButtonId = buttonId || null;

  const bar = el("progressBar");
  if (bar) bar.hidden = false;

  const banner = el("errorBanner");
  if (banner) banner.hidden = true;
  const empty = el("chartEmptyOverlay");
  if (empty) empty.hidden = true;

  const overlay = el("chartLoadingOverlay");
  const titleEl = el("chartLoadingTitle");
  const elapsedEl = el("chartLoadingElapsed");
  const hintEl = el("chartLoadingHint");
  if (titleEl) titleEl.textContent = overlayTitle || `${state.progressLabel}…`;
  if (hintEl) hintEl.textContent = detail || "Fitting estimator and computing evaluation metrics…";
  if (elapsedEl) elapsedEl.textContent = "Elapsed 0.0s";
  if (overlay) overlay.hidden = false;

  if (buttonId === "runButton") {
    const sp = el("runButtonSpinner");
    const txt = el("runButtonText");
    if (sp) sp.hidden = false;
    if (txt) txt.textContent = `${state.progressLabel} · 0.0s…`;
  }

  setStatus(`${state.progressLabel} · 0.0s`, "running");

  if (state.progressTimer) clearInterval(state.progressTimer);
  state.progressTimer = setInterval(() => {
    const sec = ((performance.now() - state.progressStartMs) / 1000).toFixed(1);
    setStatus(`${state.progressLabel} · ${sec}s`, "running");
    if (elapsedEl) elapsedEl.textContent = `Elapsed ${sec}s`;
    if (state.progressButtonId === "runButton") {
      const txt = el("runButtonText");
      if (txt) txt.textContent = `${state.progressLabel} · ${sec}s…`;
    }
  }, 100);
}

function hideProgress() {
  state.busy = false;
  if (state.progressTimer) {
    clearInterval(state.progressTimer);
    state.progressTimer = null;
  }
  const bar = el("progressBar");
  if (bar) bar.hidden = true;
  const overlay = el("chartLoadingOverlay");
  if (overlay) overlay.hidden = true;
  const sp = el("runButtonSpinner");
  const txt = el("runButtonText");
  if (sp) sp.hidden = true;
  if (txt) txt.textContent = "Run Experiment";
  state.progressButtonId = null;
  updateEmptyOverlay();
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
