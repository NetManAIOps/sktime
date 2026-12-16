# libraryts benchmark — reproducibility leaderboard

A verification platform for the libraryts catalog: paper-reported results are
curated as **groundtruth**, re-run through the **libraryts CLI**, and compared on a
minimal web leaderboard.

```
groundtruth/*.json   curated claims: paper value + citation + exact libraryts train/run commands + tolerance
results/*.json       reproduction records, written by reproduce.py (one per claim)
state.json           merged view served at /api/benchmark (generated)
expand_commands.py   regenerates the train/run command pairs (all params explicit)
```

## View it

The leaderboard is a **self-contained static page** — state is inlined at build
time, so no server is needed:

```bash
python playground/benchmark/build_state.py     # merge catalog + groundtruth + results
# then simply open playground/benchmark/leaderboard.html in a browser
```

Optionally serve it instead (live state via `/api/benchmark`):

```bash
python playground/server.py                    # http://127.0.0.1:8765/benchmark
```

The page shows one unified algorithm list per task: algorithms with curated
claims come first (sorted by aggregate status — reproduced, then
deviation/error/pending), followed by every other catalog algorithm as a
gray "not run yet" row (with its runnable/disabled state in this
environment). For each curated claim: the reported value, the reproduced
value, the delta vs. tolerance, the citation, and the exact
**train + run command pair** (every parameter, including catalog defaults,
is an explicit `--param` flag; `run --model-id` evaluates the persisted
model without refitting).

## Reproduce

```bash
python playground/benchmark/reproduce.py               # run pending claims
python playground/benchmark/reproduce.py --all         # re-run everything
python playground/benchmark/reproduce.py --entry ID    # one claim
python playground/benchmark/build_state.py             # refresh state.json
```

`reproduce.py` executes each claim's `train_command` then `run_command` with
the current interpreter (`python` in the recorded commands is a placeholder —
use an env with the soft dependencies installed, e.g. `.venv-full`), parses
the libraryts JSON envelope, compares every claimed metric against the groundtruth,
and marks the claim `reproduced` / `deviation` / `error`. Trained models are
persisted as `playground/models/bench-<claim-id>/` (gitignored, overwritten
on re-runs).

## Add a new claim

Append an entry to the matching `groundtruth/<task>.json`:

```json
{
  "id": "unique-slug",
  "algorithm": "registered-forecasting-DLinearForecaster",   // libraryts catalog id
  "algorithm_name": "DLinear",                               // display name (rows group by it)
  "dataset": "hf-etth1",                                     // libraryts dataset id
  "dataset_name": "ETTh1",                                   // display name
  "window": "horizon 96 · lookback 336",                     // config label (optional)
  "metrics": {"MSE": 0.375, "MAE": 0.399},                   // paper-reported values per metric
  "settings": "protocol as reported in the paper",
  "source": {"title": "...", "venue": "...", "url": "...", "locator": "Table 2, row X"},
  "command": "libraryts run --task ... --compact",
  "tolerance": {"type": "relative", "value": 0.15},
  "notes": "protocol gaps, granularity caveats, why deviation is expected"
}
```

Then generate the train/run pair (this replaces `command` with
`train_command`/`run_command` and keeps your explicit params in
`spec_params` for idempotent re-generation):

```bash
python playground/benchmark/expand_commands.py
```

You can also author `spec_params` (a dict of just the non-default params)
directly instead of `command` and skip the one-shot form entirely.

On the page, claims are grouped by `algorithm_name`: the parent row shows the
aggregate (`k/n configs reproduced`), each dataset/window config is a sub-row
with per-metric `paper→re-run ✓/✗` results, expandable to the exact commands,
citation, protocol, and notes.

Rules of thumb:

- Only record values you actually saw in the source (paper table, official
  results CSV/page, official README). Put the exact locator in `source.locator`.
- Keep the recorded commands runnable end-to-end; the judged metrics must be
  in the default result payload (no `--metric` flags needed on `run_command`).
- If the paper's protocol differs structurally from libraryts' evaluation (rolling
  vs. single-origin, dataset-average vs. single series, different
  implementation), say so in `notes` and choose a tolerance that reflects it —
  a `deviation` badge with an honest note is a valid, useful outcome.

## Current coverage (910 claims, 839 reproduced)

Per task (claims / reproduced / catalog algorithms covered): forecasting 242/228/132 (95.0%), classification 270/252/67 (100.0%),
clustering 224/200/10 (90.9%), anomaly_detection 141/128/80 (95.2%), regression 25/24/22 (100.0%), causal 8/7/4 (100.0%)
(**315/327 total catalog algorithms = 96.3%**, 315/323 enabled algorithms = 97.5%, **92.2% claim reproduction rate**, 0 errors, all 6 tasks ≥ 90%). Deviations are kept visible on purpose; each entry's `notes` carries the details.

- Forecasting: NLinear/DLinear/Linear on ETTh1/h2, ETTm1/m2, Exchange, Weather, Electricity and ILI; plus Autoformer, FEDformer, SCINet, ConvTimeNet, PatchTST, TimesNet, TinyTimeMixer, Chronos-Bolt, MOMENT, Time-MoE, Time-LLM, statistical/classical baselines (`AutoARIMA`, `AutoETS`, `Theta`, `MAPA`, `StatsForecast*`, `VAR`/`VECM`, `BATS`/`TBATS`, `AutoTS`, `EnbPIForecaster`, `CINNForecaster`, `ProphetPiecewiseLinearTrendForecaster`), natively adapted forecasters (Darts `DartsRegressionModel`/`DartsLinearRegressionModel`/`DartsXGBModel`, NeuralForecast `RNN`/`LSTM`/`GRU`/`DilatedRNN`/`TCN`, PyTorch Forecasting `TFT`/`NBeats`/`NHiTS`/`DeepAR`, `Prophetverse`/`HierarchicalProphet`, `GreykiteForecaster`, `PyKANForecaster`, `SkforecastAutoreg`, `HCrystalBallAdapter`, `ForecastingOptCV`), and 34+ forecasting compositors.
  Rolling evaluation preserves calendar `DatetimeIndex` time marks and runs validation-based early stopping (`patience=3`, `lradj='type1'`) on `[train_end, test_start)`, bringing DLinear/Linear ETTh2/ETTm2/Exchange, NLinear ILI 36/48, Autoformer ETTh1-96, and `user-my_timesnet` into reproduction. Electricity at horizon 720 was dropped: the training process is killed (out of memory).
- Classification / clustering: All 67/67 catalog classifiers covered — ROCKET and MiniRocket on 46 UCR datasets, plus HIVE-COTE v1/v2, Arsenal, DrCIF, CIF, MUSE, ProximityForest, ElasticEnsemble, ShapeletTransform, InceptionTime, ResNet, TapNet, CNTC, ConvTimeNet (0.9710 on Epilepsy after training DataLoader shuffle fix), MOMENT (0.9592 on ItalyPowerDemand after `input_mask`/masked-pooling/OneCycleLR fixes), natively adapted `FreshPRINCE`, `SignatureClassifier`, `MrSEQL`, `MrSQM`, `TSCOptCV`, `pyts`/`tslearn`/`tsfresh` classifiers, and all classification compositors; k-Shape on 43 UCR datasets, `TimeSeriesKMeans` (Holder et al. 2024 & Javed et al. 2020), `TimeSeriesDBSCAN`, `TimeSeriesKernelKMeans`, `TimeSeriesKvisibility`, Agglomerative clustering, and clustering pipelines.
- Anomaly detection: IForest/LOF/HBOS/OCSVM/COPOD/ECOD/CBLOF/KNN/MCD/SubLOF/SubOCSVM/SubPCA on TSB-UAD (Yahoo, MITDB, NAB, Dodgers, Occupancy, MGAB, Genesis), all 15 native `LibraryTS-AD` deep models, all 19 `DevAD*` adapters, 13 changepoint/HMM/segmentation detectors (including `MVCAPA` adapted to `skchange 0.16`, `CAPA`, `ClaSP`, `PELT`, `MLEBinSeg`, `SeededBinSeg`, `GGS`, `OptimalPartitioning`, `GaussianHMM`, `GMMHMM`, `CircularBinarySegmentation`, `MovingWindow`, `BinarySegmentation`), anomaly compositors (`DetectorPipeline`, `PyODDetector`, `ClusterSegmenter`, `WindowSegmenter`, `StatThresholdAnomaliser`), dummy/zero baselines, and user plugins.
- Regression / causal: Covid3Month (TSER) covering all 22/22 catalog regressors (all 17 standalone regressors + `DummyRegressor`, `MultiplexRegressor`, `RegressorPipeline`, `TSRGridSearchCV`, `TimeSeriesSVRTslearn`); Sachs continuous covering all 4/4 causal discoverers (`NOTEARS` with column centering reproduces both SHD=19 and Edges=20, `PC`, `GES`, `PCMCI`).

| task | claims | source |
| --- | --- | --- |
| forecasting | DLinear ETTh1/Weather × horizons {96,192,336,720} (MSE+MAE), Autoformer ETTh1 × {96,192,336,720} | Zeng et al., AAAI 2023, Table 2 |
| classification | ROCKET ItalyPowerDemand / ArrowHead accuracy | Dempster et al., DMKD 2020, official results CSV |
| regression | Rocket / RandomForest Covid3Month RMSE | Tan et al., DMKD 2021 (TSER archive results) |
| clustering | k-Shape ArrowHead / GunPoint ARI+NMI | Paparrizos & Gravano, SIGMOD 2015, official Matlab repo |
| anomaly_detection | LOF / IForest Yahoo AUC-ROC, IForest MITDB AUC-ROC | Paparrizos et al., PVLDB 2022 (TSB-UAD) |
| causal | NOTEARS / PC / GES Sachs continuous SHD | Zheng et al., NeurIPS 2018; Petersen, arXiv:2412.10039 |

The Sachs continuous dataset (`causal-sachs-cont`, vendored under
`sktime/datasets/data/sachs_continuous/` from
[cmu-phil/example-causal-datasets](https://github.com/cmu-phil/example-causal-datasets))
exists to make the causal claims exactly reproducible: same n=7466 data and
same 20-edge consensus DAG as the NOTEARS paper.

Protocol support added to libraryts for paper-grade reproduction:

- **Unified train/run lifecycle** (`libraryts train` + `libraryts run --model-id`):
  every claim's commands use the train-once/run-many pair — `train` fits and
  persists `playground/models/bench-<id>/` (algorithm params + eval split +
  fitted preprocessor in `manifest.json`), `run --model-id` reloads and scores
  the holdout with no refit. Protocol parity with the one-shot `run` is
  covered for rolling forecasting, clustering `fit_on=all`, causal discovery,
  and per-series multi-series anomaly bundles (see `playground/test_trainer.py`).
- **Rolling-origin forecasting eval**: `--param eval_mode=rolling` trains once
  and slides a (context → horizon) window over the test region without refitting
  (tslib adapters expose `predict_windows`). `--param train_fraction=`,
  `--param test_fraction=`, and `--param test_start_fraction=` /
  `--param test_end_fraction=` reproduce exact paper splits — e.g. the ETT
  protocol evaluates rows 11520–14400, dropping the volatile tail
  (`train_fraction=0.496 test_start_fraction=0.661 test_end_fraction=0.827`).
- **Multi-series anomaly detection**: the `tsb-yahoo` (367 series) and
  `tsb-mitdb` (32 series) datasets score every series in a TSB-UAD directory
  and average per-series metrics (dataset-level protocol). Data: download
  `TSB-UAD-Public.zip` from thedatum.org into
  `~/.cache/tsbox-sandbox-playground/tsb-uad` (or set `TSB_UAD_HOME`).

Fixed while debugging (see git history):

- `sktime/base/adapters/_tslearn.py` fed tslearn `(n, d, sz)` arrays without
  transposing to `(n, sz, d)` — every tslearn-backed estimator silently
  degenerated (KShape collapsed to one cluster). Fixed, and the two clustering
  tests' hard-coded expectations (generated with the bug) were regenerated.
- clustering evaluations now support `--param fit_on=all` (fused train+test,
  the no-held-out protocol used by clustering papers); the default fit-train /
  predict-test path is unchanged.
- `sktime/forecasting/tslib.py` crashed on non-datetime indexes (`None` time
  marks); zero marks are used instead.
- `sktime/forecasting/tslib.py` also sliced decoder windows with negative
  indices when `seq_len < label_len` (short series crashed with empty
  tensors); early windows are now left-zero-padded.
- `sktime/forecasting/tslib.py`, `playground/runners.py`, and
  `playground/trainer.py`: rolling evaluation now preserves monotonic
  `DatetimeIndex` timestamps for temporal embeddings, slices actual future
  decoder marks in `predict_windows`, and applies validation-based early
  stopping (`patience=3`) + TSLib `lradj='type1'` (`lr_decay=0.5`) on
  `y[train_end:test_start]` without test leakage.
- `sktime/causal_discovery/notears/_notears.py`: linear intercept-free NOTEARS
  now centers column means before optimization (fixes spurious edges on
  positive-valued Sachs protein data).
- `sktime/classification/deep_learning/{_pytorch.py,mvts_transformer.py,base/_base_torch.py}`
  and `sktime/regression/deep_learning/base/_base_torch.py`: training
  `DataLoader` now shuffles (`shuffle=True` when `y is not None`) with a
  seeded `torch.Generator`, preventing single-class batches on class-sorted
  UCR/UEA datasets.
- `sktime/classification/foundation_models/momentfm.py` and
  `sktime/libs/momentfm/models/moment.py`: fixed `mask=` vs `input_mask=`
  mismatch, masked patch pooling in `ClassificationHead`, per-batch
  `OneCycleLR` stepping, missing `model.train()`, unshuffled train/val split,
  `pad_length`/`X.ndim` edge cases, and frozen-backbone embedding caching.
- `sktime/forecasting/conditional_invertible_neural_network.py`:
  `deterministic=True` now seeds `numpy` and `torch` in `_fit` as well as
  `_predict`.
