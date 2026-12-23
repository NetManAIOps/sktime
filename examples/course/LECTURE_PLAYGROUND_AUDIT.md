# LibraryTS Course Redesign & Lecture-to-Playground Audit

> 本文档完整盘点了 `lectures/lec1`–`lec9` 共 **35 个原讲义 Notebook** 中的每一个 Case（数据集、精确切片、算法、参数、输出图表），逐项评估当前 **Playground Studio** 的还原能力与差距，并给出**双入口（每 Case 独立 Notebook + 一键跳转 Playground）+ 极简通用 Playground 入口**的改造设计方案，供评审确认后再实施。

---

## 1. 目标架构与交互设计（确认对齐）

### 1.1 每个原 Lecture Case 独立一个纯英文 Colab Notebook（双入口）

1. **入口 A · Notebook 原生运行**：
   - 学生点开对应 case 的 Colab Notebook，点击 **▶** 即可直接运行与原讲义完全一致的代码，使用**相同的数据集、相同的切片区段、相同的算法与参数**，产出与原讲义匹配的结果和图表。
   - 保持极简纯英文说明（`Step 1` / `Step 2`），不堆砌介绍文字；环境安装折叠为单行 Colab Form。
2. **入口 B · 一键跳转 Playground Studio（结果 1:1 一致）**：
   - 在同一个 Notebook 底部（或独立 Step 2 cell）提供一个极简跳转入口，通过 URL 参数（例如 `?task=...&dataset=...&algorithm=...&params=...&context_window=...`）直接打开 Playground Studio。
   - 打开后 Playground **自动载入与该 Notebook 完全相同的数据集、切片、算法和参数**，首次出图与指标和 Notebook 保持一致；学生随后可以在界面中自由调参、切换算法、更换数据集或 Pin 对比。

### 1.2 极简通用 Playground 入口（移除丑陋下拉框）

- **通用 Colab 入口**（`examples/course/00_LibraryTS_Studio_Colab.ipynb`）：
  - **移除**当前 31 项 `preset` 下拉框和 `mode` 下拉框。
  - 只保留**一个极简启动 Cell**：`Step 1` 点 ▶ 安装并启动，`Step 2` 点链接进入 Studio。
- **Playground Studio 界面**（`playground/static/index.html`）：
  - **移除**顶部冗余的 `Lecture Presets` 下拉框与快捷预设标签栏（Preset Bar），让界面回归干净简洁。
  - 通用入口打开后，学生直接在左侧控制栏自主选择 **Task → Dataset → Algorithm**；从某个 Lecture Case Notebook 跳转进来时，则通过 URL 参数直接静默预填对应配置并自动运行。

---

## 2. 全局还原度总览（35 个原 Notebook 分类汇总）

| 分类 | 覆盖章节 | Notebook 数 | 当前状态与改造策略 |
| :--- | :--- | :---: | :--- |
| **Tier A · 核心建模任务（最适合 1:1 双入口）** | Lec 4（聚类）、Lec 5（变点）、Lec 6（分类）、Lec 7（预测）、Lec 9（因果发现） | **15** | Playground 已有对应 Task 与基础图表；补齐**精确数据集/切片、完整参数暴露、3 项图表匹配升级**后，即可做到 Notebook ↔ Playground 100% 一致。 |
| **Tier B · 变换/分解/拟合 & 两两距离对比** | Lec 2（预处理/分解/拟合/频域/时域特征）、Lec 3（10 种距离与相关性） | **16** | Playground 当前只把预处理器挂在预测器之前、距离工具只输出数据集距离矩阵表格，**缺少独立“变换/分解视图”与“双序列对齐/距离诊断图”**。可选择为常用 case 补轻量视图，或以 Notebook 原生为主 + 附 Playground 入口。 |
| **Tier C · 纯数学/概念仿真演示** | `lec1/simulation`、`lec2/DFM`、`lec2/mts_pca_ica`、`lec9/difference_in_differences` | **4** | 纯 NumPy / `sklearn` / `statsmodels` 教学概念演示，不对应 `sktime` Estimator；建议保留为干净的独立 Colab Notebook，附通用 Playground 入口即可。 |

> **图例说明**：
> - ✅ **可直接还原**：现有 Playground 的数据集、算法、参数、图表已基本匹配（或仅需传 URL 参数）。
> - 🟡 **需小幅补齐后可 1:1 还原**：需在 Playground 注册该讲义数据集/切片、补齐缺失参数或增强对应图表（下文明确列出每一项差距）。
> - ❌ **不适合强塞进当前 6-Task 表单 / 需新视图或保持 Notebook 原生**：当前 Playground 无对应任务类型或图表范式。

---

## 3. 逐讲全量 Case 审计明细（Lec 1 – Lec 9）

### Lecture 1 · Time Series Basics（1 Notebook）

| 原 Notebook | Case 内容 | 数据集 & 精确切片 | 算法 & 精确参数 | 原输出图表 | Playground 还原度 | 差距与建议 |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| `lectures/lec1/simulation.ipynb` | 趋势 / 周期 / 噪声合成叠加 | 合成 `t = np.arange(0, 96, 1)`：`0.5t`、`0.005t^2`、`sin(0.1t)`、`sin(0.5t)+sin(0.7t)` + 高斯噪声 | 纯公式合成（无模型） | 5×1 子图逐步叠加展示 | ❌ (Tier C) | 纯概念演示，保留独立 Notebook；可附链接指向 Playground 左侧的 **Synthetic Signal Generator** 让学生交互调 trend/seasonal/noise。 |

---

### Lecture 2 · Preprocessing, Features, Decomposition & Fitting（8 Notebooks）

| 原 Notebook | Case 内容 | 数据集 & 精确切片 | 算法 & 精确参数 | 原输出图表 | Playground 还原度 | 差距与建议 |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| `lectures/lec2/Preprocessing_Techniques.ipynb` | **Case 1–3**: MinMax / Standard / L2 缩放 | `load_airline().values[:60]`（前 60 个月） | `MinMaxScaler()`, `StandardScaler()`, 自定义 L2 norm | 2×1 上下对比图（Original vs Scaled） | 🟡 (Tier B) | Playground 已有 `MinMaxScaler`、`StandardScaler`，但：① 无 `[:60]` 切片支持；② 无“仅查看预处理前后对比”的独立模式（目前必须接一个 Forecaster）；③ 缺 L2 归一化器。 |
| `lectures/lec2/Preprocessing_Techniques.ipynb` | **Case 4**: 前向/后向/中心移动平均平滑 | `load_airline().values[:80]`（前 80 个月） | `window_size=5`，3 种卷积方向（backward/forward/centered） | 单图叠加 4 条曲线 | 🟡 (Tier B) | `MovingAverageTransformer(window_length=5, mode="same")` 已在 Playground 中，但缺 `[:80]` 切片和“平滑前后直接对比”视图。 |
| `lectures/lec2/Preprocessing_Techniques.ipynb` | **Case 5–6**: 采样时间戳对齐 & 缺失值插补对比 | 合成：`A_time=[0,2,4,6,8,10]`, `B_time=[0,3,6,9]`；缺失值 `[1,2,3,4,nan,6,7,nan,nan,10]` | `np.interp` 线性对齐；线性插值 / 前向填充 / 递推均值(`w=2`) | 2×1 对齐前后图；2×2 缺失值填充对比图 | ❌ (Tier B/C) | Playground `Imputer` 可做插补但无 4 方法同屏对比图；建议保留 Notebook 原生，若需交互可加 Transform 预览模式。 |
| `lectures/lec2/Time_Domain_Features.ipynb` | 多尺度降采样、Trend+Seasonal+Noise 分解、ACF、ADF 平稳性检验、一/二阶差分 | 合成：`log(t+1)` (`n=8000`, `::720/::24/::1`)；`n=300` 趋势+正弦+噪声；`n=1095` 正弦（`lags=1000`）；`n=50` 随机游走 vs 白噪声；`n=300` 二次趋势+正弦 | `plot_acf(lags=1000)`、`adfuller()`、`np.diff(n=1,2)` | 多子图、ACF 棒状图、ADF p-value、差分对比图 | 🟡 (Tier B) | Playground `Analyze` 已有 `stationarity-adf`、`stationarity-kpss`、`seasonality-acf`，但只输出数值表格，**没有 ACF 柱状图与差分序列对比图**。 |
| `lectures/lec2/decomposition.ipynb` | **Case 1**: 经典移动平均分解 | `load_etth_display()['Best_Subsequence']`（len=112，本地已有 CSV） | `window_size=8` 中心移动平均 + 周期均值季节项 | 3×2 五子图（Original/Trend/Detrended/Seasonal/Remainder） | 🟡 (Tier B) | 数据集 `etth_display_W112` 未注册到 Playground；且 Playground 缺少 **4/5 面板分解图**。 |
| `lectures/lec2/decomposition.ipynb` | **Case 2**: STL 分解 | `statsmodels.datasets.co2` 插值并按月重采样 (`resample("ME").mean()`) | `STLTransformer(sp=12, return_components=True)` | 4×1 子图（Original / Trend / Seasonal / Residual） | 🟡 (Tier B) | `co2` 未注册到 Playground；`STLTransformer` 未注册独立分解视图（仅有 `STLForecaster` 做预测）。 |
| `lectures/lec2/decomposition.ipynb` | **Case 3**: 小波分解 (DWT) | 合成 `x=linspace(0,1,1024)`，50Hz+120Hz+250Hz 混合正弦 | `pywt.wavedec(data, 'db4', level=4)` | 6×1 子图（原信号 + Level 0–4 系数） | ❌ (Tier B) | 依赖 `PyWavelets` (`pywt`)，非 `sktime` 核心模型；建议保持 Notebook 原生。 |
| `lectures/lec2/time_series_fitting.ipynb` | **Case 1–3**: 线性 / 幂函数 / 5阶多项式曲线拟合 | `load_oil_display()`（`oil.csv[810:850]['DCOILWTICO']`，len=40，本地已有） | `np.polyfit(t, y, 1)`、`polyfit(log(t[3:]), log(y[3:]), 1)`、`polyfit(t, y, 5)` | 原数据红虚线圆点 + 蓝线拟合曲线（**样本内全段拟合**） | 🟡 (Tier B) | `oil_display` 未注册；`PolynomialTrendForecaster(degree=1/5)` 在 Playground 做的是 **train/test 外推预测**，而非全段样本内拟合。 |
| `lectures/lec2/time_series_fitting.ipynb` | **Case 4–5**: 指数 / Sigmoid 非线性拟合 | 合成 len=40：`1.5*e^(0.5t)+noise`、`10/(1+e^(-2(t-5)))+noise` | `scipy.optimize.curve_fit` | 原数据 + 拟合曲线 | ❌ (Tier B/C) | 非 `sktime` estimator，保持 Notebook 原生即可。 |
| `lectures/lec2/fft.ipynb` | 单频正弦波 FFT 频谱 | 合成 `f=10Hz, Fs=100Hz, t∈[0,1)`（len=100） | `scipy.fftpack.fft` | 1×2 并排图（时域曲线 + 频域 `stem` 图） | ❌ (Tier B) | Playground `seasonality-periodogram` 只返回周期数值表，无时域+频域双图。 |
| `lectures/lec2/frequency_feature.ipynb` | 功率谱频域特征（Mean/Peak/Bandwidth/Roll-off 85%） | 合成 `fs=1000, f1=50, f2=150` + 噪声（len=1000） | `np.fft.fft` + 4 个频域统计特征 | 功率谱 + 竖线标注各频域特征 | ❌ (Tier B) | 纯频谱特征教学，建议保持 Notebook 原生。 |
| `lectures/lec2/DFM.ipynb` | 动态因子模型 (DFM) 两步估计 | 合成 6D MTS (`T=180, m=6, r=2, seed=7`)，VAR(1) 隐因子 + AR(1) 噪声 | 手写 SVD + VAR(1) OLS 估计 | 6×1 原始图 + 2×1 隐因子对比 + 6×1 重建对比 | ❌ (Tier C) | 纯 NumPy 概念演示，保留独立 Notebook。 |
| `lectures/lec2/mts_pca_ica.ipynb` | 6D MTS 的 PCA vs FastICA 降维与重建 | 合成 6D MTS (`n=300, seed=42`) | `StandardScaler` + `PCA(n_components=2)` vs `FastICA(n_components=2, max_iter=2000)` | 6×1 原始 + 4×1 降维分量 + 6×1 三曲线重建对比 | ❌ (Tier C) | 纯 `sklearn` 降维对比演示，保留独立 Notebook。 |

---

### Lecture 3 · Time-Series Distances & Similarity（10 Notebooks）

> **统一观察**：Playground 的 `api/dist` 底层已经实现了 Lecture 3 的绝大多数 `sktime.distances` 函数（`euclidean`, `dtw`, `sbd`, `smets`, `dot`, `granger`, `scipy:correlation` 等），但当前前端的 **Distances 面板只能对一个 Panel 数据集算 N×N 距离矩阵表格**，缺少**“双序列 `(x1, x2)` 对比 + 专属诊断图”**（如 DTW 对齐连线、SBD 的 NCC 曲线、SAX 分段阶梯图、SMETS 维度匹配热力图）。

| 原 Notebook | Case 内容 | 数据集 & 精确切片 | 算法 & 精确参数 | 原输出图表 | Playground 还原度 | 差距与建议 |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| `lectures/lec3/classical_coefficient.ipynb` | Pearson vs CORT（8 组正/负/无相关与突变对比） | 合成 `t=arange(50)`，8 组不同斜率与 `x[20:]` 阶跃组合 | `np.corrcoef`, `sktime.distances.cort_coefficient` | 1×2 / 2×1 双序列图 + 标题显示 Pearson & CORT | 🟡 (Tier B) | `cort_coefficient` 未加入 `domain_runners.DISTANCES`，且缺双序列对比视图。 |
| `lectures/lec3/distance_cor.ipynb` | Pearson vs dCOR1 vs dCOR2 | 合成 `t=linspace(0,10,50)` 线性正相关双序列 | `pearson_correlation`, `dcor1_distance`, `dcor2_distance(beta=1.0)` | 1×2 双序列图 + 标题显示三指标 | 🟡 (Tier B) | `dcor1` / `dcor2` 未加入 `DISTANCES`，缺双序列视图。 |
| `lectures/lec3/distance_dtw.ipynb` | DTW 最优对齐路径动画 | 合成 len=40 相移正弦脉冲（`length=20, shift=5`） | `sktime.distances.dtw_alignment_path(x_ref, x)` | 双序列上下偏移 + 点对点黑色对齐连线（原代码用 `usetex=True` + `ffmpeg` 动画） | 🟡 (Tier B) | `dtw` 已在 `DISTANCES`，但缺双序列 warping path 连线图。（注：原 notebook 的 `usetex=True` 在 Colab 缺 LaTeX 会报错，新版应改用纯 matplotlib 静态/GIF 图） |
| `lectures/lec3/distance_symbol.ipynb` | SAX 符号化分段与距离 | 合成 `t=linspace(0,10,100)`，`sin(t)` vs `cos(t)` + `N(0,0.1)` | `sax_distance(word_size=10, alphabet_size=5)` | 1×2 标准化曲线 + 阶梯状 PAA 分段图 + SAX 距离 | 🟡 (Tier B) | `sax` 未加入 `DISTANCES`，缺 PAA 分段阶梯图。 |
| `lectures/lec3/granger.ipynb` | Granger 因果检验（鸡生蛋 vs 蛋生鸡） | `load_chicken_egg()`（40 年，`chicken` & `egg` **一阶差分**后 len=39，本地已有） | `grangercausalitytests(maxlag=4)` + `sktime.distances.granger_distance` | 2×1 一阶差分图 + lag 1–4 F-test/p-value 表 | 🟡 (Tier B) | `granger` 已在 `DISTANCES`，但缺 `chicken_egg` 数据集注册与双向 lag p-value 表展示。 |
| `lectures/lec3/kendall_tau.ipynb` | Kendall's τ vs Pearson | `load_daily_delhi_climate()`（len=114，`meantemp` vs `meanpressure` z-score 标准化，本地已有） | `ScipyKernel(metric="kendalltau")` & `metric="pearson"` | 双曲线叠加图 + 两个相关系数 | 🟡 (Tier B) | 缺 `daily_delhi_climate` 数据集与 `scipy:kendalltau` 指标。 |
| `lectures/lec3/sbd.ipynb` | SBD 形状距离 & NCC 互相关曲线 | 合成 `t=arange(1024)`，`y1`（缩放到 1/10 且平移）、`y2`、`y3`（局部翻转） | `sbd_distance(y1, y2)`, `NCCKernel.ncc_profile(y1, y2)` | 双序列对比图 + 绿色 NCC 曲线图（标 SBD 值） | 🟡 (Tier B) | `sbd` 已在 `DISTANCES`，缺双序列 + NCC 曲线图。 |
| `lectures/lec3/smets.ipynb` | 不等维多维时序 SMETS 距离拆解 | 合成 `T=200, seed=0`：MTS1(3D)、MTS2(4D 相似)、MTS3(2D 随机游走) | `smets_distance(x, y, p_norm=2, uts_metric="linear"/"squared")` | 3D/4D/2D 原始图 + 维度距离热力图 + 匹配对/未匹配维度图 + `(\|d\|_p, EP, P, d_{SMETS})` 柱状图 | 🟡 (Tier B) | `smets` 已在 `DISTANCES`，但无不等维多子图拆解可视化。 |
| `lectures/lec3/smoothing.ipynb` | 7-MA 平滑前后欧氏距离对比 | 合成 `length=128` 带脉冲噪声双序列 | `MovingAverageTransformer(window_length=7, mode="valid")` + `euclidean_distance` | 1×2 平滑前后双序列对比 + 两个欧氏距离 | 🟡 (Tier B) | 缺双序列平滑前后距离对比视图。 |
| `lectures/lec3/vector_similarity.ipynb` | 点积 / 余弦相似度 / `dot_distance` | 5 点手写向量 `x1=[3,3,5,3,2]`, `x2=[4,2,4,2,3]` | `np.dot`, cosine, `sktime.distances.dot_distance` | 双折线图 + 3 个标量输出 | 🟡 (Tier B) | `dot` 已在 `DISTANCES`，缺双序列对比视图。 |

---

### Lecture 4 · Time-Series Clustering（1 Notebook）

| 原 Notebook | Case 内容 | 数据集 & 精确切片 | 算法 & 精确参数 | 原输出图表 | Playground 还原度 | 差距与建议 |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| `lectures/lec4/k_shape.ipynb` | k-Shape 形状聚类 | 合成 12 条 z-score 标准化序列（`seed=0`, 3 簇 × 4 条, `len=32`: `sin(t)`, `sin(t+pi/2)`, `sign(sin(2t))` + `N(0,0.2)`） | `TimeSeriesKShapes(n_clusters=3, n_init=10, verbose=False, random_state=0)` | 12×1 原始波形图 + **按簇分列的波形网格图**（3 列，每列显示归入该簇的原始曲线） | 🟡 → ✅ (Tier A) | **差距**：① Playground 尚未注册该 12 条合成形状数据集（之前预设用的是 `unit-test-cl`）；② 当前 `drawClustering` 只画簇散点/计数条形图，未画出**每簇的波形曲线网格**。<br>**改造**：注册 `lec4-kshape-shapes` 数据集 + `clustering` 图表增加按簇叠画波形曲线模式即可 1:1 还原！ |

---

### Lecture 5 · Change-Point Detection & Segmentation（2 Notebooks）

| 原 Notebook | Case 内容 | 数据集 & 精确切片 | 算法 & 精确参数 | 原输出图表 | Playground 还原度 | 差距与建议 |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| `lectures/lec5/SearchMethod.ipynb` | **Case 1 & 2**: BinSeg vs Optimal Partitioning | 合成 336 点方波+线性趋势+噪声：`sign(sin(linspace(0,8π,336))) + linspace(0,5,336) + 0.3*randn`（`seed=42`） | `MLEBinSeg(beta=40)`、`OptimalPartitioning(beta=40)` | 分段着色折线图 + **红色虚线竖线**标记每个变点 `ilocs` | 🟡 → ✅ (Tier A) | **差距**：① 该合成序列未注册到 Playground（之前预设用的是 `yahoo`）；② Playground 当前用点异常样式（红点）画变点，**未画红色竖直虚线与分段着色**。<br>**改造**：注册 `lec5-square-trend` 数据集 + `anomaly` 渲染器识别 `change_point` / `segmentation` 子类型并绘制竖直虚线+分段着色，即可 1:1 还原！ |
| `lectures/lec5/clasp.ipynb` | **Case 1 & 2**: ClaSP 分段（真实周期 & `find_dominant_window_sizes` 自动周期） | `load_electric_devices_segmentation()`（**len=11,532**, `period_size=10`, 4 个真实变点 `true_cps`，本地内置） | `ClaSPSegmentation(period_length=10, n_cps=5)` & `period_length=dominant_period_size` | 上图：分色时序 + 真实/预测变点竖线；下图：**ClaSP 分类得分曲线 (`profiles`)** | 🟡 → ✅ (Tier A) | **差距**：① `electric-devices-seg` 未注册到 Playground（之前预设用了 `yahoo`）；② Playground 尚未回传并绘制 `clasp.profiles` 得分曲线，也未支持 `period_length="auto"` (`find_dominant_window_sizes`)。<br>**改造**：注册 `electric-devices-seg` 数据集、在 runner 中回传 `profiles` 与 `true_cps`、前端绘制上下双面板（时序变点 + ClaSP profile），即可 1:1 还原！ |

---

### Lecture 6 · Time-Series Classification（1 Notebook, 5 Models）

| 原 Notebook | Case 内容 | 数据集 & 精确切片 | 算法 & 精确参数 | 原输出图表 | Playground 还原度 | 差距与建议 |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| `lectures/lec6/basic_classification.ipynb` | **Case 1**: k-NN (Euclidean / DTW) | `GunPoint`（UCR/UEA：`train=50×1×150`, `test=150×1×150`, 2 类；**Playground 已有 `gunpoint`**） | `KNeighborsTimeSeriesClassifier(n_neighbors=10, distance='dtw')`（可切换 `'euclidean'`） | 5×2 类别样例波形图 + Test Accuracy | ✅ (Tier A) | **几乎直接 1:1 还原**！只需 URL 传 `dataset=gunpoint`, `n_neighbors=10`, `distance=dtw`（之前预设误用了 `unit-test` 且 `n_neighbors=1`）。Playground 还附带混淆矩阵热力图。 |
| `lectures/lec6/basic_classification.ipynb` | **Case 2**: Decision Tree (`ContinuousIntervalTree`) | 同上 `GunPoint` | `ContinuousIntervalTree(max_depth=10, random_state=42)` | Test Accuracy | 🟡 → ✅ (Tier A) | 该类在 `sktime.classification.sklearn`（向量分类器，支持 3D 展平），未列入 Playground 快速分类器目录；加入 fast catalog 并在 runner 兼容即可 1:1 还原。 |
| `lectures/lec6/basic_classification.ipynb` | **Case 3**: TimeSeriesForest | 同上 `GunPoint` | `TimeSeriesForestClassifier(n_estimators=100, random_state=42)` | Test Accuracy | ✅ (Tier A) | **直接可还原**！Playground 已有 `gunpoint` + `TimeSeriesForestClassifier`，传 `n_estimators=100, random_state=42` 即可完全一致。 |
| `lectures/lec6/basic_classification.ipynb` | **Case 4**: Rotation Forest | 同上 `GunPoint`（展平为 2D: `50×150`） | `RotationForest(n_estimators=50, random_state=42)` | Test Accuracy | 🟡 → ✅ (Tier A) | 未列入 Playground 分类器目录，且需在 runner 中自动将 3D panel 展平为 2D 传给 `RotationForest`；补 10 行代码即可 1:1 还原。 |
| `lectures/lec6/basic_classification.ipynb` | **Case 5**: DrCIF | 同上 `GunPoint` | `DrCIF(n_estimators=100, random_state=42)` | Test Accuracy | ✅ (Tier A) | **直接可还原**（注意 `n_estimators=100` 在 CPU 上约需 20–40s，Notebook 与 Playground 可保持一致参数，或注明可调小加速）。 |

---

### Lecture 7 · Time-Series Forecasting（7 Notebooks, ~15 Cases）

> **统一观察**：Lecture 7 所有真实数据实验均使用 **`Airline`（144 个月，1949-01 至 1960-12）**，但不同 Notebook 用了 **3 种不同的 Train/Test 切分**：
> - `h = 24`（`train=120, test=24`）：`MA.ipynb`
> - `h = 36`（`train=108, test=36`, `SPLIT = 1958-01-01`）：`ARIMA.ipynb`、`airline_ar1_cell1_style.ipynb`、`deepar_seq2seq_airline.ipynb`
> - `h = 29`（80/20 切分，`train=115, test=29`）：`stl_forecasting.ipynb`、`seq2seq.ipynb`、`transformers.ipynb`
>
> 另外，Playground 当前的 `ensureView` 默认只展示最后 `context_window=36` 个训练点，而原 Lecture 7 图表默认展示**完整历史序列 + 预测区间**；支持 `context_window=full`（或 `144`）即可让视图 1:1 匹配！

| 原 Notebook | Case 内容 | 数据集 & 精确切片 | 算法 & 精确参数 | 原输出图表 | Playground 还原度 | 差距与建议 |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| `lectures/lec7/MA.ipynb` | **Case 1**: Simple MA (`m=1` 滚动 & `h=24` 递推预测) | `load_airline()`，`y[:120]` 训练，`y[120:]` 测试 (`h=24`) | `w=5`（`WindowSummarizer` / 递推均值） | 完整 Airline + 预测段曲线 | 🟡 (Tier A) | Playground 目前无递推 `SimpleMAForecaster`（只有 `NaiveForecaster(strategy="mean", window_length=5)` 非递推）；可加一个轻量 `MovingAverageForecaster` 或用 `ExponentialSmoothing`。 |
| `lectures/lec7/MA.ipynb` | **Case 2 & 3**: EWMA (`α=0.355`) & Double EMA (`α=0.355, β=0.01`) | `load_airline()`，`y[:120]` 训练，`h=24` | 递推 SES (`α=0.355`) & Holt 线性趋势 (`α=0.355, β=0.01`) | 完整 Airline + 预测段曲线 | 🟡 → ✅ (Tier A) | `sktime.forecasting.exp_smoothing.ExponentialSmoothing` 完全支持 SES (`trend=None, smoothing_level=0.355`) 与 Holt (`trend="add", smoothing_level=0.355, smoothing_trend=0.01`)；只需在 Playground 暴露这几个参数即可 1:1 还原！ |
| `lectures/lec7/MA.ipynb` | **Case 4**: Holt-Winters (Triple EMA) | `load_airline()`，`y[:120]` 训练，`h=24` | `ExponentialSmoothing(trend="add", seasonal="add", sp=12)` | 完整 Airline + Holt-Winters 预测曲线 | 🟡 → ✅ (Tier A) | **极易 1:1 还原**：Playground 已有 `ExponentialSmoothing` 和 `airline`，只需在 catalog 暴露 `trend`, `seasonal`, `sp` 参数并设置 `horizon=24, context_window=120`！ |
| `lectures/lec7/ARIMA.ipynb` | **Part 1**: 合成 AR(1) / MA(1) / 随机游走 ARIMA(1,1,1) | 合成 `n=100/120, seed=0/42, h=10/20` | 公式递推 AR(1)/MA(1)；`ARIMA(order=(1,1,1))` | 合成序列 + 红虚线预测；ADF 检验 + 拟合曲线 | 🟡 (Tier A/B) | 概念仿真部分保留在 Notebook 内最清晰；ARIMA(1,1,1) 部分可映射到 Playground。 |
| `lectures/lec7/ARIMA.ipynb` | **Part 2 (核心 Case)**: Airline 完整流程（ADF/KPSS/RUR + ACF/PACF + **ARIMA(8,2,8)** vs **SARIMA(8,2,8)×(1,1,1,12)**） | `AirPassengers` (`load_airline()` 相同数值)，**`SPLIT=1958-01-01`** (`train=108, h=36`) | `StatsModelsARIMA(order=(8,2,8))` 及 `seasonal_order=(1,1,1,12)` | 原始图、差分图、ACF/PACF、拟合图、**完整 Airline + h=36 预测图 + 竖直切分线** | 🟡 → ✅ (Tier A) | **差距**：Playground 的 `StatsModelsARIMA` 目前只暴露了空默认参数，**未暴露 `order` 和 `seasonal_order` 输入框**（因 tuple 参数前端表单未支持）。<br>**改造**：在 `runners.py` 支持解析字符串/数组 tuple（如 `order="8,2,8"`, `seasonal_order="1,1,1,12"`），并设 `horizon=36, context_window=108`，即可 1:1 还原预测图，还能用 **Pin to Compare** 同屏对比 ARIMA vs SARIMA！ |
| `lectures/lec7/airline_ar1_cell1_style.ipynb` | OLS AR(1) vs SARIMA(0,1,1)×(1,1,1,12) 对比 | `AirPassengers` (`train=108, h=36`, `SPLIT=1958-01-01`) | OLS AR(1)（等价 `ARIMA(1,0,0)`）vs `ARIMA(order=(0,1,1), seasonal_order=(1,1,1,12))` | 2×1 上下对比图 + Test RMSE | 🟡 → ✅ (Tier A) | 暴露 `order` / `seasonal_order` 后，可直接用 Playground 跑 `ARIMA(1,0,0)` 与 `SARIMA(0,1,1)x(1,1,1,12)` 并 Pin 同屏对比！ |
| `lectures/lec7/stl_forecasting.ipynb` | STL 分解预测 (`STLForecaster`) | `load_airline()`，**80/20 切分** (`train=115, h=29`) | `STLForecaster(sp=12, seasonal=13)` | 4×1 训练集 STL 分解图 + **Hold-out 预测图 (Train/Test/Pred, MAE)** | 🟡 → ✅ (Tier A) | Playground 已有 `STLForecaster` 与 `airline`；只需暴露 `seasonal=13` 参数、传 `horizon=29, context_window=115` 即可 1:1 还原预测图（若需附带 4×1 STL 分解子图，可在 runner 回传 `trend_/seasonal_/resid_`）。 |
| `lectures/lec7/seq2seq.ipynb` | `LTSFLinearForecaster` vs `LTSFDLinearForecaster` | `load_airline()`，**80/20 切分** (`train=115, h=29`) | `seq_len=24, pred_len=29, num_epochs=20, batch_size=8, lr=0.001` | Train/Test + 双模型预测对比图 + 未来 12 步预测 | ✅ (Tier A) | **已可直接 1:1 还原**！Playground 已有 `airline` + `LTSFLinearForecaster` + `LTSFDLinearForecaster` 且全部参数已暴露，只需传 `horizon=29, seq_len=24, pred_len=29, num_epochs=20, batch_size=8, lr=0.001, context_window=115`，并可用 Pin-to-Compare 叠画两个模型！ |
| `lectures/lec7/transformers.ipynb` | `LTSFTransformerForecaster`（log1p+zscore + 1-step rolling） | `load_airline()`，**80/20 切分** (`train=115, h=29`) | `seq_len=36, context_len=12, pred_len=12, num_epochs=200, batch_size=8, d_model=128, n_heads=8, d_ff=256, e_layers=2, d_layers=1, dropout=0.1, lr=0.0005, freq="ME"` + **逐月 1-step `update(..., update_params=False)`** | 完整序列 + 红色虚线 Transformer 1-step 滚动预测 + MAE/MAPE | 🟡 (Tier A) | **差距**：① Playground 目前只做一次性 `h=29` 多步直出，未支持 **1-step walk-forward rolling update**（无 refit 的 `forecaster.update` 循环）；② 未暴露 `log1p + StandardScaler` 逆变换组合（Playground 的 `LogTransformer + StandardScaler` 管线可替代，但 rolling update 需在 runner 加一个 `eval_mode="walk_forward"` 开关）。 |
| `lectures/lec7/deepar_seq2seq_airline.ipynb` | DeepAR vs Seq2Seq (`LTSFLinear`) vs Transformer (`LTSFTransformer`) 同基准对比 | `load_airline()`，**`SPLIT=1958-01-01`** (`train=108, h=36`)，log1p+zscore（Transformer 还做了二次趋势+月度效应去趋势） | ① `PytorchForecastingDeepAR` (GRU 3×128, 200 ep, 需 `pytorch-forecasting>=1.0`+`lightning`)；② `LTSFLinear(seq_len=36, pred_len=12, ep=200)` rolling；③ `LTSFTransformer(seq_len=60, pred_len=1, ep=220, SmoothL1, AdamW)` rolling | 3 张同风格 OOS 预测图（完整序列 + 竖直 split 线） | 🟡 (Tier A) | **差距**：① `PytorchForecastingDeepAR` 依赖重型包 `lightning` + `pytorch-forecasting`（Colab 安装慢且非默认依赖），适合保持 Notebook 可选运行；② Seq2Seq & Transformer 若加上 `eval_mode="walk_forward"` 即可在 Playground 还原同 split 对比（注意 `num_epochs=200` 在 CPU 上耗时较长，Colab 建议切 T4 GPU 或提供快速默认 epochs）。 |

---

### Lecture 8 · Anomaly Detection（注：`lectures/` 中暂无 `lec8/` 文件夹）

> 当前仓库 `lectures/` 目录下仅有 `lec1`–`lec7` 与 `lec9`（无 `lec8/`）。Playground 已内置 `Yahoo Anomaly`、`MIT-BIH ECG` 以及 `ThresholdDetector`、`SubPCA`、`IForest`、`FITS`、`ECOD`、`COPOD`、`LOF`，可独立保留一个极简英文 **Anomaly Detection** 案例 Notebook（基于 `Yahoo Anomaly`），与 Playground 100% 一致。

---

### Lecture 9 · Causal Discovery & Causal Inference（5 Notebooks）

| 原 Notebook | Case 内容 | 数据集 & 精确切片 | 算法 & 精确参数 | 原输出图表 | Playground 还原度 | 差距与建议 |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| `lectures/lec9/causal_discovery_benchmark_demo.ipynb` | **Case 1**: Sachs 蛋白信号网络因果发现（NOTEARS / PC / GES） | `load_sachs(return_true_graph=True)`（`10000×11`, 17 条真边；**Playground 已有 `causal-sachs`**） | `NOTEARS(lambda1=0.05, max_iter=20, h_tol=1e-6, w_threshold=0.2)`；`PC(alpha=0.1)`；`GES(score_func="local_score_BIC")` | 11×11 邻接矩阵热力图（真图 vs 预测图） | ✅ (Tier A) | **已可直接 1:1 还原**！Playground 已有 `causal-sachs` + `causal-notears` / `causal-pc` / `causal-ges` + `drawCausalGraph` 有向图对比（绿=正确，橙=反向/无向，红=误报，灰虚线=漏报）；只需传参 `lambda1=0.05, max_iter=20, w_threshold=0.2, max_samples=10000`（原 notebook 未下采样）。 |
| `lectures/lec9/causal_discovery_benchmark_demo.ipynb` | **Case 2**: 美国宏观经济 5 指标因果发现 | `load_macroeconomic()` 选 5 列 `["realgdp", "realcons", "realinv", "unemp", "infl"]` 并 z-score 标准化 | `NOTEARS(lambda1=0.05, max_iter=20, h_tol=1e-6, w_threshold=0.15)` | 5×5 邻接矩阵热力图 | 🟡 → ✅ (Tier A) | 只需在 Playground 注册 `causal-macroeconomic` 数据集（5 列标准化），即可 1:1 还原！ |
| `lectures/lec9/pc.ipynb` | PC 算法识别碰撞结构 (Collider: `AdSpend -> Demand <- Weather`) | 合成 3 变量 `n=1200, seed=12`（z-score 标准化），真边 `{AdSpend->Demand, Weather->Demand}` | `PC(alpha=0.01)` | 前 120 步时序图 + 相关矩阵 + **3 节点彩色因果图** + 边评估表 | 🟡 → ✅ (Tier A) | **极易 1:1 还原**！Playground 已有 `causal-pc` 和完全同配色语义（correct/ambiguous/false positive/missed）的因果图画布，只需注册 `lec9-pc-collider` 合成数据集！ |
| `lectures/lec9/ges.ipynb` | 小样本噪声下 GES vs PC 对比 | 合成 5 变量 `n=80, seed=0`（`Campaign, Weather, Demand, Outage, Tickets`），4 条真边 | `GES(score_func="local_score_BIC")` vs `PC(alpha=0.01)` | 序列图 + **GES vs PC 双因果图对比** + 边状态汇总表 | 🟡 → ✅ (Tier A) | **极易 1:1 还原**！只需注册 `lec9-ges-5node` 数据集，进入 Playground 即可运行 GES 并切换 PC 对比！ |
| `lectures/lec9/pcmci.ipynb` | 时滞因果传播链 (`Traffic[t-2]->Queue[t]`, `Queue[t-2]->Latency[t]`, `Latency[t-2]->Tickets[t]`) | 合成 4 变量 `n=220, seed=4`，去前 10 步烧入 (`iloc[10:]`, len=210)，z-score 标准化 | `PCMCI(max_lag=3, alpha_level=0.01, pc_alpha=0.01)` vs 同刻 `PC(alpha=0.01)` | 4×1 时序图（前 150 步）+ **双列时滞因果图 (`[t-2] -> [t]`)** + 同刻 PC 对比图 | 🟡 → ✅ (Tier A) | **差距**：① 未注册 `lec9-pcmci-chain` 数据集；② Playground `domain_runners._causal_payload` 目前把 PCMCI 3D 滞后邻接压成 2D 汇总图，**需保留并绘制滞后边（`X[t-k] -> Y[t]`）**才能与原 notebook 图表 1:1 匹配！ |
| `lectures/lec9/difference_in_differences.ipynb` | 双重差分 (DiD) 政策效应评估 | 合成 200 城市 × 2 期面板（`true_effect=-1.5, seed=42`） | 手动组均值差 + 平行趋势反事实线 | 两组两期折线图 + 虚线反事实 + DiD 效应标注 | ❌ (Tier C) | 因果推断（处理效应估计），非因果发现 DAG，保留独立 Notebook。（注：原 notebook `cell[3]` 误在 `cell[5]` 定义 `means` 之前引用了 `means`，重写时顺便修复） |

---

## 4. 顺手发现的原 `lectures/` Notebook 遗留问题

1. **`lectures/lec9/difference_in_differences.ipynb`**：`cell[3]` 引用了尚未定义的 `means`（`means` 在 `cell[5]` 才计算），顺序运行会报 `NameError`。
2. **`lectures/lec3/distance_dtw.ipynb`**：`set_fig_style()` 开启了 `rc('text', usetex=True)` 且 `export_animation()` 调用 `ffmpeg/libx265`，在免费 Google Colab 默认环境无 TeX 会直接崩溃。
3. **`lectures/lec7/ARIMA.ipynb` & `airline_ar1_cell1_style.ipynb`**：通过 `sm.datasets.get_rdataset("AirPassengers", "datasets")` 联网下载 Rdatasets，不如直接用本地内置的 `sktime.datasets.load_airline()`（数值完全一致、离线秒开）。

---

## 5. Playground 改造工作量与决策建议

为了让 **Notebook ↔ Playground 100% 匹配** 且保持整个系统**极简、清爽、好维护**，建议分两步（或由您拍板范围）：

### 第一阶段（必做 · 极简 UI + 核心 15 个建模 Case 1:1 贯通）

1. **极简通用入口去噪**：
   - `00_LibraryTS_Studio_Colab.ipynb` 去掉 31 项下拉框，只剩一个极简启动按钮。
   - Playground Studio 界面去掉顶部丑陋的 `Lecture Presets` 下拉栏与标签栏，只保留干净的左侧 Task/Dataset/Algorithm 选择器。
   - 完善 URL Deep-Link 协议：`?task=...&dataset=...&algorithm=...&params=<json>&preprocessors=<json>&context_window=...`（自动加载并运行，页面清爽无预设条）。
2. **补齐 Tier A（Lec 4 / 5 / 6 / 7 / 9）缺失的 7 个精确 Lecture 数据集**：
   - `lec4-kshape-shapes`、`lec5-square-trend`、`electric-devices-seg`、`causal-macroeconomic`、`lec9-pc-collider`、`lec9-ges-5node`、`lec9-pcmci-chain`。
3. **补齐 Tier A 精确参数与模型**：
   - `StatsModelsARIMA` 暴露 `order` & `seasonal_order`；`ExponentialSmoothing` 暴露 `trend`、`seasonal`、`sp`、`smoothing_level`、`smoothing_trend`；`STLForecaster` 暴露 `seasonal`。
   - 注册 `ContinuousIntervalTree`、`RotationForest`（支持 3D→2D 自动展平）。
   - `forecasting` 支持 `context_window` 显示完整历史序列 + 可选 `eval_mode="walk_forward"`（支持 `transformers.ipynb` 的 1-step 滚动更新）。
4. **补齐 3 项图表 1:1 匹配**：
   - **Change-Point / Segmentation 图**：绘制红色竖直虚线 + 分段着色 +（针对 ClaSP）下方绘制 `profiles` 曲线。
   - **Clustering 波形图**：在 `drawClustering` 中支持按簇分列展示每条曲线波形（还原 `k_shape.ipynb`）。
   - **Causal Lagged 图**：对 PCMCI 绘制 `Var[t-k] -> Var[t]` 分列有向图（还原 `pcmci.ipynb`）。
5. **生成对应的独立 Case Notebooks（纯英文、双入口）**：
   - 每个原 Case 一个干净的 Colab Notebook，先直接运行得到与原讲义一致的图与指标，底部提供 1 键 `Open this exact case in LibraryTS Studio` 链接。

### 第二阶段（请您确认是否需要 · 针对 Tier B 的 Lec 2 & Lec 3）

- **选项 1（推荐 · 克制简洁）**：
  - Lec 2（预处理/分解/拟合/频域）和 Lec 3（10 种距离对比）全部做成**干净的独立纯英文 Colab Case Notebook**，运行即得原讲义精确图表；
  - 在 Playground 里仅补 **2 个极简专用视角**（① `Transform / Decompose` 视图覆盖 Lec 2 的缩放/平滑/STL 分解/拟合；② `Pairwise Distance` 视图覆盖 Lec 3 的 DTW 对齐 / SBD NCC / SAX / Granger / CORT / dCOR / Kendall / SMETS），其余纯原理仿真（`lec1/simulation`, `lec2/DFM`, `lec2/mts_pca_ica`, `lec9/DiD`）保持 Notebook 原生 + 通用 Studio 链接。
- **选项 2（最轻量 · 零新增 Task）**：
  - Playground 只保留当前 6 大核心任务（完美 1:1 覆盖 Lec 4 / 5 / 6 / 7 / 8 / 9）；
  - Lec 1 / 2 / 3 的所有 Case Notebook 原生直接运行出图，并在底部附上通用的极简 Playground 跳转链接。
