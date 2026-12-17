# 科学数据流契约

- **Status**: Current
- **Scope**: 探测器帧从读取、有效像素、校正、几何到曲线，再到 Fitting 的数据所有权与谱系；
  显示状态与科学数据的边界
- **Related code**: `src/gimap/shared/detector_io/`（NeXus / HDF5：`nexus_layout.py`、`nexus_modules.py`、`nexus_datasets.py`、
  `nexus_reading.py`、`nexus_metadata.py`、`nexus_files.py`）、`src/gimap/shared/signed_cut.py`、`src/gimap/shared/bad_pixels.py`、`src/gimap/shared/geometry/`、
  `src/gimap/features/analyze/domain/`（`validity.py`、`preprocess.py`、`corrections.py`、`intensity.py`、
  `binning.py`、`gisaxs.py`、`giwaxs.py`、`symmetry.py`）、`src/gimap/features/analyze/application/frame_preprocessing.py`、
  `use_cases.py`、`export_record.py`、
  `src/gimap/features/analyze/infrastructure/adapters/csv_export.py`、
  `src/gimap/features/fitting/infrastructure/adapters/local_files.py`、
  `src/gimap/features/fitting/presentation/view_binding.py`、
  `src/gimap/features/prediction/infrastructure/frames.py`、`src/gimap/features/prediction/domain/spray/`
- **Related tests**: `tests/test_analyze_domain.py`、`tests/test_analyze_frames_and_center.py`、
  `tests/test_analyze_fit_input_contract.py`、`tests/test_analyze_workspace.py`、
  `tests/test_stable_metadata_ui.py`、`tests/test_spray_files.py`、`tests/test_spray_model.py`、`tests/test_bad_pixels.py`、
  `tests/test_intensity_corrections.py`、`tests/test_curve_quality.py`
- **Last verified**: 2026-11-01（帧的准备、曲线的 σ 两节对照 `frame_preprocessing.py`、`binning.py`、`export_record.py`）；
  读取、帧、导出与交接、两半各节 2026-10-14；其余沿用 2026-09-28
- **科学说明**：公式、阈值、误差模型和它们的假设写在 [Physics and Methods Reference](../Physics_Manual.md)
  （中文 [`Physics_Manual_zh.md`](../Physics_Manual_zh.md)）第 4–6 章；本文只写数据的所有权、顺序、谱系、模块边界与测试门禁。
  方法、公式、默认值或阈值改了，两份参考和本文在同一次改动里一起改。

## 目的

用户在 Analyze 中看到的曲线，必须就是导出、送到 Fitting、以及 in-situ 序列实际使用的观测。
任何下游流程不得因为方便而重新读取原始数组、另做一套掩码或插值。显示选项（色图、强度范围、
log、q map / detector 视图、缩放）只决定怎么画，不改变任何科学数值。

```mermaid
flowchart LR
    A["文件<br/>CBF / NeXus·HDF5 / TIFF / EDF"] --> B["Frame<br/>float32 数据 + loader mask<br/>规范方向（第 0 行在上）"]
    B --> C["valid = 有限 ∧ ¬mask；整数计数帧另需 ≥ 0，浮点负值保留"]
    C --> D["Sum N frames（可选）"]
    D --> E["帧的准备：坏像素 → 掩膜 → 背景 → gap guard → 有效范围<br/>→ 镜像补齐、强度校正（GIWAXS，可选）"]
    E --> F["几何：instrument profile<br/>+ 会话 / 文件头中心、αi"]
    F --> G["GISAXS：Yoneda 带的原生列平均<br/>+ 束流中心列的原生行平均"]
    F --> H["GIWAXS：径向 bins、扇区、q 框、I(χ)"]
    G --> I["Curve：x (Å⁻¹)、I、σ、pixels"]
    H --> I
    I --> J["导出 CSV + _analysis.json"]
    I --> K["_fit_input.dat<br/>q I σ pixels + # observation"]
    K --> L["Fitting：CurveData<br/>→ V5 计数契约"]
    M["显示状态<br/>色图 / 范围 / log / 视图 / 缩放"] --> N["DetectorView、CurvePlot"]
    E --> N
    I --> N
```

## 帧与有效像素

- `shared/detector_io` 返回规范方向的帧：像素 `(行 i, 列 j)` 覆盖 `[j, j+1] × [i, i+1]`，第 0 行在
  顶部（与 `DetectorGeometry` 一致，见 [`geometry.md`](geometry.md)）。读取器不做 Flip UD 或 threshold 这类改写数据的
  预处理；改写数值的只有下一节的可选步骤（背景、GIWAXS 的镜像补齐与强度校正），原始帧另存。
- NeXus / HDF5（后缀 `.nxs .nx .nx5 .h5 .hdf5 .hdf`）：`inspect_nexus` / `cached_layout` 先按内容判断源的组成
  （`NexusLayout.kind`：`single_frame`、`stack`、`module_set`、`chunked_master`、`no_image`），文件名只作提议；
  模块组要求数据集路径、模块尺寸相同且模块位置（`translation/distance`）两两不同。每一帧都读，帧号超出抛
  `IndexError`（不夹到最后一帧）；模块帧数不同取共同的帧数，缺模块、缺数据文件、还在写都以 `warnings` 说出，
  `complete` 为 False。打开只经 `open_nexus`（`locking=False`，再试 SWMR，否则 `BeingWritten`；长时间不变的
  “正在写” 文件为 `LeftUnfinished`）；`hdf5plugin` 注册 bitshuffle / LZ4。
- 方向（`NexusLayout.orientation`）：Lambda 服务器的文件（模块组；或探测器组有 `translation/distance`、`layout`
  形如 `<n>X<m>`、名称含 lambda）做 P03 变换——按平移拼接、整体转置、上下翻转（模块的存储方向需要时先转置）；其余
  NeXus / HDF5 按存储原样。实际步骤写进 `metadata["transformations"]`（`[]` = 原样），并在 Data 步骤显示。
  GIMaP 自己的 HDF5 帧导出因此原样读回。
- 读取器的掩膜：探测器组的 `pixel_mask`（拒绝位 0x15F）、非有限值、拼接画布上没有模块的地方，以及无符号整数数据中
  该类型的最大值（无数据，计数在 `metadata["sentinel_pixels"]`）；这些像素在 `data` 中为 NaN，其余为存储值
  （`metadata["stored_dtype"]`）。`saturation_value` 不在这里用（Analyze 的有效强度范围负责）。
- 头文件值按 `units` 属性换算（`nexus_metadata.py`：能量 eV / keV / J，波长 Å / nm / m，长度 mm / cm / m，时间 s / ms），
  没有 `units` 时沿用按大小的旧规则，未知单位不取（`None`）；每帧一个值的数据集按帧取。
- `valid_pixels(data, mask)`：有限且不在 loader mask 中的像素才是观测；整数计数帧的负值（Pilatus / Eiger 的缝隙与
  坏点）无效，浮点帧（扣暗场、减背景）的负值是数据（`negatives_valid=True`）。NeXus loader 把拒绝的像素变成 NaN，
  两者在这里统一。正常零计数保留。
- `sum_frames`：Sum N frames 逐像素相加，像素只有在所有帧中都有效才有效（不用部分帧外推）。
- 写出帧（Format Converter、Batch Export ▸ Converted frames）：`shared/detector_io/output_values.output_frame` 按存储类型
  写（读取器给的是 32 位浮点数），使写出的文件读回时无数据的像素、其余数值和类型都与源相同：缝隙码原样保留，读取器已剔除的
  像素写 −1（无符号帧必要时改用有符号类型；HDF5 里写该类型最大值），浮点帧写 NaN；HDF5 另写 NeXus `pixel_mask`（第 0 位）。
  判断无数据用与 `valid_pixels` 相同的规则（`invalid_pixels`）；每帧元数据的 `pixel_values` 写明做法。

## 帧的准备（顺序固定，`application/frame_preprocessing.py`）

每一步的公式与假设见 Physics Manual §4.4–4.9 与第 5 章。顺序：

1. 探测器自己的无效像素（读取器掩膜、缝隙码；`valid_pixels`）。
2. 帧中找到的坏像素（`shared/bad_pixels.py`：孤立的热像素、死像素（只在计数帧上判断）、缺陷行 / 列上零散的亮像素；
   Mask 步骤或设置 `analyze.bad_pixels` 可关）。
3. 画的掩膜与掩膜文件（`domain/preprocess.rasterize`、`_file_mask`）。
4. 背景：`frame − scale × background`，两帧都有效的像素才有效；背景帧按文件版本缓存一次。
5. gap guard：`guard_invalid(valid, N)` 把**此时所有**无效像素周围 N px（方形邻域）也视为无效——读取器掩膜与缝隙码、
   坏像素、画的与文件掩膜、背景帧中无效的像素；帧边界不算无效，之后的有效范围也不算。窗口里默认 3 px（记在
   `analyze.gap_guard_px`），`Corrections` 和不含该键的设置文件默认 0；0 关闭，最多 20。
6. 有效原始强度范围 Min / Max（饱和、热像素）。
7. 镜像补齐（GIWAXS 且有几何时，默认关）：`domain/preprocess.mirror_fill` 按束流中心列在同一行补无效像素，
   补了哪些记在 `filled_pixels`。
8. 强度校正（GIWAXS 且几何已知时，默认关）：立体角、偏振、薄膜吸收，`I / factor`（`domain/intensity.py`，
   `_correct_intensity`）；计数帧另记每像素的 `1 / factor`（`intensity_scale`），σ 由它传递（见“曲线”）。

第 1–3 步是帧的有效性，第 4–7 步只在至少一步打开时运行（`Corrections.is_identity`），第 8 步在几何已知后、
分析里运行（不属于 `is_identity`）。准备总是从原始帧重新计算，不在上一版结果上累加；改变设置不重新读取文件。
原始 `raw_data / raw_valid` 与准备后的 `data / valid` 分开保存在 `FrameAnalysis` 中。

## 几何与 q

几何只来自 instrument profile（标定或手动输入），会话中心、文件头中心（设置中打开时）与 αi 只替换
各自的字段。q 由 `shared/geometry` 的精确掠入射公式给出，单位 Å⁻¹；Analyze 不使用任何历史近似。
GISAXS / GIWAXS 由最大散射角自动判断（≤ 20° 为 GISAXS），也可强制。
Refine x by Symmetry 只在当前水平带内求左右对称轴并改会话中心 x，不改数据。

## 曲线

- GISAXS 水平切线：Yoneda 带（自动定位或用户拖动的行区间）中**每个探测器列**一个点——该列有效
  像素的平均强度、σ（计数帧为 Poisson `√max(Σ, 1) / n`，其他帧见下面的三种模型）、有效像素数 `n`、有效像素的平均 qy。
  不插值、不重采样，缝隙保持为缝隙。竖直切线同理（每行一个点）。
- GIWAXS：径向 bins、扇区、q 框和 I(χ) 为 bin 平均（`pixels` 为 bin 内有效像素数）。自动 bins 不比
  像素的 q 步长细；沿 q 的曲线把像素太少（< max(8, 中位数 10 %)）的相邻 bin 合并（像素加权的 x 与均值，
  不跨越 > 2.5 个 bin 的空隙）；I(χ) 不合并。
- σ 的三种模型（公式见 Physics Manual §6.4、§5.5；是不是计数只在 `frame_preprocessing.photon_counts` 里决定）：
  - 计数帧（存储类型不是浮点、未减背景、没有镜像补齐）：Poisson，GISAXS 的原生行 / 列和 GIWAXS 的固定边界 bin
    （`BinnedMean`）都是 `√max(Σ, 1) / n`：全为 0 的行或 bin 的 σ 为 1/n，不为 0（加权拟合不能用 σ = 0）。
  - 浮点（扣暗场）帧、减背景后、GIWAXS 镜像补齐后（补齐的像素重复另一侧的光子）：bin 内像素离散度的标准误差
    `s / √n`（`binning.scatter_sigma`；单像素 bin 取其余 bin 的中位方差）。
  - 计数帧开了 GIWAXS 强度校正：Poisson 按校正传递，每像素方差 `I′ / factor`（`I′ = I / factor`），
    `σ = √max(Σ(I′ / factor), f̄²) / n`，f̄ 为 bin 内 1 / factor 的平均（一个计数在平均因子下的方差；
    `BinnedMean.add` 的 `scale`）。

  合并 bin 的 σ 为 `√(Σ nᵢ² σᵢ²) / Σ nᵢ`，对计数帧等于 `√Σ / n`。`# observation:` 的 `counting_model_valid` 只在第一种
  且没有强度校正时为 true（`export_record.fit_input_observation`）：浮点帧、减背景、镜像补齐、GIWAXS 强度校正都使它为 false。
  选哪种看存储类型而不是单位：以浮点存的原始计数得到离散度 σ，以整数存的处理后数据得到 Poisson σ。
- 每条曲线的 `x` 带符号（qy < 0 在直射束左侧）；“送哪一半”只是 Fitting 的显示与选择，不改文件。

## 导出与交接

- `gimap_analysis/<stem>_{horizontal,vertical,…}.csv`：`#` 注释头 + 列 `x, I, sigma, pixels`；
  `<stem>_analysis.json` 记录文件、帧、相加帧、instrument profile、中心来源、校正、切割与提示。
- `<stem>_fit_input.dat`：Fitting 的输入，首行 `# GIMaP Analyze fit input (q in 1/A)`，
  `# observation:` JSON（`source`：GISAXS 为 `native_detector_columns`，其余为 `radial_bins`；
  `file_format`、`gap_guard_px`、`summed_frames`、`intensity_unit = counts_per_pixel`、
  `threshold_enabled`、`counting_model_valid`；选了拟合用的两半时 `halves` = `mean` / `positive` / `negative`；多帧源的
  `frame_index`、`frame_count`），四列 `q I sigma pixels`。文件里始终是两半、带符号的 qy（Å⁻¹）。先写成
  `.<名称>.part` 再改名。
- 每个曲线文件的 `#` 头写出帧：`# frame: 4 of 12 (index 3)`（从 1 数，括号里是文件名用的 0 基下标）、相加的帧
  `# sum of K frames: …`、多文件组成的源 `# files: …`；`# source:` 是原路径，不改写。文件名里的 `_frameNNNN` 从 0 数，
  模块组用去掉 `_mNN` 的扫描名（`export_record.frame_stem`）；`_analysis.json` 的 `source_layout` 记下组成、数据集与方向变换，
  `source_files` 列出每个文件。
- 文本导出（`csv_export.py`）：UTF-8，无 BOM；程序自己的符号写成 ASCII（`Å⁻¹`→`1/A`、`°`→`deg`、`χ`→`chi`、`2θ`→`2theta`、
  `αi`→`alpha_i`、`σ`→`sigma`、`±`→`+/-`、`²`→`^2` 等，`_SPELLINGS`），名称和路径照原样；空格分隔（`.dat`）的单元格里
  空白字符改成 `_`，空值与 NaN 写 `nan`。JSON 记录照原样保留名称。
- Fitting 读取为 `CurveData(q, intensity, error, pixels, observation)`；行被丢弃导致像素数不再对齐时
  丢弃 `pixels`，而不是错位使用。
- V5：`native_detector_columns` 且带 pixels 的曲线恢复原 CBF 路径的计数契约
  （`source = native_cbf_columns`、`valid_pixel_counts`、`gap_margin_px`、`stack_count =
  summed_frames`），σ 为 `√(σ² + (rel·|I|)² + abs²)` 的 working tolerance。输入选择
  （正 / 负 / 两侧、fitting range、排除点）对 q 与 pixel counts 用同一个掩码；折叠视图中 fitting
  range 以 |q| 选择两侧。计数契约不满足时学习分支按记录的原因回退，不静默更换输入。
- Batch Export 的表格 `<名称>_<曲线>_frames.csv`（`batch_tables.common_x`）：各帧点相同时并排（exact）；只差舍入或
  缺几列时每个点放在自己 x 的行上，不插值（matched，空 = 该帧这里没有点）；网格真不同时线性插值到第一个有点的帧的网格
  （按其步长补过它自己的缺口、延伸到其他帧的范围），不跨超过 1.5 个步长的缺口、不外推，没有任何帧有值的行不写
  （interpolated）。表头第三行说是哪一种；首行 x 标签与每帧的文件与帧号；数值 8 位有效数字。σ 与像素数只在逐帧文件中。
  `<名称>_batch.json`（`gimap_analyze_batch_2`）记录选项、帧列表与帧号、写出的每个文件、序列的切线和每帧的切线、
  失败的帧与原因、来源、之前导出的处理，以及第一帧的完整元数据。
- 一条切线用于整个序列（`frames_model.series_cut`，默认）：切线自动时，热图、Batch Export、Send Series 和监视导出的
  每帧都用屏幕上那一帧的切线（GISAXS 水平带的行与竖直切线的列，GIWAXS 的 I(χ) 环窗口）；关掉后每帧重新找。
  自动分析为一帧设的 Sum N 不进入序列处理。
- Series 热图只为显示把各行取到等距网格（`series_map.display_grid`，不连过缺口）；它的表格和导出用测到的 x 和值，
  每个表的旁边写 JSON 记录（`series_record`）。
- Batch Export 的文件按种类放入子文件夹（`curves/`、`fit_input/`、`maps/`、`images/`、`frames/`、`fits/`），表格与拟合表在顶层，
  并写 `README.txt`。文本格式 csv / txt / dat 只改变分隔符（逗号 / 制表符 / 空格；空格分隔时表头空格改为 `_`、空格改写
  `nan`），数值不变。`frames/` 中的探测器数据为读取原样（模块拼接、帧求和、缝隙码保留），不经掩膜与校正。
- 批量拟合（`application/batch_fit.py`）：GIWAXS 峰为区域 χ 范围内、区域 q 窗口两侧各扩一个宽度的 I(q)（探测器 q 步长，
  σ 按帧类型为泊松或像素离散度），`fit_peak` 加权最小二乘（高斯、洛伦兹的 η 固定为 0 / 1）；GISAXS 模型为带符号的
  `fit_input_curve` 连同所选的两半（`BatchChoices.fit_halves`）交给注入的 Predict parameters（`create_curve_fit()`，
  `halves=…`），每帧只用自己的数据。峰的起始值（上一帧 / 第一帧 / 每帧重新）只影响初值，不改变数据；失败帧不作为下一帧起点。
- 设置文件 `gimap-analyze-settings` 只保存处理参数（不含数据）；仪器配置随文件保存几何，保证换电脑后 q 相同。
- in-situ 序列只处理这些曲线文件；Recipe 捕获 Fitting 的模型与输入选择，不含任何探测器预处理。

## 带符号切线的两半（`shared/signed_cut.py`）

- 两个概念：**显示**（Cuts 步骤、设置）为 `both_abs` / `mean` / `positive` / `negative`；**拟合**只有 `mean` / `positive` /
  `negative`（`FIT_HALVES`，`fit_halves()` 把 `both`、`both_abs` 和未知值映射为默认值）。两半永远不一起拟合，只有 Fitting
  Single analysis 的 Refine 与 Search 可以拟合 “Both halves on |q|”。
- 平均（`mean_of_halves`）只在另一半两侧 `HOLE_STEPS`（2.5）个步长内都有测量点，或在同一 |q| 有点时才求平均；其余处用
  这一半原样，不插值。说明（note）写出平均到哪里、之后哪一半单独到哪里；有缺口时写出平均了几个点、几个点只来自一半。
- 选了某一半而它没有点时抛 `MissingHalf`，消息恰为 “No points on the q > 0 half” / “No points on the q < 0 half”，
  从不换成另一半（序列、`create_curve_fit`、Batch Export 为严格模式；Single analysis 不严格，记录的 `points.halves_used`
  写出实际用的一半）。`create_curve_fit`（Predict parameters：自动分析、Batch Export、Process with AI、命令行）对多于
  `MAX_FIT_POINTS`（1000）个点的曲线先合并相邻点，所以任意长的切线都能拟合；每个解附带 `prepared`（说明）与
  `preparation`（两半、点数、平均与合并）。

## 显示状态

DetectorView 的色图、Auto levels、强度范围、log、Detector / q map 视图、Fit view、光标读数，以及
CurvePlot 的 log 轴与图例都属于显示状态：

- 不修改帧、有效像素或曲线；
- 不触发重新分析（拖动带、拾取中心、改校正除外——它们是科学输入，会重新分析）；
- q map 视图是同一校正后数据在规范几何下的投影，显示用下采样不得进入曲线或导出。

## 2D Prediction：喷涂过程的分析

帧用 Analyze 的读取器读取（`shared/detector_io`），保留存储值。几何是数据文件夹里唯一的 `.poni`，没有时用匹配的仪器配置；
每帧的 α_i 优先取自文件头或旁文件。像素归入 k_z = k₀ sin α_f 和 q_y 的单元，角度和 q 与 Analyze 一样来自 `grazing_q_map`
（规范像素坐标），所以每个像素的位置只有一种算法（`tests/test_spray_model.py` 逐像素核对训练工具的映射）。

- 缝隙、掩膜、坏像素（`shared/bad_pixels`，与 Analyze 相同）、达到 10⁶ 计数的像素、镜面反射点和阴影都不使用；数量写入记录。
- 单元保存计数 Y 和曝光 E（像素数 × 秒），不做平场、归一化或强度校正，也不插值；拟合直接比较计数，方差包括计数噪声、模型误差和
  裸基底帧的噪声。
- 裸基底是测量的帧，不从帧中减去；模型只改变它受样品影响的部分。只有在硅片上没有裸基底帧时，才用模型计算基底。
- 网络的输入按训练时的方式准备，包括每个单元的像素数与按面积应有的像素数之比（单元可能比一个像素窄）。显示用的图样不进入计算。
- 网络只提出估计，拟合决定数值；显示和记录都写明数值来自哪一个。单位在页面和记录中写明：q 用 nm⁻¹，长度用 nm。

方法见《物理与方法》13.4 节。

## XRR

XRR angle series 采用逐 frame 的只读 streaming：全分辨率 detector frame 只在 worker 中完成一次
ROI 提取，GUI 收到的降采样 preview 只能用于显示，不能成为 scientific input。NXS module/frame、
CBF ordering、specular geometry 和 intensity 定义见
[`xrr-series-workflow.md`](xrr-series-workflow.md)。

## 硬性约定

`AGENTS.md` 只列这些约定的要点；完整的说法在这里。改动其中任何一条是科学上的决定，要在同一次改动里更新《物理与方法》和本节。

- 显示上的优化不改科学数值、单位、数组方向和数据谱系。
- **单位**：Analyze 里 q 用 Å⁻¹；Fitting 内部用 nm⁻¹，界面标明单位；送去拟合的 `<stem>_fit_input.dat` 用 Å⁻¹。
- **规范像素坐标**：像素角点在整数上，第 0 行在上，光束中心是直射束位置；像素（第 i 行、第 j 列）的中心在
  (x, y) = (j+0.5, i+0.5)。坐标换算只用 `shared/geometry/conventions.py`，否则会差半个像素。
  - Analyze、Geometry Calibration 和 XRR Series Extractor 显示和输入的光束中心都用这套坐标，三处的数相同。
    - 标定引擎内部和导出的标定 `.json` 仍按像素中心从 0 数（小 0.5 px），窗口在
      `calibration/presentation/pixel_coordinates.py` 里换算。
    - XRR 的提取内部、导出的 CSV / JSON 记录也仍按像素中心从 0 数（小 0.5 px，记录里用 `center_convention` 写明），
      窗口在 `xrr/presentation/pixel_coordinates.py` 里换算。
    - 设置里的 `detector.beam_center_x / _y`（最近一次 Apply 的标定）同样是从 0 数的那一套。
  - SEM 的 ROI 用原图像素边界坐标 `(left, top, right, bottom)`，第 0 行在上，同一套约定。
  - 例外：Trainset 故意沿用生成训练数据时的约定（`shared/geometry/legacy_conventions.py`，q 用 nm⁻¹）。
    改它是科学上的决定（见 `docs/architecture/geometry.md`），未经用户同意不要统一。
- **存储值**：读取器保留存储值（`metadata["stored_dtype"]`）。整数计数探测器的负值是缝隙码；浮点帧（已扣暗场或背景）的
  负值是数据（`valid_pixels(..., negatives_valid=True)`）。
- **NeXus / HDF5**（`shared/detector_io/nexus_*.py`）：先看内容，文件名只作提议。一个源可以是单帧、一个文件装整个序列、
  每个探测器模块一个文件（P03 Lambda 9M，按模块位置拼接）或 master 加数据文件，每一帧都读。方向：Lambda 服务器写的文件
  照旧做 P03 变换（按模块平移拼接、整体转置、上下翻转；模块的存储方向需要时先转置模块）；其他 NeXus / HDF5 图像按存储
  原样读（第 0 行在上）。
  实际做了什么写在 `metadata["transformations"]`。
- **坏像素**：每帧自动排除以下几类，不会整行整列去掉；数量写进导出元数据 `bad_pixels_left_out`：
  - 孤立的热像素；
  - 死像素（只在计数探测器上判断）；
  - 缺陷探测器行 / 列上零散的亮像素。

  代码在 `shared/bad_pixels.py`；可以在 Mask 步骤或设置 `analyze.bad_pixels` 里关掉。
- **来源与记录**：每条曲线都能在图上显示来源（Sources）。曲线导出旁边写 `<stem>_analysis.json`（设置、几何、校正）；
  q 图、cake 的 CSV 和 `_fit_input.dat` 把来源写在 `#` 头行里。新增一种数据导出时，至少要带上来源和设置。
- **SEM 标尺**：nm/像素只来自用户明确给出的数值或已知标尺长度，不从图中文字、倍率或 DPI 猜；
  没有标尺就不提取。导出记录写明来源、标尺、ROI、方法和模型文件的 SHA-256。
- **强度校正**：GIWAXS 强度校正（立体角、偏振、薄膜吸收）默认关闭。开启时 I / factor、q 不变，光子计数的方差按
  value / factor 传递；公式和参数写进 JSON（`analyze/domain/intensity.py`）。
- **导出的图要用浅色配色**：
  - pyqtgraph 的图用 `components/plot_export.export_plot`，它会自动切到浅色；
  - 屏幕上按主题着色的 Matplotlib 图，要在 `with theme.figures.exported_colors(figure):` 里保存；
  - 新建的出版图用 `shared/figures.save_figure`：默认浅色，中文自动换中文字体。

### 随仓库的模型、网络和分析包

- **其他共用部分**：
  - `src/gimap/app/presentation/`：应用壳与共用界面，包括 `components/`、`theme/`、`i18n/` 和 `task_runner.py`；
  - `src/gimap/shared/`：探测器读取、几何、`series_stages`（阶段与异常帧）、`figures`；
  - `src/gimap/integrations/`：用户数据（UserStore）、任务、BornAgain、TensorFlow；
  - `src/gimap/features/prediction/domain/spray/`：2D Prediction 的模型、拟合、选角和网络（numpy）。`tools/ml2d/` 用 PyTorch
    推导、模拟和训练，两边是同一个模型；改模型、参数范围或网格单元时两边一起改，`family.VERSION` 加 1，并更新
    `tests/data/spray_model_reference.json`。网络没有随仓库提供，用户安装的放在用户数据目录的 `networks/`；检查用
    `tools/benchmarks/spray_recovery.py` 和 `spray_run.py`。`modules/` 不再是程序文件夹，可能放着用户自己的模型：不读、不改、不打包；
  - `src/gimap/features/fitting/domain/posterior/`：Predict parameters（建议网络、cut_model 上的后验与精修，numpy），网络权重
    `data/flow_v1.npz` 用 `git add -f` 跟踪，记录 `flow_v1.json` 写有它的 SHA-256（载入和发布构建时校验）；训练、模拟与检查在
    `tools/ml1d/`（PyTorch 只在那里需要），基准在 `tools/benchmarks/posterior_recovery.py`。
  - fit1d 工具包 `utils/gisaxs1d_gui_kit/`（Predict parameters (fit1d)、1D Predict 的 fit1d）已在 0.2.0 删除，留在仓库历史里；
    `tools/benchmarks/fit1d_recovery.py` 用环境变量 `GISAXS1D_KIT_HOME` 指向的一份来重现对照记录，held-out 曲线在
    `tools/benchmarks/recovery_cases.py`。
  - `utils/sputter_client/`：Sputter 页“分析”和“静态帧”的分析包，研究代码 `iampred` 的发布版（只有这两个命令用到的文件和
    numpy 网络，不含开发时所用私有数据的名字），随仓库提供，只按路径用子进程调用（`features/sputter/infrastructure/client.py`）；
    `GIMAP_SPUTTER_CLIENT` 或用户选的文件夹优先。不在这里改：在研究代码里用 `python -m iampred.release` 重新构建后整体替换。
    每个文件按 `MANIFEST.json` 校验（`.gitattributes` 关掉换行转换），`tests/test_sputter_client_bundle.py` 检查字节、
    私有名称、用当前 Python 能编译、不装 PyTorch 也能启动各命令、每个网络能加载，以及网络带着的哈希。
    私有名称从被 git 忽略的 `docs/agents/eval/local/private_tokens.txt`（每行一个）读取，名称本身不写进提交的文件。
  - **不在仓库里的可选运行时**，都在可取消的子进程里运行，主程序不导入它们：
    - SEM 的 StarDist：单独的 Python 环境（`requirements-sem-stardist.txt`，`GIMAP_SEM_STARDIST_HOME`），
      模型权重放在仓库外，不联网下载。

    没有这些时，相关功能要说清缺什么、放在哪里，其他功能照常可用；测试不能依赖它们存在。

## 实现与 review 门禁

- Domain 拥有有效像素、校正、binning、切割与对称中心等 framework-neutral 科学函数；
- Application（`AnalyzeFrame`）是唯一把帧、校正、几何和切割串起来的地方；
- Presentation 只收集选项、保存 UI state、请求分析并渲染结果；
- 新增科学选项时同时记录到 `_analysis.json` / `# observation:`，并增加谱系与下游一致性测试。

最低测试要求：

1. 有效像素、gap guard、帧相加与背景的规则（含边界与 0 / 最大值）；
2. 原生列平均的 I、σ、pixels 与逐像素手算一致，缝隙不插值；
3. `_fit_input.dat` 往返：Fitting 读回的 q、I、σ、pixels 与 observation 与 Analyze 一致；
4. V5 选择对 q 与 pixel counts 使用同一掩码（含折叠视图的 |q| 范围）；
5. 显示选项不改变分析结果。
