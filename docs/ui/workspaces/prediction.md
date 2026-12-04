# 2D Prediction：喷涂过程的在线分析

- **Status**: Current（2026-12-01 起取代运行 TensorFlow 模块的旧页面；旧页面、`modules/` 里的模块和 `module.yaml` 已全部删除）
- **Scope**: Labs ▸ 2D Prediction 从数据文件夹到记录的调用链、各层职责、测试和手动验收
- **Related code**:
  [`src/gimap/features/prediction/`](../../../src/gimap/features/prediction/)、
  [`src/gimap/app/lazy_pages.py`](../../../src/gimap/app/lazy_pages.py)（第一次打开时创建页面）、
  [`src/gimap/app/context.py`](../../../src/gimap/app/context.py)（`run_jobs`：三个常驻进程）、
  [`tools/ml2d/`](../../../tools/ml2d/)（推导、模拟、训练和发布网络）
- **Related tests**: `tests/test_spray_model.py`（模型、拟合、区间、选角）、`tests/test_spray_run.py`（状态、调度、记录、消息）、
  `tests/test_spray_files.py`（文件夹、帧、网络、真实工作进程）、`tests/test_spray_page.py`（页面）、
  `tests/test_ml2d_physics.py`（需要 PyTorch：numpy 网络与训练用的网络一致）
- **Last verified**: 2026-12-01（合成示例，浅色英文和深色中文）

用户操作见《用户手册》11.1 节；模型、拟合和选角的公式见《物理与方法》13.4 节，记录格式见 14.11 节。改动方法、默认值或
记录时，这几处中英文一起更新。

## 调用链

```text
选择文件夹 / 拖放 / 示例数据                           presentation/page.py
    → SprayService.overview                          application/use_cases.py
        → LocalRunFolder（帧、.poni 或仪器配置、喷涂日志）  infrastructure/run_files.py
    → SprayService.analyse → Analysis + LiveRun       application/analysis.py、live_run.py
每条线（frames / fits / angles）一次一步：
    Analysis.next_step(lane) → Step.work（TaskRunner 线程，只计算）→ Step.done（界面线程，写入状态和记录）
        → ProcessWorkers → 三个常驻进程里的 worker.py   infrastructure/processes.py、worker.py
            → domain/spray：像素 → 单元 → 网络 / 拟合 / 选角
文件夹监视：QTimer → SprayService.look → FrameWatch.take → LiveRun.add_files
```

## 各层

- **`domain/run.py`**：一帧在单元上的值（`Cells`）、裸基底（`BareFrames`）、喷涂时刻（`Pulses`）、哪些帧组成一个状态
  （`StateBuilder`）和比裸基底多的比例（`excess`）。
- **`domain/spray/`**（纯 numpy）：`grid.py` 单元；`optics.py`、`fields.py` 光学常数和 Parratt 波场；`pattern.py` 沉积物的散射
  （按所依赖的参数缓存，只有真空层的形状因子用单精度）；`expected.py` 预期计数和导数；`fit.py` 搜索、拟合、模型误差和区间；
  `information.py` 选角；`network.py` 网络（与训练代码一致）；`pixels.py` 不使用的像素。
  与训练工具 `tools/ml2d` 使用同一个模型、参数范围和单元（`family.VERSION`）；任何一边改变时，两边都要改，版本号加 1，
  已安装的网络随之失效（`network.check`），并更新 `tests/data/spray_model_reference.json`
  （`tools/ml2d/checks/model_reference.py`，需要 PyTorch）。
- **`application/live_run.py`**：没有线程、文件和 Qt 的调度：先读裸基底帧和阴影，再读其他帧（实时时始终用最新帧），
  决定拟合哪个状态、给哪个状态排序角度，并记下选择。
- **`application/analysis.py`**：把调度变成一步一步的 `Step`。`work` 只计算，不改变状态，可以在任何线程运行；
  `done` / `failed` 在调用方的线程写入结果。`stop()` 之后到达的结果一律忽略。
- **`application/record.py`、`record_keeper.py`**：记录的每一行。文件夹写不了时，各行留在内存里，`move_to` 换文件夹后全部写出。
- **`application/pictures.py`、`summary.py`**：只供显示的图样，以及区间位置、其他解和交给 SEM 的金球尺寸。
  presentation 不能导入 domain，所以放在这里。
- **`application/messages.py`**：所有给用户的句子（英文模板，带数值）。presentation 的 `texts.message_text` 反查模板后用 `trf`；
  记录里保留英文。
- **`infrastructure/`**：`frames.py` 列出、读取帧并归入单元（每个几何的像素映射保留在进程中）；`worker.py` 是进程里的函数，
  `payloads.py` 用 base64 传数组（逐个数字写成 JSON 比分析一帧还慢）；`networks.py` 检查并安装网络；
  `example_run.py` 生成示例数据。
- **`presentation/`**：`run_flow.py` 查找、开始、跟踪和停止；`options.py` 选项；`panels.py` 图样、数值和角度；`course.py`
  变化曲线；`values_table.py` 和 `angle_rows.py` 自绘区间和增益；`spray.qss` 样式；中文在 `i18n/zh_spray.py`。

## 约定

- 三个常驻进程互不等待：新帧不等拟合，选角也不等拟合；拟合进程使用低于正常的优先级。停止时会结束正在运行的拟合和选角进程。
- 页面没有自己的“开始”按钮：条件齐备就开始；缺什么写在横幅里，每 3 s 重新查看。已测完的数据分析结束后继续监视文件夹，
  有新帧就重新开始并跟踪。
- 改变选项立即生效（停顿 0.7 s 后重新分析）。掩膜和裸基底帧数属于一次数据，不保留到下一次。
- GIMaP 不移动任何设备；**选择**只写入记录。
- 纤维素膜的干膜（厚度和纤维素占比）由用户填写；`RunSettings.dry_film` 随每个拟合和选角任务传给工作进程，数值下方和记录
  都写明用的是哪种干膜、是不是假设值。不从裸基底帧推算：在还含有表面和光路散射的模拟裸基底帧上，那样求得的厚度约差 30 nm（《物理与方法》13.4 节）。
- 示例数据由模型本身生成，在 `local_data_dir()/example_runs`；不含任何测量数据。

## 手动验收

1. 试试示例数据：几秒内显示 28 个状态，每次喷涂后的最后一个状态逐个拟合；小球半径约 5 nm，大球半径约 25 nm，
   间距 / 直径从约 2.35 降到 1.6，团簇占比从 0.2 升到 0.5；每个拟合状态都有角度排序。
2. 用 `tools/beamline_sim.py render` 和 `replay` 模拟线站写文件（`render` 写出几何，`replay` 把它一起复制）：选择空文件夹，
   基底选纤维素膜，页面先等待，然后跟踪；点“选择”后出现提示，该角度的帧到来后提示改变。
3. 选择没有几何的文件夹：横幅说明原因；放入一个 `.poni` 后几秒内开始。
4. 把记录文件夹设为写不了的位置：出现提示；换文件夹后，记录从第一行起完整。
5. 在浅色、深色、英文、中文下各看一遍；关闭窗口时，正在跟踪的分析会先询问。

`tools/benchmarks/spray_run.py` 测量读帧、估计、拟合和选角的时间（`--live` 边写边分析示例数据，`--folder` 跟踪任意文件夹）；`tools/benchmarks/spray_recovery.py` 检查拟合能否还原模拟状态。
