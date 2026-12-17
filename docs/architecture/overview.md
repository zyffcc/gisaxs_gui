# GIMaP 当前架构概览

> **Status**：Current
>
> **Scope**：生产代码的 feature ownership、分层职责和依赖方向
>
> **Last verified**：2026-09-28（全文）；2026-10-06（assistant 一行、Feature 边界、文件大小）；2026-10-14（shared scientific kernel 一段）

## 工作区与菜单

- **工作区**：
  - **Analyze**：打开帧 → 几何 → 掩膜与校正 → 切线 → 结果 → 导出；不需要 AI 的 Run Automatic Analysis；Series 热图；
    Batch Export。
  - **Fitting**：一维模型拟合，可以拟合单条曲线或原位序列。Fit 步骤只有一种网络方法 Predict parameters，另有 Refine 和
    Search；fit1d 工具包和快速物理拟合（Find the particle shape）已在 0.2.0 删除，不要再加回第二种网络方法。
  - **Compare**：多个序列或样品的阶段、异常帧、谁和谁相像。
  - **Sputter**：原位溅射序列逐时间窗的晶粒尺寸、高度、间距（随仓库的分析包在子进程里运行）；详情只放分析用到的选项和所示结果的时间窗、报告、日志。
- **Labs**：2D Prediction（边测边分析喷涂过程：网络给初估，模型拟合给数值和区间，按信息量给下一个入射角排序；
    旧的 TensorFlow 模块已删除）。Trainset Build 已从导航、菜单和应用启动移除，研究组件不随发布包提供。
- **Tools 菜单**：Geometry Calibration、Format Converter（含 Convert Current File）、XRR Series Extractor、
  SEM Particle Analysis（SEM 图像粒径分析；2D Prediction 的 SEM Comparison… 也打开它）、
  1D Predict — Fit Many Curves（一维曲线批量拟合，只有 Predict parameters 一种方法）、Process with AI、Settings。
- **其他菜单**：Edit（Undo / Redo）、Analyze、Fitting 列出这两个工作区的命令，键仍归页面
  （`app/presentation/workspace_menus.py`，命令由 `app/workspace_commands.py` 注入）；Help 有 User Manual（F1）、
  Physics and Methods、Keyboard Shortcuts、Example Data、Report a Problem、错误日志和用户数据文件夹、GitHub、
  Check for Updates、How to Cite GIMaP、Third-party Notices、About。

## 架构风格

GIMaP 采用 **feature-first modular monolith（按功能组织的模块化单体）**。它是一个
桌面应用和一个可部署仓库，但每个面向用户的功能都拥有自己的
presentation、application、domain 和 infrastructure 代码。

当前结构如下：

```text
features/
    analyze/        # 默认工作区：GISAXS 与 GIWAXS（含原 WAXS 页面功能，见 docs/ui/workspaces/analyze.md）
    assistant/      # Run Automatic Analysis（无需 AI，GIWAXS 与 GISAXS）与 Process with AI（见其 README）
    fitting/
        presentation/
        application/
            ports/
        domain/
        infrastructure/
            adapters/
    prediction/
        presentation/
        application/
        domain/
        infrastructure/
    trainset/
    compare/
    calibration/
    format_converter/
    xrr/
```

应用壳（`app/`）：`main.py`（轻量入口）→ `app/launcher.py`（命令行、启动画面 `presentation/splash.py`、
`app/single_instance.py` 的单实例锁、`app/logging_setup.py` 的日志，然后才导入重模块）→ `app/window.py`（`MainWindow`
与 `run_window`：`app/document_session.py` 的未保存标记、自动保存与崩溃恢复，`app/layout_memory.py` 的分隔条记忆）→
`app/main_window.py`（页面与侧栏；比较、溅射页第一次用到时才构建，见 `app/lazy_pages.py`）、`app/menus.py`（菜单命令；Edit、Analyze、Fitting
菜单的命令在 `app/workspace_commands.py`，Help 菜单里要读文件和页面的命令在 `app/help_commands.py`；Check for Updates 在源码文件夹里用 `app/source_update.py` 从 GitHub 更新（Git 克隆快进，Download ZIP 文件夹按 Git 哈希只取不同的文件），对话框在 `presentation/update_dialog.py`，重启的新进程带 `--restarted` 等单实例锁）、
`app/runtime.py`（feature 运行时与按 key 导航）；`app/presentation/theme/` 为唯一的样式来源
（浅色 / 深色 token），缩放交给 Qt high-DPI。应用级样式表只在启动时设置一次；之后切换主题或字号时，新样式表放在
各个无父窗口上（`theme/restyle.py`），因为 Qt 5 重设应用样式表时，每个控件会按祖先层数重复 polish（主窗口 20 秒以上）。用户数据（设置、偏好、仪器配置、会话、模型参数）
统一保存在用户数据目录（`integrations/state/user_store.py`）。

优先采用 feature-first 的原因包括：

- 将一个用户工作流及其实现代码放在一起；
- 为 analyze、fitting、compare、prediction、trainset、calibration 和 XRR
  建立清晰的所有权边界；
- 减少对全局 `controllers/`、`services/`、`models/` 和 `utils/` 技术目录的依赖，
  避免其职责随时间逐渐模糊；
- 允许单个 feature 独立维护，而不影响整个 GUI；
- 便于编写聚焦测试，也便于将 coding-agent 任务控制在清晰范围内。

## 依赖方向

依赖方向为：

```text
presentation → application → domain

infrastructure → implements application ports
```

依赖必须指向策略和科学含义所在的内层。Domain 不应了解 UI 框架、持久化、
BornAgain 或 TensorFlow。Application 通过 ports 协调 domain 行为。
Infrastructure 提供 ports 的具体 adapters。Presentation 负责在 PyQt 事件与
application 输入输出之间进行转换。

应用启动处可以有一个很小的 composition root，用于构建 adapters 并将其注入
use cases。但这不允许 application 或 domain 导入具体 infrastructure 实现。

## 各层职责

### Presentation

Presentation 包含 PyQt views、widgets、dialogs、presenters 和 ViewModels，负责：

- 渲染 UI state 并收集用户输入；
- 将 Qt signals 映射为 ViewModel commands；
- 展示进度、校验消息、错误和 use-case 结果；
- 承担 `QMessageBox`、`QFileDialog` 等用户交互；
- 将 presentation 特有的数据转换为 application request objects。

Presentation 可以依赖本 feature 的 public application API，但不能包含科学计算、
BornAgain simulation、TensorFlow inference 或具体文件系统实现。

Presentation 采用以下调用链：

```text
PyQt View
    ↓
ViewModel
    ↓
Use Case
```

Feature-owned `ViewBinding` 可以把 widget signals、dialogs 和 rendering 连接到 ViewModel。
ViewBinding 在架构上属于 View 的实现细节，不是额外的
orchestration 层；它不得绕过 ViewModel 调用 use case，也不得包含科学计算或具体 I/O。
因此实际文件结构可能是 `View + ViewBinding → ViewModel → Use Case`，依赖含义仍与上图一致。

旧的顶层 Controller import path 已删除。Presentation 不得发展出与 ViewModel 并列的
第二层 orchestration，也不得建立 `View → Controller → ViewModel → Use Case` 链路。Presentation 中确有 composition 或
navigation 对象时，它不得包含工作流编排、科学计算、外部引擎调用或具体 I/O。

### Application

Application 包含 use cases、request/result 类型、工作流编排策略和 ports，负责：

- 表达用户或批处理工作流可以执行的操作；
- 协调 domain objects 和 application ports；
- 在需要时定义事务、进度、取消和错误边界；
- 返回不依赖 UI 框架、可供 presentation 展示的结果；
- 提供本 feature 的 public application API。

Application 不依赖 PyQt，也不能操作 `QWidget`、`QMessageBox`、`QFileDialog` 或
其他 GUI 对象。Use case 描述工作流，不负责对话框的外观，也不决定原生文件选择器
应当如何打开。

每个新的 application use case 都必须有测试。

跨多个科学步骤的数据还必须遵守
[`scientific-data-flow.md`](scientific-data-flow.md)：Analyze 从原始帧、有效像素和校正确定性地
得到曲线（`AnalyzeFrame` 是唯一串起它们的地方），导出的 `_fit_input.dat` 带着 observation
交给 Fitting；显示状态（色图、范围、视图、缩放）不能成为 scientific input。

Fitting 的总强度、form factor、结构因子、resolution、单位和 q–intensity 对齐以
[`fitting-scientific-model.md`](fitting-scientific-model.md) 为权威科学契约。

### Domain

Domain 是不依赖 GUI、ML runtime、simulation engine 和 I/O infrastructure 的
Python 代码，可以包含 entities、value objects、validation rules、constraints、units
和稳定 scientific primitives。“纯 Python”在这里表示框架无关，而不是只能使用
Python 标准库。

Domain 允许使用：

- Python 标准库；
- NumPy；
- SciPy，但仅用于语义稳定、适合放在 domain 的 scientific primitive。

Domain 禁止导入：

- PyQt 或 PySide；
- TensorFlow 或 Keras；
- BornAgain；
- presentation、controller、widget、dialog 或其他 GUI-specific modules；
- 具体 infrastructure 或 filesystem implementations。

Domain 代码应当是确定性的，并且无需启动 GUI 或安装外部科学计算引擎即可测试。

### Infrastructure

Infrastructure 包含外部系统的具体 adapters，负责：

- BornAgain simulations；
- TensorFlow/Keras 模型加载和 inference；
- 本地文件系统和 dataset persistence；
- serialization formats 和其他外部 I/O；
- 将外部库的数据和异常转换为 application-level 类型。

Infrastructure 实现由 application 定义的 ports。它不能定义 feature 的工作流策略，
也不能直接调用 presentation。

## ViewModel 与 use case

ViewModel 属于 presentation。它可以：

- 保存 UI state；
- 暴露 commands；
- 调用 application use case；
- 接收结果并转换为展示状态。

ViewModel 不得负责：

- scientific calculation；
- TensorFlow inference；
- BornAgain simulation；
- 具体文件系统访问；
- `QMessageBox` 或其他 widget interaction。

Dialogs 和 message boxes 必须留在 view/presentation 边界。ViewModel 可以暴露错误
状态或类似事件的结果，再由 view 决定如何展示。

参数控件的 draft、commit、自动刷新和页面导航必须保持解耦。Enter/结束编辑立即提交，连续修改
采用防抖；自动刷新不得抢占用户当前视图，只有成功的显式 command 可以主动揭示结果。完整规则见
[`ui-interaction-contract.md`](ui-interaction-contract.md)。

Use case 负责 application 工作流编排。它接收与框架无关的输入，使用 domain 逻辑
和注入的 ports，并返回与框架无关的结果。它不应知道由哪个 widget、window 或
dialog 发起调用。

## Ports 与 adapters

Ports 用于将 application 工作流与容易变化的外部依赖隔离。Port 属于 application，
因为由 use case 定义它需要什么能力。具体 adapter 属于 infrastructure，因为 adapter
描述该能力如何实现。

每个 feature 内推荐采用：

```text
application/
    ports/

infrastructure/
    adapters/
```

Port 示例：

```text
SimulationPort
PredictionModelPort
FileRepositoryPort
DatasetStoragePort
FigureWriter
```

Adapter 示例：

```text
BornAgainSimulationAdapter
TensorFlowModelAdapter
LocalFileSystemAdapter
MatplotlibFigureWriter
```

Use-case tests 可以使用内存 fake 或 test double 替代这些 adapters。Port 应描述
application 真正需要的能力，不能照搬 BornAgain、TensorFlow 或操作系统的全部 API。

## Feature 边界

一个 feature 不导入另一个 feature 的任何模块（包括 application）：`src/gimap/features/X/` 里出现
`src.gimap.features.Y` 就会让 `test_features_do_not_import_other_feature_internals` 失败（2026-10-06 核对）。

跨 feature 协作只允许通过：

- 组合根注入：`src/gimap/app/`（`main_window.py`、`menus.py`、`runtime.py`、`headless_assistant.py`）创建一个
  feature 的对象，作为参数交给另一个 feature（例如 Fitting 的 `create_curve_fit()`（Predict parameters）、Calibration 的
  `create_headless_calibration()` 注入自动分析）；接收方只依赖自己定义的 port 或 protocol；
- 具有清晰所有权的稳定 shared domain/scientific primitive（`src/gimap/shared/`）。

如果复用的是稳定的数学或科学能力，应提取为具有明确所有权的 shared scientific kernel，而不是通过注入
另一个 feature 的 use case 间接调用。例如 q-space conversion 不应通过 FittingUseCase 复用：

```text
Prediction ─┐
            ↓
       shared scientific
          q-space
            ↑
Fitting ────┘
```

当前的 shared scientific kernel：`shared/detector_io`（CBF / NeXus·HDF5 / TIFF / EDF 读取、写出与元数据；NeXus / HDF5
的源由 `nexus_layout.inspect_nexus` 一次判断——单帧、整个序列、模块组、master 加数据文件——Analyze、Format Converter、
Calibration、XRR、Trainset 与 `gimap_agent` 共用，见 [`scientific-data-flow.md`](scientific-data-flow.md)）、
`shared/geometry`（探测器几何、像素 → q 映射、仪器配置，约定见
[`geometry.md`](geometry.md)）、`shared/signed_cut.py`（带符号 GISAXS 切线的两半：平均、选一半、合并长曲线；
Fitting 的单条与序列、Predict parameters 的 `create_curve_fit`、Analyze 的 Batch Export 和自动分析共用，纯 NumPy）和 `shared/series_stages`（一组曲线的异常帧、主成分与分段：
Analyze 的 Series、Fitting 的 In-situ series 与 Compare 三处共用，纯 NumPy）。

`shared/` 不是默认放置位置。只有至少两个 feature 已经稳定需要同一项领域能力，且其
语义、边界和 ownership 都明确时，才允许提取 shared abstraction。禁止为了“未来可能
复用”而提前创建 shared code。

Shared code 必须有明确的科学或 application 职责。禁止新增名为 `utils.py`、
`helpers.py`、`common.py` 或 `misc.py` 的 catch-all modules，也禁止让 `shared/` 成为
新的 catch-all directory。

## Import 边界

Feature 源码按 presentation、application、domain 和 infrastructure 分层；presentation
只通过 application 公共 API 使用 domain 能力。顶层 `controllers`、`ui`、`trainset`、
`calibration`、`WAXS` 和 `utils/*.py` 兼容别名已删除，调用方直接导入 `src.gimap` 中的
owner 模块。唯一保留的稳定路径是
`src.gimap.features.trainset.infrastructure.adapters.dataset_generator`：已注册模型生成的
`preprocess.py` 和 portable job 脚本依赖它。

## 修改范围与科学安全

每项维护任务应保持边界内聚，不在同一修改中混入无关 feature。改变已有行为之前，应增加
characterization tests 或记录可信输出。架构、UI 和性能修改必须保持：

- numerical definitions 和结果；
- 参数含义和单位；
- array orientation；
- constraints 和 ranking；
- fitting behavior；
- preprocessing behavior。

科学行为修改必须作为独立、明确的任务，并经过适当的科学验证。

## 文件大小指导

`src/` 下每个 Python 模块最多 1500 行（测试强制，`tests/test_architecture_dependencies.py`；翻译表是数据，不受限制），
防止一个模块大到没人能一次读完、审完。超过 800 行的模块由 `tools/check.py` 列出，下次改它时按职责拆分；
不为满足行数把内聚的代码切成碎片。全部由测试强制的规则见 [`dependency-rules.md`](dependency-rules.md)。
