# GIMaP 项目说明（给改代码和处理数据的 agent）

GIMaP 是掠入射 X 射线散射（GISAXS、GIWAXS）的 PyQt5 桌面分析软件。入口 `main.py`；开发环境的安装见
`docs/development.md`。这份文件只写要点和理由，细节在文中链接的文档里。

## 用户是谁

大多数用户是**材料学家**：懂样品和实验，不一定是散射专家，也不是程序员。他们拿结果写论文，所以数值对不对、
从哪里来、能不能信，比功能多少更重要。由此有三条硬规则：

- **每个报出的数都说清它的状态**：单位；不确定度，或者“未确定”及原因；来源（哪个文件、哪个拟合）。
  先给答案，诊断折叠起来但一键可达。曲线确定不了的值以“未确定”开头，不先给一个数字；停在参数边界上、
  超出网络训练范围、残差有结构时，也要在数旁边说出来。
- **默认值对非专家是安全的**：可能悄悄给出错误数值的默认（别的实验的标定、猜的能量、0° 入射角）要成为
  “待查看”的一项，不能静默采用。
- **新的或重新设计的工作流**，请一个没看过代码的人或 agent 只凭界面和手册，用公开数据走一遍，卡住的地方就改。

界面和文字的写法（先用词再用符号、倒空间配实空间、出错时说下一步……）见
`docs/architecture/ui-design-principles.md` 的“写给材料学家”。界面目标：用户永远不用猜一个操作有没有生效；
长任务可以停；常用操作一眼可见，少用的选项折叠但找得到。**不需要 AI 的流程必须完整可用**：Run Automatic
Analysis（GIWAXS 与 GISAXS）、Series 热图、Batch Export、Compare。

## 工作区

完整的工作区与菜单列表见 `docs/architecture/overview.md`，各工作区的调用链和测试见 `docs/ui/workspaces/`。

- **Analyze**：打开帧 → 几何 → 掩膜与校正 → 切线 → 结果 → 导出；Run Automatic Analysis；Series 热图；Batch Export。
- **Fitting**：一维模型拟合，单条曲线或原位序列。Fit 步骤只有一种网络方法 Predict parameters，另有 Refine 和
  Search；不要再加第二种网络方法（两种网络给出两套答案，用户无从选择）。
- **Compare**：多个序列或样品的阶段、异常帧、谁和谁相像。
- **Sputter**：原位溅射序列逐时间窗的晶粒尺寸、高度、间距（随仓库的分析包在子进程里运行）。
- **Labs ▸ 2D Prediction**：边测边分析喷涂过程（网络给初估，模型拟合给数值和区间，按信息量排下一个入射角）。
- **Tools 菜单**：Geometry Calibration、Format Converter、XRR Series Extractor、SEM Particle Analysis、
  1D Predict — Fit Many Curves、Process with AI、Settings。

## 硬规则

### 科学数据契约

完整的说法在 `docs/architecture/scientific-data-flow.md` 的“硬性约定”；改动任何一条是科学上的决定。要点：

- 显示上的优化不改科学数值、单位、数组方向和数据谱系。
- **单位**：Analyze 的 q 用 Å⁻¹；Fitting 内部用 nm⁻¹，界面标明单位；`<stem>_fit_input.dat` 用 Å⁻¹。
- **像素坐标**：像素角点在整数上，第 0 行在上，像素 (i, j) 的中心在 (j+0.5, i+0.5)。换算只用
  `shared/geometry/conventions.py`，否则差半个像素。标定引擎、XRR 提取和它们导出的文件内部仍按像素中心从 0 数，
  窗口负责换算并在记录里写明。Trainset 故意沿用旧约定，未经用户同意不要统一。
- **存储值**：读取器保留存储值；整数计数探测器的负值是缝隙码，浮点帧的负值是数据。NeXus / HDF5 先看内容，
  做过的变换写进 `metadata["transformations"]`。
- **来源**：每条曲线能显示来源；每种数据导出至少带上来源、设置和软件版本，用了几何、掩膜、校正就写明
  （`<stem>_analysis.json`、CSV 的 `#` 头行），让结果能写进论文、能复现。
- 坏像素自动排除并计数；强度校正默认关闭；SEM 的 nm/像素只来自用户给出的标尺，不从图中文字猜。
- **导出的图用浅色配色**：pyqtgraph 用 `components/plot_export.export_plot`，Matplotlib 用
  `theme.figures.exported_colors` 或 `shared/figures.save_figure`。
- 改了方法、公式、默认值或阈值：《物理与方法》（`docs/Physics_Manual.md` 和 `_zh.md`）在同一次改动里一起改，
  它是论文方法部分的依据。溅射分析包的正向模型以其中“正向模型：组分库”一节为准，改正向模型时从那一节出发并一起改。

### 用户数据

用户数据只读，而且常常未发表。

- 输出写到临时目录或用户指定的位置。Analyze 的导出、Send to Fitting 和自动导出默认写到数据旁边的
  `gimap_analysis/`：拿用户数据驱动界面代码时要改目标目录。
- 从用户数据得到的数值、文件名不写进会提交的文件（代码、测试、文档），没有例外；测试里要像真实数据时用编造的。
  建在用户数据上的回归案例放在被 git 忽略的 `docs/agents/eval/local/`，案例的名字和内容也不写进提交的文件。
- **改代码、跑测试、试界面时**把 `GIMAP_HOME` 设到临时目录：`main.py` 和 `create_app_context()` 会读写真实的用户
  数据目录，Fitting 还会直接写 `model_parameters.json`。**替用户处理数据时**则不改它（见最后一节）。

### 仓库与 git

- 工作区里常有用户自己未提交的工作，未跟踪的文件里也有代码依赖的新源文件。除非用户要求，不改 git 状态：
  不 commit、push、stash、reset、checkout，不写 index（改名用 `mv`，不用 `git mv`）。
- `main` 的历史在 2026-10-13 改写过：在那之前的克隆里不要 `git pull`、merge 或 push，`tests/test_release_history.py`
  发现旧提交时也不要推送。更新源码用 `tools/update_source.ps1`（`README.md` 的 “Updating a source checkout”），用户要求才做。
- 不在这里改的东西：
  - `utils/sputter_client/`：Sputter 的分析包，按 `MANIFEST.json` 校验，只能从研究代码整体重新构建后替换；
  - `modules/`：可能放着用户自己的模型，不读、不改、不打包；
  - Predict parameters 的网络权重 `data/flow_v1.npz`：记录 `flow_v1.json` 写着它的 SHA-256，训练在 `tools/ml1d/`。
- 要两边一起改的东西：2D Prediction 的模型在 `features/prediction/domain/spray/`（numpy）和 `tools/ml2d/`（PyTorch）
  两边，改模型、参数范围或网格时一起改，`family.VERSION` 加 1，更新 `tests/data/spray_model_reference.json`。
- 可选运行时（SEM 的 StarDist 等）不在仓库里，在可取消的子进程里运行；没有时说清缺什么、放在哪里，测试不依赖它们。

## 代码在哪里

- **按功能组织**：`src/gimap/features/<feature>/` 下分 `domain`（纯科学逻辑）、`application`（用例与端口）、
  `infrastructure`（适配器）、`presentation`（Qt 界面）和 `bootstrap.py`。
- **组合根** `src/gimap/app/`：功能之间不互相导入，需要组合时由这里注入（例如 Predict parameters 经
  `create_curve_fit()` 交给 assistant 和 Batch Export）。
- **共用**：`app/presentation/`（`components/`、`theme/`、`i18n/`、`task_runner.py`）；`shared/`（探测器读取、几何、
  阶段与异常帧、出版图）；`integrations/`（用户数据、任务、BornAgain、TensorFlow）。
- **测试强制的结构规则**（全文和理由见 `docs/architecture/dependency-rules.md`）：
  - domain 和 application 不导入 Qt 和 presentation；application 不导入 infrastructure；presentation 不导入
    infrastructure，可以读 domain 的类型和小函数（拟合、求解、后台任务和来源记录经 application 的用例：这一半靠 review）；
  - `QFileDialog` / `QMessageBox` 只在 presentation；`*_view.py` 只放布局；shared 和 app/presentation 不导入功能；
  - 每个模块 ≤ 1500 行（翻译表除外），`tools/check.py` 列出超过 800 行的；按职责拆分，不要 `*_part2.py` 这种文件；
  - 不在顶层的 `utils/`、`core/`、`config/`、`WAXS/` 下新建 `.py`；
  - 每个 `.qss` 在浅色和深色下都要能被 Qt 解析（Qt 只认 `:!checked`，不认 `:not()`，一处写错整张表作废）；
  - 新测试文件按它检查的功能或行为命名，新的翻译放进所属区域的表（新区域就建 `zh_<区域>.py`）；
    按开发轮次命名的旧测试文件和翻译表（`test_review_…`、`zh_fix_3.py`）只能减少，不能新加。
- **惯用写法**：静态布局在 `presentation/views/*_view.py`，行为在页面、bindings 或 mixin 里；照着相邻代码写。现成部件：
  `StepRail`、`JobStatus`、`TaskRunner`（不阻塞界面线程）、`show_toast`、`EmptyState`、`AdvancedSection`、
  `enable_table_copy`、`PageStatus`。颜色用 theme token（QSS 里 `@token@`，代码里 `theme.set_role` /
  `theme_color`，跟随 `theme_manager().changed`）。
- **语言**：代码里写英文，中文在 `i18n/zh_*.py`，按区域放，键是英文原文。运行时拼的文字用 `tr(text)` 或
  `trf(template, **values)`，不写 `tr(f"…")`；拼文字的页面实现 `refresh_language()`。数值、单位、文件名、模型名不翻译；
  application / domain 的消息保持英文。全文见 `ui-design-principles.md` 的“语言”。

## 文档

- **手册随功能一起改**：工作流程、控件名、输出文件、默认值或已知限制变了，就在同一次改动里改英文
  `docs/User_Manual.md` 和中文 `docs/User_Manual_zh.md`（内容一致；中文里的界面名用 `zh_*.py` 的实际译文，
  第一次出现时括号注英文）。恢复成手册已写行为的修复不用改。纯内部改动不用改，但要确认用户确实看不出区别。
- 手册和 CHANGELOG 写给用户：做什么、怎么用、方法、精度、限制和对策。不写开发过程、决策经过和防御性的话。
- 窗口明显变了就重拍截图（中英各一张，同名，只用公开数据或合成图；做法见 `docs/development.md` 的 Screenshots）。
- 一些文档测试把手册里的说法和代码绑在一起：行为改了它们会失败并说出要改哪一句。改手册，不要改回行为。
- 最后的报告写明检查了手册的哪些章节；不需要改时写一句“手册已核对，无需改动”。

## 测试与检查

- 改完先跑相关的测试，界面测试用 `QT_QPA_PLATFORM=offscreen`。`tests/conftest.py` 准备好临时 `GIMAP_HOME`、
  QApplication、字体和浅色主题。单独建的页面用完调 `dispose()`；模态框会卡住测试：monkeypatch `QMessageBox`、
  `QFileDialog.get*` 和会 `exec_()` 的对话框。
- 完整检查 `python tools/check.py`：主测试集、offscreen smoke、ruff 三道关，任一失败退出码为 1；之后列出过长的模块。
  ruff 只查语法错误、无效比较和控制流、未定义的名字；不要跑会改动大量文件的格式化工具。
- 测试数据：公开的真实数据在 `tests/data/external/`（见其中的 README），`TestSAXSdata/` 有 P03 的帧和曲线。
- 各平台的细节（解释器、字体、macOS 的线程栈、截图脚本）在 `docs/development.md`。

## 处理散射数据（不是改代码时）

做法和底线在 `docs/agents/README.md`，步骤在 `docs/agents/giwaxs-playbook.md` 和 `gisaxs-playbook.md`。最要紧的：

- 起点是 `python tools/gimap_agent.py auto <图像...> --notes "<用户笔记原文>" --out <临时或用户指定的文件夹>`；
  它是起点，不是终点。处理数据时不要改 `GIMAP_HOME`（它要读保存的仪器配置），总是给 `--out`（不给时它会写进用户数据目录）。
- 转述数字之前先读每个样品 `report.md` 的 **Decisions** 和 **Needs attention**：几何来源、入射角、帧的选择都可能
  回答的不是用户的问题。
- 测量值只来自工具；数据目录只读；不编参数（能量、αi 找不到就问，并说清找过哪里）；分清发现和假设。
- 有确定答案的判断出错时改代码，并用合成或公开数据加测试（GIWAXS 在 `tests/test_assistant_rules.py`，
  GISAXS 在 `tests/test_guided_gisaxs.py`）；需要判断力的新情况写进操作手册（playbook），不写成硬性拦截。

## 关于这份规则

- 文档和测试说法不同时以测试为准。
- 每条由测试强制的规则都要说得出它防止的是什么错误；那种错误不会再发生时，规则和测试一起删掉。
- 这里不写事故经过、某台机器的路径或某次开发的决定；细节放进对应的文档，这里只留要点和链接。
