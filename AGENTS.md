# GIMaP 项目说明（给改代码和处理数据的 agent）

GIMaP 是掠入射 X 射线散射（GISAXS、GIWAXS）的 PyQt5 桌面分析软件，使用者是做散射实验的科学家：
数值对不对、从哪里来，比功能多少更重要。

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
- 入口 `main.py`；开发解释器 `D:\conda\envs\GUI\python.exe`。

## 先知道的几件事

- **工作区里有用户自己的工作。** 常常有几百个未提交的修改；未跟踪的文件里既有代码依赖的新源文件和测试，
  也有 `_handoff/` 这类个人文件。除非用户要求，不改 git 状态：
  - 不 commit、push、stash、reset，不 checkout 文件；
  - 不写 index：改名用普通 `mv`，不用 `git mv`。
  - `main` 的历史在 2026-10-13 改写过。在那之前克隆的仓库里不要 `git pull`、merge 或 push：那会把旧历史带回 GitHub。
    2026-10-21 另一台电脑把旧提交合并回来并推送过，当天又清了一次；`tests/test_release_history.py` 发现分支里有
    这些旧提交时会失败——那时不要推送，按 `tools/update_source.ps1` 接续，自己的改动用 cherry-pick 或文件带过去。
    更新脚本留下的 `backup/…` 分支和那时自己建的分支带着旧历史，同样不要 merge 或 push。
    更新源码用 `tools/update_source.ps1`（见 `README.md` 的 “Updating a source checkout”），也要用户要求才做。
- **用户数据只读，而且常常未发表**（如 `E:\ExpData`）。
  - 输出写到临时目录或用户指定的位置。
  - 从用户数据得到的数值、文件名不写进会提交的文件（代码、测试、文档），没有例外。
    测试和注释里需要像真实数据的例子时，名字、样品编号和数值都用编造的。
    建在用户数据上的回归案例放在 `docs/agents/eval/local/`：这个文件夹被 git 忽略，案例只留在本机，
    它的名字和内容也不写进会提交的文件。
  - 两个容易踩的地方：
    - Analyze 的 Export、Batch Export、Send to Fitting 和监视文件夹时的自动导出，默认都写到数据旁边的
      `gimap_analysis/`。拿用户数据驱动界面代码时，要改目标目录。
    - 运行 `main.py` 或调用 `create_app_context()` 会读写真实的用户数据目录 `%APPDATA%\GIMaP`。
      改代码、做实验时总是把 `GIMAP_HOME` 设到临时目录。只用内存仓库不够：Fitting 会直接往
      `user_data_dir()` 写 `model_parameters.json`。
- **规则以测试为准。** 文档和测试说法不同时，以 `tests/test_architecture_dependencies.py`、
  `tests/test_ui_source_of_truth.py`、`tests/test_ui_design_system.py` 为准。

## 代码结构

- **按功能组织**：每个功能在 `src/gimap/features/<feature>/` 下，含以下几部分：
  - `domain`：纯科学逻辑；
  - `application`：用例与端口；
  - `infrastructure`：适配器；
  - `presentation`：Qt 界面；
  - `bootstrap.py`。

  现有功能：analyze、fitting、compare、assistant（自动分析与 AI）、calibration、format_converter、xrr、
  sem、sputter、prediction、trainset。
- **组合根**在 `src/gimap/app/`：`main_window.py`、`menus.py`、`workspace_commands.py`、`help_commands.py`、`runtime.py`、
  `bootstrap.py`、`headless_assistant.py`。
  功能之间不互相导入，需要组合时由组合根注入。例如：
  - Fitting 的 Predict parameters 经 `create_curve_fit()` 交给 assistant 和 Analyze 的 Batch Export；
  - Run Automatic Analysis 写在 assistant 里，由 `main_window` 放进 Analyze 的 Results 步骤。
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
- **测试强制的规则。** 理由：模块要能读完、能审查，各层要能单独替换。
  - 每个 `src` 模块 ≤ 600 行，每个功能的 `view_model.py` ≤ 300 行。好几个模块已接近上限，
    加代码前先按职责拆分，不要为了凑行数切碎。
  - 导入限制：
    - presentation 不导入 domain、infrastructure；
    - `*_view.py` 不导入 application、domain、infrastructure，并且登记在 `tests/test_ui_source_of_truth.py`；
    - application 不导入 PyQt、presentation、infrastructure、TensorFlow、BornAgain；
    - domain 不导入 PyQt、TensorFlow、BornAgain；
    - `QFileDialog` / `QMessageBox` 只出现在 presentation；
    - shared 和 app/presentation 不导入任何功能；
    - `src/gimap` 不导入顶层的 utils、ui、controllers、calibration、trainset、waxs、core、config；
    - 不要在顶层的 `utils/`（`__init__.py` 除外）、`core/`、`config/`、`WAXS/` 下新建 `.py`。
  - 每个 `.qss` 在浅色和深色下都要能被 Qt 解析。Qt 只认 `:!checked` 这种写法，不认 `:not()`；
    一处写错，整张样式表都会被丢掉。
- **惯用写法**：静态布局放在 `presentation/views/*_view.py`，行为写成 mixin（Analyze 在 `bindings/`）。照着相邻代码写。
- **文档**：`docs/architecture/overview.md`、`scientific-data-flow.md`、`dependency-rules.md`；
  各工作区的调用链、文件和测试见 `docs/ui/workspaces/<名称>.md`。方法、公式、默认值和阈值的科学说明在
  `docs/Physics_Manual.md`（中文 `Physics_Manual_zh.md`，Help ▸ Physics and Methods 打开）；第三方许可证在
  `THIRD_PARTY_NOTICES.md`，引用信息在 `CITATION.cff`，发布步骤在 `docs/releasing.md`。
- **用户手册**：英文 `docs/User_Manual.md`、中文 `docs/User_Manual_zh.md`，截图在 `docs/manual_images/en|zh/`
  （两份同名）。Help ▸ User Manual（F1）按界面语言打开对应的一份，没有中文版时退回英文。

## 科学数据契约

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

## 界面

目标：用户永远不用猜一个操作有没有生效；长任务可以停；常用操作一眼可见，少用的选项折叠但找得到。
不需要 AI 的流程必须完整可用：Run Automatic Analysis（GIWAXS 与 GISAXS）、Series 热图、Batch Export、Compare。

- **现成的部件**（在 `app/presentation/components/`）：
  - 步骤状态用 `StepRail.set_state`；进度、暂停、取消用 `JobStatus`；后台工作用 `TaskRunner`，不要阻塞界面线程；
  - 写完文件用 `show_toast(..., action=("Open Folder", …))` 告知；
  - 空状态用 `EmptyState` 和 `CurvePlot.set_empty_text`；少用的选项放进 `AdvancedSection`；
  - 结果表格用 `enable_table_copy`；多个页面共用一个状态栏时用 `PageStatus`。
- **颜色**：
  - 界面框架的颜色用 theme token：QSS 里写 `@token@`；代码里用 `theme.set_role(widget, role)` 设 `gimapRole`，
    用 `theme_color(name)` 取颜色；
  - 在代码里设的颜色要连接 `theme_manager().changed`，跟着主题切换；
  - 数据的颜色（曲线、阶段）可以直接写，但要在两种主题下都看得清。
- **语言**：代码里写英文，中文在 `i18n/zh_*.py` 各区域的表里，由 `zh.py` 合并；键是英文原文，`{字段}` 保持一致；
  一张表放满了就新建一张。
  - 窗口显示时，静态文字由遍历器自动翻译。
  - 运行时拼出来的文字用 `tr(text)` 或 `trf(template, **values)`：不要写 `tr(f"…")`，也不要先格式化再翻译。
  - 拼文字的页面实现 `refresh_language()`，并要列在 `src/gimap/app/main_window.py` 的 `MainWindowComponents._language_pages()` 里，切换语言后主窗口才会调用它；
    组件和对话框直接连接 `language_changed()`。
  - 数值、单位、文件名、模型名不翻译。作为数据的表头：`table.setProperty(DATA_HEADERS, True)`。
  - application / domain 的消息保持英文，因为导出记录和 AI 助手要读它们；presentation 在显示时翻译。
    带数值的消息：application 提供模板，presentation 反查模板后用 `trf`，参见 `compare/presentation/errors.py` 和
    `analyze/presentation/texts.py`。

## 每次更新都要检查手册

改了用户看得见或要做的事，就要检查两份手册是否还对，并在同一次改动里改好。包括：
界面文字和按钮名、操作步骤、默认值、导出的文件和位置、文件格式、依赖和安装、已知限制、新增或删掉的功能。

- 手册面向用户，客观地介绍软件本身：做什么、怎么用、方法、精度（在什么数据上、多准）、限制和对策。不写开发过程和决策经过
  （日期、哪次提交改了什么、“登记的检验没通过”“开发者决定”）、与开发者的交流，也不写防御性的话（“分析里什么都没变”之类）。
  检验结论写成软件的性质。CHANGELOG 同样写给用户：这一版对用户有什么不同。
- 中英两份一起改，内容保持一致；中文版里的界面名用 `i18n/zh_*.py` 里实际显示的译文，第一次出现时括号注英文。
- 改了方法、公式、默认值或阈值，物理与方法参考（`docs/Physics_Manual.md` 和 `_zh.md`）也在同一次改动里改好，
  中英两份一起改；它是论文方法部分的依据。
- 溅射分析包的正向模型以物理手册 12.4 节“正向模型：组分库”为准。改正向模型（换 `utils/sputter_client`，或在研究代码里
  加、改、否决一个组分）时从那一节出发，并在同一次改动里更新它，中英两份一起改：组分的构造、参数和范围、哪些模型族打开、
  状态（在用 / 可用 / 未采用 / 待解决）和检验结论。新体系先从表里选组分，缺的按那一节末尾的顺序加。那里不写样品名和测得的数值。
- 窗口明显变了，就重拍对应的截图（中英各一张，同名），按上面“测试之外的截图脚本”的做法，只用公开数据或合成图。
- 已知限制写进手册的“已知限制”一章和 `CHANGELOG.md`；修好了就从两处删掉。
- `tests/test_release_docs_contents.py`、`tests/test_release2_docs_decisions.py` 把手册里的一些说法和代码绑在一起；
  行为改了，这些测试会失败并说出要改哪一句。改手册，不要为了让测试通过而改回行为。
- 最后的报告里写明检查了手册的哪些章节；不需要改时也写一句“手册已核对，无需改动”。
- 纯内部的改动（重构、测试、性能，用户看不出区别）不用改手册，但仍要确认确实看不出区别。

## 测试与检查

- 改完先跑相关的 focused tests，界面测试在 offscreen 下运行（`QT_QPA_PLATFORM=offscreen`）。
  `tests/conftest.py` 已经准备好以下几样：
  - 临时的 `GIMAP_HOME` 和 QApplication；
  - 字体（含微软雅黑）和浅色主题；
  - 测试结束后删除窗口。
- 写测试时要注意：
  - 单独建的页面用完调用 `dispose()`（Analyze、Fitting 的单条与序列页、Compare）；
  - MainWindow 关闭时会自己 dispose 页面，但还有任务在跑时会先弹确认框；
  - 模态框会卡住 offscreen 测试：monkeypatch `QMessageBox` 的静态方法、`QFileDialog.get*`，以及任何会 `exec_()` 的对话框。
- 完整检查：`python tools/check.py`。
  - 主测试集（`tests/`，约 14 分钟）、offscreen smoke、ruff 是三道关，任何一道失败，退出码就是 1。
  - check.py 自己把 `GIMAP_HOME` 设到临时目录。`--` 后面的参数交给 pytest，例如 `python tools/check.py -- -x -k analyze`。
  - 直接运行 `python -m pytest` 只跑 `tests/`。
- ruff 只选了 E9、F63、F7、F82：语法错误、无效比较和控制流、未定义的名字。它通过不代表风格没问题，
  比如未使用的导入不会被查出来。不要跑会改动大量文件的格式化工具，那会碰到用户未提交的文件。
- **数据**：
  - 公开的真实数据在 `tests/data/external/`（GALAXI GISAXS、pyFAI AgBh、P08 与 Xeuss GIWAXS），
    几何和许可证见 `tests/data/external/README.md`；
  - `TestSAXSdata/`（P03 的 Pilatus CBF、Lambda NXS 帧和几条一维曲线）也在仓库里。
- **测试之外的截图脚本**，要做 `main()` 和 conftest 做的事：
  - 设临时的 `GIMAP_HOME`。给定 `GIMAP_HOME` 时，源码目录里被 git 忽略的旧文件（`config/user_settings.json`、
    `user_parameters.json`、`instrument_profiles.json`）不再迁移进来（`integrations/state/user_store.py`）；只有默认用户
    文件夹在第一次打开时导入一次设置，从不导入会话。旧版本的截图脚本为此写的空 `settings.json` 和
    `instrument_profiles.json` 现在不再需要，但写了也无害；
  - offscreen 下设 `QT_QPA_FONTDIR=C:/Windows/Fonts`，并载入一个中文字体；
  - `app.setFont(QFont("Segoe UI"))`、`apply_theme(mode, 9.0)`；
  - 然后浅色、深色、中文、英文都看一遍。

## 处理散射数据（不是改代码时）

先读 `docs/agents/giwaxs-playbook.md` 或 `gisaxs-playbook.md`。

- **起点**：`python tools/gimap_agent.py auto <图像...> --notes "<用户笔记原文>" --out <临时或用户指定的文件夹>`。
  - 耗时：给了 `.poni` 的单帧约 10 秒；要从标样图标定或读大的 NeXus 序列时，要几十秒到几分钟。GISAXS 的模型拟合另需
    几秒到几分钟（随点数和电脑而变；`--no-fit` 不做）。
  - 帧可以是文件、通配符（shell 不展开时由它自己展开）或文件夹（其中的每个探测器图像，不搜索子文件夹）。每帧有自己的
    文件夹，不同文件夹里同名的帧用 `<名称>_<文件夹>`。`--out` 里已有先前运行的摘要时会拒绝，除非加 `--overwrite`。
    `--mask FILE` 应用掩膜（读法同 Analyze 的 Load Masks），报告总是写明用了哪个掩膜或没有用。
  - `report.json` 和 `summary.json`（一个对象，各帧在 `frames` 里）写明版本、UTC 时间、原样的选项和每个输入文件的路径、
    大小、SHA-256；记录的格式见 `docs/Physics_Manual.md` 14.10 节。
  - 输入和已保存的仪器配置相同，结果就能复现。
  - 处理数据时不要改 `GIMAP_HOME`：gimap_agent 要读那里保存的仪器配置。总是给 `--out`，不给时它会写进用户数据目录。
  - 每个样品的 `report.md` 写出它做的每个默认决定和理由（**Decisions**），以及只有用户能回答的问题（**Needs attention**）。

  它是起点，不是终点：按用户的问题需要追到哪一步就追到哪一步。手册列出了默认决定最容易不适合的地方。
- **转述数字之前先读 Decisions。** 下面几处，数字可能没错，回答的却不是用户的问题：
  - **测量技术**：先应用几何再判断。探测器最远的角超过 2θ = 20° 是 GIWAXS，否则是 GISAXS。没有几何时什么都不分析；
    判断不了时按 GIWAXS 跑并提问。用 `--technique` 可以强制。
  - **几何来源**：顺序是 `--calibration` → 笔记里点名的文件 → 已保存的仪器配置 → 在帧附近搜索。
    - 仪器配置只按探测器名和图像尺寸匹配，可能来自别的实验；
    - 搜索也可能挑到别的实验的标定。“quality: good” 只说明标定和它自己的标样一致，不说明它属于这组数据；
      从帧所在文件夹（及其子文件夹）以外搜来的标定会列在 Needs attention 里并带完整路径（退出码 2）；
    - `.poni` 写明或点名的探测器尺寸与帧不同时不采用（“the calibration does not match this frame”）；GISAXS 的对称轴
      离标定中心超过 100 px 时不应用，并提问；
    - `.poni` 和 `.json` 直接采用，不再核对。

    有把握时直接给 `--calibration`；怀疑时加 `--no-saved-profiles` 或 `--recalibrate`。
  - **帧**：序列默认取最后五分之一的帧求和，至多 10 帧；不到 10 帧时只取最后一帧（改用 `--frame N --sum K`）。
  - **环**（GIWAXS）：只分析面积最大的 3 个没有警告的峰（改用 `--rings N`）。
  - **αi**：先核对报告中的参考值、帧测量及其误差。缺少正的参考值，或参考值与帧测量相差超过 3σ 时，自动分析采用可确定的帧测量值；`--keep-incidence` 保留参考值。两者都不可用时用 0° 并提问。用 `--incidence-deg` 给出的值须在 (0°, 90°) 内，否则是参数错误（退出码 1）；
    `--calibration` 给的文件不存在同样是参数错误，不会改用搜到的文件。
- **退出码**：
  - 0：没有待回答的问题。
  - 2：Needs attention 里有问题，可能是：
    - 缺一个值，报告会写出补这个值的选项；
    - 需要判断的问题，比如 GISAXS 选哪个模型，这是正常结果；
    - 没找到几何，什么都没分析。
  - 1：至少一帧失败，其他帧照样有报告。1 优先于 2。
- **底线**（都有理由）：
  - **测量值只来自工具。** 界面和 JSON 记录能复现的就是这些值；自己算的派生量要写出算式和用到的工具数值。
  - **数据目录只读。** 那是用户的、常常是共享的、未发表的数据；输出写到 `--out`。
  - **不编参数。** 能量猜错，所有 q 都跟着缩放；αi 猜错，qz 跟着偏。去头文件、笔记、日志、幻灯片里找，
    找不到就问，并说清找过哪里。
  - **分清发现和假设。** 物相在用户给出材料、或者数据毫无歧义之前，都只是假设。
- **维护**：有确定答案的判断出错时，改代码，并用合成数据或公开数据加测试：
  - GIWAXS 的规则测试加在 `tests/test_assistant_rules.py`，GISAXS 的加在 `tests/test_guided_gisaxs.py`；
  - 用户要求整次运行的回归时，加一个评估案例（只支持 GIWAXS，由 `tools/eval_giwaxs_agent.py` 运行，
    格式见 `docs/agents/eval/README.md`）。用到用户数据的案例放在 `docs/agents/eval/local/`（git 忽略，不提交）；
    工具默认读这个文件夹，`--case` 指定别处的案例，没有案例时会直接说明。

  需要判断力的新情况写进手册，不要写成硬性拦截。
