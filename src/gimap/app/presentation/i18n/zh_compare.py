"""Chinese for stages, odd frames and Compare (Analyze ▸ Series, Fitting ▸ In-situ series, the Compare page)."""

COMPARE_ZH = {
    "“x % apart”: the two curves differ by about x % in intensity, on average over q (10 % apart: about 10 %). The end state is the mean of the last fifth of a series' frames (at most {frames}), the start state of the first fifth, odd frames left out. The curves are compared as log₁₀ I on the q range every series covers (in shape: each frame's mean level removed); x = 100 × (10^RMS − 1), with RMS the root mean square of the difference of two states. “From start to end state”: the same x between a series' own start and end states.":
        "“相差 x %”：两条曲线的强度在 q 上平均相差约 x %（相差 10 % 即约 10 %）。终态是一个序列最后五分之一帧的平均（最多 {frames} 帧），开始状态是最前五分之一帧的平均，都不含异常帧。比较的是所有序列共同覆盖的 q 范围内的 log₁₀ I（按形状比较时去掉每帧的平均水平）；x = 100 × (10^RMS − 1)，RMS 是两个状态之差的均方根。“从开始到终态”：同一个 x，比较的是一个序列自己的开始状态和终态。",
    "How much each series changed from its start to its end state (curves about x % apart): {changes}.":
        "每个序列从开始到终态变化了多少（曲线相差约 x %）：{changes}。",
    "{name} changed suddenly between frames {before} and {after}: {share} % of its overall change.":
        "{name} 在第 {before} 帧和第 {after} 帧之间突变：占它全部变化的 {share} %。",
    "{name}: no sudden step.": "{name}：没有突变。",
    "{text} (Odd frames between them are left out.)": "{text}（两帧之间的异常帧已排除。）",
    "Main change {n} ({share} % of the variation)": "主要变化 {n}（占变化的 {share} %）",
    "main change {n}": "主要变化 {n}",
    "main change 1": "主要变化 1",
    "main change 2": "主要变化 2",
    "share of the series": "在序列中的比例",
    "Save All…": "全部保存…",
    "Seconds per Frame": "每帧秒数",
    "{name} has no time in its frames. Seconds from one frame to the next:": "{name} 的帧里没有时间。相邻两帧相隔的秒数：",
    "Time of {names}: from the seconds per frame you entered.": "{names} 的时间：按你输入的每帧秒数。",
    "No seconds per frame were entered for {name}: the axis stays as it was.": "没有为 {name} 输入每帧秒数：坐标轴保持原样。",
    "Back to frames: {names} has no time. Choose Time (s) to enter its seconds per frame.":
        "已改回按帧：{names} 没有时间。选“时间 (s)”可输入它的每帧秒数。",
    "Frame number; the share of each series (series of the same duration, recorded at different rates); or the time "
    "since its first frame, from the frames' time stamps, or from seconds per frame you enter for a series without them":
        "帧号；在各自序列中的比例（适用于时长相同、采集速率不同的序列）；或从第一帧起的时间——取自帧的时间戳，"
        "没有时间戳的序列按你输入的每帧秒数",
    "Save All: Choose a Folder": "全部保存：选择文件夹",
    "Saved {n} files to {folder}.": "已保存 {n} 个文件到 {folder}。",
    "Both tables with their records, the plots (change along main changes 1 and 2, paths, end states) and a README, into "
    "one folder": "两张表及其记录、各图（沿主要变化 1 和 2 的变化图、路径图、终态图）和一个 README，存进同一个文件夹",
    "Which main change: main change 1 is the direction in which the frames of all series differ most (first principal "
    "component, PCA), with its share of their variation":
        "哪个主要变化：主要变化 1 是所有序列的各帧差别最大的方向（第一主成分，PCA），括号里是它占变化的比例",
    "Compared points have equal weight. No weighting by σ and no statistical significance test.":
        "各比较点等权，未按标准差 σ 加权，也未做显著性检验。",
    "{n} input points per frame": "每帧读入 {n} 个有效点",
    "Mixed separators in {names}. Check point counts. Mark missing intensities with nan.":
        "{names} 使用混合分隔符。请核对点数，缺失强度用 nan 标记。",
    # -- navigation and menus ------------------------------------------------------------------
    "Compare": "比较",
    "Set q Units": "设置 q 单位",
    "Only for files without a q unit. Units stated in the files are kept.": "仅设置未注明 q 单位的文件。已注明的单位会保留。",
    "{name} · {count} files without units": "{name} · {count} 个文件未注明单位",
    "{name} · chosen for files without units: {unit}": "{name} · 未注明单位的文件已手动指定为 {unit}",
    "Invalid q unit.": "q 单位无效。",
    "Converted q from nm⁻¹ to Å⁻¹ for {names}.": "{names} 的 q 已从 nm⁻¹ 换算为 Å⁻¹。",
    "Cannot identify a consistent intensity column in {name}. Use q first, one intensity column and the same column order throughout.":
        "{name} 的强度列不明确。请把 q 放在首列，只保留一列强度，并让各段的列顺序一致。",
    "Conflicting q units in {name}. Specify just one unit for the first column.": "{name} 的 q 单位冲突。请为首列只注明一种单位。",
    "Runs or samples side by side: odd frames, stages, how fast each changed, which are alike": "把多次测量或多个样品放在一起：异常帧、阶段、各自变化多快、哪些相似",
    "The settings of 2D Prediction and Trainset Build": "二维预测和训练集构建的设置",
    "Load the settings of the Labs pages (2D Prediction, Trainset Build) from a JSON file": "从 JSON 文件载入实验室页面（二维预测、训练集构建）的设置",
    # -- texts about stages (all pages) ----------------------------------------------------------
    "One stage by curve shape. Overall intensity may still rise and fall.":
        "按曲线形状分为一个阶段。整体强度仍可升降。",
    "Two stages need at least {n} usable frames.": "分成两个阶段至少需要 {n} 个可用帧。",
    "{count} stages: frames {ranges}": "{count} 个阶段：帧 {ranges}",
    "1 odd frame": "1 个异常帧",
    "{n} odd frames": "{n} 个异常帧",
    "differs only near q {q}: probably the detector, not the sample": "只在 q {q} 附近不同：多半是探测器，不是样品",
    "differs from the frames before and after it ({times}× their step), most near q {q}": "与前后的帧都不同（是它们帧间变化的 {times} 倍），在 q {q} 附近最明显",
    "Stage {a} → {b}: {what}": "阶段 {a} → {b}：{what}",
    "grows most at q {list}": "增长最多的 q：{list}",
    "falls most at q {list}": "减少最多的 q：{list}",
    # -- Analyze ▸ Series -------------------------------------------------------------------------
    "Stages": "阶段",
    "Change along the series": "沿序列的变化",
    "Stages as Table…": "阶段表…",
    "CSV: every frame's stage, whether it is odd and why, and its place along the main changes; a JSON record next to it":
        "CSV：每帧的阶段、是否异常及原因、在主要变化方向上的位置；旁边附 JSON 记录",
    "Send to Compare": "发送到比较",
    "Add this series (every frame's curve) to Compare, to set it beside other samples or series": "把这个序列（每帧的曲线）加入比较，与其他样品或序列放在一起",
    "How many stages the series is cut into. Auto: a stage is added while it explains at least 5 % of the change and more than noise would":
        "序列分成几个阶段。自动：每增加一个阶段至少要多解释 5 % 的变化，并且多于噪声能解释的",
    "What changes, and the odd frames": "变化了什么，以及异常帧",
    "Where the curves change course; a stage describes the series, it is not a phase by itself — what grows or falls between stages says whether the structure changed.":
        "曲线在哪里改变走向；阶段是对序列的描述，本身不等于相——阶段之间哪里增长、哪里减少，才说明结构是否变了。",
    "Leave the odd frames out of Batch Export": "批量导出时跳过异常帧",
    "A Batch Export of this list then skips the frames marked odd here (the map keeps them)": "之后对这个列表的批量导出会跳过这里标为异常的帧（热图中仍保留）",
    "Looking for stages and odd frames …": "正在寻找阶段和异常帧 …",
    "Export Stages": "导出阶段",
    "A difference near one q in a few points is the detector: mask it in the Mask step.": "只在某个 q 附近几个点上的差别来自探测器：请在掩膜步骤里把它遮掉。",
    "Change along the series: once the stages are found": "沿序列的变化：找到阶段后显示",
    "The stages are found once a map is built.": "生成热图之后才会找阶段。",
    "Auto ({count})": "自动（{count}）",
    "Stage {n}: frames {a}–{b}; typical frame {t}": "阶段 {n}：帧 {a}–{b}；典型帧 {t}",
    ("Compared: the shape of log I over {span} ({points} points). A change of the overall intensity alone makes no "
     "stage: the trace Mean intensity under the map shows it."):
        "比较的是 {span} 上 log I 的形状（{points} 个点）。只有整体强度的变化不会构成新阶段：在热图下方的趋势图中选“平均强度”查看它。",
    "odd frames": "异常帧",
    "Saved {name} and its record": "已保存 {name} 及其记录",
    "No stages: {reason}": "没有阶段：{reason}",
    "Stage {n}: frames {a}–{b} (typical: frame {t})": "阶段 {n}：帧 {a}–{b}（典型：帧 {t}）",
    "Half of the change by frame {half}, 90 % by frame {ninety}.": "到第 {half} 帧完成一半的变化，到第 {ninety} 帧完成 90 %。",
    "Odd frame {n} ({label}): {why}": "异常帧 {n}（{label}）：{why}",
    "{n} odd frames left out of the Batch Export (Series ▸ Stages).": "批量导出跳过了 {n} 个异常帧（序列 ▸ 阶段）。",
    "1 odd frame left out of the Batch Export (Series ▸ Stages).": "批量导出跳过了 1 个异常帧（序列 ▸ 阶段）。",
    "stage {n}": "阶段 {n}",
    "Could not export the stages: {error}": "无法导出阶段：{error}",
    # -- Fitting ▸ In-situ series -------------------------------------------------------------------
    "Leave out the odd frames": "跳过异常帧",
    "Leave out the odd frames ({count})": "跳过异常帧（{count}）",
    "Frames that match neither the frames before nor after them (a detector glitch, a shutter) are not fitted": "与前后的帧都不一致的帧（探测器故障、快门）不拟合",
    "The previous result; the Single model at each new stage": "上一帧的结果；每个新阶段从单条分析的模型开始",
    "Follows the sample within a stage, and starts afresh where the curves change course (Curves step)": "在一个阶段内跟随样品，在曲线改变走向的地方重新开始（见曲线步骤）",
    "Odd frame (left out of the stages)": "异常帧（不参与分阶段）",
    "odd frames: {frames}": "异常帧：{frames}",
    "{n} odd frames left out.": "跳过了 {n} 个异常帧。",
    "1 odd frame left out.": "跳过了 1 个异常帧。",
    "{name}, stage {n}": "{name}，阶段 {n}",
    "Stage {n}": "阶段 {n}",
    "odd": "异常",
    "from the previous frame, afresh at each stage": "从上一帧开始，每个阶段重新开始",
    "From the previous frame's result, and from the model in Single analysis at every new stage": "从上一帧的结果开始，每个新阶段从单条分析的模型开始",
    # -- the Compare page ------------------------------------------------------------------------------
    "Add samples (a curve file each) or a series: Analyze's Series map, a folder of curve files, or curve files":
        "添加样品（每个一个曲线文件）或一个序列：分析页的序列热图、一个曲线文件夹，或若干曲线文件",
    "Samples (One Curve per File)…": "样品（每个文件一条曲线）…",
    "Curve files of different samples or conditions, one curve each: each file is a sample":
        "不同样品或条件的曲线文件，每个文件一条曲线：每个文件是一个样品",
    "Series from Analyze": "来自分析页的序列",
    "Series from a Results Database…": "来自结果数据库的序列…",
    "The map built in Analyze ▸ Series (or use Send to Compare there)": "在 分析 ▸ 序列 中生成的热图（也可以在那里点“发送到比较”）",
    "Series from a Folder…": "来自文件夹的序列…",
    "Series from Curve Files…": "来自曲线文件的序列…",
    "{n} files named {name}, each from its own folder: added as {n} samples. To read them as one series of frames, "
    "use Add ▸ Series from Curve Files….":
        "{n} 个名为 {name} 的文件，各在自己的文件夹中：已作为 {n} 个样品加入。要把它们读成一个序列的各帧，请用 添加 ▸ "
        "来自曲线文件的序列…。",
    "Chosen curve files (q, I columns), in counting order: one series": "选中的曲线文件（q、I 两列），按编号顺序：作为一个序列",
    "Export tables (CSV and JSON) or plots. To keep the project, use File → Save Project As…": "导出表格（CSV 和 JSON）或图。要保留项目，请用文件 → 项目另存为…",
    "Table of Every Series…": "每个序列的表…",
    "CSV: frames, odd frames, stages, how fast, group and differences of every series": "CSV：每个序列的帧数、异常帧、阶段、变化快慢、分组和相互差别",
    "CSV: every frame of every series — odd and why, stage, place along the main changes": "CSV：每个序列的每一帧——是否异常及原因、阶段、在主要变化方向上的位置",
    "Change Plot…": "变化图…",
    "Paths Plot…": "路径图…",
    "End States Plot…": "终态图…",
    "Double-click a name to rename the series": "双击名称可以重命名序列",
    "Take the selected series out of the comparison": "把选中的序列移出比较",
    "Remove All": "全部移除",
    "Start again with no series": "清空所有序列，重新开始",
    "In Analyze, open a sample and build its map in the Series tab, then Send to Compare; repeat for every sample. Curve files (q and I columns, e.g. a Batch Export) can be added as a folder too.":
        "在分析页打开一个样品，在序列标签页生成热图，再点“发送到比较”；每个样品重复一次。曲线文件（q、I 两列，例如批量导出的结果）也可以按文件夹添加。",
    "The end plot keeps the original intensity scale. Hover to read cursor coordinates.": "终态图保留原强度标度。悬停显示指针坐标。",
    "No intensity to show. Check the range or switch off the log scale.": "没有可显示的强度，请检查范围或关闭对数坐标。",
    "Whole Range": "全部范围",
    "Compare every q the series share": "比较所有序列共有的全部 q",
    "q range": "q 范围",
    "Start and end": "初态和终态",
    "Average up to this many frames at each end, excluding odd frames: at most a fifth of the kept frames of the series with the fewest, the same for every series.":
        "排除异常帧后，开头和结尾各取最多这么多帧求平均：最多取保留帧最少的那个序列的五分之一，每个序列取的帧数相同。",
    "Still changing at the last frame: its strongest peak still moves.":
        "到最后一帧仍在变化：它最强的峰还在移动。",
    "strongest peak: moves steadily from about {start} to {end} {unit} ({widths} of its widths) without changing course; the stage boundaries may come from that move, not from a change of course in the sample.":
        "最强的峰：从约 {start} 稳定地移到 {end} {unit}（{widths} 个峰宽），途中没有改变走向；阶段边界可能来自这种移动，而不是样品的变化改变了走向。",
    "Frames used · Start → End": "实际使用的帧号 · 初态 → 终态",
    "End states · Last usable frame": "终态 · 最后一个可用帧",
    "Start and end use the same frames for {names}.": "{names} 的初态和终态使用了完全相同的帧。",
    "Each series needs two usable frames to compare separate states.": "要分开比较初态和终态，每组至少需要两个可用帧。",
    "End states · Mean intensity ({n} frames)": "终态 · 平均强度（{n} 帧）",
    "End state": "终态",
    "The end state of a series: the mean of its last frames (odd frames left out)": "序列的终态：最后几帧的平均（不含异常帧）",
    "Compare the shape only": "只比较形状",
    "Each frame's mean level removed: a brighter beam, a thicker film or a longer exposure is not a new structure. Off: the overall intensity counts too":
        "去掉每帧的平均水平：光更强、膜更厚或曝光更长都不是新结构。关闭：整体强度也计入比较",
    "Half / 90 % done: the frame by which half / 90 % of the series' change had happened": "完成一半 / 90 %：序列的变化完成一半 / 90 % 时所在的帧",
    "Odd frames and stages of every series": "每个序列的异常帧和阶段",
    "How far each series has changed": "每个序列变化了多少",
    "Paths through the two main changes": "沿两个主要变化方向的路径",
    "End states": "终态",
    "Share of the series (0–1)": "在序列中的比例（0–1）",
    "From": "来源",
    "Odd": "异常",
    "Half done": "完成一半",
    "90 % done": "完成 90 %",
    "Group": "组",
    "The q range compared (Å⁻¹); leave out a noisy edge or a detector artefact": "比较的 q 范围（Å⁻¹）；可去掉噪声大的边缘或探测器伪影",
    "Each series is one run or one sample: its frames in order. Two or more are compared with each other; one alone is described (odd frames, stages).":
        "每个序列是一次测量或一个样品：按顺序的各帧。两个或更多时相互比较；只有一个时给出它的描述（异常帧、阶段）。",
    "The curves are compared on the q range every series covers. Odd frames are found first and left out.": "曲线在所有序列都覆盖的 q 范围上比较。先找出异常帧并排除。",
    "Every series: its odd frames, its stages, by which frame half and 90 % of its change had happened, and how far its end state is from the others.":
        "每个序列：异常帧、阶段、到哪一帧完成一半和 90 % 的变化，以及它的终态离其他序列多远。",
    "Build a map in Analyze ▸ Series first.": "请先在 分析 ▸ 序列 中生成热图。",
    "Folder of Curve Files": "曲线文件夹",
    "Curve Files of One Series": "一个序列的曲线文件",
    "Nothing to compare yet — add a series": "还没有可比较的内容——请添加一个序列",
    "Add a series": "添加一个序列",
    "After a series is added": "添加序列之后",
    "Added {name}: {frames} frames.": "已添加 {name}：{frames} 帧。",
    "Comparing {n} series …": "正在比较 {n} 个序列 …",
    "{n} series compared.": "已比较 {n} 个序列。",
    "{n} series compared": "已比较 {n} 个序列",
    "Comparing …": "正在比较 …",
    "Curve files": "曲线文件",
    "Could not compare: {reason}": "无法比较：{reason}",
    "{n} series · {frames} frames": "{n} 个序列 · {frames} 帧",
    "{n} series": "{n} 个序列",
    "Could not add the map: {error}": "无法添加热图：{error}",
    "shape and level": "形状和整体强度",
    "Not loaded: {names}. Only listed series are compared and exported. "
    "Restore the original files and reopen the project. Saving keeps the missing references.":
        "未加载：{names}。仅比较和导出列表中的序列。请恢复原文件后重新打开项目。保存项目时仍保留未加载序列的路径。",
    "Compare: {name} is missing": "比较：缺少 {name}",
    "Compare: {name} could not be read ({error})": "比较：无法读取 {name}（{error}）",
    "Save Table of Every Series": "保存每个序列的表",
    "Save Change Plot": "保存变化图",
    "Save Paths Plot": "保存路径图",
    "Save End States Plot": "保存终态图",
    "Save Curves Plot": "保存曲线图",
    "Save Table of Every Frame": "保存每一帧的表",
    "Add a series: the comparison appears here.": "添加一个序列：比较结果会显示在这里。",
    "One main change only: no second direction": "只有一个主要变化：没有第二个方向",
    "The first main change carries {share:.0f} % of all the change between frames.": "第一个主要变化占帧间全部变化的 {share:.0f} %。",
    "End states (mean of the last {n} frames)": "终态（最后 {n} 帧的平均）",
    "Groups by the end state: {groups}": "按终态分组：{groups}",
    "{name} differs most from the others (end states {low}–{high} % apart).": "{name} 与其他序列差别最大（终态相差 {low}–{high} %）。",
    "{n} odd frames left out (Odd frames and stages, below).": "排除了 {n} 个异常帧（见下方“异常帧和阶段”）。",
    "1 odd frame left out (Odd frames and stages, below).": "排除了 1 个异常帧（见下方“异常帧和阶段”）。",
    "Could not save: {error}": "无法保存：{error}",
    "{name}: {count} stages ({ranges})": "{name}：{count} 个阶段（{ranges}）",
    "{name}: one stage": "{name}：一个阶段",
    "odd: {label} — {why}": "异常：{label}——{why}",
    "Main component: {share:.0f} % of the change": "主成分：占变化的 {share:.0f} %",
    "Change (main component, {share} %)": "变化（主成分，{share} %）",
    "At the start, {name} differs most ({low}–{high} %).": "开始时 {name} 差别最大（{low}–{high} %）。",
    "The percentage shows how much the curves differ. Check the intensities to see which is stronger.":
        "百分比只表示差异大小。要判断哪组更强，请对照原始强度。",
    "Compare Sputter Results…": "比较溅射结果…",
    "How different (percent of intensity, shape):": "差别有多大（强度的百分比，形状）：",
    "At the end": "结束时",
    "At the start": "开始时",
    "Compare the series where they ended (the last frames) or where they began": "比较各序列结束时（最后几帧）或开始时的状态",
    "frame {n}": "第 {n} 帧",
    "frames {first}–{last}": "第 {first}–{last} 帧",
    "shape": "形状",
    "{rows} frames × {points} points. Click or drag the horizontal band to pick a frame, drag the vertical band (and its edges) to pick a q window; Open shows the frame in Analyze.":
        "{rows} 帧 × {points} 个点。点击或拖动水平带选择一帧，拖动竖直带（及其边缘）选择 q 窗口；“打开”在分析页显示这一帧。",
    # -- 2026-10-05 polish ------------------------------------------------------------------------
    "No clear groups. Check pairwise differences between end states.":
        "没有明显分组。请查看各组终态之间的差异。",
    "Group {n}: {names}": "第 {n} 组：{names}",
    "{a} and {b}: end states {end} % apart ({start} % at the start).":
        "{a} 和 {b}：终态相差 {end} %（开始时相差 {start} %）。",
    "At the start, every two series are {value} % apart.": "开始时，任意两个序列都相差 {value} %。",
    "The end states of every two series are {value} % apart.": "任意两个序列的终态都相差 {value} %。",
    "At the start, {name} differs most ({value} %).": "开始时 {name} 差别最大（{value} %）。",
    "{name} differs most from the others (end states {value} % apart).": "{name} 与其他序列差别最大（终态相差 {value} %）。",
    "could not write {path}": "无法写入 {path}",
    "No clear groups": "没有明显分组",
    "Select a series to remove": "请先选中要移除的序列",
    "{n} series compared. No clear groups.": "已比较 {n} 个序列，没有明显分组。",
    "The range of {label} compared; leave out a noisy edge or a detector artefact": "比较的 {label} 范围；可去掉噪声大的边缘或探测器伪影",
    "How different (percent of intensity, shape and level):": "差别有多大（强度的百分比，形状和整体强度）：",
    "{n} series compared: {k} groups.": "已比较 {n} 个序列：分成 {k} 组。",
    "{axis} range": "{axis} 范围",
    "{n} groups": "{n} 组",
    "{name} is already in Compare.": "{name} 已经在比较中。",
    "Nothing to compare yet": "还没有可比较的内容",
    "Add the Series map of a sample from Analyze (Series ▸ Send to Compare), a folder of curve files or chosen curve files. Two or more series are compared with each other; one alone is described.":
        "从分析页添加一个样品的序列热图（序列 ▸ 发送到比较），或一个曲线文件夹、若干选中的曲线文件。两个或更多序列相互比较；只有一个时给出它的描述。",
    "differs from the frames before and after it ({times}× their step), most near {axis} {q}":
        "与前后的帧都不同（是它们帧间变化的 {times} 倍），在 {axis} {q} 附近最明显",
    "differs only near {axis} {q}: probably the detector, not the sample": "只在 {axis} {q} 附近不同：多半是探测器，不是样品",
    "grows most at {axis} {list}": "增长最多的 {axis}：{list}",
    "falls most at {axis} {list}": "减少最多的 {axis}：{list}",
    # -- review round (2026-10-06) -------------------------------------------------------------------
    "Could not compare these series": "无法比较这些序列",
    "Remove the series that does not fit (Series step) or widen the range (Whole Range, Compare step): the series are compared again by themselves.":
        "移除不匹配的序列（序列步骤），或放宽范围（比较步骤中的“全部范围”）：之后会自动重新比较。",
    "The comparison appears here when it is ready.": "比较完成后，结果会显示在这里。",
    "Could not compare": "无法比较",
    "The series changed: save when they are compared again.": "序列已改变：请在重新比较完成后再保存。",
    "{name} is already a series: this one is {unique}.": "已有名为 {name} 的序列：这个序列改名为 {unique}。",
    # -- cross-area fixes (2026-10-06) -------------------------------------------------------------
    "At least 5 frames are needed to find stages.": "至少需要 5 帧才能寻找阶段。",
    "At least 5 frames besides the odd ones are needed to find stages.": "除异常帧外，至少需要 5 帧才能寻找阶段。",
    "The series share no common q range.": "这些序列没有共同的 q 范围。",
    # -- second wave (2026-10-06) ------------------------------------------------------------------
    "A second main change is needed to draw the paths.": "需要第二个主要变化才能画出路径。",
    "How far each series has changed, frame by frame, along the chosen main change; × marks an odd frame (left out of "
    "the comparison) in the colour of its series; a dashed level is a sample (one curve)":
        "每个序列沿所选主要变化逐帧变化了多少；× 标出异常帧（不参与比较），颜色与其序列相同；虚线水平线是一个样品（一条曲线）",
    "Each series through the first two main changes: ○ its first kept frame, ■ its last; odd frames are left out; "
    "◆ a sample (one curve)":
        "每个序列在前两个主要变化上的路径：○ 为第一个保留的帧，■ 为最后一个；异常帧不计入；◆ 为一个样品（一条曲线）",
    "Removed {n} series.": "已移除 {n} 个序列。",
    "{n} series put back.": "已恢复 {n} 个序列。",
    "Not added: {names}. Compare takes a folder or curve files ({suffixes}).":
        "未添加：{names}。比较页只接受文件夹或曲线文件（{suffixes}）。",
    "A series needs at least two curve files.": "一个序列至少需要两个曲线文件。",
    "Fewer than two curves could be read: {files}": "能读取的曲线不足两条：{files}",
    "The files have different x axes: {axes}": "这些文件的横轴不同：{axes}",
    "Fewer than two curve files ({suffixes}) in {folder}.": "{folder} 中的曲线文件（{suffixes}）不足两个。",
    "Add a series first.": "请先添加一个序列。",
    "no finite positive intensity in the compared range": "比较范围内没有有限的正强度值",
    "{percent} % of the series' median intensity: probably no beam (shutter closed or beam lost)":
        "只有整个序列强度中位数的 {percent} %：很可能没有光束（快门关闭或束流中断）",
    "{percent} % of the intensity of the frames beside it, with their shape: a shorter exposure, an attenuator or a drop of the beam; check the frame's exposure time and the beam monitor":
        "强度只有两侧帧的 {percent} %，形状与它们相同：曝光更短、加了衰减片或光束下降；请核对这一帧的曝光时间和光束监测器",
    "{percent} % of the intensity of the frames beside it, with their shape: a longer exposure, an attenuator taken out or a stronger beam; check the frame's exposure time and the beam monitor":
        "强度是两侧帧的 {percent} %，形状与它们相同：曝光更长、取下了衰减片或光束更强；请核对这一帧的曝光时间和光束监测器",
    "{name} has no data with positive intensity in this range. Widen it or check the missing channels.":
        "{name} 在此范围内没有有效的正强度数据。请扩大范围或检查缺失通道。",
    "{n} points left out, where the series do not all have data ({where}): a peak there is not compared.":
        "有 {n} 个点被排除，那里并非所有序列都有数据（{where}）：那里的峰不参与比较。",
    "{name} has no data.": "{name} 没有数据。",
    "The series have different x axes: {axes}": "这些序列的横轴不同：{axes}",
    "fewer than three points of two numbers": "两列数值的点不足三个",
    "Fewer than three q points have data in nearly every frame: widen the q range.": "几乎每帧都有数据的 q 点不足三个：请放宽 q 范围。",
    "At least two frames are needed.": "至少需要两帧。",
    "Add the Series map of a sample from Analyze (Series ▸ Send to Compare), a folder of curve files or chosen curve files (or drop them here). Two or more series are compared with each other; one alone is described.":
        "从分析页添加一个样品的序列热图（序列 ▸ 发送到比较），或一个曲线文件夹、若干选中的曲线文件（也可以直接拖放到这里）。两个或更多序列相互比较；只有一个时给出它的描述。",
    "In Analyze, open a sample and build its map in the Series tab, then Send to Compare; repeat for every sample. Curve files (q and I columns, e.g. a Batch Export) can be added as a folder too, or dropped on this page.":
        "在分析页打开一个样品，在序列标签页生成热图，再点“发送到比较”；每个样品重复一次。曲线文件（q、I 两列，例如批量导出的结果）也可以按文件夹添加，或直接拖放到本页。",
    # -- release 0.1.0 (2026-10-13) ----------------------------------------------------------------
    "Reading curve files: {done} of {total} …": "正在读取曲线文件：{done} / {total} …",
}

COMPARE_ZH.update({
    'The series or settings changed: save when they are compared again.': '序列或设置已改变：请等重新比较完成后再保存。',
    'Looking for curve files …': '正在查找曲线文件 …',
    'Reading curve files …': '正在读取曲线文件 …',
    'Import cancelled. Unfinished series were not added.': '已取消导入。尚未读完的序列未加入。',
    'Wait for Compare imports to finish, or cancel them, before saving the project.': '请等待比较页导入完成，或取消导入后，再保存项目。',
    "The project's Compare array file is missing.": '项目的比较数组文件缺失。',
})

__all__ = ["COMPARE_ZH"]

COMPARE_ZH.update({
    "{n} series could not be imported. First error: {error}": "有 {n} 个序列未能导入。首个错误：{error}",
})

COMPARE_ZH.update({
    "The comparison continues after the queued imports finish.": "排队的导入完成后继续比较。",
})

COMPARE_ZH.update({  # -- samples: one curve per file (compare/presentation/samples.py, series_input.py, page.py) --
    "Add curves (one per sample) or in-situ series to compare. One series alone is described; samples and series are "
    "compared with each other.":
        "添加曲线（每个样品一条）或原位序列进行比较。只有一个序列时给出它的描述；样品和序列相互比较。",
    "Add samples (a curve file each) or a series: Analyze's Series map (Analyze ▸ Series ▸ Send to Compare, once per "
    "sample), a folder of curve files (x and I columns; a folder Analyze wrote asks which kind of curve) or chosen "
    "curve files. Folders and files can also be dropped on the page: one curve file is a sample.":
        "添加样品（每个一个曲线文件）或一个序列：分析页的序列热图（分析 ▸ 序列 ▸ 发送到比较，每个样品一次）、一个曲线文件夹"
        "（x、I 两列；分析写出的文件夹会询问用哪一种曲线）或若干选中的曲线文件。文件夹和文件也可以直接拖放到本页：单个曲线文件作为一个样品。",
    "Each curve 10 times above the one before (on a linear axis: a step), so that they do not overlap; the legend "
    "gives each factor or shift. Copied and saved data keep the measured values.":
        "每条曲线比前一条高 10 倍（线性坐标下高一个台阶），使曲线互不重叠；图例标出每条的倍数或偏移量。复制和保存的数据仍是测量值。",
    "Curves Plot…": "曲线图…",
    "Compared on {axis} {low}–{high}{unit}, where every curve has data.": "比较范围：{axis} {low}–{high}{unit}，即每条曲线都有数据的范围。",
    "Only part of these curves lies in this range ({names}); the % apart describes that part only.":
        "这些曲线只有一部分落在这个范围内（{names}）；相差的百分比只描述这一部分。",
    "{name}: {share} % of its points": "{name}：{share} % 的点",
    "1 sample": "1 个样品",
    "Background subtracted for {yes} but not for {no}: the % apart includes the background.":
        "{yes} 扣除了背景，{no} 没有扣除：相差的百分比包含了背景的差别。",
    "Intensity in different units ({units}): only the shapes are compared.": "强度单位不同（{units}）：只比较形状。",
    "Measured at different incidence angles ({angles}): the depth probed and the reflected beams change with αi, so "
    "part of a difference can come from αi, not from the sample.":
        "入射角不同（{angles}）：探测的深度和反射束随 αi 变化，所以差别的一部分可能来自 αi，而不是样品。",
    "Intensity in different units ({units}): their levels cannot be compared. Compare the shape only.":
        "强度单位不同（{units}）：强度水平无法比较。请勾选“只比较形状”。",
    "{a} and {b}: {value} % apart.": "{a} 与 {b}：相差 {value} %。",
    "Every two samples are {value} % apart.": "任意两个样品都相差 {value} %。",
    "{name} differs most from the others ({value} % apart).": "{name} 与其他样品差别最大（相差 {value} %）。",
    "{name} differs most from the others ({low}–{high} % apart).": "{name} 与其他样品差别最大（相差 {low}–{high} %）。",
    "No clear groups. The table below gives how far every two samples are apart.": "没有明显分组。下表给出任意两个样品相差多少。",
    "“x % apart”: the two curves differ by about x % in intensity, on average over q (10 % apart: about 10 %). They "
    "are compared as log₁₀ I on the q range every curve covers (in shape: each curve's mean level removed); x = 100 × "
    "(10^RMS − 1), with RMS the root mean square of their difference. A noisy tail or the edge of the beam stop "
    "raises it: narrow the range (Compare step) to the part that matters.":
        "“相差 x %”：两条曲线的强度在 q 上平均相差约 x %（相差 10 % 即约 10 %）。比较的是所有曲线共同覆盖的 q 范围内的 log₁₀ I"
        "（按形状比较时去掉每条曲线的平均水平）；x = 100 × (10^RMS − 1)，RMS 是两条曲线之差的均方根。噪声大的尾部或束流挡块的边缘"
        "会使它变大：把范围（比较步骤）缩小到关心的部分。",
    "One curve": "一条曲线",
    "Add another sample or a series to compare this curve with.": "再添加一个样品或一个序列，与这条曲线比较。",
    "Added {name}: one curve.": "已添加 {name}：一条曲线。",
    "{n} samples compared: {k} groups.": "已比较 {n} 个样品：分成 {k} 组。",
    "{n} samples compared.": "已比较 {n} 个样品。",
    "{n} samples compared. No clear groups.": "已比较 {n} 个样品，没有明显分组。",
    "{value} % apart": "相差 {value} %",
    "{n} samples": "{n} 个样品",
    "Add another sample": "再添加一个样品",
    "Curve Files, One per Sample": "曲线文件（每个样品一个）",
    "Could not read the curve of {files}": "无法读取曲线：{files}",
    "One stage: a steady change, without a jump, a delayed start or a change of pace by 1.5 times or more.":
        "一个阶段：稳定的变化，没有突变、延迟开始，速率也没有改变 1.5 倍或更多。",
    "Near frame {frames} the curves bend in log I, but the intensity where they vary most keeps one steady rate "
    "there: no new stage.":
        "第 {frames} 帧附近曲线在 log I 中有弯折，但曲线变化最大处的强度在那里保持同一个稳定的速率：不算新的阶段。",
    "Half of the change by frame {half}; still changing at the last frame (not levelled off).":
        "到第 {half} 帧完成一半的变化；到最后一帧仍在变化（尚未趋于平稳）。",
    "not yet": "尚未",
    "Still changing at the last frame: the change has not levelled off.": "到最后一帧仍在变化：变化尚未趋于平稳。",
})
