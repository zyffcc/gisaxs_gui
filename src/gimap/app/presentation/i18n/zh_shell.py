"""Chinese for the application shell and the shared components (Start page, sidebar, menus, Settings, toasts, plots, steps)."""

SHELL_ZH = {
    "Contents": "目录",
    "Overview": "概览",
    "Documentation": "帮助文档",
    "Document navigation": "文档导航",
    "Skip to content": "跳到正文",
    "Search this document": "搜索本篇文档",
    "Search headings and text…": "搜索标题和正文…",
    "Search headings and text. Esc clears the search.": "搜索标题和正文，按 Esc 清空搜索。",
    "{count} matching sections": "找到 {count} 个相关章节",
    "Search results": "搜索结果",
    "Back to top": "回到顶部",
    " (folder)": "（文件夹）",
    " (project)": "（项目）",
    "Expand &Sidebar": "展开侧栏(&S)",
    "1D &Predict — Fit Many Curves…": "一维预测——拟合多条曲线(&P)…",
    "About {name}": "关于 {name}",
    "{name} v{version} (Pre-release)": "{name} v{version}（预发布版）",
    "Desktop analysis of GISAXS / GIWAXS data: detector geometry, cuts, fitting and machine-learning assisted workflows.":
        "GISAXS / GIWAXS 数据的桌面分析：探测器几何、切线、拟合，以及机器学习辅助的流程。",
    "User Manual": "用户手册",
    "The user manual was not found:\n{path}": "找不到用户手册：\n{path}",
    "Expand sidebar": "展开侧栏",
    "Collapse sidebar": "收起侧栏",
    "Open data and choose what you want to know": "打开数据，选择你想知道什么",
    "GISAXS and GIWAXS step by step: data, geometry, mask, cuts, results, export":
        "GISAXS 与 GIWAXS 逐步分析：数据、几何、掩膜、切线、结果、导出",
    "Fit 1D curves with particle models: one curve or an in-situ series": "用颗粒模型拟合一维曲线：单条曲线或原位序列",
    "Simulate training sets": "模拟训练集",
    "Start\nOpen data and choose what you want to know": "开始\n打开数据，选择你想知道什么",
    "Analyze\nGISAXS and GIWAXS step by step: data, geometry, mask, cuts, results, export":
        "分析\nGISAXS 与 GIWAXS 逐步分析：数据、几何、掩膜、切线、结果、导出",
    "Fitting\nFit 1D curves with particle models: one curve or an in-situ series": "拟合\n用颗粒模型拟合一维曲线：单条曲线或原位序列",
    "Compare\nRuns or samples side by side: odd frames, stages, how fast each changed, which are alike":
        "比较\n把多次测量或多个样品放在一起：异常帧、阶段、各自变化多快、哪些相似",
    "Sputter\nIn-situ sputter series: grain size, height and spacing over time, fitted window by window":
        "溅射\n原位溅射序列：逐时间窗拟合的晶粒尺寸、高度和间距随时间的变化",
    "Trainset Build\nSimulate training sets": "训练集构建\n模拟训练集",
    "Opened the project {name}": "已打开项目 {name}",
    "Saved the project {name}": "已保存项目 {name}",
    "Analyze mode: {mode} — choose Auto in the bar above to let GIMaP decide":
        "分析模式：{mode}——在上方栏中选择“自动”，让 GIMaP 自行判断",
    "AI analysis": "AI 分析",
    "Quit GIMaP": "退出 GIMaP",
    "Still running: {jobs}. Stop them and quit?": "仍在运行：{jobs}。停止它们并退出？",
    "(not saved: in-memory session)": "（未保存：仅在内存中的会话）",
    "Imported once from the previous version: {files}": "已从旧版本导入一次：{files}",
    "Reset All Settings": "重置所有设置",
    "Reset every setting and preference to its default?\n\nInstrument profiles are kept. Restart GIMaP afterwards so every workspace reloads the defaults.":
        "把所有设置和偏好重置为默认值？\n\n仪器配置会保留。之后请重启 GIMaP，让每个工作区重新载入默认值。",
    "Reset All Settings…": "重置所有设置…",
    "User data folder": "用户数据文件夹",
    "The language of the interface. Values, units and file names are never translated; a few texts written while you work stay in English.":
        "界面语言。数值、单位和文件名从不翻译；工作时生成的少数文字仍为英文。",
    "The interface follows the display scaling of the operating system (for example 125 % or 150 % in Windows), so it looks the same on every monitor. Use the font size for larger or smaller text; Ctrl + / Ctrl − / Ctrl 0 do the same from anywhere.":
        "界面跟随操作系统的显示缩放（例如 Windows 中的 125 % 或 150 %），因此在每台显示器上看起来都一样。要放大或缩小文字请用字号；在任何地方按 Ctrl + / Ctrl − / Ctrl 0 效果相同。",
    "Off (recommended): every new frame keeps the beam centre of the instrument profile — the one you calibrated — even if the CBF (Beam_xy), EDF (Center_1/2) or NeXus header says otherwise; many beamlines never update the header. On: a centre found in the header replaces the profile centre for that file (EDF writers differ in where Center_2 counts from: check the beam-centre mark on the image). Either way the centre can be changed in Analyze at any time.":
        "关闭（推荐）：每个新帧都保留仪器配置中的光束中心——也就是你标定的那个——即使 CBF（Beam_xy）、EDF（Center_1/2）或 NeXus 文件头写的不同；很多光束线从不更新文件头。打开：文件头中找到的中心替换该文件的配置中心（不同程序写的 EDF 中 Center_2 的起点不同：请看图上的光束中心标记核对）。无论哪种，都可以随时在分析中修改中心。",
    "Which half of the horizontal cut Fit… sends. The default keeps both halves as |qy| in two colours so asymmetry stays visible.":
        "Fit… 发送水平切线的哪一半。默认把两半都画在 |qy| 上、用两种颜色，这样不对称仍然可见。",
    "settings.json (all settings and preferences), instrument_profiles.json, session.json and model_parameters.json live here, outside the program folder, so updates never overwrite them. Set the GIMAP_HOME environment variable to use another folder.":
        "settings.json（所有设置和偏好）、instrument_profiles.json、session.json 和 model_parameters.json 都存放在这里，位于程序文件夹之外，因此更新不会覆盖它们。设置环境变量 GIMAP_HOME 可使用其他文件夹。",
    "Assistant": "AI 助手",
    "The AI runs the Analyze tools on the open GIWAXS frame and reports what it finds.":
        "AI 在打开的 GIWAXS 帧上运行分析工具，并报告它的发现。",
    "every": "每",
    "last": "最后",
    "frames": "帧",
    "from profile": "来自配置",
    "Optional": "可选",
    "off": "关",
    "auto": "自动",
    "any": "不限",
    "automatic": "自动",
    "1 frame (no sum)": "1 帧（不求和）",
    "Queued": "排队中",
    "Running": "运行中",
    "Paused": "已暂停",
    "Succeeded": "已完成",
    "Cancelled": "已取消",
    "Timed out": "超时",
    "Copy Image": "复制图片",
    "Copy Data": "复制数据",
    "Halves of the curve and log axes": "曲线的两半与对数坐标轴",
    # -- review round (2026-10-06) -------------------------------------------------------------------
    "Series map": "序列热图",
    "Trainset generation started...": "训练集生成已开始…",
    "Trainset generation completed!": "训练集生成完成！",
    "Automatic TrainSet memory enabled": "已开启训练集设置自动记忆",
    "Automatic TrainSet memory disabled · later edits will not replace the remembered settings":
        "已关闭训练集设置自动记忆 · 之后的修改不会替换已记住的设置",
    "TrainSet settings remembered automatically": "训练集设置已自动记住",
    "Draw the rectangular ROI on the detector image": "在探测器图像上画出矩形 ROI",
    "Click the direct-beam position on the full detector": "在整个探测器图像上点击直射束位置",
    "Select one or more mask rows to remove": "选择要删除的一行或多行掩膜",
    "Removed selected mask regions": "已删除选中的掩膜区域",
    "Generated a fresh unseeded random-mask example": "已生成一个新的随机掩膜示例（无固定种子）",
    "Reproducible local/HPC job package prepared": "可复现的本地/HPC 任务包已准备好",
    "Trainset workspace ready · remembered settings restored automatically": "训练集工作区已就绪 · 已自动还原记住的设置",
    "Trainset workspace ready · automatic memory is off": "训练集工作区已就绪 · 自动记忆已关闭",
    "A simulated comparison is already running": "已有一个模拟对比在运行",
    "BornAgain simulation impact preview generated": "已生成 BornAgain 模拟影响预览",
    "TrainSet settings reset to built-in defaults": "训练集设置已恢复为内置默认值",
    "Could not remember TrainSet settings: {error}": "无法记住训练集设置：{error}",
    "Loaded reference scattering file: {name}": "已载入参考散射文件：{name}",
    "Draw a {mode} fixed mask in ROI coordinates": "在 ROI 坐标中画一个 {mode} 固定掩膜",
    "Beam center selected at x={x:.1f}, y={y:.1f} px": "已选光束中心：x={x:.1f}，y={y:.1f} px",
    "Submitted Maxwell jobs: {jobs}": "已提交 Maxwell 任务：{jobs}",
    "Saved trainset project: {path}": "已保存训练集项目：{path}",
    "Loaded trainset project: {path}": "已载入训练集项目：{path}",
    "Batch results are ready in the workspace": "批量结果已在工作区中就绪",
    "Both halves on |x|, the negative one dashed in a second shade: are they the same?":
        "两侧都画在 |x| 上，负半轴为另一深浅的虚线：两侧是否一致？",
    "Geometry Calibration": "几何标定",
    "Format Converter": "格式转换",
    "XRR Series Extractor": "XRR 序列提取",
    "Cut {source}": "切线 {source}",
    "Both halves on |qy|, the negative one dashed in a second shade (display only)": "两侧都画在 |qy| 上，负半边为另一深浅的虚线（仅显示）",
    # -- tables: copy rows (components/table_copy.py) ------------------------------------------------
    "Copy Rows": "复制所选行",
    "Copy Table": "复制整个表格",
    "Copy the selected rows with the column names (tab-separated)": "复制所选行及列名（制表符分隔）",
    "Copy every row with the column names (tab-separated)": "复制所有行及列名（制表符分隔）",
    # -- cross-area fixes (2026-10-06) -------------------------------------------------------------
    "{name} could not be opened: {error}": "无法打开 {name}：{error}",
    "The project could not be saved: {error}": "无法保存项目：{error}",
    # -- second wave (2026-10-06) ------------------------------------------------------------------
    "&Language": "语言(&L)",
    "Font Si&ze": "字号(&Z)",
    "&Load…": "载入(&L)…",
    "Loaded {name}": "已载入 {name}",
    "Some workspaces could not start: {error}": "部分工作区无法启动：{error}",
    "Fitting is still starting; try again in a moment.": "拟合还在启动；请稍后再试。",
    # What the start found in the user data folder (app/bootstrap.py)
    "GIMaP cannot write to its user data folder ({folder}). Changes to settings, instrument profiles and the session "
    "are not saved.":
        "GIMaP 无法写入用户数据文件夹（{folder}）。对设置、仪器配置和会话的修改不会保存。",
    "settings.json was saved by a newer GIMaP. This version starts with its default settings, leaves that file as it "
    "is and does not save settings changed now.":
        "settings.json 由更新版本的 GIMaP 保存。本版本以默认设置启动，不改动那个文件，现在修改的设置也不会保存。",
    "The instrument profiles were saved by a newer GIMaP. This version neither reads nor changes them; profiles made "
    "now are not saved.":
        "仪器配置由更新版本的 GIMaP 保存。本版本既不读取也不改动它们；现在新建的配置不会保存。",
    "The instrument profiles could not be read and were kept as {kept} in the user data folder. GIMaP started without "
    "saved profiles: check the geometry before analysis.":
        "仪器配置无法读取，已在用户数据文件夹中另存为 {kept}。GIMaP 在没有已存配置的情况下启动：分析前请核对几何。",
    "The instrument profiles could not be opened ({reason}). GIMaP started without them and leaves the file as it is; "
    "profiles made now are not saved. Check the geometry before analysis.":
        "无法打开仪器配置（{reason}）。GIMaP 在没有这些配置的情况下启动，不改动该文件；现在新建的配置不会保存。分析前请核对几何。",
    "The instrument profiles could not be read. GIMaP started without them and leaves the file as it is; profiles "
    "made now are not saved. Check the geometry before analysis.":
        "仪器配置无法读取。GIMaP 在没有这些配置的情况下启动，不改动该文件；现在新建的配置不会保存。分析前请核对几何。",
    "The last session could not be read and was kept as {kept}. GIMaP started with a new session.":
        "上次的会话无法读取，已另存为 {kept}。GIMaP 以新会话启动。",
    "The last session could not be opened ({reason}). GIMaP started with a new session.":
        "无法打开上次的会话（{reason}）。GIMaP 以新会话启动。",
    "Could not read settings.json. Defaults are in use. Check the user data folder and verify geometry before analysis.":
        "无法读取 settings.json，当前使用默认设置。请检查用户数据文件夹，并在分析前核对几何。",
    "{name} appears incomplete. Try a backup or open the original frames and calibration. "
    "Save the rebuilt project under a new name.":
        "{name} 可能不完整。请尝试打开备份，或用原始帧和标定文件重新开始。请换个名称保存重建的项目。",
    "Using the project's geometry “{name}”. It will not be matched automatically to other frames.":
        "已采用项目保存的几何“{name}”。其他帧不会自动匹配到此配置。",
    "Using project geometry “{copy}”. The different local profile “{name}” is unchanged.":
        "已采用项目保存的几何“{copy}”。本机同名配置“{name}”的内容不同，已保留原样。",
    "not a GIMaP project": "不是 GIMaP 项目",
    "made by a newer GIMaP": "由更新版本的 GIMaP 创建",
    "JSON Files (*.json);;All Files (*)": "JSON 文件 (*.json);;所有文件 (*)",
    "GIMaP project (*.gimap);;All files (*)": "GIMaP 项目 (*.gimap);;所有文件 (*)",
    "Opened the project {name}.": "已打开项目 {name}。",
    "&Close Project": "关闭项目(&C)",
    "Close Project": "关闭项目",
    "Close the frames, curves, series and comparisons: every page as it starts (unsaved work is asked about)":
        "关闭帧、曲线、序列和比较：每个页面回到刚启动时的样子（未保存的工作会先询问）",
    "Stop {jobs} first, then close the project.": "请先停止{jobs}，再关闭项目。",
    "Closed the project. Open frames, a curve or a project to start again.": "已关闭项目。打开帧、曲线或项目即可重新开始。",
    "Opened the project {name}: {notes}": "已打开项目 {name}：{notes}",
    "&Yes": "是(&Y)",
    "&No": "否(&N)",
    "Which half of the horizontal cut Analyze ▸ Send to Fitting passes on. The default keeps both halves as |qy| in two colours, so an asymmetry stays visible.":
        "“分析 ▸ 发送到拟合”传递水平切线的哪一半。默认把两半都画在 |qy| 上、用两种颜色，这样不对称仍然可见。",
    # -- release 0.1.0 (2026-10-12) ----------------------------------------------------------------
    "The AI runs the Analyze tools on the open frame (GIWAXS or GISAXS) and reports what it finds.":
        "AI 在打开的帧（GIWAXS 或 GISAXS）上运行分析工具，并报告它的发现。",
    # -- release 0.1.0 (2026-10-13) ----------------------------------------------------------------
    "OK": "确定",
    "&OK": "确定(&O)",
    "&Undo": "撤销(&U)",
    "&Redo": "重做(&R)",
    "Cu&t": "剪切(&T)",
    "&Copy": "复制(&C)",
    "&Paste": "粘贴(&P)",
    "Select All": "全选(&A)",
    "&Select All": "全选(&S)",
    "&Step up": "增大一步",
    "Step &down": "减小一步",
    "Show or hide this section": "显示或隐藏这一部分",
    "Opened the project {name}. {file} is no longer there.": "已打开项目 {name}。{file} 已经不在原处。",
    "Opened the project {name}. {count} files or folders it names are no longer there: {names}":
        "已打开项目 {name}。其中记录的 {count} 个文件或文件夹已经不在原处：{names}",
    "{names} and {n} more": "{names}，另有 {n} 个",
    "{notes} … and {n} more": "{notes}……另有 {n} 条",
    "Details…": "详情…",
    "No longer there ({count}):": "已经不在原处（{count} 个）：",
    "What the pages could not restore:": "各页面未能恢复的内容：",
    "No such file or directory": "没有这个文件或文件夹",
    "Permission denied": "没有访问权限",
    "Fitting reads .dat, .txt and .csv curves (q, I, σ) and NXcanSAS .h5 files. For a cut from Analyze, use Send to "
    "Fitting or open its _fit_input.dat file.":
        "拟合读取 .dat、.txt 和 .csv 曲线（q、I、σ）以及 NXcanSAS .h5 文件。来自分析的切线，请用“发送到拟合”，或打开它的 "
        "_fit_input.dat 文件。",
}

__all__ = ["SHELL_ZH"]
