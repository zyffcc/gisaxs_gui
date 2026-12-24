"""Chinese for the Series tab of Analyze: the map, its axes and views, the cut of a series, its exports."""

SERIES_MAP_ZH = {
    "The file names also give {columns}: choose it under Frame axis.": "文件名中还给出了{columns}：可在“帧轴”中选择它。",
    ("In frames {frames} no peak stands out inside the window (its largest value at an edge, or nothing above the "
     "noise): there the peak may lie outside the window, or not be there yet. A peak that moves: set the window over "
     "its whole path (Window… or drag on the map)."):
        "第 {frames} 帧的窗口内没有突出的峰（最大值在窗口边上，或没有高出噪声的值）：这些帧的峰可能在窗口之外，或者尚未出现。"
        "峰会移动时，请把窗口设在它走过的整段上（设置窗口… 或在热图上拖动）。",
    # The specular reflection in the horizontal cut of a map (application/series_drift.py)
    ("The specular reflection lies in the horizontal cut in {n} frames ({frames}, αi {alpha}°): there the peak at "
     "qy = 0 includes the reflected beam, not lateral structure, and a stage or odd frame may be the beam crossing "
     "the cut"):
        "镜面反射落在 {n} 帧的水平切线中（{frames}，αi {alpha}°）：这些帧中 qy = 0 处的峰包含反射光束，不是横向结构；"
        "那里的阶段或异常帧可能只是光束穿过切线",
    ("The specular reflection lies in the horizontal cut in frame {frames} (αi {alpha}°): there the peak at qy = 0 "
     "includes the reflected beam, not lateral structure, and an odd frame may be the beam crossing the cut"):
        "镜面反射落在第 {frames} 帧的水平切线中（αi {alpha}°）：这一帧中 qy = 0 处的峰包含反射光束，不是横向结构；"
        "它若是异常帧，可能只是光束穿过切线",
    # The frames of a part of the run handed on (bindings/series_range.py, bindings/batch_export.py)
    ("Frames {first}–{last} in view: <a href=\"build\">build them with every frame</a> · "
     "<a href=\"batch\">Batch Export them…</a>"):
        "视野中的第 {first}–{last} 帧：<a href=\"build\">用全部帧生成它们的热图</a> · <a href=\"batch\">批量导出它们…</a>",
    "Frames {first}–{last} of the list only. <a href=\"all\">All frames</a>":
        "只用列表中的第 {first}–{last} 帧。<a href=\"all\">全部帧</a>",
    "Frames {first} to the last of the list only. <a href=\"all\">All frames</a>":
        "只用列表中第 {first} 帧到最后一帧。<a href=\"all\">全部帧</a>",
    "Frames {first}–{last} of the list: {what}": "列表中的第 {first}–{last} 帧：{what}",
    "The frames are built first without {column}, then divided by it: the map is built twice.":
        "先不除以 {column} 处理这些帧，再除以它：热图会生成两次。",
    "Stopped: the map is not divided by {column}. Choose it again under Monitor once the frames are built.":
        "已停止：热图没有除以 {column}。这些帧处理完后，请在监视器（Monitor）中重新选择它。",
    "Saved {name} (a preview: 1 in {n} frames)": "已保存 {name}（预览：每 {n} 帧取 1 帧）",
    "Frames {first}–{last} of the list ({n} frames)": "列表中的第 {first}–{last} 帧（{n} 帧）",
    # A long run previewed first (bindings/series_preview.py)
    "Preview of a long run: 1 in {n} frames ({rows} of {total}). <a href=\"all\">Build with every frame</a>":
        "长序列的预览：每 {n} 帧取 1 帧（{total} 帧中的 {rows} 帧）。<a href=\"all\">用全部帧生成热图</a>",
    "Preview of a long run: 1 in {n} sums ({rows} of {total}). <a href=\"all\">Build with every sum</a>":
        "长序列的预览：每 {n} 组取 1 组（{total} 组中的 {rows} 组）。<a href=\"all\">用全部组生成热图</a>",
    ("Build Map first previews this long run: 1 in {n} frames ({rows} of {total}); then Build with every frame, above "
     "the map, takes them all."):
        "生成热图会先预览这个长序列：每 {n} 帧取 1 帧（{total} 帧中的 {rows} 帧）；之后点热图上方的“用全部帧生成热图”取全部帧。",
    ("Build Map first previews this long run: 1 in {n} sums ({rows} of {total}); then Build with every sum, above "
     "the map, takes them all."):
        "生成热图会先预览这个长序列：每 {n} 组取 1 组（{total} 组中的 {rows} 组）；之后点热图上方的“用全部组生成热图”取全部组。",
    ("Found on 1 in {n} frames: a brief state may show as an odd frame and a short transition may lie between the "
     "frames kept — build the range of interest with every frame before citing stage boundaries."):
        "只在每 {n} 帧中的 1 帧上寻找：短暂的状态可能显示为异常帧，短的转变可能落在保留的帧之间——引用阶段边界之前，"
        "请用全部帧生成所关心范围的热图。",
    "on 1 in {n} frames": "每 {n} 帧取 1 帧",
    ("Matched to the frames of the preview: it is matched again to every frame when they are built (Build with every "
     "frame), and a Batch Export before leaves the others out"):
        "只与预览中的帧匹配：用全部帧生成热图时会重新与每一帧匹配；在此之前的批量导出会略去其他帧",
    "Every frame is built: {column} is matched to them and the map built again.":
        "全部帧已处理：{column} 与它们匹配，热图重新生成。",
    # File-name quantities on the frame axis (bindings/series_names.py)
    "{column} · file names": "{column} · 文件名",
    "From the file names, as in {name} → {value} {unit}": "取自文件名，例如 {name} → {value} {unit}",
    "{column} from the file names: {n} of {total} frames, as in {name} → {value} {unit}":
        "{column} 取自文件名：{total} 帧中有 {n} 帧，例如 {name} → {value} {unit}",
    "Temperature (°C)": "温度 (°C)",
    "Temperature (K)": "温度 (K)",
    "Time (min)": "时间 (min)",
    "Time (h)": "时间 (h)",
    "Potential (V)": "电位 (V)",
    "Potential (mV)": "电位 (mV)",
    "Pressure (mbar)": "压强 (mbar)",
    "Pressure (bar)": "压强 (bar)",
    "Position (mm)": "位置 (mm)",
    "Position (µm)": "位置 (µm)",
    "Thickness (nm)": "厚度 (nm)",
    "Relative humidity (%)": "相对湿度 (%)",
    "Energy (keV)": "能量 (keV)",
    "Energy (eV)": "能量 (eV)",
    "These frames are at {n} incidence angles ({low}–{high}°).": "这些帧分属 {n} 个入射角（{low}–{high}°）。",
    "A / B is not the ratio of the amounts of two phases: each peak's area also carries its structure factor, "
    "multiplicity, texture and absorption. Follow how the ratio changes from frame to frame.":
        "A / B 不是两个物相含量之比：每个峰面积还包含各自的结构因子、多重度、织构和吸收。请看这个比值逐帧如何变化。",
    "Solid angle and polarisation are not corrected in these curves (Mask & corrections): they could change the "
    "ratio itself by up to {change}, but not how it changes from frame to frame.":
        "这些曲线未做立体角和偏振校正（掩膜与校正）：它们最多会使比值本身改变 {change}，但不改变比值随帧的变化。",
    "The solid angle is not corrected in these curves (Mask & corrections): it could change the ratio itself by "
    "up to {change}, but not how it changes from frame to frame.":
        "这些曲线未做立体角校正（掩膜与校正）：它最多会使比值本身改变 {change}，但不改变比值随帧的变化。",
    "Polarisation is not corrected in these curves (Mask & corrections): it could change the ratio itself by up "
    "to {change}, but not how it changes from frame to frame.":
        "这些曲线未做偏振校正（掩膜与校正）：它最多会使比值本身改变 {change}，但不改变比值随帧的变化。",
    "Against αi, Ratio of two peak areas (A / B) under the map tells which peak lies nearer the surface.":
        "按 αi 作图后，在热图下方选“两个峰面积之比 (A / B)”，可以看出哪个峰更靠近表面。",
    "Plot against αi": "按 αi 作图",
    "Remove frame": "移除所选帧",
    "Remove the selected frame from this list. The file stays on disk.": "只从列表移除所选帧，保留原文件。",
    "Sum 1 frame": "求和 1 帧",
    "Keep all": "不抽样",
    "Keep 1 in": "抽样 1/",
    "Sample after summing. Keep 1 in 2 takes groups 1, 3, 5… Set 1 to keep all groups.":
        "先求和再抽样。抽样 1/2 保留第 1、3、5…组，设为 1 保留全部。",
    "Add consecutive frames before sampling. This also sets Sum in Data and Batch Export.":
        "先将相邻帧相加，再抽样。与数据和批量导出的求和设置同步。",
    "Next map keeps {count} of {total} sums. Set 1 to keep all groups.":
        "下次生成热图只保留 {total} 组求和中的 {count} 组。抽样设为 1 可保留全部。",
    "Next map keeps {count} of {total} frames, without summing.":
        "下次生成热图只从 {total} 帧中抽取 {count} 帧，不求和。",
    "A map needs at least two rows.": "热图至少需要两行。",
    "File removed. Build Map again to regroup the remaining frames.": "已移除文件。请重新生成热图，按剩余帧重新分组。",
    "Range of {axis}: {low} – {high}": "{axis} 范围为 {low} 至 {high}",
    "Window…": "设置窗口…",
    "Peak window": "峰窗口",
    "Lower edge": "下界",
    "Upper edge": "上界",
    "Set both edges of the window for all frames (the cyan band on the map)": "为所有帧设置同一窗口的上下界（热图上的青色带）",
    "Window of the mean intensity": "平均强度的窗口",
    "Use the same window for every frame: the trace is the mean intensity inside it.":
        "所有帧共用一个窗口：曲线是窗口内的平均强度。",
    "Log axes and trace exports": "对数坐标与轨迹导出",
    "Use the same window for every frame. Include one peak and background on both sides. "
    "The straight background joins the two edge averages. Edges on a peak can reduce its measured height.":
        "所有帧共用一个窗口。请包含一个峰和两侧的背景。用两端均值连成的直线扣背景，边界落在峰上会低估峰高。",
    "Straight background through the mean of {n} usable points at each end. "
    "Edges on a peak can reduce its measured height.":
        "两端各取 {n} 个有效点的均值，连成直线扣背景。边界落在峰上会低估峰高。",
    "Enter two numbers with the lower edge first.": "请输入两个数，下界须小于上界。",
    "The upper edge ({high}) must be above the lower edge ({low}). OK takes the window once it is.":
        "上界（{high}）须大于下界（{low}）。改好后按确定即采用该窗口。",
    "{n} grid points. Each frame needs at least one usable point.": "窗口内有 {n} 个网格点，每帧至少需要 1 个有效点。",
    "{n} grid points. Each frame needs at least {minimum} usable points.":
        "窗口内有 {n} 个网格点，每帧至少需要 {minimum} 个有效点。",
    "The map changed. Check the peak window again.": "热图已变化，请重新核对峰窗口。",
    "No peak values. At most {n} usable points per frame. Widen the window to include at least {minimum}.":
        "每帧最多 {n} 个有效点，无法计算峰值。请点“设置窗口…”加宽到至少 {minimum} 个有效点。",
    "No peak above background in usable frames. Move the window over one peak.":
        "点数足够的帧中没有高于背景的峰。请将窗口移到一个峰上。",
    "Peak in {low}–{high} · {n}/{total} frames": "{low}–{high} 内的峰 · {n}/{total} 帧",
    "Peak in {low}–{high}, where the last frames change most · {n}/{total} frames":
        "{low}–{high} 内的峰（最后几帧变化最大处）· {n}/{total} 帧",
    "Peak in {low}–{high}, the strongest of the first frames · {n}/{total} frames":
        "{low}–{high} 内的峰（最初几帧中最强的峰）· {n}/{total} 帧",
    "The peak window is where the last frames change most. A peak that moves: set a window over its whole path "
    "(Window… or drag on the map), with one peak and background on both sides.":
        "峰窗口默认在最后几帧变化最大的地方。峰会移动时，请把窗口设在它走过的整段上（设置窗口…，或在热图上拖动），"
        "窗口里只含一个峰，两侧留出背景。",
    "Fixed window · Mean I at {axis} = {centre} ± {half}": "固定窗口 · {axis} = {centre} ± {half} 内的平均强度",
    "Frame {n} in this file uses _frame{index} in exported names.": "该文件中的第 {n} 帧在导出文件名中写作 _frame{index}。",
    "Map frame {n}": "热图选中第 {n} 帧",
    "Map sum from {n} × {count}": "热图从第 {n} 帧起合计 {count} 帧",
    "No image": "无原图",
    "Image outside map": "主图不在热图中",
    "Image sum from {n} × {count}": "主图从第 {n} 帧起合计 {count} 帧",
    "Image frame {n}": "主图第 {n} 帧",
    "Show frame {n}": "显示第 {n} 帧",
    "Open selection": "打开选中项",
    "This map uses batch series corrections. Watching cannot append uncorrected frames: "
    "Build Map again or rerun Batch Export with the same corrections.":
        "此热图使用了批量序列校正。监视时不能加入未校正的帧：请重新生成热图，或用相同校正重新运行批量导出。",
    "Could not append a frame to the Series map: {error}": "无法将一帧加入序列热图：{error}",
    "Could not append {name} to the Series map: {error}": "无法将 {name} 加入序列热图：{error}",
    # -- one cut for a series (analyze/presentation/frames_model.py: ``series_cut_text``) ---------------------------
    "horizontal cut: rows {low}–{high} for every frame": "水平切线：每一帧都取第 {low}–{high} 行",
    "horizontal cut: rows {low}–{high}, at the brightest diffuse row (Yoneda band) of this frame, for every frame":
        "水平切线：每一帧都取第 {low}–{high} 行，即这一帧最亮的漫散射行（Yoneda 带）",
    "horizontal cut: rows {low}–{high}, just above the sample horizon (no Yoneda band found), for every frame":
        "水平切线：每一帧都取第 {low}–{high} 行，紧贴样品水平线上方（没有找到 Yoneda 带）",
    "horizontal cut: rows {low}–{high}, at the brightest diffuse row of this frame (above any critical angle: not a "
    "Yoneda band; check αi and the beam centre), for every frame":
        "水平切线：每一帧都取第 {low}–{high} 行，即这一帧最亮的漫散射行（高于任何材料的临界角：不是 Yoneda 带；"
        "请核对 αi 和光束中心）",
    "horizontal cut: found again in each frame": "水平切线：在每一帧里重新找",
    "I(χ) ring: q {low}–{high} Å⁻¹ for every frame": "I(χ) 的环：每一帧都取 q {low}–{high} Å⁻¹",
    "I(χ) ring: the strongest ring of each frame": "I(χ) 的环：每一帧各取自己最强的环",
    "cuts as set by you, the same for every frame": "切线按你设定的位置，每一帧相同",
    "Cut of the series — {cut}.": "序列的切线——{cut}。",
    "Find the cut again in every frame": "在每一帧里重新找切线",
    "Off (the usual way): every frame of a Series map, a Batch Export and a watched folder is cut where the frame "
    "on screen is — the Yoneda rows of a GISAXS frame, the ring of I(χ) of a GIWAXS frame — so a row differs from "
    "the next by the sample, not by where it was cut. On: the cut is found in each frame anew.":
        "不勾选（通常的做法）：序列热图、批量导出和监视文件夹里的每一帧，都在当前显示这一帧的切线位置上切——"
        "GISAXS 帧的 Yoneda 行、GIWAXS 帧 I(χ) 的环——这样相邻两行的差别来自样品，而不是切的位置不同。"
        "勾选：每一帧各自重新找切线。",
    # A frame cut at the cut of the series (application/use_cases.held_cut): the Cuts step and the plot titles
    # (bindings/workspace.CUT_SOURCES, bindings/display.cut_lines).
    "Series cut (held for every frame)": "序列的切线（每一帧都用它）",
    "the cut of the series": "序列的切线",
    "cut of the series": "序列的切线",
    "Vertical cut I(qz) over columns {columns} (the cut of the series).": "垂直切线 I(qz)：第 {columns} 列（序列的切线）。",

    # -- what Build Map would stack (analyze/presentation/series_texts.py, bindings/series.py) ----------------------
    "{frames} frames in {groups} sums of {n}: Build Map stacks one curve per sum.":
        "{frames} 帧分成 {groups} 组，每组 {n} 帧求和：“生成热图”每组叠一条曲线。",
    "{frames} frames in {groups} sums of {n}: Build Map stacks one curve per sum; the last sums only {last}.":
        "{frames} 帧分成 {groups} 组，每组 {n} 帧求和：“生成热图”每组叠一条曲线；最后一组只有 {last} 帧。",
    "Sum {n} of the automatic analysis was switched off for the series (Data ▸ Sum N to sum again).":
        "自动分析设置的 {n} 帧求和已为这个序列关闭（要再求和：数据 ▸ 求和）。",
    "Frames {first} to {last} hold fewer than two frames: a series map needs at least two.":
        "第 {first} 至 {last} 帧不足两帧：序列热图至少需要两帧。",

    # -- what the map is (the line above it) ------------------------------------------------------------------------
    "{n} frames of {name}": "{name} 的 {n} 帧",
    "{n} of {listed} frames of {name}": "{name} 的 {listed} 帧中的 {n} 帧",
    "{n} new frames still to be added": "还有 {n} 帧新帧待加入",
    "detector distance aligned in every frame to the reference peak at {q} Å⁻¹ (a frame opened in Analyze has the "
    "calibration's distance)": "探测器距离已在每一帧按 {q} Å⁻¹ 处的参考峰对齐（在“分析”中打开的单帧使用标定的距离）",
    "intensity normalised to the reference peak's height": "强度已按参考峰的峰高归一化",
    "Fit Peak…": "拟合峰…",
    "The peak window is on the strongest peak of the first frames, the one Δd/d₀ refers to. Another peak: set its "
    "window (Window… or drag on the map), with one peak and background on both sides.":
        "峰窗口位于最初几帧中最强的峰上，Δd/d₀ 以它为参考。要看另一个峰：设定它的窗口（窗口…或在热图上拖动），窗口内只含一个峰、两侧都有背景。",
    "The peak in the cyan window fitted in every frame (Batch Export ▸ Fitting ▸ Peaks in a window): its position, "
    "d, Δd/d₀ and FWHM with their errors": "在每一帧拟合青色窗口中的峰（批量导出 ▸ 拟合 ▸ 窗口内的峰）：给出峰位、d、Δd/d₀ 和 FWHM 及其误差",
    "{n} rows of {name}": "{name} 的 {n} 行",
    "each row the sum of {n} frames": "每行是 {n} 帧之和",
    "each row the sum of {n} frames; the last row sums only {last} of {n} frames":
        "每行是 {n} 帧之和；最后一行只有 {n} 帧中的 {last} 帧",
    "time from the frames' time stamps": "时间取自各帧的时间戳",
    "time estimated from file modification times": "时间由文件修改时间估算",
    "time = frame × exposure": "时间 = 帧号 × 曝光时间",
    "{axis} > 0 half": "{axis} > 0 半边",
    "{axis} < 0 half": "{axis} < 0 半边",
    "both halves on |{axis}|": "两半都画在 |{axis}| 上",
    "mean of both halves": "两半取平均",
    "Built with other settings — Build Map again.": "这张热图是用另一套设置生成的——请再点“生成热图”。",
    "Built with other settings ({changes}) — Build Map again.": "这张热图是用另一套设置生成的（{changes}）——请再点“生成热图”。",
    "geometry": "几何",
    "technique": "技术",
    "incidence angle αi": "入射角 αi",
    "sample roll ψ": "样品滚转角 ψ",
    "beam centre": "光束中心",
    "Sum N": "求和 N",
    "mask": "掩膜",
    "cuts": "切线",
    "The Curve box shows another curve ({curve}) — Build Map stacks it.":
        "“曲线”框里现在是另一条曲线（{curve}）——点“生成热图”才会叠它。",

    # -- frames, sums, the frame axis -------------------------------------------------------------------------------
    "Frame {n} of {total}: {name}": "第 {n} 帧（共 {total} 帧）：{name}",
    "sum of {n}": "{n} 帧之和",
    "sum of {n} of {group}": "仅 {n} 帧之和（应为 {group} 帧）",
    "Incomplete sums": "不完整的求和",
    "Frame number": "帧号",
    "Time (s)": "时间 (s)",
    "Frame axis": "帧轴",
    "What the frame axis of the map and of the traces counts in: the number of the frame (in its file, "
    "or in the list), or the time since the first row when the frames carry one; for frames at three or "
    "more incidence angles also αi and the penetration depth Λ":
        "热图和随帧变化曲线的帧轴按什么计数：帧号（文件内的帧号，或在列表中的序号），或自第一行起的时间（帧带有时间信息时）；"
        "帧来自三个或更多入射角时，还可以按 αi 和穿透深度 Λ",
    "Frame order only · time intervals unknown": "仅按帧号排列 · 时间间隔未知",
    "No reliable time intervals. Use frame numbers and check the acquisition log before calculating rates.":
        "时间间隔无法核实，已采用帧号。计算速率前请核对采集日志。",
    "Estimated from file modification times. Check the original times before calculating rates.":
        "时间由文件修改时间估算。计算速率前请核对原始采集时间。",
    "Some frames share a timestamp. Their individual time intervals are unknown.":
        "多帧共用时间戳，无法确定这些帧之间的时间间隔。",
    "The frames of this map carry no time (no time stamp per frame, no exposure time of one file).":
        "这张热图的帧没有时间信息（没有逐帧的时间戳，也不是同一文件里带曝光时间的帧）。",

    # -- the halves of a signed cut (views/series_view.py) ----------------------------------------------------------
    "The halves of the signed cut this map stacks: ± both as measured, + or − one half, |x| both on |x|, or "
    "their mean. The stages, the traces and the exports follow it.":
        "这张热图叠的是带正负号切线的哪一半：± 两半按测量的原样，+ 或 − 只取一半，|x| 两半都画在 |x| 上，"
        "或取两半的平均。阶段、随帧变化的曲线和导出都随之改变。",
    "Both halves, on the signed axis (as measured)": "两半都显示，横轴带正负号（按测量的原样）",
    "Only the half with x > 0": "只取 x > 0 的一半",
    "Only the half with x < 0, on |x|": "只取 x < 0 的一半，画在 |x| 上",
    "Both halves on |x|: every measured point of the two": "两半都画在 |x| 上：两半的每个测量点都保留",
    "The mean of both halves on |x|; where one half has no points (a detector gap), the other half alone":
        "两半在 |x| 上取平均；某一半没有数据点的地方（探测器缝隙），只用另一半",

    # -- the options, folded under the plots ------------------------------------------------------------------------
    "Options: frames, cut, axes": "选项：帧、切线、坐标轴",
    "Which frames Build Map takes and where they are cut; what the frame axis counts in; what the stages "
    "compare. The cut holds for a Batch Export and a watched folder too.":
        "“生成热图”取哪些帧、在哪里切；帧轴按什么计数；阶段比较什么范围。切线的选择同样用于批量导出和监视文件夹。",
    "the last": "最后一帧",
    "The first frame of the list a map takes (the frames before it are left out)": "热图从列表的第几帧开始（它之前的帧不取）",
    "The last frame a map takes; at its least value: the last frame listed": "热图取到第几帧；取最小值时：到列表的最后一帧",
    "Stages compare": "阶段比较",
    "The whole x axis": "整个 x 轴",
    "The x range shown in the map": "热图当前显示的 x 范围",
    "What the stages and odd frames are found in: every x of the map, or only the x range the map shows "
    "(zoom the map: the stages follow)":
        "在什么范围内寻找阶段和异常帧：热图的全部 x，或只是热图当前显示的 x 范围（缩放热图，阶段随之更新）",
    "Show the picked frame's image": "同时显示所选帧的图像",
    "Picking a row of the map also shows that frame in Analyze (its image and curves); a large frame takes "
    "a moment to read. Otherwise use the button above the map.":
        "在热图上选中一行时，也在分析页显示这一帧（图像和曲线）；大的帧需要一点时间读取。未勾选时，用热图上方的按钮显示原图。",
    "Wide": "加宽",
    "More room for this tab: the image beside it shrinks to its least width, so the map and both plots can "
    "be seen together. Click again for the image.":
        "给这一页更多空间：旁边的图像缩到最小宽度，热图和两张曲线图可以同时看到。再点一次恢复图像。",

    # -- stages of a short map --------------------------------------------------------------------------------------
    "Stages need {n} frames or more (this map has {rows}).": "寻找阶段至少需要 {n} 帧（这张热图只有 {rows} 帧）。",
    "Stages are found in a map of {n} frames or more (this map has {rows}).":
        "至少 {n} 帧的热图才会寻找阶段（这张热图只有 {rows} 帧）。",
    "Change along the series: needs a map of five frames or more": "沿序列的变化：需要至少五帧的热图",

    # -- after the review: rows that are sums, a frame range, the time of a file, an empty window --------------------
    "{rows} rows (sums of {n} frames) × {points} points. Click or drag the horizontal band to pick a row, drag "
    "the vertical band (and its edges) to pick a {axis} window; Open selection shows the row's frames in Analyze.":
        "{rows} 行（每行 {n} 帧之和）× {points} 个点。点击或拖动水平带选择一行，拖动竖直带（及其边缘）选择 {axis} 窗口；"
        "“打开选中项”在分析页显示这一行的帧。",
    "Series map: {n} rows (sums of {group} frames) of {curve}": "序列热图：{curve}，{n} 行（每行 {group} 帧之和）",
    "Series map: {n} rows (sums of {group} frames) of {curve}; {failed} failed: {names}":
        "序列热图：{curve}，{n} 行（每行 {group} 帧之和）；{failed} 行失败：{names}",
    "{curve} — {n} rows (sums of {group})": "{curve} — {n} 行（每行 {group} 帧之和）",
    "Build Map takes frames {first} to {last} only (Options).": "“生成热图”只取第 {first} 至 {last} 帧（见选项）。",
    "Build Map takes frames {first} to the last only (Options).": "“生成热图”只取第 {first} 帧至最后一帧（见选项）。",
    "Options: frames {first} to {last}, cut, axes": "选项：第 {first} 至 {last} 帧、切线、坐标轴",
    "Options: frames {first} to the last, cut, axes": "选项：第 {first} 帧至最后一帧、切线、坐标轴",
    "time = start of the file + frame × exposure": "时间 = 文件开始时间 + 帧号 × 曝光时间",
    "time = frame × frame period of the file": "时间 = 帧号 × 文件给出的帧周期",
    "time = start of the file + frame × frame period of the file": "时间 = 文件开始时间 + 帧号 × 文件给出的帧周期",
    "I at {axis} = {x} (the point nearest to the window)": "{axis} = {x} 处的 I（离窗口最近的点）",
    "No measured point in this window (a detector gap, or beyond the data): move the band onto the data.":
        "这个窗口里没有测得的点（探测器缝隙，或超出数据范围）：请把竖直带移到数据上。",

    # -- the peak in the window: a moment width, not a fitted FWHM ---------------------------------------------------
    "Peak width (2.355 σ)": "峰宽（2.355 σ）",
    "In the x window of the vertical band, for every frame: the mean intensity, or the peak found there "
    "above a straight background — its centroid, its moment width (2.355 × the standard deviation inside "
    "the window: the FWHM of a Gaussian peak, larger for a wider window), its area (smaller than a fitted "
    "one: the window cuts the tails) and its height. "
    "These carry no uncertainty; a fitted position, FWHM and area with their errors: Fit Peak…. "
    "Ratio of two peak areas: the area in the cyan window over the one in the pink window B, with its error "
    "from the noise of each frame (frames at several incidence angles: which peak lies nearer the surface).":
        "在竖直带的 x 窗口内，对每一帧：平均强度，或其中直线背景之上的峰——质心位置、矩宽度（窗口内标准差的 2.355 倍："
        "对高斯峰就是 FWHM，窗口越宽它越大）、面积（比拟合面积小：窗口切掉了尾部）和峰高。这些值没有不确定度；"
        "带误差的拟合位置、FWHM 和面积：拟合峰…。"
        "两个峰面积之比：青色窗口中的峰面积除以粉色窗口 B 中的峰面积，误差来自每帧的噪声（帧来自多个入射角时：哪个峰更靠近表面）。",
    "CSV: frame, file, and the peak in the x window — centroid position, moment width (2.355 σ), area and height":
        "CSV：帧、文件，以及 x 窗口内的峰——质心位置、矩宽度（2.355 σ）、面积和峰高",

    # -- Export ▾ ---------------------------------------------------------------------------------------------------
    "Selected Frame's Curve as Figure…": "所选帧的曲线（图）…",
    "Selected Frame's Curve as Table…": "所选帧的曲线（表格）…",
    "Trace as Figure…": "随帧变化的曲线（图）…",
    "Map and Trace as Figure…": "热图与曲线（一张图）…",
    "Save Map and Trace": "保存热图与曲线",
    "One figure for a paper: the run along x (frame, time or a logged quantity that only rises or falls), the map's "
    "axis up, and the trace below on the same x; events as dashed lines, pauses of the run left blank":
        "一张用于论文的图：横轴为运行进程（帧、时间，或只升或只降的记录物理量），纵轴为热图的轴，下方曲线共用同一横轴；"
        "事件画成虚线，运行中的停顿留白",
    "Trace as Table…": "随帧变化的曲线（表格）…",
    "CSV: the value of the trace plot for every frame": "CSV：右下图里每一帧的数值",
    "Export the Frame's Curve": "导出这一帧的曲线",
    # Frames pinned on the frame plot (bindings/series_pins.py)
    "Pin": "固定",
    "Pin Every Frame": "固定所有帧",
    "Pin Every Frame (up to {n} frames)": "固定所有帧（最多 {n} 帧）",
    "Unpin All": "全部取消固定",
    "Offset Curves": "错开曲线",
    "Pinned frames": "固定的帧",
    ("Keep this frame's curve on the plot beside the frame picked, to compare up to 8 frames; click again to "
     "unpin. The arrow: pin every frame of a short map, unpin all, offset the curves"):
        "把这一帧的曲线留在图上、与所选帧并列，最多比较 8 帧；再点一次取消固定。箭头：固定短热图的所有帧、全部取消固定、错开曲线",
    ("Shift each curve above the one before: × 10 on a log intensity axis, by the largest span of a curve on a "
     "linear one; the names say by how much. Exported tables keep the measured values"):
        "把每条曲线移到前一条之上：强度为对数轴时乘以 10，线性轴时加上单条曲线的最大跨度；曲线名写明移了多少。导出的表格保留测量值",
    "Up to {n} frames can be pinned: unpin one first.": "最多可以固定 {n} 帧：请先取消固定一帧。",
    "Frame {n} pinned: pick another frame (on the map, or its number after Map frame) to draw it beside.":
        "已固定第 {n} 帧：再选一帧（在热图上点，或在“热图选中第”后输入帧号），它的曲线就画在旁边。",
    "Frame {n} unpinned.": "已取消固定第 {n} 帧。",
    "The frame picked on the map, by its number: type one and press Enter, or step with the arrows or Up/Down":
        "热图上所选的帧（按帧号）：输入帧号后按回车，或用箭头、上下方向键逐帧切换",
    "Pin Every Frame pins up to {n} frames; this map has {rows}.": "“固定所有帧”最多固定 {n} 帧；这张热图有 {rows} 帧。",
    "Shown Curves as Figure…": "所示曲线（图）…",
    "Shown Curves as Table…": "所示曲线（表格）…",
    "Export the Shown Curves": "导出所示的曲线",
    # The q maps of the frames shown, side by side (bindings/series_gallery.py, application/qmap_gallery.py)
    "Shown Frames as q Maps…": "所示各帧的 q 图…",
    "Stop Drawing the q Maps": "停止绘制 q 图",
    ("The q maps of the frames on the plot (pinned and picked) side by side, on one colour scale: the q-map "
     "limits on screen when Levels is not on Auto, else 1–99.7 % of every panel's intensities together"):
        "把图中各帧（固定的和所选的）的 q 图并排放在一张图里，共用一个色标：色阶不是自动时用屏幕上 q 图的范围，"
        "否则取所有图强度合在一起的 1–99.7 %",
    "Export the q Maps of the Shown Frames": "导出所示各帧的 q 图",
    "Drawing the q maps of {n} frames …": "正在绘制 {n} 帧的 q 图……",
    "The q maps were not drawn (stopped).": "q 图未绘制（已停止）。",
    "Could not draw the q maps: {error}": "无法绘制 q 图：{error}",
    "Saved {name}: one colour scale, {scale}": "已保存 {name}：共用一个色标，{scale}",
    "the q-map limits on screen": "屏幕上 q 图的范围",
    "1–99.7 % of every panel's intensities": "所有图强度的 1–99.7 %",
    "Frame {n} is no longer among the frames to analyse (Options ▸ Frames): build the map again.":
        "第 {n} 帧已不在要分析的帧中（选项 › 帧）：请重新生成热图。",
    "{file}: no q map (it needs a geometry and, for grazing incidence, an incident angle).":
        "{file}：没有 q 图（需要几何参数；掠入射时还需要入射角）。",
    "These q maps have no intensity to draw (above zero, on a log scale).": "这些 q 图没有可画的强度（对数色标下需大于零）。",
    "Could not export the curves: {error}": "无法导出曲线：{error}",
    "Export the Trace": "导出随帧变化的曲线",
    "The trace has no values yet.": "随帧变化的曲线还没有数值。",
    "Could not export the curve: {error}": "无法导出曲线：{error}",
    "Could not export the trace: {error}": "无法导出随帧变化的曲线：{error}",
    # -- frames at several incidence angles, frames of several exposure times (bindings/series_mixed.py)
    "αi {angle}° · {n} frames": "αi {angle}° · {n} 帧",
    "All angles · {n} frames": "所有入射角 · {n} 帧",
    "No αi · {n} frames": "无 αi · {n} 帧",
    "αi {angle}° only ({n} frames at other angles: choose them in the αi list)":
        "仅 αi {angle}°（其他入射角的 {n} 帧：在 αi 列表中选择）",
    "The incidence angle αi this map holds. Frames measured at other angles are cut at the same detector rows, which "
    "is another exit angle there: each angle has its own map, or choose all angles.":
        "这张热图包含的入射角 αi。在其他入射角测得的帧切在相同的探测器行上，对它们而言那是另一个出射角："
        "每个入射角各有一张热图，也可以选择所有入射角。",
    "These frames have different exposure times ({times} s) and their intensities are not divided by them.":
        "这些帧的曝光时间不同（{times} s），强度没有除以曝光时间。",
    "Divide by the exposure time of the file header": "除以文件头中的曝光时间",
    "The background frame is subtracted with scale 1 from each of these frames of different exposure times.":
        "这些帧的曝光时间不同，背景帧却都以比例 1 扣除。",
    "Scale it by each frame's exposure": "按每帧的曝光时间缩放背景",
    "The beam monitor {name} of the file headers changes by {spread} % over these frames ({low}–{high}) "
    "and the intensities are not divided by it: a change of the beam would look like a change of the "
    "sample.":
        "文件头中的光束监测值 {name} 在这些帧之间变化了 {spread} %（{low}–{high}），强度却没有除以它："
        "光束的变化会被看成样品的变化。",
    "Divide by {name} of the file header": "除以文件头中的 {name}",
    "The beam monitor {name} of the file headers counts over each exposure, and its rate changes by "
    "{spread} % over these frames ({low}–{high} per s): the beam changed. Divide the frames by {name} in "
    "place of the exposure time, not by both.":
        "文件头中的光束监测值 {name} 是按每次曝光累计的计数，它的速率在这些帧之间变化了 {spread} %（每秒 {low}–{high}）："
        "光束变了。请用 {name} 代替曝光时间去除各帧，不要两者都除。",
    "Divide by {name} in place of the exposure time": "用 {name} 代替曝光时间去除",
    # -- events of the run on the map (bindings/series_events.py)
    "Events": "事件",
    "Events File…": "事件文件…",
    "Events of the Run": "运行中的事件",
    "Events of the run": "运行中的事件",
    "Events (*.csv *.txt)": "事件文件 (*.csv *.txt)",
    "No events file": "没有事件文件",
    "{total} events of {name}: marked on the map once it is built": "{name} 的 {total} 个事件：生成热图后标在图上",
    "No events on the map": "热图上不标事件",
    "{n} of {total} events of {name} on the map": "{name} 的 {total} 个事件中有 {n} 个标在热图上",
    "None of the {total} events of {name} lies within the frames' times: check that the events and the frames were "
    "stamped by the same clock and time zone.":
        "{name} 的 {total} 个事件都不在各帧的时间范围内：请检查事件和帧是否用同一个时钟和时区记录时间。",
    "The frames carry no time: the events of {name} cannot be placed.": "这些帧没有时间：无法放置 {name} 的事件。",
    "Could not read the events: {error}": "无法读取事件：{error}",
    "{name} has no time column (utc, time, timestamp, datetime or date) with ISO times.":
        "{name} 没有含 ISO 时间的时间列（utc、time、timestamp、datetime 或 date）。",
    "{name} holds no event with a time.": "{name} 中没有带时间的事件。",
    "Mark the events of the run (spray pulses, shutter openings) on the map: a CSV table with a time column (utc, "
    "time or timestamp; ISO times) and optionally a label column. A file that grows during the run is read again as "
    "the map is drawn.":
        "在热图上标出运行中的事件（喷涂脉冲、快门打开）：一个 CSV 表，含时间列（utc、time 或 timestamp；ISO 时间），"
        "可另有标签列。运行中不断增长的文件在每次重画热图时重新读取。",
    # -- a logged quantity as the frame axis (bindings/series_log.py)
    "Logged quantity": "记录的物理量",
    "Log File…": "日志文件…",
    "Logged Quantity of the Run": "运行中记录的物理量",
    "Logs (*.csv *.txt *.dat *.fio *.spec)": "日志 (*.csv *.txt *.dat *.fio *.spec)",
    "{n} frames ({frames}) have saturated pixels in this window: their peak height, area and mean intensity are too "
    "small, their width too large.": "有 {n} 帧（{frames}）在此窗口内有饱和像素：这些帧的峰高、面积和平均强度偏小，宽度偏大。",
    "Frame {frames} has saturated pixels in this window: its peak height, area and mean intensity are too small, its "
    "width too large.": "第 {frames} 帧在此窗口内有饱和像素：它的峰高、面积和平均强度偏小，宽度偏大。",
    "Frames {frames} have saturated pixels in window {window}: the ratio there is not to be trusted.":
        "第 {frames} 帧在窗口 {window} 内有饱和像素：这些帧的比值不可信。",
    "Scan of {name}": "{name} 中的扫描",
    "#S {number} · {command} · {points} points": "#S {number} · {command} · {points} 个点",
    "Which scan is this run? ({frames} frames listed)": "这次测量是哪一个扫描？（列出了 {frames} 帧）",
    "it has no clock and {rows} rows for {frames} frames: its rows are taken as frames in their order only when the "
    "counts agree":
        "它没有时间列，有 {rows} 行，而帧有 {frames} 帧：只有行数与帧数相同时，才按顺序把第 n 行当作第 n 帧",
    "No log file": "没有日志文件",
    "{name}: {names}. Choose one under Frame axis.": "{name}：{names}。在“帧轴”中选择其一。",
    "{column} from {name}: {n} of {total} frames": "{name} 中的 {column}：{total} 帧中的 {n} 帧",
    "{matched} ({reasons})": "{matched}（{reasons}）",
    "{n} before the log": "{n} 帧早于日志",
    "{n} after the log": "{n} 帧晚于日志",
    "{n} in a gap of the log": "{n} 帧落在日志的中断处",
    "{n} without a time": "{n} 帧没有时间",
    "None of the frames lies within the times of {name}: check the clock offset below, and that the log and the frames "
    "use the same clock and time zone.":
        "没有一帧落在 {name} 的时间范围内：请检查下面的时钟偏差，以及日志和帧是否用同一个时钟和时区。",
    "{column} from {name}: no frame has a value, as {why}.": "{name} 中的 {column}：没有一帧有数值，因为{why}。",
    "the frames carry no time": "这些帧没有时间",
    "the map's first row has no absolute time (time stamp or file time)": "热图第一行没有绝对时间（时间戳或文件时间）",
    "{column} goes up and down: the map keeps its rows in the order measured; the plot under it is drawn against "
    "{column}, the arrows showing the direction of the run.":
        "{column} 有升有降：热图的行保持测量顺序；下方的图以 {column} 为横轴，箭头表示运行的方向。",
    "Could not read the log: {error}": "无法读取日志：{error}",
    "No logged quantity or time step: the frame axis counts frames or seconds again":
        "不用记录的物理量或时间步长：帧轴重新按帧号或秒计数",
    "Time Step…": "时间步长…",
    "Time Step": "时间步长",
    "Frames taken at a constant interval and without a clock of their own: the seconds from one frame to the next "
    "give each frame its time, as the frame axis in seconds or minutes":
        "以固定间隔采集、本身不带时钟的帧：给出相邻两帧之间的秒数，每一帧由此得到时间，作为以秒或分钟计的帧轴",
    "Seconds from one frame to the next (frames taken at a constant interval). Frame n of the list is at (n − 1) × "
    "this step; the axis is in minutes when the run lasts 10 min or more.":
        "相邻两帧之间的秒数（以固定间隔采集的帧）。列表中的第 n 帧位于 (n − 1) × 步长；运行持续 10 min 或更长时，坐标轴以分钟计。",
    "a constant time step of {step} s per frame": "每帧 {step} s 的固定时间步长",
    "The frames state an exposure of {exposure} s: the step is that or longer (read-out, pauses).":
        "帧记录的曝光时间为 {exposure} s：步长等于或长于它（读出、停顿）。",
    "No time step was entered: the frame axis is unchanged.": "没有输入时间步长：帧轴保持不变。",
    "Log clock − detector clock": "日志时钟 − 探测器时钟",
    "Divide frames by": "每帧除以",
    "Not divided": "不使用",
    "A monitor of the log that every frame is divided by, over its median: an ion chamber before the sample, or the "
    "ring current. A diode behind the sample also measures the sample's absorption and reflectivity: it is not a "
    "monitor.":
        "日志里的监视器读数，每一帧除以它与中位数之比：样品前的电离室，或储存环流强。样品后的二极管同时测到样品的吸收"
        "和反射，不能当监视器。",
    "Every frame divided by {column} over its median {median}{unit}: {n} of {total} frames have a value":
        "每一帧除以 {column} 与其中位数 {median}{unit} 之比：{total} 帧中有 {n} 帧有读数",
    "{n} below 5 % of the median (probably no beam) are left out": "{n} 帧低于中位数的 5 %（可能没有光束），已略去",
    "{column} grows with the exposure time: it counts over each exposure, so the frames are divided by the exposure "
    "twice — turn Exposure off under Mask & corrections ▸ Normalisation":
        "{column} 随曝光时间增大：它是每次曝光内的累计计数，帧因此被曝光时间除了两次——请在“掩膜与校正 › 归一化”里关闭"
        "曝光时间",
    "It replaces the monitor {key} of the file header.": "它取代了文件头里的监视器 {key}。",
    "Wait until the map is built, then choose the monitor.": "请等热图建完后再选监视器。",
    "The frames are no longer divided by {name}.": "帧不再除以 {name}。",
    "Build the map, then choose the monitor: it is matched to the frames of the map.":
        "请先建热图，再选监视器：它要和热图的各帧对应起来。",
    "Build the Series map first: the monitor is matched to its frames": "请先建 Series 热图：监视器要和它的各帧对应起来",
    "{column} cannot be a monitor: {n} of its values at the frames are negative":
        "{column} 不能当监视器：它在各帧处有 {n} 个读数为负",
    "{column} cannot be a monitor: it is zero at most frames": "{column} 不能当监视器：它在大多数帧处为零",
    "a sum of frames takes its row's value times the number of frames": "帧之和取所在行的读数乘以帧数",
    "Only {n} of {total} frames have a value of {column}: the frames are not divided by it (check Log clock − "
    "detector clock)":
        "{total} 帧中只有 {n} 帧有 {column} 的读数：帧不除以它（请检查“日志时钟 − 探测器时钟”）",
    "{column} cannot be matched to the frames": "{column} 无法和各帧对应",
    "The log's clock minus the detector's: when the log's clock runs 5 s ahead of the detector's, enter 5 s":
        "日志时钟减去探测器时钟：日志时钟比探测器快 5 s 时，填 5 s",
    ("A quantity logged during the run — a stage temperature, a potential, an ion chamber or the ring current — as "
     "the frame axis, or as the monitor every frame is divided by: a beamline scan file (.fio, .spec) or a CSV table "
     "with a clock column (ISO times, seconds from the map's first row as time_s, or frame numbers as frame) and "
     "columns of numbers, the unit in brackets in the column name. Each frame takes the linear interpolation of the "
     "two samples around its time."):
        "把运行中记录的物理量（样品台温度、电位、电离室或储存环电流）作为帧轴，或作为每帧要除以的监视器：线站扫描文件"
        "（.fio、.spec），或一个 CSV 表，含时钟列（ISO 时间；以 time_s 给出的、从热图第一行起的秒数；或以 frame 给出的帧号）"
        "和数值列，单位写在列名的括号里。每帧取其时间前后两个记录点的线性插值。",
    'No log file. {name} lies beside the frames: <a href="use">use it as the run\'s log</a>':
        '没有日志文件。帧旁边有 {name}：<a href="use">用作这次测量的日志</a>',
    ("{name} is the run's log: its columns can be the Frame axis and, once the map is built, the monitor every frame "
     "is divided by (Series ▸ Options ▸ Divide frames by)."):
        "{name} 已作为这次测量的日志：它的列可以作为帧轴；生成热图后，也可以作为每帧要除以的监视器（序列 › 选项 › 每帧除以）。",
    "{n} scan files were opened: they are not frames. Choose the run's one in Series ▸ Options ▸ Log File….":
        "打开了 {n} 个扫描文件，它们不是帧。请在 序列 › 选项 › 日志文件… 中选择这次测量的那一个。",
    ("Choose the monitor under Divide frames by, below the run's log (Series ▸ Options); the map is built first if "
     "there is none."):
        "请在测量日志下方的“每帧除以”中选择监视器（序列 › 选项）；还没有热图时会先生成热图。",
    "{name} has no clock column: utc, time, timestamp, datetime or date (ISO times), time_s or elapsed_s (seconds "
    "from the map's first row), or frame.":
        "{name} 没有时钟列：utc、time、timestamp、datetime 或 date（ISO 时间），time_s 或 elapsed_s（从热图第一行起的"
        "秒数），或 frame。",
    "{name} has no column of numbers besides its clock.": "{name} 除时钟列外没有数值列。",
    "{name} holds no sample with a time.": "{name} 中没有带时间的记录。",
    "No measured point here": "这里没有测量点",
    "Non-positive value hidden on log scale": "对数显示已隐藏非正值",
    'Penetration depth Λ (nm)': '穿透深度 Λ (nm)',
    "Not set: the penetration depth Λ needs the film's δ and β.": '未设置：穿透深度 Λ 需要薄膜的 δ 和 β。',
    'δ {delta}, β {beta} (× 10⁻⁶), αc {alpha_c}° — {source}': 'δ {delta}，β {beta}（× 10⁻⁶），αc {alpha_c}° — {source}',
    'δ {delta}, β {beta} (× 10⁻⁶), αc {alpha_c}° — typed': 'δ {delta}，β {beta}（× 10⁻⁶），αc {alpha_c}° — 手动输入',
    'δ {delta} (× 10⁻⁶) from αc {alpha_c}°, β assumed δ / 100: Λ above αc is approximate.': 'δ {delta}（× 10⁻⁶）来自 αc {alpha_c}°，β 假定为 δ / 100：αc 以上的 Λ 是近似值。',
    'δ {delta} (× 10⁻⁶), αc {alpha_c}° — {source}; β assumed δ / 100: Λ above αc is approximate.': 'δ {delta}（× 10⁻⁶），αc {alpha_c}° — {source}；β 假定为 δ / 100：αc 以上的 Λ 是近似值。',
    'Set the film first (Options ▸ Film…): the penetration depth needs its δ and β.': '请先设置薄膜（选项 ▸ 薄膜…）：穿透深度需要它的 δ 和 β。',
    'Open a frame of the series first: the penetration depth needs the wavelength of its geometry.': '请先打开序列中的一帧：穿透深度需要其几何中的波长。',
    "The penetration depth Λ of the incident wave at each frame's αi, in the film set under Film…": '入射波在每帧 αi 下的穿透深度 Λ，按“薄膜…”中设置的薄膜计算',
    "Each frame's nominal incidence angle αi: typed, from the header or side file, or from the profile": '每帧的标称入射角 αi：手动输入、来自文件头或附带文件，或来自仪器配置',
    'The frames are not in the order of αi: the map keeps its rows in the order measured; the plot under it is drawn against {axis}.': '各帧不是按 αi 的顺序测的：热图按测量顺序保留各行；下方的曲线图按 {axis} 绘制。',
    'Peak area in A ({a}) / in B ({b})': '峰面积：A（{a}）/ B（{b}）',
    'area A / area B': '面积 A / 面积 B',
    'Set window B: drag the pink band on the map, or use Window B…': '请设置窗口 B：拖动热图上的粉色带，或用“窗口 B…”',
    'No ratio: no peak above the background in window A or in window B. Move each band over one peak.': '没有比值：窗口 A 或窗口 B 中没有高于背景的峰。请把每条带各移到一个峰上。',
    "Window {window} holds no peak in any frame, so this ratio is of a flank or of noise: move the band over one peak.": "窗口 {window} 在任何一帧中都没有峰，这个比值来自峰的侧翼或噪声：请把这条带移到一个峰上。",
    'A / B falls from {first} at αi {a0}° to {last} at {a1}°{depths}: the peak in window A comes more from near the surface than the peak in window B.': 'A / B 从 αi {a0}° 时的 {first} 降到 {a1}° 时的 {last}{depths}：窗口 A 中的峰比窗口 B 中的峰更多来自表面附近。',
    'A / B rises from {first} at αi {a0}° to {last} at {a1}°{depths}: the peak in window A comes more from deeper in the film than the peak in window B.': 'A / B 从 αi {a0}° 时的 {first} 升到 {a1}° 时的 {last}{depths}：窗口 A 中的峰比窗口 B 中的峰更多来自薄膜深处。',
    'A / B does not change with αi beyond its errors: {first} at αi {a0}°, {last} at {a1}°{depths}.': 'A / B 随 αi 的变化没有超出误差：αi {a0}° 时为 {first}，{a1}° 时为 {last}{depths}。',
    'Set the film (Options ▸ Film…) to see whether these angles reach from the surface into the film.': '设置薄膜（选项 ▸ 薄膜…）后才能看出这些角度是否从表面深入到薄膜内部。',
    'These angles cross αc: no difference in depth between the two peaks is seen.': '这些角度跨过了 αc：看不出两个峰在深度上的差别。',
    'All these angles lie above αc, where the wave already reaches deep into the film: a thin surface layer cannot be told apart. Add angles below αc.': '这些角度都在 αc 以上，入射波已深入薄膜：分辨不出薄的表面层。请补测 αc 以下的角度。',
    'All these angles lie below αc: only the top few nanometres were probed. Add angles above αc to compare with the film below.': '这些角度都在 αc 以下：只探测了最表面的几纳米。请补测 αc 以上的角度，与下面的薄膜比较。',
    'No ratio at αi {angles}°: peak B is not above twice its error there.': 'αi {angles}° 处没有比值：那里峰 B 没有超过其误差的两倍。',
    'No ratio at αi {angles}°: peak B is not above twice its error there, while peak A is.': 'αi {angles}° 处没有比值：那里峰 B 没有超过其误差的两倍，而峰 A 超过了。',
    ' (Λ {d0} → {d1} nm)': '（Λ {d0} → {d1} nm）',
    'This holds when both peaks leave the film at similar exit angles, or at exit angles well above αc.': '这一判断要求两个峰以相近的出射角离开薄膜，或出射角都远大于 αc。',
    'Window B': '窗口 B',
    'Ratio of two peak areas (A / B)': '两个峰面积之比 (A / B)',
    'Window B…': '窗口 B…',
    'Window A…': '窗口 A…',
    'Log y': '对数 y',
    'Set both edges of window B, the pink band on the map': '设置窗口 B（热图上的粉色带）的两个边界',
    "Orientation…": "取向…",
    ("Hermans f and the relative crystallinity (rDoC) of the ring in every frame, with their errors: "
     "Batch Export with Fitting ▸ Orientation of the I(χ) ring chosen. The ring: the purple band over I(q)"):
        "每一帧中这个环的 Hermans f 和相对结晶度（rDoC）及其误差：打开批量导出，并已选好“拟合 › I(χ) 环的取向”。"
        "环：I(q) 上的紫色带",
    'Film…': '薄膜…',
    'Film': '薄膜',
    "The film's δ and β — from a CIF, its composition and density, typed, or from its critical angle — for the penetration depth Λ of each incidence angle": '薄膜的 δ 和 β（来自 CIF、由组成和密度算出、手动输入或由临界角得出），用于计算每个入射角的穿透深度 Λ',
    'Composition and density': '组成和密度',
    "Film from Its Composition": "由组成得出薄膜",
    ("δ, β and the critical angle αc of a film from its chemical formula and mass density, or from a phase in "
     "Phases, at the wavelength of the frame (Henke's scattering factors)."):
        "由薄膜的化学式和质量密度，或由“物相”中的一个物相，按当前帧的波长算出 δ、β 和临界角 αc（Henke 散射因子）。",
    "Formula and density": "化学式和密度",
    "Phase {name} (its CIF)": "物相 {name}（其 CIF）",
    "{name}: {formula}, {density} g/cm³":
        "{name}：{formula}，{density} g/cm³",
    "Mixed by volume: δ and β of the two materials (αc {first}° and {second}° alone) weighted by their volumes, and αc = √(2δ) of the mixture.":
        "按体积混合：两种材料的 δ 和 β（单独时 αc 分别为 {first}° 和 {second}°）按体积加权，αc 取混合物的 √(2δ)。",
    "Material":
        "材料",
    "Fills the formula and the bulk density of a common material: change the density for a porous or spin-coated film":
        "填入一种常用材料的化学式和体材料密度：多孔或旋涂的薄膜请改小密度",
    "Mix with a second material":
        "与第二种材料混合",
    "A blend or a block copolymer of two materials: δ and β of the two weighted by their volumes":
        "两种材料的共混物或嵌段共聚物：两者的 δ 和 β 按体积加权",
    "Second material":
        "第二种材料",
    "The volume fraction of the first material, between 0 and 1 (0.7 for 70 vol%).":
        "第一种材料的体积分数，介于 0 和 1 之间（70 vol% 填 0.7）。",
    "Volume fraction of the first material":
        "第一种材料的体积分数",
    "A mixture needs the formula and density of both materials.":
        "混合物需要两种材料各自的化学式和密度。",
    "The volume fraction of the first material must lie between 0 and 1.":
        "第一种材料的体积分数必须介于 0 和 1 之间。",
    ("The density of the crystal in the CIF: a porous or mixed film is less dense, with a smaller αc. Type its "
     "formula and density when you know them."):
        "这是 CIF 中晶体的密度：多孔或混合的薄膜密度更小，αc 也更小。知道薄膜的化学式和密度时，请输入它们。",
    ("A phase gives the composition and density of its crystal (the CIF's formula and cell): a porous or mixed "
     "film is less dense, with a smaller δ and αc"):
        "物相给出的是其晶体的组成和密度（CIF 的化学式和晶胞）：多孔或混合的薄膜密度更小，δ 和 αc 也更小",
    "Formula": "化学式",
    "Density (g/cm³)": "密度（g/cm³）",
    " at {value} Å": "，波长 {value} Å",
    ("The chemical formula: element symbols with counts, parentheses, MA and FA for the perovskite cations "
     "(FA0.85MA0.15PbI3). δ and β follow from Henke's scattering factors of H, C, N, O, Na, Si, Ca, I, Au and "
     "Pb at the wavelength of the frames."):
        "化学式：元素符号加个数，可用括号，钙钛矿的阳离子可写作 MA 和 FA（FA0.85MA0.15PbI3）。δ 和 β 由 H、C、N、O、"
        "Na、Si、Ca、I、Au、Pb 在这些帧波长下的 Henke 散射因子算出。",
    "The mass density of the film in g/cm³ (MAPbI₃ about 4.1; a porous film less).":
        "薄膜的质量密度，单位 g/cm³（MAPbI₃ 约 4.1；多孔薄膜更低）。",
    'Enter the density in g/cm³.': '请输入密度（g/cm³）。',
    "Enter a formula, for example CH3NH3PbI3.": "请输入化学式，例如 CH3NH3PbI3。",
    ("Cannot read the formula at “{rest}”: use element symbols, counts and parentheses, for example "
     "CH3NH3PbI3."): "化学式在“{rest}”处无法识别：请用元素符号、个数和括号，例如 CH3NH3PbI3。",
    "The count {count} follows no element or group.": "个数 {count} 前面没有元素或括号。",
    "A closing parenthesis has no opening one.": "有右括号没有对应的左括号。",
    "An opening parenthesis is not closed.": "有左括号没有闭合。",
    "The formula holds no element.": "化学式中没有元素。",
    "{elements}: not in GIMaP's table of scattering factors ({held}). Type δ and β, or give a CIF.":
        "{elements}：不在 GIMaP 的散射因子表中（{held}）。请手动输入 δ 和 β，或给出 CIF。",
    "The density must lie between 0 and 30 g/cm³.": "密度必须在 0 到 30 g/cm³ 之间。",
    "The index needs a wavelength > 0.": "折射率需要大于 0 的波长。",
    "The table covers {low}–{high} keV (here {energy} keV): type δ and β.":
        "散射因子表覆盖 {low}–{high} keV（这里是 {energy} keV）：请手动输入 δ 和 β。",
    'Film for the Penetration Depth': '用于穿透深度的薄膜',
    "The penetration depth Λ at each incidence angle needs the film's refractive index n = 1 − δ + iβ at the wavelength of the frames.": '每个入射角的穿透深度 Λ 需要薄膜在这些帧的波长下的折射率 n = 1 − δ + iβ。',
    'From a CIF of the film': '来自薄膜的 CIF',
    'δ and β (× 10⁻⁶)': 'δ 和 β（× 10⁻⁶）',
    'Critical angle αc (°)': '临界角 αc (°)',
    ("With only αc, β is taken as δ / 100: Λ is right below αc, and above it, where absorption limits it, several "
     "times too large for a film of heavy elements (Pb, I). Give the composition for Λ above αc."):
        "只给 αc 时，β 取 δ / 100：αc 以下的 Λ 是准确的；αc 以上 Λ 由吸收决定，对含重元素（Pb、I）的薄膜会大好几倍。"
        "要得到 αc 以上的 Λ，请给出组成。",
    'Wavelength {value} Å, from the geometry of the frame on screen.': '波长 {value} Å，来自当前显示帧的几何。',
    'No wavelength yet: open a frame of the series first (a CIF needs it, and so does Λ).': '还没有波长：请先打开序列中的一帧（CIF 和 Λ 都需要它）。',
    'Choose one of the four ways to give the film.': '请选择以上四种方式之一给出薄膜。',
    ' (β assumed δ / 100: Λ above αc is approximate; give the composition or a CIF for β)':
        '（β 假定为 δ / 100：高于 αc 的 Λ 只是近似值；给出成分或 CIF 才有 β）',
    ' (GIMaP holds no absorption factor f₂ of an element of this composition, so β is taken as δ / 100: it matters '
    'only for the depth Λ above αc, not for αc)':
        '（GIMaP 没有这一组分中某个元素的吸收因子 f₂，所以 β 取 δ / 100：它只影响高于 αc 时的深度 Λ，不影响 αc）',
    " (GIMaP's table has no row for {elements}: f₁ is taken as the atomic number, within 3 % for these light elements, and β as δ / 100, which matters only for the depth Λ above αc, not for αc)":
        "（GIMaP 的表中没有 {elements}：f₁ 取原子序数（这些轻元素误差在 3 % 以内），β 取 δ / 100，它只影响高于 αc 时的深度 Λ，不影响 αc）",
    'Choose a CIF of the film.': '请选择薄膜的 CIF。',
    'Enter numbers.': '请输入数字。',
    'The film needs δ > 0 and β > 0.': '薄膜需要 δ > 0 且 β > 0。',
    "The film's critical angle must lie between 0 and 2°.": '薄膜的临界角必须在 0 到 2° 之间。',
    'The CIF gives no composition for δ.': '这个 CIF 没有给出可用于计算 δ 的组成。',
    ("The Yoneda band lies outside the horizontal cut held at rows {low}–{high} in {n} frames ({frames}): tick "
     "“Find the cut again in every frame” to follow the band, or keep the cut to compare one exit angle in every "
     "frame"):
        ("在 {n} 帧（{frames}）中，Yoneda 带落在固定于第 {low}–{high} 行的水平切线之外：要跟随 Yoneda 带，请勾选"
         "“在每一帧里重新找切线”；要在每一帧比较同一个出射角，保持切线不变"),
    "The Yoneda band moved down the detector, towards the horizon, by as much as {rows} detector rows ({deg}° of exit angle) from where it lay in the first frames (most at frames {frames}). Three things move it: a change of the film's critical angle (growth, densification, the film's band taking over from the substrate's); a change in the size of the particles, whose form factor then falls faster or slower with qz and moves the band's brightest row below αc by more or less; or a change of αi, which shifts the exit angles of those frames and qz corrected for refraction by as much. Measure from frame (Geometry) on a first and a late frame tells the last apart by the reflected beam or the shadow edge: the same αi on both means the sample changed (an αi from the Yoneda band moves with the band and tells nothing here).":
        "Yoneda 带离开它在最初几帧的位置，沿探测器向下（朝样品地平线）移动了最多 {rows} 个探测器行（出射角 {deg}°，主要在第 {frames} 帧）。有三种原因会让它移动：薄膜的临界角变了（生长、变致密、薄膜的带取代了基底的带）；颗粒大小变了，形状因子随 qz 下降得更快或更慢，使带最亮的一行在 αc 以下移得更多或更少；或者 αi 变了，那样这些帧的出射角和经折射校正的 qz 也偏了这么多。在最初一帧和较晚一帧上分别用“从当前帧测量”（几何）测 αi，凭反射光束或阴影边缘可以分辨最后一种：两帧 αi 相同，说明是样品变了（由 Yoneda 带得到的 αi 随带一起移动，在这里不能说明什么）。",
    "The Yoneda band moved up the detector, away from the horizon, by as much as {rows} detector rows ({deg}° of exit angle) from where it lay in the first frames (most at frames {frames}). Three things move it: a change of the film's critical angle (growth, densification, the film's band taking over from the substrate's); a change in the size of the particles, whose form factor then falls faster or slower with qz and moves the band's brightest row below αc by more or less; or a change of αi, which shifts the exit angles of those frames and qz corrected for refraction by as much. Measure from frame (Geometry) on a first and a late frame tells the last apart by the reflected beam or the shadow edge: the same αi on both means the sample changed (an αi from the Yoneda band moves with the band and tells nothing here).":
        "Yoneda 带离开它在最初几帧的位置，沿探测器向上（远离样品地平线）移动了最多 {rows} 个探测器行（出射角 {deg}°，主要在第 {frames} 帧）。有三种原因会让它移动：薄膜的临界角变了（生长、变致密、薄膜的带取代了基底的带）；颗粒大小变了，形状因子随 qz 下降得更快或更慢，使带最亮的一行在 αc 以下移得更多或更少；或者 αi 变了，那样这些帧的出射角和经折射校正的 qz 也偏了这么多。在最初一帧和较晚一帧上分别用“从当前帧测量”（几何）测 αi，凭反射光束或阴影边缘可以分辨最后一种：两帧 αi 相同，说明是样品变了（由 Yoneda 带得到的 αi 随带一起移动，在这里不能说明什么）。",
    "At grazing incidence a change of the sample's height (a heating stage, for example) moves every peak too: here "
    "(αi = {angle}°, L = {distance} mm) 10 µm moves d by up to {percent} %. A peak that does not change (substrate, "
    "internal standard) removes this: In-situ corrections (reference peak) in Batch Export.":
        "掠入射时，样品高度的变化（例如加热台的膨胀）也会使所有峰移动：此处（αi = {angle}°，L = {distance} mm）10 µm "
        "使 d 最多移动约 {percent} %。用一个不变的峰（基底、内标）可以消除：批量导出中的原位校正（参考峰）。",
    "At grazing incidence a change of the sample's height (a heating stage, for example) moves every peak too, by about "
    "Δz / (L tan αi). A peak that does not change (substrate, internal standard) removes this: In-situ corrections "
    "(reference peak) in Batch Export.":
        "掠入射时，样品高度的变化（例如加热台的膨胀）也会使所有峰移动，约为 Δz / (L tan αi)。用一个不变的峰（基底、内标）"
        "可以消除：批量导出中的原位校正（参考峰）。",
    "d = 2π/q needs a map along q; this one is along {axis}.": "d = 2π/q 需要沿 q 的热图；这张热图沿 {axis}。",
    "Δd/d₀ against frame {frame}, the first with a peak in the window (d₀ = {d0}). Centroids have no error bar: Fit "
    "Peak… fits the peak in every frame, with the errors of d and Δd/d₀.":
        "Δd/d₀ 以窗口中第一个有峰的帧 {frame} 为参考（d₀ = {d0}）。质心没有误差棒：拟合峰…会在每一帧拟合这个峰，给出 d 和 Δd/d₀ 的误差。",
    "The detector distance of every frame was aligned to the reference peak at {q} Å⁻¹: a change of the sample's height "
    "is corrected. The reference's own thermal expansion enters Δd/d₀ with the opposite sign (Si 111: +0.026 % per "
    "100 K to add).":
        "每一帧的探测器距离已按 {q} Å⁻¹ 处的参考峰对齐：样品高度的变化已得到校正。参考峰自身的热膨胀以相反的符号进入 Δd/d₀"
        "（Si 111：每 100 K 需加上 +0.026 %）。",
    "Peak spacing d (Å)": "峰的间距 d（Å）",
    "Spacing change Δd/d₀ (%)": "间距变化 Δd/d₀（%）",
    ("The Yoneda band lies outside the horizontal cut held at rows {low}–{high} in frame {frames}: tick "
     "“Find the cut again in every frame” to follow the band, or keep the cut to compare one exit angle in "
     "every frame"):
        ("在第 {frames} 帧中，Yoneda 带落在固定于第 {low}–{high} 行的水平切线之外：要跟随 Yoneda 带，请勾选"
         "“在每一帧里重新找切线”；要在每一帧比较同一个出射角，保持切线不变"),
    ("The frames give αi = {median}° (median of {n} frames, from {feature}), not the {nominal}° set in "
     "Geometry: if the logbook agrees, enter {median}° there and build the map again"):
        ("这些帧测得 αi = {median}°（{n} 帧的中位数，来自{feature}），不是“几何”中设的 {nominal}°：如果实验记录也是这样，"
         "请在那里输入 {median}°，再重新生成热图"),
    ("Frame {frames} gives αi = {estimate}° (from {feature}), not the {nominal}° set in Geometry: if the "
     "logbook agrees, leave it out of the map (Remove frame; Choose Frames… for a file of several frames) and "
     "analyse it on its own at that αi"):
        ("第 {frames} 帧测得 αi = {estimate}°（来自{feature}），不是“几何”中设的 {nominal}°：如果实验记录也是这样，"
         "请把它从热图中去掉（“移除所选帧”；多帧文件用“选择帧…”），再用这个 αi 单独分析它"),
    ("Frames {frames} give αi = {low}–{high}° (from {feature}), not the {nominal}° set in Geometry: if the "
     "logbook agrees, leave them out of the map (Remove frame; Choose Frames… for a file of several frames) "
     "and analyse them on their own at their αi"):
        ("第 {frames} 帧测得 αi = {low}–{high}°（来自{feature}），不是“几何”中设的 {nominal}°：如果实验记录也是这样，"
         "请把它们从热图中去掉（“移除所选帧”；多帧文件用“选择帧…”），再用各自的 αi 单独分析"),
    ("Frames {frames} give αi = {estimate}° together (from {feature}), not the {nominal}° set in "
     "Geometry: if the logbook agrees, leave them out of the map (Remove frame; Choose Frames… for a file "
     "of several frames) and analyse them on their own at that αi"):
        ("第 {frames} 帧一致测得 αi = {estimate}°（来自{feature}），不是“几何”中设的 {nominal}°：如果实验记录也是这样，"
         "请把它们从热图中去掉（“移除所选帧”；多帧文件用“选择帧…”），再用这个 αi 单独分析"),
    "the specular spot": "镜面反射斑",
    "the specular spot and the shadow edge": "镜面反射斑和阴影边缘",
    "Time (s) is not available: the frames of this map carry no time stamp. The axis shows frame numbers. Frames "
    "taken at a constant interval: Time Step… (Options ▸ Logged quantity); else a log of the run with a time column "
    "(Log File…).":
        "无法使用时间 (s)：这张图的帧没有时间戳。坐标轴显示帧号。以固定间隔采集的帧：用时间步长…"
        "（选项 ▸ 记录的物理量）；否则用带时间列的运行日志（日志文件…）。",
    "Their exposure time ({exposure} s) is not the time from one frame to the next: read-out and pauses are not in "
    "the files.":
        "帧的曝光时间（{exposure} s）不是相邻两帧之间的时间：读出和停顿不记在文件里。",
    "The strongest peak moves steadily from about {start} to {end} {unit} ({widths} of its widths) without changing course: stage boundaries in this map may come from that steady move (the intensity at a fixed {axis} bends as the peak and the curve's shape move past it), not from a change of course in the sample. Its position (Window… or Fit Peak…) shows whether it changes course.":
        "最强的峰从约 {start} 稳定地移到 {end} {unit}（{widths} 个峰宽），途中没有改变走向：这张热图中的阶段边界可能来自这种稳定的移动（峰和曲线的形状移过某个固定 {axis} 时，那里的强度会拐弯），而不是样品的变化改变了走向。用它的位置（设置窗口… 或 拟合峰…）可以看出走向是否改变。",
    "a peak drifts steadily through them": "其中有一个峰在稳定漂移",
    "{stated} of its {files} files state a frame period, the others none.":
        "它的 {files} 个文件中有 {stated} 个给出了帧周期，其余的没有。",
    "Hermans f, measured": "Hermans f（实测）",
    "Hermans f, lowest with other settings": "Hermans f（换用其他设置时的最低值）",
    "Hermans f, highest with other settings": "Hermans f（换用其他设置时的最高值）",
    "Hermans f of an isotropic ring": "各向同性环的 Hermans f",
    "relative degree of crystallinity (rDoC)": "相对结晶度（rDoC）",
    "rDoC with the unmeasured χ filled by the fit": "用拟合补上未测 χ 后的 rDoC",
    "share of the filled rDoC the fit supplies": "补全后的 rDoC 中由拟合补上的份额",
    "χ not measured (°)": "未测到的 χ (°)",
    "Hermans f of the pole-figure model": "极图模型的 Hermans f",
    "share of oriented crystals": "取向晶粒的份额",
    "spread of the orientation, FWHM (°)": "取向的分布宽度 FWHM (°)",
    "direction of the orientation, χ₀ (°)": "取向方向 χ₀ (°)",
    "reduced χ²": "约化 χ²",
    "share oriented along the normal": "沿法线取向的份额",
    "share oriented in the plane": "面内取向的份额",
    "share without orientation": "无取向的份额",
    "share oriented along the normal, lowest with other settings": "沿法线取向的份额（换用其他设置时的最低值）",
    "share oriented along the normal, highest with other settings": "沿法线取向的份额（换用其他设置时的最高值）",
    "share oriented in the plane, lowest with other settings": "面内取向的份额（换用其他设置时的最低值）",
    "share oriented in the plane, highest with other settings": "面内取向的份额（换用其他设置时的最高值）",
    "share without orientation, lowest with other settings": "无取向的份额（换用其他设置时的最低值）",
    "share without orientation, highest with other settings": "无取向的份额（换用其他设置时的最高值）",
    "incidence angle αi (°)": "入射角 αi (°)",
    "exposure time (s)": "曝光时间 (s)",
    "peak {n}": "峰 {n}",
    "area (intensity × Å⁻¹)": "面积 (强度 × Å⁻¹)",
    "area in window (intensity × Å⁻¹)": "窗口内的面积 (强度 × Å⁻¹)",
    "Stage {n}: frames {a}–{b} ({span}; typical: frame {t})": "阶段 {n}：帧 {a}–{b}（{span}；典型：帧 {t}）",
    "The stages changed with the new map of the same frames: {now} (before: {before}). A map of other curves, such as another cut or the cut a batch followed, can move a boundary.":
        "同一组帧的新热图给出了不同的阶段：{now}（之前：{before}）。用别的曲线做的热图，例如换了切线或用批量处理时跟随的切线，可能移动阶段边界。",
    "Peak length 2π/q (nm)": "峰的长度 2π/q（nm）",
}

__all__ = ["SERIES_MAP_ZH"]
