"""Chinese for the texts Analyze composes at run time (steps, status line, beam centre, Series, file list)."""

ANALYZE_RUNTIME_ZH = {
    # The specular reflection inside the horizontal GISAXS cut (domain/specular_cut.py, bindings/specular_cut.py)
    ("The horizontal cut crosses the specular reflection (αf = αi = {alpha}°): the peak at qy = 0 includes the "
     "reflected beam, not lateral structure."):
        "水平切线穿过镜面反射（αf = αi = {alpha}°）：qy = 0 处的峰包含反射光束，不是横向结构。",
    '{note} <a href="mask">Mask it</a>': '{note} <a href="mask">遮住它</a>',
    # Two Yoneda bands in the Cuts step (bindings/yoneda_bands.py)
    "Two Yoneda bands, at αf = {low}° and {high}°: layers of lower and higher electron density, such as a film and "
    "its substrate. Without a film, the lower can be an interference maximum of particles some 15 nm tall or more.":
        "两条 Yoneda 带，位于 αf = {low}° 和 {high}°：分别来自电子密度较低和较高的层，例如薄膜和它的衬底。没有薄膜时，"
        "较低的一条可能是高约 15 nm 以上的颗粒的干涉极大。",
    "The horizontal cut is on the band at {angle}°.": "水平切线位于 {angle}° 处的带上。",
    "The horizontal cut is set by hand, on neither band.": "水平切线是手动设置的，不在任何一条带上。",
    "Cut at {angle}°": "切在 {angle}°",
    "The horizontal cut covers both bands.": "水平切线同时覆盖两条带。",
    "Structures inside a film scatter most at the film's band. The lower band belongs to the layer of lower electron "
    "density (αc grows with it): a polymer or hybrid film on silicon, or the substrate under a dense film (a "
    "perovskite, a metal) on glass. Particles some 15 nm tall or more on a substrate can give a maximum below its band "
    "(an interference of the scattering paths): without a film, keep the cut on the brighter band. Auto Cuts goes "
    "back to the brighter band.":
        "薄膜内部的结构在薄膜的带上散射最强。较低的带属于电子密度较低的层（αc 随电子密度增大）：硅上的聚合物或杂化薄膜，"
        "或玻璃上致密薄膜（钙钛矿、金属）下方的衬底。衬底上高约 15 nm 以上的颗粒可能在衬底的带下方给出一个极大（散射路径之间"
        "的干涉）：没有薄膜时，切线留在较亮的带上。“自动切线”会回到较亮的带。",
    ("Adds an ellipse over the reflected beam to the user mask (Mask step, where it can be removed). A mask holds for "
     "every frame: in a run at several αi it covers the spot of this angle only."):
        "在用户掩膜中加一个盖住反射光束的椭圆（可在掩膜步骤中移除）。掩膜对每一帧都有效：在多个 αi 的测量中，"
        "它只盖住这个角度的反射斑。",
    "The specular reflection is masked: an ellipse of {width} × {height} pixels in the user mask (Mask step).":
        "镜面反射已被遮住：用户掩膜中一个 {width} × {height} 像素的椭圆（掩膜步骤）。",
    "Cut crosses the specular reflection": "切线穿过镜面反射",
    "Cut at the brightest row: not a Yoneda band": "切线在最亮的一行：不是 Yoneda 带",
    "brightest row αf {alpha}° (no Yoneda band)": "最亮行 αf {alpha}°（不是 Yoneda 带）",
    "at the brightest diffuse row (αf = {alpha}°, above any critical angle: not a Yoneda band)":
        "在最亮的漫散射行（αf = {alpha}°，高于任何材料的临界角：不是 Yoneda 带）",
    "{why}; the specular reflection lies in this frame's cut (αi = {alpha}°)": "{why}；这一帧的切线中有镜面反射（αi = {alpha}°）",
    "Input type": "输入类型",
    "Input min": "输入最小值",
    "Input max": "输入最大值",
    "Input < 0": "输入负值数",
    "Invalid": "无效数",
    "Hot pixels": "热像素数",
    "Analysis min": "分析最小值",
    "Analysis max": "分析最大值",
    "Analysis valid": "分析有效数",
    "{value} · {path} · Frame {n}": "{value} · {path} · 第 {n} 帧",
    "Input excludes gaps, file masks and missing values. Analysis uses your masks and "
    "corrections. Hot pixels are flagged automatically (— if off). Each sum is one image.":
        "输入已排除缝隙、文件内掩膜和缺失值。分析另应用当前掩膜与校正。热像素由软件自动标记（— 表示未启用）。求和后每组计作一张图像。",
    "Some images have no positive analysis values. Turn off Log to see them.":
        "部分图像的分析值全部小于或等于零，关闭“对数”即可查看。",
    "Scan again": "重新扫描",
    "Scan out of date. Selection changed from {old} to {new} images.":
        "扫描结果已过期。上次选了 {old} 张图像，当前选了 {new} 张。",
    "Scan out of date. The data or settings changed.": "扫描结果已过期。数据或设置已改变。",
    "This scan excludes later arrivals. Scan again after acquisition ends.":
        "本次扫描不含后续新增帧。采集结束后，请重新扫描。",
    "The CSV includes source files, frame numbers, exposures and settings.":
        "逐帧统计表（CSV）已包含源文件、帧号、曝光时间和设置。",
    "Saved snapshot of {n} images · {name}": "已保存本次扫描的 {n} 张图像的统计表 · {name}",
    "Verified: {image}\nSource record: {record}": "已核对：{image}\n来源记录：{record}",
    "Summed maxima and rates…": "求和图最大值与计数率…",
    "Summing {done}/{n}": "求和中 {done}/{n}",
    "Sum cancelled. Showing one frame.": "已取消求和，恢复单帧显示。",
    "Check {name}, frame {n}": "请检查 {name} 的第 {n} 帧",
    "Check input {n} in the sum": "请检查求和时的第 {n} 个输入",
    "Also sets the group size for Series, Batch Export and watching.": "序列、批量导出和监视也将按这个数量分组。",
    "Sum last files…": "将最后几张图求和…",
    "αi = {angle}° is cleared with the data: the next frames take αi from their header or profile, or enter it again.":
        "αi = {angle}° 随数据一起清除：之后的帧从文件头或仪器配置取 αi，或重新输入。",
    "Sum last files": "将最后几张图求和",
    "Choose how many single-frame files to add from the end of the list": "从列表末尾选取若干单帧文件求和",
    "Number of files, ending with the last one listed. Repeat for new arrivals.":
        "从列表末尾往前取几个文件？新图到达后请重新求和。",
    "Raw sum · {n} images": "原始求和 · {n} 张图",
    "Saved sum · {n} images": "已保存的求和图 · {n} 张图",
    "Showing {actual} of {asked} images": "要求 {asked} 张图，实际显示 {actual} 张",
    "Some inputs are already summed. Check for overlapping exposures.": "输入中已有求和图。请核对是否重复计入了同一次曝光。",
    "Images with unknown exposure: {n}": "曝光时长未知的图像数：{n}",
    "The list or analysis changed. Choose the files again.": "列表或分析已变更，请重新选择文件。",
    "The sum starts at the selected frame.": "从选中的帧开始向后求和。",
    "Showing {actual} of {asked} frames": "要求 {asked} 帧，实际显示 {actual} 帧",
    "Total exposure unknown. Rate unavailable.": "总曝光时间未知，无法计算每秒值。",
    "Missing or invalid durations: {n}": "曝光时长缺失或无效的帧数：{n}",
    "Check exposure times and units.": "请核对曝光时长和单位。",
    "Raw sum · {n} frames": "原始求和 · {n} 帧",
    "Saved sum · 1 image from {n} frames": "已保存的求和图 · 1 张图含 {n} 帧",
    "Raw maximum: {value}": "原始累计最大值：{value}",
    "Total exposure: {t} s": "总曝光：{t} s",
    "Mean at maximum: {rate} /s": "最大值处平均每秒：{rate}",
    "Check exposures and units. Rate unavailable.": "请核对曝光和单位。无法计算每秒值。",
    "Show individual frames": "恢复逐帧显示",
    "Sum {n} frames into one": "将 {n} 帧求和为一张图",
    "Save raw sum as TIFF…": "将原始求和图保存为 TIFF…",
    "Saving and checking the raw sum…": "正在保存并核对原始求和图…",
    "The frame or selection changed. Recompute the sum before saving.": "帧或选区已变更，请重新求和后保存。",
    "Verified TIFF and source record saved: {name}": "已核对 TIFF 并保存来源记录：{name}",
    "Sum verification failed. Check the detector pixels and exposure.": "求和图核对失败。请检查探测器像素与曝光。",
    "The sum exceeds the exact integer range (2^53). Sum fewer frames.": "和值超出精确整数范围（2^53）。请减少求和帧数。",

    "Listed: {n} · Current frame not analysed": "列表 {n} 帧 · 当前帧未能分析",
    "not analysed": "未能分析",
    "{shown}: {reason} (a sum adds the files that follow in the list, of one folder and one format)":
        "{shown}：{reason}（求和只加列表中紧随其后、同一文件夹且同一格式的文件）",
    "the next listed file is in another folder": "列表中的下一个文件在另一个文件夹",
    "the next listed file is of another format": "列表中的下一个文件是另一种格式",
    "the next listed file holds several frames": "列表中的下一个文件含有多帧",
    "the next listed file is not imported": "列表中的下一个文件没有导入",
    "no more files follow in the list": "列表中后面没有更多文件",
    "the file has no more frames to add": "这个文件没有更多可加的帧",
    "the next frame is left out of the selection": "下一帧不在所选的帧里",
    "Save a geometry profile before applying the centre.": "请先保存几何配置，再应用中心。",
    "Curves use beam centre ({x}, {y}) px.": "当前曲线使用的光束中心为 ({x}, {y}) px。",
    "Updating curves for beam centre ({x}, {y}) px …": "正在按光束中心 ({x}, {y}) px 更新曲线…",
    "Could not update the curves: {error}": "无法更新曲线：{error}",
    "Could not save the geometry: {error}": "无法保存几何：{error}",
    "“{name}” was matched to this frame by its detector, and frames from this detector use it: {change}. Save Profile "
    "again to replace it, or enter a new name to keep both.":
        "“{name}”是按探测器自动匹配到这一帧的配置，这台探测器的其他帧也会用它：{change}。再点一次“保存配置”即替换它；"
        "输入新名称则两份都保留。",
    # -- second wave (2026-10-06) ------------------------------------------------------------------
    "reading…": "读取中…",
    "Using geometry “{name}” from the settings file for this selection only.":
        "已载入设置文件中的几何“{name}”，其他数据不会自动匹配这份配置。",
    "Using “{copy}” from the settings file ({distance} mm, λ {wavelength} Å). Local “{name}” is unchanged.":
        "已使用设置文件中的“{copy}”（{distance} mm，λ {wavelength} Å），保留本机原配置“{name}”。",
    "Stop the current task or folder watch before loading settings.": "请先停止当前任务或文件夹监视，再载入设置。",
    "Choose either an Analyze settings file or a .poni file, then check Geometry.":
        "请在分析设置文件和 .poni 文件中选择一个，然后核对几何。",
    "Fitting · pixel centres in qz · {count} pixels": "送至拟合 · 按 qz 选取像素中心 · {count} 个像素",
    "rows {first}–{last}": "第 {first}–{last} 行",
    "Fitting uses detector rows. Edit qz to select by pixel centre.":
        "拟合使用探测器行。编辑 qz 可改为按像素中心选取。",
    "qz {low}–{high} Å⁻¹ by pixel centre": "qz {low}–{high} Å⁻¹（按像素中心选取）",
    "Choose a finite qz interval with a positive width.": "请设置宽度大于零、上下限均为有限值的 qz 区间。",
    "Hidden on screen. Export Curves still saves all cuts.": "已在图中隐藏。导出曲线仍会保存所有切线。",
    "Use band for Fitting": "将此带用于拟合",
    "Wait for the current cut to finish.": "请等待当前切线计算完成。",
    "The cut failed. Check the settings and run it again.": "切线计算失败。请核对设置后重新运行。",
    "No usable pixels in this band. Adjust its qz range first.": "此条带中没有可用像素，请先调整 qz 范围。",
    "The curve changed. Check the first cut before continuing.": "曲线已变化，请先核对第一行切线再继续。",
    "The first cut now uses this band. The original copy is hidden.": "第一行切线已采用此条带，原条带已隐藏。",
    "Load one Analyze settings file at a time.": "请一次只载入一个分析设置文件。",
    "This Analyze settings version is not supported.": "不支持此版本的分析设置。",
    "Invalid instrument profile name.": "仪器配置名无效。",
    "Curves and analysis record saved to {folder}": "曲线和分析记录已保存到 {folder}",
    "Reading {name} …": "正在读取 {name} …",
    "frame {i} of {n}": "第 {i} 帧，共 {n} 帧",
    "frame {i} of {n}, sum of {total} frames": "第 {i} 帧，共 {n} 帧，{total} 帧求和",
    "Detector: {name}": "探测器：{name}",
    "Frame: {rows} × {columns} pixels": "帧：{rows} × {columns} 像素",
    "Frame: {rows} × {columns} pixels, {size} µm pixels": "帧：{rows} × {columns} 像素，像素尺寸 {size} µm",
    "Frames in the file: {n}": "文件中的帧数：{n}",
    "Frames in the file: {n} (showing {i})": "文件中的帧数：{n}（显示第 {i} 帧）",
    "Frames in the file: {n} (showing {i}, sum of {total} frames)": "文件中的帧数：{n}（显示从第 {i} 帧起 {total} 帧之和）",
    "distance {value} mm": "距离 {value} mm",
    "exposure {value} s": "曝光 {value} s",
    "File header: {items}": "文件头：{items}",
    "Files listed: {n}": "列表中的文件：{n}",
    "{name}: {detector}, {shape}.": "{name}：{detector}，{shape}。",
    "{name}: {shape}.": "{name}：{shape}。",
    "{name}: {detector}, {shape}, {frames} frames.": "{name}：{detector}，{shape}，{frames} 帧。",
    "{name}: {shape}, {frames} frames.": "{name}：{shape}，{frames} 帧。",
    "this detector": "此探测器",
    "No geometry yet": "还没有几何",
    "No geometry for {detector} ({shape}) yet. Find a calibration automatically, calibrate from an image of a standard, or enter the values once: they are saved as an instrument profile and used for every such frame.":
        "{detector}（{shape}）还没有几何。可以自动查找标定、用标样图像标定，或输入一次数值：它们会保存为仪器配置，用于每一个这样的帧。",
    "No geometry for {detector} ({shape}) yet. Calibrate from an image of a standard, or enter the values once: they are saved as an instrument profile and used for every such frame.":
        "{detector}（{shape}）还没有几何。可以用标样图像标定，或输入一次数值：它们会保存为仪器配置，用于每一个这样的帧。",
    "Geometry from “{name}”: {detail}.": "几何来自“{name}”：{detail}。",
    "Needs a geometry": "需要几何",
    "Cut set by hand": "手动设置的切线",
    "Cut above the horizon": "样品地平线以上的切线",
    "Could not draw the sources: {error}": "无法绘制来源：{error}",
    "Save q-Map Data": "保存 q 图数据",
    "Could not save the q map: {error}": "无法保存 q 图：{error}",
    "Saved the q map to {name}": "已把 q 图保存到 {name}",
    "{name} — unwrapped": "{name} — 展开图",
    "Unwrapping onto χ–q …": "正在展开到 χ–q …",
    "Could not unwrap the frame: {error}": "无法展开这一帧：{error}",
    "No curves yet: the frame needs a geometry (step 2)": "还没有曲线：这一帧需要几何（第 2 步）",
    "I(χ): no ring selected": "I(χ)：没有选中环",
    "Horizontal cut I(qy)": "水平切线 I(qy)",
    "Vertical cut I(qz)": "垂直切线 I(qz)",
    "q box I(q)": "q 框 I(q)",
    "q box I(2θ)": "q 框 I(2θ)",
    "In-plane sector I(q)": "面内扇区 I(q)",
    "In-plane sector I(2θ)": "面内扇区 I(2θ)",
    "Out-of-plane sector I(q)": "面外扇区 I(q)",
    "Out-of-plane sector I(2θ)": "面外扇区 I(2θ)",
    "Sector I(q)": "扇区 I(q)",
    "Sector I(2θ)": "扇区 I(2θ)",
    "Sector I(χ)": "扇区 I(χ)",
    "Box I(qz)": "框 I(qz)",
    " to ": " 至 ",
    "Circle: the specular-like spot found on this frame at ({x}, {y}) px, which gives αi = {angle}°: check that it "
    "is a reflected beam, not a hot pixel or the edge of the beam stop.":
        "圆圈：在这一帧上找到的类镜面斑，位于 ({x}, {y}) px，由它得到 αi = {angle}°：请确认它是反射光束，而不是热像素或束流挡块的边缘。",
    "Cross: where the specular beam falls for the αi in use, {angle}°.": "十字：按当前使用的 αi（{angle}°）镜面反射光束应落在的位置。",
    "Twice as wide as the standard in-plane and out-of-plane sectors (10° each, under More cut settings): more "
    "intensity for weak rings, less selective in χ": "宽度是标准面内、面外扇区（各 10°，见“更多切线设置”）的两倍：弱环的强度更高，"
    "但对 χ 的选择性较低",
    "Values in Å⁻¹. Centre |q| = {q} Å⁻¹ at χ = {chi}° from the surface normal. Box I(qz) runs up to {z}° from |q|, "
    "Box I(q∥) up to {par}°: beyond 15°, Fit Peaks in a Window gives no L on it.":
        "单位为 Å⁻¹。中心 |q| = {q} Å⁻¹，与表面法线成 χ = {chi}°。框 I(qz) 与 |q| 最多相差 {z}°，框 I(q∥) 最多 {par}°："
        "超过 15° 时，窗口内拟合峰在其上不给出 L。",
    "Box I(q∥)": "框 I(q∥)",
    "No instrument profile for {detector} ({shape}). Calibrate once or enter the geometry to get q curves.":
        "{detector}（{shape}）没有仪器配置。标定一次或输入几何，即可得到 q 曲线。",
    "Profile “{name}” is for {profile_shape} frames; this frame is {shape}.":
        "配置“{name}”用于 {profile_shape} 的帧；这一帧是 {shape}。",
    "{title}: no valid pixels in the cut band.": "{title}：切线带中没有有效像素。",
    "{title}: no valid pixels in this sector.": "{title}：这个扇区中没有有效像素。",
    "Instrument profile “{name}” added from the settings file.": "已从设置文件添加仪器配置“{name}”。",
    "Instrument profile “{name}” is not here: the geometry is matched automatically.": "这里没有仪器配置“{name}”：几何将自动匹配。",
    "Mask file not found, left out: {path}": "找不到掩膜文件，已略过：{path}",
    "Background frame not found, left out: {path}": "找不到背景帧，已略过：{path}",
    "Incidence angle is 0°: the sample horizon equals the beam centre row. Set αi in the geometry for correct qz.":
        "入射角为 0°：样品地平线与光束中心所在行重合。请在几何中设置 αi，才能得到正确的 qz。",
    "The beam centre column lies outside the frame.": "光束中心所在的列在帧之外。",
    "No Yoneda band found; the horizontal cut sits just above the horizon.": "未找到 Yoneda 带；水平切线位于样品地平线稍上方。",
    "No diffraction ring found for I(χ); drag a q window to choose one.": "没有找到用于 I(χ) 的衍射环；拖动一个 q 窗口来选择。",
    "Rectangle: x {x}, y {y}": "矩形：x {x}，y {y}",
    "Polygon ({n} points): x {x}, y {y}": "多边形（{n} 个点）：x {x}，y {y}",
    "No frame loaded": "未载入帧",
    "{frame} · no geometry": "{frame} · 没有几何",
    "profile “{name}” (matched)": "配置 “{name}”（自动匹配）",
    "from {file}": "来自 {file}",
    "Open detector frames": "打开探测器帧",
    "Open a folder of detector frames": "打开探测器帧所在的文件夹",
    "Analysing {name} …": "正在分析 {name} …",
    "Could not analyse the frame: {error}": "无法分析这一帧：{error}",
    "Open the curve in Fitting (q in Å⁻¹). GISAXS: the horizontal cut, {half}; GIWAXS: I(q). The arrow chooses the half.":
        "在拟合中打开曲线（q 以 Å⁻¹ 为单位）。GISAXS：水平切线，{half}；GIWAXS：I(q)。箭头选择用哪一半。",
    "Running…": "运行中…",
    "The automatic analysis stopped: {error}": "自动分析已停止：{error}",
    "{n} files listed: Build Map stacks the chosen curve of every frame.": "已列出 {n} 个文件：“生成热图”把每一帧所选的曲线叠在一起。",
    "{n} frames listed: Build Map stacks the chosen curve of every frame.": "已列出 {n} 帧：“生成热图”把每一帧所选的曲线叠在一起。",
    "No frame gave the curve: {reasons}": "没有一帧得到这条曲线：{reasons}",
    "Series map: {n} frames of {curve}": "序列热图：{curve}，{n} 帧",
    "Series map: {n} frames of {curve}; {failed} failed: {names}": "序列热图：{curve}，{n} 帧；{failed} 帧失败：{names}",
    "{curve} — {n} frames": "{curve} — {n} 帧",
    "Frame {n}: {label}": "第 {n} 帧：{label}",
    "I at {axis} = {centre} ± {half}": "{axis} = {centre} ± {half} 处的 I",
    "Peak in {low}–{high}": "{low}–{high} 内的峰",
    "Could not export the peak table: {error}": "无法导出峰表：{error}",
    "frame {n} ({label})": "第 {n} 帧（{label}）",
    "Export Peak Table": "导出峰表",
    "Export Series Map": "导出序列热图",
    "Save Series Map": "保存序列热图",
    "Could not export the map: {error}": "无法导出热图：{error}",
    "Could not save the figure: {error}": "无法保存图：{error}",
    "{rows} frames × {points} points. Click or drag the horizontal band to pick a frame, drag the vertical band (and its edges) to pick a {axis} window; use the button above the map to show its image.":
        "{rows} 帧 × {points} 个点。点击或拖动水平带选择一帧，拖动竖直带（及其边缘）选择 {axis} 窗口；用热图上方的按钮显示这一帧的原图。",
    "A difference near one {axis} in a few points is the detector: mask it in the Mask step.":
        "只在某个 {axis} 附近几个点上的差别来自探测器：请在掩膜步骤里把它遮掉。",
    "Exported {done}/{total} frames to {folder} in {seconds} s": "已导出 {done}/{total} 帧到 {folder}，用时 {seconds} s",
    "Exported {done}/{total} frames to {folder} in {seconds} s; failed: {names}":
        "已导出 {done}/{total} 帧到 {folder}，用时 {seconds} s；失败：{names}",
    "Could not open the series in Fitting: {error}": "无法在拟合中打开序列：{error}",
    "Batch {done}/{total}": "批量 {done}/{total}",
    "Batch {done}/{total}: {name} …": "批量 {done}/{total}：{name} …",
    "Click the direct-beam position on the image (Esc cancels).": "在图像上点击直射束的位置（Esc 取消）。",
    "Beam centre ({x}, {y}) px for this session; Beam centre ▸ Save to Profile keeps it for good.":
        "本次会话的光束中心为 ({x}, {y}) px；光束中心 ▸ 保存到配置 可以长期保留。",
    "Could not refine the beam centre: {error}": "无法细化光束中心：{error}",
    "Centre moved this session: x {x0} → {x1}, y {y0} → {y1} px": "本次会话中光束中心已移动：x {x0} → {x1}，y {y0} → {y1} px",
    "Centre x {x0} → {x1} px (this session)": "光束中心 x {x0} → {x1} px（本次会话）",
    "Centre y {y0} → {y1} px (this session)": "光束中心 y {y0} → {y1} px（本次会话）",
    "Too few structured measured pixels pair up to locate a symmetry axis.": "成对且有结构的实测像素太少，无法定位对称轴。",
    "The horizontal cut is not sufficiently mirror-symmetric to locate a centre.": "水平切线的左右对称性不足，无法定位中心。",
    "The horizontal cut has several similarly supported symmetry axes.": "水平切线存在多个可信程度相近的对称轴。",
    "The coarse symmetry axis could not be refined reliably; check the cut band and masks.": "无法可靠精修粗定位的对称轴；请检查切带与掩膜。",
    "The valid-pixel mask must match the frame shape.": "有效像素掩膜的尺寸必须与图像一致。",
    "The initial beam centre must be finite.": "初始光束中心必须是有限数值。",
    "Finding the beam centre: automatic coarse search, then fine refinement …": "正在寻找光束中心：先自动粗定位，再精修…",
    "Cancel Centre Search": "取消中心搜索",
    "Beam centre search cancelled.": "已取消光束中心搜索。",
    "Beam centre x: coarse {coarse} → refined {fine} px (this session). Numerical tolerance {tolerance} px; this is not measured accuracy.":
        "光束中心 x：粗定位 {coarse} → 精修 {fine} px（本次会话）。数值容差 {tolerance} px；这不代表测量精度。",
    "Beam centre back to the instrument profile.": "光束中心已恢复为仪器配置中的值。",
    "Could not save the beam centre: {error}": "无法保存光束中心：{error}",
    "Saved beam centre ({x}, {y}) px to profile “{name}”.": "已把光束中心 ({x}, {y}) px 保存到配置“{name}”。",
    "Beam {x}, {y} px · {source}": "光束 {x}, {y} px · {source}",
    "Beam {x}, {y} px": "光束 {x}, {y} px",
    "Beam Centre": "光束中心",
    "Direct-beam position in detector pixels: x from the left edge, y from the top edge of the image as shown.":
        "直射束在探测器像素中的位置：x 从图像左边缘算起，y 从所显示图像的上边缘算起。",
    "Cannot write next to the data ({error}); export to…": "无法写到数据旁边（{error}）；导出到…",
    "Saved {files} to {folder}": "已保存 {files} 到 {folder}",
    "Exported {n} files to {folder}": "已导出 {n} 个文件到 {folder}",
    "Files: {names}": "文件：{names}",
    "{names} and {n} more": "{names}，另有 {n} 个",
    "Save Image": "保存图像",
    "Could not save the image: {error}": "无法保存图像：{error}",
    "Show the q map or the cake to save it as data.": "请先显示 q 图或展开图，才能把它保存为数据。",
    "Save Cake Data": "保存展开图数据",
    "Could not save the cake: {error}": "无法保存展开图：{error}",
    "The plot shows no curve.": "这张图没有曲线。",
    "Save the Curves of the Plot": "保存这张图的曲线",
    "Could not save the curves: {error}": "无法保存曲线：{error}",
    "Saved {n} files": "已保存 {n} 个文件",
    "Could not save the plot: {error}": "无法保存曲线图：{error}",
    "Save Image and Plots": "保存图像和曲线图",
    "Save Image and Plots as One Figure…": "图像和曲线图合成一张图…",
    "The image as shown and both plots in one figure two columns wide, panels (a) to (c)":
        "当前显示的图像和两个曲线图合成一张双栏宽的图，分图 (a) 到 (c)",
    "Could not open the curve in Fitting: {error}": "无法在拟合中打开曲线：{error}",
    "Opened {name} in Fitting.": "已在拟合中打开 {name}。",
    "Watch a folder for new frames": "监视文件夹中的新帧",
    "Watching {folder} for new frames …": "正在监视 {folder} 中的新帧 …",
    "Stopped watching.": "已停止监视。",
    "Auto-export of {name} failed: {error}": "{name} 的自动导出失败：{error}",
    "Click two opposite corners on the image (Esc cancels).": "在图像上点击两个对角（Esc 取消）。",
    "Click the corners on the image; double-click or Enter closes the polygon, Esc cancels.":
        "在图像上依次点击各角；双击或回车闭合多边形，Esc 取消。",
    "Mask added: {shape}": "已添加掩膜：{shape}",
    "Mask file: {name}": "掩膜文件：{name}",
    "Save Masks": "保存掩膜",
    "Load Masks": "载入掩膜",
    "Could not read the masks: {error}": "无法读取掩膜：{error}",
    "Masks loaded from {name}": "已从 {name} 载入掩膜",
    "Background frame": "背景帧",
    "Saved instrument profile “{name}”.": "已保存仪器配置“{name}”。",
    "Save the detector geometry of the former Cut & Fitting page as the instrument profile of this detector:\n{geometry}":
        "把旧版“切线与拟合”页面的探测器几何保存为该探测器的仪器配置：\n{geometry}",
    "No previous geometry is stored; enter the geometry instead.": "没有保存过之前的几何；请改为输入几何。",
    "Use previous geometry": "使用之前的几何",
    "Save profile “{name}” with the geometry of the former Cut & Fitting page?\n\n{geometry}":
        "用旧版“切线与拟合”页面的几何保存配置“{name}”？\n\n{geometry}",
    "Open a frame first; the geometry is edited for its detector.": "请先打开一帧；几何是针对它的探测器编辑的。",
    "Delete profile": "删除配置",
    "Delete instrument profile “{name}”?": "删除仪器配置“{name}”？",
    "Deleted instrument profile “{name}”.": "已删除仪器配置“{name}”。",
    "Could not save the Analyze preferences: {error}": "无法保存分析页的偏好设置：{error}",
    "D = {distance} mm, λ = {wavelength} Å, αi = {incidence}°,\nbeam centre ({x}, {y}) px, pixel {px} × {py} µm":
        "D = {distance} mm，λ = {wavelength} Å，αi = {incidence}°，\n光束中心 ({x}, {y}) px，像素 {px} × {py} µm",
    "No ring stands out in I(q): set the q range of the new region.": "I(q) 中没有突出的环：请设置新区域的 q 范围。",
    "{name} added: drag it on the Cake view, or change it in the list.": "已添加 {name}：在展开图上拖动它，或在列表中修改。",
    "Show Cake": "显示展开图",
    "{name} added": "已添加 {name}",
    "{name} added — {note}": "已添加 {name} — {note}",
    "Beam centre = direct beam in pixels, pixel j spanning [j, j+1] (the centre of the first pixel is 0.5). The profile is used for every frame from this detector with this size.":
        "光束中心 = 直射束的像素位置，第 j 个像素覆盖 [j, j+1]（第一个像素的中心是 0.5）。这个配置会用于该探测器、该尺寸的每一帧。",
    "Profile name": "配置名称",
    "Sample–detector distance": "样品–探测器距离",
    "Pixel size x": "像素尺寸 x",
    "Pixel size y": "像素尺寸 y",
    "Beam centre x": "光束中心 x",
    "Beam centre y": "光束中心 y",
    "{name}: {note}": "{name}：{note}",
    "Open a frame with a geometry first.": "请先打开一个有几何的帧。",
    "Open a frame with an instrument profile first.": "请先打开一个有仪器配置的帧。",
    "Figure export is not available in this session.": "本次会话中不能导出图。",
    ("Remove every file from the list and forget the sample's settings: the αi typed, ψ, the film's critical "
     "angle, the background frame and the normalisation (the next data set is often another sample). One file: "
     "select it and press Delete, or right-click it"):
        "从列表中移除所有文件，并清除样品的设置：输入的 αi、ψ、薄膜的临界角、背景帧和归一化（下一组数据常常是另一个样品）。"
        "移除一个文件：选中后按 Delete，或右键单击它",
    "Remove the mask selected in the list above (or press Delete in the list)": "删除上面列表中选中的掩膜（或在列表中按 Delete）",
    "Tick a region to show its curves and outline; select it to change it below. Delete removes a region you added":
        "勾选区域以显示其曲线和轮廓；选中后可在下方修改。按 Delete 删除你添加的区域",
    "Remove from List": "从列表中移除",
    "Copy Path": "复制路径",
    "A batch is running: remove files from the list when it is done.": "批处理正在运行：请在它结束后再从列表中移除文件。",
    "File {n} of {total} in the list — Page Up / Page Down show the previous / next one":
        "列表中的第 {n} 个文件，共 {total} 个 — Page Up / Page Down 显示上一个 / 下一个",
    "Copied the path of {name}": "已复制 {name} 的路径",
    "Removed {name} from the list": "已从列表中移除 {name}",
    "Map of the earlier list ({n} frames) — Build Map again without the removed file":
        "这是之前列表的热图（{n} 帧）——再点“生成热图”以去掉已移除的文件",
    "Change along the series: needs a map of three frames or more": "沿序列的变化：需要至少三帧的热图",
    "Region {name}: the q range is empty.": "区域 {name}：q 范围为空。",
    "Region {name}: the χ range is empty.": "区域 {name}：χ 范围为空。",
    "A rectangle mask needs two corners.": "矩形掩膜需要两个角。",
    "A polygon mask needs at least three vertices.": "多边形掩膜至少需要三个顶点。",
    "This needs a GIWAXS frame with a geometry.": "这需要一个有几何的 GIWAXS 帧。",
    "Cut regions need a GIWAXS frame with a geometry.": "切线区域需要一个有几何的 GIWAXS 帧。",
    "The unwrapped view needs a GIWAXS frame with a geometry.": "展开图需要一个有几何的 GIWAXS 帧。",
    "No valid pixels above the horizon to unwrap.": "样品地平线以上没有可展开的有效像素。",
    # -- release 0.1.0 (2026-10-13) ----------------------------------------------------------------
    "Frame subtracted from every analysed frame": "从每一帧中扣除的帧",
    "Stop subtracting the background": "不再扣除背景",
    "frame − scale × background (e.g. the exposure-time ratio)": "帧 − 系数 × 背景（例如曝光时间之比）",
    "Frame of a NeXus background file": "NeXus 背景文件中的第几帧",
    "Also ignore pixels this close to detector gaps and bad pixels, which often read wrong and show up as spikes in cuts. Remembered between sessions.":
        "同时忽略离探测器缝隙和坏像素这么近的像素：它们的读数常常不准，会在切线上形成尖峰。下次启动时仍然保留。",
    "Half width of the in-plane sectors around χ = ±90°": "χ = ±90° 附近面内扇区的半宽",
    "Half width of the out-of-plane sector around χ = 0°": "χ = 0° 附近面外扇区的半宽",
    "I(q) axis": "I(q) 的横轴",
    "I(q) over a χ range, and I(χ) over its q range": "一段 χ 范围内的 I(q)，以及它的 q 范围内的 I(χ)",
    "I(qz) and I(q∥) inside a q∥–qz rectangle: tick it and type its edges below, or drag it on the q map":
        "q∥–qz 矩形内的 I(qz) 和 I(q∥)：勾选后在下面输入四条边，或在 q 图上拖动它",
    "No map yet": "还没有热图",
    "The map shows the chosen curve of every frame as intensity against frame and q. A Batch Export fills it as it goes.":
        "热图把每一帧所选的曲线显示为强度随帧和 q 的变化。批量导出会边导出边填充它。",
    "Mask not loaded: {error}": "未载入掩膜：{error}",
    "The mask {name} is {mask_shape}; the frame is {shape}. Clear it (Mask & corrections ▸ Clear Masks) or load the "
    "mask of this detector.":
        "掩膜 {name} 的大小是 {mask_shape}；这一帧是 {shape}。请清除它（掩膜与校正 ▸ 清除掩膜），或载入这台探测器的掩膜。",
    "The mask {name} is {mask_shape}; the frame is {shape}.": "掩膜 {name} 的大小是 {mask_shape}；这一帧是 {shape}。",
    "{name} is not a GIMaP masks file (it is not valid JSON).": "{name} 不是 GIMaP 掩膜文件（不是有效的 JSON）。",
    "{name} is not a GIMaP masks file (it has no masks list).": "{name} 不是 GIMaP 掩膜文件（里面没有掩膜列表）。",
    "{name} is not there any more (moved or deleted).": "{name} 已经不在那里了（被移动或删除）。",
    "{name} cannot be opened: {error}.": "无法打开 {name}：{error}。",
    "{name} is empty (0 bytes) — it may still be being written, or the copy failed.":
        "{name} 是空的（0 字节）——可能还在写入，或者复制失败了。",
    "{name} cannot be read: no permission (is it open in another program?).": "无法读取 {name}：没有权限（它是否正被别的程序打开？）。",
    "{name} has fewer frames than asked for ({error}).": "{name} 的帧数比要读的少（{error}）。",
    "{name} is not a detector image GIMaP can read (CBF, TIFF, EDF or NeXus).":
        "{name} 不是 GIMaP 能读取的探测器图像（CBF、TIFF、EDF 或 NeXus）。",
    "{name} looks damaged or incomplete (the NeXus/HDF5 file could not be opened) — if it is still being written, try again later.":
        "{name} 看起来已损坏或不完整（NeXus/HDF5 文件无法打开）——如果它还在写入，请稍后再试。",
    "{name} could not be read as TIFF. Check that the copy is complete or choose another frame. Reader details ({error}).":
        "无法按 TIFF 读取 {name}。请核对文件是否复制完整，或选择另一帧。读取详情（{error}）。",
    "{name} could not be read ({error}).": "无法读取 {name}（{error}）。",
    "No curves: this frame could not be analysed": "没有曲线：这一帧无法分析",
    # Solid angle and polarisation left off (Mask step, bindings/correction_spread.py)
    "Not corrected for solid angle and polarisation: they would change intensities by up to {change} between "
    "points of the curves here. Peak positions, widths and f are unaffected. To compare peak areas far apart "
    "in q, or in-plane with out-of-plane, <a href=\"on\">turn them on</a>.":
        "未做立体角和偏振校正：在这里各曲线的点之间，它们会使强度最多改变 {change}。"
        "峰位、峰宽和 f 不受影响。若要比较 q 相距较远的峰面积，或比较面内与面外，"
        "请<a href=\"on\">打开这两项校正</a>。",
    "Not corrected for the solid angle: it would change intensities by up to {change} between points of the "
    "curves here. Peak positions, widths and f are unaffected. To compare peak areas far apart in q, "
    "<a href=\"on\">turn it on</a>.":
        "未做立体角校正：在这里各曲线的点之间，它会使强度最多改变 {change}。"
        "峰位、峰宽和 f 不受影响。若要比较 q 相距较远的峰面积，请<a href=\"on\">打开此项校正</a>。",
    "Not corrected for polarisation: it would change intensities by up to {change} between points of the "
    "curves here. Peak positions, widths and f are unaffected. To compare peak areas far apart in q, or "
    "in-plane with out-of-plane, <a href=\"on\">turn it on</a>.":
        "未做偏振校正：在这里各曲线的点之间，它会使强度最多改变 {change}。"
        "峰位、峰宽和 f 不受影响。若要比较 q 相距较远的峰面积，或比较面内与面外，"
        "请<a href=\"on\">打开此项校正</a>。",
    "not corrected (up to {change})": "未校正（最多 {change}）",
    "Now corrected for solid angle and polarisation, factor {factor}.": "已做立体角和偏振校正，偏振因子 {factor}。",
    "Now corrected for the solid angle.": "已做立体角校正。",
    "Now corrected for polarisation, factor {factor}.": "已做偏振校正，偏振因子 {factor}。",
    "a factor of {value}": "{value} 倍",
    # -- the background frame's scale (bindings/background_scale.py, domain/background_scale.py)
    "The background frame was measured with {background}, this frame with {sample}: Scale 1 subtracts "
    "{share} of the background this frame holds. <a href=\"auto\">Use the {what}</a>.":
        "背景帧的测量条件是 {background}，这一帧是 {sample}：比例 1 扣除的是这一帧所含背景的 {share}。"
        "<a href=\"auto\">改用{what}</a>。",
    "This frame is a sum of {frames} frames and the headers give no exposure times: Scale 1 subtracts one "
    "background frame. Enter the background's Scale under Corrections (for example {frames}).":
        "这一帧由 {frames} 帧相加而成，文件头没有曝光时间：比例 1 只扣除一帧背景。请在“校正”中输入背景的比例"
        "（例如 {frames}）。",
    "background scale 1, dose ratio {ratio}": "背景比例 1，剂量比 {ratio}",
    "The background frame was measured with {background}, this frame with {sample}, and the transmissions are "
    "T = {sample_t}, T_B = {background_t}: Scale 1 subtracts {share} of the background this frame holds. "
    "<a href=\"auto\">Use the {what} times T / T_B</a>.":
        "背景帧的测量条件是 {background}，这一帧是 {sample}，透射率 T = {sample_t}、T_B = {background_t}：比例 1 扣除的是"
        "这一帧所含背景的 {share}。<a href=\"auto\">改用{what}乘以 T / T_B</a>。",
    "This frame is in transmission and neither the sample's transmission T nor the background's T_B is set: the "
    "background behind the sample is attenuated by T / T_B, which the scale leaves out. Enter T under Mask & "
    "corrections ▸ Normalisation ▸ Transmission T and T_B in Background transmission T_B below the background's Scale (1 for air or "
    "the empty beam, else the empty cell's or the buffer's); Auto then scales by the dose ratio times T / T_B.":
        "这一帧是透射测量，但样品的透射率 T 和背景的 T_B 都没有设置：样品后面的背景被衰减 T / T_B，而比例没有计入。"
        "请在 掩膜与校正 ▸ 归一化 ▸ 透射率 T 中输入 T，在背景“比例”下方的 背景透射率 T_B 中输入 T_B（空气或空光束为 1，否则为空样品池或"
        "缓冲液的透射率）；“自动”随后按剂量比乘以 T / T_B 缩放。",
    "The sample's transmission T = {sample_t} is set, the background's T_B is not: enter it in Background transmission T_B "
    "below the background's Scale (1 for air or the empty beam, else the empty cell's or the buffer's); Auto then scales by the dose "
    "ratio times T / T_B.":
        "样品的透射率 T = {sample_t} 已设置，背景的 T_B 没有：请在背景“比例”下方的 背景透射率 T_B 中输入（空气或空光束为 1，否则为空样品池"
        "或缓冲液的透射率）；“自动”随后按剂量比乘以 T / T_B 缩放。",
    "The background's transmission T_B = {background_t} is set, the sample's T is not: enter it under Mask & "
    "corrections ▸ Normalisation ▸ Transmission T; Auto then scales by the dose ratio times T / T_B.":
        "背景的透射率 T_B = {background_t} 已设置，样品的 T 没有：请在 掩膜与校正 ▸ 归一化 ▸ 透射率 T 中输入；"
        "“自动”随后按剂量比乘以 T / T_B 缩放。",
    "This frame is in transmission and the headers give no dose ratio: Scale 1 subtracts the background as if "
    "this frame and the background had the same dose and T = T_B. Enter Scale = dose ratio × T / T_B (T the "
    "sample's, T_B the background measurement's transmission, both against the empty beam).":
        "这一帧是透射测量，文件头没有剂量比：比例 1 相当于假设这一帧与背景剂量相同且 T = T_B。请输入 比例 = 剂量比 × "
        "T / T_B（T 为样品的、T_B 为背景测量的透射率，都相对空光束）。",
    "With the transmissions entered, T / T_B = {factor}.": "按已输入的透射率，T / T_B = {factor}。",
    "background scale 1, expected {ratio} (dose ratio × T / T_B)": "背景比例 1，应为 {ratio}（剂量比 × T / T_B）",
    "transmission T or T_B of the background not set": "未设置透射率 T 或背景的 T_B",
    "background scale 1 in transmission without a dose ratio": "透射测量没有剂量比时用背景比例 1",
    "Background × {ratio} from the {what} ({detail}) and the transmissions T / T_B = {sample_t} / {background_t}.":
        "背景 × {ratio}，取自{what}（{detail}）和透射率 T / T_B = {sample_t} / {background_t}。",
    "Dose ratio from the {what} times T / T_B = {sample_t} / {background_t}: {ratio}.":
        "{what}给出的剂量比乘以 T / T_B = {sample_t} / {background_t}：{ratio}。",
    "The background is now scaled by each frame's dose ratio times T / T_B; this frame: × {ratio}.":
        "背景现在按每帧的剂量比乘以 T / T_B 缩放；这一帧：× {ratio}。",
    "background scale 1 for a sum of {frames}": "{frames} 帧之和用背景比例 1",
    "After the background, the curve {curve} lies below zero at {name} = {start}–{end}{unit} ({points} points in a "
    "row, down to {lowest} σ): the background subtracted holds more than this frame there. Check the background's "
    "Scale{what} and that the background was measured like this frame.":
        "扣除背景后，曲线 {curve} 在 {name} = {start}–{end}{unit} 处低于零（连续 {points} 个点，最低 {lowest} σ）："
        "那里扣除的背景比这一帧所含的多。请检查背景的比例{what}，以及背景是否与这一帧在相同条件下测得。",
    " (dose ratio, T and T_B)": "（剂量比、T 和 T_B）",
    " Particles in a solvent displace some of it: a small negative constant at high q is real, and Fitting's "
    "Background may then lie below zero.":
        "溶剂中的颗粒会排开一部分溶剂：高 q 处略低于零的常数是真实的，这时拟合中的背景（Background）可以低于零。",
    " In grazing incidence the film attenuates the substrate's scattering, so a substrate frame subtracted whole is "
    "too much; a different αi also moves the Yoneda band.":
        "掠入射下薄膜会衰减衬底的散射，整帧扣除衬底帧会扣得过多；αi 不同也会移动 Yoneda 带。",
    "curve below zero after the background": "扣除背景后曲线低于零",
    "Background × {ratio} from the {what} ({detail}).": "背景 × {ratio}，取自{what}（{detail}）。",
    "The scale Auto uses for this frame. Where the headers give no dose ratio, {scale} is used: untick Auto to "
    "change it.": "自动比例用于此帧的比例。文件头没有剂量比时使用 {scale}：取消勾选“自动”即可修改。",
    "Auto: no dose ratio, {why}: Scale {scale} is used.": "自动：没有剂量比，{why}：使用比例 {scale}。",
    "Dose ratio from the {what}: {ratio}.": "{what}给出的剂量比：{ratio}。",
    "The background is now scaled by each frame's dose ratio; this frame: × {ratio}.":
        "背景现在按每帧的剂量比缩放；这一帧：× {ratio}。",
    "exposure ratio": "曝光时间之比",
    "monitor ratio": "监视器之比",
    "exposure and monitor ratio": "曝光时间与监视器之比",
    "the background frame's header gives no exposure time": "背景帧的文件头没有曝光时间",
    "this frame's header gives no exposure time": "这一帧的文件头没有曝光时间",
    "the background frame's header has no monitor {key}": "背景帧的文件头没有监视器 {key}",
    "this frame's header has no monitor {key}": "这一帧的文件头没有监视器 {key}",
    # -- refraction in Fit Peaks in a Window (application/peak_window.py)
    "q is not corrected for refraction in the film: at αi = {angle}° a critical angle up to {critical}° "
    "(common at this wavelength) can make q_z too large by up to {shift} Å⁻¹, {percent} % of q = {q} Å⁻¹ "
    "if this peak lies along the surface normal, and d too small by as much. Set the film's αc under "
    "Mask & corrections ▸ Corrections ▸ Refraction in the film, αc, then Fit again.":
        "q 没有做薄膜内的折射校正：在 αi = {angle}° 时，临界角最大 {critical}°（这一波长下常见的薄膜）可使 q_z 偏大最多 "
        "{shift} Å⁻¹，若此峰沿表面法线，相当于 q = {q} Å⁻¹ 的 {percent} %，d 也偏小同样多。请在 掩膜与校正 › 校正 › "
        "薄膜内的折射，αc 中设置薄膜的 αc，然后重新拟合。",
    "q is not corrected for refraction in the film: at αi = {angle}° a critical angle up to {critical}° (common at "
    "this wavelength) can make q too large by up to {shift} Å⁻¹ at |χ| = {chi}°, the nearest this cut comes to the "
    "surface normal, {percent} % of q = {q} Å⁻¹, and d too small by as much. Set the film's αc under Mask & "
    "corrections ▸ Corrections ▸ Refraction in the film, αc, then Fit again.":
        "q 没有做薄膜内的折射校正：在 αi = {angle}° 时，临界角最大 {critical}°（这一波长下常见的薄膜）可使 q 在 |χ| = "
        "{chi}°（这条切线最接近表面法线处）偏大最多 {shift} Å⁻¹，相当于 q = {q} Å⁻¹ 的 {percent} %，d 也偏小同样多。请在 "
        "掩膜与校正 › 校正 › 薄膜内的折射，αc 中设置薄膜的 αc，然后重新拟合。",
    "q_z corrected for refraction in the film (αc = {critical}°).": "q_z 已做薄膜内的折射校正（αc = {critical}°）。",
    "q_z corrected for refraction in the film (αc = {critical}°). αi = {angle}° is below αc: the incident wave is "
    "evanescent in the film and reaches only its top nanometres (a few well below αc, tens just below it), so these "
    "peaks come from the top of the film, and q_z has no incident term.":
        "q_z 已做薄膜内的折射校正（αc = {critical}°）。αi = {angle}° 低于 αc：入射波在膜内是倏逝波，只进入薄膜顶部的"
        "纳米深度（远低于 αc 时几纳米，略低于 αc 时几十纳米），所以这些峰来自薄膜表层，q_z 中也没有入射一侧的项。",
}

__all__ = ["ANALYZE_RUNTIME_ZH"]
