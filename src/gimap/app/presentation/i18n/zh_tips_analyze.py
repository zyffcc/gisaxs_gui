"""Chinese for Analyze (with Run Automatic Analysis, Batch Export, Geometry…): the shorter on-screen texts and the tooltips
that took over the explanations which used to stand under the controls (2026-11 small-text review)."""

TIPS_ANALYZE_ZH = {
    "Ticks control the plot. Export Curves includes hidden regions.": "勾选只控制图中显示。导出曲线时也包含隐藏区域。",
    "Hidden regions were included.": "已包含隐藏区域。",
    "All azimuths. χ is 0° to the right and 90° up.": "覆盖所有方位。χ 向右为 0°，向上为 90°。",
    "Radial bins: {n} → {points} points. Adjust in More cut settings.":
        "径向分箱：{n} → {points} 个点。在“更多切线设置”中调整。",
    "Sparse bins can merge. Empty bins are omitted.": "稀疏分箱可能合并，空分箱省略。",
    "Horizontal ±": "水平方向 ±",
    "Add left + right": "分别提取左右",
    "Add two separate horizontal cuts. Enter the angle above and below each side.":
        "输入水平线上下各取的角度，分别生成左侧和右侧两条切线。",
    "Enter a half angle from 0.5° to 89.9° with at most one decimal place.":
        "请输入 0.5° 到 89.9° 的半角，最多一位小数。",
    "Choose the point on the detector or cake to resolve its q.": "请在探测器图或展开图中选点，以确定 q。",
    "Fold the upper and lower halves onto |χ|.": "把上下两侧折叠到 |χ|。",
    # -- the command bar, the Data step, the plots -------------------------------------------------------------
    "No data yet": "还没有数据",
    "Open or drop detector frames (CBF, NeXus/HDF5, TIFF, EDF) or a folder.":
        "打开或拖入探测器帧（CBF、NeXus/HDF5、TIFF、EDF）或文件夹。",
    "Pixel size {size} µm": "像素尺寸 {size} µm",
    "1 frame imported": "已导入 1 帧",
    "I(q): full ring and sectors": "I(q)：整环与扇区",
    # the cursor readout of a GIWAXS frame (bindings/display.py): the 2θ of the same spacing on a lab diffractometer
    "lab XRD (Cu Kα): 2θ = {angle}°": "实验室 XRD（Cu Kα）：2θ = {angle}°",
    # -- Geometry, Mask, Cuts ----------------------------------------------------------------------------------------
    "Instrument profile: the detector geometry used for q — distance, beam centre, wavelength, αi":
        "仪器配置：用于计算 q 的探测器几何——距离、光束中心、波长、αi",
    "Drag the cyan cross on the image to move the centre; the change holds for every file of this detector until "
    "Back to Profile Centre (Save to Profile keeps it).":
        "拖动图上的青色十字来移动中心；在“回到配置中的中心”之前，这一改动对这个探测器的所有文件有效"
        "（“保存到配置”会永久保留）。",
    "Pixels without data — detector gaps, bad pixels, your masks — are left out of every curve before any cut; "
    "the corrections below apply to the whole frame.":
        "没有数据的像素（探测器缝隙、坏像素、你的掩膜）在任何切线之前就从每条曲线中排除；下面的校正作用于整帧。",
    "Valid raw intensity:": "有效原始强度：",
    "Pixels whose raw value is outside Min–Max are ignored": "原始值在最小–最大范围之外的像素被忽略",
    "The horizontal cut at the Yoneda band gives the in-plane structure, the vertical cut the out-of-plane one. "
    "Make left and right symmetric before averaging the halves. Drag the orange band on the image to move the "
    "horizontal cut (its edges change its height), or double-click a column to move the vertical cut.":
        "Yoneda 带处的水平切线给出面内结构，垂直切线给出面外结构。先使左右对称，再对两半取平均。"
        "拖动图上的橙色带移动水平切线（拖动边缘可改变高度），或双击某一列移动垂直切线。",
    "Every χ above the horizon; its bins and the q or 2θ axis: More cut settings.":
        "地平线以上所有 χ；分箱和 q 或 2θ 坐标在“更多切线设置”里。",
    # -- Export --------------------------------------------------------------------------------------------------------
    "The detector image or q map as shown, with a colour bar (PNG, TIFF, SVG, PDF), to a file you choose.":
        "按当前显示保存探测器图像或 q 图，带色标（PNG、TIFF、SVG、PDF），保存到你选的文件。",
    "The intensity on a regular q grid (qy–qz or q∥–qz) as a CSV table with its axes, to a file you choose.":
        "规则 q 网格（qy–qz 或 q∥–qz）上的强度，带坐标轴的 CSV 表，保存到你选的文件。",
    "The upper and lower plots as figures one column wide, or with the image as one figure two columns wide, to a "
    "file you choose.":
        "上下两个曲线图各存为单栏宽的图，或与图像合成一张双栏宽的图，保存到你选的文件。",
    # -- the Series tab --------------------------------------------------------------------------------------------
    "Several frames needed: list more files, open a folder or a multi-frame NeXus file.":
        "需要多帧：列出更多文件、打开文件夹或多帧 NeXus 文件。",
    # -- Batch Export ------------------------------------------------------------------------------------------------
    "Curves to save:": "要保存的曲线：",
    "For the tables of all frames, the per-frame curves and the NXcanSAS files": "用于所有帧的表格、逐帧曲线和 NXcanSAS 文件",
    "A fit takes one curve on |qy|: the mean of the two halves of the horizontal cut, or one half — never both "
    "halves together. Fitting ▸ In-situ series starts with this choice. Used when the curve for Fitting is saved "
    "(Data, above) or a particle model is fitted (below).":
        "拟合只用 |qy| 上的一条曲线：水平切线两半的平均，或其中一半——不会把两半放在一起拟合。拟合 ▸ 原位序列 "
        "从这个选择开始。保存拟合用曲线（上方“数据”）或拟合颗粒模型（下方）时才用到。",
    # -- Geometry… -------------------------------------------------------------------------------------------------
    "Beam centre in pixels of the image as shown: x from the left, y from the top; first pixel's centre 0.5.":
        "光束中心按所显示图像的像素：x 从左、y 从上算起；第一个像素的中心是 0.5。",
    "Beam centre in pixels of the image as shown ({width}×{height}): x from the left, y from the top; first pixel's "
    "centre 0.5. A y counted from the bottom edge is {height} − y here.":
        "光束中心按所显示图像（{width}×{height}）的像素：x 从左、y 从上算起；第一个像素的中心是 0.5。"
        "从下边缘算起的 y 在这里换算为 {height} − y。",
    "Beam centre = direct beam in pixels, pixel j spanning [j, j+1] (the centre of the first pixel is 0.5).":
        "光束中心 = 直射束的像素位置，第 j 个像素覆盖 [j, j+1]（第一个像素的中心是 0.5）。",
    "Use this centre for this session and redraw the curves": "在本次会话中使用这个中心并重画曲线",
    "Save all geometry values for this detector: the profile is used for every frame from this detector with this size":
        "保存此探测器的全部几何参数：这个配置会用于该探测器、该尺寸的每一帧",
    # -- Run Automatic Analysis: the Results step and tab ---------------------------------------------------------------
    "Beamtime notes (optional)": "束线时笔记（可选）",
    "αi, energy, pixel size and where the calibration is — whatever you know.":
        "αi、能量、像素尺寸、标定文件在哪——知道什么就写什么。",
    "q, FWHM in Å⁻¹ · d in Å · L in nm (Scherrer, a lower bound)": "q、FWHM：Å⁻¹ · d：Å · L：nm（Scherrer 下限）",
    "L is a lower bound: the instrument and the beam footprint widen every peak. Fit Peaks in a Window (Analyze menu) "
    "removes both when you give the instrument's FWHM, the beam height and the sample length.":
        "L 是下限：仪器和光斑足迹会使每个峰变宽。给出仪器半高宽、光束高度和样品长度后，“窗口内拟合峰”（分析菜单）会去除这两项。",
    "Phases are not assigned automatically: ask the AI or compare q with the lines of your material. Hover a cell "
    "for the whole sentence; the saved report has the full table.":
        "物相不会自动指认：可以问 AI，或把 q 与你的材料的衍射线对比。鼠标停在单元格上可看完整说明；保存的报告中有完整的表格。",
    "Missing wedge (red dashed next to qz): |χ| {where} Å⁻¹ not measured — Hermans f is biased low.":
        "缺失楔形区（qz 旁的红色虚线）：|χ| {where}（q 以 Å⁻¹ 计）未测量——Hermans f 偏低。",
    "Ring q ≈ {q} Å⁻¹: f = {f} (random ring: {random}) — {texture}": "环 q ≈ {q} Å⁻¹：f = {f}（随机取向：{random}）—— {texture}",
    "A random ring would give f = {random} here.": "随机取向的环在这里会给出 f = {random}。",
    "{what}: {decision}": "{what}：{decision}",
    "Halves: {halves}": "两半：{halves}",
    "2π/q* = {d} nm at the strongest maximum of the cut (|qy| = {q} Å⁻¹): the ordered structure gives d and the lattice length from all its reflections.":
        "2π/q* = {d} nm，位于切线最强的极大处（|qy| = {q} Å⁻¹）：有序结构由它的全部反射给出 d 和晶格长度。",
    "2π/q* = {d} nm at the peak of the cut (|qy| = {q} Å⁻¹): not necessarily the particle spacing.":
        "2π/q* = {d} nm，位于切线的峰处（|qy| = {q} Å⁻¹）：不一定是粒子间距。",
    "2π/q* = {d} nm at a broad peak of the cut (|qy| = {q} Å⁻¹): not necessarily the particle spacing.":
        "2π/q* = {d} nm，位于切线的宽峰处（|qy| = {q} Å⁻¹）：不一定是粒子间距。",
    "2π/q* = {d} nm at a shoulder of the cut (|qy| = {q} Å⁻¹, no resolved peak): not necessarily the particle spacing.":
        "2π/q* = {d} nm，位于切线的肩峰处（|qy| = {q} Å⁻¹，没有分辨出的峰）：不一定是粒子间距。",
    "Not determined by the curve (at a search bound) — {rows}": "不由曲线确定（处于搜索边界）——{rows}",
    "Reported: rank {rank} ({model}), the best-ranked converged solution within {percent} of the first's χ²ᵣ with "
    "no non-linear value at a search bound.":
        "报告第 {rank} 名（{model}）：χ²ᵣ 在第一名的 {percent} 以内、已收敛且没有非线性参数处于搜索边界的解中排名最靠前的一个。",
    "Input curve: {curve} ({points} points) · R, h and D in nm.": "输入曲线：{curve}（{points} 个点）· R、h、D 单位为 nm。",
    "Fitted for χ²ᵣ: {fitted} of {given} points.": "实际参与拟合和 χ²ᵣ 计算的点数为 {fitted}/{given}。",
    "Number of fitted points unavailable.": "没有记录实际参与拟合的点数。",
    "Numerical fits of single particle families with size dispersity and a paracrystal distance D, a screening step: "
    "choose the model from what you know of the sample and confirm it in Fitting.":
        "对单一粒子类型做数值拟合（含尺寸分布和次晶距离 D），只是一次筛选：请根据你对样品的了解选择模型，并在拟合中确认。",
}
