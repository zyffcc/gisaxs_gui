"""Chinese interface text added while fixing what the novice walkthroughs found (part 7)."""

FIX_7_ZH = {
    # Where a nominal αi came from: the value typed into the guided panel's question.
    "Your answer": "你的回答",
    # The bar above the image: the calibration by who picked it; a distance the person kept.
    "Opened with frames · {name}": "随帧打开 · {name}",
    "Chosen · {name}": "你选定 · {name}",
    "Found automatically · {name}": "自动找到 · {name}",
    "Calibration kept · Current curves {used} mm · File header {header} mm (nominal)":
        "已保留标定 · 当前曲线 {used} mm · 文件头 {header} mm（标称值）",
    "Keep or change the calibration in the Geometry step.": "请在几何步骤中保留或更换标定。",
    # Measure from frame: a ψ within 3σ of 0° is measured but not applied, as in the automatic analysis.
    "Within 3σ of 0°: not applied. Enter ψ to use it.": "与 0° 相差不到 3σ：未应用。如需采用，请输入 ψ。",
    # Needs attention ▸ values: several solutions of the reported model place a value elsewhere.
    "{name} is {first_value} in the reported solution; other solutions of the same model give {other_values}.":
        "报告的解中 {name} 为 {first_value}；同一模型的其他解给出 {other_values}。",
    # The bar before a run: when the automatic analysis replaces an entered αi (two features of the frame).
    "Automatic analysis replaces this αi only if two features of the frame each contradict it. Keep entered αi prevents that.":
        "只有帧中两个特征各自与此 αi 矛盾时，自动分析才会替换它；勾选“保留输入的 αi”可避免替换。",
    # The GISAXS outcome line: a radius another solution of the same model places elsewhere.
    "not determined: other fits of this model give {values} nm": "未确定：此模型的其他拟合解给出 {values} nm",
    # Analyze ▸ Geometry: ψ has its own name; αi is the command bar's field.
    "Sample roll ψ (αi: in the bar above)": "样品滚转角 ψ（αi 在上方命令栏）",
    # A .poni opened together with the frames is their calibration (``bindings/opened_calibration``).
    "{name}, opened with the frames, is their calibration (saved as instrument profile “{profile}”).":
        "{name} 与帧一起打开，作为这些帧的标定（已保存为仪器配置 “{profile}”）。",
    "{name} was opened with the frames but not used: {problem} Choose the calibration with Load .poni….":
        "{name} 与帧一起打开，但未采用：{problem} 请用“载入 .poni…”选择标定。",
    "{name} states no wavelength: use Load .poni… to enter it.": "{name} 没有写明波长：请用“载入 .poni…”填写。",
    "Several .poni files were opened with the frames: none is used. Choose one with Load .poni….":
        "与帧一起打开了多个 .poni 文件：一个都不采用。请用“载入 .poni…”选择其中一个。",
    "Open the frames together with the .poni, or open the frames first and choose Load .poni….":
        "请把帧和 .poni 一起打开，或先打开帧，再用“载入 .poni…”选择。",
    "opened with the frames": "随帧打开",
    "found automatically": "自动找到",
    "used the calibration opened with the frames (instrument profile '{name}')":
        "采用与帧一起打开的标定（仪器配置 '{name}'）",
    "a .poni opened together with the frames is the person's choice: no search":
        "与帧一起打开的 .poni 是你选定的标定：不做搜索",
    # Analyze ▸ Export: the automatic analysis's report with the curves.
    "Include the automatic analysis report": "同时导出自动分析报告",
    "Export Curves also writes the report of the automatic analysis (the web page Results ▸ Save Report… writes) into "
    "the same folder": "“导出曲线”同时把自动分析报告（与“结果 ▸ 保存报告…”写出的网页相同）写进同一文件夹",
    "The automatic analysis results are for {name}: run it for this frame to include its report.":
        "当前的自动分析结果属于 {name}：请对这一帧运行自动分析，才能一并导出报告。",
    "The automatic analysis results are for other frames of this file: run it for the frames shown to include its "
    "report.": "当前的自动分析结果属于这个文件的其他帧：请对显示的帧运行自动分析，才能一并导出报告。",
    "The automatic analysis results are for another frame: run it for this frame to include its report.":
        "当前的自动分析结果属于另一帧：请对这一帧运行自动分析，才能一并导出报告。",
    "With the automatic analysis report: {name}": "含自动分析报告：{name}",
    "The automatic analysis report was not written: {error}": "自动分析报告未能写出：{error}",
    # Analyze ▸ Geometry: a header distance the calibration disagrees with.
    "Keep Calibration": "保留标定",
    "For this session, the header's distance is taken as nominal for the frames of this folder with this "
    "calibration and this header distance: the Geometry step is settled, and the export record says that you "
    "kept the calibration (both distances stay in it)":
        "本次会话中，对这个文件夹里使用这个标定、文件头距离相同的帧，把文件头的距离视为标称值：几何步骤不再提示，"
        "导出记录写明你保留了标定（两个距离都留在记录里）",
    "The calibration was fitted on a standard and normally holds; a header distance is often the nominal motor "
    "setting. Keep the calibration unless it comes from another set-up; otherwise choose the right one (Instrument "
    "profile, Load .poni… or Calibrate…).":
        "标定是在标样上拟合得到的，通常可靠；文件头里的距离往往只是电机的标称设定。除非这个标定来自另一套装置，"
        "否则请保留标定；若来自别的装置，请选择正确的标定（仪器配置、“载入 .poni…”或“标定…”）。",
    "Calibration kept: {used} mm is used; the file header's {header} mm is taken as nominal.":
        "已保留标定：采用 {used} mm；文件头的 {header} mm 视为标称值。",
    "Calibration kept for the frames in {folder} with this calibration and a header distance of {header} mm "
    "(taken as nominal).":
        "已为 {folder} 中使用此标定、文件头距离为 {header} mm 的帧保留标定（该距离视为标称值）。",
    "calibration kept by the person (Keep Calibration); the header's distance taken as nominal":
        "你保留了标定（保留标定）；文件头的距离视为标称值",
    # Analyze ▸ Mask & corrections: a mask that adds nothing says so.
    "· User mask ({marked} pixels) covers only pixels that were already excluded (detector gaps or flagged pixels): "
    "it changes nothing.": "· 用户掩膜（{marked} 个像素）只覆盖已排除的像素（探测器缝隙或已标记像素），不改变结果。",
    "· User mask marks no pixels: it changes nothing.": "· 用户掩膜未标记任何像素，不改变结果。",
    "Mask changes nothing": "掩膜未新增排除",
    # Fitting: the unit q was read in, and S(q).
    "q read in {read}, shown in {shown}": "q 按 {read} 读入，以 {shown} 显示",
    "Turn on S(q) when the particles are dense or the curve shows an interference peak; for a dilute sample leave it "
    "off.": "粒子密集或曲线上有干涉峰时打开 S(q)；稀疏样品请关闭。",
    "Check the original export settings. Choosing the wrong unit changes sizes by a factor of ten. The choice is kept "
    "for the files of this folder that state no unit; Change q unit… asks again.":
        "请查看原始导出设置。选错单位会让尺寸相差 10 倍。这个选择会用于此文件夹中未注明单位的文件；点“更改 q 单位…”可重新选择。",
    # Results: the GISAXS outcome line (``guided_populations``).
    "R {radius} nm ({about})": "R {radius} nm（{about}）",
    "{radius} nm ({about})": "{radius} nm（{about}）",
    "weight {weight}": "权重 {weight}",
    "not used (Scale 0)": "未使用（Scale 0）",
    "not determined": "未确定",
    "may be biased at q_z = 0": "在 q_z = 0 近似下可能有偏",
    "Two models fit comparably well: treat R as tentative": "两个模型拟合得差不多好：R 只能作为暂定值",
    "{n} models fit comparably well: treat R as tentative": "{n} 个模型拟合得差不多好：R 只能作为暂定值",
    "best fit {populations} (χ²ᵣ {chi2})": "最佳拟合 {populations}（χ²ᵣ {chi2}）",
    "{populations} ({weight}, χ²ᵣ {chi2})": "{populations}（{weight}，χ²ᵣ {chi2}）",
    "most probable fit {populations} ({weight}, χ²ᵣ {chi2})": "最可能的拟合解 {populations}（{weight}，χ²ᵣ {chi2}）",
    # Analyze ▸ GISAXS cuts without αi: the Yoneda band named without its exit angle.
    "Yoneda band": "Yoneda 带",
    "at the Yoneda band (αf needs αi)": "在 Yoneda 带处（αf 需要先给出 αi）",
    # Results: the orientation of the rings no phase explains (``giwaxs_summary``).
    "Rings without a phase": "未归属物相的环",
    # Fitting ▸ Import 1D cuts: a q, I, σ file whose columns are named.
    "Columns matched by name: q, intensity and uncertainty (σ).": "已按列名识别：q、强度和不确定度（σ）。",
    # Results: why the αi used is the one it is (``giwaxs_summary.WHY_ANGLE``).
    "Only one feature of the frame contradicts the nominal αi, so it was kept.": "帧中只有一个特征与标称 αi 矛盾，因此保留了标称值。",
    "Kept as entered (Keep entered αi).": "按输入值保留（保留输入的 αi）。",
    "Two features of the frame each contradict the nominal αi, so the frame's value was used.":
        "帧中两个特征各自与标称 αi 矛盾，因此采用了帧测量值。",
    # Analyze ▸ Results step after a complete run that asks for a check.
    "Done · Review αi": "已完成 · 请核对 αi",
    "Done · Several models fit · Compare solutions": "已完成 · 多个模型均可拟合 · 请比较各候选解",
    "Current geometry": "当前几何",
    # Analyze ▸ Mask: a mask file in the frame's folder that is not loaded.
    "Mask file beside the frame, not loaded: {name}": "原图同目录有掩膜文件，尚未载入：{name}",
}
