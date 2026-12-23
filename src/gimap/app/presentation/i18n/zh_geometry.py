"""Chinese for the detector geometry: the tilt fit and the energy source of Geometry Calibration
(``calibration/presentation/bindings/energy_source.py``, ``result_preview.py``, ``domain/tilt_fit.py``), the
Detector geometry dialog of Analyze with its wavelength source and tilt fields (``analyze/presentation/geometry_dialog.py``),
Load / Export .poni (``bindings/geometry_files.py``, ``application/geometry_files.py``), the transmission technique
(``application/technique.py``), the profile of another detector (``application/geometry_resolution.py``), opening
frames while others are listed (``bindings/frame_import.py``, ``application/frame_import.py``) and the geometry lines
of Batch Export (``application/batch_geometry.py``)."""

GEOMETRY_ZH = {
    "Choose a PONI file…": "请选择 PONI 文件…",
    "Cannot verify this calibration": "无法核实此标定",
    "Calibration and αi (°) for each folder": "每个文件夹的标定与入射角 αi (°)",
    "Choose one calibration for all frames in each folder. Check the log and enter each angle. "
    "If the calibration changes within a folder, export separate groups.":
        "请对照实验记录，选择整个文件夹共用的标定并填写入射角。同一文件夹内如有不同标定，请分组导出。",
    "Several PONI files. Choose a calibration for each folder in Batch Export.":
        "找到多个 PONI 文件，请在批量导出中为每个文件夹选择标定。",
    "This curve is unavailable. Select a curve and rebuild the map.": "该曲线不可用。请选择曲线并重新生成热图。",
    "Reading the selected frame before rebuilding the map…": "正在读取所选帧，读完后重新生成热图…",
    "Batch {done}/{total} · actual settings, separate from the current frame":
        "批量 {done}/{total} · 实际采用的条件，与当前单帧分开",
    "no PONI fingerprint": "无 PONI 指纹",
    "{n} more groups in the batch JSON.": "其余 {n} 组见批量 JSON。",
    "missing": "缺失",
    "profile": "仪器配置",
    "header": "文件头",
    "Calibration and αi by folder": "按文件夹核对标定与 αi",
    "ψ {roll}° on {name} only": "ψ {roll}°（只用于 {name}）",
    "Check the profile for each frame": "请逐帧核对仪器配置",
    "Incidence αi (°) for each folder": "每个文件夹的入射角 αi (°)",
    "Use frame headers or profiles instead (0° if missing)": "改用各帧的文件头或仪器配置（缺失时为 0°）",
    "Enter each angle from your notes. Different calibrations or angles give no combined live map. "
    "Sums stop at folder boundaries.": "请按实验记录分别填入角度。标定或角度不同不合并实时热图。求和不跨文件夹。",
    "The folders or calibrations changed. Reopen Batch Export to check them.":
        "文件夹或标定已变化。请重新打开批量导出核对。",
    "Different folders. Select one experiment for a map or set each folder’s αi in Batch Export.":
        "有多个文件夹。请选中一次实验绘制热图，或在批量导出中分别设置各文件夹的 αi。",
    "The calibration used does not match the batch preview. Check this folder separately.":
        "实际使用的标定与批量导出预览不符。请单独核对这个文件夹。",
    "Profile αi": "配置 αi",
    "This frame αi = {value}°": "本帧 αi = {value}°",
    "⚠ Check distance · Current curves {used} mm · File header {header} mm":
        "⚠ 请核对距离 · 当前曲线采用 {used} mm · 文件头 {header} mm",
    "Bin · {count} pixels": "分箱 · {count} 个像素",
    "No bin here": "此处没有分箱数据",
    "No points between {low} and {high} {unit}": "{low} 到 {high} {unit} 之间没有数据点",
    "Non-positive bin hidden on log scale": "对数显示已隐藏非正强度的分箱",
    # -- Geometry Calibration: energy and tilt ------------------------------------------------
    "Required": "必填",
    "Refine rot1, rot2": "精修 rot1、rot2",
    "Fit the detector tilt (pyFAI's rot1 and rot2) with the centre and the distance when three or more rings "
    "are matched; rot3 (a turn about the beam) does not change the rings and stays 0":
        "匹配到三个或更多环时，与中心和距离一起拟合探测器倾斜（pyFAI 的 rot1 和 rot2）；rot3（绕光束的转动）不改变环，保持为 0",
    "Detector tilt:": "探测器倾斜：",
    "From the file header.": "来自文件头。",
    "From the companion NXS file.": "来自配套的 NXS 文件。",
    "Entered by you.": "由你输入。",
    "Entered by you. At small angles the rings cannot check it: another energy gives another distance that fits as "
    "well.":
        "由你输入。小角度下衍射环无法检验它：换一个能量，会得到另一个同样拟合良好的距离。",
    "From the imported calibration.": "来自导入的标定。",
    "Not in the file: enter the X-ray energy (it sets the wavelength of the calibration).":
        "文件中没有：请输入 X 射线能量（它决定标定的波长）。",
    "Not in this file: the wavelength of the geometry in use in Analyze — check that the standard was measured at it.":
        "文件里没有：用的是分析页当前几何的波长——请核对标样是否在这个波长下测量。",
    "Not in this file: the energy entered for the image before is used — check it.":
        "此文件中没有：沿用为上一张图像输入的能量——请核对。",
    "not refined": "未精修",
    "Tick Refine rot1, rot2 and calibrate again; the tilt needs three or more matched rings.":
        "勾选“精修 rot1、rot2”后重新标定；倾斜需要三个或更多匹配的环。",
    "pyFAI's rot1 and rot2 (rot3 = {rot3}°), fitted with the centre and the distance.":
        "pyFAI 的 rot1 和 rot2（rot3 = {rot3}°），与中心和距离一起拟合。",
    "Ring points: RMS {tilted} px tilted, {flat} px without the tilt.":
        "环上的点：倾斜几何的 RMS 为 {tilted} px，不计倾斜时为 {flat} px。",
    "1σ: {rot1}°, {rot2}° ({method}).": "1σ：{rot1}°、{rot2}°（{method}）。",
    "pyFAI geometry (*.poni)": "pyFAI 几何文件 (*.poni)",
    "The detector tilt was not refined: it needs at least three matched rings.": "未精修探测器倾斜：至少需要三个匹配的环。",
    "The detector tilt was not refined: too few ring points.": "未精修探测器倾斜：环上的点太少。",
    "Refining detector tilt": "精修探测器倾斜",
    "Image loaded{notes}. Enter the X-ray energy, then click Auto Calibration.":
        "已载入图像{notes}。请输入 X 射线能量，然后点击“自动标定”。",
    # -- Analyze: Detector geometry dialog ------------------------------------------------------
    "Energy": "能量",
    "Detector tilt rot1": "探测器倾斜 rot1",
    "Detector tilt rot2": "探测器倾斜 rot2",
    "Rotation about the beam rot3": "绕光束的转动 rot3",
    "X-ray wavelength and energy: E = hc/λ (12.398 keV·Å); typing one sets the other":
        "X 射线波长和能量：E = hc/λ（12.398 keV·Å）；输入其一即得另一个",
    "pyFAI's detector rotations (as in a .poni): rot1 about the vertical axis, rot2 about the horizontal axis, rot3 "
    "about the beam; 0 is a detector perpendicular to the beam. The beam centre stays the direct beam and the "
    "distance the distance to it":
        "pyFAI 的探测器转角（与 .poni 相同）：rot1 绕竖直轴，rot2 绕水平轴，rot3 绕光束；全为 0 即探测器垂直于光束。"
        "光束中心仍是直射束位置，距离仍是到直射束的距离",
    "Read a pyFAI .poni (distance, PONI, rot1–rot3, pixel sizes, wavelength) into these fields":
        "把 pyFAI .poni（距离、PONI、rot1–rot3、像素尺寸、波长）读入这些字段",
    "Write these values as a pyFAI .poni (version 2.1) for pyFAI, GIXSGUI and other programs":
        "把这些值写成 pyFAI .poni（2.1 版），供 pyFAI、GIXSGUI 等程序使用",
    "Load .poni…": "载入 .poni…",
    "Export .poni…": "导出 .poni…",
    "Wavelength from the file header.": "波长来自文件头。",
    "Distance and beam centre from the file header: check them, headers are not always updated.":
        "距离和光束中心来自文件头：请核对，文件头不一定随实验更新。",
    "Saved profile {name}: calibrated in GIMaP on {standard} ({rings} rings, {date}).":
        "已保存的仪器配置 {name}：在 GIMaP 中以 {standard} 标定（{rings} 个环，{date}）。",
    "Saved profile {name}: {source}.": "已保存的仪器配置 {name}：{source}。",
    "Saved profile {name}: calibrated in GIMaP on {standard} ({rings} rings).":
        "已保存的仪器配置 {name}：在 GIMaP 中以 {standard} 标定（{rings} 个环）。",
    "Distance from the file header: check it, headers are not always updated.":
        "距离来自文件头：请核对，文件头不一定随实验更新。",
    "Beam centre from the file header: check it, headers are not always updated.":
        "光束中心来自文件头：请核对，文件头不一定随实验更新。",
    "The file states no distance and no beam centre: 1000 mm and the middle of the frame are placeholders. Enter "
    "them, or calibrate on a standard.":
        "文件没有给出距离和光束中心：1000 mm 和图像正中只是占位值。请输入，或用标样标定。",
    "The file states no distance: 1000 mm is a placeholder. Enter it, find it from a known peak below, or calibrate "
    "on a standard.":
        "文件没有给出距离：1000 mm 只是占位值。请输入，或用下方的已知峰求距离，或用标样标定。",
    "The file states no beam centre: the middle of the frame is a placeholder. Enter it, or calibrate on a standard.":
        "文件没有给出光束中心：图像正中只是占位值。请输入，或用标样标定。",
    "Wavelength from {name}.": "波长来自 {name}。",
    "Wavelength of profile “{name}”.": "波长来自配置“{name}”。",
    "{energy} keV not applied. Use Save Profile. Apply Centre changes only the centre. Export .poni… only writes a copy.":
        "{energy} keV 尚未生效。请点“保存配置”。“应用中心”只改束心，“导出 .poni…”只保存副本。",
    "Wavelength entered by you.": "波长由你输入。",
    "No wavelength or energy is known for this frame: enter one (q scales with it).":
        "这一帧没有已知的波长或能量：请输入一个（q 随它缩放）。",
    "Enter the wavelength or the energy first: the file states none.": "请先输入波长或能量：文件中没有给出。",
    # -- Analyze: Load / Export .poni ------------------------------------------------------------
    "Use the geometry of a pyFAI .poni file (distance, beam, tilt, pixel size, wavelength) for this detector":
        "为这台探测器使用 pyFAI .poni 文件的几何（距离、光束、倾斜、像素尺寸、波长）",
    "Write the geometry in use as a pyFAI .poni file": "把正在使用的几何写成 pyFAI .poni 文件",
    "Load .poni": "载入 .poni",
    "Export .poni": "导出 .poni",
    "Could not read the .poni file: {error}": "无法读取 .poni 文件：{error}",
    "{problem}\n\nUse this geometry for the frame shown anyway?": "{problem}\n\n仍然把这个几何用于当前显示的帧吗？",
    "{name} not used: {problem}": "未使用 {name}：{problem}",
    "Read {name}: check the values, then Save Profile.": "已读取 {name}：请核对数值，然后点“保存配置”。",
    "Read {name}: check the values, then Save Profile. The file's own comments: {comments}":
        "已读取 {name}：请核对数值，然后点“保存配置”。文件自身的注释：{comments}",
    "The file's own comments: {comments}": "文件自身的注释：{comments}",
    "Geometry from {name} saved as instrument profile “{profile}” and used for this detector.":
        "{name} 的几何已保存为仪器配置“{profile}”，并用于这台探测器。",
    "Geometry written to {name}.": "几何已写入 {name}。",
    "There is no geometry to export: load a .poni, enter the geometry or calibrate.":
        "没有可导出的几何：请载入 .poni、输入几何或标定。",
    "Could not write the .poni file: {error}": "无法写入 .poni 文件：{error}",
    "The .poni file is for {poni_shape} frames; this frame is {shape}.": "这个 .poni 文件用于 {poni_shape} 的帧；这一帧是 {shape}。",
    "The .poni file has {poni_um} µm pixels; the frame header says {frame_um} µm.":
        "这个 .poni 文件的像素是 {poni_um} µm；帧的文件头写的是 {frame_um} µm。",
    "The .poni file states no wavelength: enter the wavelength or the energy.": "这个 .poni 文件没有给出波长：请输入波长或能量。",
    "The .poni file lacks Distance, Poni1, Poni2 or the pixel size.": ".poni 文件缺少 Distance、Poni1、Poni2 或像素尺寸。",
    "{name} beside the frame": "帧旁边的 {name}",
    # -- Analyze: a profile of another detector ----------------------------------------------------
    "Profile “{name}” is for {profile_shape} frames; this {shape} frame is from another detector, so it is not used.":
        "配置“{name}”用于 {profile_shape} 的帧；这一 {shape} 的帧来自另一台探测器，所以不使用它。",
    "Use Profile Anyway": "仍然使用该配置",
    "Use the profile picked for frames of another size on these frames too": "把为另一尺寸的帧选的配置也用于这些帧",
    "Use “{name}” Anyway": "仍然使用“{name}”",
    "Profile “{name}” is used for {shape} frames too, as you asked.": "按你的要求，配置“{name}”也用于 {shape} 的帧。",
    # -- Analyze: the transmission technique ---------------------------------------------------------
    "SAXS/WAXS (transmission)": "SAXS/WAXS（透射）",
    "SAXS/WAXS in transmission: full rings about the beam, I(q) and I(χ) over 360°, no horizon or Yoneda band (a "
    "calibrant, or a sample in transmission)":
        "透射 SAXS/WAXS：绕光束的完整圆环，I(q) 和 I(χ) 覆盖 360°，没有样品地平线和 Yoneda 带（标样，或透射测量的样品）",
    "Decide from the largest scattering angle on the detector; without an incidence angle, a calibrant or complete "
    "rings mean transmission":
        "按探测器上最大的散射角判断；没有入射角时，标样或完整的圆环意味着透射",
    "Taken as SAXS/WAXS in transmission: the file name names a calibration standard and no incidence angle is known.":
        "按透射 SAXS/WAXS 处理：文件名指明了标样，且没有已知的入射角。",
    "Taken as SAXS/WAXS in transmission: {n} complete rings about the direct beam and no incidence angle is known.":
        "按透射 SAXS/WAXS 处理：绕直射束有 {n} 个完整的环，且没有已知的入射角。",
    "Taken as SAXS/WAXS in transmission: below the beam the frame scatters as strongly as above it (no sample "
    "shadows it) and no incidence angle is known.":
        "按透射 SAXS/WAXS 处理：光束下方的散射与上方一样强（没有样品遮挡），且没有已知的入射角。",
    "A grazing-incidence frame: choose GISAXS or GIWAXS in the command bar, then enter αi.":
        "若是掠入射的帧：在命令栏中选 GISAXS 或 GIWAXS，再输入 αi。",
    "No valid pixels.": "没有有效像素。",
    "Auto: GISAXS or GIWAXS from the angles the detector covers (a calibrant: transmission)":
        "自动：按探测器覆盖的散射角判断 GISAXS 或 GIWAXS（标样按透射）",
    # -- Analyze: opening frames while others are listed ------------------------------------------
    "Open Frames": "打开帧",
    "1 frame is listed. Replace it with the frames opened now, or add these to the list?":
        "列表中已有 1 帧。用现在打开的帧替换它，还是把这些帧加到列表中？",
    "{count} frames are listed. Replace them with the frames opened now, or add these to the list?":
        "列表中已有 {count} 帧。用现在打开的帧替换它们，还是把这些帧加到列表中？",
    "Add to List": "加到列表",
    "These frames are {shape} ({detector}); the frames listed are {listed}. Frames of another detector are not added "
    "to this list: choose Replace, or Analyze ▸ Clear first.":
        "这些帧是 {shape}（{detector}）；列表中的帧是 {listed}。另一台探测器的帧不会加入这个列表：请选择“替换”，"
        "或先点 分析 ▸ 清除。",
    "detector not named": "未写明探测器",
    # -- Batch Export: the geometry of each folder -----------------------------------------------------
    "{n} frame(s) in {folder}: geometry from {poni} beside them.": "{folder} 中的 {n} 帧：几何来自它们旁边的 {poni}。",
    "{n} frame(s) in {folder}: {source}, as the frame on screen.": "{folder} 中的 {n} 帧：{source}，与当前显示的帧相同。",
    "{n} frame(s) in {folder}: the profile picked or the one that fits their detector and size, read frame by frame; "
    "a frame without one gives no q curves.":
        "{folder} 中的 {n} 帧：逐帧使用所选配置或与其探测器和尺寸相符的配置；没有配置的帧不产生 q 曲线。",
    "No geometry: q curves cannot be made. Load a .poni, enter the geometry or calibrate first.":
        "没有几何：无法得到 q 曲线。请先载入 .poni、输入几何或标定。",
    "Without geometry, select detector pictures or converted frames. "
    "Load a .poni or calibrate first for q data and fitting.":
        "没有几何时可勾选探测器图片或转换探测器数据。要导出 q 数据或拟合，请先载入 .poni 或标定。",
    "Turn off reference-peak corrections to export without geometry.": "没有几何时，请先关闭参考峰校正再导出。",
    "Min must be less than Max.": "最小值必须小于最大值。",
    "Log scale needs a positive Min. Use linear scale to include zero or negative values.":
        "对数色阶的最小值必须大于零。要显示零或负值，请改用线性色阶。",
    "Enter two finite numbers without units or thousands separators.": "请输入两个有限数值，不带单位或千位分隔符。",
    "Check the brightest frame first. Values outside these limits share the end colours.":
        "先检查最亮的一帧。超出上下限的数值会显示为两端的颜色。",
    "To compare brightness, use the same limits for every frame.": "比较亮度时，请为所有帧使用相同的上下限。",
    "Set valid colour limits on screen first or use each frame’s own limits.":
        "请先在屏幕上设置有效的色阶范围，或改为每帧使用各自的上下限。",
    "no geometry": "无几何",
    "geometry in use": "正在使用的几何",
    # Distance from a known peak (analyze/presentation/known_peak_controls.py, views/known_peak_view.py,
    # bindings/known_peak.py, application/known_peak.py, domain/known_peak.py)
    "Distance from a known peak": "按已知峰定距离",
    "Saved instrument profile “{name}”. Curves use beam centre ({x}, {y}) px.":
        "已保存仪器配置“{name}”。曲线使用光束中心 ({x}, {y}) px。",
    "Set the sample–detector distance from one peak whose spacing you know: a reflection of the film or the substrate, "
    "or a calibrant on the sample. The beam centre, the detector tilt and the wavelength are kept as they are, so they "
    "should be right first.":
        "用一个已知晶面间距的峰确定样品–探测器距离：可以是薄膜或基底的衍射峰，也可以是样品上的标样。光束中心、探测器倾斜和波长"
        "保持不变，所以要先确认它们是对的。",
    "Spacing d of the known reflection in Å; q = 2π/d is shown beside it, to check the unit":
        "已知衍射峰的晶面间距 d，单位 Å；旁边显示 q = 2π/d，用来核对单位",
    "Find this peak in I(q) and the distance that puts it at the known spacing. The distance field above is filled in; "
    "Save Profile uses it":
        "在 I(q) 中找到这个峰，并求出使它落在已知间距上的距离。结果填入上面的距离栏；保存配置（Save Profile）后生效",
    "Several peaks lie near the known spacing: choose the one that is this reflection":
        "已知间距附近有几个峰：请选出对应这个衍射的那一个",
    "Choose the peak…": "选择峰…",
    "Known spacing d": "已知间距 d",
    "Peak to use": "使用的峰",
    "Find Distance": "求距离",
    "Distance {old} → {new} mm ({change}): the peak at {measured} Å⁻¹ is then at the known {known} Å⁻¹.":
        "距离 {old} → {new} mm（{change}）：原在 {measured} Å⁻¹ 的峰随之落在已知的 {known} Å⁻¹。",
    "±{sigma} mm from the fitted peak position alone; errors of the beam centre, tilt, wavelength and of the beam "
    "footprint on the sample are not included.":
        "±{sigma} mm，只来自拟合峰位的不确定度；不含光束中心、倾斜、波长以及光束在样品上的照射区（footprint）带来的误差。",
    "Save Profile to use this distance.": "保存配置（Save Profile）后使用这个距离。",
    "The distance changes by more than 10 %: check that this peak is the reflection you mean and that d is in Å.":
        "距离变化超过 10 %：请确认这个峰就是你说的那个衍射，并且 d 的单位是 Å。",
    "This peak lies mostly out of the sample plane, where refraction shifts q_z and no critical angle is set: an "
    "in-plane peak gives a distance free of that shift.":
        "这个峰主要在样品面外，那里折射会使 q_z 偏移，而现在没有设临界角：用面内的峰求得的距离不受这种偏移影响。",
    "{n} peaks lie within ±15 % of q = {q} Å⁻¹: choose the one that is this reflection, then Find Distance.":
        "q = {q} Å⁻¹ 的 ±15 % 范围内有 {n} 个峰：请选出对应这个衍射的那一个，再点“求距离”。",
    "Enter the known spacing d first.": "请先输入已知间距 d。",
    "Choose the peak to use first.": "请先选择使用的峰。",
    "Finding the peak and the distance …": "正在寻找峰并求距离…",
    "After the save the peak lies at {q} Å⁻¹ (known: {known} Å⁻¹; {apart} % apart): the distance is in use. This peak "
    "is now the calibration reference, not a measurement; the check says nothing about the beam centre, tilt or "
    "wavelength.":
        "保存后这个峰位于 {q} Å⁻¹（已知：{known} Å⁻¹；相差 {apart} %）：这个距离已在使用。这个峰现在是标定参考，不是测量值；"
        "这项核对不说明光束中心、倾斜或波长是否正确。",
    "q = {q} Å⁻¹ (d = {d} Å)": "q = {q} Å⁻¹（d = {d} Å）",
    "→ {distance} mm ({change})": "→ {distance} mm（{change}）",
    "unlikely: a change above 10 %": "不太可能：变化超过 10 %",
    "{n} peaks lie within ±15 % of q = {q} Å⁻¹. Chosen: the only one that changes the distance by 10 % or less. Check "
    "that it is this reflection, then Find Distance.":
        "q = {q} Å⁻¹ 的 ±15 % 范围内有 {n} 个峰。已选中唯一一个使距离变化不超过 10 % 的峰。请确认它就是这个衍射，再点“求距离”。",
    "No peak of I(q) lies within ±15 % of q = {q} Å⁻¹ (d = {d} Å). Check the spacing and its unit (Å), the wavelength "
    "and the beam centre.":
        "在 q = {q} Å⁻¹（d = {d} Å）的 ±15 % 范围内，I(q) 没有峰。请检查间距及其单位（Å）、波长和光束中心。",
    "This frame has no radial I(q) to find the peak in (GIWAXS and transmission frames have one).":
        "这一帧没有径向 I(q)，无法在其中找峰（GIWAXS 和透射帧才有）。",
    "The known spacing must be a positive number.": "已知间距必须是正数。",
    "The peak has no fitted position and width.": "这个峰没有拟合出的位置和宽度。",
    "No pixel of this peak rises above its background.": "这个峰没有高出背底的像素。",
    "No distance within a factor of four of the present one puts this peak at the known spacing.":
        "在当前距离的四分之一到四倍之间，没有一个距离能让这个峰落在已知间距上。",
    # The pixel size in the geometry summary of the Geometry step (analyze/presentation/geometry_summary.pixel_text)
    "pixel": "像素",
    # Header values and placeholders a saved profile names (analyze/presentation/geometry_summary)
    "Distance from the file header: not checked against a calibration standard.": "距离取自文件头：未用标样核对。",
    "Beam centre from the file header: not checked against a calibration standard.": "光束中心取自文件头：未用标样核对。",
    "Distance and beam centre from the file header: not checked against a calibration standard.":
        "距离和光束中心取自文件头：未用标样核对。",
    "Distance is a placeholder": "距离是占位值",
    "Beam centre is a placeholder": "光束中心是占位值",
    "Distance and beam centre are placeholders": "距离和光束中心是占位值",
    "Distance is a placeholder, not measured: the q values are wrong until it is entered or calibrated.":
        "距离是占位值，并非测得：输入或标定之前 q 值是错的。",
    "Beam centre is a placeholder, not measured: the q values are wrong until it is entered or calibrated.":
        "光束中心是占位值，并非测得：输入或标定之前 q 值是错的。",
    "Distance and beam centre are placeholders, not measured: the q values are wrong until they are entered or "
    "calibrated.": "距离和光束中心是占位值，并非测得：输入或标定之前 q 值是错的。",
    "{standard} (named in the file name): {count} rings within {largest} % of its lines with this geometry.":
        "{standard}（文件名所指）：用这个几何时 {count} 个环与其标准线相差都在 {largest} % 以内。",
    "{standard} (named in the file name): if this is an image of it, its {count} rings lie {offset} % from its lines with this geometry, so the geometry was not made on this image. Its distance {distance} mm would be about {matching} mm for these rings.":
        "{standard}（文件名所指）：如果这张图拍的是它，那么用这个几何时它的 {count} 个环偏离其标准线 {offset} %，这个几何就不是在这张图上做的。它的距离 {distance} mm，对这些环来说应约为 {matching} mm。",
    "Calibrate on this image…":
        "在这张图上标定…",
    "Geometry off the standard's rings":
        "几何与标样的环不符",
    "{name} beside the frame not used (a profile is picked in Instrument profile)":
        "帧旁边的 {name} 未使用（在“仪器配置”里选了一个配置）",
    "Find Calibration Automatically kept the geometry in use: {where}, {distance} mm.":
        "“自动查找标定”保留了正在使用的几何：{where}，{distance} mm。",
    "Find Calibration Automatically set the geometry: {where}, {distance} mm (was {before} mm).":
        "“自动查找标定”设置了几何：{where}，{distance} mm（原为 {before} mm）。",
    "Find Calibration Automatically set the geometry: {where}, {distance} mm.":
        "“自动查找标定”设置了几何：{where}，{distance} mm。",
    "profile “{name}”":
        "配置“{name}”",
    "the geometry in use":
        "正在使用的几何",
    "Calibrate on this image: with this geometry the rings of the standard the file name names lie off its lines (Geometry step), and every q with them":
        "在这张图上标定：用这个几何时，文件名所指标样的环偏离其标准线（几何步骤），每个 q 也随之偏离",
    ".poni loaded: {path}": "载入的 .poni：{path}",
    ".poni beside the frame: {path}": "帧旁的 .poni：{path}",
    ".poni opened with the frames: {path}": "与帧一起打开的 .poni：{path}",
    "distance: entered by hand": "距离：手动输入",
    "distance: file header": "距离：文件头",
    "distance: placeholder, not measured": "距离：占位值，未测量",
    "distance: {name}": "距离：{name}",
    "beam centre: entered by hand": "光束中心：手动输入",
    "beam centre: file header": "光束中心：文件头",
    "beam centre: placeholder, not measured": "光束中心：占位值，未测量",
    "beam centre: {name}": "光束中心：{name}",
    "wavelength: entered by hand": "波长：手动输入",
    "wavelength: file header": "波长：文件头",
    "wavelength: placeholder, not measured": "波长：占位值，未测量",
    "wavelength: {name}": "波长：{name}",
    "wavelength: profile {name}": "波长：仪器配置 {name}",
    "Automatic: the .poni beside the frame": "自动：帧旁的 .poni",
    "Automatic: {name}": "自动：{name}",
}

__all__ = ["GEOMETRY_ZH"]
