"""Chinese for the sentences the automatic analysis composes at run time (Results tab, outcome lines, answer form)."""

ASSISTANT_RUNTIME_ZH = {
    # -- automatic analysis, second wave (2026-10-06) ----------------------------------------------
    "Calibration File": "选择标定文件",
    "an image of a standard, or a .poni file": "标样图像，或 .poni 文件",
    "Images of a standard and .poni files": "标样图像和 .poni 文件",
    "GIMaP calibration": "GIMaP 标定",
    "All files": "所有文件",
    "Or press Enter in any of the fields": "也可以在任一输入框中按回车",
    "Choose the calibration file: an image of a standard or a .poni file (the dialog starts in the frame's folder)":
        "选择标定文件：标样图像或 .poni 文件（对话框从这一帧所在的文件夹开始）",
    "Web page with pictures": "带图片的网页",
    "Markdown text": "Markdown 文本",
    "both": "两者",
    "OOP only": "仅 OOP",
    "IP only": "仅 IP",
    "neither": "均未见",
    "n/a": "未定",
    "check": "待查",
    "reliable": "可靠",
    "spike": "尖峰",
    "halo": "晕环",
    "weak": "弱",
    "no fit": "失败",
    "edge": "边缘",
    "q and FWHM in Å⁻¹, d in Å, L (Scherrer size, a lower bound) in nm. OOP: out-of-plane (χ ≈ 0°), IP: in-plane (χ ≈ ±90°), *: one sector only. Hover a cell for the whole sentence; the saved report has the full table.":
        "单位：q 与 FWHM 为 Å⁻¹，d 为 Å，L（Scherrer 尺寸，下限）为 nm。OOP：面外（χ ≈ 0°），IP：面内（χ ≈ ±90°），*：只有一个扇区。鼠标停在单元格上可看完整说明；保存的报告中有完整的表格。",
    "artefact (spike)": "伪影（尖峰）",
    "halo, not a crystal peak": "晕环，不是晶体峰",
    "weak, tentative": "弱，待定",
    "fit failed: check the image": "拟合失败：请检查图像",
    "at the end of the data: check": "位于数据末端：请检查",
    "The peak lies within 1.5 widths of the end of the measured q range: its shape and position may be cut off. Look at I(q) before using it.":
        "这个峰距测量 q 范围的末端不到 1.5 个峰宽：它的形状和位置可能被截断。使用前请查看 I(q)。",
    "Where the peak is: the centre of the peak fitted on a local linear background to the radial I(q) of the whole "
    "detector (all χ): a Gaussian, or a pseudo-Voigt where the Gaussian misses its tails.":
        "峰的位置：在整个探测器（所有 χ）的径向 I(q) 上，以局部线性背景拟合的峰的中心：高斯峰，或在高斯峰拟合不到峰尾时用赝 Voigt 峰。",
    "shape misfit": "峰形不符",
    "The lattice spacing of this reflection: d = 2π / q. Each value's tooltip gives 2θ for Cu Kα, to compare with a "
    "laboratory diffractogram.": "这条衍射对应的晶面间距：d = 2π / q。每个值的提示给出 Cu Kα 下的 2θ，便于和实验室衍射谱比较。",
    "2θ = {two_theta}° for Cu Kα (λ = 1.5406 Å)": "Cu Kα（λ = 1.5406 Å）下 2θ = {two_theta}°",
    "Not computed here: the automatic run sizes only the rings it analyses. Analyze ▸ Fit Peaks in a Window gives L "
    "for this peak.": "此处未计算：自动分析只计算它所分析的环的尺寸。Analyze ▸ 窗口内拟合峰可给出这个峰的 L。",
    "Scherrer lower bound: the instrument's width and any strain broaden the peak too, so the crystallites are at "
    "least this size. Its digits follow the error of the width.":
        "Scherrer 下限：仪器宽度和应变也会展宽峰，因此晶粒至少有这么大。所给的位数取决于宽度的误差。",
    "The width of the fitted peak (full width at half maximum). It includes the instrument's broadening.":
        "拟合峰的宽度（半高全宽），其中包含仪器展宽。",
    "Scherrer: L = 2π·0.9 / FWHM. The instrument's broadening and the beam footprint are not removed, so it is a "
    "lower bound (≥) of the crystallite size. Analyze ▸ Fit Peaks in a Window removes both when you give them. — : the "
    "size is computed only for the rings analysed (the peaks with the largest areas, without spikes, halos, weak "
    "peaks, failed fits or peaks at the edge; a poor fit can be one); Fit Peaks in a Window gives L for any peak.":
        "Scherrer：L = 2π·0.9 / FWHM。没有扣除仪器展宽和光斑足迹，因此它是晶粒尺寸的下限（≥）。"
        "给出这两项后，Analyze ▸ 窗口内拟合峰会去除它们。—：只为分析的环（面积最大的峰，不含尖峰、晕、弱峰、拟合失败的峰和边缘处的峰；拟合较差的峰也可能在内）计算尺寸；"
        "窗口内拟合峰可给出任一峰的 L。",
    "The net intensity per pixel at this q in the out-of-plane sector (χ ≈ 0°, along the surface normal) compared "
    "with the in-plane sector (χ ≈ ±90°). OOP: mainly out-of-plane; IP: mainly in-plane; both: alike in the two; "
    "OOP* or IP*: only that sector could be measured (the other is shadowed or off the detector), so nothing is "
    "compared; neither: seen in neither sector; n/a: not measured at this q, or the sectors cannot be compared; two "
    "directions: the ring's pole fit finds two directions, whose shares the cell's tooltip gives.":
        "在这个 q 处，面外扇区（χ ≈ 0°，沿表面法线）与面内扇区（χ ≈ ±90°）每像素净强度的比较。OOP：主要在面外；IP：主要在面内；"
        "两者：两个扇区相近；OOP* 或 IP*：只有这个扇区测得到（另一个被遮挡或不在探测器上），无法比较；均未见：两个扇区都没看到；"
        "未定：这个 q 处没有测到，或两个扇区无法比较；两个取向：该环的极图拟合找到两个取向，单元格的提示给出它们的份额。",
    "mainly out-of-plane": "主要在面外",
    "mainly in-plane": "主要在面内",
    "both sectors (no strong preference)": "两个扇区都有（无明显偏好）",
    "out-of-plane only": "仅在面外",
    "in-plane only": "仅在面内",
    "not detected in either sector": "两个扇区都未检测到",
    "out-of-plane only (the other sector is in a shadow)": "仅面外（另一个扇区在阴影中）",
    "in-plane only (the other sector is in a shadow)": "仅面内（另一个扇区在阴影中）",
    "cannot tell here (shadow / not measured)": "此处无法判断（阴影 / 未测量）",
    "not measured at this q": "此 q 处未测量",
    "in-plane only measured": "只测量了面内",
    "out-of-plane only measured": "只测量了面外",
    "only the in-plane sector is usable here: the other is shadowed (peak seen)": "此处只有面内扇区可用：另一个在阴影中（看到峰）",
    "only the in-plane sector is usable here: the other is shadowed (no peak)": "此处只有面内扇区可用：另一个在阴影中（没有峰）",
    "only the out-of-plane sector is usable here: the other is shadowed (peak seen)": "此处只有面外扇区可用：另一个在阴影中（看到峰）",
    "only the out-of-plane sector is usable here: the other is shadowed (no peak)": "此处只有面外扇区可用：另一个在阴影中（没有峰）",
    "only the in-plane sector is measured here (peak seen)": "此处只测量了面内扇区（看到峰）",
    "only the in-plane sector is measured here (no peak)": "此处只测量了面内扇区（没有峰）",
    "only the out-of-plane sector is measured here (peak seen)": "此处只测量了面外扇区（看到峰）",
    "only the out-of-plane sector is measured here (no peak)": "此处只测量了面外扇区（没有峰）",
    "not measured: neither sector reaches this q on the detector": "未测量：两个扇区在探测器上都达不到这个 q",
    "not comparable: the in-plane sector is shadowed and the out-of-plane sector is shadowed":
        "无法比较：面内扇区在阴影中，面外扇区也在阴影中",
    "not comparable: the in-plane sector is shadowed and the out-of-plane sector is not measured":
        "无法比较：面内扇区在阴影中，面外扇区未测量",
    "not comparable: the in-plane sector is not measured and the out-of-plane sector is shadowed":
        "无法比较：面内扇区未测量，面外扇区在阴影中",
    "a spike one or two bins wide far above the background: hot pixels, a module edge or a zinger rather than diffraction (check whether the calibration image shows it too)":
        "一个只有一两个 bin 宽、远高于背景的尖峰：更可能是热像素、模块边缘或宇宙射线（zinger），而不是衍射（请检查标定图像中是否也有）",
    "its shape could not be fitted: look at the image at this q (module gap, detector edge, a shadow, overlap)":
        "无法拟合它的形状：请在图像上查看这个 q 处（模块缝隙、探测器边缘、阴影、重叠）",
    "weak (3–5σ): tentative, may be noise": "弱（3–5σ）：待定，可能是噪声",
    "a broad halo (amorphous or liquid-like order), not a crystalline reflection": "宽的晕环（非晶或类液体有序），不是晶体衍射",
    "{ranges} at q {q}": "{ranges}（q {q}）",
    "Shadow (orange on the map): |χ| {where} Å⁻¹. The intensity there is far below the diffuse background, so these pixels count as unmeasured.":
        "阴影（图上橙色）：|χ| {where}（q 以 Å⁻¹ 计）。那里的强度远低于漫散射背景，因此这些像素按未测量处理。",
    "Missing wedge (red dashed next to qz): |χ| {where} Å⁻¹ is not measured, so orientations closest to the surface normal are missing and Hermans f is biased low.":
        "缺失楔形区（qz 旁的红色虚线）：|χ| {where}（q 以 Å⁻¹ 计）未测量，因此最接近表面法线的取向缺失，Hermans 取向因子 f 偏低。",
    "Ring q ≈ {q} Å⁻¹: f = {f} (a random ring would give {random} here) — {texture}":
        "环 q ≈ {q} Å⁻¹：f = {f}（随机取向的环在这里会给出 {random}）—— {texture}",
    "Ring q ≈ {q} Å⁻¹: f = {f} — {texture}": "环 q ≈ {q} Å⁻¹：f = {f} —— {texture}",
    "Ring q ≈ {q} Å⁻¹: {reason}": "环 q ≈ {q} Å⁻¹：{reason}",
    "in a shadow at |χ| {ranges}": "|χ| {ranges} 在阴影中",
    "missing wedge below {angle}°": "{angle}° 以下为缺失楔形区",
    "isotropic within the noise (random orientation)": "在噪声范围内各向同性（随机取向）",
    "oriented along the surface normal (out-of-plane, χ ≈ 0°)": "沿表面法线取向（面外，χ ≈ 0°）",
    "oriented in the sample plane (in-plane, χ ≈ ±90°)": "在样品平面内取向（面内，χ ≈ ±90°）",
    "{title}: {why}": "{title}：{why}",
    "q = {q} Å⁻¹: {caveat}": "q = {q} Å⁻¹：{caveat}",
    "Note: {warning}": "注意：{warning}",
    "Note: {warning} — the line check above already confirms the calibration.": "注意：{warning} —— 上面的谱线检查已经确认了标定。",
    "{what}: {decision} — {why}": "{what}：{decision} —— {why}",
    "instrument profile “{name}”": "仪器配置“{name}”",
    "instrument profile “{name}”, from {file}": "仪器配置“{name}”，来自 {file}",
    "Calibration candidates": "标定候选",
    "a saved calibration (not re-checked against a standard image)": "已保存的标定（没有再用标样图像检查）",
    "kept the instrument profile “{name}” this detector already has": "沿用了这台探测器已有的仪器配置“{name}”",
    "a saved profile is the person's own calibration (recalibrate to replace it)": "保存的仪器配置是你自己的标定（重新标定可以替换它）",
    "a profile saved from a calibration found without being named (a .poni beside a frame, or an earlier search): "
    "Geometry names its file; choose another calibration if it is not of these frames":
        "这个仪器配置保存自一个未经指定而找到的标定（帧旁的 .poni，或之前的搜索）：几何步骤会给出它的文件；如果它不属于这些帧，请选择其他标定",
    "A series of {total} frames: these results are frames {first}–{last} (the final state).":
        "共 {total} 帧的序列：这些结果来自第 {first}–{last} 帧（最终状态）。",
    "at the start": "开头",
    "at the end": "结尾",
    "change": "变化",
    "Frames 1–10 summed.": "第 1–10 帧求和。",
    "The frames in the results above.": "上面结果所用的帧。",
    "Reliable peaks only. Peaks closer than half their width are the same line; it shifted if it moved by more than 0.3 % in q. \"weak\": a tentative peak.":
        "只计可靠的峰。相距不到半个峰宽的峰视为同一条线；q 变化超过 0.3 % 时算作移动。“弱”：待定的峰。",
    "present at both": "两端都有",
    "appeared": "出现",
    "disappeared": "消失",
    "grew (weak at the start)": "增强（开头较弱）",
    "faded (weak at the end)": "减弱（结尾较弱）",
    "shifted {move} from {q}": "移动 {move}（原在 {q}）",
    "moved? {move}: one line shifting further than its width, or one line replacing another":
        "可能移动 {move}：一条线移动得比它的宽度更远，或一条线取代了另一条",
    "Beam centre on the symmetry axis: x = {x} px ({shift} px).": "对称轴上的光束中心：x = {x} px（{shift} px）。",
    "2π/q* = {d} nm at the peak of the cut (|qy| = {q} Å⁻¹): a length scale, not necessarily the particle spacing; check it with a model fit.":
        "2π/q* = {d} nm，位于切线的峰处（|qy| = {q} Å⁻¹）：这是一个特征长度，不一定是粒子间距；请用模型拟合检验。",
    "2π/q* = {d} nm at a shoulder of the cut (|qy| = {q} Å⁻¹, no resolved peak): a length scale, not necessarily the particle spacing; check it with a model fit.":
        "2π/q* = {d} nm，位于切线的肩峰处（|qy| = {q} Å⁻¹，没有分辨出的峰）：这是一个特征长度，不一定是粒子间距；请用模型拟合检验。",
    "Predict parameters: GIMaP's network proposes the particles (one or two populations of spheres and upright cylinders) and their values; each solution is refined by least squares, p is its posterior probability. Choose the model from what you know of the sample and refine it in Fitting.":
        "预测参数：GIMaP 的网络提出颗粒（一种或两种球和竖直圆柱的颗粒群）及其数值；每个解再做最小二乘精修，p 是它的后验概率。请根据你对样品的了解选择模型，并在拟合中精修。",
    "{n} solutions have p ≥ {limit}: the curve alone does not decide the model. Compare their fits (select a row) and choose from what you know of the sample.":
        "{n} 个解的 p ≥ {limit}：仅凭这条曲线无法确定模型。请比较它们的拟合（选中一行），并根据你对样品的了解选择。",
    "The particles of the solution: one or two populations; (S): with a paracrystal distance D. ⚠: a warning of the "
    "fit. A value marked ⚠ ended on a bound of its range (listed under the table) or a second search of the same model "
    "places it elsewhere (Needs attention): the curve does not determine it. Fit details below: every parameter.":
        "解的颗粒：一种或两种颗粒群；(S)：带次晶距离 D。⚠：拟合的警告。标 ⚠ 的数值停在其范围的边界上（列在表格下方），"
        "或对同一模型的第二次搜索把它放在别处（见需要留意）：曲线不能确定它。下方的拟合详情：每个参数。",
    "p: the posterior probability of the solution; the solutions are sorted by it, most probable first. Another solution with p of 0.2 or more: the curve alone does not decide the model.":
        "p：这个解的后验概率；各个解按它排序，最可能的在前。另有解的 p 不低于 0.2 时：仅凭这条曲线无法确定模型。",
    "χ²ᵣ: the mean squared σ-normalised residual, with no degrees-of-freedom correction.":
        "χ²ᵣ：按 σ 归一化的残差平方的平均值，不做自由度修正。",
    "most probable fit {model} R {radius} nm (p {p}, χ²ᵣ {chi2})": "最可能的拟合 {model} R {radius} nm（p {p}，χ²ᵣ {chi2}）",
    "CSV: every solution with its probability, parameters (nm), intervals and χ²ᵣ.": "CSV：每个解及其概率、参数（nm）、区间和 χ²ᵣ。",
    "Values at a search bound, not determined by the curve — {rows}.": "处于搜索边界、不由曲线确定的数值——{rows}。",
    # The values of the whole curve at a bound (assistant/presentation/guided_gisaxs.CURVE_BOUNDS)
    "Background, beam tail or resolution at a search bound — {rows}: they describe the background and the beam, not the "
    "particles.": "背景、光束尾项或分辨率处于搜索边界——{rows}：它们描述背景和光束，不描述颗粒。",
    "{rank}: {bounds}": "第 {rank} 名：{bounds}",
    "{name} at its upper bound": "{name} 处于搜索上界",
    "{name} at its lower bound": "{name} 处于搜索下界",
    "R (nm): the particle radius.": "R (nm)：粒子半径。",
    "the curve says little about {name}": "曲线对 {name} 约束很少",
    "{name}: its Guinier region lies at or below the curve's lowest q, so the curve shows only its decay, which roughness or a rise at low q produce as well":
        "{name}：它的 Guinier 区在曲线的最低 q 处或更低，曲线只显示它的衰减，而粗糙度或低 q 处的上升也会产生这样的衰减",
    "{name}: smaller than the curve resolves, it acts as a smooth background": "{name}：比曲线能分辨的更小，它起平滑背景的作用",
    "compared by χ² and the number of values (BIC): the posterior's sampling did not converge":
        "按 χ² 和数值个数（BIC）比较：后验抽样没有收敛",
    "Predict parameters: the proposal network's importance-weighted samples, each mode refined by bounded least squares, the posterior sampled around the best solutions":
        "预测参数：建议网络的重要性加权样本，每个模态用有界最小二乘精修，并在最好的解附近对后验抽样",
    "h (nm): the cylinder height (— for a sphere).": "h (nm)：圆柱高度（球体为 —）。",
    "D (nm): the paracrystal distance between particles.": "D (nm)：粒子之间的次晶距离。",
    "No detector image is open.": "没有打开探测器图像。",
    "Give the path of a detector image.": "请给出探测器图像的路径。",
    "Check that GIMaP can read this file.": "请检查 GIMaP 能否读取这个文件。",
    "Show that file in Analyze again and run the analysis again.": "请在分析中重新显示那个文件，然后再运行一次分析。",
    "Check the frame in the GUI.": "请在界面中检查这一帧。",
    "Neither the options, the notes, Analyze's command bar nor an instrument profile give αi, so 0° is used. Ring positions |q| barely change, but qz shifts by about k·sin αi (≈0.02 Å⁻¹ at 0.2° and 12 keV) and the missing wedge moves.":
        "选项、笔记、分析的命令栏和仪器配置都没有给出 αi，因此使用 0°。环的位置 |q| 几乎不变，但 qz 会偏移约 k·sin αi（0.2°、12 keV 时约 0.02 Å⁻¹），缺失楔形区也会移动。",
    "Beamtime notes, the logbook or the slides usually state it (typically 0.1–0.5°); otherwise ask.":
        "实验笔记、记录本或幻灯片通常会写明（一般为 0.1–0.5°）；否则请询问。",
    "The person declined saving the geometry, so nothing is in q.": "你没有同意保存几何参数，因此无法换算到 q。",
    "Approve the geometry, or calibrate in Tools ▸ Geometry Calibration.": "请确认几何参数，或在 工具 ▸ 几何标定 中标定。",
    "No calibration candidate gave a good geometry (see decisions for each one).": "没有一个标定候选给出好的几何参数（每个候选的情况见决策）。",
    "Name the calibration image or file used at the beamtime; the notes usually say which.":
        "请指明实验时使用的标定图像或文件；笔记中通常会写明。",
    "The folders around the frame could not be searched.": "无法搜索这一帧周围的文件夹。",
    "Name the calibration file.": "请指明标定文件。",
    "An image of a standard taken with this detector (AgBH, LaB6, CeO2, a LaB6+CeO2 mixture, or Si, Au, Al2O3 or "
    "Cr2O3 named in its file name), or a .poni / GIMaP calibration file; a log or the beamtime notes usually name it.":
        "用这台探测器拍摄的标样图像（AgBH、LaB6、CeO2、LaB6+CeO2 混合物，或文件名中写明的 Si、Au、Al2O3、Cr2O3），或 .poni / GIMaP 标定文件；日志或实验笔记中通常会写明。",
    "Neither the images' headers, the options nor the notes give the energy; calibration needs it.":
        "图像头信息、选项和笔记都没有给出能量；标定需要它。",
    "Beamtime notes or the logbook; never guess it: every q scales with the energy.":
        "查看实验笔记或记录本；不要猜：所有 q 都随能量缩放。",
    "The detector's pixel size: Pilatus 172 µm, Eiger 75 µm, Lambda 55 µm; the notes or the detector name usually say which.":
        "探测器的像素尺寸：Pilatus 172 µm、Eiger 75 µm、Lambda 55 µm；笔记或探测器名称通常会说明。",
    "The notes or the file name usually say which standard it is.": "笔记或文件名通常会说明是哪种标样。",
    "Beamtime notes or the logbook.": "实验笔记或记录本。",
    "Look at the horizontal cut: its halves should mirror each other.": "查看水平切线：它的两半应当互为镜像。",
    "cut of the series (rows {rows})": "序列的切线（第 {rows} 行）",
    "at the Yoneda band, αf = {alpha}° ({where})": "在 Yoneda 带处，αf = {alpha}°（{where}）",
    "the diffuse maximum just above the sample horizon, where the in-plane structure is strongest":
        "样品地平线上方紧邻的漫散射极大，面内结构在这里最强",
    "at the brighter of two Yoneda bands, αf = {alpha}° ({where}); the other at αf = {other}°":
        "在两条 Yoneda 带中较亮的一条上，αf = {alpha}°（{where}）；另一条在 αf = {other}°",
    "two layers of different electron density, such as a film and its substrate, or, below the brighter band, an "
    "interference maximum of particles on the substrate (tall ones, as the four paths of the DWBA give): structures "
    "inside a film scatter most at the film's band (Analyze ▸ Cuts: Cut at the other band)":
        "电子密度不同的两层，例如薄膜和它的衬底；或者是较亮的带下方、衬底上颗粒的干涉极大（较高的颗粒，DWBA 的四条路径会给出）："
        "薄膜内部的结构在薄膜的带上散射最强（分析 ▸ 切线：切在另一条带）",
    "rows {rows}": "第 {rows} 行",
    "set by hand ({where})": "手动设置（{where}）",
    "kept as chosen": "保持所选",
    "the cut of one frame, held for every frame": "某一帧的切线，用于每一帧",
    "No Yoneda band was found above the horizon; the horizontal cut sits just above it.":
        "在样品地平线上方没有找到 Yoneda 带；水平切线位于地平线正上方。",
    "Check αi (the horizon moves with it), or drag the yellow band on the image to the Yoneda row.":
        "请检查 αi（地平线随它移动），或在图像上把黄色条带拖到 Yoneda 所在的行。",
    "The best fit did not converge.": "最佳拟合没有收敛。",
    "Open the curve in Fitting (Send to Fitting) and refine it with a chosen model.": "在拟合中打开这条曲线（发送到拟合），用选定的模型精修。",
    "The reported solution ({model}) has χ²ᵣ = {chi2}, above {limit}: it misses the curve by far more than the σ of its points, so none of the compositions Predict parameters tried describes this cut, and its R and D are not measurements.":
        "报告的解（{model}）的 χ²ᵣ = {chi2}，大于 {limit}：它与曲线的偏差远大于数据点的 σ，预测参数尝试过的组成没有一种能描述这条切线，它的 R 和 D 不是测量值。",
    "The reported solution ({model}) misses the curve systematically: the residuals stay on one side along stretches of it, so the model leaves out something the curve shows: check the residuals before quoting its R and D.":
        "报告的解（{model}）系统性地偏离曲线：残差沿曲线成段地偏在一侧，说明模型漏掉了曲线显示的某种结构：引用它的 R 和 D 之前请先查看残差。",
    "The reported solution ({model}) misses the curve systematically: the residuals stay on one side along stretches of it, by up to {percent} % of the intensity where they exceed the noise, so the model leaves out something the curve shows: check the residuals before quoting its R and D.":
        "报告的解（{model}）系统性地偏离曲线：残差沿曲线成段地偏在一侧，超出噪声处最多达强度的 {percent} %，说明模型漏掉了曲线显示的某种结构：引用它的 R 和 D 之前请先查看残差。",
    "χ²ᵣ = {chi2}: where the reported solution departs from the curve by more than the counting noise, it departs by up to {percent} % of the intensity":
        "χ²ᵣ = {chi2}：报告的解偏离曲线超过计数噪声之处，偏离最多达强度的 {percent} %",
    "deviations of {limit} % of the intensity or less are the precision of the data (binning, q resolution, the shape of the size distribution), not a poor fit; R and D are usable, and their ± treat these deviations as noise, so they may be too small":
        "不超过强度 {limit} % 的偏离反映的是数据的精度（分箱、q 分辨率、尺寸分布的形状），不是拟合差；R 和 D 可以使用，但它们的 ± 把这些偏离当作噪声，可能偏小",
    "Over the probable models, R of the population that accounts for most of the curve lies between {low} and {high} nm ({models} models, {percent} % of the weight).":
        "在各个可能的模型中，贡献了曲线大部分强度的颗粒群的 R 介于 {low} 与 {high} nm 之间（{models} 个模型，占权重的 {percent} %）。",
    "Look at the fit over the curve (the Results tab, fit_curve.csv): Bragg rings of a powder or a calibrant, a cut off the Yoneda band, a second population or particles of a shape other than the spheres and upright cylinders Predict parameters tries (dome-shaped islands: Hemispheroid in Fitting) give such a misfit. Refine a model you expect in Fitting.":
        "请对照曲线查看拟合（结果标签页、fit_curve.csv）：粉末或标样的布拉格环、偏离 Yoneda 带的切线、第二种颗粒群，或预测参数所试的球和竖直圆柱以外形状的颗粒（圆顶状的岛：拟合中的半椭球）都会造成这样的失配。请在拟合中精修你预期的模型。",
    "With a substrate given, the reflection off it shapes the whole cut: a film, an oxide or a porous layer under the particles that the model leaves out, or a substrate other than the one given, gives such a misfit, and so do particles of a shape other than the spheres and upright cylinders Predict parameters tries (dome-shaped islands: Hemispheroid in Fitting). Run again with Substrate (GISAXS) set to Not known and compare χ²ᵣ; the Yoneda band row of the numbers without a model says whether a less dense layer makes the band. A layer you know goes into Fitting: Cut geometry and substrate… ▸ Top layer.":
        "给定基底时，基底的反射决定整条切线的形状：颗粒下方有模型没有计入的薄膜、氧化层或疏松层，或者基底不是给定的那种，都会造成这样的失配；预测参数所试的球和竖直圆柱以外形状的颗粒（圆顶状的岛：拟合中的半椭球）也会。把“基底（GISAXS）”设为“不知道”再运行一次，比较 χ²ᵣ；不依赖模型的结果中 Yoneda 带一行说明是否有一层较疏松的层产生了这条带。已知的层可在拟合中输入：切线几何与基底… ▸ 表层薄膜。",
    "With a substrate given, the reflection off it shapes the whole cut: a film, an oxide or a porous layer under the particles that the model leaves out, or a substrate other than the one given, gives such a misfit, and so do particles of a shape other than the spheres and upright cylinders Predict parameters tries (dome-shaped islands: Hemispheroid in Fitting). The substrate came from the notes: take it out of them, run again and compare χ²ᵣ; the Yoneda band row of the numbers without a model says whether a less dense layer makes the band. A layer you know goes into Fitting: Cut geometry and substrate… ▸ Top layer.":
        "给定基底时，基底的反射决定整条切线的形状：颗粒下方有模型没有计入的薄膜、氧化层或疏松层，或者基底不是给定的那种，都会造成这样的失配；预测参数所试的球和竖直圆柱以外形状的颗粒（圆顶状的岛：拟合中的半椭球）也会。基底取自笔记：把它从笔记中删去，再运行一次，比较 χ²ᵣ；不依赖模型的结果中 Yoneda 带一行说明是否有一层较疏松的层产生了这条带。已知的层可在拟合中输入：切线几何与基底… ▸ 表层薄膜。",
    "With a substrate given, the reflection off it shapes the whole cut: a film, an oxide or a porous layer under the particles that the model leaves out, or a substrate other than the one given, gives such a misfit, and so do particles of a shape other than the spheres and upright cylinders Predict parameters tries (dome-shaped islands: Hemispheroid in Fitting). The substrate came from the file's header: compare χ²ᵣ with a fit without it in Fitting (Cut geometry and substrate… ▸ Substrate: Unknown, then Predict parameters); the Yoneda band row of the numbers without a model says whether a less dense layer makes the band. A layer you know goes into Fitting: Cut geometry and substrate… ▸ Top layer.":
        "给定基底时，基底的反射决定整条切线的形状：颗粒下方有模型没有计入的薄膜、氧化层或疏松层，或者基底不是给定的那种，都会造成这样的失配；预测参数所试的球和竖直圆柱以外形状的颗粒（圆顶状的岛：拟合中的半椭球）也会。基底取自文件头：在拟合中不带基底再拟合一次（切线几何与基底… ▸ 基底：未知，然后预测参数），比较 χ²ᵣ；不依赖模型的结果中 Yoneda 带一行说明是否有一层较疏松的层产生了这条带。已知的层可在拟合中输入：切线几何与基底… ▸ 表层薄膜。",
    "{texture} — but the strongest measured |χ| ({chi}°) borders an unmeasured range, so the true maximum may lie inside it":
        "{texture} —— 但测得的最强处（|χ| = {chi}°）紧邻未测量的范围，真正的极大值可能就在其中",
    "no single preferred orientation: maxima of similar height at |χ| ≈ {a}° and {b}°":
        "没有单一的择优取向：在 |χ| ≈ {a}° 和 {b}° 处有高度相近的极大值",
    "tilted: maximum at χ ≈ ±{chi}°": "倾斜取向：极大值位于 χ ≈ ±{chi}°",
    "Hermans f is sin χ weighted: it assumes the film is isotropic in its plane (fibre texture).":
        "Hermans 取向因子 f 以 sin χ 加权：它假定薄膜在其平面内各向同性（纤维织构）。",
    "The radial background under the ring ({background} counts/pixel) was subtracted.":
        "已扣除环下方的径向背景（{background} counts/pixel）。",
    "The background under the ring changes with χ ({low}–{high} counts/pixel, measured beside the ring in q); it was "
    "subtracted at each χ.":
        "环下方的背景随 χ 变化（{low}–{high} counts/pixel，在环两侧的 q 上测得），已在每个 χ 处扣除。",
    "|χ| {where} is shadowed: the intensity there is below {fraction} of the diffuse background at this q (a shadow, absorber or insensitive detector area), so it counts as unmeasured.":
        "|χ| {where} 在阴影中：那里的强度低于此 q 处漫散射背景的 {fraction}（阴影、吸收体或探测器的不灵敏区域），因此按未测量处理。",
    "|χ| < {angle}° is not measured (missing wedge); f then leaves out the orientations closest to the surface normal and is biased low.":
        "|χ| < {angle}° 未测量（缺失楔形区）；f 因此缺少最接近表面法线的取向，数值偏低。",
    "A random (isotropic) ring measured over the same |χ| would give f = {f}: compare f with that, not with 0.":
        "在相同 |χ| 范围内测得的随机（各向同性）环会给出 f = {f}：应把 f 与这个值比较，而不是与 0 比较。",
    "Only {n} measured χ bins in this ring.": "这个环中只有 {n} 个测得的 χ 区间。",
    "The ring is not above the radial background: at most {snr}σ in any 1° χ bin.":
        "这个环没有高出径向背景：任一 1° 的 χ 区间中最多 {snr}σ。",
    "Only {covered} of the orientation range Hermans f weighs (sin χ) is measured at this q (|χ| {where}); f and the orientation distribution need most of it, above all near the sample plane. Within the measured part the ring is strongest at |χ| ≈ {chi}°.":
        "此 q 处只测到了 Hermans 取向因子 f 所加权（sin χ）的取向范围的 {covered}（|χ| {where}）；f 和取向分布需要其中的大部分，尤其是靠近样品平面的部分。在测得的部分中，环在 |χ| ≈ {chi}° 处最强。",
    "Only the {where} half is on the detector.": "探测器上只有 {where} 这一半。",
    "The {side} half reaches only |qy| = {reach} Å⁻¹ (the {other} half {other_reach} Å⁻¹), so the {used} half is used.":
        "{side} 这一半只到 |qy| = {reach} Å⁻¹（{other} 这一半到 {other_reach} Å⁻¹），因此使用 {used} 这一半。",
    "The {side} half has points in only {coverage} of its |qy| range (detector gaps or the beam-stop shadow; the {other} half: {other_coverage}), so the {used} half is used.":
        "{side} 这一半只在其 |qy| 范围的 {coverage} 内有数据点（探测器缝隙或束流挡块的阴影；{other} 这一半：{other_coverage}），因此使用 {used} 这一半。",
    "The halves differ by {percent} % (median) up to |qy| = {q} Å⁻¹ even after the symmetry correction (a shadow, an absorber or real in-plane anisotropy): both are kept and the {better} half, the better covered one, is fitted.":
        "即使经过对称校正，两半在 |qy| = {q} Å⁻¹ 以内仍相差 {percent} %（中位数）（阴影、吸收体或真实的面内各向异性）：两半都保留，并拟合覆盖更好的 {better} 这一半。",
    "Both halves are usable (points in {a} and {b} of their |qy| ranges) and {agree}: they are averaged where both exist, which halves the noise{extend}.":
        "两半都可用（分别在各自 |qy| 范围的 {a} 和 {b} 内有数据点），并且{agree}：在两半都有数据的地方取平均，噪声减半{extend}。",
    "agree within {percent} %": "相差在 {percent} % 以内",
    "differ by {percent} % (median) but agree within {within} % where well measured: the rest is counting noise":
        "相差 {percent} %（中位数），但在测得好的点上相差不超过 {within} %：其余是计数噪声",
    "overlap too little to compare": "重叠太少，无法比较",
    "; beyond {q} Å⁻¹ the longer {side} half continues alone to {reach} Å⁻¹":
        "；超过 {q} Å⁻¹ 后，较长的 {side} 这一半单独延续到 {reach} Å⁻¹",
    "mean of both halves up to |qy| = {q} Å⁻¹": "两半的平均，至 |qy| = {q} Å⁻¹",
    "then the {side} half alone to {q} Å⁻¹": "之后只用 {side} 这一半，至 {q} Å⁻¹",
    "the {side} half": "{side} 这一半",
    "{group} neighbouring points merged ({count} points for the fit)": "每 {group} 个相邻点合并为一个（拟合用 {count} 个点）",
    "{n} solutions have a probability of at least {limit} ({solutions}): the curve alone does not decide the model.":
        "{n} 个解的概率都不低于 {limit}（{solutions}）：仅凭这条曲线无法确定模型。",
    "Solutions whose D is within {percent} of 2π/q* of the cut: {solutions} (2π/q* is a length scale, not necessarily the particle spacing).":
        "D 与切线的 2π/q* 相差在 {percent} 以内的解：{solutions}（2π/q* 是一个特征长度，不一定是粒子间距）。",
    "The reported solution ({model}) has {bounds}: those values are not determined by the curve.":
        "报告的解（{model}）：{bounds}；这些数值不由曲线确定。",
    "Refine the model you expect in Fitting (Send to Fitting), with the value at the bound fixed or its range changed.":
        "在拟合中精修你预期的模型（发送到拟合），把处于边界的数值固定，或改变它的范围。",
    "The reported solution ({model}) was fitted with the form factor at q_z = 0 (the effective interface), but at the cut's q_z = {qz} nm⁻¹ q_z·R is {values} for {names}, above {limit}: there that treatment biases the radius, usually too small.":
        "报告的解（{model}）是用 q_z = 0 处的形状因子（有效界面近似）拟合的，但在切线的 q_z = {qz} nm⁻¹ 处，{names} 的 q_z·R 为 {values}，大于 {limit}：此时这种处理会使半径有偏差，通常偏小。",
    "Send to Fitting, enter αi, αf and λ of the cut under Model ▸ Grazing incidence and substrate and run Predict parameters again: spheres are then fitted with the exit-reflected path. Random cylinders stay at q_z = 0.":
        "请发送到拟合，在 模型 ▸ 掠入射与基底 中填入切线的 αi、αf 和 λ，再运行一次预测参数：球随后按出射反射路径拟合。随机取向圆柱仍取 q_z = 0。",
    "Choose the particle shape you expect and refine that model in Fitting; compare the fitted curves.":
        "请选择你预期的粒子形状，在拟合中精修这个模型，并比较拟合曲线。",
    "The symmetry axis is {shift} px from the calibrated centre: check the calibration or the sample alignment.":
        "对称轴与标定的中心相差 {shift} px：请检查标定或样品的对准。",
    "No calibration file and no image of a standard GIMaP can fit was found ({n} folders searched).":
        "没有找到标定文件，也没有找到 GIMaP 能拟合的标样图像（搜索了 {n} 个文件夹）。",
    "GIMaP reduces this frame as {mode} and could not switch to GISAXS.": "GIMaP 按 {mode} 处理这一帧，且无法切换到 GISAXS。",
    "GIMaP reduces this frame as {mode} and could not switch to GIWAXS.": "GIMaP 按 {mode} 处理这一帧，且无法切换到 GIWAXS。",
    "{name} has no pixel size in its header, so it cannot be calibrated.": "{name} 的头信息中没有像素尺寸，因此无法标定。",
    "The frame changed during the run: it started on {start}, Analyze now shows {now}.":
        "运行期间显示的帧变了：运行开始于 {start}，分析现在显示的是 {now}。",
    "Bounded soft-L1 least_squares with weighted nonnegative linear-amplitude least squares at each shape evaluation":
        "有界 soft-L1 least_squares，每次形状评估时用加权非负线性振幅最小二乘",
    "{name} and the frame give no energy.": "{name} 和这一帧都没有给出能量。",
    "The header of {name} gives λ = {wavelength} Å ({energy} keV), but beamline headers often keep a default that "
    "was never updated, and calibration needs the energy: give it (the notes or the logbook) to confirm.":
        "{name} 的文件头给出 λ = {wavelength} Å（{energy} keV），但线站的文件头常保留从未更新的默认值，而标定需要能量："
        "请给出能量（实验笔记或记录本）以确认。",
    "good: {lines} lines of the standard land within {error} of their q on average":
        "好：标样的 {lines} 条谱线平均落在其 q 的 {error} 以内",
    "usable: {lines} lines within {error} of their q; peak positions good to about that":
        "可用：{lines} 条谱线在其 q 的 {error} 以内；峰位精度大致如此",
    "doubtful: the standard's lines are {error} off on average; try another image or standard":
        "存疑：标样的谱线平均偏离 {error}；请换一张图像或另一种标样",
    "none fits well: the best, {standard}, still puts its lines {error} off their q; the image may show another standard, or the energy or pixel size is wrong":
        "都拟合得不好：最好的 {standard} 的谱线仍偏离其 q {error}；图像可能是另一种标样，或者能量或像素尺寸有误",
    "clear: {standard} — {lines} lines within {error} of their q": "明确：{standard} —— {lines} 条谱线在其 q 的 {error} 以内",
    "ambiguous: {standard} ({error}) and {second} ({second_error}) place their lines about equally well; check a log or ask the user":
        "不确定：{standard}（{error}）和 {second}（{second_error}）的谱线位置吻合得差不多；请查看日志或询问用户",
    "none fits well (best {standard}: {rings} rings, rms {rms} px): the image may show another standard, the energy or pixel size may be wrong, or the rings are too weak":
        "都拟合得不好（最好的 {standard}：{rings} 个环，rms {rms} px）：图像可能是另一种标样，能量或像素尺寸可能有误，或者环太弱",
    "clear: {standard} ({rings} rings, rms {rms} px) beats {second} ({second_rings} rings, rms {second_rms} px)":
        "明确：{standard}（{rings} 个环，rms {rms} px）优于 {second}（{second_rings} 个环，rms {second_rms} px）",
    "clear: {standard} ({rings} rings, rms {rms} px)": "明确：{standard}（{rings} 个环，rms {rms} px）",
    "clear: {standard}, and its distance agrees with the expected {distance} mm":
        "明确：{standard}，其距离与预期的 {distance} mm 一致",
    "probably {second}: its distance agrees with the expected {distance} mm, although {standard} matches as many rings":
        "可能是 {second}：其距离与预期的 {distance} mm 一致，尽管 {standard} 匹配的环一样多",
    "ambiguous: {standard} and {second} fit about equally well; check the distance in the header or a log, or ask the user":
        "不确定：{standard} 和 {second} 拟合得差不多；请查看头信息或日志中的距离，或询问用户",
    "good: several rings match the standard with a small residual": "好：多个环与标样匹配，残差小",
    "unreliable: fewer than two rings matched, the distance is ambiguous": "不可靠：匹配的环少于两个，距离不确定",
    "doubtful: few rings or a large residual; compare the alternatives or another image": "存疑：环太少或残差大；请比较其他候选或另一张图像",
    "calibrated from {name}": "由 {name} 标定",
    "could not use {name}": "无法使用 {name}",
    "rejected {name} ({standard})": "未采用 {name}（{standard}）",
    "rejected {name}": "未采用 {name}",
    "{name} ({standard}) failed": "{name}（{standard}）失败",
    "skipped {name}": "跳过 {name}",
    "from {name}": "来自 {name}",
    "it could not be read": "无法读取它",
    "it is a {kind} file, not a calibration": "它是 {kind} 文件，不是标定",
    "{shape} pixels, the frame has {frame}: another detector": "{shape} 像素，而这一帧是 {frame}：另一台探测器",
    "made for {pixel} µm pixels, the frame has {frame_pixel} µm: another detector":
        "为 {pixel} µm 像素制作，而这一帧是 {frame_pixel} µm：另一台探测器",
    "made for {shape} pixels, the frame has {frame}": "为 {shape} 像素制作，而这一帧是 {frame}",
    "no standard fitted": "没有拟合出标样",
    "ranked by the search": "按搜索的顺序",
    "calibration files are ranked by folder (the frame's folder, its subfolders, the parent folder, sibling folders, then further up), then closeness in time (before the frame preferred); standard images are ranked: GIMaP can fit the standard, same detector kind as the frame (file type and module series), 'giwaxs'/'waxs' in the name, 'final'/'redone' names, then closeness in time (before the frame preferred); a multi-module NeXus series is listed once (modules = number of files)":
        "标定文件先按所在的文件夹排序（帧所在的文件夹、它的子文件夹、上一级文件夹、同一级的其他文件夹，再往上），"
        "然后按时间上的接近程度（优先选这一帧之前的）；标样图像的排序依据：GIMaP 能拟合这种标样，与这一帧是同类探测器（文件类型和模块系列），文件名含 'giwaxs'/'waxs'，文件名含 'final'/'redone'，然后是时间上的接近程度（优先选这一帧之前的）；多模块 NeXus 序列只列一次（modules = 文件数）",
    "from given": "由你给出",
    "from the notes": "来自笔记",
    "from the image header": "来自图像头信息",
    "from given (the image header has none)": "由你给出（图像头信息中没有）",
    "from the notes (the image header has none)": "来自笔记（图像头信息中没有）",
    "a saved calibration file (not re-checked against a standard image)": "已保存的标定文件（没有再用标样图像检查）",
    "pyFAI calibration (.poni)": "pyFAI 标定（.poni）",
    "detector image": "探测器图像",
    # -- the questions before the AI reads files or changes the set-up (any provider) ----------------
    "The AI wants to change something": "AI 想要修改设置",
    "The AI wants to look at your files": "AI 想要查看你的文件",
    "Allow the AI to do this?": "允许 AI 这样做吗？",
    # -- agent tooling (2026-10-06) ----------------------------------------------------------------
    "named by the user (--calibration, then the notes): tried before the instrument profile and the search":
        "由你指定（先 --calibration，再是笔记）：在仪器配置和自动搜索之前先试",
    "from the notes (the only calibrant they name)": "来自笔记（笔记中只提到这一种标样）",
    "none from the notes": "不从笔记中选取",
    "the notes name {n}: {names}": "笔记中提到 {n} 种：{names}",
    "compared ({name})": "逐一比较各标样（{name}）",
    "the notes name {noted}, the file name {from_name}": "笔记写的是 {noted}，文件名写的是 {from_name}",
    "from given (the image header agrees)": "由你给出（与图像头信息一致）",
    "given; the image header says {header} µm, the given value is used": "由你给出；图像头信息为 {header} µm，使用你给出的值",
    "did not keep the instrument profile '{name}'": "未沿用仪器配置“{name}”",
    "made for {pixel} µm pixels, the given pixel size is {given} µm": "为 {pixel} µm 像素制作，而你给出的像素尺寸是 {given} µm",
    "The calibration given was not used ({reason}); the geometry comes from {origin} instead.":
        "没有使用你给出的标定（{reason}）；几何改为来自 {origin}。",
    "Check that file (detector, energy, standard), or give the one used at the beamtime.":
        "请检查这个文件（探测器、能量、标样），或给出束线实验时实际使用的标定。",
    "Technique": "测量技术",
    "GIMaP's Auto detection could not classify this frame ({kind}), so the GIWAXS procedure ran.":
        "GIMaP 的自动识别无法判断这一帧的类型（{kind}），因此运行了 GIWAXS 流程。",
    "Give the technique (GIWAXS or GISAXS); the notes or the set-up (detector distance) say which.":
        "请给出测量技术（GIWAXS 或 GISAXS）；笔记或实验设置（探测器距离）会说明是哪一种。",
    "The calibration given was not used ({reason}), and no other calibration gave a good geometry.":
        "没有使用你给出的标定（{reason}），其他标定也都没有给出好的几何。",
    "Check that file (detector, energy, standard, pixel size), or give the one used at the beamtime.":
        "请检查这个文件（探测器、能量、标样、像素尺寸），或给出束线实验时实际使用的标定。",
    "a spike-like artefact (flat top, edges sharper than one bin): one detector row or column, a module edge or a gap among the averaged pixels rather than diffraction (look at the image at this q)":
        "类似尖峰的伪影（顶部平坦、边缘比一个 bin 还陡）：更可能来自探测器的一行或一列、模块边缘或参与平均的像素中的缝隙，而不是衍射（请在图像上查看这个 q 处）",
    "a spike-like artefact (flat top, edges sharper than one bin)": "类似尖峰的伪影（顶部平坦、边缘比一个 bin 还陡）",
    # -- release 0.1.0 (2026-10-12) ----------------------------------------------------------------
    "Claude Code was not found. Install it (claude.com/claude-code) or choose claude.exe with Browse… in Settings ▸ Assistant.":
        "找不到 Claude Code。请安装它（claude.com/claude-code），或在 设置 ▸ AI 助手 中用“浏览…”选择 claude.exe。",
    "Claude Code was not found at {cli}.": "在 {cli} 找不到 Claude Code。",
    "DeepSeek": "DeepSeek（深度求索）",
    "Qwen (Alibaba Cloud Model Studio)": "通义千问 Qwen（阿里云百炼）",
    "Kimi (Moonshot AI)": "Kimi（月之暗面）",
    "Zhipu GLM": "智谱 GLM",
    "Google Gemini (OpenAI-compatible endpoint)": "Google Gemini（OpenAI 兼容端点）",
    "OpenRouter (many models)": "OpenRouter（多家模型）",
    "SiliconFlow": "硅基流动 SiliconFlow",
    "Ollama (this computer)": "Ollama（本机）",
    "LM Studio (this computer)": "LM Studio（本机）",
    "Custom OpenAI-compatible service": "自定义 OpenAI 兼容服务",
    "Found by the automatic search, not named by you: {path} — {where}": "由自动搜索找到，不是你指定的：{path} — {where}",
    "found by the search: {name}": "由自动搜索找到：{name}",
    "The geometry is from a calibration the automatic search found ({name}): see Geometry below.":
        "几何来自自动搜索找到的标定（{name}）：见下面的“几何”。",
    "{place}, seen from the frame's folder": "{place}（从这一帧所在的文件夹看）",
    "{names}; {n} further candidate(s) not needed": "{names}；另有 {n} 个更远的候选不需要",
    "{place}, subfolder {path}, seen from the frame's folder": "{place}，子文件夹 {path}（从这一帧所在的文件夹看）",
    "same folder": "同一个文件夹",
    "parent folder": "上一层文件夹",
    "sibling folder {name}": "同级文件夹 {name}",
    "two levels up": "往上两层的文件夹",
    "folder {name} two levels up": "往上两层里的文件夹 {name}",
    "three levels up": "往上三层的文件夹",
    "folder {name} three levels up": "往上三层里的文件夹 {name}",
    "near the frame": "这一帧附近",
    "Neither the options, the notes, Analyze's command bar nor an instrument profile give αi, so 0° is used. qy and the in-plane spacing barely change, but the sample horizon is then put at the direct beam: the exit angle αf of every row, the one quoted for the Yoneda band too, is too large by αi, and the rows between the direct beam and the real horizon count as above the sample.":
        "选项、笔记、分析的命令栏和仪器配置都没有给出 αi，因此使用 0°。qy 和面内间距几乎不变，但样品地平线会被放在直射束处：每一行的出射角 αf（包括 Yoneda 带标出的 αf）都偏大 αi，直射束和真实地平线之间的那些行也被算作样品上方。",
    "predicting the particles of I(qy) (some seconds to a few minutes)…": "正在预测 I(qy) 的颗粒（几秒到几分钟）…",
    "GISAXS fit of I(qy): particles, radius, size spread and distance D with their intervals, and the other probable solutions":
        "GISAXS I(qy) 拟合：颗粒、半径、尺寸分布和距离 D 及其区间，以及其他可能的解",
    "no side maximum or change of slope away from qy = 0": "在 qy = 0 之外既没有侧峰，也没有斜率变化",
    # the beam centre and the Yoneda band of a GISAXS run (gisaxs_procedure)
    "at the brightest row beside the specular rod, αf = {alpha}° ({where}): no Yoneda band":
        "在镜面反射杆旁最亮的一行，αf = {alpha}°（{where}）：不是 Yoneda 带",
    ("The brightest row beside the specular rod is at αf = {alpha}°, above the critical angle of any material "
     "({limit}° at most at this wavelength): it is no Yoneda band, so the horizontal cut is not at the band."):
        "镜面反射杆旁最亮的一行在 αf = {alpha}°，高于任何材料的临界角（这个波长下至多 {limit}°）：它不是 Yoneda 带，"
        "所以水平切线不在带上。",
    ("Check the beam centre in Analyze ▸ Geometry (y counts from the top edge of the image as shown) and "
     "αi. To cut at the band yourself, drag the yellow band on the image to a bright diffuse row between the horizon "
     "and αf = {limit}°."):
        "请在“分析 ▸ 几何”中检查光束中心（y 从所显示图像的上边缘算起）和 αi。要自己把切线放到 Yoneda 带上，把图上的"
        "黄色带拖到样品水平线与 αf = {limit}° 之间的一条明亮漫散射行。",
    ("The brightest row is the reflected beam: the specular spot found on the frame agrees with αi and the beam "
     "centre, and at this αi it outshines the band. To cut at the band, drag the yellow band on the image down to a "
     "bright diffuse row between the horizon and αf = {limit}°."):
        "最亮的一行是反射光束：帧上找到的镜面反射斑与 αi 和光束中心相符，在这个 αi 下它比 Yoneda 带更亮。要在 Yoneda 带处切线，"
        "把图上的黄色带向下拖到样品水平线与 αf = {limit}° 之间的一条明亮漫散射行。",
    ("The calibration does not match this frame: the symmetry axis of the horizontal cut is at x {x} px, {shift} px "
     "from the calibrated beam centre. A calibration of this measurement is off by a few pixels at most, so the "
     "refined centre was not applied and every qy is that of the calibrated centre."):
        "标定与这一帧不符：水平切线的对称轴在 x {x} px，与标定的光束中心相差 {shift} px。同一次测量的标定至多差几个像素，"
        "所以没有采用细化后的中心，所有 qy 都按标定的中心计算。",
    ("the symmetry axis found (x {x} px) is {shift} px away, more than a calibration of this "
     "measurement can be off: not applied"):
        "找到的对称轴（x {x} px）相差 {shift} px，超出同一次测量的标定可能的偏差：未采用",
    ("Give the calibration of this measurement (--calibration); if it is the right one, check the "
     "horizontal cut: its halves should mirror each other about the beam."):
        "请给出这次测量的标定；如果标定没错，请看水平切线：它的两半应当关于光束互为镜像。",
    ("The symmetry axis of the horizontal cut could not be found ({reason}): the beam-centre column is "
     "the calibration's, not checked against the frame."):
        "找不到水平切线的对称轴（{reason}）：光束中心的列取自标定，未用这一帧核对。",
    ("Check that the calibration belongs to this frame and that the cut has measured pixels on "
     "both sides of the beam."):
        "请检查标定是否属于这一帧，以及切线在光束两侧是否都有测得的像素。",
    "the horizontal cut must be symmetric about qy = 0; the direct beam itself is hidden by the beam stop":
        "水平切线应当关于 qy = 0 对称；直射束本身被束流挡块遮住",
    "already on the symmetry axis": "已在对称轴上",
    "Ring q ≈ {q} Å⁻¹: {f} — only {covered} of the χ range Hermans f weighs is measured. Hover for details.":
        "环 q ≈ {q} Å⁻¹：{f} —— Hermans 取向因子 f 所加权的 χ 范围只测到了 {covered}。鼠标悬停可看详情。",
    "Ring q ≈ {q} Å⁻¹: {f} — only {covered} of the χ range Hermans f weighs is measured ({gaps}). Hover for details.":
        "环 q ≈ {q} Å⁻¹：{f} —— Hermans 取向因子 f 所加权的 χ 范围只测到了 {covered}（{gaps}）。鼠标悬停可看详情。",
    "no preferred orientation: I(χ) is flat within its errors and f agrees with a random ring over the measured |χ|":
        "没有择优取向：I(χ) 在误差内是平的，f 与在实测 |χ| 上随机取向的环一致",
    "a minor part with these planes parallel to the substrate (χ ≈ 0°): {share} % of the ring, FWHM {fwhm}°; the rest is random, so f is close to that of a random ring":
        "这组晶面平行于基底（χ ≈ 0°）的少量部分：占环的 {share} %，FWHM {fwhm}°；其余为无规取向，所以 f 接近无规取向环的值",
    "a minor part with these planes perpendicular to the substrate (χ ≈ 90°): {share} % of the ring, FWHM {fwhm}°; the rest is random, so f is close to that of a random ring":
        "这组晶面垂直于基底（χ ≈ 90°）的少量部分：占环的 {share} %，FWHM {fwhm}°；其余为无规取向，所以 f 接近无规取向环的值",
    "an oriented part with these planes parallel to the substrate (χ ≈ 0°): {share} % of the ring, FWHM {fwhm}°; the rest is random, so f is close to that of a random ring":
        "这组晶面平行于基底（χ ≈ 0°）的取向部分：占环的 {share} %，FWHM {fwhm}°；其余为无规取向，所以 f 接近无规取向环的值",
    "an oriented part with these planes perpendicular to the substrate (χ ≈ 90°): {share} % of the ring, FWHM {fwhm}°; the rest is random, so f is close to that of a random ring":
        "这组晶面垂直于基底（χ ≈ 90°）的取向部分：占环的 {share} %，FWHM {fwhm}°；其余为无规取向，所以 f 接近无规取向环的值",
    "two directions: {normal} with these planes parallel to the substrate, {plane} perpendicular, {random} random":
        "两个取向：{normal} 这组晶面平行于基底，{plane} 垂直于基底，{random} 无规",
    "two directions":
        "两个取向",
    "{shares} (the ring's pole fit). The sectors compare the intensity per pixel ({sector}): crystallites with these planes parallel to the substrate put their intensity into a narrow cone at χ ≈ 0°, those perpendicular spread it round the sample plane, so the out-of-plane sector is brighter than their shares.":
        "{shares}（该环的极图拟合）。扇区比较的是每个像素的强度（{sector}）：这组晶面平行于基底的晶粒把强度集中在 χ ≈ 0° 的窄锥内，垂直于基底的晶粒把强度分散在整个样品平面方向上，所以面外扇区比它们的份额所显示的更亮。",
    "With a background constant in χ, f would be {value}.":
        "背景取为不随 χ 变化的常数时，f 为 {value}。",
    "no preferred orientation: the pole fit finds no oriented part ({detail}) and f agrees with a random ring over the measured |χ|":
        "没有择优取向：极图拟合找不到取向部分（{detail}），f 与在实测 |χ| 上随机取向的环一致",
    "no preferred orientation: f = {f}, as a random ring over the measured χ gives ({iso})":
        "没有择优取向：f = {f}，与在实测 χ 上随机取向的环给出的值（{iso}）一致",
}
