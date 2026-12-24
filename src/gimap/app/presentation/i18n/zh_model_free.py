"""Analyze ▸ Results: the numbers that need no model, of the full-ring I(q) in SAXS (transmission) mode and of the cuts
of a GISAXS frame."""

MODEL_FREE_ZH = {
    "the vertical cut also crosses the rings of the in-plane structure (row Rod or ring), whose crossings can pass for fringes: compare the maxima with the rings drawn by Lattice":
        "垂直切线也穿过面内结构的环（见“棒还是环”一行），这些交点可能被当成条纹：请把极大与“晶格”画出的环对照",
    "Without a model: full-ring I(q)": "不依赖模型的结果：整环 I(q)",
    "{file} · {curve} in {unit} · q = {low}–{high} Å⁻¹ · {points} points":
        "{file} · {curve}（{unit}）· q = {low}–{high} Å⁻¹ · {points} 个点",
    "intensity units": "强度单位",
    "Write these numbers as CSV, with the full record and the curve's source":
        "把这些数写成 CSV，附完整记录和曲线来源",
    "Plots": "图表",
    "Guinier: ln I against q²": "Guinier 图：ln I 对 q²",
    "log I against log q": "双对数：log I 对 log q",
    "I·q² against q": "I·q² 对 q",
    "Porod: I·q⁴ against q": "Porod 图：I·q⁴ 对 q",
    "The curve as a Guinier plot, on log–log axes, as I·q² or as I·q⁴ (Porod)":
        "以 Guinier 图、双对数坐标、I·q² 或 I·q⁴（Porod 图）查看曲线",
    "Guinier fit": "Guinier 拟合",
    "Power-law fit": "幂律拟合",
    "Save Numbers Without a Model": "保存不依赖模型的结果",
    # rows
    "Radius of gyration R_g": "回转半径 R_g",
    "Porod exponent p": "Porod 指数 p",
    "Characteristic length 2π/q*": "特征长度 2π/q*",
    "Invariant Q (measured q)": "不变量 Q（测量 q 范围）",
    "Guinier fit ln I = ln I₀ − q²R_g²/3 over q = {low}–{high} Å⁻¹ (q·R_g {qrg_low}–{qrg_high}, {points} points). "
    "For homogeneous spheres R = 1.29 R_g = {radius} nm.":
        "Guinier 拟合 ln I = ln I₀ − q²R_g²/3，q = {low}–{high} Å⁻¹（q·R_g {qrg_low}–{qrg_high}，{points} 个点）。"
        "均匀球的半径 R = 1.29 R_g = {radius} nm。",
    "not determined: {reason}": "未确定：{reason}",
    "does not apply: the curve is made of the Bragg peaks of an ordered structure": "不适用：这条曲线由有序结构的 Bragg 峰构成",
    "{p} — {meaning}": "{p} —— {meaning}",
    "{low}–{high}: the slope still changes between q = {q_low} and {q_high} Å⁻¹":
        "{low}–{high}：在 q = {q_low} 到 {q_high} Å⁻¹ 之间斜率仍在变化",
    "I = A q^−p + B fitted over q = {low}–{high} Å⁻¹ ({points} points); p over its upper half: {upper}.":
        "I = A q^−p + B 在 q = {low}–{high} Å⁻¹ 上拟合（{points} 个点）；只用上半段时 p = {upper}。",
    "{d} nm (peak of I at q* = {q} Å⁻¹)": "{d} nm（I 在 q* = {q} Å⁻¹ 处的峰）",
    "{d} nm (long period: peak of the Lorentz-corrected I·q² at {q} Å⁻¹)":
        "{d} nm（长周期：Lorentz 校正后 I·q² 在 {q} Å⁻¹ 处的峰）",
    "{d} nm (peak of I at q* = {q} Å⁻¹); long period {long} nm from the peak of I·q²":
        "{d} nm（I 在 q* = {q} Å⁻¹ 处的峰）；由 I·q² 的峰得长周期 {long} nm",
    "d = {d} nm from {count} orders at {ratios} (a lamellar stack)": "d = {d} nm，由 {ratios} 的 {count} 级峰得到（层状堆叠）",
    "from the fitted ring peaks of Run Automatic Analysis": "来自“运行自动分析”拟合的环峰",
    "from the fitted ring peaks of Run Automatic Analysis (the maxima of the curve gave d = {d} nm)":
        "来自“运行自动分析”拟合的环峰（曲线的极大值给出 d = {d} nm）",
    "Run Automatic Analysis fitted a peak to every ring: the spacing is from the fitted positions of all the structure's "
    "orders (its report: Ordered structure). It replaces the estimate from the maxima of the curve, so that the frame "
    "has one spacing.":
        "运行自动分析为每个环拟合了一个峰：间距由该结构所有级次的拟合峰位求得（见其报告的“有序结构”）。它取代由曲线极大"
        "得到的估计，使这一帧只有一个间距。",
    "2π/q* is a length the curve shows: a spacing when the peak comes from order between particles or layers. The "
    "Lorentz-corrected peak of I·q² gives the long period of stacked layers. The ± of one peak is half the bin width "
    "at q*; of several orders, their scatter about n·q₁.":
        "2π/q* 是曲线显示的一个长度：当峰来自颗粒或层之间的有序排列时，它就是间距。Lorentz 校正后 I·q² 的峰给出层状"
        "堆叠的长周期。单个峰的 ± 是 q* 处分箱宽度的一半；多级峰的 ± 是它们相对 n·q₁ 的离散。",
    "2π/q* is a length the curve shows: a spacing when the peak comes from order between particles or layers. The "
    "Lorentz-corrected peak of I·q² gives the long period of stacked layers. The ± of one peak is half the bin width "
    "at q*; of several orders, their scatter about n·q₁. The maxima at {ratios}: q = {positions} Å⁻¹.":
        "2π/q* 是曲线显示的一个长度：当峰来自颗粒或层之间的有序排列时，它就是间距。Lorentz 校正后 I·q² 的峰给出层状"
        "堆叠的长周期。单个峰的 ± 是 q* 处分箱宽度的一半；多级峰的 ± 是它们相对 n·q₁ 的离散。位于 {ratios} 的各极大："
        "q = {positions} Å⁻¹。",
    "{d} nm at q* = {q} Å⁻¹, where q·R_g = {qrg}: a peak of the shape of particles of similar size, not a spacing":
        "{d} nm（q* = {q} Å⁻¹，此处 q·R_g = {qrg}）：这是尺寸相近颗粒形状的峰，不是间距",
    "none: no peak in I or in I·q²": "无：I 和 I·q² 都没有峰",
    "none: no peak in I (the peak of I·q² belongs to the particles)": "无：I 没有峰（I·q² 的峰来自颗粒本身）",
    "{value} {unit}·Å⁻³ over the measured q = {low}–{high} Å⁻¹, not extrapolated: compare it only between frames of "
    "the same set-up, thickness and corrections":
        "{value} {unit}·Å⁻³，在测量的 q = {low}–{high} Å⁻¹ 内，未外推：只在装置、厚度和校正都相同的帧之间比较",
    "∫ I q² dq over the measured q; the ± is from counting statistics. It changes with the volume fraction and "
    "contrast of the structures, and with any part of the curve left unmasked (the beam-stop edge, a shadow).":
        "在测量 q 范围内的 ∫ I q² dq；± 来自计数统计。它随结构的体积分数和衬度变化，也随曲线上没有掩膜的部分"
        "（束流挡块边缘、阴影）变化。",
    # next steps
    "Check the beam-stop mask at low q. If the particles interfere, read the characteristic length, or use Send to "
    "Fitting and fit particles with a structure factor.":
        "检查低 q 处的束流挡块掩膜。如果颗粒之间有干涉，参看特征长度一行，或点“发送到拟合”，用带结构因子的颗粒模型拟合。",
    "A longer sample–detector distance or a smaller beam stop reaches the low q these sizes need; the Porod exponent "
    "still describes their surfaces.":
        "更长的样品–探测器距离或更小的束流挡块才能测到这些尺寸所需的低 q；Porod 指数仍能描述它们的界面。",
    "Use Send to Fitting and fit a size distribution.": "点“发送到拟合”，拟合尺寸分布。",
    "Use Send to Fitting and fit a model.": "点“发送到拟合”，拟合一个模型。",
    "Subtract the background (Mask & corrections ▸ Background) and look again.":
        "扣除背景（掩膜与校正 ▸ 背景）后再看。",
    # GISAXS: a side maximum beyond the end of the horizontal cut
    "none inside the measured range: the horizontal cut is lowest at |qy| = {dip} Å⁻¹ and highest from {start} Å⁻¹ to "
    "its end at {end} Å⁻¹, so 2π/q* is at most {d} nm":
        "测量范围内没有：水平切线在 |qy| = {dip} Å⁻¹ 处最低，从 {start} Å⁻¹ 到末端 {end} Å⁻¹ 最高，所以 2π/q* 至多 {d} nm",
    "The cut falls from qy = 0 to a lowest point and rises from it to the end of the measured range ({z} standard "
    "errors), highest in its last stretch: a side maximum (the correlation peak of particles, or a maximum of their "
    "form factor) that the end of the detector cuts off. It lies beyond the start of that stretch, so its length is "
    "at most 2π over that |qy|. Scattering near the edge of the detector (a window or the flight tube) rises too: the "
    "image shows whether the rise is the sample's.":
        "切线从 qy = 0 降到一个最低点，再从那里升到测量范围的末端（{z} 个标准误差），在最后一段最高：探测器末端截去的一个侧峰"
        "（颗粒的关联峰，或其形状因子的极大）。它位于这一段的起点之外，所以长度至多为 2π 除以那里的 |qy|。"
        "探测器边缘附近的散射（窗口或飞行管）也会上升：看图像可以判断上升是否来自样品。",
    "A shorter sample–detector distance reaches the higher q of the Porod region.":
        "更短的样品–探测器距离才能测到 Porod 区所需的高 q。",
    "Use Send to Fitting and fit spheres or another shape to measure the size.":
        "点“发送到拟合”，用球或其他形状拟合来测尺寸。",
    "Report the range: no single power law describes the high-q points.": "报告这个范围：高 q 段不能用单一幂律描述。",
    "A Porod exponent needs a high-q range without peaks or oscillations. For particles of one size, use Send to "
    "Fitting and fit spheres or another shape to measure the size; for a peak of order, read the characteristic "
    "length.":
        "Porod 指数需要一段没有峰也没有振荡的高 q 范围。对尺寸相近的颗粒，点“发送到拟合”，用球或其他形状拟合来测尺寸；"
        "对有序结构的峰，参看特征长度一行。",
    # reasons (domain/model_free)
    "too few points": "点太少",
    "I rises with q up to q = {q} Å⁻¹ (interference between particles, or the edge of the beam stop)":
        "I 随 q 上升，直到 q = {q} Å⁻¹（颗粒之间的干涉，或束流挡块的边缘）",
    "the lowest q is too high for the size: q·R_g ≈ {qrg} at the first points (structures larger than about "
    "{size} nm)":
        "最低 q 对这个尺寸来说太高：最前面几个点的 q·R_g ≈ {qrg}（结构大于约 {size} nm）",
    "ln I against q² is curved at low q (a broad size distribution or aggregates)":
        "低 q 处 ln I 对 q² 是弯的（尺寸分布宽或有团聚）",
    "ln I does not fall with q² at low q": "低 q 处 ln I 不随 q² 下降",
    "no straight low-q region in ln I against q²": "ln I 对 q² 在低 q 处没有直线段",
    "the curve ends at q·R_g = {end}, before the Porod region (q·R_g ≥ {start}) is wide enough":
        "曲线在 q·R_g = {end} 处结束，Porod 区（q·R_g ≥ {start}）不够宽",
    "the high-q range spans less than {decades} decades": "高 q 段不足 {decades} 个数量级",
    "the fit did not converge": "拟合没有收敛",
    "the exponent ended at a bound of the fit": "指数停在拟合边界上",
    "the constant background dominates the high-q points": "高 q 点以常数背景为主",
    "the exponent is uncertain by ±{error}": "指数的不确定度为 ±{error}",
    "the range q = {low}–{high} Å⁻¹ of the slope holds a peak at q = {q} Å⁻¹ (Bragg peaks, or the form-factor "
    "oscillations of particles of one size)":
        "斜率的拟合范围 q = {low}–{high} Å⁻¹ 内在 q = {q} Å⁻¹ 处有峰（Bragg 峰，或单分散颗粒形状因子的振荡）",
    "the slope changes too much along the high-q range (the upper half ends at a bound of the fit)":
        "高 q 段内斜率变化太大（上半段的指数停在拟合边界上）",
    # Porod exponent meanings (Hammouda 2010)
    "above 4: interfaces graded rather than sharp": "大于 4：界面是渐变的而不是锐利的",
    "near 4 (Porod): smooth, sharp interfaces": "接近 4（Porod）：光滑、锐利的界面",
    "between 3 and 4: rough interfaces (surface fractal, D_s = 6 − p)": "3 到 4 之间：粗糙界面（表面分形，D_s = 6 − p）",
    "between 2 and 3: a branched network or mass fractal (D_m = p)": "2 到 3 之间：支化网络或质量分形（D_m = p）",
    "near 2: Gaussian chains or thin sheets": "接近 2：高斯链或薄片",
    "between 1 and 2: open networks or chains": "1 到 2 之间：疏松网络或链",
    "near 1: thin rods": "接近 1：细棒",

    # GISAXS: the cuts of the frame (application/gisaxs_model_free.py, domain/film_fringes.py)
    "Without a model: the cuts of the GISAXS frame": "不依赖模型的结果：GISAXS 帧的切线",
    "{file} · αi = {incidence}° · vertical cut over columns {columns} · horizontal cut over rows {rows}":
        "{file} · αi = {incidence}° · 垂直切线取第 {columns} 列 · 水平切线取第 {rows} 行",
    "Vertical cut and its fringes": "垂直切线及其条纹",
    "Fringes: k′z against order": "条纹：k′z 对级次",
    "Horizontal cut: I against |qy|": "水平切线：I 对 |qy|",
    "The vertical cut with its fringes, the straight line through them, the horizontal cut with q*":
        "垂直切线及其条纹、穿过条纹的直线、标出 q* 的水平切线",
    "Maxima": "极大",
    "Minima": "极小",
    "Thickness or height d⊥": "厚度或高度 d⊥",
    "In-plane length 2π/q*": "面内长度 2π/q*",
    "{d} nm from {fringes} fringes along the vertical cut (αf = {low}–{high}°) at αc = {critical}°":
        "{d} nm，来自垂直切线上的 {fringes} 个条纹（αf = {low}–{high}°），按 αc = {critical}° 计算",
    "{d} nm from {fringes} fringes along the vertical cut (αf = {low}–{high}°) at αc = {critical}°; {shift} nm less "
    "for an αc 0.01° higher":
        "{d} nm，来自垂直切线上的 {fringes} 个条纹（αf = {low}–{high}°），按 αc = {critical}° 计算；αc 每高 0.01°，"
        "减小 {shift} nm",
    "{d} nm from {fringes} fringes along the vertical cut (αf = {low}–{high}°), for any film αc up to {critical}°":
        "{d} nm，来自垂直切线上的 {fringes} 个条纹（αf = {low}–{high}°），薄膜的 αc 在 {critical}° 以内取任何值都一样",
    "{lower} to {upper} nm from {fringes} fringes along the vertical cut (αf = {low}–{high}°), for the film's αc from "
    "{critical}° to 0":
        "{lower} 至 {upper} nm，来自垂直切线上的 {fringes} 个条纹（αf = {low}–{high}°），对应薄膜的 αc 从 {critical}° 到 0",
    "Maxima and minima evenly spaced in k′z = k√(sin²αf − sin²αc): Δk′z = 2π/d⊥ (αi fixed, so the period holds d⊥ "
    "once). A film whose interfaces are correlated and a layer of objects of one height both give such fringes. "
    "αc = {critical}°; the Fourier transform of the fringes gives {fourier} nm. The ± comes from the fringe positions "
    "only, not from αc.":
        "极大和极小在 k′z = k√(sin²αf − sin²αc) 上等间距：Δk′z = 2π/d⊥（αi 固定，所以一个周期只含一次 d⊥）。"
        "界面相关的薄膜和高度一致的物体层都会给出这样的条纹。αc = {critical}°；条纹的傅里叶变换给出 {fourier} nm。"
        "± 只来自条纹的位置，不含 αc 的误差。",
    "Maxima and minima evenly spaced in k′z = k√(sin²αf − sin²αc): Δk′z = 2π/d⊥. Without the film's αc, d⊥ is fitted "
    "at αc = 0 (the upper end) and at {critical}° (the lower end: {why}).":
        "极大和极小在 k′z = k√(sin²αf − sin²αc) 上等间距：Δk′z = 2π/d⊥。没有薄膜的 αc 时，分别在 αc = 0"
        "（上限）和 {critical}°（下限：{why}）下拟合 d⊥。",
    "Maxima and minima evenly spaced in k′z = k√(sin²αf − sin²αc): Δk′z = 2π/d⊥. Without the film's αc, d⊥ was fitted at αc = 0 and at {critical}° ({why}): the two agree within their errors, so the film's αc does not change it here. The ± comes from the fringe positions and half the difference of the two.":
        "极大和极小在 k′z = k√(sin²αf − sin²αc) 中等间距：Δk′z = 2π/d⊥。没有薄膜的 αc 时，d⊥ 在 αc = 0 和 {critical}°（{why}）各拟合一次：两者在误差内一致，所以这里薄膜的 αc 不改变它。± 来自条纹位置和两者之差的一半。",
    "the exit angle of the Yoneda band": "Yoneda 带的出射角",
    "the largest critical angle of common films at this wavelength": "此波长下常见薄膜的最大临界角",
    "none: {reason}": "无：{reason}",
    "the exit angles need αi": "出射角需要 αi",
    "the vertical cut has no points": "垂直切线没有数据点",
    "{d} nm at the maximum of the horizontal cut (|qy| = {q} Å⁻¹)": "{d} nm，在水平切线的极大处（|qy| = {q} Å⁻¹）",
    "{d} nm at a broad peak of the horizontal cut (|qy| = {q} Å⁻¹)": "{d} nm，在水平切线的宽峰处（|qy| = {q} Å⁻¹）",
    "{d} nm at a shoulder of the horizontal cut (|qy| = {q} Å⁻¹), no resolved peak":
        "{d} nm，在水平切线的肩部（|qy| = {q} Å⁻¹），没有分辨出的峰",
    "2π/q* of the strongest side maximum of the horizontal cut, read as Run Automatic Analysis reads it: a length scale, not necessarily the distance between particles. A form factor or the tail of the beam makes maxima and shoulders too, and a form factor that falls under the peak pulls it inward, so for particles the length is often larger than their centre distance; a model fit gives the distance. The ± comes from the position of the fitted peak.":
        "水平切线最强侧峰的 2π/q*，与自动分析的读法相同：这是一个长度尺度，不一定是颗粒间距。形状因子或光束拖尾也会产生极大和肩部，在峰下方下降的形状因子还会把峰往内拉，所以对颗粒来说，这个长度常常大于它们的中心间距；间距要由模型拟合给出。± 来自拟合峰的位置。",
    "2π/q* of the innermost broad maximum of the horizontal cut: the correlation peak of particles or domains, near their mean centre distance but typically larger, since the form factor falls under a broad peak and pulls its maximum inward (for particles that do not overlap it lies inside the first side maximum of their form factor), or a maximum of their form factor. The form factor and the background under a broad peak move its maximum by more than its statistical error, so it has no ±; a model fit gives the distance with its interval.":
        "水平切线上最内侧的宽极大的 2π/q*：颗粒或畴的关联峰（接近它们的平均中心间距，但通常更大，因为形状因子在宽峰下方下降，把极大往内拉；颗粒互不重叠时，它位于形状因子第一个旁极大之内），或它们形状因子的极大。形状因子和宽峰下方的背景使极大位置的移动超过其统计误差，所以不给 ±；间距及其区间要由模型拟合给出。",
    "none: no side maximum or change of slope of the horizontal cut away from qy = 0":
        "无：水平切线在 qy = 0 以外既没有侧峰，也没有斜率变化",
    "αc = {critical}° (apparent), electron density {rho} e⁻/Å³: the brightest Yoneda band, of the film or the "
    "substrate":
        "αc = {critical}°（表观值），电子密度 {rho} e⁻/Å³：最亮的 Yoneda 带，来自薄膜或基底",
    "Si {si}, SiO₂ {sio2}, glass {glass} e⁻/Å³ at this energy": "此能量下 Si 为 {si}、SiO₂ 为 {sio2}、玻璃为 {glass} e⁻/Å³",
    "the band matches Si, SiO₂ or glass (2σ): the substrate makes it": "这条带与 Si、SiO₂ 或玻璃相符（2σ）：它来自基底",
    "below Si, SiO₂ and glass (2σ): a less dense layer on the substrate makes it (a film, or particles with voids "
    "between them), or a polymer substrate such as Kapton; δ = {delta} at this energy":
        "低于 Si、SiO₂ 和玻璃（2σ）：它来自基底上一层较疏松的层（薄膜，或颗粒及其间的空隙），或来自 Kapton 这类聚合物基底；"
        "此能量下 δ = {delta}",
    "the density is too uncertain (2σ more than 10 % of it) to tell a layer on the substrate from the substrate":
        "密度的不确定度太大（2σ 超过其 10 %），无法区分基底上的一层和基底本身",
    "above Si, SiO₂ and glass (2σ): a denser substrate (sapphire, a metal) makes it, or αi or the beam centre is off":
        "高于 Si、SiO₂ 和玻璃（2σ）：它来自更致密的基底（蓝宝石、金属），或者 αi 或光束中心有偏差",
    "For a film, enter this δ in Fitting: Cut geometry and substrate… ▸ Top layer ▸ Layer material ▸ Typed δ, β.":
        "若是薄膜，可在拟合工作区输入这个 δ：切线几何与基底… ▸ 表层薄膜 ▸ 膜层材料 ▸ 输入 δ、β。",
    "If the substrate is Si or glass, check αi and the beam centre (Geometry).": "如果基底是 Si 或玻璃，请检查几何中的 αi 和光束中心。",
    "the film's critical angle in Refraction in the film, αc = {critical}°, lies well above this band: check the film's material and density, or the X-ray energy (expected only when the band comes from a substrate less dense than the film)":
        "“薄膜内的折射”中的薄膜临界角 αc = {critical}° 明显高于这一条带：请检查薄膜的材料和密度，或 X 射线能量（只有当条带来自比薄膜更稀疏的基底时才会如此）",
    "Check the film's critical angle: Mask & corrections ▸ Corrections ▸ Refraction in the film, αc.":
        "请检查薄膜的临界角：掩膜与校正 ▸ 校正 ▸ 薄膜内的折射，αc。",
    "at αc ≥ αi = {incidence}° the incident beam would not enter the film (only an evanescent wave), yet this frame shows the film's scattering":
        "在 αc ≥ αi = {incidence}° 时入射光束不会进入薄膜（只有倏逝波），但这张帧显示了薄膜的散射",
    "The Yoneda band lies where the exit angle equals the critical angle of the layer that makes it: αc = √(2δ), "
    "ρe = π sin²αc / (r_e λ²). Absorption moves the maximum slightly below αc, the angular resolution slightly "
    "above. αi = {incidence}° was measured on the frame from the specular reflection or the sample horizon. "
    "The ± of αc adds the error of the measured αi to that of the band's position.":
        "Yoneda 带位于出射角等于产生它的那一层的临界角处：αc = √(2δ)，ρe = π sin²αc / (r_e λ²)。吸收使极大略低于"
        " αc，角分辨率使它略高于 αc。αi = {incidence}° 由当前帧的镜面反射或样品地平线测得。"
        "αc 的 ± 是谱带位置的误差加上测得的 αi 的误差。",
    "at αf = {angle}° (exit angle)": "在 αf = {angle}°（出射角）",
    "at αf = {angle}° (exit angle), the brighter of two bands; the other at αf = {other}°":
        "在 αf = {angle}°（出射角），两条带中较亮的一条；另一条在 αf = {other}°",
    "αc = {critical}° (apparent), electron density {rho} e⁻/Å³ at the brighter of two Yoneda bands; αc = {other}°, "
    "{rho_other} e⁻/Å³ at the other: a film and its substrate":
        "两条 Yoneda 带中较亮的一条：αc = {critical}°（表观值），电子密度 {rho} e⁻/Å³；另一条：αc = {other}°，"
        "{rho_other} e⁻/Å³：分别来自薄膜和衬底",
    "The exit angle of the brightest diffuse row between the horizon and αf = 1.5°, at the critical angle of the film "
    "or the substrate. αi = {incidence}° as set, not measured on the frame; the ± is that of the band's position "
    "alone, at this αi.":
        "地平线与 αf = 1.5° 之间最亮的漫散射行的出射角，位于薄膜或衬底的临界角处。αi = {incidence}° 为设定值，"
        "不是在当前帧上测得的；± 只是谱带位置的误差，对应这个 αi。",
    "The exit angle of the brightest diffuse row between the horizon and αf = 1.5°, at the critical angle of the film "
    "or the substrate. αi = {incidence}° was measured from this band, with a critical angle assumed, so the band "
    "cannot give the critical angle back.":
        "地平线与 αf = 1.5° 之间最亮的漫散射行的出射角，位于薄膜或衬底的临界角处。αi = {incidence}° 是假定临界角"
        "后由这条带测得的，所以这条带不能再反推出临界角。",
    "The brightest diffuse row lies at or below the sample horizon, where no Yoneda band can be: αi = {incidence}° or "
    "the beam centre is likely off.":
        "最亮的漫散射行位于样品地平线上或地平线以下，那里不可能有 Yoneda 带：αi = {incidence}° 或光束中心很可能有偏差。",
    "none inside the range searched: the brightest row is at its end (αf = {angle}°)":
        "搜索范围内没有：最亮的行在范围的端点（αf = {angle}°）",
    "The intensity beside the specular rod still rises at the end of the range searched (from the horizon to αf = 1.5° "
    "or the top of the frame), so no band lies inside it, and no critical angle or electron density is read from it.":
        "镜面反射杆旁的强度在搜索范围（从地平线到 αf = 1.5° 或帧的顶端）的端点仍在上升，所以范围内没有 Yoneda 带，"
        "也不从中读出临界角或电子密度。",
    "none: no Yoneda band between the horizon and αf = 1.5°": "无：地平线与 αf = 1.5° 之间没有 Yoneda 带",
    "For one value, give the film's critical angle: Mask & corrections ▸ Corrections ▸ Refraction in the film, αc.":
        "要得到单一数值，请给出薄膜的临界角：掩膜与校正 ▸ 校正 ▸ 薄膜内的折射，αc。",
    "No rod continues above the rings through the cut's maximum, and its maxima stand at the ratios of one lattice's reflections in |q| = (q_y² + q′_z²)^½, with q′_z of the cut in the film: domains of every orientation, whose spacings are 2π/|q| (Physics and Methods 8.4). The ± joins the maxima's positions and the spread of q′_z over the cut's rows; an αc 0.01° higher changes d by {shift} nm.":
        "经过切线极大的环以上没有棒延续，而且切线的极大在 |q| = (q_y² + q′_z²)^½ 中位于同一晶格反射的比值上，其中 q′_z 是切线在薄膜内的值：各种取向的畴，其间距为 2π/|q|（《物理与方法》8.4 节）。± 综合了极大的位置和 q′_z 在切线各行上的分布；αc 高 0.01° 时 d 变化 {shift} nm。",
    "No rod continues above the rings through the cut's maximum, and its maxima q_y,j fit q_y,j² = Q₁² m_j/m₁ − q′_z² of one lattice's reflections m_j, with one q′_z for all ({qz} ± {qz_err} Å⁻¹): domains of every orientation, whose spacings are 2π/|q|. Neither αi nor the film's αc enters d; the ± comes from the maxima's positions, not from the calibration (distance, pixel size, wavelength) (Physics and Methods 8.4).":
        "经过切线极大的环以上没有棒延续，而且切线的极大 q_y,j 符合同一晶格反射 m_j 的 q_y,j² = Q₁² m_j/m₁ − q′_z²，所有极大共用一个 q′_z（{qz} ± {qz_err} Å⁻¹）：各种取向的畴，其间距为 2π/|q|。d 与 αi 和薄膜的 αc 都无关；± 来自极大的位置，不含标定（距离、像素尺寸、波长）的误差（《物理与方法》8.4 节）。",
    "2π/q_y of the cut's maximum, {d} nm, is not the ring spacing":
        "切线极大的 2π/q_y = {d} nm 不是环的间距",
    "a spacing of the plane of the film; for rings it is 2π/|q| (row Rod or ring)":
        "这是薄膜平面内的间距；对环来说是 2π/|q|（见“棒还是环”一行）",
    "not determined until the film's αc is set: rings with d{index} = {ring_d} nm if it is about {critical}° (row Rod or ring)":
        "未确定，需先设置薄膜的 αc：若 αc 约为 {critical}°，则为 d{index} = {ring_d} nm 的环（见“棒还是环”一行）",
    "not determined at the film's αc of {set}°: rings with d{index} = {ring_d} nm if it is about {critical}° (row Rod or ring)":
        "在薄膜的 αc = {set}° 下未确定：若 αc 约为 {critical}°，则为 d{index} = {ring_d} nm 的环（见“棒还是环”一行）",
    "The maxima stand at the ratios of one lattice's reflections in |q| = (q_y² + q′_z²)^½ only at another film's αc, and no rod continues above the rings: domains of every orientation, whose spacings are 2π/|q|. q′_z of the cut depends on the film's critical angle: check it in Mask & corrections ▸ Corrections ▸ Refraction in the film, αc (Physics and Methods 8.4).":
        "只有在另一个薄膜 αc 下，这些极大才位于某一晶格的反射在 |q| = (q_y² + q′_z²)^½ 中的比值处，且没有棒在环以上延续：各种取向的畴，其间距是 2π/|q|。切线的 q′_z 取决于薄膜的临界角：请在 掩膜与校正 ▸ 校正 ▸ 薄膜内的折射，αc 中检查它（《物理与方法》8.4 节）。",
    "The maxima stand at the ratios of one lattice's reflections in |q| = (q_y² + q′_z²)^½, and no rod continues above the rings: domains of every orientation, whose spacings are 2π/|q|. q′_z of the cut depends on the film's critical angle: give it in Mask & corrections ▸ Corrections ▸ Refraction in the film, αc, for d and the lattice length here (Physics and Methods 8.4).":
        "这些极大位于某一晶格的反射在 |q| = (q_y² + q′_z²)^½ 中的比值处，且没有棒在环以上延续：各种取向的畴，其间距是 2π/|q|。切线的 q′_z 取决于薄膜的临界角：在 掩膜与校正 ▸ 校正 ▸ 薄膜内的折射，αc 中给出它，这里就给出 d 和晶格长度（《物理与方法》8.4 节）。",
    "the maxima of the vertical cut lie where it crosses the rings of the in-plane structure (row Rod or ring), not fringes of one thickness":
        "垂直切线的极大位于它与面内结构的环相交之处（见“棒还是环”一行），不是同一厚度的条纹",
    "Move or widen the vertical cut (Cuts) so that it reaches higher exit angles.":
        "移动或加宽垂直切线（切线），使它达到更高的出射角。",
    "Fit the vertical cut in Fitting: Analyze ▸ Send Both Cuts to Fitting.":
        "在拟合中拟合垂直切线：分析 ▸ 把两条切线都发送到拟合。",
    "Enter αi in the command bar.": "请在命令栏中填写 αi。",
    "Send to Fitting fits particles and the distance between them.": "发送到拟合后可拟合颗粒及其间距。",
    "To read it as the critical angle and the electron density, measure αi on the frame: Geometry ▸ Measure from "
    "frame.":
        "要把它读作临界角和电子密度，请在当前帧上测量 αi：几何 ▸ 从当前帧测量。",
    "Check αi and the beam centre (Geometry).": "请检查 αi 和光束中心（几何）。",
    "{points} points of the vertical cut above αf = {low}°, at least 20 needed":
        "垂直切线在 αf = {low}° 以上只有 {points} 个点，至少需要 20 个",
    "no evenly spaced fringes along the vertical cut above αf = {low}°": "垂直切线在 αf = {low}° 以上没有等间距的条纹",
    "fewer than three fringes along the vertical cut above αf = {low}° ({extrema} maxima and minima, at least 3 of "
    "each needed)":
        "垂直切线在 αf = {low}° 以上的条纹少于三个（共 {extrema} 个极大和极小，各需至少 3 个）",
    "the oscillations of the vertical cut above αf = {low}° are not evenly spaced in k′z":
        "垂直切线在 αf = {low}° 以上的振荡在 k′z 上不等间距",
    # Batch Export ▸ Numbers without a model (every frame of a GISAXS series)
    ("GISAXS: in every frame the thickness or height d⊥ from the fringes of the vertical cut, the in-plane length "
     "2π/q* of the horizontal cut and the Yoneda band, as Results gives them for the frame on screen"):
        "GISAXS：对每一帧给出由垂直切线的条纹得到的厚度或高度 d⊥、水平切线的面内长度 2π/q* 和 Yoneda 带，与结果页对当前帧给出的相同",
    ("Each frame on its own cuts: the thickness or height d⊥ from the fringes of the vertical cut (a range without "
     "the film's αc), the in-plane length 2π/q* of the horizontal cut and the exit angle of the Yoneda band; no model"):
        "每帧用它自己的切线：由垂直切线的条纹得到厚度或高度 d⊥（未设定薄膜的 αc 时为一个范围）、水平切线的面内长度 2π/q* 和"
        " Yoneda 带的出射角；不用模型",
    "no fringes along the vertical cut in {count} (a result: no layer of one thickness)":
        "{count} 帧的垂直切线上没有条纹（这是结果：没有单一厚度的层）",
    ("the brightest diffuse row below the sample horizon in {count}: check αi and the beam centre (Geometry), then "
     "export again"):
        "{count} 帧最亮的漫散射行在样品地平线以下：请检查 αi 和光束中心（几何），再重新导出",
    ("numbers without a model: d⊥ in {d_perp} of {frames} frames, 2π/q* in {in_plane}, the Yoneda band in "
     "{yoneda} — the note column says why a number is missing"):
        "不依赖模型的数值：{frames} 帧中 {d_perp} 帧有 d⊥，{in_plane} 帧有 2π/q*，{yoneda} 帧有 Yoneda 带——缺少的原因见 note 列",
    "numbers without a model: d⊥, 2π/q* and the Yoneda band in all {frames} frames":
        "不依赖模型的数值：全部 {frames} 帧都有 d⊥、2π/q* 和 Yoneda 带",
    "No vertical cut for this frame.": "这一帧没有垂直切线。",
    "No numbers": "没有数值",
    "not a GISAXS frame: the numbers without a model are of the GISAXS cuts":
        "不是 GISAXS 帧：不依赖模型的数值来自 GISAXS 的切线",
    "at αf = {angle}°, at or below the sample horizon: αi or the beam centre is likely off":
        "在 αf = {angle}°，位于样品地平线上或地平线以下：αi 或光束中心很可能有偏差",
    "A shorter sample–detector distance reaches the maximum; in a series, the frames in which it has moved inside the "
    "range give it.": "缩短样品到探测器的距离可以测到这个极大；在序列中，峰移入测量范围之后的帧会给出它。",
    ("not a Yoneda band: the brightest row is at αf = {angle}°, above the critical angle of any material "
     "({limit}° at most at this wavelength); αi or the beam centre is likely off"):
        "不是 Yoneda 带：最亮的一行在 αf = {angle}°，高于任何材料的临界角（这个波长下至多 {limit}°）；αi 或光束中心很可能有偏差",
    ("not a Yoneda band: the brightest row (αf = {angle}°) is the row of the specular spot found on the frame, which "
     "gives αi = {measured}° against the {incidence}° in use; αi or the beam centre is likely off"):
        "不是 Yoneda 带：最亮的一行（αf = {angle}°）正是帧上找到的镜面反射斑所在的行，由它得到 αi = {measured}°，"
        "而正在使用的是 {incidence}°；αi 或光束中心很可能有偏差",
    ("The reflected beam spreads along its row on the detector; where that row is the brightest beside the specular "
     "rod, the automatic cut follows it. The spot lies 2αi above the beam centre: with αi as set, the beam centre's y "
     "is off (it counts from the top edge of the image as shown); with the centre right, αi is the frame's. No "
     "critical angle or electron density is read from it."):
        "反射光束在探测器上沿它所在的行展开；这一行若是镜面反射杆旁最亮的一行，自动切线就会落在它上面。反射斑位于光束中心"
        "上方 2αi 处：若 αi 设得对，光束中心的 y 有偏差（y 从所显示图像的上边缘算起）；若光束中心对，αi 应取帧上测得的值。"
        "不从这一行读取临界角或电子密度。",
    ("not a Yoneda band: the brightest row (αf = {angle}°) is the row of the reflected beam (the specular spot found "
     "on the frame gives αi = {measured}°, consistent with the {incidence}° in use); at this αi it outshines the band, "
     "which lies below αf = {limit}°"):
        "不是 Yoneda 带：最亮的一行（αf = {angle}°）是反射光束所在的行（帧上找到的镜面反射斑给出 αi = {measured}°，"
        "与正在使用的 {incidence}° 相符）；在这个 αi 下它比 Yoneda 带更亮，Yoneda 带在 αf = {limit}° 以下",
    ("The reflected beam spreads along its row on the detector; at an αi above the critical angles of the sample that "
     "row is brighter than the Yoneda band, and the automatic cut follows it. The spot agrees with αi and the beam "
     "centre, so neither needs changing. No critical angle or electron density is read from it."):
        "反射光束在探测器上沿它所在的行展开；αi 高于样品的临界角时，这一行比 Yoneda 带更亮，自动切线就会落在它上面。"
        "反射斑与 αi 和光束中心相符，两者都不需要改。不从这一行读取临界角或电子密度。",
    "To cut at the band, drag the yellow band on the image down to a bright diffuse row below that angle.":
        "要在 Yoneda 带处切线，把图像上的黄色带向下拖到这个角度以下一条明亮的漫散射行。",
    ("A Yoneda band lies at the critical angle of the film or the substrate, never above that of osmium, the "
     "densest solid (0.40° per Å of wavelength; the limit adds a tenth). A brightest row higher up comes from "
     "a beam centre or αi that "
     "is off (in Geometry, y counts from the top edge of the image as shown), or from a Bragg or form-factor "
     "maximum brighter than the band. No critical angle or electron density is read from it."):
        "Yoneda 带位于薄膜或衬底的临界角处，不会高于最致密的固体锇的临界角（每 Å 波长 0.40°；判断时另加十分之一的余量）。更高处的最亮行来自有偏差的"
        "光束中心或 αi（在几何中，y 从所显示图像的上边缘算起），或来自比带更亮的布拉格极大或形状因子极大。不从它读取临界角"
        "或电子密度。",
    "Check the beam centre (y counts from the top edge of the image) and αi in Geometry.":
        "请在几何中检查光束中心（y 从图像的上边缘算起）和 αi。",
    ("The Yoneda band lies where the exit angle equals the critical angle of the layer that makes it: "
     "αc = √(2δ), ρe = π sin²αc / (r_e λ²). Absorption moves the maximum slightly below αc, the angular "
     "resolution slightly above. αi = {incidence}° as set; the specular reflection or the sample "
     "horizon on the frame gives {measured}°, which agrees. The ± of αc adds the error of the measured "
     "αi to that of the band's position."):
        ("Yoneda 带位于出射角等于产生它的那一层的临界角处：αc = √(2δ)，ρe = π sin²αc / (r_e λ²)。吸收使极大略低于"
         " αc，角分辨率使它略高于 αc。αi = {incidence}° 为设定值；当前帧的镜面反射或样品地平线给出 {measured}°，"
         "与之一致。αc 的 ± 是谱带位置的误差加上测得的 αi 的误差。"),
    "a more significant maximum lies farther out, at |qy| = {q} Å⁻¹ (2π/q {d} nm): another length of the sample, a maximum of the form factor or a second order; a model fit tells which":
        "更外侧的 |qy| = {q} Å⁻¹ 处还有一个更显著的极大（2π/q 为 {d} nm）：是样品的另一个长度、形状因子的极大还是二级峰，由模型拟合判断",
    "no other maximum of the cut stands where hexagonal order (√3, 2, √7 × q*) or lamellae (2, 3 × q*) have their next reflections, so the cut does not tell the arrangement: a minimum of the particles' form factor can hide those reflections, and particles without long-range order give the first maximum alone":
        "切线在六方有序（√3、2、√7 × q*）或层状（2、3 × q*）的后续反射位置上都没有别的极大，因此切线定不了排列方式：颗粒形状因子的极小可能把这些反射遮住，而没有长程有序的颗粒只给出第一个极大",
    "a gap of the cut, from {low} to {high} Å⁻¹, hides {ratios} × q* ({where} Å⁻¹)":
        "切线在 {low} 至 {high} Å⁻¹ 之间的空缺遮住了 {ratios} × q*（{where} Å⁻¹）",
    "the cut ends at {end} Å⁻¹, below {ratios} × q*":
        "切线止于 {end} Å⁻¹，低于 {ratios} × q*",
    "this frame's Yoneda band lies at row {row} (αf {angle}°), outside the horizontal cut (rows {low}–{high}): 2π/q* is read at another exit angle and can differ from the band's; Auto Cuts (Cuts) puts the cut on the band":
        "这一帧的 Yoneda 带在第 {row} 行（αf {angle}°），不在水平切线（第 {low}–{high} 行）之内：2π/q* 是在另一个出射角读出的，可能与带上的不同；“自动切线”（切线步骤）会把切线放到带上",
}

__all__ = ["MODEL_FREE_ZH"]
