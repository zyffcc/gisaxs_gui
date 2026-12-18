"""Analyze ▸ Results in SAXS (transmission) mode: the numbers of the full-ring I(q) that need no model."""

MODEL_FREE_ZH = {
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
}

__all__ = ["MODEL_FREE_ZH"]
