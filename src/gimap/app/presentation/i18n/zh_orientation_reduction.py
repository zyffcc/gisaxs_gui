"""Pixel corrections and the exit-angle selection for GIWAXS ring profiles."""

ORIENTATION_REDUCTION_ZH = {
    "The Lorentz exclusion half-width must be finite and nonnegative.": "洛伦兹排除带半宽必须是有限的非负数。",
    "The orientation minimum exit angle must be between 0° and 90°.": "取向分析的最低出射角必须在 0° 到 90° 之间。",
    "I (summed counts)": "I（计数之和）",
    "Intensity (see legend)": "强度（见图例）",
    "Select the ring again to measure its background before the Lorentz correction.":
        "请重新选择衍射环，以测量洛伦兹校正前的背景。",
    "No valid pixels for the corrected map or radial curve.": "校正后的图和径向曲线没有有效像素。",
    "{name} (sum)": "{name}（总和）",
    "{name} (mean)": "{name}（均值）",
    "Lorentz factor for peak areas": "峰面积的洛伦兹因子",
    "Weight crystalline intensities by cos αi |qy|/k. The radial curve sums these pixels in each q bin.":
        "用 cos αi |qy|/k 对晶体散射强度加权。径向曲线在每个 q 区间对这些像素求和。",
    "Exclude |qy|/k below this many horizontal pixel widths divided by distance.":
        "排除 |qy|/k 小于此像素数乘以水平像素宽度再除以样品到探测器距离的区域。",
    "Incidence-plane half-width": "入射面排除带半宽",
    "Orientation minimum αf": "取向分析的最低出射角 αf",
    "Automatic uses twice the film critical angle, or twice the incidence angle.":
        "自动取薄膜临界角的两倍；未给临界角时取入射角的两倍。",
    "When off, still correct ring profiles I(χ)": "未勾选时，环剖面 I(χ) 仍作偏振校正",
    "Ring orientation (Hermans f, pole model) with the factor the wavelength indicates: 0.99 (synchrotron), "
    "0 at a laboratory Kα wavelength. With Polarisation ticked, the ring profiles use its factor.":
        "环取向（Hermans f、极点模型）使用波长对应的因子：同步辐射为 0.99，实验室 Kα 波长为 0。勾选“偏振，因子”时，环剖面使用该因子。",
    "Ring orientation uses polarisation by default. Map and radial intensity corrections are optional.":
        "环取向分析默认作偏振校正。图像和径向曲线的强度校正可按需开启。",
    "Optional upper χ limit after the minimum exit angle in Mask & Corrections.":
        "在“掩膜与校正”中指定最低出射角后，还可在这里限制拟合的 χ 上限。",
    "Correct I(χ) for how each bin samples the ring":
        "按每个区间对环的采样校正 I(χ)",
    "The pixels of a χ bin can lie mostly at the centre of a narrow ring or mostly at its edges. Each bin is divided by the mean of the ring's radial profile (the Gaussian fitted to I(q)) at its pixels, relative to its mean over the q window. Off: each bin is the plain mean of its pixels.":
        "一个 χ 区间的像素可能大多落在窄环的中心，也可能大多落在环的边缘。每个区间除以环的径向轮廓（对 I(q) 拟合的高斯）在其像素处的平均值，再除以该轮廓在 q 窗口内的平均值。未勾选时，每个区间是其像素的简单平均。",
}
