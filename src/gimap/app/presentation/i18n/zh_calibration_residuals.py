"""Chinese text for ring-point calibration residuals."""

CALIBRATION_RESIDUALS_ZH = {
    "Automatic fit residual": "自动拟合残差",
    "Ring-point RMS {before} px before refinement, {after} px after":
        "环上点的 RMS 在精修前为 {before} px，精修后为 {after} px",
    "Ring-point RMS {rms} px": "环上点的 RMS 为 {rms} px",
    "Ring-radius RMS {rms} px": "环半径的 RMS 为 {rms} px",
    "none fits well (best {standard}: {rings} rings, ring-radius RMS {rms} px): the image may show another standard, "
    "the energy or pixel size may be wrong, or the rings are too weak":
        "均不吻合（最佳为 {standard}，{rings} 个环，环半径 RMS 为 {rms} px）：可能是其他标样、能量或像素尺寸有误，或衍射环太弱",
    "clear: {standard} ({rings} rings, ring-radius RMS {rms} px) beats {second} ({second_rings} rings, ring-radius RMS {second_rms} px)":
        "明确：{standard}（{rings} 个环，环半径 RMS 为 {rms} px）优于 {second}（{second_rings} 个环，环半径 RMS 为 {second_rms} px）",
    "clear: {standard} ({rings} rings, ring-radius RMS {rms} px)": "明确：{standard}（{rings} 个环，环半径 RMS 为 {rms} px）",
    "RMS difference between observed and predicted ring radii at the automatic ring-matching step "
    "(azimuthal average).":
        "自动匹配衍射环时，观测环半径（方位角平均）与预测环半径之差的均方根。",
    "RMS distance of the fitted ring points from the rings of this geometry.":
        "拟合所用的环上点与此几何预测的衍射环之间距离的均方根。",
    "Before refinement, the RMS on these points was {rms} px.":
        "精修前，同一组点的 RMS 为 {rms} px。",
    "Fitting the same points with zero tilt gives {rms} px.":
        "在倾斜为零时拟合同一组点，RMS 为 {rms} px。",
    "{n} · |Δq/q| ≤ {largest} %": "{n} 个 · |Δq/q| ≤ {largest} %",
    "The image integrated with this geometry puts the lines of the standard at q measured − q expected (Δq/q):\n"
    "{each}\nMean |Δq/q| {mean} %, largest {largest} %. This is the error of q the geometry gives. One line far from "
    "the others points to a misidentified ring or an asymmetric peak; all of them off together, to a wrong wavelength "
    "or standard.":
        "用这个几何积分图像后，标准样各条谱线的位置偏差（q 测量 − q 理论，Δq/q）：\n{each}\n平均 |Δq/q| {mean} %，"
        "最大 {largest} %。这就是这个几何给出的 q 的误差。只有一条线明显偏离，多半是环认错或峰不对称；所有线一起偏离，"
        "多半是波长或标准样不对。",
    "line {line} (q = {q} Å⁻¹): {relative} %": "第 {line} 条线（q = {q} Å⁻¹）：{relative} %",
}
