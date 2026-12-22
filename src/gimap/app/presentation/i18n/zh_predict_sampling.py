"""Chinese text for the Predict parameters sampling notice."""

PREDICT_SAMPLING_ZH = {
    "This cut has {count} fitted points. The validation grid has 397 equally spaced points "
    "from 0.02 to 2 nm⁻¹ (Δq = 0.005 nm⁻¹).":
        "此切线有 {count} 个点参与拟合。验证网格在 0.02 至 2 nm⁻¹ 之间有 397 个等间距点（Δq = 0.005 nm⁻¹）。",
    "At the intensity maximum (|q| = {peak} nm⁻¹), Δq is {spacing} nm⁻¹ "
    "({ratio} times the validation spacing).":
        "在强度最大处（|q| = {peak} nm⁻¹），Δq 为 {spacing} nm⁻¹，是验证网格间距的 {ratio} 倍。",
    "Fewer than 80 fitted points. Check whether the measured features are resolved.":
        "参与拟合的点少于 80 个。请检查数据点能否分辨曲线上的特征。",
    "With more than 400 fitted points, the sampling of the intervals may not converge; the solutions "
    "are then compared by χ² and their number of values. "
    "To fit fewer, narrow the Fitting range (Curve step) to the q where the curve has its features.":
        ("参与拟合的点多于 400 个时，求区间的抽样可能不收敛，这时按 χ² 和数值个数比较各解。要减少点数，请把拟合范围"
         "（曲线步骤）收窄到曲线有特征的 q 区间。"),
}
