"""Chinese text for Predict parameters results in a GISAXS automatic analysis."""

GISAXS_POSTERIOR_ZH = {
    "Do not use {names} as a measured radius. The model fails at this q_z·R.":
        "此处 q_z·R 超出模型适用范围。请勿把 {names} 当作实测半径。",
    "The approximation at q_z = 0 can bias {names}.":
        "q_z = 0 近似可能使 {names} 有偏差。",
    "The intervals for {names} are uncalibrated at this q_z·R.":
        "此处 q_z·R 下，{names} 的区间未经校准。",
    "Height h (nm)":
        "高度 h (nm)",
    "Poor fit":
        "拟合不佳",
    "Predict parameters on {curve} compared the solutions by BIC weight after evidence sampling failed.":
        "证据抽样失败，预测参数对 {curve} 的解按 BIC 权重作了比较。",
    "{n} solutions have a BIC weight of at least {limit} ({solutions}).":
        "有 {n} 个解的 BIC 权重至少为 {limit}（{solutions}）。",
    ("The sampling of the posterior did not converge, so the solutions are ranked by normalised BIC weights. The BIC "
     "counts a model error of 5 % of the intensity on every point; χ²ᵣ in the last column uses the counting errors "
     "alone, so a solution with a higher χ²ᵣ can rank first (Physics and Methods 9.13)."):
        "后验抽样没有收敛，所以各解按归一化的 BIC 权重排序。BIC 在每个点上计入强度 5 % 的模型误差；最后一列的 χ²ᵣ 只用计数误差，"
        "所以 χ²ᵣ 较高的解也可能排在第一（《物理与方法》9.13 节）。",
    "{n} solutions have BIC weights ≥ {limit}. Select a row to compare their fits.":
        "{n} 个解的 BIC 权重 ≥ {limit}。选择表格行来比较拟合曲线。",
    "{model} R {radius} nm (BIC weight {p}, χ²ᵣ {chi2})": "{model} R {radius} nm（BIC 权重 {p}，χ²ᵣ {chi2}）",
    "CSV: every solution with its BIC weight, parameters (nm), intervals and χ²ᵣ.":
        "CSV：每个解的 BIC 权重、参数（nm）、区间和 χ²ᵣ。",
    "Posterior median {value} (68 % {low}–{high})": "后验中位数 {value}（68 % 区间 {low}–{high}）",
    "{points} points, |qy| {low}–{high} Å⁻¹ ({low_nm}–{high_nm} nm⁻¹). {screen}. {algorithm}. "
    "BIC fallback intervals use least-squares errors.":
        "{points} 个点，|qy| 为 {low}–{high} Å⁻¹（{low_nm}–{high_nm} nm⁻¹）。{screen}。{algorithm}。"
        "回退到 BIC 后，报告区间采用最小二乘误差。",
}
