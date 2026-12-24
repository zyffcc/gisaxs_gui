"""Concise fitting feedback and complete-solution selection."""
FIT_CONTROLS_ZH = {
    "Restore fit and errors": "恢复拟合与误差",
    "Choosing a prediction replaces the fit. Undo restores the fit and its errors.":
        "选用预测解会替换当前拟合。撤销可恢复拟合与误差。",
    "Optimizer converged · poor fit": "优化已收敛 · 拟合差",
    "Next: Predict parameters proposes particle shapes and start values from the curve; then check the model (shape, "
    "structure factor) and the fitting range.":
        "下一步：用“预测参数”从曲线给出粒子形状和起始值；再核对模型（形状、结构因子）和拟合范围。",
    "Next: Predict parameters here, on this curve with this model: the solution comes from Analyze's run, whose "
    "search can end elsewhere; then check the model (shape, structure factor, substrate) and the fitting range.":
        "下一步：在这里用“预测参数”拟合这条曲线和这个模型：这个解来自分析页的运行，两处的搜索可能停在不同的结果上；"
        "再核对模型（形状、结构因子、基底）和拟合范围。",
    "Next: check the model (particle shape, structure factor) and the fitting range, or Search the ranges.":
        "下一步：核对模型（粒子形状、结构因子）和拟合范围，或用“在范围内搜索”。",
    "Next: the curve has a peak near q = {q} nm⁻¹ (2π/q = {d} nm) that the model misses: turn on S(q), the "
    "interference between neighbours, and Refine; the button starts the distance from the peak.":
        "下一步：曲线在 q = {q} nm⁻¹ 附近（2π/q = {d} nm）有一个模型没有拟合到的峰：打开 S(q)（相邻颗粒之间的干涉）"
        "再精修；按钮按峰的位置设定距离的起点。",
    "Turn On S(q) and Refine": "打开 S(q) 并精修",
    "Next: the curve has a peak near q = {q} nm⁻¹ (2π/q = {d} nm) that the fitted S(q) does not reproduce: the distance started too far from it. Start the distance from the peak and Refine.":
        "下一步：曲线在 q = {q} nm⁻¹ 附近（2π/q = {d} nm）有一个峰，拟合的 S(q) 没有再现它：距离的起点离峰太远。按峰的位置重设距离的起点再精修。",
    "Start Distance from the Peak and Refine": "按峰位重设距离并精修",
    "Next: check the model (particle shape, structure factor) and the fitting range.":
        "下一步：核对模型（粒子形状、结构因子）和拟合范围。",
    "Next: the sizes spread, and the curve near and below the interference peak depends on how they sit among their neighbours (Model ▸ Coupling). This fit takes {current}; Refine with {other} and compare χ²ᵣ.":
        "下一步：尺寸有分布，干涉峰附近及其以下的曲线取决于不同尺寸的颗粒在近邻中怎样排列（模型 ▸ 耦合）。这次拟合用的是 {current}；用 {other} 精修并比较 χ²ᵣ。",
    "LMA (each size among neighbours of its own size)":
        "LMA（每种尺寸的颗粒周围都是同样尺寸的近邻）",
    "DA (sizes independent of positions)":
        "DA（尺寸与位置无关）",
    "Refine with {coupling}":
        "用 {coupling} 精修",
    "With {coupling} the same model fitted with χ²ᵣ {chi2} (Undo returns to that fit).":
        "同一模型用 {coupling} 拟合时 χ²ᵣ 为 {chi2}（撤销可回到那次拟合）。",
    ("Next: the particles sit on the top surface of the coated substrate. If they are inside the layer "
     "(nanoparticles in a polymer film, pores in an oxide), they scatter with the layer's own field: place them "
     "inside it and Refine, then compare χ²ᵣ."):
        "下一步：颗粒放在镀膜基底的表面上。如果它们在膜层内（聚合物膜中的纳米颗粒、氧化物中的孔），它们在膜层自身的场中"
        "散射：把它们放进膜层内再精修，然后比较 χ²ᵣ。",
    "Place Them Inside the Layer and Refine": "放进膜层内并精修",
    "With the particles on the top surface the same model fitted with χ²ᵣ {chi2} (Undo returns to that fit).":
        "颗粒在表面上时，同一模型拟合的 χ²ᵣ 为 {chi2}（撤销可回到那次拟合）。",
    "Predict Parameters": "预测参数",
    "Substrate changed after Predict parameters: Fit refines the values in Model on it; Predict Parameters searches "
    "again with it.": "预测参数之后改了基底：“拟合”在新基底上精修模型中的数值；“预测参数”用新基底重新搜索。",
    "The substrate or the angles in Model changed after the search (an edit or Undo): the solutions below were found "
    "with the ones before. Predict parameters searches with these.":
        "搜索之后模型中的基底或角度变了（编辑或撤销）：下面的解是用原来的基底和角度找到的。预测参数会用现在的再搜索。",
    "Poor fit. Check the residuals, model and σ before quoting any fitted value (including size and spacing) or its uncertainty.":
        "拟合差。请先核对残差、模型和 σ，暂勿引用粒径、间距等拟合值及其不确定度。",
    "The model misses the curve systematically: the residuals stay on one side along stretches of the curve. Check "
    "them and the model (particle shape and size distribution; for a GISAXS cut also the substrate and the angles) "
    "before quoting any fitted value or its uncertainty.":
        "模型系统性地偏离曲线：残差在曲线的一段段上持续偏向一侧。请先核对残差和模型（颗粒形状和尺寸分布；GISAXS 切线还要核对基底和角度），"
        "暂勿引用拟合值及其不确定度。",
    "Where the model departs from the curve by more than the counting noise, it departs by up to {percent} % of the "
    "intensity: precise data show small effects the model leaves out (binning, q resolution, the shape of the size "
    "distribution). The values are usable; their ± treat these deviations as noise, so they may be too small.":
        "模型偏离曲线超出计数噪声的地方，偏差最多达强度的 {percent} %：精度很高的数据显出模型没有包含的小效应"
        "（分箱、q 分辨率、尺寸分布的形状）。拟合值可以使用；其 ± 把这些偏差当作噪声，可能偏小。",
    "The optimizer did not converge. Treat all parameters and errors as provisional.":
        "优化未收敛。所有参数及误差仅供试算参考。",
    "did not improve on the start values": "未能比起始值更好（保留起始值）",
    "The fit did not improve on the start values: they are kept.": "拟合未能比起始值更好：保留起始值。",
    "Only {points} points in the fitting range for {free} free values: a fit needs at least {minimum}. Fix some values or widen the fitting range.":
        "拟合范围内只有 {points} 个点，却有 {free} 个自由量：拟合至少需要 {minimum} 个点。请固定一些量或放宽拟合范围。",
    "No point of the curve has an intensity above zero: there is nothing a model can be fitted to.":
        "曲线中没有强度大于零的点：没有可供模型拟合的数据。",
    "Too few points to fit (at least 3 in the fitting range)": "点太少，无法拟合（拟合范围内至少要有 3 个点）",
    "{count} points with a zero, negative or missing σ were left out: they cannot be weighted. The other {points} points are fitted with the σ of the file.":
        "有 {count} 个点的 σ 为零、为负或缺失，已被略去：它们无法加权。其余 {points} 个点按文件中的 σ 拟合。",
    "No upper limit": "不设上限",
    "fit1d cannot preserve {parameter} in its native model. Use Refine or Search for this constraint.": "fit1d 的原生模型无法保留 {parameter} 约束。请使用精修或范围搜索。",
    "fit1d supports a fixed background, not a background range. Use Refine or Search for this constraint.": "fit1d 支持固定背景，但不支持背景范围约束。请使用精修或范围搜索。",
    "SAXS has no structure factor: choose GISAXS to constrain D or its disorder.": "SAXS 没有结构因子：请选 GISAXS 以约束 D 或间距无序度。",
    "SAXS has no low-q term: choose GISAXS to constrain its exponent.": "SAXS 没有低 q 项：请选 GISAXS 以约束其指数。",
    "fit1d applies the structure factor to every population: enable it in Model or choose SAXS.": "fit1d 对所有粒子群应用结构因子：请在模型中启用它，或选择 SAXS。",
    "fit1d low-q exponent must be within 0.5–12.": "fit1d 的低 q 指数必须在 0.5–12 范围内。",
    "No candidate preserves Model's constraints. Use Refine or Search with the current model.": "没有候选解能保留模型的约束。请使用当前模型进行精修或范围搜索。",
    "Fit details…": "拟合详情…",
    "Fit details": "拟合详情",
    "Best solution": "最佳解",
    "Equivalent solution {index}": "等价解 {index}",
    "Show components": "显示组分",
    "Choose a complete solution: all parameters and curves change together.": "选择一整套解：所有参数和曲线一起切换。",
    "Prediction finished: χ²/point {chi2}.": "预测完成：χ²/点 {chi2}。",
    "Resolve default ranges during composition search": "搜索组成时处理默认范围边界",
    "Only automatic composition searches may extend the predictor's default ranges. Model's fixed values and min–max ranges are always kept. See Fit details for boundary diagnostics.": "只有自动搜索组成时，才可扩展预测器的默认范围。模型中的固定值和上下限始终保留。边界诊断见拟合详情。",
    "Predict, best so far: {label} · χ²ᵣ {chi2}": "预测参数，目前最好：{label} · χ²ᵣ {chi2}",
    "Predict, just refined: {label} · χ²ᵣ {chi2}": "预测参数，刚精修完：{label} · χ²ᵣ {chi2}",
    "Predict, the network's first guess: {label}": "预测参数，网络的初猜：{label}",
    "The computer ran out of memory. Close other programs and run it again.":
        "电脑的内存已用完。请关闭其他程序后再运行一次。",
    "Model has fixed values or custom ranges. Choose The particles in Model to keep them.": "模型有固定值或自定义范围。请选择“模型中的粒子”以保留这些约束。",
}
