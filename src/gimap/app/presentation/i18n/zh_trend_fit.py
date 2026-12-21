"""Chinese for Fit trend (Series ▸ batch fitting ▸ Parameter trend): a straight line, an exponential approach,
Avrami (JMAK) and a power law fitted to the trend of one parameter."""

TREND_FIT_ZH = {
    "Fit trend": "拟合趋势",
    "Fit a straight line, an exponential approach, Avrami (JMAK) or a power law to the trend shown, between Fit "
    "from and Fit to; the fitted curve is drawn over the points.":
        "对所显示的趋势在“拟合起点”和“拟合终点”之间拟合直线、指数趋近、Avrami (JMAK) 或幂律；拟合曲"
        "线画在数据点上。",
    "Straight line": "直线",
    "Exponential approach": "指数趋近",
    "Power law": "幂律",
    "Fit from": "拟合起点",
    "Fit to": "拟合终点",
    "The first x fitted.": "参与拟合的第一个 x。",
    "The last x fitted.": "参与拟合的最后一个 x。",
    "Avrami: the start of the transformation (not fitted)": "Avrami：转变开始的时刻（不拟合）",
    "Power law: the x at which y would be 0 (not fitted)": "幂律：y 为 0 时的 x（不拟合）",
    "Straight line ({range}, {points} points): slope {slope}, intercept {intercept}{fit}.":
        "直线（{range}，{points} 个点）：斜率 {slope}，截距 {intercept}{fit}"
        "。",
    "Apparent thermal expansion along this spacing ({range}, {points} points): α = ({alpha}) × 10⁻⁶ K⁻¹{fit}.":
        "沿这个晶面间距的表观热膨胀（{range}，{points} 个点）：α = ({alpha}) × 10⁻"
        "⁶ K⁻¹{fit}。",
    "Power law ({range}, x₀ = {x0}, {points} points; {skipped} at or before x₀ left out): β = {beta}, A = "
    "{A}{fit}.":
        "幂律（{range}，x₀ = {x0}，{points} 个点；x₀ 及之前的 {skipped} 个点未"
        "计入）：β = {beta}，A = {A}{fit}。",
    "k = ln 2 / t½ⁿ = {k} (in units of x⁻ⁿ): compare t½ between runs, not k, whose unit changes with n.":
        "k = ln 2 / t½ⁿ = {k}（单位为 x⁻ⁿ）：不同实验之间请比较 t½ 而不是 k，k 的单位"
        "随 n 变化。",
    ", unweighted": "，未加权",
    "Use t₀ = {t0}": "使用 t₀ = {t0}",
    "Not fitted: {points} points between Fit from and Fit to; this model needs at least {need}.":
        "未拟合：“拟合起点”和“拟合终点”之间只有 {points} 个点；这个模型至少需要 {need} 个。",
    "Not fitted: fewer than {distinct} different x between Fit from and Fit to; this model needs them.":
        "未拟合：“拟合起点”和“拟合终点”之间不同的 x 少于 {distinct} 个；这个模型需要这么多。",
    "Not determined: the fit did not converge. Try another range or model.":
        "未确定：拟合没有收敛。请换一个范围或模型。",
    "Not determined: a parameter stopped at the edge of its range. Check the range (and t₀ for Avrami).":
        "未确定：有参数停在了取值范围的边界上。请检查范围（Avrami 还要检查 t₀）。",
    "Not determined: the model explains less than half of the scatter of the points (R² = {r2}). Try another "
    "model or range.":
        "未确定：模型解释的数据点离散不到一半（R² = {r2}）。请换一个模型或范围。",
    "Not determined: the end of the transformation is not in the range (X = {last} at the last point, below "
    "0.85). Extend Fit to, or measure until the trend levels off.":
        "未确定：转变的结束不在范围内（最后一点 X = {last}，低于 0.85）。请延长“拟合终点”，或测到趋"
        "势变平为止。",
    "Not determined: too few points lie in the transformation (fewer than two between 10 % and 90 % transformed, "
    "or more than 25 % at the first point after t₀), so n cannot be told. Set t₀ to the start of growth, or use "
    "frames closer in time.":
        "未确定：落在转变过程中的点太少（转变量在 10 % 到 90 % 之间的不到两个，或 t₀ 之后第一点已超过"
        " 25 %），无法确定 n。请把 t₀ 设为生长开始的时刻，或使用时间间隔更短的帧。",
    "Not determined: the step from y_a to y_b is less than 5 times its error.":
        "未确定：从 y_a 到 y_b 的变化小于其误差的 5 倍。",
    "Not determined: the points do not settle τ (more than twice the range fitted, or its error above half its "
    "value): they cannot tell an exponential approach from a straight line. Extend Fit to, or fit a straight "
    "line.":
        "未确定：数据点确定不了 τ（超过拟合范围的两倍，或误差超过其值的一半）：无法区分指数趋近和直线。请延长“拟合"
        "终点”，或改用直线拟合。",
    "Not determined: τ is shorter than a third of the step between points: the change is faster than the frames.":
        "未确定：τ 短于相邻点间隔的三分之一：变化比帧的间隔还快。",
    "Not fitted: a power law needs every value in the range above 0.":
        "未拟合：幂律要求范围内每个值都大于 0。",
    "Not determined: x − x₀ spans less than a factor of 2 in the range, so β cannot be told. Extend the range, or "
    "set x₀ to the start.":
        "未确定：范围内 x − x₀ 的跨度不到 2 倍，无法确定 β。请扩大范围，或把 x₀ 设为起点。",
    "The points put the start of growth at t₀ = {t0}, not at the t₀ entered: with t₀ fitted, n = {n} and t½ = "
    "{t_half}. If the transformation began then (an incubation time), set t₀ to it: n depends strongly on t₀.":
        "数据点表明生长开始于 t₀ = {t0}，而不是输入的 t₀：拟合 t₀ 时 n = {n}，t½ = {t"
        "_half}。如果转变确实从那时开始（孕育期），请把 t₀ 设为该值：n 强烈依赖于 t₀。",
    "The residuals exceed the points' errors (χ²ᵥ = {chi2}): the model may not follow the trend, or the frames "
    "scatter more than their errors; the errors given are scaled by √χ²ᵥ.":
        "残差超出数据点的误差（χ²ᵥ = {chi2}）：模型可能没有跟上趋势，或各帧的离散大于其误差；给出的误差已"
        "乘以 √χ²ᵥ。",
    "The points scatter about the model much less than their errors (χ²ᵥ = {chi2}): their errors may be too "
    "large, or neighbouring frames share their errors (a common background or normalisation); the errors "
    "given rest on the points' errors, not on the scatter.":
        "数据点相对模型的离散远小于其误差（χ²ᵥ = {chi2}）：可能是数据点的误差偏大，或相邻帧的误差相关（共同的背景或归一化）；"
        "给出的误差基于数据点的误差，而不是离散。",
    "The points have no errors: the fit is unweighted, its errors from the scatter about the model.":
        "数据点没有误差：拟合未加权，误差由数据点相对模型的离散得到。",
    "n lies outside the usual 0.5–4.5 of JMAK: check t₀ and that the temperature was constant.":
        "n 超出 JMAK 常见的 0.5–4.5：请检查 t₀，以及温度是否恒定。",
    "The trend stays flat for a while after t₀: set t₀ to the start of growth; a delay before it inflates n.":
        "t₀ 之后趋势有一段保持平坦：请把 t₀ 设为生长开始的时刻；生长前的延迟会使 n 偏大。",
    "Frame numbers are used as time: this assumes frames equally spaced in time.":
        "用帧号代替时间：这假设各帧在时间上等间隔。",
    "Assumes y → 0 at x₀: growth from a finite size (L³ − L₀³ = k t of ripening) gives a lower apparent β.":
        "假设 x₀ 处 y → 0：从有限尺寸开始的生长（熟化的 L³ − L₀³ = k t）会使表观 β 偏小。",
    "Exponential approach ({range}, {points} points): τ = {tau}; y from {y0} at the first point to {y_inf} at the "
    "limit{fit}.":
        "指数趋近（{range}，{points} 个点）：τ = {tau}；y 从第一点的 {y0} 趋近极限 "
        "{y_inf}{fit}。",
    "Avrami ({range}, t₀ = {t0}, {points} points): n = {n}, t½ = {t_half} after t₀ (half transformed at {t50}); y "
    "from {y_a} before to {y_b} at the end{fit}.":
        "Avrami（{range}，t₀ = {t0}，{points} 个点）：n = {n}，t₀ 之后 t½"
        " = {t_half}（在 {t50} 时转变一半）；y 从转变前的 {y_a} 到结束时的 {y_b}{f"
        "it}。",
    "With t₀ fitted as well: t₀ = {t0}, n = {n}, t½ = {t_half}. The errors above take t₀ as exact: quote the line "
    "above if t₀ is known from the experiment, otherwise these.":
        "同时拟合 t₀ 时：t₀ = {t0}，n = {n}，t½ = {t_half}。上面的误差把 t₀ 当作精确值：t₀ 由实验确定时请引用上一行，"
        "否则引用这一组。",
    "unless t₀ is known from the experiment.":
        "同时拟合 t₀ 时：t₀ = {t0}，n = {n}，t½ = {t_half}。上面的误差把 t₀ 当作"
        "精确值；除非 t₀ 由实验确定，请引用这一组。",
    "per {unit}": "每 {unit}",
    "Not fitted: Avrami (JMAK) describes a transformation at constant temperature against time. Choose Time, or a "
    "logged time, in Frame axis above the Series map.":
        "未拟合：Avrami (JMAK) 描述的是恒温下随时间的转变。请在序列热图上方的“帧轴”中选择“时间”或记"
        "录的时间。",
    "A peak area as the fraction transformed assumes the orientation and the dose stay the same; if the texture "
    "changed, fit the ring's rDoC (its relative crystallinity over every orientation, from a batch fit of the "
    "orientation of a ring) instead.":
        "把峰面积当作转变分数，假设取向和剂量都不变；如果织构有变化，请改为拟合该环的 rDoC（对所有取向的相对结晶"
        "度，来自环取向的批量拟合）。",
    "Apparent, along the direction of this cut: in a film on a substrate the in-plane expansion is held by the "
    "substrate and the out-of-plane one is larger than in the bulk. A heating stage that moves the sample shifts "
    "every q (the line above the plot says by how much here) unless a reference peak aligns the distance.":
        "这是沿该切线方向的表观值：基底上的薄膜面内膨胀受基底约束，面外膨胀比块体大。加热台移动样品会使所有 q 偏移"
        "（图上方一行给出这里偏移多少），除非用参考峰校准距离。",
}

__all__ = ["TREND_FIT_ZH"]
