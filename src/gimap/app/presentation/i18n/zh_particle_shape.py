"""The particle shape and the substrate a person gives the automatic GISAXS fit, and the radii it then reports."""

PARTICLE_SHAPE_ZH = {
    "Particle shape (GISAXS)": "颗粒形状（GISAXS）",
    "Upright cylinders": "竖直圆柱",
    "Substrate (GISAXS)": "基底（GISAXS）",
    "as given (Results: Substrate, or --substrate)": "按给出的基底（结果中的“基底”，或 --substrate）",
    "from the notes": "来自笔记",
    "from the file's header": "来自文件头",
    "its Fresnel coefficients make the four-term DWBA of the fit": "拟合的四项 DWBA 用它的 Fresnel 系数",
    "its Fresnel coefficients make the four-term DWBA of spheres; the reported solution has none, and the curve of cylinders along the cut does not depend on the substrate":
        "球的四项 DWBA 用它的 Fresnel 系数；报告的解里没有球，圆柱沿切线的曲线不依赖于基底",
    "The fit did not know the substrate, so it left the strength of the reflection at the surface free "
    "(third level). Choose the substrate and run again: the four-term DWBA then computes the "
    "reflections at the surface from it (fourth level).":
        "拟合不知道基底，所以表面反射的强度是自由参数（第三级）。选择基底后再运行一次：四项 DWBA 会由基底算出表面的反射"
        "（第四级）。",
    "The cut was fitted on this substrate (four-term DWBA). Choose another and run again, or Not known to fit without "
    "a substrate.": "切线已按这种基底拟合（四项 DWBA）。选另一种后再运行一次；或选“不知道”，不带基底拟合。",
    "The cut was fitted with one population of this shape. Choose another and run again, or Not known to let the fit "
    "choose the composition.": "切线已用一群这种形状的颗粒拟合。选另一种形状后再运行一次；或选“不知道”，让拟合选择组成。",
    "particle shape": "颗粒形状",
    "height": "高度",
    "upright cylinders: the horizontal cut does not measure their height. To measure it, fit the vertical cut as well: "
    "Analyze ▸ Send Both Cuts to Fitting (Fit Several Curves Together gives the height with its interval)":
        "竖直圆柱：水平切线测不出它们的高度。要测高度，请把垂直切线也一起拟合：分析 ▸ 把两条切线都发送到拟合"
        "（多条曲线联合拟合给出高度及其区间）",
    "the horizontal cut lies at the Yoneda band, where q_z·h is small: its intensity barely changes with the height":
        "水平切线位于 Yoneda 带，那里 q_z·h 很小：它的强度几乎不随高度变化",
    "2π/q* = {d} nm: a maximum of the particles' own form factor, not a spacing":
        "2π/q* = {d} nm：颗粒自身形状因子的一个极大，不是间距",
    "the model fit describes the cut there without interference between the particles ({model}, χ²ᵣ = {chi2}), and "
    "no model with a paracrystal competes":
        "模型拟合在那里不需要颗粒之间的干涉就能描述切线（{model}，χ²ᵣ = {chi2}），而且没有带次晶的模型与之竞争",
    "The model fit describes this peak without interference between the particles: it is a maximum of the particles' "
    "own form factor, not a spacing.":
        "模型拟合不需要颗粒之间的干涉就能描述这个峰：它是颗粒自身形状因子的一个极大，不是间距。",
    "the shape you gave settles it: the cut is fitted with upright cylinders only":
        "你给出的形状已经确定了这一点：切线只用竖直圆柱拟合",
    "The maxima of the cut were taken for Bragg reflections of an ordered structure, so no particle model was fitted. "
    "If they come from particles after all, choose the shape and run again.":
        "切线的各极大被判为有序结构的 Bragg 反射，因此没有拟合颗粒模型。如果它们其实来自颗粒，请选择形状后再运行一次。",
    "The fit chose the particles from the network's suggestions. If you know their shape (from TEM, SEM or how they "
    "were made), choose it and run again: one population of that shape is fitted.":
        "拟合从网络的建议中选出了颗粒。如果你知道它们的形状（来自 TEM、SEM 或制备方法），请选择形状后再运行一次：将拟合一群该形状的颗粒。",
    "spheres, as given: one population, with or without a paracrystal": "按给出的形状为球：一群颗粒，带或不带次晶",
    "upright cylinders, as given: one population, with or without a paracrystal":
        "按给出的形状为竖直圆柱：一群颗粒，带或不带次晶",
    "a shape the person knows settles what one cut leaves open: the network does not choose among one or two "
    "populations of spheres and upright cylinders":
        "已知的形状确定了一条切线定不下来的东西：网络不再在一到两群球和竖直圆柱之间选择",
    "If you know the particle shape, give it (Particle shape in Results) and run again: the cut is then fitted with "
    "one population of that shape. Or refine a model in Fitting.":
        "如果你知道颗粒的形状，请给出它（结果中的“颗粒形状”），再运行一次：切线将用一群这种形状的颗粒拟合。也可以在拟合中精修一个模型。",
    "If you know the particle shape, give it (Particle shape in Results) and run again: the cut is then fitted with "
    "one population of that shape.":
        "如果你知道颗粒的形状，请给出它（结果中的“颗粒形状”），再运行一次：切线将用一群这种形状的颗粒拟合。",
    "Or refine a model in Fitting.": "也可以在拟合中精修一个模型。",
    "σR/R at its upper bound: the cut asks for a wider sp"
    "read of sizes than this Gaussian by number gives (si"
    "zes spread widely or not as a Gaussian, such as log-"
    "normal or two sizes; a shape that is not the model's"
    " can do the same). Refine with Log-normal Sizes (und"
    "er the fit) refits them as a log-normal by number, w"
    "hich takes a wider spread; compare the fits.":
        "σR/R 处于上界：这条切线要求的尺寸分布比这一按数目的高斯分布更宽（尺寸分布很宽或不是高斯分布，例如对"
        "数正态或两种尺寸；形状与模型不符也会这样）。“用对数正态尺寸精修”（在拟合图下方）按数目的对数正态分布重"
        "新拟合，它能描述更宽的分布；再比较两个拟合。",
    "Refine with Log-normal Sizes": "用对数正态尺寸精修",
    "σR/R of this solution ended at its upper bound. Open it in Fitting with its sizes as a log-normal by number of the "
    "same mean and spread by number, and refine it there; Fitting reports R as the median by number, with the means "
    "beside it.":
        "这个解的 σR/R 停在上界。在拟合中打开它，把尺寸换成按数目的均值和分布宽度都相同的对数正态分布，并在那里精修；"
        "拟合给出的 R 是按数目的中位数，旁边列出均值。",
    "Sizes now a log-normal by number with the solution's mean and spread by number (Median R, σ(ln R)): Refine runs "
    "from there. Undo brings the solution back.":
        "尺寸已换成按数目的对数正态分布，均值和分布宽度与该解相同（中位数 R、σ(ln R)）：从这里开始精修。撤销可恢复原来的解。",
    "Both are one population of the shape you gave, with and without a paracrystal: compare their fitted curves, or "
    "refine the one you expect in Fitting.":
        "两者都是你给出的形状的一群颗粒，一个带次晶，一个不带：比较它们的拟合曲线，或在拟合中精修你预期的那一个。",
    "said in the population's row; the intervals are statistical and narrower than the error here":
        "写在该颗粒群的一行中；区间只含统计误差，在这里比实际误差窄",
    "within about {percent} % (9 in 10 fits of simulated cuts like this)": "误差约在 {percent} % 以内（同类模拟切线的拟合 10 次中有 9 次在此范围内）",
    "{value} {unit}, within about {percent} % (9 in 10 fits of simulated cuts like this)":
        "{value} {unit}，误差约在 {percent} % 以内（同类模拟切线的拟合 10 次中有 9 次在此范围内）",
    "68 % interval {span} nm": "68 % 区间 {span} nm",
    "68 % interval unavailable": "没有 68 % 区间",
    "At this q_z·R, on cuts simulated on Si and fitted as this one was (the right shape given, no substrate), 9 of 10 "
    "radii lay within about {percent} % of the truth. This fit's 68 % interval is wider than that, so it is the error "
    "given.":
        "在此 q_z·R 下，在 Si 上模拟、像这次一样拟合（给出正确形状、不给基底）的切线中，10 个半径有 9 个与真值相差约在 "
        "{percent} % 以内。这个拟合的 68 % 区间比这更宽，所以给出的是这个区间。",
    "At this q_z·R the 68 % interval of the radius is narrower than its error. On cuts simulated on Si and fitted as "
    "this one was (the right shape given, no substrate), 9 of 10 such radii lay within this percentage of the truth.":
        "在这个 q_z·R 处，半径的 68 % 区间比它的实际误差窄。在 Si 上模拟、像这次一样拟合（给出正确形状、不给基底）的"
        "切线中，10 个这样的半径有 9 个与真值相差在这个百分比以内。",
    "The shares are of the model's intensity over the fitted points; the rest is the background, the beam tail and the "
    "diffuse scattering of the fit.":
        "份额是模型在拟合点上的强度中各组颗粒所占的比例；其余来自拟合中的背景、束尾和漫散射。",
    "A more significant maximum lies farther out, at |qy| = {q} Å⁻¹ (2π/q {d} nm): another length of the sample, a maximum of the form factor or a second order; a model fit tells which.":
        "更外侧的 |qy| = {q} Å⁻¹ 处还有一个更显著的极大（2π/q 为 {d} nm）：是样品的另一个长度、形状因子的极大还是二级峰，由模型拟合判断。",
}
