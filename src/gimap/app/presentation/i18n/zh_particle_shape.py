"""The particle shape and the substrate a person gives the automatic GISAXS fit, and the radii it then reports."""

PARTICLE_SHAPE_ZH = {
    "Particle shape (GISAXS)": "颗粒形状（GISAXS）",
    "Upright cylinders": "竖直圆柱",
    "Substrate (GISAXS)": "基底（GISAXS）",
    "as given (Results: Substrate, or --substrate)": "按给出的基底（结果中的“基底”，或 --substrate）",
    "from the notes": "来自笔记",
    "from the file's header": "来自文件头",
    "its Fresnel coefficients make the four-term DWBA of the fit": "拟合的四项 DWBA 用它的 Fresnel 系数",
    "The fit did not know the substrate: it used the Born term at the cut's q_z (third level). Choose the substrate "
    "and run again: the four-term DWBA then also describes the reflections at the surface (fourth level).":
        "拟合不知道基底：它用的是切线 q_z 处的 Born 项（第三层）。选择基底后再运行一次：四项 DWBA 会把表面的反射也算进去"
        "（第四层）。",
    "The cut was fitted on this substrate (four-term DWBA). Choose another and run again, or Choose… to fit without a "
    "substrate.": "切线已按这种基底拟合（四项 DWBA）。选另一种后再运行一次；或选“选择…”，不带基底拟合。",
    "The cut was fitted with one population of this shape. Choose another and run again, or Choose… to let the fit "
    "choose the composition.": "切线已用一群这种形状的颗粒拟合。选另一种形状后再运行一次；或选“选择…”，让拟合自己选择组成。",
    "particle shape": "颗粒形状",
    "The maxima of the cut were taken for Bragg reflections of an ordered structure, so no particle model was fitted. "
    "If they come from particles after all, choose the shape and run again.":
        "切线的各极大被判为有序结构的 Bragg 反射，因此没有拟合颗粒模型。如果它们其实来自颗粒，请选择形状后再运行一次。",
    "spheres, as given: one population, with or without a paracrystal": "按给出的形状为球：一群颗粒，带或不带次晶",
    "upright cylinders, as given: one population, with or without a paracrystal":
        "按给出的形状为竖直圆柱：一群颗粒，带或不带次晶",
    "a shape the person knows settles what one cut leaves open: the network does not choose among one or two "
    "populations of spheres and upright cylinders":
        "已知的形状确定了一条切线定不下来的东西：网络不再在一到两群球和竖直圆柱之间选择",
    "If you know the particle shape, give it (Particle shape in Results, --shape on the command line) and run again: "
    "the cut is then fitted with one population of that shape. Or refine a model in Fitting.":
        "如果你知道颗粒的形状，请给出它（结果中的“颗粒形状”，命令行用 --shape），再运行一次：切线将用一群这种形状的颗粒"
        "拟合。也可以在拟合中精修一个模型。",
    "If you know the particle shape, give it (Particle shape in Results, --shape on the command line) and run again: "
    "the cut is then fitted with one population of that shape.":
        "如果你知道颗粒的形状，请给出它（结果中的“颗粒形状”，命令行用 --shape），再运行一次：切线将用一群这种形状的颗粒拟合。",
    "Or refine a model in Fitting.": "也可以在拟合中精修一个模型。",
    "σR/R at its upper bound: the sizes spread at least this widely. In Fitting, refine with Sizes Log-normal, by number "
    "(median), which takes a wider spread, and compare the fits.":
        "σR/R 处于上界：尺寸的分布至少有这么宽。请在拟合中把尺寸分布（Sizes）设为“对数正态，按数量（中位数）”后精修，"
        "它能描述更宽的分布，再比较两个拟合。",
    "Both are one population of the shape you gave, with and without a paracrystal: compare their fitted curves, or "
    "refine the one you expect in Fitting.":
        "两者都是你给出的形状的一群颗粒，一个带次晶，一个不带：比较它们的拟合曲线，或在拟合中精修你预期的那一个。",
    "said in the population's row; the intervals are statistical and narrower than the error here":
        "写在该颗粒群的一行中；区间只含统计误差，在这里比实际误差窄",
    "within about {percent} % (simulated cuts at this q_z·R)": "误差约在 {percent} % 以内（此 q_z·R 下的模拟切线）",
    "68 % interval {span} nm": "68 % 区间 {span} nm",
    "At this q_z·R, on simulated cuts on Si fitted with the right shape, 9 of 10 radii lay within about {percent} % of "
    "the truth. This fit's 68 % interval is wider than that, so it is the error given.":
        "在此 q_z·R 下，用正确形状拟合的 Si 上的模拟切线中，10 个半径有 9 个与真值相差约在 {percent} % 以内。"
        "这个拟合的 68 % 区间比这更宽，所以给出的是这个区间。",
    "At this q_z·R the 68 % interval of the radius is narrower than its error. On simulated cuts on Si fitted with the "
    "right shape, 9 of 10 such radii lay within this percentage of the truth.":
        "在这个 q_z·R 处，半径的 68 % 区间比它的实际误差窄。在 Si 上模拟、用正确形状拟合的切线中，10 个这样的半径有 9 个"
        "与真值相差在这个百分比以内。",
}
