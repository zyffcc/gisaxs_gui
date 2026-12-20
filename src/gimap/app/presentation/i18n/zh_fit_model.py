"""Fitting's Model step (one line per parameter, links and constraints, the model library), the Uncertainty and
Report window and the beam tail's ranges and flags."""
FIT_MODEL_ZH = {
    # the parameter lines
    "min": "下限",
    "max": "上限",
    "Name in links: {name}": "链接中的名称：{name}",
    "Link this value to another parameter or to an expression of others (e.g. 2*R_1); it then follows them":
        "把这个值链接到另一个参数或其他参数的表达式（如 2*R_1）；之后它随之变化",
    "{name} = an expression of other parameters, e.g. 2*R_1, sigma_R_1, R_1 + t_shell_1.\n"
    "Names: {names}. Functions: sqrt, exp, log, sin, cos, abs, min, max; pi.":
        "{name} = 其他参数的表达式，例如 2*R_1、sigma_R_1、R_1 + t_shell_1。\n"
        "名称：{names}。函数：sqrt、exp、log、sin、cos、abs、min、max；pi。",
    "Linked: = {expression} (follows the other values; not fitted)": "已链接：= {expression}（随其他值变化，不参与拟合）",
    "Same as": "等于",
    "Expression…": "表达式…",
    "Unlink": "取消链接",
    "Link": "链接",
    "Could not link: {reason}": "无法链接：{reason}",
    "Could not add the constraint: {reason}": "无法添加约束：{reason}",
    "Links or constraints that no longer hold were removed: {items}": "已删除不再成立的链接或约束：{items}",
    # the model library
    "Core–shell sphere": "核壳球",
    "Hemispheroid": "半椭球",
    "Choosing a starting H/R …": "正在选择 H/R 的起点……",
    "Height over base radius of the islands, the same for every size (1: a hemisphere, below 1: flatter; half an "
    "ellipsoid, not a spherical cap). It is seen only with the cut's angles (Grazing incidence and substrate) or in a "
    "vertical cut":
        "岛的高度与底面半径之比，各尺寸相同（1：半球，小于 1：更扁；是半个椭球，不是球冠）。只有给出切线的角度（掠入射与基底）"
        "或在垂直切线中才能看出",
    "H/R: without the cut's angles a hemispheroid scatters like a sphere of the same radius, so the fit keeps H/R at "
    "its value. Enter αi, αf and λ of the cut under <a href=\"grazing\">Grazing incidence and substrate</a> to fit it.":
        "H/R：没有切线的角度时，半椭球的散射与同半径的球相同，拟合保持 H/R 的数值不变。在"
        "<a href=\"grazing\">掠入射与基底</a>中输入切线的 αi、αf 和 λ 后才拟合它。",
    "H/R: with no substrate, the reflection coefficient |r|, arg r is fitted as well and takes over part of the effect "
    "of the height, so H/R comes out poorly determined. Choose the substrate under <a href=\"grazing\">Grazing "
    "incidence and substrate</a>, or fit a vertical cut as well (Fitting ▸ Fit Several Curves Together…).":
        "H/R：没有基底时，反射系数 |r|、arg r 也一起拟合，并承担了高度的一部分效应，H/R 因而定得不准。请在"
        "<a href=\"grazing\">掠入射与基底</a>中选择基底，或同时拟合一条垂直切线（拟合 ▸ 多条曲线联合拟合…）。",
    "H/R is fitted from this cut (its angles and the substrate).": "H/R 由这条切线拟合（用它的角度和基底）。",
    "Island height H = (H/R)·R, its ± from R and H/R with their correlation: {values}":
        "岛高 H = (H/R)·R，± 由 R、H/R 及其相关性给出：{values}",
    "not determined (R or H/R at a bound)": "未确定（R 或 H/R 到达边界）",
    "H/R is fitted from this cut (its angles, with |r| and arg r as set).":
        "H/R 由这条切线拟合（用它的角度，|r| 和 arg r 取所设的值）。",
    "For Refine and Search: Predict parameters does not propose this family": "用于精修和搜索：预测参数不会给出这一类粒子",
    "1D paracrystal": "一维次晶",
    "2D hexagonal paracrystal": "二维六方次晶",
    "Hard spheres (Percus–Yevick)": "硬球（Percus–Yevick）",
    "Interference": "干涉函数",
    "Interference between neighbours (a structure factor): choose its kind below the parameters":
        "近邻之间的干涉（结构因子）：在参数下方选择类型",
    "1D paracrystal: neighbours along a line (Hosemann). 2D hexagonal paracrystal: a disordered hexagonal lattice in the "
    "plane, averaged over its orientation. Hard spheres: the Percus–Yevick liquid of radius R_HS and volume fraction φ. "
    "The last two are for Refine and Search only.":
        "一维次晶：近邻沿一条线排列（Hosemann）。二维六方次晶：平面内无序的六方格子，对取向取平均。硬球：半径 R_HS、"
        "体积分数 φ 的 Percus–Yevick 液体。后两种只用于精修和搜索。",
    "Thickness of the shell: the outer radius is R + t": "壳层厚度：外半径为 R + t",
    "Scattering contrast of the core relative to that of the shell (0: a hollow shell, 1: a homogeneous sphere of radius "
    "R + t)": "核的散射衬度与壳层衬度之比（0：空心壳；1：半径为 R + t 的均匀球）",
    "Hard-sphere radius: half the closest distance between the centres (Percus–Yevick)":
        "硬球半径：中心间最近距离的一半（Percus–Yevick）",
    "Volume fraction of the hard spheres (Percus–Yevick)": "硬球的体积分数（Percus–Yevick）",
    # links and constraints
    "Links and constraints": "链接与约束",
    "A linked value follows others (its “=” button); a constraint keeps a fitted value on one side of an expression. "
    "Both are kept in the model, the saved model and the fit's record.":
        "链接的值随其他值变化（用该行的“=”按钮）；约束让拟合值保持在某个表达式的一侧。两者都保存在模型、保存的模型文件和拟合记录中。",
    "Particles do not overlap (D ≥ 2R, R_HS ≥ R)": "粒子不重叠（D ≥ 2R，R_HS ≥ R）",
    "While both are fitted: the distance D of a paracrystal is at least the particles' diameter 2R (2(R + t) for "
    "core–shell spheres), and the hard-sphere radius R_HS at least R (+ t)":
        "两者都拟合时：次晶的间距 D 不小于粒子直径 2R（核壳球为 2(R + t)），硬球半径 R_HS 不小于 R（+ t）",
    "Remove this constraint": "删除这条约束",
    "Add Constraint…": "添加约束…",
    "Add Constraint": "添加约束",
    "A fitted value ≥ or ≤ an expression of others, e.g. D_2 >= 2*R_2 + 3": "拟合值 ≥ 或 ≤ 其他参数的表达式，例如 D_2 >= 2*R_2 + 3",
    "A constraint keeps a fitted value on one side of an expression of others, e.g.\n"
    "D_2 >= 2*R_2 + 3   or   R_2 <= 0.5*R_1\nNames: {names}.":
        "约束让拟合值保持在其他参数表达式的一侧，例如\nD_2 >= 2*R_2 + 3   或   R_2 <= 0.5*R_1\n名称：{names}。",
    # the Uncertainty and Report window
    "Uncertainty and Report…": "不确定度与报告…",
    "Uncertainty and Report": "不确定度与报告",
    "The errors and correlation matrix of the last Refine or Search, the χ² profile of one value, and a fit report to "
    "save": "上一次精修或搜索的误差和相关矩阵、单个参数的 χ² 剖面，以及可保存的拟合报告",
    "Errors and correlations": "误差与相关",
    "χ² profile": "χ² 剖面",
    "Fit report": "拟合报告",
    "Correlation matrix": "相关矩阵",
    "Name in links": "链接名",
    "relative": "相对误差",
    "Run Profile to calculate the interval for this selection.": "请点击“计算剖面”，查看当前选择对应的区间。",
    "Beam tail amplitude is at its zero bound. Errors can depend on the starting shape of the tail. "
    "Check the χ² profile or compare fits from different starting values.":
        "光束尾项振幅已到零下界，误差可能受尾项形状初值影响。请核对 χ² 剖面，或换用不同初值比较拟合结果。",
    "check errors with other beam tail starts": "请改变光束尾项初值，核对误差",
    "qz {low}–{high} Å⁻¹ · {count} pixel centres": "qz {low}–{high} Å⁻¹ · {count} 个像素中心",
    "Points (5–41)": "点数 (5–41)",
    "Save Profile…": "保存剖面…",
    "Save the profile plot, grid and fit record together in a new folder.": "将剖面图、逐点数据和拟合记录一起保存到新文件夹。",
    "Save χ² Profile": "保存 χ² 剖面",
    "Profile incomplete. Run it again before reading an interval or saving.": "剖面不完整，请重新计算后再读取区间或保存。",
    "Some grid fits did not converge. Check the saved grid.": "部分网格点的拟合未收敛，请核对导出的逐点数据。",
    "A parameter reached a bound. The interval depends on that limit.": "有参数触及边界，区间受此限制影响。",
    "Saved plot (PNG), grid (CSV) and record (JSON) in {folder}.": "已将剖面图 (PNG)、逐点数据 (CSV) 和记录 (JSON) 保存到 {folder}。",
    "Run Profile": "计算剖面",
    "Format": "格式",
    "Plain text": "纯文本",
    "Save Report…": "保存报告…",
    "Save Report": "保存报告",
    "Values of the grid: ±3 errors around the fitted value, inside its range": "网格点数：拟合值 ±3 倍误差之内，且在范围内",
    "Fit first (Refine or Search): the errors and the correlations are those of the last fit, of the values it found. "
    "Predict parameters gives its intervals in Fit details.":
        "请先拟合（精修或搜索）：误差和相关性来自上一次拟合得到的值。预测参数的区间见拟合详情。",
    "{chi} {value} over {points} points, {free} free values. Errors: 1σ from the covariance (JᵀJ)⁻¹·s², "
    "s² = Σr²/(N − p); linked values by propagation.":
        "{chi} {value}，{points} 个点，{free} 个自由量。误差：协方差 (JᵀJ)⁻¹·s² 给出的 1σ，s² = Σr²/(N − p)；"
        "链接的值按误差传递计算。",
    "Strongly correlated (|r| > {limit}): {pairs}": "强相关（|r| > {limit}）：{pairs}",
    "No pair of free values is correlated beyond |r| = {limit}.": "没有一对自由量的相关超过 |r| = {limit}。",
    "not defined: the curve does not see this direction": "无定义：曲线对这个方向没有响应",
    "Fitting the other values at each point of the grid …": "正在网格的每个点上重新拟合其他值 …",
    "The profile failed: {reason}": "剖面计算失败：{reason}",
    "68 % interval from Δχ² = 1 (Δχ² in units of the best fit's χ²ᵣ): {low} – {high} (best {best}; ± from the "
    "covariance {error}).": "由 Δχ² = 1 得到的 68 % 区间（Δχ² 以最佳拟合的 χ²ᵣ 为单位）：{low} – {high}（最佳 {best}；"
    "协方差给出的 ± {error}）。",
    "open (Δχ² stays below 1 on the grid)": "开放（网格内 Δχ² 始终低于 1）",
    "A point of the grid fits better than the fit itself (Δχ² below 0): Refine again from there.":
        "网格上有一点比拟合结果更好（Δχ² 小于 0）：请从那里再精修一次。",
    "Stopped: the values done so far are shown.": "已停止：显示已完成的点。",
    "Not determined by the curve: the error is not finite or above 10× the value": "曲线无法确定这个值：误差不是有限数，或超过数值的 10 倍",
    "⚠ Diffuse term: {name} {what}. Narrow its range, fix it, or switch the term off (Diffuse A = 0, fixed).":
        "⚠ 漫散射项：{name}{what}。请收窄它的范围、固定它，或关闭这一项（漫散射 A = 0 并固定）。",
    "The ± in Results is half the 68 % interval of the Predict parameters solution (Fit details…). Refine or Search "
    "gives least-squares errors and the correlations here.":
        "结果中的 ± 是预测参数解 68 % 区间宽度的一半（拟合详情…）。精修或搜索会在这里给出最小二乘误差和相关性。",
    "⚠ Beam tail: {name} {what}. Narrow the tail's range, fix it, or switch it off (A = 0, fixed).":
        "⚠ 束尾：{name}{what}。请收窄束尾范围、固定它，或关闭它（A = 0 并固定）。",
    "is at an edge of its range": "停在范围边界",
    "is not determined": "无法确定",
    "⚠ Not determined by the curve (error not finite or above 10× the value): {names}.":
        "⚠ 曲线无法确定（误差不是有限数或超过数值的 10 倍）：{names}。",
    "Predict parameters knows spheres, random and vertical cylinders with the 1D paracrystal: Model has a core–shell "
    "sphere, a hemispheroid or another interference function. Use Refine or Search, or set Particles to a choice.":
        "预测参数只认识球、随机取向圆柱和竖直圆柱（带一维次晶）：模型里有核壳球、半椭球或其他干涉函数。请用精修或搜索，"
        "或把粒子设为一个选择。",
    # the beam tail's ranges, series flags
    "The beam tail's ranges were set from this curve: A ≤ {amplitude}, w {low}–{high} nm⁻¹, ν ≤ {exponent} (Ranges "
    "shows them in Model).": "束尾的范围已按这条曲线设置：A ≤ {amplitude}，w {low}–{high} nm⁻¹，ν ≤ {exponent}（勾选“范围”可在模型中看到）。",
    "Beam tail off (Tail A = 0; A, w and ν fixed): Analyze subtracted a background frame from this curve, and the "
    "frame held the beam's tail. To fit a tail anyway, tick fit on Tail A, w and ν in Model.":
        "束尾已关闭（尾 A = 0；A、w 和 ν 固定）：分析中已从这条曲线减去背景帧，束尾随背景帧一起减掉了。"
        "仍要拟合束尾时，在模型中勾选尾 A、w 和 ν 的“拟合”。",
    "Beam tail fitted again (Tail A, w and ν as before): no background frame was subtracted from this curve.":
        "重新拟合束尾（尾 A、w 和 ν 恢复原样）：这条曲线没有减去背景帧。",
    "Background may be negative (lower limit {lower}): after a background frame is subtracted, the constant left in "
    "the curve can lie below zero.":
        "背景可以为负（下限 {lower}）：减去背景帧后，曲线中剩下的常数可能低于零。",
    "Background ≥ 0 again: no background frame was subtracted from this curve.":
        "背景重新限定为 ≥ 0：这条曲线没有减去背景帧。",
    "flagged": "已标记",
    "{count} flagged": "{count} 帧已标记",
    "Flagged (a value not determined, or the beam tail at an edge of its range): frames {frames}":
        "已标记（有值无法确定，或束尾停在范围边界）：第 {frames} 帧",
    "Flagged: {values}": "已标记：{values}",
    "{flagged} of the fitted frames are flagged: a value the curve does not determine, or the beam tail at an edge of "
    "its range.": "拟合的帧中有 {flagged} 帧被标记：有曲线无法确定的值，或束尾停在范围边界。",
    "Height: a horizontal cut does not show it. To fit it, fit the vertical cut as well: Analyze ▸ Send Both Cuts to "
    "Fitting, or Fitting ▸ Fit Several Curves Together….":
        "高度：水平切线看不到它。要拟合高度，请把垂直切线一起拟合：分析 ▸ 把两条切线都发送到拟合，或 拟合 ▸ 多条曲线联合拟合…。",
}
