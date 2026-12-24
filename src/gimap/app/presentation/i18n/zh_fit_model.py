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
    "Lying cylinder": "平躺圆柱",
    "Length of the lying cylinders, the same for every radius; beyond 2π/q of the lowest q of the curve the curve does "
    "not show it (only that it is at least that long)":
        "平躺圆柱的长度，各个半径相同；超过曲线最低 q 处的 2π/q 时，曲线看不出它（只能说明至少这么长）",
    "Relative spread of the length (a Gaussian by number), held at 0.2 unless fitted: rods of one length would give "
    "sharp features the curves of real rods do not show":
        "长度的相对分布宽度（按数目的高斯分布），不拟合时保持 0.2：长度完全相同的棒会给出真实棒的曲线上没有的尖锐特征",
    "Choosing a starting H/R …": "正在选择 H/R 的起点……",
    "Choosing a starting length L …": "正在选择长度 L 的起点……",
    "not determined (longer than ~{limit} nm)": "未确定（长于约 {limit} nm）",
    "Length L of particle {n} assumes σL/L = {spread} (held): another spread of lengths can change L by much more "
    "than its ±, even twofold. The curve reaches only q_min·L = {reach}, too high to fit the spread (about 3 or less "
    "is needed): enter the spread from microscopy (SEM, TEM), or report the range of L from fits with σL/L 0.1 and "
    "0.3.":
        "颗粒 {n} 的长度 L 假定 σL/L = {spread}（固定）：长度分布宽度不同，L 的变化可能远超它的 ±，甚至相差一倍。"
        "曲线只到达 q_min·L = {reach}，太高，拟合不了分布宽度（需要约 3 或更低）：请填入显微镜（SEM、TEM）得到的宽度，"
        "或报告 σL/L 取 0.1 和 0.3 时拟合得到的 L 的范围。",
    "Length L of particle {n} assumes σL/L = {spread} (held): another spread of lengths can change L by much more "
    "than its ±, even twofold. The curve reaches q_min·L = {reach}, low enough to fit the spread: tick fit on σL/L "
    "and Refine, or enter it from microscopy.":
        "颗粒 {n} 的长度 L 假定 σL/L = {spread}（固定）：长度分布宽度不同，L 的变化可能远超它的 ±，甚至相差一倍。"
        "曲线到达 q_min·L = {reach}，足以拟合分布宽度：勾选 σL/L 的“拟合”再精修，或填入显微镜得到的值。",
    "Cylinders in every orientation, as in a solution or a bulk sample: radius R (half the thickness) and height h":
        "各种取向的圆柱，如在溶液或块体样品中：半径 R（厚度的一半）和高度 h",
    "Cylinders standing upright on the substrate (pillars): radius R; the height from the vertical cut":
        "直立在衬底上的圆柱（柱子）：半径 R；高度由垂直切线给出",
    "Rods or wires lying flat on the substrate in any in-plane direction: radius R (half the thickness) and "
    "number-mean length L":
        "平躺在衬底上、面内方向任意的棒或线：半径 R（厚度的一半）和按数目平均的长度 L",
    "not determined (this fit {value} nm; second search {other} nm)": "未确定（本次拟合 {value} nm；第二次搜索 {other} nm）",
    "{name} belongs to particles whose radius {radius} is not determined (see its row): their distance is not "
    "determined either. Next: fix {radius} at a value you know (TEM, SEM) and refine again.":
        "{name} 属于半径 {radius} 未确定的颗粒（见其所在行）：它们的间距也未确定。下一步：把 {radius} 固定为已知的值"
        "（TEM、SEM），再精修一次。",
    "{name}: a second search of the same model found a solution that fits about as well with {other} nm (BIC "
    "{difference} higher): the curve does not decide between the two values.":
        "{name}：对同一模型的第二次搜索找到一个拟合得差不多好的解，其值为 {other} nm（BIC 高 {difference}）："
        "曲线无法在这两个值之间作出判断。",
    "{name}: a second search of the same model found a solution that fits better with {other} nm (BIC {difference} "
    "lower): the curve does not decide between the two values.":
        "{name}：对同一模型的第二次搜索找到一个拟合得更好的解，其值为 {other} nm（BIC 低 {difference}）："
        "曲线无法在这两个值之间作出判断。",
    "not determined ({value} nm)": "未确定（{value} nm）",
    "Length L of particle {n}: not determined. A curve from q_min = {q} nm⁻¹ shows the length of rods up to about "
    "2π/q_min = {limit} nm; these rods are longer. Run the χ² profile of L (Uncertainty and Report…) for the lower "
    "limit to report, often well above {limit} nm; R is not affected, and a curve to lower q shows longer rods.":
        "颗粒 {n} 的长度 L：未确定。从 q_min = {q} nm⁻¹ 开始的曲线能显示长到约 2π/q_min = {limit} nm 的棒长；这些棒更长。"
        "请计算 L 的 χ² 剖面（不确定度与报告…），得到可以报告的下限，它常常远高于 {limit} nm；R 不受影响，测到更低 q 的"
        "曲线能看出更长的棒。",
    "Length L of particle {n}: not determined ({value} nm); the curve changes little with L. Check the χ² profile of "
    "L (Uncertainty and Report…); if the rods' length is known (SEM, AFM), enter it and untick fit on L.":
        "颗粒 {n} 的长度 L：未确定（{value} nm）；曲线随 L 变化很小。请查看 L 的 χ² 剖面（不确定度与报告…）；如果已知"
        "棒的长度（SEM、AFM），填入该值并取消勾选 L 的“拟合”。",
    "Length L of particle {n} = {value} nm lies beyond 2π/q_min = {limit} nm: the curve shows it only through its "
    "lowest points; check the χ² profile of L (Uncertainty and Report…) before reporting it.":
        "颗粒 {n} 的长度 L = {value} nm 超过 2π/q_min = {limit} nm：曲线只通过最低的几个点显示它；报告前请查看 L 的 "
        "χ² 剖面（不确定度与报告…）。",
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
    "not determined (poor fit)": "未确定（拟合不佳）",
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
    "68 % interval from Δχ² = 1 (Δχ² in units of the best fit's χ²ᵣ): {low} – {high}{unit} (best {best}; ± from "
    "the covariance {error}).": "由 Δχ² = 1 得到的 68 % 区间（Δχ² 以最佳拟合的 χ²ᵣ 为单位）：{low} – {high}{unit}（最佳 "
    "{best}；协方差给出的 ± {error}）。",
    "Lower limit {low}{unit} (1σ, 84 % one-sided; from Δχ² = 1 in units of the best fit's χ²ᵣ); no upper limit: Δχ² "
    "stays below 1 up to {top}{unit}, the end of the grid. Report “> {low}{unit}”, not the best fit ({best}{unit}): Δχ² "
    "hardly changes above the limit.":
        "下限 {low}{unit}（1σ，单侧 84 %；由 Δχ² = 1 得到，Δχ² 以最佳拟合的 χ²ᵣ 为单位）；没有上限：直到网格末端 "
        "{top}{unit}，Δχ² 都低于 1。请报告“> {low}{unit}”，而不是最佳拟合（{best}{unit}）：高于下限时 Δχ² 几乎不变。",
    "Upper limit {high}{unit} (1σ, 84 % one-sided; from Δχ² = 1 in units of the best fit's χ²ᵣ); no lower limit: Δχ² "
    "stays below 1 down to {bottom}{unit}, the end of the grid. Report “< {high}{unit}”, not the best fit "
    "({best}{unit}): Δχ² hardly changes below the limit.":
        "上限 {high}{unit}（1σ，单侧 84 %；由 Δχ² = 1 得到，Δχ² 以最佳拟合的 χ²ᵣ 为单位）；没有下限：直到网格起点 "
        "{bottom}{unit}，Δχ² 都低于 1。请报告“< {high}{unit}”，而不是最佳拟合（{best}{unit}）：低于上限时 Δχ² 几乎不变。",
    "At 95 % one-sided (Δχ² = 2.71): > {value}{unit}.": "单侧 95 %（Δχ² = 2.71）：> {value}{unit}。",
    "At 95 % one-sided (Δχ² = 2.71): < {value}{unit}.": "单侧 95 %（Δχ² = 2.71）：< {value}{unit}。",
    "The nearest grid points lie at {a} and {b}{unit}: more points (up to 41) place the limit more precisely.":
        "最近的网格点在 {a} 和 {b}{unit}：增加点数（最多 41 个）能更准确地定出这个限。",
    "{count} of {total} points lie above Δχ² = {top}, outside the view (zoom out to see them).":
        "{total} 个点中有 {count} 个高于 Δχ² = {top}，在视图之外（缩小视图可见）。",
    "Not determined: Δχ² stays below 1 over the whole grid ({bottom} – {top}{unit}). Widen the grid (its range follows "
    "the value's range in Model) or fix the value from other knowledge.":
        "未确定：整个网格（{bottom} – {top}{unit}）上 Δχ² 都低于 1。请放宽网格（它跟随模型中该值的范围），或根据其他信息"
        "固定这个值。",
    "not converged": "未收敛",
    "log RMSE = √(mean of (ln I − ln model)²) over the fitted points: the typical relative misfit (0.1 ≈ 10 %), "
    "without σ": "log RMSE = √(拟合点上 (ln I − ln model)² 的平均)：典型的相对偏差（0.1 ≈ 10 %），不用 σ",
    "The grid fits at {name} = {values}{unit} did not converge (hollow points): their Δχ² can be too high. They are "
    "not next to a limit.": "{name} = {values}{unit} 处的网格拟合未收敛（空心点）：它们的 Δχ² 可能偏高。它们不紧邻任何限。",
    "The grid fits at {name} = {values}{unit} did not converge (hollow points): their Δχ² can be too high, and one is "
    "next to a limit. Refine, then run the profile again.":
        "{name} = {values}{unit} 处的网格拟合未收敛（空心点）：它们的 Δχ² 可能偏高，其中一个紧邻某个限。请先精修，"
        "再重新计算剖面。",
    "{names} reached a bound in the fit or on the grid: the interval depends on that limit.":
        "{names} 在拟合中或网格上触及边界：区间受这个限制影响。",
    "It holds for σL/L = {spread} (held): another spread of lengths moves it.":
        "它对应 σL/L = {spread}（固定）：长度分布宽度不同，它也会变。",
    "Δχ² > {top}, outside the view": "Δχ² > {top}，在视图之外",
    "not determined (> {limit} nm, χ² profile)": "未确定（> {limit} nm，χ² 剖面）",
    "{plus} (σL/L {spread} held)": "{plus}（σL/L {spread} 固定）",
    "Thickness 2R of the cylinders (their diameter; R is the radius): {values}": "圆柱的厚度 2R（即直径；R 是半径）：{values}",
    "A point of the grid fits better than the fit itself (Δχ² below 0): Refine again from there.":
        "网格上有一点比拟合结果更好（Δχ² 小于 0）：请从那里再精修一次。",
    "Stopped: the values done so far are shown.": "已停止：显示已完成的点。",
    "Not determined by the curve: the error is not finite or above 10× the value": "曲线无法确定这个值：误差不是有限数，或超过数值的 10 倍",
    "⚠ Diffuse term: {name} {what}. Narrow its range, fix it, or switch the term off (Diffuse A = 0, fixed).":
        "⚠ 漫散射项：{name}{what}。请收窄它的范围、固定它，或关闭这一项（漫散射 A = 0 并固定）。",
    "The ± in Results is half the 68 % interval of the Predict parameters solution, or its two sides (+ / −) when the "
    "value lies far from the middle (Fit details…). Refine or Search gives least-squares errors and the correlations "
    "here.":
        "结果中的 ± 是预测参数解 68 % 区间宽度的一半；数值远离区间中点时，改用 + / − 给出区间两侧（拟合详情…）。"
        "精修或搜索会在这里给出最小二乘误差和相关性。",
    "⚠ Beam tail: {name} {what}. Narrow the tail's range, fix it, or switch it off (A = 0, fixed).":
        "⚠ 束尾：{name}{what}。请收窄束尾范围、固定它，或关闭它（A = 0 并固定）。",
    "is at an edge of its range": "停在范围边界",
    "is not determined": "无法确定",
    "The beam tail is wider than the first point (w = {width} nm⁻¹, first point {q_min} nm⁻¹) and gives {share} % of the model at twice that q: it can take up scattering of the particles (a spread of sizes, large clusters). Fix w at {q_min} nm⁻¹ or below, Refine, and compare χ²ᵣ and the values.":
        "光束尾项比第一个点宽（w = {width} nm⁻¹，第一个点 {q_min} nm⁻¹），并在两倍于该 q 处给出模型的 {share} %：它可能吸收了颗粒的散射（尺寸分布、大的团簇）。把 w 固定在 {q_min} nm⁻¹ 或以下，精修，再比较 χ²ᵣ 和各个值。",
    "⚠ Not determined by the curve (error not finite or above 10× the value): {names}.":
        "⚠ 曲线无法确定（误差不是有限数或超过数值的 10 倍）：{names}。",
    "Predict parameters knows spheres, random and upright cylinders with the 1D paracrystal: Model has a core–shell "
    "sphere, a hemispheroid, a lying cylinder or another interference function. Use Refine or Search, or set "
    "Particles to a choice.":
        "预测参数只认识球、随机取向圆柱和竖直圆柱（带一维次晶）：模型里有核壳球、半椭球、平躺圆柱或其他干涉函数。"
        "请用精修或搜索，或把粒子设为一个选择。",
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
    "at an edge of its range": "停在范围边缘",
    "Only terms of the background are flagged: the particle values are fitted, but with a term at an edge their ± can "
    "come out too small; compare them with the neighbouring frames.":
        "被标记的只有背景项：颗粒参数已拟合，但有一项停在边缘时，它们的 ± 可能偏小；请与相邻帧比较。",
    "{flagged} of the fitted frames are flagged: a value the curve does not determine, or the beam tail at an edge of "
    "its range.": "拟合的帧中有 {flagged} 帧被标记：有曲线无法确定的值，或束尾停在范围边界。",
    "Height: a horizontal cut does not show it. To fit it, fit the vertical cut as well: Analyze ▸ Send Both Cuts to "
    "Fitting, or Fitting ▸ Fit Several Curves Together….":
        "高度：水平切线看不到它。要拟合高度，请把垂直切线一起拟合：分析 ▸ 把两条切线都发送到拟合，或 拟合 ▸ 多条曲线联合拟合…。",
    # D of a population whose σnn/D ended at its upper limit (fit_uncertainty.NO_ORDER)
    "{name}: σnn/D of this population is at its upper limit, so the curve shows no neighbour order and does not "
    "determine the distance D. Fit without the structure factor.":
        "{name}：这群颗粒的 σnn/D 停在上限，曲线显示不出近邻有序，所以确定不了距离 D。请去掉结构因子再拟合。",
}
