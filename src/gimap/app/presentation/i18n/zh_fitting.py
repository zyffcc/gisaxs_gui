"""Chinese texts of the single-curve Fitting page (merged into ``zh.ZH``; keyed by the exact English
text in the code, like the rest of the table). Symbols, units and numbers are not translated."""

FITTING_ZH = {
    # -- command bar and plot -------------------------------------------------------------
    "Open a 1D curve (q, I, σ) — Analyze ▸ Send to Fitting opens its cut here":
        "打开一条一维曲线（q、I、σ）——在分析中点“发送到拟合”会把切线打开到这里",
    "Load Model…": "载入模型…",
    "A model saved from Fitting (JSON), for this curve": "从拟合保存的模型（JSON），用于这条曲线",
    "Undo the last change of the model (Ctrl+Z)": "撤销模型的上一次修改（Ctrl+Z）",
    "No curve yet — open one, or send a cut from Analyze": "还没有曲线——打开一条，或从分析发送一条切线",
    "Run the method chosen in the Fit step (Ctrl+Return)": "运行“拟合”步骤里选的方法（Ctrl+Return）",
    "Data and Fit…": "数据与拟合…",
    "Plot…": "曲线图…",
    "Model…": "模型…",
    "Terms": "各项",
    "Also draw each term of the model: the particles, the background, the resolution peak":
        "同时画出模型的每一项：颗粒、背景、分辨率峰",
    "Show additive model contributions without changing the current view.":
        "显示模型各项的强度贡献，保持当前视图范围。",
    "Choose components and axis limits": "选择组分与坐标轴范围",
    "Include components in auto range": "组分参与自动缩放",
    "Reset the view using the visible components as well as the data and total model.":
        "按数据、总模型和当前显示的组分重置视图范围。",
    "Reset to the data and total model; include visible components when selected in the component menu.":
        "按数据和总模型重置视图；在组分菜单中勾选后，也包含当前显示的组分。",
    "low-q term": "低 q 项",
    "beam-tail term": "光束尾项",
    "not fitted": "未拟合的点",
    "model": "模型",
    "residual": "残差",
    "resolution peak": "分辨率峰",
    # -- steps ------------------------------------------------------------------------------
    "Open a curve": "打开曲线",
    "Open a curve (q, I, σ), or send a cut from Analyze ▸ Send to Fitting.":
        "打开一条曲线（q、I、σ），或在分析里点“发送到拟合”。",
    "{name} · {points} points fitted": "{name} · 拟合 {points} 个点",
    "no particle": "没有颗粒",
    "{free} free": "{free} 个自由参数",
    "{names}; {free} values are fitted.": "{names}；拟合 {free} 个值。",
    "A starting model: set values you know, or let Fit ▸ Find the particle shape choose the family.":
        "这是初始模型：填入已知的值，或用 拟合 ▸ 寻找颗粒形状 来选择颗粒类型。",
    "Fitting …": "正在拟合…",
    "Stopped: the best values so far are kept": "已停止：保留了目前最好的值",
    "Choose a method, then Fit": "选择方法，然后拟合",
    "Errors, solutions, Save": "误差、解、保存",
    "After a fit": "拟合之后",
    # -- 1 curve --------------------------------------------------------------------------
    "A 1D curve: columns q, I and optionally σ (.dat, .txt, .csv). Analyze ▸ Send to Fitting opens its cut here.":
        "一维曲线：q、I 两列，可选 σ（.dat、.txt、.csv）。在分析里点“发送到拟合”会把切线打开到这里。",
    "Halves of the cut": "切线的两半",
    "A cut through the beam has q < 0 and q > 0: fit their mean, both on |q|, or one half":
        "穿过光束的切线有 q < 0 和 q > 0 两半：拟合两半的平均、|q| 上的两半，或其中一半",
    "Both halves on |q|": "|q| 上的两半",
    "q > 0 half": "q > 0 一半",
    "q < 0 half": "q < 0 一半",
    "Fitting range": "拟合范围",
    "Whole Curve": "整条曲线",
    "Fit every point of the curve": "拟合曲线的所有点",
    "Or drag the orange band on the plot. Only the points inside it are fitted.":
        "也可以在图上拖动橙色区域。只拟合区域内的点。",
    "File": "文件",
    "A file whose header states the unit of q is read in that unit, whatever is set here: Analyze's _fit_input.dat "
    "files state 1/A. This unit is for files that state none, here and in In-situ series.":
        "文件头注明了 q 单位的文件按注明的单位读取，不管这里怎么设：分析写出的 _fit_input.dat 注明 1/A。"
        "这里的单位只用于没有注明单位的文件，在这里和原位序列里都是。",
    "No curve yet.": "还没有曲线。",
    "{name}\n{points} points, |q| {low}–{high} nm⁻¹ ({low_a}–{high_a} Å⁻¹); {fitted} in the fitting range.":
        "{name}\n{points} 个点，|q| {low}–{high} nm⁻¹（{low_a}–{high_a} Å⁻¹）；拟合范围内 {fitted} 个。",
    "σ from the file: the fit weights each point by 1/σ.": "σ 来自文件：拟合按 1/σ 给每个点加权。",
    "Could not open {name}: {reason}": "无法打开 {name}：{reason}",
    "Opened {name}: {points} points": "已打开 {name}：{points} 个点",
    "Opened {name}.": "已打开 {name}。",
    # -- 2 model --------------------------------------------------------------------------
    "Add Particle ▾": "添加颗粒 ▾",
    "Add a particle family to the model": "往模型里添加一种颗粒",
    "Ranges": "范围",
    "Show the min–max range of every parameter: the fit keeps each value inside it, and “Search the ranges” searches across it":
        "显示每个参数的最小–最大范围：拟合让每个值保持在范围内，“在范围内搜索”会在整个范围里搜索",
    "Tick “fit” for the values the fit may change. Not sure which particle? Fit ▸ Find the particle shape tries every family.":
        "勾选“拟合”的值才会被拟合改变。不确定是哪种颗粒？拟合 ▸ 寻找颗粒形状 会逐一尝试。",
    "fit": "拟合",
    "Ticked: the fit may change this value; unticked: it stays fixed": "勾选：拟合可以改变这个值；不勾选：保持固定",
    "Range of this parameter: the fit keeps it inside, “Search the ranges” searches across it":
        "这个参数的范围：拟合让它保持在范围内，“在范围内搜索”会在整个范围里搜索",
    "at a bound": "到达边界",
    "The fit stopped at a bound of the range: widen the range or fix this value": "拟合停在了范围的边界：放宽范围或固定这个值",
    "1σ error of the last fit": "上次拟合的 1σ 误差",
    "Distance D": "间距 D",
    "Interference between neighbours: a paracrystal of distance D and disorder σnn/D":
        "相邻颗粒之间的干涉：间距 D、无序度 σnn/D 的次晶模型",
    "Sizes": "尺寸分布",
    "Gaussian, by number": "高斯，按数目",
    "Log-normal, by number": "对数正态，按数目",
    "Gaussian, by intensity": "高斯，按强度",
    "How R and σR/R are meant: the mean and relative spread of a Gaussian or a log-normal of the particle count, or of a "
    "Gaussian of the intensity each size scatters (earlier Fitting). The results give the sizes both by number and by "
    "intensity.":
        "R 和 σR/R 的含义：颗粒数目的高斯或对数正态分布的平均值和相对宽度，或每种尺寸散射强度的高斯分布的平均值和相对宽度"
        "（早期的拟合页）。结果同时给出按数目和按强度的尺寸。",
    "Remove this component": "删除这个组分",
    "No particle yet: add one above, or let Fit ▸ Find the particle shape choose.":
        "还没有颗粒：在上面添加一个，或让 拟合 ▸ 寻找颗粒形状 来选择。",
    "Background and beam tail": "背景与光束尾项",
    "I(q) = BG + k·[Σ particles + A/(1 + (|q|/w)^ν)]: the peak is the direct and reflected beam's tail and the resolution near q = 0":
        "I(q) = BG + k·[Σ 颗粒 + A/(1 + (|q|/w)^ν)]：这个峰是直射束和反射束的尾部以及 q = 0 附近的分辨率",
    "Intensity of this component at q = 0 (its form factor is 1 there)": "这个组分在 q = 0 处的强度（形状因子在那里为 1）",
    "Mean radius (of the size distribution chosen in Sizes)": "平均半径（尺寸分布中所选的分布）",
    "Relative spread of the radius (of the size distribution chosen in Sizes)": "半径的相对分布宽度（尺寸分布中所选的分布）",
    "Mean height (length) of the cylinders": "圆柱的平均高度（长度）",
    "Relative spread of the height": "高度的相对分布宽度",
    "Mean centre-to-centre distance between neighbours (paracrystal; the gap is D − 2R)":
        "相邻颗粒中心之间的平均距离（次晶；间隙为 D − 2R）",
    "Relative standard deviation of the distance between neighbours (Hosemann paracrystal)":
        "相邻颗粒间距的相对标准差（Hosemann 次晶）",
    "Constant added to the whole curve": "加在整条曲线上的常数",
    "Tail A": "尾 A",
    "Height at q = 0 of the beam tail A / (1 + (|q|/w)^ν): the empirical tail of the direct and reflected beam":
        "光束尾项 A / (1 + (|q|/w)^ν) 在 q = 0 处的高度：直射束和反射束的经验尾巴",
    "Tail w": "尾 w",
    "Width w of the beam tail": "光束尾项的宽度 w",
    "Tail ν": "尾 ν",
    "Exponent ν of the beam tail (how fast it falls)": "光束尾项的指数 ν（下降的快慢）",
    "Factor k": "因子 k",
    "Overall factor of everything but the background (usually fixed at 1)": "除背景外所有项的总因子（通常固定为 1）",
    "Grazing incidence and substrate": "掠入射与基底",
    "αi = αf = 0: spheres at q_z = 0 (effective interface approximation, no substrate needed). With αi, αf and λ of the cut: direct and exit-reflected path, with a free effective reflection coefficient r = |r|·e^(i·arg r); free |r| and arg r to fit it. Cylinders are not affected.":
        "αi = αf = 0：球在 q_z = 0 处计算（有效界面近似，不需要基底信息）。给出切线的 αi、αf 和 λ：直射与出射反射两条路径，"
        "有效反射系数 r = |r|·e^(i·arg r) 可以拟合（把 |r| 和 arg r 设为自由）。圆柱不受影响。",
    "Incidence angle of the cut; with αf = 0 too, spheres at q_z = 0 (effective interface)":
        "切线的入射角；与 αf 都为 0 时，球在 q_z = 0 处计算（有效界面）",
    "Exit angle of the cut (the detector row of the horizontal cut)": "切线的出射角（水平切线所在的探测器行）",
    "Wavelength": "波长",
    "Size of the effective reflection coefficient of the exit-reflected path (spheres and hemispheroids)":
        "出射反射路径的有效反射系数的大小（球和半椭球）",
    "Gaussian q resolution (1σ) applied to the particle terms; 0: none": "作用于颗粒项的高斯 q 分辨率（1σ）；0：不展宽",
    "Phase of the effective reflection coefficient (spheres and hemispheroids)": "有效反射系数的相位（球和半椭球）",
    "q₊R of the spheres (q₊ = kᵢ + k_f): {values}": "球的 q₊R（q₊ = kᵢ + k_f）：{values}",
    "Sizes by number | by intensity: {values}": "尺寸 按数目 | 按强度：{values}",
    "Which radius to report: R of the table, {meanings}, with its ±, the size law and its width. The two means above "
    "describe the same sizes for comparison: by number as a microscope counts, by intensity (weighted by V²) as the "
    "curve sees them.":
        "该报哪个半径：表中的 R（{meanings}），连同它的 ±、尺寸分布类型和宽度。上面的两个平均值描述的是同一组尺寸，"
        "供比较：按数目即显微镜计数的方式，按强度（以 V² 加权）即曲线看到的方式。",
    "the mean by number": "按数目的平均值",
    "the centre of the Gaussian by number (at this width the Gaussian is cut at R = 0, so its mean by number above is "
    "larger)": "按数目的高斯分布的中心（这个宽度下高斯分布在 R = 0 处被截断，所以上面按数目的平均值更大）",
    "the median by number": "按数目的中位数",
    "the centre of the distribution by intensity": "按强度分布的中心",
    "Coupling": "耦合",
    "LMA: P·S": "LMA：P·S",
    "DA: P + |⟨F⟩|²(S − 1)": "DA：P + |⟨F⟩|²(S − 1)",
    "LMA: every size sits among neighbours of its own size. DA: sizes and positions are independent, so the size "
    "spread adds scattering that the spacing does not modulate.":
        "LMA：每种尺寸的颗粒周围都是同样尺寸的近邻。DA：尺寸与位置无关，所以尺寸分布带来一部分不受间距调制的散射。",
    "not defined (the distribution rises towards small R)": "无定义（分布向小 R 上升）",
    "Loaded the model from {name}.": "已从 {name} 载入模型。",
    "Could not load the model: {reason}": "无法载入模型：{reason}",
    "Could not use this solution: {reason}": "无法使用这个解：{reason}",
    "{model} is in Model; this model draws the same curve.": "{model} 已放入模型；这个模型画出的是同一条曲线。",
    "{model} is in Model as a start: this model differs from the solution by up to {percent} % (the upright cylinder here weights radii by R⁴). Fit to refine it.":
        "{model} 已作为初值放入模型：这个模型与该解最多相差 {percent} %（这里的竖直圆柱按 R⁴ 给半径加权）。请拟合来精修。",
    # -- 3 fit ----------------------------------------------------------------------------
    "Refine the current values": "精修当前的值",
    "Least squares from the values in Model: fast; finds the nearest good fit.": "从模型里的值出发做最小二乘：快，找到最近的好拟合。",
    "Search the ranges, then refine": "在范围内搜索，再精修",
    "Tries values across the min–max range of every free parameter first; slower, for a poor start.":
        "先在每个自由参数的最小–最大范围内尝试取值；较慢，适合初值不好时。",
    "Find the particle shape (no AI)": "寻找颗粒形状（不用 AI）",
    "Fits sphere, random cylinder and vertical cylinder from several starts and lists the solutions.":
        "从多个初值分别拟合球、随机取向圆柱和竖直圆柱，并列出各个解。",
    "AI proposal (1D Predict)": "AI 建议（一维预测）",
    "The V5 model proposes compositions and parameters, then corrects them numerically.": "V5 模型给出组成和参数，再做数值校正。",
    "Families": "颗粒类型",
    "Try every family": "逐一尝试每种类型",
    "The families in Model": "模型里的类型",
    "Refine": "精修",
    "Search the ranges": "在范围内搜索",
    "Find the particle shape": "寻找颗粒形状",
    "AI proposal": "AI 建议",
    "Stop the fit; the best values so far are kept": "停止拟合；保留目前最好的值",
    "Advanced": "高级",
    "Evaluations at most": "最多计算次数",
    "How many model evaluations a fit may use (automatic: by the method and free parameters)":
        "一次拟合最多可以计算模型多少次（自动：按方法和自由参数个数决定）",
    "Fit Many Curves…": "拟合多条曲线…",
    "1D Predict: a list of curve files fitted one after another, with their results": "一维预测：逐条拟合一组曲线文件，并列出结果",
    "Check the number. Use a decimal point without grouping, or press Esc to restore it.":
        "请核对数值。用小数点，不加千位分隔符，或按 Esc 恢复原值。",
    "Correct the number in Single analysis before fitting.": "请先在单条分析中改正数值，再拟合。",
    "Columns used: {mapping}": "读取的列：{mapping}",
    "Columns left out: {columns}": "未读取的列：{columns}",
    "Open a curve to save a plot. For parameters alone, choose Save → Model…":
        "保存曲线图前请先打开一条曲线。只保存参数，请选“保存 → 模型…”。",
    "Open a curve first.": "请先打开一条曲线。",
    "Too few points in the fitting range: widen it in the Curve step.": "拟合范围内的点太少：请在“曲线”步骤里放宽范围。",
    "Finding the particle shape is not available here: choose another method.": "这里无法寻找颗粒形状：请选择其他方法。",
    "Add a particle in Model, or use Find the particle shape.": "请在模型里添加颗粒，或使用“寻找颗粒形状”。",
    "{method}: {points} points, {free} free parameters": "{method}：{points} 个点，{free} 个自由参数",
    "Stopping … the best values so far are kept.": "正在停止…保留目前最好的值。",
    "The fit failed: {reason}": "拟合失败：{reason}",
    "Stopped: the best values so far are kept ({quality}).": "已停止：保留了目前最好的值（{quality}）。",
    "Fitted: {quality}.": "拟合完成：{quality}。",
    "No solution: the curve may be too short or too noisy for these families.": "没有解：对这些颗粒类型来说，曲线可能太短或噪声太大。",
    "{solutions} · most probable {model} · {chi} {value}": "{solutions} · 最可能 {model} · {chi} {value}",
    "{solutions} · highest BIC weight {model} · {chi} {value}": "{solutions} · BIC 权重最高 {model} · {chi} {value}",
    ("{solutions}; the most probable, {model} (χ²ᵣ {chi2}), is in Model. Fit again to refine it, or choose another in "
     "Results."): "{solutions}；最可能的 {model}（χ²ᵣ {chi2}）已放入模型。再拟合一次来精修，或在结果里选择另一个。",
    ("{solutions}; the one with the highest BIC weight, {model} (χ²ᵣ {chi2}), is in Model. Fit again to refine it, or "
     "choose another in Results."): "{solutions}；BIC 权重最高的 {model}（χ²ᵣ {chi2}）已放入模型。再拟合一次来精修，或在结果里选择另一个。",
    ("{model} has a lower χ²ᵣ ({value}): a solution's probability counts a model error, which χ²ᵣ leaves out, and how "
     "much of the range around it fits, not only its best point."):
        "{model} 的 χ²ᵣ 更低（{value}）：解的概率计入模型误差（χ²ᵣ 不计入），并计入它周围有多大范围都能拟合，而不只看最佳点。",
    ("{model} has a lower χ²ᵣ ({value}): the BIC weight counts a model error of 5 % on every point, which χ²ᵣ leaves "
     "out, and the number of values a solution uses."):
        "{model} 的 χ²ᵣ 更低（{value}）：BIC 权重在每个点上计入 5 % 的模型误差（χ²ᵣ 不计入），并计入解用到的数值个数。",
    "{count} solutions; the best, {model} (χ²ᵣ {chi2}), is in Model. Fit again to refine it, or choose another in Results.":
        "{count} 个解；最好的 {model}（χ²ᵣ {chi2}）已放入模型。再拟合一次来精修，或在结果里选择另一个。",
    "{method}: {count} solutions": "{method}：{count} 个解",
    "1D Predict is not available in this installation": "这个安装里没有一维预测",
    "1D Predict failed": "一维预测失败",
    # -- 4 results ------------------------------------------------------------------------
    "value": "值",
    "Solutions": "解",
    "Use This Solution": "使用这个解",
    "Put the selected solution into Model (Undo brings the previous model back)": "把选中的解放入模型（撤销可恢复之前的模型）",
    "Save Data and Fit…": "保存数据与拟合…",
    "CSV: q, I, σ, the model, the residuals and each term; a JSON record of the model and the fit next to it":
        "CSV：q、I、σ、模型、残差和各项；旁边附模型与拟合的 JSON 记录",
    "Save Model…": "保存模型…",
    "The model (values, fit/fixed, ranges) as JSON, to load for another curve": "模型（值、拟合/固定、范围）存为 JSON，可用于另一条曲线",
    "stopped": "已停止",
    "{chi} {value} · {points} points · {free} free · {state}": "{chi} {value} · {points} 个点 · {free} 个自由参数 · {state}",
    "No fit yet: Fit shows here how good it is and the error of every value.": "还没有拟合：拟合后这里显示拟合质量和每个值的误差。",
    "After a fit: its quality, the errors and the solutions to compare.": "拟合之后：拟合质量、误差和可比较的解。",
    "{quality}\nlog RMSE {rmse} · {evaluations} evaluations · {seconds} s · {method}":
        "{quality}\nlog RMSE {rmse} · 计算 {evaluations} 次 · {seconds} s · {method}",
    "The model was changed after this fit: the errors belong to the fitted values.": "这次拟合之后模型改过了：误差对应的是拟合出的值。",
    "{name} is 0, its lower limit: the curve shows no such term. To leave it out, untick fit on {name}; its width and "
    "exponent then do not count, and the errors no longer depend on their starting values.":
        "{name} 为 0，即其下限：曲线中没有这一项。要去掉它，取消勾选 {name} 的“拟合”；它的宽度和指数随之不计入，误差也不再"
        "依赖它们的初值。",
    "Background is 0, its lower limit. If a background frame or the solvent was subtracted from the curve, the "
    "constant left can lie below zero: lower Background's limit in Model (Ranges).":
        "背景为 0，即其下限。若曲线已减去背景帧或溶剂，剩下的常数可能低于零：在模型中（范围）降低背景的下限。",
    "{name} stopped at a bound of its range: widen the range or fix it.": "{name} 停在了范围的边界：请放宽范围或固定它。",
    "Strongly correlated, so the data do not separate them (fix one, or read their errors as a range): {pairs}.":
        "强相关，数据无法把它们分开（固定其中一个，或把误差当作取值范围看）：{pairs}。",
    "χ²ᵣ well above 1: the model misses features of the curve, or σ is underestimated.": "χ²ᵣ 远大于 1：模型没描述出曲线的某些特征，或 σ 估计偏小。",
    "fixed": "固定",
    "From {source}.": "来自 {source}。",
    "χ²ᵣ: Analyze's quick fit, the mean squared σ-normalised residual over the points Analyze fitted "
    "(no degrees-of-freedom correction). Fit (Refine) gives χ²ᵣ here.":
        "χ²ᵣ：分析工作区快速拟合的值，即分析工作区所拟合的那些点上按 σ 归一化的残差的均方（未做自由度修正）。"
        "点“拟合”（精修）会在这里给出 χ²ᵣ。",
    "shape search": "形状搜索",
    "This model differs from the solution by up to {percent} %.": "这个模型与该解最多相差 {percent} %。",
    "{model} is in Model (Undo brings the previous one back).": "{model} 已放入模型（撤销可恢复之前的模型）。",
    "Saved {name} and its record {record}.": "已保存 {name} 及其记录 {record}。",
    "Saved {name}.": "已保存 {name}。",
    "The plot as shown: PNG (image) or SVG (vector)": "当前显示的图：PNG（图片）或 SVG（矢量）",
    "Open Curve": "打开曲线",
    "Load Model": "载入模型",
    "Save Data and Fit": "保存数据与拟合",
    "Save Plot": "保存曲线图",
    "Save Model": "保存模型",
    # -- 2026-10-05 polish ------------------------------------------------------------------------
    "Add Particle": "添加颗粒",
    "Changed after the fit: Fit again": "拟合后已更改：请重新拟合",
    "Residuals: {formula}": "残差：{formula}",
    "{count} solutions to compare": "{count} 个解可以比较",
    "{count} solutions · best {model} {chi} {value}": "{count} 个解 · 最佳 {model} {chi} {value}",
    "The fitting range or the left-out points changed after this fit: Fit again for its quality and errors.":
        "这次拟合之后，拟合范围或被排除的点已改变：请重新拟合以得到它的质量和误差。",
    "The trend of the chosen value appears here after Start": "开始后，所选数值的趋势会显示在这里",
    "The range and left-out points of the series are kept; the series now starts from this frame's model (Undo brings the previous one back).":
        "保留了序列的范围和被排除的点；序列现在从这一帧的模型开始（撤销可恢复之前的模型）。",
    "The range and left-out points of the series are kept.": "保留了序列的范围和被排除的点。",
    "The fit of {name} ended after another curve was opened; its result was not kept.":
        "{name} 的拟合在打开另一条曲线之后才结束，其结果没有保留。",
    # -- static texts of the windows (2026-10-05) ---------------------------------------------------
    "1D Predict": "一维预测",
    "Load curves → Fit → compare candidates. General V5 proposes multiple compositions. The single-RC specialist requires a known single random cylinder and is experimental.":
        "载入曲线 → 拟合 → 比较候选。通用 V5 会给出多种组成。单 RC 专用模型要求已知只有一个随机取向圆柱，仍是实验性的。",
    "Current cut — original measured points; positive and negative sides are fitted separately.":
        "当前切线——原始测量点；正负两侧分别拟合。",
    "Curve / side": "曲线 / 侧",
    "Stage": "阶段",
    "Ready. Automatic conditions are estimates; candidates are not calibrated probabilities.":
        "就绪。自动条件只是估计；候选不是校准过的概率。",
    # -- review round (2026-10-06) -------------------------------------------------------------------
    "From Analyze: Fit to refine it": "来自分析：请拟合来精修",
    "The halves, the fitting range or the left-out points changed after the search: the χ² of the solutions is of the points before.":
        "搜索之后，所用的半侧、拟合范围或被排除的点已改变：这些解的 χ² 仍是之前那些点上的值。",
    "The file is read-only": "文件是只读的",
    "the In-situ series was not restored: a series is running": "原位序列没有恢复：有序列正在运行",
    "Stop {jobs} first, then open the project.": "请先停止{jobs}，再打开项目。",
    ("Open the selected curve and its fitted model in Single analysis; that model is then the one the next Start "
     "begins from (Undo there brings the previous one back)"):
        "在单条分析中打开选中的曲线和它的拟合模型；之后下一次“开始”就从这个模型开始（在那里撤销可恢复之前的模型）",
    "Available once the selected curve has been read, and not while the curves are listed or the series is fitted":
        "选中的曲线读完后才能用；列出曲线或拟合序列期间不能用",
    # -- second wave (2026-10-06) ------------------------------------------------------------------
    "Undo the last change of the model, the fitting range or the left-out points, or the last fit (Ctrl+Z)":
        "撤销模型、拟合范围或被排除点的上一次修改，或上一次拟合（Ctrl+Z）",
    "Open a curve: the residuals of the model appear here.": "打开曲线后，这里显示模型的残差。",
    "Choose a method; the button below runs it (Ctrl+Return).": "选择一种方法；用下面的按钮运行（Ctrl+Return）。",
    "One curve at a time here: {name} is open. Fit ▸ Advanced ▸ Fit Many Curves… takes several.":
        "这里一次只打开一条曲线：已打开 {name}。拟合 ▸ 高级 ▸ 拟合多条曲线… 可以处理多条。",
    "A 1D curve: columns q, I and optionally σ (.dat, .txt). Analyze ▸ Send to Fitting opens its cut here.":
        "一维曲线：q、I 两列，可选 σ（.dat、.txt）。在分析里点“发送到拟合”会把切线打开到这里。",
    "No data rows found (at least two numeric columns are needed).": "未找到数据行（至少需要两列数字）。",
    "No (q, I[, σ]) rows could be read.": "没有读取到任何 (q, I[, σ]) 数据行。",
    "Too few valid points (fewer than 2).": "有效数据点太少（少于 2 个）。",
    "The selected frame and its fit appear here.": "所选帧及其拟合会显示在这里。",
    "1D Predict · fit curves & batch": "一维预测 · 拟合曲线与批处理",
    "Prediction settings — saved for single curves and future batch / in-situ runs": "预测设置——保存后用于单条曲线以及之后的批处理 / 原位运行",
    "Auto / unused": "自动 / 不用",
    "Complete composition": "完整组成",
    "Fit method": "拟合方法",
    "q unit of files without one in their header": "文件头未注明时的 q 单位",
    "q sides": "q 的两侧",
    "Each half separately": "两半分别拟合",
    "General V5: improve fit with four numerical steps": "通用 V5：再用四个数值步骤改进拟合",
    "Calibrate intensity amplitudes": "校准强度幅值",
    "The single-RC specialist can adjust particle, background and resolution amplitudes while keeping the neural shape parameters fixed. Broader fitting may still run when curve agreement is poor.":
        "单 RC 专用模型可以调整颗粒、背景和分辨率的幅值，同时保持神经网络给出的形状参数不变。曲线吻合较差时，仍可能运行范围更广的拟合。",
    "General V5 (experimental)": "通用 V5（实验性）",
    "Single RC specialist (experimental)": "单 RC 专用模型（实验性）",
    "Predict parameters (network + posterior)": "预测参数（网络 + 后验）",
    "Network + posterior": "网络 + 后验",
    "Predicted, refined": "预测后精修",
    "Physical fit (numerical)": "物理拟合（数值）",
    "fit1d (network + physical fit)": "fit1d（网络 + 物理拟合）",
    "Fast (one search)": "快速（一次搜索）",
    "Auto (more starts when needed)": "自动（需要时多起点）",
    "Robust (always many starts)": "稳健（总是多起点）",
    "GISAXS (Yoneda cut)": "GISAXS（Yoneda 线切）",
    "SAXS (dilute, no structure factor)": "SAXS（稀薄体系，无结构因子）",
    "General network": "通用网络",
    "Au nanoparticles on Si (adapted)": "Si 上的 Au 纳米颗粒（已适配）",
    "Cut qz (nm⁻¹)": "线切的 qz（nm⁻¹）",
    "fit1d search": "fit1d 搜索策略",
    "fit1d curve type": "fit1d 曲线类型",
    "fit1d network": "fit1d 网络",
    "fit1d systematic error (%)": "fit1d 系统误差（%）",
    "fit1d is a separate kit that comes with GIMaP (folder utils/gisaxs1d_gui_kit, or GISAXS1D_KIT_HOME). It needs the Complete "
    "composition (Sphere / Vertical cylinder; it has no random cylinder): one curve does not identify the "
    "composition. Its physics differs from the manual model: number-weighted sizes, Hosemann paracrystal, "
    "spheres at |q| = sqrt(q∥² + qz²). The curve shown is fit1d's own.":
        "fit1d 是随 GIMaP 提供的单独工具包（文件夹 utils/gisaxs1d_gui_kit，或环境变量 GISAXS1D_KIT_HOME）。它需要“完整组成”"
        "（球 / 竖直圆柱；没有随机取向圆柱）：一条曲线无法识别组成。它的物理模型与手动模型不同：数目加权的尺寸分布、"
        "Hosemann 次晶、球按 |q| = sqrt(q∥² + qz²) 计算。显示的曲线是 fit1d 自己的曲线。",
    "fit1d: the out-of-plane q of the horizontal cut; spheres are evaluated at |q| = sqrt(q∥² + qz²). "
    "Unticked: qz = 0, and the result says so.":
        "fit1d：水平线切所在的面外 q；球按 |q| = sqrt(q∥² + qz²) 计算。不勾选：qz = 0，结果里会注明。",
    "fit1d: a relative systematic error added to σ in quadrature. 2–5 % suits bright measured curves.":
        "fit1d：按平方和加到 σ 上的相对系统误差。很亮的实测曲线适合 2–5 %。",
    "Starting fit1d (network + physical fit)…": "正在开始 fit1d（网络 + 物理拟合）…",
    "{model} is in Components and Global as a start: Fitting's model of it differs from fit1d's curve by up to "
    "{percent} % (fit1d has its own physics: number-weighted sizes, Hosemann paracrystal, qz for spheres). "
    "Refine it here.":
        "{model} 已作为起点放进 Components 和 Global：拟合页的模型与 fit1d 的曲线最多相差 {percent} %"
        "（fit1d 有自己的物理模型：数目加权的尺寸分布、Hosemann 次晶、球带 qz）。请在这里精修。",
    "General V5 proposes multiple compositions but remains experimental. The specialist requires Complete composition = one Random cylinder and eligible native CBF counts. Other inputs, fixed resolution and poor curve agreement use numerical fallback; that fallback does not make the specialist a general model. Scores are not probabilities. fit1d is a separate kit with its own physics and needs the Complete composition (Sphere / Vertical cylinder).":
        "通用 V5 会给出多种组成，但仍是实验性的。专用模型要求“完整组成”只有一个随机取向圆柱，并且输入是符合条件的原始 CBF 计数。其他输入、固定的分辨率或曲线吻合较差时会改用数值回退；这种回退并不会让专用模型变成通用模型。得分不是概率。fit1d 是单独的工具包，有自己的物理模型，需要“完整组成”（球 / 竖直圆柱）。",
    "Fix σ res (nm⁻¹)": "固定 σ res（nm⁻¹）",
    "Fix ν res": "固定 ν res",
    "General V5: 0.007–0.013 nm⁻¹. RC specialist / physical fit: 0.001–0.1 nm⁻¹; fixed resolution uses numerical fallback.":
        "通用 V5：0.007–0.013 nm⁻¹。RC 专用模型 / 物理拟合：0.001–0.1 nm⁻¹；固定分辨率时改用数值回退。",
    "General V5: 5–10. RC specialist / physical fit: 1–20; fixed resolution uses numerical fallback.":
        "通用 V5：5–10。RC 专用模型 / 物理拟合：1–20；固定分辨率时改用数值回退。",
    "Auto: measured max": "自动：测量最大值",
    "Relative σ added to counting σ": "加到计数 σ 上的相对 σ",
    "Absolute σ added to counting σ": "加到计数 σ 上的绝对 σ",
    "Intensity normalizer": "强度归一化值",
    "Discover combinations": "搜索的组合数",
    "Condition best combinations": "细化的最佳组合数",
    "In-situ · 1D prediction parameters": "原位 · 一维预测参数",
    "In-situ prediction parameters": "原位预测参数",
    "Save creates a new settings snapshot for future frames. Completed frames are unchanged.":
        "保存会为之后的帧建立新的设置快照；已完成的帧不变。",
    "Edit known components / resolution, or leave them automatic.": "编辑已知的组分 / 分辨率，或保持自动。",
    "S: sphere; RC: random cylinder; VC: upright cylinder. Repeated types are distinct components.":
        "S：球；RC：随机取向圆柱；VC：竖直圆柱。重复的类型是不同的组分。",
    "Natural-log RMSE on original positive-intensity observations only.": "只在原始的正强度观测点上计算的自然对数 RMSE。",
    "RMS of (forward − observed)/sigma, including negative observations; not a calibrated probability.":
        "(正演 − 观测)/sigma 的均方根，包括负的观测值；不是校准过的概率。",
    "Add curves (or Use current cut), then Fit curve.\nSelect a candidate to see its fit here.":
        "添加曲线（或使用当前切线），然后拟合曲线。\n选一个候选，在这里查看它的拟合。",
    "Model + amplitude": "模型 + 幅值",
    "Neural model": "神经网络模型",
    "Numerical fallback": "数值回退",
    "Stage: {stage}": "阶段：{stage}",
    "Reason: {reason}": "原因：{reason}",
    "Natural-log RMSE over the measured curve, including measurement noise. Review peak positions, overall shape and residuals; no mandatory cutoff is applied.":
        "在整条测量曲线上计算的自然对数 RMSE，包含测量噪声。请检查峰位、整体形状和残差；不设强制阈值。",
    "Lengths: nm. sigma_R/h/D: relative standard deviations.\nMixture weights are not posterior probabilities.\nResolution sigma: nm^-1; nu: dimensionless.":
        "长度：nm。sigma_R/h/D：相对标准差。\n混合权重不是后验概率。\n分辨率 sigma：nm^-1；nu：无量纲。",
    "Select one or more 1D curves": "选择一条或多条一维曲线",
    "{count} file(s): {names}": "{count} 个文件：{names}",
    "Fit {count} files": "拟合 {count} 个文件",
    "Current cut — native points, q converted to nm⁻¹ by the fitting workspace.": "当前切线——原始数据点，q 由拟合工作区换算为 nm⁻¹。",
    "A fitting / in-situ job is already running. Finish or cancel it first.": "已有拟合 / 原位任务在运行。请先等它完成或取消。",
    "Load a curve or select files first": "请先载入曲线或选择文件",
    "Starting the experimental single-RC specialist… Checking the known composition and input scope.":
        "正在启动实验性的单 RC 专用模型…正在检查已知组成和输入范围。",
    "Starting numerical physical fitting…": "正在开始数值物理拟合…",
    "Loading experimental General V5… First run includes loading and compilation.": "正在载入实验性的通用 V5…第一次运行包括载入和编译。",
    "Finished in {seconds} s · {failures} failed files. {quality}": "用时 {seconds} s 完成 · {failures} 个文件失败。{quality}",
    "{count} candidates saved. Review curve shape and residuals; observed-data scores include noise and are not probabilities.":
        "已保存 {count} 个候选。请检查曲线形状和残差；基于观测数据的得分包含噪声，不是概率。",
    "Settings saved. Existing in-situ recipes keep their captured settings.": "设置已保存。已有的原位配方保留它们记录时的设置。",
    "Cancelling… completed file results remain saved.": "正在取消…已完成文件的结果仍会保留。",
    "Saved settings v{version} for future frames.": "已为之后的帧保存设置 v{version}。",
    # -- release 0.1.0 (2026-10-13) ----------------------------------------------------------------
    "Trying start {n} of {total}": "正在尝试第 {n} / {total} 个初值",
    "Trying start {n} of {total}: {model}": "正在尝试第 {n} / {total} 个初值：{model}",
    "{line} — {evaluations} evaluations": "{line} — 已计算 {evaluations} 次",
    "{phase} — {evaluations} evaluations, best χ²ᵣ {chi2}": "{phase} — 已计算 {evaluations} 次，最佳 χ²ᵣ {chi2}",
    "Solving the scales": "正在求解比例",
    "Searching the ranges": "正在范围内搜索",
    "Refining": "正在精修",
    "Stopped before the search finished: no new solutions.": "已在搜索完成前停止：没有新的解。",
    "Fits 1–4 Sphere / Vertical cylinder populations given in Model, with the current v2 networks.":
        "用当前 v2 网络拟合模型中由你指定的 1–4 群球 / 竖直圆柱。",
    "For a Yoneda cut, enter the vacuum qz of the cut; unset means qz = 0 with a warning.":
        "Yoneda 切线请填入切线的真空 qz；不勾选时按 qz = 0 计算并提示。",
    "Add 1–4 Sphere / Vertical cylinder particles in Model. Their families are given by you; fit1d fits all populations together. Its v2 curve, errors and terms are kept separately from the manual model. Only the composition is used: Model values, ranges and fixed parameters are not passed to fit1d.":
        "在模型中添加 1–4 群球 / 竖直圆柱。形状由你给定，fit1d 将各群共同拟合。v2 曲线、误差及分量独立保存。只使用组分：模型中的参数值、范围和固定项不会传给 fit1d。",
    "fit1d finished: χ²/point {chi2}. Its original v2 curve and errors are in Results; Model is a starting point for manual refinement.":
        "fit1d 完成：χ²/点 {chi2}。结果页保留原 v2 曲线及误差；模型仅作为手动精修的初值。",
    "fit1d · χ²/point {chi2} · {points} points · {model}":
        "fit1d · χ²/点 {chi2} · {points} 个点 · {model}",
    "The original fit1d v2 curve is shown. Model is only a manual starting point; its physics and parameter widths differ.":
        "显示的是原 fit1d v2 曲线。模型仅作手动初值，其物理和分布宽度约定不同。",
    "fit1d residual: (I − model) / effective σ": "fit1d 残差：(I − 模型) / 有效 σ",
    "fit1d uses σ from the file with the selected systematic error floor.":
        "fit1d 使用文件中的 σ，并加入所选的系统误差下限。",
    "No σ in the file: fit1d assumes Poisson errors; the selected systematic error floor is added in quadrature.":
        "文件没有 σ：fit1d 假设泊松误差，再按平方和开根号加入所选的系统误差下限。",
    "state": "状态",
    "fit1d v2 model": "fit1d v2 模型",
    "manual starting model": "手动初始模型",
    "{quality} (previous fit1d result)": "{quality}（先前的 fit1d 结果）",
    "The plot shows the manual starting model. The saved fit1d result is stale: fit again.":
        "当前图为手动初始模型。保存的 fit1d 结果已过期，请重新拟合。",
    "Parameter warnings are in the State column; hover for ranges. All warnings are kept in the saved JSON.":
        "参数提示见状态列，悬停可看范围。全部提示保留在保存的 JSON 中。",
    "ambiguous": "有等价解",
    "weak": "弱约束",
    "at_bound": "触边界",
    "inactive": "无贡献",
    "derived": "派生量",
    # -- 1D Predict: the unit of q of each file (2026-10-22) -----------------------------------------
    "A file whose header states the unit of q is read in that unit, whatever is set here: Analyze's _fit_input.dat "
    "files state 1/A. This unit is for files that state none. Use current cut is converted by itself.":
        "文件头注明了 q 单位的文件按注明的单位读取，不管这里怎么设：分析写出的 _fit_input.dat 注明 1/A。"
        "这里的单位只用于没有注明单位的文件。“使用当前切线”自动换算。",
    "q in {unit}, as their header states: {names}": "q 按文件头注明的 {unit}：{names}",
    "q in {unit}, no unit in their header (Parameters…): {names}": "q 按 {unit}，文件头未注明单位（参数…）：{names}",
    "Not fitted, the unit of q cannot be read: {name} — {reason}": "不拟合，读不出 q 的单位：{name}——{reason}",
    "q in the unit a file's header states, else in {unit} (Parameters…).":
        "q 按文件头注明的单位读取；未注明的按 {unit}（参数…）。",
    "q read in {unit}: {origin}": "q 按 {unit} 读取：{origin}",
    "stated in the file": "文件中注明",
    "not stated in the file: the setting for files without one": "文件中未注明：用“文件头未注明时的 q 单位”的设置",
    "the current curve, sent in this unit": "当前曲线，按此单位传入",
    "cut from a detector frame as Analyze cuts it": "按分析的方式从探测器帧切出",
    "{name} states q in {unit} in its header: the setting is for files without one.":
        "{name} 的文件头注明 q 的单位是 {unit}：这个设置只用于没有注明单位的文件。",
    "{name} states q in {stated} in its header: read in {stated}, not in {saved} as saved before.":
        "{name} 的文件头注明 q 的单位是 {stated}：按 {stated} 读取，而不是之前保存的 {saved}。",
    "{count} curves: q in {unit}, as their header states": "{count} 条曲线：q 按文件头注明的 {unit}",
    "{count} curves: q in {unit}, no unit in their header (Single analysis ▸ Curve ▸ File)":
        "{count} 条曲线：q 按 {unit}，文件头未注明单位（单条分析 ▸ 曲线 ▸ 文件）",
    "{count} curves are not fitted, the unit of q cannot be read: {name} — {reason}":
        "{count} 条曲线不拟合，读不出 q 的单位：{name}——{reason}",
    "Line {line} changes the q unit ({first} → {later}). Split the blocks or convert all q values to one unit before importing.":
        "第 {line} 行的 q 单位发生变化（{first} → {later}）。请分段导入，或将全部 q 数值换算为同一单位后再导入。",
    "The header states q both in 1/A and in 1/nm; correct it to one unit.":
        "文件头同时注明了 q 的单位 1/A 和 1/nm；请改成只注明一种单位。",
    # -- Predict parameters (the proposal network) --------------------------------------------
    'Predict parameters':
        '预测参数',
    "GIMaP's network proposes the particles and their sizes from the curve; the proposals are weighted against the model (a posterior with 68 % intervals and the probability of each solution), and each solution is refined by least squares. Values fixed in Model are not kept: Refine afterwards keeps them.":
        'GIMaP 的网络从曲线给出颗粒及其尺寸的建议；这些建议按模型加权（得到带 68 % 区间的后验和每个解的概率），每个解再用最小二乘精修。模型中固定的值不保留：之后精修会保留它们。',
    'Particles':
        '颗粒',
    'The particles in Model':
        '模型中的颗粒',
    'Spheres and upright cylinders (1–2)':
        '球和竖直圆柱（1–2 种）',
    'Any particles (1–3)':
        '任意颗粒（1–3 种）',
    'The particles in Model: their families, with or without a paracrystal, in the order of their radii. A choice: the network proposes the compositions it finds most probable among these, and their posterior probabilities decide.':
        '模型中的颗粒：它们的形状、是否有次晶结构因子，按半径排序。选择一类：网络在其中给出它认为最可能的组成，由后验概率决定。',
    'Predict: the solutions':
        '预测：解的得出方式',
    'Refine each solution (least squares)':
        '逐个精修（最小二乘）',
    'Search from the samples':
        '从样本出发搜索',
    'Posterior samples only':
        '只用后验样本',
    "Refine each solution: least squares from the most probable sample of every mode (the default). Search from the samples: a search of the ranges whose first population is the network's samples, one per composition. Posterior samples only: no least squares.":
        '逐个精修：从每个模态最可能的样本出发做最小二乘（默认）。从样本出发搜索：在范围内搜索，初始种群为网络的样本，每个组成一次。只用后验样本：不做最小二乘。',
    "Predict parameters needs GIMaP's proposal network, which is missing in this installation ({name}).":
        '预测参数需要 GIMaP 的建议网络，此安装中缺少它（{name}）。',
    'Posterior of this solution (median [68 %]): {values}; probability {p}.':
        '这个解的后验（中位数 [68 %]）：{values}；概率 {p}。',
    'the curve says little about {name} (its 68 % interval spans most of the prior)':
        '曲线对 {name} 约束很少（其 68 % 区间覆盖了先验的大部分）',
    '{name} stopped at a bound of its range':
        '{name} 停在其范围的边界上',
    '{name} are strongly correlated':
        '{name} 强相关',
    'few effective samples: the intervals are rough':
        '有效样本很少：区间只是粗略的',
    'Loading the proposal network':
        '正在载入建议网络',
    "Weighting the network's samples and refining each solution":
        '正在为网络的样本加权并精修每个解',
    'Predict each frame (network + posterior)':
        '逐帧预测（网络 + 后验）',
    "Predict parameters on every frame with the particles of Single analysis' model; with the box below, of solutions about as probable the one closest to the previous frame; each frame then refined":
        '对每一帧用单曲线分析模型中的颗粒做预测参数；勾选下方选项时，在概率相近的解中取最接近上一帧的那个；每帧随后精修',
    "Predict each frame needs 1–3 particles in Single analysis' model.":
        '逐帧预测需要单曲线分析的模型中有 1–3 种颗粒。',
    "Predict parameters: GIMaP's proposal network and its posterior, refined by least squares (Complete composition: 1–3 components; Auto: the network chooses). Physical fit: the quick numerical fit of Find the particle shape. fit1d: a separate kit with its own physics; it needs the Complete composition (Sphere / Vertical cylinder).":
        '预测参数：GIMaP 的建议网络及其后验，再经最小二乘精修（完整组成：1–3 个组分；自动：由网络选择）。物理拟合：“寻找颗粒形状”所用的快速数值拟合。fit1d：一个有自己物理模型的独立工具包；它需要完整组成（球 / 竖直圆柱）。',
    'Physical fit: the width of the low-q term, 0.001–0.1 nm⁻¹ (unticked: fitted).':
        '物理拟合：低 q 项的宽度，0.001–0.1 nm⁻¹（不勾选：拟合得出）。',
    'Physical fit: 1–20; fit1d: 0.5–12 (unticked: fitted).':
        '物理拟合：1–20；fit1d：0.5–12（不勾选：拟合得出）。',
    'Physical fit':
        '物理拟合',
    "Check every candidate's fit; refine it in Fitting before reporting it.":
        '请检查每个候选的拟合；报告之前先在拟合页精修。',
    "Predict parameters gives each candidate's probability and the posterior intervals of its values; the physical fit and fit1d give starts to check. logRMSE and RMS/σ include the measurement noise. The method is chosen in Parameters… ▸ Fit method.":
        '预测参数给出每个候选的概率及其数值的后验区间；物理拟合和 fit1d 给出的是待检查的起点。logRMSE 和 RMS/σ 包含测量噪声。方法在“参数…› 拟合方法”中选择。',
    'Starting Predict parameters (network + posterior)…':
        '正在开始预测参数（网络 + 后验）…',
    "the posterior's sampling did not converge: the solutions are compared by χ² and their number of values (BIC)":
        "后验抽样没有收敛：各个解按 χ² 和数值个数（BIC）比较",
    ('refined with the particles inside the top layer, from a solution found with them on its surface: the '
     'intervals are least-squares errors, and the solutions are compared by χ² and their number of values (BIC)'):
        '按颗粒位于表层薄膜内重新精修，起点是按颗粒位于膜表面得到的解：区间来自最小二乘误差，各个解按 χ² 和数值'
        '个数（BIC）比较',
    'the least-squares fit stopped before it converged: its values may still move; refine it again':
        '最小二乘拟合在收敛之前停止：数值可能还会变化，请再精修一次',
    'Add a particle in Model, or use Predict parameters.':
        '在模型中添加一种颗粒，或者用预测参数。',
    "χ²ᵣ: Analyze's fit (Predict parameters), the mean squared σ-normalised residual over the points Analyze fitted (no degrees-of-freedom correction). Fit (Refine) gives χ²ᵣ here.":
        'χ²ᵣ：分析页的拟合（预测参数），即分析页所拟合各点上 σ 归一化残差平方的平均值（不做自由度修正）。在这里拟合（精修）给出 χ²ᵣ。',
    'Residuals: {formula}. Each point is weighted by 1/σ from the file.':
        '残差：{formula}。每个点按文件中 σ 的 1/σ 加权。',
    'No particle yet: add one above, or let Fit ▸ Predict parameters find them.':
        '还没有颗粒：在上面添加一个，或者让拟合 ▸ 预测参数来找。',
    'Add a particle family to the model. Not sure which? Fit ▸ Predict parameters finds the particles from the curve.':
        '向模型添加一种颗粒。不确定是哪种？拟合 ▸ 预测参数会从曲线找出颗粒。',
    'Predict each frame':
        '逐帧预测',
    "Predict parameters: GIMaP's proposal network and its posterior, each solution refined by least squares. Complete composition: 1–3 components, each with a paracrystal; Auto: the network chooses.":
        '预测参数：GIMaP 的建议网络及其后验，每个解再经最小二乘精修。完整组成：1–3 个组分，每个都带次晶；自动：由网络选择。',
    'The out-of-plane q of the horizontal cut: spheres are evaluated at the Born term of that q_z. Unticked: q_z = 0 (the effective interface).':
        '水平线切的面外 q：球在该 q_z 处取 Born 项。不勾选：q_z = 0（有效界面）。',
    "Predict parameters gives each candidate's probability and the posterior intervals of its values. logRMSE and RMS/σ include the measurement noise.":
        '预测参数给出每个候选的概率及其数值的后验区间。logRMSE 和 RMS/σ 包含测量噪声。',
    # Results ▸ Copy Methods Text (methods_copy.py)
    "No methods text yet: fit the curve first (Predict parameters, Refine or Search).":
        "还没有方法段落：请先拟合曲线（预测参数、精修或在范围内搜索）。",
    "Copied to the clipboard. Save Curve and Parameters… also writes it beside the table as <name>_methods.txt.":
        "已复制到剪贴板。保存曲线和参数（Save Curve and Parameters…）也会把它写在表格旁边，名为 <name>_methods.txt。",
    "Saved {name}, its record {record} and the methods text {methods}.": "已保存 {name}、它的记录 {record} 和方法段落 {methods}。",
    "Two paragraphs for a paper, from the last Refine or Search: how the curve was fitted (model, geometry, weighting, "
    "method, the values held) and what the fit gave, with 1σ errors, the values the curve does not determine and χ²ᵣ. "
    "No file names. Save Curve and Parameters… writes it beside the curve too.":
        "写论文用的两段文字，来自最近一次精修或搜索：曲线怎样拟合（模型、几何、权重、方法、固定的值），以及拟合得到什么"
        "（带 1σ 误差的值、曲线确定不了的值和 χ²ᵣ）。不含文件名。保存曲线和参数（Save Curve and Parameters…）也会把"
        "它写在曲线旁边。",
}

__all__ = ["FITTING_ZH"]
