"""Chinese for the Methods paragraph of a frame's record (``shared/methods_text.py``; Export ▸ Copy Methods Text)."""

METHODS_ZH = {
    # how the sentences and lists are joined
    "{a}, {b}": "{a}、{b}",
    "{a} {b}": "{a}{b}",
    # the measurement
    "Grazing-incidence wide-angle X-ray scattering (GIWAXS)": "掠入射广角 X 射线散射（GIWAXS）",
    "Grazing-incidence small-angle X-ray scattering (GISAXS)": "掠入射小角 X 射线散射（GISAXS）",
    "Transmission X-ray scattering": "透射 X 射线散射",
    "{technique} patterns were recorded on {detector} at a wavelength of {wavelength} Å ({energy} keV), {distance} mm "
    "from the sample, at an incidence angle of {incidence}°.":
        "{technique}图样用{detector}记录，波长 {wavelength} Å（{energy} keV），样品到探测器距离 {distance} mm，"
        "入射角 {incidence}°。",
    "{technique} patterns were recorded on {detector} at a wavelength of {wavelength} Å ({energy} keV), {distance} mm "
    "from the sample.":
        "{technique}图样用{detector}记录，波长 {wavelength} Å（{energy} keV），样品到探测器距离 {distance} mm。",
    "a {name} detector ({width} × {height} pixels of {pixel} µm)":
        "型号为 {name} 的探测器（{width} × {height} 像素，像素尺寸 {pixel} µm）",
    "an area detector ({width} × {height} pixels of {pixel} µm)":
        "面探测器（{width} × {height} 像素，像素尺寸 {pixel} µm）",
    "a {name} detector": "型号为 {name} 的探测器",
    "an {name} detector": "型号为 {name} 的探测器",
    "an {name} detector ({width} × {height} pixels of {pixel} µm)":
        "型号为 {name} 的探测器（{width} × {height} 像素，像素尺寸 {pixel} µm）",
    "an area detector": "面探测器",
    "The incidence angle was not known: 0° was assumed, so q_z, the exit angles and the Yoneda band are not to be "
    "used.": "入射角未知，按 0° 计算，因此 q_z、出射角和 Yoneda 带不可使用。",
    "The incidence angle was recorded as 0°, so q_z, the exit angles and the Yoneda band are not to be used.":
        "记录的入射角为 0°，因此 q_z、出射角和 Yoneda 带不可使用。",
    "The detector tilt of {tilt}° was included in the conversion to q.": "换算 q 时计入了 {tilt}° 的探测器倾斜。",
    "A sample roll of {roll}° about the beam was included in the conversion to q.":
        "换算 q 时计入了样品绕光束 {roll}° 的滚转。",
    "{frames} frames were summed (total exposure {seconds} s).": "{frames} 帧求和（总曝光 {seconds} s）。",
    "{frames} frames were summed.": "{frames} 帧求和。",
    "The exposure time was {seconds} s.": "曝光时间 {seconds} s。",
    # what was subtracted and divided
    "A dark frame was subtracted.": "扣除了暗场帧。",
    "A dark frame scaled by {scale} was subtracted.": "扣除了乘以 {scale} 的暗场帧。",
    "A background frame scaled by {scale} was subtracted.": "扣除了乘以 {scale} 的背景帧。",
    "A background frame scaled by the ratio of the two frames' {dose} ({scale}) was subtracted.":
        "扣除了背景帧，比例取两帧{dose}之比（{scale}）。",
    "A background frame scaled by the ratio of the two frames' {dose} times the ratio of the sample's to the "
    "background's transmission, T / T_B = {sample} / {background} ({scale}), was subtracted.":
        "扣除了背景帧，比例取两帧{dose}之比乘以样品与背景的透射率之比 T / T_B = {sample} / {background}（{scale}）。",
    "exposure times": "曝光时间",
    "monitor counts": "监视器计数",
    "exposure times and monitor rates": "曝光时间和监视器计数率",
    "The intensities were divided by a flat field.": "强度除以了平场。",
    # pixels left out
    "The reduction left out {items}.": "约化时排除了{items}。",
    "{n} hot pixels": "热像素 {n} 个",
    "{n} hot pixel": "热像素 {n} 个",
    "{n} dead pixels": "死像素 {n} 个",
    "{n} dead pixel": "死像素 {n} 个",
    "{n} pixels of defective detector lines": "探测器缺陷行列上的 {n} 个像素",
    "the gaps between the detector modules": "探测器模块之间的缝隙",
    "pixels outside {low} to {high} counts": "计数不在 {low} 到 {high} 之间的像素",
    "pixels below {low} counts": "计数低于 {low} 的像素",
    "pixels above {high} counts": "计数高于 {high} 的像素",
    "the regions of a user-defined mask": "用户掩膜中的区域",
    "the shadow of the beam stop, traced in the frame as the pixels darker than a threshold":
        "束流挡块的阴影（在帧中按低于阈值的像素勾出）",
    "Masked pixels were filled from their mirror image about q_y = 0.": "被掩膜的像素用其关于 q_y = 0 的镜像填充。",
    # intensity corrections
    "The intensities were corrected for {items}.": "强度做了{items}校正。",
    "the pixels' solid angle": "像素立体角",
    "the polarisation of the beam (horizontal fraction {fraction})": "光束偏振（水平偏振分数 {fraction}）",
    "absorption in a {thickness} nm film (attenuation length {length} µm)":
        "薄膜（{thickness} nm）内的吸收（衰减长度 {length} µm）",
    "absorption and refraction in the film (δ = {delta}, β = {beta})": "薄膜内的吸收和折射（δ = {delta}，β = {beta}）",
    "the Lorentz factor": "洛伦兹因子",
    "{items} corrections were not applied to the curves.": "曲线没有做{items}校正。",
    "{items} corrections were not applied to the curves; they would change the relative intensities over "
    "q = {low}–{high} Å⁻¹ by up to {percent} %.":
        "曲线没有做{items}校正；这些校正会使 q = {low}–{high} Å⁻¹ 范围内的相对强度最多改变 {percent} %。",
    "Solid-angle": "立体角",
    "polarisation": "偏振",
    "Polarisation": "偏振",
    "q_z was calculated inside the film, with a critical angle of {critical}°, for the refracted incident and exit "
    "beams.": "q_z 按薄膜内折射后的入射束和出射束计算，临界角 {critical}°。",
    "q_z was calculated in the vacuum approximation, without refraction in the film.":
        "q_z 按真空近似计算，未计入薄膜内的折射。",
    # reduction
    "The patterns were converted to q = (4π/λ) sin θ (2θ the scattering angle) and azimuthally averaged above the "
    "sample horizon into {bins} bins between {low} and {high} Å⁻¹.":
        "图样换算为 q = (4π/λ) sin θ（2θ 为散射角），在样品水平面以上按方位角平均到 {low} 与 {high} Å⁻¹ 之间的 "
        "{bins} 个区间。",
    "The patterns were converted to q = (4π/λ) sin θ (2θ the scattering angle) and azimuthally averaged over the "
    "full ring into {bins} bins between {low} and {high} Å⁻¹.":
        "图样换算为 q = (4π/λ) sin θ（2θ 为散射角），在整环上按方位角平均到 {low} 与 {high} Å⁻¹ 之间的 "
        "{bins} 个区间。",
    "Sectors were averaged in the same way: {items}.": "以同样方式平均的扇区：{items}。",
    "an out-of-plane sector (|χ| = {low}–{high}°)": "面外扇区（|χ| = {low}–{high}°）",
    "an in-plane sector (|χ| = {low}–{high}°)": "面内扇区（|χ| = {low}–{high}°）",
    "{n} further χ sectors": "另外 {n} 个 χ 扇区",
    "{n} further χ sector": "另外 {n} 个 χ 扇区",
    "A horizontal cut I(q_y) was taken at q_z = {low}–{high} Å⁻¹": "水平切线 I(q_y) 取在 q_z = {low}–{high} Å⁻¹",
    "A horizontal cut I(q_y) was taken through the Yoneda band at q_z = {low}–{high} Å⁻¹":
        "水平切线 I(q_y) 穿过 Yoneda 带，取在 q_z = {low}–{high} Å⁻¹",
    "a vertical cut I(q_z) at q_y = {low}–{high} Å⁻¹": "垂直切线 I(q_z) 取在 q_y = {low}–{high} Å⁻¹",
    "{horizontal} and {vertical}, each point the mean of the valid pixels across the band.":
        "{horizontal}，{vertical}；每个点是条带内有效像素的平均。",
    "{cut}, each point the mean of the valid pixels across the band.": "{cut}；每个点是条带内有效像素的平均。",
    "A vertical cut I(q_z) was taken at q_y = {low}–{high} Å⁻¹": "垂直切线 I(q_z) 取在 q_y = {low}–{high} Å⁻¹",
    # normalisation
    "The intensities were divided by {items}.": "强度除以了{items}。",
    "the exposure time": "曝光时间",
    "the incident-flux monitor ({key})": "入射通量监视器（{key}）",
    "the incident-flux monitor": "入射通量监视器",
    "the incident-flux monitor of the run log": "运行日志中的入射通量监视器",
    "the sample transmission ({value})": "样品透过率（{value}）",
    "the sample thickness ({value} mm)": "样品厚度（{value} mm）",
    "The intensities were put on an absolute scale with a calibrated standard and are given in {unit}.":
        "强度用经过标定的标准样品换算为绝对强度，单位 {unit}。",
    "The intensities were multiplied by an absolute-scale factor of {factor} and are given in {unit}.":
        "强度乘以绝对强度因子 {factor}，单位 {unit}。",
    "The intensities are given in {unit}.": "强度单位 {unit}。",
    # uncertainties and the software
    "The uncertainties are Poisson counting errors propagated to each point.": "不确定度是传播到每个点的泊松计数误差。",
    "The uncertainties are Poisson counting errors propagated to each point, including those of the subtracted frames "
    "and the scale factors.": "不确定度是传播到每个点的泊松计数误差，包括所扣除的帧和比例因子的误差。",
    "The uncertainties are the standard errors of the mean from the scatter of the pixels in each point.":
        "不确定度是由每个点内像素离散度得到的平均值标准误差。",
    "The uncertainties were propagated from the detector's σ frame.": "不确定度由探测器的 σ 帧传播得到。",
    "The data were reduced with {software} ({url}).": "数据用 {software}（{url}）约化。",
    # Export ▸ Copy Methods Text
    "Copy Methods Text": "复制方法段落",
    "Copy in English": "复制英文段落",
    "Copy in Chinese": "复制中文段落",
    "A paragraph for the Methods section of a paper, from this frame's record: the measurement, what was corrected "
    "and left out, how the curves were made, the uncertainties and the software. Only what the record holds is "
    "said; no file names. Export Curves writes it as <name>_methods.txt beside the curves.":
        "根据这一帧的记录生成论文方法部分的一段文字：测量、做了哪些校正、排除了什么、曲线如何得到、不确定度和软件。"
        "只写记录中有的内容，不写文件名。导出曲线（Export Curves）会把它写成曲线旁边的 <name>_methods.txt。",
    "Methods text copied in English": "已复制英文方法段落",
    "Methods text copied in Chinese": "已复制中文方法段落",
    "No methods text: this frame has no geometry yet.": "没有方法段落：这一帧还没有几何。",
    "Methods Text": "方法段落",
    "Copied to the clipboard. Export Curves also saves it beside the curves as {name}.":
        "已复制到剪贴板。导出曲线（Export Curves）也会把它保存在曲线旁边，名为 {name}。",
    # Fitting ▸ Results ▸ Copy Methods Text (``features/fitting/application/fit_methods.py``)
    "The curve ({points} points, |q| = {low}–{high} nm⁻¹) was fitted with {software} ({url}).":
        "曲线（{points} 个点，|q| = {low}–{high} nm⁻¹）用 {software}（{url}）拟合。",
    "The curve ({points} points, |q| = {low}–{high} nm⁻¹; {halves}) was fitted with {software} ({url}).":
        "曲线（{points} 个点，|q| = {low}–{high} nm⁻¹；{halves}）用 {software}（{url}）拟合。",
    "The vertical cut at q_y = {q_parallel} nm⁻¹ ({points} points, q_z = {low}–{high} nm⁻¹) was fitted with "
    "{software} ({url}).":
        "q_y = {q_parallel} nm⁻¹ 处的竖直切线（{points} 个点，q_z = {low}–{high} nm⁻¹）用 {software}（{url}）拟合。",
    "the mean of the cut's two halves": "切线两半的平均",
    "both halves of the cut on |q|": "切线的两半按 |q| 合在一起",
    "the q > 0 half of the cut": "切线 q > 0 的一半",
    "the q < 0 half of the cut": "切线 q < 0 的一半",
    "{n} points were left out by hand.": "手动去掉了 {n} 个点。",
    "One point was left out by hand.": "手动去掉了 1 个点。",
    "The intensity was modelled as {components}, plus {terms}.": "强度模型为{components}，另加{terms}。",
    "The intensity was modelled as {components}.": "强度模型为{components}。",
    "{family} with {sizes} (independent particles)": "{family}（{sizes}，粒子之间无干涉）",
    "{family} with {sizes} and {interference} in the {coupling}": "{family}（{sizes}），结构因子为{interference}，采用{coupling}",
    "spheres": "球形粒子",
    "randomly oriented cylinders": "随机取向的圆柱",
    "cylinders standing upright on the substrate": "竖立在基底上的圆柱",
    "core–shell spheres": "核壳球",
    "hemispheroidal islands on the substrate": "基底上的半椭球岛",
    "cylinders lying flat on the substrate in random in-plane directions": "平躺在基底上、面内方向随机的圆柱",
    "a Gaussian number distribution of radii": "按数目的高斯半径分布",
    "a log-normal number distribution of radii (R its median)": "按数目的对数正态半径分布（R 为中位数）",
    "a log-normal number distribution of radii (R its mean)": "按数目的对数正态半径分布（R 为平均值）",
    "a Schulz (Gamma) number distribution of radii": "按数目的 Schulz（Gamma）半径分布",
    "a Gaussian intensity-weighted distribution of radii": "按强度加权的高斯半径分布",
    "a tabulated Gaussian number distribution of radii": "按数目的高斯半径分布（查表）",
    "a one-dimensional paracrystal structure factor": "一维次晶",
    "a two-dimensional hexagonal paracrystal structure factor": "二维六方次晶",
    "a hard-sphere (Percus–Yevick) structure factor": "硬球（Percus–Yevick）",
    "local monodisperse approximation": "局域单分散近似（LMA）",
    "decoupling approximation": "解耦近似（DA）",
    "a constant background": "常数背景",
    "an empirical beam tail A/(1 + (|q|/w)^ν)": "经验性的光束尾 A/(1 + (|q|/w)^ν)",
    "the diffuse scattering of a rough interface": "粗糙界面的漫散射",
    "The particle terms were evaluated at q_z = 0 (effective-interface approximation).":
        "粒子项在 q_z = 0 处计算（有效界面近似）。",
    "The particle terms were evaluated at the q_z of the cut in the Born approximation (αi = {alpha_i}°, "
    "αf = {alpha_f}°, λ = {wavelength} nm).":
        "粒子项在切线的 q_z 处按玻恩近似计算（αi = {alpha_i}°，αf = {alpha_f}°，λ = {wavelength} nm）。",
    "The particle terms include the direct and the substrate-reflected exit beam (αi = {alpha_i}°, "
    "αf = {alpha_f}°, λ = {wavelength} nm, reflection coefficient |r| = {reflection}, arg r = {phase} rad).":
        "粒子项包含直接出射的光束和经基底反射的出射光束（αi = {alpha_i}°，αf = {alpha_f}°，λ = {wavelength} nm，"
        "反射系数 |r| = {reflection}，arg r = {phase} rad）。",
    "The particle terms were calculated in the four-term distorted-wave Born approximation (DWBA) on {substrate} "
    "(αi = {alpha_i}°, αf = {alpha_f}°, λ = {wavelength} nm).":
        "粒子项按{substrate}基底上的四项扭曲波玻恩近似（DWBA）计算（αi = {alpha_i}°，αf = {alpha_f}°，"
        "λ = {wavelength} nm）。",
    "The particle terms were calculated in the four-term distorted-wave Born approximation (DWBA) on {substrate} "
    "(αi = {alpha_i}°, αf at the substrate's critical angle, λ = {wavelength} nm).":
        "粒子项按{substrate}基底上的四项扭曲波玻恩近似（DWBA）计算（αi = {alpha_i}°，αf 取基底的临界角，"
        "λ = {wavelength} nm）。",
    "The vertical cut was calculated in the distorted-wave Born approximation on {substrate} (αi = {alpha_i}°, "
    "λ = {wavelength} nm).":
        "竖直切线按{substrate}上的扭曲波玻恩近似计算（αi = {alpha_i}°，λ = {wavelength} nm）。",
    "the substrate": "基底",
    "The particle terms were smeared with a Gaussian q resolution of σ_q = {sigma} nm⁻¹.":
        "粒子项用 σ_q = {sigma} nm⁻¹ 的高斯 q 分辨率展宽。",
    "The particle terms were smeared with the q resolution of each point given in the file.":
        "粒子项用文件中每个点给出的 q 分辨率展宽。",
    "χ² = Σ((I − M)/σ)², M the model and σ the point errors of the curve":
        "χ² = Σ((I − M)/σ)²（M 为模型，σ 为曲线各点的误差）",
    "χ² = Σ((I − M)/σ)², M the model and σ = √I (Poisson errors)": "χ² = Σ((I − M)/σ)²（M 为模型，σ = √I，泊松误差）",
    "χ² = Σ((I − M)/I)², M the model (relative errors)": "χ² = Σ((I − M)/I)²（M 为模型，相对误差）",
    "Σ(ln I − ln M)², M the model (the curve has no point errors)": "Σ(ln I − ln M)²（M 为模型；曲线没有逐点误差）",
    "The parameters were fitted by bounded least squares (trust-region reflective), minimising {objective}.":
        "参数用有界最小二乘（信赖域反射法）拟合，使{objective}最小。",
    "The parameters were fitted by a search of their ranges (differential evolution) followed by bounded least "
    "squares, minimising {objective}.":
        "参数先在取值范围内搜索（差分进化），再用有界最小二乘拟合，使{objective}最小。",
    "The uncertainties are 1σ errors from the covariance matrix of the fit, scaled by χ²ᵣ.":
        "不确定度是拟合的协方差矩阵（按 χ²ᵣ 缩放）给出的 1σ 误差。",
    "The uncertainties are 1σ errors from the covariance matrix of the fit, scaled by χ²ᵣ; for {name}, a χ² profile "
    "(the other parameters fitted again at each value) gives the limit.":
        "不确定度是拟合的协方差矩阵（按 χ²ᵣ 缩放）给出的 1σ 误差；{name} 的界限由 χ² 剖面给出（在每个取值处重新拟合"
        "其余参数）。",
    "The uncertainties are 1σ errors from the covariance matrix of the fit, scaled by the variance of the residuals "
    "ln I − ln M.":
        "不确定度是拟合的协方差矩阵（按残差 ln I − ln M 的方差缩放）给出的 1σ 误差。",
    "The uncertainties are 1σ errors from the covariance matrix of the fit, scaled by the variance of the residuals "
    "ln I − ln M; for {name}, a profile of that sum (the other parameters fitted again at each value) gives the limit.":
        "不确定度是拟合的协方差矩阵（按残差 ln I − ln M 的方差缩放）给出的 1σ 误差；{name} 的界限由这一残差平方和的剖面"
        "给出（在每个取值处重新拟合其余参数）。",
    "Held fixed: {items}.": "固定不拟合：{items}。",
    "Linked: {items}.": "关联：{items}。",
    "The fit gave {values} (χ²ᵣ = {chi2}, {points} points, {free} free parameters).":
        "拟合得到 {values}（χ²ᵣ = {chi2}，{points} 个点，{free} 个自由参数）。",
    "Population {n} ({family}): {values}.": "第 {n} 组粒子（{family}）：{values}。",
    "χ²ᵣ = {chi2} ({points} points, {free} free parameters).": "χ²ᵣ = {chi2}（{points} 个点，{free} 个自由参数）。",
    "The fit gave {values} (log RMSE = {rmse}, {points} points, {free} free parameters).":
        "拟合得到 {values}（log RMSE = {rmse}，{points} 个点，{free} 个自由参数）。",
    "log RMSE = {rmse} ({points} points, {free} free parameters).": "log RMSE = {rmse}（{points} 个点，{free} 个自由参数）。",
    "Every value of the particles was held fixed or linked ({quality}).": "粒子的所有值都固定或关联（{quality}）。",
    "χ²ᵣ = {chi2}, {points} points, {free} free parameters": "χ²ᵣ = {chi2}，{points} 个点，{free} 个自由参数",
    "log RMSE = {rmse}, {points} points, {free} free parameters": "log RMSE = {rmse}，{points} 个点，{free} 个自由参数",
    "Population {n} ({family}): every value held fixed or linked.": "第 {n} 组粒子（{family}）：所有值都固定或关联。",
    "{first} and {second}": "{first}，{second}",
    "{first}, {second}": "{first}，{second}",
    "{sizes} and a Gaussian number distribution of lengths": "{sizes}和按数目的高斯长度分布",
    "{name} = {value}{unit} (χ² profile: {low}–{high}{unit})": "{name} = {value}{unit}（χ² 剖面：{low}–{high}{unit}）",
    "{name} not determined by the curve": "{name} 未由曲线确定",
    "H not determined (R or H/R at an end of its range)": "H 未确定（R 或 H/R 停在取值范围的一端）",
    "L = {value} nm, beyond 2π/q_min = {limit} nm, where the curve shows the length only through its lowest points":
        "L = {value} nm，超出 2π/q_min = {limit} nm，曲线只靠最低 q 的几个点反映这个长度",
    "{name} not determined (at the {end} of its range, {value}{unit})": "{name} 未确定（停在取值范围的{end}，{value}{unit}）",
    "lower end": "下限",
    "upper end": "上限",
    "L not determined (the rods are longer than about 2π/q_min = {limit} nm)": "L 未确定（棒长于约 2π/q_min = {limit} nm）",
    "{name} not determined by the covariance; its χ² profile gives {name} > {low}{unit} (1σ, 84 % one-sided)":
        "{name} 未由协方差确定；其 χ² 剖面给出 {name} > {low}{unit}（1σ，单侧 84 %）",
    "{name} not determined by the covariance; its χ² profile gives {name} > {low}{unit} (1σ, 84 % one-sided) and "
    "> {strict}{unit} at 95 %":
        "{name} 未由协方差确定；其 χ² 剖面给出 {name} > {low}{unit}（1σ，单侧 84 %），单侧 95 % 时 > {strict}{unit}",
    "{name} not determined by the covariance; its χ² profile gives {name} < {high}{unit} (1σ, 84 % one-sided)":
        "{name} 未由协方差确定；其 χ² 剖面给出 {name} < {high}{unit}（1σ，单侧 84 %）",
    "{name} not determined by the covariance; its χ² profile gives {name} < {high}{unit} (1σ, 84 % one-sided) and "
    "< {strict}{unit} at 95 %":
        "{name} 未由协方差确定；其 χ² 剖面给出 {name} < {high}{unit}（1σ，单侧 84 %），单侧 95 % 时 < {strict}{unit}",
    "{name} not determined (its χ² profile stays within Δχ² = 1 over {low}–{high}{unit})":
        "{name} 未确定（其 χ² 剖面在 {low}–{high}{unit} 内都不超过 Δχ² = 1）",
}
