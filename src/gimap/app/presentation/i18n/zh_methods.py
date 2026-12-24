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
    "The geometry was calibrated on {standard} ({rings} rings; ring-point RMS {rms} px): distance {distance} ± {sigma} mm, beam centre (x, y) = ({x}, {y}) px (1σ, {method}); the statistical uncertainty of the distance adds at most σ_D/D = {relative} % to the relative error of a d-spacing.":
        "几何由 {standard} 标定（{rings} 个环；环上点的 RMS 为 {rms} px）：距离 {distance} ± {sigma} mm，光束中心 (x, y) = ({x}, {y}) px（1σ，{method}）；距离的统计不确定度使 d 间距的相对误差至多增加 σ_D/D = {relative} %。",
    "The geometry was calibrated on {standard} ({rings} rings).": "几何由 {standard} 标定（{rings} 个环）。",
    "On the calibration image integrated with this geometry, the {lines} lines of the standard lie within {largest} % of their q (mean {mean} %). This bounds the error the calibration adds to absolute q values and d-spacings within the q range of those lines; the sample's position and the peak shape add to it.":
        "用这个几何积分标定图像，标准样的 {lines} 条谱线与其 q 的偏差在 {largest} % 以内（平均 {mean} %）。这限定了标定在这些谱线的 q 范围内给绝对 q 值和 d 间距带来的误差；样品位置和峰形会在此之上再增加误差。",
    "leaving out one ring at a time": "每次去掉一个环",
    "leaving out one ring at a time, and least squares": "每次去掉一个环，以及最小二乘",
    "The detector tilt was fitted with it and included in the conversion to q: rot1 = {rot1}°, rot2 = {rot2}° (pyFAI angles; 1σ).":
        "探测器倾斜与之一同拟合，并在换算 q 时计入：rot1 = {rot1}°，rot2 = {rot2}°（pyFAI 角度；1σ）。",
    "The X-ray energy was {source} and not fitted: at small angles the rings of a standard fix only the product of "
    "distance and wavelength.":
        "X 射线能量{source}，未经拟合：小角度下标样的衍射环只确定距离与波长的乘积。",
    "The X-ray energy was not fitted: at small angles the rings of a standard fix only the product of distance and "
    "wavelength.":
        "X 射线能量未经拟合：小角度下标样的衍射环只确定距离与波长的乘积。",
    "taken from the file header": "取自文件头",
    "taken from the companion NeXus file": "取自配套的 NeXus 文件",
    "entered by hand": "为手动输入",
    "taken from an imported calibration": "取自导入的标定",
    "taken from the geometry in use": "取自正在使用的几何",
    "A sample roll of {roll}° about the beam was included in the conversion to q.":
        "换算 q 时计入了样品绕光束 {roll}° 的滚转。",
    "The beam centre was set to (x, y) = ({x}, {y}) px for this analysis, instead of ({x0}, {y0}) px of the "
    "instrument geometry.":
        "这次分析把光束中心设为 (x, y) = ({x}, {y}) px，而不是仪器几何中的 ({x0}, {y0}) px。",
    "{frames} frames were summed (total exposure {seconds} s).": "{frames} 帧求和（总曝光 {seconds} s）。",
    "{frames} frames were summed.": "{frames} 帧求和。",
    "The frame was combined from {frames} frames taken with the detector at different positions (moved by {shifts} "
    "pixels in rows and columns), shifted onto the pixel grid of the first in whole pixels and weighted by their "
    "dose.":
        "该帧由探测器在不同位置拍摄的 {frames} 帧合并而成（探测器按行、列移动 {shifts} 像素）：各帧按整像素移到"
        "第一帧的像素网格上，并按剂量加权。",
    "The frame was combined from {frames} frames taken at {positions} detector positions (moved by {shifts} pixels in "
    "rows and columns), shifted onto the pixel grid of the first in whole pixels and weighted by their dose.":
        "该帧由在 {positions} 个探测器位置拍摄的 {frames} 帧合并而成（探测器按行、列移动 {shifts} 像素）：各帧按"
        "整像素移到第一帧的像素网格上，并按剂量加权。",
    "Pixels within {guard} px of a module gap or a bad pixel were left out of each frame before combining.":
        "合并前，各帧中距模块缝隙或坏像素 {guard} px 以内的像素已排除。",
    "The frame moved by ({rows}, {cols}) pixels was put on the dose of the first frame by the intensity of their "
    "overlap (×{factor}).":
        "移动了 ({rows}, {cols}) 像素的那一帧按两帧重叠区的强度换算到第一帧的剂量（×{factor}）。",
    "A frame at the position of the first was put on the dose of the first frame by the intensity of their overlap "
    "(×{factor}).":
        "与第一帧位置相同的一帧按两帧重叠区的强度换算到第一帧的剂量（×{factor}）。",
    "The frame was combined from {frames} frames taken at one detector position, weighted by their dose.":
        "这一帧由在同一探测器位置拍摄的 {frames} 帧按剂量加权合并而成。",
    "Intensities are counts at the dose of the first frame (exposure {seconds} s).":
        "强度为第一帧剂量下的计数（曝光 {seconds} s）。",
    "The uncertainties are the counting errors of the combined frames, propagated through the combination.":
        "不确定度为参与合并各帧的计数误差，经合并传递而来。",
    "The frame was combined from {frames} frames taken with the detector at different positions, shifted onto one "
    "pixel grid in whole pixels and weighted by their dose.":
        "该帧由探测器在不同位置拍摄的 {frames} 帧合并而成：各帧按整像素移到同一像素网格上，并按剂量加权。",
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
    "the pixels of a mask image": "掩膜图像中的像素",
    "the pixels at |q| = {low}–{high} Å⁻¹": "|q| = {low}–{high} Å⁻¹ 处的像素",
    "the pixels above {value} counts": "计数高于 {value} 的像素",
    "the pixels below {value} counts": "计数低于 {value} 的像素",
    "the pixels above {value} × the median": "高于中位数 {value} 倍的像素",
    "the pixels below {value} × the median": "低于中位数 {value} 倍的像素",
    "the pixels at or above the saturation level of {value} counts": "计数达到或超过饱和水平 {value} 的像素",
    "the pixels below zero": "低于零的像素",
    "{n} regions drawn on the detector": "在探测器上画出的 {n} 个区域",
    "one region drawn on the detector": "在探测器上画出的一个区域",
    "The user mask covered {pixels} pixels ({share} % of the detector).": "用户掩膜覆盖 {pixels} 个像素（探测器的 {share} %）。",
    "The mask traced in the frame covered {pixels} pixels ({share} % of the detector).":
        "在帧中勾出的掩膜覆盖 {pixels} 个像素（探测器的 {share} %）。",
    "the pixels the detector marked invalid in the frame": "探测器在帧中标为无效的像素",
    "the pixels within {guard} px of any of these": "这些像素周围 {guard} px 以内的像素",
    "the shadow of the beam stop, traced in the frame as the pixels darker than a threshold and any thin dark lines of "
    "its holder":
        "束流挡块的阴影（在帧中按低于阈值的像素以及其支架的细暗线勾出）",
    "a shadow at the edge of the detector, traced in the frame as a large dark region away from the beam in rings "
    "that are lit elsewhere":
        "探测器边缘的阴影（在帧中按远离束流、所在圆环其余部分有信号的大片暗区勾出）",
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
    "{items} corrections were not applied to the curves; they would change the relative intensities over "
    "q = {low}–{high} Å⁻¹ by up to a factor of {factor}.":
        "曲线没有做{items}校正；这些校正会使 q = {low}–{high} Å⁻¹ 范围内的相对强度最多改变到 {factor} 倍。",
    "Solid-angle": "立体角",
    "polarisation": "偏振",
    "Polarisation": "偏振",
    "q_z was calculated inside the film, with a critical angle of {critical}°, for the refracted incident and exit "
    "beams.": "q_z 按薄膜内折射后的入射束和出射束计算，临界角 {critical}°。",
    "q_z was calculated inside the film, with a critical angle of {critical}° {source}, for the refracted incident and "
    "exit beams.": "q_z 按薄膜内折射后的入射束和出射束计算，临界角 {critical}°（{source}）。",
    "q_z was calculated inside the film, with a critical angle of {critical}°, for the refracted exit beam: at αi = {incidence}° the incident wave is evanescent in the film (1/e intensity depth about {depth} nm) and adds no q_z.":
        "q_z 按薄膜内折射后的出射束计算，临界角 {critical}°：αi = {incidence}° 时入射波在薄膜中是倏逝波（强度 1/e 深度约 {depth} nm），不贡献 q_z。",
    "q_z was calculated inside the film, with a critical angle of {critical}° {source}, for the refracted exit beam: at αi = {incidence}° the incident wave is evanescent in the film (1/e intensity depth about {depth} nm) and adds no q_z.":
        "q_z 按薄膜内折射后的出射束计算，临界角 {critical}°（{source}）：αi = {incidence}° 时入射波在薄膜中是倏逝波（强度 1/e 深度约 {depth} nm），不贡献 q_z。",
    "computed from the composition {formula} at {density} g/cm³": "由组分 {formula}、密度 {density} g/cm³ 算出",
    "{source}, with the scattering factor f₁ of {elements} taken as the atomic number (within 3 % for these light "
    "elements)":
        "{source}，其中 {elements} 的散射因子 f₁ 取为原子序数（对这些轻元素误差在 3 % 以内）",
    "computed for a mixture of {first_percent} vol% {first} at {first_density} g/cm³ and {second_percent} vol% {second} at {second_density} g/cm³":
        "按 {first_percent} vol% 的 {first}（{first_density} g/cm³）与 {second_percent} vol% 的 {second}（{second_density} g/cm³）的混合物算出",
    "computed from the composition and density of the crystal (a film with pores or ligands has a smaller one)":
        "由晶体的组分和密度算出（有孔隙或配体的薄膜临界角更小）",
    "from the Yoneda band": "来自 Yoneda 峰",
    "from tabulated optical constants of the material": "来自材料的光学常数表",
    "(the program's starting value, not one determined for this film)": "程序的初始值，不是为这一薄膜确定的值",
    "q_z was calculated in the vacuum approximation, without a refraction correction.": "q_z 按真空近似计算，未做折射校正。",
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
    "{points} of the bins hold measured pixels; the others (behind the beam stop, in detector gaps or masked) are "
    "left out.":
        "其中 {points} 个区间含有测得的像素；其余区间（在束流挡块后、探测器缝隙中或被掩膜）不计入。",
    "Sectors were averaged in the same way: {items}.": "以同样方式平均的扇区：{items}。",
    "an out-of-plane sector (|χ| = {low}–{high}°)": "面外扇区（|χ| = {low}–{high}°）",
    "an in-plane sector (|χ| = {low}–{high}°)": "面内扇区（|χ| = {low}–{high}°）",
    "The pixels of a q box q∥ = {par} Å⁻¹, q_z = {z} Å⁻¹ were averaged in the same way along |q|, q_z and q∥.":
        "q 框 q∥ = {par} Å⁻¹、q_z = {z} Å⁻¹ 内的像素以同样的方式沿 |q|、q_z 和 q∥ 平均。",
    "{low} to {high}": "{low} 至 {high}",
    "a region |χ| = {low}–{high}°": "一个 |χ| = {low}–{high}° 的区域",
    "a region χ = {chi}°": "一个 χ = {chi}° 的区域",
    "a region |χ| = {low}–{high}° at q = {q_low}–{q_high} Å⁻¹": "一个 q = {q_low}–{q_high} Å⁻¹、|χ| = {low}–{high}° 的区域",
    "a region χ = {chi}° at q = {q_low}–{q_high} Å⁻¹": "一个 q = {q_low}–{q_high} Å⁻¹、χ = {chi}° 的区域",
    "A horizontal cut I(q_y) was taken at q_z = {low}–{high} Å⁻¹": "水平切线 I(q_y) 取在 q_z = {low}–{high} Å⁻¹",
    "A horizontal cut I(q_y) was taken through the Yoneda band at q_z = {low}–{high} Å⁻¹":
        "水平切线 I(q_y) 穿过 Yoneda 带，取在 q_z = {low}–{high} Å⁻¹",
    "A horizontal cut I(q_y) was taken at α_f = {alpha_low}–{alpha_high}° (vacuum q_z = {low}–{high} Å⁻¹), below the film's critical angle of {critical}° assumed for refraction":
        "水平切线 I(q_y) 取在 α_f = {alpha_low}–{alpha_high}°（真空 q_z = {low}–{high} Å⁻¹），低于为折射设定的薄膜临界角 {critical}°",
    "The film thickness d was obtained from {count} fringe maxima and minima along the vertical cut (α_f = {low}–{high}°): their positions k′_z = (2π/λ)(sin²α_f − sin²α_c)^½ were fitted linearly against their order, with period Δk′_z = 2π/d, at α_c = {critical}°.":
        "薄膜厚度 d 由垂直切线（α_f = {low}–{high}°）上 {count} 个条纹极大和极小得到：它们的位置 k′_z = (2π/λ)(sin²α_f − sin²α_c)^½ 对级次作线性拟合，周期 Δk′_z = 2π/d，α_c = {critical}°。",
    "The film thickness d was obtained from {count} fringe maxima and minima along the vertical cut (α_f = {low}–{high}°): their positions k′_z = (2π/λ)(sin²α_f − sin²α_c)^½ were fitted linearly against their order, with period Δk′_z = 2π/d, for α_c from 0 to {critical}°, since the film's critical angle was not known.":
        "薄膜厚度 d 由垂直切线（α_f = {low}–{high}°）上 {count} 个条纹极大和极小得到：它们的位置 k′_z = (2π/λ)(sin²α_f − sin²α_c)^½ 对级次作线性拟合，周期 Δk′_z = 2π/d；由于薄膜的临界角未知，α_c 取 0 至 {critical}°。",
    "The maxima of the horizontal cut at {ratios} × q₁ were indexed as {structure}, with q₁ fitted to all of them.":
        "水平切线上位于 {ratios} × q₁ 的极大被指标化为{structure}，q₁ 由它们全部拟合得到。",
    "No rod was found above q_z = {low} Å⁻¹ at the q_y of the horizontal cut's maximum. Its maxima were converted to |q| = (q_y² + q′_z²)^½, with q′_z = K_i + K_f of the cut's rows in the film, K_i = k(sin²α_i − sin²α_c)^½ and K_f = k(sin²α_f − sin²α_c)^½ (k = 2π/λ, α_c = {critical}°, K_f = 0 for α_f ≤ α_c), and those at {ratios} × Q₁ were indexed as rings of {structure}, with Q₁ fitted to all of them; its error joins the maxima's positions and the spread of q′_z over the rows.":
        "在水平切线极大的 q_y 处，q_z = {low} Å⁻¹ 以上没有发现棒。其极大被换算为 |q| = (q_y² + q′_z²)^½，其中 q′_z = K_i + K_f 取切线各行在薄膜内的值，K_i = k(sin²α_i − sin²α_c)^½，K_f = k(sin²α_f − sin²α_c)^½（k = 2π/λ，α_c = {critical}°，α_f ≤ α_c 时 K_f = 0），位于 {ratios} × Q₁ 的极大被指标化为{structure}的环，Q₁ 由它们全部拟合得到；其误差综合了极大的位置和 q′_z 在各行上的分布。",
    "No rod was found above q_z = {low} Å⁻¹ at the q_y of the horizontal cut's maximum. Its maxima were converted to |q| = (q_y² + q′_z²)^½ with q′_z = K_i = k(sin²α_i − sin²α_c)^½ (k = 2π/λ, α_c = {critical}°): the cut lies on the film's Yoneda band, whose maximum, at α_f = α_c where K_f = 0, makes them. Those at {ratios} × Q₁ were indexed as rings of {structure}, with Q₁ fitted to all of them; its error joins the maxima's positions and the spread of K_i + K_f over the cut's rows.":
        "在水平切线极大的 q_y 处，q_z = {low} Å⁻¹ 以上没有发现棒。其极大被换算为 |q| = (q_y² + q′_z²)^½，其中 q′_z = K_i = k(sin²α_i − sin²α_c)^½（k = 2π/λ，α_c = {critical}°）：切线位于薄膜的 Yoneda 带上，这些极大来自带的极大，即 α_f = α_c、K_f = 0 处。位于 {ratios} × Q₁ 的极大被指标化为{structure}的环，Q₁ 由它们全部拟合得到；其误差综合了极大的位置和 K_i + K_f 在切线各行上的分布。",
    "No rod was found above q_z = {low} Å⁻¹ at the q_y of the horizontal cut's maximum. The cut's maxima q_y,j were fitted with q_y,j² = Q₁² m_j/m₁ − q′_z², rings of radius Q₁(m_j/m₁)^½ crossed at one q′_z, weighted by the errors of their positions: those at {ratios} × Q₁ index as rings of {structure} with d{index} = 2π/Q₁, so that neither α_i nor α_c enters d{index}, whose error is that of the fit.":
        "在水平切线极大的 q_y 处，q_z = {low} Å⁻¹ 以上没有发现棒。其极大 q_y,j 按 q_y,j² = Q₁² m_j/m₁ − q′_z² 拟合，即半径为 Q₁(m_j/m₁)^½ 的环在同一个 q′_z 处被切到，权重取各极大位置的误差：位于 {ratios} × Q₁ 的极大可指标化为{structure}的环，d{index} = 2π/Q₁，因此 d{index} 与 α_i 和 α_c 都无关，其误差即拟合的误差。",
    "No rod was found above q_z = {low} Å⁻¹ at the q_y of the horizontal cut's maximum. Its maxima, converted to |q| = (q_y² + q′_z²)^½ with q′_z = K_i = k(sin²α_i − sin²α_c)^½ (k = 2π/λ), stand at {ratios} × Q₁ of rings of {structure} for α_c = {critical}°, the exit angle of the film's Yoneda band on which the cut lies (where K_f = 0); the spacing of the first ring changes by {shift} nm per 0.01° of α_c.":
        "在水平切线极大的 q_y 处，q_z = {low} Å⁻¹ 以上没有发现棒。其极大换算为 |q| = (q_y² + q′_z²)^½（q′_z = K_i = k(sin²α_i − sin²α_c)^½，k = 2π/λ）后，在 α_c = {critical}°（切线所在的薄膜 Yoneda 带的出射角，此处 K_f = 0）下位于{structure}的环的 {ratios} × Q₁ 处；α_c 每变 0.01°，第一个环的间距变化 {shift} nm。",
    "At the film's critical angle given for refraction, {set}°, they index no lattice.":
        "在为折射给出的薄膜临界角 {set}° 下，它们不能指标化为任何晶格。",
    "The maximum of the horizontal cut at q_y = {q} Å⁻¹ continues as a rod from q_z = {low} to {high} Å⁻¹, above the top of every ring through it (including the branch scattered from the wave reflected at the substrate), fitted row by row and on both sides with a Gaussian above a quadratic background: the structure is arranged in the plane of the film, and lengths were taken from q_y.":
        "水平切线上 q_y = {q} Å⁻¹ 处的极大作为棒从 q_z = {low} 延续到 {high} Å⁻¹，高于经过它的每一个环的顶端（包括由衬底反射波散射出的分支），在两侧逐行以二次背景上的高斯拟合：结构排列在薄膜平面内，长度由 q_y 得到。",
    "A horizontal cut I(q_y) was taken through the Yoneda band at α_f = {alpha_low}–{alpha_high}° (vacuum q_z = {low}–{high} Å⁻¹), below the film's critical angle of {critical}° assumed for refraction":
        "水平切线 I(q_y) 穿过 Yoneda 带，取在 α_f = {alpha_low}–{alpha_high}°（真空 q_z = {low}–{high} Å⁻¹），低于为折射设定的薄膜临界角 {critical}°",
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
    "Copied to the clipboard; Save As… writes it as a text file.": "已复制到剪贴板；“另存为…”可把它写成文本文件。",
    "Save As…": "另存为…",
    "Save the Methods text": "保存方法段落",
    "Text files (*.txt)": "文本文件 (*.txt)",
    "Saved as {name}.": "已保存为 {name}。",
    "Could not save {name}: {error}": "无法保存 {name}：{error}",
    # Fitting ▸ In-situ series ▸ Save ▸ Copy Methods Text (``features/fitting/application/series_methods.py``)
    "A total of {n} curves of the series ({points} points each, within |q| = {low}–{high} nm⁻¹) were fitted one after the "
    "other with {software} ({url}).":
        "用 {software}（{url}）依次拟合了序列中的 {n} 条曲线（每条 {points} 个点，在 |q| = {low}–{high} nm⁻¹ 以内）。",
    "A total of {n} curves of the series ({points} points each) were fitted one after the other with {software} ({url}).":
        "用 {software}（{url}）依次拟合了序列中的 {n} 条曲线（每条 {points} 个点）。",
    "One curve of the series ({points} points) was fitted with {software} ({url}).":
        "用 {software}（{url}）拟合了序列中的一条曲线（{points} 个点）。",
    "Each curve was calculated at the exit angle of its own cut (α_f = {span}°).":
        "每条曲线都在它自己那条切线的出射角下计算（α_f = {span}°）。",
    "Each fit started from the result of the frame before it, the first from the start values; after a failed or "
    "unconverged fit, from the start values again.":
        "每次拟合都从前一帧的结果开始，第一帧从初始值开始；某帧拟合失败或未收敛之后，下一帧重新从初始值开始。",
    "Every fit started from the same start values.": "每次拟合都从同一组初始值开始。",
    "Each fit started from the result of the frame before it, and from the start values at the first frame of each "
    "stage of the series and after a failed or unconverged fit.":
        "每次拟合都从前一帧的结果开始；序列中每个阶段的第一帧，以及某帧拟合失败或未收敛之后的一帧，从初始值开始。",
    "Each fit started from the result of the frame before it, the first from the start values; where that chain broke "
    "(a failed or unconverged fit, or a jump in χ²ᵣ), from the solution the software's network (Predict parameters) "
    "gave for the frame.":
        "每次拟合都从前一帧的结果开始，第一帧从初始值开始；这一链条中断处（拟合失败或未收敛，或 χ²ᵣ 突增），从软件的神经网络（“预测参数”）为该帧给出的解开始。",
    "Each fit started from the solution the software's network (Predict parameters) gave for its curve.":
        "每次拟合都从软件的神经网络（“预测参数”）为该曲线给出的解开始。",
    "Each fit started from the solution the software's network (Predict parameters) gave for its curve: of the "
    "solutions about as probable, the one closest to the fit of the frame before.":
        "每次拟合都从软件的神经网络（“预测参数”）为该曲线给出的解开始：在概率相近的几个解中，取最接近前一帧拟合结果的那个。",
    "A second pass then went backward through the series, each frame started from the result of the frame after it, "
    "and the better of the two fits of each frame was kept.":
        "随后沿序列反向再拟合一遍，每帧从后一帧的结果开始，每帧保留两次拟合中较好的一次。",
    "{sigma} for the curves with point errors, and {log} for those without":
        "（有逐点误差的曲线）{sigma}，（没有逐点误差的曲线）{log}",
    "The uncertainties are 1σ errors from the covariance matrix of each fit, scaled by χ²ᵣ (by the variance of "
    "ln I − ln M for the curves without point errors).":
        "不确定度是每次拟合的协方差矩阵（按 χ²ᵣ 缩放；没有逐点误差的曲线按 ln I − ln M 的方差缩放）给出的 1σ 误差。",
    "{ok} of the {n} fits converged; χ²ᵣ ranged from {low} to {high}.":
        "{n} 次拟合中有 {ok} 次收敛；χ²ᵣ 在 {low} 到 {high} 之间。",
    "{ok} of the {n} fits converged, with χ²ᵣ = {chi2}.": "{n} 次拟合中有 {ok} 次收敛，χ²ᵣ = {chi2}。",
    "{ok} of the {n} fits converged; the log RMSE ranged from {low} to {high}.":
        "{n} 次拟合中有 {ok} 次收敛；log RMSE 在 {low} 到 {high} 之间。",
    "{ok} of the {n} fits converged.": "{n} 次拟合中有 {ok} 次收敛。",
    "In frames {frames} χ²ᵣ is above {limit} or the residuals stay on one side along stretches of the curve: the "
    "model does not describe these curves within their uncertainties.":
        "第 {frames} 帧的 χ²ᵣ 大于 {limit}，或残差沿曲线的若干段一直在同一侧：模型在不确定度范围内描述不了这些曲线。",
    "In frame {frames} χ²ᵣ is above {limit} or the residuals stay on one side along stretches of the curve: the "
    "model does not describe this curve within its uncertainties.":
        "第 {frames} 帧的 χ²ᵣ 大于 {limit}，或残差沿曲线的若干段一直在同一侧：模型在不确定度范围内描述不了这条曲线。",
    "In frames {frames} a value is not determined by the curve or stops at an end of its range (marked in the "
    "table).":
        "第 {frames} 帧有数值不能由曲线确定，或停在其范围的一端（表中已标出）。",
    "In frame {frames} a value is not determined by the curve or stops at an end of its range (marked in the table).":
        "第 {frames} 帧有数值不能由曲线确定，或停在其范围的一端（表中已标出）。",
    "The fits of frames {frames} did not converge; their values are provisional.":
        "第 {frames} 帧的拟合没有收敛，它们的数值只是暂定的。",
    "The fit of frame {frames} did not converge; its values are provisional.":
        "第 {frames} 帧的拟合没有收敛，它的数值只是暂定的。",
    "Frames {frames} could not be fitted.": "第 {frames} 帧无法拟合。",
    "Frame {frames} could not be fitted.": "第 {frames} 帧无法拟合。",
    "Frames {frames} were not fitted: the run was stopped.": "第 {frames} 帧没有拟合：运行被停止了。",
    "Frame {frames} was not fitted: the run was stopped.": "第 {frames} 帧没有拟合：运行被停止了。",
    "Frames {frames} were not fitted: they were measured at another incidence angle.":
        "第 {frames} 帧没有拟合：它们是在另一个入射角下测的。",
    "Frame {frames} was not fitted: it was measured at another incidence angle.":
        "第 {frames} 帧没有拟合：它是在另一个入射角下测的。",
    "The values of every fitted frame, with their 1σ errors, are listed in the table of the series.":
        "每个已拟合帧的数值及其 1σ 误差列在序列的表格中。",
    "No methods text yet: fit the series first (Start).": "还没有方法段落：请先拟合序列（开始）。",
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
    "a diffuse term of the Debye–Bueche form (1 + q²ξ²)⁻²": "Debye–Bueche 形式 (1 + q²ξ²)⁻² 的漫散射项",
    "The particle terms were evaluated at q_z = 0 (effective-interface approximation).":
        "粒子项在 q_z = 0 处计算（有效界面近似）。",
    "The particle terms were evaluated at the q_z of the cut in the Born approximation (αi = {alpha_i}°, "
    "αf = {alpha_f}°, λ = {wavelength} nm).":
        "粒子项在切线的 q_z 处按玻恩近似计算（αi = {alpha_i}°，αf = {alpha_f}°，λ = {wavelength} nm）。",
    "The substrate and the reflection coefficient do not change the fitted curve: {reasons}.":
        "基底和反射系数不改变拟合曲线：{reasons}。",
    "For some particle terms the substrate does not change the curve: {reasons}.":
        "对部分粒子项，基底不改变曲线：{reasons}。",
    "the form factor of cylinders standing upright separates into a q_y and a q_z factor, so every scattering path has the same q_y dependence along a horizontal cut and changes only the scale":
        "竖直圆柱的形状因子分解为 q_y 因子和 q_z 因子的乘积，所以沿水平切线每条散射路径对 q_y 的依赖都相同，只改变强度标度",
    "randomly oriented cylinders are averaged over their orientations at one q_z for the whole cut, without the reflected paths":
        "随机取向圆柱在整条切线的同一个 q_z 上做取向平均，不含经基底反射的路径",
    "core–shell spheres are evaluated at q_z = 0, without the reflected paths":
        "核壳球在 q_z = 0 处计算，不含经基底反射的路径",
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
    ('The particles lie inside the top layer ({thickness} nm thick, δ = {delta}, β = {beta}) on {substrate}, their '
     'centres spread evenly through its depth. The particle terms were calculated in the distorted-wave Born '
     'approximation with the four waves of the field inside the layer and averaged over the depth of the centres '
     '(αi = {alpha_i}°, αf = {alpha_f}°, λ = {wavelength} nm).'):
        '颗粒位于 {substrate} 上的表层薄膜内（厚 {thickness} nm，δ = {delta}，β = {beta}），中心'
        '在膜的厚度方向上均匀分布。粒子项按扭曲波玻恩近似计算，用膜内场的四个波，并对中心的深度取平均（αi = {'
        'alpha_i}°，αf = {alpha_f}°，λ = {wavelength} nm）。',
    ('The particles lie inside the top layer ({thickness} nm thick, δ = {delta}, β = {beta}) on {substrate}, their '
     'centres at a depth of {depth} nm. The particle terms were calculated in the distorted-wave Born approximation '
     'with the four waves of the field inside the layer (αi = {alpha_i}°, αf = {alpha_f}°, λ = {wavelength} nm).'):
        '颗粒位于 {substrate} 上的表层薄膜内（厚 {thickness} nm，δ = {delta}，β = {beta}），中心'
        '都在 {depth} nm 深处。粒子项按扭曲波玻恩近似计算，用膜内场的四个波（αi = {alpha_i'
        '}°，αf = {alpha_f}°，λ = {wavelength} nm）。',
    ('In the decoupling approximation the particles interfere with those at their own depth only, as layers of '
     'ordered particles that add without interference.'):
        '在去耦近似中，颗粒只与同一深度的颗粒发生干涉，相当于一层层有序排列的颗粒，各层之间不相干叠加。',
    ('The particles lie inside a layer thicker than the beam reaches (δ = {delta}, β = {beta}), their centres '
     'spread through its depth. The particle terms were calculated in the distorted-wave Born approximation with '
     'the waves transmitted into the layer, averaged over the depth with their absorption (αi = {alpha_i}°, αf = '
     '{alpha_f}°, λ = {wavelength} nm).'):
        '颗粒位于一层比光束能到达的深度更厚的膜内（δ = {delta}，β = {beta}），中心在厚度方向上'
        '分布。粒子项按扭曲波玻恩近似计算，用透射进膜内的波，并按其吸收对深度取平均（αi = {alpha_i}°'
        '，αf = {alpha_f}°，λ = {wavelength} nm）。',
    ('The particles lie inside a layer thicker than the beam reaches (δ = {delta}, β = {beta}), their centres at '
     'a depth of {depth} nm. The particle terms were calculated in the distorted-wave Born approximation with '
     'the waves transmitted into the layer (αi = {alpha_i}°, αf = {alpha_f}°, λ = {wavelength} nm).'):
        '颗粒位于一层比光束能到达的深度更厚的膜内（δ = {delta}，β = {beta}），中心都在 {de'
        'pth} nm 深处。粒子项按扭曲波玻恩近似计算，用透射进膜内的波（αi = {alpha_i}°，αf '
        '= {alpha_f}°，λ = {wavelength} nm）。',
    'Sizes of population {number} that do not fit in the layer were left out ({share} % of its intensity at q = 0).':
        '第 {number} 种颗粒中装不进膜的尺寸已被略去（占其 q = 0 处强度的 {share} %）。',
    ('The network knows particles on a surface: its proposals were refined by least squares with the particles on '
     'the top surface of the same layers, without sampling the posterior, and the best solutions of every '
     'composition were then refined again by bounded least squares with the particles inside the layer, starting '
     'from their values.'):
        '神经网络只认识位于表面上的颗粒：它的初估先按颗粒位于同一组膜层的表面上做最小二乘精修（不做后验抽样），'
        '之后每种组成的最好解以其数值为起点，按颗粒位于膜内重新做有界最小二乘精修。',
    ('The solutions were compared by the Bayesian information criterion (BIC) of that refinement, with a model '
     'error of {floor} % of the intensity added to σ, and the uncertainties are 1σ errors from the covariance '
     'matrix of its least-squares fit, scaled by χ²ᵣ when it is above 1.'):
        '各个解按这次精修的贝叶斯信息准则（BIC）比较，σ 中加入了强度的 {floor} % 作为模型误差；不确定度是其最小二乘'
        '拟合的协方差矩阵给出的 1σ 误差（χ²ᵣ 大于 1 时按 χ²ᵣ 缩放）。',
    ('The uncertainties are 1σ errors from the covariance matrix of the least-squares fit inside the layer, '
     'scaled by χ²ᵣ when it is above 1.'):
        '不确定度是膜内最小二乘拟合的协方差矩阵给出的 1σ 误差（χ²ᵣ 大于 1 时按 χ²ᵣ 缩放）。',
    "The vertical cut was calculated in the distorted-wave Born approximation on {substrate} (αi = {alpha_i}°, "
    "λ = {wavelength} nm).":
        "竖直切线按{substrate}上的扭曲波玻恩近似计算（αi = {alpha_i}°，λ = {wavelength} nm）。",
    "the substrate": "基底",
    "The particle terms were smeared with a Gaussian q resolution of σ_q = {sigma} nm⁻¹.":
        "粒子项用 σ_q = {sigma} nm⁻¹ 的高斯 q 分辨率展宽。",
    "The particle terms were smeared with a Gaussian q resolution whose width was fitted (σ_q = {sigma} nm⁻¹).":
        "粒子项用高斯 q 分辨率展宽，其宽度由拟合得到（σ_q = {sigma} nm⁻¹）。",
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
    "These errors do not include the choice of model (shape, size distribution, structure factor).":
        "这些误差不包含模型选择（形状、尺寸分布、结构因子）带来的差别。",
    "D not determined (σnn/D at the upper end of its range: no neighbour order)":
        "D 未确定（σnn/D 停在范围上端：没有近邻有序）",
    "Held fixed: {items}.": "固定不拟合：{items}。",
    "Constraints between the values: {items}.": "数值之间的约束：{items}。",
    "the top surface of {substrate}": "{substrate}（颗粒在顶层表面上）",
    "δ and β of the layer are those of {name} at its bulk density, from the material table.":
        "膜层的 δ 和 β 取自材料表中{name}在体密度下的值。",
    "The fit gave {values} (χ²ᵣ = {chi2}, {points} points, {free} free parameters).":
        "拟合得到 {values}（χ²ᵣ = {chi2}，{points} 个点，{free} 个自由参数）。",
    "Population {n} ({family}): {values}.": "第 {n} 组粒子（{family}）：{values}。",
    "χ²ᵣ = {chi2} ({points} points, {free} free parameters).": "χ²ᵣ = {chi2}（{points} 个点，{free} 个自由参数）。",
    "With χ²ᵣ above {limit} the model does not describe the curve within its uncertainties: its values are not "
    "measurements and are given without uncertainties.":
        "χ²ᵣ 大于 {limit}：模型无法在不确定度范围内描述该曲线，其数值不是测量值，故不给出不确定度。",
    "The residuals stay on one side along stretches of the curve: the model misses it systematically.":
        "残差在曲线的一段段上持续偏向一侧：模型系统性地偏离曲线。",
    "Before quoting these values (not part of the paragraphs): {caution}": "引用这些数值之前（不属于上面的段落）：{caution}",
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
    # Fitting ▸ Copy Methods Text of a solution of Predict parameters (``features/fitting/application/predict_methods.py``)
    "A neural network (a conditional normalising flow) trained on simulated cuts proposed particle compositions (how "
    "many populations, of which shape, each with or without a one-dimensional paracrystal structure factor) and their "
    "starting values.":
        "一个在模拟切线上训练的神经网络（条件归一化流）给出了粒子组合（几组粒子、各是什么形状、每组带或不带一维次晶结构因子）"
        "及其初始值。",
    "A neural network (a conditional normalising flow) trained on simulated cuts proposed starting values for one "
    "population of {shape} (the particle shape given by the user), with and without a one-dimensional paracrystal "
    "structure factor.":
        "一个在模拟切线上训练的神经网络（条件归一化流）给出了一组{shape}（用户给定的粒子形状）带和不带一维次晶结构因子时的"
        "初始值。",
    "A neural network (a conditional normalising flow) trained on simulated cuts proposed starting values for this "
    "model (given by the user).":
        "一个在模拟切线上训练的神经网络（条件归一化流）给出了这个模型（用户给定）的初始值。",
    "No substrate was given: the reflection coefficient r was fitted.": "没有给定基底：反射系数 r 作为参数拟合。",
    "The reported values are those of the same fit with the posterior's smooth model error added to σ, as the fit "
    "with the curve's σ alone lay outside the posterior.":
        "给出的数值来自同一拟合在 σ 中加上后验的平滑模型误差后的结果，因为只用曲线自身 σ 的拟合落在后验之外。",
    "Each proposal was refined against the measured curve by bounded least squares (trust-region reflective), "
    "minimising {objective}; the network gave the starting points, not the values.":
        "每个初始值都用有界最小二乘（信赖域反射法）对实测曲线精修，使{objective}最小；网络只给出起点，不决定数值。",
    "χ² = Σ((I − M)/σ)², M the model and σ a relative error estimated from the scatter of ln I (the curve has no "
    "point errors)":
        "χ² = Σ((I − M)/σ)²（M 为模型，σ 为由 ln I 的离散估计的相对误差；曲线没有逐点误差）",
    "Around the best solutions the posterior of the parameters was sampled by importance sampling, and the solutions "
    "were compared by their evidence.":
        "在最好的几个解附近用重要性抽样对参数的后验抽样，并按证据（evidence）比较各个解。",
    "Around the solution the posterior of the parameters was sampled by importance sampling.":
        "在这个解附近用重要性抽样对参数的后验抽样。",
    "The values are the refined values; their intervals are the central 68 % of the posterior, extended to include "
    "the refined value.":
        "数值为精修值；区间为后验的中间 68 %，并扩展到包含精修值。",
    "The values are the refined values; their intervals are the central 68 % of the posterior, extended to include "
    "the refined value, and are approximate: the posterior had few effective samples.":
        "数值为精修值；区间为后验的中间 68 %，并扩展到包含精修值；后验的有效样本少，区间只是近似。",
    "The posterior sampling did not converge: the solutions were compared by the Bayesian information criterion "
    "(BIC), and the uncertainties are 1σ errors from the covariance matrix of the least-squares fit, scaled by χ²ᵣ "
    "when it is above 1.":
        "后验抽样没有收敛：各个解按贝叶斯信息准则（BIC）比较，不确定度是最小二乘拟合的协方差矩阵给出的 1σ 误差"
        "（χ²ᵣ 大于 1 时按 χ²ᵣ 缩放）。",
    "The posterior sampling did not converge: the uncertainties are 1σ errors from the covariance matrix of the "
    "least-squares fit, scaled by χ²ᵣ when it is above 1.":
        "后验抽样没有收敛：不确定度是最小二乘拟合的协方差矩阵给出的 1σ 误差（χ²ᵣ 大于 1 时按 χ²ᵣ 缩放）。",
    "These uncertainties do not include the choice of model (shape, size distribution, structure factor).":
        "这些不确定度不包含模型选择（形状、尺寸分布、结构因子）带来的差别。",
    "{name} = {value}{unit} (68 % interval {low}–{high}{unit})": "{name} = {value}{unit}（68 % 区间 {low}–{high}{unit}）",
    "{name} not determined (this fit {value}{unit}; a second search of the same model that fits about as well gives "
    "{other}{unit})": "{name} 未确定（本次拟合为 {value}{unit}；对同一模型的第二次搜索拟合得差不多好，给出 {other}{unit}）",
    "{name} not determined (this fit {value}{unit}; a second search of the same model that fits better gives "
    "{other}{unit})": "{name} 未确定（本次拟合为 {value}{unit}；对同一模型的第二次搜索拟合得更好，给出 {other}{unit}）",
    "{name} not determined (this fit {value}{unit}; the radius of these particles is not determined)":
        "{name} 未确定（本次拟合为 {value}{unit}；这些颗粒的半径未确定）",
    "{name} = {value}{unit} (within about {percent} %: 9 in 10 fits of simulated cuts like this)":
        "{name} = {value}{unit}（误差约在 {percent} % 以内：同类模拟切线的拟合 10 次中有 9 次在此范围内）",
    "{name} not determined (this fit {value}{unit}; the model does not describe this q_z·R)":
        "{name} 未确定（本次拟合为 {value}{unit}；该模型无法描述此 q_z·R）",
    "{name} not determined (this fit {value}{unit}; its interval is not calibrated at this q_z·R)":
        "{name} 未确定（本次拟合为 {value}{unit}；在此 q_z·R 下其区间未经校准）",
    "The composition of this solution was searched a second time from other network proposals: a radius or distance "
    "that a solution of that search with a BIC at most {limit} higher, or lower, places more than 25 % away and outside "
    "this solution's 95 % interval is reported as not determined.":
        "这个解的组成又从另一组网络候选值出发搜索了一次：若那次搜索中某个 BIC 至多高 {limit}（或更低）的解把某个半径或间距"
        "放在相差 25 % 以上、且在本解 95 % 区间之外的位置，这个值就报告为未确定。",
    "{name} not determined by the curve (its 68 % interval spans most of its range)":
        "{name} 未由曲线确定（其 68 % 区间覆盖了取值范围的大部分）",
    "2R = {value} nm (68 % interval {low}–{high} nm)": "2R = {value} nm（68 % 区间 {low}–{high} nm）",
    "Other models keep {weights} of the weight (this solution {weight}): the curve alone does not single out this "
    "model.":
        "其他模型分别占权重的 {weights}（这个解占 {weight}）：单凭这条曲线不能确定就是这个模型。",
    "Other solutions of the same model, with other values, keep {weights} of the weight (this one {weight}).":
        "同一模型取其他数值的解分别占权重的 {weights}（这个解占 {weight}）。",
    "This is not the most probable solution: that one has {weight} of the weight.":
        "这不是最可能的解：最可能的解占权重的 {weight}。",
    "Other models keep a comparable share of the weight: choose the model that agrees with what is known of the "
    "sample before quoting one set of values.":
        "其他模型占有相当的权重：先选出与样品已知情况相符的模型，再引用其中一组数值。",
    "Another solution of the same model, with other values, keeps a comparable share of the weight: compare the two "
    "before quoting one set of values.":
        "同一模型取其他数值的另一个解占有相当的权重：先比较这两个解，再引用其中一组数值。",
    # Fit Peaks in a Window ▸ Copy Methods Text (``features/analyze/application/window_methods.py``)
    "The curve averages |χ| = {low}–{high}° on both sides of the surface normal (χ = 0° along the normal).":
        "该曲线平均了表面法线两侧 |χ| = {low}–{high}° 的范围（χ = 0° 沿法线）。",
    "The curve averages χ = {chi}° on one side of the surface normal (χ = 0° along the normal).":
        "该曲线只平均了表面法线一侧 χ = {chi}° 的范围（χ = 0° 沿法线）。",
    "The peaks in q = {low}–{high} Å⁻¹ of the curve {curve} were fitted by {method} with {profiles} on a "
    "straight-line background.":
        "曲线 {curve} 在 q = {low}–{high} Å⁻¹ 内的峰用{profiles}加直线背景，以{method}拟合。",
    "The peaks in q_y = {low}–{high} Å⁻¹ of the curve {curve} were fitted by {method} with {profiles} "
    "on a straight-line background.":
        "曲线 {curve} 在 q_y = {low}–{high} Å⁻¹ 内的峰用{profiles}加直线背景，以{method}拟合。",
    "weighted least squares (weights 1/σ² of the points)": "加权最小二乘（权重为数据点的 1/σ²）",
    "unweighted least squares (the curve has no point uncertainties)": "非加权最小二乘（曲线没有数据点的不确定度）",
    "{n} pseudo-Voigt profiles sharing one mixing parameter η": " {n} 个共用一个混合参数 η 的赝 Voigt 峰形",
    "one pseudo-Voigt profile": "一个赝 Voigt 峰形",
    "{n} Gaussian profiles": " {n} 个高斯峰形",
    "one Gaussian profile": "一个高斯峰形",
    "{n} Lorentzian profiles": " {n} 个洛伦兹峰形",
    "one Lorentzian profile": "一个洛伦兹峰形",
    "An amorphous halo was fitted with them as a Gaussian at least {width} Å⁻¹ wide (FWHM), the "
    "background kept non-negative.":
        "非晶峰作为半高宽至少 {width} Å⁻¹ 的高斯峰一同拟合，背景限制为非负。",
    "An amorphous halo was fitted with them as a measured amorphous curve, scaled but not shifted, the "
    "background kept non-negative.":
        "非晶峰作为实测的非晶曲线一同拟合（只缩放、不平移），背景限制为非负。",
    "The apparent crystallinity Xc = C / (C + H) is the share of the integrated intensity inside the "
    "window that lies in the peaks (C) rather than in the halo (H): a one-dimensional area ratio, not "
    "corrected for preferred orientation, structure factors or Debye–Waller factors, that compares "
    "frames measured and cut alike.":
        "表观结晶度 Xc = C / (C + H) 是窗口内积分强度中属于各峰（C）而非非晶峰（H）的份额：它是一维的面积比，"
        "没有做择优取向、结构因子或德拜–沃勒因子的校正，用于比较以同样方式测量和切线的帧。",
    "No frame of the bare substrate was subtracted, so H also holds any scattering of an amorphous "
    "substrate.":
        "没有扣除裸衬底的帧，所以 H 也包含非晶衬底的散射。",
    "Xc was also determined in an out-of-plane and an in-plane sector with the peak and halo shapes of this "
    "fit held fixed.":
        "Xc 也在一个面外扇区和一个面内扇区中求得，峰和非晶峰的形状固定为这次拟合的结果。",
    "Apparent crystallite sizes (coherence lengths, microstrain broadening neglected) were estimated with the "
    "Scherrer equation L = 2πK/β, K = {k}, from the FWHM in q after subtracting an instrumental FWHM of "
    "{instrument} Å⁻¹ in quadrature.":
        "表观晶粒尺寸（相干长度，忽略微应变展宽）用 Scherrer 公式 L = 2πK/β（K = {k}）估算，β 是按平方差扣除 "
        "{instrument} Å⁻¹ 仪器半高宽后 q 方向的半高宽。",
    "Apparent crystallite sizes (coherence lengths, microstrain broadening neglected) were estimated "
    "with the Scherrer equation L = 2πK/β, K = {k}, from the FWHM in q after subtracting in quadrature "
    "the instrumental FWHM of {instrument} Å⁻¹ measured on the rings of a calibrant.":
        "表观晶粒尺寸（相干长度，忽略微应变展宽）用 Scherrer 公式 L = 2πK/β（K = {k}）估算，β 是按平方差扣除在标准样"
        "衍射环上测得的 {instrument} Å⁻¹ 仪器半高宽后 q 方向的半高宽。",
    "Crystallite sizes were estimated with the Scherrer equation L = 2πK/FWHM, K = {k}, without subtracting "
    "an instrumental width, so they are lower bounds.":
        "晶粒尺寸用 Scherrer 公式 L = 2πK/FWHM（K = {k}）估算，没有扣除仪器展宽，所以是下限。",
    "Crystallite sizes were estimated with the Scherrer equation L = 2πK/FWHM, K = {k}, without subtracting an "
    "instrumental width or the broadening by the beam footprint on the sample at grazing incidence, so they are "
    "lower bounds.":
        "晶粒尺寸用 Scherrer 公式 L = 2πK/FWHM（K = {k}）估算，没有扣除仪器展宽，也没有扣除掠入射时样品上光束足迹造成的展宽，所以是下限。",
    "Each peak was fitted as its own shape convolved with the beam footprint on the sample (lit length "
    "{lit} mm at αi = {incidence}°) and with an instrumental Gaussian of FWHM {instrument} Å⁻¹; the "
    "apparent crystallite size (coherence length, microstrain broadening neglected) is L = 2πK/w, "
    "K = {k}, with w the peak's own FWHM.":
        "每个峰按其本身峰形与样品上的光斑足迹（αi = {incidence}° 时被照亮长度 {lit} mm）以及半高宽 {instrument} Å⁻¹ "
        "的仪器高斯展宽的卷积拟合；表观晶粒尺寸（相干长度，忽略微应变展宽）为 L = 2πK/w（K = {k}），w 是峰本身的半高宽。",
    "Each peak was fitted as its own shape convolved with the beam footprint on the sample (lit "
    "length {lit} mm at αi = {incidence}°), and the crystallite size is L = 2πK/w, K = {k}, with "
    "w the peak's FWHM; the instrument's width was not included, so the sizes are lower bounds.":
        "每个峰按其本身峰形与样品上的光斑足迹（αi = {incidence}° 时被照亮长度 {lit} mm）的卷积拟合，"
        "晶粒尺寸为 L = 2πK/w（K = {k}），w 是峰的半高宽；没有计入仪器展宽，所以尺寸是下限。",
    "Lateral coherence lengths were estimated as L∥ = 2πK/β, K = {k}, from the FWHM in q_y after "
    "subtracting an instrumental FWHM of {instrument} Å⁻¹ in quadrature.":
        "面内相干长度按 L∥ = 2πK/β（K = {k}）估算，β 是按平方差扣除 {instrument} Å⁻¹ 仪器半高宽后 q_y 方向的半高宽。",
    "Lateral coherence lengths were estimated as L∥ = 2πK/FWHM(q_y), K = {k}, without subtracting "
    "an instrumental width, so they are lower bounds.":
        "面内相干长度按 L∥ = 2πK/FWHM(q_y)（K = {k}）估算，没有扣除仪器展宽，所以是下限。",
    "The same fit was made in each of the {n} frames in turn: each started from the last fit before it that kept "
    "every peak inside its limits (the first from the peaks set in the window), and was fitted again from the peaks "
    "set in the window when its fit did not, the better of the two kept.":
        "对 {n} 帧依次做同样的拟合：每帧从它之前最近一次所有峰都在其范围内的拟合开始（第一帧从窗口里设定的峰开始）；"
        "若这一帧的拟合不满足这一点，再从窗口里设定的峰重新拟合一次，保留两者中较好的那个。",
    "The same fit was made in each of the {n} frames: each started from the first fit that kept every peak inside "
    "its limits (until then from the peaks set in the window), and was fitted again from the peaks set in the window "
    "when its fit did not, the better of the two kept.":
        "对 {n} 帧分别做同样的拟合：每帧从第一次所有峰都在其范围内的拟合开始（在此之前从窗口里设定的峰开始）；"
        "若这一帧的拟合不满足这一点，再从窗口里设定的峰重新拟合一次，保留两者中较好的那个。",
    "The same fit was made in each of the {n} frames, each frame started from the peaks set in the window.":
        "对 {n} 帧分别做同样的拟合，每帧都从窗口里设定的峰开始。",
    "It failed in {failed} of them (named in the table).": "其中 {failed} 帧拟合失败（表中已注明）。",
    "It failed in one of them (named in the table).": "其中一帧拟合失败（表中已注明）。",
    "Frame n was placed at (n − 1) × {step} s, a constant interval entered for the run.":
        "第 n 帧的时间取 (n − 1) × {step} s，这是为这次运行输入的固定间隔。",
    "Each peak was assigned to the nearest powder reflection of {phases} within max(3σ(q₀), FWHM/2).":
        "每个峰指认为 {phases} 在 max(3σ(q₀), FWHM/2) 以内最近的粉末衍射。",
    "Each peak was assigned by |q| alone to the nearest powder reflection of {phases} within "
    "max(3σ(q₀), FWHM/2).":
        "每个峰只按 |q| 指认为 {phases} 在 max(3σ(q₀), FWHM/2) 以内最近的粉末衍射。",
    "The uncertainties are statistical, from the covariance of the fit scaled by max(1, χ²ᵣ); those of the peak "
    "positions also include, in quadrature, the largest shift of each peak with one edge of the window moved by 5 % "
    "of its width. Calibration uncertainties of the distance and the wavelength are not included.":
        "不确定度是统计误差，来自乘以 max(1, χ²ᵣ) 的拟合协方差；峰位的不确定度还以平方和方式计入窗口一条边移动其宽度的 5 % 时"
        "每个峰的最大移动量。不包括距离和波长标定的不确定度。",
    "The uncertainties are statistical, from the covariance of the fit scaled by the residual variance; those of the "
    "peak positions also include, in quadrature, the largest shift of each peak with one edge of the window moved by "
    "5 % of its width. Calibration uncertainties of the distance and the wavelength are not included.":
        "不确定度是统计误差，来自乘以残差方差的拟合协方差；峰位的不确定度还以平方和方式计入窗口一条边移动其宽度的 5 % 时"
        "每个峰的最大移动量。不包括距离和波长标定的不确定度。",
    "No methods text: fit the window first.": "还没有方法段落：请先拟合这个窗口。",
    # Pole Figure ▸ Crystal orientation (from phase) ▸ Copy Methods Text (``shared/orientation_methods.py``)
    "The crystal orientation of {phase} was fitted jointly to the azimuthal profiles of its {n} assigned rings "
    "(q = {qs} Å⁻¹), each integrated over ±max(0.75 FWHM, 2 bins) about its fitted peak with a local "
    "background from the radial intensity beside the ring.":
        "{phase} 的晶体取向由指认给它的 {n} 个衍射环（q = {qs} Å⁻¹）的方位角分布联合拟合得到；每个环在其拟合峰两侧 "
        "±max(0.75 FWHM, 2 个格点) 内积分，背景取自环旁的径向强度。",
    "The crystal orientation of {phase} was fitted to the azimuthal profile of its assigned ring (q = {qs} Å⁻¹), "
    "integrated over ±max(0.75 FWHM, 2 bins) about the fitted peak with a local background from the radial "
    "intensity beside the ring.":
        "{phase} 的晶体取向由指认给它的衍射环（q = {qs} Å⁻¹）的方位角分布拟合得到；该环在拟合峰两侧 "
        "±max(0.75 FWHM, 2 个格点) 内积分，背景取自环旁的径向强度。",
    "The ring at q = {q} Å⁻¹ was integrated over the band q = {low}–{high} Å⁻¹ chosen on I(q) instead.":
        "q = {q} Å⁻¹ 的环改为在 I(q) 上选定的 q = {low}–{high} Å⁻¹ 区间内积分。",
    "Where the background differed between sectors of the ring, it was taken to vary with χ.":
        "环的各扇区背景不同时，背景按随 χ 变化处理。",
    "Pole densities N(χ) = I(χ) sin|χ| were formed in 1° bins of χ, the polar angle of the plane normal "
    "from the surface normal{polarisation}, {exits}.":
        "极密度 N(χ) = I(χ) sin|χ| 按 1° 的 χ 格点求得（χ 是晶面法线与表面法线的夹角{polarisation}），{exits}。",
    "from every exit angle above the sample horizon": "用样品地平线以上所有出射角的数据",
    "The fit, and the Hermans factor of each ring, used the bins up to |χ| = {chi}°.":
        "拟合和每个环的 Hermans 因子只用了 |χ| ≤ {chi}° 的格点。",
    "For {phases} the fit, and the Hermans factor of each ring, used the bins up to |χ| = {chi}°.":
        "{phases}的拟合和每个环的 Hermans 因子只用了 |χ| ≤ {chi}° 的格点。",
    "from exit angles of at least {limit}° ({source})": "只用出射角至少 {limit}°（{source}）的数据",
    "from exit angles of at least {limit}°": "只用出射角至少 {limit}° 的数据",
    "twice the critical angle": "临界角的两倍",
    "twice the incidence angle": "入射角的两倍",
    "twice the critical angle of the least dense common films, 0.10° per Å of wavelength, as no critical angle was given":
        "常见薄膜中密度最低者临界角的两倍（每 Å 波长 0.10°），因为未给出临界角",
    "set by hand": "手动设定",
    ", after correction for polarisation": "，已做偏振校正",
    "The model includes the transmission of the exit wave through the film surface and the absorption along "
    "the refracted paths, with δ = {delta} and β = {beta} from the composition in the CIF at λ = {wavelength} "
    "Å ({depth}), and χ is the polar angle inside the film.":
        "模型包含出射波穿过薄膜表面的透射和沿折射路径的吸收，δ = {delta}、β = {beta} 由 CIF 中的组成在 "
        "λ = {wavelength} Å 下算出（{depth}），χ 是薄膜内的极角。",
    "The frame had been corrected for the refracted waves in the film (δ = {delta}, β = {beta}), and χ "
    "is the polar angle inside the film.":
        "这一帧已按薄膜内的折射波校正（δ = {delta}，β = {beta}），χ 是薄膜内的极角。",
    "thick-film limit": "厚膜极限",
    "film thickness {thickness} nm": "膜厚 {thickness} nm",
    "absorption depth fitted": "吸收深度为拟合参数",
    "The transmission of the film surface was not modelled, because the optical constants of the phase were "
    "not available.":
        "没有对薄膜表面的透射建模，因为缺少该物相的光学常数。",
    "The pole density was modelled as an isotropic part plus up to two fibre-textured populations, each a "
    "Gaussian mosaic distribution (FWHM {low}°–{high}°) of a plane normal (hkl), |h|, |k|, |l| ≤ {limit}, about "
    "the surface normal; every ring has its own scale, and the reflections in its window contribute with "
    "{weights}.":
        "极密度的模型是一个各向同性部分加上至多两个纤维织构组分，每个组分是晶面法线 (hkl)（|h|、|k|、|l| ≤ {limit}）"
        "绕表面法线的高斯镶嵌分布（半高宽 {low}°–{high}°）；每个环有自己的标度，窗口内各衍射的贡献按{weights}。",
    "weights |F|² from the CIF, each symmetry-equivalent reflection counted":
        "由 CIF 算出的 |F|² 加权，每个对称等价衍射都计入",
    "equal weights per allowed reflection (the CIF has no atom sites)": "每个允许衍射等权（CIF 中没有原子位置）",
    "fitted family weights (the ratios within each family from |F|²)": "拟合的晶面族权重（族内比例由 |F|² 给出）",
    "Candidate models were compared by the Bayesian information criterion BIC = χ² + k ln N, χ² from the "
    "statistical errors. An orientation is reported as determined when the best candidate is at least "
    "{delta} BIC units below the next; the reduced χ² of the joint fit and of every ring is at most {chi2}, "
    "with {floor} % of each bin's pole density before background subtraction added in quadrature to its "
    "error; the total share of each oriented axis exceeds three standard errors; and no width lies at a "
    "bound. For two widths about one axis, the split between them is given only when each share exceeds "
    "three standard errors.":
        "候选模型用贝叶斯信息准则 BIC = χ² + k ln N 比较，χ² 由统计误差算出。只有同时满足以下条件才报告取向已确定："
        "最优候选比次优低至少 {delta} 个 BIC 单位；联合拟合和每个环的约化 χ² 都不超过 {chi2}（每个格点的误差按平方和"
        "加入扣背景前极密度的 {floor} %）；每个取向轴的总份额超过三倍标准误差；没有宽度停在边界上。同一个轴上有两个宽度时，"
        "只有两者的份额都超过三倍标准误差才给出它们之间的分配。",
    "The Hermans factor of the crystals, f = Σₐ pₐ (3⟨cos²γ⟩ₐ − 1)/2, weights the alignment of each "
    "population's plane normal with the surface normal by its share pₐ (0: random, 1: perfect fibre "
    "alignment; the isotropic part contributes 0). The Hermans factor of each ring, f = (3⟨cos²χ⟩ − 1)/2 "
    "(−0.5 in the plane, 0 random, 1 along the surface normal), is evaluated over its measured χ bins.":
        "晶体的 Hermans 因子 f = Σₐ pₐ (3⟨cos²γ⟩ₐ − 1)/2 按份额 pₐ 对各组分晶面法线与表面法线的取向程度加权"
        "（0：随机，1：理想纤维取向；各向同性部分贡献为 0）。每个环的 Hermans 因子 f = (3⟨cos²χ⟩ − 1)/2"
        "（面内为 −0.5，随机为 0，沿表面法线为 1）只在其测到的 χ 格点上计算。",
    "The crystal orientation of {phase} was fitted to the azimuthal profile of its assigned ring (q = {qs} "
    "Å⁻¹), integrated over the band q = {low}–{high} Å⁻¹ chosen on I(q) with a local background from the "
    "radial intensity beside the ring.":
        "{phase} 的晶体取向由指认给它的衍射环（q = {qs} Å⁻¹）的方位角分布拟合得到；该环在 I(q) 上选定的 "
        "q = {low}–{high} Å⁻¹ 区间内积分，背景取自环旁的径向强度。",
    "The uncertainties are statistical (1σ), from the covariance of the joint fit scaled by max(1, χ²ᵣ); the "
    "background under each ring and the q windows are taken as exact, and the oriented share depends on them.":
        "不确定度是统计误差（1σ），来自乘以 max(1, χ²ᵣ) 的联合拟合协方差；各环下的背景和 q 窗口视为精确，"
        "取向份额依赖于它们。",
    "No methods text: fit the crystal orientation first.": "还没有方法段落：请先拟合晶体取向。",
    "Copy a Methods paragraph: how the frame was reduced and how the crystal orientations were fitted":
        "复制方法段落：这一帧的数据处理和晶体取向的拟合方法",
    "The {system} unit cell of {phase} was refined by weighted least squares (weights 1/σ² of the fitted "
    "peak centres) to the radial positions of {n} assigned peaks ({hkls}), q = 2π √(hᵀMh) for the "
    "reciprocal metric M of the cell{shift}.":
        "{phase} 的{system}晶胞由 {n} 个已指认峰（{hkls}）的径向位置经加权最小二乘精修得到（权重为拟合峰心的 "
        "1/σ²），q = 2π √(hᵀMh)，M 为晶胞的倒易度规{shift}。",
    "The {system} unit cell of {phase} was refined by weighted least squares (weights 1/σ² of the measured "
    "positions) to the positions of {n} assigned spots on the detector ({hkls}), q = 2π √(hᵀMh) for the "
    "reciprocal metric M of the cell{shift}.":
        "{phase} 的{system}晶胞由探测器上 {n} 个已指认衍射斑（{hkls}）的位置经加权最小二乘精修得到（权重为"
        "测量位置的 1/σ²），q = 2π √(hᵀMh)，M 为晶胞的倒易度规{shift}。",
    ", with an additive zero shift of q fitted with it": "，同时拟合一个加性的 q 零点偏移",
    "; there were too few peaks to fit an additive zero shift of q with it, so none was applied":
        "；峰太少，无法同时拟合加性的 q 零点偏移，因此未加偏移",
    "{n} peaks whose windows hold reflections of more than one family were left out, since texture changes "
    "the share of each family in an unresolved peak.":
        "窗口内含有不止一族反射的 {n} 个峰未参与精修：织构会改变未分辨峰中各族所占的份额。",
    "One peak whose window holds reflections of more than one family was left out, since texture "
    "changes the share of each family in an unresolved peak.":
        "窗口内含有不止一族反射的 1 个峰未参与精修：织构会改变未分辨峰中各族所占的份额。",
    "{n} further measured peaks could not be assigned to one reflection and were not used.":
        "另有 {n} 个测得的峰无法指认到单一反射，未被使用。",
    "One further measured peak could not be assigned to one reflection and was not used.":
        "另有 1 个测得的峰无法指认到单一反射，未被使用。",
    "The positions are those of the waves transmitted into a film of critical angle αc = {angle}° "
    "(refraction of the incident and exit beams, q∥ conserved).":
        "峰位取透射进临界角 αc = {angle}° 的薄膜中的波（计入入射束和出射束的折射，q∥ 不变）。",
    "The positions are kinematic q; refraction in the film was not included.":
        "峰位为运动学 q，未计入薄膜中的折射。",
    "To estimate the effect of refraction, the positions were measured again and the cell refitted "
    "with refraction in a film of αc = {angle}°{origin}.":
        "为估计折射的影响，按 αc = {angle}° 的薄膜折射{origin}重新测量峰位并重新拟合晶胞。",
    " (from the composition and density of the CIF)": "（αc 由 CIF 的成分和密度算得）",
    "Strains are given relative to the cell of the CIF ({cell}){errors}.":
        "应变相对于 CIF 的晶胞（{cell}）给出{errors}。",
    "The reflections were assigned with a cell edited from that of the CIF ({cell}); strains are given "
    "relative to the cell of the CIF ({reference}){errors}.":
        "反射用由 CIF 晶胞修改得到的晶胞（{cell}）指认；应变相对于 CIF 的晶胞（{reference}）给出{errors}。",
    "Strains are given relative to the cell entered ({cell}).": "应变相对于输入的晶胞（{cell}）给出。",
    ", whose uncertainties are included in those of the strains": "，其不确定度已计入应变的不确定度",
    "Directional strains in the plane and along the surface normal were fitted with the fibre axis ({axis}) of "
    "the pole figure held fixed, to the peak positions in the in-plane and out-of-plane sectors.":
        "面内和沿表面法线方向的应变由面内与面外扇区中的峰位拟合得到，极图给出的纤维轴（{axis}）保持固定。",
    "The uncertainties are statistical (1σ), from the covariance of the fit scaled by max(1, χ²ᵣ) and "
    "propagated to the cell lengths and the volume; refitting with each peak left out in turn gives the "
    "sensitivity to any single assignment. They do not include the uncertainty of the wavelength or of the "
    "sample–detector distance, which scale every length by nearly the same fraction.":
        "不确定度是统计误差（1σ），来自乘以 max(1, χ²ᵣ) 的拟合协方差，并传递到晶胞边长和体积；"
        "依次去掉每个峰重新拟合，给出结果对单个指认的敏感程度。不确定度不包括波长和样品–探测器距离的不确定度，"
        "它们使每个边长按几乎相同的比例变化。",
    "The spacing of the reflection at q = {q} Å⁻¹ was measured along its ring: the window q = {low}–{high} "
    "Å⁻¹ was fitted again in sectors of 10° of χ, the polar angle ψ of q from the surface normal, from −90° "
    "to 90°, with the peak shapes{halo} of the fit of the full ring and free centres, widths, areas and "
    "straight background.":
        "沿衍射环测量了 q = {q} Å⁻¹ 处反射的面间距：在 χ（q 与表面法线的夹角 ψ）从 −90° 到 90° 的每个 10° "
        "扇区中重新拟合 q = {low}–{high} Å⁻¹ 窗口，峰形{halo}取自整环的拟合，峰心、宽度、面积和直线背景自由。",
    " and the amorphous halo": "和非晶晕",
    "d(ψ) = d⊥ + (d∥ − d⊥) sin²ψ was fitted by weighted least squares to the spacing at each |χ|, the mean of "
    "the two sides of the beam where both were measured ({used} directions, sin²ψ = {low}–{high}); d⊥ is the "
    "spacing of planes parallel to the substrate, d∥ that of planes normal to it.":
        "用加权最小二乘把 d(ψ) = d⊥ + (d∥ − d⊥) sin²ψ 拟合到每个 |χ| 的面间距（两侧都测到时取光束两侧的平均值；"
        "{used} 个方向，sin²ψ = {low}–{high}）；d⊥ 是平行于基底的晶面的间距，d∥ 是垂直于基底的晶面的间距。",
    "Because the two sides of the beam differed beyond their errors, only the directions measured on both "
    "sides entered the line.":
        "由于光束两侧的差别超出误差，只有两侧都测到的方向参与直线拟合。",
    "q_z was corrected for refraction in a film of critical angle αc = {angle}°.":
        "q_z 已按临界角 αc = {angle}° 的薄膜折射校正。",
    "q_z was not corrected for refraction in the film.": "q_z 未做薄膜折射校正。",
    "The uncertainties are statistical (1σ), from the sector fits and the scatter about the line "
    "(covariance scaled by max(1, χ²ᵣ)); the distance and the wavelength cancel in (d∥ − d⊥)/d⊥, and "
    "the change for a vertical beam-centre error of 1 pixel was computed from the geometry.":
        "不确定度是统计误差（1σ），来自各扇区的拟合和数据点围绕直线的离散（协方差乘以 max(1, χ²ᵣ)）；"
        "距离和波长在 (d∥ − d⊥)/d⊥ 中相互抵消，竖直光束中心偏 1 像素引起的变化由几何算出。",
    "No methods text: no cell was refined for this phase.": "还没有方法段落：这个物相没有精修出晶胞。",
    "No methods text: d⊥ and d∥ were not determined.": "还没有方法段落：d⊥ 和 d∥ 未确定。",
    "Copy a Methods paragraph: how the frame was reduced and how the unit cell was refined":
        "复制方法段落：这一帧的数据处理和晶胞的精修方法",
    "Copy a Methods paragraph: how the frame was reduced, how the window was fitted and how d was measured "
    "along the ring":
        "复制方法段落：这一帧的数据处理、窗口的拟合和沿环测量 d 的方法",
    "The peaks in {axis} = {window} Å⁻¹ of a cut along {axis} through the q box q∥ = {par} Å⁻¹, q_z = {z} Å⁻¹ were "
    "fitted by {method} with {profiles} on a straight-line background; 2π/|{axis}| is the spacing of the reflecting "
    "planes measured along {axis}.":
        '沿 {axis} 穿过 q 框 q∥ = {par} Å⁻¹、q_z = {z} Å⁻¹ 的切线在 {axis} = {window} Å⁻¹ 内的峰用{profiles}加直线背景，以{method}拟合；2π/|{axis}| 是沿 {axis} 量得的反射晶面间距。',
    'Coherence lengths along {axis} were estimated as L = 2πK/β, K = {k}, from the FWHM along {axis} after subtracting an instrumental FWHM of {instrument} Å⁻¹ in quadrature.':
        '沿 {axis} 的相干长度按 L = 2πK/β（K = {k}）估算，β 为沿 {axis} 的半高宽按平方差扣除 {instrument} Å⁻¹ 的仪器半高宽后的值。',
    "Coherence lengths along {axis} were estimated as L = 2πK/FWHM, K = {k}, without subtracting an instrumental "
    "width or the broadening by the beam footprint, so they are lower bounds.":
        "沿 {axis} 的相干长度按 L = 2πK/FWHM（K = {k}）估算，没有扣除仪器展宽和光束足迹造成的展宽，所以是下限。",
    "No coherence lengths are given along {axis}: the cut runs up to {angle}° from |q|, across which the width of the "
    "arc of a ring is not a crystallite size.":
        "沿 {axis} 不给出相干长度：切线与 |q| 最多相差 {angle}°，横穿 |q| 时衍射环一段弧的宽度不是晶粒尺寸。",
    "The broadening by the beam footprint on the sample at grazing incidence was not removed, so the sizes are lower "
    "bounds.": "掠入射时样品上光束足迹造成的展宽没有扣除，所以尺寸是下限。",
    "Where a peak is the arc of a ring, its slope across the box widens it along {axis} by up to {percent} % of its "
    "FWHM, so these lengths are lower bounds.":
        "如果峰是衍射环的一段弧，环在框内的倾斜会使它沿 {axis} 再展宽最多为其 FWHM 的 {percent} %，所以这些长度是下限。",
    'At this incidence angle the substrate reflects about {weight} % of the beam in the film, so each reflection can also appear up to 2k_z,i = {shift} Å⁻¹ higher in q_z.':
        '在这个入射角下衬底反射薄膜中约 {weight} % 的光束，所以每个反射还可能出现在 q_z 高出最多 2k_z,i = {shift} Å⁻¹ 处。',
    "The sample–detector distance was taken from the file header and not checked against a calibration standard.":
        "样品到探测器的距离取自文件头，未用标样核对。",
    "The beam centre was taken from the file header and not checked against a calibration standard.":
        "光束中心取自文件头，未用标样核对。",
    "The sample–detector distance and the beam centre were taken from the file header and not checked against a "
    "calibration standard.": "样品到探测器的距离和光束中心取自文件头，未用标样核对。",
    "The sample–detector distance is a placeholder, not measured: the q values are not to be used.":
        "样品到探测器的距离是占位值，并非测得：q 值不能使用。",
    "The beam centre is a placeholder, not measured: the q values are not to be used.":
        "光束中心是占位值，并非测得：q 值不能使用。",
    "The sample–detector distance and the beam centre are placeholders, not measured: the q values are not to be "
    "used.": "样品到探测器的距离和光束中心都是占位值，并非测得：q 值不能使用。",
    "The sample–detector distance was entered by hand, not refined on a calibration standard in GIMaP.":
        "样品到探测器的距离为手动输入，未在 GIMaP 中用标样精修。",
    "The beam centre was entered by hand, not refined on a calibration standard in GIMaP.":
        "光束中心为手动输入，未在 GIMaP 中用标样精修。",
    "The wavelength was entered by hand.": "波长为手动输入。",
    "The wavelength was taken from the file header.": "波长取自文件头。",
    ("The sample–detector distance and the beam centre were entered by hand, not refined on a "
     "calibration standard in GIMaP."):
        "样品到探测器的距离和光束中心为手动输入，未在 GIMaP 中用标样精修。",
    "the specular reflection":
        "镜面反射",
    "the sample horizon":
        "样品的水平线（阴影边缘）",
    "The incidence angle was measured on the frame from {features} ({value}°).":
        "入射角由帧中的{features}测得（{value}°）。",
    "The incidence angle was measured on the frame from {features} ({value}°) and used in place of the nominal {nominal}°.":
        "入射角由帧中的{features}测得（{value}°），并取代了参考值 {nominal}°。",
    "The frame's own estimate from {features}, {value}°, agrees with it.":
        "帧本身由{features}给出的估计值 {value}° 与之相符。",
    "The frame's own estimate from {features}, {value}°, differs from it by more than three standard errors; q_z depends on which angle is right.":
        "帧本身由{features}给出的估计值 {value}° 与之相差超过三个标准误差；q_z 取决于哪个角度正确。",
    "For {phases} no candidate met these criteria, so its orientation is reported as not determined.":
        "{phases} 没有任何候选模型满足这些判据，因此其取向报告为未确定。",
    "For {phases} no candidate met these criteria, so their orientations are reported as not determined.":
        "{phases} 没有任何候选模型满足这些判据，因此它们的取向报告为未确定。",
    "The fit was repeated up to |χ| = {chis}°; an orientation is reported as found only when it is determined with the same planes there as well.":
        "拟合又在 |χ| 上限为 {chis}° 时各重复一次；只有在这些截止角下也以相同晶面确定时，取向才报告为已找到。",
    "silver behenate (AgBH)": "山嵛酸银（AgBH）",
    "lanthanum hexaboride (LaB6)": "六硼化镧（LaB6）",
    "cerium dioxide (CeO2)": "二氧化铈（CeO2）",
    "LaB6 + CeO2 mixture": "LaB6 + CeO2 混合物",
    "silicon (Si)": "硅（Si）",
    "gold (Au)": "金（Au）",
    "corundum (Al2O3)": "刚玉（Al2O3）",
    "chromium oxide (Cr2O3)": "氧化铬（Cr2O3）",
    "In each frame the window was the one above scaled by q_k/q_1, with q_1 the position of the peak in the first frame it was fitted well in and q_k its position in the last earlier frame in which it stayed inside its limits, had an area of at least 3 times its error, moved by at most 25 % and changed its FWHM at most 2.5-fold; the window moved from {first} to {last} Å⁻¹.":
        "每一帧的窗口是上述窗口乘以 q_k/q_1，其中 q_1 是峰在第一个拟合良好的帧中的位置，q_k 是此前最后一个满足以下条件的帧中的峰位：峰在限制以内、面积至少为误差的 3 倍、移动不超过 25 %、半高宽变化不超过 2.5 倍；窗口从 {first} 移到 {last} Å⁻¹。",
    "2π/q_y of a broad peak is given as an in-plane length scale: it is not corrected for the form factor of the particles, which, falling with q_y, moves so broad a peak to lower q_y, so it is typically larger than their mean centre distance.":
        "宽峰的 2π/q_y 作为面内长度尺度给出：它没有对颗粒的形状因子作校正；形状因子随 q_y 下降，把这么宽的峰推向低 q_y，所以它通常大于颗粒的平均中心间距。",
}
