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
}
