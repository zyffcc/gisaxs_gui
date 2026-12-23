"""Chinese interface text of the answer at a glance at the top of the Results tab, and of its Details."""

GLANCE_ZH = {
    "R not determined (this fit {radius} nm; {about})": "R 未确定（此拟合 {radius} nm；{about}）",
    "not determined (this fit {radius} nm; {about})": "未确定（此拟合 {radius} nm；{about}）",
    "other fits of this model give {values} nm": "此模型的其他拟合解给出 {values} nm",
    "not determined: it needs {name}, which is not determined": "未确定：它需要 {name}，而 {name} 未确定",
    "see the length scale 2π/q* = {d} nm above: not necessarily the spacing": "见上面的特征长度 2π/q* = {d} nm：它不一定是颗粒间距",
    "This fit gives D = {value} nm, for the radius it assumed.": "此拟合给出 D = {value} nm，只对它假设的半径成立。",
    "(S): with a structure factor — the distance D between neighbours is fitted with the particles.":
        "(S)：含结构因子——相邻颗粒之间的距离 D 与颗粒一起拟合。",
    "(S, with a distance D between neighbours)": "（S，含相邻颗粒间距 D）",
    "A 68 % interval in Fit details is of this model only: fits with another particle shape or composition put this "
    "radius elsewhere.": "拟合详情中的 68 % 区间只对这个模型成立：换一种颗粒形状或组成的拟合会把这个半径放在别处。",
    # The bar above the image: the calibration file (its SHA-256 in the tooltip).
    "Saved geometry · {file} at load": "载入时的几何 · {file}",
    # Results tab: the sections under Details.
    "Where the inputs came from, the cut, every ring in words, the checks with the q map, the geometry and the full "
    "text of the report": "输入的来源、切线、各衍射环的文字说明、检查项与 q 图、几何以及报告全文",
    "Points fitted": "参与拟合的点",
    # The outcome line and To check.
    "done · {n} to check": "已完成 · {n} 处待查看",
    "done": "已完成",
    "To check ({n})": "待查看（{n}）",
    "Under each point: what to do next.": "每一项下面写着下一步该做什么。",
    "Next: {hint}": "下一步：{hint}",
    # GISAXS rows.
    "{d} nm (peak)": "{d} nm（峰）",
    "{d} nm (shoulder)": "{d} nm（肩峰）",
    "{d} nm (broad peak)": "{d} nm（宽峰）",
    "{d} nm at the cut's maximum: not the ring spacing": "切线极大处 {d} nm：不是环的间距",
    "At |qy| = {q} Å⁻¹: the strongest maximum of the cut. The ordered structure (next row) gives d and the lattice length from all its reflections.":
        "位于 |qy| = {q} Å⁻¹：切线最强的极大。有序结构（下一行）由它的全部反射给出 d 和晶格长度。",
    "At |qy| = {q} Å⁻¹: the strongest maximum of the cut, which for rings is not a spacing. The rings (row above) give d and the lattice length from 2π/|q| of all their reflections.":
        "位于 |qy| = {q} Å⁻¹：切线上最强的极大，对环来说它不是间距。环（上一行）由其全部反射的 2π/|q| 给出 d 和晶格长度。",
    "At |qy| = {q} Å⁻¹. A length the curve shows (2π/q* of its side maximum or shoulder): not necessarily the "
    "particle spacing.": "位于 |qy| = {q} Å⁻¹。这是曲线显示的长度（侧峰或肩峰的 2π/q*），不一定是颗粒间距。",
    "No side maximum or change of slope away from qy = 0": "qy = 0 之外既没有侧峰，也没有斜率变化",
    "Not fitted here: Refine in Fitting fits a model you choose": "这里没有拟合：用“在拟合中精修”按你选的模型拟合",
    "Fit quality χ²ᵣ": "拟合质量 χ²ᵣ",
    "{percent} % of the intensity": "占强度 {percent} %",
    "share of the intensity": "强度占比",
    "not determined (this fit {value})": "未确定（此拟合 {value}）",
    "minor: {percent} % of the intensity": "次要：占强度 {percent} %",
    "— {family}: negligible ({percent} % of the intensity)": "— {family}：可忽略（占强度 {percent} %）",
    "— {family}: not used (Scale 0)": "— {family}：未使用（标度为 0）",
    "{name} not determined": "{name} 未确定",
    "not determined (this fit {value} nm; others of this model {values} nm)":
        "未确定（此拟合 {value} nm；同一模型的其他拟合 {values} nm）",
    "not determined (this fit {value} nm)": "未确定（此拟合 {value} nm）",
    "tentative: the size of a population is not determined": "暂定：有一个颗粒群的尺寸未确定",
    "A composition with a population whose size the curve does not determine is one description of the curve, not a "
    "finding about the sample. Refine the model you expect in Fitting.":
        "含有尺寸未被曲线确定的颗粒群时，这个组成只是对曲线的一种描述，不是关于样品的结论。请在 Fitting 中精修你预期的模型。",
    "Several solutions fit this curve about equally well: another computer, or a slightly different angle or cut, may "
    "put a different one first.": "有几个解对这条曲线拟合得差不多好：换一台电脑，或入射角、切线稍有不同，排在最前的解都可能不同。",
    "{name} of its population not determined": "所属颗粒群的 {name} 未确定",
    "σnn/D at its upper bound: the curve shows no neighbour order": "σnn/D 停在上限：曲线上看不出近邻有序",
    "a second search of the same model gives {value} nm": "对同一模型的第二次搜索给出 {value} nm",
    "tentative: spheres of a similar radius may describe this cut as well": "暂定：半径相近的球也可能同样描述这条切线",
    "At this size (q_z·R above 2) the cut of upright cylinders and that of spheres of a similar radius look alike: the "
    "cut does not tell the shape. Refine both shapes in Fitting and compare.":
        "在这个尺寸下（q_z·R 大于 2），竖直圆柱和半径相近的球给出的切线很相像：切线分不出形状。请在 Fitting 中分别精修两种形状并比较。",
    "may stand for spheres of a similar radius": "也可能是半径相近的球",
    "{chi} — other models or values fit as well": "{chi} — 其他模型或数值也拟合得一样好",
    # GIWAXS rows.
    "{n} found": "找到 {n} 个",
    "{k} flagged in the table": "表中 {k} 个有标记",
    "None found": "未找到",
    "{m} of {n} peaks indexed ({phases})": "{n} 个峰中 {m} 个已指标化（{phases}）",
    "{k} ambiguous": "{k} 个有歧义",
    "None given: add candidate phases in Phases to index the peaks": "未给出：在“物相”中添加候选物相以指标化各峰",
    "Ring {q} Å⁻¹": "衍射环 {q} Å⁻¹",
    "f not determined: {percent} % of the χ range measured": "f 未确定：只测到 {percent} % 的 χ 范围",
    "No ring above the background": "没有高出背景的环",
    "no ring above the background": "没有高出背景的环",
    "Background beside the ring above it": "环旁的背景高于环",
    "background beside the ring above it": "环旁的背景高于环",
    "f not determined": "f 未确定",
    "{percent} % of the ring oriented": "此环取向部分 {percent} %",
    "orientation FWHM {value}°": "取向分布 FWHM {value}°",
    "{percent} % of the ring with these planes parallel to the substrate": "此环 {percent} % 这组晶面平行于基底",
    "{percent} % of the ring with these planes perpendicular to the substrate": "此环 {percent} % 这组晶面垂直于基底",
    "{percent} % of the ring with these planes tilted {angle}° from the substrate": "此环 {percent} % 这组晶面与基底成 {angle}°",
    "pole fit not determined": "极图拟合未确定",
    "Orientation of {phase}": "{phase} 的取向",
    "the fit misses most at |χ| = {chi}°, near the horizon: set Fit up to χ to about {limit}° in Pole Figure with "
    "Crystal orientation (from phase), and fit again":
        "拟合在 |χ| = {chi}° 处偏差最大，靠近地平线：在“极图”中选“晶体取向（依据物相）”，把“拟合到 χ”设为约 {limit}° 后重新拟合",
    "the fit misses most at χ = {chi}° ({sigma}σ): look at the pole figure there (Pole Figure)":
        "拟合在 χ = {chi}° 处偏差最大（{sigma}σ）：请在“极图”中查看该处",
    "{plane} FWHM {width}° · {share} %": "{plane} 半高宽 {width}° · {share} %",
    "isotropic material only": "只有各向同性晶粒",
    "Values of the preferred candidate, for diagnosis only: {values}": "首选候选模型的数值，仅供诊断：{values}",
    # Fitting ▸ Results: the terms that are not the particles, folded under the values.
    "Background and resolution ({n})": "背景与分辨率（{n}）",
    "Background, beam tail, diffuse scattering and resolution: the terms of the curve that are not the particles":
        "背景、光束拖尾、漫散射和分辨率：曲线中不属于颗粒的各项",
    "The {cap} most prominent of {candidates} candidate peaks were fitted; {kept} of them gave a peak and are in the "
    "table (many candidates merge or fail when fitted). The other candidates are not in the table, the phases or the "
    "rings.":
        "拟合了 {candidates} 个候选峰中最突出的 {cap} 个，其中 {kept} 个给出了峰，列在表格中（许多候选峰在拟合时会合并或失败）。"
        "其余的候选峰不在表格、物相和环中。",
    "Fit the {n} Most Prominent": "拟合最突出的 {n} 个",
    "Runs the automatic analysis again on this frame, fitting up to {n} peaks (slower).":
        "在这一帧上重新运行自动分析，最多拟合 {n} 个峰（较慢）。",
    "{low}–{high} nm over the probable models": "在各可能模型中为 {low}–{high} nm",
    "R of the population that accounts for most of the curve, in each of the {models} probable models ({percent} % of the weight): the size depends on the particle shape assumed. If you know the shape, give it (Particle shape in Results) and run again, or refine a model in Fitting.":
        "贡献了曲线大部分强度的颗粒群在 {models} 个可能模型（占权重的 {percent} %）中各自的 R：尺寸取决于所假设的颗粒形状。如果知道形状，请给出（结果中的颗粒形状）并重新运行，或在拟合中精修一个模型。",
    "D of the population that accounts for most of the curve, in each of the {models} probable models ({percent} % of the weight): the distance depends on the model assumed.":
        "贡献了曲线大部分强度的颗粒群在 {models} 个可能模型（占权重的 {percent} %）中各自的 D：距离取决于所假设的模型。",
    # R and D of a fit whose values cannot be quoted as they are (guided_glance.FIT_DOUBTS)
    "from a poor fit: not a measurement": "来自拟合不佳的结果：不是测量值",
    "None of the compositions tried describes the cut (Fit quality χ²ᵣ below), so this value is not a measurement. "
    "To check says what to try.":
        "试过的组成都描述不了这条切线（见下方的拟合质量 χ²ᵣ），所以这个值不是测量值。待查看里写了可以怎么做。",
    "the model leaves out part of the curve: look at the residuals first": "模型漏掉了曲线的一部分：先看残差",
    "The residuals lie on one side along stretches of the curve: the model leaves out something the curve shows. "
    "Look at the fit over the curve (the Results tab, fit_curve.csv) before you quote this value.":
        "残差在曲线的一段段上偏向同一侧：模型漏掉了曲线显示的某些东西。引用这个值之前，先看拟合曲线与数据的对比（结果标签页，fit_curve.csv）。",
    "the fit did not converge: not a measurement": "拟合没有收敛：不是测量值",
    "The fit stopped before it converged, so this value is not a measurement. Refine the model in Fitting.":
        "拟合在收敛之前就停止了，所以这个值不是测量值。请在拟合中精修这个模型。",
    "≤ {d} nm (peak beyond the end of the cut)": "≤ {d} nm（峰在切线末端之外）",
    "The cut falls from qy = 0 and rises to the end of the measured range, highest from |qy| = {start} to {end} Å⁻¹: "
    "a side maximum the end of the detector cuts off, unless the image shows scattering near the edge of the detector. "
    "A shorter sample–detector distance, or the frames in which the peak has moved inside the range, give its "
    "position.":
        "切线从 qy = 0 下降，又升到测量范围的末端，在 |qy| = {start} 到 {end} Å⁻¹ 之间最高：探测器末端截去的一个侧峰，"
        "除非图像显示上升来自探测器边缘附近的散射。缩短样品到探测器的距离，或看峰移入范围之后的帧，可以给出它的位置。",
    "the sampling of the fit did not converge": "拟合的抽样没有收敛",
    "few effective samples: rough interval": "有效样本少：区间粗略",
    "the run before on this frame: {chi} ({inputs})": "此帧上一次运行：{chi}（{inputs}）",
    "on {substrate}": "基底 {substrate}",
    "substrate not given": "未给基底",
    "does not describe the cut: none of its values is a measurement": "不能描述这条切线：它的值都不是测量值",
    "the fit did not converge: none of its values is a measurement": "拟合没有收敛：它的值都不是测量值",
    "shape not given": "未给形状",
    "{shape} given": "给定{shape}",
    "spheres": "球",
    "upright cylinders": "竖直圆柱",
    "{phases} on one peak only":
        "{phases} 仅靠一个峰",
    "A phase indexed by a single peak is not confirmed by a second reflection: any phase with a reflection at that q fits as well. Phases ▸ Rank Phases says how likely a chance match is; a frame reaching further in q, or the phase's other strong reflections, would decide it.":
        "只由一个峰指标化的物相没有第二个反射来确认：任何在该 q 处有反射的物相都同样吻合。“物相 ▸ 相排序”给出偶然吻合的可能性；q 范围更大的帧，或该物相其他强反射，才能确定。",
    "On one peak only: {phases}; no second reflection confirms the phase.":
        "仅靠一个峰：{phases}；没有第二个反射来确认该物相。",
    " · with a cell edited from its CIF: see To check":
        " · 晶胞改自 CIF：见“待查看”",
    "A cell changed until the peaks index can hide an error of the distance or the wavelength, which moves every q the same way: To check gives the change.":
        "为使峰能被指标化而改动的晶胞，可能掩盖距离或波长的误差（它们使所有 q 同向移动）：“待查看”中写出了改动。",
    "{standard} (named in the file name): {count} rings on its lines, median {offset} %":
        "{standard}（文件名所指）：{count} 个环落在其标准线上，中位数 {offset} %",
    "{standard} (named in the file name): {count} rings {offset} % from its lines with this geometry; the Results step asks for a calibration made on this image":
        "{standard}（文件名所指）：用这个几何时 {count} 个环偏离其标准线 {offset} %；结果步骤请你给出在这张图上做的标定",
    "A frame of a calibration standard checks the geometry in use: a geometry made on this image puts the standard's rings within about 0.1 % of its lines; a geometry from another set-up scales every q, and every d with it.":
        "标样的图可以核对当前使用的几何：在这张图上做的几何会让标样的环落在其标准线的约 0.1 % 以内；来自另一套装置的几何会按比例改变每个 q，每个 d 也随之改变。",
    "{n} found · {k} with a shape misfit, usual on the strong rings of a calibrant":
        "找到 {n} 个 · {k} 个峰形不符，这在标样的强环上很常见",
    "With many counts a slight asymmetry of a ring shows as a shape misfit (χ²_r above 10). The positions are approximate, their ± scaled by √χ²_r, and the Calibration standard row found them on the standard's lines; the peak table marks each one.":
        "计数很多时，环的轻微不对称就会显示为峰形不符（χ²_r 大于 10）。峰位是近似的，± 已按 √χ²_r 放大；“标定标样”一行已确认它们落在标样的谱线上；峰表逐个标出了它们。",
    "if you know the particle shape (SEM, TEM), choose it under Particle shape (GISAXS) and press Run Again with These Answers":
        "如果你知道颗粒形状（SEM、TEM），在颗粒形状（GISAXS）中选择它，再按用这些答案再运行一次",
}
