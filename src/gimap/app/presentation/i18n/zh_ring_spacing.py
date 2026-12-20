"""Chinese for d Along the Ring (Fit Peaks in a Window): one peak in sectors of χ, d against sin²ψ, d⊥ and d∥."""

RING_SPACING_ZH = {
    'd Along the Ring':
        '沿环的 d',
    'd Along the Ring…':
        '沿环的 d…',
    'The selected peak fitted in sectors of χ: its spacing along the surface normal and in the plane (a strained film). For the full ring I(q) of a GIWAXS frame, after Fit':
        '所选的峰在各 χ 扇区中分别拟合：给出沿表面法线和面内的晶面间距（薄膜有应变时两者不同）。用于 GIWAXS 帧的整环 I(q)，拟合之后可用',
    'The peak fitted again in sectors of 10° of χ, and a straight line of d against sin²ψ: d⊥ at ψ = 0 (q along the surface normal: planes parallel to the substrate) and d∥ at ψ = 90° (q in the plane). ψ is the angle of q from the surface normal, |χ| of the frame (not the Sample roll ψ of Geometry).':
        '这个峰在每 10° 的 χ 扇区中重新拟合，再对 d 与 sin²ψ 作直线：d⊥ 在 ψ = 0（q 沿表面法线：平行于基底的晶面），d∥ 在 ψ = 90°（q 在面内）。ψ 是 q 与表面法线的夹角，即帧上的 |χ|（不是 几何 中的 样品滚转角 ψ）。',
    "One peak of the window's fit: it should be one family of planes":
        '窗口拟合中的一个峰：它应当只属于一族晶面',
    'How it was determined':
        '如何得到',
    'The directions used, the sectors left out, the errors, and how to read the difference':
        '所用的方向、未使用的扇区、误差，以及如何理解这一差值',
    'The sectors as a CSV table with the line and its settings, and a JSON record':
        '各扇区的 CSV 表格（含直线和设置），以及一份 JSON 记录',
    'Fitting the sectors…':
        '正在拟合各扇区…',
    'No sectors.':
        '没有扇区。',
    'No sector with the peak.':
        '没有一个扇区能看到这个峰。',
    'Save d along the ring':
        '保存沿环的 d',
    'Mean of the two sides':
        '两侧的平均',
    'Peak {number} at q = {q} Å⁻¹':
        '峰 {number}，q = {q} Å⁻¹',
    'From {source}; window {low}–{high} Å⁻¹':
        '来自 {source}；窗口 {low}–{high} Å⁻¹',
    '; Beam centre x, y = {x}, {y} px':
        '；光束中心 x, y = {x}, {y} 像素',
    'd⊥ = {perp} Å (along the surface normal), d∥ = {par} Å (in the plane): d∥ is {change} % {way} than d⊥.':
        'd⊥ = {perp} Å（沿表面法线），d∥ = {par} Å（面内）：d∥ 比 d⊥ {way} {change} %。',
    'd⊥ = {perp} Å (along the surface normal), d∥ = {par} Å (in the plane): the same within the errors ({change} %).':
        'd⊥ = {perp} Å（沿表面法线），d∥ = {par} Å（面内）：在误差范围内相同（{change} %）。',
    "(d∥ − d⊥)/d⊥ not settled until the film's αc is set: between {low} % and {high} % for αc from 0 to {critical}° (± {error} % statistical). Without refraction d⊥ = {perp} Å, d∥ = {par} Å.":
        '设置薄膜的 αc 之前 (d∥ − d⊥)/d⊥ 还不能确定：αc 从 0 到 {critical}° 时在 {low} % 与 {high} % 之间（统计误差 ± {error} %）。不考虑折射时 d⊥ = {perp} Å，d∥ = {par} Å。',
    'd⊥ and d∥ not determined: {reason}.':
        'd⊥ 和 d∥ 未确定：{reason}。',
    'Not determined: {reason}':
        '未确定：{reason}',
    'How far the geometry moves (d∥ − d⊥)/d⊥, in percentage points: {parts}.':
        '几何使 (d∥ − d⊥)/d⊥ 变化多少（百分点）：{parts}。',
    '{change} for the beam centre 1 pixel lower (Beam centre y + 1)':
        '光束中心低 1 个像素（光束中心 y + 1）时 {change}',
    '{change} for αc 0.01° higher':
        'αc 高 0.01° 时 {change}',
    '{change} for αi 0.01° higher':
        'αi 高 0.01° 时 {change}',
    'q_z is not corrected for refraction in the film, which makes d too small near the surface normal (d⊥) and hardly changes it in the plane: with αc = {critical}° (the largest of common films at this wavelength) the difference would be {moved} % instead of {now} %.':
        'q_z 没有做薄膜内的折射校正，这会使靠近表面法线处的 d（d⊥）偏小，面内的 d 几乎不变：若 αc = {critical}°（这一波长下常见薄膜的最大值），差值将是 {moved} % 而不是 {now} %。',
    'Before quoting: {steps}.':
        '引用之前：{steps}。',
    "set the film's αc (from XRR, or from its composition and density) under Mask & corrections ▸ Corrections ▸ Refraction in the film, αc, then Fit again":
        '在 掩膜与校正 › 校正 › 薄膜内的折射，αc 中设置薄膜的 αc（由 XRR，或由组分和密度得到），然后重新拟合',
    'make sure of Beam centre y (and the sample height) to a fraction of a pixel':
        '确认 光束中心 y（以及样品高度）准确到像素的几分之一',
    'correct Beam centre x by {shift} px in Geometry, unless the sample is rolled':
        '若样品没有滚转，在 几何 中把 光束中心 x 改变 {shift} 像素',
    '{used} directions of |χ|, sin²ψ {low}–{high}; line χ²ᵣ = {chi2}; the two sides of the beam averaged ({sides}).':
        '{used} 个 |χ| 方向，sin²ψ {low}–{high}；直线 χ²ᵣ = {chi2}；光束两侧取平均（{sides}）。',
    'they differ by {difference} %':
        '两侧相差 {difference} %',
    'No sector left out.':
        '所有扇区都已使用。',
    'Left out: {parts}.':
        '未使用：{parts}。',
    '{count} sectors: {what}':
        '{count} 个扇区：{what}',
    'too few points (the missing wedge or the mask)':
        '数据点太少（缺失楔形区或掩膜）',
    'too little of the window':
        '只覆盖窗口的一小部分',
    'a gap in the window':
        '窗口内有空缺',
    'the peak too weak there (texture)':
        '峰在那里太弱（织构）',
    'the centre on the edge of its range':
        '峰位停在允许范围的边上',
    "a poor fit (a peak not in the window's fit, or an artefact)":
        '拟合不好（窗口拟合中没有的峰，或伪影）',
    "no shapes from the window's fit":
        '窗口拟合没有保留峰形',
    "With the film's Young's modulus E and Poisson's ratio ν, the in-plane stress is σ ≈ E/(1+ν) × (d∥ − d⊥)/d⊥ (positive: tensile; an elastically isotropic film: for a strongly anisotropic crystal use the elastic constants of this reflection).":
        '若已知薄膜的杨氏模量 E 和泊松比 ν，面内应力 σ ≈ E/(1+ν) × (d∥ − d⊥)/d⊥（正值为张应力；按弹性各向同性的薄膜计算：对强烈各向异性的晶体请用这个反射的弹性常数）。',
    '(d∥ − d⊥)/d⊥ is not the in-plane strain ε∥ = (d∥ − d₀)/d₀, which needs the unstrained d₀. A difference comes from strain when the peak is one family of planes; in a textured film of a low-symmetry crystal, overlapping reflections also change d with ψ.':
        '(d∥ − d⊥)/d⊥ 不是面内应变 ε∥ = (d∥ − d₀)/d₀，后者需要无应变时的 d₀。只有当这个峰只属于一族晶面时，差值才来自应变；在低对称性晶体的织构薄膜中，相互重叠的反射也会让 d 随 ψ 变化。',
    "Errors are statistical (the sectors' fits and the scatter about the line). The distance and the wavelength move d⊥ and d∥ alike and cancel in their difference.":
        '误差为统计误差（来自各扇区的拟合和各点相对直线的离散）。距离和波长使 d⊥ 和 d∥ 同样变化，在两者之差中抵消。',
    'Filled points +χ, open −χ, error bars 1σ; the line is fitted to the mean of the two sides.':
        '实心点为 +χ，空心点为 −χ，误差棒为 1σ；直线拟合的是两侧的平均。',
    'Filled points +χ, open −χ, error bars 1σ; diamonds: the means of the two sides, to which the line is fitted.':
        '实心点为 +χ，空心点为 −χ，误差棒为 1σ；菱形为两侧的平均，直线拟合的是它们。',
    'Grey points: measured on one side only, not in the line.':
        '灰色的点：只在一侧测到，不参与直线拟合。',
    'the peak stands out in {count} sectors of |χ|, {least} needed (texture, the missing wedge or the mask)':
        '只有 {count} 个 |χ| 扇区能看到这个峰，至少需要 {least} 个（织构、缺失楔形区或掩膜）',
    'the sectors span sin²ψ {low}–{high}, less than {least}: d⊥ and d∥ would be extrapolated':
        '所用扇区的 sin²ψ 只覆盖 {low}–{high}，跨度小于 {least}：d⊥ 和 d∥ 将是外推值',
    'd is not linear in sin²ψ (χ²ᵣ = {chi2}): refraction near the horizon, a neighbouring peak in some sectors, or a stress that is not the same in every in-plane direction':
        'd 与 sin²ψ 不成直线（χ²ᵣ = {chi2}）：可能是靠近水平线处的折射、某些扇区里有相邻的峰，或面内各方向的应力不同',
    "d on the two sides of the beam differs by {difference} % on average (d(+χ)/d(−χ) − 1): a horizontal beam-centre error or a sample roll. The line uses the mean of the two sides of each direction, which cancels it to first order (directions measured on one side only are left out). It also widens the full ring's peak: correct Beam centre x or the sample roll in Geometry before quoting that peak's FWHM or L.":
        '光束两侧的 d 平均相差 {difference} %（d(+χ)/d(−χ) − 1）：这是光束中心在水平方向的误差或样品滚转。直线用每个方向两侧的平均，可在一阶上抵消它（只在一侧测到的方向不用）。它也会使整环的峰变宽：在引用这个峰的 FWHM 或 L 之前，请在 几何 中改正 光束中心 x 或样品滚转。',
    "the two sides of the beam differ by {difference} % on average, too much to correct: the beam centre's x or the sample roll is far off; correct them in Geometry":
        '光束两侧平均相差 {difference} %，大到无法校正：光束中心 x 或样品滚转角偏差很大，请在 几何 中改正',
    "the two sides of the beam differ by {difference} % on average, and only {count} directions are measured on both sides, {least} needed: check the beam centre's x and the sample roll in Geometry":
        '光束两侧平均相差 {difference} %，而两侧都测到的方向只有 {count} 个，至少需要 {least} 个：请在 几何 中检查 光束中心 x 和样品滚转角',
    'd along the ring needs a GIWAXS frame with a geometry and a fit of the full ring I(q)':
        '沿环的 d 需要一个有几何参数的 GIWAXS 帧，以及对整环 I(q) 的拟合',
    'choose a peak of the fit':
        '请选择拟合中的一个峰',
    'enter the measured incidence angle in the αi field above the image first: without it the sample horizon and χ are wrong':
        '请先在图像上方的 αi 栏中输入测得的入射角：没有它，样品水平线和 χ 都不对',
}
