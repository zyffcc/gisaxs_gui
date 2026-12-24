"""GIWAXS ring orientation fit results and uncertainty estimates."""

ORIENTATION_REPORT_ZH = {
    "f between {low} and {high} (systematic range)": "f 在 {low} 到 {high} 之间（系统范围）",
    "f between {low} and {high}": "f 在 {low} 到 {high} 之间",
    "width not determined": "宽度未确定",
    "f lies between {low} and {high} (systematic range): the measured χ range does not fix it more closely.":
        "f 在 {low} 到 {high} 之间（系统范围）：实测的 χ 范围不能把它定得更准。",
    "The range includes 0: a random orientation is not excluded.": "范围包含 0：不能排除无规取向。",
    "The range includes 0, but the pole fit resolves an oriented part ({share} of the ring at χ ≈ {chi}°): f averages all crystallites and does not show it.":
        "范围包含 0，但极图拟合分辨出一个取向部分（此环的 {share}，位于 χ ≈ {chi}°）：f 是所有晶粒的平均，显示不出它。",
    "Crystallites whose planes are tilted about 55° from the substrate give f ≈ 0 however many are oriented (P₂(cos χ) = 0 at χ = 54.7°).":
        "这组晶面与基底成约 55° 的晶粒，不论取向的有多少，都给出 f ≈ 0（χ = 54.7° 处 P₂(cos χ) = 0）。",
    "Two directions: {normal} of the crystallites lie with these planes parallel to the substrate (χ ≈ 0°), {plane} "
    "with them perpendicular to it (χ ≈ 90°), {random} at random. f averages the two and does not tell this mixture "
    "from a random or a weak orientation.":
        "两个取向：{normal} 的晶粒这组晶面平行于基底（χ ≈ 0°），{plane} 垂直于基底（χ ≈ 90°），{random} 无规取向。"
        "f 是两者的平均，分不出这种混合与无规取向或弱取向。",
    "A range is given where halving or doubling the exit-angle cut or moving the background by 1σ moves a "
    "share by more than its 1σ; it spans those fits with their 1σ.":
        "出射角下限减半或加倍、背景移动 1σ 使某个份额的变化超过其 1σ 时，该份额以范围给出；范围涵盖这几次拟合及各自的 1σ。",
    "The two directions did not fit with {failed} of the {refits} other settings of the exit-angle "
    "cut and background, so the shares were not checked against those.":
        "出射角下限和背景的其他 {refits} 种取法中，有 {failed} 种无法用两个取向拟合，因此份额未用这些取法核对。",
    "Either the film holds crystallites of both orientations, or two reflections of one texture lie in this ring "
    "(Phases tells which). For a conjugated polymer, parallel is edge-on and perpendicular face-on on the lamellar "
    "(h00) ring, and the other way round on the π–π (010) ring.":
        "可能是薄膜里两种取向的晶粒都有，也可能是同一织构的两个衍射落在这个环里（物相可以分辨）。对共轭聚合物，在层状 (h00) 环上"
        "平行即 edge-on（侧立）、垂直即 face-on（面朝上），在 π–π (010) 环上正好相反。",
    "f stands without the pole fit. For the width, fit the ring in Phases ▸ Pole Figure with another model "
    "(Gaussian mosaic, Maier–Saupe), or Crystal orientation (from phase), which allows two populations.":
        "f 不依赖极图拟合。要得到宽度，请在“物相 ▸ 极图”中换一个模型（高斯镶嵌、Maier–Saupe）拟合这个环，"
        "或用“晶体取向（依据物相）”拟合，它允许两个取向群体。",
    "no clear preferred orientation; the strongest measured bin is at |χ| ≈ {chi}°":
        "择优取向不明显，最强的实测分箱位于 |χ| ≈ {chi}°",
    "no single preferred orientation: the maximum at |χ| ≈ {chi}° and the measured moment disagree":
        "没有单一的择优取向：|χ| ≈ {chi}° 处的极大值与实测二阶矩指示的方向不一致",
    "fit parameters are not identifiable": "拟合参数不能独立确定",
    "Measured f = {value}": "实测 f = {value}",
    " [{low}, {high}] (systematic)": " [{low}, {high}]（系统范围）",
    "Fitted Hermans f = {f} (missing wedge filled; f of the oriented crystals alone {f_oriented})":
        "拟合 Hermans f = {f}（补全缺失楔；仅取向晶粒的 f 为 {f_oriented}）",
    "stat": "统计",
    "Measured N(χ)": "实测 N(χ)",
    "Two directions and random": "两个取向加无规",
    "One direction does not describe this ring ({reasons}); the two directions above do.":
        "单一取向描述不了这个环（{reasons}）；上面的两个取向可以。",
    "Two directions and random: FWHM {normal}° along the normal, {plane}° in the plane; reduced χ² {chi2}; "
    "BIC {gain} lower than with one direction":
        "两个取向加无规：沿法线的半高宽 {normal}°，在面内的 {plane}°；约化 χ² {chi2}；BIC 比单一取向低 {gain}",
    "q = {q} Å⁻¹: two directions — {parallel} parallel to the substrate, {perpendicular} perpendicular, {random} "
    "random; BIC {gain} lower than with one direction":
        "q = {q} Å⁻¹：两个取向——{parallel} 平行于基底，{perpendicular} 垂直于基底，{random} 无规；BIC 比单一取向低 {gain}",
    "Two directions are read when their model describes the ring (reduced χ² ≤ 5), each share is at least 10 % and "
    "3σ, and the BIC is lower by at least 10 than with one direction (Physics and Methods 7.11). The same pattern can "
    "be two reflections of one texture in this ring: Crystal orientation (from phase) tells them apart.":
        "两个取向的模型能描述这个环（约化 χ² ≤ 5）、每个份额至少 10 % 且大于 3σ、BIC 比单一取向至少低 10 时，读作两个取向"
        "（物理与方法 7.11 节）。同样的图样也可能是同一织构的两个衍射落在这个环里：晶体取向（依据物相）可以分辨。",
    "One direction describes this ring less well than the two directions above.": "单一取向对这个环的描述不如上面的两个取向。",
    "The total sin χ weighted intensity after background subtraction is nonpositive.": "扣除背景后，按 sin χ 加权的总强度不大于零。",
    "The missing wedge covers |χ| < {angle}°. The measured f excludes these orientations.": "缺失楔覆盖 |χ| < {angle}°。实测 f 不含这些取向。",
    "The measured f excludes the missing wedge (red dashed near qz), |χ| {where} Å⁻¹.": "实测 f 不含缺失楔（qz 附近的红色虚线），|χ| {where} Å⁻¹。",
    "Pole figure at q = {q} Å⁻¹": "q = {q} Å⁻¹ 处的极图",
    "Exclude pixels with αf < {angle}° ({source}). Polarisation: {factor}.": "排除 αf < {angle}° 的像素（{source}）。偏振：{factor}。",
    "2 × αc of the least dense films": "最不致密的常见薄膜 αc 的 2 倍",
    "user setting": "手动设置",
    "statistical ± and systematic range for f": "统计误差 ± 及 f 的系统变化范围",
    # Solid angle and polarisation left off (giwaxs_decisions.correction_spread_decision)
    "solid angle and polarisation not corrected": "未做立体角和偏振校正",
    "solid angle not corrected": "未做立体角校正",
    "polarisation not corrected": "未做偏振校正",
    "Peak positions, widths and Hermans f are unaffected; relative peak areas across q, or between the in-plane and "
    "out-of-plane curves, would change by up to {change}.":
        "峰位、峰宽和 Hermans f 不受影响；q 相距较远的峰、或面内与面外曲线之间的相对峰面积最多会改变 {change}。",
    "Polarisation: {factor}.": "偏振：{factor}。",
    "To compare such areas, tick them under Analyze ▸ Mask & corrections ▸ Intensity corrections (GIWAXS).":
        "若要比较这类面积，请在 分析 › 掩膜与校正 › 强度校正（GIWAXS）中勾选这两项。",
    "To compare such areas, tick it under Analyze ▸ Mask & corrections ▸ Intensity corrections (GIWAXS).":
        "若要比较这类面积，请在 分析 › 掩膜与校正 › 强度校正（GIWAXS）中勾选此项。",
    "Binned means sample the pole density. Hermans f and the pole fit use (I − b) sin χ. The systematic range varies the exit threshold, background and missing-wedge fill.":
        "分箱均值对应极密度。Hermans f 和极图拟合都使用 (I − b) sin χ。系统范围反映出射角阈值、背景和缺失楔补全方法的影响。",

    "Gaussian mosaic + isotropic": "高斯镶嵌分布 + 各向同性",
    "Pole fit not determined ({reasons}).": "极图拟合未能确定取向（{reasons}）。",
    "fit did not converge": "拟合未收敛",
    "reduced χ² exceeds 5": "约化 χ² 大于 5",
    "FWHM exceeds 100°": "半高宽大于 100°",
    "isotropic fraction at a bound": "各向同性分数达到边界",
    "width at a bound": "宽度达到边界",
    "direction at a bound": "方向达到边界",
    "Pole f = {f}, oriented fraction = {fraction}. 1 − φ is conditional on the background b.":
        "极图 f = {f}，取向分数 = {fraction}。1 − φ 取决于背景 b。",
    "Diagnostic only, not a result: pole f = {f}, oriented fraction = {fraction}.":
        "仅供诊断，不是结果：极图 f = {f}，取向分数 = {fraction}。",
    "Background {value} counts/pixel ({source}). 1 − φ is conditional on the background b.":
        "背景 {value} 计数/像素（{source}）。1 − φ 取决于背景 b。",
    "The background changes around the ring: {low}–{high} counts/pixel, measured beside the ring in q in sectors of χ "
    "and subtracted at each χ.": "背景沿环变化：{low}–{high} 计数/像素，在环旁按 χ 扇区于 q 上测得，并在每个 χ 处扣除。",
    "The background changes around the ring: {low}–{high} counts/pixel, measured beside the ring in q in sectors of χ "
    "and subtracted at each χ. With a background constant in χ, f would be {value}.":
        "背景沿环变化：{low}–{high} 计数/像素，在环旁按 χ 扇区于 q 上测得，并在每个 χ 处扣除。若背景与 χ 无关，f 将为 {value}。",
    # Where a ring profile's polarisation factor comes from (shared/orientation_notes.py)
    "Tilted detector: the change of a pixel's solid angle around the ring is divided out, as for a detector "
    "perpendicular to the beam.": "探测器倾斜：像素立体角沿环的变化已除去，与垂直于光束的探测器相同。",
    "{factor} ({why})": "{factor}（{why}）",
    "factor {factor} ({why})": "因子 {factor}（{why}）",
    "factor {factor}": "因子 {factor}",
    "the frame's polarisation correction": "整帧的偏振校正",
    "horizontally polarised synchrotron beam assumed": "假定为水平偏振的同步辐射光束",
    "unpolarised laboratory source assumed: the wavelength is the {line} line": "假定为非偏振的实验室光源：波长是 {line} 线",
    "Excluded αf < {angle}°. Polarisation {factor}.": "排除 αf < {angle}° 的像素。偏振因子 {factor}。",
    "Measured f systematic range [{low}, {high}]": "实测 f 的系统变化范围 [{low}, {high}]",
    "Some systematic estimates are unavailable.": "部分系统变化估计无法计算。",
    # Points to check of a GIWAXS run (assistant/application/giwaxs_checks.py)
    "Film absorption": "薄膜吸收",
    "Refraction": "折射",
    "At q = {q} Å⁻¹ the orientation factor f (1 along the surface normal, 0 random, −0.5 in the plane) is {thin} "
    "with the intensities as measured (thin-film limit) and {thick} for a film much thicker than its attenuation "
    "length × sin αi (thick-film limit); no film absorption correction is set.":
        "在 q = {q} Å⁻¹ 处，取向因子 f（沿表面法线为 1，无规为 0，在样品面内为 −0.5）按实测强度为 {thin}（薄膜极限），"
        "对远厚于“衰减长度 × sin αi”的薄膜则为 {thick}（厚膜极限）；没有设置薄膜吸收校正。",
    "Enter the film thickness and attenuation length (or δ and β) under Analyze ▸ Intensity corrections (GIWAXS) ▸ "
    "Absorption in the film and run again, or report f as this range. Thin organic films lie near the thin-film limit; "
    "thick films and films of heavy elements approach the thick-film limit.":
        "在“分析 ▸ 强度校正（GIWAXS） ▸ 薄膜内的吸收”中输入膜厚和衰减长度（或 δ 和 β）后重新运行，或者把 f 报告为这个范围。"
        "薄的有机薄膜接近薄膜极限；厚膜和含重元素的薄膜接近厚膜极限。",
    "q_z is not corrected for refraction: for a film critical angle up to {critical}° (common at this wavelength) q_z "
    "can be too large by up to {shift} Å⁻¹ at αi = {angle}°, about {percent} % of q for the lowest peak (q = {q} Å⁻¹) "
    "if it lies along the surface normal; in-plane peaks barely move.":
        "q_z 未做折射校正：薄膜临界角最大取 {critical}°（这个波长下常见的上限）时，αi = {angle}° 的 q_z 最多可能偏大 "
        "{shift} Å⁻¹；最低的峰（q = {q} Å⁻¹）若沿表面法线，约为其 q 的 {percent} %；面内的峰几乎不动。",
    "q_z is not corrected for refraction: for a film critical angle up to {critical}° (common at this wavelength) q_z "
    "can be too large by up to {shift} Å⁻¹ at αi = {angle}°; in-plane peaks barely move.":
        "q_z 未做折射校正：薄膜临界角最大取 {critical}°（这个波长下常见的上限）时，αi = {angle}° 的 q_z 最多可能偏大 "
        "{shift} Å⁻¹；面内的峰几乎不动。",
    "q_z is not corrected for refraction: for a film critical angle up to {critical}° (common at this wavelength) q_z "
    "can be too large by up to {shift} Å⁻¹ at αi = {angle}°, about {percent} % of q for the lowest peak (q = {q} Å⁻¹) "
    "if it lies along the surface normal; in-plane peaks barely move. This rests on the αi kept as entered: the frame "
    "gives αi = {measured}°, where the shift is up to {measured_shift} Å⁻¹. Settle αi first.":
        "q_z 未做折射校正：薄膜临界角最大取 {critical}°（这个波长下常见的上限）时，αi = {angle}° 的 q_z 最多可能偏大 "
        "{shift} Å⁻¹；最低的峰（q = {q} Å⁻¹）若沿表面法线，约为其 q 的 {percent} %；面内的峰几乎不动。这一点依据的是按输入"
        "保留的 αi：帧上估计的 αi = {measured}°，在那里偏差最多 {measured_shift} Å⁻¹。请先确定 αi。",
    "q_z is not corrected for refraction: for a film critical angle up to {critical}° (common at this wavelength) q_z "
    "can be too large by up to {shift} Å⁻¹ at αi = {angle}°; in-plane peaks barely move. This rests on the αi kept as "
    "entered: the frame gives αi = {measured}°, where the shift is up to {measured_shift} Å⁻¹. Settle αi first.":
        "q_z 未做折射校正：薄膜临界角最大取 {critical}°（这个波长下常见的上限）时，αi = {angle}° 的 q_z 最多可能偏大 "
        "{shift} Å⁻¹；面内的峰几乎不动。这一点依据的是按输入保留的 αi：帧上估计的 αi = {measured}°，在那里偏差最多 "
        "{measured_shift} Å⁻¹。请先确定 αi。",
    "Incidence below αc": "αi 低于 αc",
    "αi = {angle}° is below the film's critical angle αc = {critical}°: the beam enters the film only as an evanescent "
    "wave whose intensity falls to 1/e within about {depth} nm, and q_z inside the film keeps only the exit term. "
    "Rings of the whole film at this αi point to an αi that is off.":
        "αi = {angle}° 低于薄膜的临界角 αc = {critical}°：光束只以倏逝波进入薄膜，强度在约 {depth} nm 内降到 1/e，"
        "薄膜内的 q_z 只剩出射项。在这个 αi 下看到整层薄膜的衍射环，说明 αi 很可能有偏差。",
    "αi = {angle}° is below the film's critical angle αc = {critical}°: the beam enters the film only as an evanescent "
    "wave whose intensity falls to 1/e within about {depth} nm, and q_z inside the film keeps only the exit term. The "
    "frame gives αi = {measured}°, above αc, where the beam passes through the film.":
        "αi = {angle}° 低于薄膜的临界角 αc = {critical}°：光束只以倏逝波进入薄膜，强度在约 {depth} nm 内降到 1/e，"
        "薄膜内的 q_z 只剩出射项。帧上估计的 αi = {measured}°，高于 αc，在那里光束会穿过薄膜。",
    "Check αi against the logbook and the frame's estimate (Review αi). If αi is right, the film's rings come from its "
    "surface layer; if not, set the right αi and run again before quoting the out-of-plane d.":
        "请把 αi 与实验记录和帧上的估计（核对 αi）对照。αi 若没错，薄膜的衍射环来自表面层；若有错，请设好正确的 αi 并重新"
        "运行，再引用面外的 d。",
    "q_z is calculated inside a film of αc = {critical}°, the starting value of the field, ticked but not entered: it "
    "belongs to no film, and the out-of-plane d and a layer period rest on it.":
        "q_z 按 αc = {critical}° 的薄膜内计算，这是输入框的初始值：勾选了但没有输入，它不属于任何薄膜，面外的 d 和层周期都依赖它。",
    "Give the film's critical angle αc in degrees to correct q_z (typically {low}–{high}° at this wavelength, from "
    "organic films to lead-halide perovskites): in Analyze under Mask & corrections ▸ Corrections ▸ Refraction in the "
    "film, αc, where From composition… computes it from the film's formula and density or from a phase in Phases. A "
    "crystal's density gives the αc of a dense film; one with pores or ligands has a smaller αc. A GISAXS frame of the "
    "same film at a measured αi gives it from the Yoneda band.":
        "给出薄膜的临界角 αc（单位：度）即可校正 q_z（这个波长下一般为 {low}–{high}°，从有机薄膜到铅卤钙钛矿）：在“分析”"
        "中位于 掩膜与校正 ▸ 校正 ▸ 薄膜内的折射，αc，旁边的“由组成计算…”可由薄膜的化学式和密度、或由“物相”中的一个物相算出它。"
        "晶体的密度给出致密薄膜的 αc；有孔隙或配体的薄膜 αc 更小。同一薄膜在已测 αi 下的 GISAXS 帧可由 Yoneda 带给出它。",
    "Saturation": "饱和",
    "{n} saturated pixels (raw value {level} or more) lie in the peak at q = {q} Å⁻¹: its height and area are too "
    "small, and its orientation looks more isotropic than it is.":
        "q = {q} Å⁻¹ 的峰中有 {n} 个饱和像素（原始值不低于 {level}）：峰高和面积偏小，取向看起来比实际更接近各向同性。",
    "Use a frame with a shorter exposure or an attenuated beam for this peak, or leave its area and f out. Pixels "
    "above a raw value can be excluded under Analyze ▸ Corrections ▸ Valid raw intensity.":
        "这个峰请改用曝光更短或加了衰减片的帧，或者不使用它的面积和 f。高于某个原始值的像素可以在“分析 ▸ 校正 ▸ 有效原始强度”中排除。",
    "q = {q} Å⁻¹: {note}": "q = {q} Å⁻¹：{note}",
    "the detector covers only {percent} % of its ring (|χ| 0–90°): area, width and orientation are less certain":
        "探测器只覆盖它所在环的 {percent} %（|χ| 0–90°）：面积、宽度和取向的可靠性较低",
    "seen only on the in-plane sector curve: in the full-ring I(q) it is diluted or lies under a broader peak, so its q, FWHM and size are from that sector": "只在面内扇区曲线上可见：在全环 I(q) 中它被平均冲淡，或位于更宽的峰之下，因此它的 q、FWHM 和尺寸来自该扇区",
    "seen only on the out-of-plane sector curve: in the full-ring I(q) it is diluted or lies under a broader peak, so its q, FWHM and size are from that sector": "只在面外扇区曲线上可见：在全环 I(q) 中它被平均冲淡，或位于更宽的峰之下，因此它的 q、FWHM 和尺寸来自该扇区",
    "seen on both sector curves, most clearly in-plane, but not resolved in the full-ring I(q), where it is diluted or lies under a broader peak: its q, FWHM and size are from the in-plane sector": "在两条扇区曲线上都可见（面内最清楚），但在全环 I(q) 中没有分辨出来，因为它在那里被平均冲淡或位于更宽的峰之下：它的 q、FWHM 和尺寸来自面内扇区",
    "seen on both sector curves, most clearly out-of-plane, but not resolved in the full-ring I(q), where it is diluted or lies under a broader peak: its q, FWHM and size are from the out-of-plane sector": "在两条扇区曲线上都可见（面外最清楚），但在全环 I(q) 中没有分辨出来，因为它在那里被平均冲淡或位于更宽的峰之下：它的 q、FWHM 和尺寸来自面外扇区",
    "Peak edge": "峰上的边缘",
    "calibration reference: the detector distance was set so that this peak lies at its known spacing, so its q and d "
    "are not measurements":
        "标定参考：探测器距离是按这个峰的已知间距定的，所以它的 q 和 d 不是测量值",
    "no saturation level is known: the frame's highest value is no counter's full scale (2ⁿ − 1), or it is a "
    "floating-point frame or a sum, and no valid raw range is set; a detector can lose counts below its full scale at "
    "high count rates. Enter the largest valid raw intensity under Analyze ▸ Corrections ▸ Valid raw intensity to "
    "check the peaks for saturated pixels":
        "饱和值未知：帧的最大值不是计数器的满量程（2ⁿ − 1），或者它是浮点帧或多帧之和，也没有设定有效原始强度范围；"
        "计数率高时，探测器在满量程以下就可能丢失计数。在 分析 ▸ 校正 ▸ 有效原始强度 中输入最大的有效原始强度，"
        "即可检查峰内的饱和像素",
    "A detector gap, the beamstop or a mask edge crosses the peak at q = {q} Å⁻¹: its position, width and area in "
    "I(q) are partly those of the edge.":
        "探测器缝隙、束流阻挡器或掩膜边缘穿过 q = {q} Å⁻¹ 的峰：它在 I(q) 中的位置、宽度和面积部分来自这条边缘。",
    "Look at the ring in the image (Analyze ▸ Cuts): move a mask edge off it, or measure with the detector moved so "
    "that the ring falls on whole modules; otherwise leave this peak's width, size and area out.":
        "在图像中查看这个环（分析 ▸ 切线）：把掩膜边缘移开，或者移动探测器再测，让这个环落在完整的模块上；否则不要使用这个峰的"
        "宽度、尺寸和面积。",
    "Critical angle αc of the film (°)": "薄膜的临界角 αc (°)",
    "e.g. 0.15; organic films about 0.1–0.15 at 10 keV": "例如 0.15；10 keV 时有机薄膜约 0.1–0.15",
    "Checks of the results": "结果核查",
    # Relative degree of crystallinity of a ring (shared/orientation_notes.py, Physics and Methods 7.13)
    "Relative crystallinity (rDoC) = {value} (counting statistics)": "相对结晶度（rDoC）= {value}（计数统计）",
    "Relative crystallinity (rDoC) = {value} (counting statistics; the pole fit fills {share} of it at |χ| {missing}°, "
    "where nothing is measured)":
        "相对结晶度（rDoC）= {value}（计数统计；其中 {share} 由极图拟合补全，在没有测量的 |χ| {missing}°）",
    "Relative crystallinity (rDoC) {low} from the measured χ — compare this value between frames of the same αi. The "
    "pole fit, extrapolated into |χ| {missing}° where nothing is measured, makes it about {high}, of which {share} "
    "depends on the model":
        "相对结晶度（rDoC）：实测 χ 部分为 {low}——在 αi 相同的帧之间比较这个值。把极图拟合外推到没有测量的 "
        "|χ| {missing}° 后约为 {high}，其中 {share} 取决于模型",
    "Relative crystallinity (rDoC) not determined: {value} is not above 3 times its error ({why})":
        "相对结晶度（rDoC）未确定：{value} 不大于其误差的 3 倍（{why}）",
    "Relative crystallinity (rDoC) not determined: {value} ({why})": "相对结晶度（rDoC）未确定：{value}（{why}）",
    "below zero: the background lies above the intensity of the ring's q band, because no ring is at this q or the "
    "background is set too high": "小于零：背景高于该环 q 带内的强度，说明此 q 处没有环，或背景设得过高",
    "no ring stands above the background in this frame": "这一帧中没有环高出背景",
    "far below zero: the background beside the ring lies above its q band. At low q the background beside a ring (the "
    "specular rod, the beam-stop tail) or a peak next to it can be higher than the background under it: type the "
    "background (Phases ▸ Pole Figure, untick Automatic) or narrow the I(χ) band":
        "远小于零：环旁测得的背景高于环的 q 带。在低 q 处，环旁的背景（镜面反射杆、束流挡块的拖尾）或相邻的峰可能高于环下的背景："
        "请手动输入背景（物相 ▸ 极图，取消勾选“自动”），或收窄 I(χ) 带",
    "Relative crystallinity (rDoC) at least {low} from the measured χ — compare this value between frames of the same "
    "αi: the pole fit is not determined, so |χ| {missing}° is not included":
        "相对结晶度（rDoC）至少为 {low}（实测 χ 部分）——在 αi 相同的帧之间比较这个值：极图拟合未确定，|χ| {missing}° 未计入",
    "rDoC is the ring's background-subtracted intensity integrated over its q band and over χ (intensity units × Å⁻¹ × "
    "rad). Divide it by the same reflection's rDoC in a reference frame (for example the film before annealing) of the "
    "same film thickness, αi, exposure and corrections. Intensity that moves into the unmeasured χ near the film "
    "normal is not in the measured value.":
        "rDoC 是该环扣除背景后的强度在其 q 带和 χ 上的积分（强度单位 × Å⁻¹ × rad）。把它除以同一衍射在参考帧"
        "（例如退火前的薄膜）中的 rDoC；参考帧的薄膜厚度、αi、曝光和校正须相同。移到薄膜法线附近未测量 χ 范围内的"
        "强度不在实测值中。",
}
