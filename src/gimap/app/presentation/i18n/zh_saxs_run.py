"""Run Automatic Analysis in transmission: its steps, the beam stop it masks, its results at a glance, and the powder
rings whose peaks it fits."""

SAXS_RUN_ZH = {
    # steps (pipeline_progress)
    "Beam stop": "束流挡块",
    "Numbers without a model": "不依赖模型的数值",
    "Finding and masking the beam stop": "正在查找并掩去束流挡块",
    "R_g, Porod exponent and characteristic length of the full-ring I(q)": "整环 I(q) 的 R_g、Porod 指数和特征长度",
    "Switching the technique (GISAXS, GIWAXS or SAXS)": "正在切换技术（GISAXS、GIWAXS 或 SAXS）",
    # the run's line in Results (guided_outcome)
    "no number without a model": "没有不依赖模型的数值",
    # decisions (transmission_procedure): the αi under Geometry, the beam stop in the step's line
    "not used in transmission": "透射测量中不使用",
    "a transmission measurement: the beam passes through the sample, so there is no sample horizon":
        "透射测量：光束穿过样品，没有样品地平线",
    "masked: {pixels} pixels darker than {threshold} at the beam and {lines} thin dark lines running from it, its "
    "holder (one polygon with a 2-pixel margin)":
        "已掩去：光束处暗于 {threshold} 的 {pixels} 个像素，以及从那里伸出的 {lines} 条细暗线，即其支架（一个多边形，留 2 像素余量）",
    "masked: {pixels} pixels darker than {threshold} at the beam and a thin dark line running from it, its holder "
    "(one polygon with a 2-pixel margin)":
        "已掩去：光束处暗于 {threshold} 的 {pixels} 个像素，以及从那里伸出的一条细暗线，即其支架（一个多边形，留 2 像素余量）",
    "masked: {pixels} pixels darker than {threshold} at the beam (one polygon with a 2-pixel margin)":
        "已掩去：光束处暗于 {threshold} 的 {pixels} 个像素（一个多边形，留 2 像素余量）",
    # points to check (transmission_procedure, ring_frames)
    "The dark area at the beam covers {share} % of the detector: more than a beam stop, so it was not masked, and I(q) "
    "at low q may hold the edge of the shadow.":
        "光束处的暗区占探测器的 {share} %，比束流挡块大，因此没有掩去；低 q 处的 I(q) 可能含有阴影的边缘。",
    "Draw the beam stop with Polygon in Analyze ▸ Mask & corrections, then run again.":
        "请在 分析 ▸ 掩膜与校正 中用“多边形”画出束流挡块，然后重新运行。",
    "Find beam stop failed ({error}); I(q) at low q may hold the shadow of the beam stop.":
        "查找束流挡块失败（{error}）；低 q 处的 I(q) 可能含有束流挡块的阴影。",
    "A dark region at the edge of the detector ({share} % of it, beginning at q = {q} Å⁻¹) is not masked: a shadow of "
    "the flight tube or a window? Left in, it pulls I(q) down above that q, and the invariant with it.":
        "探测器边缘有一片暗区（占 {share} %，从 q = {q} Å⁻¹ 开始）没有掩去：是飞行管或窗口的阴影吗？留在数据里，它会使该 q "
        "以上的 I(q) 偏低，不变量也随之偏低。",
    "A dark region at the edge of the detector ({share} % of it, {inner} px or more from the beam) is not masked: a "
    "shadow of the flight tube or a window? Left in, it pulls I(q) down at high q, and the invariant with it.":
        "探测器边缘有一片暗区（占 {share} %，离光束 {inner} px 以上）没有掩去：是飞行管或窗口的阴影吗？留在数据里，它会使"
        "高 q 处的 I(q) 偏低，不变量也随之偏低。",
    "Analyze ▸ Mask & corrections ▸ Preview shadow, check the red area and Apply mask edit, then run again; if the dark "
    "region is part of the sample's pattern, leave it.":
        "在 分析 ▸ 掩膜与校正 中点“预览阴影”，检查红色区域后点“应用掩膜编辑”，再重新运行；如果这片暗区是样品图样的一部分，"
        "就保留它。",
    "shadow at the detector's edge": "探测器边缘的阴影",
    # powder rings in transmission (powder_procedure; the run's line, glance rows and table in Results)
    "powder rings in transmission ({rings} complete sharp rings about the beam centre)":
        "透射中的粉末环（围绕光束中心有 {rings} 个完整的锐环）",
    "{rings} rings, each narrow for its radius and for the gap to the next, run through every direction the detector "
    "covers, as a powder, calibrant or ordered mesophase in transmission gives: their peaks are fitted. R_g and the "
    "other numbers without a model describe particles, not Bragg rings (Analyze ▸ Results still shows them); a "
    "calibrant frame calibrates in Tools ▸ Geometry Calibration":
        "有 {rings} 个环相对其半径和到相邻环的间距都很窄，在探测器覆盖的每个方向上都有，正如粉末、标样或有序介观相的透射"
        "测量给出的那样：因此拟合了它们的峰。R_g 等不依赖模型的数值描述的是颗粒，而不是布拉格环（分析 ▸ 结果 中仍显示"
        "它们）；标样帧请在 工具 ▸ 几何标定 中用于标定",
    "peak widths": "峰宽",
    "ordered structure": "有序结构",
    "the fitted positions of these rings stand at the ratios of this lattice's reflections (Physics and Methods "
    "6.12): consistent with it, which does not prove it. This d, from fitted peaks, replaces the one Analyze ▸ "
    "Results reads off the maxima of the curve (the two can differ within their ±)":
        "这些环的拟合峰位位于这种晶格反射的比值上（《物理与方法》6.12）：与它一致，但这不是证明。这个 d 来自拟合的峰，"
        "取代 分析 ▸ 结果 从曲线极大值读出的 d（两者可在各自的 ± 范围内不同）",
    "spikes": "尖峰",
    "Use as Instrument Resolution": "用作仪器分辨率",
    "Fit Peaks in a Window (Analyze menu) then removes these widths, interpolated in q, from the peaks of frames "
    "measured with the same distance, wavelength and pixel size, and offers them in later sessions for such frames. "
    "Use it on a calibrant of large crystallites (LaB₆, Si, CeO₂). The widths are those of the fitted shape (a "
    "pseudo-Voigt where the Gaussian misses the tails), as Fit Peaks fits them.":
        "之后窗口内拟合峰（分析菜单）会把这些宽度按 q 插值，从距离、波长和像素尺寸相同的帧的峰中扣除，以后的会话中也会"
        "为这样的帧提供它们。请在晶粒较大的标样（LaB₆、Si、CeO₂）上使用。宽度是所拟合峰形的宽度（高斯峰拟合不到峰尾时用"
        "赝 Voigt 峰），与窗口内拟合峰的拟合方式一致。",
    "Not offered for silver behenate: its small crystallites widen its rings beyond the instrument's width. A "
    "calibrant of large crystallites (LaB₆, Si, CeO₂) gives the resolution.":
        "不适用于山嵛酸银：它的小晶粒使环宽超过仪器宽度。晶粒较大的标样（LaB₆、Si、CeO₂）才能给出分辨率。",
    "Not offered for an ordered mesophase: the size of its ordered domains widens its rings beyond the instrument's "
    "width. A calibrant of large crystallites (LaB₆, Si, CeO₂) gives the resolution.":
        "不适用于有序介观相：其有序畴的尺寸使环宽超过仪器宽度。晶粒较大的标样（LaB₆、Si、CeO₂）才能给出分辨率。",
    "Not offered: every ring is a shape misfit (asymmetric), so its FWHM is approximate. Fit a ring in Fit Peaks in "
    "a Window and type its FWHM as the instrument's.":
        "不提供：每个环的峰形都不符（不对称），FWHM 只是近似。请在“窗口内拟合峰”中拟合一个环，并把它的 FWHM 填作仪器宽度。",
    "1 resolution-limited peak far above the background kept as a ring": "1 个受分辨率限制、远高于背景的峰按衍射环保留",
    "FWHM = {low} Å⁻¹ (one fitted ring)": "FWHM = {low} Å⁻¹（拟合了一个环）",
    "1 peak fitted on the full-ring I(q) ({flagged} with a warning).": "在整环 I(q) 上拟合了 1 个峰（{flagged} 个有警告）。",
    "FWHM = {low} Å⁻¹ (one fitted ring), with the instrument's broadening; only a calibrant of large crystallites "
    "(LaB₆, Si, CeO₂) gives the instrument's resolution.":
        "FWHM = {low} Å⁻¹（拟合了一个环），包含仪器展宽；只有大晶粒的标样（LaB₆、Si、CeO₂）给出仪器的分辨率。",
    "FWHM {low} Å⁻¹ (1 ring)": "FWHM 为 {low} Å⁻¹（1 个环）",
    "1 peak ({flagged} with a warning)": "1 个峰（{flagged} 个有警告）",
    "FWHM {low} Å⁻¹": "FWHM 为 {low} Å⁻¹",
    "{count} resolution-limited peaks far above the background kept as rings":
        "{count} 个受分辨率限制、远高于背景的峰按衍射环保留",
    "each stands out in at least 80 % of the directions measured, as a powder ring does; hot pixels and zingers lie in "
    "one place":
        "每个峰在至少 80 % 的已测方向上都高出两侧，正如粉末环那样；热像素和宇宙射线只出现在一处",
    "FWHM = {low}–{high} Å⁻¹ across {count} fitted rings": "拟合的 {count} 个环的 FWHM = {low}–{high} Å⁻¹",
    "the instrument's broadening is not removed: only a calibrant of large crystallites (LaB₆, Si, CeO₂) gives the "
    "instrument's resolution (silver behenate's small crystallites widen its rings), and the Scherrer lengths of a "
    "sample are lower bounds (Analyze ▸ Fit Peaks in a Window removes a given instrumental FWHM)":
        "未扣除仪器展宽：只有大晶粒的标样（LaB₆、Si、CeO₂）给出仪器分辨率（山嵛酸银的小晶粒会使其环变宽），样品的 "
        "Scherrer 长度则是下限（分析 ▸ 窗口内拟合峰 可以扣除给定的仪器 FWHM）",
    "{total} peaks fitted on the full-ring I(q) ({flagged} with a warning).":
        "在整环 I(q) 上拟合了 {total} 个峰（{flagged} 个有警告）。",
    "FWHM = {low}–{high} Å⁻¹ across {count} fitted rings, with the instrument's broadening; only a calibrant of large "
    "crystallites (LaB₆, Si, CeO₂) gives the instrument's resolution.":
        "拟合的 {count} 个环的 FWHM = {low}–{high} Å⁻¹，含仪器展宽；只有大晶粒的标样（LaB₆、Si、CeO₂）给出仪器分辨率。",
    "{matched} of {total} peaks indexed to the phases given ({ambiguous} ambiguous).":
        "{total} 个峰中有 {matched} 个标定到给出的物相（{ambiguous} 个有歧义）。",
    "No phases given: name the material in Analyze ▸ Phases to index the rings.":
        "没有给出物相：在 分析 ▸ 物相 中给出材料即可标定这些环。",
    "No peak was found on the full-ring I(q).": "整环 I(q) 上没有找到峰。",
    "q, FWHM in Å⁻¹, d in Å. Sizes are Scherrer lower bounds (no instrumental width subtracted). A powder in "
    "transmission has no surface normal: no orientation is measured. Heights and areas are not corrected for solid "
    "angle or polarisation: compare them only between peaks close in q.":
        "q、FWHM 的单位为 Å⁻¹，d 的单位为 Å。尺寸是 Scherrer 下限（未扣除仪器宽度）。透射中的粉末没有表面法线：不测取向。"
        "峰高和面积未做立体角和偏振校正：只在 q 相近的峰之间比较。",
    "Powder rings": "粉末环",
    # Analyze ▸ Results, above the numbers without a model of a frame with powder rings (model_free_panel)
    "This frame shows {rings} complete sharp rings (a powder, calibrant or ordered mesophase): R_g and the Porod "
    "exponent describe particles, not Bragg rings. Run Automatic Analysis fits every ring's peak; Fit Peaks in a "
    "Window (Analyze menu) fits one.":
        "这一帧有 {rings} 个完整的锐环（粉末、标样或有序介观相）：R_g 和 Porod 指数描述的是颗粒，而不是布拉格环。"
        "运行自动分析会拟合每个环的峰；窗口内拟合峰（分析菜单）可拟合其中一个。",
    "{peaks} peaks ({flagged} with a warning)": "{peaks} 个峰（{flagged} 个有警告）",
    "FWHM {low}–{high} Å⁻¹": "FWHM 为 {low}–{high} Å⁻¹",
    "Peak widths": "峰宽",
    "FWHM {low}–{high} Å⁻¹ ({count} rings)": "FWHM {low}–{high} Å⁻¹（{count} 个环）",
    "The widths include the instrument's broadening. On a calibrant they are the instrument's resolution: give it in "
    "Analyze ▸ Fit Peaks in a Window to remove it from the widths and sizes of a sample's peaks.":
        "宽度含仪器展宽。对标样而言它就是仪器分辨率：在 分析 ▸ 窗口内拟合峰 中给出它，即可从样品峰的宽度和尺寸中扣除。",
    "L is a lower bound: the instrument widens every peak. Fit Peaks in a Window (Analyze menu) removes it when you "
    "give the instrument's FWHM, which a calibrant's peaks show.":
        "L 是下限：仪器会展宽每个峰。给出仪器的 FWHM（标样的峰就是它）后，窗口内拟合峰（分析菜单）会扣除它。",
    "calibrant check":
        "标样核对",
    "not checked":
        "未核对",
}
