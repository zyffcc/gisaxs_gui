"""Chinese for the ordered structure a set of Bragg peaks is consistent with (lamellae, cylinders, BCC, FCC, gyroid),
in the numbers without a model, in Fit Peaks in a Window and in the results of a GISAXS run."""

MESOPHASE_ZH = {
    "; ": "；",
    "consistent with {structure} ({ratios}): d{index} = {d} nm, {length} {a} nm":
        "与{structure}一致（{ratios}）：d{index} = {d} nm，{length} {a} nm",
    "{ratios} not seen (a form factor can extinguish reflections)": "未见 {ratios}（形状因子可使反射消光）",
    "also consistent with {structure} if {unseen} is too weak to see": "若 {unseen} 太弱而看不到，也与{structure}一致",
    "the maxima at q = {q} Å⁻¹ are not its reflections: weaker than {share} % of the strongest (a side lobe of the particles' form factor, or another phase)":
        "q = {q} Å⁻¹ 处的极大不是它的反射：弱于最强者的 {share} %（颗粒形状因子的旁瓣，或另一种相）",
    "the fitted rings at q = {q} Å⁻¹ are not its reflections (another phase, or weaker rings)":
        "q = {q} Å⁻¹ 处拟合的环不是它的反射（另一相，或较弱的环）",
    "the fitted rings at q = {q} Å⁻¹ are consistent with a second lamellar series, d = {d} nm from {count} orders at "
    "{ratios} (another phase, or in a calibrant an impurity)":
        "q = {q} Å⁻¹ 处拟合的环与第二个层状系列相符，d = {d} nm，来自 {ratios} 的 {count} 级（另一相，在标样中则为杂质）",
    "A reflection only one of them has decides: look at the 2D pattern, or measure to higher q.":
        "只有其中一种结构才有的反射可以判定：请看二维图样，或测到更高的 q。",
    "lamellae": "层状结构",
    "hexagonally packed cylinders": "六方堆积柱",
    "body-centred cubic spheres (BCC)": "体心立方堆积球（BCC）",
    "face-centred cubic spheres (FCC)": "面心立方堆积球（FCC）",
    "double gyroid (Ia3̄d)": "双连续 gyroid 相（Ia3̄d）",
    "period": "周期",
    "centre-to-centre distance": "柱心间距",
    "cubic lattice parameter": "立方晶格常数",
    "{count} maxima only: a structure needs at least three": "只有 {count} 个极大：判断结构至少需要三个",
    "the first maximum at q = {q} Å⁻¹ is an atomic reflection, not a mesophase's":
        "q = {q} Å⁻¹ 处的第一个极大是原子尺度的反射，不属于介观相",
    "the maxima at {ratios} × q₁ are no reflections of one structure (mixed phases, or a form factor)":
        "位于 {ratios} × q₁ 的极大不是同一种结构的反射（混合相，或形状因子）",
    "3 maxima at {ratios} fit {structure}, but three maxima fall on the close reflections of a cubic structure by "
    "chance: a fourth decides":
        "3 个极大位于 {ratios}，符合{structure}；但立方结构的反射很密，三个极大可能碰巧落在上面：第四个极大才能判定",
    "a cut along qy holds the in-plane spacings only: standing cylinders give 1:√3:2; standing lamellae and lying "
    "cylinders both give 1:2:3 (lying cylinders also have peaks off the Yoneda band); lamellae parallel to the "
    "substrate give none along qy (their peaks lie along qz)":
        "沿 qy 的切线只含面内间距：竖立的柱给出 1:√3:2；竖立的层状结构和平躺的柱都给出 1:2:3（平躺的柱在 Yoneda 带之外"
        "还有峰）；平行于基底的层状结构沿 qy 没有峰（它们的峰沿 qz）",
    # the results of a GISAXS run whose cut along qy names a structure (assistant/presentation/guided_glance.py)
    "Ordered structure": "有序结构",
    "{structure}: maxima at {ratios}, d{index} = {d} nm, {length} {a} nm":
        "{structure}：极大位于 {ratios}，d{index} = {d} nm，{length} {a} nm",
    "{structure}: maxima at {ratios}, {length} {a} nm": "{structure}：极大位于 {ratios}，{length} {a} nm",
    "The maxima of I(qy) stand at the ratios of this lattice's reflections: the cut is consistent with it, which does "
    "not prove it. Fit Peaks in a Window (Analyze menu) fits the reflections: the spacing with its uncertainty and the "
    "lateral coherence length L∥.":
        "I(qy) 的各极大位于这种晶格反射的比值上：切线与它一致，但这不是证明。“窗口内拟合峰”（分析菜单）拟合这些反射，"
        "给出间距及其不确定度和面内相干长度 L∥。",
    "Not fitted: Bragg reflections, which a particle model does not describe": "未拟合：这些是 Bragg 反射，颗粒模型描述不了",
    "Fit Peaks in a Window (Analyze menu) fits the reflections. If the maxima come from particles after all, choose "
    "the particle shape below and run again.":
        "“窗口内拟合峰”（分析菜单）拟合这些反射。如果这些极大其实来自颗粒，请在下方选择颗粒形状后再运行一次。",
    # Analyze ▸ Lattice (GISAXS): the reflections of an ordered film drawn on the image (bindings/lattice.py).
    "Lattice": "晶格",
    "Draw where the reflections of an ordered film (lamellae, cylinders, BCC or FCC spheres) appear, with refraction "
    "and the reflected channel": "画出有序薄膜（层状、柱状、BCC 或 FCC 球）的反射出现的位置，计入折射和反射通道",
    "Lattice of an Ordered Film": "有序薄膜的晶格",
    "Structure": "结构",
    "First spacing d₁": "第一间距 d₁",
    "d₁ of the first reflection: the lamellar period, d₁₀ of the cylinders, d₁₁₀ of BCC or d₁₁₁ of FCC (2π/q₁)":
        "第一个反射的 d₁：层状结构的周期、柱的 d₁₀、BCC 的 d₁₁₀ 或 FCC 的 d₁₁₁（2π/q₁）",
    "Spacing normal ÷ in plane": "法向间距 ÷ 面内间距",
    "The lattice's spacing normal to the substrate divided by its spacing in the plane: below 1 for a film that shrank "
    "on drying or calcination. d₁ is the spacing before it shrank, s·d₁ the one normal to the substrate; the spots "
    "move to q_z / s": "晶格垂直于衬底的间距除以面内间距：薄膜在干燥或煅烧时收缩则小于 1。d₁ 是收缩前的间距，s·d₁ "
    "是垂直于衬底的间距；衍射点移到 q_z / s",
    "spacing normal to the substrate s·d₁ = {d} nm": "垂直于衬底的间距 s·d₁ = {d} nm",
    "Tick T or R to draw the reflections.": "勾选 T 或 R 才会画出反射。",
    "as Mask & corrections": "同掩膜与校正",
    "Critical angle of the film, which refracts the scattered waves; at 0 the one of Mask & corrections ▸ Refraction "
    "in the film, if ticked": "薄膜的临界角，它使散射波折射；为 0 时取掩膜与校正 ▸ 薄膜内的折射中的值（若已勾选）",
    "T: scattered from the incident wave (filled)": "T：由入射波散射（实心）",
    "R: scattered from the wave the substrate reflected (hollow)": "R：由衬底反射的波散射（空心）",
    "Each spot and Bragg sheet appears twice: R lies about 2 k_z,i higher in q_z than T (the distorted-wave Born "
    "approximation)": "每个衍射点和布拉格片都出现两次：R 比 T 在 q_z 上高约 2 k_z,i（畸变波玻恩近似）",
    "Show on the image and the cuts": "显示在图像和切线上",
    "Reflection index": "反射指数",
    "q∥ (Å⁻¹)": "q∥（Å⁻¹）",
    "qz in the film (Å⁻¹)": "薄膜内的 qz（Å⁻¹）",
    "qz of T (Å⁻¹)": "T 的 qz（Å⁻¹）",
    "qz of R (Å⁻¹)": "R 的 qz（Å⁻¹）",
    "αf of T (°)": "T 的 αf（°）",
    "αf of R (°)": "R 的 αf（°）",
    "Lamellae parallel to the substrate": "平行于衬底的层状结构",
    "Lamellae standing on the substrate": "垂直立于衬底的层状结构",
    "Cylinders lying in the plane, (10) parallel to the substrate": "平躺在面内的柱，(10) 平行于衬底",
    "Cylinders standing on the substrate": "垂直立于衬底的柱",
    "Spheres, BCC, (110) parallel to the substrate": "球，BCC，(110) 平行于衬底",
    "Spheres, FCC, (111) parallel to the substrate": "球，FCC，(111) 平行于衬底",
    "Lamellae, parallel": "层状，平行",
    "Lamellae, standing": "层状，直立",
    "Cylinders, lying": "柱，平躺",
    "Cylinders, standing": "柱，直立",
    "a = {a} nm, the {length}": "a = {a} nm，即{length}",
    "αi = {incidence}°; αc of the film = {critical}° ({source}).": "αi = {incidence}°；薄膜的 αc = {critical}°（{source}）。",
    "{label} (rod)": "{label}（棒）",
    "{label} (sheet)": "{label}（片）",
    "{label} (ring, top)":
        "{label}（环，顶部）",
    "Lamellae, every orientation (rings)":
        "层状，各种取向（环）",
    "Cylinders, hexagonally packed, every orientation (rings)":
        "六方堆积的柱，各种取向（环）",
    "Spheres, BCC, every orientation (rings)":
        "球，BCC，各种取向（环）",
    "Spheres, FCC, every orientation (rings)":
        "球，FCC，各种取向（环）",
    "Double gyroid, every orientation (rings)":
        "双连续 gyroid 相，各种取向（环）",
    "Lamellae, rings":
        "层状，环",
    "Cylinders, rings":
        "柱，环",
    "BCC, rings":
        "BCC，环",
    "FCC, rings":
        "FCC，环",
    "Gyroid, rings":
        "Gyroid，环",
    "Set from the rings indexed on this frame (Results ▸ Rod or ring): {structure}, d₁ = {d} nm, with the film's αc = {critical}°.":
        "由当前帧上已指标化的环设定（结果 ▸ 棒还是环）：{structure}，d₁ = {d} nm，薄膜的 αc = {critical}°。",
    "Set from the rings suggested on this frame: {structure}, d₁ = {d} nm, taking αc = {critical}° (the film's critical angle is not set): compare the drawn rings with the image.":
        "由当前帧上推测的环设定：{structure}，d₁ = {d} nm，取 αc = {critical}°（薄膜的临界角尚未设置）：请把画出的环与图像对照。",
    "Set from the rings suggested on this frame: {structure}, d₁ = {d} nm, taking αc = {critical}°, at which they index (not the film's αc of {set}°): compare the drawn rings with the image.":
        "由当前帧上推测的环设定：{structure}，d₁ = {d} nm，取能使它们指标化的 αc = {critical}°（不是薄膜的 αc = {set}°）：请把画出的环与图像对照。",
    "Set from the rings indexed on this frame (Results ▸ Rod or ring): {structure}, d₁ = {d} nm (independent of αi and αc); drawn at the film's αc = {critical}°. Rings drawn away from those in the image point to an αi or αc that is off.":
        "由当前帧上已指标化的环设定（结果 ▸ 棒还是环）：{structure}，d₁ = {d} nm，与 αi 和 αc 都无关；按薄膜的 αc = {critical}° 画出。画出的环若偏离图像中的环，说明 αi 或 αc 有偏差。",
    "Set from the rings indexed on this frame (Results ▸ Rod or ring): {structure}, d₁ = {d} nm (independent of αi and αc); drawn at αc = {critical}°, the exit angle of the cut's band (the film's critical angle is not set). Rings drawn away from those in the image point to an αi or αc that is off.":
        "由当前帧上已指标化的环设定（结果 ▸ 棒还是环）：{structure}，d₁ = {d} nm，与 αi 和 αc 都无关；按 αc = {critical}° 画出，即切线所在带的出射角（薄膜的临界角尚未设置）。画出的环若偏离图像中的环，说明 αi 或 αc 有偏差。",
    "Each reflection is a ring of radius |q| in the film, T solid and R dashed; the table gives the top of each ring (q∥ = 0, qz in the film = |q|).":
        "每个反射是薄膜内半径为 |q| 的环，T 为实线、R 为虚线；表中给出每个环的顶部（q∥ = 0，薄膜内的 qz = |q|）。",
    "Refine from the Frame needs spots: for rings take d₁ from Results ▸ Rod or ring, which indexes them in |q|.":
        "“从帧精修”需要斑点：环的 d₁ 请取自结果 ▸ 棒还是环，那里按 |q| 给环做指标化。",
    "The T and R positions need αi: enter αi first.": "T 和 R 的位置需要 αi：请先输入 αi。",
    "Positions only: the intensities depend on the particles' form factor and are not computed; a reflection can be "
    "missing where the form factor has a minimum.":
        "只给出位置：强度取决于颗粒的形状因子，这里不计算；在形状因子的极小处，反射可能看不到。",
    "αc = 0 (vacuum): give the film's αc here, or tick Mask & corrections ▸ Refraction in the film, to include "
    "refraction.": "αc = 0（真空）：要计入折射，请在这里给出薄膜的 αc，或勾选掩膜与校正 ▸ 薄膜内的折射。",
    "αi ≤ αc of the film: the incident wave does not enter the film (evanescent), and T and R coincide.":
        "αi ≤ 薄膜的 αc：入射波不进入薄膜（倏逝波），T 和 R 重合。",
    "rod or ring not determined: the rod above q_z = {qz} Å⁻¹ is weak ({z} standard errors above the background)":
        "棒还是环未确定：q_z = {qz} Å⁻¹ 以上的棒很弱（高出背景 {z} 个标准误差）",
    "rod or ring not determined: the maximum lies within {limit} widths of q_y = 0, too close to the specular rod":
        "棒还是环未确定：极大离 q_y = 0 不到 {limit} 个宽度，离镜面棒太近",
    "rod or ring not determined: the frame does not reach q_z = {qz} Å⁻¹, above the top of every ring through the maximum":
        "棒还是环未确定：帧没有达到 q_z = {qz} Å⁻¹，即经过该极大的每一个环的顶端以上",
    "rod or ring not determined: too few rows above q_z = {qz} Å⁻¹ cover the maximum and both its sides (gaps or mask)":
        "棒还是环未确定：q_z = {qz} Å⁻¹ 以上同时覆盖该极大及其两侧的行太少（缝隙或掩膜）",
    "rod or ring not determined: above q_z = {qz} Å⁻¹ the frame is too faint to rule out a rod (one with a quarter of the contrast of the maximum on the cut would be lost in the noise)":
        "棒还是环未确定：q_z = {qz} Å⁻¹ 以上帧太暗，不能排除有棒（对比度为切线上极大四分之一的棒会淹没在噪声里）",
    "rod or ring not determined: the maximum could not be measured in the rows of the horizontal cut, against which a missing rod above q_z = {qz} Å⁻¹ is judged":
        "棒还是环未确定：在水平切线的各行中测不出该极大，而判断 q_z = {qz} Å⁻¹ 以上是否没有棒要以它为准",
    "no rod above q_z = {low} Å⁻¹, where every ring through the maximum has ended. The structure may take every orientation, a ring or arcs in the image (then its length scale is 2π/|q| = {d} nm, from the vacuum q_z of the cut; set the film's critical angle for its own), or the rod may fade there in the form factor of the film or the particles: compare with the image":
        "q_z = {low} Å⁻¹ 以上没有棒，经过该极大的每一个环在那里都已结束。结构可能取各种取向，图中为环或弧（那时其长度尺度为 2π/|q| = {d} nm，用的是切线的真空 q_z；设置薄膜的临界角可得其自身的值），也可能棒在那里随薄膜或颗粒的形状因子变弱：请与图像对照",
    "rod or ring not determined: above q_z = {qz} Å⁻¹ the intensity at the maximum's q_y lies in part of the range or on one side of the specular rod only: a spot or a streak, not a rod. Compare with the image":
        "棒还是环未确定：在 q_z = {qz} Å⁻¹ 以上，该极大 q_y 处的强度只出现在范围的一部分或镜面棒的一侧：是一个斑点或一条条纹，不是棒。请与图像对照",
    "a rod: the maximum at |q_y| = {q} Å⁻¹ continues from q_z = {low} to {high} Å⁻¹, above the top of every ring through it (|q| = {radius} Å⁻¹): the structure is arranged in the plane of the film (domains standing on the substrate, a layer of particles), and its length scale is 2π/q_y":
        "棒：|q_y| = {q} Å⁻¹ 处的极大从 q_z = {low} 延续到 {high} Å⁻¹，高于经过它的每一个环的顶端（|q| = {radius} Å⁻¹）：结构排列在薄膜平面内（立于衬底的畴、一层颗粒），其长度尺度为 2π/q_y",
    "no rod above q_z = {low} Å⁻¹, where every ring through the maximum has ended. The structure may take every orientation, a ring or arcs in the image (then its length scale is 2π/|q| = {d} nm), or the rod may fade there in the form factor of the film or the particles: compare with the image":
        "q_z = {low} Å⁻¹ 以上没有棒，经过该极大的每一个环在那里都已结束。结构可能取各种取向，图中为环或弧（那时其长度尺度为 2π/|q| = {d} nm），也可能棒在那里随薄膜或颗粒的形状因子变弱：请与图像对照",
    "no rod above q_z = {low} Å⁻¹, where every ring through the maximum has ended. The structure may take every orientation, a ring or arcs in the image (then its length scale 2π/|q| is {low_d}–{high_d} nm for a film αc from 0 to {critical}°, the largest the cut allows; set the film's critical angle for one value), or the rod may fade there in the form factor of the film or the particles: compare with the image":
        "q_z = {low} Å⁻¹ 以上没有棒，经过该极大的每一个环在那里都已结束。结构可能取各种取向，图中为环或弧（那时其长度尺度 2π/|q| 在薄膜 αc 从 0 到切线所允许的最大值 {critical}° 时为 {low_d}–{high_d} nm；设置薄膜的临界角可得一个值），也可能棒在那里随薄膜或颗粒的形状因子变弱：请与图像对照",
    "Rod or ring":
        "棒还是环",
    "no rod above q_z = {qz} Å⁻¹; for rings 2π/|q| = {d} nm: compare with the image":
        "q_z = {qz} Å⁻¹ 以上没有棒；若为环，2π/|q| = {d} nm：请与图像对照",
    "no rod above q_z = {qz} Å⁻¹; for rings 2π/|q| = {low_d}–{high_d} nm: compare with the image":
        "q_z = {qz} Å⁻¹ 以上没有棒；若为环，2π/|q| = {low_d}–{high_d} nm：请与图像对照",
    "rings (every orientation): no rod above q_z = {qz} Å⁻¹":
        "环（各种取向）：q_z = {qz} Å⁻¹ 以上没有棒",
    "no rod above q_z = {qz} Å⁻¹; rings of {structure} if the film's αc is about {critical}°: set it to confirm":
        "q_z = {qz} Å⁻¹ 以上没有棒；若薄膜的 αc 约为 {critical}°，则为{structure}的环：请设置它来确认",
    "no rod above q_z = {qz} Å⁻¹; rings of {structure} if the film's αc is about {critical}°, not {set}°: check αc":
        "q_z = {qz} Å⁻¹ 以上没有棒；若薄膜的 αc 约为 {critical}°（而不是 {set}°），则为{structure}的环：请检查 αc",
    "rings: no rod above q_z = {low} Å⁻¹, and the maxima index one lattice in |q| = (q_y² + q′_z²)^½, with q′_z = {qz} ± {qz_err} Å⁻¹ of the cut in the film at αc {critical}°; an αc 0.01° higher changes d{index} by {shift} nm":
        "环：q_z = {low} Å⁻¹ 以上没有棒，这些极大在 |q| = (q_y² + q′_z²)^½ 中可指标化为同一晶格，其中 q′_z = {qz} ± {qz_err} Å⁻¹ 是切线在薄膜内（αc = {critical}°）的值；αc 高 0.01° 时 d{index} 变化 {shift} nm",
    "rings: no rod above q_z = {low} Å⁻¹, and the maxima index one lattice in |q| = (q_y² + q′_z²)^½ with one q′_z = {qz} ± {qz_err} Å⁻¹ fitted to them, so that neither αi nor the film's αc enters d{index}":
        "环：q_z = {low} Å⁻¹ 以上没有棒，这些极大在 |q| = (q_y² + q′_z²)^½ 中可指标化为同一晶格，所用的同一个 q′_z = {qz} ± {qz_err} Å⁻¹ 由它们拟合得到，因此 d{index} 与 αi 和薄膜的 αc 都无关",
    "no rod above q_z = {low} Å⁻¹, and the maxima index one lattice as rings in |q| if the film's αc is about {critical}°, the middle of the cut's band ({shift} nm in d{index} per 0.01° of αc): set the film's critical angle to confirm":
        "q_z = {low} Å⁻¹ 以上没有棒；若薄膜的 αc 约为 {critical}°（切线所在带的中部），这些极大在 |q| 中可指标化为同一晶格的环（αc 每变 0.01°，d{index} 变化 {shift} nm）：请设置薄膜的临界角来确认",
    "no rod above q_z = {low} Å⁻¹; the maxima index no lattice in |q| at the film's αc of {set}°, but index one as rings if it is about {critical}°, the middle of the cut's band ({shift} nm in d{index} per 0.01° of αc): check the film's critical angle":
        "q_z = {low} Å⁻¹ 以上没有棒；在薄膜的 αc = {set}° 下，这些极大在 |q| 中不能指标化为任何晶格，但若 αc 约为 {critical}°（切线所在带的中部），则可指标化为同一晶格的环（αc 每变 0.01°，d{index} 变化 {shift} nm）：请检查薄膜的临界角",
    "rings of {structure} ({ratios} in |q|, film αc {critical}°): d{index} = {d} nm, {length} {a} nm":
        "{structure}的环（|q| 中为 {ratios}，薄膜 αc {critical}°）：d{index} = {d} nm，{length} {a} nm",
    "rings of {structure} ({ratios} in |q|) if the film's αc is about {critical}°: d{index} = {d} nm, {length} {a} nm":
        "{structure}的环（|q| 中为 {ratios}），若薄膜的 αc 约为 {critical}°：d{index} = {d} nm，{length} {a} nm",
    "rings of {structure} ({ratios} in |q|) if the film's αc is about {critical}°, not {set}°: d{index} = {d} nm, {length} {a} nm":
        "{structure}的环（|q| 中为 {ratios}），若薄膜的 αc 约为 {critical}°（而不是 {set}°）：d{index} = {d} nm，{length} {a} nm",
    "rings of {structure} ({ratios} in |q|): d{index} = {d} nm, {length} {a} nm":
        "{structure}的环（|q| 中为 {ratios}）：d{index} = {d} nm，{length} {a} nm",
    "rings: domains of every orientation, whose spacings are 2π/|q|, not 2π/q_y of the cut's maximum":
        "环：各种取向的畴，其间距为 2π/|q|，而不是切线极大的 2π/q_y",
    "the strongest maximum of the cut, which for rings is not a spacing: the rings (below) give d and the lattice length from 2π/|q| of all their reflections":
        "切线上最强的极大，对环来说它不是间距：环（见下）由其全部反射的 2π/|q| 给出 d 和晶格长度",
    "the maxima of the cut are rings of an ordered structure (domains of every orientation), which a particle model does not describe; if they come from particles after all, choose the particle shape and run again":
        "切线上的极大是有序结构的环（各种取向的畴），颗粒模型描述不了；如果它们其实来自颗粒，请选择颗粒形状后再运行",
    "no rod continues above the rings through the cut's maximum, and its maxima stand at the ratios of one lattice's reflections in |q| = (q_y² + q′_z²)^½: domains of every orientation, whose spacings are 2π/|q| (Physics and Methods 8.4)":
        "经过切线极大的环以上没有棒延续，而且这些极大在 |q| = (q_y² + q′_z²)^½ 中位于同一晶格反射的比值上：各种取向的畴，其间距为 2π/|q|（《物理与方法》8.4 节）",
    "the rings are read at αc = {critical}°, the middle of the cut's band; the film's own αc changes d{index} by {shift} nm per 0.01°":
        "环是在 αc = {critical}°（切线所在带的中部）下读出的；薄膜自身的 αc 每变 0.01°，d{index} 变化 {shift} nm",
    "Give the film's critical angle in Analyze (Mask & corrections ▸ Corrections ▸ Refraction in the film, αc): Results then read the rings at it.":
        "请在分析中给出薄膜的临界角（掩膜与校正 ▸ 校正 ▸ 薄膜内的折射，αc）：结果随后按它读出环。",
    "the maxima index no lattice at the film's αc of {set}°: the rings are read at αc = {critical}°, the middle of the cut's band; the film's own αc changes d{index} by {shift} nm per 0.01°":
        "在薄膜的 αc = {set}° 下，这些极大不能指标化为任何晶格：环是在 αc = {critical}°（切线所在带的中部）下读出的；薄膜自身的 αc 每变 0.01°，d{index} 变化 {shift} nm",
    "Check the film's critical angle in Analyze (Mask & corrections ▸ Corrections ▸ Refraction in the film, αc): its material, density and the X-ray energy.":
        "请在分析中检查薄膜的临界角（掩膜与校正 ▸ 校正 ▸ 薄膜内的折射，αc）：它的材料、密度以及 X 射线能量。",
    "The maxima stand at the ratios of this lattice's reflections in |q| = (q_y² + q′_z²)^½, and no rod continues above the rings through the first: domains of every orientation, consistent with this lattice, which does not prove it. The ± joins the maxima's positions and the spread of q′_z over the cut's rows.":
        "这些极大位于该晶格反射在 |q| = (q_y² + q′_z²)^½ 中的比值上，且经过第一个极大的环以上没有棒延续：各种取向的畴，与该晶格相符，但这不能证明它。± 综合了极大的位置和 q′_z 在切线各行上的分布。",
    "Without the film's critical angle the rings are read at αc = the middle of the cut's band: set it (Mask & corrections ▸ Corrections ▸ Refraction in the film, αc) to confirm them.":
        "没有薄膜的临界角时，环按 αc = 切线所在带的中部读出：请设置它（掩膜与校正 ▸ 校正 ▸ 薄膜内的折射，αc）来确认。",
    "The maxima index no lattice at the film's αc in Refraction in the film, so the rings are read at αc = the middle of the cut's band: check that αc (Mask & corrections ▸ Corrections ▸ Refraction in the film).":
        "在“薄膜内的折射”中给出的薄膜 αc 下，这些极大不能指标化为任何晶格，因此环按 αc = 切线所在带的中部读出：请检查这个 αc（掩膜与校正 ▸ 校正 ▸ 薄膜内的折射）。",
    "Not fitted: rings of an ordered structure, which a particle model does not describe":
        "未拟合：这些是有序结构的环，颗粒模型描述不了",
    "If the maxima come from particles after all, choose the particle shape below and run again.":
        "如果这些极大其实来自颗粒，请在下方选择颗粒形状后再运行。",
    "a rod at q_z = {low}–{high} Å⁻¹: ordered in the plane (standing domains or one layer), length from q_y":
        "在 q_z = {low}–{high} Å⁻¹ 见到棒：在膜平面内有序（竖立的畴或单层颗粒），长度由 q_y 得到",
    "A rod keeps its q_y up the frame: the structure is arranged in the plane of the film (domains standing on the substrate with every rotation about its normal, or a layer of particles), and its length scale is 2π/q_y. A ring keeps |q|: the structure takes every orientation, and its length scale is 2π/|q|. The rod is looked for above every ring through the maximum, row by row against a smooth background (Physics and Methods 8.4).":
        "棒沿帧向上保持 q_y：结构排列在薄膜平面内（立于衬底、绕法线取所有转角的畴，或一层颗粒），其长度尺度为 2π/q_y。环保持 |q|：结构取各种取向，其长度尺度为 2π/|q|。在经过该极大的每一个环以上逐行对照平滑背景寻找棒（《物理与方法》8.4 节）。",
    "Set from the horizontal cut of this frame, taking the standing orientation (compare the rods with the image): "
    "{structure}, d₁ = 2π/q₁ = {d} nm.":
        "由本帧的水平切线设定，取垂直立着的取向（请把棒与图像对照）：{structure}，d₁ = 2π/q₁ = {d} nm。",
    "The horizontal cut of this frame names no structure: d₁ = 2π/q* = {d} nm from its maximum. Choose the structure: its reflections are then drawn on the image and the cuts.":
        "本帧的水平切线认不出结构：d₁ = 2π/q* = {d} nm 取自它的极大。请选择结构，之后它的反射会画在图像和切线上。",
    "None of these reflections lies on the frame: check d₁ (in nm) and the structure.":
        "这些反射都不在帧上：请检查 d₁（单位 nm）和结构。",
    "given here": "在此给出",
    "Mask & corrections ▸ Refraction in the film": "掩膜与校正 ▸ 薄膜内的折射",
    "none": "无",
    "{structure}, d₁ = {d} nm": "{structure}，d₁ = {d} nm",
    "{structure}, d₁ = {d} nm, αc = {critical}°": "{structure}，d₁ = {d} nm，αc = {critical}°",
    "{label}  q∥ = {q_parallel} Å⁻¹, qz = {qz} Å⁻¹ ({channel})": "{label}  q∥ = {q_parallel} Å⁻¹，qz = {qz} Å⁻¹（{channel}）",
    "T: scattered from the incident wave": "T：由入射波散射",
    "R: scattered from the wave the substrate reflected": "R：由衬底反射的波散射",
    "{tip}; {gap} Å⁻¹ inside the missing wedge, seen through the width of the spot":
        "{tip}；位于缺失楔内 {gap} Å⁻¹，靠衍射点的宽度可见",
    # Analyze ▸ Lattice ▸ Refine from the Frame (application/lattice_refine.py, lattice_dialog.py).
    "Refine from the Frame": "从帧精修",
    "Find the spots drawn on the frame and fit d₁ and s (and αc, if ticked) to their positions; start with the drawn "
    "spots near the bright ones (d₁ and s within about 10 %)":
        "在帧上找到画出的衍射点，用它们的位置拟合 d₁ 和 s（勾选时还有 αc）；先让画出的衍射点靠近亮点（d₁ 和 s 相差约 10 % 以内）",
    "Also fit αc": "同时拟合 αc",
    "αc moves the spots up as a smaller s does; it is fitted only when T and R spots of two rows or more are found, and "
    "kept when the two cannot be told apart":
        "αc 和较小的 s 一样会把衍射点往上移；只有找到两行以上的 T 和 R 衍射点时才拟合它，两者分不开时保持不变",
    "Put the refined values in the fields above": "把精修得到的值填进上面的输入框",
    "Put back the values from before Apply": "恢复应用之前的值",
    "Looking for the spots drawn on the frame…": "正在帧上寻找画出的衍射点……",
    "Undo": "撤销",
    "{values}.": "{values}。",
    "s = {scale}: the spacing normal to the substrate is {normal} nm, {change} % {way} than in the plane":
        "s = {scale}：垂直于衬底的间距是 {normal} nm，比面内{way} {change} %",
    "s changes by {change} for +0.01° of αi": "αi 每增加 0.01°，s 变化 {change}",
    "αc of the film {critical}° kept: s changes by {change} for +0.01° of αc and by {incidence} for +0.01° of αi":
        "薄膜的 αc 保持 {critical}°：αc 每增加 0.01°，s 变化 {change}；αi 每增加 0.01°，s 变化 {incidence}",
    "smaller": "小",
    "larger": "大",
    "a = {a} nm, the {length} in the plane": "a = {a} nm，即面内的{length}",
    "typed in this window": "在此窗口中输入",
    "set from this frame, as said above": "由当前帧设定，见上文",
    "the film's αc set in Analyze, as said above": "分析页中设置的薄膜 αc，见上文",
    "Apply puts these values in the fields and moves the drawn spots.": "“应用”把这些值填进输入框，并移动画出的衍射点。",
    "Applied: the fields and the drawn spots hold these values.": "已应用：输入框和画出的衍射点都已是这些值。",
    "These spots can fix αc as well: tick Also fit αc and refine again.":
        "这些衍射点也能确定 αc：勾选“同时拟合 αc”，再精修一次。",
    "αc of the film = {critical}°": "薄膜的 αc = {critical}°",
    "αc of the film {critical}° kept: s changes by {change} for +0.01° of αc":
        "薄膜的 αc 保持 {critical}°：αc 每增加 0.01°，s 变化 {change}",
    "From {used} of the {drawn} spots drawn off the specular rod ({t} T, {r} R), RMS {rms} px ({share} % of the "
    "distance between neighbouring spots).":
        "来自镜面反射杆以外画出的 {drawn} 个衍射点中的 {used} 个（{t} 个 T，{r} 个 R），RMS {rms} px（相邻衍射点距离的 {share} %）。",
    "From {used} of the {drawn} spots drawn off the specular rod ({t} T, {r} R; {out} left out, far from the fit), RMS "
    "{rms} px ({share} % of the distance between neighbouring spots).":
        "来自镜面反射杆以外画出的 {drawn} 个衍射点中的 {used} 个（{t} 个 T，{r} 个 R；{out} 个离拟合太远，已舍去），"
        "RMS {rms} px（相邻衍射点距离的 {share} %）。",
    "higher": "高",
    "lower": "低",
    "{label} {channel}: maximum used by Refine from the Frame": "{label} {channel}：从帧精修用到的极大值",
    "Refine from the Frame needs spots: for standing lamellae and standing cylinders take d₁ from q* in Results, for "
    "lamellae parallel to the substrate from the peaks of the vertical cut.":
        "从帧精修需要衍射点：垂直立于衬底的层状结构和柱，请从结果中的 q* 得到 d₁；平行于衬底的层状结构，请从垂直切线的峰得到。",
    "Found {found} of the {drawn} spots drawn, {needed} needed: move the drawn spots onto the bright ones with d₁ and "
    "s first, then refine again.":
        "画出的 {drawn} 个衍射点中只找到 {found} 个，至少需要 {needed} 个：先用 d₁ 和 s 把画出的衍射点移到亮点上，再精修。",
    "The fit did not settle ({names} at the edge of the range or not fixed by these spots): bring the drawn spots "
    "nearer with d₁ and s, then refine again.":
        "拟合没有收敛（{names} 停在范围的边上，或这些衍射点确定不了它）：请用 d₁ 和 s 把画出的衍射点移近，再精修。",
    "αc kept at {critical}°: its fit ran to the edge of 0–αi or is not fixed by these spots.":
        "αc 保持 {critical}°：它的拟合跑到了 0–αi 的边上，或这些衍射点确定不了它。",
    "Of the lowest spots drawn ({labels}) fewer than half are on maxima of the frame: check the structure, d₁ and s, "
    "or αi in Geometry.":
        "画出的最低阶衍射点（{labels}）中不到一半落在帧的极大值上：请检查结构、d₁ 和 s，或“几何”中的 αi。",
    "The spots found lie {rms} px from the fitted lattice on average, {share} % of the spacing between spots: the film "
    "may have another structure, a spacing far from the one set, or another αc (tick Also fit αc).":
        "找到的衍射点平均离拟合的晶格 {rms} px，是衍射点间距的 {share} %：薄膜可能是另一种结构，间距与所设的相差很远，"
        "或 αc 不同（勾选“同时拟合 αc”）。",
    "At least as many spots of the frame lie away from the spots drawn ({count}, one at x = {x}, y = {y} px) as on "
    "them ({used}): the film has another structure, or the spacing is far from the one set.":
        "帧上离画出的衍射点很远的衍射点（{count} 个，其中一个在 x = {x}、y = {y} px）不少于落在上面的（{used} 个）："
        "薄膜是另一种结构，或间距与所设的相差很远。",
    "At least as many spots of the frame lie away from the spots drawn ({count}, one at x = {x}, y = {y} px) as on "
    "them ({used}): BCC (110) gives every spot of lying cylinders and more; try it.":
        "帧上离画出的衍射点很远的衍射点（{count} 个，其中一个在 x = {x}、y = {y} px）不少于落在上面的（{used} 个）："
        "BCC (110) 给出平躺的柱的全部衍射点，而且更多；请试试它。",
    "The spots on the left of the beam lie {offset} px {way} than their partners on the right, so no lattice fits both "
    "sides: check the beam centre and the sample roll in Geometry, then refine again.":
        "光束左边的衍射点比右边对应的衍射点{way} {offset} px，没有一个晶格能同时拟合两边：请检查“几何”中的光束中心和样品滚转，再精修。",
    "No T spots stand out on the frame: only R spots were used.": "帧上没有显出 T 衍射点：只用了 R 衍射点。",
    "No R spots stand out on the frame (the substrate reflects little at this αi): only T spots were used.":
        "帧上没有显出 R 衍射点（在这个 αi 下衬底反射很少）：只用了 T 衍射点。",
    "The T spots fall on or next to R spots on this frame: only R spots were used.":
        "这一帧上 T 衍射点落在 R 衍射点上或紧挨着：只用了 R 衍射点。",
    "The R spots fall on or next to T spots on this frame: only T spots were used.":
        "这一帧上 R 衍射点落在 T 衍射点上或紧挨着：只用了 T 衍射点。",
    "The spots of the row of {label} lie {offset} px {way} than the fit puts them: either neighbouring spots were "
    "taken for them (bring the drawn spots nearer with d₁ and s), or the film's αc is off (set it, or tick Also fit "
    "αc); then refine again.":
        "{label} 所在那一行的衍射点比拟合给出的位置{way} {offset} px：要么相邻的衍射点被当成了它们（请用 d₁ 和 s 把画出的"
        "衍射点移近），要么薄膜的 αc 不对（请设置它，或勾选“同时拟合 αc”）；然后再精修。",
    "s kept at {scale}: the spots found lie in fewer than two rows.": "s 保持 {scale}：找到的衍射点不到两行。",
    "αc kept at {critical}°: it moves the spots as s does (correlation {correlation}).":
        "αc 保持 {critical}°：它和 s 对衍射点的移动一样（相关系数 {correlation}）。",
    "αc kept at {critical}°: fitting it needs T spots of two rows and three R spots at least.":
        "αc 保持 {critical}°：拟合它至少需要两行 T 衍射点和三个 R 衍射点。",
    "The spots on the left of the beam lie {offset} px {way} than their partners on the right: check the beam centre "
    "and the sample roll in Geometry.":
        "光束左边的衍射点比右边对应的衍射点{way} {offset} px：请检查“几何”中的光束中心和样品滚转。",
    "± from the scatter of the spot positions only: distance, wavelength, αi and a fixed αc are taken as exact. d₁ "
    "grows with the distance and the wavelength (1 % in either, about 1 % in d₁); s hardly changes with them.":
        "± 只来自衍射点位置的离散：距离、波长、αi 和固定的 αc 都当作精确值。d₁ 随距离和波长增大（任一个变 1 %，d₁ 约变 "
        "1 %）；s 几乎不随它们变。",
    "{count} spots of the frame lie away from every spot drawn (one at x = {x}, y = {y} px): a structure with more "
    "spots, a second one, or another αc of the film (which moves R more than T) may explain them.":
        "帧上有 {count} 个衍射点离画出的每个衍射点都很远（其中一个在 x = {x}、y = {y} px）：衍射点更多的结构、第二种结构，"
        "或薄膜的另一个 αc（它移动 R 比移动 T 多）可能解释它们。",
    "{count} spots of the frame lie away from every spot drawn (one at x = {x}, y = {y} px): BCC (110) gives every spot "
    "of lying cylinders and more; try it.":
        "帧上有 {count} 个衍射点离画出的每个衍射点都很远（其中一个在 x = {x}、y = {y} px）：BCC (110) 给出平躺的柱的全部衍射点，而且更多；请试试它。",
}

__all__ = ["MESOPHASE_ZH"]
