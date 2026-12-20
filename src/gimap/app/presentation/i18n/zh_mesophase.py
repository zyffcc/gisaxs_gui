"""Chinese for the ordered structure a set of Bragg peaks is consistent with (lamellae, cylinders, BCC, FCC, gyroid),
in the numbers without a model, in Fit Peaks in a Window and in the results of a GISAXS run."""

MESOPHASE_ZH = {
    "; ": "；",
    "consistent with {structure} ({ratios}): d{index} = {d} nm, {length} {a} nm":
        "与{structure}一致（{ratios}）：d{index} = {d} nm，{length} {a} nm",
    "{ratios} not seen (a form factor can extinguish reflections)": "未见 {ratios}（形状因子可使反射消光）",
    "also consistent with {structure} if {unseen} is too weak to see": "若 {unseen} 太弱而看不到，也与{structure}一致",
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
    "The T and R positions need αi: enter αi first.": "T 和 R 的位置需要 αi：请先输入 αi。",
    "Positions only: the intensities depend on the particles' form factor and are not computed; a reflection can be "
    "missing where the form factor has a minimum.":
        "只给出位置：强度取决于颗粒的形状因子，这里不计算；在形状因子的极小处，反射可能看不到。",
    "αc = 0 (vacuum): give the film's αc here, or tick Mask & corrections ▸ Refraction in the film, to include "
    "refraction.": "αc = 0（真空）：要计入折射，请在这里给出薄膜的 αc，或勾选掩膜与校正 ▸ 薄膜内的折射。",
    "αi ≤ αc of the film: the incident wave does not enter the film (evanescent), and T and R coincide.":
        "αi ≤ 薄膜的 αc：入射波不进入薄膜（倏逝波），T 和 R 重合。",
    "None of these reflections lies on the frame: check d₁ (in nm) and the structure.":
        "这些反射都不在帧上：请检查 d₁（单位 nm）和结构。",
    "given here": "在此给出",
    "Mask & corrections ▸ Refraction in the film": "掩膜与校正 ▸ 薄膜内的折射",
    "none": "无",
    "{structure}, d₁ = {d} nm": "{structure}，d₁ = {d} nm",
    "{label}  q∥ = {q_parallel} Å⁻¹, qz = {qz} Å⁻¹ ({channel})": "{label}  q∥ = {q_parallel} Å⁻¹，qz = {qz} Å⁻¹（{channel}）",
    "T: scattered from the incident wave": "T：由入射波散射",
    "R: scattered from the wave the substrate reflected": "R：由衬底反射的波散射",
    "{tip}; {gap} Å⁻¹ inside the missing wedge, seen through the width of the spot":
        "{tip}；位于缺失楔内 {gap} Å⁻¹，靠衍射点的宽度可见",
}

__all__ = ["MESOPHASE_ZH"]
