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
}

__all__ = ["MESOPHASE_ZH"]
