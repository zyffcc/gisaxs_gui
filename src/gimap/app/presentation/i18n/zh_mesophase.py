"""Chinese for the ordered structure a set of Bragg peaks is consistent with (lamellae, cylinders, BCC, FCC, gyroid),
in the numbers without a model and in Fit Peaks in a Window."""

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
}

__all__ = ["MESOPHASE_ZH"]
