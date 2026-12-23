"""CIF composition checks and sample-angle evidence."""

PHASE_GEOMETRY_ZH = {
    "Expanded sites per cell: {sites}. CIF sum formula: {formula}. Z = {z}.":
        "每晶胞展开的原子：{sites}。CIF 总化学式：{formula}。Z = {z}。",
    "Expanded sites differ from the CIF sum formula × Z. Reflection positions and peak assignments do not depend on "
    "it; the computed intensities (strong rings in Rank Phases, orientation weights) may be off. Check the occupancies "
    "and the sites on special positions in the CIF, or use another CIF of the phase.":
        "展开后的原子数与 CIF 总化学式乘以 Z 不符。衍射位置和峰的指认与此无关；计算的强度（相排序中的强环、取向权重）可能不准。"
        "请核查 CIF 中的占位率和位于特殊位置的原子，或换用该物相的另一个 CIF。",
    "Expanded site ratios differ from the CIF sum formula. Z was not given.":
        "展开后的原子数之比与 CIF 总化学式不符。文件未给出 Z。",
    "No hydrogen sites, as usual in an X-ray structure: hydrogen is left out of the comparison and of the intensities.":
        "没有氢原子位置（X 射线结构通常如此）：比较和强度计算都不含氢。",
    "The CIF formula-unit count Z must be positive. Check Z before using the bulk formula.":
        "CIF 每晶胞的化学式单元数 Z 必须为正。使用总化学式前请核对 Z。",
    "Roll assuming a surface-normal fibre axis": "假定纤维轴沿表面法线得到的滚转角",
    "The rings lean as a whole (ψ from the ring symmetry), but the horizon does not show the surface leaning too, so no "
    "roll was applied. If the film's fibre axis is its surface normal, type the angle from the ring symmetry as the "
    "sample roll ψ.":
        "衍射环整体倾斜（由环对称性得到的 ψ），但地平线没有显示表面也倾斜，所以没有应用滚转角。如果薄膜的纤维轴就是表面"
        "法线，请把由环对称性得到的角度填为样品滚转角 ψ。",
    "The run assumes that the fibre axis is the surface normal.": "本次运行假定纤维轴沿表面法线。",
    "Single specular-like spot": "单个疑似镜面反射斑",
    "a single specular-like spot": "单个疑似镜面反射斑",
    "the shadow edge": "阴影边缘",
    "the Yoneda band": "Yoneda 带",
    "the Yoneda band taken at the critical angle of {material} ({critical}°)": "按 {material} 的临界角（{critical}°）读取的 Yoneda 带",
    "The estimate draws {weight}% of its weight from {feature}.": "{feature}占该估计权重的 {weight}%。",
    "The estimate comes from {feature} alone.": "该估计只来自{feature}。",
    "{reference} and frame αi = {value}° ({method}) differ by more than 3σ.":
        "{reference} 与帧测量值 αi = {value}°（{method}）相差超过 3σ。",
    "{reference} and frame αi = {value}° ({method}) agree within 3σ.":
        "{reference} 与帧测量值 αi = {value}°（{method}）在 3σ 内相符。",
    "frame αi = {value}° ({method}).": "帧测量值 αi = {value}°（{method}）。",
    "The frame estimate is unresolved ({method}).": "未能确定帧测量值（{method}）。",
    "combined": "综合估计",
    "horizon": "阴影边缘",
    "specular": "镜面反射斑",
    "yoneda": "Yoneda 带",
    "disagreement": "估计不一致",
    "The reduction uses the measured angle.": "约化采用测得的角度。",
    "Select Keep entered αi or pass --keep-incidence to override.":
        "若要保留输入值，请选择“保留输入的 αi”或使用 --keep-incidence。",
    "The measured angle supplies the missing incidence.": "采用测量值补全入射角。",
    "The reduction retains the nominal angle.": "约化采用参考角度。",
    "The user selected the nominal angle.": "用户选择保留参考角度。",
    "{feature} supplies {weight}% of the incidence weight.": "入射角估计中，{feature}占权重的 {weight}%。",
    "unspecified": "未给出",
    "unavailable": "不可用",
    "Its atom sites do not add up to the CIF's formula × Z: peak positions stand, its computed intensities may be off (Symmetry column).":
        "其原子位置与 CIF 总化学式乘以 Z 不符：峰位不受影响，计算的强度可能不准（见“对称性”列）。",
}
