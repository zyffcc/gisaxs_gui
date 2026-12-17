"""Chinese interface text added while fixing what the novice walkthroughs found (part 6)."""

FIX_6_ZH = {
    # αi from the frame: a nominal angle is replaced only on two features (assistant/presentation/guided_angle.py,
    # analyze/presentation/bindings/incidence_text.py, assistant/application/pipeline_roll.py).
    "specular-like spot": "疑似镜面反射斑",
    "shadow edge": "阴影边缘",
    "the specular-like spot": "疑似镜面反射斑",
    "one feature": "单一特征",
    "{feature} only": "仅{feature}",
    "frame estimate: two features each exclude the nominal αi": "帧估计值：两个特征各自排除了参考 αi",
    "frame estimate: no αi was given": "帧估计值：未给出 αi",
    "nominal αi: the frame estimate agrees within 3σ": "参考 αi：帧估计值在 3σ 内相符",
    "nominal αi: the frame estimate rests on one feature": "参考 αi：帧估计值只依据单一特征",
    "kept by request": "按要求保留",
    "nominal αi: no frame estimate": "参考 αi：没有帧估计值",
    "no αi given and no frame estimate": "未给出 αi，也没有帧估计值",
    "Entered αi {value}° kept · frame suggests {frame}° ({features})":
        "保留输入的 αi {value}° · 帧估计为 {frame}°（{features}）",
    "αi {value}° ({source}) kept · frame suggests {frame}° ({features})":
        "保留 αi {value}°（{source}） · 帧估计为 {frame}°（{features}）",
    "Entered αi {value}° kept · frame suggests {frame}°": "保留输入的 αi {value}° · 帧估计为 {frame}°",
    "αi {value}° ({source}) kept · frame suggests {frame}°": "保留 αi {value}°（{source}） · 帧估计为 {frame}°",
    "nominal": "参考值",
    " · Review αi to use the frame value": " · 如需采用帧估计值，请点“核对 αi”",
    "(not resolved)": "（未解析）",
    "Nominal αi {value}° · {source}": "参考 αi {value}° · {source}",
    "No αi given": "未给出 αi",
    "No frame estimate yet · Run Analysis, or Measure from frame in the Geometry step":
        "尚无帧估计值 · 请运行分析，或在“几何”步骤中点“从当前帧测量”",
    "Frame estimate {value}° · {features}": "帧估计值 {value}° · {features}",
    "Frame estimate: no feature resolves the angle": "帧估计值：没有特征能确定该角度",
    "In use: αi {value}° · {why}": "当前采用：αi {value}° · {why}",
    "In use: αi {value}°": "当前采用：αi {value}°",
    "Use frame αi {value}°": "采用帧估计 αi {value}°",
    "Enter the frame estimate as αi for this frame and keep it": "把帧估计值作为本帧的 αi 填入并保留",
    "Keep nominal αi {value}°": "保留参考 αi {value}°",
    "Edit αi…": "修改 αi…",
    "Type αi in the field of the bar above the image": "在图像上方工具栏的 αi 输入框中填写",
    "αi {value}° entered from the frame estimate {estimate}°": "已按帧估计值 {estimate}° 填入 αi {value}°",
    "Using reference αi ({value}°). The measurement differs by more than 3σ but rests on {feature} alone. If the "
    "logbook agrees, use it: Review αi ▸ Use frame αi.":
        "采用参考 αi（{value}°）。测量值与之相差超过 3σ，但只依据{feature}。若实验记录与测量值一致，"
        "可通过“核对 αi ▸ 采用帧估计 αi”采用它。",
    "The measured αi supplies the missing angle from {feature} alone. Check it against the logbook.":
        "测得的 αi 只依据{feature}补全了缺失的入射角。请用实验记录核对。",
    # The run's sentences (pipeline_roll.py), shown through guided_words.
    "frame estimate of αi": "αi 的帧估计值",
    "Frame estimate of αi": "αi 的帧估计值",
    "Fewer than two features exclude the nominal angle on their own, so the reduction retains it.":
        "能单独排除参考角度的特征少于两个，因此约化保留参考角度。",
    "Features that each exclude the nominal angle on their own: {features}.": "各自单独排除参考角度的特征：{features}。",
    "The frame estimate αi = {value}° rests on {feature} alone: no second feature of the frame excludes the nominal "
    "{reference}°, so the nominal angle was kept.":
        "帧估计值 αi = {value}° 只依据{feature}：帧中没有第二个特征排除参考值 {reference}°，因此保留了参考角度。",
    "The frame estimate αi = {value}° excludes the nominal {reference}° only in combination: no feature of the frame "
    "excludes it on its own, so the nominal angle was kept.":
        "帧估计值 αi = {value}° 只有在合并后才排除参考值 {reference}°：没有任何单个特征能单独排除它，因此保留了参考角度。",
    "If the logbook gives {rounded}°, use it: Review αi ▸ Use frame αi, or --incidence-deg {option}. If "
    "{reference}° holds, select Keep entered αi or pass --keep-incidence.":
        "若实验记录给出 {rounded}°，请采用它：点“核对 αi ▸ 采用帧估计 αi”，或使用 --incidence-deg {option}。"
        "若 {reference}° 正确，请勾选“保留输入的 αi”或使用 --keep-incidence。",
    "The frame estimate αi = {value}° that supplies the missing angle rests on {feature} alone: no second feature of "
    "the frame confirms it.":
        "补全缺失入射角的帧估计值 αi = {value}° 只依据{feature}：帧中没有第二个特征印证它。",
    "Check it against the logbook. If the logbook gives another angle, enter it (--incidence-deg) and select Keep "
    "entered αi (--keep-incidence).":
        "请用实验记录核对。若记录给出其他角度，请填入（--incidence-deg）并勾选“保留输入的 αi”（--keep-incidence）。",
}
