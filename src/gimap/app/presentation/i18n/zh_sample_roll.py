"""Analyze sample-roll controls and measurement results."""

SAMPLE_ROLL_ZH = {
    "Sample roll ψ": "样品滚转角 ψ",
    "Sample roll set in Analyze.": "采用在分析工作区设置的样品滚转角。",
    "Sample roll from the instrument geometry.": "采用仪器几何中的样品滚转角。",
    "Sample roll supplied for this run.": "采用本次运行指定的样品滚转角。",
    "The frame estimate reaches three standard errors.": "帧测量值的绝对值达到其标准误差的三倍。",
    "The frame does not resolve a significant sample roll.": "当前帧未能分辨出显著的样品滚转角。",
    "The frame estimates disagree by more than two combined standard errors.": "两种帧估计的差值超过合成标准误差的两倍。",
    "The frame or settings changed while measuring sample roll.": "测量样品滚转角期间，帧或设置发生了变化。",
    "Positive ψ tilts the surface normal toward lab right.": "ψ 为正值时，表面法线朝实验室坐标的右侧倾斜。",
    "Measure from frame": "从当前帧测量",
    "Cancel measurement": "取消测量",
    "Use profile roll": "使用配置中的滚转角",
    "Measuring sample roll…": "正在测量样品滚转角…",
    "ψ from the horizon  {estimate}": "由地平线得到的 ψ  {estimate}",
    "ψ from the specular rod  {estimate}": "由镜面杆得到的 ψ  {estimate}",
    "ψ from the ring symmetry  {estimate}": "由环对称性得到的 ψ  {estimate}",
    "Combined estimate": "综合估计",
    "Horizon estimate": "地平线估计",
    "Symmetry estimate": "对称性估计",
    "Estimate": "估计值",
    "Unavailable": "无法测量",
    "Estimates disagree. Current roll retained.": "两种估计不一致，保留当前滚转角。",
    "No roll could be measured.": "无法从该帧测出滚转角。",
    "Could not measure sample roll: {error}": "无法测量样品滚转角：{error}",
    "The sample roll must be finite.": "样品滚转角必须为有限数。",
    "Invalid sample roll measurement.": "样品滚转角测量记录无效。",
    "The frame estimate from {feature}, αi = {value}°, lies within three of its errors of 0°: too coarse to supply αi.":
        "帧上{feature}给出的估计 αi = {value}°，离 0° 不到其误差的三倍：太粗，不能用来给出 αi。",
    "Applied: every frame is now cut and converted with this ψ (right-click ψ ▸ Use profile roll sets it back).":
        "已采用：现在每一帧都按这个 ψ 切线和换算（右键 ψ ▸ 使用配置中的滚转角 可以恢复）。",
    "ψ = {roll}° measured on this frame and applied to every frame; right-click ψ ▸ Use profile roll sets it back.":
        "在这一帧上测得 ψ = {roll}°，已用于每一帧；右键 ψ ▸ 使用配置中的滚转角 可以恢复。",
    "Applied to this frame, where Run Automatic Analysis measured it; the other frames keep the profile's ψ. Type ψ (or "
    "press Measure from frame) to use it for every frame.":
        "已用于这一帧（运行自动分析在这一帧上测得）；其他帧仍用配置中的 ψ。输入 ψ（或点“从当前帧测量”）即可用于每一帧。",
    "ψ = {roll}° was measured on {name} by Run Automatic Analysis and is used there only; this frame keeps the "
    "profile's ψ.":
        "ψ = {roll}° 是运行自动分析在 {name} 上测得的，只用于那一帧；这一帧仍用配置中的 ψ。",
}
