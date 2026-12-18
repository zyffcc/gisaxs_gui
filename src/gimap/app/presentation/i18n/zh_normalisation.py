"""Chinese for the dark frame, the Normalisation section and the Lorentz factor of Analyze ▸ Mask & Corrections
(``analyze/presentation/views/normalisation_view.py``, ``bindings/normalisation.py``), what the page says of them
(``domain/normalisation.py`` through ``texts.message_text``), the set-up summaries (Batch Export, Undo, the Mask
step), Export Curves… asking for its folder, the Panels menu of the image and the αi of the Results geometry."""

NORMALISATION_ZH = {
    # -- the dark frame
    "No dark frame": "无暗场",
    "Stop subtracting the dark frame": "不再扣除暗场",
    "Frame of a NeXus dark file": "NeXus 暗场文件中的帧",
    "Dark scale": "暗场比例",
    "Dark frame": "暗场",
    "dark frame": "暗场扣除",
    "dark {name}": "暗场 {name}",
    "Dark frame not found, left out: {path}": "找不到暗场文件，已略过：{path}",
    # -- the normalisation
    "Normalisation": "归一化",
    "From the file header": "取自文件头",
    "Typed": "手动输入",
    "Monitor M": "监视器 M",
    "Transmission T": "透射率 T",
    "Thickness d": "厚度 d",
    "Divide by the exposure time: the one the file header states, or a typed one":
        "除以曝光时间：文件头给出的，或手动输入的",
    "Divide by a monitor (ion chamber, diode, flux or ring current): a value of the file header, or a typed one":
        "除以监视器读数（电离室、二极管、通量或储存环流强）：文件头中的一个值，或手动输入的",
    "The monitor value (any positive number, e.g. 1.2e9)": "监视器读数（任意正数，例如 1.2e9）",
    "Transmission of the sample, above 0 and at most 1": "样品的透射率，大于 0 且不大于 1",
    "Absolute-scale factor, e.g. from a glassy-carbon or water measurement in the same set-up":
        "绝对强度因子，例如由同一装置下玻璃碳或水的测量得到",
    "In the file header: {items}": "文件头中：{items}",
    "The file header gives no exposure time and no monitor value.": "文件头中没有曝光时间，也没有监视器读数。",
    "Header: {key} = {value}": "文件头：{key} = {value}",
    "Header: {key} (not in this frame)": "文件头：{key}（这一帧没有）",
    "Log: {name}": "日志：{name}",
    "From the run's log (Series)…": "来自测量日志（序列）…",
    "{log} gives no value for {name} (outside the log, in a gap of it, or not a row of the Series map it was matched "
    "to): it is not divided by it":
        "{log} 没有给出 {name} 的读数（在日志范围之外、在日志的空档里，或不是与之对应的 Series 热图的一行）：这一帧不除以它",
    "{name}: {log} is below 5 % of its median, probably no beam: it is not divided by it":
        "{name}：{log} 低于其中位数的 5 %，可能没有光束：这一帧不除以它",
    "The frames are not divided by {name}: choose the monitor again under Series ▸ Logged quantity.":
        "帧不再除以 {name}：请在“序列 › 记录的物理量”下重新选择监视器。",
    "file header": "文件头",
    "typed": "手动输入",
    "Multiplied by {factor}: {terms}; intensity in {unit}": "已乘以 {factor}：{terms}；强度单位 {unit}",
    "Normalisation not changed: {error}": "归一化未更改：{error}",
    "normalised": "已归一化",
    "normalisation": "归一化",
    "The header of {name} gives no exposure time: type it or turn the exposure off.":
        "{name} 的文件头没有曝光时间：请手动输入，或关闭曝光时间。",
    "The header of {name} has no monitor value “{key}”: choose another or type it.":
        "{name} 的文件头没有监视器读数“{key}”：请另选一个，或手动输入。",
    "{what} must be a positive number.": "{what}必须是正数。",
    "The exposure time": "曝光时间",
    "The monitor value": "监视器读数",
    "The thickness": "厚度",
    "The absolute-scale factor": "绝对强度因子",
    "The transmission must be above 0 and at most 1.": "透射率必须大于 0 且不大于 1。",
    # -- Export Curves…, the panels, the αi of the Results
    "Panels": "面板",
    "Hide the steps or the curves and results, so the image has the room; show them again here":
        "隐藏步骤栏或曲线与结果栏，把空间留给图像；在这里重新显示",
    "Curves and Results": "曲线与结果",
    "{now}° (the run used {used}°)": "{now}°（这次运行用的是 {used}°）",
}

__all__ = ["NORMALISATION_ZH"]
