"""Automatic analysis inputs, calibration confirmation and result exports."""

GUIDED_INPUTS_ZH = {
    ("Keep the reference angle and answer the point on the frame's αi: ticks Keep entered αi (shown also when the "
     "reference angle is already in use, to settle the point)"):
        "保留参考角并回答关于帧上 αi 的待查看项：会勾选“保留输入的 αi”（参考角已在使用时也显示，用来了结这一项）",
    "Incidence angle": "入射角 αi",
    " · Acquisition record {angle}° differs. Check the log.": " · 采集记录为 {angle}°，与采用值不同。请核对实验日志。",
    "Unverified geometry, insufficient ring support. Verify independently before use.":
        "几何未验证，确认的环不足两个。请先独立核实再使用。",
    "Unverified calibration. Fewer than two rings were confirmed.": "标定未验证，确认的环不足两个。",
    "Choose a verified calibration or repeat the standard measurement.": "请选择已验证的标定，或重新测量标样。",
    "unverified ring assignments": "环的指认未验证",
    "Previous geometry · Run again": "旧几何 · 请重新运行",
    "Curves still use the previous geometry. Check calibration and run again.":
        "当前曲线仍用旧几何。请核对标定后重新运行。",
    "Check calibration": "请核对标定",
    "Curve preview at 0° · αi unknown. Enter the logged angle above and press Enter.":
        "曲线按 0° 预览 · αi 未知。请在上方输入实验记录中的角度并按回车。",
    "Curves at 0° · Entered": "曲线采用 0° · 手动输入",
    "Curves at 0° · Image header": "曲线采用 0° · 文件头",
    "Curve preview · Check αi": "曲线预览 · 请核对 αi",
    "Curves ready": "曲线已生成",
    "Saved {n} files including the curve settings and sources to {folder}":
        "已保存 {n} 个文件，含曲线设置和来源，位置为 {folder}",
    "Preview saved at 0°. Check αi before using these curves.": "已保存 0° 预览。使用曲线前请核对 αi。",
    "Saved geometry · {file} at load · SHA-256 {digest}…": "载入时的几何 · {file} · SHA-256 {digest}…",
    "Fit rows do not match. Deselect the fitted curve or run the analysis again.":
        "曲线与拟合记录无法逐点对应。请取消勾选拟合曲线，或重新运行分析。",
    "For analysis only. Horizontal exports keep signed qy.": "该选择只用于分析。导出的水平切线保留 qy 正负号。",
    "Horizontal CSV and fit input keep signed qy (Å⁻¹). "
    "Each file keeps the two sides unaveraged, even if the fit uses their mean.":
        "水平切线 CSV 和拟合输入文件都保留带正负号的 qy（Å⁻¹）。即使拟合用两半平均值，文件中的两半也不做平均。",
    "Preview peak CSV without paths…": "预览不含路径的峰表…",
    "Peak CSV without paths": "不含路径的峰表",
    "The regular peak CSV also includes input paths.": "常规峰表的 CSV 正文也含输入路径。",
    "Only this CSV will be saved. No paths, file names, notes, phase names or report. "
    "The pattern may still identify your sample. Check the preview before sharing.":
        "仅保存下方 CSV，不含路径、文件名、笔记或物相名称，不附带报告。峰数据本身仍可能暴露样品身份，分享前请核对预览。",
    "Save only this file\n{path}": "仅保存此文件\n{path}",
    "Save CSV only": "仅保存 CSV",
    "Check the incidence angle before using these peaks.": "使用这些峰之前请核对入射角。",
    "The peak search reached its limit. Other peaks may be missing.": "已达到寻峰数量上限，可能还有其他峰。",
    "The curves changed. Check the current frame and cuts before exporting.":
        "曲线已变化，请核对当前帧和切线后再导出。",
    "No automatic results yet": "还没有自动分析结果",
    "Open a detector frame to start.": "请先打开一张探测器图像。",
    "Transmission curves update automatically. See Curves for the current frame.":
        "透射曲线会自动更新。请在“曲线”中查看当前帧。",
    "Opening a frame updates the curves. Run Automatic Analysis to find GIWAXS peaks or "
    "estimate GISAXS particle sizes. No AI needed.":
        "打开图像只会更新曲线。点“运行自动分析”可查找 GIWAXS 衍射峰或估算 GISAXS 粒径，无需 AI。",
    "Export saves the curves and their analysis record. Run Automatic Analysis only if "
    "you need GIWAXS peaks or a GISAXS size estimate.":
        "“导出”保存曲线和分析记录。需要查找 GIWAXS 衍射峰或估算 GISAXS 粒径时，再点“运行自动分析”。",
    "No frame estimate yet · Run Automatic Analysis, or Measure from frame in the Geometry step":
        "尚无帧估计值 · 请运行自动分析，或在“几何”步骤中点“从当前帧测量”",
    "Used αi = {value}°": "采用 αi = {value}°",
    " · Frame estimate conflicts with {reference}°": " · 帧估计值与参考值 {reference}° 冲突",
    " · Frame estimate — check the measurement log": " · 由图像估计，请核对实验记录",
    " · No verified incidence angle": " · 入射角未经核实",
    " · Kept by request": " · 按要求保留参考值",
    " · Reference agrees with frame": " · 参考值与帧测量一致",
    "Saved profile · {name} · its stored values (no calibration file read)":
        "已保存的仪器配置 · {name} · 用其保存的数值（未读取标定文件）",
    "Saved profile · {name}": "已保存的仪器配置 · {name}",
    "Saved profile · {name} · calibrated in GIMaP with {standard} on {date}":
        "已保存的仪器配置 · {name} · {date} 在 GIMaP 中用 {standard} 标定",
    "Saved profile · {name} · calibrated in GIMaP with {standard}": "已保存的仪器配置 · {name} · 在 GIMaP 中用 {standard} 标定",
    "Calibration · {name}": "标定 · {name}",
    " · Kept by request · Frame estimate {value}° differs by more than 3σ": " · 按要求保留输入值 · 与帧估计值 {value}° 相差超过 3σ",
    "Previous results expired": "上次结果已过期",
    "Notes": "笔记",
    "Entered": "手动输入",
    "Frame estimate, entered": "帧估计（已填入）",
    "αi kept as entered: the point to check on the frame's αi is answered, and the results stand. Run again to "
    "record it in the report.":
        "已按输入保留 αi：关于帧上 αi 的待查看项已回答，结果不变。重新运行即可把它记入报告。",
    "Image header": "图像头",
    "File name": "文件名",
    " · The file name says {angle}°. Check the log.": " · 文件名给出的是 {angle}°，与采用值不同。请核对实验日志。",
    "Reference": "参考值",
    "αi reference {value}° · {source}": "αi 参考值 {value}° · {source}",
    "Transmission · Radial q does not require αi": "透射模式 · 计算径向 q 无需入射角",
    "Enter αi from 0 to 10° with up to 3 decimal places.": "请填写 0 至 10° 的 αi，最多 3 位小数。",
    "New αi not applied. Press Enter to update the curves.": "新 αi 尚未生效。请按回车更新曲线。",
    "αi unknown · Check the frame estimate against the log": "αi 未知 · 请用实验记录核对帧估计值",
    "Peak search has not run. Select Run Automatic Analysis to find peaks.": "尚未寻峰。点击“运行自动分析”查找衍射峰。",
    "Choose calibration…": "选择标定…",
    "Review αi": "核对 αi",
    "Check the log and choose a calibration": "核对实验记录，选择标定",
    "Apply and Run Analysis": "应用标定并运行分析",
    "Calibration λ {original} Å · Used λ {applied} Å": "标定 λ {original} Å · 实际采用 λ {applied} Å",
    " · Previous override λ {value} Å": " · 上次修改后 λ {value} Å",
    "Different energies · Used λ {value} Å": "记录含多个能量值 · 已用波长 {value} Å",
    " · Answer {value} keV": " · 填写值 {value} keV",
    "Enter a positive acquisition energy in keV, for example 10.00.": "请填写大于零的采样能量（keV），例如 10.00。",
    "Different energies in the notes · Check the acquisition energy": "能量不一致，请核对采样能量",
    "The notes give different energies.": "笔记中有不同的能量值。",
    "Enter the acquisition energy in keV, then run again.": "请用 keV 输入采样能量，再次运行。",
    "Confirm the acquisition energy in Results": "请在结果步骤确认采样能量",
    "Run to apply · {name}": "运行分析后生效 · {name}",
    "Confirm calibration in Results before running again": "请在结果步骤确认标定后再运行",
    "The notes mention several calibrations.": "笔记中提及多份标定。",
    "Check the calibration and acquisition energy, then run analysis before using these curves.": "请确认标定和采样能量，运行分析后再使用这些曲线。",
    "Selected · {name}": "已选择 · {name}",
    "Beside frame · {name}": "原图同目录 · {name}",
    "Profile · {name}": "仪器配置 · {name}",
    " · Picked from the saved profiles by detector: check it is this experiment's": " · 按探测器从已存配置中选出：请确认它属于本次实验",
    " · Picked from the saved profiles by frame size (the file names no detector): check it is this experiment's":
        " · 按帧尺寸从已存配置中选出（文件未写明探测器）：请确认它属于本次实验",
    "No calibration · Search on run": "暂无标定 · 运行时搜索",
    "Previous results expired · Run again": "上次结果已过期 · 请重新运行",
    "Previous results expired: {what} changed · Run again": "上次结果已过期：{what}已改变 · 请重新运行",
    "the frame": "帧",
    "the measurement type": "测量类型",
    "the calibration": "标定",
    "the geometry": "几何",
    "the cuts": "切线",
    "the sample roll": "样品滚转角",
    "the film's critical angle": "薄膜临界角",
    "the normalisation": "归一化",
    "Choose a matching file…": "选择匹配的文件…",
    "Check the full path against the measurement log before choosing a file.": "选择前，请对照实验记录检查完整路径。",
    "Several calibrations found. Check the measurement log, then choose a file in Results.":
        "找到多份标定。请核对实验记录，再到结果步骤中选择匹配的文件。",
    "Several calibration files near this frame need confirmation.": "原图附近有多份标定，请确认使用哪一份。",
    "Check the measurement log, choose the matching file, then run again.": "请核对实验记录，选好匹配的文件后重新运行。",
    "Beam centre ({x}, {y}) px": "束心 ({x}, {y}) px",
    "Confirm calibration first · No analysis or profile saved": "请先确认标定 · 未分析，也未保存仪器配置",
    "These files are outside the frame folder. Check the experiment, then select a file in Results or choose another calibration.":
        "这些文件来自原图目录之外。请核对实验，在结果步骤中选择匹配的文件，也可以另选标定。",
    "Automatic analysis — needs input": "自动分析 — 等待确认",
    "Export Results": "导出结果",
    "Change folder…": "更改文件夹…",
    "Optional: the results stand without these. Give what you know, run again and compare χ²ᵣ:":
        "可选：没有这些结果也成立。给出你知道的，再运行一次，比较两次的 χ²ᵣ：",
    "Not known (the network chooses)": "不知道（由网络选择）",
    "Not known (no substrate in the model)": "不知道（模型中不用基底）",
    " · Frame estimate, entered by request":
        " · 按要求填入的帧估计值",
    "frame estimate, entered by request":
        "帧估计值，按要求填入",
    "Entered αi {value}° · from the frame estimate (Use frame αi)":
        "填入的 αi {value}° · 取自帧估计（采用帧估计 αi）",
    "It replaces αi {value}° ({source})":
        "它取代了 αi {value}°（{source}）",
    "The stopped run was discarded: the results from before it are shown again.":
        "已丢弃停止的运行：重新显示此前的结果。",
    "Find Calibration Automatically kept the geometry these results were made with: they are shown again.":
        "自动查找标定保留了这些结果所用的几何：结果重新显示。",
    "The geometry set in Analyze ({profile}) replaces {name}, the calibration chosen for the run: the next run uses it. Choose calibration… to use the file again.":
        "在分析页设置的几何（{profile}）取代了为运行选择的标定 {name}：下一次运行使用它。要再用这个文件，请点“选择标定…”。",
}
