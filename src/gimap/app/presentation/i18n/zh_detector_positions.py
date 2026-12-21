"""Analyze ▸ Combine Detector Positions: frames taken with the detector moved fill the gaps of the frame shown."""

DETECTOR_POSITIONS_ZH = {
    "Combine &Detector Positions…": "合并探测器位置(&D)…",
    "Fill the module gaps of the frame shown with frames taken with the detector moved":
        "用探测器移位后拍的帧填补当前帧的模块缝隙",
    "Combine Detector Positions": "合并探测器位置",
    "Frames of this sample taken with the detector moved fill the gaps of the frame on screen. Each is shifted by "
    "whole pixels onto it and combined by its exposure; the result opens as a new frame.":
        "探测器移位后拍下的同一样品的帧可以填补当前帧的缝隙。每一帧按整像素移到当前帧上，并按曝光量合并；"
        "结果作为新的一帧打开。",
    "Frames at other detector positions": "其他探测器位置的帧",
    "Add Frames…": "添加帧…",
    "Shift of the selected frame": "所选帧的移位",
    "Δrow (px)": "Δ行（px）",
    "Δcol (px)": "Δ列（px）",
    "Find from Overlap": "从重叠区求出",
    "Scale this frame to the overlap": "按重叠区缩放这一帧",
    "Combine and Open…": "合并并打开…",
    "Frame on screen: {name} · {exposure}": "当前帧：{name} · {exposure}",
    "no exposure time in the header": "文件头中没有曝光时间",
    "1 px = {mm} mm. Typed shifts are checked against the overlap.": "1 px = {mm} mm。手动输入的移位会与重叠区核对。",
    "Found from the overlap: Δrow {rows}, Δcol {cols} px (match {score}).":
        "由重叠区求出：Δ行 {rows}，Δ列 {cols} px（匹配度 {score}）。",
    "Typed.": "手动输入。",
    "Reading the frames and finding their shifts …": "正在读取各帧并求移位 …",
    "Comparing the overlap …": "正在比较重叠区 …",
    "Combining and checking the written frame …": "正在合并并检查写出的帧 …",
    "Add the frames taken with the detector moved (Add Frames…).": "添加探测器移位后拍的帧（添加帧…）。",
    "Ready: Combine and Open… writes the combined frame in a folder you choose and opens it.":
        "就绪：“合并并打开…”把合并后的帧写到你选的文件夹并打开它。",
    "Not ready: see the lines under {name}.": "尚不能合并：请看 {name} 下面的说明。",
    "Save the combined frame in": "把合并后的帧保存到",
    "Open the frame whose gaps are to be filled first.": "请先打开要填补缝隙的那一帧。",
    "Combined frame saved and opened: {name}": "合并后的帧已保存并打开：{name}",
    # application messages
    "The dark frame and the flat field move with the detector, so they cannot be applied to frames combined on one "
    "grid. Combine frames without them (Mask & corrections ▸ Corrections); photon-counting detectors with module gaps "
    "need neither.":
        "暗场和平场随探测器移动，无法用在合并到同一网格上的帧上。请在不用它们的情况下合并（掩膜与校正 ▸ 校正）；"
        "有模块缝隙的光子计数探测器两者都不需要。",
    "{name} is {shape} pixels, the frame on screen {reference}: combine frames of one detector.":
        "{name} 为 {shape} 像素，当前帧为 {reference}：请合并同一探测器的帧。",
    "{name} has no exposure time in its header, the frame on screen has one: the two cannot be put on one dose. "
    "Scale it to the overlap.":
        "{name} 的文件头中没有曝光时间，而当前帧有：两者无法换算到同一剂量。请按重叠区缩放它。",
    "{name} is the frame on screen.": "{name} 就是当前帧。",
    "{name} does not overlap the frame on screen enough to find the shift: type it.":
        "{name} 与当前帧的重叠太少，求不出移位：请手动输入。",
    "Overlap: {ratio}× the intensity of the frame on screen, the same pattern ({pixels} bright pixels).":
        "重叠区：强度为当前帧的 {ratio} 倍，图样相同（{pixels} 个亮像素）。",
    "Overlap: {ratio}× the intensity of the frame on screen: more than the beam drifts. Usual causes: a wrong "
    "exposure or monitor in a header, an attenuator, a change of the beam. Leave this frame out when the others fill "
    "the gaps, or scale it to the overlap.":
        "重叠区：强度为当前帧的 {ratio} 倍，超出光束的正常漂移。常见原因：文件头里的曝光时间或监视器值有误、加了衰减片、"
        "光束变了。其他帧已能填满缝隙时可以不用这一帧，或按重叠区缩放它。",
    "The pattern of the overlap is the same ({pixels} bright pixels): only the intensity differs.":
        "重叠区的图样相同（{pixels} 个亮像素）：只有强度不同。",
    "Overlap: the pattern differs by {excess} % beyond counting noise ({pixels} bright pixels): a moved sample, beam "
    "damage, another αi or a wrong shift.":
        "重叠区：图样的差别超出计数噪声 {excess} %（{pixels} 个亮像素）：样品移动、辐照损伤、αi 不同或移位有误。",
    "Overlap: too few bright pixels in common to compare the two frames.": "重叠区：共同的亮像素太少，无法比较两帧。",
    "The overlap fits best at Δrow {rows}, Δcol {cols} px (typed: {typed_rows}, {typed_cols}).":
        "重叠区在 Δ行 {rows}、Δ列 {cols} px 处吻合最好（输入的是 {typed_rows}、{typed_cols}）。",
    "The shift is applied in whole pixels: {fraction} px off, Δq up to {dq} Å⁻¹ in the pixels it fills.":
        "移位按整像素施加：偏差 {fraction} px，所填像素的 Δq 至多 {dq} Å⁻¹。",
    "The shift is applied in whole pixels: {fraction} px off in the pixels it fills.":
        "移位按整像素施加：所填像素偏差 {fraction} px。",
    "Scaled to the overlap: ×{factor}.": "已按重叠区缩放：×{factor}。",
    "No exposure time in the headers: the frames are combined as equally exposed. The overlap ratio shows whether "
    "they were.":
        "文件头中没有曝光时间：各帧按相同曝光合并。重叠区的强度比可以看出是否真的相同。",
    "Listed already: {names}.": "已在列表中：{names}。",
    "Overlap: {ratio}× the intensity of the frame on screen ({pixels} bright pixels); too few bright regions to "
    "compare the pattern.":
        "重叠区：强度为当前帧的 {ratio} 倍（{pixels} 个亮像素）；亮区太少，无法比较图样。",
    "{name} has no monitor {monitor} in its header, the frame on screen has one: the two cannot be put on one dose. "
    "Scale it to the overlap.":
        "{name} 的文件头中没有监视器 {monitor}，而当前帧有：两者无法换算到同一剂量。请按重叠区缩放它。",
    "{name} cannot be scaled to the overlap: too few bright pixels in common.":
        "{name} 无法按重叠区缩放：共同的亮像素太少。",
    "The overlap matches almost as well at Δrow {rows}, Δcol {cols} px: the pattern repeats. Check that the shift is "
    "the one the detector was moved by, or type it.":
        "重叠区在 Δ行 {rows}、Δ列 {cols} px 处几乎同样吻合：图样是重复的。请确认这个移位就是探测器移动的距离，或手动输入。",
    "Ready, with points to check under {names}: Combine and Open… writes the combined frame in a folder you choose "
    "and opens it.":
        "可以合并，但请查看 {names} 下面的说明：“合并并打开…”把合并后的帧写到你选的文件夹并打开它。",
    "Overlap: {ratio}× the intensity of the frame on screen: more than the beam drifts. Its header gives t = {exposure} "
    "s, the frame on screen t = {reference} s; the overlap matches t = {implied} s. Usual causes: a wrong exposure in a "
    "header, an attenuator, a change of the beam. Leave this frame out when the others fill the gaps, or scale it to "
    "the overlap.":
        "重叠区：强度为当前帧的 {ratio} 倍，超出光束的正常漂移。它的文件头给出 t = {exposure} s，当前帧为 t = {reference} s；"
        "重叠区对应 t = {implied} s。常见原因：文件头里的曝光时间有误、加了衰减片、光束变了。其他帧已能填满缝隙时可以不用"
        "这一帧，或按重叠区缩放它。",
    "How far the detector was moved, in pixels: the moved frame shows at (i − Δrow, j − Δcol) what the frame on screen "
    "shows at (i, j). Found from the overlap, or typed":
        "探测器移动的距离，单位为像素：移位帧在 (i − Δ行, j − Δ列) 处显示的就是当前帧在 (i, j) 处显示的。由重叠区求出，或手动输入",
    "Match: how alike the two frames are where both have data (1: identical; counting noise lowers it). Overlap: their "
    "intensity at the same dose, and whether the pattern differs beyond counting noise":
        "匹配度：两帧在都有数据的地方有多相似（1 为完全相同；计数噪声会使它降低）。重叠区：同一剂量下两者的强度，"
        "以及图样的差别是否超出计数噪声",
    "Find the shift again from where this frame and the frame on screen match best":
        "按这一帧与当前帧最吻合的位置重新求移位",
    "Put this frame on the dose of the frame on screen by the intensity of their overlap: for an exposure time or "
    "monitor that is missing or wrong":
        "按重叠区的强度把这一帧换算到当前帧的剂量：用于缺失或有误的曝光时间或监视器",
    "Combined frame · {n} detector positions · record {record}": "合并帧 · {n} 个探测器位置 · 记录 {record}",
    "Error bars from its σ frame {name}": "误差棒来自它的 σ 帧 {name}",
    "Its σ frame {name} is not used: Error model is not Automatic (Detector and curve errors)":
        "未使用它的 σ 帧 {name}：误差模型不是“自动”（探测器与曲线误差）",
    "Its σ frame {name} is not used: a dark or background frame is subtracted":
        "未使用它的 σ 帧 {name}：扣除了暗场或背景帧",
    "Its σ frame {name} is not used: the frame is mirror-filled": "未使用它的 σ 帧 {name}：该帧做了镜像补齐",
    "Its σ frame {name} is not beside the frame or is another frame's: error bars from the pixel scatter":
        "它的 σ 帧 {name} 不在该帧旁边，或属于别的帧：误差棒来自像素离散度",
    "Calibration “{name}” is used for it too.": "它也使用标定“{name}”。",
    "The calibration of the frame shown is copied beside it: {name}.": "当前帧的标定已复制到它旁边：{name}。",
    "αi {value}° is kept for it.": "它沿用 αi {value}°。",
    # gap guard and the pixels no frame covers
    "Gap guard of the frames": "各帧的缝隙保护",
    "Pixels this close to a module gap or a bad pixel are left out of each frame before the frames are combined (edge "
    "pixels often read wrong). For this combination only: Corrections ▸ Gap guard stays as it is":
        "合并前，各帧中距模块缝隙或坏像素这么近的像素会被排除（边缘像素读数常常不准）。只用于这次合并：校正 ▸ 缝隙保护"
        "的设置不变",
    "Without data after combining: {pixels} px ({share} % of the detector).": "合并后没有数据：{pixels} px（占探测器的 {share} %）。",
    "Without data after combining: {pixels} px ({share} %). The gap guard widens every gap by {guard} px on each side, "
    "more than the shifts cover; with a guard of {smaller} px: {fewer} px ({fewer_share} %). It keeps pixels nearer "
    "the module edges: look for spikes at the gaps in the cuts.":
        "合并后没有数据：{pixels} px（{share} %）。缝隙保护让每条缝隙两侧各加宽 {guard} px，超过了移位能覆盖的范围；"
        "保护设为 {smaller} px 时：{fewer} px（{fewer_share} %）。这样会保留更靠近模块边缘的像素：请检查切线在缝隙"
        "处有没有尖峰。",
    "Counting the pixels no frame covers …": "正在统计没有任何帧覆盖的像素 …",
    "Shift and overlap of {name}": "{name} 的移位和重叠",
    "Combined frame · {frames} frames at {n} detector positions · record {record}":
        "合并帧 · {n} 个探测器位置的 {frames} 帧 · 记录 {record}",
    "Gap guard {guard} px on each frame · no frame covers {pixels} px ({share} %)":
        "每帧缝隙保护 {guard} px · 没有任何帧覆盖 {pixels} px（{share} %）",
    "No frame covers {pixels} px of it ({share} % of the detector).": "其中 {pixels} px 没有任何帧覆盖（占探测器的 {share} %）。",
    "{combined} holds {frame} already (Combine Detector Positions): a sum of the two counts it twice. Leave one of "
    "them out of the sum.":
        "{combined} 已经包含 {frame}（合并探测器位置）：两者相加会把它算两次。请从求和中去掉其中一个。",
    # the Mask step
    "· gap guard: {px} px on each frame before they were combined, not again": "· 缝隙保护：合并前每帧 {px} px，合并后不再重复",
    "· gap guard off (0 px, kept between sessions): pixels next to module gaps are used":
        "· 缝隙保护已关闭（0 px，会在下次启动时保留）：模块缝隙旁的像素也被使用",
    "· gap guard {px} px (kept between sessions; usually {default} px)": "· 缝隙保护 {px} px（会在下次启动时保留；通常为 {default} px）",
    "gap guard off": "缝隙保护已关闭",
    "Detector moved by {rows} rows, {cols} columns from {reference}, whose beam centre is in use: this frame's "
    "is at x {x}, y {y} px":
        "探测器相对 {reference} 移动了 {rows} 行、{cols} 列，当前用的是 {reference} 的光束中心：这一帧的光束中心在 x {x}、y {y} px",
    "· frames taken with the detector moved fill the gaps: Analyze ▸ Combine Detector Positions…":
        "· 探测器移动后拍的帧可以填补缝隙：分析 ▸ 合并探测器位置…",
    "{first} and {second} both hold {frame} (Combine Detector Positions): a sum of them counts it twice. "
    "Leave one of them out of the sum.":
        "{first} 和 {second} 都含有 {frame}（合并探测器位置）：把它们相加会把这一帧算两次。请从求和中去掉其中一个。",
    "{combined} holds {frame} already (an earlier Combine Detector Positions): combining the two counts it twice. "
    "Combine the original frames instead.":
        "{combined} 已经包含 {frame}（之前的合并探测器位置）：把两者合并会把它算两次。请改用原始帧合并。",
    "{first} and {second} both hold {frame} (Combine Detector Positions): combining them counts it twice. "
    "Combine the original frames instead.":
        "{first} 和 {second} 都含有 {frame}（合并探测器位置）：把它们合并会把这一帧算两次。请改用原始帧合并。",
    # the Geometry step: the beam centre of another detector position
    "Beam centre of {name} in use (detector moved)": "正在用 {name} 的光束中心（探测器移动过）",
    "The beam centre in use was set for {moved}, taken with the detector moved by {rows} rows, {cols} columns: "
    "this frame's is at x {x}, y {y} px":
        "当前的光束中心是为 {moved} 设的，那一帧拍摄时探测器移动了 {rows} 行、{cols} 列：这一帧的光束中心在 x {x}、y {y} px",
    "Use This Frame's Beam Centre (x {x}, y {y} px)": "使用这一帧的光束中心（x {x}、y {y} px）",
    "Use This Frame's Beam Centre": "使用这一帧的光束中心",
    "Set the beam centre of this frame's detector position; it then holds for every frame until it is changed again":
        "设为这一帧所在探测器位置的光束中心；之后对所有帧都有效，直到再次更改",
    "exposure {value} s (the counts are at this dose; {total} s measured in all)":
        "曝光 {value} s（计数按这一剂量；总共测了 {total} s）",
    "No points in {curve} at {axis} {ranges}: the mask, or pixels no frame of the combination covers.":
        "{curve} 在 {axis} {ranges} 没有数据点：是掩膜，或者合并的各帧都没有覆盖的像素。",
}
