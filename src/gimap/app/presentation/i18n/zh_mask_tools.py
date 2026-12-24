"""Analyze mask editor, bitmap formats and mask validation messages."""

MASK_TOOLS_ZH = {
    "User mask": "用户掩膜",
    "Draw": "绘制",
    "Rectangle": "矩形",
    "Polygon": "多边形",
    "Circle": "圆",
    "Annulus": "圆环",
    "Beam-centred q annulus": "以束心为中心的 q 环",
    "Ellipse": "椭圆",
    "Brush": "画笔",
    "Eraser": "橡皮擦",
    "Above threshold": "高于阈值",
    "Below threshold": "低于阈值",
    "Saturated pixels": "饱和像素",
    "Negative pixels": "负值像素",
    "Grow mask": "膨胀掩膜",
    "Shrink mask": "腐蚀掩膜",
    "Invert mask": "反转掩膜",
    "Exclude pixels": "排除像素",
    "Include pixels": "恢复像素",
    "Radius": "半径",
    "Distance": "距离",
    "Threshold": "阈值",
    "Inner q": "内边界 q",
    "Outer q": "外边界 q",
    "Multiple of the median": "中位数的倍数",
    "Preview mask": "预览掩膜",
    "Apply mask edit": "应用掩膜编辑",
    "Clearing leaves 0 pixels in the user mask. Detector exclusions still apply.":
        "清空后用户掩膜覆盖 0 个像素。探测器自身的无效像素仍然排除。",
    "Click opposite corners of the box enclosing the ellipse.": "点击椭圆外接矩形的两个对角。",
    "Click the centre and then a point on the rim.": "先点击圆心，再点击圆周上的一点。",
    "Click the centre, then the inner rim, then the outer rim.": "依次点击圆心、内圆周和外圆周。",
    "Drag across the pixels to paint. Release to preview.": "拖动画笔涂抹像素，松开即可预览。",
    "Drag across the pixels to restore. Release to preview.": "拖动以恢复像素，松开即可预览。",
    "Wait for the current frame analysis.": "请等待当前帧分析完成。",
    "Calculating mask preview…": "正在计算掩膜预览…",
    "Find beam stop": "查找束流挡块",
    "A dark area at the beam ({share} % of the detector) is not masked: the beam stop?":
        "光束处有一块暗区（占探测器的 {share} %）没有遮蔽：是束流挡块吗？",
    "Beam stop not masked?": "束流挡块未遮蔽？",
    "Preview beam stop": "预览束流挡块",
    "Mask edit cancelled: nothing was masked.": "已取消掩膜编辑：没有遮掉任何像素。",
    "A dark region at the edge of the detector ({share} % of it, beginning at q = {q} Å⁻¹) is not masked: a shadow of "
    "the flight tube or a window? Left in, it pulls I(q) down above that q.":
        "探测器边缘有一片暗区（占 {share} %，从 q = {q} Å⁻¹ 开始）没有遮蔽：是飞行管或窗口的阴影吗？留在数据里，它会使该 q "
        "以上的 I(q) 偏低。",
    "A dark region at the edge of the detector ({share} % of it, {inner} px or more from the beam) is not masked: a "
    "shadow of the flight tube or a window? Left in, it pulls I(q) down at high q.":
        "探测器边缘有一片暗区（占 {share} %，离光束 {inner} px 以上）没有遮蔽：是飞行管或窗口的阴影吗？留在数据里，它会使"
        "高 q 处的 I(q) 偏低。",
    "Shadow at the edge?": "边缘有阴影？",
    "Preview shadow": "预览阴影",
    "Shadow: the dark region at the edge of the detector, traced in the frame, with a margin of a few pixels. Check "
    "the red area, then press Apply mask edit; if it is part of the sample's pattern, Cancel.":
        "阴影：在帧中勾出的探测器边缘暗区，留几个像素的余量。请检查红色区域，然后点“应用掩膜编辑”；如果它是样品图样的一部分，"
        "请点“取消”。",
    "Darker than": "暗于",
    "Pixels near the beam darker than this (the frame's units) are the beam stop's shadow. Empty: found in the frame "
    "when you press Preview mask, just above the shadow.":
        "束心附近比这个值暗的像素（帧本身的单位）算作束流挡块的阴影。留空：按“预览掩膜”时从帧中求出，略高于阴影。",
    "Looking for the beam stop…": "正在查找束流挡块…",
    "Enter a number for Darker than, or leave it empty for the suggested threshold.":
        "请在“暗于”中输入数字，或留空以使用建议的阈值。",
    "Set the beam centre first (Geometry step), or draw the beam stop with Polygon.":
        "请先设定束心（几何步骤），或用多边形画出束流挡块。",
    "Near the beam centre no area is much darker than the rest: enter a threshold, or draw the beam stop with Polygon.":
        "束心附近没有明显更暗的区域：请输入阈值，或用多边形画出束流挡块。",
    "The beam centre is not on the detector: draw the beam stop with Polygon.":
        "束心不在探测器上：请用多边形画出束流挡块。",
    "No dark area at the beam at this threshold: raise it, or draw the beam stop with Polygon.":
        "在这个阈值下束心处没有暗区：请调高阈值，或用多边形画出束流挡块。",
    "The dark area found covers {share} % of the detector: more than a beam stop. Lower the threshold, or draw the "
    "beam stop with Polygon.":
        "找到的暗区占探测器的 {share} %，超出了束流挡块。请调低阈值，或用多边形画出束流挡块。",
    "Beam stop: the dark area at the beam below {level} (the frame's units) and {lines} thin dark lines running from "
    "it (its holder), with a 2-pixel margin. Check the red area, then press Apply mask edit.":
        "束流挡块：束心处低于 {level}（帧的强度单位）的暗区，以及从那里伸出的 {lines} 条细暗线（其支架），外扩 2 个像素。"
        "请检查红色区域，再按“应用掩膜编辑”。",
    "Beam stop: the dark area at the beam below {level} (the frame's units) and a thin dark line running from it "
    "(its holder), with a 2-pixel margin. Check the red area, then press Apply mask edit.":
        "束流挡块：束心处低于 {level}（帧的强度单位）的暗区，以及从那里伸出的一条细暗线（其支架），外扩 2 个像素。"
        "请检查红色区域，再按“应用掩膜编辑”。",
    "Beam stop: the dark area at the beam below {level} (the frame's units), with a 2-pixel margin. Check the red "
    "area, then press Apply mask edit.":
        "束流挡块：束心处低于 {level}（帧的强度单位）的暗区，外扩 2 个像素。请检查红色区域，再按“应用掩膜编辑”。",
    "After this edit: {count} pixels masked": "应用后用户掩膜覆盖 {count} 个像素",
    "counts": "计数",
    "× median": "× 中位数",
    "Include: {shape}": "恢复：{shape}",
    "{tool}, radius {radius} px": "{tool}，半径 {radius} px",
    "Masks (*.json *.edf *.tif *.tiff *.npy *.msk)": "掩膜 (*.json *.edf *.tif *.tiff *.npy *.msk)",
    "GIMaP masks (*.json)": "GIMaP 掩膜 (*.json)",
    "EDF (*.edf)": "EDF 掩膜 (*.edf)",
    "TIFF (*.tif *.tiff)": "TIFF 掩膜 (*.tif *.tiff)",
    "NumPy (*.npy)": "NumPy 掩膜 (*.npy)",
    "Fit2D (*.msk)": "Fit2D 掩膜 (*.msk)",
    "Wait for the current frame analysis before saving a mask image.": "请等当前帧分析完成后再保存掩膜图像。",
    "Choose a different output file to preserve the mask and frame sources.": "请选择其他输出文件，以保留源掩膜和原始帧。",
    "The displayed frame has no user mask.": "显示的帧没有用户掩膜。",
    "Could not save the mask: {error}": "无法保存掩膜：{error}",
    "A mask image must be a two-dimensional numeric array.": "掩膜图像必须是二维数值数组。",
    "Could not decode the Fit2D mask.": "无法解析 Fit2D 掩膜。",
    "Could not decode the NumPy mask.": "无法解析 NumPy 掩膜。",
    "Choose a JSON, EDF, TIFF, NumPy or Fit2D mask file.": "请选择 JSON、EDF、TIFF、NumPy 或 Fit2D 掩膜文件。",
    "Mask sources must be a list of paths.": "掩膜来源必须是路径列表。",
    "Choose whether to include or exclude pixels.": "请选择恢复还是排除像素。",
    "Mask coordinates must be finite.": "掩膜坐标必须为有限值。",
    "An ellipse needs two opposite corners with positive width and height.": "椭圆需由两个对角定义，宽和高均须大于零。",
    "A circle needs a centre and a point on its rim.": "圆需要一个圆心和一个圆周上的点。",
    "Choose the centre, inner rim and outer rim in that order.": "请依次选择圆心、内圆周和外圆周。",
    "The q limits must satisfy 0 ≤ inner q < outer q.": "q 范围须满足 0 ≤ 内边界 q < 外边界 q。",
    "A stroke needs at least one point.": "笔画至少需要一个点。",
    "The brush radius must be finite and positive.": "画笔半径必须是有限正数。",
    "Only above and below thresholds can use the median.": "只有高于或低于阈值的规则可以使用中位数。",
    "Enter a finite mask threshold or distance.": "请输入有限的掩膜阈值或距离。",
    "Mask growth and shrinkage need a non-negative integer radius.": "掩膜膨胀和腐蚀的半径必须是非负整数。",
    "A mask image needs a file path.": "掩膜图像需要文件路径。",
    "A beam-centred q annulus needs detector geometry.": "以束心为中心的 q 环需要探测器几何参数。",
    "No unmasked valid pixels remain for the median.": "没有剩余的有效像素可用于计算中位数。",
}
