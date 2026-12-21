"""Geometry Calibration inputs, validation and fit status."""

USABILITY_CALIBRATION_ZH = {
    "Not calibrated": "未标定",
    "Pixel X (µm):": "像素 X（µm）：",
    "Pixel Y (µm):": "像素 Y（µm）：",
    "Detector rotations, distance limits and preview overlays.": "探测器旋转角、距离范围和预览叠加层。",
    "Enter both sizes from the detector record. Do not guess.": "按探测器记录填写两个方向的像素尺寸，请勿猜测。",
    "One size was edited. Check both axes.": "已修改一个方向的像素尺寸，请核对两个方向。",
    "Image loaded{notes}. Enter Pixel X and Y in µm or choose a detector model.":
        "已载入图像{notes}。请填写像素 X 和 Y（µm），或选择探测器型号。",
    "Not in the file. Enter the energy in keV or the wavelength in Å.": "文件中没有给出。请输入能量（keV）或波长（Å）。",
    "The energy exceeds {maximum} keV. Check the wavelength in Å.": "能量超过 {maximum} keV。请核对以 Å 为单位的波长。",
    "{x} × {y} µm (from frame size; check)": "{x} × {y} µm（根据图像尺寸推定，请核对）",
    "Model unknown. Check the pixel size above.": "型号未知。请核对上面的像素尺寸。",
    "{name} by its frame size. If it is another detector, choose that under Detector model.":
        "按帧尺寸应是 {name}。若是另一台探测器，请在“探测器型号”中选它。",
    "Image loaded{notes}. Enter the energy or wavelength to calibrate.": "已载入图像{notes}。请输入能量或波长再标定。",
    "Matched rings: {n}. Confidence: {level}.": "匹配环数：{n}。置信度：{level}。",
    "Check the ring overlay before Apply.": "点击“应用”前请核对图中的匹配环。",
}
