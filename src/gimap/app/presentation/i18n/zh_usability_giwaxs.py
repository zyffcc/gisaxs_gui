"""GIWAXS phase indexing and peak-table actions."""

USABILITY_GIWAXS_ZH = {
    "To index the measured peaks, add candidate phases in Phases, then run the automatic analysis. "
    "Hover over an hkl to see other reflections within the assignment window.":
        "要指认实测峰，请在“物相”中添加候选物相，再运行自动分析。将鼠标悬停在 hkl 上可查看指认窗口内的其他反射。",
    "Save Peak Table…": "保存峰表…",
    "Save Peak Table": "保存峰表",
    "Save every fitted peak, its uncertainty and phase assignment as CSV.": "将全部拟合峰、不确定度和物相指认保存为 CSV。",
    "Ring with largest fitted peak area": "拟合峰面积最大的衍射环",
    "Poor fit at q = {positions} Å⁻¹. Check the peak shape before using FWHM or size.":
        "q = {positions} Å⁻¹ 处拟合不佳。使用半高全宽（FWHM）或尺寸前请核对峰形。",
    "Net sector means (OOP/IP)": "扇区净均值比（面外/面内）",
    "bin limit": "分箱受限",
    "overlap": "重叠",
    "✓ means no peak warnings. Hover over ⚠ or select the peak and open Fit details to see what to check.":
        "✓ 表示该峰无警告。将鼠标停在 ⚠ 上，或选中峰并打开拟合细节，查看需核对的原因。",
    "narrower than 3 bins (its width is set by the binning)": "窄于 3 个分箱（峰宽受分箱限制）",
    "overlaps a neighbouring peak": "与邻峰重叠",
    "poor fit (χ²_r above 10): not one Gaussian on a line; its ± are scaled by √χ²_r":
        "拟合不佳（约化 χ² 大于 10）：单高斯峰加线性背景不能充分描述峰形；误差已乘以约化 χ² 的平方根。",
    "Orientation checks": "取向核查",
}
