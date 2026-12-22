"""The in-memory batch fit results in Analyze ▸ Series."""

SERIES_RESULTS_ZH = {
    "Results: batch fitting": "结果：批量拟合",
    "More room for this tab: the image beside it shrinks to its least width. The map and the plots below "
    "it fill the tab width and stay vertically stacked. Click again for the image.":
        "给此页更多空间：旁边的图像缩到最小宽度。热图和下方曲线占满页宽，始终上下排列。再次点击恢复图像。",
    "Saving tables and batch record…": "正在保存表格和批量记录…",
    "Loading fitted points…": "正在加载拟合点…",
    "Could not load this fit preview: {error}": "无法加载这一帧的拟合预览：{error}",
    "Fit curve": "拟合曲线",
    "Parameter trend": "参数趋势",
    "Save the Parameter Trend": "保存参数趋势",
    "Could not save the table: {error}": "无法保存表格：{error}",
    "Parameter": "参数",
    "Frame": "帧",
    "{file}\nFrame {n}": "{file}\n第 {n} 帧",
    "State": "状态",
    "Halves": "两半",
    "Points": "点数",
    "Note": "说明",
    "Fitted": "已拟合",
    "Not significant": "不显著",
    "Complete": "已完成",
    "Stopped": "已中止",
    "Running": "运行中",
    "{state}: {done}/{total} frames · {fitted} fitted · {failed} failed":
        "{state}：{done}/{total} 帧 · {fitted} 帧已拟合 · {failed} 帧失败",
    "{state}: {done}/{total} frames · {found} with numbers · {empty} without · {failed} failed":
        "{state}：{done}/{total} 帧 · {found} 帧有数值 · {empty} 帧没有 · {failed} 帧失败",
    ("{count} to check: the brightest diffuse row lies below the sample horizon, so αi or the beam centre is likely "
     "off (Geometry)"):
        "{count} 帧需检查：最亮的漫散射行在样品地平线以下，αi 或光束中心很可能有偏差（几何）",
    "Check geometry": "检查几何",
    "sample horizon": "样品地平线",
    "brightest row": "最亮的行",
    "Fits appear here as each frame finishes.": "每帧完成后，其拟合结果显示在这里。",
    "Points fitted": "实际拟合点",
    "No fitted curve for this frame.": "这一帧没有拟合曲线。",
    "{halves} · {points} points fitted · q in Å⁻¹; sizes in nm":
        "{halves} · 拟合了 {points} 个点 · q 单位 Å⁻¹；尺寸单位 nm",
    "Model only: the fit did not return its observed points.": "仅显示模型：拟合程序没有返回其观测点。",
    "No fitted parameter values yet.": "尚无拟合参数值。",
    "Δd/d₀ against frame {frame}, the first fitted (d₀ = {d0} Å).": "Δd/d₀ 以第一个拟合的帧 {frame} 为参考（d₀ = {d0} Å）。",
    "Bars: 1σ of the fitted centres, d₀'s included; a change smaller than its bar is not resolved.":
        "误差棒：拟合峰位的 1σ，含 d₀ 的误差；小于误差棒的变化无法分辨。",
    "Bars: 1σ of the fit.": "误差棒：拟合的 1σ。",
    "not significant (area < 3σ)": "不显著（面积 < 3σ）",
    "{peak}: {note}": "{peak}：{note}",
    "Hollow: {n} frames in which the peak does not stand out (area < 3σ): not measurements, without bars.":
        "空心点：峰不显著的 {n} 帧（面积 < 3σ）：不算测量值，不画误差棒。",
    "Detector distance aligned in every frame to the reference peak at {q} Å⁻¹ (In-situ corrections (reference "
    "peak)).":
        "每一帧的探测器距离都已按 {q} Å⁻¹ 处的参考峰对齐（原位校正（参考峰））。",
    "Mean of both halves": "两半取平均",
    "q > 0 half": "q > 0 一半",
    "q < 0 half": "q < 0 一半",
}

__all__ = ["SERIES_RESULTS_ZH"]
