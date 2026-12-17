"""Chinese texts for the 2026-12 review fixes, area 4 (owned by one editor at a time)."""

_COMPARE = {
    "Curves on the q range every series covers (the first series' points, the others interpolated); log10 I compared "
    "in shape (each frame's mean removed) unless the level is included; odd frames per series (no finite positive data "
    "or a frame matching neither the frames before nor after it) left out; main components of all kept frames; end "
    "state: mean shape of the last frames; difference of two end states: RMS of their log I difference, as an "
    "unsigned percentage; groups (3+ series): Ward clustering of the end states, split where a merge distance jumps "
    "(≥ 2×).":
        "在所有序列都覆盖的 q 范围上比较曲线（取第一个序列的数据点，其他序列插值到这些点上）；比较 log10 I 的形状"
        "（去掉每帧的平均值），除非选择同时比较整体强度；排除每个序列中的异常帧（没有有限正强度值，或与前后帧都不一致）；"
        "对所有保留的帧求主成分；终态：最后几帧的平均形状；两个终态的差别：它们 log I 之差的均方根，以无符号百分比表示；"
        "分组（3 个及以上序列）：对终态做 Ward 聚类，在合并距离跳变（≥ 2×）处分组。",
    "q unit": "q 单位",
    "The curve files of {names} do not state a q unit.": "{names} 的曲线文件没有注明 q 单位。",
    "Which unit is their first column in? The choice is kept with the project; Set q Units changes it.":
        "它们第一列的单位是什么？所选单位随项目保存，之后可在“设置 q 单位”中修改。",
    "Later": "稍后",
    "No q unit stated in the curve files of {names}: compared as Å⁻¹. Choose the unit with Set q Units.":
        "{names} 的曲线文件没有注明 q 单位：暂按 Å⁻¹ 比较。请在“设置 q 单位”中选择单位。",
    "{name}: {n} files missing ({files}). Those frames are left out; the others keep their numbers.":
        "{name}：缺少 {n} 个文件（{files}）。这些帧不参与比较，其他帧的编号不变。",
    "{name}: {files} changed on disk.": "{name}：{files} 在磁盘上已改变。",
    "Compared as the files are now.": "按文件的当前内容比较。",
    "q of {names} read as nm⁻¹ from the file headers and converted to Å⁻¹.":
        "{names} 的 q 按文件头注明的 nm⁻¹ 读取，已换算为 Å⁻¹。",
    "Could not read the files of {name} again. Restore them and choose the q unit again, or remove this series.":
        "无法重新读取 {name} 的文件。请恢复原文件后重新选择 q 单位，或移除此序列。",
}

_SPUTTER = {
    "Model sketch ({name})": "模型示意图（{name}）",
    "Repeat fits can differ.": "重复精修的结果可能不同。",
    "All time windows · {count} files saved to {folder} · {incomplete} extra times stopped before refinement: "
    "marked incomplete in on_demand.csv":
        "已导出所有时间窗，共 {count} 个文件，位置 {folder}。{incomplete} 个按需时间窗在精修前停止，"
        "在 on_demand.csv 中标为不完整",
    "In Situ: choose the folder of a scan recorded during the deposition, give the metal, the substrate and the "
    "deposition rate, and press Analyze. After Deposition: Add Samples… lists the samples of a folder, their nominal "
    "thickness read from the folder names, and Analyze analyses the ticked ones. Open Result… shows a folder analysed "
    "before.":
        "原位：选择沉积过程中记录的扫描文件夹，给出金属、基底和沉积速率，然后按“分析”。沉积后：“添加样品…”列出一个文件夹里的样品，"
        "名义厚度从文件夹名里读出，按“分析”分析勾选的样品。“打开结果…”可以显示以前分析过的文件夹。",
}

_PREDICTION = {
    "No reference frame: network estimate skipped": "没有参考帧，跳过网络初估",
    "Frames whose end is known only to the whole second of the first pulse are not used as bare substrate.":
        "结束时刻只精确到秒、且与首次喷涂落在同一秒的帧，不作为裸基底。",
}

FIX_4_ZH = {**_COMPARE, **_SPUTTER, **_PREDICTION}
