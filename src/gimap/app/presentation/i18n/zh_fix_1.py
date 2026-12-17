"""Chinese texts for the 2026-12 review fixes, area 1 (owned by one editor at a time)."""

FIX_1_ZH = {
    # 1.27: the image toolbar's button is “Sources” again
    "Every region is cut along q (upper plot) and along χ (lower plot). Tick a region to show its curves and outline; "
    "select it to change it below. Delete removes a region you added. Drag a region on the Cake view (χ against q) "
    "to move or resize it; the q map shows it in the same colour, Sources shows its pixels on the detector.":
        "每个区域沿 q（上图）和沿 χ（下图）各切一条曲线。勾选区域以显示其曲线和轮廓；选中后可在下方修改。"
        "按 Delete 删除你添加的区域。在展开图（χ 对 q）上拖动区域可移动或改变大小；q 图用同样的颜色显示它，"
        "“来源”在探测器图上显示它的像素。",
    # 1.6: a calibration file is matched in the folders it was confirmed for; αi carried over to another folder
    "Calibration “{name}” comes from another folder ({folder}). Check that it belongs to these frames, "
    "then use it for this folder.":
        "标定“{name}”来自另一个文件夹（{folder}）。请确认它属于这些帧，再把它用于这个文件夹。",
    "Use “{name}” for This Folder": "把“{name}”用于这个文件夹",
    "Calibration “{name}” is used for the frames in {folder} too.": "标定“{name}”也用于 {folder} 里的帧。",
    "Confirm “{name}” for this folder": "确认把“{name}”用于这个文件夹",
    "Unverified calibration": "标定未验证",
    "αi from another folder: press Enter in αi to keep it": "αi 沿用自另一个文件夹：在 αi 框里按回车以保留",
    "αi {value}° was entered for the frames in {folder}. Press Enter to keep it for this folder, or enter this folder's αi.":
        "αi {value}° 是为 {folder} 里的帧输入的。按回车把它保留给这个文件夹，或输入这个文件夹的 αi。",
    "αi {value}° was entered for the frames in {folder}; the file header of this frame gives {header}°.":
        "αi {value}° 是为 {folder} 里的帧输入的；这一帧的文件头给出 {header}°。",
    "Keep αi for This Folder": "为这个文件夹保留 αi",
    "αi {value}° kept for the frames in {folder}.": "已为 {folder} 里的帧保留 αi {value}°。",
    "From another folder": "沿用自另一个文件夹",
    "Keep": "保留",
    # 1.12: Export writes next to the data, to a folder shown beside it and changed there
    "Export Folder…": "导出文件夹…",
    "Export Folder: {folder}…": "导出文件夹：{folder}…",
    "Choose the folder Export writes to for the frames of this data folder": "选择这个数据文件夹的帧导出到哪个文件夹",
    "Export writes to {folder}": "导出写到 {folder}",
    "Change…": "更改…",
    "Export: choose a folder": "导出：选择文件夹",
    "Export writes next to the data again ({folder}): the folder chosen was for the frames in {data}.":
        "导出又写到数据旁边（{folder}）：之前选的文件夹只用于 {data} 里的帧。",
    "Write CSV curves and a JSON record to {folder} — Ctrl+E": "把 CSV 曲线和 JSON 记录写到 {folder} — Ctrl+E",
    "Export saves the curves and their analysis record. Run analysis only if "
    "you need GIWAXS peaks or a GISAXS size estimate.":
        "“导出”保存曲线和分析记录。需要查找 GIWAXS 衍射峰或估算 GISAXS 粒径时，再点“运行分析”。",
    "Your transmission results are in Curves. Use Export to save the curves and analysis record.":
        "透射结果显示在“曲线”中。用“导出”保存曲线和分析记录。",
    # Export Curves: one command (the command bar, Analyze ▸ Export Curves, the Export step, Ctrl+E)
    "Export Curves": "导出曲线",
    "&Export Curves": "导出曲线(&E)",
    "One CSV per curve (q, I, σ, pixels), a cut region's under its name, and a JSON record of the settings, to the "
    "folder named below it (gimap_analysis/ next to the data unless you change it) — Ctrl+E.":
        "每条曲线一个 CSV（q、I、σ、像素数；切线区域的曲线以区域名命名）以及一份设置的 JSON 记录，写到按钮下方写明的文件夹"
        "（不改时是数据旁边的 gimap_analysis/）— Ctrl+E。",
    "Export Curves, Save the Curves of the Plot and Export New Frames While Watching also write "
    "<frame>_nxcansas.h5: the curves against q (Q in 1/Å, I, σ, the wavelength, distance and αi, and the record) as "
    "NXcanSAS (HDF5), for SasView and other NeXus programs. I(χ) and 2θ curves stay CSV only.":
        "导出曲线、保存这张图的曲线和监视时导出新帧同时写出 <frame>_nxcansas.h5：以 q 为横轴的曲线"
        "（Q 单位 1/Å、I、σ、波长、距离和 αi，以及记录），格式为 NXcanSAS（HDF5），供 SasView 和其他 NeXus 程序读取。"
        "I(χ) 和 2θ 曲线仍只写 CSV。",
    "Export the curves of this frame (menu: Analyze ▸ Export Curves)": "导出这一帧的曲线（菜单：分析 ▸ 导出曲线）",
    # 1.11: no question before Send to Fitting / Export Curves; the status line says which cut Fitting gets
    "Fitting gets the first cut, {source} ({pixels} pixels); selecting or hiding another curve does not change it.":
        "拟合得到的是第一行切线：{source}（{pixels} 个像素）；选中或隐藏其他曲线不会改变它。",
    "To fit {name} instead, press Use band for Fitting in Cuts.": "要改为拟合 {name}，请在“切线”中按“将此带用于拟合”。",
    # Missing αi: a marker beside the αi field and in the Geometry step until αi is given
    "αi missing · 0° used": "缺少 αi · 按 0° 计算",
    "No αi in the file header, the instrument profile or this field: the curves are a preview at 0°. Type αi and press Enter.":
        "文件头、仪器配置和这个框里都没有 αi：曲线是按 0° 算的预览。请输入 αi 并按 Enter。",
}
