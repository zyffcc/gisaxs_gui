"""Chinese texts for the 2026-12 review fixes, area 3 (owned by one editor at a time)."""

FIX_3_ZH = {
    # Fitting projects (single/project.py)
    "the Fitting curve {name} changed since the project was saved: its saved range and left-out points were not "
    "applied and its fit results are shown as stale. Check the columns, q unit and range, then Fit.":
        "拟合曲线 {name} 在项目保存后改变了：没有套用保存的范围和排除点，拟合结果显示为已过时。"
        "请核对数据列、q 单位和范围，然后重新拟合。",
    # A project opened with files gone (app/project_notice.py)
    "The project keeps the paths as they were saved. If the data moved, open it from its new place and save the "
    "project. Saving now can leave out what is missing; Save Project As… keeps the original.":
        "项目保留保存时的路径。数据移动过的话，请从新位置打开并保存项目。现在保存可能漏掉缺失的内容；"
        "“项目另存为…”会保留原项目。",
    # Joint fit (application/joint_fit.py)
    "{name}: {quantities} not recorded in the file; the current page geometry was used ({values}).":
        "{name}：文件里没有记录 {quantities}，用了当前页面的几何（{values}）。",
    # Import Curves (curve_import.py)
    "Column names not recognized: the columns are read by position (q, I, σ). Check the role above each column.":
        "无法识别列名：按位置读取各列（q、I、σ）。请核对每列上方的用途。",
    "Column names not recognized, and column 3 may not be σ (more than three columns, negative values or larger "
    "than I). Check the role above each column before importing.":
        "无法识别列名，且第 3 列可能不是 σ（多于三列、有负值或大于 I）。导入前请核对每列上方的用途。",
}
