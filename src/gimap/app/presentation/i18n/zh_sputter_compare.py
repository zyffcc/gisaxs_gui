"""Chinese texts of Sputter ▸ Compare… (Compare Scans).

Keys are the exact English of ``features/sputter`` (``presentation/views/sputter_compare_view.py``,
``presentation/compare_dialog.py``, ``domain/compare.py``); templates keep their ``{fields}``. Numbers, units, scan
names and file names are not translated.
"""

SPUTTER_COMPARE_ZH = {
    # -- the button and the dialog's layout (sputter_compare_view.py) ------------------------------------------------
    "Compare…": "比较…",
    "Put the results of several scans side by side against the deposited amount: sizes, coverage, film thickness and "
    "the growth stages, for example the same metal on two polymers.":
        "把几条扫描的结果按沉积量并排比较：尺寸、覆盖率、膜厚和生长阶段，例如同一种金属在两种聚合物上。",
    "Compare Scans": "比较扫描",
    "{name}: deposition times missing or inconsistent. Time curves omitted. Try Nominal deposit.":
        "{name} 的沉积时间缺失或不一致，已略去该组时间曲线。可切换到名义沉积量。",
    "Original scan windows only. Extra times excluded.": "仅比较原扫描时间窗，不含按需时间窗。",
    "Open each result in Sputter for extra times. Export All saves on_demand.csv.":
        "请在溅射中分别打开结果查看按需时间窗。全部导出时另存为 on_demand.csv。",
    "{name}: {n} excluded (scan time in s: {times}).": "{name} 未纳入 {n} 个按需窗（采集开始后 {times} 秒）。",
    "{name}: unmatched report, direct readings omitted.": "{name} 的报告与时间窗不符，已略去图样直接读数。",
    "{name}: poor fits in {n} original windows. Check the patterns.": "{name} 原报告中有 {n} 个时间窗拟合较差，请核对图样。",
    "No curves on this axis. Check the scan records.": "该横轴下没有可用曲线，请核对扫描记录。",
    "Nominal deposit": "名义沉积量",
    "Time": "时间",
    "Each line is the solution shown of each window (as chosen on the main screen); the film thickness, the grain "
    "height from its fringe, the optical density and the lateral scale are read from the data without the model (the "
    "report). GIMaP computes none of the values. Tick, rename or add results at the left.":
        "每条线是各时间窗所显示的解（与主屏所选的一致）；膜厚、由晶粒条纹读出的高度、光学致密度和横向尺度不经模型、"
        "直接从数据读出（来自报告）。这些数值都不是 GIMaP 计算的。在左边勾选、改名或添加结果。",
    "Tick the results to compare; double-click a name to change it (the name is used in the plots and files).":
        "勾选要比较的结果；双击名称可以改名（图和文件里用这个名称）。",
    "Add Result…": "添加结果…",
    "A result folder analysed before, also from another results folder.": "以前分析过的结果文件夹，也可以在别的结果文件夹里。",
    "Take the selected result off the list (its files stay).": "把所选结果从列表里拿掉（文件保留）。",
    "Horizontal axis": "横轴",
    "The nominal deposit of each window (rate × time): scans at different rates are compared at the same amount of "
    "metal.": "每个时间窗的名义沉积量（速率 × 时间）：速率不同的扫描在相同金属量处比较。",
    "The time since the onset of the deposition.": "从沉积开始算起的时间。",
    "Growth": "生长",
    "The package's growth descriptors of each result: the metal amount at coverage 0.5 and at the film onset, the "
    "growth laws of size and distance, the stages.":
        "分析包给出的各结果的生长描述量：覆盖率达到 0.5 时和成膜时的金属量、尺寸与间距的生长规律、各生长阶段。",
    "Write the curves and the growth table (CSV) and the plots (PNG, PDF) into a folder.":
        "把曲线和生长表（CSV）以及图（PNG、PDF）写进一个文件夹。",
    # -- behaviour (compare_dialog.py) -------------------------------------------------------------------------------
    "Saved {count} files for {axis} in {folder}": "已保存 {count} 个文件，横轴为{axis}，位置 {folder}",
    "Could not save the comparison. Check the destination and free space. {error}":
        "无法保存比较结果。请检查保存位置和剩余空间。{error}",
    "Tick at least one result to export.": "至少勾选一个结果才能导出。",
    "Unit": "单位",
    "Add the Folder of a Result": "添加一个结果文件夹",
    "Export the Comparison to a Folder": "把比较结果导出到文件夹",
    # -- the quantities, the axis and the growth table (domain/compare.py) -------------------------------------------
    "Film thickness (fringes)": "膜厚（条纹）",
    "Grain height (its fringe)": "晶粒高度（晶粒条纹）",
    "Optical density (α/α_c)²": "光学致密度 (α/α_c)²",
    "Lateral scale 2π/q": "横向尺度 2π/q",
    "Nominal deposit (nm)": "名义沉积量（nm）",
    "Time since the onset (s)": "沉积开始后的时间（s）",
    "{stage} starts at (metal amount, nm)": "{stage}开始于（金属量，nm）",
    "Tick at least one result to compare.": "至少勾选一个结果来比较。",
    "Model family": "模型族",
}
