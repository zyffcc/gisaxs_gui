"""Chinese texts for the 2026-12 review fixes, area 5 (owned by one editor at a time)."""

FIX_5_ZH = {
    # Settings that could not be saved (UserStore.save_problem, shown by the window once per reason)
    "Settings were not saved: {reason}": "设置未保存：{reason}",
    "GIMaP could not read settings.json at startup, so it was left as it is.":
        "GIMaP 启动时未能读取 settings.json，因此没有改动它。",
    "settings.json changed on disk while GIMaP was running. Restart GIMaP to use it.":
        "GIMaP 运行期间 settings.json 在磁盘上被修改。请重新启动 GIMaP 以使用它。",
    # Format Converter: a TIFF whose values no 32-bit type holds exactly
    "64-bit float TIFF for {count} of {total} frames: no 32-bit type holds their values exactly. "
    "Some programs do not open it.":
        "{total} 帧中有 {count} 帧写成 64 位浮点 TIFF：32 位的数据类型无法精确保存这些数值。部分程序打不开这种文件。",
    # A photo dropped on Start opens in SEM
    "{name} opened in SEM Particle Analysis.": "已在 SEM 粒径分析中打开 {name}。",
    "Opened as an ordinary image.": "已按普通图片打开。",
    "For scattering data, open the original detector file (TIFF / CBF / HDF5) in Analyze.":
        "散射数据请在分析中打开原始探测器文件（TIFF / CBF / HDF5）。",
}
