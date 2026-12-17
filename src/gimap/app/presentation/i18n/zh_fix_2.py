"""Chinese texts for the 2026-12 review fixes, area 2 (owned by one editor at a time)."""

FIX_2_ZH = {
    # The automatic analysis's answers follow the folder of the frame (assistant/presentation/guided_folders.py,
    # guided_questions.py, guided_inputs.py) and one calibration saved twice counts once (calibration_match.py).
    "Preselected: {name}, the calibration used for the folder {folder}. Check that it belongs to this "
    "measurement, then apply.":
        "已预选 {name}，即文件夹 {folder} 所用的标定。请确认它属于这次测量，再应用。",
    "Preselected: {name}, the calibration of the last automatic analysis with this detector. Check that it "
    "belongs to this measurement, then apply.":
        "已预选 {name}，即这台探测器上次自动分析所用的标定。请确认它属于这次测量，再应用。",
    "Confirm αi": "确认 αi",
    "Use this αi for the frames of this folder too": "这个文件夹的帧也用这个 αi",
    "⚠ αi {value}° is carried over from the folder {folder}. Confirm it for these data, or enter another value.":
        "⚠ αi {value}° 沿用自文件夹 {folder}。请确认它适用于这些数据，或输入别的值。",
    "{used} used; {other} gives the same geometry": "使用 {used}；{other} 的几何与它相同",
    "the two files agree in distance, beam centre, wavelength, pixel size and detector rotations within rounding: "
    "one calibration saved twice, counted once (the GIMaP calibration is preferred)":
        "两个文件的距离、光束中心、波长、像素尺寸和探测器转角在舍入误差内一致：同一标定存了两份，算作一份（优先用 GIMaP 标定）",
    "{value}° carried over from the folder {folder}, not confirmed for this one":
        "{value}° 沿用自文件夹 {folder}，尚未对这个文件夹确认",
    "answered for a frame in another folder; the αi of these data may differ, and qz depends on it":
        "这是为另一个文件夹里的帧给出的回答；这些数据的 αi 可能不同，而 qz 取决于它",
    # Geometry Calibration (calibration/application/use_cases.py): a read-back that differs removes the file.
    "The saved calibration differs from the selected geometry, so the file was removed. Export again.":
        "保存的标定与所选几何不一致，已删除该文件。请重新导出。",
}
