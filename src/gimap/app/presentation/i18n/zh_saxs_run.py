"""Run Automatic Analysis on SAXS in transmission: its steps, the beam stop it masks, its results at a glance, and the
calibrant frame it recognises."""

SAXS_RUN_ZH = {
    # steps (pipeline_progress)
    "Beam stop": "束流挡块",
    "Numbers without a model": "不依赖模型的数值",
    "Finding and masking the beam stop": "正在查找并掩去束流挡块",
    "R_g, Porod exponent and characteristic length of the full-ring I(q)": "整环 I(q) 的 R_g、Porod 指数和特征长度",
    "Switching the technique (GISAXS, GIWAXS or SAXS)": "正在切换技术（GISAXS、GIWAXS 或 SAXS）",
    # the run's line in Results (guided_outcome)
    "no number without a model": "没有不依赖模型的数值",
    # decisions (transmission_procedure): the αi under Geometry, the beam stop in the step's line
    "not used in transmission": "透射测量中不使用",
    "a transmission measurement: the beam passes through the sample, so there is no sample horizon":
        "透射测量：光束穿过样品，没有样品地平线",
    "masked: {pixels} pixels darker than {threshold} at the beam (one polygon with a 2-pixel margin)":
        "已掩去：光束处暗于 {threshold} 的 {pixels} 个像素（一个多边形，留 2 像素余量）",
    # points to check (transmission_procedure, ring_frames)
    "The dark area at the beam covers {share} % of the detector: more than a beam stop, so it was not masked, and I(q) "
    "at low q may hold the edge of the shadow.":
        "光束处的暗区占探测器的 {share} %，比束流挡块大，因此没有掩去；低 q 处的 I(q) 可能含有阴影的边缘。",
    "Draw the beam stop with Polygon in Analyze ▸ Mask & corrections, then run again.":
        "请在 分析 ▸ 掩膜与校正 中用“多边形”画出束流挡块，然后重新运行。",
    "Find beam stop failed ({error}); I(q) at low q may hold the shadow of the beam stop.":
        "查找束流挡块失败（{error}）；低 q 处的 I(q) 可能含有束流挡块的阴影。",
    "This frame looks like a transmission measurement of a calibrant or powder ({rings} complete rings about the beam "
    "centre, no incidence angle): its I(q) was written, but numbers such as R_g describe particles, not the rings of a "
    "calibrant.":
        "这一帧看起来是标样或粉末的透射测量（围绕光束中心有 {rings} 个完整的环，没有入射角）：已写出它的 I(q)，"
        "但 R_g 等数值描述的是颗粒，而不是标样的衍射环。",
    "If it is a calibrant, use it in Tools ▸ Geometry Calibration. If it is a grazing-incidence frame, give αi and run "
    "again.":
        "如果它是标样，请在 工具 ▸ 几何标定 中使用它。如果它是掠入射帧，请给出 αi 后再运行。",
    "the frame is a transmission frame of a calibrant or powder, not a sample of particles":
        "这一帧是标样或粉末的透射帧，不是颗粒样品",
}
