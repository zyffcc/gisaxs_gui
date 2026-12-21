"""Chinese for Batch Export ▸ Fitting ▸ Orientation of the I(χ) ring (Analyze): Hermans f and rDoC of every frame."""

BATCH_ORIENTATION_ZH = {
    # the choice in the dialog
    "Orientation of the I(χ) ring": "I(χ) 环的取向",
    "GIWAXS: the ring of the I(χ) window in every frame — Hermans f with its systematic range, f_iso, the "
    "relative crystallinity rDoC and the pole model, against frame":
        "GIWAXS：每一帧中 I(χ) 窗口的那个环——Hermans f 及其系统误差范围、f_iso、相对结晶度 rDoC 和极图模型，随帧变化",
    "Drag the purple band over I(q) onto a ring first: its I(χ) is fitted in every frame":
        "请先把 I(q) 上的紫色带拖到一个环上：每一帧都拟合它的 I(χ)",
    "Drag the purple band over I(q) onto a ring first: its I(χ) is fitted in every frame.":
        "请先把 I(q) 上的紫色带拖到一个环上：每一帧都拟合它的 I(χ)。",
    ("Ring: {setup} — the same q window in every frame; the model and direction of Phases and "
     "Indexing ▸ Pole Figure"):
        "环：{setup}——每一帧用同一个 q 窗口；模型和方向取自 物相与指标化 › 极图",
    "q = {low} to {high} Å⁻¹, {model}, {direction}": "q = {low} 至 {high} Å⁻¹，{model}，{direction}",
    # the frame on screen tried in the dialog
    "Not measured — {why}": "未测得——{why}",
    "Pole model: oriented fraction {fraction}, FWHM {fwhm}°, direction {direction}°":
        "极图模型：取向分数 {fraction}，FWHM {fwhm}°，方向 {direction}°",
    "This frame has no I(χ) ring.": "这一帧没有 I(χ) 环。",
    "f not determined: rDoC is not above 3 times its error (no ring above the background in this frame)":
        "f 未确定：rDoC 未超过其误差的 3 倍（这一帧中没有高出背景的环）",
    "f not determined: rDoC lies more than 3 times its error below zero (the background beside the ring lies above "
    "it)": "f 未确定：rDoC 低于零超过其误差的 3 倍（环旁的背景高于环）",
    "f not determined: rDoC is not above 3 times its error (the ring does not stand above the background you gave)":
        "f 未确定：rDoC 未超过其误差的 3 倍（环不高于你给出的背景）",
    "f not determined: I(q) in the window does not stand above I(q) beside it, in any {sector} deg of chi "
    "(no ring in this frame)":
        "f 未确定：在任何 {sector}° 的 χ 范围内，窗口内的 I(q) 都不高于窗口两侧的 I(q)（这一帧中没有环）",
    "the ring's centre in I(q), q = {q} 1/A, is near or past the edge of the q window: part of the ring lies "
    "outside it, and rDoC is too low":
        "环在 I(q) 中的中心 q = {q} Å⁻¹，靠近或越过 q 窗口边缘：环有一部分在窗口外，rDoC 偏低",
    "{n} saturated pixels in the ring: rDoC is too low and f is biased toward an isotropic ring":
        "环中有 {n} 个饱和像素：rDoC 偏低，f 偏向各向同性环的值",
    "f not determined: the moment of the measured chi bins, {f}, is outside [-0.5, 1] (the ring is too weak for "
    "its orientation)":
        "f 未确定：测得 χ 分档的矩 {f} 超出 [−0.5, 1]（环太弱，定不出取向）",
    "pole fit not determined: {reasons}": "极图拟合未确定：{reasons}",
    "two directions: these planes parallel and perpendicular to the substrate (the fraction columns); f averages them":
        "两个取向：这组晶面平行于和垂直于基底（见 fraction 各列）；f 是两者的平均",
    "Two directions: {parallel} of the crystallites with these planes parallel to the substrate, {perpendicular} "
    "perpendicular, {random} random": "两个取向：{parallel} 的晶粒这组晶面平行于基底，{perpendicular} 垂直于基底，{random} 无规",
    "the systematic range of f is incomplete": "f 的系统误差范围不完整",
    # the end of the batch
    "orientation of the ring: {measured} of {frames} frames": "环的取向：{frames} 帧中测得 {measured} 帧",
    "orientation of the ring: {measured} of {frames} frames — {why}": "环的取向：{frames} 帧中测得 {measured} 帧 — {why}",
    "f not determined in {n} frame(s): the note column says why": "{n} 帧的 f 未确定：原因见 note 列",
}
