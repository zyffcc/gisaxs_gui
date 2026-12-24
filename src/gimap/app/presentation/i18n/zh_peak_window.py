"""Chinese for Fit Peaks in a Window (Analyze): several peaks and an amorphous halo in one q window, Xc and sizes."""

PEAK_WINDOW_ZH = {
    "χ²ᵣ = {chi2}: the points scatter about the fit much less than their σ (neighbouring bins share pixels, or the σ "
    "of a summed or smoothed curve are too large); the ± keep the σ of the points and are larger than the scatter "
    "alone would give": "χ²ᵣ = {chi2}：数据点围绕拟合的散布远小于它们的 σ（相邻分箱共用像素，或求和、平滑后的曲线 σ 偏大）；"
    "± 仍按数据点的 σ 计算，比只按散布得到的误差大",
    # where it opens
    "Fit Peaks…": "拟合峰…",
    "Fit Peaks in a Window: overlapping peaks and an amorphous halo in one q window of I(q), with d, crystallite "
    "sizes and the apparent crystallinity":
        "窗口内拟合峰：在 I(q) 的一个 q 窗口内同时拟合重叠的峰和非晶峰，给出 d、晶粒尺寸和表观结晶度",
    "Fit &Peaks in a Window…": "窗口内拟合峰(&P)…",
    "Overlapping peaks and an amorphous halo in one q window of I(q): d, crystallite sizes and the apparent "
    "crystallinity": "在 I(q) 的一个 q 窗口内拟合重叠的峰和非晶峰：d、晶粒尺寸和表观结晶度",
    # the window
    "Fit Peaks in a Window": "窗口内拟合峰",
    "Residual (data − fit) / σ": "残差（数据 − 拟合）/ σ",
    "{n} saturated pixels lie under it: its height and area are too small and its FWHM too wide (L too small); measure "
    "it with a shorter exposure or an attenuator":
        "其下有 {n} 个饱和像素：峰高和面积偏小，FWHM 偏宽（L 偏小）；请用更短的曝光或加衰减片重测",
    "Xc too small: the top of a peak is saturated": "Xc 偏小：有峰的峰顶饱和",
    "Widths of orders {orders} (d = {d} nm) grow with q like strain (Williamson–Hall): L₀ = {size}, ε = {strain}":
        "{orders} 级衍射峰（d = {d} nm）的宽度随 q 增大，符合应变展宽（Williamson–Hall）：L₀ = {size}，ε = {strain}",
    "Widths of orders {orders} (d = {d} nm) grow with the square of the order (paracrystal): L₀ = {size}, g = {g}":
        "{orders} 级衍射峰（d = {d} nm）的宽度随级数的平方增大，符合仲晶无序（paracrystal）：L₀ = {size}，g = {g}",
    "Widths of orders {orders} (d = {d} nm) grow with the order; strain (Williamson–Hall: L₀ = {wh_size}, "
    "ε = {strain}) and a spread of the spacing (paracrystal: L₀ = {pc_size}, g = {g}) fit them alike: {why}":
        "{orders} 级衍射峰（d = {d} nm）的宽度随级数增大；应变（Williamson–Hall：L₀ = {wh_size}，ε = {strain}）"
        "和间距的分散（仲晶：L₀ = {pc_size}，g = {g}）同样符合：{why}",
    "Widths of orders {orders} (d = {d} nm) scatter about both lines more than their errors allow, so neither set of "
    "values is reliable (Williamson–Hall: L₀ = {wh_size}, ε = {strain}; paracrystal: L₀ = {pc_size}, g = {g}): check "
    "the fit of each peak":
        "{orders} 级衍射峰（d = {d} nm）的宽度在两条直线周围的分散都超出其误差，两组数值都不可靠（Williamson–Hall："
        "L₀ = {wh_size}，ε = {strain}；仲晶：L₀ = {pc_size}，g = {g}）：请检查每个峰的拟合",
    "L₀ is from integral breadths (area ÷ height) with K = 1, the L column from each FWHM with K = 0.9: compare L₀ with "
    "L₀ only": "L₀ 由积分宽度（面积 ÷ 峰高）按 K = 1 得到，L 列由各峰的 FWHM 按 K = 0.9 得到：L₀ 只与 L₀ 比较",
    "Widths of orders {orders} (d = {d} nm) do not grow with the order beyond their errors: the size alone broadens "
    "them, L₀ = {size}":
        "{orders} 级衍射峰（d = {d} nm）的宽度不随级数增大（在误差范围内）：只有尺寸展宽，L₀ = {size}",
    "the instrument's width is not given: L₀ is a lower bound": "未给出仪器宽度：L₀ 是下限",
    "the beam footprint is not removed: it widens the higher orders too, so ε and g are upper bounds (give Beam height "
    "and Sample length to remove it)":
        "未扣除光斑足迹：它也会展宽高级峰，因此 ε 和 g 是上限（给出光束高度和样品长度即可扣除）",
    "the beam footprint is not removed: it widens the higher orders too, so ε and g are upper bounds":
        "未扣除光斑足迹：它也会展宽高级峰，因此 ε 和 g 是上限",
    "the beam footprint is not removed: it widens every order, so L₀ is a lower bound (give Beam height and Sample "
    "length to remove it)":
        "未扣除光斑足迹：它会展宽每一级峰，因此 L₀ 是下限（给出光束高度和样品长度即可扣除）",
    "the beam footprint is not removed: it widens every order, so L₀ is a lower bound":
        "未扣除光斑足迹：它会展宽每一级峰，因此 L₀ 是下限",
    "three orders cannot tell them apart": "三级峰无法区分两者",
    "their χ² differ by less than 4": "两者的 χ² 相差小于 4",
    "This frame has no I(q) curve to fit.": "这一帧没有可拟合的 I(q) 曲线。",
    "Peak": "峰号",
    "Area": "面积",
    "Area (I·Å⁻¹)": "面积 (I·Å⁻¹)",
    "Fit the peaks and the halo in the window (Ctrl+Return)": "拟合窗口内的峰和非晶峰（Ctrl+Return）",
    "The peaks as a CSV table with its settings, and a JSON record beside it": "把峰保存为带设置的 CSV 表格，旁边附 JSON 记录",
    "Use in Batch Export": "用于批量导出",
    "Batch Export ▸ Fitting fits these peaks in every frame, each frame starting from the one before":
        "批量导出 ▸ 拟合会在每一帧拟合这些峰，每帧从上一帧的结果开始",
    "Curve and window": "曲线与窗口",
    "Which I(q) curve of this frame to fit": "拟合这一帧的哪条 I(q) 曲线",
    "Window from": "窗口从",
    "Drag the shaded band or its edges on the plot to set the window.": "在图上拖动阴影带或其边缘来设定窗口。",
    "Find Peaks": "找峰",
    "Start from the peaks the automatic search finds in the window": "以自动寻峰在窗口内找到的峰作为初值",
    "No peaks: add them by clicking the plot": "清空峰：之后在图上点击添加",
    "Click the plot, or type a position and press Add Peak, to add a peak; drag its line to move it; Remove Peak, or "
    "a right-click on the line, removes it.":
        "在图上点击，或输入位置后按“添加峰”，即可添加一个峰；拖动它的竖线可移动；“删除峰”或右键单击竖线可删除它。",
    "At": "位置",
    "Add Peak": "添加峰",
    "The integral of the peak over {axis}, in the curve's intensity × Å⁻¹ (as reduced, after Mask & corrections); "
    "with several peaks, also in % of the largest in the window":
        "峰对 {axis} 的积分，单位为曲线强度 × Å⁻¹（约化后的强度，已做掩膜与校正）；有多个峰时还给出占窗口内最大峰的百分比",
    "The window did not lie on this curve: it now spans the whole curve, with the peaks found on it.":
        "原来的窗口不在这条曲线上：现在窗口覆盖整条曲线，起始峰也在这条曲线上重新查找。",
    "Where to add a starting peak, on the plot's x axis: the q of a reflection the search did not start on (a "
    "shoulder, the second of a close pair)": "在图的横轴上添加起始峰的位置：自动搜索没有给出的衍射的 q（肩峰、相距很近的一对峰中的第二个）",
    "Add a starting peak at the position typed beside it, as a click on the plot does":
        "在旁边输入的位置添加一个起始峰，与在图上点击相同",
    "Remove Peak": "删除峰",
    "Remove the peak selected in the table; none selected: the last one added": "删除表中选中的峰；未选中时删除最后添加的峰",
    "One shape for every peak; the pseudo-Voigt fits one Lorentzian fraction η for all":
        "所有峰用同一峰形；Pseudo-Voigt 对所有峰拟合同一个洛伦兹比例 η",
    "Amorphous halo": "非晶峰",
    "Broad Gaussian": "宽高斯峰",
    "Measured amorphous curve": "实测非晶曲线",
    "A broad amorphous component under the peaks. With it, the fit gives the apparent crystallinity Xc.":
        "峰下方的宽非晶成分。加上它，拟合会给出表观结晶度 Xc。",
    "Halo": "非晶峰",
    "The halo is at least this wide (FWHM) and 3 × the widest peak": "非晶峰的半高宽至少为此值，且至少是最宽晶体峰的 3 倍",
    "At least": "最小宽度",
    "No amorphous curve": "没有非晶曲线",
    "Amorphous Curve…": "非晶曲线…",
    "From a File…": "从文件…",
    "An I(q) table of the amorphous state (q in Å⁻¹ in the first column)": "非晶态的 I(q) 表格（第一列为 q，单位 Å⁻¹）",
    "The Curve of This Frame": "这一帧的曲线",
    "The chosen curve of the frame shown in Analyze now (open the amorphous frame first, e.g. the melt or the first "
    "frame of a crystallisation)":
        "分析中当前显示的帧的所选曲线（先打开非晶态的帧，例如熔体，或结晶过程的第一帧）",
    "Crystallite size (Scherrer)": "晶粒尺寸（Scherrer）",
    "L = 2πK / FWHM; without the instrument's width L is a lower bound; in GIWAXS give the footprint":
        "L = 2πK / FWHM；不给仪器展宽时 L 是下限；GIWAXS 请给出光斑足迹",
    "Beam height": "光束高度",
    "Sample length": "样品长度",
    "not given": "未给出",
    "The beam's height (FWHM) at the sample. In GIWAXS the beam lights height / sin αi of the sample, and a "
    "ring from every point of it lands elsewhere on the detector: each peak is fitted convolved with that "
    "footprint, so its FWHM is the crystallites' own":
        "光束在样品处的高度（半高宽）。GIWAXS 中光束照亮样品上 高度 / sin αi 的长度，其上每一点散射的环落在探测器上不同位置："
        "每个峰与这个足迹卷积后拟合，所以拟合的半高宽是晶粒本身的",
    "The sample's length along the beam: the footprint ends there (the sample centred on the beam). "
    "Either value alone is enough: the length alone when the beam lights the whole sample":
        "样品沿光束方向的长度：足迹到此为止（假定样品居中于光束）。只给其中一个也可以：光束照亮整个样品时只给长度",
    "Footprint removed: {length} mm lit at αi = {alpha}°; the FWHM in the table are the peaks' own, without the "
    "footprint's broadening":
        "已去除光斑足迹：αi = {alpha}° 时照亮 {length} mm；表中的半高宽是峰本身的，不含足迹造成的展宽",
    "≥: a lower bound. The width the instrument adds is not removed: give Instrument FWHM (from a standard) under "
    "Crystallite size.":
        "≥：下限。仪器带来的展宽没有扣除：请在“晶粒尺寸（Scherrer）”下给出仪器半高宽（由标样得到）。",
    "χ²ᵣ = {chi2}: the points scatter about the fit far more than their σ (another peak shape, a missing peak, a "
    "sloping background; for a strong peak the σ of its counts are small); the ± are scaled by √χ²ᵣ and include how "
    "far each peak moves with the window's edges":
        "χ²ᵣ = {chi2}：数据点围绕拟合的离散远大于它们的 σ（峰形不同、少了一个峰、背景倾斜；强峰计数的 σ 很小）；"
        "± 已乘以 √χ²ᵣ，并包含窗口边界使每个峰移动的量",
    "calibration: this geometry places the {lines} lines of its standard (q = {low}–{high} Å⁻¹) within {largest} % of "
    "their q, so no q or d here is known better than that, and another peak shape, fit window or sample position adds "
    "to it; a shift between frames with this geometry is not limited by it":
        "标定：这个几何使其标样的 {lines} 条谱线（q = {low}–{high} Å⁻¹）落在各自 q 的 {largest} % 以内，所以这里的 q 或 d "
        "都不会比这更准，换一种峰形、拟合窗口或样品位置还会再加上一些；同一几何下各帧之间的移动不受此限",
    "calibration: this geometry places the {lines} lines of its standard within {largest} % of their q, so no q or d "
    "here is known better than that, and another peak shape, fit window or sample position adds to it; a shift between "
    "frames with this geometry is not limited by it":
        "标定：这个几何使其标样的 {lines} 条谱线落在各自 q 的 {largest} % 以内，所以这里的 q 或 d 都不会比这更准，"
        "换一种峰形、拟合窗口或样品位置还会再加上一些；同一几何下各帧之间的移动不受此限",
    "peaks above {high} Å⁻¹ lie beyond the standard's lines, where the calibration's error can be larger":
        "高于 {high} Å⁻¹ 的峰在标样谱线范围以外，那里标定的误差可能更大",
    "this curve is not a full ring: an error of the beam centre does not cancel on it as on the standard's rings, so "
    "the calibration's error can be larger":
        "这条曲线不是完整的环：光束中心的误差不像在标样的环上那样相互抵消，所以标定的误差可能更大",
    "a sample 1 mm nearer to or farther from the detector than the standard was moves every q and d by up to "
    "{per_mm} % (distance {distance} mm)":
        "样品若比标样离探测器近或远 1 mm，所有 q 和 d 会移动最多 {per_mm} %（距离 {distance} mm）",
    "the footprint is not removed: {why}": "未去除光斑足迹：{why}",
    "the footprint removed at each frame's αi": "按每一帧的 αi 去除光斑足迹",
    "Peak positions: {text}": "峰位：{text}",
    "A cut along qy has no amorphous halo to separate: no Xc": "沿 qy 的切线没有需要分离的非晶峰：不给 Xc",
    "Lateral coherence length L∥ = 2πK / FWHM along qy: the in-plane extent of ordered domains (a lower bound "
    "without the instrument's width along qy)":
        "横向相干长度 L∥ = 2πK / 沿 qy 的半高宽：有序畴在面内的尺度（不给沿 qy 的仪器展宽时是下限）",
    "a cut along qy, which the footprint along the beam hardly broadens": "沿 qy 的切线，光束方向的足迹几乎不使它变宽",
    "Lit: {length} mm of the sample along the beam at αi = {alpha}° ({how})":
        "照亮：αi = {alpha}° 时沿光束照亮样品 {length} mm（{how}）",
    "beam height / sin αi": "光束高度 / sin αi",
    "the sample's length": "样品长度",
    "beam height / sin αi, inside the sample": "光束高度 / sin αi，在样品之内",
    "the sample's length: the beam is longer": "样品长度：光束照到的比样品长",
    "This curve's frame has no αi: the footprint cannot be removed": "这条曲线所在的帧没有 αi：无法去除光斑足迹",
    "the peaks are narrower than {length} mm lit would make them (χ²ᵣ {with_it} with it, {without} without): "
    "check Beam height and Sample length":
        "峰比照亮 {length} mm 时应有的宽度还窄（带足迹 χ²ᵣ {with_it}，不带 {without}）：请检查光束高度和样品长度",
    "the frame has no incidence angle αi": "这一帧没有入射角 αi",
    "the frame is in transmission: the beam crosses the sample instead of lighting a length of it":
        "这一帧是透射测量：光束穿过样品，不在样品上照亮一段长度",
    "Not used in transmission: the beam crosses the sample instead of grazing along it.":
        "透射测量不用：光束穿过样品，而不是掠过样品表面。",
    "the frame has no sample–detector distance or wavelength": "这一帧没有样品到探测器的距离或波长",
    "a lower bound: the footprint's width hides the peak's own": "下限：光斑足迹的展宽掩盖了峰本身的宽度",
    "{low}–{high} nm for the footprint ±10 %": "足迹 ±10 % 时为 {low}–{high} nm",
    "as narrow as the fit allows: the broadening hides the peak's own width": "已窄到拟合允许的下限：展宽掩盖了峰本身的宽度",
    "The Scherrer constant K (0.9 for crystallites of about equal sides)": "Scherrer 常数 K（各边长度相近的晶粒取 0.9）",
    "Instrument FWHM": "仪器半高宽",
    # Instrument FWHM from a calibrant's rings (peak_window_resolution.py)
    "Instrument FWHM from the rings of {name}: interpolated at q = {q} Å⁻¹ between its rings at {low} and {high} Å⁻¹.":
        "仪器半高宽取自 {name} 的环：在它位于 {low} 和 {high} Å⁻¹ 的两个环之间插值到 q = {q} Å⁻¹。",
    "Instrument FWHM from the ring of {name} at q = {ring} Å⁻¹, its ring nearest to this window.":
        "仪器半高宽取自 {name} 位于 q = {ring} Å⁻¹ 的环，即离这个窗口最近的环。",
    "The ring widths of {name} are not used: this frame was measured with another {differences}.":
        "未使用 {name} 的环宽：这一帧测量时的{differences}不同。",
    "Stop taking Instrument FWHM from the calibrant's rings": "不再从标样的环取仪器半高宽",
    "The ring widths of {name} are not used on a cut along qy: they are radial widths at the rings' q, not the "
    "resolution along qy.": "沿 qy 的切线不使用 {name} 的环宽：它们是环所在 q 处的径向宽度，不是沿 qy 的分辨率。",
    "Fit Peaks in a Window removes the ring widths of {name} from the peaks of frames with the same distance, "
    "wavelength and pixel size; later sessions offer them for such frames.":
        "窗口内拟合峰会从距离、波长和像素尺寸相同的帧的峰中扣除 {name} 的环宽；以后的会话会为这样的帧提供它们。",
    "The rings of {name}, given as the instrument's resolution on {date}, match this frame's distance, wavelength "
    "and pixel size. Use them only if the beam size and the slits are as they were then.":
        "{name} 的环于 {date} 被用作仪器分辨率，与这一帧的距离、波长和像素尺寸一致。只有当光束尺寸和狭缝与当时相同时"
        "才使用它们。",
    "The rings of {name}, given as the instrument's resolution in an earlier session, match this frame's "
    "distance, wavelength and pixel size. Use them only if the beam size and the slits are as they were "
    "then.":
        "{name} 的环曾在以前的会话中被用作仪器分辨率，与这一帧的距离、波长和像素尺寸一致。只有当光束尺寸和狭缝与当时"
        "相同时才使用它们。",
    "Use Them": "使用它们",
    "Take Instrument FWHM from these rings, for frames of this set-up": "仪器半高宽取自这些环，用于这一装置的帧",
    "not known": "未知",
    "The FWHM a perfect crystal gives in this set-up, removed in quadrature. A .poni holds no width: open a frame of "
    "a calibrant of large crystallites (LaB₆, Si, CeO₂) taken in this set-up, Run Automatic Analysis, and press Use "
    "as Instrument Resolution under its peak table; or type it here":
        "理想晶体在本装置中给出的半高宽，按平方差扣除。.poni 文件不含宽度：请打开在本装置中测得的大晶粒标准样（LaB₆、Si、CeO₂）"
        "的帧，运行自动分析，然后按其峰表下方的“用作仪器分辨率”；或在此直接输入",
    # what it says
    "No peaks yet: Find Peaks, or click the plot.": "还没有峰：点击“找峰”，或在图上点击。",
    "A paragraph for a paper's Methods: how the curve was made and how its peaks were fitted, in the program's "
    "language (the arrow: in English or Chinese)":
        "供论文方法部分使用的段落：曲线是怎样得到的，峰是怎样拟合的；使用程序当前的语言（箭头：英文或中文）",
    "Find Peaks found no peak above the background of this window. A peak needs background on both sides: "
    "widen the window, or click the plot at the peak.":
        "“找峰”在这个窗口里没有找到高于背景的峰。峰的两侧都需要有背景：请加宽窗口，或在图上点击峰的位置。",
    "Find Peaks again: the broad maximum is then fitted as the halo.": "请再次点击“找峰”：宽的极大随后会作为非晶峰拟合。",
    "The maximum at q = {values} Å⁻¹ is as broad as an amorphous halo: choose Amorphous halo ▸ Broad "
    "Gaussian (or Measured amorphous curve) and Find Peaks again, so that it is fitted as the halo.":
        "q = {values} Å⁻¹ 处的极大和非晶峰一样宽：请选择“非晶峰 ▸ 宽高斯峰”（或“实测非晶曲线”）后再点“找峰”，"
        "让它作为非晶峰拟合。",
    "Find Peaks found only the halo, at q = {values} Å⁻¹, and no peak standing 5σ above the curve beside it: "
    "click the plot at a peak to add one.":
        "“找峰”只找到了 q = {values} Å⁻¹ 处的非晶峰，旁边没有高出曲线 5σ 的峰：请在图上点击峰的位置来加一个。",
    "{count} starting peaks at {axis} = {values} Å⁻¹": "{count} 个起始峰，{axis} = {values} Å⁻¹",
    "1 starting peak at {axis} = {values} Å⁻¹": "1 个起始峰，{axis} = {values} Å⁻¹",
    "η = {eta} (0: Gaussian, 1: Lorentzian)": "η = {eta}（0：高斯，1：洛伦兹）",
    "Apparent crystallinity Xc = {value} ({meaning})": "表观结晶度 Xc = {value}（{meaning}）",
    ("Xc is {out} out of plane and {inside} in plane: the peaks are textured, so the Xc of the full ring changes with "
     "the texture as well as with the crystalline fraction. Compare it only between frames of like texture, or compare "
     "a ring's rDoC, its relative crystallinity from the intensity over every orientation (Batch Export ▸ "
     "Orientation)."):
        "面外 Xc 为 {out}，面内为 {inside}：这些峰有织构，所以整个环的 Xc 不仅随结晶分数变化，也随织构变化。"
        "只在织构相同的帧之间比较它，或者比较某个环的 rDoC，即由所有取向上的强度得到的相对结晶度（批量导出 ▸ 取向）。",
    "Xc is {out} out of plane and {inside} in plane.": "面外 Xc 为 {out}，面内为 {inside}。",
    "textured: Xc out of plane {out}, in plane {inside}": "有织构：面外 Xc {out}，面内 {inside}",
    "Xc of the sectors not determined: {reasons}": "扇区的 Xc 未确定：{reasons}",
    "out of plane": "面外",
    "in plane": "面内",
    "{sector}: {reason}": "{sector}：{reason}",
    "the sector covers {share} of the window (the missing wedge, the mask or the detector's edge)":
        "该扇区只覆盖窗口的 {share}（缺失楔形区、掩膜或探测器边缘）",
    "the sector has a gap of {share} of the window": "该扇区有一段占窗口 {share} 的空缺",
    "the sector holds {points} points for {free} amplitudes": "该扇区只有 {points} 个点，却要拟合 {free} 个幅度",
    "no amorphous halo in the sector above {sigmas}σ (amplitude {value} times the ring's)":
        "该扇区中没有高于 {sigmas}σ 的非晶峰（幅度为整个环的 {value} 倍）",
    ("the sector's peaks do not keep the shapes of the full ring (χ²ᵣ {chi2} against {ring}): refraction or strain "
     "moves them, or they are broader"):
        "该扇区的峰与整个环的峰形不符（χ²ᵣ {chi2}，整个环为 {ring}）：折射或应变使峰移动，或峰更宽",
    "the window fit keeps no shapes to fit the sectors with": "窗口拟合没有留下可用于拟合扇区的峰形",
    "the texture changes across the frames, and Xc follows it as well (CHECK in the README)":
        "各帧的织构在变化，Xc 也随之变化（见 README 中的 CHECK）",
    "Xc not determined: {reason}": "Xc 未确定：{reason}",
    "the fit leaves χ²ᵣ = {chi2}: compare the curve and the fit before using Xc (a peak or a halo shape the fit misses "
    "changes it)":
        "拟合后 χ²ᵣ = {chi2}：使用 Xc 之前请比较曲线和拟合（拟合漏掉的峰或晕的形状会改变它）",
    "No halo: add one to get the apparent crystallinity.": "没有非晶峰：加上非晶峰才能得到表观结晶度。",
    "χ²ᵣ = {chi2} · {points} points · {source}": "χ²ᵣ = {chi2} · {points} 个点 · {source}",
    "Fitted. Check the residual: a pattern in it means a peak is missing or the window is too wide.":
        "已拟合。请看残差：残差中若有规律的起伏，说明缺了峰或窗口太宽。",
    "Not fitted: {reason}": "未能拟合：{reason}",
    "Fitted; {note}. Check the residual: a pattern in it means a peak is missing or the window is too wide.":
        "已拟合；{note}。请检查残差：残差中有规律说明缺少一个峰或窗口太宽。",
    "A starting peak is already at {value} Å⁻¹, within one point of the curve: two peaks there cannot be told apart. "
    "Drag its line to move it.":
        "{value} Å⁻¹ 处已有一个起始峰，相距不到曲线上的一个点：那里的两个峰无法区分。拖动它的竖线来移动它。",
    "Choose the amorphous curve first (Amorphous Curve…).": "请先选择非晶曲线（非晶曲线…）。",
    "Batch Export ▸ Fitting ▸ Peaks in a window now fits these peaks in every frame.":
        "批量导出 ▸ 拟合 ▸ 窗口内的峰 现在会在每一帧拟合这些峰。",
    "The frame changed: fit again for this frame.": "帧已更换：请对这一帧重新拟合。",
    "Add a peak inside the window: click there, or type a position between its ends.":
        "请在窗口内添加峰：在窗口内点击，或输入窗口两端之间的位置。",
    "Fitting…": "正在拟合…",
    "Amorphous curve": "非晶曲线",
    "Curve tables (*.csv *.txt *.dat);;All files (*)": "曲线表格 (*.csv *.txt *.dat);;所有文件 (*)",
    "Save the peaks": "保存峰表",
    "Peak {number}": "峰 {number}",
    "Peak {number}: drag to move, right-click to remove": "峰 {number}：拖动可移动，右键单击可删除",
    ("1D and not corrected for orientation; the ± is statistical, and the window, the halo's shape and the texture "
     "move Xc too: compare only curves measured, cut and fitted alike"):
        "一维，未做取向校正；± 只含统计误差，窗口、非晶峰的形状和织构也会改变 Xc：只在测量、切线和拟合方式都相同的曲线之间比较",
    "no crystalline peak detected (Xc < {bound} at 95 %)": "未检测到晶体峰（Xc < {bound}，95 % 置信）",
    "starting peaks at {values} Å⁻¹ lie within one point of the curve of another and were fitted as one: two peaks "
    "there cannot be told apart":
        "位于 {values} Å⁻¹ 的起始峰与另一个相距不到曲线上的一个点，已合并为一个峰拟合：那里的两个峰无法区分",
    # Batch Export ▸ Fitting ▸ Peaks in a window
    "Peaks in a window": "窗口内的峰",
    "The peaks (and the amorphous halo) set in Curves ▸ Fit Peaks in a Window, fitted in every frame: Xc and the "
    "peaks against frame": "在“曲线 ▸ 窗口内拟合峰”中设定的峰（及非晶峰），逐帧拟合：得到 Xc 和各峰随帧的变化",
    "Set it up first: Fit Peak… beside a peak trace of the Series tab, or Curves ▸ Fit Peaks in a Window…, then Use in "
    "Batch Export":
        "请先设定：序列页峰曲线旁的“拟合峰…”，或 曲线 ▸ 窗口内拟合峰…，然后点“用于批量导出”",
    "Set up the window first: Curves ▸ Fit Peaks in a Window…, then Use in Batch Export.":
        "请先设定窗口：曲线 ▸ 窗口内拟合峰…，然后点“用于批量导出”。",
    "Window: {setup} (change it in Fit Peaks in a Window…)": "窗口：{setup}（在“窗口内拟合峰…”中修改）",
    "{curve}, q = {low} to {high} Å⁻¹, {peaks} peaks, {halo}": "{curve}，q = {low} 至 {high} Å⁻¹，{peaks} 个峰，{halo}",
    "{curve}, q = {low} to {high} Å⁻¹, 1 peak, {halo}": "{curve}，q = {low} 至 {high} Å⁻¹，1 个峰，{halo}",
    "no halo": "无非晶峰",
    "broad Gaussian halo": "宽高斯非晶峰",
    "measured amorphous curve": "实测非晶曲线",
    "Not fitted — {why}": "未能拟合 — {why}",
    "Peak {number}: q = {q} Å⁻¹ (d = {d} Å), FWHM {w} Å⁻¹, area {a}":
        "峰 {number}：q = {q} Å⁻¹（d = {d} Å），半高宽 {w} Å⁻¹，面积 {a}",
    "This frame has no curve {curve}.": "这一帧没有曲线 {curve}。",
    "peaks in a window: {fitted} of {frames} frames fitted": "窗口内的峰：{frames} 帧中拟合了 {fitted} 帧",
    "peaks in a window: {fitted} of {frames} frames fitted — {why}": "窗口内的峰：{frames} 帧中拟合了 {fitted} 帧 — {why}",
    "Xc not determined in {n} frame(s): the note column says why": "{n} 帧的 Xc 未确定：原因见“说明”列",
    # the notes of a peak and the reasons
    "no size: the peak is not resolved from its neighbour": "无尺寸：这个峰与相邻峰没有分开",
    "no size: the peak is not significant, so its width is not determined": "无尺寸：这个峰不显著，宽度无法确定",
    "not indexed: the peak is too wide (FWHM above 15 % of its q, or at its limit) to name one reflection":
        "未指标化：这个峰太宽（FWHM 超过其 q 的 15 %，或停在上限），无法对应到一个反射",
    "no size: the width ended at its limit (half the window), so it is not determined":
        "无尺寸：宽度停在上限（窗口的一半），无法确定",
    "a lower bound: the instrument's width is not given": "下限：没有给出仪器展宽",
    "a lower bound: the peak spans few points": "下限：峰只覆盖很少几个点",
    "no peaks to fit: add at least one": "没有可拟合的峰：请至少添加一个",
    "only {points} points of the curve lie in the window, fewer than the {values} values to fit: widen the window, "
    "or move it onto the curve": "曲线只有 {points} 个点落在窗口内，少于要拟合的 {values} 个参数：请加宽窗口，或把窗口移到曲线上",
    "no amorphous curve given": "没有给出非晶曲线",
    "the amorphous curve does not cover the window": "非晶曲线没有覆盖整个窗口",
    "the amorphous curve has no intensity in the window": "非晶曲线在窗口内没有强度",
    "the window is too narrow for a halo at least {width} wide: widen it to more than {half}":
        "窗口太窄，放不下至少 {width} 宽的非晶峰：请加宽到 {half} 以上",
    "the fit did not converge ({reason})": "拟合没有收敛（{reason}）",
    "unresolved from peak {others}: only their sum is determined": "与峰 {others} 未分开：只有它们的面积之和是确定的",
    "not significant (area < 3 × its error)": "不显著（面积小于其误差的 3 倍）",
    "as wide as half the window": "宽达窗口的一半",
    "the centre stopped at an edge of the window: no peak there, or the window cuts it":
        "峰心停在窗口边缘：那里没有峰，或窗口截断了它",
    "Frame on screen: {frame}": "屏幕上的帧：{frame}",
    "Started from the values the last batch fitted this frame from.":
        "从上一次批量导出拟合这一帧时所用的初值开始。",
    ("Started from the window's own values, which the batch uses only for its first frame: on a frame far from where "
     "the window was set up, the peaks can differ from the batch's. After a batch, a trial of one of its frames starts "
     "as the batch did."):
        "从窗口自身的初值开始；批量导出只在第一帧用这些初值：在离设置窗口的那一帧较远的帧上，峰可能与批量导出的不同。"
        "批量导出之后，试拟合其中某一帧时会像批量导出那样开始。",
    "a gap of the curve (bins without pixels) lies under the peak: its width and area rest on fewer points":
        "峰下有曲线的缺口（没有像素的格点）：它的宽度和面积依据的点更少",
    "the halo's width ended at its lower limit": "非晶峰的宽度停在了下限",
    "the halo's width ended at its upper limit: widen the window": "非晶峰的宽度停在了上限：请加宽窗口",
    "{share} of the halo lies outside the window: widen it": "非晶峰有 {share} 落在窗口外：请加宽窗口",
    "the halo trades off with the background (ρ = {rho}): widen the window or give a measured amorphous curve":
        "非晶峰与背景此消彼长（ρ = {rho}）：请加宽窗口，或给出实测非晶曲线",
    "the halo trades off with the peaks (ρ = {rho})": "非晶峰与晶体峰此消彼长（ρ = {rho}）",
    "the halo trades off with peak {number} (ρ = {rho})": "非晶峰与峰 {number} 此消彼长（ρ = {rho}）",
    "No peak width is available for this peak.": "这个峰没有可用的宽度。",
    "The peak is a broad halo (FWHM {fwhm} Å⁻¹ = {share} of its q): amorphous or liquid-like order, not "
    "crystallites. Its correlation length 2π/FWHM ≈ {length} nm is not a crystal size.":
        "这个峰是宽的非晶峰（FWHM {fwhm} Å⁻¹，为其 q 的 {share}）：是非晶或类液体的有序，不是晶粒。"
        "它的关联长度 2π/FWHM ≈ {length} nm 不是晶粒尺寸。",
    "The peak (FWHM {fwhm} Å⁻¹) is not broader than the instrumental width {width} Å⁻¹, so its size cannot be "
    "resolved.": "这个峰（FWHM {fwhm} Å⁻¹）不比仪器展宽 {width} Å⁻¹ 更宽，无法分辨其尺寸。",
    "Reflection": "衍射指认",
    "{phase} ({hkl}): q = {q} Å⁻¹, d = {d} Å": "{phase} ({hkl})：q = {q} Å⁻¹，d = {d} Å",
    "{phase} ({hkl}) at q = {q_hkl} Å⁻¹: the peak lies {delta} Å⁻¹ from it (d {relative} %), within "
    "δ = {tolerance} Å⁻¹ = max(3σ(q), FWHM/2).":
        "{phase} ({hkl}) 位于 q = {q_hkl} Å⁻¹：峰与它相差 {delta} Å⁻¹（d 相差 {relative} %），在 "
        "δ = {tolerance} Å⁻¹ = max(3σ(q), FWHM/2) 之内。",
    "Also within δ: {items}.": "δ 之内还有：{items}。",
    "Another reflection of the phases shown lies under this peak (within FWHM/2): one peak may hold both, so its q "
    "and d can lie between theirs and L may be too small. Add a starting peak at the other reflection (Add Peak), or "
    "fit a χ region where one of them dominates.":
        "所示物相的另一个衍射也在这个峰下面（FWHM/2 之内）：一个峰可能包含两者，它的 q 和 d 因而可能落在两者之间，"
        "L 也可能偏小。可在另一个衍射处添加起始峰（添加峰），或拟合其中一个占优的 χ 区域。",
    "{count} more reflections of the phases shown lie under this peak (within FWHM/2): one peak may hold them, so its "
    "q and d can lie between theirs and L may be too small. Add a starting peak at each (Add Peak), or fit a χ "
    "region where one of them dominates.":
        "所示物相另有 {count} 个衍射在这个峰下面（FWHM/2 之内）：一个峰可能包含它们，它的 q 和 d 因而可能落在它们"
        "之间，L 也可能偏小。可在每个衍射处添加起始峰（添加峰），或拟合其中一个占优的 χ 区域。",
    "Tentative (?): this phase gives positions only, without extinctions or intensities.":
        "待定（?）：这个物相只给出位置，没有消光和强度。",
    "No reflection of the phases shown within δ = {tolerance} Å⁻¹ = max(3σ(q), FWHM/2).":
        "在 δ = {tolerance} Å⁻¹ = max(3σ(q), FWHM/2) 之内没有所显示物相的衍射。",
    "The nearest reflection, not a proof: check the other peaks of the phase.":
        "这是最近的衍射，不是证明：请核对该物相的其他峰。",
    "The nearest reflection of the phases shown (Phases) within δ = max(3σ(q), FWHM/2), the rule of Run "
    "Automatic Analysis, with the other reflections of its phase within δ joined in order of q (002/110). "
    "?: tentative; (+n): n reflections of other phases within δ.":
        "所显示物相（物相窗口）在 δ = max(3σ(q), FWHM/2) 之内最近的衍射，与“运行自动分析”的规则相同；同一物相在 δ 之内的"
        "其他衍射按 q 的顺序并列写出（002/110）。?：待定；(+n)：δ 之内另有 n 个其他物相的衍射。",
    "Matched by |q| only: check χ on the q map.": "只按 |q| 匹配：请在 q 图上核对 χ。",
    # the strongest peak (peak_window_dialog.py)
    ("The integrated intensity of each peak; in brackets, in % of the largest in the window. Intensities are as "
     "reduced: the corrections of Mask & corrections change them. The areas of two phases' peaks are not their "
     "amounts: each also carries its structure factor, multiplicity, texture and absorption."):
        "每个峰的积分强度；括号内为占窗口中最大峰的百分比。强度按约化结果给出：掩膜与校正中的校正会改变它们。"
        "两个物相的峰面积不代表它们的含量：每个面积还包含各自的结构因子、多重度、织构和吸收。",
    "The strongest peak in the window: the largest area.": "窗口中最强的峰：面积最大。",
    "The halo includes the scattering of an amorphous substrate (glass, SiO₂) unless a frame of the bare substrate "
    "was subtracted (Mask & corrections ▸ Background): then Xc is not the film's alone.":
        "除非减去了裸衬底的帧（掩膜与校正 ▸ 背景），弥散峰也包括非晶衬底（玻璃、SiO₂）的散射：这时 Xc 不只是薄膜的。",
    "Peaks of {n} phases: their areas are not the phases' amounts (each carries its structure factor, multiplicity, "
    "texture and absorption).": "峰属于 {n} 个物相：峰面积不代表各物相的含量（每个面积还包含结构因子、多重性、织构和吸收）。",
    '2π/|{axis}|: the spacing of the reflecting planes measured along {axis}, not their spacing d = 2π/|q| (q box I(q) gives |q|)':
        '2π/|{axis}|：沿 {axis} 量得的反射晶面间距，不是晶面间距 d = 2π/|q|（q 框 I(q) 给出 |q|）',
    "the cut runs up to {angle}° from |q| in this window: if a peak is the arc of a ring, 2π/|{axis}| is not its d "
    "but d/cos χ (qz) or d/sin χ (q∥), χ its angle from the surface normal, and its width along {axis} is not a "
    "crystallite size, so L is not given; q box I(q) gives d and L along |q|":
        "在这个窗口里切线与 |q| 最多相差 {angle}°：如果峰是衍射环的一段弧，2π/|{axis}| 不是它的 d，而是 d/cos χ（qz）"
        "或 d/sin χ（q∥），χ 为它与表面法线的夹角；它沿 {axis} 的宽度也不是晶粒尺寸，所以不给出 L。q 框 I(q) 给出沿 "
        "|q| 的 d 和 L",
    'The substrate reflects about {weight} % of the beam in the film at αi = {angle}° (silicon or glass; more for heavier elements): each reflection can give a second peak up to 2 k_z,i = {shift} Å⁻¹ higher in qz, which this fit does not tell from another reflection.':
        '在 αi = {angle}° 时衬底反射薄膜中约 {weight} % 的光束（硅或玻璃；含较重元素时更多）：每个反射还可能在 qz 上高出最多 2 k_z,i = {shift} Å⁻¹ 处给出第二个峰，这次拟合分不出它和另一个反射。',
    "qz is not corrected for refraction in the film: at αi = {angle}° a critical angle up to {critical}° (common at this wavelength) can make qz too large by up to {shift} Å⁻¹, {percent} % of qz = {q} Å⁻¹, and 2π/|qz| too small by as much. Set the film's αc under Mask & corrections ▸ Corrections ▸ Refraction in the film, αc, then Fit again.":
        'qz 没有做薄膜内的折射校正：在 αi = {angle}° 时，临界角最大 {critical}°（这一波长下常见的薄膜）可使 qz 偏大最多 {shift} Å⁻¹，相当于 qz = {q} Å⁻¹ 的 {percent} %，2π/|qz| 也偏小同样多。请在 掩膜与校正 › 校正 › 薄膜内的折射，αc 中设置薄膜的 αc，然后重新拟合。',
    "the cut runs up to {angle}° from |q| in this window; the footprint broadens peaks along |q| and the instrument's width is measured along |q|: neither is removed (q box I(q) is along |q|)":
        '在这个窗口里切线与 |q| 最多相差 {angle}°；足迹沿 |q| 展宽峰，仪器展宽是沿 |q| 测得的：两者都不扣除（q 框 I(q) 沿 |q|）',
    "not given: the cut runs across |q| (2πK/FWHM = {value} nm along it is a coherence length only if the peak is a "
    "spot, not the arc of a ring)":
        "不给出：切线横穿 |q|（沿切线的 2πK/FWHM = {value} nm 只有当峰是斑点而不是衍射环的一段弧时才是相干长度）",
    "too small if the peak is the arc of a ring: its slope across the box spreads it over {spread} Å⁻¹ along {axis}, "
    "{percent} % of the FWHM (narrow the box in {other})":
        "如果峰是衍射环的一段弧则偏小：环在框内的倾斜使它沿 {axis} 展开 {spread} Å⁻¹，为 FWHM 的 {percent} %"
        "（请把框在 {other} 方向缩窄）",
    'A q box holds a part of the rings: an amorphous halo cannot be separated in it (fit the full ring for Xc)':
        'q 框只含衍射环的一部分：其中分不出非晶弥散峰（要得到 Xc，请拟合整环）',
    'L along {axis} (nm)':
        '沿 {axis} 的 L（nm）',
    "Coherence length 2πK / FWHM along {axis} (a lower bound without the instrument's width; and so is every L of a cut that runs far from |q|)":
        '沿 {axis} 的相干长度 2πK / 半高宽（不给仪器展宽时是下限；切线远离 |q| 时每个 L 也都是下限）',
    "The phases' reflections are positions in |q|: they are not drawn on a cut along {axis}, nor assigned (fit q box I(q) to assign the peaks).":
        '物相的反射是 |q| 上的位置：在沿 {axis} 的切线上不画出，也不指认（要指认峰，请拟合 q 框 I(q)）。',
    "{peak} first stands out (area at least {times} × its error) in {frame}":
        "{peak} 首次显著（面积至少为其误差的 {times} 倍）是在 {frame}",
    "{peak} stands out in no frame (area below {times} × its error)":
        "{peak} 在任何一帧都不显著（面积低于其误差的 {times} 倍）",
    "The peak is broad (FWHM {fwhm} Å⁻¹ = {share} of its q), as the correlation peak of particles or domains on a surface is: its width is the spread of their distances, not a size. 2π/FWHM ≈ {length} nm is about the length over which their positions stay correlated. A falling form factor moves so broad a peak to lower q, so 2π/q is an in-plane length scale, typically larger than their mean centre distance (a model fit in Fitting gives the distance).":
        "峰很宽（FWHM {fwhm} Å⁻¹，为其 q 的 {share}），表面上颗粒或畴的关联峰就是这样：它的宽度反映它们间距的分散，不是尺寸。2π/FWHM ≈ {length} nm 大致是它们的位置保持关联的长度。下降的形状因子把这么宽的峰推向低 q，所以 2π/q 是一个面内长度尺度，通常大于它们的平均中心间距（距离由 Fitting 中的模型拟合给出）。",
    "no size: the centre stopped at an edge of the window":
        "无尺寸：峰心停在窗口边缘",
    "Fitted, but peak {numbers} stopped at an edge of the window, so its position is not determined: move or widen the window, or remove that starting peak.":
        "已拟合，但第 {numbers} 个峰停在窗口边缘，位置未确定：请移动或加宽窗口，或移除这个起始峰。",
    "not determined (window edge {value})":
        "未确定（窗口边缘 {value}）",
    "not determined (limit {value})":
        "未确定（上限 {value}）",
    "Fitted, but peaks {numbers} stopped at an edge of the window, so their positions are not determined: move or widen the window, or remove those starting peaks.":
        "已拟合，但第 {numbers} 个峰停在窗口边缘，位置未确定：请移动或加宽窗口，或移除这些起始峰。",
    "not determined (no significant peak; the fit ended at {value})":
        "未确定（没有显著的峰；拟合停在 {value}）",
    "in {k} frame(s) ({frames}; χ²ᵣ up to {top}) the peak and the straight background do not follow the cut closely: narrow the window around the peak (CHECK in the README)":
        "{k} 帧（{frames}；χ²ᵣ 最高 {top}）中峰和直线背景与切线符合得不好：请把窗口收窄到峰的周围（见 README 中的 CHECK）",
    "2π/q of the fitted peak centre, in nm as every length of a GISAXS frame; with the straight background removed in the window, it differs a little from the in-plane length 2π/q* of Results, read at the cut's maximum":
        "拟合峰中心的 2π/q，与 GISAXS 帧的所有长度一样以 nm 给出；它在窗口内减去了直线背景，所以与结果中在切线极大处读出的面内长度 2π/q* 略有不同",
    "Peak {number}: q = {q} Å⁻¹ (2π/q = {d} nm), FWHM {w} Å⁻¹, area {a}":
        "峰 {number}：q = {q} Å⁻¹（2π/q = {d} nm），半高宽 {w} Å⁻¹，面积 {a}",
    "{axis} with its error in the last digits, 0.02508(8) = 0.02508 ± 0.00008: the fit's statistical error combined with how far the peak moves when one edge of the window moves 5 % in or out; when the window moves it more than the fit's error, its note gives both":
        "{axis}，括号里是末位数字的误差，0.02508(8) = 0.02508 ± 0.00008：误差是拟合的统计误差与窗口一条边向内或向外移动 5 % 时峰的移动量的合成；窗口使峰移动得比拟合误差多时，它的说明给出两者",
    "the ± combines the fit's ±{stat} Å⁻¹ with ±{dq} Å⁻¹, how far {axis} moves with each window edge 5 % in or out ({spacing} by {dd})":
        "± 由拟合的 ±{stat} Å⁻¹ 与 ±{dq} Å⁻¹ 合成，后者是窗口每条边向内或向外移动 5 % 时 {axis} 的移动量（{spacing} 移动 {dd}）",
    "the ± combines the fit's ±{stat} Å⁻¹ with ±{dq} Å⁻¹, how far {axis} moves with each window edge 5 % in or out":
        "± 由拟合的 ±{stat} Å⁻¹ 与 ±{dq} Å⁻¹ 合成，后者是窗口每条边向内或向外移动 5 % 时 {axis} 的移动量",
    "the window decides this position: {axis} moves by {share} % with one edge 5 % in or out; take a window that holds the peak and its flanks, or fit the curve in Fitting":
        "这个位置由窗口决定：窗口一条边向内或向外移动 5 % 时 {axis} 移动 {share} %；请选一个包含峰及其两翼的窗口，或在拟合工作区拟合这条曲线",
    "the window decides the width":
        "宽度由窗口决定",
    "FWHM {fwhm} Å⁻¹ in this window, {narrow} Å⁻¹ in {low} to {high} Å⁻¹ (the peaks ± {reach} FWHM, χ²ᵣ = {chi2}): the window holds more than the peak, so narrow it before quoting FWHM or L":
        "此窗口内 FWHM 为 {fwhm} Å⁻¹，在 {low} 至 {high} Å⁻¹（峰 ± {reach} FWHM，χ²ᵣ = {chi2}）内为 {narrow} Å⁻¹：窗口包含的不只是峰，请先收窄窗口，再报告 FWHM 或 L",
    "no size: the window decides the width":
        "无尺寸：宽度由窗口决定",
    "on an amorphous halo, fit the halo under the peak instead (Halo)":
        "峰若位于非晶峰上，请改为把峰下的非晶峰一起拟合（非晶峰）",
    "Narrow Window":
        "收窄窗口",
    "Set the window to the peaks ± 2.5 FWHM and fit again":
        "把窗口设为峰 ± 2.5 FWHM，并重新拟合",
    "not determined (depends on the window)":
        "未确定（取决于窗口）",
    "Fitted, but the window holds more than the peaks: the width of peak {numbers} depends on it, so its FWHM and L are not determined. Narrow Window fits again in {low} to {high} Å⁻¹.":
        "已拟合，但窗口包含的不只是峰：峰 {numbers} 的宽度随窗口而变，因此它的 FWHM 和 L 未确定。收窄窗口会在 {low} 至 {high} Å⁻¹ 内重新拟合。",
    "the ± of q and d combine the fit's statistical error with how far each peak moves with the window's edges, the other ± are statistical; none includes the calibration, which moves q and d too: its distance and λ every peak alike, its beam centre and tilt each ring differently (on the standard, as much as its line check finds)":
        "q 和 d 的 ± 合成了拟合的统计误差和窗口边界使每个峰移动的量，其他 ± 只含统计误差；它们都不含标定的误差，而标定也会移动 q 和 d：其距离和 λ 使所有峰一起移动，其光束中心和倾斜使各环移动不同（在标样上，幅度与其谱线检查所得相当）",
    "the window moved with the peak from {first} to {last} Å⁻¹ (the table gives each frame's)":
        "窗口随峰从 {first} 移到 {last} Å⁻¹（表格给出每一帧的窗口）",
    "the moving window was clipped at the lowest measured q of the cut ({edge} Å⁻¹)":
        "随峰移动的窗口在切线最低的测量 q 处被截断（{edge} Å⁻¹）",
    "the moving window was clipped at the highest measured q of the cut ({edge} Å⁻¹)":
        "随峰移动的窗口在切线最高的测量 q 处被截断（{edge} Å⁻¹）",
    "not fitted: the moving window, {low}–{high} Å⁻¹, holds {n} measured points (at least 8 needed)":
        "未拟合：随峰移动的窗口 {low}–{high} Å⁻¹ 中只有 {n} 个测量点（至少需要 8 个）",
    "the window stayed: the peak moved by {share} % from the last frame it was followed in (at most 25 %); check whether another peak entered the window":
        "窗口未移动：峰相对上一次跟随的帧移动了 {share} %（最多 25 %）；请检查是否有另一个峰进入了窗口",
    "the window stayed: the peak's FWHM changed {factor}-fold from the last frame it was followed in (at most 2.5-fold)":
        "窗口未移动：峰的半高宽相对上一次跟随的帧变化了 {factor} 倍（最多 2.5 倍）",
    "how far {axis} moves with the window's edges is not known (the fits with an edge moved 5 % failed): the ± is the fit's statistical error only":
        "{axis} 随窗口边缘移动多少未知（窗口一边移动 5 % 后的拟合都失败了）：± 只是拟合的统计误差",
    "Fitted in the window the batch moved to for this frame, q = {low} to {high} Å⁻¹.":
        "在批量为这一帧移动后的窗口内拟合，q = {low} 至 {high} Å⁻¹。",
    "Fitted in the window as set up: the batch moves it with the peak from frame to frame, so on a frame where the peak has moved it fits another window than this trial.":
        "在设定的窗口内拟合：批量会让窗口逐帧随峰移动，所以在峰已经移动的帧上，批量拟合的窗口与这次试算不同。",
    "in {k} frame(s) ({frames}; χ²ᵣ up to {top}) the peak and the straight background do not follow the cut closely: a GISAXS cut is a form factor times a structure factor, not a peak on a line; fit the series in Fitting for R and D (CHECK in the README)":
        "{k} 帧（{frames}；χ²ᵣ 最高 {top}）中峰和直线背景没有紧贴切线：GISAXS 切线是形状因子乘以结构因子，不是直线上的一个峰；R 和 D 请在 Fitting 中拟合这个序列（见 README 中的 CHECK）",
}
