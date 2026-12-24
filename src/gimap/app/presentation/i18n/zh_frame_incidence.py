"""Incidence measured from the detector frame in Analyze."""

FRAME_INCIDENCE_ZH = {
    "Nominal αi {nominal}° and measured αi {value} ± {error}° differ by more than 3σ. Used {used}°.":
        "参考 αi {nominal}° 与测量值 {value} ± {error}° 相差超过 3σ。本次使用 {used}°。",
    "Sample roll ψ and incidence αi": "样品滚转角 ψ 与入射角 αi",
    "Measure sample roll and incidence angle from this frame.": "从当前帧测量样品滚转角和入射角。",
    "Keep entered αi": "保留输入的 αi",
    # The bar before a run: what the automatic analysis does with the αi shown (two features of the frame).
    "Run Automatic Analysis keeps this αi unless two features of the frame (the specular spot, the Yoneda band, the "
    "shadow edge) agree on another angle; Keep entered αi keeps it in any case.":
        "运行自动分析会保留此 αi，除非帧中的两个特征（镜面反射点、Yoneda 带、阴影边缘）都指向另一个角度；"
        "勾选“保留输入的 αi”则一定保留。",
    "Run Automatic Analysis finds the peaks and keeps this αi unless two features of the frame (the specular spot, the "
    "Yoneda band, the shadow edge) agree on another angle; Keep entered αi keeps it in any case.":
        "运行自动分析会寻峰，并保留此 αi，除非帧中的两个特征（镜面反射点、Yoneda 带、阴影边缘）都指向另一个角度；"
        "勾选“保留输入的 αi”则一定保留。",
    "Use the entered αi for the automatic analysis whatever the frame shows. Without it, the analysis replaces this "
    "αi only if two features of the frame each contradict it.":
        "自动分析使用输入的 αi，不论帧显示什么。不勾选时，只有帧中两个特征各自与此 αi 矛盾，分析才会替换它。",
    "Use frame-header αi": "使用帧头的 αi",
    "Frame header αi  {value}°": "帧头 αi  {value}°",
    "Entered αi  {value}° · frame header  {header}°": "输入的 αi  {value}° · 帧头  {header}°",
    "Yoneda critical angle": "Yoneda 临界角",
    "αi measurement": "αi 的测量",
    "Enter angle": "输入角度",
    "Plate glass": "平板玻璃",
    "A bright spot on the Yoneda band's row: not taken as the specular beam": "Yoneda 带所在行上的亮斑：不当作镜面反射斑",
    "on the Yoneda band's row: it is the specular beam only if αi equals the band's αc, else the band's crest":
        "位于 Yoneda 带所在行：只有当 αi 等于该带的 αc 时它才是镜面反射束，否则是 Yoneda 带的峰顶",
    "The Yoneda band gives αi by the layer that makes it: {values}. A film that covers the substrate makes its own band: choose its material under Yoneda critical angle. Particles on the surface pull the band's brightest row below the critical angle, more as they grow: on a late frame of a growth these values come out low (the reflected beam and the shadow edge do not depend on the band).":
        "Yoneda 带给出的 αi 取决于产生它的那一层：{values}。覆盖在衬底上的薄膜会产生自己的 Yoneda 带：请在“Yoneda 临界角”下选择它的材料。表面上的颗粒会把带上最亮的一行拉到临界角以下，颗粒越大拉得越多：在生长过程的后期帧上这些值偏低（反射光束和阴影边缘不依赖 Yoneda 带）。",
    "The material that makes the Yoneda band, for αi from the band. The film's refraction is set apart: Mask & corrections ▸ Corrections ▸ Refraction in the film.":
        "产生 Yoneda 带的材料，用于由这条带得出 αi。薄膜内的折射另行设置：掩膜与校正 ▸ 校正 ▸ 薄膜内的折射。",
    "{angle}° at {wavelength} Å": "{angle}°（波长 {wavelength} Å）",
    "Outside the optical table": "超出光学常数表范围",
    "Unknown Yoneda material.": "未知的 Yoneda 材料。",
    "The Yoneda critical angle must be between 0 and 90 degrees.": "Yoneda 临界角必须在 0° 到 90° 之间。",
    "Invalid incidence measurement.": "无效的入射角测量记录。",
    "From film": "取自薄膜",
    "Critical angle of the film or substrate producing the band. From film uses the refraction setting when available.":
        "产生 Yoneda 带的薄膜或衬底的临界角。选择“取自薄膜”时，采用已设置的薄膜折射临界角。",
    "Keep the entered, header or profile angle even when the frame measurement disagrees.":
        "即使测量结果有分歧，也保留输入的入射角、帧头或仪器配置中的入射角。",
    "Measuring ψ and αi…": "正在测量 ψ 和 αi…",
    "The frame or settings changed during the angle measurement.": "测量角度期间，帧或设置发生了变化。",
    "Could not measure ψ and αi. {error}": "未能测量 ψ 和 αi。{error}",
    "Measured αi  {value} ± {error}°": "实测 αi  {value} ± {error}°",
    "Shadow edge": "阴影边缘",
    "Specular spot": "镜面反射斑点",
    "Yoneda band": "Yoneda 带",
    "Needs a material αc": "需要材料临界角 αc",
    "Incidence estimates disagree.": "各方法测得的入射角不一致。",
    "No incidence angle could be measured.": "未能测得入射角。",
    "Too coarse to give αi: the estimates below lie within three of their errors of 0°.":
        "太粗，不能给出 αi：下面的估计值离 0° 都不到其误差的三倍。",
    "Using measured αi. The reference ({value}°) differs by more than 3σ.":
        "使用实测 αi。参考值（{value}°）与实测值相差超过 3σ。",
    "Using reference αi ({value}°), within 3σ of the measurement.":
        "使用参考 αi（{value}°），与实测值的差在 3σ 以内。",
    "Using the entered αi.": "使用输入的 αi。",
    "Keeping αi at {value}° by request. It differs from the measurement by more than 3σ.":
        "按用户选择将 αi 保持为 {value}°。该值与实测值相差超过 3σ。",
    "The file name says {value}°: use the file names": "文件名给出 {value}°：使用文件名中的角度",
    "αi from the file names": "αi 取自各帧的文件名",
    "Don't use them": "不再使用",
    "αi from the file names: {low}–{high}° ({angles} angles) in {n} of {total} files, e.g. {name} → {value}°.":
        "αi 取自文件名：{low}–{high}°（{angles} 个角度），{total} 个文件中有 {n} 个，例如 {name} → {value}°。",
    "αi from the file names: {value}° in {n} of {total} files, e.g. {name}.":
        "αi 取自文件名：{value}°，{total} 个文件中有 {n} 个，例如 {name}。",
    "Frames whose header and name give none stay a 0° preview.": "文件头和文件名都没有 αi 的帧仍按 0° 预览。",
    "αi from the file names is no longer used.": "不再从文件名读取 αi。",
    "αi {value}° from the file name ({token}). An αi typed here takes its place.":
        "αi {value}° 取自文件名（{token}）。在这里输入的 αi 会取代它。",
    "Use file-name αi": "使用文件名中的 αi",
    "The file names give αi (e.g. {value}°): use them": "文件名给出 αi（例如 {value}°）：使用文件名中的角度",
    "αi missing · 0° used: none in this file name": "缺少 αi · 按 0° 计算：这个文件名中没有",
    "The typed αi is used, not the file names": "使用输入的 αi，而不是文件名中的角度",
    ("αi is no longer taken from the file names: take it again beside the αi field if these frames' names give "
     "it."): "αi 不再从文件名读取：如果这些帧的文件名给出 αi，请在 αi 栏旁重新选用。",
    # Batch Export: the settings line says where an αi nobody typed came from
    "αi {value}° ({source})": "αi {value}°（{source}）",
    "αi not known (0° previewed)": "αi 未知（以 0° 预览）",
    "αi {low}–{high}° from the file names, each frame its own": "αi {low}–{high}°，取自文件名，每帧各用自己的角度",
    "measured on the frame": "在当前帧上测得",
    "set; the frame's measurement agrees": "设定值，与当前帧上的测量一致",
    "from the frame": "取自帧",
    "the image header": "图像文件头",
    "entered by hand": "手动输入",
    "αi from another folder: click Keep beside αi, or enter this folder's αi":
        "αi 沿用自另一个文件夹：点 αi 旁的“保留”，或输入这个文件夹的 αi",
    "αi {value}° was entered for the frames in {folder}. Click Keep (or press Enter in αi) to keep it for this folder, "
    "or enter this folder's αi.":
        "αi {value}° 是为 {folder} 里的帧输入的。点“保留”（或在 αi 框里按回车）把它保留给这个文件夹，或输入这个文件夹的 αi。",
    "Not used in transmission: there is no incidence angle and no film surface. A grazing-incidence frame: choose GISAXS "
    "or GIWAXS in the command bar.": "透射测量不用：没有入射角，也没有薄膜表面。掠入射的帧请在命令栏中选 GISAXS 或 GIWAXS。",
    "Using the frame estimate, entered by request (Review αi ▸ Use frame αi).":
        "使用按要求填入的帧估计值（核对 αi ▸ 采用帧估计 αi）。",
    "Using the frame estimate, entered by request (Review αi ▸ Use frame αi). It replaces the nominal {value}°.":
        "使用按要求填入的帧估计值（核对 αi ▸ 采用帧估计 αi），它取代了参考值 {value}°。",
    "αi {measurement}° is the frame estimate, entered by request in place of the nominal {nominal}°.":
        "αi {measurement}° 是按要求填入的帧估计值，取代了参考值 {nominal}°。",
    "If the logbook gives {rounded}°, use it: Review αi ▸ Use frame αi, or --incidence-deg {option}. If {reference}° holds, select Keep entered αi or pass --keep-incidence. If the logbook is not certain, look for the angle in the instrument's own log: one feature does not settle αi, and q_z depends on it.":
        "若实验记录给出 {rounded}°，请采用它：点“核对 αi ▸ 采用帧估计 αi”，或使用 --incidence-deg {option}。若 {reference}° 正确，请勾选“保留输入的 αi”或使用 --keep-incidence。若实验记录也不确定，请查仪器自己的日志：只靠一个特征不能确定 αi，而 q_z 取决于它。",
    "αi {value}° replaces the angle measured on the frame, and Keep entered αi is now ticked: the next run uses it as entered (untick it to compare it with the frame again).":
        "αi {value}° 取代了帧上测得的角度，“保留输入的 αi”随之勾选：下一次运行按输入值使用它（取消勾选即可重新与帧比较）。",
}
