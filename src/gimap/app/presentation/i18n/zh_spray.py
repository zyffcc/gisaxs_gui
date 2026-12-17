"""Chinese texts of 2D Prediction (spray runs)."""

SPRAY_ZH = {
    "View frames…": "查看帧清单…",
    "Bare substrate and first sample": "裸基底与首帧样品",
    "Spray log": "喷涂日志",
    "Reference selection · {source} · used {used} of {count} initial frames":
        "参考帧依据 · {source} · 开头 {count} 帧中实际使用 {used} 帧",
    "First pulse {time} UTC": "首次喷涂 {time} UTC",
    "Last selected end {last} s · first sample end {first} s relative to the first pulse":
        "相对首次喷涂的曝光结束时间 · 所选末帧 {last} s · 首帧样品 {first} s",
    "Times refer to exposure ends. A positive offset does not establish when the exposure began.":
        "时间按曝光结束计算。正值只表示结束晚于首次喷涂，不能据此确定曝光何时开始。",
    "Only retained references and the boundary are listed.": "仅列实际采用的参考帧和分界处的帧。",
    "No result yet for the first sample file. It may have been skipped.": "首帧样品暂无结果，可能已跳过。",
    "Select a row for the full file name and sources. Select cells to copy.": "点击任一行查看完整文件名和来源。选中单元格可复制。",
    "Save after processing": "处理结束后可另存",
    "Not used": "未采用",
    "First sample": "首帧样品",
    "Frame role": "用途",
    "End − first pulse (s)": "结束距首次喷涂 (s)",
    "End time (UTC)": "曝光结束 (UTC)",
    "Time source": "时间来源",
    "File time": "文件时间",
    "Header time": "帧头时间",
    "Side file": "旁文件",
    "frame header": "帧头",
    "instrument profile": "仪器配置",
    "Show the exposures in this image": "查看这张图实际使用的曝光",
    "{n} frames · exposure unknown…": "{n} 帧 · 曝光未知…",
    "1 frame · {seconds} s…": "1 帧 · {seconds} s…",
    "{n} frames · {seconds} s…": "{n} 帧 · {seconds} s…",
    "Image frames · state {n} · {angle}°": "图像用帧 · 状态 {n} · {angle}°",
    "State {n} · {count} sample frames at {angle}° · time between first and last ends {span} s":
        "状态 {n} · {angle}° 的 {count} 帧样品 · 首末帧结束时刻相差 {span} s",
    "Total exposure unknown. Recorded {known} s. Missing durations: {missing}. Assumed 1 s each "
    "({used} s in the calculation).": "总曝光时间未知。已记录 {known} s，另有 {missing} 帧缺少时长，计算时每帧按 1 s 计，共按 {used} s 计算。",
    "Total exposure {seconds} s": "总曝光时间 {seconds} s",
    "The measured image shows counts per pixel per second. Bare substrate frames are separate. Select rows to copy.":
        "实测图显示每个像素每秒的计数。裸基底帧单独处理。选中行可复制。",
    "Exposure file": "曝光文件",
    "Exposure (s)": "曝光时间 (s)",
    "Time after pulse (s)": "喷涂后时间 (s)",
    "1 (assumed)": "1（假定）",
    # -- shell ----------------------------------------------------------------------------
    "Spray runs while they are measured: what the gold looks like, and the next incidence angle":
        "边测边分析喷涂过程：金是什么样子，下一个入射角选哪个",
    "2D Prediction\nSpray runs while they are measured: what the gold looks like, and the next incidence angle":
        "二维预测\n边测边分析喷涂过程：金是什么样子，下一个入射角选哪个",
    "Opening 2D Prediction…": "正在打开二维预测…",
    "Fittin&g Parameters": "拟合参数(&G)",
    "Fitting's options and model as a file": "把拟合的选项和模型存成文件",
    "Load Fitting's options and model from a JSON file; the model is replaced":
        "从 JSON 文件载入拟合的选项和模型；现有模型会被替换",
    "Save Fitting's options and model to a JSON file": "把拟合的选项和模型保存为 JSON 文件",
    "Save Fitting Parameters": "保存拟合参数",
    "Load Fitting Parameters": "载入拟合参数",
    # -- command bar and empty state --------------------------------------------------------
    "Choose Run Folder…": "选择数据文件夹…",
    "Choose Run Folder": "选择数据文件夹",
    "The folder the frames are written into, or a finished run; a folder can also be dropped on the page":
        "正在写入帧的文件夹，或已经测完的一次喷涂；也可以把文件夹拖到页面上",
    "Silicon": "硅片",
    "Cellulose film": "纤维素膜",
    "A silicon wafer. Frames of the bare wafer make the analysis more reliable; without them its scattering is modelled.":
        "硅片。有裸硅片的帧，分析更可靠；没有时用模型计算硅片的散射。",
    "A film of cellulose nanofibrils on silicon. Frames of the bare film at every incidence angle are needed.":
        "硅片上的纤维素纳米纤维膜。每个入射角都需要裸膜的帧。",
    "End the analysis; the results stay, and the record is finished": "结束分析；结果保留，记录写完整",
    "Analyse Again": "重新分析",
    "Analyse the run from its first frame again (in a new record)": "从第一帧开始重新分析（另写一份记录）",
    "Save the values as a table or the plots; the record is written by itself":
        "把数值存成表格，或保存图；记录会自动写",
    "Table of the Values…": "数值表…",
    "Plot of the Course…": "变化曲线图…",
    "Picture of the Pattern…": "散射图…",
    "Open the Record's Folder": "打开记录文件夹",
    "Table of the Values": "数值表",
    "Plot of the Course": "变化曲线图",
    "Picture of the Pattern": "散射图",
    "Follow a spray run": "跟踪一次喷涂",
    "Choose the folder the frames of a spray run are written into, or a run that is finished. GIMaP finds the "
    "geometry, the incidence angles, the spray pulses and the frames of the bare substrate by itself. It then says "
    "for every new frame what the gold on the surface looks like, how sure that is, and which incidence angle would "
    "tell most next.":
        "选择正在写入喷涂数据的文件夹，或已经测完的一次喷涂。GIMaP 会自动找到几何、入射角、喷涂时刻和裸基底的帧。"
        "之后每来一帧，它都会告诉你：表面的金是什么样子、有多大把握，以及下一帧用哪个入射角得到的信息最多。",
    "Try the Example Run": "试试示例数据",
    "A simulated run: gold spheres of 10 and 50 nm sprayed onto silicon (36 frames, 44 MB, made on this computer)":
        "模拟的一次喷涂：把 10 nm 和 50 nm 的金球喷到硅片上（36 帧，44 MB，在这台电脑上生成）",
    "Making the example run …": "正在生成示例数据…",
    "The example run could not be made: {reason}": "无法生成示例数据：{reason}",
    # -- options ------------------------------------------------------------------------------
    "How frames are combined, what is fitted and where the record goes": "帧怎样合并、拟合哪些状态、记录存在哪里",
    "First frames that show the bare substrate": "开头几帧是裸基底",
    "From the spray log": "由喷涂日志确定",
    "How many of the first frames show the bare substrate. From the spray log: every frame that ended before its "
    "first pulse.":
        "开头有几帧拍的是裸基底。由喷涂日志确定：第一次喷涂之前结束曝光的帧都算。",
    "Add up frames over": "合并多长时间内的帧",
    "Frames at the same angle are added up while together they cover at most this time.":
        "把同一角度的帧加起来，总时长不超过这个值。",
    "Dry film: thickness": "干膜厚度",
    "Dry film: cellulose": "干膜中的纤维素",
    "Not known: 200 nm": "未知（按 200 nm）",
    "Not known: 70 %": "未知（按 70 %）",
    "Thickness of the dry cellulose film, before the first pulse (measured, e.g. by ellipsometry or X-ray "
    "reflectivity). How the film's own scattering changes is computed from it.":
        "第一次喷涂前干燥纤维素膜的厚度（例如用椭偏仪或 X 射线反射率测得）。膜自身散射的变化由它算出。",
    "The share of the dry film's volume that is cellulose: its density over that of cellulose (1.5 g/cm³). The rest "
    "is pores.":
        "干膜体积中纤维素所占的比例：膜密度除以纤维素密度（1.5 g/cm³）。其余是孔隙。",
    "Use frames at other angles for": "其他角度的帧保留多久",
    "Frames at other incidence angles belong to the same state when they are at most this much older and no pulse "
    "came between.":
        "其他入射角的帧，只要早的时间不超过这个值，而且中间没有喷涂，就算同一个状态。",
    "Fit the model to the states": "用模型拟合各状态",
    "Off: only the network's estimates; single states can still be fitted":
        "关闭后只用网络的估计；仍可以单独拟合某个状态",
    "Choose a Mask": "选择掩膜",
    "Masks (*.npy *.edf *.tif *.tiff *.msk)": "掩膜 (*.npy *.edf *.tif *.tiff *.msk)",
    "Write a record": "写记录",
    "Every state, fit, ranking and decision with versions, checksums and settings (run.jsonl), and the values as a "
    "table (states.csv)":
        "记录每个状态、拟合、角度排序和选择，以及版本、校验和与设置（run.jsonl），另有一份数值表（states.csv）",
    "Record folder": "记录文件夹",
    "{name}, in the run's folder": "数据文件夹里的 {name}",
    "Choose a Folder for the Records": "选择存放记录的文件夹",
    "Choose a Folder…": "选择文件夹…",
    "Network": "网络",
    "Install a Network…": "安装网络…",
    "Install a Network": "安装网络",
    "Networks (*.npz)": "网络 (*.npz)",
    "Network {name} installed": "已安装网络 {name}",
    "A trained network (.npz with its .json record beside it) is copied into GIMaP's user data folder and used for "
    "the runs on its substrate.":
        "把训练好的网络（.npz 文件，旁边要有对应的 .json 记录）复制到 GIMaP 的用户数据文件夹，用于同种基底的喷涂数据。",
    # -- what was found -----------------------------------------------------------------------
    "Looking …": "查找中…",
    "Looking through the folder …": "正在查看文件夹…",
    "Waiting for frames": "等待新帧",
    "{n} frames": "{n} 帧",
    "Run as Finished": "按已结束重算",
    "Resume Auto": "恢复自动判断",
    "Restart with automatic live detection and watch for new frames.": "重新判断测量是否仍在进行，并监视新帧。",
    "Restart without watching for new frames. Sample up to 300 sample frames.":
        "重新分析，最多均匀选取 300 帧样品数据，不再监视新帧。",
    "Live": "实时",
    "Finished run": "已结束测量",
    "{mode} · {n} frames · {skipped} skipped": "{mode} · 共 {n} 帧 · 跳过 {skipped} 帧",
    "{bare} bare · {sample} sample frames": "裸基底 {bare} 帧 · 样品 {sample} 帧",
    "{n} frames, more may come": "{n} 帧，可能还有新帧",
    "Geometry: {name}, {energy} keV": "几何：{name}，{energy} keV",
    "{n} pulses": "{n} 次喷涂",
    "Waiting for a frame after the pulse": "等待喷涂后的帧",
    "A frame and the first pulse share the same second. Restore the original file times or enter a verified bare frame count in Options.":
        "有帧和首次喷涂落在同一秒，无法自动区分裸基底。请恢复原始文件时间，或在“选项”中填写已核实的裸基底帧数。",
    "First pulse and frame in the same second": "首次喷涂和帧落在同一秒",
    "Check timing": "请核对时间",
    "No frame ended before the first pulse.": "首次喷涂前没有结束曝光的帧。",
    "First frame ended {seconds} s after the first pulse.": "首帧在首次喷涂后 {seconds} s 才结束曝光。",
    "No frame ended after the first pulse.": "首次喷涂后没有结束曝光的帧。",
    "Saved state {n} · {name}": "已保存状态 {n} · {name}",
    "Image files ending in {numbers}": "图像文件尾号 {numbers}",
    "Cannot match frame times to pulses.": "无法匹配帧时间与喷涂时刻。",
    "Check the frame and spray log clocks. Manually selecting bare frames does not correct times.":
        "请核对探测器和喷涂日志的时钟。手动选择裸基底帧不会校正时间。",
    "Could not change the record folder. Keeping the previous one. {reason}":
        "无法更换记录文件夹，仍使用原位置。{reason}",
    "Recording continues in {folder}. No restart.": "继续记录到 {folder}，无需重算。",
    "No spray log": "没有喷涂日志",
    "A CSV file with “spray”, “pulse” or “event” in its name and a column of times (time, utc, …), in the run's "
    "folder or the folder above":
        "数据文件夹或上一级文件夹里的 CSV 文件：文件名含 spray、pulse 或 event，并有一列时间（time、utc 等）",
    "Bare substrate: not read yet": "裸基底：还没有读取",
    "Bare substrate at {n} angles": "裸基底：{n} 个角度",
    "Frames of the bare substrate: {angles}": "裸基底的帧：{angles}",
    "Bare substrate: modelled": "裸基底：用模型计算",
    "There are no frames of the bare substrate, so its scattering is part of the fit. That is less reliable, and the "
    "network cannot be asked.":
        "没有裸基底的帧，所以基底的散射也要一起拟合。这样不太可靠，也不能用网络估计。",
    "Network: {name}": "网络：{name}",
    "For {angles} at {energy} keV": "适用于 {angles}、{energy} keV",
    "No network: fits only": "没有网络：只做拟合",
    "Without a trained network for this substrate there is no quick estimate; the fits work, but the first one takes "
    "longer.":
        "没有适用于这种基底的训练好的网络，所以没有快速估计；拟合照常进行，但第一次拟合要更久。",
    "This run cannot be analysed yet": "还不能分析这次数据",
    "Geometry Calibration…": "几何标定…",
    # -- status line -----------------------------------------------------------------------------
    "Reading the first frames … {file}": "正在读取开头的帧… {file}",
    "Waiting for the first frames …": "等待开头的帧…",
    "Waiting for the first pulse in the spray log: it says which frames show the bare film (or give their number "
    "under Options)":
        "等待喷涂日志里的第一次喷涂：它说明哪些帧是裸膜（也可以在“选项”里填写帧数）",
    "Frame {n} of {total}": "第 {n} 帧，共 {total} 帧",
    "Fitting state {n}: {what}": "正在拟合状态 {n}：{what}",
    "Following the run: {n} frames, {analysed} analysed": "正在跟踪：共 {n} 帧，已分析 {analysed} 帧",
    "Following the run: {n} frames, {analysed} analysed, {skipped} passed over":
        "正在跟踪：共 {n} 帧，已分析 {analysed} 帧，跳过 {skipped} 帧",
    "Ranking the incidence angles …": "正在给入射角排序…",
    "Analysed: {states} states, {fits} of them fitted": "分析完成：{states} 个状态，其中 {fits} 个做了拟合",
    "Analysed: {states} states, {fits} of them fitted (the last state before each pulse); the others carry the "
    "network's estimate. Fit This State fits the one shown.":
        "分析完成：{states} 个状态，其中 {fits} 个做了拟合（每次喷涂脉冲前的最后一个状态）；其他状态给出网络的估计。"
        "“拟合这个状态”可拟合当前显示的状态。",
    "{n} more to fit": "还有 {n} 个待拟合",
    "New frames: following the run.": "有新帧：开始跟踪。",
    "The spray log now says which frames show the bare substrate: analysing again.":
        "喷涂日志现在说明了哪些帧是裸基底：重新分析。",
    "State αi {angle}°": "状态 αi {angle}°",
    "Image {angle}°": "图像 {angle}°",
    "Earlier angle in this state": "此状态中较早拍摄的角度",
    "Angle of the newest frame in this state": "此状态最新帧的角度",
    "The image changed. Select the state and save again.": "图像已改变。请选中要保存的状态后重新保存。",
    "Analysis stopped": "分析已中止",
    "Stopped before the substrate was ready.": "已在基底准备完成前中止。",
    "Sample frames {done}/{total} · Remaining {left} · Skipped {skipped} · Unreadable {failed} · Fits {fits}":
        "样品帧已分析 {done}/{total} · 待处理 {left} · 已跳过 {skipped} · 无法读取 {failed} · 已拟合 {fits} 个状态",
    "Fit interrupted": "拟合已中断",
    "Angle ranking interrupted": "角度排序已中断",
    "Analyse Again starts from the first frame.": "“重新分析”会从第一帧开始。",
    "Partial record saved in {folder}": "已将中止时的记录保存至 {folder}",
    "Save a Copy of This Record…": "另存本次分析记录…",
    "Record copied to {folder}": "记录副本已保存至 {folder}",
    "Analysis recorded in {folder}": "分析记录已写入 {folder}",
    "The record cannot be written: {reason}": "无法写入记录：{reason}",
    "Could not save: {reason}": "无法保存：{reason}",
    # -- the state -----------------------------------------------------------------------------------
    "No state yet": "还没有状态",
    "State {n} of {total}": "状态 {n}，共 {total} 个",
    "{seconds} s after pulse {n}": "第 {n} 次喷涂后 {seconds} s",
    "{n} frames at {angles}": "{n} 帧，角度 {angles}",
    "estimate {seconds} s after the exposure": "曝光结束后 {seconds} s 得到估计",
    "Follow the newest": "跟随最新",
    "Always show the newest state; choosing another one turns this off": "总是显示最新的状态；选择其他状态后会关闭",
    "The state before": "上一个状态",
    "The next state": "下一个状态",
    "The incidence angle of the frame shown": "所显示的帧的入射角",
    "Measured": "测量",
    "Measured and model": "测量和模型",
    "The frame's counts per pixel and second": "每像素每秒的计数",
    "Left half: measured (both sides of the pattern added up); right half: the fitted model":
        "左半边：测量（图样两侧相加）；右半边：拟合得到的模型",
    "(Measured − model) in standard deviations: counting noise, 5 % model error and the noise of the substrate's "
    "frames":
        "（测量 − 模型），以标准差为单位：包括计数噪声、5% 的模型误差和基底帧的噪声",
    "Left: measured · right: model": "左：测量 · 右：模型",
    "(Measured − model) / σ": "（测量 − 模型）/ σ",
    "Values": "数值",
    "fit, model error {error} %": "拟合结果，模型误差 {error}%",
    "estimate of the network": "网络的估计",
    "not fitted yet": "还没有拟合",
    "Fit This State": "拟合这个状态",
    "Fit the model to this state now (before the states that wait)": "现在就拟合这个状态（排在等待的状态前面）",
    "SEM Comparison…": "与 SEM 比较…",
    "Compare the sphere sizes of this state with a SEM image": "把这个状态的金球尺寸与 SEM 图像比较",
    "Model 68 %": "模型内 68%",
    "Range": "范围",
    "The value and its interval inside the range of the model": "数值和区间在模型允许范围中的位置",
    "Pale: the data say little about this value.": "浅色：数据对这个值的约束很弱。",
    "Diamond: the network's estimate.": "菱形：网络的估计。",
    "On a cellulose film a fit can end at a wrong state without a warning: compare it with the states before and "
    "after.":
        "在纤维素膜上，拟合可能停在错误的状态而没有警告：请和前后的状态比较。",
    "Dry film: {thickness} nm, {share} % cellulose.": "干膜：{thickness} nm，{share} % 纤维素。",
    "Dry film assumed: {thickness} nm, {share} % cellulose. Enter what you measured under Options.":
        "干膜为假设值：{thickness} nm，{share} % 纤维素。请在“选项”中填写测得的值。",
    "Model and measurement differ by {error} % beyond the noise (limit {limit} %): take these values as indications "
    "only.":
        "除去噪声后，模型与测量仍相差 {error}%（限值 {limit}%）：这些数值只能作参考。",
    "Another solution fits nearly as well: {values}": "另一个解拟合得几乎一样好：{values}",
    "At the end of the model's range, the true value may lie beyond: {names}":
        "到了模型允许范围的边缘，真实值可能在范围之外：{names}",
    "{name} ({which})": "{name}（{which}）",
    "small": "小球",
    "large": "大球",
    # -- the quantities ----------------------------------------------------------------------------------
    "Scattering": "散射",
    "Spheres": "球",
    "Arrangement": "排列",
    "Water and film": "水和膜",
    "Substrate and beam": "基底和光束",
    "Above the substrate": "比裸基底多",
    "How much more the frame scatters than the bare substrate at q_y 0.1–1 nm⁻¹ (100 %: twice as much), straight "
    "from the counts":
        "在 q_y 0.1–1 nm⁻¹ 范围内，这一帧比裸基底多散射多少（100% 表示两倍），直接由计数算出",
    "Radius, small spheres": "小球半径",
    "The median radius of the small spheres (3–8 nm)": "小球半径的中位数（3–8 nm）",
    "Width of their sizes": "尺寸分布宽度",
    "Log-normal width: 0.1 is a spread of about 10 %": "对数正态分布的宽度：0.1 约相当于 10% 的起伏",
    "Gold in small spheres": "小球中的金",
    "As a compact layer. Only its ratio to the gold in large spheres is reliable while the intensity scale is not "
    "calibrated.":
        "折算成致密金层的厚度。强度标度没有标定时，只有它与大球中金的比值可靠。",
    "Radius, large spheres": "大球半径",
    "The median radius of the large spheres (8–32 nm)": "大球半径的中位数（8–32 nm）",
    "Gold in large spheres": "大球中的金",
    "As a compact layer. Only its ratio to the gold in small spheres is reliable while the intensity scale is not "
    "calibrated.":
        "折算成致密金层的厚度。强度标度没有标定时，只有它与小球中金的比值可靠。",
    "Distance / diameter": "间距 / 直径",
    "The distance between neighbouring spheres over their mean diameter": "相邻球的间距除以平均直径",
    "Spread of the distances": "间距的起伏",
    "Relative spread of the distances between neighbours": "相邻球间距的相对起伏",
    "Share in clusters": "团簇占比",
    "The share of the spheres on the surface that lie in fractal clusters": "表面的球中属于分形团簇的比例",
    "Fractal dimension": "分形维数",
    "Of the clusters: 1.5 is open, 2.9 nearly compact": "团簇的分形维数：1.5 很疏松，2.9 接近致密",
    "Size of the clusters": "团簇尺寸",
    "The correlation length of the clusters": "团簇的相关长度",
    "Water film": "水膜",
    "0.1 nm is the lowest value of the model: dry": "0.1 nm 是模型的最小值，表示干燥",
    "Share on the film": "留在膜表面的比例",
    "The share of the gold on the surface of the cellulose film; the rest is in it":
        "留在纤维素膜表面的金的比例；其余的在膜内",
    "Depth of the gold": "金的深度",
    "The gold in the film thins out with this length below its surface": "膜内的金从表面往下按这个长度衰减",
    "Of the cellulose film": "纤维素膜的厚度",
    "Cellulose in the film": "膜中的纤维素",
    "The share of the film's volume that is cellulose": "纤维素占膜体积的比例",
    "Water in the pores": "孔中的水",
    "The share of the film's pores that is filled with water": "膜的孔隙中被水填充的比例",
    "Change of the substrate": "基底散射的变化",
    "The substrate's own scattering against its bare frames": "基底自身的散射与裸基底帧之比",
    "Scattering on the way": "光路散射占比",
    "The share of the bare frames' scattering that the sample does not change: windows, slits and air":
        "裸基底帧的散射中不受样品影响的部分：窗口、狭缝和空气",
    "Blur of the exit angle": "出射角展宽",
    "The blur of the pattern along the exit angle": "图样沿出射角方向的展宽",
    # -- the course -----------------------------------------------------------------------------------------
    "The course of the value chosen above appears here.": "这里显示上面所选数值的变化。",
    "{name} (grey lines: pulses)": "{name}（灰线：喷涂时刻）",
    "Time after the first pulse (s)": "距第一次喷涂的时间 (s)",
    "Time after the first frame (s)": "距第一帧的时间 (s)",
    "This needs frames of the bare substrate.": "这需要裸基底的帧。",
    "No state has this value yet.": "还没有状态有这个数值。",
    # -- the next angle ---------------------------------------------------------------------------------------
    "Next incidence angle": "下一个入射角",
    "after state {n}, from the {basis}": "状态 {n} 之后，依据{basis}",
    "What another frame of {seconds} s would add, in bits: one bit halves the uncertainty of one value.":
        "再拍一帧 {seconds} s 能增加多少信息（单位：比特）。1 比特可以让一个数值的不确定度减半。",
    "{bits} bits": "{bits} 比特",
    "narrows: {names}": "更确定：{names}",
    "Choose": "选择",
    "Appears after the first fit or estimate.": "第一次拟合或估计之后显示。",
    "This state was not ranked; a fit of it ranks the angles.": "这个状态还没有角度排序；拟合后会排序。",
    "The run has frames of the bare substrate at one angle only, so there is nothing to choose from.":
        "只有一个角度有裸基底的帧，所以没有可选的角度。",
    "{angle}° was chosen at {time}: set it at the beamline, GIMaP does not move anything.":
        "{time} 选择了 {angle}°：请在线站上设置，GIMaP 不会移动任何设备。",
    "{angle}° was chosen at {time} and has been measured.": "{time} 选择了 {angle}°，已经测到。",
    "{angle}° was chosen at {time}.": "{time} 选择了 {angle}°。",
    # -- messages of the analysis (features/prediction/application/messages.py) ---------------------------------
    "No geometry for this detector ({detector}, {columns} × {rows} pixels): calibrate it, or put one .poni file into "
    "the run's folder.":
        "没有这个探测器（{detector}，{columns} × {rows} 像素）的几何：请先标定，或在数据文件夹里放一个 .poni 文件。",
    "{file} cannot be read: {reason}": "无法读取 {file}：{reason}",
    "{file} cannot be used: {reason}": "不能使用 {file}：{reason}",
    "it is for {columns} × {rows} pixels": "它对应 {columns} × {rows} 像素",
    "The photon energy of {profile} ({energy} keV) is outside {low}–{high} keV.":
        "{profile} 的光子能量（{energy} keV）不在 {low}–{high} keV 范围内。",
    "Neither {file} nor {profile} states the incidence angle.": "{file} 和 {profile} 都没有给出入射角。",
    "The folder cannot be read: {reason}": "无法读取文件夹：{reason}",
    "A cellulose film needs frames of the bare substrate: its own scattering is not modelled.":
        "纤维素膜需要裸基底的帧：膜自身的散射没有用模型计算。",
    "No frame of the bare substrate was found before the first pulse. Check the detector and spray log clocks.": "第一次喷涂之前没有找到裸基底的帧。请核对探测器和喷涂日志的时钟。",
    "None of the first frames could be read: {reason}": "开头的帧都无法读取：{reason}",
    "{file} was left out: {reason}": "没有使用 {file}：{reason}",
    "{file} is not a two-dimensional frame": "{file} 不是二维图像",
    "The mask has {columns} × {rows} pixels, the frame {frame_columns} × {frame_rows}":
        "掩膜是 {columns} × {rows} 像素，帧是 {frame_columns} × {frame_rows} 像素",
    "{file} states no incidence angle": "{file} 没有给出入射角",
    "{file} has another size than the frames before it": "{file} 的尺寸与之前的帧不同",
    "The network {name} is for {network} keV; the frames were taken at {frames} keV.":
        "网络 {name} 适用于 {network} keV，而这些帧是在 {frames} keV 下测的。",
    "The network was not asked: it needs a frame at {angles} with frames of the bare substrate at that angle.":
        "没有使用网络：它需要 {angles} 的帧，以及同一角度的裸基底帧。",
    "The network could not be asked: {reason}": "网络估计失败：{reason}",
    "{file} was not found": "没有找到 {file}",
    "{file} has no readable record {record} beside it": "{file} 旁边没有可读的记录 {record}",
    "{file} is not the file its record {record} describes": "{file} 与记录 {record} 描述的文件不一致",
    "There is no user data folder to copy the network into.": "没有可以存放网络的用户数据文件夹。",
    "The fit of state {number} failed: {reason}": "状态 {number} 拟合失败：{reason}",
    "The incidence angles could not be ranked: {reason}": "入射角排序失败：{reason}",
    "The computation failed": "计算失败",
    "The network is for the model {found}; this GIMaP uses {wanted}": "网络对应模型 {found}，这个版本的 GIMaP 使用 {wanted}",
    "The network's parameters or their ranges differ from this GIMaP's model": "网络的参数或范围与这个版本的 GIMaP 模型不同",
    "The network's cells differ from this GIMaP's": "网络使用的网格与这个版本的 GIMaP 不同",
    "The network needs a frame at one of its angles": "网络需要有它支持的入射角的帧",
    "No cell has data in every frame it needs": "没有一个网格单元具备所需各帧的数据",
    "Comparing typical states": "比较典型状态",
    "Trying other films": "尝试其他的膜",
    "Intervals": "计算区间",
    "Following: {start}": "从“{start}”开始搜索",
    "Fitting from: {start}": "从“{start}”开始拟合",
    "a random state": "随机状态",
    "the last fit": "上一次拟合",
    "the network's estimate": "网络的估计",
    "small spheres": "小球",
    "small spheres in clusters": "成团的小球",
    "large spheres": "大球",
    "large spheres in clusters": "成团的大球",
    "both sizes": "两种尺寸",
    "small spheres, wet": "小球，湿",
}

__all__ = ["SPRAY_ZH"]
