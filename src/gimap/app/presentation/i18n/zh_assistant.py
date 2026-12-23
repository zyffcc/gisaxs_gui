"""Chinese for the automatic analysis, its results and the AI dock."""

ASSISTANT_ZH = {
    "Current selection · {source}": "当前选择 · {source}",
    "No frame selected": "未选择帧",
    "Open a frame in Analyze to begin.": "先在分析工作区打开一帧图像。",
    "Report out of date": "报告已过期",
    "The frame or settings changed. Run again on the current frame to get a new report.":
        "帧或设置已更改。请重新分析当前帧，获取新报告。",
    "Analyze current frame…": "分析当前帧…",
    "Wait for the current frame to finish loading or correct its settings.":
        "请等待当前帧加载完成，或先更正帧的设置。",
    "Process with AI": "用 AI 处理",
    "no frame": "没有帧",
    "NO GEOMETRY YET": "还没有几何参数",
    "NOT ANALYSED": "尚未分析",
    "The AI operates the Analyze tools on this frame while you watch each step, then reports every result you tick below. What cannot be determined is reported with the reason (e.g. no signal above the noise).":
        "AI 在这一帧上操作分析工具，你可以看着每一步，然后报告下面勾选的每个结果。无法确定的内容会连同原因一起报告（例如没有高于噪声的信号）。",
    "This frame has no geometry yet: the AI looks for calibration files (standard images, .poni) and logs around it, fits or reads the geometry, and asks you when it cannot tell which calibration is right.":
        "这一帧还没有几何参数：AI 会在它附近查找标定文件（标样图像、.poni）和日志，拟合或读取几何参数，无法判断哪个标定正确时会问你。",
    "GISAXS: the horizontal cut at the Yoneda band, its halves, the length scale 2π/q* and a fit.":
        "GISAXS：Yoneda 带处的水平切线、它的两半、特征长度 2π/q* 和一次拟合。",
    "Peak table (q, d, FWHM, intensity)": "峰位表（q、d、FWHM、强度）",
    "Orientation: in-plane vs out-of-plane": "取向：面内 vs 面外",
    "Orientation distribution of one ring": "单个环的取向分布",
    "Horizontal cut at Yoneda, centred, halves chosen": "Yoneda 处的水平切线，已居中，已选好两半",
    "Length scale 2π/q* of the cut": "切线的特征长度 2π/q*",
    "Fit of I(qy): shape, radius, distance": "I(qy) 拟合：形状、半径、距离",
    "choose automatically": "自动选择",
    "Ring at q =": "环的位置 q =",
    "Sample and instructions (optional)": "样品与说明（可选）",
    "e.g. P3HT film on Si, annealed at 150 °C; judge edge-on versus face-on from the (100) and (010) peaks":
        "例如：Si 上的 P3HT 薄膜，150 °C 退火；根据 (100) 和 (010) 峰判断 edge-on 还是 face-on",
    "Brain": "AI 引擎",
    "Claude Code — your Claude plan (Pro / Max), no API key": "Claude Code —— 你的 Claude 订阅（Pro / Max），不需要 API 密钥",
    "Claude API — API key, billed per token": "Claude API —— API 密钥，按 token 计费",
    "Other AI provider — DeepSeek, Qwen, OpenAI, Kimi, GLM, Gemini, Ollama … (Set Up AI…)":
        "其他 AI 服务商 —— DeepSeek、Qwen、OpenAI、Kimi、GLM、Gemini、Ollama …（设置 AI…）",
    "Permissions": "权限",
    "Preview first — the AI's changes come back as cards: look at the picture, then apply or dismiss":
        "先预览 —— AI 的修改以卡片返回：看过图片后再应用或忽略",
    "Ask me before writing files or changing corrections": "写文件或更改校正前先问我",
    "Fully automatic (everything is logged and can be undone)": "全自动（每一步都有记录，可以撤销）",
    "Images": "图像",
    "Let the AI see a small image of the q map (qualitative only; Claude brains)": "允许 AI 看一张小的 q 图（仅定性；Claude 引擎）",
    "Report language": "报告语言",
    "Set Up AI…": "设置 AI…",
    "Checking…": "正在检查…",
    "Open and analyse a frame in Analyze first.": "请先在分析中打开并分析一帧。",
    "The frame's status and reduced curves are sent to the AI as numbers; the detector file is not (only a small q-map image, if allowed above).":
        "帧的状态和约化曲线以数字形式发送给 AI；探测器文件不会发送（若上面允许，只发送一张小的 q 图）。",
    "Checking Claude Code…": "正在检查 Claude Code…",
    "No Claude API key yet: use Set Up AI… to add one.": "还没有 Claude API 密钥：用“设置 AI…”添加。",
    "Claude API · {model} · credentials: {source}.": "Claude API · {model} · 凭据：{source}。",
    "{name} is not signed in: use Sign In… in Settings ▸ Assistant with your Claude account.":
        "{name} 尚未登录：在 设置 › 助手 中用“登录…”登录你的 Claude 账户。",
    "{name} · signed in with your Claude plan{plan} · model {model}.":
        "{name} · 已用你的 Claude 订阅{plan}登录 · 模型 {model}。",
    "{name} · signed in with {method}: billed per token, not your Claude plan · model {model}.":
        "{name} · 已用 {method} 登录：按 token 计费，不使用你的 Claude 订阅 · 模型 {model}。",
    "an API account": "API 账户",
    "Claude Code default": "Claude Code 默认",
    "Other AI providers need the openai package (python -m pip install openai).":
        "其他 AI 服务商需要 openai 包（python -m pip install openai）。",
    "{provider}: choose a model in Set Up AI….": "{provider}：请在“设置 AI…”中选择模型。",
    "No {provider} key yet: use Set Up AI… to add one.": "还没有 {provider} 密钥：用“设置 AI…”添加。",
    "{label} · credentials: {source}.": "{label} · 凭据：{source}。",
    "none needed": "无需",
    "no model": "未选模型",
    "Analyze is not ready: {error}": "分析尚未就绪：{error}",
    "The AI could not be started: {error}": "无法启动 AI：{error}",
    "AI Assistant": "AI 助手",
    "Working…": "正在工作…",
    "Finished": "已完成",
    "Review needed": "需复核",
    "Report received": "已收到报告",
    "Report overview": "报告开头",
    "Click an analysis step for its current table. Click the report step to return to the top.":
        "点击分析步骤查看当前结果表，点击撰写报告返回开头。",
    "Showing the current table for this type of analysis. Check the curve and quality flags.":
        "已定位到这类分析的当前结果表。请核对曲线和质量标记。",
    "No separate table for this step. Hover over the step for its record.":
        "这一步没有单独的表格。将鼠标停在步骤上可以查看记录。",
    "Stopped": "已中止",
    "Failed": "失败",
    "Starting…": "正在启动…",
    "Thinking:": "思考：",
    "Next: {step}…": "下一步：{step}…",
    "asks before writing": "写入前询问",
    "preview first": "先预览",
    "fully automatic": "全自动",
    "Peak table": "峰位表",
    "Orientation": "取向",
    "Crystallite size": "晶粒尺寸",
    "GISAXS horizontal cut I(qy)": "GISAXS 水平切线 I(qy)",
    "GISAXS in-plane distance": "GISAXS 面内距离",
    "GISAXS fit of I(qy)": "GISAXS I(qy) 拟合",
    "The report appears here when the AI finishes.": "AI 完成后报告显示在这里。",
    "Ask a follow-up about this frame… (the answer can bring new cards)": "就这一帧继续提问…（回答可能带来新的卡片）",
    "Ask": "提问",
    "Run Again…": "再次运行…",
    "Copy": "复制",
    "Copy the report as text": "把报告复制为文本",
    "{read} tokens in ({cached} cached) · {out} out": "输入 {read} token（缓存 {cached}）· 输出 {out}",
    "your Claude plan": "你的 Claude 订阅",
    "your Claude plan (≈ ${cost} at API prices)": "你的 Claude 订阅（按 API 价格约 ${cost}）",
    "AI: {message}": "AI：{message}",
    "Running the standard procedure": "运行标准流程",
    "Suggesting changes": "提出修改建议",
    "Setting the beam centre": "设置光束中心",
    "Setting the GISAXS cuts": "设置 GISAXS 切线",
    "Setting the sector widths": "设置扇区宽度",
    "Setting the radial bins": "设置径向 bin 数",
    "Setting a custom sector": "设置自定义扇区",
    "Setting the cut regions": "设置切割区域",
    "Setting the q box": "设置 q 框",
    "Reading a curve": "读取曲线",
    "Showing a view in Analyze": "在分析中显示视图",
    "Searching files": "搜索文件",
    "Asking you": "询问你",
    "Looking at the q map": "查看 q 图",
    "Noting a missing capability": "记录缺失的功能",
    "Setting the valid intensity range": "设置有效强度范围",
    "Exporting the results": "导出结果",
    "Writing the report": "撰写报告",
    "Changes": "修改",
    "Changes ({count})": "修改（{count}）",
    "Undo All": "全部撤销",
    "Suggested": "建议",
    "Applied": "已应用",
    "Dismissed": "已忽略",
    "Undone": "已撤销",
    "Could not be applied": "无法应用",
    "Dismiss": "忽略",
    "Suggested by the AI": "由 AI 建议",
    "Made by the AI during its analysis": "AI 在分析过程中做出",
    "The AI used this during its analysis; Analyze was restored — apply to keep it":
        "AI 在分析过程中用过这项设置；分析已恢复原状 —— 应用后才会保留",
    "Why: {why}": "原因：{why}",
    "Effect: {effect}": "效果：{effect}",
    "{count} suggested change(s) wait for you: the picture shows the result; Apply changes Analyze, Undo takes it back.":
        "{count} 项建议的修改等你决定：图片显示结果；“应用”会修改分析，“撤销”可以复原。",
    "Every change can be undone.": "每项修改都可以撤销。",
    "Dismissed.": "已忽略。",
    "Could not apply: {reason}": "无法应用：{reason}",
    "Could not undo: {reason}": "无法撤销：{reason}",
    "Undid {count} change(s).": "已撤销 {count} 项修改。",
    "AI change: {message}": "AI 修改：{message}",
    "The AI asks": "AI 提问",
    "Use This": "使用这个",
    "None of These": "都不是",
    "Skip": "跳过",
    "Or type the answer here…": "或在这里输入答案…",
    "Type the answer here…": "在这里输入答案…",
    "“Process with AI” in Analyze lets an AI run the analysis tools on the open frame and report what it finds. Each run sends the frame's status and reduced curves (numbers, never the detector file) to the chosen provider.":
        "分析中的“用 AI 处理”让 AI 在打开的帧上运行分析工具并报告发现。每次运行都会把帧的状态和约化曲线（数字，绝不包括探测器文件）发送给所选服务商。",
    "Claude Code — uses your Claude plan (Pro / Max), no API key":
        "Claude Code —— 使用你的 Claude 订阅（Pro / Max），不需要 API 密钥",
    "Other AI provider — DeepSeek, Qwen, OpenAI, Kimi, GLM, Gemini, Ollama … (see below)":
        "其他 AI 服务商 —— DeepSeek、Qwen、OpenAI、Kimi、GLM、Gemini、Ollama …（见下方）",
    "Effort": "思考强度",
    "Most model turns per run": "每次运行最多模型轮数",
    "Preview first — changes come back as cards to apply": "先预览 —— 修改以卡片返回，由你应用",
    "Ask before writing files or changing corrections": "写文件或更改校正前先询问",
    "Fully automatic — everything logged and undoable": "全自动 —— 全部记录，可以撤销",
    "Higher effort lets Claude think longer per step: slower, and more of your plan's usage or more tokens (other providers use their model's own setting). The start dialog can change the brain and the permission for a single run.":
        "更高的思考强度让 Claude 每一步想得更久：更慢，也会用掉更多订阅额度或更多 token（其他服务商使用其模型自己的设置）。开始对话框可以为单次运行更改 AI 引擎和权限。",
    "Standing instructions for the AI": "给 AI 的常驻说明",
    "e.g. Calibration images are in D:\\beamtime\\calib; AgBH was measured at every new distance; the energy is 12.4 keV; αi is in the .fio files as 'om'.":
        "例如：标定图像在 D:\\beamtime\\calib；每换一次距离都测了 AgBH；能量为 12.4 keV；αi 在 .fio 文件中记为 'om'。",
    "Added to every run, with the notes of the start dialog. Paths written here or in the notes can be read and searched by the AI directly.":
        "与开始对话框中的笔记一起加入每次运行。写在这里或笔记中的路径，AI 可以直接读取和搜索。",
    "Other AI providers need the openai package: python -m pip install openai":
        "其他 AI 服务商需要 openai 包：python -m pip install openai",
    "Claude API — API key": "Claude API —— API 密钥",
    "API key": "API 密钥",
    "Credentials": "凭据",
    "Test Connection": "测试连接",
    "An API key is billed per token and is separate from a Claude plan. A key saved here is kept in the user data folder (plain text, readable by your user account only) and takes precedence over the ANTHROPIC_API_KEY environment variable. The panel shows the tokens and the estimated cost of every run.":
        "API 密钥按 token 计费，与 Claude 订阅无关。保存在这里的密钥存放在用户数据文件夹中（明文，仅你的用户账户可读），优先于 ANTHROPIC_API_KEY 环境变量。面板会显示每次运行的 token 数和估计费用。",
    "none found — save a key above or set ANTHROPIC_API_KEY": "未找到 —— 在上面保存密钥或设置 ANTHROPIC_API_KEY",
    "Claude API Key": "Claude API 密钥",
    "The key could not be saved: {error}": "无法保存密钥：{error}",
    "Key saved.": "密钥已保存。",
    "Remove the API key saved in GIMaP?": "移除保存在 GIMaP 中的 API 密钥？",
    "Key removed.": "密钥已移除。",
    "Connecting…": "正在连接…",
    "Connected: {name} is available.": "已连接：{name} 可用。",
    "Failed: {error}": "失败：{error}",
    "Claude Code — your Claude plan": "Claude Code —— 你的 Claude 订阅",
    "Program": "程序",
    "Account": "账户",
    "Not checked yet.": "尚未检查。",
    "Check": "检查登录",
    "Sign In…": "登录…",
    "Sign In to Claude Code": "登录 Claude Code",
    "Choose Claude Code": "选择 Claude Code",
    "found: {path}": "已找到：{path}",
    "not found — install Claude Code or browse to claude.exe": "未找到 —— 请安装 Claude Code 或浏览到 claude.exe",
    "Finish signing in in the window that opened, then press Check.": "在打开的窗口中完成登录，然后点“检查登录”。",
    "Sign In… opens a window running “claude auth login”: choose your Claude account (Pro or Max). GIMaP starts Claude Code without any API key, so runs count against your plan's usage limits instead of being billed per token. Claude Code gets only the GIMaP tools — no shell, files or web. Meant for your own use: someone else needs their own sign-in or an API key.":
        "“登录…”会打开一个运行“claude auth login”的窗口：选择你的 Claude 账户（Pro 或 Max）。GIMaP 启动 Claude Code 时不带任何 API 密钥，所以运行计入你订阅的用量上限，而不是按 token 计费。Claude Code 只能使用 GIMaP 的工具 —— 没有命令行、文件或网络。仅供你本人使用：其他人需要自己的登录或 API 密钥。",
    "Other AI providers — OpenAI-compatible API": "其他 AI 服务商 —— OpenAI 兼容 API",
    "Provider": "服务商",
    "Address": "地址",
    "Get List": "获取列表",
    "Ask the provider which models this key can use": "向服务商查询这个密钥可用的模型",
    "optional for this provider": "此服务商可不填",
    "none found — save a key above": "未找到 —— 在上面保存密钥",
    "none found — save a key above or set {variable}": "未找到 —— 在上面保存密钥或设置 {variable}",
    "no key needed": "不需要密钥",
    "Remove the {provider} key saved in GIMaP?": "移除保存在 GIMaP 中的 {provider} 密钥？",
    "Asking the provider for its models…": "正在向服务商查询模型…",
    "{count} models available.": "{count} 个模型可用。",
    "Connected: {name} answered with a tool call.": "已连接：{name} 以工具调用作答。",
    "The model must support tool calling (function calling): the test sends one tiny request with a tool. Keys saved here stay in the user data folder (readable by your account only) and take precedence over the provider's environment variable. Runs send the frame's status and reduced curves as numbers, never the detector file.":
        "模型必须支持工具调用（function calling）：测试会发送一个带工具的极小请求。保存在这里的密钥留在用户数据文件夹中（仅你的账户可读），优先于服务商的环境变量。运行时以数字形式发送帧的状态和约化曲线，绝不发送探测器文件。",
    "Address: https://<resource>.openai.azure.com; model: the deployment name.":
        "地址：https://<resource>.openai.azure.com；模型：部署名称。",
    "Runs on this computer; pick a model that supports tool calling.": "在本机运行；请选择支持工具调用的模型。",
    "vLLM, a lab server or any service that speaks the OpenAI chat API with tools.":
        "vLLM、实验室服务器或任何支持带工具的 OpenAI chat API 的服务。",
    "Save Report": "保存报告",
    "Save AI Report": "保存 AI 报告",
    "Save Fitted Curve": "保存拟合曲线",
    "Save Fit Table": "保存拟合表",
    "Save Fit Plot": "保存拟合图",
    "{name} could not be saved: {error}": "无法保存 {name}：{error}",
    "the file was not written": "文件未写入",
    "Done — see the Results tab.": "完成 —— 请看结果标签页。",
    "{n} question(s) below.": "下面有 {n} 个问题。",
    "{n} point(s) to check there.": "那里有 {n} 处需要查看。",
    "No results: the Results tab says why.": "没有结果：原因见结果标签页。",
    "{peaks} peaks ({flagged} with a warning) · {rings} rings analysed": "{peaks} 个峰（{flagged} 个有警告）· 已分析 {rings} 个环",
    "Orientation, from the in-plane and out-of-plane sectors: of {n} peaks {out} mainly out of plane, {inside} mainly "
    "in plane, {both} in both":
        "取向（比较面内与面外扇区）：{n} 个峰中 {out} 个主要在面外，{inside} 个主要在面内，{both} 个两边都有",
    " — a sign of preferred orientation (texture). Qualitative: refraction and absorption also change the intensity "
    "between the sectors; the orientation factor of a ring gives the degree.":
        "——有择优取向（织构）的迹象。这是定性判断：折射和吸收也会改变两个扇区的强度；取向程度看各个环的取向因子。",
    " — peak heights in two directions only: a narrow oriented part of a mostly random film also makes one sector "
    "stronger. How much of each phase is oriented is in its line below, from the pole figures (the oriented part in "
    "percent, or the orientation factor f of its rings: 0 random, +1 along the surface normal, −0.5 in the plane of the "
    "film).":
        "——这只比较两个方向的峰高：大部分随机取向的薄膜中若有一小部分取向集中，也会使某个扇区更强。"
        "各物相有多少取向，见下面它那一行的极图结果（取向部分的百分比，或它各个环的取向因子 f：0 为随机，"
        "+1 沿表面法向，−0.5 在薄膜平面内）。",
    "The out-of-plane sector does not reach the rings at q = {qs} Å⁻¹ on this detector (outside it or in the missing "
    "wedge): their orientation and their size along the surface normal (a platelet's thickness, for example) are not "
    "measured in this frame; any size given for them comes from directions tilted away from the normal and is not a "
    "thickness. A frame that reaches a higher q_z (the detector higher or closer) or a specular scan measures them.":
        "面外扇区在这台探测器上够不到 q = {qs} Å⁻¹ 处的环（在探测器之外或在缺失楔形区内）：这一帧没有测到它们的取向和"
        "沿表面法向的尺寸（例如片状晶的厚度）；表中若给出它们的尺寸，那来自偏离法向的方向，不是厚度。能到达更高 q_z 的帧"
        "（探测器更高或更近）或镜面扫描可以测到。",
    "The out-of-plane sector does not reach the ring at q = {qs} Å⁻¹ on this detector (outside it or in the missing "
    "wedge): its orientation and its size along the surface normal (a platelet's thickness, for example) are not "
    "measured in this frame; any size given for it comes from directions tilted away from the normal and is not a "
    "thickness. A frame that reaches a higher q_z (the detector higher or closer) or a specular scan measures it.":
        "面外扇区在这台探测器上够不到 q = {qs} Å⁻¹ 处的环（在探测器之外或在缺失楔形区内）：这一帧没有测到它的取向和"
        "沿表面法向的尺寸（例如片状晶的厚度）；表中若给出它的尺寸，那来自偏离法向的方向，不是厚度。能到达更高 q_z 的帧"
        "（探测器更高或更近）或镜面扫描可以测到。",
    "{planes} planes parallel to the substrate: {oriented} of the phase oriented, {random} random (pole figures)":
        "{planes} 晶面平行于衬底：该物相 {oriented} 取向，{random} 随机（极图）",
    "random: no oriented part found (pole figures)": "随机：未发现取向部分（极图）",
    "crystal orientation not determined ({reasons})": "晶体取向未确定（{reasons}）",
    "no reason recorded": "未记录原因",
    " — a weak sign of preferred orientation: most peaks are alike in both sectors. Qualitative: refraction and "
    "absorption also change the intensity between the sectors; the orientation factor of a ring gives the degree.":
        "——择优取向的迹象很弱：多数峰在两个扇区里差不多。这是定性判断：折射和吸收也会改变两个扇区的强度；取向程度看各个环的取向因子。",
    " — no sign of preferred orientation from this comparison (an orientation between the two sectors is not seen "
    "by it).": "——这项比较看不出择优取向（介于两个扇区之间的取向它看不出来）。",
    " — alike in the two sectors. An orientation between them (planes tilted from the substrate) or a small oriented part does not show in this comparison; the ring lines below, from the pole figures, give the orientation.":
        "——两个扇区相近。介于两者之间的取向（晶面与基底倾斜）或少量取向部分在这项比较中显示不出来；下面各环的行（来自极图）给出取向。",
    "Stopped by you; what was found so far is kept (Results tab).": "已由你停止；目前找到的内容已保留（结果标签页）。",
    "Needs {n} answer(s) only you can give (Results step).": "需要 {n} 个只有你能给出的回答（结果步骤）。",
    "No results yet: see the Results tab for why.": "还没有结果：原因见结果标签页。",
    "{n} question(s)": "{n} 个问题",
    "{n} point(s) to check": "{n} 处需要查看",
    "{n} question(s) in the Results step.": "结果步骤中有 {n} 个问题。",
    "{n} point(s) to check — see below": "{n} 处需要查看 —— 见下方",
    "No results: what stopped the analysis is listed below.": "没有结果：下面列出了分析停下的原因。",
    "The analysis needs your answers in the Results step before it can give results.": "分析需要你先在结果步骤中回答问题，才能给出结果。",
    "Model choice": "模型选择",
    "Measurement": "测量类型",
    "Pixel size": "像素尺寸",
    "Incidence angle αi": "入射角 αi",
    "Yoneda band": "Yoneda 带",
    "X-ray energy": "X 射线能量",
    "halves: {halves}": "两半：{halves}",
    "Halves: {halves} — {reason}": "两半：{halves} —— {reason}",
    "(shoulder)": "（肩峰）",
    "(broad peak)": "（宽峰）",
    "{structure}: d{index} = {d} nm": "{structure}：d{index} = {d} nm",
    "rings of {structure}: d{index} = {d} nm": "{structure}的环：d{index} = {d} nm",
    "best fit {model} R {radius} nm (χ²ᵣ {chi2})": "最佳拟合 {model} R {radius} nm（χ²ᵣ {chi2}）",
    "poor fit with {model} (χ²ᵣ {chi2}): its values are not measurements": "{model} 拟合不佳（χ²ᵣ {chi2}）：其数值不是测量值",
    "the fit with {model} did not converge: its values are not measurements": "{model} 的拟合没有收敛：其数值不是测量值",
    "chosen fit {model} R {radius} nm (rank {rank}, χ²ᵣ {chi2})": "选定的拟合 {model} R {radius} nm（第 {rank} 名，χ²ᵣ {chi2}）",
    "Length scale 2π/q*": "特征长度 2π/q*",
    "2π/q* of the cut, {d} nm": "切线的 2π/q*，{d} nm",
    "the horizontal cut is ready": "水平切线已就绪",
    "The cut is drawn on the image in Analyze: Sources ▸ on the canvas shows where each curve comes from.":
        "切线画在分析的图像上：画布上的“来源”显示每条曲线来自哪里。",
    "No side maximum or change of slope away from qy = 0 in the measured range: the model fit gives the distance "
    "between particles.": "测量范围内在 qy = 0 之外既没有侧峰，也没有斜率变化：颗粒间距由模型拟合给出。",
    "Not fitted here. Open the prepared curve in Fitting to fit it with a model.": "这里没有拟合。在拟合中打开准备好的曲线，用模型拟合。",
    "No Yoneda band found: the cut sits just above the horizon. Check αi.": "未找到 Yoneda 带：切线位于样品地平线上方。请检查 αi。",
    "Sizes are Scherrer lower bounds. Phases are not assigned automatically: ask the AI or compare q with the lines of your material.":
        "尺寸是 Scherrer 下限。物相不会自动指认：可以问 AI，或把 q 与你的材料的衍射线对比。",
    "One of the two standard sectors lies in a shadow at some peaks: those peaks are compared with the other sector only.":
        "在部分峰处，两个标准扇区之一位于阴影中：这些峰只与另一个扇区比较。",
    "No artefacts, shadows or unmeasured ranges that change the results.": "没有会改变结果的伪影、阴影或未测量范围。",
    "The analysed rings on the q map: solid white = measured, orange = in a shadow, red dashed = not measured (detector gaps, the missing wedge next to qz).":
        "q 图上分析过的环：白色实线 = 已测量，橙色 = 在阴影中，红色虚线 = 未测量（探测器缝隙、qz 旁的缺失楔形区）。",
    "No geometry yet: nothing can be put in q.": "还没有几何参数：无法换算到 q。",
    "A web page with the pictures (opens in any browser), or the text as Markdown.":
        "带图片的网页（任何浏览器都能打开），或 Markdown 文本。",
    "The start of the series could not be analysed.": "无法分析序列的开头。",
    "trust": "可信度",
    "size (nm)": "尺寸 (nm)",
    "in-/out-of-plane": "面内/面外",
    "from the instrument profile": "来自仪器配置",
    "Peak table: q, d-spacing, FWHM and intensity of every peak (full, in-plane and out-of-plane curves)":
        "峰位表：每个峰的 q、d 间距、FWHM 和强度（全部、面内和面外曲线）",
    "Orientation: for each peak, in-plane versus out-of-plane intensity (face-on / edge-on / isotropic)":
        "取向：每个峰的面内与面外强度对比（face-on / edge-on / 各向同性）",
    "Orientation distribution of one ring: I(χ), maxima and Hermans orientation factor":
        "单个环的取向分布：I(χ)、极大值和 Hermans 取向因子",
    "Crystallite size (Scherrer coherence length) of the resolved peaks": "已分辨峰的晶粒尺寸（Scherrer 相干长度）",
    "GISAXS horizontal cut I(qy): at the Yoneda band, centred on the symmetry axis, halves chosen with the reason":
        "GISAXS 水平切线 I(qy)：位于 Yoneda 带，以对称轴居中，并说明选择两半的理由",
    "GISAXS length scale 2π/q* of a side maximum (or shoulder) of I(qy), not necessarily the particle spacing":
        "GISAXS 特征长度：I(qy) 侧峰（或肩峰）的 2π/q*，不一定是粒子间距",
    "GISAXS fit of I(qy): particle family, radius, size spread and distance D, with the close alternatives":
        "GISAXS I(qy) 拟合：粒子类型、半径、尺寸分布和距离 D，以及相近的备选解",
    "Instrument profile of this detector": "该探测器的仪器配置",
    "Distance": "距离",
    "Wavelength": "波长",
    "Incidence angle αi (°)": "入射角 αi (°)",
    "X-ray energy (keV)": "X 射线能量 (keV)",
    "Pixel size (µm)": "像素尺寸 (µm)",
    "Calibration file": "标定文件",
    "Standard in that image": "该图像中的标样",
    "e.g. 0.2": "例如 0.2",
    "e.g. 12.4": "例如 12.4",
    "path of an image of a standard or a .poni file": "标样图像或 .poni 文件的路径",
    "agbh, lab6, ceo2 or lab6_ceo2": "agbh、lab6、ceo2 或 lab6_ceo2",
    # -- review round (2026-10-06) -------------------------------------------------------------------
    "Working… (finding a calibration can take a minute)": "正在运行…（查找标定可能需要一分钟）",
    "Looking for a calibration near the data…": "正在数据附近查找标定…",
    "Analysing the start of the series…": "正在分析序列的开头…",
    "The analysis stopped: {message}": "分析已停止：{message}",
    "Start versus end: {summary}.": "开头与结尾对比：{summary}。",
    "no line changed": "没有谱线变化",
    "{n} appeared": "{n} 条出现",
    "{n} disappeared": "{n} 条消失",
    "{n} shifted": "{n} 条移动",
    "{n} grew": "{n} 条增强",
    "{n} faded": "{n} 条减弱",
    "{n} moved?": "{n} 条可能移动",
    "Found in the notes: {found}": "从笔记中读到：{found}",
    "energy = {value} keV": "能量 = {value} keV",
    "pixel = {value} µm": "像素 = {value} µm",
    "Your earlier answers are kept: {answers}": "之前的回答已保留：{answers}",
    "Results are for frames {a}–{b}; run again for this frame": "这些结果属于第 {a}–{b} 帧；请为这一帧再运行一次",
    "Stopped by you after {done} steps: what was found so far is below ({peaks} peaks, {rings} rings analysed).":
        "你在 {done} 步后停止了运行：目前找到的内容在下方（{peaks} 个峰，分析了 {rings} 个环）。",
    "Stopped by you after {done} steps: what was found so far is below.": "你在 {done} 步后停止了运行：目前找到的内容在下方。",
    "Given before the run was stopped: running again uses it.": "在停止运行之前给出：再次运行时会使用它。",
    "At the Yoneda band (αf = {alpha}°), rows {rows}.": "在 Yoneda 带处（αf = {alpha}°），第 {rows} 行。",
    "Set by hand: rows {rows}.": "手动设置：第 {rows} 行。",
    "Peaks without a phase": "没有物相的峰",
    "peaks without a phase": "没有物相的峰",
    "parameter values": "参数值",
    "Crystal orientation": "晶体取向",
    "crystal orientation": "晶体取向",
    "Film critical angle": "薄膜的临界角",
    "film critical angle": "薄膜的临界角",
    "Cell refinement": "晶胞精修",
    "cell refinement": "晶胞精修",
    "Phase that fits only with every d scaled": "所有 d 等比缩放后才吻合的物相",
    "a phase that fits only with every d scaled": "所有 d 等比缩放后才吻合的物相",
    "Phase indexed with a cell edited from its CIF": "用改过的晶胞（非 CIF 原值）指标化的物相",
    "a phase indexed with a cell edited from its CIF": "用改过的晶胞（非 CIF 原值）指标化的物相",
    ("The cell of {phase} is edited from its CIF ({changes}) and indexes {n} peak(s): an error of the sample–detector "
     "distance or the wavelength moves every q the same way, as does a lattice changed by the same factor"):
        "{phase} 的晶胞改自其 CIF（{changes}），并指标化了 {n} 个峰：样品–探测器距离或波长的误差会使所有 q 同向移动，"
        "晶格按同一比例变化也会如此",
    "Calibration standard": "标定标样",
    "calibration standard": "标定标样",
    "calibration": "标定",
    "peak search": "寻峰",
    "phases": "物相",
    "{n} clear peak(s) match none of the phases given: q = {q} Å⁻¹ (d = {d} Å)":
        "{n} 个清楚的峰不属于给出的任何物相：q = {q} Å⁻¹（d = {d} Å）",
    "Phases ▸ Rank Phases… ranks the CIF files of a folder against the peaks left unexplained; peaks at q, 2q, 3q "
    "along the normal are the orders of one layer spacing.":
        "物相 ▸ 相排序…会把一个文件夹里的 CIF 文件与未解释的峰比对排序；沿法向位于 q、2q、3q 的峰是同一层间距的各级衍射。",
    " ({percent} % of the χ range measured)": "（测到 χ 范围的 {percent} %）",
    "The selected solution as a figure: the fitted points with σ, the fit, the residuals under it and the state of the "
    "fit in the title (PNG, TIFF, SVG or PDF).":
        "把所选的解存为图：拟合的点及其 σ、拟合曲线、下方的残差，标题写明拟合的状态（PNG、TIFF、SVG 或 PDF）。",
    "Δd/d against the CIF's own cell: {value}": "相对 CIF 原有晶胞的 Δd/d：{value}",
    "{phase} explains {own} at its own cell, but {n} peaks ({hkl} at q = {q} Å⁻¹) with every one of its d {change} % "
    "{direction}: an error of the sample–detector distance or the wavelength gives this, as does a lattice changed by "
    "the same factor (chance among the scales searched p = {p})":
        "{phase} 按自己的晶胞能解释的峰：{own}；但它的每个 d 都{direction} {change} % 时，它能解释 {n} 个峰（{hkl}，位于 "
        "q = {q} Å⁻¹）：样品–探测器距离或波长的误差会造成这种情况，晶格常数按同一比例变化也会（在搜索的比例中偶然"
        "吻合的 p = {p}）",
    "{why}; the file's own comments: {comments}": "{why}；文件自身的注释：{comments}",
    "no peak": "没有",
    "one peak": "一个",
    "Check the geometry before reading this as strain: Geometry… ▸ Distance from a known peak on a reflection of the "
    "substrate or a calibrant, or a calibration image taken in the same set-up. With the geometry checked, Phases ▸ "
    "Unit Cell refines the cell.":
        "在把它当作应变之前先检查几何：用 几何… ▸ 由已知峰求距离（Distance from a known peak）测衬底或标样的一个衍射，或在同一装置下"
        "拍一张标定图像。几何确认后，物相 ▸ 晶胞（Unit Cell）会精修晶胞。",
    "None at its own cell; {phase} matches {n} peaks with every one of its d {change} % larger: check the distance first":
        "按自身晶胞无匹配；{phase} 的每个 d 都放大 {change} % 时能匹配 {n} 个峰：先检查距离",
    "None at its own cell; {phase} matches {n} peaks with every one of its d {change} % smaller: check the distance "
    "first":
        "按自身晶胞无匹配；{phase} 的每个 d 都缩小 {change} % 时能匹配 {n} 个峰：先检查距离",
    "A wrong sample–detector distance or wavelength scales every d by nearly one factor, as a lattice larger or "
    "smaller by that factor does. Needs attention says which peaks and how likely chance is; check the geometry "
    "(Geometry… ▸ Distance from a known peak) before reading it as strain.":
        "样品–探测器距离或波长有误时，所有 d 都按几乎同一个比例变化，晶格按这个比例变大或变小也是这样。“需要注意”写明是哪些峰、"
        "偶然吻合的可能性多大；在把它当作应变之前先检查几何（几何… ▸ 由已知峰求距离）。",
    "Layer period": "层周期",
    # The sentences of a layer period in Decisions (pipeline_layers).
    "D = {period} nm from orders {orders} at q = {q} Å⁻¹{where}.": "D = {period} nm，来自第 {orders} 级，q = {q} Å⁻¹{where}。",
    "D between {low} and {high} nm from orders {orders} at q = {q} Å⁻¹{where}: they lie up to {deviation} % of q₁ from "
    "h q₁, further than their errors allow, so they are not one strict spacing.":
        "D 在 {low} 到 {high} nm 之间，来自第 {orders} 级，q = {q} Å⁻¹{where}：它们离 h q₁ 最多 q₁ 的 {deviation} %，"
        "超出误差所允许的范围，所以不是严格的同一间距。",
    " (out of plane: layers parallel to the substrate)": "（面外：层平行于基底）",
    " (in plane: layers perpendicular to the substrate)": "（面内：层垂直于基底）",
    "The fit of the peak at q = {q} Å⁻¹ is poor; its position is used.": "q = {q} Å⁻¹ 处的峰拟合较差；只用它的位置。",
    "The fits of the peaks at q = {q} Å⁻¹ are poor; their positions are used.":
        "q = {q} Å⁻¹ 处的峰拟合较差；只用它们的位置。",
    "The peak at q = {q} Å⁻¹ lies {off} % of q₁ from order {order} and is left out.":
        "q = {q} Å⁻¹ 处的峰离第 {order} 级 q₁ 的 {off} %，没有使用。",
    "Every order is shifted by {offset} Å⁻¹ ({why}), so D is from the slope of q_h against h.":
        "每一级都偏移了 {offset} Å⁻¹（{why}），所以 D 由 q_h 对 h 的斜率得出。",
    "the refraction of the incident beam, not removed here, or the beam centre": "入射光的折射（这里未去除）或光束中心",
    "the beam centre or the geometry": "光束中心或几何",
    "With q_z in vacuum (no refraction) these peaks give {other_axis}.": "按真空中的 q_z（不计折射），这些峰给出 {other_axis}。",
    "The αc of {critical}° is that of the crystal, from the density in its CIF: a film with pores or ligands has a "
    "smaller αc, and its D lies between the two.":
        "{critical}° 的 αc 是晶体的，来自其 CIF 中的密度：有孔隙或配体的薄膜 αc 更小，它的 D 在两者之间。",
    "Refraction is not removed: with q_z inside a film of αc = {critical}° (the largest of common films at this "
    "wavelength) these peaks give {other_axis}, and a film with a smaller αc lies between the two.":
        "折射未去除：按 αc = {critical}° 的薄膜内的 q_z（这个波长下常见薄膜中最大的），这些峰给出 {other_axis}；"
        "αc 更小的薄膜在两者之间。",
    "Give the film's critical angle (Mask & corrections ▸ Corrections ▸ Refraction in the film, αc) before reporting "
    "D.": "报告 D 之前请给出薄膜的临界角（掩膜与校正 ▸ 校正 ▸ 薄膜内的折射，αc）。",
    "D = {period} nm (orders {orders})": "D = {period} nm（第 {orders} 级）",
    "D between {low} and {high} nm (orders {orders})": "D 在 {low} 到 {high} nm 之间（第 {orders} 级）",
    "no series of one spacing": "没有同一间距的序列",
    "orders q_h = h q₁ of one spacing among the reliable peaks (q₁ below 0.5 Å⁻¹), out-of-plane and in-plane peaks "
    "apart; D = 2π/q₁ with q₁ fitted through the origin; reported with ± when every order lies within 2 % of q₁ (or "
    "3σ) of h q₁, else as the range of 2π h/q_h when four or more orders lie within 5 %; out of plane also on the "
    "other q_z axis (in vacuum, or in a film of the largest common αc) when the two differ. D is the repeat distance "
    "of the stack (a layer and its spacer), not the thickness of one layer; the errors of the wavelength and the "
    "distance are not in the ±":
        "可靠峰中同一间距的各级 q_h = h q₁（q₁ 低于 0.5 Å⁻¹），面外峰和面内峰分开；D = 2π/q₁，q₁ 按过原点拟合；"
        "每一级离 h q₁ 都不超过 q₁ 的 2 %（或 3σ）时给出 ±，否则在四级或更多级都在 5 % 以内时给出 2π h/q_h 的范围；"
        "面外的序列在两种 q_z 轴给出的值不同时也给出另一种（真空中，或常见薄膜中最大 αc 的薄膜内）。D 是堆叠的重复距离"
        "（一层加上它的间隔层），不是单层的厚度；± 不含波长和距离的误差",
    "A common scale of d ({phase}: every one of its d {change} % {direction}) is a changed lattice or an error of the "
    "geometry; an error of the geometry moves D by the same share.":
        "d 的共同比例（{phase}：它的每个 d {direction} {change} %）来自晶格的变化或几何的误差；几何的误差使 D 以同样的比例变化。",
    " · {other} without refraction": " · 不计折射时为 {other}",
    " · {other} with αc {critical}°": " · αc 为 {critical}° 时为 {other}",
    " · see the common scale of d under To check": " · 见“待查看”中 d 的共同比例",
    " · q_z in a film of αc {critical}° (αc not given)": " · 按 αc {critical}° 的薄膜内的 q_z（未给出 αc）",
    "This D is with q_z inside a film of αc = {critical}° (the largest of common films at this wavelength): in vacuum "
    "q_z these peaks are no series of one spacing, as refraction moves the low orders most.":
        "这个 D 是按 αc = {critical}° 的薄膜内的 q_z 得到的（这个波长下常见薄膜中最大的）：按真空中的 q_z，"
        "这些峰不是同一间距的序列，因为折射使低级次移动最多。",
    "{period} nm · orders {orders}{where}": "{period} nm · 第 {orders} 级{where}",
    "{low}–{high} nm · orders {orders}{where} · not one strict spacing (up to {deviation} % off)":
        "{low}–{high} nm · 第 {orders} 级{where} · 不是严格的同一间距（最多偏离 {deviation} %）",
    " · out of plane": " · 面外",
    " · in plane": " · 面内",
    " · from the slope (every order shifted by {offset} Å⁻¹)": " · 由斜率得出（每一级都偏移了 {offset} Å⁻¹）",
    "The repeat distance of a layer stack (a layer and its spacer, not one layer), D = 2π/q₁ from peaks at q₁, 2q₁, "
    "3q₁ …; Decisions ▸ layer period names the peaks. The errors of the wavelength and the distance are not in the ±. "
    "Out of plane, refraction moves the low orders most: D depends on the film's critical angle αc, and the row gives "
    "D on the other q_z axis too when the two differ. Fit Peaks in a Window on these orders gives the coherence length "
    "from their widths. A crystal with a large cell has such orders too: with its CIF in Phases its peaks are indexed "
    "instead.":
        "层状堆叠的重复距离（一层加上它的间隔层，不是单层的厚度），D = 2π/q₁，来自位于 q₁、2q₁、3q₁ … 的峰；"
        "Decisions（决策）▸ layer period 列出所用的峰。± 不含波长和距离的误差。面外方向，折射使低级次移动最多："
        "D 取决于薄膜的临界角 αc，两种 q_z 轴给出的 D 不同时，这一行也给出另一种轴上的 D。对这些级次使用“窗口内拟合峰”"
        "可由峰宽得到相干长度。晶胞很大的晶体也有这样的级次：在“物相”中给出它的 CIF，这些峰就会被指标化。",
    "Refraction is not removed: with q_z inside a film of αc = {critical}° (the largest of common films at this "
    "wavelength) these peaks are no series of one spacing, so D holds for a film of small αc only.":
        "折射未去除：按 αc = {critical}° 的薄膜内的 q_z（这个波长下常见薄膜中最大的），这些峰不构成同一间距的序列，"
        "所以 D 只对 αc 小的薄膜成立。",
    "The αc of {critical}° is that of the crystal, from the density in its CIF: a film with pores or ligands has a "
    "smaller αc.":
        "{critical}° 的 αc 是晶体的，来自其 CIF 中的密度：有孔隙或配体的薄膜 αc 更小。",
    "The αc of {critical}° is the field's starting value, not entered for this film.":
        "{critical}° 的 αc 是输入框的初始值，不是为这个薄膜输入的。",
    " · no series without refraction": " · 不计折射时不构成序列",
    " · no series with αc {critical}°": " · αc 为 {critical}° 时不构成序列",
    " · αc is the field's starting value": " · αc 是输入框的初始值",
    "(on the Yoneda band's row: the band's crest unless αi equals its αc)": "（位于 Yoneda 带所在行：除非 αi 等于其 αc，否则是该带的峰顶）",
    "2π/q* ≤ {d} nm (peak beyond the end of the cut)": "2π/q* ≤ {d} nm（峰在切线末端之外）",
    ("At the brightest row beside the specular rod (αf = {alpha}°), rows {rows}: above the "
     "critical angle of any material, so no Yoneda band. Check the beam centre and αi."):
        "在镜面反射杆旁最亮的一行（αf = {alpha}°），第 {rows} 行：高于任何材料的临界角，所以不是 Yoneda 带。"
        "请检查光束中心和 αi。",
    "{count} fitted rings of {standard} within {spread} % of its lines (median {offset} %)":
        "{standard} 拟合出的 {count} 个环与其标准线相差都在 {spread} % 以内（中位数 {offset} %）",
    "the file name names the standard, so its fitted rings check the geometry in use: a geometry made on this image puts them within about 0.1 % of their q":
        "文件名指明了这个标样，所以它拟合出的环可以核对当前使用的几何：在这张图上做的几何会让这些环落在其 q 的约 0.1 % 以内",
    "The file name names {standard}. If this is an image of it, its rings lie {offset} % from the standard's lines with the geometry in use ({count} rings, each within {spread} % of that offset), so the geometry was not made on this image: its distance, {distance} mm, would be about {matching} mm for these rings.":
        "文件名指明了 {standard}。如果这张图拍的是它，那么用当前几何时它的环偏离标样的标准线 {offset} %（{count} 个环，各自与这个偏离相差都在 {spread} % 以内），这个几何就不是在这张图上做的：它的距离 {distance} mm，对这些环来说应约为 {matching} mm。",
    "Calibrate on this image: Calibrate… in Analyze's Geometry step (or Tools ▸ Geometry Calibration), then run again. Keep the other geometry only if this image is not the standard its name says: a sample of the same material, such as nanoparticles or a film, can lie off the standard's lines.":
        "在这张图上标定：分析页几何步骤里的“标定…”（或“工具 ▸ 几何标定”），然后再运行一次。只有这张图不是文件名所说的标样时，才保留另一个几何：同种材料的样品（例如纳米颗粒或薄膜）可能偏离标样的标准线。",
    "fewer than {count} fitted rings pair with the lines of {standard} at one common factor: the geometry is not checked against it":
        "能在同一个公共比例下与 {standard} 的标准线配对的拟合环少于 {count} 个：当前几何没有用它核对",
    "Calibration standard against the geometry":
        "标样与几何的核对",
    "a calibration standard whose rings miss its lines with the geometry in use":
        "用当前几何时，环偏离标准线的标定标样",
}

__all__ = ["ASSISTANT_ZH"]
