"""Chinese of Analyze's Phases window: reflection overlay, ring assignment and pole figure (``bindings/indexing.py``,
``indexing_panel.py``, ``indexing_texts.py``, ``views/indexing_view.py``)."""

INDEXING_ZH = {
    # the toolbar button and the window
    "Phases": "物相",
    "Overlay the reflections of known phases (a unit cell or a CIF) on the q map, the detector and I(q); assign the "
    "rings; fit the pole figure of a ring":
        "把已知物相（晶胞或 CIF）的衍射点叠加到 q 图、探测器图像和 I(q) 上；指认衍射环；拟合一个环的极图",
    "Phases and Indexing": "物相与指标化",
    "Reflections": "衍射点",
    "Pole Figure": "极图",
    "Add from CIF…": "从 CIF 添加…",
    "Read the cell, the symmetry operations and the atom sites of a CIF": "读取 CIF 中的晶胞、对称操作和原子位置",
    "Add Cell": "添加晶胞",
    "A phase from a unit cell typed in, with its lattice centring": "由输入的晶胞和点阵心型建立物相",
    "Show": "显示",
    "Cell (Å, °)": "晶胞（Å，°）",
    "Symmetry": "对称性",
    "Selected Phase": "所选物相",
    "Centring": "心型",
    "Lattice centring of a cell typed in (the reflections it extinguishes)": "输入晶胞的点阵心型（决定哪些衍射消光）",
    "System": "晶系",
    "The values this crystal system ties or fixes follow the ones typed (greyed)": "该晶系约束或固定的值随输入的值变化（灰色显示）",
    "Cubic (a = b = c, all 90°)": "立方（a = b = c，均为 90°）",
    "Tetragonal (a = b, all 90°)": "四方（a = b，均为 90°）",
    "Hexagonal (a = b, γ = 120°)": "六方（a = b，γ = 120°）",
    "Rhombohedral (a = b = c, α = β = γ)": "菱方（a = b = c，α = β = γ）",
    "Orthorhombic (all 90°)": "正交（均为 90°）",
    "Monoclinic (α = γ = 90°)": "单斜（α = γ = 90°）",
    "Triclinic (all free)": "三斜（全部自由）",
    "From the space group {group}: its symmetry operations give the extinctions": "来自空间群 {group}：消光由它的对称操作决定",
    "From the CIF's symmetry operations, which give the extinctions": "来自 CIF 的对称操作，消光由它们决定",
    "No symmetry operations: every hkl is listed": "没有对称操作：列出每个 hkl",
    "How the crystallites lie: at random, or at random about the surface normal with a plane parallel to the "
    "substrate or an axis along the normal (a fibre texture)":
        "晶粒的取向：完全随机；或绕表面法线随机，某晶面平行于衬底、或某晶轴沿法线（纤维织构）",
    "Powder (random orientation)": "粉末（随机取向）",
    "Plane (hkl) parallel to the substrate": "晶面 (hkl) 平行于衬底",
    "Axis [uvw] along the surface normal": "晶轴 [uvw] 沿表面法线",
    "Overlay": "叠加",
    "Reflections up to this |q|": "列出 |q| 不超过此值的衍射",
    "q max": "q 上限",
    "Shift the fibre spots for refraction in the film": "按薄膜中的折射移动纤维织构衍射点",
    "Place each spot where refraction puts it (transmitted channel), from αi and the film's αc; with Analyze's "
    "refraction correction on, the q map already shows the true qz of that channel":
        "由 αi 和薄膜的 αc 把每个衍射点放到折射后的位置（透射通道）；Analyze 已开启折射校正时，q 图显示的就是该通道的真实 qz",
    "Analyze's αc": "Analyze 的 αc",
    "Critical angle of the film; at 0 the one of Analyze's refraction correction": "薄膜的临界角；为 0 时用 Analyze 折射校正中的值",
    "Also the reflected channel (DWBA)": "同时显示反射通道（DWBA）",
    "The spot of the wave reflected by the substrate first, k_z,f = q_z + k_z,i, drawn hollow":
        "先经衬底反射的波产生的衍射点，k_z,f = q_z + k_z,i，以空心符号显示",
    "hkl labels": "hkl 标注",
    "αc of the film": "薄膜的 αc",
    "Fibre spots (q∥, qz ≥ 0) or powder rings of every phase shown; m: reflections at the position; |F|²: their "
    "mean; I: m·|F|² relative to the strongest of the phase.":
        "每个显示物相的纤维织构衍射点（q∥，qz ≥ 0）或粉末衍射环；m：落在该位置的衍射数；|F|²：其平均值；"
        "I：m·|F|²，以该物相最强者为 100。",
    "Pole Figure of This Ring": "这个环的极图",
    "Move the I(χ) ring onto the selected reflection and fit its pole figure, with χ0 of the reflection":
        "把 I(χ) 的环移到所选衍射上，并以该衍射的 χ0 拟合极图",
    "Direction": "方向",
    "Fit up to χ": "拟合到 χ",
    "The baseline of a Gaussian or pseudo-Voigt line fitted to I(q) at the ring: straight, or curved where that fits better":
        "在环处对 I(q) 拟合高斯或赝 Voigt 线形得到的基线：直线；曲线拟合得更好时用二次曲线",
    "Fit Pole Figure": "拟合极图",
    "The pole figure as CSV and the indexing record (.json) beside it": "极图写为 CSV，旁边写指标化记录（.json）",
    "Gaussian + isotropic": "高斯 + 各向同性",
    "Maier–Saupe + isotropic": "Maier–Saupe + 各向同性",
    "Along the normal (χ0 = 0°)": "沿法线（χ0 = 0°）",
    "In the plane (χ0 = 90°)": "在面内（χ0 = 90°）",
    "Set χ0": "指定 χ0",
    "Fitted direction": "拟合方向",
    "Direction from the strongest measured bins (χ ≈ {chi}°): along the normal, χ0 = 0°.":
        "方向按实测最强的分箱（χ ≈ {chi}°）选定：沿法线，χ0 = 0°。",
    "Direction from the strongest measured bins (χ ≈ {chi}°): in the plane, χ0 = 90°.":
        "方向按实测最强的分箱（χ ≈ {chi}°）选定：在面内，χ0 = 90°。",
    "Direction from the strongest measured bins (χ ≈ {chi}°, between 20° and 70°): fitted.":
        "方向按实测最强的分箱（χ ≈ {chi}°，在 20° 与 70° 之间）选定：拟合方向。",
    "The strongest measured bins lie at χ ≈ {chi}°, away from the direction set ({set}°): choose Direction ▸ Fitted direction and fit again.":
        "实测最强的分箱在 χ ≈ {chi}°，偏离设定的方向（{set}°）：选择 方向 › 拟合方向 后重新拟合。",
    "N(χ) ∝ crystallites per degree": "N(χ) ∝ 每度的晶粒数",
    "not fitted": "未拟合",
    # messages of the window
    "Add Phase from CIF": "从 CIF 添加物相",
    "CIF files (*.cif);;All files (*)": "CIF 文件 (*.cif);;所有文件 (*)",
    "Could not read the CIF: {error}": "无法读取 CIF：{error}",
    "Read {name} from {file}.": "已从 {file} 读取 {name}。",
    "Phase {n}": "物相 {n}",
    "The orientation needs indices other than 0 0 0.": "取向需要不全为 0 的指数。",
    "The overlay needs a GIWAXS frame with a geometry.": "叠加需要一帧有几何的 GIWAXS 图像。",
    "Select a reflection in the table first.": "请先在表中选择一个衍射。",
    "Fitting the pole figure …": "正在拟合极图 …",
    "Fit a pole figure first.": "请先拟合极图。",
    "Export Pole Figure": "导出极图",
    "CSV files (*.csv)": "CSV 文件 (*.csv)",
    "Wrote {name} and its record": "已写入 {name} 及其记录",
    "Wrote {files}.": "已写入 {files}。",
    "Phases: {error}": "物相：{error}",
    "reflected channel": "反射通道",
    # composed sentences (indexing_texts.py)
    "({h} {k} {l}) parallel to the substrate": "({h} {k} {l}) 平行于衬底",
    "[{h} {k} {l}] along the surface normal": "[{h} {k} {l}] 沿表面法线",
    "powder (random orientation)": "粉末（随机取向）",
    "{group}{count} operations from the CIF": "{group}CIF 中的 {count} 个对称操作",
    "lattice centring {centring}": "点阵心型 {centring}",
    "{atoms} atom sites: |F|² from the atoms": "{atoms} 个原子位置：|F|² 由原子计算",
    "no atoms: every allowed reflection has intensity 1": "没有原子：每个允许的衍射强度都取 1",
    "No ring of I(χ): open a GIWAXS frame and drag the purple band over I(q) onto a ring.":
        "没有 I(χ) 的环：打开一帧 GIWAXS 图像，把 I(q) 上的紫色带拖到一个环上。",
    "Pole figure, q = {low}–{high} Å⁻¹": "极图，q = {low}–{high} Å⁻¹",
    "Ring of I(χ): q = {low}–{high} Å⁻¹ (drag the purple band over I(q), or choose a reflection).":
        "I(χ) 的环：q = {low}–{high} Å⁻¹（拖动 I(q) 上的紫色带，或选择一个衍射）。",
    "{model}: oriented fraction {fraction}, FWHM {fwhm}, direction χ0 = {chi0}":
        "{model}：取向分数 {fraction}，半高宽 {fwhm}，方向 χ0 = {chi0}",
    "{value}° (set)": "{value}°（设定）",
    "Hermans f = {f} (fitted distribution, missing wedge filled; oriented part {f_oriented}); from the measured bins "
    "{f_measured}": "Hermans f = {f}（拟合的分布，缺失楔由模型补全；取向部分 {f_oriented}）；只用测到的分档为 {f_measured}",
    "2D order 2<cos²χ> − 1 = {order}; χ²_red = {chi2} over {points} bins up to χ = {chi_max}°; weighted coverage "
    "{coverage}": "二维取向参数 2<cos²χ> − 1 = {order}；χ²_red = {chi2}，共 {points} 个分档，到 χ = {chi_max}°；加权覆盖 {coverage}",
    "local linear background of a Gaussian fit to I(q)": "I(q) 高斯拟合的局部线性背景",
    "local linear background of a pseudo-Voigt fit to I(q)": "I(q) 赝 Voigt 拟合的局部线性背景",
    "mean of I(q) beside the window": "窗口两侧 I(q) 的平均值",
    "mean over the window of a straight line fitted to I(q) beside the window": "窗口两侧 I(q) 拟合的直线在窗口内的平均值",
    "mean over the window of a parabola fitted to I(q) beside the window": "窗口两侧 I(q) 拟合的抛物线在窗口内的平均值",
    "local quadratic background of a Gaussian fit to I(q)": "I(q) 高斯拟合的局部二次背景",
    "local quadratic background of a pseudo-Voigt fit to I(q)": "I(q) 赝 Voigt 拟合的局部二次背景",
    "local background of a Gaussian fit to I(q): the broad peak under the ring and a straight line": "I(q) 高斯拟合的局部背景：环下的宽峰加一条直线",
    "local background of a pseudo-Voigt fit to I(q): the broad peak under the ring and a straight line": "I(q) 赝 Voigt 拟合的局部背景：环下的宽峰加一条直线",
    # -- Add Common Phase: the phase library ------------------------------------------------------------------------
    "Add Common Phase": "添加常见物相",
    "Substrates, electrodes and perovskites often seen in thin films: a published room-temperature structure each "
    "(Crystallography Open Database), its reference in the tooltip of the phase":
        "薄膜中常见的衬底、电极和钙钛矿：每个都是已发表的室温结构（晶体学开放数据库，COD），文献见各物相的提示",
    "Substrates and electrodes": "衬底和电极",
    "Perovskites and precursors": "钙钛矿及其前驱体",
    "TiO₂ (anatase)": "TiO₂（锐钛矿）",
    "ZnO (wurtzite)": "ZnO（纤锌矿）",
    "MAPbI₃ (tetragonal)": "MAPbI₃（四方相）",
    "α-FAPbI₃ (cubic)": "α-FAPbI₃（立方相）",
    "δ-FAPbI₃ (hexagonal)": "δ-FAPbI₃（六方相）",
    "CsPbBr₃ (orthorhombic)": "CsPbBr₃（正交相）",
    "Added {name}: {reference}.": "已添加 {name}：{reference}。",
    "Structure: {reference}": "结构：{reference}",
    "GIMaP's library has no phase {key}.": "GIMaP 的物相库中没有 {key}。",
    # A project keeps the phases (bindings/project.py)
    "The CIF of the phase {name} is no longer there: {path}": "物相 {name} 的 CIF 已不在原处：{path}",
    "The CIF of the phase {name} ({file}) changed since the project was saved: its cell is read again":
        "物相 {name} 的 CIF（{file}）在保存项目后有改动：已重新读取其晶胞",
    "The phase {name} of the project could not be read: {reason}": "无法读取项目中的物相 {name}：{reason}",
    # -- Rank Phases… ------------------------------------------------------------------------------------------------
    "Rank Phases…": "相排序…",
    "Which phase explains the peaks of this frame? Ranks the CIFs of a folder and the common phases against the "
    "peaks of I(q)":
        "哪个物相能解释这一帧的峰？把一个文件夹中的 CIF 和常见物相与 I(q) 的峰比对并排序",
    "Rank Phases": "相排序",
    "Ranks phases by how well their powder rings explain the peaks of this frame's I(q): the share of the peak area "
    "at a ring of the phase, times the share of the phase's strong rings seen. A pointer to the phases to check (Unit "
    "Cell, pole figures), not an identification: texture, strain or a wrong geometry change which rings are seen and "
    "where.":
        "按各物相的粉末衍射环对这一帧 I(q) 中峰的解释程度排序：落在该相某个环上的峰面积所占份额，乘以该相强环中被看到的份额。"
        "这只提示该检查哪些物相（晶胞、极图），不是物相鉴定：织构、应变或几何错误都会改变看到哪些环以及环的位置。",
    "A folder of CIF files (its subfolders too)": "存放 CIF 文件的文件夹（包括子文件夹）",
    "Choose Folder…": "选择文件夹…",
    "Every .cif in the folder and its subfolders is read and ranked": "读入文件夹及其子文件夹中的每个 .cif 并排序",
    "Include the common phases": "包括常见物相",
    "The twelve phases of Add Common Phase: substrates, electrodes and perovskites":
        "添加常见物相中的十二个物相：衬底、电极和钙钛矿",
    "Only the peaks the listed phases leave unexplained": "只用已列出物相解释不了的峰",
    "Rank against the peaks that no reflection of the phases already shown explains: which phase is missing":
        "只与已显示物相的任何反射都解释不了的峰比对：找出缺了哪个物相",
    "Explains": "解释",
    "Its strong rings": "其强环",
    "By chance": "偶然吻合",
    "Explains: the measured peaks within the assignment tolerance of a ring of the phase, and their share of the peak "
    "area. Its strong rings: the share of the phase's powder intensity in the measured q range that lies at a measured "
    "peak, then strong rings with no peak. By chance: the peaks rings as dense as the phase's explain at random, and "
    "the probability of explaining as many (p, and among all the phases ranked). Δd/d: the median spacing difference "
    "of the explained peaks (strain, or a distance error).":
        "解释：落在该相某个环的指认容差内的实测峰，以及它们占峰面积的份额。其强环：该相在实测 q 范围内的粉末强度中落在实测峰上的"
        "份额，以及没有对应峰的强环。偶然吻合：与该相同样密的随机环能解释的峰数，以及随机解释同样多峰的概率（p，以及在所有参与"
        "排序的物相中的概率）。Δd/d：被解释峰的"
        "面间距差的中位数（应变或距离误差）。",
    "Add Selected": "添加所选",
    "Add the selected phases to the list of phases, as Add from CIF does": "像从 CIF 添加一样，把所选物相加入物相列表",
    "Open a GIWAXS frame first: the phases are ranked against the peaks of its I(q).":
        "请先打开一帧 GIWAXS：物相是与它的 I(q) 中的峰比对排序的。",
    "Choose a folder of CIF files, or include the common phases.": "请选择存放 CIF 文件的文件夹，或包括常见物相。",
    "Ranking: {done} of {total} phases read …": "正在排序：已读入 {total} 个物相中的 {done} 个 …",
    "Stopped.": "已停止。",
    "{n} phases ranked against {k} peaks of I(q), {low}–{high} Å⁻¹: those fitted among its {cap} most prominent "
    "maxima, more than the peak table of Results fits by default.":
        "已将 {n} 个物相与 I(q) 中的 {k} 个峰（{low}–{high} Å⁻¹）比对排序：这些峰拟合自 I(q) 最显著的 {cap} 个极大值，"
        "比“结果”的峰位表默认拟合的多。",
    "{n} phases ranked against the {k} of {found} peaks of I(q) ({low}–{high} Å⁻¹) that {phases} leave unexplained.":
        "已将 {n} 个物相与 I(q)（{low}–{high} Å⁻¹）的 {found} 个峰中 {phases} 解释不了的 {k} 个峰比对排序。",
    "{n} of {total} peaks ({share} of their area)": "{total} 个峰中的 {n} 个（占这些峰面积的 {share}）",
    ("{text}: the share of the summed area of the peaks of I(q) that this phase's rings explain. It ranks the phases; "
     "it is not an amount of the phase (structure factors, multiplicities and texture differ between phases)."):
        "{text}：该物相的环所解释的 I(q) 峰的面积之和所占的比例。它用于给物相排序，不是该物相的含量（各物相的结构因子、多重度和织构不同）。",
    "{share} seen": "看到 {share}",
    "; not seen: {rings}": "；未看到：{rings}",
    "no ring in the q range": "q 范围内没有环",
    "could be chance: rings at random explain as many peaks with probability {p}":
        "可能是偶然吻合：随机的环以 {p} 的概率解释同样多的峰",
    "given {first}: explains {n} of the {left} peaks it leaves ({p})":
        "在 {first} 之外：解释它剩下的 {left} 个峰中的 {n} 个（{p}）",
    "given {first}: explains none of the {left} peaks it leaves": "在 {first} 之外：它剩下的 {left} 个峰一个也解释不了",
    "given {first}: explains {n} of the {left} peaks it leaves ({p}; {family} among the {trials} phases)":
        "在 {first} 之外：解释它剩下的 {left} 个峰中的 {n} 个（{p}；在 {trials} 个物相中为 {family}）",
    "alone it could be chance ({p}), but it explains {n} of the {left} peaks {first} leaves ({after}; {family} among "
    "the {trials} phases): add {first} and rank again to check":
        "单独看可能是偶然吻合（{p}），但它解释了 {first} 剩下的 {left} 个峰中的 {n} 个（{after}；在 {trials} 个物相中为 "
        "{family}）：添加 {first} 后再排序以确认",
    "alone it could be chance ({p}), but it explains {n} of the {left} peaks {first} leaves ({after}): "
    "add {first} and rank again to check":
        "单独看可能是偶然吻合（{p}），但它解释了 {first} 剩下的 {left} 个峰中的 {n} 个（{after}）：添加 {first} 后再排序以确认",
    "Looking for CIF files in the folder …": "正在文件夹中查找 CIF 文件 …",
    "{share} of its rings seen (no intensities)": "看到其环中的 {share}（没有强度）",
    " (+{n} more)": "（另有 {n} 个）",
    "≈ {n} (p = {p})": "≈ {n}（p = {p}）",
    "≈ {n} (p < 0.001)": "≈ {n}（p < 0.001）",
    "≈ {n} ({p}; {family} among the {trials} phases)": "≈ {n}（{p}；在 {trials} 个物相中为 {family}）",
    "could be chance: among the {trials} phases ranked, one explains as many peaks at random with probability "
    "{family} ({p} for this phase alone)":
        "可能是偶然吻合：在参与排序的 {trials} 个物相中，有一个随机解释同样多峰的概率为 {family}（单看这个物相 {p}）",
    "Already in the phases: {names}.": "已在物相中：{names}。",
    "Added {names} to the phases. Already in the phases: {already}.": "已将 {names} 加入物相。已在物相中：{already}。",
    "Saved {name} and its record.": "已保存 {name} 及其记录。",
    "Select phases in the table to see which peaks of I(q) they explain.": "在表中选择物相，可查看它们解释了 I(q) 的哪些峰。",
    "{name} explains q = {qs} Å⁻¹": "{name} 解释了 q = {qs} Å⁻¹",
    "{name} explains none of the peaks": "{name} 没有解释任何峰",
    "Not explained by the selected phases: q = {qs} Å⁻¹": "所选物相没有解释的峰：q = {qs} Å⁻¹",
    "The selected phases explain every peak ranked against.": "所选物相解释了参与比对的每一个峰。",
    "Save Phase Ranking": "保存相排序",
    "Save the ranking as a table, with a record of the peaks and of what was ranked beside it":
        "把排序保存为表格，旁边附上峰和排序对象的记录",
    "Only the first {kept} of {total} CIF files (by path) were read: choose a smaller folder to rank the rest.":
        "只读入了 {total} 个 CIF 文件中（按路径）的前 {kept} 个：请选择更小的文件夹来排序其余的文件。",
    "not ranked: the cell has no finite volume": "未排序：晶胞体积不是有限值",
    "common phase": "常见物相",
    "Added {names} to the phases.": "已将 {names} 加入物相。",
    "Folder of CIF Files": "存放 CIF 文件的文件夹",
    "No folder {folder}.": "没有文件夹 {folder}。",
    "No peak was found in I(q) of this frame: there is nothing to rank the phases against.":
        "这一帧的 I(q) 中没有找到峰：没有可用来给物相排序的峰。",
    "The listed phases explain every peak found in I(q).": "已列出的物相解释了 I(q) 中找到的每个峰。",
    "not read: {error}": "未读入：{error}",
    "not ranked: about {n} reflections up to {q} Å⁻¹ (a very large cell)": "未排序：到 {q} Å⁻¹ 约有 {n} 个反射（晶胞很大）",
    "positions only (no space group): every hkl counts, without intensities": "只有位置（没有空间群）：每个 hkl 都计入，没有强度",
}

__all__ = ["INDEXING_ZH"]
