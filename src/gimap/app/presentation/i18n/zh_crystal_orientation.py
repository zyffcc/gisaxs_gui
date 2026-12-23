"""Analyze's phase-aware crystal orientation fit."""

CRYSTAL_ORIENTATION_ZH = {
    "share not determined (below 3σ): the {plane} orientation and its total share are determined, not the split "
    "between the two widths": "比例未确定（低于 3σ）：{plane} 取向及其总比例已确定，两个宽度之间的分配未确定",
    "This ring: q {low}–{high} Å⁻¹, the I(χ) band set on I(q)": "此环：q {low}–{high} Å⁻¹，即在 I(q) 上设定的 I(χ) 带",
    "This ring: q {low}–{high} Å⁻¹, automatic (±max(0.75 FWHM, 2 bins) about the fitted peak)":
        "此环：q {low}–{high} Å⁻¹，自动（拟合峰两侧各 max(0.75 FWHM, 2 个分箱)）",
    "The oriented share depends on this window through the background under the ring.":
        "取向部分的比例通过环下的背景依赖于这个窗口。",
    "Crystal orientation (from phase)": "晶体取向（依据物相）",
    "Fit Crystal Orientation": "拟合晶体取向",
    "Show ring": "显示衍射环",
    "Fit the assigned rings of each phase together, using each ring’s local background.":
        "各物相的已指认衍射环联合拟合，每个环使用其局部背景。",
    "Export the displayed ring as CSV and the phase fits as JSON": "将所示衍射环导出为 CSV，各物相的拟合结果导出为 JSON",
    "Fitting crystal orientations …": "正在拟合晶体取向…",
    "No assigned rings could be fitted.": "没有可拟合的已指认衍射环。",
    "Orientation determined": "已确定取向",
    "Orientation not determined": "未能确定取向",
    "Mosaic FWHM {width}° · oriented {oriented}% · isotropic {isotropic}%":
        "镶嵌展宽（半高宽）{width}° · 取向晶粒 {oriented}% · 各向同性晶粒 {isotropic}%",
    "Runner-up {axes} · ΔBIC {delta}": "次优轴 {axes} · ΔBIC {delta}",
    "The frame was analysed again: press Fit Pole Figure for its pole figure.": "图像已重新分析：请按“拟合极图”得到它的极图。",
    "Runner-up {axes} with one mosaic width · ΔBIC {delta}": "次优模型：同一轴 {axes}，只有一个镶嵌宽度 · ΔBIC {delta}",
    "Runner-up {axes} with two mosaic widths · ΔBIC {delta}": "次优模型：同一轴 {axes}，有两个镶嵌宽度 · ΔBIC {delta}",
    "This fit: joint χ²red {joint} · ring χ²red {ring}": "本次拟合：联合拟合约化 χ² {joint} · 此环约化 χ² {ring}",
    "Crystal Hermans f {crystal} (of {plane}) · measured ring f {ring} (of this ring's own poles, from the bins "
    "fitted, up to |χ| = {chi}°)":
        "晶体 Hermans 因子 f {crystal}（{plane} 的）· 此环实测 f {ring}（此环自身极点的，来自参与拟合的分档，到 |χ| = {chi}°）",
    "Crystal Hermans f not determined (the orientation is not) · measured ring f {ring} (of this ring's own poles, "
    "without a model, from the bins fitted, up to |χ| = {chi}°)":
        "晶体 Hermans 因子 f 未确定（取向未确定）· 此环实测 f {ring}（此环自身极点的，不依赖模型，来自参与拟合的分档，到 |χ| = {chi}°）",
    "Crystal Hermans f {crystal} (of {plane}) · measured ring f {ring} (of this ring's own poles)":
        "晶体 Hermans 因子 f {crystal}（{plane} 的）· 此环实测 f {ring}（此环自身极点的）",
    "Crystal Hermans f not determined (the orientation is not) · measured ring f {ring} (of this ring's own poles, "
    "without a model)":
        "晶体 Hermans 因子 f 未确定（取向未确定）· 此环实测 f {ring}（此环自身极点的，不依赖模型）",
    "Joint fit": "联合拟合",
    "Isotropic": "各向同性",
    "Shares of the oriented population {shares}": "取向晶粒中各纤维轴所占比例 {shares}",
    "Free reflection weights": "自由拟合的反射权重",
    "This ring holds {hkls}: reflections at nearly the same q, one peak in I(q). Their shares (the % in the legend) "
    "come from where their poles lie in χ; 0 % means N(χ) does not need that reflection.":
        "这个环包含 {hkls}：q 几乎相同的几个反射，在 I(q) 中是一个峰。它们的份额（图例中的 %）来自它们的极点在 χ 上的位置；"
        "0 % 表示描述 N(χ) 不需要这个反射。",
    "This ring holds {hkls}: reflections at nearly the same q, one peak in I(q). Their shares (the % in the legend) "
    "follow from their structure factors and multiplicities.":
        "这个环包含 {hkls}：q 几乎相同的几个反射，在 I(q) 中是一个峰。它们的份额（图例中的 %）由结构因子和多重度决定。",
    "Kinematic reflection weights": "运动学反射权重",
    "No usable ring assigned to this phase.": "该物相没有可用的已指认衍射环。",
    "Use a distinct name for each visible phase.": "请为每个显示的物相使用不同的名称。",
    "The radial curve is unavailable.": "没有可用的径向曲线。",
    "no assigned rings": "没有已指认的衍射环",
    "no assigned ring has a usable profile and a reflection in its extraction window":
        "没有已指认的衍射环同时具有可用剖面和提取窗口内的反射",
    "the isotropic model has the lowest BIC": "各向同性模型的 BIC 最小",
    "joint or ring reduced χ² exceeds 5": "联合拟合或单环的约化 χ² 大于 5",
    # The next step under an undetermined crystal orientation (assistant/application/pipeline_phases.py)
    "Open Phases ▸ Pole Figure, choose Crystal orientation (from phase) and look at the ring with the largest reduced "
    "χ²: a reflection of another phase in its window or a background that changes with χ is not in the model.":
        "打开“物相 ▸ 极图”，选择“晶体取向（依据物相）”，查看约化 χ² 最大的那个环：窗口里另一物相的反射，"
        "或随 χ 变化的背景，都不在模型里。",
    "The rings are described as well without an oriented population: within these data the phase may be randomly "
    "oriented. Phases ▸ Pole Figure ▸ Crystal orientation (from phase) shows the fit.":
        "不加取向群体也能同样好地描述这些环：在这些数据的精度内，该物相可能是无规取向。"
        "“物相 ▸ 极图 ▸ 晶体取向（依据物相）”中可以看到拟合。",
    "Two orientations describe the rings about equally well. Phases ▸ Pole Figure ▸ Crystal orientation (from phase) "
    "shows both; a ring of this phase at another q can tell them apart.":
        "两种取向对这些环的描述差不多好。“物相 ▸ 极图 ▸ 晶体取向（依据物相）”中两者都能看到；"
        "该物相在另一个 q 处的环可以区分它们。",
    "Inspect the assigned rings in Phases ▸ Pole Figure.": "请在“物相 ▸ 极图”中检查已指认的衍射环。",
    "Inspect the phases and ring assignments.": "请检查物相和衍射环的指认。",
    "the competing orientation is within 6 BIC units or unavailable": "次优模型与最优模型的 BIC 差小于 6，或没有可比较的模型",
    "fit parameters are not identifiable": "无法由数据独立确定各拟合参数",
    "the width or isotropic limit is at a bound": "展宽达到边界或模型达到各向同性极限",
    "Fitting crystal orientation": "正在拟合晶体取向",
    "Crystal orientation of {phase} not determined: {reasons}": "{phase} 的晶体取向未确定：{reasons}",
    "Holds with Fit up to χ {chis}°: the same planes, determined.":
        "拟合到 χ = {chis}° 时仍成立：晶面相同，取向已确定。",
    "With Fit up to χ {chi}° {what}: the planes and widths below rest on where the cut is made.":
        "拟合到 χ = {chi}° 时{what}：下面的晶面和展宽取决于截止角设在哪里。",
    "Determined only at this Fit up to χ, not with the cutoff 5° lower or higher.":
        "只在这个“拟合到 χ”下确定，截止角低 5° 或高 5° 时不成立。",
    "the orientation is not determined":
        "取向未能确定",
    "the planes are {axes}":
        "晶面为 {axes}",
    "each population's own plane":
        "各组分各自的晶面",
}
