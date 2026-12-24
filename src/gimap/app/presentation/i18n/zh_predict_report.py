"""Chinese strings for the Predict parameters diagnostics and exports."""

PREDICT_REPORT_ZH = {
    "Network-proposal effective sample size {ess}.": "网络候选样本的有效样本数为 {ess}。",
    "Values in Model with reported 68 % intervals. Least-squares errors are used where available — {values}.":
        "模型中的数值及其 68 % 区间。有最小二乘误差的参数按该误差计算区间：{values}。",
    "the posterior's sampling did not converge: the solutions are compared by χ² and their number of values "
    "(BIC), and the intervals use least-squares errors where available": "后验抽样未收敛：按 χ² 和参数个数（BIC）比较各解，有最小二乘误差的参数用该误差计算区间",
    "± half the width of the reported 68 % interval [{low}, {high}] from the network proposals.":
        "± 为网络候选样本给出的 68 % 区间 [{low}, {high}] 宽度的一半。",
    "Sampled central 68 % interval [{low}, {high}].": "抽样得到的中央 68 % 区间 [{low}, {high}]。",
    "The least-squares value is far from the middle of its 68 % interval [{low}, {high}]: + and − give the interval's "
    "two sides from it (half its width would read as an error the same on both sides).":
        "最小二乘值远离其 68 % 区间 [{low}, {high}] 的中点：+ 和 − 给出区间两侧到它的距离（只给区间宽度的一半，会被读成两侧相同的误差）。",
    "Export each solution's probability or BIC weight, χ²ᵣ, flags, least-squares values, posterior quantiles and fitted curves.":
        "导出各解的概率或 BIC 权重、χ²ᵣ、标记、最小二乘值、后验分位数和拟合曲线。",
    "Measured q_z for level-1 flags (nm⁻¹)": "用于第一级提示的实测 q_z（nm⁻¹）",
    "Measured q_z for level-1 flags must be within (0, 10] nm⁻¹.": "用于第一级提示的实测 q_z 须在 (0, 10] nm⁻¹ 内。",
    "Network-proposal log evidence {z} ± {error} (bootstrap Monte Carlo error).":
        "网络候选样本的对数证据 {z} ± {error}（自助法估计的蒙特卡罗误差）。",
    "± half the width of the 68 % posterior interval [{low}, {high}], extended to include the least-squares value.":
        "± 为 68 % 后验区间 [{low}, {high}] 宽度的一半，区间已扩展至包含最小二乘值。",
    "After Refine or Search, ± gives the least-squares error. For Predict parameters, "
    "± gives half the width of the reported 68 % interval, or + / − its two sides when the value is far from its "
    "middle.": "精修或搜索后，± 为最小二乘误差。预测参数后，± 为所报告的 68 % 区间宽度的一半；数值远离区间中点时，"
    "改用 + / − 给出区间两侧。",
    "{name} not determined ({value} {unit} here, {other} {unit} in a second search)":
        "{name} 未确定（此处 {value} {unit}，第二次搜索 {other} {unit}）",
    "{name} not determined ({value} {unit} here; the radius of these particles is not determined)":
        "{name} 未确定（此处 {value} {unit}；这些颗粒的半径未确定）",
    "{name} not determined ({value} {unit} here; σnn/D is at its upper limit: no neighbour order)":
        "{name} 未确定（此处 {value} {unit}；σnn/D 停在上限：看不出近邻有序）",
    "{name} not determined ({value} here; at a bound of its range)": "{name} 未确定（此处 {value}；处于其范围的边界）",
    "{name} not determined ({value} here; its 68 % interval spans most of its range)":
        "{name} 未确定（此处 {value}；其 68 % 区间几乎占满整个范围）",
    "Values in Model with their 68 % intervals, extended to include the least-squares value — {values}.":
        "模型中的数值及其 68 % 区间（区间已扩展至包含最小二乘值）：{values}。",
    "The particles in Model uses the families in radius order, with their paracrystals. "
    "For a choice of particles, the network proposes compositions. Evidence or BIC weights rank the fits.":
        "使用模型中的颗粒时，按半径顺序采用各颗粒类型及其次晶设置。若允许选择颗粒，网络提出候选组成，按证据或 BIC 权重排列拟合结果。",
    "The network proposes particles and sizes. Least squares refines the values. Evidence compares the solutions, "
    "with BIC weights if sampling fails. Refine afterwards to use the limits in Model.":
        "网络提出颗粒组成和尺寸，再用最小二乘精修数值。按证据比较各解；抽样失败时用 BIC 权重。之后可在模型的范围内精修。",
    "{name}: at this q_z·R its 68 % interval is probably too narrow (DWBA data): read it as approximate. On a bare "
    "substrate of known material, setting it in Model lets Predict use the four-term DWBA; compare the two χ²ᵣ, since a "
    "film or oxide under the particles that it leaves out makes that fit worse":
        "{name}：在此 q_z·R 处，它的 68 % 区间可能偏窄（DWBA 数据）：只当作近似值。颗粒直接位于已知材料的裸基底上时，"
        "在模型中设定基底可让预测参数使用四项 DWBA；请比较两次拟合的 χ²ᵣ：颗粒下方有未计入的薄膜或氧化层时，这样的拟合反而更差",
    "the refined value lies at the edge of the posterior: the model describes this curve only within the model "
    "error ({names}); report the interval, not the value alone":
        "精修值位于后验的边缘：模型只在模型误差之内描述这条曲线（{names}）；请报告区间，而不只报告这个值",
    "{name}: the second level does not describe this q_z·R; use the third level or the four-term DWBA":
        "{name}：第二级模型无法描述此 q_z·R，请使用第三级或四项 DWBA",
    "{name}: may stand for a sphere of this radius at high q_z·R": "{name}：在较高 q_z·R 处可能代表具有该半径的球",
    "interval coverage: {name}": "区间覆盖率：{name}",
    "level 2 fails: {name}": "第二级模型失效：{name}",
    "possible sphere: {name}": "可能是球：{name}",
    "Reflected beam present in the data": "数据中有反射束",
    "BIC weight": "BIC 权重",
    "BIC weight {weight} among the solutions compared.": "在所比较的解中，BIC 权重为 {weight}。",
    "posterior median": "后验中位数",
    "posterior\nmedian": "后验\n中位数",
    "least-squares\nvalue": "最小二乘值",
    "The refined value, the one Model uses. Report it with its 68 % interval (Fit details…).":
        "精修得到的值，也就是模型使用的值。报告时连同它的 68 % 区间（见“拟合详情…”）。",
    "Posterior median: the middle of the values that describe the curve about as well; hover over a value for its "
    "central 68 % interval. Far from the least-squares value, the curve pins the value down poorly: report the "
    "interval, not the value alone.":
        "后验中位数：同样能描述曲线的那些值的中间值；将鼠标悬停在数值上可查看中央 68 % 区间。与最小二乘值相差很大时，"
        "说明曲线对这个值约束很弱：请报告区间，而不只是一个数。",
    "least-squares value": "最小二乘值",
    "Posterior median [central 68 % interval]": "后验中位数 [中央 68 % 区间]",
    "Median of the probable values [central 68 % interval] — {values}.": "可能数值的中位数 [中央 68 % 区间]：{values}。",
    "Sampling details — how thoroughly the probable values were sampled (for a methods section):":
        "抽样细节——可能数值抽样得是否充分（供论文方法部分使用）：",
    "Composition BIC weight {weight}.": "组成的 BIC 权重为 {weight}。",
    "Composition log evidence {z} ± {error} (bootstrap Monte Carlo error).": "组成的对数证据 {z} ± {error}（自助法蒙特卡罗误差）。",
    "Mode log evidence {z} ± {error} (bootstrap Monte Carlo error).": "局部模式的对数证据 {z} ± {error}（自助法估计的蒙特卡罗误差）。",
    "Composition probability {p} (68 % Monte Carlo range {low}–{high}).": "组成概率 {p}（68 % 蒙特卡罗范围 {low}–{high}）。",
    "Effective sample size {ess}.": "有效样本数 {ess}。",
    "Posterior quantiles use tempered importance weights.": "后验分位数使用调温的重要性权重。",
    "Incomplete. BIC weights refer to the finished solutions.": "未完成。BIC 权重仅针对已完成的解。",
    "Stopped. {solutions} kept after sampling {finished} of {total} solutions. BIC weights refer to the finished solutions.":
        "已停止。已对 {total} 个解中的 {finished} 个抽样，保留 {solutions}。BIC 权重仅针对已完成的解。",
    "{model} (BIC weight {p}), {params} nm, χ²ᵣ = {chi}": "{model}（BIC 权重 {p}），{params} nm，χ²ᵣ = {chi}",
    "Each candidate has an evidence-based probability or a BIC weight. logRMSE and RMS/σ include the measurement noise.":
        "每个候选解给出由证据计算的概率或 BIC 权重。logRMSE 和 RMS/σ 包含测量噪声。",
    "{name}: not determined by the curve; a second search of the same model found a solution that fits about as "
    "well or better with other values": "{name}：曲线确定不了；对同一模型的第二次搜索找到一个拟合得差不多好或更好、数值不同的解",
    "Second search of the same model (seed {seed}): {solutions} solution(s); none with a BIC at most {limit} higher, or "
    "lower, places R or D elsewhere.":
        "同一模型的第二次搜索（种子 {seed}）：{solutions} 个解；BIC 至多高 {limit}（或更低）的解中，没有一个把 R 或 D 放在别处。",
    "Second search of the same model (seed {seed}): {solutions} solution(s); those with a BIC at most {limit} higher, "
    "or lower, place {names} elsewhere.":
        "同一模型的第二次搜索（种子 {seed}）：{solutions} 个解；BIC 至多高 {limit}（或更低）的解把 {names} 放在别处。",
}
