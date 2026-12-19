# GISAXS 处理手册

适用对象与底线同 [GIWAXS 手册](giwaxs-playbook.md)：测量值只来自工具；数据目录只读；不编参数；分清发现和假设。

## 基线

```bash
python tools/gimap_agent.py auto <图像> [<图像> ...] --notes "<用户笔记原文>" --out <文件夹>
```

GIMaP 应用几何后会自动识别 GISAXS（探测器没有超过 2θ = 20° 和 q = 1.5 Å⁻¹）；要强制时加 `--technique gisaxs`。
没有 αi 的透射帧（光束下方的散射和上方差不多强，或有完整的锐环）按透射 SAXS 处理；要强制时加 `--technique saxs`。
GUI 的 Run Automatic Analysis 做同样的事。基线按以下顺序进行。除了第 2 步，每一步都是一个可以单独调用的工具；
第 2 步的切线由 GISAXS 还原自动放在 Yoneda 带，要换位置用 `set_gisaxs_cuts`。

1. **几何**：顺序同 GIWAXS（`--calibration`、笔记里点名的文件、仪器配置、在附近搜索）。搜索采用的标定在
   Decisions 里有一行 “calibration found by the search”，写出它的完整路径和位置：先确认它属于这次测量。它不在帧所在的
   文件夹（或其子文件夹）里时，同一项也列在 Needs attention 里（退出码 2）；`.poni` 点名的探测器尺寸与帧不同时不采用
   （“the calibration does not match this frame”）；对称轴离标定中心超过 100 px 时不应用并提问。`--incidence-deg` 必须在
   (0°, 90°) 内，`--calibration` 的文件必须存在，否则以退出码 1 结束。CSV 的列名是 ASCII：`qy (A^-1), I, sigma`。
   αi 的名义值依次取自选项、笔记、Analyze 命令栏、图像头和所用的仪器配置。报告列出地平线、镜面峰、Yoneda 带各自的帧测值及误差。
   用 Yoneda 带定角需要知道带属于哪种材料；可用 `--yoneda-material Si` 等选项按当前波长计算 αc，或用 `--yoneda-critical-deg` 给出已知的 αc；多层样品须说明选用的膜层或衬底。
   帧测值与名义值相差超过帧测值的 3σ、且至少两个特征各自排除名义值时，用帧测值重新归约；只有一个特征时保留名义值，
   Needs attention 写出该特征（decision `uncorroborated`，退出码 2），先查实验记录再用 `--incidence-deg` 采用；在 3σ 内沿用名义值。
   GISAXS 中第二个特征通常是 Yoneda 带，需要 `--yoneda-material` 或 `--yoneda-critical-deg`。可用 `--keep-incidence` 保留已核实的名义值。
   没有名义值时采用可确定的帧测值（只依据一个特征时报告列为待核对的一点，退出码 2），两者都缺时才用 0°，并在 Needs attention 里提问（退出码 2）。有了实验记录再补
   `--incidence-deg` 后重跑。`.poni` 的探测器倾斜（`Rot1`、`Rot2`、`Rot3`）是几何的一部分：每个像素放在 pyFAI
   放的位置，q 是倾斜探测器的值。Decisions 里有一行 “detector tilt”，Geometry 一节写出倾斜角，数值在 `report.json`
   的 `geometry.tilt_deg` 和 `geometry.rotations_deg`；第 3 步对称轴移动光束中心时倾斜保留。几何标定不拟合倾斜，
   `.poni` 的 `orientation` 项不读。
   Decisions 还总有两行说明数值是什么：`q`（运动学值；折射主要移动 q_z，Yoneda 带的最多，量级为 k·sin αi，并给出这一帧的数）
   和 `uncertainties`（切线的 σ 只是统计误差，写出误差模型；R、h、D 的区间是给定这些 σ 的 Predict parameters 后验）。
2. **水平切线 I(qy)**：放在 Yoneda 带（αf ≈ αc 处的漫散射极大）。找不到 Yoneda 带时放在样品地平线上方，并提示检查 αi。
3. **光束中心列**：直射束通常被 beam stop 挡住，所以用 I(qy) 的左右对称性确定（`refine_beam_center_symmetry`）。
   先用当前切带的有效像素在探测器范围内粗定位，再精修 x。列强度取有效像素均值，与显示曲线一致；
   精修按离中心距离的倒数加权，平衡近中心和远端不同倍数的距离区间，让低 q 点保持影响力
   （近似对应 GISAXS 的对数 |qy| 分布）。候选中心使用同一组实测配对点，不跨缝隙插值，离中心不足 1 px 的点不参与。
   停止容差 0.0001 px 是数值容差，不是实验不确定度；y 保持原值。
   数据不足或对称轴有歧义时不应用结果，先检查切带和掩膜。
   偏离标定中心超过 20 px 时提示检查标定或样品对准。
4. **两半**（`choose_halves` → `set_halves`）：
   - 两半都可用且一致（中位 |ln(I₋/I₊)| ≤ 0.15，约 16 %）：取平均；平均区之外用较长的那一半。平均不跨另一半的缺口插值：
     另一半在附近没有测量点处用这一半原样，有缺口时报告写出平均了几个点、几个点只来自一半（`shared/signed_cut.py`）。
   - 一半被遮挡、有缝隙或太短：只用另一半。判据是覆盖 < 60 % 且比另一半低 10 个百分点以上，
     或者到达的 |qy| 不到另一半的 30 %。
   - 两半不一致：两半都保留（|qy| 上两种颜色），只拟合覆盖更好的那一半。

   理由都写进报告。
5. **特征长度 2π/q\***（`in_plane_spacing`；报告里的一节是 “Length scale 2π/q\*”，决策项是 `length scale`）：
   I(qy) 在 qy = 0 之外的极大（没有时用斜率变化，即 shoulder：双对数斜率在两段更陡的部分之间变平）给出 2π/q*。报告写成
   “a length scale, not necessarily the particle spacing; check it with a model fit”（决策 `length scale` 写出位置，理由只说一次它是什么）：
   形状因子的拐折或直射束拖尾也会形成 shoulder。中心峰的拐弯处斜率只会变陡，不算 shoulder；没有极大也没有斜率变化时报告
   “no side maximum or change of slope”，间距只能靠模型拟合（物理与方法 8.4）。
   转述时**不要**把它叫作间距。记录里的键仍是 `spacing`、`distance_nm`。
   锐峰位于有序结构的反射比值上时（嵌段共聚物、介孔薄膜），报告多一项决策 `ordered structure`（记录在
   `gisaxs.structure`：结构、比值、晶格长度 `a_A` ± `a_err_A`），并且**不拟合颗粒**（决策 `fit`：not run）。
   转述时说“与……一致”，并提醒沿 qy 的切线只含面内间距（竖立柱 1:√3:2；竖立层状和平躺柱都是 1:2:3）。
   用户确认是颗粒时，用 `--shape` 重跑即照常拟合。
6. **拟合**（`fit_horizontal_cut`，用 Fitting 的 Predict parameters，即 `create_curve_fit()`；两个角度都已知时单核中位约 70 秒，否则约 25 秒）：GIMaP 的网络给出组成
   和数值，每个解用最小二乘精修并按后验概率加权。没有给组成（`components`）时，网络在一种或两种球和竖直圆柱、带或不带次晶
   的组成中选；随机取向圆柱只在给定组成时才用。用户说出颗粒形状（SEM、TEM、制备过程）时用 `--shape sphere` 或
   `--shape upright-cylinder`（MCP 工具参数 `shape`）：只拟合一群这种形状的颗粒，带或不带次晶，Decisions 记 `particle shape`。
   用户的笔记写了形状也不要自己从笔记推断：问一句，再用 `--shape`。很宽的尺寸分布的一条切线常常能用好几种组成拟合（公开的 GALAXI 帧：
   网络自选时主颗粒群的 R 在 5–52 nm 之间，给出球后为 5.0 nm，误差约在 23 % 以内，文献值 5.75 nm）。已知波长、入射角和 Yoneda 带出射角，并且会话或元数据给出基底时，使用第四层的四项 DWBA。
   可用 `--substrate Si` 或在笔记中单独写一行 `基底 = Si`。基底未知、两个角度已知时，用切线真空 q_z 处的 Born 项，球另加出射反射路径、有效反射系数自由（第三层）；任一角未知时用有效界面（第一层，q_z = 0）。第 5 步的 2π/q* 不作起点。最多给出 5 个
   互不相同的解，最可能的在前：report.md 和 fit_solutions.csv 全部列出，而在 MCP 或 call 里直接调用 `fit_horizontal_cut`
   只返回前 3 个，外加 `chosen`。报告的解（`chosen`）就是最可能的那个，附 R、h、D 的 68 % 后验区间（决策
   `fit intervals`；区间不含几何和模型选择）。拟合决策给出组成的概率或 BIC 权重；同一组成有多个解时也给出所报告解的份额。
   另一种组成的概率或 BIC 权重 ≥ 0.2（`ASK_PROBABILITY`）时，Needs attention 里的 “model” 列出竞争的组成及其概率或权重。
   同一组成的另一个解在自身最优处的 BIC（含模型误差下限）比报告解至多高 6，或其权重至少为报告解的 e⁻³ ≈ 0.05 且 BIC 至多高 10 时，
   逐群比较 R、h、D（ΔBIC ≤ 6 不是强证据，Kass & Raftery；有效后验样本少时，拟合得一样好的峰也可能只分到很小的份额）。若两解每个数值的 68 % 区间都相互重叠，拟合决策便记录重叠；
   若某个数值的区间不重叠或缺少区间，Needs attention 里的 “values” 会列出对应参数。“model”、“values” 和 `cyl_sphere` 的那条
   “fit” 在没有给形状时带 `option: particle_shape`（命令行 `--shape`）：先问用户形状；用户不知道时，分别从这些解出发在 Fitting 中精修，再比较结果。
   结果步骤那一行在这样的半径旁写 “not determined: other fits of this model give 6.51, 29.7 nm”。
   停在范围边界上的非线性参数列在每个解的 `at_bounds` 里（表里写 “D at its upper bound”），它们不由
   曲线确定；报告的解中颗粒群有这样的值时 Needs attention 里有一条 “fit”（σR/R 在上界时提示在 Fitting 里用对数正态尺寸分布），
   背景、光束尾项、分辨率和漫散射项的这类值只记在 Decisions 的 `fit caveat` 里。振幅、背景 BG 和直射束拖尾振幅 A 按非负最小二乘求解，
   不算边界：等于 0 时 Decisions 有一条 `fit caveat`（“Background at 0, the non-negativity limit”；Tail A = 0 时 Tail w、Tail ν
   不影响曲线）。报告的解已收敛但 χ²ᵣ > 10（与 Fitting 序列 “拟合差” 的 χ²ᵣ 限值相同）时 Needs attention 里有一条 “fit”：
   试过的组成都描述不了这条切线，R、D 不是测量值（粉末或标样的布拉格环会这样）。切线在 Yoneda 带上且知道 αi 时，切线的
   q_z = k(sin αi + sin αf)、k(sin αi − sin αf)（`q_z_minus_inv_nm`）及角度、波长记在 `gisaxs.fit.cut_qz`；未知时该项为 `null`。`gisaxs.fit.substrate_level` 和 Decisions 均写明拟合层级。
   NeXus 文件中的基底材料不受支持或薄膜参数不完整时，`gisaxs.fit.substrate_metadata_warning` 和 Decisions 写明原因，采用与已知角度对应的层级。
   当前条目下 `sample/substrate/top_layer` 需给出 `delta`、`beta`，以及 `thickness_nm` 或带长度单位的 `thickness`（用户手册 5.5 节）。
   在第三层，球或随机取向圆柱的 q_z·R > 1.7 时，`qzR_cov` 提示区间可能低估不确定度（Decisions 的 `fit caveat`）。
   网络自选组成时结果页把这个 R 写成 not determined，Needs attention 另有一项 **values** 请用户给出形状（退出码 2）；给了形状时写出两位有效数字的 R 和 “within about 23 %”，
   拟合自己的 68 % 区间更宽时改写这个区间（“68 % interval 3.0–10.4 nm”）
   （Si 上的 DWBA 模拟、给定真实组成时 10 个中有 9 个在 23 % 以内，物理与方法 8.5 节）。转述时照这样说误差，不要用 68 % 区间。
   自动分析的第三、第四层中，拟合得到的竖直圆柱在 q₊R > 2 时还会标记 `cyl_sphere`，即使没有高度，也要考虑半径相近的球：
   在 200 条 Si 上的 DWBA 模拟切线中，带这个标记的报告只有约四分之一形状对（物理与方法 8.5 节）。转述 R 时要说明这些标记。
   重现旧报告（只用 q_z 的第二层记录）时按记录的层级拟合；第二层在 q_z·R > 1.2 给出 `qzR_cov`，> 2 给出 `qzR_fail`。
   第四层按裸界面的菲涅耳系数或分层基底的 Parratt 系数计算反射项，不产生 Born 近似标记。
   网络只凭曲线选组成，所以要用用户知道的形状（`--shape`）重跑，或在 Fitting 里确认（手册第 13 章）。`--no-fit` 只准备切线，不拟合。

输出：`report.md/json`、`horizontal.csv`、`vertical.csv`、`fit_curve.csv`（q、I、σ、I_fit：报告的那个解）、`fit_solutions.csv`
（每个解的每个组分一行：概率；R、h、D 单位 nm；sigma_R、sigma_h、sigma_D 是相对宽度 σ/值，没有单位；R、h、D 的 68 %
区间；`at_bounds` 写 `D:upper` 这样处于边界的数值，`chosen` 标出报告的解）和 `qmap.png`。
拟合一步约 15 秒。

## 该怀疑的地方

| 看什么 | 为什么 | 怎么做 |
|---|---|---|
| 模型的选择 | 解按权重排序，表里的 χ²ᵣ 与 Fitting 一样，用拟合点上 σ 归一化残差的平方和除以自由度。Needs attention 里的 “model” 表示另一种组成的概率或 BIC 权重 ≥ 0.2。即使一个模型占了几乎全部概率，也要留意形状混淆：公开的 GALAXI 银球帧在第二层拟合中给出一群球和一群竖直圆柱（见下） | 用户给了材料或形状就按它选：在 Fitting 里用 Predict parameters 的 *The particles in Model* 拟合那个模型，再精修并比较拟合曲线和残差。D 与 2π/q* 接近不是证据 |
| 停在范围边界上的数值 | `at_bounds` 里的数值由边界而不是数据决定 | 转述报告的 `chosen` 解；它处于边界时要说出来，不要引用边界上的值 |
| 报告的解没有粒子间关联 | D ≥ 250 nm 说明该解在 q 范围内没有粒子间关联（Decisions 的 `fit caveat`） | 不要把这样的 D 当成测得的距离 |
| 切线位置 | Yoneda 带之外的切线会混进别的散射 | `get_curve vertical` 看 Yoneda 带和镜面峰的位置是否与 αi、λ 一致；`set_gisaxs_cuts` 换位置 |
| 两半的决定 | 遮挡、吸收体或真实的面内各向异性都会让两半不同 | 读报告里的理由；必要时在 Fitting 里分别拟合两半 |
| 垂直切线 I(qz) | 已导出（`vertical.csv`），但没有分析（膜厚、Kiessig 条纹、Yoneda 带与 αc 是否吻合） | 问题需要时自己分析，并写出依据 |
| 不同 qz 的切线 | shoulder 位置随 qz 移动 → 更像球的形状因子；不随 qz 变 → 面内结构（干涉，或竖直圆柱的横向形状因子），仍不等于间距 | 在 Yoneda 带和镜面峰之间再切一条比较；间距要由模型拟合判断 |
| 对称轴偏移大 | 标定或样品对准可能有问题 | 对比标定中心和对称轴，说明差多少 |
| 序列 | 原位实验看变化；默认只分析终态（最后五分之一的帧求和，至多 10 帧；不到 10 帧只取最后一帧） | GUI 的 Series 热图（帧 × qy，每帧用同一条切线）和 Compare；命令行用 `--frame 1 --sum K`（K 同终态的求和帧数）对比首末帧；一帧一个文件的序列加 `--series` |

## 公开参考数据

`tests/data/external/gisaxs_galaxi/`（BornAgain 的 GALAXI 示例）：模型是银球，R = 5.75 nm（对数正态分布，σ 0.4），
径向类晶间距 53.6 nm（见 `tests/data/external/README.md`）。

```bash
python tools/gimap_agent.py auto tests/data/external/gisaxs_galaxi/galaxi_data.tif \
    --calibration tests/data/external/gisaxs_galaxi/galaxi_bornagain.poni --incidence-deg 0.463 --out <文件夹>
```

用上述命令得到的第三层结果：

- Yoneda 带在第 605–609 行；对称轴在 597.26 px；两半取平均（到 |qy| = 0.179 Å⁻¹，之后 qy < 0 一半单独到 0.278 Å⁻¹；
  有 15 个点落在另一半的缺口里，只来自一半）；
- 没有特征长度：切线在 qy = 0 之外没有侧峰，斜率穿过 |qy| = 0.0113 Å⁻¹ 处的拐弯一直变陡（BornAgain 对这一帧的模型带不带干涉
  都一样；文献的 53.6 nm 单凭这条切线看不出来）；
- 哪些解排在前面、组成按证据还是按 BIC 加权，随电脑而变；同一台电脑上每次运行（任意线程数）结果相同（手册第 13 章
  “Predict results can differ between computers”；物理与方法 8.5 节 “GALAXI 上的稳定性”：改动 αi 或切线的 16 次运行中，
  主要的球 R 为 5.3–52 nm，每次都是“未确定”）。在 Apple 芯片的 Mac 上（按证据加权）：报告的解（`chosen`）为竖直圆柱和
  带次晶的球，R 分别为 3.45 和 26.1 nm（68 % 区间 [3.33, 3.50] 和 [24.4, 27.0] nm），竖直圆柱只占强度的 0.0 %（结果标签页
  写作可忽略），球的 D ≈ 7.2 × 10² nm，χ²ᵣ = 1.047，598 个点中 596 个参与拟合；该组成的概率 0.86，这个解 0.34。另一种组成
  （带次晶的球加球，0.14）的解（χ²ᵣ 1.114）把两群球定在 R 2.7 和 5.3 nm。在 q_z = 0.5226 nm⁻¹、k_i − k_f = 0.2352 nm⁻¹，
  报告标记球半径的区间未经校准（`qzR_cov:R_2`）。结果标签页把 R (2) 和 D (2) 写作未确定，模型一行是暂定的；
  *Needs attention* 的 **values** 一项请用户给出形状（命令行退出码 2）。

这个例子正好说明：选模型要看用户知道的形状（这里是球），并在 Fitting 里确认；不能只看概率或 χ²ᵣ，也不能把 2π/q* 当间距。
