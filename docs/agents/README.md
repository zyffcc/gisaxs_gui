# 用 GIMaP 处理散射数据（给 agent）

这里是 agent 替用户处理 GISAXS / GIWAXS 数据时的做法和底线；改代码的规则在仓库根目录的 `AGENTS.md`。
具体步骤见 [GIWAXS 操作手册](giwaxs-playbook.md) 和 [GISAXS 操作手册](gisaxs-playbook.md)，评估案例见 [eval/README.md](eval/README.md)。


- **起点**：`python tools/gimap_agent.py auto <图像...> --notes "<用户笔记原文>" --out <临时或用户指定的文件夹>`。
  - 耗时：给了 `.poni` 的单帧约 10 秒；要从标样图标定或读大的 NeXus 序列时，要几十秒到几分钟。GISAXS 的模型拟合另需
    几秒到几分钟（随点数和电脑而变；`--no-fit` 不做）。
  - 帧可以是文件、通配符（shell 不展开时由它自己展开）或文件夹（其中的每个探测器图像，不搜索子文件夹）。每帧有自己的
    文件夹，不同文件夹里同名的帧用 `<名称>_<文件夹>`。`--out` 里已有先前运行的摘要时会拒绝，除非加 `--overwrite`。
    `--mask FILE` 应用掩膜（读法同 Analyze 的 Load Masks），报告总是写明用了哪个掩膜或没有用。
  - `report.json` 和 `summary.json`（一个对象，各帧在 `frames` 里）写明版本、UTC 时间、原样的选项和每个输入文件的路径、
    大小、SHA-256；记录的格式见 `docs/Physics_Manual.md` 14.10 节。
  - 输入和已保存的仪器配置相同，结果就能复现。
  - 处理数据时不要改 `GIMAP_HOME`：gimap_agent 要读那里保存的仪器配置。总是给 `--out`，不给时它会写进用户数据目录。
  - 每个样品的 `report.md` 写出它做的每个默认决定和理由（**Decisions**），以及只有用户能回答的问题（**Needs attention**）。

  它是起点，不是终点：按用户的问题需要追到哪一步就追到哪一步。手册列出了默认决定最容易不适合的地方。
- **转述数字之前先读 Decisions。** 下面几处，数字可能没错，回答的却不是用户的问题：
  - **测量技术**：先应用几何再判断。探测器最远的角超过 2θ = 20° 或 q = 1.5 Å⁻¹ 是 GIWAXS，否则是 GISAXS；没有 αi、而文件名点名标样、
    有至少三个完整的锐环，或光束下方的散射和上方差不多强时，是透射 SAXS（掩去束流挡块，给出 R_g、Porod 指数和 2π/q\*，不拟合模型）。
    没有几何时什么都不分析；判断不了时按 GIWAXS 跑并提问。用 `--technique giwaxs|gisaxs|saxs` 可以强制。
  - **透射帧边缘的暗区**：Needs attention 里的 “shadow at the detector's edge” 说探测器边缘有大片暗区没有掩去（飞行管、
    窗口的阴影，或者取向样品的暗扇区）。运行不会自己掩去它。先看图并问用户；确认是阴影时，在 Analyze 的掩膜步骤用
    Preview shadow 掩去，Save Masks… 存成 .json，再用 `--mask` 重跑。掩去之前，报告里起始 q 以上的数（不变量、Porod）
    都偏低，不要转述。
  - **几何来源**：顺序是 `--calibration` → 笔记里点名的文件 → 已保存的仪器配置 → 在帧附近搜索。
    - 仪器配置只按探测器名和图像尺寸匹配，可能来自别的实验；
    - 搜索也可能挑到别的实验的标定。“quality: good” 只说明标定和它自己的标样一致，不说明它属于这组数据；
      从帧所在文件夹（及其子文件夹）以外搜来的标定会列在 Needs attention 里并带完整路径（退出码 2）；
    - `.poni` 写明或点名的探测器尺寸与帧不同时不采用（“the calibration does not match this frame”）；GISAXS 的对称轴
      离标定中心超过 100 px 时不应用，并提问；
    - `.poni` 和 `.json` 直接采用，不再核对。

    有把握时直接给 `--calibration`；怀疑时加 `--no-saved-profiles` 或 `--recalibrate`。
  - **帧**：序列默认取最后五分之一的帧求和，至多 10 帧；不到 10 帧时只取最后一帧（改用 `--frame N --sum K`）。
  - **环**（GIWAXS）：只分析面积最大的 3 个没有警告的峰（改用 `--rings N`）。
  - **αi**：先核对报告中的参考值、帧测量及其误差。缺少正的参考值时，自动分析采用可确定的帧测量值（只依据一个特征时列为待核对的一点）；参考值与帧测量相差超过 3σ 时，只有至少两个特征各自排除参考值才改用帧测量值，只有一个特征时保留参考值（decision `uncorroborated`），Needs attention 写出该特征和采用帧值的选项（退出码 2）；`--keep-incidence` 保留参考值。两者都不可用时用 0° 并提问。用 `--incidence-deg` 给出的值须在 (0°, 90°) 内，否则是参数错误（退出码 1）；
    `--calibration` 给的文件不存在同样是参数错误，不会改用搜到的文件。
- **退出码**：
  - 0：没有待回答的问题。
  - 2：Needs attention 里有问题，可能是：
    - 缺一个值，报告会写出补这个值的选项；
    - 需要判断的问题，比如 GISAXS 选哪个模型，这是正常结果；
    - 帧测得的 αi 只依据一个特征（*frame estimate of αi*：它补上了缺少的参考值，或参考值因此被保留）；
    - GIWAXS 的默认值可能让数值出错：没有临界角而 αi 小（*refraction*）、没输入薄膜吸收而 f 依赖于它
      （*film absorption*）、峰里有饱和像素（*saturation*）、缝隙或掩膜边缘穿过峰（*peak edge*）、`--known-peak` 用了面外的峰
      而没有临界角，或窗口里另有峰因距离变化超过上限被搁置（*distance from known peak*）。这些是*结果核查*：
      状态是 completed with checks，结果成立，转述时带上它们；阈值见 `giwaxs-playbook.md` 的提示语表；
    - `--known-peak` 没用上（窗口里有两个以上的峰都在距离上限之内、没有峰、距离变化超过上限，或帧不是 GIWAXS：*known peak*），距离保持原样；
    - 没找到几何（只有环证据不足、未验证的标定时也算），什么都没分析。
  - 1：至少一帧失败（读不了的数据、出错、寻峰计算出错），其他帧照样有报告。1 优先于 2。
- **底线**（都有理由）：
  - **测量值只来自工具。** 界面和 JSON 记录能复现的就是这些值；自己算的派生量要写出算式和用到的工具数值。
  - **数据目录只读。** 那是用户的、常常是共享的、未发表的数据；输出写到 `--out`。
  - **不编参数。** 能量猜错，所有 q 都跟着缩放；αi 猜错，qz 跟着偏。去头文件、笔记、日志、幻灯片里找，
    找不到就问，并说清找过哪里。
  - **分清发现和假设。** 物相在用户给出材料、或者数据毫无歧义之前，都只是假设。
- **维护**：有确定答案的判断出错时，改代码，并用合成数据或公开数据加测试：
  - GIWAXS 的规则测试加在 `tests/test_assistant_rules.py`，GISAXS 的加在 `tests/test_guided_gisaxs.py`；
  - 用户要求整次运行的回归时，加一个评估案例（只支持 GIWAXS，由 `tools/eval_giwaxs_agent.py` 运行，
    格式见 `docs/agents/eval/README.md`）。用到用户数据的案例放在 `docs/agents/eval/local/`（git 忽略，不提交）；
    工具默认读这个文件夹，`--case` 指定别处的案例，没有案例时会直接说明。

  需要判断力的新情况写进操作手册（playbook），不要写成硬性拦截。
