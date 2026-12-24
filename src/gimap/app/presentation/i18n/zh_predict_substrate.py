"""Known substrate and cut geometry in Predict parameters."""

PREDICT_SUBSTRATE_ZH = {
    "substrate": "基底",
    "file optics unused": "未采用文件中的基底光学参数",
    "Unsupported substrate material {material}.": "不支持基底材料 {material}。",
    "{film} is a film material: give the wafer or slide under it as the substrate and the film as its top layer "
    "(thickness, δ and β), or fit the curve in Fitting with the film as Top layer.":
        "{film} 是薄膜材料：请把它下面的晶片或玻片作为基底，把这层薄膜作为表层（膜厚、δ 和 β）；"
        "或在拟合中把这层薄膜设为表层薄膜后拟合这条曲线。",
    "The substrate needs a known material or finite optical constants δ > 0 and β ≥ 0.":
        "请提供支持的基底材料，或有限的光学常数 δ > 0 和 β ≥ 0。",
    "Each specified film needs its thickness in nm and finite optical constants δ and β.":
        "每层薄膜均须给出膜厚（nm）及有限的光学常数 δ 和 β。",
    "The substrate description contains unrecognized layer or optical fields.": "基底描述含有无法识别的膜层或光学参数。",
    "The material table does not cover the cut energy.": "该切线的能量超出材料表范围。",
    "The notes give conflicting substrate materials.": "笔记中给出的基底材料互相矛盾。",
    "Give one material or a complete optical description.": "请指定一种材料或给出完整的光学参数。",
    "With both cut angles and a known substrate, Predict and Refine use four-term DWBA. "
    "The material table covers 4.9–30 keV. To enter a film, or particles inside it, open Cut geometry and substrate in Fit.":
        "两个切线角度和基底已知时，预测和精修采用四项 DWBA。材料表覆盖 4.9–30 keV。若有薄膜或颗粒埋在膜内，"
        "在拟合步骤打开“切线几何与基底”。",
    "at the fourth level": "在第四级",
    "four-term DWBA on {substrate}": "{substrate} 上的四项 DWBA",
    "particles spread through the top layer of {substrate}: four waves of its field":
        "颗粒分布在 {substrate} 的表层薄膜中：膜内场的四个波",
    "particles {depth} nm deep in the top layer of {substrate}: four waves of its field":
        "颗粒在 {substrate} 的表层薄膜中 {depth} nm 深处：膜内场的四个波",
    "particles inside a layer thicker than the beam reaches ({substrate})":
        "颗粒在比光束穿透深度更厚的膜层内（{substrate}）",
    "Cut geometry and substrate…": "切线几何与基底…",
    "Measured in transmission: no substrate or angles apply. Remove those in Model with Cut geometry and substrate.":
        "透射测量：没有基底和角度。请用“切线几何与基底”把模型中的这些设置去掉。",
    "Cut geometry and substrate": "切线几何与基底",
    "File: {total} points · With selected halves: {shown}": "文件共 {total} 点 · 按当前两半选项得到 {shown} 点",
    "Intensity: counts/pixel": "强度：counts/pixel",
    "Analyze record: αi {angle} · λ {wave}": "分析记录：αi {angle} · λ {wave}",
    "No Analyze geometry loaded. Check the model settings against this measurement.":
        "未载入分析几何记录。请对照本次测量核对模型设置。",
    "Copy αi and λ to model fields": "将 αi 和 λ 填入模型",
    "Model settings · Check αf and substrate separately": "模型设置 · 请单独核对出射角 αf 和基底",
    "Analyze record: αi {angle} · αf {exit} · λ {wave}": "分析记录：αi {angle} · αf {exit} · λ {wave}",
    "Copy αi, αf and λ to model fields": "将 αi、αf 和 λ 填入模型",
    "Model settings · Check the substrate separately": "模型设置 · 请单独核对基底",
    "Cut from Analyze: αi {alpha_i}°, αf {alpha_f}°, λ {wavelength} nm":
        "切线来自分析页：αi {alpha_i}°，αf {alpha_f}°，λ {wavelength} nm",
    "Cut: αi {alpha_i}°, αf {alpha_f}°, λ {wavelength} nm": "切线：αi {alpha_i}°，αf {alpha_f}°，λ {wavelength} nm",
    "spheres: two paths, reflection fitted": "球：两条路径，拟合反射系数",
    "Cut geometry from {name}, as Analyze recorded it: αi {alpha_i}°, αf {alpha_f}°, λ {wavelength} nm.":
        "切线几何取自 {name}（分析页的记录）：αi {alpha_i}°，αf {alpha_f}°，λ {wavelength} nm。",
    "Substrate {substrate} kept from Model: Predict uses the four-term DWBA.":
        "沿用模型中的基底 {substrate}：预测参数使用四项 DWBA。",
    "Substrate {substrate} from Analyze's automatic analysis of this frame, which fitted the cut on it: Predict uses "
    "the four-term DWBA. Change it in Model ▸ Cut geometry and substrate….":
        "基底 {substrate} 来自分析页对此帧的自动分析，该分析在此基底上拟合了切线：预测参数使用四项 DWBA。"
        "可在 模型 ▸ 切线几何与基底… 中更改。",
    "Substrate {substrate}, taken from Analyze with the curve before, is removed: this curve brings none.":
        "随上一条曲线从分析页接过的基底 {substrate} 已移除：这条曲线没有带来基底。",
    "Analyze's automatic analysis fitted this frame on {analyzed}; Model keeps {substrate}, as you set it. Change it "
    "in Model ▸ Cut geometry and substrate… to compare with Analyze.":
        "分析页的自动分析在 {analyzed} 上拟合了此帧；模型按你的设置保留 {substrate}。"
        "如需与分析页比较，可在 模型 ▸ 切线几何与基底… 中更改。",
    "{name} has no recorded cut geometry: the αi, αf and λ taken from the previous cut were removed.":
        "{name} 没有记录切线几何：已移除从上一条切线取来的 αi、αf 和 λ。",
    "Both angles are zero. The effective interface model uses qz = 0.":
        "两个角均为零，等效界面模型使用 qz = 0。",
    "Single-angle Born term. The model uses αf = 0° even if the exit angle is unknown.":
        "单角度 Born 项。即使实际出射角未知，模型也按 αf = 0° 计算。",
    "Single-angle Born term. The model uses αi = 0°.": "单角度 Born 项。模型按 αi = 0° 计算。",
    "Substrate δ": "基底 δ",
    "Substrate β": "基底 β",
    "Incidence angle αi (°)": "入射角 αi（°）",
    "Exit angle αf (°)": "出射角 αf（°）",
    "Photon energy (keV)": "光子能量（keV）",
    "Top layer": "表层薄膜",
    "Layer thickness (nm)": "膜厚（nm）",
    "Layer material": "膜层材料",
    "On the top surface": "在表面上",
    "Spread through the top layer": "分布在整个表层薄膜中",
    "All at one depth in the top layer": "全部在表层薄膜的同一深度",
    "Depth of their centres (nm)": "颗粒中心的深度（nm）",
    "Thicker than the beam reaches (the substrate under it does not count)":
        "比光束穿透深度更厚（其下的基底不计入）",
    "Enter the layer's thickness, or tick Thicker than the beam reaches.":
        "请填写膜层厚度，或勾选“比光束穿透深度更厚”。",
    "Enter the photon energy or the wavelength of the beam.": "请填写光束的光子能量或波长。",
    "δ of the layer thicker than the beam reaches, at the cut's wavelength: it takes the substrate's place":
        "比光束穿透深度更厚的膜层在该截面波长下的 δ：它代替基底",
    "β of the layer thicker than the beam reaches, at the cut's wavelength": "比光束穿透深度更厚的膜层在该截面波长下的 β",
    "Tick Top layer and enter the layer the particles are in.": "请勾选表层薄膜，并填写颗粒所在的膜层。",
    ('Inside the top layer GIMaP evaluates spheres and upright cylinders only: choose those, or '
     'place the particles on the top surface'):
        '在表层薄膜内，GIMaP 只计算球和竖直圆柱：请选这两种形状，或把颗粒放在表面上',
    ('No particle of this size distribution fits in the film: make the film thicker or the particles '
     'smaller'):
        '这个尺寸分布中没有一个颗粒装得进薄膜：请增大膜厚或减小颗粒',
    ("Above its critical angle a layer thicker than the beam reaches needs an absorption β above 0: "
     "enter the layer's β, or its thickness"):
        '在临界角以上，比光束穿透深度更厚的膜层需要大于 0 的吸收 β：请填写膜层的 β，或者它的厚度',
    "The particles' depth must lie inside the film":
        '颗粒的深度必须在膜内',
    'Particles at one depth need that depth > 0 nm':
        '颗粒在同一深度时，深度须大于 0 nm',
    ('{name}: a vertical cut is modelled for particles on the top surface only; for particles inside '
     'the top layer fit horizontal cuts'):
        '{name}：垂直切线只按颗粒在表面上建模；颗粒在表层薄膜内时，请拟合水平切线',
    ("Particles inside the layer (nanoparticles in a polymer film, pores in an oxide, the domains of a block copolymer) "
     "scatter with the layer's own field: refraction and absorption in the layer change the curve."):
        "膜层内的颗粒（聚合物膜中的纳米颗粒、氧化物中的孔、嵌段共聚物的微区）在膜层自身的场中散射：膜内的折射和吸收会改变曲线。",
    "Layer δ": "薄膜 δ",
    "Layer β": "薄膜 β",
    "Enter both cut angles between 0° and 90° for the known substrate.": "请为已知基底输入切线的两个角度，均须在 0° 和 90° 之间。",
    "Enter a finite number for {field}.": "请为{field}输入有限数值。",
    "Wavelength and photon energy must be positive.": "波长和光子能量须为正数。",
    "Cut angles must be at least 0° and below 90°.": "切线角度须大于或等于 0° 且小于 90°。",
    "The material table covers 4.9–30 keV. Enter δ and β at this energy.":
        "材料表的范围是 4.9–30 keV。请手动输入此能量下的 δ 和 β。",
    "A substrate needs δ > 0 and β ≥ 0": "基底须满足 δ > 0 且 β ≥ 0",
    "A layer needs a finite thickness > 0 nm": "膜厚须大于 0 nm 且为有限值",
    "A layer needs finite δ ≥ 0 and β ≥ 0": "薄膜的 δ 和 β 须为有限的非负数",
    "not the Analyze record of this curve (αi {alpha_i}°, αf {alpha_f}°, λ {wavelength} nm): Cut geometry "
    "and substrate… copies it":
        "与这条曲线的分析记录不同（αi {alpha_i}°，αf {alpha_f}°，λ {wavelength} nm）：用“切线几何与基底…”可以复制过来",
    "Kapton (polyimide)": "Kapton（聚酰亚胺）",
    "Polystyrene (PS)": "聚苯乙烯（PS）",
    "Cellulose": "纤维素",
    "Polystyrene": "聚苯乙烯",
    "spheres without S(q)":
        "不带 S(q) 的球",
    "spheres with S(q)":
        "带 S(q) 的球",
    "upright cylinders without S(q)":
        "不带 S(q) 的竖直圆柱",
    "upright cylinders with S(q)":
        "带 S(q) 的竖直圆柱",
    "Model: one population of {shape}, as Analyze's automatic analysis of this frame fitted the particle shape it"
    " was given; Predict parameters fits the particles in Model.":
        "模型：一群{shape}，与分析页对此帧的自动分析按给定的颗粒形状拟合的相同；预测参数拟合模型中的粒子。",
    "Model holds one population of {shape}, as Analyze's automatic analysis of this frame fitted the particle "
    "shape it was given; Predict parameters fits the particles in Model.":
        "模型中已是一群{shape}，与分析页对此帧的自动分析按给定的颗粒形状拟合的相同；预测参数拟合模型中的粒子。",
    "Analyze's automatic analysis of this frame was given a particle shape and fitted {shape}; Model keeps its "
    "particles, as you set them.":
        "分析页对此帧的自动分析给定了颗粒形状，拟合的是{shape}；模型保留你设定的粒子。",
    "The particles taken from Analyze with the curve before are removed: this curve brings no particle shape, so "
    "Model and Predict's particle choice are back to what they were.":
        "随上一条曲线从分析页接过的粒子已移除：这条曲线没有带来颗粒形状，模型和预测参数的粒子选择回到原来的设置。",
    "This curve brings no particle shape from Analyze: Predict's particle choice is back to what it was before the curve before.":
        "这条曲线没有从分析页带来颗粒形状：Predict 的颗粒选择恢复为上一条曲线之前的设置。",
}
