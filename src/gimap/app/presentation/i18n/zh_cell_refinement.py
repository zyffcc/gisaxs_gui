"""Unit-cell refinement from indexed peaks."""

CELL_REFINEMENT_ZH = {
    "Unit Cell": "晶胞",
    "Refine Cell": "精修晶胞",
    "Refine Series…": "精修序列…",
    "Export Cell…": "导出晶胞…",
    "Export Refined Cells": "导出精修晶胞",
    "Refined ± 1σ": "精修值 ± 1σ",
    "Change ± 1σ (%)": "相对变化 ± 1σ (%)",
    "Measured q ± σ (Å⁻¹)": "实测 q ± σ (Å⁻¹)",
    "Residual (Å⁻¹)": "残差 (Å⁻¹)",
    "Used in fit": "用于拟合",
    "Fit one resolved fibre axis in Pole Figure to measure directional strain from the sectors.":
        "在“极图”中拟合并确定一个纤维轴后，可利用扇区峰位计算面内和面外应变。",
    "Directional strain unavailable. {reason}": "无法确定方向应变。{reason}",
    "Fibre ({axis}) · in-plane strain {ip}% · out-of-plane strain {op}%":
        "纤维轴 ({axis}) · 面内应变 {ip}% · 面外应变 {op}%",
    "Open a GIWAXS frame and show a reference phase.": "请打开 GIWAXS 帧并勾选一个参考物相。",
    "Refining unit cells": "正在精修晶胞",
    "Available": "可用",
    "Yes": "是",
    "The coincident indices separate when the free cell parameters change.": "这些重合反射的指数在自由晶胞参数改变后会产生不同峰位。",
    "Transmitted q (αc = {angle}°)": "透射通道 q（αc = {angle}°）",
    "Kinematic q": "运动学 q",
    "The indexing assignment is tentative because the phase symmetry is unknown.": "物相对称性未知，此峰仅为暂定指认。",
    "0 (fixed)": "0（固定）",
    "{system} · {n} peaks · χ²red {chi} · q shift {shift} Å⁻¹":
        "{system} · {n} 个峰 · 约化 χ² {chi} · q 偏移 {shift} Å⁻¹",
    "Could not write {file}. {error}": "无法写入 {file}。{error}",
    "The sector does not select one fibre pole angle.": "该扇区无法选出唯一的纤维极角。",
    "No single reflection family dominates this peak.": "此峰没有占主导的反射族。",
    "Reflections from more than one phase lie in the assignment window.": "指认窗口中有多个物相的反射。",
    "The peak needs a finite positive centre and standard error.": "峰位及其标准误差必须为有限正数。",
    "The peak has no measured direction for a refraction correction.": "缺少此峰的实测方向，无法校正折射。",
    "The peak has no propagating transmitted exit wave at this direction.": "该方向没有可传播的透射通道出射波。",
    "The peak has no measured in-plane and out-of-plane coordinates.": "缺少此峰的面内和面外实测坐标。",
    "The measured direction does not distinguish two different fibre poles.": "实测方向无法区分两个不同的纤维极点。",
    "Fewer usable peak positions than free parameters.": "可用峰位的数量少于自由参数的数量。",
    "The indexed peak positions do not independently determine the free parameters.": "已指认的峰位无法独立确定各自由参数。",
    "The fitted parameters do not describe a physical unit cell.": "拟合参数无法构成物理上有效的晶胞。",
    "The weighted position fit did not converge.": "峰位加权拟合未收敛。",
    "The visible phases changed after peak assignment.": "指认峰后，显示的物相发生了变化。",
    "cubic": "立方晶系",
    "tetragonal": "四方晶系",
    "hexagonal": "六方晶系",
    "trigonal": "三方晶系",
    "orthorhombic": "正交晶系",
    "monoclinic": "单斜晶系",
    "triclinic": "三斜晶系",
    "Every cell length is {direction} than the reference ({change} %). An error of the sample–detector distance "
    "or the wavelength moves every q the same way and gives this; strain or a change of composition of this size is "
    "rarer. Check the geometry first: Geometry… ▸ Distance from a known peak, with a reflection of the substrate or "
    "a calibrant.":
        "每个晶胞边长都比参考值{direction}（{change} %）。样品到探测器距离或波长的误差会使所有 q 同向移动，"
        "正好给出这种结果；这么大的应变或成分变化较少见。请先检查几何：几何… ▸ 按已知峰定距离，用衬底的衍射或标样。",
    "Starting cell edited from the CIF: {cell} (CIF {reference}); the changes are against the CIF.":
        "起始晶胞已在 CIF 基础上修改：{cell}（CIF 为 {reference}）；相对变化仍以 CIF 为参考。",
}
