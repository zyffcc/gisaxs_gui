"""Phase-assignment results for the automatic GIWAXS report."""

from __future__ import annotations

import math

from src.gimap.shared.hkl_labels import hkl_label
from src.gimap.shared.material_optics import substrate_reflection
from src.gimap.shared.numbers import applied_angle, format_number

SPLIT_WEIGHT = 0.01
"""The share of the beam in the film reflected by the substrate (silicon or glass) from which a second ring for each
hkl is named (Physics and Methods 7.11)."""
SPLIT_LIKELY = (" The substrate reflects about {weight} % of the beam in the film at this αi (silicon or glass; more "
                "for heavier elements): each hkl can give a second ring, higher in q_z by up to 2 k_z,i = {shift} Å⁻¹, "
                "which the assignment does not tell from the first.")
SPLIT_WEAK = (" The substrate reflects below 1 % of the beam in the film at this αi (silicon or glass): a second ring "
              "for each hkl is not expected unless the substrate holds heavier elements.")
SPLIT_UNKNOWN = " Above the film critical angle, transmitted and reflected channels can give two rings for one hkl."


def reflected_weight(incidence_deg: float, scale: float, critical_deg) -> tuple:
    """(|r|² of the film–substrate interface for the larger of silicon and glass, 2 k_z,i in Å⁻¹) at αi, from k sin αi
    (``scale``, Å⁻¹) and the film's αc (None: none), or (None, None) outside the tabulated energies."""
    sine = math.sin(math.radians(incidence_deg))
    if not sine > 0 or not scale > 0:
        return None, None
    return substrate_reflection(incidence_deg, 2.0 * math.pi * sine / scale, critical_deg or 0.0)


def axis_text(axis: dict, measurement=None) -> str:
    kind = axis.get("kind")
    if kind == "transmission":
        return "Assignment used transmission |q| = 2k sin θ."
    if kind not in ("kinematic", "refracted_transmitted"):
        return "The source of the radial q axis was not recorded."
    incidence = axis["incidence_deg"]
    incidence_text = applied_angle(incidence, measurement)
    critical = axis.get("critical_angle_deg")
    scale = axis["k_sin_alpha_i_inv_A"]
    if kind == "kinematic":
        basis = f"Assignment used kinematic |q| (αi = {incidence_text}°, no film refraction correction)."
    else:
        basis = f"Assignment used transmitted-channel |q| with refracted qz (αi = {incidence_text}°, αc = {critical:g}°)."
    consequence = (f" Near or below the film's critical angle αc the refraction shift in qz is about k sin αi = "
                   f"{scale:.4g} Å⁻¹, and up to k sin αc more next to the horizon.")
    if critical is None or incidence > critical:
        weight, shift = reflected_weight(incidence, scale, critical)
        if weight is None:
            consequence += SPLIT_UNKNOWN
        elif weight >= SPLIT_WEIGHT:
            shown = f"{100 * weight:.0f}" if weight >= 0.1 else f"{100 * weight:.1f}"
            consequence += SPLIT_LIKELY.format(weight=shown, shift=f"{shift:.3g}")
        else:
            consequence += SPLIT_WEAK
    return basis + consequence


def assignment_text(item: dict) -> str:
    """Measured and reference q, relative spacing difference and match status of a peak."""
    q = format_number(item["q"], item.get("q_err"), value_only=True)
    if not item.get("assigned"):
        return f"q = {q} Å⁻¹ unassigned (window ±{item['tolerance']:.4f} Å⁻¹)"
    relative = item.get("relative_d")
    spacing = "" if relative is None else f", Δd/d = {relative:+.3%}"
    if item.get("relative_d_reference") is not None:
        spacing += f"; {item['relative_d_reference']:+.3%} against the CIF's cell"
    text = (f"q = {q} → {item['phase']} {hkl_label(item)} (q_hkl = {item['q_hkl']:.4f}, "
            f"Δq = {item['delta_q']:+.4f} Å⁻¹ within ±{item['tolerance']:.4f}{spacing})")
    if item.get("ambiguous") or item.get("alternatives"):
        text += " — ambiguous"
    if item.get("tentative"):
        text += " — tentative (positions only)"
    return text


def assignment_lines(report: dict) -> list[str]:
    """The Phase assignment section of report.md (empty without phases)."""
    found = report.get("phase_assignment")
    if not found:
        return []
    names = ", ".join(phase.get("name", "?") for phase in found.get("phases") or ())
    axis = axis_text(found.get("q_axis") or {}, report.get("incidence_measurement"))
    lines = [f"Phases given: {names}. Rule: {found.get('rule')}.", axis, ""]
    for phase in found.get("phases") or ():
        if phase.get("composition_text"):
            note = f" {phase['composition_note']}" if phase.get("composition_note") else ""
            lines.append(f"- {phase['name']}: {phase['composition_text']}{note}")
        if phase.get("warnings"):
            lines.append(f"- ⚠ {phase.get('name', '?')}: " + " ".join(phase["warnings"]))
    if lines[-1]:
        lines.append("")
    for item in found.get("assignments") or []:
        others = []
        for other in item.get("alternatives") or ():
            spacing = other.get("relative_d")
            d = "" if spacing is None else f", Δd/d = {spacing:+.3%}"
            others.append(f"{other['phase']} {other['hkl']} (Δq = {other['delta_q']:+.4f} Å⁻¹{d})")
        lines.append(f"- {assignment_text(item)}" + (f"; also within the window: {'; '.join(others)}" if others else ""))
    for match in report.get("phase_scale") or ():
        change = 100.0 * match["relative_d"]
        lines.append(f"- {match['phase']} at one common scale of every d ({change:+.2f} %): "
                     f"{', '.join(match['hkl'])} at q = {', '.join(f'{q:.4g}' for q in match['explained_q'])} Å⁻¹ "
                     f"(chance among the {match['factors_searched']} scales searched p = "
                     f"{match['corrected_probability']:.2g}; Physics and Methods 7.10)")
    return lines
