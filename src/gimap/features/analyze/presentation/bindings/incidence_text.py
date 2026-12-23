"""Display frame-derived incidence and its comparison with the angle entered in Analyze."""

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.geometry.incidence_support import (adopted_from_frame, corroborated, leading_feature,
                                                         supporting_features)
from src.gimap.shared.material_optics import MATERIALS
from src.gimap.shared.numbers import format_number

COARSE = "Too coarse to give αi: the estimates below lie within three of their errors of 0°."
ON_BAND = "A bright spot on the Yoneda band's row: not taken as the specular beam"
"""The specular line when its candidate sat on the band and αc was given (``frame_incidence._on_band``)."""
ON_BAND_USED = ("on the Yoneda band's row: it is the specular beam only if αi equals the band's αc, else the band's "
                "crest")
"""The same with no αc given: the spot stays the estimate, and what else it can be is said beside it."""
BY_MATERIAL = ("The Yoneda band gives αi by the layer that makes it: {values}. A film that covers the substrate makes "
               "its own band: choose its material under Yoneda critical angle. Particles on the surface pull the "
               "band's brightest row below the critical angle, more as they grow: on a late frame of a growth these "
               "values come out low (the reflected beam and the shadow edge do not depend on the band).")
"""Every material's αi from the same band row: which layer makes the band is the person's choice, and it decides."""
MATERIAL_NAMES = {"glass": "Plate glass"}
FEATURE_WORDS = {"specular": "the specular-like spot", "horizon": "the shadow edge", "yoneda": "the Yoneda band"}
ADOPTED = "Using the frame estimate, entered by request (Review αi ▸ Use frame αi)."
ADOPTED_REPLACED = ("Using the frame estimate, entered by request (Review αi ▸ Use frame αi). It replaces the nominal "
                    "{value}°.")


def measured_incidence(record):
    return trf("Measured αi  {estimate}°", estimate=format_number(record["deg"], record.get("error_deg")))


def incidence_text(record, kind):
    if not record:
        return ""
    observed = []
    for name, label in (("horizon", "Shadow edge"), ("specular", "Specular spot"), ("yoneda", "Yoneda band")):
        if name == "yoneda" and kind != "gisaxs":
            continue
        estimate = record.get(name)
        if estimate:
            value = format_number(estimate["deg"], estimate.get("error_deg")) + "°"
            if name == "specular" and record.get("specular_on_band"):
                value += " — " + tr(ON_BAND_USED)
        elif name == "specular" and record.get("specular_on_band"):
            value = tr(ON_BAND)
        elif name == "yoneda" and record.get("material_optics_error"):
            value = tr("Outside the optical table")
        else:
            value = tr("Needs a material αc" if name == "yoneda" and not record.get("critical_angle_deg") else "Unavailable")
        observed.append(f"{tr(label)}  {value}")
    if kind == "gisaxs" and record.get("yoneda_alternatives"):
        observed.append(trf(BY_MATERIAL, values=_by_material(record["yoneda_alternatives"])))
    if record.get("deg") is not None:
        observed.insert(0, measured_incidence(record))
        dominant = record.get("dominant_estimator")
        if dominant:
            label = {"specular": "Single specular-like spot", "horizon": "Shadow edge", "yoneda": "Yoneda band"}[dominant]
            observed.append(trf("{feature} supplies {weight}% of the incidence weight.", feature=tr(label),
                                weight=f"{100 * record['estimator_weights'][dominant]:.2f}"))
    else:
        coarse = any((record.get(name) or {}).get("deg", 0) > 0 for name in ("horizon", "specular", "yoneda"))
        observed.insert(0, tr("Incidence estimates disagree." if record.get("method") == "disagreement" else
                              COARSE if coarse else "No incidence angle could be measured."))
    reference = record.get("override_deg", record.get("reference_deg"))
    decision = record.get("decision")
    if decision == "disagreement":
        observed.append(trf("Using measured αi. The reference ({value}°) differs by more than 3σ.",
                            value=f"{reference:g}"))
    elif decision == "uncorroborated":
        observed.append(trf("Using reference αi ({value}°). The measurement differs by more than 3σ but rests on "
                            "{feature} alone. If the logbook agrees, use it: Review αi ▸ Use frame αi.",
                            value=f"{reference:g}", feature=tr(FEATURE_WORDS.get(_alone(record, reference), "one feature"))))
    elif decision == "measured" and not corroborated(record):
        observed.append(trf("The measured αi supplies the missing angle from {feature} alone. Check it against the logbook.",
                            feature=tr(FEATURE_WORDS.get(_alone(record, None), "one feature"))))
    elif decision == "agreement":
        observed.append(trf("Using reference αi ({value}°), within 3σ of the measurement.", value=f"{reference:g}"))
    elif decision == "user_override":
        if reference is not None and record.get("deg") is not None and abs(reference - record["deg"]) > 3 * record["error_deg"]:
            observed.append(trf("Keeping αi at {value}° by request. It differs from the measurement by more than 3σ.",
                                value=f"{reference:g}"))
        elif adopted_from_frame(record):
            replaced = record.get("replaced_deg")
            observed.append(tr(ADOPTED) if replaced is None else trf(ADOPTED_REPLACED, value=f"{float(replaced):g}"))
        else:
            observed.append(tr("Using the entered αi."))
    return "\n".join(observed)


def _by_material(options) -> str:
    """“Si 0.788 ± 0.088°, SiO₂ …”: in the table's order."""
    named = []
    for key, found in options.items():
        material = MATERIALS.get(key)
        name = tr(MATERIAL_NAMES.get(key, material.label if material else key))
        named.append(f"{name} {format_number(found['deg'], found.get('error_deg'))}°")
    return ", ".join(named)


def _alone(record, reference):
    """The one feature a frame estimate rests on: the one that resolves it, else the one with most of its weight."""
    supporting = supporting_features(record, reference)
    return supporting[0] if supporting else leading_feature(record)
