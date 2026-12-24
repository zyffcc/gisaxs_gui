"""Choose the sample frame before reducing cuts or fitting crystal orientations."""

from src.gimap.shared.geometry.incidence_support import (FRAME_SOURCE, adopted_from_frame, corroborated,
                                                         leading_feature, supporting_features)
from src.gimap.shared.geometry.sample_roll import FIBRE_TILT
from src.gimap.shared.numbers import applied_angle, format_number

from .pipeline_geometry import INCIDENCE_ITEM
from .pipeline_progress import PipelineStopped

MANUAL_ROLL = "Sample roll set in Analyze."
PROFILE_ROLL = "Sample roll from the instrument geometry."
GIVEN_ROLL = "Sample roll supplied for this run."
MEASURED_ROLL = "The frame estimate reaches three standard errors."
UNRESOLVED_ROLL = "The frame does not resolve a significant sample roll."
DISAGREE_ROLL = "The frame estimates disagree by more than two combined standard errors."
FRAME_INCIDENCE_ITEM = "frame estimate of αi"
"""The open point when the frame's αi rests on one feature: the nominal angle kept, or a missing one supplied."""
FEATURE_WORDS = {"specular": "the specular-like spot", "horizon": "the shadow edge", "yoneda": "the Yoneda band"}
UNCORROBORATED_WHY = (
    "The frame estimate αi = {value}° rests on {feature} alone: no second feature of the frame excludes the nominal "
    "{reference}°, so the nominal angle was kept."
)
COMBINED_ONLY_WHY = (
    "The frame estimate αi = {value}° excludes the nominal {reference}° only in combination: no feature of the frame "
    "excludes it on its own, so the nominal angle was kept."
)
UNCORROBORATED_HINT = (
    "If the logbook gives {rounded}°, use it: Review αi ▸ Use frame αi, or --incidence-deg {option}. If "
    "{reference}° holds, select Keep entered αi or pass --keep-incidence. If the logbook is not certain, look for the "
    "angle in the instrument's own log: one feature does not settle αi, and q_z depends on it."
)
COARSE_WHY = ("The frame estimate from {feature}, αi = {value}°, lies within three of its errors of 0°: too coarse "
              "to supply αi.")
"""Said when the frame's features gave αi, but too close to 0° for their error (a short distance, large pixels)."""
SINGLE_FEATURE_WHY = (
    "The frame estimate αi = {value}° that supplies the missing angle rests on {feature} alone: no second feature of "
    "the frame confirms it."
)
SUPPORTED = "Features that each exclude the nominal angle on their own: {features}."
SINGLE_FEATURE_HINT = (
    "Check it against the logbook. If the logbook gives another angle, enter it (--incidence-deg) and select Keep "
    "entered αi (--keep-incidence)."
)


FROM_FRAME_ENTERED = "from the frame estimate entered in Analyze (Review αi ▸ Use frame αi)"
REPLACED_NOMINAL = "; it replaces the {source} {value}°"
SOURCE_WORDS = {"entered": "entered", "Analyze command bar": "entered", "given": "given", "the notes": "noted",
                "profile": "instrument profile's"}
"""A nominal angle's source before the angle (“the entered 0.075°”); any other source is the image header's."""
ADOPTED = "Frame αi = {measured}° ({method}), entered in Analyze by request (Review αi ▸ Use frame αi)"
ADOPTED_REPLACED = ADOPTED + " in place of the {source} αi = {nominal}°"


def source_words(source) -> str:
    """``SOURCE_WORDS`` of ``source`` (“image header's” for a header or a side file)."""
    return SOURCE_WORDS.get(source or "", "image header's")


def frame_entered_why(replaced) -> str:
    """The Decisions reason of an αi the person entered from the frame estimate, with the nominal angle it replaced
    (``{"deg", "source"}`` or ``None``)."""
    if not replaced or replaced.get("deg") is None:
        return FROM_FRAME_ENTERED
    return FROM_FRAME_ENTERED + REPLACED_NOMINAL.format(source=source_words(replaced.get("source")),
                                                        value=f"{float(replaced['deg']):g}")


def choose_frame_angles(pipeline):
    bench = pipeline._workbench_with("apply_frame_angles")
    if bench is None:
        return
    if pipeline.stop is not None and pipeline.stop.is_set():
        raise PipelineStopped("frame angles")
    status = pipeline.catalog.results.status or {}
    geometry = status.get("geometry") or {}
    supplied = pipeline.options.sample_roll_deg
    previous = status.get("sample_roll_measurement") or {}
    if supplied is not None:
        if not -180 <= supplied <= 180:
            raise ValueError("Sample roll must be between −180° and 180°.")
        policy = "set"
        why = GIVEN_ROLL
    elif status.get("sample_roll_override") is not None and previous.get("origin") != "automatic":
        policy, why = "keep", MANUAL_ROLL
    elif geometry.get("sample_roll_deg") and status.get("sample_roll_override") is None:
        policy, why = "keep", PROFILE_ROLL
    else:
        policy, why = "measure", UNRESOLVED_ROLL
    status = bench.apply_frame_angles(policy, supplied, pipeline._incidence, pipeline._incidence_source,
                                      pipeline.options.keep_incidence or status.get("incidence_locked", False),
                                      pipeline.options.yoneda_critical_deg, pipeline.options.yoneda_material,
                                      pipeline.options.assume_fibre_normal)
    if policy == "measure":
        measurement = status.get("sample_roll_measurement") or {}
        if measurement.get("method") == "unsupported fibre tilt":
            why = FIBRE_TILT
        elif measurement.get("method") == "fibre assumption":
            why = "The run assumes that the fibre axis is the surface normal."
        elif measurement.get("significant"):
            why = MEASURED_ROLL
        elif measurement.get("method") == "disagreement":
            why = DISAGREE_ROLL
    pipeline.catalog.results.status = status
    used = status["geometry"]["sample_roll_deg"]
    pipeline._decide("Sample roll ψ", f"{applied_angle(used, status.get('sample_roll_measurement'))}°", why)
    incidence = status.get("incidence_measurement")
    if incidence:
        final = status["geometry"]["incidence_deg"]
        pipeline._decide("Incidence angle from frame", f"αi = {applied_angle(final, incidence)}°", incidence_reason(incidence))
        if incidence.get("applied_deg") is not None or (incidence.get("reference_deg") or 0) > 0:
            pipeline._incidence = final
            pipeline._run.attention[:] = [entry for entry in pipeline._run.attention if entry["item"] != INCIDENCE_ITEM]
        point = single_feature_point(incidence)
        if point is not None:
            pipeline._attention(FRAME_INCIDENCE_ITEM, *point)
        coarse = coarse_estimate(incidence)
        for entry in pipeline._run.attention if coarse else ():  # (the αi question says what the frame gave)
            if entry["item"] == INCIDENCE_ITEM and coarse not in (entry.get("hint") or ""):
                entry["hint"] = f"{entry.get('hint') or ''} {coarse}".strip()


def single_feature_point(record):
    """``(why, option, hint)`` when the frame's αi rests on one feature: it was not used against a nominal angle
    (``uncorroborated``), or it supplied a missing one (``measured``); ``None`` otherwise."""
    decision, value, error = record.get("decision"), record.get("deg"), record.get("error_deg")
    reference = record.get("override_deg", record.get("reference_deg"))
    if value is None or not error:
        return None
    shown = format_number(value, error)
    supporting = supporting_features(record, reference)
    feature = FEATURE_WORDS.get(supporting[0] if supporting else leading_feature(record), "one feature")
    if decision == "uncorroborated":
        rounded = f"{round(value, 3):g}"
        values = dict(value=shown, feature=feature, reference=f"{reference:g}", rounded=rounded, option=rounded)
        why = (UNCORROBORATED_WHY if supporting else COMBINED_ONLY_WHY).format(**values)
        return why, None, UNCORROBORATED_HINT.format(**values)
    if decision == "measured" and not corroborated(record):
        return SINGLE_FEATURE_WHY.format(value=shown, feature=feature), None, SINGLE_FEATURE_HINT
    return None


def coarse_estimate(record):
    """The sentence for a frame whose best feature gave αi within three of its errors of 0° (``None``: none such)."""
    if not record or record.get("deg") is not None or record.get("method") != "unavailable":
        return None
    found = [(name, record.get(name)) for name in FEATURE_WORDS if isinstance(record.get(name), dict)]
    found = [(name, item) for name, item in found if (item.get("deg") or 0) > 0 and (item.get("error_deg") or 0) > 0]
    if not found:
        return None
    name, best = min(found, key=lambda pair: pair[1]["error_deg"])
    return COARSE_WHY.format(feature=FEATURE_WORDS[name], value=format_number(best["deg"], best["error_deg"]))


def incidence_reason(record):
    reference = record.get("override_deg", record["reference_deg"])
    source = record.get("override_source", record["reference_source"])
    value, error = record.get("deg"), record.get("error_deg")
    if adopted_from_frame(record) and value is not None and record["decision"] == "user_override":
        # (comparing the frame estimate with itself says nothing: what it replaced does)
        values = dict(measured=format_number(value, error), method=record["method"])
        replaced = record.get("replaced_deg")
        if replaced is None:
            return ADOPTED.format(**values) + "."
        return ADOPTED_REPLACED.format(**values, source=source_words(record.get("replaced_source")),
                                       nominal=f"{float(replaced):g}") + "."
    nominal = (f"{source} αi = {reference:g}°" if reference is not None
               else "no nominal αi")
    if value is None:
        return f"{nominal}. " + (coarse_estimate(record) or f"The frame estimate is unresolved ({record['method']}).")
    measured = f"frame αi = {format_number(value, error)}° ({record['method']})"
    if reference is not None and reference > 0:
        apart = "differ by more than 3σ" if abs(value - reference) > 3 * error else "agree within 3σ"
        comparison = f"{nominal} and {measured} {apart}."
    else:
        comparison = f"{nominal}. {measured}."
    reasons = {"disagreement": "The reduction uses the measured angle. Select Keep entered αi or pass --keep-incidence to override.",
               "measured": "The measured angle supplies the missing incidence.",
               "agreement": "The reduction retains the nominal angle.",
               "user_override": "The user selected the nominal angle.",
               "uncorroborated": "Fewer than two features exclude the nominal angle on their own, so the reduction retains it."}
    text = comparison + " " + reasons[record["decision"]]
    if record["decision"] == "disagreement":
        names = ", ".join(FEATURE_WORDS[name] for name in supporting_features(record, reference))
        text += " " + SUPPORTED.format(features=names)
    dominant = record.get("dominant_estimator")
    if dominant:
        feature = {"specular": "a single specular-like spot", "horizon": "the shadow edge", "yoneda": "the Yoneda band"}
        share = record["estimator_weights"][dominant]
        text += (f" The estimate comes from {feature[dominant]} alone." if share >= 0.995 else
                 f" The estimate draws {share:.0%} of its weight from {feature[dominant]}.")
    return text


HEADER_STATES = {"within_tolerance": "the same within the tolerance", "conflict": "different (check the log)",
                 "unverified": "not compared"}
"""The words for ``header_incidence_status`` in the report."""


def incidence_lines(report):
    lines = []
    header_angle = report.get("header_incidence_deg")
    if header_angle is not None:
        state = str(report.get("header_incidence_status") or "unverified")
        lines.append(f"- recorded αi {header_angle:.9g}° compared with the angle used: "
                     f"{HEADER_STATES.get(state, state.replace('_', ' '))}")
    record = report.get("incidence_measurement")
    if not record:
        return lines
    lines.append("- incidence measurement: " + incidence_reason(record))
    methods = ("horizon", "specular", "yoneda") if report.get("procedure") == "gisaxs" else ("horizon", "specular")
    for method in methods:
        estimate = record.get(method)
        value = format_number(estimate["deg"], estimate["error_deg"]) + "°" if estimate else "unresolved"
        if method == "yoneda" and not record.get("critical_angle_deg"):
            value = "requires the critical angle of the material giving the band"
        if method == "yoneda" and record.get("yoneda_material"):
            material = record["yoneda_material"]
            wavelength = record["material_wavelength_angstrom"]
            optics = record.get("material_optics_error") or f"αc = {record['critical_angle_deg']:.5g}°"
            value += f" ({material}, λ = {wavelength:g} Å, {optics})"
        if estimate and estimate.get("position_px"):
            x, y = estimate["position_px"]
            value += f" at ({x:.2f}, {y:.2f}) px"
        if method == "specular" and estimate:
            beam = estimate.get("details", {}).get("direct_beam_px")
            if beam:
                value += f" relative to the calibrated direct beam at ({beam[0]:.2f}, {beam[1]:.2f}) px"
        if method == "horizon" and estimate:
            near = estimate.get("details", {}).get("near_beam_deg")
            if near is not None:
                value += (f" (from the full shadow trace; the trace near the beam alone would give {near:.3g}°, "
                          "not used)")
        lines.append(f"  - {method}: {value}")
    return lines
