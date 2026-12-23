"""What an export says about its frame: the name of its files, the record beside them, the curve for Fitting.

**One way to number a frame.** A frame of a source that holds several is counted from 1 wherever a person
reads it — headers (``# frame: 4 of 12 (index 3)``), column heads, picture titles, records (``"frame"``), all
through ``ports.frame_label`` — and by its 0-based index in file names (``_frame0003``): those are identifiers
that scripts and Fitting's listings already rely on, and ``README.txt`` of a batch says so.

**One name for a source.** A set of module files (one file per detector module, each with every frame) is
named by its scan, without the module number (``ports.source_stem``: ``scan_00007_m01.nxs`` →
``scan_00007``), and the record lists every file the frame was read from (``source_files``).

**The curve for Fitting** (``fit_input_curve``) is always q in Å⁻¹: the whole horizontal cut with signed qy
for GISAXS, the I(q) for GIWAXS — also when the I(q) is shown against 2θ.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from src.gimap.shared.events import stamp_seconds
from src.gimap.shared.figures import gap_ranges
from src.gimap.shared.file_digest import input_digests
from src.gimap.shared.geometry.header_check import incidence_evidence
from src.gimap.shared.geometry.calibration_origin import origin_of
from src.gimap.shared.geometry.poni import UNVERIFIED_RINGS
from src.gimap.shared.geometry.q_inverse import q_of_positions
from src.gimap.shared.methods_text import mask_edits_in_effect
from src.gimap.shared.signed_cut import FIT_HALVES
from src.gimap.shared.version import SOFTWARE as RELEASE

from ..domain import (
    GISAXS,
    GIWAXS,
    Curve,
    describe_intensity_corrections,
    has_intensity_corrections,
    q_from_two_theta,
)
from ..domain.background_scale import record_line as background_line
from ..domain.gisaxs import QY_SAMPLING, exit_angle_deg_at_row
from ..domain.mask_edits import MaskImage, mask_edit_record
from .batch_names import with_suffix
from .flat_detector import flat_detector_record
from .frame_preprocessing import floating, photon_counts
from .incidence_record import nominal_incidence
from .models import FrameAnalysis
from .ports import frame_label, source_name, source_stem
from .record_values import plain as _plain
from .reduction_inputs import source_files

SOFTWARE = "GIMaP Analyze 1"
"""``software`` of Analyze's records: the name of the record format, not the release (``software_version``)."""
Q_LABEL = "q (Å⁻¹)"
GEOMETRY_CONVENTION = (
    "canonical pixel-corner frame, row 0 at top, beam centre = direct beam; "
    "kinematic (vacuum) grazing-incidence q of a flat detector, tilted by pyFAI's rotations rot1-rot3 of the "
    "geometry (all 0: perpendicular to the beam); q_z inside the film when geometry.critical_angle_deg is above 0 "
    "(refraction, pixels below it left out), Å⁻¹. Positive sample_roll_deg tilts the surface normal toward "
    "laboratory right about the incident beam before the incidence rotation"
)
"""``geometry_convention`` of the record: what the q values are (the detector tilt is ``geometry.rot1_rad`` …
``rot3_rad``; refraction only with ``geometry.critical_angle_deg`` above 0)."""
POISSON, PIXEL_SCATTER, SCALED_POISSON = "poisson", "pixel_scatter", "scaled_poisson"
"""Established record names for the Poisson and pixel scatter estimators."""
MERGE_RULE = (
    "a bin with fewer pixels than max(8, 10 % of the curve's median) is joined with its neighbours until the point "
    "has enough, never across a gap of more than 2.5 bin steps; the point has the pixel-weighted mean of "
    "the original q bin centres and intensities"
)
"""How the sparse bins of an I(q) are joined (``domain/binning.merge_sparse_bins``), for the record's ``binning``."""


def _guard_applied(analysis) -> dict:
    """A combined frame is not guarded again (its frames were, before combining): the record says the guard applied
    to it, 0 px, and where the frames' guard is, not the page's setting."""
    combined = (getattr(analysis, "metadata", None) or {}).get("combined_positions")
    if not combined:
        return {}
    return {"gap_guard_px": 0, "gap_guard_note": "combined frame: each frame was guarded before combining "
                                                 "(combined_positions.gap_guard_px), not again"}


def _gaps(curve) -> dict:
    """``{"no_points_between": [[before, after], …]}`` where the curve has no point (``shared.figures.gap_ranges``:
    a detector gap, a masked range, the missing wedge), in the unit of its x; ``{}`` without a gap."""
    ranges = [[float(f"{low:.6g}"), float(f"{high:.6g}")] for low, high in gap_ranges(curve.x)]
    return {"no_points_between": ranges} if ranges else {}


def frame_stem(path: str | Path, source: Any = None, *, frame_index: int = 0, frame_count: int = 1,
               frame_total: int = 1) -> str:
    """The stem of every file exported of one frame: the source's name (``ports.source_stem``), ``_frameNNNN``
    (the 0-based index) when the source holds several frames, ``_sumK`` when K frames were summed."""
    stem = source_stem(path, source)
    if int(frame_count) > 1:
        stem += f"_frame{int(frame_index):04d}"
    if int(frame_total) > 1:
        stem += f"_sum{int(frame_total)}"
    return stem


def export_stem(analysis: FrameAnalysis) -> str:
    stem = frame_stem(analysis.path, analysis.metadata, frame_index=analysis.frame_index,
                      frame_count=analysis.frame_count, frame_total=analysis.frame_total)
    return with_suffix(stem, analysis.path, analysis.metadata, getattr(analysis, "batch_suffix", ""))


def frame_name_of(path: str | Path, source: Any = None, *, frame_index: int = 0, frame_count: int = 1,
                  summed: int = 0) -> str:
    """How a frame is called in tables, records and titles: the source, ``frame 4 of 12`` when it holds
    several, and how many further frames were summed with it."""
    name = source_name(path, source)
    if int(frame_count) > 1:
        name += " " + frame_label(frame_index, frame_count)
    return name + (f" (+{int(summed)} summed)" if summed else "")


def frame_name(analysis: FrameAnalysis) -> str:
    label = frame_name_of(analysis.path, analysis.metadata, frame_index=analysis.frame_index,
                          frame_count=int(analysis.frame_count or 1), summed=len(analysis.summed_frames or ()))
    return with_suffix(label, analysis.path, analysis.metadata, getattr(analysis, "batch_suffix", ""), stem=False)


def detector_title(analysis: FrameAnalysis) -> str:
    label = frame_name(analysis)
    metadata = analysis.metadata or {}
    counts = metadata.get("exposure_count_mismatch")
    if counts:
        what = "Total exposure" if analysis.summed_frames else "Exposure"
        label += f"\n{what} unknown ({counts[0]} times for {counts[1]} frames)"
    elif metadata.get("exposure_unit_assumed"):
        label += "\nExposure unit missing (seconds assumed)"
    return label


def frame_cuts(metadata: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """Where the automatic cuts of a frame were taken, from its record (``analysis_metadata``): the rows of the
    horizontal band and the columns of the vertical one (GISAXS), or the q window of the I(χ) ring (GIWAXS). A
    frame cut at the cut of a series also has ``series_cut`` (``{"frame": [file, index], …}``: the frame the cut
    is from, and which of its cuts it took) and the horizontal source ``series``."""
    metadata = metadata or {}
    markers = metadata.get("markers") or {}
    regions = {str(curve.get("key")): curve.get("region") or {} for curve in metadata.get("curves") or ()}
    cuts: dict[str, Any] = {}
    if metadata.get("measurement") == GISAXS:
        rows, columns = regions.get("horizontal", {}).get("rows"), regions.get("vertical", {}).get("columns")
        cuts["horizontal_rows"] = list(rows) if rows else None
        cuts["horizontal_source"] = markers.get("horizontal_source")
        cuts["vertical_columns"] = list(columns) if columns else None
        cuts["vertical_source"] = markers.get("vertical_source")
        if "gisaxs_cut" in regions.get("horizontal", {}):
            cuts["horizontal_qz_edges_A_inv"] = regions["horizontal"]["qz_edges"]
        band = markers.get("yoneda")
        other = band.get("other_alpha_f_deg") if isinstance(band, Mapping) else getattr(band, "other_alpha_f_deg", None)
        if other is not None:  # two Yoneda bands (a film and its substrate): the one not cut
            cuts["yoneda_second_band_alpha_f_deg"] = float(other)
        if "gisaxs_cut" in regions.get("vertical", {}):
            cuts["vertical_qy_edges_A_inv"] = regions["vertical"]["qy_edges"]
    elif metadata.get("measurement") in (GIWAXS, "transmission"):
        window = markers.get("chi_q_window")
        cuts["chi_q_window"] = [float(value) for value in window] if window else None
    if markers.get("specular_in_cut"):  # the reflected beam lies in the horizontal cut (Physics and Methods 8.7)
        cuts["specular_in_cut"] = _plain(markers["specular_in_cut"])
    if markers.get("series_cut"):
        cuts["series_cut"] = _plain(markers["series_cut"])
    return cuts


def recorded_region(analysis, curve):
    region = dict(curve.region or {})
    if (analysis.kind == GISAXS and curve.key in ("horizontal", "vertical") and "gisaxs_cut" not in region
            and "rows" in region and "columns" in region):
        top, bottom = region["rows"]
        left, right = region["columns"]
        corners = ("top_left", "top_right", "bottom_right", "bottom_left")
        qy, qz = q_of_positions(analysis.geometry, [left, right, right, left], [top, top, bottom, bottom])
        region["detector_corners_qy_qz_A_inv"] = dict(zip(corners, np.column_stack((qy, qz)).tolist()))
    return _plain(region)


def calibration_origin(analysis) -> Optional[str]:
    """Who picked the calibration of the frame's geometry (``shared/geometry/calibration_origin``): opened with the
    frames, chosen by the person or found automatically; ``None`` without one."""
    resolution = getattr(analysis, "resolution", None)
    if resolution is None:
        return None
    return origin_of(resolution.how, getattr(resolution.profile, "source", None))


PROFILE_ROLE = ("the instrument profile as saved; the frame was analysed with the geometry above, whose incidence "
                "angle and beam centre can differ from the profile's")
"""Said in the record's ``instrument_profile`` (a calibrant's profile has αi = 0 while the film's frame has its own)."""


def analysis_metadata(analysis: FrameAnalysis, *, curve_keys=None, with_reproduction=True) -> dict[str, Any]:
    """Provenance written next to exported curves."""
    reduction = analysis.reduction
    profile = analysis.resolution.profile
    loaded = analysis.metadata or {}
    reference, reference_source = nominal_incidence(analysis)
    record = {
        "software": SOFTWARE,
        "software_version": RELEASE,  # the release that wrote the record (``shared.version.SOFTWARE``)
        "source_file": str(analysis.path),
        "frame_index": analysis.frame_index,
        "frame_count": analysis.frame_count,
        "frame": frame_label(analysis.frame_index, max(1, int(analysis.frame_count or 1))),
        "summed_frames": [
            {"file": str(path), "frame_index": index} for path, index in analysis.summed_frames
        ],
        **({"combined_positions": dict(loaded["combined_positions"])} if loaded.get("combined_positions") else {}),
        "detector_name": analysis.detector_name,
        "frame_shape": list(analysis.shape),
        "measurement": analysis.kind,
        "geometry": (
            {**_plain(analysis.geometry), **_plain(flat_detector_record(getattr(analysis, "flat_detector", None)))}
            if analysis.geometry is not None else None
        ),
        **incidence_evidence(loaded, getattr(analysis.geometry, "incidence_deg", None)),
        "geometry_convention": GEOMETRY_CONVENTION,
        "sample_roll_measurement": getattr(analysis, "sample_roll_measurement", None),
        "incidence_measurement": getattr(analysis, "incidence_measurement", None),
        "geometry_resolution": {
            "method": analysis.resolution.how, "beam_center_source": analysis.resolution.center_source,
            "calibration_origin": calibration_origin(analysis),  # opened_with_frames, chosen or automatic_search
            "header_beam_center_px": _plain(analysis.resolution.header_center),
            "nominal_incidence_deg": reference, "nominal_incidence_source": reference_source,
            "incidence_preview": getattr(analysis, "incidence_preview", False),
        },
        "instrument_profile": {**profile.to_dict(), "role": PROFILE_ROLE} if profile is not None else None,
        "corrections": {**_plain(analysis.corrections), **_guard_applied(analysis),
                        "flat_field": flat_field_record(analysis),
                        "reference_dark": getattr(analysis, "reference_dark", None),
                        **({"background_scale_used": analysis.background_scale_used.record()}
                           if getattr(analysis, "background_scale_used", None) is not None else {})},
        "normalisation": None if getattr(analysis, "normalisation", None) is None else analysis.normalisation.to_record(),
        "header_values": _plain(getattr(analysis, "header_values", None) or {}),
        **({"exposure_count_mismatch": list(loaded["exposure_count_mismatch"])}
           if loaded.get("exposure_count_mismatch") else {}),
        **({"exposure_unit": "assumed_seconds_no_unit"} if loaded.get("exposure_unit_assumed") else {}),
        "intensity_corrections": (
            describe_intensity_corrections(analysis.corrections) if analysis.kind == GIWAXS else None
        ),
        **({"correction_spread": analysis.correction_spread.record()}  # what the corrections left off would change
           if getattr(analysis, "correction_spread", None) is not None else {}),
        "bad_pixels_left_out": None if analysis.bad_pixels is None else {
            "hot": analysis.bad_pixels.hot_count, "dead": analysis.bad_pixels.dead_count,
            "defective_line_pixels": analysis.bad_pixels.line_count,
        },
        "module_gaps_left_out": (analysis.metadata or {}).get("module_gaps"),
        "user_mask_before_corrections": analysis.user_mask_coverage,
        "gap_guard_left_out": getattr(analysis, "gap_guard_record", None),
        "drawn_mask_pixels": None if analysis.drawn_mask is None else int(analysis.drawn_mask.sum()),
        "pixels_filled_from_mirror": None if analysis.filled_pixels is None else int(analysis.filled_pixels.sum()),
        "markers": _plain(reduction.markers) if reduction is not None else {},
        "curves": [
            {"key": curve.key, "title": curve.title, "x_label": curve.x_label, "y_label": curve.y_label,
             "points": int(len(curve.x)), "region": recorded_region(analysis, curve), **_gaps(curve)}
            for curve in (reduction.curves if reduction is not None else ())
        ],
        "messages": list(analysis.messages),
        "error_model": error_model(analysis),
        "binning": binning(analysis),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),  # UTC, when the record was written
    }
    if profile is not None and UNVERIFIED_RINGS in (profile.source or ""):
        record["geometry_status"] = "unverified"  # a calibration fewer than two rings confirmed (``poni``)
    if getattr(analysis, "calibrated_curve_unit", None) is not None:
        record["output_intensity_unit"] = analysis.calibrated_curve_unit
    if getattr(analysis, "reference_peak_scale", None) is not None:
        record["reference_peak_scale"] = analysis.reference_peak_scale
    files = source_files(analysis.path, loaded)
    corrections = analysis.corrections
    mask_sources = [corrections.mask_path] if corrections.mask_path else []
    for edit in corrections.mask_shapes:
        mask_sources.extend(edit.sources)
        if isinstance(edit, MaskImage):
            mask_sources.append(edit.path)
    record["corrections"]["mask_shapes"] = [mask_edit_record(edit) for edit in corrections.mask_shapes]
    record["corrections"]["mask_sources"] = list(dict.fromkeys(mask_sources))
    if files:  # a set of module files, a master with its data files: every file the frame was read from
        record["source_files"] = files
    if loaded.get("layout"):  # NeXus / HDF5: what the source is, which dataset, how the image was turned
        record["source_layout"] = {
            "kind": loaded.get("layout"), "summary": loaded.get("layout_summary"),
            "dataset": loaded.get("dataset_path"), "transformations": _plain(loaded.get("transformations") or []),
        }
    if getattr(analysis, "request", None) is not None and reduction is not None:
        inputs = {**analysis.frame_files, **analysis.correction_files, **analysis.geometry_files}
        if with_reproduction:
            from .reduction_record import reduction_record
            record["reproduction"] = reduction_record(analysis, inputs, curve_keys)
        record["input_sha256"] = [{"file": Path(ref["path"]).name, "sha256": ref["sha256"]} for ref in inputs.values()]
    else:
        references = [corrections.dark_path, corrections.background_path, corrections.flat_field_path]
        if analysis.kind == GIWAXS and corrections.film_cif_path:
            references.append(corrections.film_cif_path)
        if getattr(analysis, "error_model_used", None) == "sigma" or any(
            curve["region"].get("error_model") == "sigma_frame" for curve in record["curves"]
        ):
            references.append(corrections.sigma_path)
        record["input_sha256"] = input_digests(
            [*(files or [analysis.path]), *(path for path, _ in analysis.summed_frames or ()), *mask_sources,
             *(path for path in references if path)])
    return record


def flat_field_record(analysis: FrameAnalysis) -> Optional[dict[str, Any]]:
    """The flat field the frame was divided by — file, path, SHA-256, normalisation mean, floor, pixels it leaves
    out, how it was applied — for the ``corrections`` block of the record; ``None`` without one."""
    use = getattr(analysis, "flat_field", None)
    return None if use is None else use.to_record()


def provenance_lines(record: Mapping[str, Any], written_by: str, settings: Optional[str] = None, *,
                     frame: bool = True) -> list[str]:
    """The lines above the columns of a curve or map file (without their ``#``), from the frame's record
    (``analysis_metadata``): the release, each input file by name and SHA-256, the frame and the geometry, so a
    table says where it came from also without its JSON record beside it. One writer for the command line's CSVs
    and the window's exports (``frame=False``: the file already has its own frame line)."""
    lines = [f"{RELEASE} ({written_by})" + (f"; settings and decisions in {settings}" if settings else "")]
    lines += [f"input: {item['file']} sha256 {item['sha256']}" for item in record.get("input_sha256") or ()]
    if frame:
        lines.append(f"frame: {record.get('frame')}")
    geometry = record.get("geometry")
    if geometry:
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, math.cos(geometry.get("rot1_rad") or 0.0)
                                                    * math.cos(geometry.get("rot2_rad") or 0.0)))))
        critical = float(geometry.get("critical_angle_deg") or 0.0)
        source = str((record.get("corrections") or {}).get("critical_angle_source") or "")  # (where α_c came from)
        roll = float(geometry.get("sample_roll_deg") or 0.0)
        lines.append(
            f"geometry: distance {geometry['distance_m'] * 1e3:.4f} mm, direct beam ({geometry['beam_center_x_px']:.3f}, "
            f"{geometry['beam_center_y_px']:.3f}) px, wavelength {geometry['wavelength_angstrom']:.6g} A, "
            f"alpha_i {geometry['incidence_deg']:.4g} deg, sample roll {roll:.4g} deg, detector tilt {tilt:.4g} deg" + (
                f", q_z refracted, alpha_c {critical:.4g} deg" + (f" ({source})" if source else "")
                if critical > 0.0 else ""))
        if (record.get("geometry_resolution") or {}).get("incidence_preview"):
            lines[-1] += ", PREVIEW: incidence unknown, 0 deg assumed"
        if record.get("geometry_status") == "unverified":
            lines[-1] += ", geometry: unverified"
        if record.get("incidence_carried_from_folder"):
            lines[-1] += f", alpha_i carried over from {record['incidence_carried_from_folder']} (not confirmed)"
    return lines + mask_lines(record) + intensity_lines(record)


def mask_lines(record: Mapping[str, Any]) -> list[str]:
    """What was masked, from the record: the user mask's pixels and share and each of its edits in short (traced
    shadows, q ranges, value rules, regions drawn, a mask image by name), and the bad pixels left out."""
    corrections, parts = record.get("corrections") or {}, []
    pixels, shape = record.get("drawn_mask_pixels") or 0, record.get("frame_shape") or ()
    image, edits = mask_edits_in_effect(corrections)  # (a Clear removes what came before it, the image too)
    if image:
        parts.append(f"mask image {Path(str(corrections['mask_path'])).name}")
    drawn = restored = 0
    own = image or any(edit.get("origin") not in ("beam_stop", "edge_shadow") for edit in edits)
    for edit in edits:
        kind, origin, value = edit.get("kind"), edit.get("origin"), edit.get("value")
        restore = " (restored)" if edit.get("mode") == "include" else ""
        if kind == "image" and edit.get("path"):
            parts.append(f"mask image {Path(str(edit['path'])).name}")
        elif origin == "beam_stop":
            parts.append("beam stop traced in the frame")
        elif origin == "edge_shadow":
            parts.append("shadow at the detector edge traced in the frame")
        elif kind == "q_annulus" and edit.get("points") and len(edit["points"][0]) == 2:
            low, high = sorted(float(v) for v in edit["points"][0])
            parts.append(f"|q| {low:.4g}-{high:.4g} A^-1{restore}")
        elif kind in ("above", "below", "saturated") and value is not None:
            parts.append(f"{kind} {float(value):g}" + (" x median" if edit.get("relative") else ""))
        elif kind == "negative":
            parts.append("negative")
        elif kind in ("grow", "shrink") and value is not None:
            parts.append(f"{kind} {float(value):g} px")
        elif kind in ("invert", "eraser"):
            parts.append(kind)
        elif restore:
            restored += 1
        else:
            drawn += 1
    if drawn:
        parts.append(f"{drawn} drawn region" + ("s" if drawn != 1 else ""))
    if restored:
        parts.append(f"{restored} drawn region" + ("s" if restored != 1 else "") + " restored")
    lines, size = [], math.prod(shape) if shape else 0
    if pixels:  # (a user mask that leaves nothing out: no line)
        share = f" ({100 * pixels / size:.2g} % of the detector)" if size else ""
        label = "user mask" if own or not parts else "mask traced in the frame"
        lines.append(f"{label}: {int(pixels)} px{share}" + (": " + "; ".join(parts) if parts else ""))
    bad = record.get("bad_pixels_left_out") or {}
    found = {key: int(bad.get(key) or 0) for key in ("hot", "dead", "defective_line_pixels")}
    if any(found.values()):
        lines.append(f"bad pixels left out: {found['hot']} hot, {found['dead']} dead, "
                     f"{found['defective_line_pixels']} in defective lines")
    return lines


def intensity_lines(record: Mapping[str, Any]) -> list[str]:
    """What was subtracted from and divided into the intensities, from the record: the dark frame and the
    normalisation with each of its terms and where it came from (none of them: no line)."""
    lines = []
    corrections = record.get("corrections") or {}
    if corrections.get("dark_path"):
        lines.append(f"dark frame: {Path(str(corrections['dark_path'])).name} (index {int(corrections.get('dark_frame') or 0)}) "
                     f"x {float(corrections.get('dark_scale', 1.0)):g}, subtracted before the background")
    used = corrections.get("background_scale_used")
    if corrections.get("background_path") and used:
        lines.append(background_line(used, Path(str(corrections["background_path"])).name,
                                     int(corrections.get("background_frame") or 0)))
    reference = corrections.get("reference_dark")
    if reference:
        lines.append(f"background dark scale: {reference['background_dark_scale']:g} ({reference['source']})")
    model = record.get("error_model")
    if model:
        def estimator(name):
            if name in (POISSON, SCALED_POISSON):
                return f"{name}, {corrections.get('poisson_variance', 'observed')} sample shot variance"
            if name == PIXEL_SCATTER and corrections.get("pooled_scatter"):
                return f"{name}, pooled below 10 pixels"
            return name

        ring = next(((c.get("region") or {}).get("error_model") for c in record.get("curves") or ()
                     if c.get("key") == "azimuthal"), None)
        if ring and ring != model:
            lines.append(f"radial and sector error model: {estimator(model)}")
            lines.append(f"ring orientation error model: {estimator(ring)}")
        else:
            lines.append(f"error model: {estimator(model)}")
    if record.get("exposure_unit") == "assumed_seconds_no_unit":
        lines.append("header exposure: seconds assumed, unit missing. Check the original acquisition log.")
    if record.get("exposure_count_mismatch"):
        count, total = record["exposure_count_mismatch"]
        lines.append(f"header exposure unavailable: {count} times for {total} frames")
    norm = record.get("normalisation")
    if norm:
        terms = ", ".join(f"{key} {item['value']:.6g} ({item['source']})" for key, item in norm.items()
                          if isinstance(item, Mapping) and "value" in item and "source" in item)
        unit = norm["intensity_unit"]
        if record.get("reference_peak_scale") is not None:
            unit = (f"relative after reference-peak scaling by {record['reference_peak_scale']:.8g}; "
                    f"before reference-peak scaling: {unit}")
        lines.append(f"intensity: {unit}; normalised I = A_abs*I/(t_exp*M*T*d), factor {norm['factor']:.6g}"
                     f" ({terms}); sigma scaled by the same factor")
    return lines


def error_model(analysis: FrameAnalysis) -> Optional[str]:
    """Describe the estimator used for the reduced curves, including supplied σ and propagated references."""
    if analysis.reduction is None:
        return None
    model = getattr(analysis, "error_model_used", None)
    if model == "sigma":
        return "sigma_frame"
    if model == "scatter" or (model is None and not photon_counts(
        analysis.metadata, analysis.corrections, mirror_filled=getattr(analysis, "filled_pixels", None) is not None
    )):
        return PIXEL_SCATTER
    propagated = analysis.intensity_scale is not None or getattr(analysis, "extra_variance", None) is not None
    return SCALED_POISSON if propagated else POISSON


def binning(analysis: FrameAnalysis) -> Optional[dict[str, Any]]:
    """How the curves were binned. GIWAXS: the radial bins (count, edges, width in q) and how sparse bins are
    joined (the number of points the I(q) kept), and the 1° bins of I(χ); GISAXS: one point per detector column
    or row. ``None`` without a reduction."""
    reduction = analysis.reduction
    if reduction is None:
        return None
    if analysis.kind == GISAXS:
        return {"cuts": "one point per detector column (horizontal cut) or row (vertical cut): the mean of the "
                        "band's valid pixels", "merge": "none"}
    radial = (reduction.markers or {}).get("radial_bins") or {}
    bins, edges = radial.get("bins"), radial.get("q_range")
    curve = reduction.curve("radial")
    return {
        "radial_bins": bins,
        "q_min": None if not edges else float(edges[0]), "q_max": None if not edges else float(edges[1]),
        "bin_width": float(edges[1] - edges[0]) / bins if bins and edges else None,
        "unit": Q_LABEL,
        "bins_chosen": None if not radial else (
            "auto: the q range over the q step of one pixel (99th percentile), 100 to 3000 bins" if radial.get("chosen") == "auto" else "set in Options"),
        "radial_points": None if curve is None else int(np.asarray(curve.x).size),
        "merge": "none (sum per original q bin)" if curve is not None and curve.region.get("aggregation") else MERGE_RULE,
        "chi_bin_deg": 1.0, "chi_merge": "none (the I(χ) bins are kept as they are)",
    }


def _for_fitting(curve: Curve, x=None, x_label: Optional[str] = None, title: Optional[str] = None) -> Curve:
    return Curve(
        "fit_input", curve.title if title is None else title, curve.x if x is None else x, curve.intensity,
        curve.sigma, curve.pixels, curve.x_label if x_label is None else x_label, curve.y_label, dict(curve.region),
    )


def fit_input_curve(analysis: FrameAnalysis) -> Optional[Curve]:
    """The curve handed to Fitting, always against q in Å⁻¹.

    GISAXS: the whole horizontal cut with signed qy — Fitting's q view shows
    the halves apart on |qy|, averages them or keeps one (fitting models are
    functions of |q|).  GIWAXS: the full I(q); shown against 2θ in Analyze, it
    is converted back (the same bins: q = 4π sin θ / λ).  ``None`` when there is
    nothing to fit.
    """
    reduction = analysis.reduction
    if reduction is None:
        return None
    if analysis.kind == GISAXS:
        curve = reduction.curve("horizontal")
        if curve is None or curve.is_empty:
            return None
        return _for_fitting(curve)
    curve = reduction.curve("radial")
    if curve is None or curve.is_empty:
        return None
    if curve.x_label.startswith("2θ") and analysis.geometry is not None:
        q = q_from_two_theta(np.asarray(curve.x, dtype=float), analysis.geometry.wavelength_angstrom)
        return _for_fitting(curve, q, Q_LABEL, curve.title.replace("I(2θ)", "I(q)"))
    return _for_fitting(curve)


def counting_model_why_not(analysis: FrameAnalysis, corrections) -> str:
    """Why the points of ``analysis`` are not plain photon counts with Poisson errors (``""``: they are)."""
    mirrored = getattr(analysis, "filled_pixels", None) is not None
    reasons = (
        (mirrored, "pixels were filled from the mirror side"),
        (corrections.error_model == "sigma", "the errors come from a σ frame"),
        (corrections.error_model == "scatter", "the errors come from the scatter of the pixels"),
        (corrections.error_model == "auto" and floating(analysis.metadata),
         "the frame holds floating-point values, not counts"),
        (bool(corrections.flat_field_path or corrections.dark_path or corrections.background_path),
         "a dark, background or flat-field frame was applied"),
        (not photon_counts(analysis.metadata, corrections, mirror_filled=mirrored),
         "the errors are not counting errors"),
        (analysis.intensity_scale is not None, "the intensities are scaled (normalisation)"),
        (corrections.counts_per_adu != 1 or corrections.offset_adu != 0, "the pixel values were converted from ADU"),
        (analysis.kind == GIWAXS and has_intensity_corrections(corrections),
         "the GIWAXS intensity corrections were applied"),
    )
    return next((reason for broken, reason in reasons if broken), "")


def fit_input_observation(analysis: FrameAnalysis, halves: Optional[str] = None) -> dict[str, Any]:
    """How the fit-input points were measured, for Fitting's counting-statistics contract.

    GISAXS cuts are native detector columns (one point per column, mean counts
    per pixel, Poisson σ); background subtraction, a floating-point
    (dark-subtracted) frame and mirror filling break the counting model — σ then
    comes from the scatter of the pixels (``frame_preprocessing.photon_counts``,
    the same decision the cuts use) —, and so do a flat field and the GIWAXS
    intensity corrections (the values are no longer counts, though their σ still
    follows from the counts); a valid range acts as a threshold, and summed
    frames are recorded.

    ``halves`` — what a fit is to take of the GISAXS cut, chosen when the file was written (``mean`` /
    ``positive`` / ``negative``) — is recorded as ``"halves"``: Fitting starts with it. The file itself always
    holds both halves, signed. Anything else (``None``, the display choice ``both_abs``) and a GIWAXS I(q),
    which has no halves, leave the key out: Fitting decides.

    A frame of a source that holds several also says which: ``"frame_index"`` (0-based, as in the file name)
    and ``"frame_count"`` — what a series in Fitting needs to plot against the frame of the measurement. When the
    file says when the frame was measured, ``"timestamp"`` (as the file writes it) and ``"frame_time_s"`` (a time of
    each frame of a series; else, for a file that states its frame period, frame index × period, with
    ``"frame_time_from"``) are recorded too: Fitting's trend can then be drawn against time.
    ``"background_subtracted"``: a background frame was subtracted (Fitting's starting model then has no beam tail).
    ``"counting_model_why_not"``: why the points are not plain counts, when they are not.
    """
    corrections = analysis.corrections
    combined = (analysis.metadata or {}).get("combined_positions") or {}  # (its frames were guarded one by one)
    why_not_counts = counting_model_why_not(analysis, corrections)
    record = {
        "source": "native_detector_columns" if analysis.kind == GISAXS else "radial_bins",
        "file_format": analysis.path.suffix.lower().lstrip("."),
        "intensity_unit": ("counts_per_pixel" if getattr(analysis, "normalisation", None) is None
                           else getattr(analysis, "calibrated_curve_unit", None) or analysis.normalisation.unit),
        "counting_model_valid": not why_not_counts,
        "threshold_enabled": corrections.minimum is not None or corrections.maximum is not None,
        "gap_guard_px": int(combined.get("gap_guard_px", 0) if combined else corrections.gap_guard_px),
        "summed_frames": analysis.frame_total,
    }
    if why_not_counts:
        record["counting_model_why_not"] = why_not_counts
    if corrections.background_path:
        record["background_subtracted"] = True  # Fitting then starts without the beam tail (the frame held it)
    if analysis.kind != GISAXS:
        record["measurement"] = analysis.kind
    if analysis.kind == GIWAXS and corrections.lorentz:
        radial = analysis.reduction.curve("radial") if analysis.reduction is not None else None
        if radial is not None:
            record["intensity_unit"] = radial.y_label.removeprefix("I (").removesuffix(")")
            record["aggregation"] = radial.region.get("aggregation")
    if analysis.kind == GISAXS and getattr(analysis, "reduction", None) is not None:
        horizontal = analysis.reduction.curve("horizontal")
        if horizontal is not None and horizontal.region.get("selection") == "qz_pixel_centres":
            record["qz_band"] = {"edges_A_inv": list(horizontal.region["qz_edges"]),
                                 "selection": "pixel_centres", "pixels": int(sum(horizontal.pixels))}
    if analysis.kind == GISAXS and halves in FIT_HALVES:
        record["halves"] = halves
    wavelength = getattr(getattr(analysis, "geometry", None), "wavelength_angstrom", None)
    if analysis.kind == GISAXS and wavelength is not None and math.isfinite(wavelength) and wavelength > 0:
        record["wavelength_nm"] = float(wavelength) / 10
    incidence = getattr(getattr(analysis, "geometry", None), "incidence_deg", None)
    if analysis.kind == GISAXS and incidence is not None and math.isfinite(float(incidence)) and float(incidence) > 0:
        record["alpha_i_deg"] = float(incidence)  # the αi the q of the cut were computed with (a series fits one)
    count = int(getattr(analysis, "frame_count", 1) or 1)
    if count > 1:
        record["frame_index"], record["frame_count"] = int(getattr(analysis, "frame_index", 0)), count
    metadata = getattr(analysis, "metadata", None) or {}
    if metadata.get("timestamp"):
        record["timestamp"] = str(metadata["timestamp"])
    try:
        frame_time = float(metadata.get("frame_time_s"))
    except (TypeError, ValueError):
        frame_time = None
    if frame_time is not None and np.isfinite(frame_time):
        record["frame_time_s"] = frame_time
    elif count > 1:  # a multi-frame file without a clock per frame: frame × the frame period it states
        try:
            period = float(metadata.get("frame_period_s"))
        except (TypeError, ValueError):
            period = None
        summed = list(getattr(analysis, "summed_frames", None) or ())
        own = all(str(path) == str(getattr(analysis, "path", "")) for path, _index in summed)
        if period is not None and np.isfinite(period) and period > 0 and own:  # (frames of other files: no time)
            indices = [int(getattr(analysis, "frame_index", 0)), *(int(index) for _path, index in summed)]
            index, start = float(np.mean(indices)), stamp_seconds(str(metadata.get("timestamp") or ""))
            mean = f", the mean of the {len(indices)} summed frames" if summed else ""
            if start is not None:  # (the files of one run then line up)
                record["frame_time_s"] = start + index * period
                record["frame_time_from"] = (f"start time of the file + frame index x the frame period it states "
                                             f"({period:g} s){mean}, seconds since 1970-01-01")
            else:
                record["frame_time_s"] = index * period
                record["frame_time_from"] = (f"frame index x the frame period the file states ({period:g} s){mean}, "
                                             f"from the first frame of the file")
    return record


def horizontal_exit_angle(analysis: FrameAnalysis) -> Optional[float]:
    """The exit angle αf (°) of a GISAXS frame's horizontal cut, at the centre row of its band; ``None`` without a
    geometry or a horizontal cut. With αi and λ it gives the cut's q_z, which Fitting's Predict takes (level 3)."""
    reduction, geometry = analysis.reduction, getattr(analysis, "geometry", None)
    if analysis.kind != GISAXS or reduction is None or geometry is None:
        return None
    horizontal = reduction.curve("horizontal")
    region = getattr(horizontal, "region", None) or {}
    row = region.get("center_row")
    if row is None and region.get("rows"):
        row = 0.5 * (float(region["rows"][0]) + float(region["rows"][1]))
    if row is None:
        return None
    angle = float(exit_angle_deg_at_row(geometry, float(row)))
    return angle if math.isfinite(angle) else None


def fit_input_metadata(analysis: FrameAnalysis, metadata: Mapping[str, Any], halves: Optional[str] = None) -> dict[str, Any]:
    """The record of a fit input: ``fit_input_observation``; for GISAXS with its αi, also ``cut`` and the horizontal
    cut's ``alpha_f_deg`` (``horizontal_exit_angle``), so that Fitting knows the cut's geometry."""
    observation = fit_input_observation(analysis, halves)
    if analysis.kind == GISAXS:
        observation["qy_sampling"] = QY_SAMPLING
        exit_angle = horizontal_exit_angle(analysis)
        if exit_angle is not None and "alpha_i_deg" in observation:
            observation.update(cut="horizontal", alpha_f_deg=exit_angle)
    return {**metadata, "observation": observation}


def write_fit_input(writer, analysis: FrameAnalysis, destination: Path, halves: Optional[str],
                    horizontal_exit_deg: Optional[float], frame_time: Optional[Mapping[str, Any]] = None) -> Path:
    """Save a cut and its matching record, including the exit angle for a pair of cuts. ``frame_time``
    (``frame_time_s`` and ``frame_time_from``, from a constant time step) is recorded only when the frame's own
    record says nothing of when it was measured: a clock of the detector wins."""
    curve = fit_input_curve(analysis)
    if curve is None:
        raise ValueError("Nothing to fit: this frame has no usable curve.")
    path = Path(destination) / f"{export_stem(analysis)}_fit_input.dat"
    metadata = fit_input_metadata(analysis, analysis_metadata(analysis, curve_keys=["fit_input"]), halves)
    if horizontal_exit_deg is not None:
        metadata["observation"].update(cut="horizontal", alpha_f_deg=horizontal_exit_deg)
    observation = metadata["observation"]
    if frame_time and "frame_time_s" not in observation and "timestamp" not in observation:
        observation.update({key: frame_time[key] for key in ("frame_time_s", "frame_time_from") if key in frame_time})
    writer.write_record(path.with_suffix(".json"), {**metadata, "files": [path.name]})
    return writer.write_xy(curve, path, metadata)


def ring_correction_line(region: Mapping[str, Any]) -> str:
    """What the intensities of an exported I(χ) are divided by and what was left out, in words (the region JSON
    above it gives the numbers); "" for a curve that is not a ring profile."""
    if not region or "q_window" not in region:
        return ""
    factor = region.get("polarization")
    if factor is None:
        parts = ["not divided by a polarisation factor"]
    else:
        source = ", ".join(str(item) for item in (region.get("polarization_source"), region.get("polarization_line"))
                           if item)
        unpolarised = " (unpolarised: one value around the ring, so the shape of I(chi) is unchanged)"
        kind = unpolarised if float(factor) == 0.0 else ""
        parts = [f"divided by the polarisation factor of P = {float(factor):g}{kind}"
                 + (f", {source}" if source else "")]
    sampling = region.get("radial_sampling") or {}
    limits = sampling.get("factor_range")
    if limits:
        parts.append(f"each 1 deg bin divided by its radial-sampling factor ({limits[0]:.3g} to {limits[1]:.3g})")
    else:
        parts.append("no radial-sampling correction")
    if region.get("min_exit_deg") is not None:
        parts.append(f"pixels with alpha_f < {float(region['min_exit_deg']):g} deg left out")
    if region.get("tilt_solid_angle"):
        parts.append("divided by the solid angle of the tilted detector")
    return "I(chi) corrections: " + "; ".join(parts)


__all__ = [
    "GEOMETRY_CONVENTION", "MERGE_RULE", "PIXEL_SCATTER", "POISSON", "Q_LABEL", "SCALED_POISSON", "SOFTWARE",
    "analysis_metadata", "binning", "calibration_origin", "error_model", "export_stem", "fit_input_curve", "fit_input_metadata", "flat_field_record",
    "fit_input_observation", "write_fit_input", "frame_cuts", "frame_name", "frame_name_of", "frame_stem", "intensity_lines",
    "provenance_lines", "ring_correction_line",
    "source_files",
]
