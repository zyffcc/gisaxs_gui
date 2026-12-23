"""The Analyze set-up as a file: everything needed to process new raw data the same way.

A settings file is JSON (``{"format": "gimap-analyze-settings", "version": 1, …}``) with the
mode, the instrument profile (its name and its geometry, so the file also works on another
computer), αi, a beam-centre override, frame summing, the corrections (gap guard, hot/dead
pixels, masks drawn or loaded, mirror filling, valid range, background), the GIWAXS cuts (band
widths, bins, x axis, ring window, custom sector, q box, cut regions), the GISAXS cut positions and the person's
GISAXS cuts (in q),
whether a series is cut where the frame on screen is (``pin_series_cuts``) and, optionally, the
batch-export choices. Paths are stored as they are; a mask or background
file that no longer exists is reported when the file is loaded.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from dataclasses import fields as _fields
from typing import Any, Mapping, Optional

from src.gimap.shared.geometry import InstrumentProfile
from src.gimap.shared.material_optics import MATERIALS
from src.gimap.shared.geometry.sample_roll_record import measurement_record
from src.gimap.shared.version import SOFTWARE as RELEASE

from ..domain import (
    Corrections,
    Normalisation,
    GisaxsCutSettings,
    GiwaxsSettings,
    QBox,
    Sector,
    X_AXIS_Q,
    X_AXIS_TWO_THETA,
)
from ..domain.corrections import CRITICAL_SETTINGS
from ..domain.mask_edits import mask_edit_from_record, mask_edit_record
from .cut_regions import region_to_dict, regions_from_dicts
from .gisaxs_cuts import cut_to_dict, cuts_from_dicts
from .models import AUTO, MODES
from .incidence_record import checked_incidence_record
from .use_cases import SOFTWARE

NORMALISATION_FIELDS = tuple(item.name for item in _fields(Normalisation))

SETTINGS_FORMAT = "gimap-analyze-settings"
SETTINGS_VERSION = 1


@dataclass(frozen=True)
class AnalyzeSettings:
    mode: str = AUTO
    profile_name: Optional[str] = None
    profile: Optional[InstrumentProfile] = None
    incidence_deg: Optional[float] = None
    beam_center: Optional[tuple[float, float]] = None
    beam_center_shape: Optional[tuple[int, int]] = None
    """The (rows, columns) of the frames the beam centre was set on (``None``: every frame)."""
    sum_count: int = 1
    corrections: Corrections = field(default_factory=Corrections)
    giwaxs: GiwaxsSettings = field(default_factory=GiwaxsSettings)
    gisaxs: GisaxsCutSettings = field(default_factory=GisaxsCutSettings)
    export: Optional[dict] = None
    """Batch-export choices (``BatchChoices.to_dict``), when saved with them."""
    pin_series_cuts: Optional[bool] = None
    """One cut for every frame of a series (``False``: the cut is found again in every frame); ``None``: not said
    (a file written before the pin existed) — loading it leaves the pin in force as it is."""

    sample_roll_deg: Optional[float] = None
    sample_roll_measurement: Optional[dict] = field(default=None, hash=False)
    incidence_measurement: Optional[dict] = field(default=None, hash=False)
    incidence_locked: bool = False
    yoneda_critical_deg: Optional[float] = None
    yoneda_material: Optional[str] = None


def _pair(value) -> Optional[tuple[float, float]]:
    if value is None:
        return None
    first, second = value
    return float(first), float(second)


def _shape(value) -> Optional[tuple[int, int]]:
    if not value:
        return None
    rows, columns = value
    return int(rows), int(columns)


def _optional_float(value) -> Optional[float]:
    return None if value is None else float(value)


def settings_record(settings: AnalyzeSettings) -> dict[str, Any]:
    corrections, giwaxs, gisaxs = settings.corrections, settings.giwaxs, settings.gisaxs
    sector, box = giwaxs.sector, giwaxs.box
    record: dict[str, Any] = {
        "format": SETTINGS_FORMAT,
        "version": SETTINGS_VERSION,
        "software": SOFTWARE,
        "software_version": RELEASE,  # the release that wrote it; ``software`` names the record format
        "mode": settings.mode,
        "profile_name": settings.profile_name,
        "profile": settings.profile.to_dict() if settings.profile is not None else None,
        "incidence_deg": settings.incidence_deg,
        "incidence_measurement": settings.incidence_measurement,
        "incidence_locked": settings.incidence_locked,
        "yoneda_critical_deg": settings.yoneda_critical_deg,
        "yoneda_material": settings.yoneda_material,
        "sample_roll_deg": settings.sample_roll_deg,
        "sample_roll_measurement": settings.sample_roll_measurement,
        "beam_center_px": list(settings.beam_center) if settings.beam_center is not None else None,
        "beam_center_shape_px": list(settings.beam_center_shape) if settings.beam_center_shape else None,
        "sum_frames": int(settings.sum_count),
        "corrections": {
            "gap_guard_px": int(corrections.gap_guard_px),
            "bad_pixels": bool(corrections.bad_pixels),
            "mirror_fill": bool(corrections.mirror_fill),
            "minimum": corrections.minimum,
            "maximum": corrections.maximum,
            "dark_path": corrections.dark_path,
            "dark_frame": int(corrections.dark_frame),
            "dark_scale": float(corrections.dark_scale),
            "background_path": corrections.background_path,
            "background_frame": int(corrections.background_frame),
            "background_scale": float(corrections.background_scale),
            "background_scale_auto": bool(corrections.background_scale_auto),
            "background_transmission": corrections.background_transmission,
            "flat_field_path": corrections.flat_field_path,
            "background_dark_scale": corrections.background_dark_scale,
            "background_already_dark_subtracted": corrections.background_already_dark_subtracted,
            "flat_already_dark_subtracted": corrections.flat_already_dark_subtracted,
            "flat_field_floor": corrections.flat_field_floor,
            "counts_per_adu": corrections.counts_per_adu,
            "offset_adu": corrections.offset_adu,
            "error_model": corrections.error_model,
            "sigma_path": corrections.sigma_path,
            "use_profile_response": corrections.use_profile_response,
            "pooled_scatter": corrections.pooled_scatter,
            "poisson_variance": corrections.poisson_variance,
            "normalisation": asdict(corrections.normalisation),
            "lorentz": bool(corrections.lorentz),
            "lorentz_band_px": corrections.lorentz_band_px,
            "orientation_min_exit_deg": corrections.orientation_min_exit_deg,
            "orientation_polarization": corrections.orientation_polarization,
            "orientation_radial_sampling": corrections.orientation_radial_sampling,
            "mask_path": corrections.mask_path,
            "mask_shapes": [mask_edit_record(edit) for edit in corrections.mask_shapes],
            "solid_angle": bool(corrections.solid_angle),
            "polarization": corrections.polarization,
            "film_thickness_nm": corrections.film_thickness_nm,
            "film_delta": corrections.film_delta,
            "film_beta": corrections.film_beta,
            "film_cif_path": corrections.film_cif_path,
            "attenuation_length_um": corrections.attenuation_length_um,
            "critical_angle_deg": corrections.critical_angle_deg,
        },
        "giwaxs": {
            "in_plane_half_width_deg": giwaxs.in_plane_half_width_deg,
            "out_of_plane_half_width_deg": giwaxs.out_of_plane_half_width_deg,
            "chi_q_window": list(giwaxs.chi_q_window) if giwaxs.chi_q_window is not None else None,
            "bins": giwaxs.bins,
            "x_axis": giwaxs.x_axis,
            "sector": None if sector is None else {
                "chi_min_deg": sector.chi_min_deg, "chi_max_deg": sector.chi_max_deg,
                "q_min": sector.q_min, "q_max": sector.q_max,
            },
            "box": None if box is None else {"q_parallel": list(box.q_parallel), "qz": list(box.qz)},
            "regions": [region_to_dict(region) for region in giwaxs.regions],
        },
        "gisaxs": {
            "horizontal_row": gisaxs.horizontal_row,
            **({"horizontal_qz": list(gisaxs.horizontal_qz)} if gisaxs.horizontal_qz is not None else {}),
            "horizontal_half_height_px": gisaxs.horizontal_half_height_px,
            "vertical_column": gisaxs.vertical_column,
            "vertical_half_width_px": gisaxs.vertical_half_width_px,
            "cuts": [cut_to_dict(cut) for cut in gisaxs.regions],
        },
    }
    if settings.pin_series_cuts is not None:  # (a set-up that does not know the pin says nothing of it)
        record["pin_series_cuts"] = bool(settings.pin_series_cuts)
    if settings.export is not None:
        record["export"] = dict(settings.export)
    return record


def settings_from_record(record: Any) -> AnalyzeSettings:
    """``AnalyzeSettings`` from a settings file (``ValueError`` says what is wrong)."""
    if not isinstance(record, Mapping) or record.get("format") != SETTINGS_FORMAT:
        raise ValueError("This is not a GIMaP Analyze settings file.")
    try:
        mode = record.get("mode") if record.get("mode") in MODES else AUTO
        profile = InstrumentProfile.from_dict(record["profile"]) if record.get("profile") else None
        values = record.get("corrections") or {}
        norm = values.get("normalisation") or {}
        corrections = Corrections(
            dark_path=values.get("dark_path") or None,
            dark_frame=int(values.get("dark_frame", 0)),
            dark_scale=float(values.get("dark_scale", 1.0)),
            normalisation=Normalisation(**{key: norm[key] for key in NORMALISATION_FIELDS if key in norm}),
            lorentz=bool(values.get("lorentz", False)),
            lorentz_band_px=float(values.get("lorentz_band_px", 2.0)),
            orientation_min_exit_deg=_optional_float(values.get("orientation_min_exit_deg")),
            orientation_polarization=bool(values.get("orientation_polarization", True)),
            orientation_radial_sampling=bool(values.get("orientation_radial_sampling", True)),
            background_path=values.get("background_path") or None,
            background_frame=int(values.get("background_frame", 0)),
            background_scale=float(values.get("background_scale", 1.0)),
            background_scale_auto=bool(values.get("background_scale_auto", False)),
            background_transmission=_optional_float(values.get("background_transmission")),
            flat_field_path=values.get("flat_field_path") or None,
            background_dark_scale=_optional_float(values.get("background_dark_scale")),
            background_already_dark_subtracted=bool(values.get("background_already_dark_subtracted", False)),
            flat_already_dark_subtracted=bool(values.get("flat_already_dark_subtracted", False)),
            flat_field_floor=float(values.get("flat_field_floor", 0.05)),
            counts_per_adu=float(values.get("counts_per_adu", 1.0)),
            offset_adu=float(values.get("offset_adu", 0.0)),
            error_model=values.get("error_model", "auto"),
            sigma_path=values.get("sigma_path") or None,
            use_profile_response=bool(values.get("use_profile_response", True)),
            pooled_scatter=bool(values.get("pooled_scatter", True)),
            poisson_variance=values.get("poisson_variance", "observed"),
            minimum=_optional_float(values.get("minimum")),
            maximum=_optional_float(values.get("maximum")),
            gap_guard_px=int(values.get("gap_guard_px", 0)),
            mask_path=values.get("mask_path") or None,
            mask_shapes=tuple(mask_edit_from_record(item) for item in values.get("mask_shapes") or ()),
            mirror_fill=bool(values.get("mirror_fill", False)),
            bad_pixels=bool(values.get("bad_pixels", True)),
            solid_angle=bool(values.get("solid_angle", False)),
            polarization=_optional_float(values.get("polarization")),
            film_thickness_nm=_optional_float(values.get("film_thickness_nm")),
            film_delta=_optional_float(values.get("film_delta")),
            film_beta=_optional_float(values.get("film_beta")),
            film_cif_path=values.get("film_cif_path") or None,
            attenuation_length_um=_optional_float(values.get("attenuation_length_um")),
            critical_angle_deg=_optional_float(values.get("critical_angle_deg")),
            critical_angle_source=CRITICAL_SETTINGS if _optional_float(values.get("critical_angle_deg")) else None,
        )
        values = record.get("giwaxs") or {}
        sector = values.get("sector")
        box = values.get("box")
        x_axis = values.get("x_axis") if values.get("x_axis") in (X_AXIS_Q, X_AXIS_TWO_THETA) else X_AXIS_Q
        giwaxs = GiwaxsSettings(
            in_plane_half_width_deg=float(values.get("in_plane_half_width_deg", 10.0)),
            out_of_plane_half_width_deg=float(values.get("out_of_plane_half_width_deg", 10.0)),
            chi_q_window=_pair(values.get("chi_q_window")),
            bins=None if values.get("bins") in (None, 0) else int(values["bins"]),
            x_axis=x_axis,
            sector=None if not sector else Sector(
                float(sector["chi_min_deg"]), float(sector["chi_max_deg"]),
                _optional_float(sector.get("q_min")), _optional_float(sector.get("q_max")),
            ),
            box=None if not box else QBox(_pair(box["q_parallel"]), _pair(box["qz"])),
            regions=tuple(regions_from_dicts(values.get("regions") or ())),
        )
        values = record.get("gisaxs") or {}
        gisaxs = GisaxsCutSettings(
            horizontal_row=_optional_float(values.get("horizontal_row")),
            horizontal_qz=_pair(values.get("horizontal_qz")),
            horizontal_half_height_px=float(values.get("horizontal_half_height_px", 2.5)),
            vertical_column=_optional_float(values.get("vertical_column")),
            vertical_half_width_px=float(values.get("vertical_half_width_px", 5.0)),
            regions=tuple(cuts_from_dicts(values.get("cuts"))),
        )
        export = record.get("export")
        yoneda_critical = _optional_float(record.get("yoneda_critical_deg"))
        if yoneda_critical is not None and not 0 < yoneda_critical < 90:
            raise ValueError("The Yoneda critical angle must be between 0 and 90 degrees.")
        material = record.get("yoneda_material")
        if material is not None and material not in MATERIALS:
            raise ValueError("Unknown Yoneda material.")
        return AnalyzeSettings(
            mode=mode,
            profile_name=record.get("profile_name") or (profile.name if profile is not None else None),
            profile=profile,
            incidence_deg=_optional_float(record.get("incidence_deg")),
            incidence_measurement=checked_incidence_record(record.get("incidence_measurement")),
            incidence_locked=bool(record.get("incidence_locked", False)),
            yoneda_critical_deg=yoneda_critical,
            yoneda_material=material,
            sample_roll_deg=_optional_float(record.get("sample_roll_deg")),
            sample_roll_measurement=measurement_record(record.get("sample_roll_measurement")),
            beam_center=_pair(record.get("beam_center_px")),
            beam_center_shape=_shape(record.get("beam_center_shape_px")),
            sum_count=max(1, int(record.get("sum_frames", 1))),
            corrections=corrections,
            giwaxs=giwaxs,
            gisaxs=gisaxs,
            export=dict(export) if isinstance(export, Mapping) else None,
            pin_series_cuts=None if record.get("pin_series_cuts") is None else bool(record["pin_series_cuts"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"The settings file is not valid: {exc}") from exc


CHANGE_WORDS = (
    (("profile_name", "profile"), "geometry"), (("mode",), "technique"),
    (("incidence_deg", "incidence_measurement", "incidence_locked"), "incidence angle αi"),
    (("sample_roll_deg", "sample_roll_measurement"), "sample roll ψ"),
    (("beam_center_px", "beam_center_shape_px"), "beam centre"), (("sum_frames",), "Sum N"),
    (("yoneda_critical_deg", "yoneda_material"), "Yoneda critical angle"),
)
"""The words of the settings a change of which ``settings_changes`` names, in this order."""
CORRECTION_WORDS = ((("mask_path", "mask_shapes"), "mask"), (("normalisation",), "normalisation"))


def settings_changes(before: dict[str, Any], after: dict[str, Any]) -> list[tuple[str, str]]:
    """What differs between two settings records (``settings_record``): ``(word, detail)``, the word ``geometry``,
    ``mask``, ``corrections``, ``cuts``…, the detail the two profiles of a geometry from another (else "")."""
    changed = {key for key in set(before) | set(after) if before.get(key) != after.get(key)}
    words = []
    for keys, word in CHANGE_WORDS:
        if changed & set(keys):
            names = before.get("profile_name"), after.get("profile_name")
            words.append((word, f"{names[0]} → {names[1]}" if word == "geometry" and all(names)
                          and names[0] != names[1] else ""))
    old, new = before.get("corrections") or {}, after.get("corrections") or {}
    differ = {key for key in set(old) | set(new) if old.get(key) != new.get(key)}
    for keys, word in CORRECTION_WORDS:
        if differ & set(keys):
            words.append((word, ""))
            differ -= set(keys)
    if differ:
        words.append(("corrections", ""))
    if changed & {"giwaxs", "gisaxs", "pin_series_cuts"}:
        words.append(("cuts", ""))
    known = {key for keys, _word in CHANGE_WORDS for key in keys} | {"corrections", "giwaxs", "gisaxs",
                                                                       "pin_series_cuts"}
    words += [(key.replace("_", " "), "") for key in sorted(changed - known)]
    return words


__all__ = ["AnalyzeSettings", "SETTINGS_FORMAT", "settings_changes", "settings_from_record", "settings_record"]
