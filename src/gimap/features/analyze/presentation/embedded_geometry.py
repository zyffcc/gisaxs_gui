"""Resolve geometry snapshots in projects and Analyze settings without overwriting local calibrations."""

from dataclasses import replace

from src.gimap.app.presentation.i18n import trf


def _scale_reference(record, old, name):
    if record and record.get("instrument_profile") == old:
        return {**record, "instrument_profile": name}
    return record


def embedded_geometry(settings, profiles, *, project=False):
    """Use the embedded calibration. A same-name profile is not proof of the same experiment."""
    saved, original = settings.profile, settings.profile_name
    if profiles is None or saved is None or not original:
        return settings, ""
    name, number = original, 1
    while True:
        stored = profiles.find(name)
        candidate = replace(saved, name=name, manual_only=True,
                            standard_calibration=_scale_reference(saved.standard_calibration, original, name))
        if stored is None:
            profiles.save(candidate)
            break
        if replace(stored, updated_at=saved.updated_at, manual_only=True) == candidate:
            if name == original:
                return settings, ""
            break
        number += 1
        name = f"{original} (project {number})" if project else f"{original} (settings {number})"

    if name == original:
        if not project:
            return settings, trf("Using geometry “{name}” from the settings file for this selection only.", name=name)
        return settings, trf("Using the project's geometry “{name}”. It will not be matched automatically to other frames.",
                             name=name)
    norm = settings.corrections.normalisation
    scale = _scale_reference(norm.standard_calibration, original, name)
    corrections = replace(settings.corrections, normalisation=replace(norm, standard_calibration=scale))
    if project:
        notice = trf("Using project geometry “{copy}”. The different local profile “{name}” is unchanged.",
                     copy=name, name=original)
    else:
        notice = trf("Using “{copy}” from the settings file ({distance} mm, λ {wavelength} Å). "
                     "Local “{name}” is unchanged.",
                     copy=name, name=original, distance=f"{saved.geometry.distance_m * 1000:.7g}",
                     wavelength=f"{saved.geometry.wavelength_angstrom:.7g}")
    return replace(settings, profile_name=name, profile=candidate, corrections=corrections), notice
