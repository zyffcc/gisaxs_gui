"""Measure the sample orientation using only observed detector pixels."""

from dataclasses import replace

from src.gimap.shared.geometry.sample_roll import measure_sample_roll
from src.gimap.shared.material_optics import MATERIALS, SUBSTRATES, critical_angle_deg

from ..domain.frame_incidence import measure_incidence
from ..domain.intensity import film_absorption_on
from ..domain.mask_bitmap import bitmap_record
from .use_cases import AnalyzeFrame


def _observed_pixels(analysis, frame_source):
    data, valid = analysis.data, analysis.valid
    settings = analysis.corrections
    if analysis.kind == "giwaxs" and (settings.lorentz or settings.mirror_fill or film_absorption_on(settings)):
        # These corrections depend on the assumed surface normal. Restore the measured
        # pixels hidden or altered by them, retaining the user's flat, dark and mask.
        reducer = AnalyzeFrame(frame_source, None)
        data, valid, _ = reducer.measured_orientation_pixels(
            vars(analysis), replace(settings, film_thickness_nm=None, attenuation_length_um=None,
                                    film_delta=None, film_beta=None, film_cif_path=None),
            analysis.geometry, analysis.raw_data, analysis.raw_valid, analysis.path.name,
            bitmap_record(analysis.drawn_mask, analysis.shape),
        )
    return data, valid


def measure_frame_roll(analysis, frame_source):
    data, valid = _observed_pixels(analysis, frame_source)
    return measure_sample_roll(data, analysis.geometry, valid=valid, technique=analysis.kind)


def _material_angle(material, wavelength_angstrom):
    if material not in MATERIALS:
        raise ValueError(f"Unknown Yoneda material {material!r}.")
    try:
        return critical_angle_deg(material, wavelength_angstrom / 10.), None
    except ValueError:
        return 0., "The photon energy is outside the tabulated material range of 4.9–30 keV."


def _material_angles(wavelength_angstrom) -> dict:
    """αc of every substrate of the table at this wavelength (none outside the table's energies); a polymer only
    when it is the chosen material."""
    found = {}
    if not wavelength_angstrom or not wavelength_angstrom > 0:
        return found
    for key in SUBSTRATES:
        try:
            found[key] = critical_angle_deg(key, wavelength_angstrom / 10.)
        except ValueError:
            continue
    return found


def measure_frame_angles(analysis, frame_source, *, critical_angle_deg=None, roll_deg=None,
                         use_resolved_roll=False, fallback_roll_deg=None, yoneda_material=None, assume_fibre_normal=False):
    """Absolute roll and incidence with the same measured pixels, dark, flat and mask."""
    data, valid = _observed_pixels(analysis, frame_source)
    roll = measure_sample_roll(data, analysis.geometry, valid=valid, technique=analysis.kind,
                               assume_fibre_normal=assume_fibre_normal)
    if roll_deg is None:
        use_measured = roll.significant or (use_resolved_roll and roll.deg is not None)
        if fallback_roll_deg is None:
            fallback_roll_deg = analysis.geometry.sample_roll_deg
        roll_deg = roll.deg if use_measured else fallback_roll_deg
    material = yoneda_material if critical_angle_deg is None and analysis.kind == "gisaxs" else None
    wavelength = analysis.geometry.wavelength_angstrom
    if material:
        critical_angle_deg, material_error = _material_angle(material, wavelength)
    incidence = measure_incidence(data, analysis.geometry, valid=valid, technique=analysis.kind,
                                  roll_deg=roll_deg, critical_angle_deg=critical_angle_deg,
                                  alternatives=_material_angles(wavelength) if analysis.kind == "gisaxs" else None)
    if material:
        incidence = replace(incidence, yoneda_material=material, material_wavelength_angstrom=wavelength,
                            material_optics_error=material_error)
    return roll, incidence
