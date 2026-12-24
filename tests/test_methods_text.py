"""The Methods paragraph of a frame's record (``shared/methods_text.py``): what it says, and what it never says.

The records are invented, in the shape of ``analysis_metadata``; one test exports a synthetic frame.
"""

from __future__ import annotations

import copy
import math
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.shared.methods_text import TEMPLATES, methods_text, render
from src.gimap.shared.version import REPOSITORY_URL

GIWAXS = {
    "software_version": "GIMaP v0.2.0", "measurement": "giwaxs", "detector_name": "Pilatus 1M",
    "frame_shape": [1043, 981], "source_file": "/data/beamtime_42/sample_A/film_0007.cbf",
    "summed_frames": [{"file": "/data/beamtime_42/sample_A/film_0008.cbf", "frame_index": 0}],
    "geometry": {"pixel_size_x_m": 172e-6, "pixel_size_y_m": 172e-6, "distance_m": 0.2845, "wavelength_angstrom": 1.0,
                 "incidence_deg": 0.15, "rot1_rad": 0.0, "rot2_rad": 0.0, "critical_angle_deg": 0.12,
                 "sample_roll_deg": 0.0},
    "geometry_resolution": {"incidence_preview": False},
    "instrument_profile": {"name": "beamline-x-hutch-2", "source": ".poni loaded: /calib/LaB6_0001.poni"},
    "corrections": {"dark_path": "/data/beamtime_42/dark_0001.cbf", "dark_scale": 1.0,
                    "background_path": "/data/beamtime_42/substrate_0003.cbf",
                    "background_scale_used": {"value": 3.0, "auto": True, "ratio": {"source": "exposure times"}},
                    "flat_field": {"path": "/calib/flat.edf"}, "mask_path": "/masks/beamstop_mask.tif",
                    "mask_shapes": [], "minimum": None, "maximum": None,
                    "normalisation": {"monitor": "header", "monitor_key": "I0"}},
    "intensity_corrections": {"solid_angle": "(D/r)^3", "polarization": {"factor": 0.95},
                              "film_absorption": {"thickness_nm": 300.0, "attenuation_length_um": 12.0}},
    "bad_pixels_left_out": {"hot": 3, "dead": 1, "defective_line_pixels": 0},
    "module_gaps_left_out": {"pixels": 33000},
    "drawn_mask_pixels": None, "pixels_filled_from_mirror": None,
    "normalisation": {"factor": 1e-6, "intensity_unit": "cm⁻¹",
                      "exposure_time_s": {"value": 20.0, "source": "header (exposure_time_s), 2 frames summed"},
                      "monitor": {"value": 5e4, "source": "header (I0, exposure-weighted mean of the 2 frames summed)"},
                      "transmission": {"value": 0.82, "source": "typed"},
                      "standard_calibration": {"standard": "glassy carbon"}},
    "error_model": "scaled_poisson",
    "binning": {"radial_bins": 1500, "q_min": 0.05, "q_max": 3.2},
    "curves": [{"key": "radial", "region": {"sector": "full"}}, {"key": "out_of_plane", "region": {"chi_deg": [0, 10]}},
               {"key": "in_plane", "region": {"chi_deg": [80, 90]}}, {"key": "region1", "region": {"chi_deg": [40, 50]}},
               {"key": "azimuthal", "region": {"q_window": [1.0, 1.05]}},
               {"key": "box_qz", "region": {"q_parallel": [-0.14, -0.06], "qz": [0.93, 1.06]}}],
    "markers": {},
}

GIWAXS_TEXT = (
    "Grazing-incidence wide-angle X-ray scattering (GIWAXS) patterns were recorded on a Pilatus 1M detector "
    "(981 × 1043 pixels of 172 µm) at a wavelength of 1 Å (12.398 keV), 284.5 mm from the sample, at an incidence "
    "angle of 0.15°. 2 frames were summed (total exposure 20 s). A dark frame was subtracted. A background frame "
    "scaled by the ratio of the two frames' exposure times (3) was subtracted. The intensities were divided by a flat "
    "field. The reduction left out 3 hot pixels, 1 dead pixel, the gaps between the detector modules and the pixels of "
    "a mask image. The intensities were corrected for the pixels' solid angle, the polarisation of the beam "
    "(horizontal fraction 0.95) and absorption in a 300 nm film (attenuation length 12 µm). q_z was calculated inside "
    "the film, with a critical angle of 0.12°, for the refracted incident and exit beams. The patterns were converted "
    "to q = (4π/λ) sin θ (2θ the scattering angle) and azimuthally averaged above the sample horizon into 1500 bins "
    "between 0.05 and 3.2 Å⁻¹. Sectors were averaged in the same way: an out-of-plane sector (|χ| = 0–10°), an "
    "in-plane sector (|χ| = 80–90°) and a region |χ| = 40–50°. The pixels of a q box q∥ = −0.14 to −0.06 Å⁻¹, "
    "q_z = 0.93–1.06 Å⁻¹ were averaged in the same way along |q|, q_z and q∥. The intensities were divided by the "
    "exposure time, the "
    "incident-flux monitor (I0) and the sample transmission (0.82). The intensities were put on an absolute scale with "
    "a calibrated standard and are given in cm⁻¹. The uncertainties are Poisson counting errors propagated to each "
    "point, including those of the subtracted frames and the scale factors. The data were reduced with GIMaP v0.2.0 "
    f"({REPOSITORY_URL})."
)


def test_a_giwaxs_record_gives_its_paragraph():
    assert methods_text(GIWAXS) == GIWAXS_TEXT
    assert methods_text(copy.deepcopy(GIWAXS)) == methods_text(GIWAXS)  # the same record, the same text


def test_bins_without_measured_pixels_are_said():
    """A curve with fewer points than bins (bins behind the beam stop, in gaps): the paragraph says how many hold
    pixels, so that 1500 bins and a curve of 1460 points do not look like a mistake."""
    record = copy.deepcopy(GIWAXS)
    record["curves"][0]["points"] = 1460
    text = methods_text(record)
    assert ("into 1500 bins between 0.05 and 3.2 Å⁻¹. 1460 of the bins hold measured pixels; the others (behind the "
            "beam stop, in detector gaps or masked) are left out.") in text
    record["curves"][0]["points"] = 1500  # every bin has pixels: nothing more said
    assert "hold measured pixels" not in methods_text(record)


def test_a_traced_beam_stop_is_named_as_such_and_a_drawn_mask_as_the_user_s():
    """Find beam stop (by hand or in a SAXS run) traces the shadow from the frame: its shape says so (``origin``),
    and the paragraph names it instead of calling it a user-defined mask."""
    from src.gimap.features.analyze.domain.mask_edits import MaskShape, mask_edit_from_record, mask_edit_record
    from src.gimap.features.analyze.presentation.bindings.methods_copy import in_chinese

    traced = MaskShape("polygon", ((0, 0), (10, 0), (10, 10)), origin="beam_stop")
    assert mask_edit_record(traced)["origin"] == "beam_stop" and mask_edit_from_record(mask_edit_record(traced)) == traced
    assert "origin" not in mask_edit_record(MaskShape("polygon", ((0, 0), (10, 0), (10, 10))))
    record = copy.deepcopy(GIWAXS)
    record["corrections"].update(mask_path=None, mask_shapes=[{"kind": "polygon", "origin": "beam_stop"}])
    record["drawn_mask_pixels"] = 2821
    text = methods_text(record)
    assert ("the shadow of the beam stop, traced in the frame as the pixels darker than a threshold and any thin dark "
            "lines of its holder") in text
    assert "user-defined mask" not in text
    assert "The mask traced in the frame covered 2821 pixels (0.28 % of the detector)." in text
    record["corrections"]["mask_shapes"].append({"kind": "rectangle", "origin": ""})
    assert "beam stop" in methods_text(record) and "one region drawn on the detector" in methods_text(record)
    assert "The user mask covered 2821 pixels" in methods_text(record)
    assert "束流挡块的阴影" in methods_text(record, in_chinese)


def test_the_user_mask_says_what_its_edits_left_out() -> None:
    """“the regions of a user-defined mask” told a reader nothing to repeat: the q ranges, value rules and the
    number of regions drawn are named (no file names), with the share of the detector; an edit that restores or
    grows pixels keeps the general phrase."""
    from src.gimap.features.analyze.presentation.bindings.methods_copy import in_chinese

    record = copy.deepcopy(GIWAXS)
    record["corrections"].update(mask_path=None, mask_shapes=[
        {"kind": "q_annulus", "points": [[0.02, 0.01]]}, {"kind": "above", "value": 1e6},
        {"kind": "below", "value": 0.2, "relative": True}, {"kind": "rectangle", "points": [[0, 0], [5, 5]]},
        {"kind": "polygon", "points": [[0, 0], [5, 0], [5, 5]]}])
    record["drawn_mask_pixels"] = 51160
    text = methods_text(record)
    assert ("the pixels at |q| = 0.01–0.02 Å⁻¹, the pixels above 1000000 counts, the pixels below 0.2 × the median and "
            "2 regions drawn on the detector.") in text
    assert "The user mask covered 51160 pixels (5 % of the detector)." in text
    assert "|q| = 0.01–0.02 Å⁻¹ 处的像素" in methods_text(record, in_chinese)
    record["corrections"]["mask_shapes"].append({"kind": "eraser", "points": [[1, 1]], "radius": 2})
    assert "the regions of a user-defined mask" in methods_text(record)


def test_what_a_clear_or_an_invert_did_to_the_mask_is_not_said_of_the_edits_before_it() -> None:
    """A Clear removes the edits before it and the mask image; after an Invert a traced shadow is what is kept, not
    what is left out; a mask that leaves no pixel out says nothing; with only a traced shadow, the share is the
    traced mask's, not a user mask's."""
    record = copy.deepcopy(GIWAXS)
    stop = {"kind": "polygon", "origin": "beam_stop", "points": [[0, 0], [5, 0], [5, 5]]}
    record["corrections"].update(mask_path="masks/old.edf", mask_shapes=[stop, {"kind": "clear"},
                                                                          {"kind": "above", "value": 5e4}])
    record["drawn_mask_pixels"] = 120
    text = methods_text(record)
    assert "the pixels above 50000 counts" in text and "beam stop" not in text and "mask image" not in text
    record["corrections"].update(mask_path=None, mask_shapes=[stop, {"kind": "invert"}])
    text = methods_text(record)
    assert "beam stop" not in text and "the regions of a user-defined mask" in text
    record["corrections"]["mask_shapes"] = [stop]
    text = methods_text(record)
    assert "the shadow of the beam stop" in text and "The mask traced in the frame covered 120 pixels" in text
    assert "user mask" not in text and "user-defined" not in text
    record["corrections"]["mask_shapes"] = [stop, {"kind": "image", "path": "masks/stripes.edf"}]  # an image as an edit
    text = methods_text(record)
    assert "the pixels of a mask image" in text and "stripes" not in text and "The user mask covered 120" in text
    record["drawn_mask_pixels"] = 0  # e.g. every masked pixel restored
    assert "beam stop" not in methods_text(record) and "covered" not in methods_text(record)


def test_no_file_name_folder_or_profile_name_is_written():
    text = methods_text(GIWAXS)
    for secret in ("beamtime_42", "sample_A", "film_0007", "dark_0001", "substrate_0003", "flat.edf", "beamstop",
                   "LaB6", "/calib", "beamline-x", "/data", "/masks", ".cbf", ".poni", ".tif"):
        assert secret not in text


def test_a_calibrated_geometry_says_its_standard_and_one_sigma_but_no_file_name():
    """The geometry in use was fitted to a calibrant's rings: the standard, the ring-point RMS and the 1σ of the
    distance and the centre, and what σ_D/D adds to a d-spacing at most; not the calibration image's name. A profile
    used at another distance or wavelength, or a manual geometry, says nothing of it."""
    calibration = {"standard": "agbh", "standard_name": "Silver behenate (AgBH)", "status": "fitted", "rings": 5,
                   "lines": [1, 2, 3, 4, 5], "point_rms_px": 0.144, "distance_mm": 284.5, "distance_sigma_mm": 0.07,
                   "center_sigma_px": [0.11, 0.21], "tilt_sigma_deg": [0.15, 0.18], "wavelength_A": 1.0,
                   "line_check": {"lines": 5, "mean_relative": 2.6e-4, "max_relative": 7.5e-4},
                   "uncertainty_method": "ring jackknife", "date": "2026-12-21T10:00:00+00:00",
                   "image": "AgBh_calib_0001.edf"}
    record = copy.deepcopy(GIWAXS)
    calibration["energy_source"] = "entered by user"
    record["geometry"].update(beam_center_x_px=612.4, beam_center_y_px=88.25, rot1_rad=math.radians(-0.21),
                              rot2_rad=math.radians(0.59))
    record["instrument_profile"]["geometry"] = {**record["geometry"], "rot3_rad": 0.0}  # the calibrated geometry
    record["instrument_profile"]["geometry_calibration"] = calibration
    text = methods_text(record)
    assert ("The geometry was calibrated on silver behenate (AgBH) (5 rings; ring-point RMS 0.14 px): distance "
            "284.500 ± 0.070 mm, beam centre (x, y) = (612.40 ± 0.11, 88.25 ± 0.21) px (1σ, leaving out one ring "
            "at a time); the statistical uncertainty of the distance adds at most σ_D/D = 0.025 % to the relative "
            "error of a d-spacing. The detector tilt was fitted with it and included in the conversion to q: "
            "rot1 = -0.21 ± 0.15°, rot2 = 0.59 ± 0.18° (pyFAI angles; 1σ). On the calibration image integrated with "
            "this geometry, the 5 lines of the standard lie within 0.075 % of their q (mean 0.026 %). This bounds the "
            "error the calibration adds to absolute q values and d-spacings within the q range of those lines; the "
            "sample's position and the peak shape add to it. The X-ray energy was entered by hand and not fitted: at "
            "small angles the rings of a standard fix only the product of distance and wavelength.") in text
    assert "The detector tilt of" not in text  # the fitted angles with their 1σ, not the total tilt without one
    assert "AgBh_calib" not in text and ".edf" not in text
    from src.gimap.features.analyze.presentation.bindings.methods_copy import in_chinese

    chinese = methods_text(record, in_chinese)  # the standard's name in Chinese too
    assert "山嵛酸银（AgBH）" in chinese and "silver behenate" not in chinese
    for change in ({"distance_mm": 300.0}, {"wavelength_A": 1.54}, {"status": "manual"}):
        other = copy.deepcopy(record)
        other["instrument_profile"]["geometry_calibration"].update(change)
        assert "geometry was calibrated" not in methods_text(other)
    for change in ({"beam_center_x_px": 613.0}, {"rot1_rad": 0.002}):  # moved by hand after the calibration
        other = copy.deepcopy(record)
        other["geometry"].update(change)
        assert "geometry was calibrated" not in methods_text(other)
    record["instrument_profile"]["geometry_calibration"].update(standard_name="LaB6", distance_sigma_mm=1.23)
    assert "calibrated on LaB6 (5 rings" in methods_text(record)  # a formula keeps its capitals
    assert "distance 284.5 ± 1.2 mm" in methods_text(record)  # the digits of the 1σ
    record["instrument_profile"]["geometry_calibration"]["distance_sigma_mm"] = 0.0  # no 1σ: the plain sentence
    plain = methods_text(record)
    assert "The geometry was calibrated on LaB6 (5 rings)." in plain and " ± " not in plain


def test_corrections_left_off_and_q_z_in_vacuum_are_said():
    record = copy.deepcopy(GIWAXS)
    record["intensity_corrections"] = None
    record["correction_spread"] = {"missing": ["solid_angle", "polarization"], "change": 0.711, "q_range": [0.05, 3.2]}
    record["geometry"]["critical_angle_deg"] = 0.0
    text = methods_text(record)
    assert ("Solid-angle and polarisation corrections were not applied to the curves; they would change the relative "
            "intensities over q = 0.05–3.2 Å⁻¹ by up to 71 %.") in text
    assert "q_z was calculated in the vacuum approximation, without refraction in the film." in text
    record["measurement"] = "gisaxs"  # (particles often on a bare substrate: no film is named)
    gisaxs = methods_text(record)
    assert "q_z was calculated in the vacuum approximation, without a refraction correction." in gisaxs
    assert "refraction in the film" not in gisaxs
    record["measurement"] = "giwaxs"
    record["intensity_corrections"] = {"solid_angle": "(D/r)^3"}
    del record["correction_spread"]
    assert "Polarisation corrections were not applied to the curves." in methods_text(record)
    record["geometry"]["incidence_deg"] = 1.0  # well above twice the critical angle of common films at 1 Å
    assert "vacuum approximation" not in methods_text(record)
    record["correction_spread"] = {"change": 0.004, "q_range": [0.01, 0.2], "limit": 0.1}  # below the limit: no %
    assert "Polarisation corrections were not applied to the curves." in methods_text(record)
    assert " %" not in methods_text(record)


def test_a_spread_from_100_percent_reads_as_a_factor_as_on_the_screen():
    record = copy.deepcopy(GIWAXS)
    record["intensity_corrections"] = None
    record["correction_spread"] = {"change": 2.38, "q_range": [0.05, 3.2]}
    text = methods_text(record)
    assert "would change the relative intensities over q = 0.05–3.2 Å⁻¹ by up to a factor of 3.4." in text
    assert "238" not in text


@pytest.mark.parametrize("source, said", [
    ("computed from the composition PbTe at 8.16 g/cm³", "0.12° computed from the composition PbTe at 8.16 g/cm³,"),
    ("computed from the composition and crystal density of a CIF: PbTe_9008696.cif",
     "0.12° computed from the composition and density of the crystal "
     "(a film with pores or ligands has a smaller one),"),
    ("Yoneda critical angle", "0.12° from the Yoneda band,"),
    ("entered in Mask & Corrections", "0.12°, for the refracted"),
])
def test_the_source_of_the_critical_angle_is_said_without_a_file_name(source, said):
    record = copy.deepcopy(GIWAXS)
    record["corrections"]["critical_angle_source"] = source
    text = methods_text(record)
    assert "q_z was calculated inside the film, with a critical angle of " + said in text
    assert ".cif" not in text and "9008696" not in text


def test_the_small_words_follow_the_record():
    record = copy.deepcopy(GIWAXS)
    record["detector_name"], record["module_gaps_left_out"] = "Eiger2 4M", {"detector": "Eiger2 4M", "pixels": 0}
    text = methods_text(record)
    assert "recorded on an Eiger2 4M detector (981 × 1043" in text and "gaps between the detector modules" not in text
    for mode, said in (("value", "the incident-flux monitor and"), ("log", "the incident-flux monitor of the run log")):
        record["corrections"]["normalisation"] = {"monitor": mode, "monitor_key": None}
        assert said in methods_text(record) and "(log)" not in methods_text(record)



def test_a_one_sided_region_below_zero_reads_as_a_range():
    """χ = −45 to −15° on one side of the normal, not “−45–−15°”; a q box with negative edges likewise."""
    record = copy.deepcopy(GIWAXS)
    record["curves"] = [curve for curve in record["curves"] if curve["key"] != "region1"] + [
        {"key": "region1", "region": {"chi_deg": [-45, -15], "both_sides": False, "q": [0.95, 1.05]}},
        {"key": "region1_chi", "region": {"chi_deg": [-45, -15], "both_sides": False}}]
    text = methods_text(record)
    assert "a region χ = −45 to −15° at q = 0.95–1.05 Å⁻¹" in text and "-45–" not in text
    from src.gimap.features.analyze.application.window_methods import _cut_sentence
    from src.gimap.shared.methods_text import render

    said = render(_cut_sentence({"chi_deg": [-45.0, -15.0], "both_sides": False}), str)
    assert said == "The curve averages χ = −45 to −15° on one side of the surface normal (χ = 0° along the normal)."


GISAXS = {
    "software_version": "GIMaP v0.2.0", "measurement": "gisaxs", "detector_name": None, "frame_shape": [1679, 1475],
    "geometry": {"pixel_size_x_m": 172e-6, "pixel_size_y_m": 172e-6, "distance_m": 4.5, "wavelength_angstrom": 0.954,
                 "incidence_deg": 0.0, "rot1_rad": 0.01, "rot2_rad": 0.0, "critical_angle_deg": 0.0,
                 "sample_roll_deg": 0.2},
    "geometry_resolution": {"incidence_preview": True},
    "corrections": {}, "bad_pixels_left_out": {"hot": 0, "dead": 0, "defective_line_pixels": 0},
    "module_gaps_left_out": [[0, 0]], "pixels_filled_from_mirror": 1200, "error_model": "poisson",
    "binning": {"cuts": "one point per detector column"},
    "curves": [{"key": "horizontal", "region": {"rows": [600, 606], "qz_edges": [0.0302, 0.0331]}},
               {"key": "vertical", "region": {"columns": [700, 710], "qy_edges": [-0.0021, 0.0021]}}],
    "markers": {"horizontal_source": "yoneda"},
}


def test_a_gisaxs_preview_says_the_incidence_is_not_known_and_names_its_cuts():
    text = methods_text(GISAXS)
    assert text.startswith(
        "Grazing-incidence small-angle X-ray scattering (GISAXS) patterns were recorded on an area detector "
        "(1475 × 1679 pixels of 172 µm) at a wavelength of 0.954 Å (12.996 keV), 4500.0 mm from the sample. The "
        "incidence angle was not known: 0° was assumed, so q_z, the exit angles and the Yoneda band are not to be "
        "used. The detector tilt of 0.573° was included in the conversion to q. A sample roll of 0.2° about the beam "
        "was included in the conversion to q. The reduction left out the gaps between the detector modules. Masked "
        "pixels were filled from their mirror image about q_y = 0. A horizontal cut I(q_y) was taken through the "
        "Yoneda band at q_z = 0.0302–0.0331 Å⁻¹ and a vertical cut I(q_z) at q_y = -0.0021–0.0021 Å⁻¹, each point "
        "the mean of the valid pixels across the band. The uncertainties are Poisson counting errors propagated to "
        "each point.")
    assert "vacuum approximation" not in text  # no incidence angle: the sentence before says what to make of q_z


def test_a_beam_centre_set_for_the_analysis_is_said_with_the_profile_s():
    """A centre moved for the session (here by 5 px, as Run Automatic Analysis can on the symmetry of a cut) moves
    every q: the paragraph gives the centre used and the profile's; a centre within 0.05 px, one that reads the same
    at the 0.1 px the sentence gives, or the profile's own, is not said."""
    record = copy.deepcopy(GISAXS)
    record["geometry"].update(beam_center_x_px=793.02, beam_center_y_px=1308.0)
    record["instrument_profile"] = {"geometry": {"beam_center_x_px": 798.0, "beam_center_y_px": 1308.0}}
    record["geometry_resolution"]["beam_center_source"] = "session"
    said = ("The beam centre was set to (x, y) = (793.0, 1308.0) px for this analysis, instead of (798.0, 1308.0) px "
            "of the instrument geometry.")
    assert said in methods_text(record)
    record["geometry"]["beam_center_x_px"] = 798.02
    assert "beam centre was set" not in methods_text(record)
    record["geometry"]["beam_center_x_px"] = 798.12
    record["instrument_profile"]["geometry"]["beam_center_x_px"] = 798.06  # 0.06 px apart, both "798.1"
    assert "beam centre was set" not in methods_text(record)
    record["instrument_profile"]["geometry"]["beam_center_x_px"] = 798.0
    record["geometry"]["beam_center_x_px"] = 793.02
    record["geometry_resolution"]["beam_center_source"] = "profile"
    assert "beam centre was set" not in methods_text(record)


def test_a_transmission_record_averages_the_full_ring_and_says_nothing_of_grazing_incidence():
    record = {"software_version": "GIMaP v0.2.0", "measurement": "transmission", "frame_shape": [1043, 981],
              "geometry": {"pixel_size_x_m": 75e-6, "pixel_size_y_m": 172e-6, "distance_m": 1.5833,
                           "wavelength_angstrom": 1.0, "incidence_deg": 0.0, "sample_roll_deg": 1.0},
              "header_values": {"exposure_time_s": 20.0}, "error_model": "pixel_scatter",
              "binning": {"radial_bins": 1111, "q_min": 0.000409, "q_max": 0.758},
              "curves": [{"key": "radial", "region": {"sector": "full", "chi_deg": [-180, 180]}}]}
    assert methods_text(record) == (
        "Transmission X-ray scattering patterns were recorded on an area detector (981 × 1043 pixels of 75 × 172 µm) "
        "at a wavelength of 1 Å (12.398 keV), 1583.3 mm from the sample. The exposure time was 20 s. The patterns were "
        "converted to q = (4π/λ) sin θ (2θ the scattering angle) and azimuthally averaged over the full ring into "
        "1111 bins between 0.000409 and 0.758 Å⁻¹. The uncertainties are the standard errors of the mean from the "
        f"scatter of the pixels in each point. The data were reduced with GIMaP v0.2.0 ({REPOSITORY_URL}).")


def test_an_incomplete_record_leaves_out_what_it_lacks():
    assert methods_text({}) == "" and methods_text({"measurement": "giwaxs", "geometry": {}}) == ""
    record = {"measurement": "giwaxs", "geometry": {"distance_m": 0.3, "wavelength_angstrom": 1.5406}}
    text = methods_text(record)
    assert "None" not in text and "?" not in text and "on an area detector at a wavelength of 1.541 Å" not in text
    assert "recorded on an area detector at a wavelength of 1.5406 Å (8.0478 keV)" in text  # no size: none invented
    assert text.endswith(f"({REPOSITORY_URL}).")
    assert "bins" not in text and "uncertainties" not in text and "intensities were divided" not in text


def test_every_template_has_its_chinese_and_the_chinese_paragraph_has_no_english_sentence():
    from src.gimap.app.presentation.i18n.zh import ZH
    from src.gimap.features.analyze.presentation.bindings.methods_copy import in_chinese

    missing = [template for template in TEMPLATES if template not in ZH]
    assert not missing
    for record in (GIWAXS, GISAXS):
        text = methods_text(record, in_chinese)
        assert "。" in text and not re.search(r"\b(were|was|the|and)\b", text.replace(REPOSITORY_URL, ""))
    chinese = methods_text(GIWAXS, in_chinese)
    assert chinese.startswith("掠入射广角 X 射线散射（GIWAXS）图样用型号为 Pilatus 1M 的探测器（981 × 1043 像素")
    assert "。 " not in chinese and "入射角 0.15°。2 帧求和（总曝光 20 s）。扣除了暗场帧。" in chinese
    assert methods_text(GIWAXS).count(". ") > 10  # English: a space after every sentence


def test_export_curves_writes_the_paragraph_beside_the_record(tmp_path):
    from src.gimap.features.analyze.application import AnalysisRequest, AnalyzeFrame, ExportAnalysis
    from src.gimap.features.analyze.domain.corrections import Corrections
    from src.gimap.features.analyze.infrastructure.adapters import CsvCurveWriter
    from src.gimap.features.analyze.presentation.bindings.methods_copy import in_chinese
    from src.gimap.integrations.state.instrument_profiles import InMemoryInstrumentProfileRepository
    from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile

    shape = (160, 120)
    data = np.random.default_rng(1).poisson(50, shape).astype(np.int32)
    frames = SimpleNamespace(load=lambda path, frame_index=0: SimpleNamespace(
        data=data, mask=None, detector_name="Test", metadata={"stored_dtype": "<i4"}), frame_count=lambda path: 1)
    path = tmp_path / "film.tif"
    path.write_bytes(b"x")
    geometry = DetectorGeometry(100e-6, 100e-6, 0.2, 60.0, 150.0, 1.0, 0.2)
    use = AnalyzeFrame(frames, InMemoryInstrumentProfileRepository([InstrumentProfile("t", geometry, None, shape)]))
    analysis = use(AnalysisRequest(path=path, mode="giwaxs", profile_name="t", with_map=False,
                                   corrections=Corrections(bad_pixels=False)))
    out = tmp_path / "out"
    written = ExportAnalysis(CsvCurveWriter())(analysis, out, methods_translate=in_chinese)
    methods = out / "film_methods.txt"
    assert methods in written
    record = json.loads((out / "film_analysis.json").read_text(encoding="utf-8"))
    assert "film_methods.txt" in record["files"]
    english, chinese = methods.read_text(encoding="utf-8").strip().split("\n\n")
    assert english == methods_text(record) and chinese == methods_text(record, in_chinese)
    assert english.startswith("Grazing-incidence wide-angle X-ray scattering (GIWAXS) patterns were recorded on a Test "
                              "detector (120 × 160 pixels of 100 µm)")
    assert "film.tif" not in english and str(tmp_path) not in english
    plain = ExportAnalysis(CsvCurveWriter())(analysis, tmp_path / "plain")  # the command line, the English window
    assert (tmp_path / "plain" / "film_methods.txt").read_text(encoding="utf-8").strip() == english
    assert len(plain) == len(written)


def test_the_batch_readme_and_the_automatic_report_carry_the_paragraph(tmp_path, monkeypatch):
    from src.gimap.features.analyze.application.batch_export import BatchChoices
    from src.gimap.features.analyze.application.batch_report import BatchRun, readme_text
    from src.gimap.features.assistant.application.pipeline_report import pipeline_markdown

    run = BatchRun(BatchChoices(), tmp_path, "run")
    run.first_metadata, run.first_frame = GIWAXS, "film_0001"
    per_frame = BatchChoices(per_frame=True)  # (a _analysis.json beside each frame's curves)
    readme = readme_text(per_frame, batch="run", frame="f", frames=12, curves=[], run=run)
    assert ("Methods (from the record of the first of the 12 frames, film_0001; each frame's settings are in its "
            "_analysis.json):\n" + GIWAXS_TEXT) in readme
    assert "Methods (from the record of the first of the 12 frames, film_0001):\n" in readme_text(
        BatchChoices(), batch="run", frame="f", frames=12, curves=[], run=run)
    assert "Not the same in every frame" not in readme
    # A ψ the automatic analysis measured on one sample is used on that frame only: the README says so.
    for name, roll in (("film_0001", -0.4171), ("film_0002", 0.0), ("film_0003", 0.0)):
        run.record_frame_statistics(name, {**GIWAXS, "frame_index": 0, "output_intensity_unit": "counts",
                                           "geometry": {**GIWAXS["geometry"], "sample_roll_deg": roll}})
    readme = readme_text(per_frame, batch="run", frame="f", frames=3, curves=[], run=run)
    assert "film_0001; the geometry below is not the same in every frame; each frame's settings" in readme
    assert "Not the same in every frame:\nSample roll: -0.417° in film_0001; 0° in film_0002, film_0003." in readme
    from src.gimap.features.analyze.application.batch_report import batch_record
    assert [row["sample_roll_deg"] for row in batch_record(run, [])["frame_geometry"]] == [-0.4171, 0.0, 0.0]
    # A value that is missing or not a number is "not set"; with more than three values, the range says that too.
    from src.gimap.features.analyze.application.batch_report import differing_geometry_lines
    angles = [("a", {"Incidence angle": 0.1}), ("b", {"Incidence angle": float("nan")})]
    assert differing_geometry_lines(angles) == ["Incidence angle: 0.1° in a; not set in b."]
    angles += [("c", {"Incidence angle": 0.2}), ("d", {"Incidence angle": 0.3})]
    assert differing_geometry_lines(angles, "x.json") == [
        "Incidence angle: 0.1–0.3°, not set in some, not the same in every frame (each frame's is in x.json)."]
    unnamed = BatchRun(BatchChoices(), tmp_path, "run")
    unnamed.first_metadata = GIWAXS
    assert "Methods (from the record of the first of the 2 frames):\n" in readme_text(
        BatchChoices(), batch="run", frame="f", frames=2, curves=[], run=unnamed)
    report = {"frame": "film_0007.cbf", "ok": True, "procedure": "geometry", "analysis_record": GIWAXS,
              "decisions": [], "steps": []}
    markdown = pipeline_markdown(report)
    assert "## Methods\n\n" + GIWAXS_TEXT in markdown
    assert "## 方法\n\n" + GIWAXS_TEXT in pipeline_markdown(report, language="zh")  # the report's sentences stay English
    assert "## Methods" not in pipeline_markdown({**report, "ok": False})
    # A GISAXS run: the paragraphs of the fit it reports follow (``predict_methods``, made with the fit).
    import src.gimap.features.assistant.application.pipeline_report as pipeline_report

    fitted = "The curve (180 points, |q| = 0.05–1.2 nm⁻¹) was fitted with GIMaP.\n\nThe fit gave R = 6.0 nm."
    gisaxs = {**report, "procedure": "gisaxs", "gisaxs": {"fit": {"methods": fitted}}}
    monkeypatch.setattr(pipeline_report, "gisaxs_sections", lambda *_args, **_kw: [])  # (the cuts, the fit: not here)
    assert "## Methods\n\n" + GIWAXS_TEXT + "\n\n" + fitted + "\n" in pipeline_markdown(gisaxs)
    # A window fitted in every frame: as the first frame fitted was (its record), from where each frame started, how
    # many failed, and a time step entered.
    from src.gimap.features.analyze.application.peak_window import WindowSetup
    from src.gimap.features.analyze.application.window_methods import batch_window_text

    choices = BatchChoices(fit="window")
    run = BatchRun(choices, tmp_path, "run")
    run.first_metadata, run.time_step_s = GIWAXS, 60.0
    run.window_setup = WindowSetup((0.85, 1.05), (0.9, 0.998), curve="radial", curve_title="I(q)")
    run.window_first_fit = {"ok": True, "grazing": True, "peaks": [{"number": 1}, {"number": 2}], "setup": {
        "curve": "radial", "curve_title": "I(q)", "window_q_A^-1": [0.85, 1.05], "peak_shape": "pseudo-Voigt",
        "halo": "none", "scherrer_K": 0.9, "instrument_fwhm_A^-1": None}}
    run.fit_frames = [{"frame": f"f{n}", "state": "ok"} for n in range(7)] + [{"frame": "f7", "state": "failed"}]
    readme = readme_text(choices, batch="run", frame="f", frames=8, curves=[], run=run)
    window = readme.split("Fit of the window in every frame:\n")[1].split("\n")[0]
    assert "the change of d in %, Δd/d₀, d₀ the peak's first frame fitted" in readme  # (the trend figure's axis)
    assert window.startswith("The peaks in q = 0.85–1.05 Å⁻¹ of the curve I(q) were fitted by weighted least squares")
    assert "The same fit was made in each of the 8 frames in turn: each started from the last fit" in window
    assert "It failed in one of them (named in the table)." in window
    assert "or the broadening by the beam footprint on the sample at grazing incidence, so they are lower" in window
    assert window.endswith("Frame n was placed at (n − 1) × 60 s, a constant interval entered for the run.")
    # No frame fitted, or no time step that is a number: nothing, or no sentence of time.
    every = [{"frame": "f0", "state": "failed"}]
    assert batch_window_text(run.window_first_fit, every, start="previous") == ""
    one = batch_window_text(run.window_first_fit, [{"frame": "f0", "state": "ok"}], start="previous",
                            time_step_s=float("nan"))
    assert "The same fit" not in one and "Frame n" not in one and one.startswith("The peaks in q = 0.85")


def test_a_chinese_joint_word_is_spaced_from_latin_text_symbols_and_units() -> None:
    from src.gimap.shared.methods_text import _spaced

    assert _spaced("{a}和{b}", "MAPbI3 (tetragonal)", "PbI2") == "MAPbI3 (tetragonal) 和 PbI2"
    assert _spaced("{a}和{b}", "q = 0.9–1.5 Å⁻¹", "χ = 45°") == "q = 0.9–1.5 Å⁻¹ 和 χ = 45°"
    assert _spaced("{a}和{b}", "（甲）", "乙") == "（甲）和乙" and _spaced("{a} and {b}", "a", "b") == "a and b"


def test_copy_methods_text_puts_the_paragraph_on_the_clipboard(tmp_path, qt_application, monkeypatch):
    from PyQt5.QtWidgets import QApplication, QLabel

    from src.gimap.features.analyze.presentation.bindings import methods_copy
    from tests.test_background_scale import _page

    toasts, actions = [], []

    def toast(parent, text, level="", action=None):
        toasts.append(text)
        actions.append(action)

    monkeypatch.setattr(methods_copy, "show_toast", toast)
    from src.gimap.features.analyze.presentation import methods_text_window

    monkeypatch.setattr(methods_text_window, "show_toast", toast)
    page = _page(tmp_path)
    try:
        page.copy_methods_text()
        assert toasts == [] and QApplication.clipboard().text() != "x"  # no frame: said in the status line
        page.add_paths([tmp_path / "film.cbf"])
        assert page.tasks.wait(20)
        QApplication.processEvents()
        page.export_methods_english.trigger()
        text = QApplication.clipboard().text()
        assert text.startswith("Grazing-incidence wide-angle X-ray scattering (GIWAXS) patterns were recorded on")
        assert "film.cbf" not in text and toasts == ["Methods text copied in English"]
        page.export_methods_chinese.trigger()
        assert QApplication.clipboard().text().startswith("掠入射广角 X 射线散射（GIWAXS）图样")
        assert toasts[-1] == "Methods text copied in Chinese"
        assert page.export_methods_button.text() == "Copy Methods Text"
        # The toast's Show: the paragraph copied, read-only and selectable, and the file Export Curves writes.
        label, show = actions[-1]
        assert label == "Show"
        show()
        window = page._methods_window
        assert window.isVisible() and window.text.isReadOnly()
        assert window.text.toPlainText() == QApplication.clipboard().text()
        assert any("film_methods.txt" in label.text() for label in window.findChildren(QLabel))
        # Save As… writes it where chosen (it said Export Curves saves a fit's paragraph too, which nothing wrote)
        from PyQt5.QtWidgets import QFileDialog
        target = tmp_path / "out" / "methods.txt"
        target.parent.mkdir()
        offered = []
        monkeypatch.setattr(QFileDialog, "getSaveFileName",
                            lambda _parent, _title, start, _filter: offered.append(start) or (str(target), ""))
        window.save_button.click()
        # where Export writes, made for the dialog although nothing was exported yet, and gone again when unused
        assert offered == [str(tmp_path / "gimap_analysis" / "film_methods.txt")]
        assert not (tmp_path / "gimap_analysis").exists()
        assert target.read_text(encoding="utf-8") == QApplication.clipboard().text() + "\n"
        assert window.note.text() == "Saved as methods.txt." and toasts[-1] == "Saved as methods.txt."
        window.close()
        page.keep_export_folder(target.parent)  # a folder chosen for Export: Save As… starts there, not by the data
        fit = page.show_methods_text("The peaks were fitted.", "film_peaks_methods.txt")
        assert fit.note.text() == "Copied to the clipboard; Save As… writes it as a text file."
        fit.save_button.click()
        assert offered[-1] == str(target.parent / "film_peaks_methods.txt")
        fit.close()
    finally:
        page.dispose()


@pytest.mark.parametrize("key", ["poisson", "scaled_poisson", "pixel_scatter", "sigma_frame"])
def test_every_error_model_has_its_sentence(key):
    record = {**GIWAXS, "error_model": key}
    assert "ncertainties" in methods_text(record)


def test_an_incidence_angle_of_zero_is_not_stated_as_the_angle_of_the_measurement():
    record = {**GIWAXS, "geometry": {**GIWAXS["geometry"], "incidence_deg": 0.0}}
    text = methods_text(record)
    assert "at an incidence angle of 0°" not in text
    assert ("The incidence angle was recorded as 0°, so q_z, the exit angles and the Yoneda band are not to be "
            "used.") in text


def test_a_frame_at_the_first_position_is_no_move_and_a_scaled_frame_is_named_by_its_shift():
    """Combine Detector Positions: a second frame at the first one's position is not listed as a move of (0, 0); a
    frame scaled to the overlap is named by its shift (a file name is no part of a paper's methods), and frames all
    at one position are said to be so."""
    from src.gimap.shared.methods_text import _combined, render

    def said(inputs, positions):
        combined = {"frames": len(inputs), "positions": positions, "inputs": inputs}
        return " ".join(render(item) for item in _combined(combined))

    first = {"name": "a.tif", "rows": 0, "cols": 0}
    text = said([first, {"name": "b.tif", "rows": 0, "cols": 0, "intensity_factor": 0.5},
                 {"name": "c.tif", "rows": 20, "cols": 9}], 2)
    assert "3 frames taken at 2 detector positions (moved by (20, 9) pixels" in text and "(0, 0)" not in text
    assert "A frame at the position of the first was put on the dose of the first frame" in text
    assert ".tif" not in text
    assert said([first, {"name": "b.tif", "rows": 0, "cols": 0}], 1) == (
        "The frame was combined from 2 frames taken at one detector position, weighted by their dose.")


def test_a_long_exposure_is_written_as_a_paper_writes_it() -> None:
    """A laboratory frame of 5 h: 18000 s, not 1.8e+04 s."""
    from src.gimap.shared.methods_text import _exposure

    assert render(_exposure({"header_values": {"exposure_time_s": 18000.0}})[0]) == "The exposure time was 18000 s."
    assert render(_exposure({"header_values": {"exposure_time_s": 0.5}})[0]) == "The exposure time was 0.5 s."


def test_a_mask_on_pixels_left_out_anyway_is_not_said_and_the_gap_guard_is() -> None:
    """A mask file that covers only the detector's invalid pixels changed nothing: the text names the invalid pixels
    and the guard around them, not a mask."""
    from src.gimap.shared.methods_text import _excluded

    record = {"corrections": {"mask_path": "mask.edf", "gap_guard_px": 3}, "drawn_mask_pixels": 1000,
              "user_mask_before_corrections": {"marked": 1000, "already_excluded": 1000, "newly_excluded": 0},
              "gap_guard_left_out": {"guard_px": 3, "invalid_in_frame": 1000, "left_out": 4200}}
    assert render(_excluded(record)[0]) == ("The reduction left out the pixels the detector marked invalid in the "
                                            "frame and the pixels within 3 px of any of these.")
    record["user_mask_before_corrections"]["newly_excluded"] = 50
    assert "the pixels of a mask image and the pixels within 3 px" in render(_excluded(record)[0])


def test_a_distance_and_centre_from_the_file_header_are_said_as_not_checked_on_a_standard():
    """Without a fitted calibration in use, a distance or beam centre the profile took from the file header, left as a
    placeholder or typed by hand is said as such (PM 14.12); not one the frame no longer uses."""
    record = copy.deepcopy(GIWAXS)
    record["geometry"].update(beam_center_x_px=612.4, beam_center_y_px=88.25)
    record["instrument_profile"]["geometry"] = dict(record["geometry"])
    profile = record["instrument_profile"]
    profile["source"] = "distance: file header · beam centre: file header · wavelength: file header"
    assert ("The sample–detector distance and the beam centre were taken from the file header and not checked "
            "against a calibration standard.") in methods_text(record)
    profile["source"] = "distance: file header · beam centre: entered by hand · wavelength: file header"
    text = methods_text(record)
    assert "The sample–detector distance was taken from the file header" in text
    assert "The beam centre was entered by hand, not refined on a calibration standard in GIMaP." in text
    profile["source"] = "distance: placeholder, not measured · beam centre: file header · wavelength: entered by hand"
    text = methods_text(record)
    assert "The sample–detector distance is a placeholder, not measured: the q values are not to be used." in text
    assert "The beam centre was taken from the file header and not checked against a calibration standard." in text
    profile["source"] = "entered by hand · wavelength: file header"
    text = methods_text(record)
    assert "file header and not checked" not in text
    assert ("The sample–detector distance and the beam centre were entered by hand, not refined on a calibration "
            "standard in GIMaP.") in text
    profile["source"] = "distance: calib.poni · beam centre: calib.poni · wavelength: calib.poni"
    assert "entered by hand" not in methods_text(record)  # a calibration made elsewhere
    profile["source"] = "distance: file header · beam centre: entered by hand · wavelength: file header"
    record["geometry"]["distance_m"] = 2 * record["geometry"]["distance_m"]  # changed since: not the header's
    assert "file header and not checked" not in methods_text(record)
