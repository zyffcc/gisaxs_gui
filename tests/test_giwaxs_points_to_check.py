"""GIWAXS defaults that can make a number wrong without a sign in it become points to check of the automatic
analysis: the film absorption that was not entered (f between its thin- and thick-film limits), the refraction that
was not corrected (no critical angle at a small αi), saturated pixels and edges across peaks. Synthetic frames and
made-up values only."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.analyze.domain.corrections import Corrections
from src.gimap.features.analyze.domain.giwaxs import giwaxs_maps, reduce_giwaxs
from src.gimap.features.analyze.domain.models import GiwaxsSettings
from src.gimap.features.assistant.application.giwaxs_checks import (BELOW_CRITICAL_MEASURED, BELOW_CRITICAL_WHY,
                                                                    absorption_check, below_critical_check,
                                                                    refraction_check, refraction_hint,
                                                                    refraction_shift)
from src.gimap.shared.geometry import DetectorGeometry

SHAPE = (420, 460)
GEOMETRY = DetectorGeometry(pixel_size_x_m=172e-6, pixel_size_y_m=172e-6, distance_m=0.250, beam_center_x_px=230.5,
                            beam_center_y_px=400.0, wavelength_angstrom=1.0, incidence_deg=0.2)


def _ring_frame():
    maps = giwaxs_maps(SHAPE, GEOMETRY)
    ring = 500.0 * np.exp(-0.5 * ((maps.q - 1.0) / 0.006) ** 2)  # the same at every χ
    return np.random.default_rng(5).poisson(40.0 + ring).astype(np.float64)


def _reduce(corrections=Corrections()):
    image = _ring_frame()
    return reduce_giwaxs(image, np.ones(SHAPE, bool), GEOMETRY, GiwaxsSettings(chi_q_window=(0.98, 1.02)),
                         with_map=False, corrections=corrections)


def test_the_thick_film_limit_divides_the_absorption_of_a_thick_film_out_of_the_net_ring():
    """Relative to αf = αi a thick film passes 2 / (1 + sin αi / sin αf) of a ray: nearly 2 along the surface normal
    and 4/3 at the exit cut αf = 2αi. The net ring of the limit is therefore half the measured one near the normal
    and larger towards the sample plane, where f moves."""
    reduction = _reduce()
    nominal, thick = reduction.curve("azimuthal"), reduction.thick_film_profile
    assert thick is not None and thick.region["background"] == nominal.region["background"]
    background = nominal.region["background"]
    ratio = (thick.intensity - background) / (nominal.intensity - background)
    near_normal = np.isfinite(ratio) & (np.abs(thick.x) < 30)
    near_plane = np.isfinite(ratio) & (np.abs(thick.x) > 80)
    assert np.nanmedian(ratio[near_normal]) == pytest.approx(0.5, abs=0.03)
    assert np.nanmedian(ratio[near_plane]) > np.nanmedian(ratio[near_normal]) + 0.05
    assert np.nanmax(ratio) <= 0.75 + 0.05  # never more than at the exit cut


def test_no_thick_film_limit_once_the_film_absorption_is_entered():
    film = Corrections(film_thickness_nm=200.0, attenuation_length_um=20.0)
    assert _reduce(film).thick_film_profile is None


def _ring(thin, sigma, thick):
    return SimpleNamespace(herman=thin, herman_err=sigma, herman_thick_film=thick, q_window=(0.99, 1.01))


def test_f_that_depends_on_the_film_absorption_is_a_point_to_check():
    text = absorption_check(_ring(0.31, 0.02, 0.22))
    assert text == ("At q = 1 Å⁻¹ the orientation factor f (1 along the surface normal, 0 random, −0.5 in the plane) is "
                    "0.310 ± 0.020 with the intensities as measured (thin-film limit) and 0.220 for a film much thicker "
                    "than its attenuation length × sin αi (thick-film limit); no film absorption correction is set.")
    assert absorption_check(_ring(-0.12, 0.01, -0.30)).count("−") == 3  # signs as the report writes them (and −0.5)
    assert absorption_check(_ring(0.31, 0.05, 0.22)) is None  # within 2σ_f
    assert absorption_check(_ring(0.31, 0.001, 0.27)) is None  # within 0.05
    assert absorption_check(_ring(0.31, 0.02, None)) is None  # absorption entered: no limit
    assert absorption_check(_ring(None, None, 0.22)) is None  # f not determined
    assert absorption_check(_ring(6.4, 0.2, 13.2)) is None  # no physical f: the χ range has its own point


def test_the_two_limits_of_f_are_compared_over_the_same_bins():
    """The thick-film curve has no pixels with αf < αi (next to the horizon); the ring's f is shifted by the
    difference of the limits over the bins both have, so a ring as strong there as elsewhere gives no bracket."""
    from src.gimap.features.assistant.application.tools import ToolCatalog
    from src.gimap.features.assistant.domain import Profile, ring_orientation

    chi = np.linspace(-89.5, 89.5, 180)
    nominal = 100.0 + 400.0 * np.exp(-0.5 * (chi / 15.0) ** 2) + 300.0 * (np.abs(chi) > 86)  # strong at the horizon
    thick = np.where(np.abs(chi) > 86, np.nan, nominal)  # those bins have αf < αi: not in the thick-film curve
    curves = {"azimuthal": SimpleNamespace(x=chi, y=nominal, sigma=np.full(180, 5.0), pixels=np.full(180, 50)),
              "azimuthal_thick_film": SimpleNamespace(x=chi, y=thick, sigma=np.full(180, 5.0),
                                                      pixels=np.where(np.isnan(thick), 0, 50))}
    tools = SimpleNamespace(workbench=SimpleNamespace(curve=curves.get))
    result = ring_orientation(Profile.of(chi, nominal, np.full(180, 5.0), np.full(180, 50)), q_window=(0.99, 1.01),
                              background=100.0)
    assert ToolCatalog._thick_film_herman(tools, result, 100.0, {}) == pytest.approx(result.herman)


def test_refraction_is_a_point_to_check_near_the_critical_angle_of_common_films():
    geometry = {"wavelength_A": 1.0, "incidence_deg": 0.2}
    shift = refraction_shift(1.0, 0.2, 0.25, 1.0)
    assert shift == pytest.approx(2 * math.pi * math.sin(math.radians(0.2)), rel=0.05)  # below αc: about k·sin αi
    assert refraction_check(geometry, 1.0) == (
        f"q_z is not corrected for refraction: for a film critical angle up to 0.25° (common at this wavelength) q_z "
        f"can be too large by up to {shift:.2g} Å⁻¹ at αi = 0.2°, about {100 * shift:.2g} % of q for the lowest peak "
        f"(q = 1 Å⁻¹) if it lies along the surface normal; in-plane peaks barely move.")
    assert "lowest peak" not in refraction_check(geometry, None)
    assert refraction_shift(1.0, 0.45, 0.25, 1.0) < refraction_shift(1.0, 0.3, 0.25, 1.0) < shift  # well above αc
    assert "0.15–0.39° at this wavelength" in refraction_hint({"wavelength_A": 1.54})  # αc grows with λ (Cu Kα)
    assert refraction_check({**geometry, "critical_angle_deg": 0.15}, 1.0) is None  # corrected
    assert refraction_check({"wavelength_A": 1.0, "incidence_deg": 0.6}, 1.0) is None  # far above common αc
    assert refraction_check({"wavelength_A": 1.6, "incidence_deg": 0.6}, 1.0) is not None  # αc grows with λ
    assert refraction_check({"wavelength_A": 1.0, "incidence_deg": 0.0}, 1.0) is None  # no αi: no size to give


def test_an_angle_kept_against_the_frame_and_an_angle_below_the_critical_angle_given_are_said():
    geometry = {"wavelength_A": 1.0, "incidence_deg": 0.075}
    kept = {"decision": "user_override", "deg": 0.5, "error_deg": 0.01}
    said = refraction_check(geometry, 1.0, kept)
    assert said.startswith("q_z is not corrected for refraction") and "kept as entered" in said
    assert f"where the shift is up to {refraction_shift(1.0, 0.5, 0.25, 1.0):.2g} Å⁻¹. Settle αi first." in said
    assert "kept as entered" in refraction_check(geometry, None, kept)
    agreeing = {"decision": "user_override", "deg": 0.08, "error_deg": 0.01}  # within 3σ: nothing to settle
    assert "kept as entered" not in refraction_check(geometry, 1.0, agreeing)
    assert "kept as entered" not in refraction_check(geometry, 1.0, {**kept, "decision": "agreement"})
    # An αc given above αi: the incident term is gone (q_z keeps the exit term) — said, with the frame's αi.
    below = {**geometry, "critical_angle_deg": 0.1197}
    # The 1/e depth λ / (4π √(αc² − αi²)): 4.9 nm for λ = 1 Å, αc = 0.1197°, αi = 0.075°.
    assert below_critical_check(below) == BELOW_CRITICAL_WHY.format(angle="0.075", critical="0.12", depth="4.9")
    measured = below_critical_check(below, kept)
    assert measured == BELOW_CRITICAL_MEASURED.format(angle="0.075", critical="0.12", depth="4.9",
                                                      measured="0.500 ± 0.010")
    for bad in ({**kept, "error_deg": 0.0}, {**kept, "deg": float("inf")}, {**kept, "deg": True}):
        assert below_critical_check(below, bad) == below_critical_check(below)  # no frame estimate to quote
    assert "1/e within about 42 nm" in below_critical_check({**below, "incidence_deg": 0.1192})
    assert below_critical_check({**geometry, "critical_angle_deg": 0.06}) is None
    assert below_critical_check(geometry) is None  # no αc given: the refraction point speaks instead


# -- the pixels under a peak ------------------------------------------------------------------------------------


def _maps():
    from src.gimap.features.analyze.domain.giwaxs import giwaxs_maps as maps_of

    maps = maps_of(SHAPE, GEOMETRY)
    return maps.q.astype(np.float64), maps.chi_deg, maps.above_horizon


def test_a_ring_on_a_small_part_of_the_detector_and_an_edge_across_a_peak_are_noted():
    from src.gimap.features.analyze.domain.peak_pixels import peak_pixels

    q, chi, inside = _maps()
    whole = peak_pixels(q, chi, inside, np.ones(SHAPE, bool), 1.0, 0.012)
    assert whole.coverage > 0.6 and not whole.low_coverage and not whole.gap_edge and whole.saturated == 0
    corner = np.zeros(SHAPE, bool)
    corner[:, :10] = True  # only a strip at the left edge of the detector counts: |χ| ≳ 70° at q = 1
    narrow = peak_pixels(q, chi, inside, corner, 1.0, 0.012)
    assert narrow.coverage < whole.coverage and narrow.low_coverage
    cut = (q < 1.0) | (q > 1.012)  # a mask whose edge runs along the ring, through the middle of the peak
    assert peak_pixels(q, chi, inside, cut, 1.0, 0.012).gap_edge


def test_saturated_pixels_in_a_peak_count_unless_they_are_isolated():
    from src.gimap.features.analyze.domain.peak_pixels import full_scale, peak_pixels, saturated_mask

    q, chi, inside = _maps()
    raw = np.full(SHAPE, 100.0)
    rows, columns = np.nonzero(inside & (np.abs(q - 1.0) < 0.003))
    raw[rows[0], columns[0]] = raw[rows[0], columns[0] + 1] = 2 ** 20 - 1  # two side by side
    raw[rows[-1], columns[-1]] = 2 ** 20 - 1  # one alone among weak pixels: a hot pixel, not a saturated peak
    level = full_scale(raw)
    assert level == 2 ** 20 - 1 and full_scale(np.full(SHAPE, 1000.0)) is None
    mask = saturated_mask(raw, level)
    assert int(mask.sum()) == 2
    found = peak_pixels(q, chi, inside, np.ones(SHAPE, bool), 1.0, 0.012, mask, level)
    assert found.saturated == 2 and found.record()["saturation_level"] == level


def test_saturation_and_edges_are_points_to_check_and_coverage_is_a_note():
    from src.gimap.features.assistant.application.giwaxs_checks import (peak_edge_checks, peak_notes, saturation_check,
                                                                        saturation_decision)

    row = {"q": 1.0, "saturated_pixels": 2, "saturation_level": 1048575.0, "ring_coverage": 0.18,
           "low_ring_coverage": True, "gap_edge": True}
    assert saturation_check(row) == ("2 saturated pixels (raw value 1.04858e+06 or more) lie in the peak at q = 1 Å⁻¹: "
                                     "its height and area are too small, and its orientation looks more isotropic "
                                     "than it is.")
    assert saturation_check({**row, "saturated_pixels": 0}) is None
    assert [values for _text, values in peak_notes(row)] == [{"percent": "18"}]
    assert peak_notes({"q": 1.0, "ring_coverage": 0.8, "low_ring_coverage": False, "gap_edge": False}) == []
    assert peak_edge_checks([row, {**row, "q": 1.5, "gap_edge": False}]) == [
        "A detector gap, the beamstop or a mask edge crosses the peak at q = 1 Å⁻¹: its position, width and area in "
        "I(q) are partly those of the edge."]
    assert saturation_decision([row]) is None  # checked
    assert saturation_decision([{**row, "saturation_level": None}])["decision"] == "not checked"  # a float frame
    assert saturation_decision([]) is None  # no peaks: nothing to check
