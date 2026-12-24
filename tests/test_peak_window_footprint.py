"""The beam footprint in Fit Peaks in a Window: a sample lit over millimetres along the beam broadens every GIWAXS
ring; each peak is fitted convolved with that footprint, so that its Scherrer size is the crystallites' own.
Synthetic frames only."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.gimap.features.analyze.application.peak_window import WindowCurve, WindowSetup, fit_peaks_in_window
from src.gimap.features.analyze.application.peak_window_batch import window_row
from src.gimap.features.analyze.application.peak_window_footprint import FOOTPRINT_HIDES, NO_INCIDENCE, NOT_GRAZING
from src.gimap.features.analyze.domain import reduce_giwaxs
from src.gimap.features.analyze.domain.giwaxs import giwaxs_maps
from src.gimap.features.analyze.domain.peak_fit import shape
from src.gimap.shared.crystallite_size import Footprint, broadening_kernel, broadening_per_mm
from src.gimap.shared.geometry.detector_geometry import DetectorGeometry

K = 0.9
WAVELENGTH = 1.0332
DISTANCE_MM = 300.0
ALPHA = 0.15


def _width(size_nm: float) -> float:
    return 2.0 * math.pi * K / (10.0 * size_nm)


@pytest.mark.parametrize("two_theta_deg", [5.0, 12.0, 25.0])
@pytest.mark.parametrize("azimuth_deg", [0.0, 50.0, 90.0])
def test_the_footprint_moves_a_ring_as_a_ray_from_each_end_of_it_says(two_theta_deg, azimuth_deg) -> None:
    """Scatterers at the two ends of a 10 mm footprint, a detector normal to the beam: the q they give one pixel
    differ by the broadening per mm × 10 mm, in plane, out of plane and between."""
    k = 2.0 * math.pi / WAVELENGTH
    tt, phi = math.radians(two_theta_deg), math.radians(azimuth_deg)
    direction = np.array([math.cos(tt), math.sin(tt) * math.cos(phi), math.sin(tt) * math.sin(phi)])
    q = []
    for x in (-5.0, 5.0):
        hit = np.array([x, 0.0, 0.0]) + (DISTANCE_MM - x) / direction[0] * direction
        q.append(2.0 * k * math.sin(0.5 * math.atan2(math.hypot(hit[1], hit[2]), DISTANCE_MM)))
    formula = broadening_per_mm(2.0 * k * math.sin(0.5 * tt), WAVELENGTH, DISTANCE_MM) * 10.0
    assert abs(q[1] - q[0]) == pytest.approx(formula, abs=1e-4)


def _frame(size_nm: float, footprint: Footprint, eta: float = 0.5):
    """A 2D GIWAXS frame of one ring of ``size_nm`` crystallites at q = 0.8 Å⁻¹, lit over ``footprint``: every
    pixel sums the ring as seen from each point along the beam (a detector of 75 µm pixels 300 mm away)."""
    geometry = DetectorGeometry(pixel_size_x_m=75e-6, pixel_size_y_m=75e-6, distance_m=DISTANCE_MM / 1000.0,
                                beam_center_x_px=300.5, beam_center_y_px=560.5, wavelength_angstrom=WAVELENGTH,
                                incidence_deg=ALPHA)
    shape_px = (580, 600)
    maps = giwaxs_maps(shape_px, geometry)
    k = 2.0 * math.pi / WAVELENGTH
    two_theta = 2.0 * np.arcsin(np.clip(maps.q.astype(float) / (2.0 * k), 0.0, 1.0))
    radius = DISTANCE_MM * np.tan(two_theta)  # mm from the beam on the detector
    spread, length = footprint.spread_mm(ALPHA), footprint.sample_length_mm
    reach = min(0.5 * length if length else math.inf, 1.5 * spread if spread else math.inf)
    along = np.linspace(-reach, reach, 81)
    weights = np.exp(-4.0 * math.log(2.0) * (along / spread) ** 2) if spread else np.ones_like(along)
    weights = weights / weights.sum()
    image = np.zeros(shape_px)
    for x, weight in zip(along, weights):
        q_seen = 2.0 * k * np.sin(0.5 * np.arctan(radius / (DISTANCE_MM - x)))
        image += weight * 4.0e4 * shape(q_seen, 0.8, _width(size_nm), eta, "pseudo_voigt") * 0.01
    image = np.random.default_rng(3).poisson(image + 20.0).astype(np.float32)
    reduction = reduce_giwaxs(image, np.ones(shape_px, bool), geometry, maps=maps, with_map=False)
    radial = reduction.curve("radial")
    sigma = None if radial.sigma is None else np.asarray(radial.sigma, dtype=float)
    return WindowCurve("radial", "I(q)", np.asarray(radial.x, dtype=float), np.asarray(radial.intensity, dtype=float),
                       sigma, "synthetic.tif", WAVELENGTH, DISTANCE_MM, ALPHA, grazing=True)


def _setup(**footprint) -> WindowSetup:
    return WindowSetup(window=(0.62, 0.98), seeds=(0.8,), shape_factor=K, curve="radial", **footprint)


@pytest.mark.parametrize("footprint, added", [(Footprint(None, 10.0), 1.0 / math.sqrt(12.0)),
                                               (Footprint(0.026, None), 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0))))],
                         ids=["sample 10 mm", "beam"])
def test_30_nm_crystallites_under_a_10_mm_footprint_on_a_2d_frame_give_30_nm(footprint, added) -> None:
    """Through the radial integration of the frame: 30 ± 3 nm with the footprint given (a sample of 10 mm, or a
    26 µm beam spread to 10 mm at αi = 0.15°), and a lower bound far below it without."""
    curve = _frame(30.0, footprint)
    setup = _setup(beam_height_mm=footprint.beam_height_mm or 0.0, sample_length_mm=footprint.sample_length_mm or 0.0)
    result = fit_peaks_in_window(curve, setup)
    assert result.ok and result.footprint["removed"]
    row = result.rows[0]
    assert row.size_nm == pytest.approx(30.0, abs=3.0)
    assert row.size_lower_bound  # the instrument's width is not given
    assert row.size_range_nm[0] <= row.size_nm <= row.size_range_nm[1]
    # The broadening said: the footprint's standard deviation (a box's: width / √12) as a Gaussian FWHM.
    lit = footprint.fwhm_mm(ALPHA)
    expected = 2.0 * math.sqrt(2.0 * math.log(2.0)) * added * lit * broadening_per_mm(0.8, WAVELENGTH, DISTANCE_MM)
    assert row.broadening == pytest.approx(expected, rel=0.05)
    plain = fit_peaks_in_window(curve, _setup())
    assert plain.rows[0].size_nm < 25.0  # without it: a lower bound well below


def test_without_a_footprint_every_number_is_as_before_and_a_frame_without_alpha_says_why() -> None:
    curve = _frame(30.0, Footprint(None, 10.0))
    before = fit_peaks_in_window(curve, _setup())
    assert before.footprint == {} and before.rows[0].size_range_nm is None and before.rows[0].broadening == 0.0
    no_alpha = WindowCurve(curve.key, curve.title, curve.q, curve.intensity, curve.sigma, curve.source,
                           WAVELENGTH, DISTANCE_MM, 0.0, grazing=True)
    result = fit_peaks_in_window(no_alpha, _setup(sample_length_mm=10.0))
    assert result.footprint["removed"] is False and NO_INCIDENCE in result.footprint_note
    assert result.rows[0].size_nm == before.rows[0].size_nm  # fitted as without a footprint
    assert NO_INCIDENCE in window_row("frame 1", result.setup, result)["note"]


def test_a_transmission_frame_is_fitted_without_the_footprint_though_its_profile_has_an_alpha() -> None:
    """A transmission frame read with a profile measured at grazing incidence still carries that αi; the beam crosses
    the sample, so the footprint typed is not removed, and the result says why."""
    curve = _frame(30.0, Footprint(None, 10.0))
    before = fit_peaks_in_window(curve, _setup())
    crossing = WindowCurve(curve.key, curve.title, curve.q, curve.intensity, curve.sigma, curve.source,
                           WAVELENGTH, DISTANCE_MM, ALPHA, grazing=False)
    result = fit_peaks_in_window(crossing, _setup(sample_length_mm=10.0))
    assert result.footprint["removed"] is False and NOT_GRAZING in result.footprint_note
    assert result.rows[0].size_nm == before.rows[0].size_nm


def test_a_peak_whose_width_the_footprint_hides_gives_only_a_lower_bound() -> None:
    """300 nm crystallites (0.0019 Å⁻¹) under a 0.026 Å⁻¹ footprint: their width is not measurable, so L is a
    lower bound from the widest the peak's own width can be, never a large number with a small error."""
    curve = _frame(300.0, Footprint(None, 10.0), eta=0.0)
    result = fit_peaks_in_window(curve, _setup(sample_length_mm=10.0))
    row = result.rows[0]
    assert row.size_lower_bound and row.size_note == FOOTPRINT_HIDES and row.size_err_nm is None
    assert row.size_nm < 300.0
    assert f"peak 1 L: {FOOTPRINT_HIDES}" in window_row("frame 1", result.setup, result)["note"]


def test_the_kernel_is_a_box_for_the_sample_alone_and_a_gaussian_for_the_beam_alone() -> None:
    q = 0.8
    per_mm = broadening_per_mm(q, WAVELENGTH, DISTANCE_MM)
    offsets, weights = broadening_kernel(q, wavelength=WAVELENGTH, distance_mm=DISTANCE_MM, alpha_deg=ALPHA,
                                         footprint=Footprint(None, 10.0))
    assert weights.sum() == pytest.approx(1.0) and np.ptp(weights[weights > 0]) < 1e-12  # flat
    assert offsets[weights > 0].max() == pytest.approx(5.0 * per_mm, rel=1e-6)
    offsets, weights = broadening_kernel(q, wavelength=WAVELENGTH, distance_mm=DISTANCE_MM, alpha_deg=ALPHA,
                                         footprint=Footprint(0.026, None))
    sigma = math.sqrt(float(np.sum(weights * offsets ** 2)))
    expected = 0.026 / math.sin(math.radians(ALPHA)) * per_mm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    assert sigma == pytest.approx(expected, rel=0.02)
    assert Footprint(0.026, 5.0).fwhm_mm(ALPHA) == 5.0  # a Gaussian cut by a shorter sample: as wide as the sample


def test_a_footprint_longer_than_the_lit_length_is_not_removed_and_the_result_says_which_to_check() -> None:
    """Peaks lit over 2 mm, the user gives 10 mm: the convolved model cannot be as narrow as the data, so the fit
    without the footprint is kept and the note asks to check Beam height and Sample length; 2 mm gives 30 nm."""
    curve = _frame(30.0, Footprint(None, 2.0))
    wrong = fit_peaks_in_window(curve, _setup(sample_length_mm=10.0))
    assert wrong.footprint["removed"] is False and "check Beam height and Sample length" in wrong.footprint_note
    assert wrong.rows[0].size_range_nm is None and wrong.rows[0].broadening == 0.0
    right = fit_peaks_in_window(curve, _setup(sample_length_mm=2.0))
    assert right.footprint["removed"] and right.rows[0].size_nm == pytest.approx(30.0, abs=3.0)


def test_a_lower_bound_size_is_given_without_plus_minus() -> None:
    """“≥ 50.03 ± 0.70 nm” reads as a measured size; a bound keeps the place of its error but not the ±."""
    from src.gimap.shared.numbers import size_text

    assert size_text(50.0312, 0.70, True) == "≥ 50.03"
    assert size_text(50.0312, 0.70, False) == "50.03 ± 0.70"
    assert size_text(50.0312, None, True).startswith("≥ 50")
    assert size_text(None, None, True) == "—"
