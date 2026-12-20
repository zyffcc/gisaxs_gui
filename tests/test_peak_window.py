"""Several peaks and an amorphous halo in one q window (invented curves): the values come back, Xc with an
honest error, and what the data cannot tell is said instead of a number."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.gimap.features.analyze.application.peak_window import (
    TABLE_COLUMNS, AmorphousCurve, WindowCurve, WindowSetup, find_seeds, fit_peaks_in_window, read_amorphous_curve,
    relative_areas, table_rows,
)
from src.gimap.features.analyze.domain.peak_fit import shape
from src.gimap.features.analyze.domain.peak_window import (
    HALO_GAUSSIAN, HALO_NONE, HALO_REFERENCE, _inside, fit_window,
)

WINDOW = (1.1, 2.1)
HALO = (1.6, 0.5)  # centre and FWHM in Å⁻¹


def _curve(*, xc=None, centres=(1.50, 1.54), widths=(0.012, 0.012), areas=(1.0, 0.6), halo_area=1.5, seed=0,
           counts=4000.0):
    """Counts-like intensities: peaks (pseudo-Voigt, η 0.3), a Gaussian halo and a straight background, with
    Poisson-like noise. ``xc``: the halo scaled so that the window holds that crystallinity."""
    q = np.linspace(0.9, 2.3, 700)
    peaks = sum(a * shape(q, c, w, 0.3, "pseudo_voigt") for c, w, a in zip(centres, widths, areas))
    inside = sum(a * _inside(c, w, 0.3, "pseudo_voigt", *WINDOW) for c, w, a in zip(centres, widths, areas))
    if xc is not None:
        halo_area = inside * (1.0 - xc) / xc / _inside(HALO[0], HALO[1], 0.0, "gaussian", *WINDOW)
    unit_halo = shape(q, HALO[0], HALO[1], 0.0, "gaussian")
    clean = peaks + halo_area * unit_halo + 0.3 + 0.1 * (q - 0.9)
    sigma = np.sqrt(clean / counts)
    rng = np.random.default_rng(seed)
    truth = inside / (inside + halo_area * _inside(HALO[0], HALO[1], 0.0, "gaussian", *WINDOW))
    return q, clean + rng.normal(0.0, sigma), sigma, truth, unit_halo


@pytest.mark.parametrize("halo", [HALO_GAUSSIAN, HALO_REFERENCE])
def test_an_overlapping_doublet_on_a_halo_comes_back(halo) -> None:
    q, y, sigma, truth, unit_halo = _curve()
    fit = fit_window(q, y, sigma, WINDOW, [1.50, 1.54], halo=halo, reference=(q, unit_halo), halo_min_fwhm=0.25)
    assert fit.ok and 0.7 < fit.chi2_red < 1.4
    for peak, centre, area in zip(fit.peaks, (1.50, 1.54), (1.0, 0.6)):
        assert abs(peak.center - centre) < 0.002 and abs(peak.area / area - 1.0) < 0.03 and not peak.note
    assert abs(fit.crystallinity - truth) < 0.02 and not fit.crystallinity_note
    assert abs(fit.crystallinity - truth) < 3.0 * fit.crystallinity_err + 1e-3
    assert set(fit.parts) == {"peak 1", "peak 2", "halo", "background"}
    assert np.allclose(sum(fit.parts.values()), fit.fitted)


def test_a_known_crystallinity_lies_within_its_error() -> None:
    misses = []
    for seed in range(6):
        q, y, sigma, truth, _ = _curve(xc=0.40, seed=seed, counts=400.0)
        fit = fit_window(q, y, sigma, WINDOW, [1.50, 1.54], halo=HALO_GAUSSIAN, halo_min_fwhm=0.25)
        assert abs(truth - 0.40) < 1e-9 and fit.crystallinity_err > 0
        misses.append(abs(fit.crystallinity - truth) / fit.crystallinity_err)
    assert sum(miss > 2.0 for miss in misses) <= 1, misses  # (a 2σ error: about 1 in 20 outside)


def test_a_window_too_narrow_for_the_halo_says_so_instead_of_a_number() -> None:
    q, y, sigma, _, _ = _curve()
    half = 0.3 * HALO[1]  # the window is 0.6 × the halo's FWHM
    fit = fit_window(q, y, sigma, (HALO[0] - half, HALO[0] + half), [1.50, 1.54], halo=HALO_GAUSSIAN,
                     halo_min_fwhm=0.25)
    assert fit.ok and math.isnan(fit.crystallinity)
    assert "outside the window" in fit.crystallinity_note or "trades off" in fit.crystallinity_note


def test_two_peaks_closer_than_their_width_are_unresolved_but_their_sum_is_kept() -> None:
    q, y, sigma, _, _ = _curve(centres=(1.50, 1.509), widths=(0.03, 0.03), areas=(1.0, 0.6))
    fit = fit_window(q, y, sigma, WINDOW, [1.50, 1.509], halo=HALO_GAUSSIAN, halo_min_fwhm=0.25)
    assert fit.ok
    assert all("unresolved" in peak.note for peak in fit.peaks)
    assert fit.peaks[0].unresolved_with == (1,) and fit.peaks[1].unresolved_with == (0,)
    assert abs(sum(peak.area for peak in fit.peaks) - 1.6) < 0.05


def test_peaks_without_a_halo_may_sit_on_any_straight_background() -> None:
    q = np.linspace(0.2, 0.6, 300)
    clean = 2.0 * shape(q, 0.35, 0.01, 0.0, "gaussian") + 1.5 * shape(q, 0.42, 0.015, 0.0, "gaussian") - 2.0 + q
    sigma = np.full_like(q, 0.02)
    y = clean + np.random.default_rng(1).normal(0.0, 0.02, q.size)
    fit = fit_window(q, y, sigma, (0.25, 0.55), [0.35, 0.42], profile="gaussian")
    assert fit.ok and fit.halo is None and math.isnan(fit.crystallinity) and fit.background[0] < 0
    assert [round(peak.center, 3) for peak in fit.peaks] == [0.35, 0.42] and fit.eta == 0.0


def test_what_cannot_be_fitted_says_why() -> None:
    q, y, sigma, _, _ = _curve()
    assert "no peaks" in fit_window(q, y, sigma, WINDOW, [], halo=HALO_NONE).message
    assert "points" in fit_window(q, y, sigma, (1.5, 1.505), [1.502]).message
    assert "too narrow" in fit_window(q, y, sigma, (1.5, 1.6), [1.54], halo=HALO_GAUSSIAN, halo_min_fwhm=0.25).message
    assert "does not cover" in fit_window(q, y, sigma, WINDOW, [1.5], halo=HALO_REFERENCE,
                                          reference=(q[q > 1.3], y[q > 1.3])).message


def test_a_series_starts_each_frame_from_the_last() -> None:
    q, y, sigma, _, _ = _curve()
    first = fit_window(q, y, sigma, WINDOW, [1.50, 1.54], halo=HALO_GAUSSIAN, halo_min_fwhm=0.25)
    q, y, sigma, _, _ = _curve(centres=(1.505, 1.545), seed=4)
    second = fit_window(q, y, sigma, WINDOW, [1.50, 1.54], halo=HALO_GAUSSIAN, halo_min_fwhm=0.25,
                        start=first.as_start())
    assert second.ok and abs(second.peaks[0].center - 1.505) < 0.002 and abs(second.peaks[1].center - 1.545) < 0.002


def test_the_use_case_adds_d_sizes_and_a_record(tmp_path) -> None:
    q, y, sigma, truth, unit_halo = _curve()
    curve = WindowCurve("radial", "Full ring", q, y, sigma, "film.tif")
    assert find_seeds(curve, WINDOW)[:2] == pytest.approx((1.50, 1.54), abs=0.01)
    result = fit_peaks_in_window(curve, WindowSetup(WINDOW, (1.50, 1.54), halo=HALO_GAUSSIAN, curve="radial"))
    first = result.rows[0]
    assert abs(first.d - 2 * math.pi / 1.50) < 0.01 and first.size_lower_bound and first.size_nm > 10
    assert "lower bound" in first.size_note
    record = result.record()
    assert record["crystallinity"]["Xc"] == pytest.approx(truth, abs=0.02) and record["setup"]["halo"] == "broad Gaussian"
    assert len(table_rows(result)[0]) == len(TABLE_COLUMNS) == 16
    shares = relative_areas(result.rows)
    assert max(shares) == pytest.approx(100.0) and all(0 < share <= 100 for share in shares)
    assert [row[TABLE_COLUMNS.index("area (% of largest)")] for row in table_rows(result)] == pytest.approx(shares)
    with_width = fit_peaks_in_window(curve, WindowSetup(WINDOW, (1.50, 1.54), instrument_fwhm=0.005))
    assert not with_width.rows[0].size_lower_bound and with_width.rows[0].size_nm > first.size_nm
    path = tmp_path / "amorphous.csv"
    path.write_text("q,I\n" + "\n".join(f"{a},{b}" for a, b in zip(q, unit_halo)), encoding="utf-8")
    amorphous = read_amorphous_curve(path)
    assert isinstance(amorphous, AmorphousCurve) and amorphous.q.size == q.size
    scaled = fit_peaks_in_window(curve, WindowSetup(WINDOW, (1.50, 1.54), halo=HALO_REFERENCE, amorphous=amorphous))
    assert scaled.fit.crystallinity == pytest.approx(truth, abs=0.02)
    assert scaled.record()["setup"]["amorphous_curve"] == str(path)


def test_a_cut_along_qy_opens_past_its_central_peak_and_weak_reflections_get_a_starting_peak() -> None:
    """Standing cylinders (invented): the specular and beam tail at qy = 0 are left out of the window, and the weak √3
    and 2 reflections (1.5 % and 1 % of the first) are found as well as the first and the √7."""
    from src.gimap.features.analyze.application.peak_window import default_window

    q1 = 0.0242
    qy = np.linspace(-0.09, 0.09, 501)
    model = 4.0 + 3000.0 * np.exp(-np.abs(qy) / 0.003)
    for ratio, height in ((1.0, 3000.0), (math.sqrt(3), 45.0), (2.0, 30.0), (math.sqrt(7), 400.0)):
        model = model + height * (np.exp(-0.5 * ((qy - q1 * ratio) / 0.001) ** 2)
                                  + np.exp(-0.5 * ((qy + q1 * ratio) / 0.001) ** 2))
    intensity = np.random.default_rng(5).poisson(model * 20.0) / 20.0
    curve = WindowCurve("horizontal", "Horizontal cut I(qy)", qy, intensity, np.sqrt(np.maximum(intensity, 1) / 20.0),
                        "film.tif", lateral=True)
    low, high = default_window(curve)
    assert 0.008 < low < q1 - 0.003 and high == pytest.approx(0.09)
    seeds = find_seeds(curve, (low, high))
    assert seeds == pytest.approx(tuple(q1 * r for r in (1.0, math.sqrt(3), 2.0, math.sqrt(7))), abs=0.0005)
    radial = WindowCurve("radial", "Full ring", np.abs(qy[250:]), intensity[250:], None, "film.tif")
    assert default_window(radial)[0] == pytest.approx(0.0)  # a curve of q opens whole


def test_a_shoulder_on_the_flank_of_a_strong_peak_gets_no_starting_peak_but_a_resolved_doublet_does() -> None:
    q = np.linspace(0.5, 2.0, 1501)
    sigma = 0.01 / 2.3548

    def seeds(second: float):
        model = 50.0 + 2000.0 * np.exp(-0.5 * ((q - 1.0) / sigma) ** 2) + 600.0 * np.exp(-0.5 * ((q - second) / sigma) ** 2)
        intensity = np.random.default_rng(2).poisson(model * 10.0) / 10.0
        return find_seeds(WindowCurve("radial", "I(q)", q, intensity, np.sqrt(intensity / 10.0), "film.tif"), (0.5, 2.0))

    assert seeds(1.004) == pytest.approx((1.0,), abs=0.002)  # 0.4 FWHM away: a flank
    assert seeds(1.015) == pytest.approx((1.0, 1.015), abs=0.002)  # 1.5 FWHM away: two peaks
