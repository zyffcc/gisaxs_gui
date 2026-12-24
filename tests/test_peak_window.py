"""Several peaks and an amorphous halo in one q window (invented curves): the values come back, Xc with an
honest error, and what the data cannot tell is said instead of a number."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.gimap.features.analyze.application.peak_window import (
    AmorphousCurve, WindowCurve, WindowSetup, fit_peaks_in_window, read_amorphous_curve,
)
from src.gimap.features.analyze.application.peak_window_seeds import seed_search, find_seeds
from src.gimap.features.analyze.application.peak_window_table import (
    TABLE_COLUMNS, chi2_note, relative_areas, table_rows,
)
from src.gimap.features.analyze.domain.peak_fit import shape
from src.gimap.features.analyze.application.peak_window_footprint import AS_WIDE_SIZE, NOT_SIGNIFICANT_SIZE
from src.gimap.features.analyze.domain.peak_window import (
    AT_GAP, HALO_GAUSSIAN, HALO_NONE, HALO_REFERENCE, NOT_SIGNIFICANT, _inside, fit_window,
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


def test_starting_peaks_at_one_place_are_fitted_as_one_and_said_so() -> None:
    """Three clicks on one peak (or a saved list with a peak twice): one peak, with a plain note, not the optimiser's
    complaint about its bounds."""
    q, y, sigma, _, _ = _curve(centres=(1.50,), widths=(0.03,), areas=(1.0,))
    fit = fit_window(q, y, sigma, WINDOW, [1.50, 1.50, 1.50])
    one = fit_window(q, y, sigma, WINDOW, [1.50])
    assert fit.ok and len(fit.peaks) == 1 and fit.peaks[0].area == pytest.approx(one.peaks[0].area, rel=1e-6)
    assert fit.message.startswith("starting peaks at 1.5, 1.5 Å⁻¹ lie within one point of the curve of another")
    assert one.message == ""
    from src.gimap.features.analyze.domain.peak_window import _distinct

    kept, note = _distinct([{"center": 1.5}, {"center": 1.5}], 0.0)  # (repeated x: a step of 0)
    assert len(kept) == 1 and note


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
    assert len(table_rows(result)[0]) == len(TABLE_COLUMNS) == 17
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
    from src.gimap.features.analyze.application.peak_window_seeds import default_window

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


def test_a_chi2_far_from_one_says_what_the_errors_rest_on() -> None:
    """Above 10 the scatter makes the errors; below 0.2 the points scatter much less than their σ (bins sharing
    pixels, a summed or smoothed curve), so the ± kept from σ are larger than the scatter gives."""
    from src.gimap.features.analyze.application.peak_window_table import chi2_note, table_comments

    assert chi2_note(1.0) == "" and chi2_note(float("nan")) == ""
    assert chi2_note(25.0).startswith("χ²ᵣ = 25: the points scatter about the fit far more")
    assert chi2_note(0.05).startswith("χ²ᵣ = 0.05: the points scatter about the fit much less than their σ")
    q, y, sigma, _, _ = _curve()
    setup = WindowSetup(WINDOW, (1.50, 1.54), halo=HALO_GAUSSIAN, curve="radial")
    loose = fit_peaks_in_window(WindowCurve("radial", "Full ring", q, y, 10.0 * sigma, "film.tif"), setup)
    assert loose.fit.chi2_red < 0.2 and any("much less than their σ" in line for line in table_comments(loose))


def test_xc_at_grazing_incidence_names_the_substrate_unless_a_background_frame_was_subtracted() -> None:
    """The halo of a film on glass or SiO₂ holds the substrate's scattering too: a frame at grazing incidence without
    a frame of the bare substrate subtracted says so beside Xc, in the record and in the table header."""
    from src.gimap.features.analyze.application.peak_window import XC_SUBSTRATE
    from src.gimap.features.analyze.application.peak_window_table import table_comments

    q, y, sigma, _, _ = _curve()
    setup = WindowSetup(WINDOW, (1.50, 1.54), halo=HALO_GAUSSIAN, curve="radial")
    grazing = fit_peaks_in_window(WindowCurve("radial", "Full ring", q, y, sigma, "film.tif", grazing=True), setup)
    assert grazing.substrate_note == XC_SUBSTRATE and grazing.record()["crystallinity"]["substrate"] == XC_SUBSTRATE
    assert XC_SUBSTRATE in table_comments(grazing)
    for curve in (WindowCurve("radial", "Full ring", q, y, sigma, "film.tif", grazing=True, background_subtracted=True),
                  WindowCurve("radial", "Full ring", q, y, sigma, "powder.tif")):
        result = fit_peaks_in_window(curve, setup)
        assert not result.substrate_note and result.record()["crystallinity"]["substrate"] is None
    from src.gimap.features.analyze.application.peak_window_batch import window_comments

    assert XC_SUBSTRATE in window_comments(setup, "fresh", [{"substrate": True}])
    assert XC_SUBSTRATE not in window_comments(setup, "fresh", [{"substrate": False}])


def test_window_curves_read_the_background_frame_of_the_analysis() -> None:
    """Whether a frame of the bare substrate was subtracted comes from the analysis's own corrections (the field of
    FrameAnalysis), so the substrate note is not given for a frame that had one."""
    import dataclasses
    from types import SimpleNamespace

    from src.gimap.features.analyze.application.models import FrameAnalysis
    from src.gimap.features.analyze.application.peak_window import window_curves
    from src.gimap.features.analyze.domain import GIWAXS, Corrections

    assert "corrections" in {item.name for item in dataclasses.fields(FrameAnalysis)}
    curve = SimpleNamespace(key="full", title="full", x=np.linspace(0.5, 2.0, 50), intensity=np.ones(50), sigma=None,
                            x_label="q (Å⁻¹)", is_empty=False, region={"sector": "full"})
    for background, subtracted in (("", False), ("bare_substrate.tif", True)):
        analysis = SimpleNamespace(reduction=SimpleNamespace(kind=GIWAXS, curves=[curve]), path="frame.tif",
                                   frame_index=0, frame_count=1, geometry=None,
                                   corrections=Corrections(background_path=background))
        assert [item.background_subtracted for item in window_curves(analysis)] == [subtracted]


def test_find_peaks_finds_a_peak_a_narrow_window_holds_few_widths_of() -> None:
    """A twelfth of 80 bins is narrower than a peak of 9 bins FWHM: the envelope followed the peak and Find Peaks
    found nothing in 0.38-0.56 Å⁻¹, though it did in 0.10-0.60 (a blind walkthrough on the public P08 frame)."""
    q = np.arange(0.30, 0.66, 0.00225)
    model = 40.0 + 30.0 * np.exp(-q / 0.2) + 25.0 * np.exp(-4 * np.log(2) * ((q - 0.452) / 0.02) ** 2)
    intensity = np.random.default_rng(8).poisson(model * 50.0) / 50.0
    curve = WindowCurve("radial", "I(q)", q, intensity, np.sqrt(intensity / 50.0), "film.tif")
    for window in ((0.38, 0.56), (0.30, 0.65)):
        assert find_seeds(curve, window) == pytest.approx((0.452,), abs=0.003), window


def test_the_top_of_a_tall_halo_is_reported_and_left_to_the_halo_when_the_fit_has_one() -> None:
    """On a polymer the halo is far taller than the weak Bragg peaks: an envelope narrower than the halo cuts its top
    off, which then stood as a "peak" that Fit Peaks fitted as a crystalline one."""
    q = np.linspace(0.5, 2.0, 300)
    halo = 1000.0 * np.exp(-4 * np.log(2) * ((q - 1.1) / 0.6) ** 2)
    model = 100.0 + halo + 300.0 * np.exp(-4 * np.log(2) * ((q - 1.4) / 0.03) ** 2)
    intensity = np.random.default_rng(3).poisson(model).astype(float)
    curve = WindowCurve("radial", "I(q)", q, intensity, np.sqrt(model), "film.tif")
    plain, with_halo = seed_search(curve, (0.5, 2.0)), seed_search(curve, (0.5, 2.0), halo=True)
    assert len(plain.broad) == 1 and abs(plain.broad[0] - 1.1) < 0.1
    assert plain.broad[0] in plain.seeds  # without a halo in the fit the person is told, and nothing is lost
    assert with_halo.broad == plain.broad and plain.broad[0] not in with_halo.seeds
    assert min(abs(seed - 1.4) for seed in with_halo.seeds) < 0.005
    assert find_seeds(curve, (0.5, 2.0), halo=True) == with_halo.seeds


def test_a_curve_without_sigma_is_fitted_unweighted_with_errors_from_the_residual_variance() -> None:
    """With unit weights χ²ᵣ is the residual variance in intensity units: scaling the covariance by max(1, χ²ᵣ) left
    the errors of a curve of small numbers (variance below 1) far too small."""
    q = np.linspace(1.0, 2.0, 200)
    clean = 0.05 + 0.4 * np.exp(-4 * np.log(2) * ((q - 1.5) / 0.05) ** 2)
    noisy = clean + np.random.default_rng(4).normal(0, 0.01, q.size)  # variance 1e-4: χ²ᵣ ≈ 1e-4 with σ = 1
    fit = fit_window(q, noisy, None, (1.0, 2.0), (1.5,))
    weighted = fit_window(q, noisy, np.full(q.size, 0.01), (1.0, 2.0), (1.5,))
    assert not fit.weighted and weighted.weighted and fit.chi2_red < 1e-3
    assert fit.peaks[0].center_err == pytest.approx(weighted.peaks[0].center_err, rel=0.1)


def test_a_gap_of_the_curve_under_a_peak_is_noted() -> None:
    q, y, sigma, _, _ = _curve(centres=(1.50, 1.80), widths=(0.012, 0.012), areas=(1.0, 1.0), halo_area=0.0)
    keep = ~((q > 1.505) & (q < 1.53))  # bins without pixels beside the first peak, none near the second
    fit = fit_window(q[keep], y[keep], sigma[keep], WINDOW, [1.50, 1.80])
    assert fit.ok and AT_GAP in fit.peaks[0].note and AT_GAP not in fit.peaks[1].note
    assert AT_GAP not in fit_window(q, y, sigma, WINDOW, [1.50, 1.80]).peaks[0].note


def test_a_peak_whose_width_is_not_determined_has_no_size_and_no_halo_verdict() -> None:
    """A weak order fitted wide is not significant: no size, and not "a broad halo … amorphous"."""
    q, y, sigma, _, _ = _curve(centres=(1.50, 1.80), widths=(0.012, 0.3), areas=(1.0, 0.002), halo_area=0.0)
    curve = WindowCurve("radial", "Full ring", q, y, sigma, "film.tif")
    result = fit_peaks_in_window(curve, WindowSetup(WINDOW, (1.50, 1.80), curve="radial"))
    weak = result.rows[1]
    assert NOT_SIGNIFICANT in weak.note and weak.size_nm is None
    assert weak.size_note in (NOT_SIGNIFICANT_SIZE, AS_WIDE_SIZE) and "halo" not in weak.size_note


def test_every_peak_has_its_window_spread_in_its_error():
    """A strong asymmetric peak (a tail on its high-q side) fitted as one pseudo-Voigt: χ²ᵣ is far above 1, the ± are
    scaled by √χ²ᵣ and combined with how far q moves with each window edge 5 % in or out; a peak the shape describes
    has its spread measured as well. Neither moves by more than its fit's error, so no note says so. Invented
    counts."""

    q = np.linspace(0.05, 0.17, 600)
    tail = np.where(q > 0.1075, np.exp(-(q - 0.1075) / 0.004), 0.0) * 0.4
    clean = 2e5 * (np.exp(-0.5 * ((q - 0.1075) / 0.0015) ** 2) + tail) + 500.0
    sigma = np.sqrt(clean)
    noisy = clean + np.random.default_rng(3).normal(0.0, sigma)
    curve = WindowCurve("radial", "Full ring", q, noisy, sigma, "calibrant.edf")
    result = fit_peaks_in_window(curve, WindowSetup((0.092, 0.122), (0.1075,), curve="radial"))
    assert result.fit.chi2_red > 10
    (row,) = result.rows
    assert row.window_spread is not None and row.window_spread > 0
    assert row.q_err == pytest.approx(math.hypot(row.fit_q_err, row.window_spread))
    assert row.d_err == pytest.approx(row.d * row.q_err / row.q)
    assert "include how far each peak moves with the window's edges" in chi2_note(result.fit.chi2_red)
    symmetric = 2e5 * np.exp(-0.5 * ((q - 0.1075) / 0.0015) ** 2) + 500.0
    plain = WindowCurve("radial", "Full ring", q, symmetric + np.random.default_rng(4).normal(0.0, np.sqrt(symmetric)),
                        np.sqrt(symmetric), "calibrant.edf")
    fitted = fit_peaks_in_window(plain, WindowSetup((0.092, 0.122), (0.1075,), profile="gaussian", curve="radial"))
    peak = fitted.rows[0]
    assert fitted.fit.chi2_red < 2 and peak.window_spread is not None and "window" not in peak.note
    assert peak.q_err == pytest.approx(peak.fit_q_err, rel=0.01)  # (the window moves it far less than its error)


def test_the_window_spread_is_named_by_the_axis_and_not_measured_without_a_window_to_move():
    """Along a q-box cut the note names the axis and 2π/|axis|; a window that spans the whole curve with peaks near
    both its edges has no window to move to, so no spread (not a spread of 0); a peak below its significance gets
    none; a peak that moves by more than 15 % of its q is decided by the window."""
    from dataclasses import replace

    from src.gimap.features.analyze.application.peak_window import _window_spread, _with_window_spread

    q = np.linspace(0.05, 0.17, 600)
    clean = 2e5 * np.exp(-0.5 * ((q - 0.1075) / 0.0015) ** 2) + 500.0
    curve = WindowCurve("radial", "Full ring", q, clean, np.sqrt(clean), "film.edf")
    result = fit_peaks_in_window(curve, WindowSetup((0.092, 0.122), (0.1075,), curve="radial"))
    row = result.rows[0]
    (along,) = _with_window_spread(result.rows, [2e-5], "qz")
    stat = f"{row.q_err:.2g}"
    assert along.note.endswith(f"the ± combines the fit's ±{stat} Å⁻¹ with ±2e-05 Å⁻¹, how far qz moves with each "
                               f"window edge 5 % in or out (2π/|qz| by {row.d * 2e-5 / row.q:.2g} Å)")
    assert along.fit_q_err == row.q_err and along.q_err == pytest.approx(math.hypot(row.q_err, 2e-5))
    (no_spacing,) = _with_window_spread((replace(row, d=math.nan),), [2e-5])
    assert no_spacing.note.endswith("±2e-05 Å⁻¹, how far q moves with each window edge 5 % in or out")
    (absent,) = _with_window_spread((replace(row, note=NOT_SIGNIFICANT, window_spread=None),), [2e-5])
    assert absent.note == NOT_SIGNIFICANT and absent.window_spread is None
    (decided,) = _with_window_spread(result.rows, [0.2 * row.q])
    assert "the window decides this position: q moves by 20 %" in decided.note
    # every refit failed: said, not left as a small ±; a centre at the window's edge gets nothing (no position)
    (failed,) = _with_window_spread(result.rows, [])
    assert failed.note.endswith("how far q moves with the window's edges is not known (the fits with an edge moved "
                                "5 % failed): the ± is the fit's statistical error only")
    assert failed.q_err == row.q_err
    from src.gimap.features.analyze.domain.peak_window import AT_EDGE

    at_edge = replace(row, note=AT_EDGE)
    (edge,) = _with_window_spread((at_edge,), [2e-5])
    assert edge == at_edge
    whole = WindowSetup((float(q[0]), float(q[-1])), (float(q[3]), float(q[-4])), curve="radial")
    assert _window_spread(curve, whole, result.fit, lambda window: result.fit) is None
