"""Neighbouring peaks whose fit windows overlap are fitted together (Physics and Methods 7.4, "Neighbouring peaks").

Alone, the ±3 FWHM window of one ring takes in the flank of a resolved neighbour, which a linear background cannot
follow: at high counts χ²_red runs into the thousands, the peaks are called poor fits and their errors grow by
√χ²_red. Fitted together, two Gaussians on one line describe them as well as an isolated peak is described.
All curves here are invented.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.gimap.features.assistant.application.pipeline_rows import JOINT_MODEL, peak_fit
from src.gimap.shared import radial_peaks
from src.gimap.shared.profiles import Profile
from src.gimap.shared.radial_peaks import POOR_FIT_CHI2, find_peaks

STEP = 0.0035
SIGMA_OF_FWHM = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))


def _curve(peaks, *, scale=1.0, seed=0, background=(40.0, -5.0), q=(0.6, 1.4)):
    """Counts per bin: Gaussians (centre, FWHM, height) on a sloping background, with Poisson noise."""
    x = np.arange(q[0], q[1], STEP)
    mean = background[0] + background[1] * (x - x[0])
    for center, fwhm, height in peaks:
        mean = mean + height * np.exp(-0.5 * ((x - center) / (fwhm * SIGMA_OF_FWHM)) ** 2)
    counts = np.random.default_rng(seed).poisson(mean * scale).astype(float)
    return Profile.of(x, counts, np.sqrt(np.maximum(counts, 1.0)))


PAIR = ((0.913, 0.024, 800.0), (1.010, 0.026, 950.0))
"""Two rings 3.9 FWHM apart: resolved, but each one's window reaches the other's flank."""


def test_two_resolved_neighbours_at_high_counts_are_fitted_together_and_fit_well():
    search = find_peaks(_curve(PAIR, scale=200.0))
    first, second = (min(search.peaks, key=lambda peak: abs(peak.q - center)) for center, _w, _h in PAIR)
    for peak, (center, fwhm, _height) in zip((first, second), PAIR):
        assert "poor_fit" not in peak.flags
        assert peak.reduced_chi2 < 2.0
        assert peak.q == pytest.approx(center, abs=4.0 * peak.q_err)
        assert peak.fwhm == pytest.approx(fwhm, rel=0.02)
        assert peak.snr > 300.0
    assert first.joint_with == (second.q,) and second.joint_with == (first.q,)
    # Each keeps its own window; the record drawn in the Results has the neighbour's Gaussian in its model.
    assert first.window != second.window
    record = peak_fit(search, second)
    assert record["model"] == JOINT_MODEL
    assert [round(item["q"], 6) for item in record["neighbours"]] == [round(first.q, 6)]


def test_one_by_one_the_same_neighbours_are_poor_fits(monkeypatch):
    """What the joint fit replaces: the single fits of the same curve."""
    monkeypatch.setattr(radial_peaks, "_fit_neighbours_together", lambda data, peaks, *rest: peaks)
    search = find_peaks(_curve(PAIR, scale=200.0))
    near = [peak for peak in search.peaks if abs(peak.q - 0.96) < 0.06]
    assert len(near) == 2 and all("poor_fit" in peak.flags for peak in near)
    assert all(not peak.joint_with for peak in near)


def test_an_isolated_peak_is_fitted_alone_as_before():
    search = find_peaks(_curve(((1.0, 0.026, 900.0),), scale=50.0))
    (peak,) = [peak for peak in search.peaks if abs(peak.q - 1.0) < 0.02]
    assert peak.joint_with == ()
    assert peak_fit(search, peak)["model"] == "Gaussian on a local linear background"
    assert "neighbours" not in peak_fit(search, peak)


def test_peaks_far_apart_are_not_grouped_even_if_their_windows_touch():
    far = ((0.80, 0.020, 600.0), (1.05, 0.020, 600.0))  # 12 FWHM apart
    search = find_peaks(_curve(far, scale=100.0))
    assert all(peak.joint_with == () for peak in search.peaks)


def test_a_spike_beside_a_ring_stays_out_of_its_fit():
    """A spike two bins wide far above the background (hot pixels, a module edge) is not a Gaussian a ring can share."""
    profile = _curve(((1.0, 0.026, 900.0),), scale=50.0)
    y = profile.y.copy()
    spike = int(np.argmin(np.abs(profile.x - 1.05)))
    y[spike:spike + 2] += 1.0e5
    search = find_peaks(Profile.of(profile.x, y, np.sqrt(np.maximum(y, 1.0))))
    ring = min(search.peaks, key=lambda peak: abs(peak.q - 1.0))
    spikes = [peak for peak in search.peaks if "spike" in peak.flags]
    assert spikes and all(peak.joint_with == () for peak in spikes)
    assert all(abs(q - spikes[0].q) > 1e-6 for q in ring.joint_with)


def test_a_joint_fit_that_would_spoil_a_good_single_fit_is_not_kept(monkeypatch):
    """Kept only when it fits better than the worst single fit and does not make a good single fit poor."""
    real = radial_peaks._fit_group

    def worse(data, group, step):
        params, errors, _chi2, reference, areas = real(data, group, step)
        return params, errors, 5.0 * POOR_FIT_CHI2, reference, areas

    monkeypatch.setattr(radial_peaks, "_fit_group", worse)
    search = find_peaks(_curve(PAIR, scale=0.5, seed=3))  # few counts: the single fits are good
    near = [peak for peak in search.peaks if abs(peak.q - 0.96) < 0.06]
    assert near and all(peak.joint_with == () for peak in near)
    assert all(peak.reduced_chi2 <= POOR_FIT_CHI2 for peak in near)


def test_a_neighbour_that_is_only_the_flank_of_a_strong_peak_is_left_out(monkeypatch):
    """A candidate that the joint fit finds insignificant was part of the strong peak's flank: it goes, and the strong
    peak keeps its own fit."""
    def flank_only(data, group, step):
        params = []
        for peak in group:
            params += [peak.height, peak.q, peak.fwhm]
        params = np.asarray(params + [group[0].background, 0.0])
        errors = np.ones_like(params)
        errors[0] = 10.0 * params[0]  # the first peak: no longer significant
        return params, errors, 1.0, group[0].q, [1.0] * len(group)

    profile = _curve(PAIR, scale=200.0)
    together = radial_peaks._fit_neighbours_together
    monkeypatch.setattr(radial_peaks, "_fit_neighbours_together", lambda data, peaks, *rest: peaks)
    near = [peak for peak in find_peaks(profile).peaks if abs(peak.q - 0.96) < 0.06]  # the single fits
    monkeypatch.setattr(radial_peaks, "_fit_group", flank_only)
    kept = together(profile, list(near), np.zeros(profile.x.size), STEP, 3.0, 0.02)
    assert [peak.q for peak in kept] == [near[1].q]
    assert kept[0].joint_with == ()


def test_a_joint_fit_that_turns_a_peak_into_a_halo_is_not_kept(monkeypatch):
    """A weak bump between two peaks over a wide window: one line cannot follow a curved background, and a joint fit
    can take the curvature up in a broad Gaussian. That describes the curve differently, not the same peaks better:
    the single fits stand."""
    real = radial_peaks._fit_group

    def broadened(data, group, step):
        params, errors, chi2, reference, areas = real(data, group, step)
        params = params.copy()
        params[2] *= radial_peaks.GROUP_WIDTH_CHANGE * 1.2
        return params, errors, chi2, reference, areas

    monkeypatch.setattr(radial_peaks, "_fit_group", broadened)
    search = find_peaks(_curve(PAIR, scale=200.0))
    near = [peak for peak in search.peaks if abs(peak.q - 0.96) < 0.06]
    assert near and all(peak.joint_with == () for peak in near)


def test_two_peaks_chained_only_through_a_dropped_middle_one_are_not_fitted_together(monkeypatch):
    """Three rings whose outer two overlap only the middle one's window: when the joint fit finds the middle one
    insignificant, the outer two are grouped again only if their own windows overlap — here they do not."""
    trio = ((0.85, 0.024, 800.0), (0.95, 0.024, 60.0), (1.05, 0.024, 800.0))
    profile = _curve(trio, scale=200.0, q=(0.6, 1.3))
    together = radial_peaks._fit_neighbours_together
    monkeypatch.setattr(radial_peaks, "_fit_neighbours_together", lambda data, peaks, *rest: peaks)
    single = [min(find_peaks(profile).peaks, key=lambda peak: abs(peak.q - center)) for center, _w, _h in trio]
    first, middle, last = single
    assert last.window[0] > first.window[1]  # (the outer windows do not overlap)
    asked = []

    def middle_insignificant(data, group, step):
        asked.append([round(peak.q, 2) for peak in group])
        params = []
        for peak in group:
            params += [peak.height, peak.q, peak.fwhm]
        params = np.asarray(params + [group[0].background, 0.0])
        errors = np.ones_like(params)
        if middle in group:
            errors[3 * group.index(middle)] = 10.0 * params[3 * group.index(middle)]
        return params, errors, 1.0, group[0].q, [1.0] * len(group)

    monkeypatch.setattr(radial_peaks, "_fit_group", middle_insignificant)
    kept = together(profile, list(single), np.zeros(profile.x.size), STEP, 3.0, 0.02)
    assert asked[0] == [0.85, 0.95, 1.05] and [0.85, 1.05] not in asked
    assert [round(peak.q, 2) for peak in kept] == [0.85, 1.05]
    assert all(peak.joint_with == () for peak in kept)


def test_every_peak_has_the_error_of_its_area_from_the_fit_covariance():
    """σ(area) of a Gaussian, A ∝ h·w: from the covariance of height and width, their (negative) correlation
    included, so it is no larger than the uncorrelated sum and finite for single and joint fits alike."""
    for curve in (_curve(PAIR, scale=200.0), _curve(((0.95, 0.03, 600.0),), scale=50.0, seed=2)):
        for peak in find_peaks(curve).peaks:
            if "fit_failed" in peak.flags:
                continue
            assert np.isfinite(peak.area_err) and 0.0 < peak.area_err < peak.area
            height_err = peak.height / peak.snr
            uncorrelated = peak.area * np.hypot(height_err / peak.height, peak.fwhm_err / peak.fwhm)
            assert peak.area_err <= 1.000001 * uncorrelated
