"""A background that changes around a GIWAXS ring is measured beside the ring and subtracted at each χ."""

import numpy as np
import pytest

from src.gimap.features.analyze.domain.binning import BinnedMean
from src.gimap.features.analyze.domain.crystal import fold_profile
from src.gimap.features.analyze.domain.curve_errors import PixelErrors
from src.gimap.features.analyze.domain.ring_side_bands import chi_background
from src.gimap.shared.ring_sectors import ChiBackground

Q0, FWHM = 1.0, 0.02
HALF = 0.75 * FWHM


def _pixels(background, *, ring=40.0, width_deg=20.0, spot=False, seed=1, size=400_000, eta=0.0, neighbour=0.0):
    """Pixels around a ring at Q0 (pseudo-Voigt in q with Lorentzian share ``eta``, oriented along the normal) on
    ``background(χ)``, Poisson noise."""
    rng = np.random.default_rng(seed)
    q = rng.uniform(Q0 - 6 * HALF, Q0 + 6 * HALF, size)
    chi = rng.uniform(-90.0, 90.0, size)
    level = background(chi) * (1.0 - 0.5 * (q - Q0))
    line = (1 - eta) * np.exp(-0.5 * ((q - Q0) / (FWHM / 2.3548)) ** 2) + eta / (1 + ((q - Q0) / (0.5 * FWHM)) ** 2)
    peak = ring * line * np.exp(-0.5 * (chi / width_deg) ** 2)
    expected = level + peak
    if spot:  # a spot of another reflection inside the upper side band
        expected = expected + 60 * np.exp(-0.5 * ((q - (Q0 + 2.2 * HALF)) / 0.0026) ** 2) * np.exp(
            -0.5 * ((chi - 40.0) / 4.0) ** 2)
    if neighbour:  # an arc of another reflection along the normal, inside the upper side band
        expected = expected + neighbour * np.exp(-0.5 * ((q - 1.033) / 0.0042) ** 2) * np.exp(-0.5 * (chi / 15.0) ** 2)
    return q, chi, rng.poisson(expected).astype(float)


def _levels(background, **kwargs):
    q, chi, signal = _pixels(background, **kwargs)
    inside = (q > Q0 - HALF) & (q < Q0 + HALF)
    b = float(np.mean(background(chi[inside])))
    found = chi_background(q, chi, signal, PixelErrors(), Q0 - HALF, Q0 + HALF, background=b, centre=Q0, fwhm=FWHM,
                           ring_chi=chi[inside])
    return found, (q, chi, signal, inside, b)


def test_a_flat_background_keeps_the_constant_b():
    found, _ = _levels(lambda chi: 100.0 + 0.0 * chi)
    assert not found.active and "does not change with χ" in found.note
    assert found.test["p"] > 0.01


def test_a_background_that_changes_around_the_ring_is_measured_in_sectors():
    truth = lambda chi: 100.0 + 40.0 * np.cos(np.radians(chi)) ** 2  # noqa: E731
    found, _ = _levels(truth)
    assert found.active and len(found.sectors) == 36
    assert np.max(np.abs(np.asarray(found.values) - truth(found.centres))) < 3 * max(found.sigma)
    # Recorded and read back as the ring profile keeps it
    again = ChiBackground.from_record(found.record())
    assert again is not None and np.allclose(again.at([-45.0, 0.0, 33.0]), found.at([-45.0, 0.0, 33.0]))


@pytest.mark.parametrize("ring, eta", [(200.0, 0.5), (200.0, 1.0), (1000.0, 0.5)])
def test_the_tails_of_a_strong_textured_ring_are_not_taken_for_background(ring, eta):
    """A pseudo-Voigt ring adds its tails to the side bands where it is strong; they come out with the line shape."""
    found, _ = _levels(lambda chi: 100.0 + 0.0 * chi, ring=ring, eta=eta, width_deg=12.0)
    assert not found.active and found.test["tail_share"] > 0.0


def test_an_arc_of_another_reflection_beside_the_ring_is_not_taken_for_background():
    """Only the upper side band holds the arc: the two bands do not change together there, and those sectors go."""
    found, _ = _levels(lambda chi: 100.0 + 0.0 * chi, neighbour=30.0)
    assert not found.active
    truth = lambda chi: 100.0 + 40.0 * np.cos(np.radians(chi)) ** 2  # noqa: E731
    found, _ = _levels(truth, neighbour=30.0)
    assert found.active and [-5.0, 0.0] in found.test["features"]
    # The arc's weak edge, within the 2 % the bands must agree to, still lifts the next sector by up to 3 %
    assert np.max(np.abs(np.asarray(found.values) - truth(found.centres))) < 3 * max(found.sigma) + 0.03 * 140.0


def test_a_small_change_stays_below_the_gate():
    found, _ = _levels(lambda chi: 100.0 + 4.0 * np.cos(np.radians(chi)) ** 2)
    assert not found.active  # 4 % of b: below the 5 % the gate asks for


def test_a_spot_in_a_side_band_is_left_to_its_neighbours():
    found, _ = _levels(lambda chi: 100.0 + 0.0 * chi, spot=True)
    assert not found.active and [35.0, 40.0] in found.test["features"]
    truth = lambda chi: 100.0 + 40.0 * np.cos(np.radians(chi)) ** 2  # noqa: E731
    found, _ = _levels(truth, spot=True)
    assert found.active and [35.0, 40.0] in found.test["features"]
    assert all(sector[0] != 35.0 for sector in found.sectors)  # left out: its neighbours stand for it
    # The spot's tail in the sectors beside it stays below the 5 % a feature needs: a few % of b at most
    assert np.max(np.abs(np.asarray(found.values) - truth(found.centres))) < 3.0


def _profile(q, chi, signal, inside):
    acc = BinnedMean.linear(-90.0, 90.0, 180)
    acc.add(chi[inside], signal[inside], errors=PixelErrors())
    return acc.result(counts=PixelErrors())


def _f(profile):
    from src.gimap.shared.ring_profile import measured_hermans

    keep = profile.measured
    return measured_hermans(profile.chi[keep], profile.value[keep], profile.sigma[keep], modes=profile.modes(keep))[:2]


@pytest.mark.parametrize("width_deg", [15.0, 30.0])
def test_subtracting_the_changing_background_recovers_f(width_deg):
    """f of the same ring on a flat background and on one that changes around it: equal within their statistical
    errors (the sector levels' included) with the sector levels, far off with a constant b."""
    _, (q, chi, signal, inside, b) = _levels(lambda chi: 100.0 + 0.0 * chi, ring=200.0, width_deg=width_deg)
    x, y, sigma, _ = _profile(q, chi, signal, inside)
    reference, reference_error = _f(fold_profile(x, y, sigma, b))
    truth = lambda c: 100.0 + 40.0 * np.cos(np.radians(c)) ** 2  # noqa: E731
    found, (q, chi, signal, inside, b) = _levels(truth, ring=200.0, width_deg=width_deg, seed=2)
    x, y, sigma, _ = _profile(q, chi, signal, inside)
    varying = fold_profile(x, y, sigma, found.at(x), modes=found.modes(x), level=b)
    f, error = _f(varying)
    allowed = 3.0 * np.hypot(error, reference_error)
    assert abs(f - reference) < allowed
    assert abs(_f(fold_profile(x, y, sigma, b))[0] - reference) > 5 * allowed
    assert varying.background == b and varying.background_bins is not None


def test_the_sector_errors_widen_f_and_rdoc():
    from src.gimap.features.analyze.domain.crystal.pole_figure import PoleFit
    from src.gimap.shared.ring_profile import measured_hermans

    found, (q, chi, signal, inside, b) = _levels(lambda c: 100.0 + 40.0 * np.cos(np.radians(c)) ** 2)
    x, y, sigma, _ = _profile(q, chi, signal, inside)
    profile = fold_profile(x, y, sigma, found.at(x), modes=found.modes(x), level=b)
    keep = profile.measured
    alone = measured_hermans(profile.chi[keep], profile.value[keep], profile.sigma[keep])[1]
    shared = measured_hermans(profile.chi[keep], profile.value[keep], profile.sigma[keep], modes=profile.modes(keep))[1]
    assert shared > alone
    plain = PoleFit(False, "gaussian", profile=fold_profile(x, y, sigma, found.at(x), level=b))
    widened = PoleFit(False, "gaussian", profile=profile)
    assert widened.relative_crystallinity["measured"] == pytest.approx(plain.relative_crystallinity["measured"])
    assert widened.relative_crystallinity["measured_err"] > plain.relative_crystallinity["measured_err"]


def test_the_rdoc_error_of_the_sector_levels_matches_their_draws():
    """σ(rDoC) of the sector levels (each sector once, the mean held at b) against draws of the levels."""
    from dataclasses import replace

    from src.gimap.features.analyze.domain.crystal.pole_figure import PoleFit

    found, (q, chi, signal, inside, b) = _levels(lambda c: 100.0 + 40.0 * np.cos(np.radians(c)) ** 2)
    x, y, sigma, _ = _profile(q, chi, signal, inside)
    counting = PoleFit(False, "gaussian", profile=fold_profile(x, y, sigma, found.at(x), level=b))
    both = PoleFit(False, "gaussian", profile=fold_profile(x, y, sigma, found.at(x), modes=found.modes(x), level=b))
    analytic = np.sqrt(both.relative_crystallinity["measured_err"] ** 2
                       - counting.relative_crystallinity["measured_err"] ** 2)
    rng = np.random.default_rng(7)
    values, errors, anchor = (np.asarray(item) for item in (found.values, found.sigma, found.anchor))
    drawn = []
    for _ in range(400):
        levels = values + errors * rng.standard_normal(values.size)
        levels = levels + (b - anchor @ levels)  # the mean stays at b
        moved = replace(found, values=tuple(levels))
        drawn.append(PoleFit(False, "gaussian", profile=fold_profile(x, y, sigma, moved.at(x), level=b))
                     .relative_crystallinity["measured"])
    assert np.std(drawn) == pytest.approx(analytic, rel=0.15)


def test_both_side_bands_must_change_together():
    """The lower band flat and an arc in the upper one, or the two changing in opposite senses, is no background."""
    from src.gimap.features.analyze.domain.ring_side_bands import _bands_disagree

    rng = np.random.default_rng(0)
    flat, sigma = np.full(20, 100.0), np.full(20, 0.3)
    upper = 80.0 + rng.normal(0.0, 0.3, 20)
    assert list(_bands_disagree(flat, sigma, upper, sigma, 6)) == []
    upper[8:12] += 10.0  # an arc of another reflection in the upper band only
    assert list(_bands_disagree(flat, sigma, upper, sigma, 6)) == [8, 9, 10, 11]
    change = 30.0 * np.cos(np.radians(np.linspace(-87.5, 87.5, 20))) ** 2
    assert _bands_disagree(100.0 + change, sigma, 100.0 - change, sigma, 6) is None
    together = 90.0 + 0.8 * change + rng.normal(0.0, 0.3, 20)
    assert list(_bands_disagree(100.0 + change, sigma, together, sigma, 6)) == []


def test_a_steep_small_angle_tail_is_not_taken_for_a_changing_background():
    """30 + 300 exp(−q / 0.25 Å⁻¹) under a textured ring at 0.40 Å⁻¹: the curvature is shared by every sector."""
    rng = np.random.default_rng(3)
    q, chi = rng.uniform(0.15, 0.65, 600_000), rng.uniform(-90.0, 90.0, 600_000)
    level = 30.0 + 300.0 * np.exp(-q / 0.25)
    for ring in (40.0, 200.0):
        peak = ring * np.exp(-0.5 * ((q - 0.40) / (0.02 / 2.3548)) ** 2) * np.exp(-0.5 * (chi / 15.0) ** 2)
        signal = rng.poisson(level + peak).astype(float)
        inside = (q > 0.37) & (q < 0.43)
        found = chi_background(q, chi, signal, PixelErrors(), 0.37, 0.43, background=float(np.mean(level[inside])),
                               centre=0.40, fwhm=0.02, ring_chi=chi[inside])
        assert not found.active and found.test["tail_share"] < 0.01


def test_the_result_says_the_background_changes_around_the_ring():
    """One line with the lowest and highest level, and the f a constant b gives only while f itself is given."""
    from dataclasses import replace

    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.analyze.application.pole_figure import PoleFigure
    from src.gimap.features.analyze.domain.crystal.pole_figure import PoleFit
    from src.gimap.features.analyze.presentation.indexing_texts import pole_result_text

    fit = PoleFit(True, "gaussian", values={"fwhm_deg": 20.0}, chi2_red=1.2, converged=True)
    result = PoleFigure(fit, (0.98, 1.02), 20.0, "given", False, 0.0, background_chi={"values": [12.0, 25.0]},
                        herman_constant_background=0.142)
    try:
        for language, line, constant in (
                ("en", "The background changes around the ring: 12.0–25.0 counts/pixel",
                 "With a background constant in χ, f would be 0.142."),
                ("zh", "背景沿环变化：12.0–25.0 计数/像素", "若背景与 χ 无关，f 将为 0.142。")):
            apply_language(language)
            assert line in pole_result_text(result) and constant in pole_result_text(result)
            no_ring = replace(result, ring_excess={"sigmas": 0.5})  # no ring above the background: no f to compare
            assert line in pole_result_text(no_ring) and constant not in pole_result_text(no_ring)
    finally:
        apply_language("en")


def test_the_weak_horizon_run_is_judged_against_the_ring_average_of_b():
    """Ring and background dim together next to the horizon: those bins stay out, as with b constant in χ."""
    from src.gimap.shared.ring_profile import fold_ring

    chi = np.linspace(-89.95, 89.95, 1800)
    near = abs(chi) >= 85.
    background = np.where(near, 4., 20.)
    intensity = np.where(near, 10., 100.) + background
    sigma = np.ones_like(chi)
    *_, horizon = fold_ring(chi, intensity, sigma, background, horizon_chi_deg=90.)
    assert horizon == (85, 90)
    *_, constant = fold_ring(chi, intensity, sigma, 19., horizon_chi_deg=90.)
    assert constant == (85, 90)


def test_a_ring_that_is_not_dimmed_keeps_its_bins_next_to_the_horizon():
    """A weak isotropic ring on a background that falls towards the horizon: its own net density stays."""
    from src.gimap.shared.ring_profile import fold_ring

    chi = np.linspace(-89.95, 89.95, 1800)
    background = 80. + 60. * np.cos(np.radians(chi)) ** 2
    intensity = 20. + background
    *_, horizon = fold_ring(chi, intensity, np.ones_like(chi), background, horizon_chi_deg=90.)
    assert horizon is None
