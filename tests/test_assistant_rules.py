"""Judgement the code makes so an agent does not have to: found on real GIWAXS data.

Each rule comes from a case where a plausible reading was wrong: a detector
spike taken for a peak, a halo given a crystallite size, a hexagonal series
built from artefacts, a flat halo called oriented, a calibration rejected for
its pixel residual although its lines sit where they should.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.gimap.features.assistant.domain import (
    Profile,
    assessment,
    caveat,
    compare_sectors,
    compare_verdict,
    energy_from_notes,
    find_peaks,
    incidence_from_notes,
    module_series,
    name_preference,
    ring_orientation,
    scherrer_size,
    standard_from_name,
)
from src.gimap.features.analyze.domain import find_bad_pixels
from src.gimap.features.calibration.domain import STANDARDS, best_by_lines, check_lines, detect_standard_keys


def _gaussian(q, center, fwhm, height):
    return height * np.exp(-0.5 * ((q - center) / (fwhm / 2.3548200450309493)) ** 2)


def _profile(peaks, *, spike_at=None, pixels=400.0, seed=1) -> Profile:
    rng = np.random.default_rng(seed)
    q = np.linspace(0.1, 2.6, 2000)
    truth = 4.0 / q**1.5 + 3.0
    for center, fwhm, height in peaks:
        truth = truth + _gaussian(q, center, fwhm, height)
    counts = rng.poisson(truth * pixels) / pixels
    if spike_at is not None:
        index = int(np.argmin(np.abs(q - spike_at)))
        counts[index : index + 2] += 300.0  # hot pixels on two bins
    sigma = np.sqrt(np.clip(truth, 1e-9, None) / pixels)
    return Profile.of(q, counts, sigma, np.full_like(q, pixels))


def test_a_spike_is_flagged_and_completes_no_series() -> None:
    # A two-bin spike at 1.08 sits exactly where the third lamellar order of 0.36 would be.
    lamellar = ((0.36, 0.02, 30.0), (0.72, 0.024, 12.0))
    search = find_peaks(_profile(lamellar, spike_at=1.08))
    spike = min(search.peaks, key=lambda peak: abs(peak.q - 1.08))
    assert abs(spike.q - 1.08) < 0.01 and "spike" in spike.flags
    assert caveat(spike).startswith("a spike")
    from src.gimap.features.assistant.application.pipeline_layers import search_layers

    assert not search.series and not search_layers(search), search.series
    real = find_peaks(_profile((*lamellar, (1.08, 0.03, 6.0))))
    layer, = search_layers(real)
    assert layer["orders"] == [1, 2, 3] and layer["q_A^-1"][0] == pytest.approx(0.36, abs=0.005)


def test_the_orders_of_an_atomic_lattice_are_no_series_hint() -> None:
    """002, 004 and 006 of a perovskite (1 : 2 : 3 from 1.0 Å⁻¹) are reflections the phases index, not a lamellar
    stack: hints start only from a peak below 0.5 Å⁻¹ (d above 12.6 Å)."""
    from src.gimap.features.assistant.application.pipeline_layers import search_layers

    orders = ((1.0, 0.012, 30.0), (2.0, 0.018, 12.0), (2.5, 0.02, 6.0), (1.41, 0.015, 8.0))
    search = find_peaks(_profile(orders))
    assert not search.series and not search_layers(search)


Q0, Q_PER_PIXEL = 0.8, 0.0020


def _radial(image: np.ndarray, valid: np.ndarray, radius: np.ndarray) -> Profile:
    """I(q) of a flat detector: mean counts of the valid pixels per one-pixel radius bin, q linear in radius."""
    index = np.floor(radius[valid]).astype(int)
    pixels = np.bincount(index)
    sums = np.bincount(index, weights=image[valid].astype(float))
    filled = pixels > 0
    r = np.flatnonzero(filled) + 0.5
    return Profile.of(
        Q0 + Q_PER_PIXEL * r, sums[filled] / pixels[filled], np.sqrt(np.maximum(sums[filled], 1.0)) / pixels[filled],
        pixels[filled],
    )


def _q(radius: float) -> float:
    return Q0 + Q_PER_PIXEL * radius


def test_a_detector_row_is_never_a_reflection_with_or_without_the_bad_pixel_mask() -> None:
    # Two defective detector rows, one ring. Row A has scattered bright pixels near the beam's column: it runs
    # along a ring, so in I(q) it is a spike one or two bins wide. The bad-pixel finder removes it as a defective
    # line. Row B is stuck: a continuous run of one value, which the finder leaves alone (continuous is how real
    # rods look). It crosses the rings at a slant, so in I(q) it is a box ~27 bins wide, ~3× the background,
    # with a comb on top (one or two of its pixels per bin). Once row A was masked, row B was what remained, and
    # its box was reported as a reliable reflection: not resolution-limited, so not a spike.
    rng = np.random.default_rng(5)
    rows, columns = np.indices((600, 600))
    radius = np.hypot(rows - 595.0, columns - 60.0)
    ring = 30.0 * np.exp(-0.5 * ((radius - 250.0) / (12.0 / 2.3548)) ** 2)
    image = rng.poisson(2.0 + 300.0 / np.maximum(radius, 30.0) + ring).astype(np.float32)
    scattered = np.array([28, 29, 35, 41, 42, 50, 57, 58, 66, 73, 74, 82, 90, 91])
    image[145, scattered] = rng.integers(10_000, 400_000, scattered.size)  # row A: radius 450, singly and in pairs
    image[265, 250:301] = 3000.0  # row B: radius 381–408
    valid = np.ones(image.shape, dtype=bool)
    bad = find_bad_pixels(image, valid)
    assert bad.mask[145, scattered].all() and not bad.mask[265, 250:301].any()

    masked = find_peaks(_radial(image, valid & ~bad.mask, radius))
    assert not any(abs(peak.q - _q(450.0)) < 0.01 for peak in masked.peaks)  # row A never reaches the curve
    box = [peak for peak in masked.peaks if _q(381.0) <= peak.q <= _q(408.0)]
    assert box and all(caveat(peak) for peak in box), [(peak.q, peak.flags) for peak in box]
    fitted = [peak for peak in box if peak.window]
    assert fitted and all({"step_edges", "spike"} <= set(peak.flags) for peak in fitted)
    assert caveat(fitted[0]).startswith("a spike")  # the peak table's word for it: artefact (spike)
    real = min(masked.peaks, key=lambda peak: abs(peak.q - _q(250.0)))
    assert abs(real.q - _q(250.0)) < 0.002 and not caveat(real)

    unmasked = find_peaks(_radial(image, valid, radius))  # the Mask step's "Leave out hot and dead pixels" off
    spike = min(unmasked.peaks, key=lambda peak: abs(peak.q - _q(450.5)))
    assert abs(spike.q - _q(450.5)) < 0.002 and {"resolution_limited", "spike"} <= set(spike.flags)


def test_a_box_is_an_artefact_and_a_peak_of_its_width_and_height_is_not() -> None:
    profile = _profile(((1.2, 0.03, 12.0),))
    counts = profile.y.copy()
    box = (profile.x >= 1.80) & (profile.x < 1.83)  # 24 bins, about 2.5× the background, edges within a bin
    counts[box] += 12.0
    search = find_peaks(Profile.of(profile.x, counts, profile.sigma, profile.pixels))
    flat = min(search.peaks, key=lambda peak: abs(peak.q - 1.815))
    assert abs(flat.q - 1.815) < 0.005 and "step_edges" in flat.flags and caveat(flat).startswith("a spike")
    assert flat.height < 5.0 * flat.background  # the spike rule's height test would not have caught it
    gaussian = min(search.peaks, key=lambda peak: abs(peak.q - 1.2))
    assert abs(gaussian.q - 1.2) < 0.002 and not gaussian.flags and not caveat(gaussian)


def test_two_overlapping_reflections_are_not_a_box() -> None:
    # Two reflections about one width apart make one flat-topped maximum, about four times wider than its edges:
    # a box by width alone. Their edges are those of the peaks, not a step within one bin (wide pair), or the
    # whole maximum is too narrow to tell from two sharp peaks (sharp pair): reflections, not artefacts.
    pairs = (((1.48625, 0.025, 2.0), (1.51375, 0.025, 2.0)), ((1.49625, 0.00625, 2.0), (1.50375, 0.00625, 2.0)))
    for pair in pairs:
        for seed in (1, 5):
            search = find_peaks(_profile(pair, seed=seed))
            near = [peak for peak in search.peaks if abs(peak.q - 1.5) < 0.05]
            assert near and not any({"step_edges", "spike"} & set(peak.flags) for peak in near), (
                pair[0][1], seed, [(round(peak.q, 4), round(peak.fwhm, 4), peak.flags) for peak in near],
            )
            assert any(not caveat(peak) for peak in near)


def test_a_peak_with_a_shoulder_is_not_swallowed_by_a_broad_fit() -> None:
    # The peak's half maximum runs into a broad shoulder on one side, so it looks about three times wider than it
    # is. The Gaussian started that wide settled on peak + shoulder as one broad "halo" away from the peak, and the
    # reflection was lost (seen on real data once the radial bins followed the pixels' q step). A fit that leaves
    # the candidate's own half-maximum span is redone with the width of its cleaner flank.
    for seed in (1, 9, 11):
        search = find_peaks(_profile(((1.40, 0.08, 1.0), (1.55, 0.25, 1.0)), seed=seed))
        peak = min(search.peaks, key=lambda item: abs(item.q - 1.40))
        assert abs(peak.q - 1.40) < 0.015 and abs(peak.fwhm - 0.08) < 0.015 and not caveat(peak), (
            seed, [(round(item.q, 3), round(item.fwhm, 3), item.flags) for item in search.peaks],
        )


def test_a_halo_is_flagged_and_a_sharp_peak_on_it_is_kept() -> None:
    halo = find_peaks(_profile(((0.36, 0.02, 60.0), (1.5, 0.45, 12.0))))
    broad = [peak for peak in halo.peaks if "broad" in peak.flags]
    assert len(broad) == 1 and "halo" in caveat(broad[0])
    # Semicrystalline polymers: crystalline reflections sit on the amorphous halo.
    both = find_peaks(_profile(((0.36, 0.02, 60.0), (2.2, 0.4, 12.0), (2.1, 0.02, 20.0))))
    sharp = [peak for peak in both.peaks if abs(peak.q - 2.1) < 0.01 and peak.fwhm < 0.05]
    assert len(sharp) == 1 and not caveat(sharp[0])
    assert any(abs(peak.q - 2.2) < 0.05 for peak in both.peaks)  # the halo is still reported


def test_a_halo_gets_no_crystallite_size() -> None:
    halo = scherrer_size(1.5, 0.40, 0.03)
    assert halo.size is None and "halo" in halo.reason and "correlation length" in halo.reason
    crystal = scherrer_size(2.10, 0.06, 0.003)
    assert crystal.size == pytest.approx(2 * math.pi * 0.9 / 0.06) and crystal.reason == ""


def _ring(shape, *, pixels=300.0, seed=4) -> Profile:
    rng = np.random.default_rng(seed)
    chi = np.arange(-89.5, 90.0, 1.0)
    truth = 10.0 + 40.0 * shape(np.abs(chi))
    counts = rng.poisson(truth * pixels) / pixels
    return Profile.of(chi, counts, np.sqrt(truth / pixels), np.full_like(chi, pixels))


def test_rival_maxima_or_f_near_zero_are_not_called_an_orientation() -> None:
    def two_maxima(chi):
        return 0.5 + np.exp(-0.5 * ((chi - 12.0) / 6.0) ** 2) + np.exp(-0.5 * ((chi - 72.0) / 6.0) ** 2)

    rival = ring_orientation(_ring(two_maxima), q_window=(1.6, 1.8), background=10.0)
    assert rival.texture.startswith("no single preferred orientation"), rival.texture

    def weak_bump(chi):
        return 1.0 + 0.2 * np.exp(-0.5 * ((chi - 4.0) / 6.0) ** 2)

    weak = ring_orientation(_ring(weak_bump), q_window=(1.6, 1.8), background=10.0)
    assert abs(weak.herman_excess) < weak.texture_margin == pytest.approx(0.1)
    assert weak.texture.startswith("no clear preferred orientation") and "f_iso" not in weak.texture

    def normal(chi):
        return np.exp(-0.5 * (chi / 12.0) ** 2)

    oriented = ring_orientation(_ring(normal), q_window=(0.35, 0.37), background=10.0)
    assert oriented.herman > 0.5 and oriented.texture.startswith("oriented along the surface normal")


def test_the_texture_sentence_compares_f_with_a_random_ring_over_the_same_bins() -> None:
    # Measured only up to |χ| = 80° (the sample plane cut off), a random ring already gives f_iso ≈ +0.10: a weak bump
    # at the normal then makes |f| > 0.1, which the rule on |f| alone called "oriented along the surface normal".
    def weak_bump(chi):
        return 1.0 + 0.25 * np.exp(-0.5 * ((chi - 4.0) / 8.0) ** 2)

    ring = _ring(weak_bump)
    cut = Profile.of(ring.x, ring.y, ring.sigma, np.where(np.abs(ring.x) >= 80.0, 0.0, 300.0))
    partial = ring_orientation(cut, q_window=(1.6, 1.8), background=10.0)
    assert partial.herman > 0.1 and partial.herman_isotropic == pytest.approx(0.10, abs=0.01)
    assert partial.herman_excess == pytest.approx(partial.herman - partial.herman_isotropic)
    assert abs(partial.herman_excess) < 0.1 and partial.texture.startswith("no clear preferred orientation"), partial.texture
    assert partial.texture_margin == pytest.approx(max(0.1, 3.0 * partial.herman_err))

    def normal(chi):
        return np.exp(-0.5 * (chi / 12.0) ** 2)

    oriented = ring_orientation(_ring(normal), q_window=(0.35, 0.37), background=10.0)
    assert oriented.herman_excess > oriented.texture_margin and oriented.texture.startswith("oriented along the surface normal")


def test_ring_orientation_uses_the_supplied_exit_filtered_profile_without_a_second_chi_cut() -> None:
    ring = _ring(lambda chi: np.where(chi >= 85., 0., 1.), pixels=3000.)
    drop = ring_orientation(ring, q_window=(1.6, 1.8), background=10.)
    assert drop.herman == pytest.approx(0.047, abs=0.005)
    assert drop.coverage == 1.
    assert all("85°" not in note for note in drop.notes)


def test_a_peak_list_cut_at_the_cap_says_how_many_candidates_there_were() -> None:
    from src.gimap.features.assistant.application.giwaxs_decisions import peak_cap_decision

    centres = np.linspace(0.45, 3.8, 16)
    q = np.linspace(0.3, 4.0, 1800)
    truth = 50.0 + sum(_gaussian(q, centre, 0.019, 30.0) for centre in centres)
    counts = np.random.default_rng(3).poisson(truth * 400.0) / 400.0
    profile = Profile.of(q, counts, np.sqrt(truth / 400.0), np.full_like(q, 400.0))
    capped = find_peaks(profile)
    assert capped.max_peaks == 12 and capped.candidates == 16 and capped.truncated and len(capped.peaks) <= 12
    decision = peak_cap_decision(capped)
    assert decision["decision"] == (
        f"16 candidate peaks found; the 12 most prominent were fitted, {len(capped.peaks)} of them gave a peak")
    assert "--max-peaks N" in decision["why"] and "series hints" in decision["why"]
    free = find_peaks(profile, max_peaks=40)
    assert not free.truncated and len(free.peaks) == 16 and peak_cap_decision(free) is None
    assert peak_cap_decision(free, 40)["decision"] == "at most 40 candidates fitted"


def test_a_peak_at_the_end_of_the_data_builds_no_ring_size_or_series() -> None:
    # The third lamellar order sits where the measured q range ends (2.6 Å⁻¹), half of it cut off: the report called
    # such a peak one of "the strongest reliable peaks", gave it a Scherrer size and printed its raw flag.
    from src.gimap.features.assistant.application.pipeline_report import peak_markers, pipeline_markdown
    from src.gimap.features.assistant.domain import AT_EDGE, reliable

    search = find_peaks(_profile(((0.86, 0.03, 20.0), (1.72, 0.03, 12.0), (2.58, 0.04, 10.0))))
    edge = min(search.peaks, key=lambda peak: abs(peak.q - 2.58))
    assert "at_edge" in edge.flags and not caveat(edge) and not reliable(edge)
    assert not any("lamellar" in hint for hint in search.series), search.series  # 0.86 and 1.72 alone are no series
    peaks = [
        {"q": 0.86012, "d_A": 7.30502, "fwhm": 0.030012, "snr": 25.04, "flags": [], "caveat": "", "size_nm": 29.348,
         "size_is_lower_bound": True},
        {"q": 1.9000004, "d_A": 3.306939, "fwhm": 0.024, "snr": 18.0, "flags": ["overlap"], "caveat": ""},
        {"q": 2.57991, "d_A": 2.435448, "fwhm": 0.0517, "snr": 7.03, "flags": ["at_edge"], "caveat": ""},
    ]
    report = {"ok": True, "procedure": "giwaxs", "frame": "film.tif", "peaks": peaks, "rings": [], "decisions": [],
              "steps": [], "geometry": {"distance_mm": 811.8, "beam_center_px": [545.458310126973, 1826.94747674757],
                                        "wavelength_A": 0.6888, "incidence_deg": 0.075}}
    text = pipeline_markdown(report)
    # Without a reported error, use three significant digits, rounded once from the stored value.
    assert "| 0.86 | 7.31 | 0.03 | 25 | — | ≥ 29.3 |  |" in text
    assert "| 1.9 | 3.31 | 0.024 | 18 | — | — | overlaps a neighbouring peak |" in text
    assert f"| 2.58 | 2.44 | 0.0517 | 7.03 | — | — | {AT_EDGE} |" in text and "at_edge" not in text
    assert "beam centre (545.46, 1826.95) px" in text  # to 0.01 px, as the cuts and decisions give it
    assert [marker["reliable"] for marker in peak_markers(report)] == [True, True, False]


def test_a_ring_line_gives_f_its_uncertainty_and_the_same_coverage_reference() -> None:
    from src.gimap.features.assistant.application.pipeline_report import pipeline_markdown
    from src.gimap.features.assistant.domain import herman_decimals, signed

    assert (herman_decimals(0.0027), herman_decimals(0.018), herman_decimals(0.2), herman_decimals(None)) == (4, 3, 2, 2)
    assert signed(-0.0055, 4) == "−0.0055" and signed(0.141, 3, plus=True) == "+0.141"
    assert signed(-0.0004, 3, plus=True) == "+0.000"  # no "−0.000"
    ring = {"q": 0.9972, "coverage": 0.9667, "herman": 0.13921, "herman_err": 0.002696, "herman_isotropic": -0.001357,
            "herman_excess": 0.140567, "texture": "oriented along the surface normal (out-of-plane, χ ≈ 0°)"}
    full = {**ring, "q": 1.989, "coverage": 1.0, "herman_isotropic": 0.0, "herman_excess": 0.13921}
    text = pipeline_markdown({"ok": True, "procedure": "giwaxs", "peaks": [], "rings": [ring, full], "decisions": [],
                              "steps": [], "geometry": {"distance_mm": 811.8}})
    assert "coverage 0.97: f = 0.1392 ± 0.0027 (stat), f_iso = −0.00136 — oriented" in text
    assert "coverage 1.00: f = 0.1392 ± 0.0027 (stat), f_iso = 0.00" in text
    assert "f − f_iso =" not in text
    # The same-coverage reference has no uncertainty of its own.
    ring = _ring(lambda chi: np.ones_like(chi))
    cut = ring_orientation(Profile.of(ring.x, ring.y, ring.sigma, np.where(np.abs(ring.x) < 6.0, 0.0, 300.0)),
                           q_window=(1.6, 1.8), background=10.0)
    (note,) = [note for note in cut.notes if note.startswith("A random (isotropic) ring")]
    value = f"{cut.herman_isotropic:.3g}".replace("-", "−")
    assert value.startswith("−0.0") and f"would give f = {value}: compare" in note and "-" not in value


def test_a_ring_with_a_few_chi_bins_says_which_part_was_measured() -> None:
    # Four bins next to the sample plane: "coverage 0" and the unmeasured range 0–90° said that nothing was measured.
    chi = np.array([-88.5, -87.5, 86.5, 89.2])
    few = ring_orientation(Profile.of(chi, np.full(4, 50.0), np.ones(4), np.full(4, 10.0)), q_window=(2.85, 2.9))
    assert few.reason == "Only 4 measured χ bins in this ring." and few.herman is None
    assert few.coverage == pytest.approx(4 / 90) and few.missing == ((0.0, 86.0),)


def test_the_texture_rule_says_that_a_tilted_ring_is_named_from_its_maximum() -> None:
    # A weak bump at |χ| = 45°: |f − f_iso| is far below the margin, yet the ring is called tilted — the margin of the
    # texture rule applies to "along the surface normal" and "in the sample plane" only, as the Decisions line says.
    from src.gimap.features.assistant.application.giwaxs_decisions import texture_rule_decision

    tilted = ring_orientation(_ring(lambda chi: 1.0 + 0.3 * np.exp(-0.5 * ((chi - 45.0) / 8.0) ** 2)),
                              q_window=(1.6, 1.8), background=10.0)
    assert tilted.texture.startswith("tilted: maximum at χ ≈ ±4") and abs(tilted.herman_excess) < tilted.texture_margin
    decision = texture_rule_decision([tilted])
    assert decision["decision"] == ("\"along the surface normal\" or \"in the sample plane\" is named only when "
                                    "|f − f_iso| ≥ max(0.1, 3σ_f)")
    assert "between 20° and 70° is called tilted at that |χ| from its maximum alone, without this margin" in decision["why"]


def test_a_shadowed_part_of_the_ring_is_unmeasured_and_f_is_not_faked() -> None:
    # A dark part of the ring, as behind an absorber: |χ| > 64° is 50× below the diffuse background at this q.
    rng = np.random.default_rng(6)
    chi = np.arange(-89.5, 90.0, 1.0)
    truth = np.where(np.abs(chi) < 64.0, 300.0 + 1500.0, 6.0)  # an isotropic ring over a background of 300
    counts = rng.poisson(truth * 300.0) / 300.0
    profile = Profile.of(chi, counts, np.sqrt(truth / 300.0), np.full_like(chi, 300.0))
    shadowed = ring_orientation(profile, q_window=(1.6, 1.8), background=300.0)
    assert shadowed.herman is None and "shadowed" in " ".join(shadowed.notes)
    assert shadowed.weighted_coverage < 0.8 and "sin χ" in shadowed.reason
    assert shadowed.shadowed == ((63.0, 90.0),)  # with its edge bin: what the q map draws in orange
    # Without the rule the dark side would look like orientation along the normal (f ≈ 0.3).

    wedge = ring_orientation(_ring(lambda chi: np.ones_like(chi)), q_window=(1.6, 1.8), background=10.0)
    assert wedge.herman is not None and wedge.weighted_coverage == pytest.approx(1.0)
    missing = _ring(lambda chi: np.ones_like(chi))
    missing = Profile.of(missing.x, missing.y, missing.sigma, np.where(np.abs(missing.x) < 9.0, 0.0, 300.0))
    low = ring_orientation(missing, q_window=(1.6, 1.8), background=10.0)
    assert low.herman is not None and low.weighted_coverage > 0.95  # a missing wedge hardly matters to f
    assert low.herman_isotropic == pytest.approx(-0.012, abs=0.005) and any("random" in note for note in low.notes)


def test_a_shadowed_sector_is_not_compared() -> None:
    q = np.linspace(1.1, 1.9, 400)

    def sector(background, height, seed):
        truth = background + height * np.exp(-0.5 * ((q - 1.52) / 0.15) ** 2)
        counts = np.random.default_rng(seed).poisson(truth * 500.0) / 500.0
        return Profile.of(q, counts, np.sqrt(truth / 500.0), np.full_like(q, 500.0))

    rows = compare_sectors(
        [(1.52, 0.35)], sector(12.0, 14.0, 1), sector(800.0, 600.0, 2),
        background_window=0.15, reference_background=lambda _q: 850.0,
    )
    assert rows[0].ratio is None
    assert rows[0].preference.startswith("only the out-of-plane sector is usable here: the other is shadowed")
    assert "in-plane sector is shadowed" in rows[0].note
    unshadowed = compare_sectors(
        [(1.52, 0.35)], sector(12.0, 14.0, 1), sector(800.0, 600.0, 2), background_window=0.15,
    )
    assert unshadowed[0].ratio is not None  # without the whole ring's background nothing is judged


def test_notes_read_complete_decimal_values_and_preserve_units():
    from src.gimap.features.assistant.domain.notes import pixel_size_from_notes

    notes = "Einfallswinkel 0,463°, 12,75 keV, 75,5 µm pixels, 25°C"
    assert incidence_from_notes(notes) == pytest.approx(.463)
    assert incidence_from_notes("αi 1,5°") == 1.5
    assert incidence_from_notes("αi 1.5e-2°") == .015
    assert energy_from_notes(notes) == 12.75
    assert pixel_size_from_notes(notes) == 75.5
    # Two entries separated by comma and space are not a single decimal scale.
    assert pixel_size_from_notes("pixel size 75, 75 µm") is None
    assert pixel_size_from_notes("pixel size 75,75 µm") == 75.75
    assert incidence_from_notes("Einfallswinkel 0,463°, αi 0.075°") is None
    assert energy_from_notes("12,75 keV then 12.5 keV") is None
    for s in ("αi 1.2,3°", "2θ 2°, rot 0,2°", "αi 2°C", "αi 1.2 rad", "αi 1,2 mrad",
              "αi 1.2–1.5°", "αi -1.2°"):
        assert incidence_from_notes(s) is None
    for s in ("12,75 eV", "12,3,4 keV", "1.234,5 keV", "-12,75 keV"):
        assert energy_from_notes(s) is None
    for s in ("75,5 mm pixels", "0,172 µm pixels", "0.1,172 µm pixels"):
        assert pixel_size_from_notes(s) is None


def test_notes_give_alpha_i_and_the_energy_only_when_unambiguous() -> None:
    assert incidence_from_notes("GIWAXS at the beamline, alpha_i = 0.25 deg, 13.0 keV") == pytest.approx(0.25)
    assert incidence_from_notes("αi: 0.15°") == pytest.approx(0.15)
    assert incidence_from_notes("入射角 0.3°") == pytest.approx(0.3)
    assert incidence_from_notes("αi 0.3° for the neat film, αi 0.2° for the blend") is None  # two values: ask
    assert incidence_from_notes("sample 42, 15 cycles") is None
    assert energy_from_notes("E = 13.0 keV") == pytest.approx(13.0)
    assert energy_from_notes("13.0 keV and later 12.4 keV") is None


def _check(result: dict, relative: float, lines: int = 8) -> dict:
    return {**result, "line_check": {"lines_checked": lines, "mean_relative": relative}}


def test_the_lines_of_the_standard_decide_not_the_pixel_residual() -> None:
    # A wide-angle fit of a mixture: many rings and a pixel residual of several pixels, yet its lines land within
    # 0.04 % of their q. The lines decide; without them the same residual is doubtful.
    fitted = _check({"standard": "lab6_ceo2", "matched_rings": 11, "rms_residual_px": 3.6, "confidence": "Medium"}, 0.0004)
    assert assessment(fitted).startswith("good")
    assert assessment({"matched_rings": 11, "rms_residual_px": 3.6, "confidence": "Medium"}).startswith("doubtful")
    lab6 = _check({"standard": "lab6", "matched_rings": 6, "rms_residual_px": 1.7}, 0.003)
    assert assessment(lab6).startswith("usable")
    assert compare_verdict([fitted, lab6]).startswith("clear: lab6_ceo2")
    close = _check({"standard": "ceo2", "matched_rings": 5, "rms_residual_px": 2.1}, 0.0005)
    assert compare_verdict([fitted, close]).startswith("ambiguous")
    assert compare_verdict([_check(fitted, 0.02)]).startswith("none fits well")


def test_check_lines_measures_where_a_standards_lines_land() -> None:
    shape, pixel, distance_mm, center, wavelength = (500, 500), 172e-6, 200.0, (250.0, 250.0), 1.0
    q_lines = (0.6, 0.9, 1.2)
    rows, columns = np.indices(shape)
    radius = np.hypot((columns + 0.5 - center[0]) * pixel, (rows + 0.5 - center[1]) * pixel)
    q = 4 * math.pi / wavelength * np.sin(0.5 * np.arctan2(radius, distance_mm * 1e-3))
    image = 20.0 + sum(300.0 * np.exp(-0.5 * ((q - line) / 0.003) ** 2) for line in q_lines)
    image = np.random.default_rng(2).poisson(image).astype(float)
    valid = np.ones(shape, dtype=bool)

    def run(distance):
        return check_lines(
            image, valid, center_x_px=center[0], center_y_px=center[1], distance_mm=distance,
            pixel_size_x_m=pixel, pixel_size_y_m=pixel, wavelength_angstrom=wavelength, q_lines=q_lines,
        )

    right, wrong = run(distance_mm), run(distance_mm * 1.01)
    assert right["lines_checked"] == 3 and right["mean_relative"] < 5e-4
    assert wrong["mean_relative"] > 5e-3
    assert best_by_lines([wrong, right]) == 1
    assert best_by_lines([{"lines_checked": 2, "mean_relative": 1e-5}, None]) is None


def test_a_lab6_ceo2_mixture_and_nexus_module_series_are_recognised() -> None:
    name = "abc_standard_lab6_ceo2_take2_00001_00002_m01.nxs"
    assert standard_from_name(name) == "lab6_ceo2"
    assert detect_standard_keys(name)[0] == "lab6_ceo2"
    mixture = set(STANDARDS["lab6_ceo2"].q_values_inv_angstrom)
    assert set(STANDARDS["lab6"].q_values_inv_angstrom) <= mixture and set(STANDARDS["ceo2"].q_values_inv_angstrom) <= mixture
    assert module_series(name) is not None and module_series("sample_00001.cbf") is None
    assert name_preference("calib_best_redo/x.nxs") > name_preference("calib_redone/x.nxs") > name_preference("calib/x.nxs")


def test_complete_rings_about_the_beam_mark_a_calibrant_frame_and_a_gisaxs_frame_has_none() -> None:
    """A silver behenate frame at a SAXS distance is "GISAXS" by its angles; it was fitted with particles for three
    minutes. Its rings run through every direction the detector covers; a GISAXS frame's rods and Yoneda band do not."""
    import json
    from pathlib import Path

    from src.gimap.features.analyze.domain.ring_frame import MIN_RINGS, rings_about_beam
    from src.gimap.features.analyze.domain.validity import valid_pixels
    from src.gimap.shared.detector_io import load_detector_image

    external = Path(__file__).parent / "data" / "external"
    if not (external / "manifest.json").exists():
        pytest.skip("public test data not downloaded (tests/data/external)")
    manifest = json.loads((external / "manifest.json").read_text(encoding="utf-8"))

    def judged(key):
        frame = load_detector_image(external / manifest[key]["frame"])
        return rings_about_beam(frame.data, valid_pixels(frame.data, frame.mask), *manifest[key]["beam_center_px"])

    agbh, galaxi = judged("saxs_agbh_pyfai"), judged("gisaxs_galaxi")
    assert agbh.is_ring_frame and agbh.complete_rings == 5 >= MIN_RINGS and agbh.powder_rings == 5
    radii = [ring["radius_px"] for ring in agbh.rings if ring["complete"]]
    assert np.allclose(np.diff(radii), radii[0], rtol=0.02)  # the orders of d = 58.38 Å: equally spaced
    assert not galaxi.is_ring_frame and galaxi.complete_rings == 0 == galaxi.powder_rings
    # Rings about a wrong centre are not concentric: no calibrant frame is claimed from them.
    frame = load_detector_image(external / manifest["saxs_agbh_pyfai"]["frame"])
    off = rings_about_beam(frame.data, valid_pixels(frame.data, frame.mask), 600.0, 700.0)
    assert not off.is_ring_frame


def test_the_spacing_of_an_ordered_structure_is_from_all_its_fitted_orders_and_weaker_rings_are_named() -> None:
    """Orders 4 and 5 of a lamellar calibrant are a few % of the first; a weak second series sits between them.
    The rings above 1 % of the strongest fit one stack: all five orders give the spacing, the weaker series is named
    as a second lamellar series (in a calibrant, an impurity); weaker rings that form none are named as not its
    reflections. Without the weak series every fitted ring is judged."""
    from types import SimpleNamespace

    from src.gimap.features.assistant.application.powder_procedure import PowderProcedureMixin

    def run(rings):
        peaks = [SimpleNamespace(q=q, q_err=1e-4, height=height) for q, height in sorted(rings)]
        host = SimpleNamespace(_powder={}, _decide=lambda *args: None)
        PowderProcedureMixin._structure(host, peaks, 6.6e-4)
        return host._powder.get("structure")

    stack = [(0.1075 * order, height) for order, height in zip((1, 2, 3, 4, 5), (22000, 3600, 2000, 700, 530))]
    alone = run(stack)
    assert alone["record"]["ratios"] == "1:2:3:4:5" and not alone["notes"]
    mixed = run(stack + [(0.130, 130), (0.260, 2), (0.390, 15)])
    assert mixed["record"]["ratios"] == "1:2:3:4:5" and mixed["record"]["d1_A"] == pytest.approx(58.45, abs=0.01)
    (template, values), = mixed["notes"]
    assert template.startswith("the fitted rings at q = {q} Å⁻¹ are consistent with a second lamellar series, "
                               "d = {d} nm")
    assert values["q"] == "0.13, 0.26, 0.39" and values["ratios"] == "1:2:3" and values["d"].startswith("4.83")
    assert mixed["record"]["second_lamellar"]["d1_A"] == pytest.approx(48.33, abs=0.01)
    scattered = run(stack + [(0.130, 130), (0.170, 2), (0.390, 15)])  # 0.13, 0.17, 0.39: no series of their own
    assert scattered["notes"] == [["the fitted rings at q = {q} Å⁻¹ are not its reflections (another phase, or weaker "
                                   "rings)", {"q": "0.13, 0.17, 0.39"}]]
    assert "second_lamellar" not in scattered["record"]
    gapped = run(stack + [(0.130, 130), (0.260, 2), (0.650, 15)])  # 1:2:5: two orders missing in a row, not named
    assert "second_lamellar" not in gapped["record"] and gapped["notes"][0][1] == {"q": "0.13, 0.26, 0.65"}
