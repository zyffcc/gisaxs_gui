"""A GISAXS cut of an ordered film (invented positions and counts): a weak form-factor lobe between the reflections
does not hide the lattice, two halves that differ only by their counting noise are averaged, and the length scale
of an ordered film defers to the structure (Physics and Methods 6.9, 8.4)."""

import math
from types import SimpleNamespace

import numpy as np

from src.gimap.shared.cut_spacing import ordered_structure
from src.gimap.shared.signed_cut import WELL_MEASURED, choose_halves

Q10 = 0.0251


def _peak(ratio, snr, *flags):
    return SimpleNamespace(q=-ratio * Q10, snr=snr, flags=tuple(flags))


def test_a_weak_lobe_between_the_reflections_does_not_hide_the_lattice():
    reflections = [_peak(1.0, 500.0), _peak(math.sqrt(3), 30.0, "poor_fit"), _peak(math.sqrt(7), 76.0)]
    lobe = _peak(4.71, 7.0)  # the second side lobe of cylinders of radius 0.25 a (4.64 q10)
    found = ordered_structure([*reflections, lobe], q_min=0.0035, step=0.00035)
    assert found is not None and found.lattice.key == "hexagonal" and found.ratios() == "1:√3:√7"
    assert abs(found.q1 - Q10) < 0.0002
    alone = ordered_structure(reflections, q_min=0.0035, step=0.00035)
    assert alone is not None and alone.ratios() == "1:√3:√7"  # the √3 below 5 % of the strongest: still judged
    strong = ordered_structure([*reflections, _peak(4.71, 300.0)], q_min=0.0035, step=0.00035)
    assert strong is None  # a strong maximum no reflection explains is not left out


def test_the_maxima_left_out_and_the_reflections_not_seen_are_named():
    from src.gimap.shared.mesophase import structure
    from src.gimap.shared.mesophase_text import left_out_note, structure_text, unseen_text

    positions = [Q10, math.sqrt(3) * Q10, math.sqrt(7) * Q10, 4.71 * Q10]
    found = structure(positions, 0.0002, [500.0, 30.0, 76.0, 7.0])
    assert unseen_text(found) == "20 (2 q₁₀)" and "20 (2 q₁₀) not seen" in structure_text(found)
    template, values = left_out_note(found, positions)
    assert values == {"q": f"{4.71 * Q10:.4g}", "share": "5"} and "weaker than 5 %" in template.format(**values)
    assert left_out_note(found, positions[:3]) is None
    lamellae = structure([0.01, 0.03, 0.05], 0.0001)
    assert unseen_text(lamellae) == "002 (2 q₀₀₁), 004 (4 q₀₀₁)"


def _halves(scale_negative, counts, seed, tail=1.2):
    """A symmetric cut, thousands of counts near qy = 0 and ``tail`` per pixel over the outer two thirds."""
    rng = np.random.default_rng(seed)
    q = np.concatenate([-np.linspace(0.17, 0.003, 300), np.linspace(0.003, 0.17, 300)])
    expected = counts * np.exp(-np.abs(q) / 0.008) + tail
    expected = np.where(q < 0, scale_negative * expected, expected)
    pixels = np.full(q.size, 5.0)
    intensity = rng.poisson(expected * pixels) / pixels
    sigma = np.sqrt(np.maximum(intensity, 1.0 / pixels) / pixels)
    return q, intensity, pixels, sigma


def rng_counts(counts, keep, seed):
    """Each count kept with probability ``keep`` (a binomial thinning: the counts stay Poisson)."""
    return np.random.default_rng(seed).binomial(np.round(counts).astype(int), keep).astype(float)


def test_halves_that_differ_only_by_their_counting_noise_are_averaged():
    q, intensity, pixels, sigma = _halves(1.0, 3000.0, 1, tail=0.6)
    plain = choose_halves(q, intensity, pixels)
    assert plain.side == "both_abs"  # tens of percent at a few counts per bin …
    noisy = choose_halves(q, intensity, pixels, sigma=sigma)
    assert noisy.side == "mean" and "the rest is counting noise" in noisy.reason  # … which their σ explain
    assert WELL_MEASURED == 0.10


def test_a_dimmer_half_is_found_where_the_halves_are_well_measured():
    q, intensity, pixels, sigma = _halves(0.75, 3000.0, 3)  # a 25 % shadow over a cut that is mostly a noisy tail
    found = choose_halves(q, intensity, pixels, sigma=sigma)
    assert found.side == "both_abs"


def test_a_shadow_on_the_weak_part_alone_is_found_in_blocks():
    q, intensity, pixels, sigma = _halves(1.0, 3000.0, 4)
    shadow = q < -0.10  # half the counts behind an absorber, only where the cut has about one count per pixel
    intensity = np.where(shadow, rng_counts(intensity * pixels, 0.5, 5) / pixels, intensity)
    sigma = np.where(shadow, np.sqrt(np.maximum(intensity, 1.0 / pixels) / pixels), sigma)
    found = choose_halves(q, intensity, pixels, sigma=sigma)
    assert found.side == "both_abs"


def test_halves_that_differ_beyond_their_noise_are_kept_apart():
    q, intensity, pixels, sigma = _halves(0.6, 3000.0, 2)
    found = choose_halves(q, intensity, pixels, sigma=sigma)
    assert found.side == "both_abs" and "differ by" in found.reason


def test_the_length_scale_of_an_ordered_film_defers_to_the_structure():
    from src.gimap.features.assistant.application.gisaxs_choice import LENGTH_SCALE, ORDERED_LENGTH
    from src.gimap.features.assistant.application.gisaxs_report import gisaxs_sections

    spacing = {"q": 0.02508, "distance_nm": 25.04987, "snr": 717.0, "kind": "maximum", "distance_err_nm": 0.00093}
    structure = {"structure": "hexagonal", "ratios": "1:√3:√7", "text": "consistent with hexagonally packed cylinders"}
    ordered = "\n".join(gisaxs_sections({"gisaxs": {"spacing": spacing, "structure": structure}}))
    assert ORDERED_LENGTH in ordered and LENGTH_SCALE not in ordered and "25.04987 ± 0.00093 nm" in ordered
    plain = "\n".join(gisaxs_sections({"gisaxs": {"spacing": spacing}}))
    assert LENGTH_SCALE in plain and ORDERED_LENGTH not in plain


def test_too_few_well_measured_points_leave_the_judgement_to_all_points():
    q, intensity, pixels, sigma = _halves(0.6, 30, 2, tail=0.3)  # a dim half, and hardly a point measured to 10 %
    found = choose_halves(q, intensity, pixels, sigma=sigma)
    assert found.side == "both_abs"  # (with a point or two to 10 %, the dim half is still found)
    short = slice(280, 320)  # 40 points near qy = 0: too few weak ones for a block, no well-measured median
    q, intensity, pixels, sigma = _halves(1.0, 30, 5, tail=0.3)
    found = choose_halves(q[short], intensity[short], pixels[short], sigma=sigma[short])
    assert "where well measured" not in found.reason
