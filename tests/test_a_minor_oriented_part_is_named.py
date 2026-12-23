"""A ring whose f and I(χ) name no orientation (f close to f_iso, no clear maximum) but whose pole fit finds an
oriented part well above its error is said to hold a minor oriented part, with its share and width: "no clear
preferred orientation" beside a determined 5 % oriented part read as two answers."""
from __future__ import annotations

from types import SimpleNamespace

from src.gimap.features.assistant.domain.orientation import ISOTROPIC_NOISE, minor_texture


def test_a_determined_small_oriented_part_is_named_with_its_direction() -> None:
    ring = SimpleNamespace(texture="no clear preferred orientation; the strongest measured bin is at |χ| ≈ 4°")
    pole = {"ok": True, "quality_reasons": [], "oriented_fraction": 0.05072, "oriented_fraction_err": 0.00045,
            "fwhm_deg": 11.971, "fwhm_deg_err": 0.090, "chi0_deg": 0.0}
    assert minor_texture(ring, pole) == ("a minor part with these planes parallel to the substrate (χ ≈ 0°): 5.072 ± "
                                         "0.045 % of the ring, FWHM 11.971 ± 0.090°; the rest is random, so f is "
                                         "close to that of a random ring")
    assert minor_texture(ring, {**pole, "chi0_deg": 90.0}).startswith(
        "a minor part with these planes perpendicular to the substrate (χ ≈ 90°)")
    assert minor_texture(SimpleNamespace(texture=ISOTROPIC_NOISE), pole).startswith("a minor part")
    # (an in-plane part of 25–50 % can leave f near f_iso: from 20 % it is not called minor)
    large = {**pole, "oriented_fraction": 0.35, "oriented_fraction_err": 0.02, "chi0_deg": 90.0}
    assert minor_texture(ring, large).startswith("an oriented part with these planes perpendicular to the substrate")


def test_no_minor_part_without_a_determined_fit_or_when_i_chi_already_names_one() -> None:
    ring = SimpleNamespace(texture="no clear preferred orientation; the strongest measured bin is at |χ| ≈ 4°")
    pole = {"ok": True, "quality_reasons": [], "oriented_fraction": 0.05, "oriented_fraction_err": 0.0005,
            "fwhm_deg": 12.0, "fwhm_deg_err": 0.1, "chi0_deg": 0.0}
    assert minor_texture(ring, {**pole, "oriented_fraction_err": 0.02}) is None  # (below 3σ)
    assert minor_texture(ring, {**pole, "quality_reasons": ["reduced χ² exceeds 5"]}) is None
    assert minor_texture(ring, {**pole, "chi0_deg": 45.0}) is None
    assert minor_texture(ring, {**pole, "systematics": {"two_directions": {"found": True}}}) is None
    oriented = SimpleNamespace(texture="oriented along the surface normal (out-of-plane, χ ≈ 0°)")
    assert minor_texture(oriented, pole) is None


def test_a_ring_with_a_background_changing_around_it_gives_the_f_of_a_constant_one() -> None:
    from src.gimap.features.assistant.domain.orientation import constant_background_note

    ring = SimpleNamespace(notes=("a",), orientation_settings={"background_chi": {"values": [1.5, 2.9]}})
    assert constant_background_note(ring, {"herman_constant_background": 0.5832}) == (
        "a", "With a background constant in χ, f would be 0.583.")
    assert constant_background_note(ring, {}) == ("a",)
    flat = SimpleNamespace(notes=("a",), orientation_settings={})
    assert constant_background_note(flat, {"herman_constant_background": 0.5832}) == ("a",)


def test_a_ring_of_two_directions_answers_with_their_shares() -> None:
    from src.gimap.features.assistant.domain.orientation import two_direction_texture

    two = {"found": True, "along_normal": 0.1993, "in_plane": 0.4029, "random": 0.3978, "along_normal_err": 0.0013,
           "in_plane_err": 0.0033, "random_err": 0.0033, "reasons": []}
    pole = {"ok": True, "quality_reasons": ["reduced χ² exceeds 5"], "systematics": {"two_directions": two}}
    assert two_direction_texture(pole) == ("two directions: 19.9 ± 0.1 % with these planes parallel to the substrate, "
                                           "40.3 ± 0.3 % perpendicular, 39.8 ± 0.3 % random")
    assert two_direction_texture({"systematics": {"two_directions": {**two, "reasons": ["at a bound"]}}}) is None
    assert two_direction_texture({}) is None


def test_the_peak_table_defers_to_the_two_directions_of_its_ring() -> None:
    from src.gimap.features.assistant.presentation.guided_tables import peak_cells, peak_rows

    peak = {"q": 1.42, "d_A": 4.42, "fwhm": 0.02, "flags": [], "caveat": "",
            "orientation": "mainly out-of-plane (ratio 3.1 ± 0.1)",
            "two_directions": ("two directions: 19.9 ± 0.1 % with these planes parallel to the substrate, 40.3 ± 0.3 % "
                               "perpendicular, 39.8 ± 0.3 % random")}
    words, sentence = peak_rows([peak])[0][5]
    assert words == "two directions" and sentence.startswith("two directions: 19.9 ± 0.1 %")
    assert "intensity per pixel (mainly out-of-plane" in sentence
    assert peak_cells([peak])[0][5][0] == "two directions"
    plain = {**peak, "two_directions": None}
    assert peak_cells([plain])[0][5][0] == "OOP"
