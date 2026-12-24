"""Which ordered structure a set of Bragg peaks is consistent with, from the ratios of their positions: lamellae,
hexagonally packed cylinders, BCC and FCC spheres and the double gyroid. Ideal and synthetic positions only."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.gimap.shared.mesophase import (
    ATOMIC,
    BCC,
    CUBIC_NEEDS_FOUR,
    FCC,
    FEW_MAXIMA,
    GYROID,
    HEXAGONAL,
    LAMELLAE,
    LATTICES,
    UNEXPLAINED,
    structure,
)

Q1 = 0.0314  # a 20 nm first spacing
DELTA = 0.0002


@pytest.mark.parametrize("lattice", LATTICES, ids=lambda lattice: lattice.key)
def test_each_structure_is_named_from_its_first_reflections_with_d_and_a(lattice) -> None:
    """The first five reflections, each moved by up to ±0.5 % at random: that structure alone, d₁ and a to 0.5 %."""
    rng = np.random.default_rng(7)
    positions = [Q1 * r * (1.0 + rng.uniform(-0.005, 0.005)) for r in lattice.ratios()[:5]]
    found = structure(positions, DELTA)
    assert found.lattice is lattice and found.missing == ()
    assert found.d1 == pytest.approx(2 * math.pi / Q1, rel=0.005)
    assert found.a == pytest.approx(lattice.factor * 2 * math.pi / Q1, rel=0.005)
    assert found.d1_err > 0


def test_the_ratios_are_written_as_materials_scientists_write_them() -> None:
    assert structure([Q1 * r for r in HEXAGONAL.ratios()[:4]], DELTA).ratios() == "1:√3:2:√7"
    assert structure([Q1 * r for r in BCC.ratios()[:4]], DELTA).ratios() == "1:√2:√3:2"
    assert structure([Q1 * r for r in FCC.ratios()[:4]], DELTA).ratios() == "√3:√4:√8:√11"
    assert structure([Q1 * r for r in GYROID.ratios()[:5]], DELTA).ratios() == "√6:√8:√14:√16:√20"


def test_cylinders_are_named_before_bcc_whose_own_reflections_are_not_seen() -> None:
    """1:√3:2 are BCC reflections too: the sparser lattice is named, and BCC said to fit as well while only √2 is
    missing; with √7 seen, BCC would need three reflections more and is not mentioned."""
    three = structure([Q1 * r for r in (1, math.sqrt(3), 2)], DELTA)
    assert three.lattice is HEXAGONAL and three.also == ((BCC.name, "√2"),)
    found = structure([Q1 * r for r in (1, math.sqrt(3), 2, math.sqrt(7))], DELTA)
    assert found.lattice is HEXAGONAL and found.also == ()
    with_root_two = structure([Q1 * r for r in (1, math.sqrt(2), math.sqrt(3), 2, math.sqrt(7))], DELTA)
    assert with_root_two.lattice is BCC


def test_fcc_is_named_before_the_gyroid_unless_a_gyroid_reflection_is_seen() -> None:
    fcc = [Q1 * math.sqrt(m / 3) for m in (3, 4, 8, 11)]
    found = structure(fcc, DELTA)
    assert found.lattice is FCC and found.also == ((GYROID.name, "√14:√20"),)
    gyroid = [Q1 * math.sqrt(m / 6) for m in (6, 8, 14, 16)]
    assert structure(gyroid, DELTA).lattice is GYROID


def test_symmetric_lamellae_without_their_even_orders_are_lamellae_with_the_orders_not_seen() -> None:
    found = structure([Q1, 3 * Q1, 5 * Q1], DELTA)
    assert found.lattice is LAMELLAE and found.ratios() == "1:3:5"
    assert found.ratios(found.missing) == "2:4"


def test_two_maxima_name_no_structure() -> None:
    found = structure([Q1, math.sqrt(3) * Q1], DELTA)
    assert not found.ok and found.reason == FEW_MAXIMA and found.reason_values == {"count": 2}
    assert math.isnan(found.d1)


@pytest.mark.parametrize("positions", [
    [Q1, math.sqrt(3) * Q1, 1.12 * math.sqrt(2) * Q1, 2 * Q1, 1.12 * math.sqrt(3) * Q1],  # cylinders and BCC, 12 % apart
    [Q1, 1.31 * Q1, 1.87 * Q1, 2.41 * Q1],  # no lattice
], ids=["cylinders and BCC", "random"])
def test_mixed_phases_and_unrelated_maxima_name_no_structure_and_say_which_maxima(positions) -> None:
    found = structure(positions, DELTA)
    assert not found.ok and found.reason == UNEXPLAINED
    assert "1.87" in found.reason.format(**found.reason_values) or "1.584" in found.reason.format(**found.reason_values)


def test_maxima_beyond_five_times_q1_are_not_judged() -> None:
    """A particle's form factor far out does not hide the cylinders' reflections."""
    found = structure([Q1, math.sqrt(3) * Q1, 2 * Q1, 6.3 * Q1], DELTA)
    assert found.lattice is HEXAGONAL and found.matched == (1, 3, 4)


def test_atomic_reflections_are_not_taken_for_a_mesophase() -> None:
    """(100), (110), (111) of a cubic crystal at 1:√2:√3 near 1.5 Å⁻¹ are no BCC spheres."""
    found = structure([1.5, 1.5 * math.sqrt(2), 1.5 * math.sqrt(3)], DELTA)
    assert not found.ok and found.reason == ATOMIC


def test_the_record_gives_the_structure_its_lengths_and_what_was_not_seen() -> None:
    record = structure([Q1, 3 * Q1, 5 * Q1], DELTA).record()
    assert record["structure"] == "lamellae" and record["ratios"] == "1:3:5" and record["not_seen"] == "2:4"
    assert record["a_A"] == pytest.approx(record["d1_A"]) and record["a_is"] == "period"
    assert structure([Q1, 1.31 * Q1, 1.87 * Q1], DELTA).record()["structure"] is None


def test_a_dense_lattice_does_not_explain_a_few_maxima_far_apart() -> None:
    """A structure-factor peak and two maxima of a sphere's form factor fall on reflections of the gyroid by chance,
    with most of its reflections between them unseen: no structure."""
    found = structure([0.0502, 0.0749, 0.1922], DELTA)
    assert not found.ok


def test_three_maxima_on_a_cubic_structure_say_a_fourth_decides() -> None:
    """1:√2:√3 fits BCC, but three maxima land on its close reflections by chance one time in twelve."""
    found = structure([Q1, math.sqrt(2) * Q1, math.sqrt(3) * Q1], DELTA)
    assert not found.ok and found.reason == CUBIC_NEEDS_FOUR
    assert found.reason_values == {"ratios": "1:√2:√3", "structure": BCC.name}


def test_random_maxima_are_seldom_named_a_structure() -> None:
    rng = np.random.default_rng(0)
    for count, chance in ((3, 0.02), (4, 0.03), (5, 0.02)):
        named = sum(structure([Q1, *(Q1 * np.sort(rng.uniform(1.05, 2.5, count - 1)))], DELTA).ok for _ in range(2000))
        assert named / 2000 < chance


def test_the_peaks_of_a_window_fit_name_the_structure_in_the_dialog_the_table_and_the_batch_row() -> None:
    """Four cylinder reflections fitted in one window: their centres give the structure; the record, the saved
    table's header and the batch row's note carry it."""
    from src.gimap.features.analyze.application.peak_window import WindowCurve, WindowSetup, fit_peaks_in_window
    from src.gimap.features.analyze.application.peak_window_batch import window_row
    from src.gimap.features.analyze.application.peak_window_table import table_comments
    from src.gimap.features.analyze.domain.peak_fit import shape

    q = np.linspace(0.02, 0.15, 900)
    ratios = (1.0, math.sqrt(3), 2.0, math.sqrt(7))
    model = 40.0 + sum(3.0 / ratio * shape(q, Q1 * ratio, 0.002, 0.3, "pseudo_voigt") for ratio in ratios)
    intensity = np.random.default_rng(5).poisson(model * 50.0) / 50.0
    curve = WindowCurve("horizontal", "I(q)", q, intensity, np.sqrt(np.maximum(intensity, 1.0) / 50.0), "film.tif")
    setup = WindowSetup(window=(0.025, 0.1), seeds=tuple(Q1 * ratio for ratio in ratios), curve="horizontal")
    result = fit_peaks_in_window(curve, setup)
    assert result.ok and result.structure.lattice is HEXAGONAL
    assert result.structure.d1 == pytest.approx(2 * math.pi / Q1, rel=0.003)
    assert result.record()["structure"]["structure"] == "hexagonal"
    assert any(line.startswith("peak positions: consistent with hexagonally packed cylinders (1:√3:2:√7)")
               for line in table_comments(result))
    assert "consistent with hexagonally packed cylinders" in window_row("frame 1", setup, result)["note"]


def test_a_beam_stop_edge_below_the_orders_and_weak_bumps_do_not_hide_lamellae() -> None:
    """Silver behenate's radial curve: a strong maximum at the beam stop's edge below the first order, and two weak
    bumps among the orders. With strengths, the weak ones are not judged, the second maximum is tried as the first
    reflection, and the edge is given as a maximum below it."""
    q1 = 0.1111
    positions = [0.0136, 0.0812, q1, 2 * q1, 0.4027, 3 * q1, 4 * q1, 5 * q1]
    strengths = [5991, 89, 15639, 6522, 91, 5593, 3328, 2504]
    found = structure(positions, 0.0005, strengths)
    assert found.lattice is LAMELLAE and found.ratios() == "1:2:3:4:5" and found.below == (0.0136,)
    assert not structure(positions, 0.0005).ok  # positions alone: every maximum counts


def _qy_cut():
    """A GISAXS horizontal cut I(qy) of standing cylinders: their 1:√3:2 on both sides of qy = 0."""
    from src.gimap.features.analyze.domain.peak_fit import shape

    qy = np.linspace(-0.12, 0.12, 1601)
    model = 20.0 + sum(3.0 / ratio * (shape(qy, Q1 * ratio, 0.002, 0.3, "pseudo_voigt")
                                      + shape(qy, -Q1 * ratio, 0.002, 0.3, "pseudo_voigt"))
                       for ratio in (1.0, math.sqrt(3), 2.0))
    intensity = np.random.default_rng(8).poisson(model * 50.0) / 50.0
    return qy, intensity, np.sqrt(np.maximum(intensity, 1.0) / 50.0)


def test_a_gisaxs_cut_along_qy_names_standing_cylinders_with_no_halo_and_no_footprint() -> None:
    from types import SimpleNamespace

    from src.gimap.features.analyze.application.peak_window import (
        IN_PLANE, WindowSetup, fit_peaks_in_window, window_curves,
    )
    from src.gimap.features.analyze.application.peak_window_batch import window_row
    from src.gimap.features.analyze.application.peak_window_footprint import ALONG_QY
    from src.gimap.features.analyze.domain import GISAXS
    from src.gimap.features.analyze.domain.models import Curve, Reduction

    qy, intensity, sigma = _qy_cut()
    cut = Curve("horizontal", "Horizontal cut I(qy)", qy, intensity, sigma, np.ones_like(qy), "qy (Å⁻¹)")
    analysis = SimpleNamespace(reduction=Reduction(kind=GISAXS, curves=(cut,)), path="film.tif", frame_index=0,
                               frame_count=1, geometry=None)
    curves = window_curves(analysis)
    assert [curve.key for curve in curves] == ["horizontal"] and curves[0].lateral
    setup = WindowSetup(window=(0.02, 0.1), seeds=(Q1, math.sqrt(3) * Q1, 2 * Q1), curve="horizontal",
                        sample_length_mm=10.0)
    result = fit_peaks_in_window(curves[0], setup)
    assert result.ok and result.lateral and result.structure.lattice is HEXAGONAL
    assert ALONG_QY in result.footprint_note  # the footprint is not applied along qy
    assert IN_PLANE in window_row("frame 1", setup, result)["note"]
    assert result.record()["structure"]["note"] == IN_PLANE
