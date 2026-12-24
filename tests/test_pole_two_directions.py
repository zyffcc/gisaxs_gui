"""A ring with two directions: crystallites with a set of planes parallel to the substrate and others with them
perpendicular to it, and a random part (``domain/crystal/pole_two_directions.py``; Physics and Methods 7.11). The
mixture can give a Hermans f near 0; the reading gives the three shares instead of "a random orientation is not
excluded". Synthetic pole profiles and a synthetic GIWAXS frame."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.analyze.domain.crystal.pole_figure import PoleProfile, fit_pole_figure
from src.gimap.features.analyze.domain.crystal.pole_models import GAUSSIAN, binned
from src.gimap.features.analyze.domain.crystal.pole_two_directions import (
    NO_REFERENCE,
    WIDTH_BOUNDS,
    fit_two_directions,
    single_bic,
)
from src.gimap.shared.orientation_notes import ONE_DIRECTION_FAILS, ONE_DIRECTION_WORSE, RANDOM_INCLUDED, coverage_warning

CHI = np.arange(90) + 0.5


def _profile(normal: float, plane: float, *, widths=(12.0, 15.0), tilted: float = 0.0, wedge: float = 6.0,
             counts: float = 2000.0, seed: int = 3) -> PoleProfile:
    """N(χ) of a ring with ``normal`` of its crystallites along the film normal, ``plane`` in the plane (or, with
    ``tilted``, one direction at that χ0 holding ``normal``) and the rest random; Gaussian noise of a counting
    measurement on a background; no pixels below ``wedge``."""
    low, high = CHI - 0.5, CHI + 0.5
    first = binned(low, high, GAUSSIAN, 0.0, widths[0], tilted)
    shape = normal * first + plane * binned(low, high, GAUSSIAN, 0.0, widths[1], 90.0)
    shape += (1.0 - normal - plane) * binned(low, high, GAUSSIAN, 1.0, 15.0, 0.0)
    sine = np.sin(np.radians(CHI))
    density = counts * math.radians(1.0) * shape / sine
    sigma = 0.3 * np.sqrt(np.maximum(density, 0.0) + 50.0)
    noisy = density + np.random.default_rng(seed).normal(0.0, sigma)
    measured = CHI > wedge
    return PoleProfile(CHI, np.where(measured, noisy * sine, np.nan), np.where(measured, sigma * sine, np.nan),
                       measured, 50.0, False)


@pytest.mark.parametrize("normal, plane", [(1 / 3, 2 / 3), (0.5, 0.5), (0.25, 0.6), (0.15, 0.7), (0.7, 0.15)])
def test_a_ring_of_two_directions_gives_their_shares_and_the_random_part(normal, plane) -> None:
    profile = _profile(normal, plane)
    single = fit_pole_figure(profile, GAUSSIAN, chi0_deg=0.0)
    two = fit_two_directions(profile, single)
    assert single.quality_reasons and two.found and two.bic_gain > 100  # one direction cannot describe it
    for name, truth in (("along_normal", normal), ("in_plane", plane), ("random", 1.0 - normal - plane)):
        assert abs(two.values[name] - truth) <= max(3.0 * two.errors[name], 0.01)
    assert two.chi2_red < 2 and two.curve_chi.size == two.curve_value.size == 361
    record = two.record()
    assert record["found"] and record["reasons"] == [] and set(record["values"]) >= {"along_normal", "herman"}


def test_a_third_along_the_normal_and_two_thirds_in_the_plane_has_an_f_near_0_without_being_random() -> None:
    profile = _profile(1 / 3, 2 / 3)
    two = fit_two_directions(profile, fit_pole_figure(profile, GAUSSIAN, chi0_deg=0.0))
    assert abs(two.values["herman"]) < 0.02 and two.values["random"] < 0.02


@pytest.mark.parametrize("normal, plane, tilted, why", [
    (0.8, 0.0, 0.0, "in_plane"),  # one direction along the normal
    (0.0, 0.9, 0.0, "along_normal"),  # one direction in the plane
    (0.0, 0.0, 0.0, "along_normal"),  # random
    (0.02, 0.85, 0.0, "along_normal below 10%"),  # a trace along the normal (6 % of the intensity) is no direction
    (0.7, 0.03, 0.0, "in_plane below 10%"),  # nor a trace in the plane (1 % of the intensity)
    (0.7, 0.0, 45.0, None),  # one direction tilted by 45°: no mixture of 0° and 90°
])
def test_one_direction_a_trace_or_a_random_ring_is_not_read_as_two(normal, plane, tilted, why) -> None:
    profile = _profile(normal, plane, tilted=tilted)
    two = fit_two_directions(profile, fit_pole_figure(profile, GAUSSIAN, chi0_deg=0.0))
    assert not two.found
    if why:
        assert any(reason.startswith(why) for reason in two.reasons)


@pytest.mark.parametrize("normal, plane, widths", [
    (0.05, 0.85, (12.0, 15.0)),  # 5 % of the crystallites along the normal, 14 % of the measured intensity
    (0.065, 0.935, (18.7, 18.5)),  # 7 % along the normal, 22 % of the intensity (FWHM 19°)
    (0.7, 0.15, (12.0, 15.0)),  # 15 % in the plane, 6 % of the intensity
])
def test_a_part_counts_by_its_crystallites_or_by_the_intensity_the_detector_records(normal, plane, widths) -> None:
    """The pole density is weighted by sin χ: a lobe at χ ≈ 0 holds few crystallites for its intensity, a part in the
    plane many for little intensity. Each part holds 10 % of one or the other."""
    profile = _profile(normal, plane, widths=widths)
    two = fit_two_directions(profile, fit_pole_figure(profile, GAUSSIAN, chi0_deg=0.0))
    assert two.found, two.reasons
    small = "along_normal" if normal < plane else "in_plane"
    seen = "normal_intensity" if small == "along_normal" else "plane_intensity"
    assert (two.values[small] < 0.10) != (two.values[seen] < 0.10)  # below the floor on exactly one scale
    assert abs(two.values[small] - (normal if small == "along_normal" else plane)) <= max(3 * two.errors[small], 0.01)
    assert 0 < two.errors[seen] < 0.05


def test_the_comparison_uses_the_systematic_floor_and_needs_a_one_direction_fit() -> None:
    """A difference inside the 2 % the corrections leave open does not decide (the χ² judged, as the quality limit);
    without a one-direction fit to compare with, nothing is read."""
    profile = _profile(0.5, 0.5, counts=2e6)
    single = fit_pole_figure(profile, GAUSSIAN, chi0_deg=0.0)
    two = fit_two_directions(profile, single, free_direction=False)
    n = two.points
    assert single_bic(single) == pytest.approx(single.chi2_red * (single.points - 3) + 3 * math.log(single.points))
    assert two.bic_gain == pytest.approx(single_bic(single) - (two.chi2_red * (n - 5) + 5 * math.log(n)))
    assert two.chi2_red < two.chi2_red_statistical  # (the floor widens each bin's error)
    alone = fit_two_directions(profile, free_direction=False)
    assert math.isnan(alone.bic_gain) and alone.reasons == (NO_REFERENCE,) and not alone.found
    assert fit_two_directions(profile).found  # (compared with a one-direction fit whose direction is free)
    assert math.isnan(single_bic(None))


def test_two_directions_are_read_also_when_one_direction_passes_its_limit_and_then_fill_the_wedge() -> None:
    """One direction can describe a ring within χ²_red ≤ 5 while two describe it far better: the two directions are the
    reading then too, and their model fills the low-angle wedge."""
    from src.gimap.features.analyze.domain.crystal.pole_systematics import _wedge_estimate

    profile = _profile(0.7, 0.15, widths=(12.0, 40.0))
    single = fit_pole_figure(profile, GAUSSIAN, chi0_deg=0.0)
    two = fit_two_directions(profile, single)
    assert not single.quality_reasons and two.found and two.bic_gain > 100
    filled, sigma, reasons = _wedge_estimate(profile, single, True, 90.0, two)
    assert filled == two.values["herman_wedge_fill"] and sigma == two.errors["herman_wedge_fill"] and not reasons
    assert filled != pytest.approx(_wedge_estimate(profile, single, True, 90.0)[0], abs=1e-4)


def test_the_reading_does_not_depend_on_the_intensity_scale() -> None:
    """A frame divided by a beam monitor of 1e8 counts gives the same shares."""
    from dataclasses import replace

    profile = _profile(1 / 3, 2 / 3)
    tiny = replace(profile, value=profile.value * 1e-8, sigma=profile.sigma * 1e-8, background=profile.background * 1e-8)
    one, small = (fit_two_directions(item, fit_pole_figure(item, GAUSSIAN, chi0_deg=0.0)) for item in (profile, tiny))
    assert one.found and small.found and small.at_bound == one.at_bound and "scale" not in small.at_bound
    for name in ("along_normal", "in_plane", "random"):
        assert small.values[name] == pytest.approx(one.values[name], abs=1e-4)


def test_a_streak_narrower_than_three_bins_is_no_direction() -> None:
    """The specular rod beside the missing wedge is no population of crystallites."""
    profile = _profile(0.3, 0.5, widths=(1.5, 15.0), wedge=0.0)
    two = fit_two_directions(profile, fit_pole_figure(profile, GAUSSIAN, chi0_deg=0.0))
    assert WIDTH_BOUNDS[0] == 3.0 and two.values["fwhm_normal"] == pytest.approx(3.0)
    assert "fwhm_normal at a bound" in two.reasons and not two.found


def test_the_reports_give_the_shares_instead_of_random_not_excluded() -> None:
    two = {"found": True, "along_normal": 0.333, "along_normal_err": 0.007, "in_plane": 0.52, "in_plane_err": 0.024,
           "random": 0.147, "random_err": 0.03}
    text = coverage_warning({"range": [-0.2, 0.1], "two_directions": two})
    assert "33.3 ± 0.7 % of the crystallites lie with these planes parallel to the substrate" in text
    assert "52 ± 2 % with them perpendicular to it" in text and "15 ± 3 % at random" in text
    assert RANDOM_INCLUDED not in text and "edge-on" in text
    assert RANDOM_INCLUDED in coverage_warning({"range": [-0.2, 0.1], "two_directions": {**two, "found": False}})
    assert coverage_warning({"two_directions": two}).startswith("Two directions: ")  # also when f is narrow


def test_the_text_report_and_the_results_tab_say_one_direction_does_not_describe_the_ring() -> None:
    from src.gimap.features.assistant.application.pipeline_report import _ring_lines
    from src.gimap.features.assistant.presentation.guided_tables import ring_summary

    two = {"found": True, "along_normal": 0.333, "along_normal_err": 0.007, "in_plane": 0.52, "in_plane_err": 0.024,
           "random": 0.147, "random_err": 0.03, "fwhm_normal": 12.2, "fwhm_normal_err": 0.4, "fwhm_plane": 15.1,
           "fwhm_plane_err": 1.3, "reduced_chi2": 1.1, "bic_gain": 512.0}
    ring = {"q": 0.4, "coverage": 0.93, "herman": -0.002, "herman_err": 0.004, "herman_isotropic": 0.08, "texture": "x",
            "pole_figure": {"ok": True, "model": "gaussian", "quality_reasons": ["reduced χ² exceeds 5"], "herman": 0.1,
                            "herman_err": 0.01, "oriented_fraction": 0.5, "oriented_fraction_err": 0.1,
                            "systematics": {"range": [-0.2, 0.1], "two_directions": two}}}
    failed = ONE_DIRECTION_FAILS.format(reasons="reduced χ² exceeds 5")
    for text in ("\n".join(_ring_lines([ring])), ring_summary(ring)[0]):
        assert failed in text and "not determined" not in text.lower()
        assert "Two directions and random: FWHM 12.20 ± 0.40° along the normal, 15.1 ± 1.3° in the plane" in text
        assert "Diagnostic only" not in text and "oriented fraction" not in text  # (the one-direction estimates)
    two.update(fwhm_normal=16.02, fwhm_normal_err=0.031)  # a width fitted to a few hundredths: not "± 0.0"
    assert "FWHM 16.020 ± 0.031° along the normal" in ring_summary(ring)[0]
    ring["pole_figure"]["quality_reasons"] = []  # one direction passes its limit: the two directions still lead
    for text in ("\n".join(_ring_lines([ring])), ring_summary(ring)[0]):
        assert ONE_DIRECTION_WORSE in text and "Two directions and random: FWHM" in text
        assert "oriented fraction" not in text and "Pole f" not in text
    ring["pole_figure"]["quality_reasons"] = ["reduced χ² exceeds 5"]
    ring["pole_figure"]["systematics"]["two_directions"] = {**two, "found": False}
    assert "Pole fit not determined" in ring_summary(ring)[0]


def _frame(normal: float, plane: float):
    """A synthetic GIWAXS frame whose ring at 0.40 Å⁻¹ has a lobe along the film normal and one in the plane."""
    from src.gimap.features.analyze.domain import GiwaxsSettings
    from src.gimap.features.analyze.domain.giwaxs import giwaxs_maps, reduce_giwaxs
    from src.gimap.shared.geometry import DetectorGeometry
    from tests.test_assistant_calibration import CENTER, DISTANCE_M, PIXEL, SHAPE, WAVELENGTH

    geometry = DetectorGeometry(PIXEL, PIXEL, DISTANCE_M, CENTER[0], CENTER[1], WAVELENGTH, 0.2)
    maps = giwaxs_maps(SHAPE, geometry)
    q, chi = maps.q.astype(float), np.abs(maps.chi_deg.astype(float))
    lobes = normal * np.exp(-(chi ** 2) / (2 * 8.0 ** 2)) + plane * np.exp(-((chi - 90.0) ** 2) / (2 * 8.0 ** 2))
    ring = np.exp(-4 * np.log(2) * (q - 0.40) ** 2 / 0.03 ** 2) * lobes
    image = np.random.default_rng(5).poisson(30.0 + 300.0 * np.exp(-q / 0.25) + 900.0 * ring).astype(np.float32)
    valid = np.ones(image.shape, dtype=bool)
    reduction = reduce_giwaxs(image, valid, geometry, GiwaxsSettings(chi_q_window=(0.37, 0.43)))
    return SimpleNamespace(reduction=reduction, geometry=geometry, header_values={"exposure_time_s": 1.0},
                           corrections=SimpleNamespace(lorentz=False, maximum=None), raw_data=None, data=image,
                           valid=valid, filled_pixels=None, summed_frames=(), normalisation=None, metadata={})


def test_a_frame_whose_ring_has_two_directions_says_so_in_results_and_in_batch_export() -> None:
    from src.gimap.features.analyze.application.batch_orientation import (
        TWO_DIRECTIONS,
        OrientationSetup,
        frame_orientation,
        orientation_comments,
    )
    from src.gimap.features.analyze.application.pole_figure import pole_figure

    analysis = _frame(4.0, 1.0)  # (the pole density of the lobe at χ ≈ 0 is weighted by sin χ: it needs more pixels)
    result = pole_figure(analysis)
    assert result.two_directions is not None and result.two_directions.found
    shares = result.systematics["two_directions"]
    assert shares["found"] and shares["along_normal"] > 0.1 and shares["in_plane"] > 0.1
    assert result.record()["two_directions"]["found"]
    assert coverage_warning(result.systematics).count("Two directions: ") == 1
    assert result.fit.quality_reasons  # one direction does not describe it: the model with two fills the wedge
    assert result.systematics["wedge_fill_model"] == "two directions" and not result.systematics["incomplete"]
    assert result.relative_crystallinity["filled"] > result.relative_crystallinity["measured"]
    from src.gimap.features.analyze.presentation.indexing_texts import pole_result_text

    text = pole_result_text(result)
    assert ONE_DIRECTION_FAILS.split(" (")[0] in text and "Pole fit not determined" not in text
    assert "Two directions and random: FWHM" in text and "oriented fraction" not in text
    found = frame_orientation(analysis, OrientationSetup((0.37, 0.43)), "f1")
    row = found["row"]
    assert row["fraction parallel"] == pytest.approx(shares["along_normal"])
    assert row["fraction perpendicular err"] > 0 and TWO_DIRECTIONS in row["note"]
    assert "pole fit not determined" not in row["note"] and found["points"]["model_chi"]  # the model that fits
    assert row["rDoC filled"] == pytest.approx(result.relative_crystallinity["filled"])
    assert any(line.startswith("1 of 1 frames: two directions") for line in
               orientation_comments(OrientationSetup((0.37, 0.43)), [row], exposure_divided=False))
    one = frame_orientation(_frame(4.0, 0.0), OrientationSetup((0.37, 0.43)), "f2")["row"]
    assert math.isnan(one["fraction parallel"]) and TWO_DIRECTIONS not in one["note"]


def test_the_orientation_trend_draws_the_shares_where_a_frame_has_two_directions() -> None:
    """f averages the two directions and can fall toward f_iso while the crystallites turn into the plane: the trend
    figure shows the shares beside f, and no shares panel when no frame has them."""
    from src.gimap.features.analyze.application import FIT_ORIENTATION, FitTable
    from src.gimap.features.analyze.presentation.batch_model import _trend_panels

    def table(with_shares: bool) -> FitTable:
        found = FitTable(FIT_ORIENTATION)
        for number, (f, plane) in enumerate(((0.25, 0.45), (0.09, 0.63), (-0.04, 0.74)), start=1):
            row = {"frame": f"f{number}", "f measured": f, "f measured err": 0.002, "f_iso": 0.08, "rDoC": 7.0 + number,
                   "rDoC err": 0.02}
            for part, value in (("parallel", 0.75 - plane - 0.2), ("perpendicular", plane), ("random", 0.2)):
                row[f"fraction {part}"] = value if with_shares else math.nan
                row[f"fraction {part} err"] = 0.01 if with_shares else math.nan
            found.add(row, number)
        return found

    panels = dict(_trend_panels(table(True), FIT_ORIENTATION))
    assert list(panels) == ["Hermans f", "share of crystallites", "rDoC"]
    names = [curve[0] for curve in panels["share of crystallites"]]
    assert names == ["parallel (χ ≈ 0°)", "perpendicular (χ ≈ 90°)", "random"]
    assert panels["share of crystallites"][1][2].tolist() == [0.45, 0.63, 0.74]
    assert panels["share of crystallites"][1][3].tolist() == [0.01] * 3  # with its error bars
    assert [label for label, _curves in _trend_panels(table(False), FIT_ORIENTATION)] == ["Hermans f", "rDoC"]
    from src.gimap.features.analyze.application import BatchChoices
    from src.gimap.features.analyze.application.batch_report import ORIENTATION_PLOT_SHARES, BatchRun, readme_text

    run = BatchRun(choices=BatchChoices(tables=False, fit=FIT_ORIENTATION), destination=Path("."), stem="film")
    run.fit_panels = list(panels)
    assert ORIENTATION_PLOT_SHARES in readme_text(run.choices, batch="film", frame="f1", frames=3, curves=[], run=run)
    run.fit_panels = ["Hermans f", "rDoC"]
    assert ORIENTATION_PLOT_SHARES not in readme_text(run.choices, batch="film", frame="f1", frames=3, curves=[], run=run)
