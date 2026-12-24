"""The shares of a ring with two directions with their systematic range: the model refitted with the exit-angle cut
halved and doubled and the background ± 1σ (``pole_systematics``; Physics and Methods 7.11). A share that these
settings move by more than its 1σ is given as its range, as f is; a wide σ alone keeps value ± σ, and refits that do
not fit are said."""

from __future__ import annotations

import csv
import io
import math

import pytest

from src.gimap.shared.orientation_notes import (SHARE_RANGES, SHARE_REFITS_FAILED, SHARE_SHIFT, coverage_warning,
                                               given_share_ranges, share_text, two_shares)

TWO = {"found": True, "reasons": [], "along_normal": 0.64, "along_normal_err": 0.02, "in_plane": 0.21,
       "in_plane_err": 0.015, "random": 0.15, "random_err": 0.01}


def test_a_share_given_a_range_is_said_as_that_range() -> None:
    assert share_text(0.64, 0.02, (0.62, 0.75)) == "62–75 %"
    assert share_text(0.64, 0.02, (0.62, 0.66)) == "62–66 %"  # (a range handed on is one given_share_ranges gave)
    assert share_text(0.64, 0.02, None) == "64 ± 2 %"
    assert share_text(0.64, 0.02, (math.nan, math.nan)) == share_text(0.64, 0.02) == "64 ± 2 %"
    ranged = {**TWO, "along_normal_range": [0.62, 0.75], "in_plane_range": [0.10, 0.23], "random_range": None}
    text = coverage_warning({"two_directions": ranged})
    assert "62–75 % of the crystallites lie with these planes parallel" in text
    assert "10–23 % with them perpendicular" in text and "15 ± 1 % at random" in text
    assert text.count(SHARE_RANGES) == 1
    assert "62–75 %" in two_shares({"two_directions": ranged})
    assert SHARE_RANGES not in coverage_warning({"two_directions": TWO})


def test_the_model_is_refitted_on_every_selection_of_the_systematic_range() -> None:
    from src.gimap.features.analyze.application.batch_orientation import OrientationSetup, frame_orientation
    from src.gimap.features.analyze.application.pole_figure import pole_figure
    from tests.test_pole_two_directions import _frame

    analysis = _frame(4.0, 1.0)
    result = pole_figure(analysis)
    two = result.two_directions
    assert two is not None and two.found
    ranges, shifts, errors = (result.systematics[key] for key in ("share_ranges", "share_shifts", "share_errors"))
    assert result.systematics["share_refits"] >= 3 and result.systematics["share_refits_failed"] == 0
    summary = result.systematics["two_directions"]
    assert summary["refits"] == result.systematics["share_refits"] and summary["refits_failed"] == 0
    for name in ("along_normal", "in_plane", "random"):
        low, high = ranges[name]
        # (the nominal fit with its 1σ lies inside, within 0–1; the refits can only widen it)
        value, error = two.values[name], two.errors[name]
        assert low <= max(0.0, value - error) + 1e-12 and high >= min(1.0, value + error) - 1e-12
        assert 0.0 <= low < high <= 1.0 and 0.0 <= shifts[name] <= high - low + 1e-12
        # (given in its place only where the values themselves move by more than the nominal 1σ)
        assert errors[name] == pytest.approx(error)
        assert summary[f"{name}_range"] == (ranges[name] if shifts[name] > max(error, SHARE_SHIFT) else None)
    row = frame_orientation(analysis, OrientationSetup((0.37, 0.43)), "f1")["row"]
    given = given_share_ranges(result.systematics)
    for column, name in (("fraction parallel", "along_normal"), ("fraction random", "random")):
        if name in given:
            assert row[column + " sys low"] == pytest.approx(given[name][0])
            assert row[column + " sys high"] == pytest.approx(given[name][1])
        else:
            assert all(math.isnan(row[column + side]) for side in (" sys low", " sys high"))  # (an empty cell)


def test_a_wide_error_alone_is_no_systematic_range() -> None:
    systematics = {"share_ranges": {"along_normal": [0.58, 0.70], "in_plane": [0.10, 0.23], "random": [0.10, 0.15]},
                   "share_shifts": {"along_normal": 0.04, "in_plane": 0.09, "random": 0.03},
                   "share_errors": {"along_normal": 0.05, "in_plane": 0.02, "random": 0.01}}
    # (σ 0.05 on the normal share: settings that move it by 4 points add nothing to value ± σ; the random share,
    # 1 point ± but moved by 3, is given as its range)
    assert given_share_ranges(systematics) == {"in_plane": [0.10, 0.23], "random": [0.10, 0.15]}
    assert given_share_ranges({"share_ranges": systematics["share_ranges"]}) == {}
    tiny = {**systematics, "share_shifts": {"random": 0.008}, "share_errors": {"random": 0.0005}}
    assert given_share_ranges(tiny) == {}  # (less than a point: it would round to one number)


def test_refits_that_do_not_fit_are_said() -> None:
    text = coverage_warning({"two_directions": {**TWO, "refits": 4, "refits_failed": 2}})
    assert SHARE_REFITS_FAILED.format(failed=2, refits=4) in text
    assert "did not fit" not in coverage_warning({"two_directions": {**TWO, "refits": 4, "refits_failed": 0}})


def test_the_ring_table_gives_each_share_range() -> None:
    from src.gimap.features.assistant.application.ring_export import ring_table_csv

    two = {**TWO, "along_normal_range": [0.62, 0.75], "in_plane_range": [0.10, 0.23], "random_range": [0.13, 0.17]}
    ring = {"q": 0.4, "q_window": [0.37, 0.43], "herman": 0.3, "herman_err": 0.01,
            "pole_figure": {"ok": True, "quality_reasons": ["reduced χ² exceeds 5"],
                            "systematics": {"two_directions": two}}}
    lines = [line for line in ring_table_csv({"rings": [ring]}).splitlines() if not line.startswith("#")]
    header, row = csv.reader(io.StringIO("\n".join(lines)))
    cells = dict(zip(header, row))
    assert cells["fraction parallel range low"] == "0.62" and cells["fraction parallel range high"] == "0.75"
    assert cells["fraction random range low"] == "0.13" and cells["fraction perpendicular"] == "0.21"
