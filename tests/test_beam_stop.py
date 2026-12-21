"""The beam stop found in a frame: the dark area at the beam, traced as one polygon of the user mask. Synthetic
frames: a round stop with its holder and a module gap (transmission), a stop held by two thin wires, the same
in normalised and background-subtracted units, a rod stop at grazing incidence above a dark sample shadow, a frame
without a stop."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import binary_dilation, binary_erosion

from src.gimap.features.analyze.domain.beam_stop import (
    NOTHING_DARK, OFF_DETECTOR, beam_stop, seeds_and_region, suggested_threshold,
)
from src.gimap.features.analyze.domain.mask_edits import MaskShape
from src.gimap.features.analyze.domain.mask_raster import rasterize
from src.gimap.shared.geometry import DetectorGeometry

SHAPE, CENTRE = (400, 500), (230.3, 190.7)


def _geometry(incidence=0.0, centre=CENTRE, distance=1.73):
    return DetectorGeometry(172e-6, 172e-6, distance, centre[0], centre[1], 1.0, incidence)


def _grid():
    rows, columns = np.indices(SHAPE)
    return columns + 0.5, rows + 0.5


def _transmission(seed=3, spot=False, far=20.0, dark=0.5):
    """SAXS from the sample over a far field of ``far`` counts; a round stop of radius 25 px slightly off the beam
    (``dark`` counts behind it), its holder to the right edge, and a module gap of 7 rows across the frame."""
    x, y = _grid()
    r = np.hypot(x - CENTRE[0], y - CENTRE[1])
    expected = 2e4 / (1 + (r / 30.0) ** 2) ** 2 + far
    shadow = (np.hypot(x - 232.0, y - 192.0) <= 25.0) | ((x >= 232.0) & (np.abs(y - 192.0) <= 4.0))
    expected = np.where(shadow, dark, expected)
    if spot:  # the direct beam through a semi-transparent stop
        expected = np.where(r <= 3.0, 3e3, expected)
    data = np.random.default_rng(seed).poisson(expected).astype(float)
    valid = np.ones(SHAPE, bool)
    valid[100:107, :] = False
    data[100:107, :] = -1
    return data, valid, shadow


def _found(data, valid, geometry, grazing=False):
    seeds, region = seeds_and_region(geometry, grazing, SHAPE)
    threshold = suggested_threshold(data, valid, seeds, allowed=region)
    assert threshold is not None
    return threshold, beam_stop(data, valid, seeds, threshold, allowed=region)


def _painted(found):
    return rasterize([MaskShape("polygon", found.polygon)], SHAPE)


@pytest.mark.parametrize("spot", [False, True])
def test_the_stop_and_its_holder_are_found_and_nothing_else(spot) -> None:
    data, valid, shadow = _transmission(spot=spot)
    threshold, found = _found(data, valid, _geometry())
    assert 1.0 < threshold < 20.0  # between the shadow (0.5 counts) and the weakest lit pixels (20)
    assert not found.reason and not found.large
    painted = _painted(found)
    assert painted[binary_dilation(shadow, iterations=2) & valid].all()  # the stop, the holder and their edge
    assert not painted[~binary_dilation(shadow, iterations=5)].any()  # nothing more: not along the module gap
    assert found.pixels == np.count_nonzero(painted)
    if spot:
        assert painted[np.hypot(*(np.subtract(_grid(), np.reshape(CENTRE, (2, 1, 1))))) <= 3.0].all()


def _wires(wires=True, seed=5):
    """A round stop held by two thin wires (2 px) that part towards the left edge, over a far field of 200 counts:
    narrower than the window of the mean, so only the line test finds them."""
    x, y = _grid()
    r = np.hypot(x - CENTRE[0], y - CENTRE[1])
    expected = 2e4 / (1 + (r / 30.0) ** 2) ** 2 + 200.0
    stop = np.hypot(x - 232.0, y - 192.0) <= 25.0
    lines = [(x < 232.0) & (np.abs(y - (192.0 + slope * (232.0 - x))) <= 1.0) for slope in (-0.25, 0.25)]
    expected = np.where(stop | (wires & (lines[0] | lines[1])), 0.5, expected)
    data = np.random.default_rng(seed).poisson(expected).astype(float)
    return data, np.ones(SHAPE, bool), stop, lines


def test_a_holder_of_thin_wires_is_traced_with_the_stop_and_the_lit_wedge_between_them_is_kept() -> None:
    data, valid, stop, lines = _wires()
    _threshold, found = _found(data, valid, _geometry())
    assert found.holder_lines == 2 and not found.reason and not found.large
    painted = _painted(found)
    assert painted[stop].all()
    for line in lines:  # each wire to the detector edge, with its half-lit edge
        assert np.count_nonzero(painted[binary_dilation(line & ~stop, iterations=1)]) >= 0.98 * np.count_nonzero(
            binary_dilation(line & ~stop, iterations=1))
    x, y = _grid()
    wedge = (x < 180.0) & (np.abs(y - 192.0) < 0.25 * (232.0 - x) - 6.0)  # between the wires, 6 px clear of both
    assert np.count_nonzero(wedge) > 2000 and not painted[wedge].any()
    assert not painted[~binary_dilation(stop | lines[0] | lines[1], iterations=6)].any()
    assert found.pixels == np.count_nonzero(painted)
    _threshold, plain = _found(*_wires(wires=False)[:2], _geometry())  # without wires: the stop alone
    assert plain.holder_lines == 0 and not _painted(plain)[~binary_dilation(stop, iterations=6)].any()


def test_a_lit_area_enclosed_by_the_holder_stays_unmasked() -> None:
    """Two wires that leave the stop apart and meet 60 px out, then run on as one to the edge: the lit area between
    them is a hole of the traced shape, and the polygon goes round it."""
    x, y = _grid()
    r = np.hypot(x - CENTRE[0], y - CENTRE[1])
    expected = 2e4 / (1 + (r / 30.0) ** 2) ** 2 + 200.0
    stop = np.hypot(x - 232.0, y - 192.0) <= 25.0
    wires = (x < 232.0) & (x >= 120.0) & (np.abs(np.abs(y - 192.0) - 0.25 * (x - 120.0)) <= 1.0)
    wires |= (x < 120.0) & (np.abs(y - 192.0) <= 1.0)
    data = np.random.default_rng(7).poisson(np.where(stop | wires, 0.5, expected)).astype(float)
    _threshold, found = _found(data, np.ones(SHAPE, bool), _geometry())
    assert found.holder_lines == 1
    painted = _painted(found)
    assert np.count_nonzero(painted[wires & ~stop]) >= 0.98 * np.count_nonzero(wires & ~stop)
    enclosed = (x > 130.0) & (x < 200.0) & (np.abs(y - 192.0) < 0.25 * (x - 120.0) - 6.0) & ~stop
    assert np.count_nonzero(enclosed) > 500 and not painted[enclosed].any()
    assert found.pixels == np.count_nonzero(painted)


def test_a_holder_wire_crossing_a_module_gap_is_traced_beyond_it() -> None:
    """A module gap of 8 columns cuts both wires: the line is chained across it and the polygon keeps its outer part
    (the gap's pixels are left out anyway)."""
    data, valid, stop, lines = _wires()
    valid[:, 100:108] = False
    data[:, 100:108] = -1.0
    _threshold, found = _found(data, valid, _geometry())
    assert found.holder_lines == 2
    painted = _painted(found)
    x, _y = _grid()
    for line in lines:
        beyond = binary_dilation(line, iterations=1) & (x < 95.0)
        assert np.count_nonzero(painted[beyond]) >= 0.98 * np.count_nonzero(beyond)


@pytest.mark.parametrize("case", ["dead pixel", "nearly empty frame", "offset below zero"])
def test_no_holder_is_made_of_noise_or_a_dead_pixel_and_an_offset_changes_nothing(case) -> None:
    data, valid, stop, lines = _wires(wires=case == "offset below zero")
    if case == "dead pixel":  # one dark pixel 8 px out from the stop
        data[192, 232 - 25 - 8] = 0.0
    elif case == "nearly empty frame":  # a far field of 0.5 counts: most pixels 0 or 1
        x, y = _grid()
        r = np.hypot(x - CENTRE[0], y - CENTRE[1])
        far = np.where(stop, 0.01, 50.0 / (1 + (r / 30.0) ** 2) ** 2 + 0.5)
        data = np.random.default_rng(11).poisson(far).astype(float)
    else:
        data = data - 10.0
    _threshold, found = _found(data, valid, _geometry())
    assert found.holder_lines == (2 if case == "offset below zero" else 0)


@pytest.mark.parametrize("units", ["normalised", "offset below zero", "pedestal"])
def test_the_same_stop_is_found_in_other_units(units) -> None:
    data, valid, _shadow = _transmission()
    _threshold, counts = _found(data, valid, _geometry())
    other = {"normalised": data * 1e-4, "offset below zero": data - 10.0, "pedestal": data + 100.0}[units]
    _threshold, found = _found(other, valid, _geometry())
    painted = _painted(counts)
    edge = binary_dilation(painted, iterations=2) & ~binary_erosion(painted, iterations=2)
    assert not ((_painted(found) ^ painted) & ~edge).any()  # the outlines agree within 2 px



@pytest.mark.parametrize("dark", [0.2, 0.0])
def test_a_holder_running_into_a_weak_far_field_is_not_flooded(dark) -> None:
    """The threshold follows the shadow (0.2 counts, or exactly zero on a photon-counting detector), not the bright
    ring near the beam: a far field of 3 counts along the holder stays lit."""
    data, valid, shadow = _transmission(far=3.0, dark=dark)
    threshold, found = _found(data, valid, _geometry())
    assert threshold < 2.0 and not found.large
    assert not _painted(found)[~binary_dilation(shadow, iterations=5)].any()

def test_at_grazing_incidence_the_rod_is_masked_above_the_horizon_only() -> None:
    """A rod stop from the direct beam upwards past the specular beam; below the horizon the sample's shadow is as
    dark as the stop and must not be masked."""
    geometry = _geometry(incidence=0.5, centre=(250.0, 350.0), distance=2.0)
    horizon = geometry.horizon_row(250.0)
    assert 245.0 < horizon < 252.0  # about 100 px above the direct beam
    x, y = _grid()
    above = y < horizon
    expected = np.where(above, 3e3 / (1 + ((horizon - y) / 40.0) ** 2) / (1 + ((x - 250.0) / 60.0) ** 2) + 10.0, 0.3)
    rod = (np.abs(x - 250.0) <= 6.0) & (y >= 120.0)
    expected = np.where(rod, 0.3, expected)
    data = np.random.default_rng(5).poisson(expected).astype(float)
    valid = np.ones(SHAPE, bool)
    _threshold, found = _found(data, valid, geometry, grazing=True)
    painted = _painted(found)
    assert painted[binary_dilation(rod & above, iterations=2) & above].all()
    assert not painted[~above].any()
    assert not painted[~binary_dilation(rod, iterations=5)].any()


@pytest.mark.parametrize("offset", [0.0, 500.0, -3.0])  # counts, a pedestal, a dark frame subtracted (float)
def test_at_grazing_incidence_weak_scattering_between_the_correlation_peaks_is_no_stop(offset) -> None:
    """The stop holds the direct beam below the horizon; above it the dip of the structure factor between two
    correlation peaks and the band below the Yoneda band are 4× and more darker than the peaks, yet lit: well above
    the sample's shadow below the horizon. No stop is offered there, whatever the frame's zero."""
    geometry = _geometry(incidence=0.5, centre=(250.0, 350.0), distance=2.0)
    horizon = geometry.horizon_row(250.0)
    x, y = _grid()
    above = y < horizon
    lobes = 30.0 + 900.0 * (np.exp(-0.5 * ((x - 170.0) / 15.0) ** 2) + np.exp(-0.5 * ((x - 330.0) / 15.0) ** 2))
    band = np.clip((horizon - y) / 30.0, 0.15, 1.0)  # transmission rising to the Yoneda band
    expected = np.where(above, lobes * band * (1 + ((horizon - y) / 120.0) ** 2) ** -1 + 5.0, 1.5)
    stop = np.hypot(x - 250.0, y - 350.0) <= 14.0
    expected = np.where(stop, 0.3, expected)
    data = np.random.default_rng(9).poisson(expected).astype(float) + offset
    valid = np.ones(SHAPE, bool)
    seeds, region = seeds_and_region(geometry, True, SHAPE)
    assert suggested_threshold(data, valid, seeds, allowed=region) is None
    # The same frame with a rod stop reaching above the horizon: that rod is still found.
    rod = (np.abs(x - 250.0) <= 6.0) & (y >= 120.0)
    with_rod = np.where(rod, np.random.default_rng(10).poisson(0.3, SHAPE) + offset, data)
    _threshold, found = _found(with_rod, valid, geometry, grazing=True)
    painted = _painted(found)
    assert painted[binary_dilation(rod & above, iterations=2) & above].all()
    assert not painted[~binary_dilation(rod, iterations=5)].any()


@pytest.mark.parametrize("leak, offset", [(1.0, 0.0), (3.0, 0.0), (3.0, 500.0), (3.0, -3.0)])
def test_a_rod_that_lets_a_few_counts_through_over_a_shadow_of_none_is_still_found(leak, offset) -> None:
    """Below the horizon no count at all; the rod above it lets one to three through: still far darker than the
    scattering beside it, so it is offered."""
    geometry = _geometry(incidence=0.5, centre=(250.0, 350.0), distance=2.0)
    horizon = geometry.horizon_row(250.0)
    x, y = _grid()
    above = y < horizon
    expected = np.where(above, 3e3 / (1 + ((horizon - y) / 40.0) ** 2) / (1 + ((x - 250.0) / 60.0) ** 2) + 10.0, 0.0)
    rod = (np.abs(x - 250.0) <= 6.0) & (y >= 120.0)
    data = np.random.default_rng(5).poisson(np.where(rod, leak, expected)).astype(float) + offset
    _threshold, found = _found(data, np.ones(SHAPE, bool), geometry, grazing=True)
    assert _painted(found)[binary_dilation(rod & above, iterations=2) & above].all()


def test_without_a_dark_area_at_the_beam_it_says_so() -> None:
    data, valid, _shadow = _transmission()
    seeds, _region = seeds_and_region(_geometry(), False, SHAPE)
    assert beam_stop(data, valid, seeds, -1.0).reason == NOTHING_DARK  # a threshold below every pixel
    off, _region = seeds_and_region(_geometry(centre=(900.0, 190.0)), False, SHAPE)
    assert off == [] and beam_stop(data, valid, off, 5.0).reason == OFF_DETECTOR
    flat = np.random.default_rng(1).poisson(100.0, SHAPE).astype(float)
    assert suggested_threshold(flat, np.ones(SHAPE, bool), seeds) is None  # no dark group: nothing to suggest


def test_a_stop_of_zero_counts_over_most_of_the_disk_still_gets_a_threshold() -> None:
    """A large stop: more than half the pixels the threshold is taken from read exactly zero."""
    x, y = _grid()
    r = np.hypot(x - CENTRE[0], y - CENTRE[1])
    stop = r <= 50.0
    data = np.where(stop, 0.0, np.random.default_rng(4).poisson(2e4 / (1 + (r / 60.0) ** 2) ** 2 + 3.0))
    valid = np.ones(SHAPE, bool)
    threshold, found = _found(data, valid, _geometry())
    assert 0.0 < threshold < 3.0 and not found.large
    assert _painted(found)[stop].all() and not _painted(found)[r > 56.0].any()


def test_a_small_stop_that_covers_under_5_percent_of_the_disk_is_found() -> None:
    """A stop of radius 9 px with a thin holder to the left edge: under 5 % of the pixels the threshold is taken
    from, so a percentile of them lies in the lit scattering and must not set the floor of the logarithm."""
    x, y = _grid()
    r = np.hypot(x - CENTRE[0], y - CENTRE[1])
    stop = (r <= 9.0) | ((x <= CENTRE[0]) & (np.abs(y - CENTRE[1]) <= 2.0))
    data = np.random.default_rng(6).poisson(np.where(stop, 0.5, 600.0 / (1 + (r / 40.0) ** 2) ** 2 + 15.0))
    assert stop[r <= 0.15 * min(SHAPE)].mean() < 0.05
    threshold, found = _found(data.astype(float), np.ones(SHAPE, bool), _geometry())
    assert 0.0 < threshold < 15.0
    painted = _painted(found)
    assert painted[binary_erosion(stop)].all() and not painted[~binary_dilation(stop, iterations=6)].any()


def test_a_dark_region_joined_to_the_stop_is_flagged_as_large() -> None:
    data, valid, _shadow = _transmission()
    data[195:, :] = np.random.default_rng(2).poisson(0.5, data[195:, :].shape)
    _threshold, found = _found(data, valid, _geometry())
    assert found.large and found.share > 0.4


def test_find_beam_stop_is_the_first_tool_of_the_mask_step(tmp_path) -> None:
    """The suggested threshold is shown, the shadow previewed and applied as one exclude polygon."""
    from src.gimap.features.analyze.bootstrap import create_analyze_view_model
    from src.gimap.features.analyze.presentation.page import AnalyzePage
    from src.gimap.integrations.state import InMemoryInstrumentProfileRepository
    from src.gimap.shared.geometry import InstrumentProfile
    from tests.test_analyze_workspace import _app, _context
    from tests.test_assistant_calibration import save_tiff
    from tests.test_giwaxs_workspace import _settle

    _app()
    data, valid, shadow = _transmission()
    data[~valid] = np.nan  # a floating-point frame: the module gap is NaN
    frame = save_tiff(tmp_path / "saxs.tif", data)
    profile = InstrumentProfile("synthetic", _geometry(), None, SHAPE)
    page = AnalyzePage(create_analyze_view_model(_context(InMemoryInstrumentProfileRepository([profile]))))
    try:
        page.resize(1500, 950)
        page.show()
        page.set_mode_choice("transmission")
        page.add_paths([str(frame)])
        _settle(page, lambda: page.view_model.state.analysis is not None
                and page.view_model.state.analysis.reduction is not None)
        page.show_step("mask")
        assert page.mask_tool.currentData() == "beam_stop"
        assert page.mask_stop_level.isVisible() and page.mask_preview.isVisible()
        assert page.mask_stop_level.text() == "" and page.mask_stop_level.placeholderText() == "Suggested"
        assert not page.mask_draw.isVisible() and not page.mask_mode.isVisible()
        page.mask_preview.click()
        _settle(page, lambda: page.mask_apply.isVisible())
        assert 1.0 < float(page.mask_stop_level.text()) < 20.0  # the suggestion, in the frame's units
        assert "Check the red area" in page.status_text()
        page.mask_apply.click()
        _settle(page, lambda: page.view_model.state.analysis.drawn_mask is not None)
        (edit,) = page.view_model.state.corrections.mask_shapes
        assert edit.kind == "polygon" and edit.mode == "exclude"
        assert page.view_model.state.analysis.drawn_mask[shadow & valid].all()
        assert page.mask_list.count() == 1
        assert page.mask_stop_level.text() == ""  # Suggested: the next frame or data set gets its own threshold
    finally:
        page.tasks.wait(30)
        page.dispose()
        page.close()


def _stop_page(tmp_path, data, mode="transmission"):
    from src.gimap.features.analyze.bootstrap import create_analyze_view_model
    from src.gimap.features.analyze.presentation.page import AnalyzePage
    from src.gimap.integrations.state import InMemoryInstrumentProfileRepository
    from src.gimap.shared.geometry import InstrumentProfile
    from tests.test_analyze_workspace import _app, _context
    from tests.test_assistant_calibration import save_tiff
    from tests.test_giwaxs_workspace import _settle

    _app()
    frame = save_tiff(tmp_path / "saxs.tif", data)
    profile = InstrumentProfile("synthetic", _geometry(), None, SHAPE)
    page = AnalyzePage(create_analyze_view_model(_context(InMemoryInstrumentProfileRepository([profile]))))
    page.resize(1500, 950)
    page.show()
    page.set_mode_choice(mode)
    page.add_paths([str(frame)])
    _settle(page, lambda: page.view_model.state.analysis is not None
            and page.view_model.state.analysis.reduction is not None)
    return page


def _checked(page) -> None:
    from PyQt5.QtWidgets import QApplication

    assert page._stop_runner is not None and page._stop_runner.wait(30)
    QApplication.processEvents()


def test_an_unmasked_beam_stop_makes_the_mask_step_one_to_check(tmp_path) -> None:
    """With no user mask the Mask step once said ✓ while the stop and its holder were left in; now it says what was
    found and offers Find beam stop's preview. Nothing is masked until the person applies it."""
    from tests.test_giwaxs_workspace import _settle

    data, valid, shadow = _transmission()
    data[~valid] = np.nan
    page = _stop_page(tmp_path, data)
    try:
        _checked(page)
        assert page.step_rail.state("mask") == "warn"
        assert page.step_rail.detail("mask").startswith("Beam stop not masked?")
        label = page.mask_stop_label
        assert not label.isHidden() and "is not masked: the beam stop?" in label.text()
        assert not page.view_model.state.corrections.mask_shapes  # only said
        label.linkActivated.emit("preview")
        _settle(page, lambda: page.mask_apply.isVisible())
        assert page.mask_tool.currentData() == "beam_stop" and "Check the red area" in page.status_text()
        page.mask_apply.click()
        _settle(page, lambda: page.view_model.state.analysis.drawn_mask is not None)
        assert page.view_model.state.analysis.drawn_mask[shadow & valid].all()
        _settle(page, lambda: page.step_rail.state("mask") == "ok")
        assert label.isHidden() and "Beam stop" not in page.step_rail.detail("mask")
    finally:
        page.tasks.wait(30)
        page.dispose()
        page.close()


def test_a_frame_without_a_dark_area_at_the_beam_keeps_the_mask_step_done(tmp_path) -> None:
    x, y = _grid()
    r = np.hypot(x - CENTRE[0], y - CENTRE[1])
    data = np.random.default_rng(4).poisson(2e4 / (1 + (r / 30.0) ** 2) ** 2 + 20.0).astype(float)
    page = _stop_page(tmp_path, data)
    try:
        _checked(page)
        assert page.step_rail.state("mask") == "ok" and page.mask_stop_label.isHidden()
    finally:
        page.tasks.wait(30)
        page.dispose()
        page.close()


def test_the_check_runs_once_per_folder_and_set_up(tmp_path) -> None:
    """Frames of one folder and set-up are checked once (the Mask step does not change at each frame); a second
    dataset measured with the same set-up may have its stop where the first had none, and is checked again."""
    from tests.test_assistant_calibration import save_tiff
    from tests.test_giwaxs_workspace import _settle

    x, y = _grid()
    r = np.hypot(x - CENTRE[0], y - CENTRE[1])
    plain = np.random.default_rng(4).poisson(2e4 / (1 + (r / 30.0) ** 2) ** 2 + 20.0).astype(float)
    page = _stop_page(tmp_path, plain)
    _checked(page)  # the first frame's check ends before its calls are counted (a slow runner starts it late)
    runs = []
    find = page.view_model.find_beam_stop
    page.view_model.find_beam_stop = lambda *args: runs.append(args) or find(*args)
    page.ask_replace_or_add = lambda _paths: "add"

    def show(path) -> None:
        page.add_paths([str(path)])
        _settle(page, lambda: page.view_model.state.analysis is not None
                and page.view_model.state.analysis.path == path
                and page.view_model.state.analysis.reduction is not None)
        _checked(page)

    try:
        _checked(page)
        assert page.step_rail.state("mask") == "ok"
        show(save_tiff(tmp_path / "saxs_2.tif", plain * 1.01))
        assert not runs and page.step_rail.state("mask") == "ok"
        data, valid, _shadow = _transmission()
        data[~valid] = np.nan
        (tmp_path / "other").mkdir()
        show(save_tiff(tmp_path / "other" / "saxs.tif", data))
        assert len(runs) == 1
        assert page.step_rail.state("mask") == "warn" and not page.mask_stop_label.isHidden()
    finally:
        page.tasks.wait(30)
        page.dispose()
        page.close()
    assert page._stop_runner is None and page._stop_key is None


def test_without_an_incidence_angle_a_grazing_frame_is_not_checked_for_a_beam_stop(tmp_path) -> None:
    """At grazing incidence the shadow is looked for above the sample horizon, which αi places. With αi missing (0°
    used) a stop over the direct beam looked as if it reached the scattering, and the note went away once αi was
    typed; now nothing is said until αi is known (the Geometry step asks for it)."""
    from tests.test_giwaxs_workspace import _settle

    data, valid, _shadow = _transmission()
    data[~valid] = np.nan
    page = _stop_page(tmp_path, data, mode="gisaxs")
    try:
        assert page.view_model.state.analysis.incidence_preview
        assert page._stop_key is None and page.mask_stop_label.isHidden()
        assert "Beam stop" not in page.step_rail.detail("mask") and "αi missing" in page.step_rail.detail("geometry")
        page._use_incidence(0.2)
        _settle(page, lambda: not page.view_model.state.analysis.incidence_preview)
        assert page._stop_key is not None  # (checked once αi places the horizon)
    finally:
        page.tasks.wait(30)
        page.dispose()
        page.close()
