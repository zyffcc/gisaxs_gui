"""A dark region at the detector's edge away from the beam (the shadow of a flight tube or a window) in a
transmission frame: found and offered in the Mask step, never masked by itself. Synthetic frames: a corner shadow
over SAXS and a far field, the same across a module gap and in normalised units; a weak far field, an oriented
pattern, a dark patch inside the detector and a shadow already masked are not reported."""

from __future__ import annotations

import numpy as np
import pytest

from src.gimap.features.analyze.domain.edge_shadow import edge_shadow
from src.gimap.features.analyze.domain.mask_edits import EDGE_SHADOW_TRACED, MaskShape
from src.gimap.features.analyze.domain.mask_raster import rasterize
from tests.test_beam_stop import CENTRE, SHAPE, _grid


def _frame(seed=5, far=20.0, corner=760.0, gap=False, scale=1.0, oriented=False, patch=False):
    """SAXS over a far field of ``far`` counts; the corner beyond x + y = ``corner`` reads 0.3 counts (a shadow,
    about 5 % of the detector, its nearest pixel 240 px from the beam). ``gap``: a module gap of 17 rows across it."""
    x, y = _grid()
    r = np.hypot(x - CENTRE[0], y - CENTRE[1])
    expected = 2e4 / (1 + (r / 30.0) ** 2) ** 2 + far
    if oriented:  # equatorial streaks, a meridian at 3 % of them from the beam to the edge
        expected = expected * (0.03 + np.cos(np.arctan2(y - CENTRE[1], x - CENTRE[0])) ** 8)
    shadow = (x + y) > corner if corner else np.zeros(SHAPE, bool)
    if patch:  # a dark patch inside the detector, away from the beam and the edges
        shadow = shadow | ((np.abs(x - 420.0) < 40) & (np.abs(y - 80.0) < 40))
    data = np.random.default_rng(seed).poisson(np.where(shadow, 0.3, expected)).astype(float) * scale
    valid = np.ones(SHAPE, bool)
    if gap:
        valid[300:317, :] = False
        data[~valid] = -1
    return data, valid, shadow


def _painted(found):
    return rasterize([MaskShape("polygon", polygon) for polygon in found.polygons], SHAPE)


@pytest.mark.parametrize("gap", [False, True])
def test_a_corner_shadow_is_found_whole_also_across_a_module_gap(gap) -> None:
    data, valid, shadow = _frame(gap=gap)
    found = edge_shadow(data, valid, *CENTRE)
    assert len(found.polygons) == 1  # (across the gap: one region, not two halves of which neither counts)
    painted = _painted(found)
    assert painted[shadow & valid].mean() > 0.995
    assert (painted & ~shadow).sum() < 4 * 200  # a margin of about 4 px along its 200-px edge, not the lit detector
    assert 0.04 < found.share < 0.055 and 235.0 < found.inner_px < 250.0


@pytest.mark.parametrize("units", ["normalised", "pedestal", "offset below zero", "one hot pixel"])
def test_the_same_shadow_is_found_in_other_units_and_with_a_hot_pixel(units) -> None:
    data, valid, shadow = _frame(scale=1e-5 if units == "normalised" else 1.0)
    if units == "pedestal":  # measured from the floor: a constant pedestal cancels
        data = data + 1e4
    elif units == "offset below zero":
        data = data - 50.0
    elif units == "one hot pixel":  # does not stretch the scale the rings are sorted on
        data[10, -10] = 1e15
    found = edge_shadow(data, valid, *CENTRE)
    assert len(found.polygons) == 1 and _painted(found)[shadow].mean() > 0.995
    assert 0.04 < found.share < 0.055


def test_two_shaded_regions_report_the_one_previewed_first() -> None:
    """The numbers are those of the largest region, the one Preview shadow shows; masked, the next is reported."""
    data, valid, shadow = _frame()
    x, y = np.meshgrid(np.arange(SHAPE[1]) + 0.5, np.arange(SHAPE[0]) + 0.5)
    second = (x + (SHAPE[0] - y)) < 0.25 * SHAPE[0]  # a smaller shaded corner, bottom left (2.5 %)
    data = np.where(second, np.random.default_rng(9).poisson(0.3, SHAPE), data)
    found = edge_shadow(data, valid, *CENTRE)
    assert len(found.polygons) == 2
    larger, smaller = (shadow & valid).sum() / valid.size, second.sum() / valid.size
    assert 0.9 * larger < found.share <= larger  # its own share (the means end a few px inside its edge), no sum
    left = edge_shadow(data, valid & ~rasterize([MaskShape("polygon", found.polygons[0])], SHAPE), *CENTRE)
    assert len(left.polygons) == 1 and 0.85 * smaller < left.share <= smaller


@pytest.mark.parametrize("case", ["weak far field", "oriented", "patch inside", "masked", "not a number",
                                  "nothing valid", "tiny"])
def test_what_is_no_shadow_at_the_edge_is_not_reported(case) -> None:
    if case == "weak far field":  # 0.05 counts: the zeros of counting, not a shadow
        data, valid, _shadow = _frame(far=0.05, corner=None)
    elif case == "oriented":
        data, valid, _shadow = _frame(oriented=True, corner=None)
    elif case == "patch inside":
        data, valid, _shadow = _frame(corner=None, patch=True)
    elif case == "not a number":  # a band of NaN (no measurement) marked valid: not counted as dark
        data, valid, _shadow = _frame(corner=None)
        data[:, -60:] = np.nan
    elif case == "nothing valid":
        data, valid, _shadow = _frame(corner=None)
        valid = np.zeros_like(valid)
    else:  # once the person masks it, nothing is left to say; a frame too small for a ring of 40 pixels
        data, valid, shadow = _frame()
        valid = valid & ~shadow
        if case == "tiny":
            data, valid = data[:6, :6], np.ones((6, 6), bool)
    assert edge_shadow(data, valid, *CENTRE).polygons == ()


def _shadow_page(tmp_path, data, mode="transmission"):
    from tests.test_beam_stop import _stop_page

    return _stop_page(tmp_path, data, mode)


def _checked(page) -> None:
    from PyQt5.QtWidgets import QApplication

    assert page._shadow_runner is not None and page._shadow_runner.wait(30)
    QApplication.processEvents()


def test_an_unmasked_shadow_makes_the_mask_step_one_to_check_until_it_is_masked(tmp_path) -> None:
    """The Mask step once said ✓ while a shaded corner pulled I(q) down at high q; now it says where the shadow
    begins in q and offers it as a polygon to check. Nothing is masked until the person applies it."""
    from tests.test_giwaxs_workspace import _settle

    data, _valid, shadow = _frame()
    page = _shadow_page(tmp_path, data)
    try:
        _checked(page)
        assert page.step_rail.state("mask") == "warn"
        assert "Shadow at the edge?" in page.step_rail.detail("mask")
        label = page.mask_shadow_label
        assert not label.isHidden() and "is not masked: a shadow of the flight tube" in label.text()
        assert "beginning at q = " in label.text() and "Å⁻¹" in label.text()
        assert not page.view_model.state.corrections.mask_shapes  # only said
        label.linkActivated.emit("preview")
        _settle(page, lambda: page.mask_apply.isVisible())
        assert "Check the red area" in page.status_text()
        overlay = page.shape_layer._mask_image
        shown = int(np.asarray(overlay.image).sum())
        page.set_view(1)  # to see where it lies in q, and back: the preview stays and is drawn again
        page.set_view(0)
        assert page.mask_apply.isVisible() and overlay.isVisible() and int(np.asarray(overlay.image).sum()) == shown
        page.mask_apply.click()
        _settle(page, lambda: page.view_model.state.analysis.drawn_mask is not None)
        (edit,) = page.view_model.state.corrections.mask_shapes
        assert edit.origin == EDGE_SHADOW_TRACED and edit.mode == "exclude"
        assert page.view_model.state.analysis.drawn_mask[shadow].mean() > 0.995
        _checked(page)
        _settle(page, lambda: page.step_rail.state("mask") == "ok")
        assert label.isHidden() and "Shadow" not in page.step_rail.detail("mask")
    finally:
        page.tasks.wait(30)
        page.dispose()
        page.close()


def test_a_grazing_frame_is_not_checked_for_a_shadow(tmp_path) -> None:
    """Below the sample horizon a grazing-incidence frame is dark by nature: only transmission frames are checked."""
    data, _valid, _shadow = _frame()
    page = _shadow_page(tmp_path, data, mode="gisaxs")
    try:
        page._use_incidence(0.2)
        page.tasks.wait(30)
        assert page._shadow_key is None and page.mask_shadow_label.isHidden()
    finally:
        page.tasks.wait(30)
        page.dispose()
        page.close()
