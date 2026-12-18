"""The q of the I(χ) ring typed in Cuts is applied as it is typed: a click on the image afterwards (which takes no
focus) does not lose it; a ring not found yet starts with a half width an I(χ) can be taken over."""

from __future__ import annotations

from dataclasses import replace

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest

from tests.test_analyze_workspace import _app
from tests.test_giwaxs_workspace import page  # noqa: F401  (the fixture)


def _ring_row(page) -> int:  # noqa: F811
    return next(index for index in range(page.region_list.count())
                if page.region_list.item(index).data(Qt.UserRole) == "ring")


def test_a_typed_ring_q_is_applied_without_return(page) -> None:  # noqa: F811
    page._step_chosen("cuts")
    page.region_list.setCurrentRow(_ring_row(page))
    _app().processEvents()
    assert page.region_editor.currentWidget() is page.region_editor_pages["ring"]
    half = page.ring_q_half.value()
    edit = page.ring_q_center.lineEdit()
    page.ring_q_center.setFocus()
    edit.selectAll()
    QTest.keyClicks(edit, "0.5")  # neither Return nor another widget taking the focus
    _app().processEvents()
    low, high = page.view_model.state.giwaxs.chi_q_window
    assert (low, high) == pytest.approx((0.5 - half, 0.5 + half))


def test_a_ring_not_found_yet_starts_with_a_usable_width(page, monkeypatch) -> None:  # noqa: F811
    from src.gimap.features.analyze.presentation.bindings.regions import RING_HALF_START

    page._step_chosen("cuts")
    page.region_list.setCurrentRow(_ring_row(page))
    _app().processEvents()
    row = page._selected_row()
    monkeypatch.setattr(page, "_selected_row", lambda: replace(row, q_range=None))
    window = page.view_model.state.giwaxs.chi_q_window
    page._region_selected()
    assert page.ring_q_half.value() == pytest.approx(RING_HALF_START) and page.ring_q_center.value() == 0.0
    assert page.view_model.state.giwaxs.chi_q_window == window  # (showing the editor changes nothing)
