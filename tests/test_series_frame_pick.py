"""A frame of a Series map picked by its number: the number after “Map frame” is a box to type in or step through (on a
long map a row is a few pixels high), and Pin says what it did."""

from __future__ import annotations

from tests.test_batch_export import batch_page  # noqa: F401  (the fixture)
from tests.test_series_map_display import _build


def test_the_box_shows_frame_numbers_and_takes_the_nearest_row_of_a_number_typed() -> None:
    from PyQt5.QtGui import QValidator

    from src.gimap.features.analyze.presentation.views.series_widgets import FrameSpin
    from tests.test_analyze_workspace import _app

    _app()
    spin = FrameSpin()
    spin.set_numbers([1, 6, 11, 16])  # (a Sum 5: each row a group of five frames)
    assert spin.maximum() == 3 and spin.textFromValue(2) == "11"
    assert [spin.valueFromText(text) for text in ("11", "12", "9", "1", "40")] == [2, 2, 2, 0, 3]
    assert spin.valueFromText("8") == 1  # (between two rows: the nearer, the earlier on a tie at 8.5)
    assert spin.validate("12", 2)[0] == QValidator.Acceptable and spin.validate("x", 1)[0] == QValidator.Invalid
    spin.setValue(1)
    spin.stepBy(1)  # the arrows step to the next row, whatever the frames between
    assert spin.text() == "11"
    spin.set_numbers([231, 232, 233, 234])  # a map built again with as many rows, the same row picked
    assert spin.value() == 2 and spin.text() == "233"
    spin.deleteLater()


def test_a_number_typed_picks_its_row_and_pin_says_what_it_did(batch_page, monkeypatch) -> None:  # noqa: F811
    from src.gimap.features.analyze.presentation.bindings.series_pins import PINNED, UNPINNED

    page = batch_page
    said = []
    monkeypatch.setattr(page, "_status", lambda text, *kind: said.append(str(text)))
    _build(page, 3)
    spin = page.series_frame_spin
    assert spin.isVisibleTo(page) and spin.maximum() == 2
    spin.setValue(2)  # (typed and Enter, or the arrows: the value changes)
    assert page._series_row == 2 and page.series_selection_text().startswith("Map frame 3 · Image frame")
    assert page.series_profile_plot.title_label.text().startswith("Frame 3")
    page._series_pick_row(0.5, by_hand=True)  # a click on the map moves the box too
    assert spin.text() == "1"

    page.series_pin_button.click()
    assert said[-1] == PINNED.format(n=1)  # its curve alone until another frame is picked: said
    page.series_pin_button.click()
    assert said[-1] == UNPINNED.format(n=1)
