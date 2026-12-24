"""Fit Peaks in a Window from the Curves tab, on a synthetic ring frame: peaks found in the window, a click adds one,
the fit fills the table, a halo gives Xc or says why not, the table is saved with its record, the setup goes to
Batch Export, and the dialog follows the frame shown."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile
from tests.test_analyze_workspace import _app, _context
from tests.test_assistant_calibration import CENTER, DISTANCE_M, PIXEL, SHAPE, WAVELENGTH
from tests.test_normalisation import _save_edf
from tests.test_series_map import _ring_frame


@pytest.fixture
def page(tmp_path: Path):
    from src.gimap.features.analyze.bootstrap import create_analyze_view_model
    from src.gimap.features.analyze.presentation.page import AnalyzePage
    from src.gimap.integrations.state import InMemoryInstrumentProfileRepository

    _app()
    paths = [_save_edf(tmp_path / f"film_{index:05d}.edf", _ring_frame(200.0 + 50.0 * index, seed=index).astype(np.int32),
                       {"count_time": "1"}) for index in range(2)]
    profile = InstrumentProfile("synthetic", DetectorGeometry(PIXEL, PIXEL, DISTANCE_M, CENTER[0], CENTER[1],
                                                              WAVELENGTH, 0.2), None, SHAPE)
    page = AnalyzePage(create_analyze_view_model(_context(InMemoryInstrumentProfileRepository([profile]))))
    page.resize(1400, 900)
    page.show()
    page.set_mode_choice("giwaxs")
    page.add_paths([str(path) for path in paths])
    page.tasks.wait(60)
    _app().processEvents()
    yield page
    dialog = getattr(page, "_peak_window_dialog", None)
    if dialog is not None:
        dialog.close()
    page.dispose()
    time.sleep(0.05)


def _fit(page, dialog) -> None:
    dialog.fit()
    page.tasks.wait(60)
    _app().processEvents()


def _ring_window(dialog) -> tuple[float, float]:
    curve = dialog._curve()
    good = np.isfinite(curve.intensity) & (curve.q > 0.2 * np.nanmax(curve.q))
    top = float(curve.q[good][np.argmax(curve.intensity[good])])
    return top - 0.15, top + 0.15


def test_peaks_in_a_window_from_the_curves_tab(page, tmp_path: Path, monkeypatch) -> None:
    from PyQt5.QtWidgets import QFileDialog

    assert not page.fit_peaks_button.isHidden()
    page.fit_peaks_button.click()
    dialog = page._peak_window_dialog
    assert dialog is not None and dialog.isVisible() and dialog.curve_combo.count() >= 1
    low, high = _ring_window(dialog)
    dialog.low_spin.setValue(low)
    dialog.high_spin.setValue(high)
    dialog.find_peaks()
    assert len(dialog._seeds) >= 1 and all(low < seed < high for seed in dialog._seeds)
    assert "peak" in dialog.peaks_label.text() and len(dialog._lines) == len(dialog._seeds)
    dialog.set_seeds(dialog._seeds[:1])
    dialog._clicked(low - 0.5, 0.0)  # outside the window: said, not added
    assert len(dialog._seeds) == 1 and "inside the window" in dialog.feedback.text()
    dialog._clicked(dialog._seeds[0], 0.0)  # on a starting peak there already: said, not added
    assert len(dialog._seeds) == 1 and "already at" in dialog.feedback.text()

    _fit(page, dialog)
    assert dialog._result is not None and dialog._result.ok, dialog.feedback.text()
    assert dialog.peak_table.rowCount() == 1 and dialog.peak_table.item(0, 1).text() != "—"
    assert dialog.peak_table.item(0, 5).text().startswith("≥")  # no instrument width: a lower bound
    assert "%" not in dialog.peak_table.item(0, 4).text() and not dialog.peak_table.item(0, 4).font().bold()  # one peak
    assert "No halo" in dialog.crystallinity_label.text()
    assert dialog.save_button.isEnabled() and dialog.batch_button.isEnabled()

    target = tmp_path / "out" / "film_peaks.csv"
    target.parent.mkdir()
    offered = []
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *args, **_kw: offered.append(args[2]) or (str(target), ""))
    dialog.save_table()
    assert Path(offered[0]).parent == page.export_target()  # (gimap_analysis/, where the other exports start)
    text = target.read_text(encoding="utf-8")
    assert "# source: film_00000.edf" in text and "q (1/A)" in text and "every L is a lower bound" in text
    assert "area (% of largest)" in text and "# area: the integral of a peak over q, in the curve's intensity" in text
    assert "intensity × Å⁻¹" in dialog.peak_table.horizontalHeaderItem(4).toolTip()
    record = json.loads(target.with_suffix(".json").read_text(encoding="utf-8"))
    assert record["setup"]["window_q_A^-1"] == pytest.approx([low, high], abs=1e-4) and record["peaks"]
    # the table names the calibration, αi and frame its q, d and L rest on, also without the JSON beside it
    lines = text.splitlines()
    inputs = [line for line in lines if line.startswith("# input: film_00000.edf sha256 ")]
    geometry = [line for line in lines if line.startswith("# geometry: distance ")]
    assert inputs and geometry and lines.index(inputs[0]) < lines.index(geometry[0]) < lines.index(
        next(line for line in lines if line.startswith("# model:")))
    assert "alpha_i 0.2 deg" in geometry[0]
    frame = record["frame_record"]
    assert frame["input_sha256"][0]["file"] == "film_00000.edf" and frame["geometry"]["incidence_deg"] == 0.2
    assert [curve["key"] for curve in frame["curves"]] == [record["setup"]["curve"]]  # only the curve fitted
    if record.get("cut"):
        assert any(line.startswith("# cut: ") for line in lines)

    dialog.halo_combo.setCurrentIndex(dialog.halo_combo.findData("gaussian"))
    assert dialog._result is None and not dialog.save_button.isEnabled()  # another setup: the fit shown is gone
    dialog.halo_width_spin.setValue(0.05)
    _fit(page, dialog)
    assert dialog._result is not None and dialog._result.fit.halo is not None
    assert "Xc" in dialog.crystallinity_label.text()

    dialog.use_in_batch()
    setup = page.view_model.peak_window_setup
    assert setup is not None and setup.halo == "gaussian"
    assert setup.window == pytest.approx((low, high), abs=1e-4)

    page.select_file(1) if hasattr(page, "select_file") else page.file_list.setCurrentRow(1)
    page.tasks.wait(60)
    _app().processEvents()
    assert dialog._result is None and dialog._window() == pytest.approx((low, high), abs=1e-4)
    assert "frame changed" in dialog.feedback.text()


def test_the_dialog_speaks_chinese(page) -> None:
    from src.gimap.app.presentation.i18n import apply_language

    dialog = page.peak_window_dialog()
    try:
        apply_language("zh", [dialog])
        dialog._language()
        assert dialog.windowTitle() != "Fit Peaks in a Window"
        assert dialog.fit_button.text() != "Fit" and dialog.find_button.text() != "Find Peaks"
        dialog.set_seeds([])
        assert dialog.peaks_label.text() != "No peaks yet: Find Peaks, or click the plot."
    finally:
        apply_language("en", [dialog])


def test_the_footprint_given_says_how_much_is_lit_before_the_fit(page) -> None:
    """A beam height typed in µm as mm shows at once: 26 mm at αi = 0.2° lights metres of sample."""
    dialog = page.peak_window_dialog()
    assert dialog.footprint_label.isHidden()
    dialog.beam_height_spin.setValue(0.026)
    assert not dialog.footprint_label.isHidden() and "7.45 mm" in dialog.footprint_label.text()
    assert "beam height / sin αi" in dialog.footprint_label.text()
    dialog.sample_length_spin.setValue(5.0)
    assert "5 mm" in dialog.footprint_label.text() and "the beam is longer" in dialog.footprint_label.text()
    dialog.beam_height_spin.setValue(0.0)
    dialog.sample_length_spin.setValue(0.0)
    assert dialog.footprint_label.isHidden()


def test_a_transmission_curve_greys_out_the_footprint_and_says_why(page) -> None:
    from src.gimap.features.analyze.application.peak_window import WindowCurve
    from src.gimap.features.analyze.presentation.peak_window_dialog import NO_FOOTPRINT_IN_TRANSMISSION

    q = np.linspace(0.5, 1.5, 400)
    intensity = 100.0 + 1e3 * np.exp(-0.5 * ((q - 1.0) / 0.01) ** 2)
    dialog = page.peak_window_dialog()
    own = dialog.beam_height_spin.toolTip()
    dialog.load([WindowCurve("radial", "I(q)", q, intensity, np.sqrt(intensity), "powder.tif", 1.0, 200.0, 0.2)])
    for spin in (dialog.beam_height_spin, dialog.sample_length_spin):
        assert not spin.isEnabled() and spin.toolTip().startswith(NO_FOOTPRINT_IN_TRANSMISSION)
    dialog.load([WindowCurve("radial", "I(q)", q, intensity, np.sqrt(intensity), "film.tif", 1.0, 200.0, 0.2,
                             grazing=True)])
    assert dialog.beam_height_spin.isEnabled() and dialog.beam_height_spin.toolTip() == own


def test_a_cut_along_qy_has_no_halo_no_footprint_and_a_lateral_size(page) -> None:
    from src.gimap.features.analyze.application.peak_window import WindowCurve
    from tests.test_mesophase import _qy_cut

    qy, intensity, sigma = _qy_cut()
    dialog = page.peak_window_dialog()
    dialog.load([WindowCurve("horizontal", "Horizontal cut I(qy)", qy, intensity, sigma, "film.tif", lateral=True)])
    assert dialog._window()[0] > 0  # the side qy > 0
    assert not dialog.halo_combo.isEnabled() and dialog.halo_combo.currentData() == "none"
    assert not dialog.beam_height_spin.isEnabled() and not dialog.sample_length_spin.isEnabled()
    assert dialog.peak_table.horizontalHeaderItem(5).text() == "L∥ (nm)"
    dialog.set_seeds([0.0314, 0.0314 * 3 ** 0.5, 0.0628])
    _fit(page, dialog)
    assert dialog._result is not None and dialog._result.ok, dialog.feedback.text()
    assert dialog.crystallinity_label.isHidden()
    assert "hexagonally packed cylinders" in dialog.details_label.text()
    assert "in-plane spacings only" in dialog.details_label.text()
    assert "none includes the calibration" in dialog.details_label.text()  # what the ± leave out
    size = dialog.peak_table.item(0, 5)
    assert size.text().startswith("≥") and size.toolTip().startswith("≥: a lower bound")


def test_find_peaks_keeps_the_peaks_you_added_and_the_dialog_reopens_as_you_left_it(page) -> None:
    dialog = page.peak_window_dialog()
    low, high = _ring_window(dialog)
    dialog._set_window(low, high)
    dialog._window_typed()
    dialog.find_peaks()
    found = list(dialog._seeds)
    added = low + 0.1 * (high - low)
    assert all(abs(added - seed) > 0.01 for seed in found)
    dialog._clicked(added, 0.0)
    dialog.find_peaks()  # a new search keeps the peak you put
    assert any(abs(seed - added) < 1e-9 for seed in dialog._seeds) and len(dialog._seeds) == len(found) + 1
    seeds, dialog_window = list(dialog._seeds), dialog._window()
    dialog.close()
    _app().processEvents()
    reopened = page.peak_window_dialog()
    assert reopened is not dialog
    assert reopened._window() == pytest.approx(dialog_window, abs=1e-9) and reopened._seeds == pytest.approx(seeds)
    reopened.clear_peaks()
    reopened.find_peaks()  # cleared: the added peak is gone too
    assert reopened._seeds == pytest.approx(found)


def test_the_share_of_a_peak_is_said_and_a_weak_one_is_not_rounded_to_nothing() -> None:
    from src.gimap.features.analyze.presentation.peak_window_dialog import _share_text

    assert _share_text(100.0) == " (100 %)" and _share_text(34.4) == " (34 %)"
    assert _share_text(0.3) == " (<1 %)" and _share_text(None) == ""


def test_return_in_a_window_edge_does_not_find_peaks_again(page) -> None:
    from PyQt5.QtWidgets import QPushButton

    page.fit_peaks_button.click()
    dialog = page._peak_window_dialog
    assert not any(button.isDefault() or button.autoDefault() for button in dialog.findChildren(QPushButton))


def test_a_length_or_width_typed_by_mistake_is_cleared_by_deleting_it(page) -> None:
    """Sample length, Beam height and Instrument FWHM may be left out: deleting the number gives “not given” again
    (a plain spin box would put the number back)."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest

    page.fit_peaks_button.click()
    dialog = page._peak_window_dialog
    for spin, text in ((dialog.sample_length_spin, "not given"), (dialog.beam_height_spin, "not given"),
                       (dialog.instrument_spin, "not known")):
        spin.setValue(spin.singleStep() * 5)
        spin.setFocus()
        spin.selectAll()
        QTest.keyClick(spin.lineEdit(), Qt.Key_Delete)
        QTest.keyClick(spin.lineEdit(), Qt.Key_Return)
        assert spin.value() == spin.minimum() and spin.text() == text
        QTest.keyClicks(spin.lineEdit(), "0.5")  # (a number typed into “not given” is taken)
        QTest.keyClick(spin.lineEdit(), Qt.Key_Return)
        assert spin.value() == 0.5


def test_the_plot_zooms_to_the_window_and_remove_peak_takes_the_selected_or_the_last_one(page) -> None:
    """The window typed fills the plot (a tenth of it either side); Remove Peak removes the peak selected in the
    table, else the one added last (right-click on its line was the only way)."""
    dialog = page.peak_window_dialog()
    low, high = _ring_window(dialog)
    dialog._set_window(low, high)
    dialog._window_typed()
    shown = dialog.fit_plot.plot.getViewBox().viewRange()[0]
    low, high = dialog._window()  # (as the fields round it)
    pad = 0.1 * (high - low)
    assert shown == pytest.approx([low - pad, high + pad], abs=1e-6)
    dialog.find_peaks()
    found = list(dialog._seeds)
    added = low + 0.1 * (high - low)
    dialog._clicked(added, 0.0)
    dialog.remove_peak_button.click()  # nothing selected: the one added last goes
    assert dialog._seeds == pytest.approx(found)
    _fit(page, dialog)
    assert dialog.peak_table.rowCount() == len(found) >= 1
    dialog.peak_table.selectRow(0)
    dialog.remove_peak_button.click()
    assert dialog._seeds == pytest.approx(found[1:])


def test_find_peaks_on_a_tall_halo_asks_for_the_halo_and_then_leaves_its_top_to_it(page, monkeypatch) -> None:
    from src.gimap.features.analyze.application.peak_window import WindowCurve
    from src.gimap.features.analyze.presentation.peak_window_dialog import BROAD_FOUND, HALO_CHOSEN, HALO_ONLY

    q = np.linspace(0.5, 2.0, 300)
    model = 100.0 + 1000.0 * np.exp(-4 * np.log(2) * ((q - 1.1) / 0.6) ** 2)
    intensity = np.random.default_rng(3).poisson(model).astype(float)
    dialog = page.peak_window_dialog()
    monkeypatch.setattr(dialog, "_curve", lambda: WindowCurve("radial", "I(q)", q, intensity, np.sqrt(model), "x"))
    monkeypatch.setattr(dialog, "_window", lambda: (0.5, 2.0))
    dialog.halo_combo.setCurrentIndex(dialog.halo_combo.findData("none"))
    dialog.find_peaks()
    assert dialog._feedback[0] == BROAD_FOUND and dialog._seeds  # the top is a starting peak, and the person is told
    dialog.clear_peaks()
    dialog.halo_combo.setCurrentIndex(dialog.halo_combo.findData("gaussian"))
    assert dialog._feedback[0] == HALO_CHOSEN  # (the advice to choose the halo is not left standing)
    dialog.find_peaks()
    assert dialog._feedback[0] == HALO_ONLY and not dialog._seeds


def test_a_peak_added_where_there_is_none_shows_where_it_ended_without_digits_it_does_not_have(page) -> None:
    """Its area goes to 0 and the fit's covariance with it: no ± of 13 digits, no width of a peak that is not there;
    its position is not determined, said first, with where the fit ended."""
    from src.gimap.features.analyze.domain.peak_window import NOT_SIGNIFICANT

    dialog = page.peak_window_dialog()
    low, high = _ring_window(dialog)
    dialog._set_window(low, high)
    dialog._window_typed()
    dialog.find_peaks()
    dialog._clicked(low + 0.08 * (high - low), 0.0)  # on the flat background
    _fit(page, dialog)
    rows = [row for row in range(dialog.peak_table.rowCount())
            if NOT_SIGNIFICANT in dialog.peak_table.item(row, 7).toolTip() + dialog.peak_table.item(row, 7).text()]
    assert rows, [dialog.peak_table.item(row, 7).text() for row in range(dialog.peak_table.rowCount())]
    q, d, fwhm = (dialog.peak_table.item(rows[0], column).text() for column in (1, 2, 3))
    assert d == fwhm == "—"
    for start in ("not determined (window edge ", "not determined (no significant peak; the fit ended at "):
        q = q.removeprefix(start) if q.startswith(start) else q
    assert q.endswith(")") and "(" not in q
    q = q.removesuffix(")")
    assert len(q.replace("0.", "").replace(".", "").lstrip("0")) <= 4  # four significant digits
