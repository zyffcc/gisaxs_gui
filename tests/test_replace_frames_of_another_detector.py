"""Opening another sample's frames: what the replace question keeps, and what cannot be kept.

- the masks, flat field and dark frame in use are named among the settings Replace keeps (they belong to the
  detector, so they stay for frames of the same size);
- frames of another size replace the listed ones: those references are taken out and said, instead of every frame
  failing with "the mask is 619×487; the frame is 2048×2048";
- the sample's angles the question lists (the αi typed, ψ, the film's critical angle) stay with Replace and go with
  Replace and reset;
- the αi field: typing 0 or deleting the value means no angle is given (as Back to Profile αi), never "0° set by
  you" stated in the Methods text.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.gimap.features.analyze.presentation.bindings import frame_import
from tests.test_analyze_workspace import _context, _done, _page
from tests.test_assistant_calibration import SHAPE, save_tiff
from tests.test_review_analyze_run_and_clear import _frames, _profiles


def _mask(folder: Path) -> Path:
    mask = np.zeros(SHAPE, dtype=np.uint8)
    mask[:5] = 1
    return save_tiff(folder / "beamstop_mask.tif", mask)


def test_frames_of_another_size_do_not_keep_the_mask_of_the_detector_before(tmp_path, monkeypatch):
    first = _frames(tmp_path, 1)[0]
    (tmp_path / "other").mkdir()
    other = save_tiff(tmp_path / "other" / "film_0.tif",
                      np.random.default_rng(1).poisson(20, (300, 280)).astype(np.float32))
    toasts = []
    monkeypatch.setattr(frame_import, "show_toast", lambda _window, text, **_kw: toasts.append(text))
    page = _page(_context(_profiles()))
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths([str(first)])
        _done(page)
        assert page.load_masks(_mask(tmp_path))
        _done(page)
        kept = page._sample_choices()
        assert "Masks: beamstop_mask.tif" in kept and "they stay, unless the frames opened are of another size" in kept
        monkeypatch.setattr(type(page), "ask_replace_or_add", lambda self, paths: "replace")
        page.import_paths([str(other)])
        _done(page)
        _done(page)
        state = page.view_model.state
        assert state.corrections.mask_path is None and not state.corrections.mask_shapes
        assert state.analysis is not None and page._failed is None  # analysed, not "the mask is 400×400"
        assert any("those before 400×400: another detector" in text and "beamstop_mask.tif" in text for text in toasts)
    finally:
        page.tasks.wait(30)
        page.dispose()
        page.close()


def test_frames_of_the_same_size_keep_the_mask(tmp_path, monkeypatch):
    first, second = _frames(tmp_path, 2)
    page = _page(_context(_profiles()))
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths([str(first)])
        _done(page)
        assert page.load_masks(_mask(tmp_path))
        _done(page)
        monkeypatch.setattr(type(page), "ask_replace_or_add", lambda self, paths: "replace")
        page.import_paths([str(second)])
        _done(page)
        _done(page)
        assert page.view_model.state.corrections.mask_path is not None
    finally:
        page.tasks.wait(30)
        page.dispose()
        page.close()


def test_zero_or_a_deleted_incidence_angle_means_none_is_given(tmp_path):
    first = _frames(tmp_path, 1)[0]
    page = _page(_context(_profiles()))
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths([str(first)])
        _done(page)
        field = page.incidence_spin
        field.setValue(0.5)
        _done(page)
        assert page.view_model.state.incidence_deg == 0.5
        field.setValue(0.0)  # typed 0
        _done(page)
        assert page.view_model.state.incidence_deg is None and not page.view_model.state.incidence_locked
        field.setValue(0.4)
        _done(page)
        line = field.lineEdit()
        line.selectAll()
        line.del_()
        assert field.hasAcceptableInput()  # a deleted value is accepted: no angle given
        field.interpretText()
        _done(page)
        assert page.view_model.state.incidence_deg is None
        from PyQt5.QtCore import Qt
        from PyQt5.QtTest import QTest

        line.selectAll()
        QTest.keyClicks(line, "0")  # the first key of 0.4 is not yet a value: nothing is reset or set
        _done(page)
        assert page.view_model.state.incidence_deg is None and line.text() == "αi 0 °"
        QTest.keyClicks(line, ".4")
        QTest.keyClick(line, Qt.Key_Return)
        _done(page)
        assert page.view_model.state.incidence_deg == pytest.approx(0.4)
        assert field.valueFromText("αi 0.3°") == pytest.approx(0.3)  # the space before the unit deleted: still read
    finally:
        page.tasks.wait(30)
        page.dispose()
        page.close()


def test_the_pole_figure_of_the_frames_before_is_not_shown_for_the_next_sample(tmp_path, monkeypatch):
    first, second = _frames(tmp_path, 2)
    page = _page(_context(_profiles()))
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths([str(first)])
        _done(page)
        panel = page.open_indexing()
        page.indexing.last_pole = panel._displayed_pole = object()  # a pole figure of this sample
        panel.pole_plot.set_title("Pole figure, q = 0.980–1.020 Å⁻¹")
        panel._cells = [{"phase": "A", "seeds": [], "reason": "", "ok": False}]  # a refined cell of this sample
        panel.cell_phase_combo.addItem("A")
        monkeypatch.setattr(type(page), "ask_replace_or_add", lambda self, paths: "replace")
        page.import_paths([str(second)])
        _done(page)
        _done(page)
        assert page.indexing.last_pole is None and panel._displayed_pole is None
        assert panel._cells == [] and panel.cell_phase_combo.count() == 0
        panel.close()
    finally:
        page.tasks.wait(30)
        page.dispose()
        page.close()


def test_replace_and_reset_forgets_the_fit_peaks_window_that_replace_names_and_keeps(tmp_path, monkeypatch):
    """The window and halo of Fit Peaks in a Window are the sample's: Replace names the one the next frame starts
    from among what it keeps, and Replace and reset forgets it (the walkthrough's next sample opened Fit Peaks on
    the window and halo of the sample before)."""
    from src.gimap.features.analyze.application.peak_window import WindowSetup

    first, second, third = _frames(tmp_path, 3)
    page = _page(_context(_profiles()))
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths([str(first)])
        _done(page)
        page._peak_window_last = WindowSetup((1.0, 1.2), (1.1,), halo="gaussian", curve="radial")
        kept = page._sample_choices()
        assert "Fit Peaks window: " in kept and "forgets the Fit Peaks window" in kept
        monkeypatch.setattr(type(page), "ask_replace_or_add", lambda self, paths: "replace")
        page.import_paths([str(second)])
        _done(page)
        assert page._peak_window_last is not None  # Replace keeps it
        monkeypatch.setattr(type(page), "ask_replace_or_add", lambda self, paths: "reset")
        page.import_paths([str(third)])
        _done(page)
        assert page._peak_window_last is None and page.view_model.peak_window_setup is None
        assert "Fit Peaks window" not in page._sample_choices()
    finally:
        page.tasks.wait(30)
        page.dispose()
        page.close()


@pytest.mark.parametrize("answer", ["replace", "reset"])
def test_replace_keeps_the_angles_it_names_and_replace_and_reset_forgets_them(tmp_path, monkeypatch, answer):
    first, second = _frames(tmp_path, 2)
    from src.gimap.features.analyze.presentation import page as page_module

    toasts = []
    monkeypatch.setattr(page_module, "show_toast", lambda _window, text, **_kw: toasts.append(text))
    page = _page(_context(_profiles()))
    try:
        page.set_mode_choice("gisaxs")
        page.add_paths([str(first)])
        _done(page)
        page.incidence_spin.setValue(0.463)
        page.commit_pending_incidence()
        page.view_model.set_sample_roll(0.4)
        page.view_model.state.yoneda_critical_deg = 0.21
        _done(page)
        kept = page._sample_choices()
        assert "Incidence override: 0.463°" in kept and "ψ 0.4°" in kept and "0.21°" in kept
        monkeypatch.setattr(type(page), "ask_replace_or_add", lambda self, paths: answer)
        page.import_paths([str(second)])
        _done(page)
        state = page.view_model.state
        assert [path.name for path in state.files] == [second.name]
        if answer == "replace":  # as the question said
            assert state.incidence_deg == pytest.approx(0.463) and page.incidence_spin.value() == pytest.approx(0.463)
            assert state.sample_roll_deg == pytest.approx(0.4) and state.yoneda_critical_deg == pytest.approx(0.21)
            assert state.analysis.geometry.incidence_deg == pytest.approx(0.463)
            assert not any("cleared with the data" in text for text in toasts)
        else:
            assert state.incidence_deg is None and state.sample_roll_deg is None and state.yoneda_critical_deg is None
    finally:
        page.view_model.set_incidence(None)
        page.tasks.wait(30)
        page.dispose()
        page.close()
