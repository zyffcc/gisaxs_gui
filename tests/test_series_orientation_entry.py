"""Series points to the orientation of the ring in every frame: on an I(q) or I(χ) map of GIWAXS frames,
“Orientation…” opens Batch Export with Fitting ▸ Orientation of the I(χ) ring chosen, or says to put the purple band on
a ring first."""

from __future__ import annotations

from tests.test_batch_export import batch_page  # noqa: F401  (the fixture)
from tests.test_giwaxs_workspace import _settle
from tests.test_series_map_display import _build


def _dialog_states(monkeypatch) -> list:
    from PyQt5.QtWidgets import QDialog

    from src.gimap.features.analyze.presentation.batch_dialog import BatchExportDialog

    seen = []
    monkeypatch.setattr(BatchExportDialog, "exec_", lambda dialog: seen.append(
        (dialog.fit_orientation_radio.isChecked(), dialog.fit_orientation_radio.isEnabled())) or QDialog.Rejected)
    return seen


def test_a_giwaxs_map_opens_batch_export_with_the_orientation_chosen(batch_page, monkeypatch) -> None:  # noqa: F811
    page = batch_page
    _build(page, 3)
    assert page._series_key == "radial" and page.series_orientation_button.isVisible()
    page.series_curve_combo.setCurrentIndex(page.series_curve_combo.findData("azimuthal"))
    page.series_build_button.click()  # (another curve: Build Map stacks it)
    _settle(page, lambda: page._series_key == "azimuthal" and page._series_map is not None and not page.batch_running())
    assert page.series_orientation_button.isVisible()
    seen = _dialog_states(monkeypatch)
    page.series_orientation_button.click()
    assert seen == [(True, True)]
    page.batch_export_dialog()  # Batch Export… itself keeps the choice of the last batch
    assert seen[-1] == (False, True)
    page.clear_files()  # no frames: no button until the next map of GIWAXS frames
    assert page.series_orientation_button.isHidden()


def test_without_a_ring_in_the_band_it_says_what_to_do_first(batch_page, monkeypatch) -> None:  # noqa: F811
    from src.gimap.features.analyze.presentation.batch_dialog import ORIENTATION_FIRST
    from src.gimap.features.analyze.presentation.bindings import batch_export

    page = batch_page
    seen, said = _dialog_states(monkeypatch), []
    monkeypatch.setattr(batch_export, "batch_orientation_setup", lambda *_args: None)
    monkeypatch.setattr(page, "_status", lambda text, level="info": said.append((str(text), level)))
    page.orientation_batch_dialog()
    assert seen == [] and said == [(ORIENTATION_FIRST, "warning")]
