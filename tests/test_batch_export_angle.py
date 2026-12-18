"""Batch Export does not compute a series at an αi that fell back to 0°: it says so, gives the αi field the focus and
opens once the angle is given (a person who exported 40 GISAXS frames from the Start page saw no αi in the dialog)."""

from pathlib import Path

import pytest
from PyQt5.QtWidgets import QDialog

from src.gimap.features.analyze.presentation.batch_dialog import BatchExportDialog
from tests.test_analyze_workspace import _context, _done, _page

FRAME = Path(__file__).parent / "data/external/gisaxs_galaxi/galaxi_data.tif"
pytestmark = pytest.mark.skipif(not FRAME.is_file(), reason="public GALAXI frame not present")


@pytest.fixture
def preview(monkeypatch):
    """A GISAXS frame without αi on screen (a 0° preview); ``opened`` collects the Batch Export dialogs shown."""
    page = _page(_context())
    opened = []
    monkeypatch.setattr(BatchExportDialog, "exec_", lambda dialog: opened.append(dialog) or QDialog.Rejected)
    page.show()
    page.add_paths([str(FRAME)])
    _done(page)
    assert page.view_model.state.analysis.incidence_preview
    try:
        yield page, opened
    finally:
        page.dispose()
        page.close()


def test_batch_export_waits_for_the_angle_and_opens_once_it_is_given(preview):
    page, opened = preview
    page.batch_export_dialog()
    assert not opened
    assert page.status_text().startswith("αi is not known: Batch Export would compute every frame at 0°")
    page._use_incidence(0.463)  # αi typed and Enter
    _done(page)
    _done(page)
    assert len(opened) == 1 and page._batch_after_angle is None
    page._use_incidence(0.3)  # the wait is over: another angle opens nothing
    _done(page)
    _done(page)
    assert len(opened) == 1


def test_the_wait_ends_with_the_next_frame_shown_without_an_angle(preview):
    page, opened = preview
    page.batch_export_dialog(for_fitting=True)  # Send Series to Fitting waits the same way
    assert not opened and page._batch_after_angle == (True, None, None)  # (for fitting, then, every frame)
    page.repeat_analysis()
    _done(page)
    _done(page)
    assert not opened and page._batch_after_angle is None
    page._use_incidence(0.463)
    _done(page)
    _done(page)
    assert not opened
