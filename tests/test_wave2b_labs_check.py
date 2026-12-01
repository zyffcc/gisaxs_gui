"""Wave 2b Labs check: a folder dropped on a Trainset panel stays there (the page answers on its status line), and
Undo of Reset keeps a step's template."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import QMimeData, QPoint, Qt, QUrl
from PyQt5.QtGui import QDragEnterEvent, QDropEvent
from PyQt5.QtWidgets import QApplication, QWidget

from src.gimap.app.presentation.components import visible_toasts
from tests.test_labs_trainset import _trainset


def _drop(widget: QWidget, path: Path) -> bool:
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path))])
    enter = QDragEnterEvent(QPoint(10, 10), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    QApplication.sendEvent(widget, enter)
    accepted = enter.isAccepted()
    QApplication.sendEvent(widget, QDropEvent(QPoint(10, 10), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))
    return accepted


def test_a_folder_dropped_on_the_design_preview_is_answered_and_keeps_the_reference(tmp_path):
    window, binding, page = _trainset(tmp_path)
    said = []
    binding.status_updated.connect(said.append)
    try:
        reference = page.reference_path.text()
        assert _drop(page.trainset_design_preview_panel, tmp_path)
        assert page.reference_path.text() == reference
        assert said[-1] == "Drop one detector image file to use it as the reference"
    finally:
        window.close()


def test_undo_of_reset_restores_a_step_as_its_template(tmp_path):
    window, binding, page = _trainset(tmp_path)
    try:
        page.set_step_state(4, "Job {job}", job=4711)
        binding._reset_clicked()
        assert page.step_entries()[4] == ("Not started", {})
        toast = visible_toasts(page)[-1]
        toast.action_button.click()  # Undo
        # The template comes back with its value, so it is shown in the language of the moment.
        assert page.step_entries()[4] == ("Job {job}", {"job": 4711})
        assert page.step_list.detail("monitor") == "Job 4711"
    finally:
        window.close()
