"""Preview exactly what will be saved in a standalone, limited peak table."""
import os
from pathlib import Path

from PyQt5.QtWidgets import QDialog, QDialogButtonBox, QFileDialog, QPlainTextEdit, QPushButton, QVBoxLayout

from src.gimap.app.presentation.i18n import tr, trf

from ..application.peak_export import geometry_checks, peak_copy_csv, reported_incidence
from .guided_inputs import angle_note
from .guided_text import EXPORT_FOLDER, label, saved_toast


def copy_button(parent, action):
    button = QPushButton(tr("Preview peak CSV without paths…"), parent)
    button.setObjectName("guidedCopyPeaks")
    button.clicked.connect(action)
    return button


def peak_actions(panel, header):
    save = QPushButton(tr("Save Peak Table…"), panel)
    save.setObjectName("guidedSavePeaks")
    save.setToolTip(tr("Save every fitted peak, its uncertainty and phase assignment as CSV."))
    save.clicked.connect(panel.savePeaksRequested)
    header.addWidget(save)
    panel.layout_.addLayout(header)
    panel.layout_.addWidget(label(tr("The regular peak CSV also includes input paths."), panel, role="muted"))
    panel.layout_.addWidget(copy_button(panel, panel.copyPeaksRequested))


def _write_copy(target, content):
    """Clean up a short write only if the file is still the one created by this invocation."""
    stream = target.open("x", encoding="utf-8", newline="")
    created = None
    try:
        with stream:
            created = os.fstat(stream.fileno())
            stream.write(content)
    except OSError:
        if created is not None and target.exists() and os.path.samestat(created, target.lstat()):
            target.unlink()
        raise


def _current(guided, report):
    guided._review_inputs()
    return (report is guided.report and bool(report and report.get("ok") and report.get("peaks"))
            and not guided._expired and not guided._busy() and guided._for_this_frame())


class PeakCopyDialog(QDialog):
    def __init__(self, guided, folder, parent=None):
        super().__init__(parent or guided.controls.window())
        self.guided, self.report = guided, guided.report
        self.setWindowTitle(tr("Peak CSV without paths"))
        self.resize(690, 480)
        layout = QVBoxLayout(self)
        layout.addWidget(label(tr("Only this CSV will be saved. No paths, file names, notes, phase names or report. "
                                  "The pattern may still identify your sample. Check the preview before sharing."), self))
        wavelength, distance = geometry_checks(self.report)
        incidence = reported_incidence(self.report)["header_incidence_status"]
        for status, name in ((wavelength, tr("Wavelength")), (distance, tr("Detector distance")),
                             (incidence, tr("Incidence angle"))):
            if status == "conflict":
                layout.addWidget(label(trf("{name} conflicts with the file header. Verify before comparing q or d.",
                                           name=name), self, role="warning"))
            elif status == "unverified":
                layout.addWidget(label(trf("{name} could not be checked against the file header.", name=name),
                                       self, role="muted"))
        review = angle_note(self.report)  # an angle kept against the frame is flagged for whoever reads the peaks
        if review and incidence != "conflict":
            layout.addWidget(label(tr("Check the incidence angle before using these peaks."), self, role="warning"))
        if (self.report.get("peak_search") or {}).get("truncated"):
            layout.addWidget(label(tr("The peak search reached its limit. Other peaks may be missing."), self,
                                   role="warning"))
        self.content = peak_copy_csv(self.report, review_angle=review)
        self.preview = QPlainTextEdit(self)
        self.preview.setReadOnly(True)
        self.preview.setPlainText(self.content)
        layout.addWidget(self.preview, 1)
        self.path_label = label("", self, bold=True)
        layout.addWidget(self.path_label)
        self._destination(Path(folder))
        browse = QPushButton(tr("Change folder…"), self)
        browse.clicked.connect(self._browse)
        layout.addWidget(browse)
        self.error = label("", self, role="warning")
        self.error.hide()
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel, self)
        self.save = buttons.button(QDialogButtonBox.Save)
        self.save.setText(tr("Save CSV only"))
        buttons.button(QDialogButtonBox.Cancel).setText(tr("Cancel"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _destination(self, folder):
        self.target = folder / "peaks_share.csv"
        index = 1
        while self.target.exists() or self.target.is_symlink():
            index += 1
            self.target = folder / f"peaks_share_{index}.csv"
        self.path_label.setText(trf("Save only this file\n{path}", path=self.target))

    def _browse(self):
        folder = QFileDialog.getExistingDirectory(self, tr("Change folder…"), str(self.target.parent))
        if folder:
            self._destination(Path(folder))
            self.error.hide()

    def accept(self):
        if not _current(self.guided, self.report):
            self.error.setText(tr("Previous results expired · Run again"))
            self.error.show()
            self.save.setEnabled(False)
            return
        try:
            self.target.parent.mkdir(parents=True, exist_ok=True)
            _write_copy(self.target, self.content)
        except OSError as exc:
            self.error.setText(trf("Export failed: {error}", error=str(exc)))
            self.error.show()
            self._destination(self.target.parent)
            return
        super().accept()


def export_folder(guided, report) -> Path:
    """Where Analyze's Export writes for the frame (``gimap_analysis`` beside the data, or the folder chosen for it):
    a click on Save writes there, never into the data folder itself."""
    automation = guided._automation()
    chosen = getattr(automation, "export_folder", None)
    folder = chosen() if chosen is not None else None
    if folder:
        return Path(folder)
    frame = report.get("frame")
    return Path(str(frame)).parent / EXPORT_FOLDER if frame else Path(EXPORT_FOLDER)


def preview_copy(guided, *, parent=None, folder=None, report=None):
    if report is None:
        report = guided.report
    if not _current(guided, report):
        return False
    if folder is None:
        folder = export_folder(guided, report)
    dialog = PeakCopyDialog(guided, folder, parent)
    saved = bool(dialog.exec_())
    if saved:
        saved_toast(guided.controls, dialog.target)
        guided.saved.emit(str(dialog.target))
    dialog.deleteLater()
    return saved
