"""Progress Dialog for Format Converter."""

from __future__ import annotations


from pathlib import Path

from PyQt5.QtCore import Qt, QUrl

from PyQt5.QtGui import QDesktopServices

from PyQt5.QtWidgets import (
    QDialog,
    QWidget,
)



from src.gimap.app.presentation.assets import app_icon
from src.gimap.app.presentation.i18n import tr, trf


from .views import (
    ConversionProgressDialogView,
)


VALUE_WORDS = {
    "unchanged": "Pixel values unchanged: written as stored in the source.",
    "float32": "{count} of {total} frames written as 32-bit floats: values above 16,777,216 and 64-bit floats are "
               "rounded.",
    "rescaled": "Pixel values rescaled onto 0–65534: they are no longer counts. Use the source for analysis.",
    "clipped": "Pixel values cut to 0–65535: values outside that range were changed. Use the source for analysis.",
    "truncated": "{count} of {total} frames held floating-point values, which CBF stores as integers: truncated.",
}
VALUE_ORDER = ("truncated", "rescaled", "clipped", "float32", "unchanged")
"""The line under the result says the strongest change to the pixel values among the frames written."""

class ConversionProgressDialog(QDialog, ConversionProgressDialogView):
    def __init__(self, destination: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.destination = destination
        self.report_path = ""
        self.running = True
        self.setupUi(self)
        self.result.setTextFormat(Qt.PlainText)
        self.setWindowIcon(app_icon())
        self.setModal(False)
        self.job_status.set_actions_visible(details=False)
        self.bar = self.job_status.progress_bar
        self.pause_button = self.job_status.pause_button
        self.cancel_button = self.job_status.cancel_button
        self.open_button.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(self.destination))
        )
        self.report_button.clicked.connect(self._open_report)
        self.open_converted = None
        self.converted_path = ""
        self.inspect_button.clicked.connect(self._inspect)
        self.close_button.clicked.connect(self.accept)

    def complete(self, report) -> None:
        self.running = False
        self.report_path = report.report_path
        self.bar.setValue(self.bar.maximum())
        if report.cancelled:
            self.title.setText(tr("Conversion cancelled"))
            self.job_status.set_state("cancelled", "Conversion cancelled", progress=1.0)
        else:
            self.title.setText(tr("Conversion completed"))
            self.job_status.set_state("succeeded", "Conversion completed", progress=1.0)
        self.result.setText(
            trf(
                "{succeeded} succeeded\n{failed} failed",
                succeeded=len(report.succeeded),
                failed=len(report.failed),
            )
        )
        self.pause_button.hide()
        self.cancel_button.hide()
        self.open_button.show()
        if report.failed and isinstance(report.failed[0], dict):
            reason = str(report.failed[0].get("error") or "")
            self.title.setText(tr("Conversion needs attention"))
            self.job_status.set_state("failed", tr(reason), progress=1.0)
            self.result.setText(self.result.text() + "\n" + tr(reason))
        elif not report.cancelled and report.succeeded and all(
            isinstance(row, dict) and row.get("output_dataset")
            and row.get("output") == report.succeeded[0].get("output") for row in report.succeeded
        ):  # one merged HDF5 file
            self.converted_path = report.succeeded[0]["output"]
            text = trf("{count} frames in {name}", count=len(report.succeeded), name=Path(self.converted_path).name)
            self.result.setText("\n".join((self.result.text(), text)))
            self.result.setToolTip(self.converted_path)
            self.inspect_button.setVisible(self.open_converted is not None)
        elif not report.cancelled and len(report.succeeded) == 1 and isinstance(report.succeeded[0], dict):
            item = report.succeeded[0]
            self.converted_path = item.get("output") or ""
            path = Path(self.converted_path)
            if self.converted_path:
                text = trf("Source frame {frame} → {name}", frame=item.get("frame"), name=path.name)
                if item.get("tiff_readback") == "verified":
                    text += "\n" + trf("TIFF read back · {dtype} and all output pixels verified",
                                        dtype=item["written_dtype"])
                self.result.setText(self.result.text() + "\n" + text)
                self.result.setToolTip(self.converted_path)
                self.inspect_button.setVisible(self.open_converted is not None and
                                               path.suffix.lower() in (".tif", ".tiff", ".edf", ".cbf", ".h5"))
        kept = [row.get("values") for row in report.succeeded if isinstance(row, dict) and row.get("values")]
        if kept and not report.failed:  # what the written frames hold of the source's pixel values
            worst = next((kind for kind in VALUE_ORDER if kind in kept), "unchanged")
            self.result.setText(self.result.text() + "\n" + trf(VALUE_WORDS[worst], count=kept.count(worst),
                                                                total=len(kept)))
        wide = sum(isinstance(row, dict) and row.get("written_dtype") == "float64" for row in report.succeeded)
        if wide:  # values no 32-bit type holds exactly make one (output_values)
            self.result.setText(self.result.text() + "\n" + trf(
                "64-bit float TIFF for {count} of {total} frames: no 32-bit type holds their values exactly. "
                "Some programs do not open it.", count=wide, total=len(report.succeeded)))
        if self.report_path:
            self.result.setText(self.result.text() + "\n" + Path(self.report_path).name)
            self.report_button.setToolTip(self.report_path)
        self.report_button.setVisible(bool(self.report_path))
        self.close_button.show()
        self.adjustSize()

    def fail(self, message: str) -> None:
        self.running = False
        self.title.setText(tr("Conversion could not be completed"))
        self.result.setText(message)
        self.job_status.set_state("failed", message, progress=0.0)
        self.pause_button.hide()
        self.cancel_button.hide()
        self.open_button.show()
        self.close_button.show()
        self.adjustSize()

    def _inspect(self):
        if self.open_converted and self.converted_path:
            if Path(self.converted_path).is_file() and self.open_converted(self.converted_path):
                self.accept()
            else:
                self.job_status.set_state("failed", tr("Could not open the converted file. Check its location."))

    def _open_report(self) -> None:
        if self.report_path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.report_path))

    def closeEvent(self, event) -> None:
        if self.running:
            event.ignore()
            return
        event.accept()
