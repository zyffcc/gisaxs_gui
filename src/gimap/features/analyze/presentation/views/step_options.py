"""Two small blocks of Analyze's steps, built here so the steps' view stays within its size: the Export step's
option to write the automatic analysis's report with the curves, and the Geometry step's review of a header distance
that disagrees with the calibration (Keep Calibration). Behaviour: ``bindings/export_report.py`` and
``bindings/distance_review.py``."""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

REPORT_OPTION = "Include the automatic analysis report"
REPORT_TIP = ("Export Curves also writes the report of the automatic analysis (the web page Results ▸ Save Report… "
              "writes) into the same folder")
KEEP_CALIBRATION = "Keep Calibration"
KEEP_TIP = ("For this session, the header's distance is taken as nominal for the frames of this folder with this "
            "calibration and this header distance: the Geometry step is settled, and the export record says that you "
            "kept the calibration (both distances stay in it)")
DISTANCE_HINT = ("The calibration was fitted on a standard and normally holds; a header distance is often the nominal "
                 "motor setting. Keep the calibration unless it comes from another set-up; otherwise choose the right "
                 "one (Instrument profile, Load .poni… or Calibrate…).")


def _label(text: str, parent: QWidget, role: str) -> QLabel:
    label = QLabel(text, parent)
    label.setWordWrap(True)
    label.setProperty("gimapRole", role)
    return label


def add_report_option(view, page: QWidget, layout: QVBoxLayout) -> None:
    """The Export step's check box (shown only while the Results hold a report) and why it is off."""
    view.export_report_check = QCheckBox(REPORT_OPTION, page)
    view.export_report_check.setObjectName("analyzeExportReport")
    view.export_report_check.setToolTip(REPORT_TIP)
    view.export_report_check.setChecked(True)
    view.export_report_check.hide()
    view.export_report_note = _label("", page, "muted")
    view.export_report_note.setObjectName("analyzeExportReportNote")
    view.export_report_note.hide()
    layout.addWidget(view.export_report_check, 0, Qt.AlignLeft)
    layout.addWidget(view.export_report_note)


def add_distance_review(view, page: QWidget, layout: QVBoxLayout) -> None:
    """The Geometry step's block for a header distance the calibration disagrees with (hidden otherwise)."""
    view.distance_review = QWidget(page)
    view.distance_review.setObjectName("analyzeDistanceReview")
    box = QVBoxLayout(view.distance_review)
    box.setContentsMargins(0, 0, 0, 0)
    box.setSpacing(4)
    view.distance_review_label = _label("", view.distance_review, "warning")
    view.distance_review_hint = _label(DISTANCE_HINT, view.distance_review, "muted")
    view.keep_calibration_button = QPushButton(KEEP_CALIBRATION, view.distance_review)
    view.keep_calibration_button.setObjectName("analyzeKeepCalibrationButton")
    view.keep_calibration_button.setToolTip(KEEP_TIP)
    row = QHBoxLayout()
    row.addWidget(view.keep_calibration_button)
    row.addStretch(1)
    box.addWidget(view.distance_review_label)
    box.addWidget(view.distance_review_hint)
    box.addLayout(row)
    view.distance_review.hide()
    layout.addWidget(view.distance_review)


__all__ = ["DISTANCE_HINT", "KEEP_CALIBRATION", "KEEP_TIP", "REPORT_OPTION", "REPORT_TIP", "add_distance_review",
           "add_report_option"]
