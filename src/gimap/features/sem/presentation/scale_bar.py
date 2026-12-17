"""Measure a horizontal SEM scale bar on the original pixel grid."""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import QSignalBlocker, Qt, pyqtSignal
from PyQt5.QtGui import QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QDialog, QDialogButtonBox, QGraphicsScene, QGraphicsView, QHBoxLayout,
    QLabel, QPushButton, QSpinBox, QVBoxLayout,
)

from src.gimap.app.presentation.components.pixel_scale_input import PixelScaleInput
from src.gimap.app.presentation.i18n import language_changed, tr, trf


class BarPreview(QGraphicsView):
    """The scene rectangle has the image's dimensions even on high DPI screens."""

    picked = pyqtSignal(int, int)

    def __init__(self, artist, parent):
        super().__init__(parent)
        values = artist.get_array()
        height, width = values.shape
        # Apply the same display stretch as the image tab. Bound the scratch space for large images.
        pixels = np.empty((height, width), dtype=np.uint8)
        for start in range(0, height, 128):
            rows = slice(start, start + 128)
            pixels[rows] = (255 * artist.norm(values[rows], clip=True)).filled(0)
        image = QImage(pixels.data, width, height, width, QImage.Format_Grayscale8)
        self.setScene(QGraphicsScene(self))
        self.scene().addPixmap(QPixmap.fromImage(image))
        self.setSceneRect(0, 0, width, height)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.viewport().setCursor(Qt.CrossCursor)
        self._mark = None
        self._zoomed = False

    def fit(self):
        self._zoomed = False
        self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        if not self._zoomed:
            self.fit()

    def wheelEvent(self, event):  # noqa: N802
        if event.angleDelta().y() > 0 and self.transform().m11() < 64:
            self._zoomed = True
            self.scale(1.5, 1.5)
        elif event.angleDelta().y() < 0 and self._zoomed:
            self.scale(1 / 1.5, 1 / 1.5)
            if self.viewport().rect().contains(self.mapFromScene(self.sceneRect()).boundingRect()):
                self.fit()
        event.accept()

    def mousePressEvent(self, event):  # noqa: N802
        if event.button() == Qt.LeftButton:
            point = self.mapToScene(event.pos())
            if self.sceneRect().contains(point):
                self.picked.emit(round(point.x()), round(point.y()))
            event.accept()
        else:
            super().mousePressEvent(event)

    def mark(self, start, end, y):
        self._mark = None if y is None else (start, end, y)
        self.viewport().update()

    def drawForeground(self, painter, rect):  # noqa: N802
        if self._mark is None:
            return
        start, end, y = self._mark
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        span = max(1, round(12 / self.transform().m11()))
        for colour, width in ((Qt.black, 3), (Qt.cyan, 1)):
            pen = QPen(colour, width)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.drawLine(start, y - span, start, y + span)
            if end is not None:
                painter.drawLine(start, y, end, y)
                painter.drawLine(end, y - span, end, y + span)
        painter.restore()


class BarDialog(QDialog):
    def __init__(self, artist, known_nm, parent):
        super().__init__(parent)
        self.resize(820, 590)
        self._y = None
        self._complete = False
        layout = QVBoxLayout(self)
        self.hint = QLabel(self)
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        self.preview = BarPreview(artist, self)
        layout.addWidget(self.preview, 1)
        fields = QHBoxLayout()
        self.start, self.end = QSpinBox(self), QSpinBox(self)
        self.length = PixelScaleInput(self, decimals=4)
        self.length.setValue(known_nm)
        for label, field in (("Known length (nm)", self.length), ("Start x (px)", self.start), ("End x (px)", self.end)):
            fields.addWidget(QLabel(tr(label), self))
            fields.addWidget(field, 1)
        layout.addLayout(fields)
        self.review = QLabel(self)
        self.review.setWordWrap(True)
        layout.addWidget(self.review)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel, self)
        self.apply_button = buttons.addButton(tr("Use this scale"), QDialogButtonBox.AcceptRole)
        self.again = buttons.addButton(tr("Pick again"), QDialogButtonBox.ActionRole)
        self.fit_button = buttons.addButton(tr("Fit whole image"), QDialogButtonBox.ActionRole)
        layout.addWidget(buttons)
        for button in buttons.findChildren(QPushButton):
            button.setAutoDefault(False)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.preview.picked.connect(self._pick)
        self.again.clicked.connect(self._reset)
        self.fit_button.clicked.connect(self.preview.fit)
        for field in (self.start, self.end):
            field.setRange(0, int(self.preview.sceneRect().width()))
            field.valueChanged.connect(self._review)
        self.length.valueChanged.connect(self._review)
        language_changed().connect(self.refresh_language)
        self.refresh_language()

    def refresh_language(self, *_):
        self.setWindowTitle(tr("Measure horizontal scale bar"))
        self.hint.setText(tr("Click both outer ends of the horizontal bar. Zoom with the wheel. "
                             "Adjust x by one pixel with the arrows."))
        self._review()

    def _reset(self):
        self._y = None
        self._complete = False
        self.start.setValue(0)
        self.end.setValue(0)
        self._review()

    def _pick(self, x, y):
        if self._complete:
            self._reset()
        if self._y is None:
            self._y = y
            self.start.setValue(x)
        else:
            self._complete = True
            self.end.setValue(x)
        self._review()

    def endpoints(self):
        left, right = sorted((self.start.value(), self.end.value()))
        return left, self._y, right, self._y

    def _review(self):
        first, last = self.start.value(), self.end.value()
        pixels = abs(last - first)
        length = self.length.value()
        self.preview.mark(first, last if self._complete else None, self._y)
        self.start.setEnabled(self._y is not None)
        self.end.setEnabled(self._complete)
        self.apply_button.setEnabled(self._complete and pixels > 0 and length > 0)
        if self._y is None:
            message = tr("Click the first end on the image.")
        elif not self._complete:
            message = tr("Click the other end. Only horizontal distance is measured.")
        elif not pixels:
            message = tr("The ends must have different x coordinates.")
        elif not length:
            message = trf("{pixels} px · Enter the known length in nm.", pixels=pixels)
        else:
            message = trf("{pixels} px · {scale} nm/pixel · Check both ends. Exclude the bar and text from the image ROI.",
                          pixels=pixels, scale=f"{length / pixels:.7g}")
        self.review.setText(message)


class ScaleBarMixin:
    def _init_scale_bar(self):
        self.bar_dialog = None
        self._bar_endpoints = None
        self.measure_bar_button.clicked.connect(self._measure_bar)
        self.scale_bar_pixels_spin.valueChanged.connect(self._discard_endpoints)

    def _discard_endpoints(self):
        self._bar_endpoints = None

    def _measure_bar(self):
        image = self.view_model.state.image
        if image is None or self.view_model.state.running:
            return
        known = self.scale_bar_nm_spin.value() if self.calibration_mode_combo.currentIndex() else 0
        dialog = self.bar_dialog = BarDialog(self.plotter.image_axis.images[0], known, self)

        def finish(result):
            self.bar_dialog = None
            dialog.deleteLater()
            if not self._disposed and self.isVisible():
                self.raise_()
                self.activateWindow()
            if result != QDialog.Accepted or not dialog.apply_button.isEnabled():
                return
            if self.view_model.state.image is not image or self.view_model.state.running:
                return
            self._bar_endpoints = dialog.endpoints()
            left, _, right, _ = self._bar_endpoints
            with QSignalBlocker(self.calibration_mode_combo), QSignalBlocker(self.scale_bar_nm_spin), \
                    QSignalBlocker(self.scale_bar_pixels_spin):
                self.calibration_mode_combo.setCurrentIndex(1)
                self.scale_bar_nm_spin.setValue(dialog.length.value())
                self.scale_bar_pixels_spin.setValue(right - left)
            self._invalidate_measurements()

        dialog.finished.connect(finish)
        dialog.open()

    def _calibration_record(self):
        if self.calibration_mode_combo.currentIndex() == 0:
            return {"calibration_source": "nm_per_pixel"}
        return {
            "calibration_source": "scale_bar_horizontal" if self._bar_endpoints else "scale_bar_typed",
            "scale_bar_nm": self.scale_bar_nm_spin.value(),
            "scale_bar_pixels": self.scale_bar_pixels_spin.value(),
            "scale_bar_endpoints_px": self._bar_endpoints,
        }
