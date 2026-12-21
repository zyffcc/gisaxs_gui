"""Identify the pixel scale before fitting distances. A ring fit alone cannot supply it."""
from PyQt5.QtCore import QSignalBlocker

from src.gimap.app.presentation.components import install_safe_wheel_behavior
from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.app.presentation.theme import set_role
from src.gimap.shared.detector_io.module_gaps import SHAPES

LIKELY_MODEL = "{name} by its frame size. If it is another detector, choose that under Detector model."
"""The detector line when a Pilatus frame size gave the pixel size and the file names no detector."""


class PixelSourceMixin:
    _pixel_sources = ("", "")

    def _bind_pixels(self):
        install_safe_wheel_behavior(self.calibrationControlsScroll)
        self.pixel_x_spin.valueChanged.connect(lambda _: self._pixel_edited(0))
        self.pixel_y_spin.valueChanged.connect(lambda _: self._pixel_edited(1))

    def _pixels_ready(self):
        return self.pixel_x_spin.value() > 0 and self.pixel_y_spin.value() > 0

    def _refresh_calibrate_button(self):
        self.calibrate_button.setEnabled(not self._running and self.image is not None
                                         and self.energy_spin.value() > 0 and self._pixels_ready())

    def run_detector_name(self) -> str:
        """The detector model chosen in the list (not Auto detected or Custom pixel size); else the Pilatus model whose
        frame size gave both pixel sizes, as the detector line says (the saved profile is named after it); or ""."""
        model = self.detector_combo.currentData()
        if isinstance(model, str) and model in self.detector_models:
            return model
        metadata = getattr(self.image, "metadata", None) or {}
        if (model != "custom" and self.image is not None and metadata.get("pixel_size_source") == "frame shape"
                and self._pixel_sources == ("frame shape", "frame shape")):
            return SHAPES.get(tuple(self.image.data.shape)) or ""
        return ""

    def run_pixel_source(self):
        x, y = self._pixel_sources
        return x if x == y else f"x: {x}, y: {y}"

    def _set_pixels(self, x, y, source, model=None):
        with QSignalBlocker(self.pixel_x_spin), QSignalBlocker(self.pixel_y_spin), QSignalBlocker(self.detector_combo):
            self.detector_combo.setCurrentIndex(max(0, self.detector_combo.findData(model)))
            self.pixel_x_spin.setValue(x if 0 < x <= self.pixel_x_spin.maximum() else 0)
            self.pixel_y_spin.setValue(y if 0 < y <= self.pixel_y_spin.maximum() else 0)
        self._pixel_sources = (source if x else "", source if y else "")
        self._show_pixel_source()
        self._refresh_calibrate_button()

    def _load_pixels(self, image):
        self._file_pixels(image)
        # Match a named detector only when the file does not already give both pixel sizes.
        if not self._pixels_ready() and image.detector_name:
            name = " ".join(image.detector_name.lower().split())
            match = next((key for key in self.detector_models if key.lower() == name), None)
            if match:
                self._model_pixels(match)

    def _file_pixels(self, image):
        source = "frame shape" if image.metadata.get("pixel_size_source") == "frame shape" else "file header"
        self._set_pixels((image.pixel_size_x_m or 0.) * 1e6, (image.pixel_size_y_m or 0.) * 1e6, source)

    def _model_pixels(self, name):
        model = self.detector_models[name]
        x = model.get("pixel_size_x") or 0.
        self._set_pixels(float(x), float(model.get("pixel_size_y") or x), "detector model: " + name, name)

    def _detector_model_changed(self):
        name = self.detector_combo.currentData()
        if name == "custom":
            self._set_pixels(0., 0., "", name)
            self.pixel_x_spin.setFocus()
        elif name:
            self._model_pixels(name)
        elif self.image is not None:
            self._file_pixels(self.image)
        else:
            self._set_pixels(0., 0., "")
        self._pixel_inputs_changed()

    def _pixel_edited(self, index):
        sources = list(self._pixel_sources)
        sources[index] = "entered by user"
        self._pixel_sources = tuple(sources)
        with QSignalBlocker(self.detector_combo):
            self.detector_combo.setCurrentIndex(self.detector_combo.findData("custom"))
        self._pixel_inputs_changed()

    def _pixel_inputs_changed(self):
        self._show_pixel_source()
        self._refresh_calibrate_button()
        self._update_input_status()

    def _show_pixel_source(self):
        source = self.run_pixel_source()
        if self.image is None and not source:
            return
        ready = self._pixels_ready()
        for spin in (self.pixel_x_spin, self.pixel_y_spin):
            set_role(spin, None if spin.value() else "error")
        set_role(self.pixel_label, "warning" if not ready or "frame shape" in source else None)
        if not ready:
            self.pixel_label.setText(tr("Enter both sizes from the detector record. Do not guess."))
        elif source in ("frame shape", "file header"):
            self._show_file_pixel_size(self.image)
        elif source == "imported calibration":
            self.pixel_label.setText(tr("From the imported calibration."))
        elif source == "entered by user":
            self.pixel_label.setText(tr("Entered by you."))
        elif source.startswith("detector model: "):
            self.pixel_label.setText(self.detector_combo.currentText())
        else:
            self.pixel_label.setText(tr("One size was edited. Check both axes."))
        name = self.detector_combo.currentData()
        if name and name != "custom":
            self.detector_label.setText(name)
        elif self.image is not None and self.image.detector_name:
            self.detector_label.setText(self.image.detector_name)
        elif not ready:
            self.detector_label.setText(tr("Not identified — choose a detector model"))
        elif name == "custom":
            self.detector_label.setText(tr("Custom pixel size"))
        else:  # a Pilatus frame size gave the pixel size: the model it is, to be confirmed
            metadata = getattr(self.image, "metadata", None) or {}
            guess = (SHAPES.get(tuple(self.image.data.shape)) if self.image is not None
                     and metadata.get("pixel_size_source") == "frame shape" else None)
            self.detector_label.setText(trf(LIKELY_MODEL, name=guess) if guess
                                        else tr("Model unknown. Check the pixel size above."))
