"""Adding curves to a joint fit, including local file drops on the joint window."""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import QEvent, QObject
from PyQt5.QtWidgets import QFileDialog

from src.gimap.app.presentation.components import visible_toasts
from src.gimap.app.presentation.i18n import tr, trf
from ..unit_texts import read_error

from ...application import CURVE_SUFFIXES, LoadCurveRequest
from ...application.joint_fit import CurveSpec, hints
from ...application.single_fit import Curve
from .drops import dropped_curves

CURVE_FILTER = "Curves ({});;All files (*)".format(" ".join(f"*{suffix}" for suffix in CURVE_SUFFIXES))
NOT_ADDED = "{name} was not added: {reason}"

CHANGED = "Curves or geometry changed. Fit again to update the result."


class JointCurveDrop(QObject):
    """Use the same reader as Add Files. Do not silently drop part of a mixed selection."""

    def __init__(self, owner):
        super().__init__(owner.joint_dialog)
        self.owner = owner
        owner.joint_dialog.setAcceptDrops(True)
        owner.joint_dialog.installEventFilter(self)

    def eventFilter(self, watched, event):
        if event.type() not in (QEvent.DragEnter, QEvent.Drop):
            return False
        mime = event.mimeData()
        paths = dropped_curves(mime)
        if not paths or len(paths) != len(mime.urls()) or self.owner.tasks.is_busy():
            event.ignore()
            return True
        event.acceptProposedAction()
        if event.type() == QEvent.Drop:
            self.owner.add_files(paths)
        return True


class JointInputs:
    def _inputs_changed(self):
        self._input_revision += 1
        for toast in visible_toasts(self.joint_dialog):
            if toast.property("jointSaved"):
                toast.close()
        if self.result is not None:
            self.result, self.result_specs, self.result_substrate = None, [], None
            self._summary()
            self._render()
            self._say(tr(CHANGED), "warning")

    def _page_globals(self) -> dict:
        g = self.page.session.model.globals
        return {key: float(g[name].value) for key, name in (("alpha_i", "alpha_i"), ("alpha_f", "alpha_f"),
                                                             ("wavelength", "wavelength"))}

    def add_spec(self, spec: CurveSpec) -> None:
        self._inputs_changed()
        self.specs.append(spec)
        self._render()
        self.joint_curves.selectRow(len(self.specs) - 1)
        self._warn()

    def add_page_curve(self) -> bool:
        curve = self.page.session.curve
        if curve is None:
            self._say(tr("Single analysis has no curve open."), "warning")
            return False
        self.add_spec(CurveSpec(curve.name, curve.q, curve.intensity, curve.sigma, "horizontal", path=curve.path,
                                dq=curve.dq, source=curve.source, **self._page_globals()))
        return True

    def add_file(self, path, geometry=None) -> bool:
        """A curve file: its kind and geometry from the file (Analyze's vertical cut) or ``geometry``, else those of
        the page's Model."""
        path = Path(path)
        outcome = self.view_model.load_curve(LoadCurveRequest(path, self.page.unit_setting(), keep_missing_sigma=True))
        if outcome.error is not None:
            self._say(trf(NOT_ADDED, name=path.name, reason=read_error(outcome.error.message)), "error")
            return False
        loaded = outcome.value
        curve = Curve.from_arrays(loaded.q, loaded.intensity, loaded.error, name=path.name, path=str(path),
                                  unit=loaded.q_source_unit, dq=loaded.dq)
        stated = {**hints(getattr(loaded, "observation", None)), **dict(geometry or {})}
        found = {**self._page_globals(), **stated}
        kind = found.pop("kind", "horizontal")
        # An Analyze cut that does not record a value of its geometry: the page's, and the result says so.
        from_page = tuple(key for key in ("alpha_i", "alpha_f", "wavelength")
                          if stated and kind == "horizontal" and key not in stated
                          and not (key == "alpha_f" and "horizontal_alpha_f" in stated))
        alpha_f = found.pop("horizontal_alpha_f", None)
        if kind == "horizontal" and alpha_f is not None:
            found["alpha_f"] = alpha_f
        allowed = {"alpha_i", "alpha_f", "wavelength", "q_parallel", "critical_angle", "band_crosses_specular"}
        for key, box in (("alpha_i", self.joint_alpha_i), ("alpha_f", self.joint_alpha_f),
                         ("wavelength", self.joint_wavelength)):
            if kind == "horizontal" and not box.minimum() <= found[key] <= box.maximum():
                self._say(trf(NOT_ADDED, name=path.name, reason=tr("Check the angles and wavelength in the file.")),
                          "error")
                return False
        self.add_spec(CurveSpec(path.name, curve.q, curve.intensity, curve.sigma, kind, path=str(path),
                                dq=curve.dq, source=curve.source, geometry_from_page=from_page,
                                **{k: v for k, v in found.items() if k in allowed}))
        return True

    def add_files_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self.joint_dialog, tr("Add Curves"), "", CURVE_FILTER)
        self.add_files(paths)

    def add_files(self, paths):
        errors = []
        for path in paths:
            if not self.add_file(path):
                errors.append(self.joint_status.text())
        if errors:
            self._say("\n".join(errors), "error")

    def remove_selected(self) -> None:
        row = self.joint_curves.currentRow()
        if 0 <= row < len(self.specs):
            self._inputs_changed()
            del self.specs[row]
            self._render()
            self._warn()
