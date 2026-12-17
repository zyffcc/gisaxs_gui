"""The unit of q of the curve on Single analysis: the one its file's header states (Analyze's ``_fit_input.dat``:
1/A), else the setting Curve ▸ File ▸ “q unit of files without one in their header” (``application.curve_units``,
the rule of all of Fitting; ``LoadCurve`` follows it). The Curve step says which unit and where it came from. A
change of the setting opens again only a curve whose file states no unit; for the other it says why nothing
changes. In-situ series reads the files that state none in this setting too (``unit_setting``).

A curve saved before (the last session, a project) is opened with the unit it was read in then, as the setting
for a file without one: such a file opens as before. A file whose header states another unit than the one saved
is read in the stated unit — the saved one was the setting, not the file — and the status line says so.

Opened by hand (Open Curve…, a drop), a file that states no unit asks once for its folder (Use Å⁻¹ / Use nm⁻¹):
the answer is remembered for that folder (``FOLDER_KEY``, the last ``FOLDERS``), and the next such file of the
folder opens in it at once, marked as chosen (the Curve step says so; Change q unit… asks again).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional

from src.gimap.app.presentation.i18n import tr, trf

from ...application.curve_units import CHOSEN, FROM_FILE, FROM_SETTING, IN_NM
from .session import FitSession
from ..unit_texts import UNIT_SHOWN, read_in

CHECK_UNIT = "Choose the q unit to continue"
RAW_RANGE = "No unit in the file. The q values run from {low} to {high}."
SETTING_KEY = "unit_setting"
"""The setting, remembered for the next session (and kept with a project)."""
NOT_FOLLOWED = "{name} states q in {unit} in its header: the setting is for files without one."
SAVED_OTHER = "{name} states q in {stated} in its header: read in {stated}, not in {saved} as saved before."
FOLDER_KEY = "unit_by_folder"
FOLDERS = 50


def unit_folder(path) -> str:
    """The folder whose files share a chosen unit (a curve token names its file before ``::gimap``)."""
    return str(Path(str(path).split("::gimap", 1)[0]).expanduser().resolve().parent)


class CurveUnitMixin:
    """Needs the Single analysis page: ``unit_combo``, ``session``, ``open_curve``, ``_status``, ``_remember``,
    ``_remembered``."""

    def setup_curve_unit(self) -> None:
        self._unit_preview = None
        self._asking_unit = False
        stored = self._remembered(FOLDER_KEY)
        self._folder_units = {str(k): v for k, v in stored.items() if v in UNIT_SHOWN} if isinstance(stored, dict) else {}
        self.use_angstrom.clicked.connect(lambda: self._choose_unit("angstrom"))
        self.use_nm.clicked.connect(lambda: self._choose_unit("nm"))
        self.unit_cancel.clicked.connect(self.cancel_unit_review)
        self.change_unit_button.clicked.connect(self._change_unit)
        self.set_unit_setting(self._remembered(SETTING_KEY))
        self.unit_combo.activated.connect(lambda _index: self._unit_setting_changed())

    def reviewing_unit(self):
        return getattr(self, "_unit_preview", None) is not None

    def folder_unit(self, *paths) -> Optional[str]:
        """The unit chosen before for the folder of each of ``paths``; None unless they all have the same one."""
        units = {self._folder_units.get(unit_folder(path)) for path in paths}
        return next(iter(units)) if len(units) == 1 and None not in units else None

    def remember_folder_unit(self, unit, *paths) -> None:
        for folder in dict.fromkeys(unit_folder(path) for path in paths):
            self._folder_units.pop(folder, None)
            self._folder_units[folder] = unit
        self._folder_units = dict(list(self._folder_units.items())[-FOLDERS:])
        self._remember(**{FOLDER_KEY: dict(self._folder_units)})

    def _review_unit(self, curve, loaded, source, side):
        known = None if self._asking_unit else self.folder_unit(curve.path)
        self._asking_unit = False
        # The pending file has no accepted q scale. Keep the prior session intact for Cancel.
        self._clear_open_notice()
        self._halt_fit()
        self._unit_preview = (self.session, self.step_rail.current(), loaded, source, side)
        # Preview the same halves that accepting a signed file will use. An unsigned
        # preview must not change the previous session if the user cancels.
        self.session = FitSession(curve=curve, model=self.session.model, edited=self.session.edited,
                                  side=self.session.side if curve.signed else "mean")
        if known is not None:  # chosen before for this folder: opened in it, as if chosen again
            self._choose_unit(known)
            return
        self.show_step("curve")
        self._render_all()
        self._status(lambda: tr(CHECK_UNIT))

    def _change_unit(self):
        curve = self.session.curve
        if curve is not None and curve.unit_from == CHOSEN and not self.fit_running():
            self._asking_unit = True
            self.open_curve_file(curve.path)
            self._asking_unit = False

    def _keep_previous(self) -> None:
        self.session, step, *_ = self._unit_preview
        self._unit_preview = None
        self.show_step(step or "curve")
        self._render_all()

    def cancel_unit_review(self):
        if not self.reviewing_unit():
            return
        self._keep_previous()
        if self.session.curve is None:
            self._status("")
        else:
            name = self.session.curve.name
            self._status(lambda: trf("Cancelled. Still showing {name}.", name=name))

    def _choose_unit(self, unit):
        if not self.reviewing_unit():
            return
        previous, _, loaded, source, side = self._unit_preview
        preview, old = self.session.curve, previous.curve
        self.remember_folder_unit(unit, preview.path)
        digest = (preview.source or {}).get("sha256")
        if (old is not None and old.unit_from == CHOSEN and unit == old.source_unit and old.path == preview.path
                and digest and digest == (old.source or {}).get("sha256")):
            self._keep_previous()  # the same file in the same unit: what it shows stays
            return
        # The reader holds q and dQ in file units. Convert them together once, without re-reading a changed file.
        loaded = replace(loaded, q_source_unit=unit, q_unit_from=CHOSEN)
        curve = self._loaded_curve(loaded, preview.path, preview.name, verified_sha256=digest)
        self._unit_preview = None
        self.session = previous
        self.view_model.accept_loaded_curve(curve.name, loaded)
        self._show_loaded_curve(curve, loaded, source, side, unit)

    def _show_unit_review(self):
        pending = self.reviewing_unit()
        self.plot.setVisible(not pending)
        self.residual_plot.setVisible(not pending)
        self.unit_panel.setVisible(pending)
        if pending:
            self.step_stack.setCurrentWidget(self.unit_wait_page)
        elif self.step_stack.currentWidget() is self.unit_wait_page:
            self.show_step("curve")
        self.step_rail.setEnabled(not pending)
        self.export_button.setEnabled(not pending)
        self.load_model_action.setEnabled(not pending)
        curve = self.session.curve
        self.change_unit_button.setVisible(curve is not None and curve.unit_from == CHOSEN)
        self.change_unit_button.setEnabled(not self.fit_running())
        if pending:
            q = curve.q / IN_NM[curve.source_unit]
            self.raw_q_label.setText(trf(RAW_RANGE, low=f"{q.min():.5g}", high=f"{q.max():.5g}") if q.size else tr(CHECK_UNIT))
            self.compare_saved_fit_button.hide()
            self.step_rail.set_state("curve", "warn", tr(CHECK_UNIT))
            self.step_rail.set_state("model", "pending")
            self.step_rail.set_state("fit", "pending")
            self.step_rail.set_state("results", "pending")
        return pending

    def unit_setting(self) -> str:
        """The unit of q of files whose header states none (``angstrom`` / ``nm``)."""
        return self.unit_combo.currentData() or "angstrom"

    def set_unit_setting(self, unit) -> None:
        index = self.unit_combo.findData(unit)
        if index >= 0:
            self.unit_combo.setCurrentIndex(index)

    def _unit_setting_changed(self) -> None:
        self._remember(**{SETTING_KEY: self.unit_setting()})
        curve = self.session.curve
        if curve is None or not curve.path:
            return
        if curve.unit_from == CHOSEN:
            self._status(lambda: tr("This curve keeps its own unit. Use Change q unit… to correct it."))
        elif curve.unit_from == FROM_FILE:
            name, unit = curve.name, UNIT_SHOWN[curve.source_unit]
            self._status(lambda: trf(NOT_FOLLOWED, name=name, unit=unit))
        elif self.unit_setting() != curve.source_unit:
            self.open_curve(curve.path, self.session.side)

    def _follow_saved_unit(self) -> None:
        """A file without a unit, opened in a saved unit: the setting shows that unit, as when it was saved."""
        curve = self.session.curve
        if curve is not None and curve.unit_from == FROM_SETTING:
            self.set_unit_setting(curve.source_unit)

    def _unit_line(self) -> str:
        """The Curve step's line: “q read in Å⁻¹: stated in the file”."""
        curve = self.session.curve
        return "" if curve is None else read_in(curve.source_unit, curve.unit_from)

    def _saved_unit_note(self, saved: Optional[str]) -> Optional[Callable[[], str]]:
        """When the curve just opened states another unit than the one it was saved with: what is said of it."""
        curve = self.session.curve
        if curve is None or saved not in UNIT_SHOWN or curve.unit_from != FROM_FILE or saved == curve.source_unit:
            return None
        name, stated, before = curve.name, UNIT_SHOWN[curve.source_unit], UNIT_SHOWN[saved]
        return lambda: trf(SAVED_OTHER, name=name, stated=stated, saved=before)


__all__ = ["CurveUnitMixin", "FOLDER_KEY", "NOT_FOLLOWED", "SAVED_OTHER", "SETTING_KEY", "unit_folder"]
