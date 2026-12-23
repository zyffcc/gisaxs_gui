"""αi in the command bar: the instrument profile's value, unless the user sets one for this measurement.

A value set by the user can last for many frames and sessions, so it must
never go unnoticed: the field is marked (``override`` QSS property), its tooltip names both values,
its context menu and the notice at the start of a session go back to the profile's value in one step.

The value of the last session belongs to the instrument profile it was set with. A first frame of another
profile (or of a detector without one) does not use it: the field goes back to the profile's value, a notice
offers the old value in one step, and the automatic analysis asks for αi with it as a suggestion
(``status()["incidence_suggestion"]``).

A value set for the frames of one folder stays when frames of another folder are shown (the same sample is often
measured into several folders), but it is marked there as carried over until the person keeps it for that folder
(Enter in the field, or its menu) or sets another: the Geometry step and the field's tooltip say so, and an export
records it. When the file header of the new folder gives another αi, that is said once for the folder.

Clear starts a new data set, often another sample: a value set by hand, and Keep entered αi, are forgotten. The next
frames take αi from their header or the instrument profile, or show the preview at 0° until the person enters it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt5.QtCore import QSignalBlocker
from PyQt5.QtWidgets import QAction, QMenu

from src.gimap.app.presentation.components import show_toast
from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.app.presentation.theme import set_state
from src.gimap.shared.geometry.incidence_support import FRAME_SOURCE
from src.gimap.shared.geometry.instrument_profile import folder_key
from src.gimap.shared.numbers import format_number

from ..views.analyze_page_view import INCIDENCE_FROM_PROFILE, INCIDENCE_TIP
from .incidence_text import measured_incidence

NOT_IN_TRANSMISSION = ("Not used in transmission: there is no incidence angle and no film surface. A grazing-incidence "
                       "frame: choose GISAXS or GIWAXS in the command bar.")
OVERRIDE_TIP = "αi set by you: {value}° · profile: {profile}°"
RESTORED_NOTICE = "αi {value}° from your last session (profile: {profile}°)"
NOT_USED_NOTICE = (
    "αi {value}° of your last session is not used: it was set with another instrument profile "
    "(this profile: {profile}°)"
)
NOT_USED_NO_PROFILE = "αi {value}° of your last session is not used: this detector has no instrument profile yet"
USE_IT = "Use {value}°"
CARRIED_TIP = ("αi {value}° was entered for the frames in {folder}. Click Keep (or press Enter in αi) to keep it for "
               "this folder, or enter this folder's αi.")
CARRIED_HEADER = "αi {value}° was entered for the frames in {folder}; the file header of this frame gives {header}°."
KEEP_FOR_FOLDER = "Keep αi for This Folder"
CARRIED_NOTE = "From another folder"
KEEP_LINK = "Keep"
CARRIED_HTML = '{note} · <a href="keep">{link}</a>'
FRAME_ENTERED = "αi {value}° entered from the frame estimate {estimate}°"
MISSING_NOTE = "αi missing · 0° used"
"""Beside the αi field while no header, profile or entry gives an angle: the curves are a preview at 0°."""
USE_NAME_ACTION = "Use file-name αi"
"""Right-click on the αi field while the frame's αi is that of its file name: a typed αi given up for it."""
MISSING_TIP = "No αi in the file header, the instrument profile or this field: the curves are a preview at 0°. Type αi and press Enter."


def _degrees(value: Optional[float]) -> str:
    return "—" if value is None else f"{float(value):g}"


OVERRIDES_MEASUREMENT = ("αi {value}° replaces the angle measured on the frame, and Keep entered αi is now ticked: "
                         "the next run uses it as entered (untick it to compare it with the frame again).")

class IncidenceMixin:
    """Needs ``incidence_spin``, ``incidence_reset_action``, ``view_model``, ``run_analysis``, ``_remember``, ``_status``."""

    _incidence_notice_pending = False
    """A value restored from the last session that the user has not been told about yet."""
    _incidence_profile: Optional[str] = None
    """The instrument profile in use when the αi in the field was set (remembered with it)."""
    _incidence_suggestion: Optional[float] = None
    """The last session's αi that was not used for this session's frames (another profile's)."""
    _frame_entered: Optional[tuple] = None
    """(αi, file, frame index, replaced): the αi Use frame αi entered (the frame estimate to 3 decimals), the frame it
    was measured on and the nominal angle it replaced (``(degrees, source)``, ``(None, None)`` without one); the run
    names that source while the field holds it on that frame. Any other change of the field forgets it."""

    _editing_incidence = ""
    _incidence_folder: Optional[Path] = None
    """The folder of the frames the αi set by hand was entered for (``None``: not known yet)."""
    _incidence_kept: frozenset = frozenset()
    """The folders (``folder_key``) the αi set by hand was entered or kept for."""
    _incidence_told: frozenset = frozenset()
    """Folders whose header αi differing from the carried value has been said."""

    def incidence_carried(self) -> Optional[Path]:
        """The folder the αi set by hand was entered for, while the frame shown is in another folder and the person
        has not kept the value for it (``None``: not carried over)."""
        analysis = self.view_model.state.analysis
        entered = self._incidence_folder
        if self.view_model.state.incidence_deg is None or entered is None or analysis is None:
            return None
        return None if folder_key(Path(analysis.path).parent) in self._incidence_kept else entered

    def keep_incidence_for_folder(self) -> None:
        """The αi set by hand is the right one for the folder of the frame shown too."""
        analysis = self.view_model.state.analysis
        if analysis is None or self.incidence_carried() is None:
            return
        folder = Path(analysis.path).parent
        self._incidence_kept = self._incidence_kept | {folder_key(folder)}
        self._show_incidence_state()
        self._show_geometry_state(analysis)
        self._status(trf("αi {value}° kept for the frames in {folder}.", value=_degrees(self.view_model.state.incidence_deg),
                         folder=folder.name or str(folder)), "ok")

    def carry_incidence_to(self, folder) -> Optional[float]:
        """A frame made from the frame shown (Combine Detector Positions…) is written into ``folder``: the αi set by
        hand for the frame shown is kept for that folder too. The value kept (``None``: none set for this frame)."""
        value = self.view_model.state.incidence_deg
        if value is None or self._incidence_folder is None or self.incidence_carried() is not None:
            return None
        self._incidence_kept = self._incidence_kept | {folder_key(Path(folder))}
        return value

    def export_incidence_notes(self) -> dict:
        """For the record of an export: an αi carried over from another folder and not kept for this one."""
        carried = self.incidence_carried()
        if carried is None:
            return {}
        return {"incidence_carried_from_folder": str(carried)}

    def forget_typed_incidence(self) -> None:
        """Clear: the αi set by hand and Keep entered αi belonged to the data set cleared."""
        self._adopt_incidence(None)
        self._incidence_told = frozenset()  # (a header that gives another αi is said again)
        if self.view_model.state.incidence_locked:
            with QSignalBlocker(self.incidence_lock_check):
                self.incidence_lock_check.setChecked(False)
            self.view_model.state.incidence_locked = False

    def incidence_step_note(self) -> str:
        """What the Geometry step says of a value set by hand and not kept for the frame shown (English)."""
        if self.incidence_carried() is None:
            return ""
        return "αi from another folder: click Keep beside αi, or enter this folder's αi"

    def _tell_carried_header(self, analysis) -> None:
        """Once per folder: the carried αi differs from the one this frame's header gives."""
        carried = self.incidence_carried()
        header = (analysis.metadata or {}).get("incidence_deg")
        value = self.view_model.state.incidence_deg
        key = folder_key(Path(analysis.path).parent)
        if carried is None or header is None or key in self._incidence_told or abs(float(header) - float(value)) < 1e-9:
            return
        self._incidence_told = self._incidence_told | {key}
        show_toast(self.window(), trf(CARRIED_HEADER, value=_degrees(value), folder=carried.name or str(carried),
                                      header=_degrees(header)),
                   level="warning", timeout_ms=15000, action=(trf(USE_IT, value=_degrees(header)), self.reset_incidence))

    def _set_incidence_pending(self, pending: bool) -> None:
        state = ""
        if pending:
            state = "invalid" if self.incidence_spin.incomplete() else "editing"
        if state != self._editing_incidence:
            self._editing_incidence = state
            self.incidencePending.emit(state)

    def _wait_for_angle(self) -> bool:
        """A command from a menu need not transfer focus or commit the angle."""
        if self._editing_incidence:
            self._status(tr("Enter αi from 0 to 10° with up to 3 decimal places.") if self._editing_incidence == "invalid"
                         else tr("New αi not applied. Press Enter to update the curves."), "warning")
            return True
        return False

    def _incidence_text_changed(self, _text: str) -> None:
        self._set_incidence_pending(self.incidence_spin.lineEdit().isModified())

    def _finish_incidence_edit(self) -> None:
        self._set_incidence_pending(False)

    def _connect_incidence(self) -> None:
        self.incidence_spin.lineEdit().textChanged.connect(self._incidence_text_changed)
        self.incidence_spin.editingFinished.connect(self._finish_incidence_edit)
        self.incidence_spin.lineEdit().returnPressed.connect(self.keep_incidence_for_folder)
        self.incidence_note_label.linkActivated.connect(self._incidence_link)
        self.incidence_menu = QMenu(self.incidence_spin)  # one menu, shown again on every right-click
        self.incidence_menu.addAction(self.incidence_reset_action)
        self.incidence_keep_action = QAction(KEEP_FOR_FOLDER, self.incidence_menu)
        self.incidence_keep_action.triggered.connect(self.keep_incidence_for_folder)
        self.incidence_menu.addAction(self.incidence_keep_action)
        self.incidence_spin.customContextMenuRequested.connect(self._incidence_menu)
        self.incidence_reset_action.triggered.connect(self.reset_incidence)
        self._show_incidence_state()

    def _incidence_menu(self, position) -> None:
        self.incidence_keep_action.setText(tr(KEEP_FOR_FOLDER))
        self.incidence_keep_action.setVisible(self.incidence_carried() is not None)
        self.incidence_menu.exec_(self.incidence_spin.mapToGlobal(position))

    def _profile_incidence(self) -> Optional[float]:
        analysis = self.view_model.state.analysis
        profile = analysis.resolution.profile if analysis is not None and analysis.resolution is not None else None
        return profile.geometry.incidence_deg if profile is not None else None

    # -- changes -----------------------------------------------------------------------------

    def _update_incidence(self, analysis) -> None:
        """A frame is shown: the field shows the αi in use (the profile's, unless one is set)."""
        if analysis.geometry is not None:
            with QSignalBlocker(self.incidence_spin):
                self.incidence_spin.setValue(analysis.geometry.incidence_deg)
        self._set_incidence_pending(False)
        if self._incidence_folder is None and self.view_model.state.incidence_deg is not None:
            self._entered_in(Path(analysis.path).parent)  # (a value of the last session: said once, below)
        self._show_incidence_state()
        self._tell_restored_incidence(analysis)
        self._keep_incidence_profile(analysis)
        self._tell_carried_header(analysis)

    def _forget_incidence(self) -> None:
        """No frame is shown (Clear, a frame that could not be read): the field no longer shows the αi of the
        frame before. A value set by hand stays: it is the person's, for every frame."""
        value = self.view_model.state.incidence_deg
        with QSignalBlocker(self.incidence_spin):
            self.incidence_spin.setValue(INCIDENCE_FROM_PROFILE if value is None else value)
        self._set_incidence_pending(False)
        self._show_incidence_state()

    def _adopt_incidence(self, degrees: Optional[float]) -> None:
        """αi set in this session (by hand, a notice's button, the automatic analysis): no longer the last
        session's, and it belongs to the profile of the frame shown."""
        self.view_model.set_incidence(degrees)
        self._incidence_notice_pending = False
        self._incidence_suggestion = None
        self._incidence_profile = self._profile_name(self.view_model.state.analysis) if degrees is not None else None
        analysis = self.view_model.state.analysis
        self._entered_in(Path(analysis.path).parent if degrees is not None and analysis is not None else None)

    def _entered_in(self, folder: Optional[Path]) -> None:
        """αi set by hand for the frames of ``folder`` (``None``: no value set by hand)."""
        self._incidence_folder = folder
        self._incidence_kept = frozenset() if folder is None else frozenset({folder_key(folder)})

    @staticmethod
    def _profile_name(analysis) -> Optional[str]:
        profile = analysis.resolution.profile if analysis is not None and analysis.resolution is not None else None
        return profile.name if profile is not None else None

    def _keep_incidence_profile(self, analysis) -> None:
        """A value of this session goes with the profile it was last used with."""
        name = self._profile_name(analysis)
        if (self.view_model.state.incidence_deg is not None and not self._incidence_notice_pending
                and name is not None and name != self._incidence_profile):
            self._incidence_profile = name
            self._remember()

    def _drop_carried_incidence(self, analysis) -> bool:
        """The first frame of this session was analysed with the last session's αi, which was set with another
        instrument profile: the value is taken out, said, and offered. ``True``: the frame is being analysed
        again without it (its first analysis is not shown)."""
        value = self.view_model.state.incidence_deg
        if not self._incidence_notice_pending or value is None:
            return False
        name = self._profile_name(analysis)
        if analysis.resolution is None or (name is not None and name == self._incidence_profile):
            return False
        profile = analysis.resolution.profile
        self.view_model.set_incidence(None)
        self._incidence_notice_pending = False
        self._incidence_suggestion, self._incidence_profile = float(value), None
        with QSignalBlocker(self.incidence_spin):
            self.incidence_spin.setValue(INCIDENCE_FROM_PROFILE if profile is None else profile.geometry.incidence_deg)
        self._show_incidence_state()
        self._remember()
        text = (trf(NOT_USED_NO_PROFILE, value=_degrees(value)) if profile is None else
                trf(NOT_USED_NOTICE, value=_degrees(value), profile=_degrees(profile.geometry.incidence_deg)))
        show_toast(self.window(), text, level="warning", timeout_ms=20000,
                   action=(trf(USE_IT, value=_degrees(value)), lambda: self._use_incidence(float(value))))
        if analysis.geometry is None:
            return False  # nothing was computed with it
        self.run_analysis()
        return True

    def use_frame_incidence(self) -> None:
        """The frame estimate of αi becomes the entered αi (to the field's 3 decimals) and is kept (Review αi ▸ Use
        frame αi): as if typed into the field."""
        analysis = self.view_model.state.analysis
        record = analysis.incidence_measurement if analysis is not None else None
        if not record or record.get("deg") is None:
            return
        value = round(float(record["deg"]), 3)
        replaced = (record.get("override_deg", record.get("reference_deg")),
                    record.get("override_source", record.get("reference_source")))
        if replaced[1] == FRAME_SOURCE:  # (entered from the frame before: the angle that one replaced)
            replaced = (record.get("replaced_deg"), record.get("replaced_source"))
        replaced = replaced if replaced[0] is not None and replaced[0] > 0 else (None, None)
        self._use_incidence(value, FRAME_SOURCE, replaced)
        self._frame_entered = (value, analysis.path, analysis.frame_index, replaced)
        self._status(trf(FRAME_ENTERED, value=f"{value:g}", estimate=format_number(record["deg"], record["error_deg"])),
                     "ok")

    def _use_incidence(self, value: float, source: str = "entered", replaced=(None, None)) -> None:
        with QSignalBlocker(self.incidence_spin):
            self.incidence_spin.setValue(value)
        self._incidence_changed(value, source, replaced)

    def repeat_analysis(self) -> None:
        """F5 and the menu can leave focus in an uncommitted command-bar field."""
        previous = self.incidence_spin.value()
        if self.commit_pending_incidence() and self.incidence_spin.value() == previous:
            self.run_analysis()  # a changed value already launched the new reduction

    def commit_pending_incidence(self) -> bool:
        """A menu or a button can run without taking keyboard focus from the spin box."""
        spin = self.incidence_spin
        if spin.incomplete():
            self._set_incidence_pending(True)
            self._wait_for_angle()
            return False
        if spin.lineEdit().isModified():
            spin.interpretText()
            self._set_incidence_pending(False)
        return True

    def _incidence_changed(self, value: float, source: str = "entered", replaced=(None, None)) -> None:
        """``source``: ``"entered"`` (typed) or ``FRAME_SOURCE`` with the nominal angle it ``replaced``
        (``(degrees, source)``, Use frame αi)."""
        self._frame_entered = None  # (typed or set otherwise: not the frame's estimate; Use frame αi sets it after)
        self._set_incidence_pending(False)
        if value <= 1e-9 and self.view_model.state.analysis is not None:
            # 0 or a deleted field: no grazing angle is given (0° is not a measurement), as Back to Profile αi
            self.reset_incidence()
            return
        degrees = None if value <= 1e-9 else value
        request = self.view_model.request()
        record = request.incidence_measurement if request else None
        self._adopt_incidence(degrees)
        if record and degrees is not None:
            self.view_model.state.incidence_locked = True
            updated = dict(record, applied_deg=None, decision="user_override", override_deg=degrees,
                           override_source=source)
            for key in ("replaced_deg", "replaced_source"):
                updated.pop(key, None)
            if source == FRAME_SOURCE and replaced[0] is not None:
                updated.update(replaced_deg=float(replaced[0]), replaced_source=replaced[1] or "")
            self.view_model.set_incidence_measurement(updated)
        self._show_incidence_state()
        self._remember()
        if record and degrees is not None:  # (said, since the box below the bar ticks itself; the run takes the status)
            show_toast(self.window(), lambda: trf(OVERRIDES_MEASUREMENT, value=_degrees(degrees)), level="info")
        self.run_analysis()

    def reset_incidence(self) -> None:
        """Back to the instrument profile's αi (for this and every following frame)."""
        self._adopt_incidence(None)
        self.view_model.state.incidence_locked = False
        analysis = self.view_model.state.analysis
        header = (analysis.metadata or {}).get("incidence_deg") if analysis else None
        profile = self._profile_incidence() if header is None else header
        with QSignalBlocker(self.incidence_spin):
            self.incidence_spin.setValue(INCIDENCE_FROM_PROFILE if profile is None else profile)
        self._set_incidence_pending(False)
        self._show_incidence_state()
        self._remember()
        self.run_analysis()

    # -- what the field shows ----------------------------------------------------------------

    def _show_incidence_state(self) -> None:
        value = self.view_model.state.incidence_deg
        analysis = self.view_model.state.analysis
        self.view_model.export_notes = self.export_incidence_notes()
        carried = self.incidence_carried() is not None  # said beside the field until kept or replaced
        missing = bool(analysis is not None and getattr(analysis, "incidence_preview", False))  # … until αi is given
        self.incidence_note_label.setVisible(carried or missing)
        if self._show_incidence_names(missing, carried):  # (the file names: used, or offered for a frame at 0°)
            pass
        elif carried:
            self.incidence_note_label.setText(trf(CARRIED_HTML, note=tr(CARRIED_NOTE), link=tr(KEEP_LINK)))
        elif missing:
            self.incidence_note_label.setText(tr(MISSING_NOTE))
            self.incidence_note_label.setToolTip(tr(MISSING_TIP))
        measured = analysis.incidence_measurement if analysis else None
        header = (analysis.metadata or {}).get("incidence_deg") if analysis else None
        named = self._incidence_name_tip(analysis)
        from_name = bool(((analysis.metadata or {}) if analysis else {}).get("incidence_name_token"))
        self.incidence_reset_action.setText(tr(USE_NAME_ACTION if from_name else "Use frame-header αi"
                                               if header is not None else "Back to Profile αi"))
        self.incidence_reset_action.setToolTip(tr(USE_NAME_ACTION if from_name else "Use frame-header αi"
                                                  if header is not None else
                                                  "Use the grazing angle of the instrument profile again"))
        active = bool(measured and measured.get("applied_deg") is not None)
        set_state(self.incidence_spin, "override", value is not None or active)
        self.incidence_reset_action.setEnabled(value is not None or bool(measured))
        if active:
            self.incidence_spin.setToolTip(self._grazing_tip(measured_incidence(measured)))
            return
        if named is not None:
            self.incidence_spin.setToolTip(self._grazing_tip(named))
            return
        if header is not None:
            self.incidence_spin.setToolTip(self._grazing_tip(
                trf("Frame header αi  {value}°", value=_degrees(header)) if value is None
                else trf("Entered αi  {value}° · frame header  {header}°", value=_degrees(value),
                         header=_degrees(header))))
            return
        if value is None:
            self.incidence_spin.setToolTip(self._grazing_tip(tr(INCIDENCE_TIP)))
            return
        tip = tr(OVERRIDE_TIP).format(value=_degrees(value), profile=_degrees(self._profile_incidence()))
        carried = self.incidence_carried()
        if carried is not None:
            tip = trf(CARRIED_TIP, value=_degrees(value), folder=carried.name or str(carried)) + "\n" + tip
            self.incidence_note_label.setToolTip(tip)
        self.incidence_spin.setToolTip(self._grazing_tip(tip + "\n" + tr("Right-click: Back to Profile αi")))

    def _grazing_tip(self, tip: str) -> str:
        """A transmission frame has no incidence angle: the field is greyed out (``_sync_grazing_controls``), and its
        tooltip says why first."""
        analysis = self.view_model.state.analysis
        return tr(NOT_IN_TRANSMISSION) + "\n" + tip if analysis is not None and analysis.kind == "transmission" else tip

    def _tell_restored_incidence(self, analysis) -> None:
        """Once, with the first frame that has a profile: αi comes from the last session, not from the profile."""
        if not self._incidence_notice_pending:
            return
        value = self.view_model.state.incidence_deg
        profile = analysis.resolution.profile if analysis.resolution is not None else None
        if value is None:
            self._incidence_notice_pending = False
            return
        if profile is None:
            return  # no profile to compare with yet: tell it with the first frame that has one
        self._incidence_notice_pending = False
        text = trf(RESTORED_NOTICE, value=_degrees(value), profile=_degrees(profile.geometry.incidence_deg))
        show_toast(self.window(), text, level="info", action=(tr("Back to Profile"), self.reset_incidence),
                   timeout_ms=15000)


__all__ = ["CARRIED_HEADER", "CARRIED_TIP", "IncidenceMixin", "KEEP_FOR_FOLDER", "NOT_USED_NOTICE", "NOT_USED_NO_PROFILE",
           "OVERRIDE_TIP", "RESTORED_NOTICE", "USE_IT"]
