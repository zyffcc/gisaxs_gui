"""The answers of the automatic analysis follow the folder of the frame (a mixin of ``GuidedAnalysis``).

A calibration chosen for a folder and applied there holds for every frame in it: it is the answer again for each of
them, so they are not asked again. A frame in another folder never uses it unseen: the folder's own calibration
(beside the frame, or chosen there before) comes first; otherwise the run asks, with the last calibration preselected
(``AnswerForm.suggestion``: one click). αi and the other answers stay. An αi answered for another folder is marked
as carried over — in the summary above the steps until it is confirmed or changed, and among the decisions of the
report — because qz of the new data depends on it.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from .guided_frames import frame_key

AUTOMATIC_SOURCE = "automatic analysis:"
"""How an instrument profile saved by the automatic analysis starts its source (``… [<calibration file>]``)."""
CARRIED_ITEM = "incidence angle"
CARRIED_DECISION = "{value}° carried over from the folder {folder}, not confirmed for this one"
CARRIED_WHY = "answered for a frame in another folder; the αi of these data may differ, and qz depends on it"
REPLACED_IN_ANALYZE = ("The geometry set in Analyze ({profile}) replaces {name}, the calibration chosen for the run: "
                       "the next run uses it. Choose calibration… to use the file again.")
"""Said when the person applies another geometry in Analyze after a run used the calibration chosen for it."""


def folder_key(path) -> Optional[str]:
    """The folder of a file as the answers know it (``frame_key`` of the file, without its name)."""
    key = frame_key(path)
    return os.path.dirname(key) if key else None


def geometry_key(status: dict) -> tuple:
    """What names the geometry Analyze uses: its instrument profile, the calibration file it refers to and where it
    came from (a beam centre a run refines leaves it unchanged)."""
    geometry = (status or {}).get("geometry") or {}
    return (geometry.get("instrument_profile"), (geometry.get("poni_reference") or {}).get("path"),
            geometry.get("calibration_origin"))


def profile_calibration(status: dict) -> Optional[str]:
    """The calibration file an automatic-analysis profile Analyze matched was made from, when it still exists."""
    source = str(status.get("profile_source") or "")
    if not source.startswith(AUTOMATIC_SOURCE):
        return None
    path = source.partition(" [")[2].removesuffix("]")
    return path if path and Path(path).is_file() else None


class GuidedFoldersMixin:
    """Needs ``questions`` (``AnswerForm``), ``_answers``, ``_shown_path``, ``_status`` and ``_refresh_inputs``."""

    def _build_folders(self) -> None:
        self._folder_choices: dict[str, str] = {}
        """The calibration applied for each folder (``folder_key``): the answer again for its other frames."""
        self._applied_choices: set[tuple[str, str]] = set()
        """(folder, calibration) pairs a run applied: the curves of that folder already use the calibration."""
        self._answer_folder: Optional[str] = None
        """The folder the answers were last given or kept for."""
        self._angle_folder: Optional[str] = None
        """The folder the αi answer was given or confirmed for."""
        self._applied_geometry: dict[str, tuple] = {}
        """The geometry (``geometry_key``) each folder's applied calibration gave Analyze when the run ended."""

    def _forget_folders(self) -> None:
        self._folder_choices.clear()
        self._applied_choices.clear()
        self._applied_geometry.clear()
        self._answer_folder = self._angle_folder = None

    def _enter_folder(self, key) -> None:
        """A frame of another folder is shown: its own calibration answer (if any), else the last one only as a
        preselected suggestion; the other answers stay."""
        folder, previous = folder_key(key), self._answer_folder
        self._answer_folder = folder
        if previous is None or folder == previous:
            return
        chosen = self._answers.pop("calibration", None)
        mine = self._folder_choices.get(folder)
        if mine:
            self._answers["calibration"] = mine
            self.questions.suggestion = None
        elif chosen and (previous, frame_key(chosen)) in self._applied_choices:
            self.questions.suggestion = (chosen, Path(previous).name)
        self.questions.clear()

    def _suggest_saved(self) -> None:
        """Without a choice of this session, the calibration of the automatic-analysis profile Analyze matched is the
        one preselected (it lies outside the frame's folder, or the run would not ask)."""
        if self.questions.suggestion is None:
            path = profile_calibration(self._status())
            if path:
                self.questions.suggestion = (path, None)

    def _choice_applied(self, choice: Optional[str]) -> None:
        """A run used ``choice`` (the calibration answer) for the frame shown: it is this folder's calibration."""
        folder = folder_key(self._shown_path)
        if not choice or folder is None:
            return
        self._folder_choices[folder] = choice
        self._applied_choices.add((folder, frame_key(choice)))
        self._applied_geometry[folder] = geometry_key(self._status())
        self.questions.suggestion = None

    def _replaced_in_analyze(self, status: dict) -> Optional[str]:
        """The calibration answer a geometry applied in Analyze since the run replaced (Calibrate…, Load .poni…,
        another profile), withdrawn so the next run does not put the file back; ``None`` when nothing was replaced."""
        folder, choice = folder_key(self._shown_path), self._answer("calibration")
        before = self._applied_geometry.get(folder) if folder else None
        now = geometry_key(status)
        if not choice or before is None or (folder, frame_key(choice)) not in self._applied_choices \
                or now[0] is None or now == before:
            return None
        self._answers.pop("calibration", None)
        self._folder_choices.pop(folder, None)
        self._applied_choices.discard((folder, frame_key(choice)))
        self._applied_geometry.pop(folder, None)
        field = self.questions.fields.get("calibration")
        if field is not None and hasattr(field, "setText"):
            field.setText("")
        return choice

    def _choice_pending(self, choice: str) -> bool:
        """The calibration answer has not been applied to this folder yet: the curves shown do not use it."""
        return (folder_key(self._shown_path), frame_key(choice)) not in self._applied_choices

    # -- αi -----------------------------------------------------------------------------------

    def carried_angle(self) -> Optional[tuple[str, str]]:
        """(αi answered, name of the folder it was answered for) while it is not confirmed for this folder."""
        value = self._answers.get("incidence_deg")
        folder = folder_key(self._shown_path)
        if not value or folder is None or self._angle_folder in (None, folder):
            return None
        override = self._status().get("incidence_override")
        try:
            if override is not None and abs(float(override) - float(value.replace(",", "."))) > 1e-9:
                # αi changed in Analyze's command bar for these data: that value is used, the old answer goes.
                self._answers.pop("incidence_deg", None)
                self._angle_folder = folder
                return None
        except ValueError:
            return None
        return value, Path(self._angle_folder).name

    def confirm_carried_angle(self) -> None:
        """Confirm αi for the folder shown (``Confirm αi``)."""
        self._angle_folder = folder_key(self._shown_path)
        self._refresh_inputs()

    def _angle_answered(self) -> None:
        """An αi typed now (or a first answer) belongs to the folder shown."""
        field = self.questions.fields.get("incidence_deg")
        carried = self.carried_angle()
        if field is not None and carried is not None and field.text().strip() not in ("", carried[0]):
            self._angle_folder = folder_key(self._shown_path)
        elif carried is None and self._answers.get("incidence_deg") and self._angle_folder is None:
            self._angle_folder = folder_key(self._shown_path)

    def _carried_decision(self) -> Optional[dict]:
        """The report's decision for an αi carried over from another folder (``None`` otherwise)."""
        carried = self.carried_angle()
        if carried is None:
            return None
        return {"what": CARRIED_ITEM, "decision": CARRIED_DECISION.format(value=carried[0], folder=carried[1]),
                "why": CARRIED_WHY}


__all__ = ["CARRIED_DECISION", "CARRIED_ITEM", "CARRIED_WHY", "GuidedFoldersMixin", "folder_key", "profile_calibration"]
