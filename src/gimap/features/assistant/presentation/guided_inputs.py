"""Show the reference before a run and the applied values next to its verdict."""
import math
from pathlib import Path

from PyQt5.QtWidgets import QCheckBox, QFileDialog, QHBoxLayout, QPushButton, QStackedLayout, QVBoxLayout, QWidget

from src.gimap.app.presentation import theme
from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.geometry.header_check import (
    header_distance_disagreement, header_wavelength_disagreement, incidence_evidence,
)
from src.gimap.shared.geometry.calibration_origin import readable_source
from src.gimap.shared.geometry.incidence_support import adopted_from_frame
from src.gimap.shared.methods_text import standard_in_sentence

from ..application import conflicting_energies, energy_from_notes, incidence_from_notes
from ..application.peak_export import reported_incidence
from ..application.pipeline_roll import FRAME_INCIDENCE_ITEM
from .guided_angle import AngleReview, features_text, kept_line
from .guided_expiry import changed_parts
from .guided_folders import REPLACED_IN_ANALYZE
from .guided_frames import frame_key
from .guided_text import ANGLE_KEPT_NOTE
from .guided_questions import answer_text, calibration_filters
from .guided_text import label

AUTOMATIC_MATCH = " · Picked from the saved profiles by detector: check it is this experiment's"
AUTOMATIC_MATCH_BY_SIZE = (" · Picked from the saved profiles by frame size (the file names no detector): check it is "
                           "this experiment's")
"""The same when the frame's file names no detector: a profile of another experiment of the same size matches too."""
KEEPS_ANGLE = ("Run Automatic Analysis keeps this αi unless two features of the frame (the specular spot, the Yoneda "
               "band, the shadow edge) agree on another angle; Keep entered αi keeps it in any case.")
KEEPS_ANGLE_PEAKS = ("Run Automatic Analysis finds the peaks and keeps this αi unless two features of the frame (the "
                     "specular spot, the Yoneda band, the shadow edge) agree on another angle; Keep entered αi "
                     "keeps it in any case.")
"""Before a run, in one line: what the automatic analysis does with the αi shown (and, in GIWAXS, that it finds the
peaks). Keep entered αi beside it says the whole rule in its tooltip."""
KEEP_ANGLE_TIP = ("Use the entered αi for the automatic analysis whatever the frame shows. Without it, the analysis "
                  "replaces this αi only if two features of the frame each contradict it.")
PEAKS_NOT_RUN = "Peak search has not run. Select Run Automatic Analysis to find peaks."


def locked_conflict(measurement):
    value = measurement.get("override_deg", measurement.get("reference_deg"))
    estimate, error = measurement.get("deg"), measurement.get("error_deg")
    return (measurement.get("decision") == "user_override" and value is not None
            and estimate is not None and error and abs(value - estimate) > 3 * error)


def transmission_geometry(report):
    """A report of SAXS in transmission: the SAXS procedure, or the geometry alone of a transmission frame."""
    procedure = report.get("procedure")
    return procedure == "transmission" or (procedure == "geometry" and report.get("measurement") == "transmission")


def check_angle(report):
    """αi needs a look: a header conflict, a frame estimate in use, one that rests on one feature, or no angle.
    A nominal angle kept by request against the frame is settled: it is said (``kept_line``), not asked."""
    if transmission_geometry(report):
        return False
    if reported_incidence(report)["header_incidence_status"] == "conflict":
        return True
    measurement = report.get("incidence_measurement") or {}
    return measurement.get("decision") in ("measured", "disagreement", "uncorroborated") or (
        bool(report.get("geometry")) and not report["geometry"].get("incidence_deg"))


def angle_note(report):
    """Whether the applied αi line has something to say: an angle to check, or one kept against the frame."""
    return check_angle(report) or locked_conflict(report.get("incidence_measurement") or {})


def _location(path):
    parts = str(path).replace("\\", "/").rsplit("/", 2)
    file = parts[-1]
    if len(file) > 36:
        file = file[:15] + "…" + file[-16:]
    if len(parts) < 2:
        return file
    folder = parts[-2]
    if len(folder) > 20:
        folder = folder[:8] + "…" + folder[-9:]
    return f"{folder}/{file}"


PERSONS = ("opened_with_frames", "chosen")
"""Calibration origins (``shared/geometry/calibration_origin``) of the person's own choice: named as such."""


def _found_beside(geometry, frame, calibration) -> bool:
    """A calibration matched by detector or found by the run's search, not opened or picked by the person, read from a
    file in the frame's folder (the label says "Beside frame", whatever the profile it came through, before a run and
    after it)."""
    found = geometry.get("resolved_by") == "matched" or geometry.get("calibration_origin") == "automatic_search"
    return found and geometry.get("calibration_origin") not in PERSONS and _beside_frame(frame, calibration)


def _beside_frame(frame, calibration) -> bool:
    """The calibration file lies in the frame's folder (the label then says so, whoever picked it)."""
    if not frame or not calibration:
        return False
    try:
        return Path(str(calibration)).resolve().parent == Path(str(frame)).resolve().parent
    except (OSError, ValueError):
        return False


def calibration_hint(report):
    ref = (report.get("geometry") or {}).get("poni_reference") or {}
    if ref.get("path") and ref.get("sha256"):
        return f'{ref["path"]}\nSHA-256 {ref["sha256"]}'
    return ""


SOURCE_PREFIXES = {".poni loaded: ": ".poni loaded: {path}",
                   ".poni beside the frame: ": ".poni beside the frame: {path}",
                   ".poni opened with the frames: ": ".poni opened with the frames: {path}"}
"""The stored prefixes of a profile's source the tables translate as templates with the path."""


def shown_source(source) -> str:
    """A profile's source for the tooltip in the language of the window: ``readable_source``'s lines, each
    translated where the tables know it (a ``.poni`` prefix with its path; other parts as saved)."""
    lines = []
    for line in readable_source(source).splitlines():
        prefix = next((start for start in SOURCE_PREFIXES if line.startswith(start)), None)
        lines.append(trf(SOURCE_PREFIXES[prefix], path=line[len(prefix):]) if prefix else tr(line))
    return "\n".join(lines)


STORED_VALUES = "Saved profile · {name} · its stored values (no calibration file read)"
"""A run's geometry from a saved profile whose calibration file was not read again."""
CALIBRATED_PROFILE = "Saved profile · {name} · calibrated in GIMaP with {standard} on {date}"
CALIBRATED_PROFILE_UNDATED = "Saved profile · {name} · calibrated in GIMaP with {standard}"
"""A run's geometry from a profile Geometry Calibration saved (no file: “no calibration file read” was taken for
“your calibration was not used”)."""
MATCHED_LABEL = "Saved profile · {name}"
"""A profile Analyze matched to the frame's detector (``AUTOMATIC_MATCH`` follows before a run) whose calibration was
picked in another session ("Chosen" beside "picked by detector" read as a contradiction); a calibration opened with
the frames or found by the search keeps its own label."""
ORIGIN_LABELS = {"opened_with_frames": "Opened with frames · {name}", "chosen": "Chosen · {name}",
                 "automatic_search": "Found automatically · {name}"}
"""The calibration's label by who picked it (``shared/geometry/calibration_origin``)."""


def _saved_profile_summary(geometry, digest=True):
    """Where the geometry came from; ``digest``: with the start of the file's SHA-256 (the bar above the image
    leaves it to its tooltip, which has the whole path and checksum)."""
    # resolved_by describes matching in Analyze. Only the pipeline records what it
    # actually used on this run, even when a new file resulted in a matching profile.
    name = geometry.get("instrument_profile") or "saved"
    if geometry.get("source") == f"instrument profile '{name}'":
        ref = geometry.get("poni_reference") or {}
        if ref.get("file") and ref.get("sha256"):
            file, short = _location(ref.get("path") or ref["file"]), ref["sha256"][:10]
            origin = ORIGIN_LABELS.get(geometry.get("calibration_origin"))
            if origin:  # who picked it, then the file the profile was read from
                return trf(origin, name=file) + (trf(" · SHA-256 {digest}…", digest=short) if digest else "")
            if not digest:
                return trf("Saved geometry · {file} at load", file=file)
            return trf("Saved geometry · {file} at load · SHA-256 {digest}…", file=file, digest=short)
        calibrated = geometry.get("calibrated_in_gimap") or {}
        if calibrated.get("standard"):
            date, standard = str(calibrated.get("date") or "")[:10], str(calibrated["standard"])
            standard = tr(standard) if tr(standard) != standard else standard_in_sentence(standard)  # 山嵛酸银（AgBH）
            return (trf(CALIBRATED_PROFILE, name=name, standard=standard, date=date) if date else
                    trf(CALIBRATED_PROFILE_UNDATED, name=name, standard=standard))
        return trf(STORED_VALUES, name=name)
    return ""


def wavelength_warning(header, used):
    wave = header_wavelength_disagreement(header, used)
    if wave:
        return trf("⚠ Check λ before comparing q · File header {header} Å · Curves {used} Å", **wave)
    return ""


def _from_file_name(source) -> bool:
    """The αi of the frame's metadata came from its file name (``with_name_incidence``), not from its header."""
    return str(source or "").startswith("file name")


def _angle_mismatch(original):
    if original["header_incidence_status"] != "conflict":
        return ""
    angle = f"{original['header_incidence_deg']:.9g}"
    if _from_file_name(original.get("header_incidence_source")):
        return trf(" · The file name says {angle}°. Check the log.", angle=angle)
    return trf(" · Acquisition record {angle}° differs. Check the log.", angle=angle)


def _applied_angle(report, geometry):
    if transmission_geometry(report):
        return tr("Transmission · Radial q does not require αi")
    measurement = report.get("incidence_measurement") or {}
    angle = geometry.get("incidence_deg") or 0
    used = trf("Used αi = {value}°", value=f"{angle:.5g}")
    used += _angle_mismatch(reported_incidence(report))
    decision = measurement.get("decision")
    if locked_conflict(measurement) or decision == "uncorroborated":
        return kept_line(measurement) + _angle_mismatch(reported_incidence(report)) + (
            tr(" · Review αi to use the frame value") if decision == "uncorroborated" else "")
    if decision == "disagreement":
        used += trf(" · Frame estimate conflicts with {reference}°", reference=f"{measurement['reference_deg']:.5g}")
        used += " · " + features_text(measurement)
    elif decision == "measured":
        used += tr(" · Frame estimate — check the measurement log") + " · " + features_text(measurement)
    elif not angle:
        used += tr(" · No verified incidence angle")
    elif decision == "user_override":
        used += tr(" · Frame estimate, entered by request") if adopted_from_frame(measurement) else \
            tr(" · Kept by request")
    elif decision == "agreement":
        used += tr(" · Reference agrees with frame")
    return used


def incidence_line(report):
    """“Used αi = …°” with where it comes from and what to check (the line under the calibration)."""
    return _applied_angle(report, report.get("geometry") or {})


def applied_inputs(report):
    geometry = report.get("geometry") or {}
    used = _applied_angle(report, geometry)
    path = geometry.get("profile_source", "").partition(" [")[2].removesuffix("]")
    name = Path(path).name if path else geometry.get("source") or tr("Instrument profile")
    ref = geometry.get("poni_reference") or {}
    if ref.get("path") and ref.get("sha256"):
        name = f'{_location(ref["path"])} · SHA-256 {ref["sha256"][:10]}…'
    title = _saved_profile_summary(geometry) or trf("Calibration · {name}", name=name)
    original = (report.get("calibration") or {}).get("wavelength_angstrom")
    applied = geometry.get("wavelength_A")
    if original and applied and not math.isclose(original, applied, rel_tol=1.e-9):
        title += "\n" + trf("Calibration λ {original} Å · Used λ {applied} Å",
                             original=f"{original:.7g}", applied=f"{applied:.7g}")
    caution = wavelength_warning(report.get("header_wavelength_A"), applied)
    if caution:
        title += "\n" + caution
    return title + "\n" + used


def _angle_source(status, notes, answer):
    geometry = status.get("geometry") or {}
    measured = status.get("incidence_measurement") or {}
    header = status.get("header") or {}
    values = [(answer, tr("Your answer")), (incidence_from_notes(notes), tr("Notes")),
              (status.get("incidence_override"),
               tr("Frame estimate, entered") if status.get("incidence_override_source") == "frame estimate"
               else tr("Entered")),
              (header.get("incidence_deg"),
               tr("File name") if _from_file_name(header.get("incidence_source")) else tr("Image header"))]
    if measured:
        values.append((measured.get("reference_deg"), tr("Reference")))
    else:
        values.append((geometry.get("incidence_deg"), tr("Instrument profile")))
    for value, source in values:
        if value is not None and value != "" and value != 0:
            return value, source
    return None, None


def reference_angle(status, notes, answer, *, before_run=False, peaks=False):
    value, source = _angle_source(status, notes, answer)
    if value is None:
        return tr("αi unknown · Check the frame estimate against the log")
    reference = trf("αi reference {value}° · {source}", value=value, source=source)
    reference += _angle_mismatch(incidence_evidence(status.get("header"), value))
    if before_run and not status.get("incidence_locked"):
        reference += "\n" + tr(KEEPS_ANGLE_PEAKS if peaks else KEEPS_ANGLE)
    return reference




def angle_kept_view(report: dict) -> dict:
    """The report as Results shows it once Keep entered αi answers its point on the frame's αi (the point is raised
    only when the entered angle was kept, so nothing computed changes): the point is no longer to check, and αi
    reads as kept by request, as a new run would say. The report itself (saved with Save Report) keeps what the run
    said until a new run records the choice (``ANGLE_KEPT_NOTE``)."""
    attention = [item for item in report.get("needs_attention") or () if item.get("item") != FRAME_INCIDENCE_ITEM]
    measurement = dict(report.get("incidence_measurement") or {}, decision="user_override")
    return {**report, "needs_attention": attention, "incidence_measurement": measurement}

QUESTION_PARTS = ("the geometry", "the calibration", "αi", "the measurement type")
"""Changed since a run that stopped at a question, these expire it (``changed_parts``): what its questions are of (the
calibration, the energy, αi), and the measurement type, which changes every result."""


class GuidedInputsMixin:
    _angle_pending = ""

    def set_angle_pending(self, pending):
        self._angle_pending = pending
        self._refresh_inputs()

    def _build_inputs(self, parent):
        self._snapshots = {}
        self._build_folders()
        self._expired = False
        self.inputs = QWidget(parent)
        column = QVBoxLayout(self.inputs)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        layout = QHBoxLayout()
        column.addLayout(layout)
        self.input_summary = label("", self.inputs)
        # Reserve the taller of the two translated labels, including any wrapped lines.
        labels = QStackedLayout()
        labels.addWidget(self.input_summary)
        self._angle_hint_size = label("", self.inputs)
        labels.addWidget(self._angle_hint_size)
        layout.addLayout(labels, 1)
        self.keep_angle = QCheckBox(self.inputs)
        self.angle_kept = None  # () -> bool: the page's Keep entered αi as it is now (set by the main window)
        layout.addWidget(self.keep_angle)
        self.choose_file = QPushButton(self.inputs)
        self.choose_file.clicked.connect(self._choose_file)
        layout.addWidget(self.choose_file)
        self.edit_angle = QPushButton(self.inputs)
        self.edit_angle.setCheckable(True)  # Review αi opens the comparison below the bar
        self.edit_angle.toggled.connect(self._show_angle_review)
        layout.addWidget(self.edit_angle)
        self.confirm_angle = QPushButton(self.inputs)
        self.confirm_angle.setObjectName("guidedConfirmAngle")
        self.confirm_angle.clicked.connect(self.confirm_carried_angle)
        self.confirm_angle.hide()
        layout.addWidget(self.confirm_angle)
        self.angle_review = AngleReview(self.inputs)
        self.angle_review.edit.clicked.connect(lambda: self.edit_angle.setChecked(False))
        column.addWidget(self.angle_review)
        self.inputs.hide()

    def _show_angle_review(self, shown):
        if shown:
            self._refresh_angle_review()
        self.angle_review.setVisible(bool(shown))

    def show_angle_kept(self, kept: bool) -> None:
        """The box follows Keep entered αi of the Geometry step when that is ticked or unticked there. Results that
        asked about the frame's αi stay (the αi applied did not change), and the line under Run says the point is
        answered and that a new run records it."""
        self.keep_angle.setChecked(bool(kept))
        if kept:
            self.keep_angle.setEnabled(True)
        report = self.report or {}
        current = self._for_this_frame() and not self._expired  # (not results of another frame or expired ones)
        if current and report.get("ok") and not self._busy() and any(
                item.get("item") == FRAME_INCIDENCE_ITEM for item in report.get("needs_attention") or ()):
            # Results, the To check list and the Results step of Analyze follow the choice at once (and back)
            self._show_results(self._as_shown(report))
            self._say((lambda: tr(ANGLE_KEPT_NOTE)) if kept else (lambda: self._status_text(report)))

    def _as_shown(self, report: dict) -> dict:
        """``report`` as Results shows it with Keep entered αi as it is now (``angle_kept_view``)."""
        kept = self.keep_angle.isChecked() and report.get("ok") and any(
            item.get("item") == FRAME_INCIDENCE_ITEM for item in report.get("needs_attention") or ())
        return angle_kept_view(report) if kept else report

    def _refresh_angle_review(self):
        status = self._status()
        used = (status.get("geometry") or {}).get("incidence_deg")
        given = _angle_source(status, self.notes_edit.toPlainText(), self._answer("incidence_deg"))
        self.angle_review.show_record(status.get("incidence_measurement"), None if used is None else float(used), given)

    def _choose_file(self):
        path, _ = QFileDialog.getOpenFileName(self.inputs, tr("Calibration File"), self._frame_folder(),
                                              calibration_filters())
        if path:
            field = self.question_fields.get("calibration")
            if field is not None:
                field.setText(path)
            self._answers["calibration"] = path
            self._input_changed()

    def _answer(self, key):
        field = self.question_fields.get(key)
        return answer_text(field) if field is not None else self._answers.get(key)

    def has_transmission_report(self):
        return bool(self._for_this_frame() and not self._expired and not self._busy()
                    and self.report.get("ok") and transmission_geometry(self.report))

    def pending_calibration(self, *, check_file=False):
        """A choice for the next run cannot describe the current curves (``check_file`` is accepted for callers
        that still pass it; the file is not read again)."""
        if self._needs_energy() or (
            not (self.report or {}).get("ok") and conflicting_energies(self.notes_edit.toPlainText())
            and not (self._status().get("header") or {}).get("energy_kev")
        ):
            return True
        choice = self._answer("calibration")
        if choice:
            return self._choice_pending(choice)
        return any(item.get("candidates") for item in (self.report or {}).get("needs_attention", []))

    def _needs_energy(self):
        report = self.report or {}
        return not report.get("ok") and any(i.get("option") == "energy_kev" for i in report.get("needs_attention", []))

    _had_note_energy = False

    def _notes_edited(self):
        # Adding only an angle in the middle of calibration must not erase the
        # energy entered in the preceding step. Reconfirm if editing energy notes.
        notes = self.notes_edit.toPlainText()
        mentions_energy = bool(energy_from_notes(notes) or conflicting_energies(notes))
        if mentions_energy or self._had_note_energy:
            self.questions.withdraw_energy()
        self._had_note_energy = mentions_energy

    def _invalid_energy(self):
        text = self._answer("energy_kev")
        if not text:
            return False
        try:
            value = float(text.replace(",", "."))
        except ValueError:
            value = 0.
        if math.isfinite(value) and value > 0:
            return False
        self._say(lambda: tr("Enter a positive acquisition energy in keV, for example 10.00."))
        return True

    def _refresh_inputs(self):
        self._read_notes()
        self.choose_file.setText(tr("Choose calibration…"))
        self.edit_angle.setText(tr("Review αi"))
        self.keep_angle.setText(tr("Keep entered αi"))
        self.keep_angle.setToolTip(tr(KEEP_ANGLE_TIP))
        self.confirm_angle.setText(tr("Confirm αi"))
        self.confirm_angle.setToolTip(tr("Use this αi for the frames of this folder too"))
        self.inputs.setVisible(bool(self._shown_path))
        if not self._shown_path:
            self.inputsChanged.emit("")
            return
        status = self._status()
        geometry = status.get("geometry") or {}
        replaced = None if self._busy() else self._replaced_in_analyze(status)
        if replaced:
            said = {"profile": geometry.get("instrument_profile"), "name": Path(replaced).name}
            self._say(lambda: trf(REPLACED_IN_ANALYZE, **said))
        selected = path = self._answer("calibration")
        source = status.get("profile_source") or ""
        ref = geometry.get("poni_reference") or {}
        current = ref.get("path")
        if self._needs_energy():
            name = tr("Confirm the acquisition energy in Results")
        elif path:
            if self.pending_calibration() and not self._busy():
                name = trf("Run to apply · {name}", name=_location(path))
            else:
                name = trf("Selected · {name}", name=_location(path))
        elif any(item.get("candidates") for item in (self.report or {}).get("needs_attention", [])):
            name = tr("Confirm calibration in Results before running again")
        elif geometry.get("resolved_by") == "file":
            path = source.partition(": ")[2]
            name = trf("Beside frame · {name}", name=_location(current or path) or geometry.get("instrument_profile"))
        elif geometry:
            path = source
            filename = (geometry.get("poni_reference") or {}).get("file") or source.partition(" [")[2].removesuffix("]")
            shown = _location(current or filename) or geometry.get("instrument_profile")
            origin = geometry.get("calibration_origin")
            label = (MATCHED_LABEL if geometry.get("resolved_by") == "matched" and origin in (None, "chosen")
                     else ORIGIN_LABELS.get(origin, "Profile · {name}"))
            name = trf(label, name=shown) if shown else tr("Current geometry")  # (never "None")
            if _found_beside(geometry, status.get("path"), current or ref.get("path")):
                # a profile matched by detector, read from the file beside the frame: that file
                name = trf("Beside frame · {name}", name=_location(current or ref.get("path")))
            elif (geometry.get("resolved_by") == "matched" and not (self.report or {}).get("ok")
                  and not geometry.get("profile_saved_this_session")):  # (not one the person just saved)
                name += tr(AUTOMATIC_MATCH if status.get("detector") else AUTOMATIC_MATCH_BY_SIZE)  # why it may not be
                if source.partition(" [")[0].endswith(" keV used)") and geometry.get("wavelength_A"):
                    name += trf(" · Previous override λ {value} Å", value=f"{geometry['wavelength_A']:.7g}")
        else:
            name = tr("No calibration · Search on run")
        notes, answer = self.notes_edit.toPlainText(), self._answer("incidence_deg")
        before_run = not self.report and not self._busy()
        transmission = "transmission" in (status.get("mode"), status.get("measurement"))
        peaks = bool(before_run and geometry and not self.pending_calibration()
                     and status.get("measurement") == "giwaxs" and not transmission)
        angle = reference_angle(status, notes, answer, before_run=before_run, peaks=peaks)
        if self.report and self.report.get("ok") and angle_note(self.report) and not self._other_frames():
            angle = applied_inputs(self.report).splitlines()[-1]
        if self.report and self.report.get("ok") and not self._other_frames():
            ran = self.report.get("geometry") or {}
            used = (ran.get("poni_reference") or {}).get("path")
            name = (trf("Beside frame · {name}", name=_location(used))
                    if _found_beside(ran, status.get("path"), used)
                    else _saved_profile_summary(ran, digest=False) or name)
        energy = self._answer("energy_kev")
        if energy:
            name += trf(" · Answer {value} keV", value=energy)
        prefix = name + "    |    "
        if self._expired:
            prefix = tr("Previous results expired") + "    |    " + prefix
        size_hint = ""
        preview = status.get("incidence_preview") and not transmission and not self._busy()
        if preview:
            warning = tr("Curve preview at 0° · αi unknown. Enter the logged angle above and press Enter.")
            angle = warning if _angle_source(status, notes, answer)[0] is None else warning + "\n" + angle
        elif (not transmission and not self.report and geometry.get("incidence_deg") == 0
              and _angle_source(status, notes, answer)[0] is None):
            if status.get("incidence_override") == 0:
                angle = tr("Curves at 0° · Entered")
            elif (status.get("header") or {}).get("incidence_deg") == 0:
                angle = tr("Curves at 0° · Image header")
        self.edit_angle.setVisible(not transmission)
        if transmission and self.edit_angle.isChecked():
            self.edit_angle.setChecked(False)
        if self.edit_angle.isChecked():
            self._refresh_angle_review()
        self.keep_angle.setVisible(not transmission)
        kept = self.angle_kept() if self.angle_kept is not None else status.get("incidence_locked")
        self.keep_angle.setChecked(bool(kept))  # (as the Geometry step has it now, not as the last run had it)
        self.keep_angle.setEnabled(self.keep_angle.isChecked() or _angle_source(status, notes, answer)[0] is not None)
        if transmission:
            angle = tr("Transmission · Radial q does not require αi")
        elif kept and not self.report:
            angle += "\n" + tr("Keep entered αi")
            if before_run:
                unlocked = dict(status, incidence_locked=False)
                size_hint = prefix + reference_angle(unlocked, notes, answer, before_run=True, peaks=peaks)
        if self._angle_pending and not transmission:
            angle = (tr("Enter αi from 0 to 10° with up to 3 decimal places.") if self._angle_pending == "invalid"
                     else tr("New αi not applied. Press Enter to update the curves."))
        apart = header_distance_disagreement((status.get("header") or {}).get("distance_mm"),
                                             geometry.get("distance_mm"))
        distance = ""
        if apart and geometry.get("header_distance_kept"):
            distance = "\n" + trf("Calibration kept · Current curves {used} mm · File header {header} mm (nominal)",
                                  used=apart["used"], header=apart["header"])
        elif apart:
            distance = "\n" + trf("⚠ Check distance · Current curves {used} mm · File header {header} mm",
                                  used=apart["used"], header=apart["header"])
            distance += "\n" + tr("Keep or change the calibration in the Geometry step.")
        if peaks and tr(KEEPS_ANGLE_PEAKS) not in angle:  # (said with the αi rule when that is shown)
            # Locked, on the line of Keep entered αi: never taller than the line of the rule it replaces.
            hint = (" · " if angle.endswith(tr("Keep entered αi")) else "\n") + tr(PEAKS_NOT_RUN)
            angle += hint
            if size_hint and tr(KEEPS_ANGLE_PEAKS) not in size_hint:
                size_hint += hint
        from src.gimap.shared.geometry.poni import UNVERIFIED_RINGS

        if UNVERIFIED_RINGS in source:
            distance += "\n" + tr(UNVERIFIED_RINGS)
        caution = wavelength_warning((status.get("header") or {}).get("wavelength_angstrom"), geometry.get("wavelength_A"))
        if caution:
            distance = "\n" + caution + distance
        summary = prefix + angle + distance
        self._angle_hint_size.setText(size_hint + distance if size_hint else "")
        evidence = incidence_evidence(status.get("header"), _angle_source(status, notes, answer)[0])
        angle_differs = not transmission and not self._angle_pending and evidence["header_incidence_status"] == "conflict"
        pending = self.pending_calibration()
        if pending and geometry:
            summary += "\n" + tr("Curves still use the previous geometry. Check calibration and run again.")
        carried = None if transmission else self.carried_angle()
        if carried is not None:
            summary += "\n" + trf("⚠ αi {value}° is carried over from the folder {folder}. Confirm it for these "
                                  "data, or enter another value.", value=carried[0], folder=carried[1])
        self.confirm_angle.setVisible(carried is not None)
        unsettled = apart and not geometry.get("header_distance_kept")  # a kept calibration is settled
        warn = pending or caution or unsettled or preview or angle_differs or UNVERIFIED_RINGS in source or carried
        theme.set_role(self.input_summary, "warning" if warn else None)
        self.input_summary.setText(summary)
        self.inputsChanged.emit(summary)
        # A pending choice and the applied geometry can refer to different files.
        tip = calibration_hint(self.report or {}) if not self._other_frames() else ""
        if not selected and not tip:
            tip = calibration_hint(status)
        self.input_summary.setToolTip(tip or shown_source(path) or str(name))  # (no raw key or ISO time)

    def geometry_reviewed(self) -> None:
        """Analyze settled a geometry question (Keep Calibration): the bar says so at once."""
        if not self._busy():
            self._refresh_inputs()

    def _input_changed(self):
        if self._busy():
            return
        self._angle_answered()
        if self.report and self.report.get("ok"):
            self._expire()
        self._refresh_inputs()

    def _expire(self, changed=()):
        self._reports.pop(self._shown_path, None)
        self._snapshots.pop(self._shown_path, None)
        self._expired = True
        if self.report is not None:  # the next run on this frame compares its χ²ᵣ with this one (remember_fit_before),
            self._replaced = None if changed else self.report  # unless Analyze's inputs (the cut, the mask) changed
        self.report = self.start_report = None
        self.results.hide()
        self.progress_panel.dismiss()
        if changed:
            self._say(lambda: trf("Previous results expired: {what} changed · Run again",
                                  what=", ".join(tr(part) for part in changed)))
        else:
            self._say(lambda: tr("Previous results expired · Run again"))
        self._sync_actions()
        self.invalidated.emit()

    def _snapshot(self):
        try:
            return self._automation().analysis_inputs()
        except AttributeError:  # an older workbench without an input snapshot
            return None

    def _review_inputs(self):
        report = self.report
        if report and self._other_frames() is None:
            previous = self._snapshots.get(frame_key(report.get("frame")))
            now = self._snapshot()
            if previous is not None and previous != now:
                changed = changed_parts(previous, now)
                # A run that stopped at a question (calibration candidates, the energy, αi) is answered another way
                # by what was set in Analyze since: its lines no longer describe the curves.
                if report.get("ok") or any(part in QUESTION_PARTS for part in changed):
                    self._expire(changed)
        self._refresh_inputs()
