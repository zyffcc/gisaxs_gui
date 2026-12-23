"""The questions only a person can answer, in the Results step of Analyze: one field per value a run reads.

A run that misses αi, the energy, the pixel size, the calibration or its standard asks for it here; the points
that share a value share its field (and its tooltip, with every reason). The calibration file has **…** beside
it: a file dialog that starts in the frame's folder (images of a standard and .poni files). The standard is a
choice of the four GIMaP can fit. Enter in any field runs again. Answers are kept for this session only (until
Analyze ▸ Clear or a project opens), never saved: an old αi or energy would silently change qz of new data. A
calibration answer belongs to the folder of the frame (``GuidedAnalysis`` keeps one per folder); in another folder
the last one is offered, preselected, when a run asks for the calibration (``suggest``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from PyQt5.QtCore import QDir, QEvent, QObject, Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.gimap.app.presentation.components.numeric_inputs import SafeWheelComboBox
from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.material_optics import MATERIALS, SUBSTRATES

from ..application import READABLE_IMAGE_SUFFIXES, SUPPORTED_STANDARDS
from .guided_text import OPTION_FIELDS, OPTIONAL_OPTIONS, answerable, label, listed, required
from .guided_words import words

STANDARD_LABELS = {"agbh": "AgBH", "lab6": "LaB6", "ceo2": "CeO2", "lab6_ceo2": "LaB6 + CeO2", "si": "Si", "au": "Au",
                   "al2o3": "Al2O3", "cr2o3": "Cr2O3"}
SHAPE_LABELS = {"sphere": "Spheres", "vertical_cylinder": "Upright cylinders"}
"""The particle shapes a GISAXS run can be given (``PipelineOptions.particle_shape``), as the choice names them."""
SUBSTRATE_LABELS = {key: MATERIALS[key].label for key in SUBSTRATES}
"""The substrates a GISAXS fit can be given (``PipelineOptions.substrate``), as Fitting's Model ▸ Substrate names them."""
CHOICES = {"standard": STANDARD_LABELS, "particle_shape": SHAPE_LABELS, "substrate": SUBSTRATE_LABELS}
TRANSLATED_CHOICES = ("particle_shape", "substrate")
"""The choices whose labels are words (translated); the standards are formulas."""
"""The questions answered by a choice, not typed: their keys and how the choice shows each (labels of shapes are
translated; formulas of standards are not)."""
"""What the choice of the standard shows (formulas, never translated); the run reads the key (``agbh`` …)."""
CHOOSE_TEXT = "Choose…"
NOT_KNOWN = {"particle_shape": "Not known (the network chooses)", "substrate": "Not known (no substrate in the model)"}
"""The empty choice of a field that need not be answered: what the run then does."""
OPTIONAL_TITLE = "Optional: the results stand without these. Give what you know, run again and compare χ²ᵣ:"
SHAPE_KEPT = ("The cut was fitted with one population of this shape. Choose another and run again, or Not known to "
              "let the fit choose the composition.")
SHAPE_OFFER = ("The maxima of the cut were taken for Bragg reflections of an ordered structure, so no particle model "
               "was fitted. If they come from particles after all, choose the shape and run again.")
SHAPE_FREE = ("The fit chose the particles from the network's suggestions. If you know their shape (from TEM, SEM or "
              "how they were made), choose it and run again: one population of that shape is fitted.")
"""The shape offered after any GISAXS fit that was not given one, so that it can be given with a substrate."""
SUBSTRATE_OFFER = ("The fit did not know the substrate, so it left the strength of the reflection at the surface free "
                   "(third level). Choose the substrate and run again: the four-term DWBA then computes the "
                   "reflections at the surface from it (fourth level).")
SUBSTRATE_KEPT = ("The cut was fitted on this substrate (four-term DWBA). Choose another and run again, or Not known "
                  "to fit without a substrate.")
CALIBRATION_TITLE = "Calibration File"


def candidate_prompt(attention):
    reasons = {item.get("candidate_reason") for item in attention}
    if reasons.intersection(("multiple_local", "multiple_notes")):
        return tr("Several calibrations found. Check the measurement log, then choose a file in Results.")
    return tr("These files are outside the frame folder. Check the experiment, then select a file in Results or choose another calibration.")


def candidate_summary(item: dict, path: str) -> str:
    values = item.get("candidate_details", {}).get(path, {})
    if not values:
        return ""
    parts = [f"{values['distance_mm']:g} mm"]
    if values.get("wavelength_angstrom"):
        parts.append(f"λ {values['wavelength_angstrom']:g} Å")
    if values.get("beam_center_px"):
        x, y = values["beam_center_px"]
        parts.append(trf("Beam centre ({x}, {y}) px", x=f"{x:g}", y=f"{y:g}"))
    if values.get("rotations_deg"):
        parts.append("rot1–3 " + ", ".join(f"{angle:.6g}°" for angle in values["rotations_deg"]))
    return " · ".join(parts)


def answer_text(field: QWidget) -> str:
    """What a field holds: the text typed, or the key of the choice made ("" when nothing is chosen)."""
    if isinstance(field, QComboBox):
        return str(field.currentData() or "")
    return field.text().strip()


def calibration_filters() -> str:
    """The file dialog's filters: images GIMaP can fit and .poni files first, then GIMaP calibrations, then all."""
    patterns = " ".join(f"*{suffix}" for suffix in (*READABLE_IMAGE_SUFFIXES, ".poni"))
    return ";;".join((f"{tr('Images of a standard and .poni files')} ({patterns})",
                      f"{tr('GIMaP calibration')} (*.json)", f"{tr('All files')} (*)"))


class _EnterRuns(QObject):
    """Enter on a closed drop-down runs again, as it does in a text field (an open list takes Enter itself)."""

    def __init__(self, run: Callable[[], None], parent: QObject):
        super().__init__(parent)
        self._run = run

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        if event.type() == QEvent.KeyPress and event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self._run()
            return True
        return False


class AnswerForm(QFrame):
    """The fields for the questions of the last run, the answers given before, and Run Again."""

    edited = pyqtSignal()
    runRequested = pyqtSignal()
    """Run Again, or Enter in a field."""

    def __init__(self, folder: Callable[[], str], parent: Optional[QWidget] = None):
        """``folder()``: the folder of the frame shown, where the calibration file dialog starts."""
        super().__init__(parent)
        self.setObjectName("guidedQuestions")
        self.setProperty("gimapInfoCard", True)
        self._folder = folder
        self.suggestion: Optional[tuple[str, Optional[str]]] = None
        """(calibration file, name of the folder it was used for, ``None`` when it comes from a saved profile):
        offered, preselected, when a run asks for the calibration of a frame in another folder; never used without
        that click."""
        self.fields: dict[str, QWidget] = {}
        """The field of every question shown (a ``QLineEdit``, or a ``QComboBox`` for the standard)."""
        self.answers: dict[str, str] = {}
        """Answers of earlier rounds: kept when the next question replaces the fields."""
        self._attention: list = []
        layout = QVBoxLayout(self)
        self.title_label = label(tr("Only you can answer these — then run again:"), self, bold=True)
        layout.addWidget(self.title_label)
        self.form = QFormLayout()
        self.form.setRowWrapPolicy(QFormLayout.WrapAllRows)  # each title above its field: the narrow step panel's width for a path
        layout.addLayout(self.form)
        self.again_button = QPushButton(tr("Run Again with These Answers"), self)
        self.again_button.setObjectName("guidedAgainButton")
        self.again_button.setToolTip(tr("Or press Enter in any of the fields"))
        layout.addWidget(self.again_button, 0, Qt.AlignLeft)
        self.answers_label = label("", self, role="muted")
        layout.addWidget(self.answers_label)
        self.suggestion_label = label("", self, role="warning")
        self.suggestion_label.setObjectName("guidedSuggestedCalibration")
        self.suggestion_label.hide()
        layout.insertWidget(layout.indexOf(self.again_button), self.suggestion_label)
        self.again_button.clicked.connect(self.runRequested)
        self.hide()

    # -- the answers --------------------------------------------------------------------------

    def remember(self) -> None:
        """Keep what the fields hold now (clearing a calibration or energy withdraws it)."""
        for option, field in self.fields.items():
            text = answer_text(field)
            if text:
                self.answers[option] = text
            elif option in ("calibration", "energy_kev", "particle_shape", "substrate"):  # Choose… withdraws it
                self.answers.pop(option, None)

    def clear(self) -> None:
        """No fields (the answers stay)."""
        while self.form.rowCount():
            self.form.removeRow(0)
        self.fields.clear()
        self.answers_label.setText("")
        self.suggestion_label.hide()
        self.hide()

    def forget(self) -> None:
        """Analyze ▸ Clear or a project: no fields and no answers (an old αi would override a project's own)."""
        self.answers.clear()
        self.suggestion = None
        self._attention = []
        self.clear()

    @staticmethod
    def _select_candidate(target, path):
        if path:
            target.setText(path)

    def _offered(self, item: dict) -> list:
        """The candidates of a calibration question, with the suggested file first when the run asks to choose
        among files outside the frame's folder (several files beside the frame are not overruled by it)."""
        candidates = list(item.get("candidates") or ())
        if self.suggestion is None or item.get("candidate_reason") in ("multiple_local", "multiple_notes"):
            return candidates
        path = self.suggestion[0]
        return [path] + [other for other in candidates if other != path]

    def show_questions(self, attention, shape: str = "", substrate_level=None, ordered: bool = False) -> None:
        """One field per value the run asks for (``answerable``), filled with the answer given before. ``shape``: the
        particle shape the run's fit was given, whose field stays so that it can be changed or withdrawn; ``ordered``:
        the run named an ordered structure and fitted no particles, and the shape is offered; after any other GISAXS
        fit (``substrate_level`` given) the shape is offered too (``SHAPE_FREE``).
        ``substrate_level``: the level of a GISAXS fit; at the third (both angles, no substrate) the substrate is
        offered, and a substrate given here keeps its field at the fourth."""
        self.remember()
        self.clear()
        self._attention = list(attention or ())
        why = SHAPE_KEPT if shape else SHAPE_OFFER if ordered else SHAPE_FREE if substrate_level is not None else ""
        if why and not any(item.get("option") == "particle_shape" for item in self._attention):
            self._attention.append({"item": "particle shape", "option": "particle_shape", "hint": "", "why": why})
        if not any(item.get("option") == "substrate" for item in self._attention) and (
                substrate_level == 3 or (substrate_level == 4 and self.answers.get("substrate"))):
            self._attention.append({"item": "substrate", "option": "substrate", "hint": "",
                                    "why": SUBSTRATE_KEPT if substrate_level == 4 else SUBSTRATE_OFFER})
        if any(item.get("candidates") for item in self._attention):
            self.title_label.setText(tr("Check the log and choose a calibration"))
            self.again_button.setText(tr("Apply and Run Analysis"))
        elif answerable(self._attention) and not required(self._attention):
            self.title_label.setText(tr(OPTIONAL_TITLE))
            self.again_button.setText(tr("Run Again with These Answers"))
        else:
            self.title_label.setText(tr("Only you can answer these — then run again:"))
            self.again_button.setText(tr("Run Again with These Answers"))
        for item in answerable(self._attention):
            option = item["option"]
            title, placeholder = OPTION_FIELDS[option]
            field, shown = self._field(option, placeholder)
            field.setObjectName(f"guidedAnswer_{option}")
            asked = [point for point in self._attention if point.get("option") == option]
            field.setToolTip("\n\n".join(
                f"{words(point.get('why'))}\n{words(point.get('hint'))}".strip() for point in asked))
            candidates = self._offered(item) if option == "calibration" else None
            if option == "calibration":
                self._suggest_into(field, candidates)
            if candidates:
                choices = SafeWheelComboBox(self)
                choices.setObjectName("guidedCandidates")
                choices.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
                choices.addItem(tr("Choose a matching file…"), "")
                for path in candidates:
                    summary = candidate_summary(item, path)
                    title_text = f"{Path(path).parent.name}/{Path(path).name}"
                    choices.addItem(f"{title_text} · {summary}" if summary else title_text, path)
                    choices.setItemData(choices.count() - 1, (path + "\n" + summary).strip(), Qt.ToolTipRole)
                choices.setCurrentIndex(max(0, choices.findData(field.text())))
                choices.activated.connect(lambda index, box=choices, target=field:
                                          self._select_candidate(target, box.itemData(index)))
                field.textChanged.connect(lambda text, box=choices: box.setCurrentIndex(max(0, box.findData(text))))
                choices.setToolTip(tr("Check the full path against the measurement log before choosing a file."))
                self.form.addRow(choices)
            self.form.addRow(tr(title), shown)  # built after the window was translated
            reasons = [words(point.get("why")) for point in asked if point.get("why")]
            if reasons and option not in OPTIONAL_OPTIONS:  # why the results wait for it, under the field (an
                # optional offer keeps its reason in the tooltip: it comes with every fit)
                reason = label("\n".join(dict.fromkeys(reasons)), self, role="muted")
                reason.setObjectName(f"guidedReason_{option}")
                self.form.addRow(reason)
            self.fields[option] = field
        self._show_earlier_answers()
        self.setVisible(bool(self.fields))

    def _suggest_into(self, field: QLineEdit, candidates) -> bool:
        """Preselect the suggested calibration in an empty calibration field and say where it was used."""
        offered = self.suggestion is not None and not field.text() and (
            not candidates or candidates[0] == self.suggestion[0])
        if offered:
            path, folder = self.suggestion
            field.setText(path)
            self.suggestion_label.setText(trf(
                "Preselected: {name}, the calibration used for the folder {folder}. Check that it belongs to this "
                "measurement, then apply.", name=Path(path).name, folder=folder) if folder else trf(
                "Preselected: {name}, the calibration of the last automatic analysis with this detector. Check "
                "that it belongs to this measurement, then apply.", name=Path(path).name))
        self.suggestion_label.setVisible(offered)
        return offered

    def withdraw_energy(self) -> None:
        """A new note may describe a different acquisition."""
        if "energy_kev" in self.fields:
            self.fields["energy_kev"].clear()
        if self.answers.pop("energy_kev", None) is not None:
            self._show_earlier_answers()

    def _show_earlier_answers(self) -> None:
        given = [f"{tr(OPTION_FIELDS[key][0])}: {self._shown_answer(key, value)}" for key, value in self.answers.items()
                 if key in OPTION_FIELDS and key not in self.fields]
        self.answers_label.setText(trf("Your earlier answers are kept: {answers}", answers=listed(given, "; ")) if given else "")

    def refresh_language(self) -> None:
        """The titles, tooltips and choices again in the interface language; what is typed stays."""
        self.title_label.setText(tr("Only you can answer these — then run again:"))
        self.again_button.setText(tr("Run Again with These Answers"))
        self.again_button.setToolTip(tr("Or press Enter in any of the fields"))
        if self.fields or self.answers_label.text():
            hidden = self.isHidden()  # put away with the results of another file: it stays so
            typed = {option: answer_text(field) for option, field in self.fields.items()}
            self.show_questions(self._attention)
            for option, text in typed.items():  # a field emptied on purpose stays empty
                field = self.fields.get(option)
                if isinstance(field, QLineEdit):
                    field.setText(text)
            if hidden:
                self.hide()

    @staticmethod
    def _shown_answer(option: str, value: str) -> str:
        if option in TRANSLATED_CHOICES:
            return tr(CHOICES[option].get(value, value))
        return STANDARD_LABELS.get(value, value) if option == "standard" else value

    # -- the fields ---------------------------------------------------------------------------

    def _field(self, option: str, placeholder: str) -> tuple[QWidget, QWidget]:
        """(the field that holds the answer, what the form shows: the field, or the field with its …)."""
        if option in CHOICES:
            choice = QComboBox(self)
            choice.addItem(tr(NOT_KNOWN.get(option, CHOOSE_TEXT)), "")
            for key in (SUPPORTED_STANDARDS if option == "standard" else CHOICES[option]):
                shown = CHOICES[option].get(key, key)
                choice.addItem(tr(shown) if option in TRANSLATED_CHOICES else shown, key)
            choice.setCurrentIndex(max(0, choice.findData(self.answers.get(option, ""))))
            choice.installEventFilter(_EnterRuns(self.runRequested.emit, choice))
            return choice, choice
        field = QLineEdit(self)
        field.setPlaceholderText(tr(placeholder))
        field.setText(self.answers.get(option, ""))
        field.returnPressed.connect(self.runRequested)
        field.textChanged.connect(self.edited)
        if option != "calibration":
            return field, field
        row = QWidget(self)
        line = QHBoxLayout(row)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(4)
        line.addWidget(field, 1)
        browse = QToolButton(row)
        browse.setObjectName("guidedBrowseCalibration")
        browse.setText("…")
        browse.setToolTip(tr("Choose the calibration file: an image of a standard or a .poni file "
                             "(the dialog starts in the frame's folder)"))
        browse.clicked.connect(lambda: self.browse_calibration(field))
        line.addWidget(browse)
        return field, row

    def browse_calibration(self, field: QLineEdit) -> str:
        """A file dialog for the calibration that starts where the typed path is, else in the frame's folder."""
        path, _chosen = QFileDialog.getOpenFileName(
            self, tr(CALIBRATION_TITLE), self._start_folder(field.text().strip()), calibration_filters())
        if path:
            field.setText(QDir.toNativeSeparators(path))
            field.setFocus()
        return path or ""

    def _start_folder(self, typed: str) -> str:
        if typed:
            folder = Path(typed) if Path(typed).is_dir() else Path(typed).parent
            if folder.is_dir():
                return str(folder)
        try:
            return str(self._folder() or "")
        except Exception:  # no frame shown: the dialog's own start
            return ""


__all__ = ["AnswerForm", "CHOOSE_TEXT", "NOT_KNOWN", "OPTIONAL_TITLE", "STANDARD_LABELS", "answer_text",
           "calibration_filters"]
