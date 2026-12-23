"""Rank Phases: rank the CIFs of a folder and the common phases against the peaks of the frame, add the best."""

from __future__ import annotations

from pathlib import Path
from threading import Event
from typing import Optional

from PyQt5.QtCore import Qt, QTimer, QUrl
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import QDialog, QFileDialog, QTableWidgetItem

from src.gimap.app.presentation.components import show_toast
from src.gimap.app.presentation.i18n import language_changed, tr, trf

from ..application.export_record import export_stem
from ..application.phase_ranking import (
    ALL_EXPLAINED, NO_PEAKS, RANK_PEAKS, TRUNCATED, candidate_sources, frame_peaks, rank_phases, ranking_record,
)
from ..domain.crystal.phase_library import is_library_source, library_phase
from .views.phase_ranking_view import PhaseRankingView

NO_FRAME = "Open a GIWAXS frame first: the phases are ranked against the peaks of its I(q)."
NO_SOURCES = "Choose a folder of CIF files, or include the common phases."
LISTING = "Looking for CIF files in the folder …"
RANKING = "Ranking: {done} of {total} phases read …"
STOPPED = "Stopped."
RANKED = ("{n} phases ranked against {k} peaks of I(q), {low}–{high} Å⁻¹: those fitted among its {cap} most prominent "
          "maxima, more than the peak table of Results fits by default.")
RANKED_REST = ("{n} phases ranked against the {k} of {found} peaks of I(q) ({low}–{high} Å⁻¹) that {phases} leave "
               "unexplained.")
EXPLAINS = "{n} of {total} peaks ({share} of their area)"
EXPLAINS_TIP = ("{text}: the share of the summed area of the peaks of I(q) that this phase's rings explain. It ranks "
                "the phases; it is not an amount of the phase (structure factors, multiplicities and texture differ "
                "between phases).")
SEEN = "{share} seen"
SEEN_RINGS = "{share} of its rings seen (no intensities)"
NOT_SEEN = "; not seen: {rings}"
MORE = " (+{n} more)"
NO_RING = "no ring in the q range"
CHANCE = "≈ {n} (p = {p})"
CHANCE_SMALL = "≈ {n} (p < 0.001)"
CHANCE_AMONG = "≈ {n} ({p}; {family} among the {trials} phases)"
COINCIDENCE = "could be chance: rings at random explain as many peaks with probability {p}"
COINCIDENCE_AMONG = ("could be chance: among the {trials} phases ranked, one explains as many peaks at random with "
                     "probability {family} ({p} for this phase alone)")
GIVEN = "given {first}: explains {n} of the {left} peaks it leaves ({p})"
GIVEN_AMONG = "given {first}: explains {n} of the {left} peaks it leaves ({p}; {family} among the {trials} phases)"
"""With p_N over the peaks left (the phases ranked after the first): a small p there can still be chance."""
GIVEN_NONE = "given {first}: explains none of the {left} peaks it leaves"
CHANCE_ALONE = ("alone it could be chance ({p}), but it explains {n} of the {left} peaks {first} leaves "
                "({after}): add {first} and rank again to check")
CHANCE_ALONE_AMONG = ("alone it could be chance ({p}), but it explains {n} of the {left} peaks {first} leaves "
                      "({after}; {family} among the {trials} phases): add {first} and rank again to check")
COMMON_PHASE = "common phase"
ADDED = "Added {names} to the phases."
ALREADY = "Already in the phases: {names}."
ADDED_ALREADY = "Added {names} to the phases. Already in the phases: {already}."
SAVED = "Saved {name} and its record."
SHOWN_MISSING = 4
"""Strong rings named in the cell; all of them in its tooltip."""
PEAKS_SELECT = "Select phases in the table to see which peaks of I(q) they explain."
PEAKS_EXPLAINED = "{name} explains q = {qs} Å⁻¹"
PEAKS_NONE = "{name} explains none of the peaks"
PEAKS_LEFT = "Not explained by the selected phases: q = {qs} Å⁻¹"
PEAKS_ALL = "The selected phases explain every peak ranked against."


def _probability(p: float) -> str:
    return f"{p:.2g}"


def _p(p: float) -> str:
    """“p = 0.015”, or “p < 0.001” (no “p = 5e-05”)."""
    return "p < 0.001" if p < 0.001 else f"p = {p:.2g}"


def _chance_note(score) -> str:
    """Why a phase could be chance: its p, and p_N among the phases ranked together (``PhaseScore.family_p``)."""
    trials = getattr(score, "trials", 1)
    if trials > 1:
        return trf(COINCIDENCE_AMONG, trials=trials, family=_probability(score.family_p), p=_p(score.chance_p))
    return trf(COINCIDENCE, p=_probability(score.chance_p))


def _chance_cell(score) -> str:
    trials = getattr(score, "trials", 1)
    if trials > 1 and score.family_p >= 0.001:
        return trf(CHANCE_AMONG, n=f"{score.chance:.1f}", p=_p(score.chance_p),
                   family=_probability(score.family_p), trials=trials)
    if score.chance_p < 0.001:
        return trf(CHANCE_SMALL, n=f"{score.chance:.1f}")
    return trf(CHANCE, n=f"{score.chance:.1f}", p=_probability(score.chance_p))


def _given_notes(entry) -> list[str]:
    """Whether the phase could be chance, and what it explains of the peaks the first phase leaves: a minor phase
    that is chance among all the peaks can stand out among those (``rank_phases``)."""
    score, given = entry.score, entry.given_score
    if given is None:
        return [_chance_note(score)] if score.coincidence else []
    values = dict(first=entry.given, n=len(given.explained), left=entry.given_peaks)
    trials = getattr(given, "trials", 1)
    among = trials > 1 and getattr(given, "family_p", 1.0) >= 0.001  # (p_N over the peaks left, ``GIVEN_AMONG``)
    if score.coincidence and given.explained and not given.coincidence:
        if among:
            return [trf(CHANCE_ALONE_AMONG, p=_p(score.chance_p), after=_p(given.chance_p),
                        family=_probability(given.family_p), trials=trials, **values)]
        return [trf(CHANCE_ALONE, p=_p(score.chance_p), after=_p(given.chance_p), **values)]
    notes = [_chance_note(score)] if score.coincidence else []
    if given.explained:
        notes.append(trf(GIVEN_AMONG, p=_p(given.chance_p), family=_probability(given.family_p), trials=trials,
                         **values) if among else
                     trf(GIVEN, p=_p(given.chance_p), **values))
    elif score.explained:
        notes.append(trf(GIVEN_NONE, first=entry.given, left=entry.given_peaks))
    return notes


class PhaseRankingDialog(QDialog, PhaseRankingView):
    """Needs the Phases window (``panel``: its ``model``, ``_changed`` and the page's ``tasks`` and ``view_model``)."""

    def __init__(self, panel):
        super().__init__(panel)
        self.setWindowFlag(Qt.Tool, True)
        self._panel = panel
        self._results = []
        self._frame = None
        self._record_inputs: dict = {}
        self._cancel: Optional[Event] = None
        self._progress = {"listing": False, "done": 0, "total": 0}
        self._status: list[tuple[str, dict]] = []
        self._listed = False
        self.setup_ranking_view(self)
        frame = panel._page.view_model.current_path
        self.folder_picker.set_path(getattr(panel, "_rank_folder", "") or (str(Path(frame).parent) if frame else ""))
        self.sync_phases()
        self.folder_picker.browseRequested.connect(self._choose_folder)
        self.rank_button.clicked.connect(self._rank_or_stop)
        self.ranking_table.itemSelectionChanged.connect(self._selection_changed)
        self.add_ranked_button.clicked.connect(self._add_selected)
        self.save_ranking_button.clicked.connect(self._save)
        self.ranking_buttons.rejected.connect(self.close)
        self._timer = QTimer(self)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._show_progress)
        language_changed().connect(self._language)
        self.destroyed.connect(lambda *_: _disconnect(self._language))

    def sync_phases(self) -> None:
        """The rest option follows the phases shown in the Phases window (checked when the first is shown)."""
        listed = any(spec.visible for spec in self._panel.model.phases)
        self.rest_check.setEnabled(listed)
        if listed != self._listed:
            self.rest_check.setChecked(listed)
        self._listed = listed

    def _set_status(self, template: str, **values) -> None:
        self._show_status([(template, values)])

    def _show_status(self, parts: list[tuple[str, dict]]) -> None:
        """Sentences (template, values), translated now and again when the language changes."""
        self._status = list(parts)
        self.ranking_status.setText(" ".join(trf(text, **values) if values else tr(text) for text, values in parts))

    def _language(self, *_args) -> None:
        self._show_status(self._status)
        if self._frame is not None:
            self._fill()

    # -- running ----------------------------------------------------------------------------------------------------

    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, tr("Folder of CIF Files"), self.folder_picker.path())
        if folder:
            self.folder_picker.set_path(folder)

    def _rank_or_stop(self) -> None:
        if self._cancel is not None:
            self._stop()
            return
        analysis = self._panel._page.view_model.state.analysis
        if analysis is None or getattr(analysis, "kind", None) != "giwaxs" or analysis.reduction is None:
            self._set_status(NO_FRAME)
            return
        folder = self.folder_picker.path()
        if folder and not Path(folder).is_dir():
            self._set_status("No folder {folder}.", folder=folder)
            return
        library = self.library_check.isChecked()
        if not folder and not library:
            self._set_status(NO_SOURCES)
            return
        self._panel._rank_folder = folder
        self.sync_phases()
        specs = tuple(self._panel.model.phases) if self.rest_check.isEnabled() and self.rest_check.isChecked() else ()
        cancelled = self._cancel = Event()
        self._progress = progress = {"listing": bool(folder), "done": 0, "total": 0}

        def stopped():
            if cancelled.is_set():
                raise InterruptedError("Cancelled")

        def check_cancel():
            stopped()
            progress["done"] += 1

        def work():
            candidates = candidate_sources(Path(folder) if folder else None, library, stopped)
            progress.update(listing=False, total=len(candidates.sources))
            frame = frame_peaks(analysis, specs)
            results = rank_phases(candidates.sources, frame, check_cancel) if frame.peaks else []
            return frame, results, candidates

        self._record_inputs = {"analysis": analysis, "folder": folder, "library": library}
        self.rank_button.setText(tr("Stop"))
        self._show_progress()
        self._timer.start()
        self._panel._page.tasks.submit("phase_ranking", work, on_done=self._ranked, on_error=self._failed)

    def _show_progress(self) -> None:
        if self._cancel is None:
            return
        progress = self._progress
        if progress["listing"]:
            self._set_status(LISTING)
        else:
            self._set_status(RANKING, done=min(progress["done"], progress["total"]), total=progress["total"])

    def _finished(self) -> None:
        self._cancel = None
        self._timer.stop()
        self.rank_button.setText(tr("Rank"))

    def _stop(self) -> None:
        if self._cancel is not None:
            self._cancel.set()
        self._panel._page.tasks.cancel("phase_ranking")
        self._finished()
        self._set_status(STOPPED)

    def _failed(self, message, _details) -> None:
        self._finished()
        self._set_status(str(message))

    def _ranked(self, result) -> None:
        self._finished()
        frame, self._results, candidates = result
        self._frame = frame
        self._record_inputs.update(cif_total=candidates.cif_total, cif_read=candidates.cif_read)
        if not candidates.sources:
            self._set_status(NO_SOURCES)
        elif not frame.peaks:
            self._set_status(ALL_EXPLAINED if frame.found else NO_PEAKS)
        else:
            low, high = (f"{value:.3g}" for value in frame.q_range)
            values = {"n": len(self._results), "k": len(frame.peaks), "low": low, "high": high, "cap": RANK_PEAKS}
            template = RANKED
            if frame.listed:
                template = RANKED_REST
                values.update(found=frame.found, phases=", ".join(frame.listed))
            parts = [(template, values)]
            if candidates.truncated:
                parts.append((TRUNCATED, {"kept": candidates.cif_read, "total": candidates.cif_total}))
            self._show_status(parts)
        self._fill()

    # -- the table --------------------------------------------------------------------------------------------------

    def _fill(self) -> None:
        peaks = len(self._frame.peaks) if self._frame is not None else 0
        table = self.ranking_table
        table.setRowCount(len(self._results))
        for row, entry in enumerate(self._results):
            score = entry.score
            notes = [trf(entry.note, **dict(entry.note_values)) if entry.note_values else tr(entry.note)
                     ] if entry.note else []
            cells = [entry.name, "—", "—", "—", "—"]
            tips = {}
            if score is not None:
                cells[1] = trf(EXPLAINS, n=len(score.explained), total=peaks,
                               share=f"{100.0 * score.explained_share:.0f} %")
                tips[1] = trf(EXPLAINS_TIP, text=cells[1])
                if score.seen_share is None:
                    cells[2] = tr(NO_RING)
                else:
                    share = f"{100.0 * score.seen_share:.0f} %"
                    cells[2] = trf(SEEN if score.intensities else SEEN_RINGS, share=share)
                    if score.strong_missing:
                        tips[2] = cells[2] + trf(NOT_SEEN, rings=", ".join(score.strong_missing))
                        cells[2] += trf(NOT_SEEN, rings=", ".join(score.strong_missing[:SHOWN_MISSING]))
                        if len(score.strong_missing) > SHOWN_MISSING:
                            cells[2] += trf(MORE, n=len(score.strong_missing) - SHOWN_MISSING)
                cells[3] = _chance_cell(score)
                if score.relative_d is not None:
                    cells[4] = f"{100.0 * score.relative_d:+.2f} %"
                notes.extend(_given_notes(entry))
            library = is_library_source(entry.source)
            cells += ["; ".join(notes), tr(COMMON_PHASE) if library else Path(entry.source).name]
            for column, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setToolTip(entry.source if column in (0, 6) else tips.get(column, text))
                table.setItem(row, column, item)
        self.save_ranking_button.setEnabled(bool(self._results))
        self._selection_changed()

    def _selected_rows(self) -> list[int]:
        model = self.ranking_table.selectionModel()
        rows = sorted({index.row() for index in model.selectedRows()}) if model else []
        return [row for row in rows if row < len(self._results) and self._results[row].score is not None]

    def _selection_changed(self) -> None:
        rows = self._selected_rows()
        self.add_ranked_button.setEnabled(bool(rows))
        self._show_explained(rows)

    def _show_explained(self, rows: list[int]) -> None:
        """The peaks each selected phase explains, and those none of them does: the peak a candidate leaves is the
        one to look for in the next."""
        peaks = self._frame.peaks if self._frame is not None else ()
        label = self.ranking_peaks_label
        if not peaks or not self._results:
            label.clear()
            label.hide()
            return
        label.show()
        if not rows:
            label.setText(tr(PEAKS_SELECT))
            return

        def listed(indices) -> str:
            return ", ".join(f"{peaks[i].q:.3f}" for i in sorted(indices))

        lines, explained = [], set()
        for row in rows:
            entry = self._results[row]
            found = {i for i in entry.score.explained if i < len(peaks)}
            explained |= found
            lines.append(trf(PEAKS_EXPLAINED, name=entry.name, qs=listed(found)) if found
                         else trf(PEAKS_NONE, name=entry.name))
        left = set(range(len(peaks))) - explained
        lines.append(trf(PEAKS_LEFT, qs=listed(left)) if left else tr(PEAKS_ALL))
        label.setText("\n".join(lines))

    def _add_selected(self) -> None:
        added, already, index = [], [], None
        model = self._panel.model
        present = {_source_key(spec.source) for spec in model.phases if spec.source}
        for row in self._selected_rows():
            entry = self._results[row]
            if _source_key(entry.source) in present:
                already.append(entry.name)
                continue
            index = model.add_cif(entry.source)
            if is_library_source(entry.source):
                model.replace(index, name=tr(library_phase(entry.source).name))
            present.add(_source_key(entry.source))
            added.append(model.phases[index].name)
        if index is not None:
            self._panel._changed(select=index)
        if added and already:
            self._set_status(ADDED_ALREADY, names=", ".join(added), already=", ".join(already))
        elif added:
            self._set_status(ADDED, names=", ".join(added))
        elif already:
            self._set_status(ALREADY, names=", ".join(already))
        self.sync_phases()

    # -- saving -----------------------------------------------------------------------------------------------------

    def _save(self) -> None:
        if self._frame is None or not self._results:
            return
        inputs = self._record_inputs
        analysis = inputs.get("analysis")
        page = self._panel._page
        folder = page.export_target() or page.view_model.last_export_folder() or Path.home()
        stem = export_stem(analysis) if analysis is not None else "phases"
        path, _ = QFileDialog.getSaveFileName(self, tr("Save Phase Ranking"),
                                              str(Path(folder) / f"{stem}_phase_ranking.csv"), tr("CSV files (*.csv)"))
        if not path:
            return
        record = ranking_record(self._frame, self._results, analysis=analysis, folder=inputs.get("folder"),
                                library=inputs.get("library", False), cif_total=inputs.get("cif_total", 0),
                                cif_read=inputs.get("cif_read"))
        try:
            saved = page.view_model.write_phase_ranking(Path(path), record)
        except (OSError, ValueError) as error:
            show_toast(self, str(error), level="error")
            return
        show_toast(self, trf(SAVED, name=saved.name), level="ok",
                   action=(tr("Open Folder"), lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(saved.parent)))))

    def closeEvent(self, event):  # noqa: N802 - Qt API
        if self._cancel is not None:
            self._stop()
        super().closeEvent(event)


def _source_key(source: str) -> str:
    if is_library_source(source):
        return source
    try:
        return str(Path(source).resolve()).lower()
    except OSError:
        return str(source).lower()


def _disconnect(slot) -> None:
    try:
        language_changed().disconnect(slot)
    except (TypeError, RuntimeError):
        pass


__all__ = ["PhaseRankingDialog"]
