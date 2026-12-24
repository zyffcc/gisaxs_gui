"""Automatic analysis results for the current frame, rebuilt when the language changes.

From the top: the outcome line with Save Report…, the answer at a glance (``guided_glance``: a few values with a mark
each) and the points to check; then the data the answer rests on (the GISAXS fit and its solutions, or the GIWAXS
peak table) and the series; everything else (where the inputs came from, the cut, the rings in words, the checks and
the q map, the geometry and the full text) under **Details**, closed until opened.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Optional

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from src.gimap.app.presentation.components import AdvancedSection
from src.gimap.app.presentation.i18n import DEFAULT_LANGUAGE, apply_to, current_language, tr, trf

from src.gimap.shared.numbers import applied_angle, format_number

from ..application.calibration_report import geometry_estimates
from ..application.giwaxs_checks import peak_notes
from ..application.report_numbers import peak_value
from ..application import found_by_search, ring_overlays, series_changes
from ..application.peak_status import comparison_problem, search_problem
from ..application.powder_procedure import resolution_refusal
from ..application.giwaxs_summary import result_lines, review_count
from .guided_details import PeakDetails, SolutionDetails, method_text
from .guided_gisaxs import GisaxsResults, report_warning
from .guided_glance import GlanceCard, ToCheck, giwaxs_rows, gisaxs_rows, powder_rows, short_title
from .guided_inputs import applied_inputs, calibration_hint, check_angle, transmission_geometry, wavelength_warning
from .guided_outcome import (
    GEOMETRY_DECISIONS,
    SEARCHED_ABOVE,
    SEARCHED_NOTE,
    automatic_outcome,
    change_text,
    decision_line,
    decision_text,
    point_text,
    searched_note,
    sentence,
    source_text,
    technique_line,
)
from .guided_questions import candidate_prompt, candidate_summary
from .guided_report import report_markdown
from .peak_copy import export_folder, peak_actions
from .guided_tables import PEAK_LEGEND, SIZE_NEXT, SIZE_NEXT_TRANSMISSION, peak_table, selected_row
from .guided_text import (
    GOOD,
    NOTE,
    WARN,
    ScaledPixmapLabel,
    badge,
    clear_layout,
    coverage_notes,
    giwaxs_summary,
    label,
    required,
    ring_summary,
    table,
    to_check,
)
from .guided_words import words

PEAK_MAP_PX = 460
Q_MAP_PX = 520
FRAME_ACTIONS = ("guidedSavePeaks", "guidedCopyPeaks", "guidedRefineFit", "guidedRefineLognormal", "guidedSaveReport",
                 "guidedCompareButton")
"""Buttons that act on the frame shown in Analyze: off while the results are another frame's (with Show in Fitting)."""
SERIES_HEADERS = (("q (Å⁻¹)", ""), ("at the start", "Frames 1–10 summed."), ("at the end", "The frames in the results above."),
                  ("change", "Reliable peaks only. Peaks closer than half their width are the same line; it shifted if it "
                             "moved by more than 0.3 % in q. \"weak\": a tentative peak."))
PEAKS_TIP = ("To index the measured peaks, add candidate phases in Phases, then run the automatic analysis. "
             "Hover over an hkl to see other reflections within the assignment window.")
Q_MAP_TIP = ("The analysed rings on the q map: solid white = measured, orange = in a shadow, red dashed = not measured "
             "(detector gaps, the missing wedge next to qz).")
DETAILS_TIP = ("How the selected row was fitted: the fit on its points, every parameter with its error, the settings "
               "and warnings")
SAVE_TIP = "A web page with the pictures (opens in any browser), or the text as Markdown."
STOPPED_PEAKS = ("Stopped by you after {done} steps: what was found so far is below ({peaks} peaks, {rings} rings "
                 "analysed).")
STOPPED = "Stopped by you after {done} steps: what was found so far is below."
MORE_TIP = ("Where the inputs came from, the cut, every ring in words, the checks with the q map, the geometry and "
            "the full text of the report")


def _heading(text: str, parent: QWidget) -> QLabel:
    heading = QLabel(tr(text), parent)
    heading.setProperty("gimapInspectorTitle", True)
    return heading


CAPPED = ("The {cap} most prominent of {candidates} candidate peaks were fitted; {kept} of them gave a peak and are "
          "in the table (many candidates merge or fail when fitted). The other candidates are not in the table, the "
          "phases or the rings.")
MORE_PEAKS_BUTTON = "Fit the {n} Most Prominent"
MORE_PEAKS_TIP = "Runs the automatic analysis again on this frame, fitting up to {n} peaks (slower)."
MORE_PEAKS_MOST = 60
"""Fit More Peaks asks for twice the cap (at least 12 more), at most this many."""
USE_RESOLUTION = "Use as Instrument Resolution"
USE_RESOLUTION_TIP = (
    "Fit Peaks in a Window (Analyze menu) then removes these widths, interpolated in q, from the peaks of frames "
    "measured with the same distance, wavelength and pixel size, and offers them in later sessions for such frames. "
    "Use it on a calibrant of large crystallites (LaB₆, Si, CeO₂). The widths are those of the fitted shape (a "
    "pseudo-Voigt where the Gaussian misses the tails), as Fit Peaks fits them."
)


class GuidedResultsPanel(QWidget):
    compareRequested = pyqtSignal()
    saveRequested = pyqtSignal()
    savePeaksRequested = pyqtSignal()
    copyPeaksRequested = pyqtSignal()
    refineRequested = pyqtSignal()
    """GISAXS: open the prepared curve in Fitting."""
    details_open = False
    """Whether Fit details are open: kept for the next report (a person who opened them wants them)."""
    more_open = False
    """Whether Details are open: kept for the next report, as Fit details."""
    solutionRequested = pyqtSignal(dict)
    """GISAXS: … with the selected solution drawn (``guided_details.candidate_row``)."""
    resolutionRequested = pyqtSignal()
    """Powder rings: take their widths as the instrument's resolution (Use as Instrument Resolution)."""
    morePeaksRequested = pyqtSignal(int)
    """Run again fitting up to this many candidate peaks (the cap cut the list)."""

    def __init__(self, automation: Callable[[], object], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("guidedResults")
        self._automation = automation
        self.report: Optional[dict] = None
        self.start_report: Optional[dict] = None
        self.peak_table = None
        self.peak_details: Optional[AdvancedSection] = None
        self.peak_map: Optional[QLabel] = None
        self.q_map: Optional[QLabel] = None
        self.gisaxs: Optional[GisaxsResults] = None
        self.actions_enabled = True
        """Whether the buttons that act on the frame in Analyze work (off while another frame is shown)."""
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(0, 0, 0, 0)
        self.layout_.setSpacing(10)
        self.hide()

    # -- the whole report -------------------------------------------------------------

    def show_report(self, report: dict, start_report: Optional[dict] = None) -> None:
        self.report, self.start_report = report, start_report
        self._dispose()
        clear_layout(self.layout_)
        self.peak_table = self.peak_details = self.peak_map = self.q_map = self.gisaxs = None
        self._incidence_label = None
        analysed = report.get("ok") and report.get("procedure") != "geometry"  # else the geometry is the result
        self._outcome(report)  # first: its line is the tab's first text
        self.more = AdvancedSection(tr("Details"), tr(MORE_TIP), self, expanded=GuidedResultsPanel.more_open)
        self.more.setObjectName("guidedMore")
        self.more.expandedChanged.connect(lambda on: setattr(GuidedResultsPanel, "more_open", bool(on)))
        with self._into(self.more.content_layout):
            self._provenance(report)
        if report.get("procedure") == "gisaxs":
            if report.get("ok"):
                self.gisaxs = GisaxsResults(report, self, details=lambda: self._details_section("guidedFitDetailsSection"),
                                            aside=self.more.content_layout, folder=lambda: export_folder(self, report))
                self.gisaxs.refineRequested.connect(self.refineRequested)
                self.gisaxs.solutionRequested.connect(self.solutionRequested)
                self.layout_.addWidget(self.gisaxs)
        elif report.get("peaks"):
            self._peaks(report)
        frames = report.get("frames") or {}
        if report.get("ok") and int(frames.get("total") or 1) > 1:
            self._series(report)
        with self._into(self.more.content_layout):
            if self._has_giwaxs_summary(report):
                self._checks(report)
            if analysed:
                self._geometry(report)
            self._report(report)
        if not analysed:
            self._geometry(report)
        self.layout_.addWidget(self.more)
        self.layout_.addStretch(1)
        if current_language() != DEFAULT_LANGUAGE:  # built after the window was translated
            apply_to(self, current_language())
        self.set_actions_enabled(self.actions_enabled)
        self.show()

    @contextmanager
    def _into(self, layout):
        """The sections built in the block go into ``layout`` (Details) instead of the tab."""
        main, self.layout_ = self.layout_, layout
        try:
            yield
        finally:
            self.layout_ = main

    def _title(self, line: QLabel) -> None:
        """The outcome line with Save Report… beside it."""
        row = QHBoxLayout()
        row.addWidget(line, 1)
        save = QPushButton(tr("Save Report…"), self)
        save.setObjectName("guidedSaveReport")
        save.setToolTip(tr(SAVE_TIP))
        save.clicked.connect(self.saveRequested)
        row.addWidget(save, 0, Qt.AlignTop)
        self.layout_.addLayout(row)

    def _dispose(self) -> None:
        """Before the sections are rebuilt (a new report, a switch of the language): the plots let go of the theme,
        and a q map that was never put in the layout (no picture) is deleted with the rest."""
        try:
            if self.gisaxs is not None:
                self.gisaxs.dispose()
            details = self.peak_details.findChild(PeakDetails) if self.peak_details is not None else None
            if details is not None:
                details.dispose()
            if self.q_map is not None and self.layout_.indexOf(self.q_map) < 0:
                self.q_map.setParent(None)
                self.q_map.deleteLater()
        except RuntimeError:  # already gone
            pass

    def set_actions_enabled(self, enabled: bool) -> None:
        """Refine in Fitting, Show in Fitting, Save Report and Compare: only while these results are the frame's in Analyze."""
        self.actions_enabled = bool(enabled)
        for button in self.findChildren(QPushButton):
            if button.objectName() in FRAME_ACTIONS:
                button.setEnabled(self.actions_enabled)
        for details in self.findChildren(SolutionDetails):
            details.set_allowed(self.actions_enabled)

    def _outcome(self, report: dict) -> None:
        attention = report.get("needs_attention") or []
        questions, points = required(attention), to_check(attention)
        peaks, rings = report.get("peaks") or [], report.get("rings") or []
        if report.get("stopped"):
            done = len(report.get("steps") or [])
            if peaks or rings or report.get("procedure") not in ("gisaxs", "transmission"):
                text = trf(STOPPED_PEAKS, done=done, peaks=len(peaks), rings=len(rings))
            else:  # a GISAXS or SAXS run has no rings: its counts would read as nothing found
                text = trf(STOPPED, done=done)
            self._title(badge(text, NOTE, self))
        elif report.get("ok"):
            gisaxs = report.get("procedure") == "gisaxs"
            powder = bool(report.get("powder"))
            saxs = report.get("procedure") == "transmission" and not powder
            text = sentence(f"GISAXS — {short_title(report, len(points))}" if gisaxs else technique_line(report))
            if questions:
                gap = "" if current_language() == "zh" else " "  # Chinese sentences follow each other without a space
                text += gap + tr("{n} question(s) in the Results step.").format(n=len(questions))
            wave = wavelength_warning(report.get("header_wavelength_A"), (report.get("geometry") or {}).get("wavelength_A"))
            review = wave or search_problem(report) or report_warning(report) or check_angle(report) or review_count(peaks) or questions or ((gisaxs or saxs) and points)
            self._title(badge(text, WARN if review else GOOD, self))
            # SAXS: the panel above (Analyze's numbers without a model) has each value with its mark and range
            if report.get("procedure") != "geometry" and not saxs:
                rows = gisaxs_rows(report) if gisaxs else powder_rows(report) if powder else giwaxs_rows(report)
                self.layout_.addWidget(GlanceCard(rows, self))
            numbers = {row.get("name") for row in (report.get("transmission") or {}).get("rows") or ()} if saxs else ()
            shown = [item for item in points if not (search_problem(report) and item["item"] == "peak search")
                     and item["item"] not in numbers]
            if shown:
                self.layout_.addWidget(ToCheck(shown, self))
        elif any(item.get("candidates") for item in attention):
            self._title(badge(tr("Confirm calibration first · No analysis or profile saved"), WARN, self))
            self.layout_.addWidget(label(candidate_prompt(attention), self))
            for item in attention:
                for path in item.get("candidates", []):
                    summary = candidate_summary(item, path)
                    self.layout_.addWidget(label((path + "\n" + summary).strip(), self, role="muted"))
        else:
            self._title(badge(tr(
                "The analysis needs your answers in the Results step before it can give results." if questions else
                "No results: what stopped the analysis is listed below."), WARN, self,
            ))
            for item in attention:
                self.layout_.addWidget(label("• " + point_text(item), self, role="muted"))

    def _provenance(self, report: dict) -> None:
        """Details: the calibration and αi applied, the GIWAXS summary in words, every ring analysed in words."""
        if report.get("ok") and not report.get("stopped") and report.get("geometry"):
            wave = wavelength_warning(report.get("header_wavelength_A"), (report.get("geometry") or {}).get("wavelength_A"))
            summary = label(applied_inputs(report), self, role="warning" if wave or check_angle(report) else "")
            summary.setObjectName("guidedAppliedInputs")
            summary.setToolTip(calibration_hint(report))
            self.layout_.addWidget(summary)
        if self._has_giwaxs_summary(report):
            self.layout_.addWidget(_heading("Result summary", self))
            lines = result_lines(report, words)
            self.layout_.addWidget(label("\n".join(lines[1:] if search_problem(report) else lines), self))
        found = found_by_search(report)
        if found and report.get("ok") and report.get("procedure") != "geometry":  # Find Geometry: its outcome line
            above = label(trf(SEARCHED_ABOVE, name=Path(str(found["decision"]).replace("\\", "/")).name), self, role="muted")
            above.setObjectName("guidedSearchedAbove")
            self.layout_.addWidget(above)
        rings = sorted(report.get("rings") or (), key=lambda ring: not ring.get("strongest_by_area"))
        if rings and rings[0].get("strongest_by_area"):
            self.layout_.addWidget(_heading("Ring with largest fitted peak area", self))
        for ring in rings:
            self._ring(ring)

    def _peaks(self, report: dict) -> None:
        peaks = report.get("peaks") or []
        heading = _heading("Peaks", self)
        heading.setToolTip(tr(PEAKS_TIP))
        header = QHBoxLayout()
        header.addWidget(heading)
        header.addStretch(1)
        peak_actions(self, header)
        powder = bool(report.get("powder"))
        # compact: fits the narrow Results tab; tooltips say the rest
        self.peak_table = peak_table(peaks, self, orientation=not powder)
        self.peak_table.setMinimumHeight(min(360, 60 + 30 * len(peaks)))
        self.layout_.addWidget(self.peak_table)
        self.layout_.addWidget(label(tr(PEAK_LEGEND), self, role="muted"))
        # (of the full-ring I(q), as Decisions counts them: a peak seen only in a sector was not one of the candidates)
        ring_peaks = [row for row in report.get("peaks") or () if not row.get("seen_in")]
        self._capped(report.get("peak_search") or {}, len(ring_peaks))
        if any(peak.get("size_nm") is not None for peak in peaks):
            self.layout_.addWidget(label(tr(SIZE_NEXT_TRANSMISSION if powder else SIZE_NEXT), self, role="muted"))
        if (report.get("powder") or {}).get("widths"):
            use = QPushButton(tr(USE_RESOLUTION), self)
            use.setObjectName("guidedUseResolution")
            use.setToolTip(tr(USE_RESOLUTION_TIP))
            use.clicked.connect(self.resolutionRequested.emit)
            self.layout_.addWidget(use, 0, Qt.AlignLeft)
            refused = resolution_refusal(report)
            if refused:  # disabled, and why in view (a disabled button's tooltip is not shown everywhere)
                use.setEnabled(False)
                why = label(tr(refused), self, role="muted")
                why.setObjectName("guidedResolutionRefused")
                self.layout_.addWidget(why)
        self.peak_details = self._details_section("guidedPeakDetailsSection")
        details = PeakDetails(self._picture, self.peak_details)
        self.peak_details.add_widget(details)
        self.peak_map = details.where
        self.layout_.addWidget(self.peak_details)
        self.peak_table.itemSelectionChanged.connect(lambda: self._show_peak(self.peak_table.currentRow(), report))
        self.peak_details.expandedChanged.connect(lambda _open: self._show_peak(self.peak_table.currentRow(), report))
        first = next((index for index, peak in enumerate(peaks) if not peak.get("caveat")), 0)
        self._details_tip(peaks[first] if peaks else {}, report)  # how the peaks were found and fitted
        self.peak_table.selectRow(first)

    def _capped(self, search: dict, kept: int) -> None:
        """When the cap cut the candidate peaks: how many were fitted of how many, how many of them gave a peak
        (``kept``), and a button to fit more."""
        cap, candidates = int(search.get("max_peaks") or 0), int(search.get("candidates") or 0)
        if not search.get("truncated") or cap <= 0:
            return
        line = label(trf(CAPPED, cap=cap, candidates=candidates, kept=kept), self, role="muted")
        line.setObjectName("guidedPeaksCapped")
        self.layout_.addWidget(line)
        more = min(candidates, MORE_PEAKS_MOST, max(2 * cap, cap + 12))
        if more > cap:
            button = QPushButton(trf(MORE_PEAKS_BUTTON, n=more), self)
            button.setObjectName("guidedMorePeaks")
            button.setToolTip(trf(MORE_PEAKS_TIP, n=more))
            button.clicked.connect(lambda: self.morePeaksRequested.emit(more))
            self.layout_.addWidget(button, 0, Qt.AlignLeft)

    def _ring(self, ring: dict) -> None:
        text, detail = ring_summary(ring)
        line = label(text, self)
        line.setToolTip(detail)
        self.layout_.addWidget(line)

    def _details_section(self, name: str) -> AdvancedSection:
        """Fit details of the selected row: closed until opened, then open for the next reports too."""
        section = AdvancedSection(tr("Fit details"), "", self, expanded=GuidedResultsPanel.details_open)
        section.setObjectName(name)
        section.toggle_button.setToolTip(tr(DETAILS_TIP))
        section.expandedChanged.connect(lambda on: setattr(GuidedResultsPanel, "details_open", bool(on)))
        return section

    def _show_peak(self, row: int, report: dict) -> None:
        """Fit details of the selected peak (drawn only while they are open: the q map takes a moment)."""
        peaks = report.get("peaks") or []
        if self.peak_details is None or not 0 <= row < len(peaks):
            return
        self._details_tip(peaks[row], report)
        if self.peak_details.is_expanded():
            self.peak_details.findChild(PeakDetails).show_peak(peaks[row], report, map_width=PEAK_MAP_PX)

    def _details_tip(self, peak: dict, report: dict) -> None:
        """Fit details' tooltip: what they show, then how the peak was found and fitted (the thresholds of the run)."""
        gap = "" if current_language() == "zh" else " "
        self.peak_details.toggle_button.setToolTip(sentence(tr(DETAILS_TIP)) + gap + method_text(peak, report))

    def _picture(self, target: QLabel, rings: list, width: int) -> bool:
        try:
            png = self._automation().preview_png(width, rings=rings)
        except Exception:
            png = None
        pixmap = QPixmap()
        if png and pixmap.loadFromData(png):
            target.setPixmap(pixmap.scaledToWidth(min(pixmap.width(), width), Qt.SmoothTransformation))
            return True
        target.setText(tr("No q map for this frame."))
        return False

    def _checks(self, report: dict) -> None:
        points = to_check(report.get("needs_attention") or [])
        if search_problem(report):
            points = [item for item in points if item["item"] != "peak search"]
        if points or not search_problem(report):
            self.layout_.addWidget(_heading("Checks", self))
        found = len(points)  # listed under To check at the top
        for peak in report.get("peaks") or ():
            if peak.get("caveat"):
                text = trf("q = {q} Å⁻¹: {caveat}", q=peak_value(peak, "q", value_only=True), caveat=tr(peak["caveat"]))
                self.layout_.addWidget(badge(text, WARN, self))
                found += 1
        for peak in report.get("peaks") or ():
            for template, values in peak_notes(peak):
                q = peak_value(peak, "q", value_only=True)
                self.layout_.addWidget(badge(trf("q = {q} Å⁻¹: {note}", q=q, note=trf(template, **values)), NOTE, self))
                found += 1
        for text, detail in coverage_notes(report.get("rings") or ()):
            note = badge(text, NOTE, self)
            note.setToolTip(detail)
            self.layout_.addWidget(note)
            found += 1
        if any("shadowed" in str(peak.get("orientation") or "") for peak in report.get("peaks") or ()):
            self.layout_.addWidget(badge(tr(
                "One of the two standard sectors lies in a shadow at some peaks: those peaks are compared "
                "with the other sector only."), NOTE, self,
            ))
            found += 1
        if not found and not search_problem(report):
            self.layout_.addWidget(badge(tr("No artefacts, shadows or unmeasured ranges that change the results."), GOOD, self))
        self.q_map = ScaledPixmapLabel(self)  # shrinks with the panel instead of clipping the text beside it
        self.q_map.setObjectName("guidedQMap")
        self.q_map.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        if self._picture(self.q_map, ring_overlays(report), Q_MAP_PX):
            self.q_map.setToolTip(tr(Q_MAP_TIP))  # (the map has its own measured / not measured legend)
            self.layout_.addWidget(self.q_map)
        else:  # outside the layout it would be drawn over the outcome line at the top
            self.q_map.hide()

    def _geometry(self, report: dict) -> None:
        self.layout_.addWidget(_heading("Geometry", self))
        geometry = report.get("geometry") or {}
        quality = report.get("calibration_quality") or {}
        if not geometry.get("distance_mm"):
            pending = any(item.get("previous_calibration") for item in report.get("needs_attention", []))
            text = tr("Previous geometry · Run again") if pending else tr("No geometry yet: nothing can be put in q.")
            self.layout_.addWidget(badge(text, WARN, self))
        else:
            assessment = str(quality.get("assessment") or "")
            color = GOOD if assessment.startswith(("good", "a saved")) or not assessment else NOTE if assessment.startswith("usable") else WARN
            self.layout_.addWidget(badge(words(assessment) or tr("Instrument profile of this detector"), color, self))
            distance, centre = geometry_estimates(geometry, report.get("calibration"))
            form = QFormLayout()
            for name, value in (
                ("From", source_text(geometry.get("source"), (geometry.get("poni_reference") or {}).get("file"))),
                ("Distance", f"{distance} mm"),
                ("Beam centre", f"({centre[0]}, {centre[1]}) px"),
                ("Wavelength", f"{format_number(geometry.get('wavelength_A'), digits=4)} Å"),  # (as Geometry: 0.6888)
            ):
                form.addRow(tr(name), label(str(value), self))
            if not transmission_geometry(report):
                self._incidence_label = label(self._incidence_text(report), self)
                self._incidence_label.setObjectName("guidedIncidence")
                form.addRow(tr("Incidence angle αi"), self._incidence_label)
            self.layout_.addLayout(form)
            searched = searched_note(report)
            if searched:  # its quality says it fits its own standard, not that it belongs to this measurement
                note = badge(searched, NOTE, self)
                note.setObjectName("guidedSearchedCalibration")
                self.layout_.addWidget(note)
            confirmed = assessment.startswith("good") and quality.get("lines_checked")
            for warning in quality.get("warnings") or ():
                template = ("Note: {warning} — the line check above already confirms the calibration." if confirmed
                            else "Note: {warning}")
                self.layout_.addWidget(label(trf(template, warning=tr(str(warning))), self, role="muted"))
        for item in report.get("decisions") or ():
            if item["what"] in GEOMETRY_DECISIONS:
                text, tip = decision_line(item)
                line = label(text, self, role="muted")
                line.setToolTip(tip)
                self.layout_.addWidget(line)

    def _incidence_text(self, report: dict) -> str:
        """αi as Analyze uses it now for the frame shown (the command bar's), and the run's when it was another."""
        used = float((report.get("geometry") or {}).get("incidence_deg") or 0.0)
        now = None
        try:
            status = self._automation().status()
        except Exception:  # noqa: BLE001 - no page (a report shown alone): the run's value
            status = {}
        shown, ran = status.get("path"), report.get("frame")
        if shown and (not ran or Path(str(shown)).resolve() == Path(str(ran)).resolve()):
            now = (status.get("geometry") or {}).get("incidence_deg")
        recorded = applied_angle(used, report.get("incidence_measurement"))
        if now is None or abs(float(now) - used) < 1e-9:
            return f"{recorded}°"
        return trf("{now}° (the run used {used}°)", now=applied_angle(now, status.get("incidence_measurement")), used=recorded)

    def refresh_incidence(self) -> None:
        """Analyze shows its frame again (αi may have changed): the geometry block says the αi in use."""
        incidence = getattr(self, "_incidence_label", None)
        if self.report is not None and incidence is not None:
            try:
                incidence.setText(self._incidence_text(self.report))
            except RuntimeError:  # the block was rebuilt
                self._incidence_label = None

    def _series(self, report: dict) -> None:
        self.layout_.addWidget(_heading("Series", self))
        frames = report.get("frames") or {}
        first, summed = int(frames.get("first") or 1), int(frames.get("summed") or 1)
        self.layout_.addWidget(label(trf(
            "A series of {total} frames: these results are frames {first}–{last} (the final state).",
            total=frames.get("total"), first=first, last=first + summed - 1), self,
        ))
        compare = QPushButton(tr("Compare with the Start of the Series"), self)
        compare.setObjectName("guidedCompareButton")
        compare.clicked.connect(self.compareRequested)
        self.layout_.addWidget(compare, 0, Qt.AlignLeft)
        if self.start_report is None or not self.start_report.get("ok"):
            return
        if reason := comparison_problem(self.start_report, report, tr):
            self.layout_.addWidget(badge(reason, WARN, self))
            return
        changes = series_changes(self.start_report, report, display=True)
        changes.sort(key=lambda item: item["change"] == "present at both")
        rows = [[item["q_text"], tr(item["start"]), tr(item["end"]), change_text(item["change"])]
                for item in changes]
        series_table = table(SERIES_HEADERS, rows, self, "guidedSeriesTable", numbers=(0,), single=False)
        series_table.setMinimumHeight(min(300, 60 + 30 * len(rows)))
        self.layout_.addWidget(series_table)

    def _report(self, report: dict) -> None:
        self.layout_.addWidget(_heading("Report", self))
        self.report_view = QTextBrowser(self)
        self.report_view.setObjectName("guidedReport")
        self.report_view.setMarkdown(report_markdown(report, self.start_report))
        self.report_view.setMinimumHeight(240)
        self.report_view.hide()
        toggle = QPushButton(tr("Show the Full Text"), self)
        toggle.setObjectName("guidedFullTextToggle")
        toggle.setCheckable(True)
        toggle.toggled.connect(self.report_view.setVisible)
        toggle.toggled.connect(lambda on: toggle.setText(tr("Hide the Full Text") if on else tr("Show the Full Text")))
        self.layout_.addWidget(toggle, 0, Qt.AlignLeft)
        self.layout_.addWidget(self.report_view)

    @staticmethod
    def _has_giwaxs_summary(report):
        return report.get("ok") and not report.get("stopped") and report.get("procedure") not in (
            "gisaxs", "geometry", "transmission")

    def refresh_language(self) -> None:
        """The report again in the interface language, with the same peak or solution selected and the full
        text as open as it was."""
        if self.report is None:
            return
        peak, solution = selected_row(self.peak_table), selected_row(self.gisaxs.fit_table if self.gisaxs else None)
        toggle = self.findChild(QPushButton, "guidedFullTextToggle")
        full_text = toggle is not None and toggle.isChecked()
        self.show_report(self.report, self.start_report)
        if peak >= 0 and self.peak_table is not None:
            self.peak_table.selectRow(peak)
        if solution >= 0 and self.gisaxs is not None and self.gisaxs.fit_table is not None:
            self.gisaxs.fit_table.selectRow(solution)
        toggle = self.findChild(QPushButton, "guidedFullTextToggle")
        if full_text and toggle is not None:
            toggle.setChecked(True)


__all__ = ["GuidedResultsPanel", "automatic_outcome", "decision_line"]
