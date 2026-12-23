"""The tables of the Results tab and the words in them: peaks, orientation and trust verdicts, rings, coverage.

Every table is read-only, copies its rows (Ctrl+C, and Copy Rows / Copy Table on the right button), right-aligns
its numbers and gives its headers and their tooltips in the interface language (numbers and units never change).

The peak table fits the Results tab of a 1280-px window (about 330 px for the table): short headers whose
tooltips give the full name and how the value is obtained, a short verdict per cell (its tooltip is the whole
sentence), no row numbers. ``peak_rows`` keeps the full words of every cell; the saved report has the full table.
"""

from __future__ import annotations

import math
from typing import Optional

from PyQt5.QtCore import QEvent, QObject, Qt
from PyQt5.QtWidgets import QHeaderView, QSizePolicy, QTableWidget, QTableWidgetItem, QWidget

from src.gimap.app.presentation.components.table_copy import enable_table_copy
from src.gimap.app.presentation.i18n import current_language, tr, trf
from src.gimap.app.presentation.theme import theme_manager
from src.gimap.shared.hkl_labels import hkl_label
from src.gimap.shared.numbers import size_text as bound_size
from src.gimap.shared.orientation_notes import (POLE_DIAGNOSTIC, POLE_RESULT, coverage_warning, crystallinity_text,
                                                one_direction_text, orientation_notes, range_ends,
                                                two_directions_found, two_fit_line, wide_range)

from ..application import herman_texts
from ..application.pipeline_phases import POLE_NEXT, pole_estimate
from ..application.pipeline_report import FLAG_WORDS
from ..application.report_numbers import peak_value
from .guided_words import words

PEAK_COLUMNS = (
    ("q (Å⁻¹)", "Where the peak is: the centre of the peak fitted on a local linear background to the radial I(q) "
                "of the whole detector (all χ): a Gaussian, or a pseudo-Voigt where the Gaussian misses its tails."),
    ("d (Å)", "The lattice spacing of this reflection: d = 2π / q. Each value's tooltip gives 2θ for Cu Kα, to "
              "compare with a laboratory diffractogram."),
    ("FWHM (Å⁻¹)", "The width of the fitted peak (full width at half maximum). It includes the instrument's "
                   "broadening."),
    ("trust", "✓ means no peak warnings. Hover over ⚠ or select the peak and open Fit details to see what to check."),
    ("size (nm)", "Scherrer: L = 2π·0.9 / FWHM. The instrument's broadening and the beam footprint are not removed, "
                  "so it is a lower bound (≥) of the crystallite size. Analyze ▸ Fit Peaks in a Window removes both "
                  "when you give them. — : the size is computed only for the rings analysed (the peaks with the "
                  "largest areas, without spikes, halos, weak peaks, failed fits or peaks at the edge; a poor fit can "
                  "be one); Fit Peaks in a Window gives L for any peak."),
    ("in-/out-of-plane", "The net intensity per pixel at this q in the out-of-plane sector (χ ≈ 0°, along the "
                         "surface normal) compared with the in-plane sector (χ ≈ ±90°). OOP: mainly out-of-plane; "
                         "IP: mainly in-plane; both: alike in the two; OOP* or IP*: only that sector could be "
                         "measured (the other is shadowed or off the detector), so nothing is compared; neither: "
                         "seen in neither sector; n/a: not measured at this q, or the sectors cannot be compared; two "
                         "directions: the ring's pole fit finds two directions, whose shares the cell's tooltip "
                         "gives."),
)
"""The full name of every column of the peak table and how its value is obtained (the header tooltips).
The verdict first, the orientation last (the column that stretches)."""
PEAK_HEADERS = ("q", "d", "FWHM", "trust", "L", "OOP/IP")
"""The short headers the peak table shows: ``PEAK_COLUMNS`` gives each one's full name and unit in its tooltip,
``PEAK_LEGEND`` the units under the table (with units in the headers the table is wider than the Results tab)."""
PEAK_NUMBERS = (0, 1, 2, 4)
"""Columns of the peak table that hold numbers (right-aligned)."""
CU_KALPHA_A = 1.5406
"""Cu Kα₁ wavelength (Å) of most laboratory diffractometers: 2θ = 2 asin(λ / 2d)."""
CU_TWO_THETA = "2θ = {two_theta}° for Cu Kα (λ = 1.5406 Å)"
ASSIGNMENT_COLUMNS = (
    ("phase", "The phase of the nearest reflection within max(3 σ(q0), FWHM/2), from the phases given (Analyze ▸ "
              "Phases). ? marks an assignment to a phase without symmetry operations (positions only): tentative."),
    ("hkl", "The reflection (one per family) at q_hkl; the tooltip lists the others within the window."),
    ("Δq (Å⁻¹)", "q0 − q_hkl: how far the peak lies from the reflection (the window that accepted it in the "
                 "tooltip)."),
)
"""Columns added after FWHM when phases were given: the assignment of each peak (also in the report)."""
ASSIGNMENT_HEADERS = ("phase", "hkl", "Δq")
PEAK_LEGEND = "q, FWHM in Å⁻¹ · d in Å · L in nm (Scherrer, a lower bound)"
"""The units under the peak table, needed at every reading (OOP / IP / * are explained in their column's tooltip;
that a cell's tooltip has its whole sentence and the saved report the full table: the Peaks title's tooltip)."""
SIZE_NEXT = ("L is a lower bound: the instrument and the beam footprint widen every peak. Fit Peaks in a Window "
             "(Analyze menu) removes both when you give the instrument's FWHM, the beam height and the sample length.")
SIZE_NEXT_TRANSMISSION = ("L is a lower bound: the instrument widens every peak. Fit Peaks in a Window (Analyze menu) "
                          "removes it when you give the instrument's FWHM, which a calibrant's peaks show.")
"""Under the peak table: what L leaves out, and where the crystallite size is measured without it."""
EDGE_VERDICT = "at the end of the data: check"
EDGE_NOTE = ("The peak lies within 1.5 widths of the end of the measured q range: its shape and position may be "
             "cut off. Look at I(q) before using it.")
NOT_SIZED = ("Not computed here: the automatic run sizes only the rings it analyses. Analyze ▸ Fit Peaks in a Window "
             "gives L for this peak.")
LOWER_BOUND = ("Scherrer lower bound: the instrument's width and any strain broaden the peak too, so the crystallites "
               "are at least this size. Its digits follow the error of the width.")
TRUST_WORDS = (("a spike", "artefact (spike)", "spike"), ("a broad halo", "halo, not a crystal peak", "halo"),
               ("weak", "weak, tentative", "weak"), ("its shape could not", "fit failed: check the image", "no fit"))
"""(start of the caveat, the verdict, the short verdict of the compact table)."""
ORIENTATION_WORDS = (
    ("mainly out-of-plane", "OOP"), ("mainly in-plane", "IP"), ("both sectors", "both"),
    ("out-of-plane only", "OOP only"), ("in-plane only", "IP only"), ("not detected", "neither"),
)
"""(start of the sector comparison, its short form in the compact table)."""
ROLE = Qt.UserRole + 7
"""A cell's colour role (``success``, ``warning``): its text colour follows the theme."""


def listed(parts, separator: str = ", ") -> str:
    """``parts`` joined in the interface language (Chinese uses its own comma or semicolon)."""
    if current_language() == "zh":
        separator = "；" if separator.strip() == ";" else "，"
    return separator.join(parts)


# -- the words of the peak table -----------------------------------------------------------------------


def short_orientation(text: str) -> str:
    """The sector comparison in a few words (the full sentence is the tooltip)."""
    if not text:
        return "—"
    if text.startswith("only the") and "shadowed" in text:
        side = "out-of-plane" if "out-of-plane sector is usable" in text else "in-plane"
        return tr(f"{side} only (the other sector is in a shadow)")
    if text.startswith("not comparable"):
        return tr("cannot tell here (shadow / not measured)")
    if text.startswith("not measured"):
        return tr("not measured at this q")
    if text.startswith("only the"):
        return tr(text.split(" sector")[0].replace("only the ", "") + " only measured")
    return tr(text)


def compact_orientation(text: str) -> str:
    """The sector comparison in one or two words for a narrow table: OOP, IP, both …; ``*``: one sector only."""
    if not text:
        return "—"
    if text.startswith("only the"):
        return tr("OOP" if text.startswith("only the out-of-plane") else "IP") + "*"
    if text.startswith(("not comparable", "not measured")):
        return tr("n/a")
    return next((tr(short) for start, short in ORIENTATION_WORDS if text.startswith(start)), tr("check"))


def trust(caveat: str) -> str:
    if not caveat:
        return tr("reliable")
    return next((tr(verdict) for start, verdict, _short in TRUST_WORDS if caveat.startswith(start)), tr("check"))


def compact_trust(caveat: str, at_edge: bool = False) -> str:
    """✓ for a reliable peak, else ⚠ and one word (spike, halo, weak, no fit, edge, check)."""
    if not caveat:
        return "⚠ " + tr("edge") if at_edge else "✓"
    return "⚠ " + next((tr(short) for start, _verdict, short in TRUST_WORDS if caveat.startswith(start)), tr("check"))


def _peak_review(peak):
    """One short reason in the cell, all checks in its tooltip."""
    caveat = str(peak.get("caveat") or "")
    flags = peak.get("flags") or ()
    reasons = [tr(caveat)] if caveat else []
    reasons.extend(tr(EDGE_NOTE if flag == "at_edge" else FLAG_WORDS.get(flag, flag)) for flag in flags)
    if caveat or not flags:
        verdict, short = trust(caveat), compact_trust(caveat)
    elif "at_edge" in flags:
        verdict, short = tr(EDGE_VERDICT), compact_trust("", True)
    else:
        labels = (("poor_fit", "shape misfit"), ("overlap", "overlap"), ("resolution_limited", "bin limit"))
        verdict = next((tr(label) for flag, label in labels if flag in flags), tr("check"))
        short = "⚠ " + verdict
    return (verdict, "\n".join(reasons)), short


TWO_SECTORS = ("{shares} (the ring's pole fit). The sectors compare the intensity per pixel ({sector}): crystallites "
               "with these planes parallel to the substrate put their intensity into a narrow cone at χ ≈ 0°, those "
               "perpendicular spread it round the sample plane, so the out-of-plane sector is brighter than their "
               "shares.")
"""The tooltip of the orientation cell of a peak whose ring two directions describe."""


def _orientation_cell(peak: dict, compact: bool) -> tuple[str, str]:
    """The orientation cell's words and sentence: the sector comparison, or the ring's two directions."""
    orientation = str(peak.get("orientation") or "")
    shares = peak.get("two_directions")
    if shares:
        return tr("two directions"), trf(TWO_SECTORS, shares=words(shares), sector=tr(orientation) or "—")
    return (compact_orientation(orientation) if compact else short_orientation(orientation)), tr(orientation)


def peak_rows(peaks: list[dict]) -> list[list]:
    """The full words of every cell of the peak table (``PEAK_COLUMNS``), each with its whole sentence."""
    return [row for row, _short in _peak_rows(peaks)]


def _peak_rows(peaks):
    for peak in peaks:
        size = peak.get("size_nm")
        size_text = "—" if size is None else bound_size(size, peak.get("size_err_nm"), peak.get("size_is_lower_bound"),
                                                         compact=True)
        review, short = _peak_review(peak)
        yield [
            *(peak_value(peak, key, compact=True) for key in ("q", "d_A", "fwhm")),
            review,
            (size_text, tr(str(peak.get("size_note") or (NOT_SIZED if size is None else
                                                          LOWER_BOUND if peak.get("size_is_lower_bound") else "")))),
            _orientation_cell(peak, compact=False),
        ], short


def peak_cells(peaks: list[dict]) -> list[list]:
    """The compact peak table: numbers, ✓ or ⚠ and a word (coloured), OOP / IP …; every cell's tooltip is its
    full words and sentence (``peak_rows``)."""
    cells = []
    for peak, (full, short) in zip(peaks, _peak_rows(peaks)):
        verdict, why = full[3]
        size, size_note = full[4]
        words, sentence = full[5]
        cells.append([
            full[0], (full[1], cu_two_theta(peak.get("d_A"))), full[2],
            (short, _joined(verdict, why), "warning" if why else "success"),
            (size, size_note),
            (_orientation_cell(peak, compact=True)[0] if peak.get("two_directions")
             else compact_orientation(str(peak.get("orientation") or "")), _joined(words, sentence)),
        ])
    return cells


def cu_two_theta(d_angstrom) -> str:
    """2θ of the spacing ``d_angstrom`` for Cu Kα (empty when d is missing or shorter than λ/2)."""
    try:
        ratio = CU_KALPHA_A / (2.0 * float(d_angstrom))
    except (TypeError, ValueError, ZeroDivisionError):
        return ""
    if not 0.0 < ratio <= 1.0:
        return ""
    return trf(CU_TWO_THETA, two_theta=f"{2.0 * math.degrees(math.asin(ratio)):.2f}")


def assigned(peaks: list[dict]) -> bool:
    """Whether the peaks carry an assignment to the phases given (``pipeline_phases._phase_rows``)."""
    return any("phase" in peak for peak in peaks)


def assignment_cells(peak: dict) -> list:
    """The phase, hkl and Δq of one peak (``—`` when no reflection lies within the window)."""
    if not peak.get("phase"):
        return [tr("Unassigned"), "—", "—"]
    others = "\n".join(f"{other.get('phase')} {other.get('hkl')} ({other.get('delta_q', 0.0):+.4f})"
                       for other in peak.get("alternatives") or [])
    window = peak.get("tolerance")
    delta = peak.get("delta_q")
    tentative = bool(peak.get("tentative"))
    phase_tip = tr("Tentative: this phase gives positions only (no symmetry operations).") if tentative else ""
    ambiguous = bool(peak.get("ambiguous") or others)
    hkl = hkl_label(peak)
    hkl_tip = trf("Also within the window:\n{others}", others=others) if others else ""
    relative = peak.get("relative_d")
    delta_tip = (trf("q_hkl = {q_hkl} Å⁻¹; window ±{window} Å⁻¹", q_hkl=f"{peak.get('q_hkl', 0.0):.4f}",
                     window=f"{window:.4f}") if window is not None else "")
    if relative is not None:
        delta_tip = _joined(delta_tip, f"Δd/d = {relative:+.3%}")
    if peak.get("relative_d_reference") is not None:
        delta_tip = _joined(delta_tip, trf("Δd/d against the CIF's own cell: {value}",
                                           value=f"{peak['relative_d_reference']:+.3%}"))
    return [
        (f"{peak['phase']}?" if tentative else str(peak["phase"]), phase_tip, "warning" if tentative else ""),
        (trf("{hkl} (ambiguous)", hkl=hkl) if ambiguous else hkl, hkl_tip, "warning" if ambiguous else ""),
        ("—" if delta is None else f"{delta:+.4f}", delta_tip),
    ]


def _joined(words: str, sentence: str) -> str:
    return words if not sentence or sentence == words else f"{words}\n{sentence}"


def peak_headers() -> list[tuple[str, str]]:
    """(short header, tooltip: the full name and how it is obtained) of the peak table, in the interface language."""
    return [(short, f"{tr(full)}\n{tr(tip)}") for short, (full, tip) in zip(PEAK_HEADERS, PEAK_COLUMNS)]


# -- the rings and what was not measured -------------------------------------------------------------------


def _ranges(rings: list[dict], pick) -> str:
    return listed(trf("{ranges} at q {q}", ranges=pick(ring), q=f"{ring['q']:.3g}") for ring in rings)


def coverage_notes(rings) -> list[tuple[str, str]]:
    """(one line, the per-ring sentences) for the shadow and the missing wedge of the analysed rings."""
    rings = [ring for ring in rings if ring.get("q")]
    notes = []
    shadowed = [ring for ring in rings if ring.get("shadowed")]
    if shadowed:
        where = _ranges(shadowed, lambda ring: " and ".join(f"{a:.0f}–{b:.0f}°" for a, b in ring["shadowed"]))
        notes.append((
            trf("Shadow (orange on the map): |χ| {where} Å⁻¹. The intensity there is far below the diffuse "
                "background, so these pixels count as unmeasured.", where=where),
            "\n".join(words(note) for ring in shadowed for note in ring.get("notes") or () if "shadowed" in note),
        ))
    wedge = [ring for ring in rings if (ring.get("missing") or [[None]])[0][0] == 0.0]
    if wedge:
        where = _ranges(wedge, lambda ring: f"< {ring['missing'][0][1]:.0f}°")
        notes.append((
            trf("The measured f excludes the missing wedge (red dashed near qz), |χ| {where} Å⁻¹.",
                where=where),
            "\n".join(words(note) for ring in wedge for note in ring.get("notes") or () if "missing wedge" in note),
        ))
    return notes


def ring_summary(ring: dict) -> tuple[str, str]:
    """(one plain line, the full sentences) for an analysed ring's orientation."""
    pole = ring.get("pole_figure") or {}
    reasons = ", ".join(tr(reason) for reason in pole.get("quality_reasons") or ())
    headline = _measured_summary(ring, reasons)
    details = [words(text) for text in (ring.get("reason"), ring.get("texture"), *(ring.get("notes") or ())) if text]
    details.extend(orientation_notes(ring.get("orientation_settings") or {}, pole.get("systematics") or {}, trf))
    two = pole.get("ok") and two_directions_found(pole.get("systematics"))
    if pole and two:  # the shares lead the row; the model with two directions is the one that describes the ring
        headline += "\n" + one_direction_text(reasons, trf) + "\n" + two_fit_line(pole.get("systematics"), trf)
    elif pole:
        if reasons:
            headline += "\n" + trf("Pole fit not determined ({reasons}).", reasons=reasons)
            if ring.get("herman") is not None:
                headline += " " + tr(POLE_NEXT)
        if pole.get("ring_not_determined"):  # no ring above the background: rDoC, near 0, is the result
            crystallinity = crystallinity_text(pole.get("relative_crystallinity"), trf)
            if crystallinity:
                headline += "\n" + str(crystallinity)
        if pole.get("ok"):  # a fit that fails the quality criteria gives diagnostic estimates (Physics 7.11)
            template = POLE_DIAGNOSTIC if reasons else POLE_RESULT
            headline += "\n" + trf(template, f=pole_estimate(pole, "herman"),
                                    fraction=pole_estimate(pole, "oriented_fraction"))
    return headline, "\n".join(details)


RING_PART = "Ring q ≈ {q} Å⁻¹: {f} — only {covered} of the χ range Hermans f weighs is measured. Hover for details."
RING_PART_GAPS = ("Ring q ≈ {q} Å⁻¹: {f} — only {covered} of the χ range Hermans f weighs is measured ({gaps}). Hover "
                  "for details.")
"""A ring whose f needs more of the χ range than was measured: the range of f when the scan gives one (Results' f
between …), else that f is not determined; an oriented share fitted to the ring may stand beside it."""


def _measured_summary(ring: dict, reasons: str) -> str:
    q = f"{ring.get('q'):.4g}"
    texture = words(ring.get("texture"))
    texts = herman_texts(ring, stat_label=tr("stat"), word=tr)
    if texts is not None:
        pole = ring.get("pole_figure") or {}
        warning = coverage_warning(pole.get("systematics") or {}, trf, pole=pole)
        if warning:
            return trf("Ring q ≈ {q} Å⁻¹: {reason}", q=q, reason=warning) + "\n" + trf("Measured f = {value}", value=texts["f"])
        return trf("Ring q ≈ {q} Å⁻¹: f = {f} — {texture}", q=q, f=texts["f"], texture=texture)
    covered = ring.get("weighted_coverage")
    if covered is not None and "is measured at this q" in str(ring.get("reason") or ""):
        gaps = []
        if ring.get("shadowed"):
            gaps.append(trf("in a shadow at |χ| {ranges}", ranges=", ".join(f"{a:.0f}–{b:.0f}°" for a, b in ring["shadowed"])))
        missing = ring.get("missing") or ()
        if missing and missing[0][0] == 0.0:
            gaps.append(trf("missing wedge below {angle}°", angle=f"{missing[0][1]:.0f}"))
        values = {"q": q, "covered": f"{covered:.0%}"}
        limits = wide_range((ring.get("pole_figure") or {}).get("systematics") or {})
        if limits:  # (the range is the answer, as Results gives it: not “not determined”)
            low, high = range_ends(limits)
            values["f"] = trf("f between {low} and {high}", low=low, high=high)
        else:
            values["f"] = tr("f not determined")
        if gaps:
            return trf(RING_PART_GAPS, gaps=listed(gaps, "; "), **values)
        return trf(RING_PART, **values)
    return trf("Ring q ≈ {q} Å⁻¹: {reason}", q=q, reason=words(ring.get("reason")) or texture)


# -- the table widget -----------------------------------------------------------------------------------------


class LastColumnFill(QObject):
    """The last column of a table is as wide as its title and its cells, and fills the room the others leave.

    A stretched last section (``setStretchLastSection``) shrinks below its contents once the other columns
    fill a narrow panel, which clipped the title on both sides (“n-/out-of-pl”) and the words of every cell.
    Here a narrow panel scrolls the table sideways instead, and a wide one still has no empty strip.
    """

    def __init__(self, view: QTableWidget):
        super().__init__(view)
        self._view = view
        header = view.horizontalHeader()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(view.columnCount() - 1, QHeaderView.Interactive)
        view.viewport().installEventFilter(self)
        self.fit()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        if event.type() in (QEvent.Resize, QEvent.Show, QEvent.LayoutRequest):
            self.fit()
        return False

    def fit(self) -> None:
        view = self._view
        header, last = view.horizontalHeader(), view.columnCount() - 1
        others = sum(header.sectionSize(column) for column in range(last))
        wanted = max(header.sectionSizeHint(last), view.sizeHintForColumn(last), view.viewport().width() - others)
        if header.sectionSize(last) != wanted:
            header.resizeSection(last, wanted)


class _RoleColours(QObject):
    """The text colour of the cells with a role (``ROLE``), again after every switch of the theme."""

    def __init__(self, view: QTableWidget):
        super().__init__(view)
        self._view = view
        theme_manager().changed.connect(self.paint)
        self.paint()

    def paint(self, _mode: str = "") -> None:
        try:
            view = self._view
            manager = theme_manager()
            for row in range(view.rowCount()):
                for column in range(view.columnCount()):
                    item = view.item(row, column)
                    role = item.data(ROLE) if item is not None else None
                    if role:
                        item.setForeground(manager.color(role))
        except RuntimeError:  # the table is gone
            return


def table(headers, rows, parent: QWidget, name: str, *, numbers=(), row_numbers: bool = True,
          single: bool = True, copy_headers=()) -> QTableWidget:
    """A read-only table that copies its rows; ``rows`` are lists of text, ``(text, tooltip)`` or
    ``(text, tooltip, role)`` (``success`` / ``warning``: the text in that colour).

    ``headers`` are ``(title, tooltip)``, both shown in the interface language; ``numbers``: the columns whose
    cells are numbers (right-aligned). ``single``: one row at a time (a details pane follows the current row).
    ``copy_headers``: the full column names with units that copied rows carry (short headers fit the panel).
    """
    widget = QTableWidget(len(rows), len(headers), parent)
    widget.setObjectName(name)
    widget.setHorizontalHeaderLabels([tr(header) for header, _tip in headers])
    numeric = Qt.AlignRight | Qt.AlignVCenter
    for column, (_header, tip) in enumerate(headers):
        if tip:
            widget.horizontalHeaderItem(column).setToolTip(tr(tip))
        if column in numbers:
            widget.horizontalHeaderItem(column).setTextAlignment(numeric)
        if column < len(copy_headers) and copy_headers[column]:
            widget.horizontalHeaderItem(column).setData(Qt.UserRole, tr(copy_headers[column]))
    coloured = False
    for row, values in enumerate(rows):
        for column, value in enumerate(values):
            text, tip, role = (tuple(value) + ("", ""))[:3] if isinstance(value, tuple) else (value, "", "")
            item = QTableWidgetItem(text)
            if tip:
                item.setToolTip(tip)
            if column in numbers:
                item.setTextAlignment(numeric)
            if role:
                item.setData(ROLE, role)
                coloured = True
            widget.setItem(row, column, item)
    if coloured:
        _RoleColours(widget)
    widget.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    widget.verticalHeader().setVisible(row_numbers)
    if headers:
        LastColumnFill(widget)
    widget.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)  # a narrow panel scrolls the table, not the page
    widget.setMinimumWidth(120)
    widget.setHorizontalScrollMode(QTableWidget.ScrollPerPixel)  # sideways in a narrow panel, smoothly
    widget.setEditTriggers(QTableWidget.NoEditTriggers)
    widget.setSelectionBehavior(QTableWidget.SelectRows)
    widget.setSelectionMode(QTableWidget.SingleSelection if single else QTableWidget.ExtendedSelection)
    enable_table_copy(widget)
    return widget


def peak_table(peaks: list[dict], parent: QWidget, name: str = "guidedPeakTable", *,
               orientation: bool = True) -> QTableWidget:
    """The compact peak table (``peak_cells``): one row at a time, since Fit details follow the selected peak. With
    phases given, the phase, hkl and Δq of each peak follow FWHM (``ASSIGNMENT_COLUMNS``). ``orientation``: with the
    in-/out-of-plane column (not for a powder in transmission, which has no surface normal)."""
    headers, cells = peak_headers(), peak_cells(peaks)
    copy_headers, numbers = [full for full, _tip in PEAK_COLUMNS], PEAK_NUMBERS
    if not orientation:  # the last column
        headers, cells, copy_headers = headers[:-1], [row[:-1] for row in cells], copy_headers[:-1]
    if assigned(peaks):
        extra = [(short, f"{tr(full)}\n{tr(tip)}") for short, (full, tip) in zip(ASSIGNMENT_HEADERS, ASSIGNMENT_COLUMNS)]
        headers = headers[:3] + extra + headers[3:]
        cells = [row[:3] + assignment_cells(peak) + row[3:] for peak, row in zip(peaks, cells)]
        copy_headers = copy_headers[:3] + [full for full, _tip in ASSIGNMENT_COLUMNS] + copy_headers[3:]
        numbers = tuple(column if column < 3 else column + 3 for column in PEAK_NUMBERS) + (5,)
    widget = table(headers, cells, parent, name, numbers=numbers, row_numbers=False, copy_headers=copy_headers)
    # Keep the warning beside q in a narrow pane. Only move the visual section:
    # copying a row retains the established order and full headers with units.
    header = widget.horizontalHeader()
    trust = next(index for index, (name, _tip) in enumerate(headers) if name == "trust")
    header.moveSection(header.visualIndex(trust), 1)
    widget.setProperty("gimapCompactTable", True)
    return widget


def selected_row(view: Optional[QTableWidget]) -> int:
    """The current row of ``view`` (−1 when there is none or it is gone)."""
    try:
        return view.currentRow() if view is not None else -1
    except RuntimeError:
        return -1


__all__ = [
    "ASSIGNMENT_COLUMNS", "ASSIGNMENT_HEADERS", "assigned", "assignment_cells", "EDGE_NOTE", "EDGE_VERDICT", "LastColumnFill", "ORIENTATION_WORDS", "PEAK_COLUMNS", "PEAK_HEADERS", "PEAK_LEGEND",
    "PEAK_NUMBERS", "ROLE", "SIZE_NEXT", "SIZE_NEXT_TRANSMISSION", "TRUST_WORDS", "compact_orientation", "compact_trust", "coverage_notes", "listed",
    "peak_cells", "peak_headers", "peak_rows", "peak_table", "ring_summary", "selected_row", "short_orientation",
    "table", "trust",
]
