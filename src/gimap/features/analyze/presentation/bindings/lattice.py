"""Analyze ▸ Lattice (GISAXS frames): the window of an ordered structure in the film and its reflections drawn on the
detector image or the q_y–q_z map, and where they cross I(q_y) and I(q_z) (``application/lattice_overlay``).

The positions are drawn while the window's Show box is ticked, also after the window is closed; ``_sync_lattice`` is
called with ``_sync_reflections``, whenever the image or the curves are drawn."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.geometry.q_inverse import q_of_positions

from ...application import GISAXS
from ...application.lattice_overlay import FROM_RINGS_FITTED, FROM_RINGS_FITTED_BAND
from ...application.lattice_overlay import (FROM_CUT_MAXIMUM, FROM_RINGS, FROM_RINGS_TENTATIVE,
                                            FROM_RINGS_TENTATIVE_SET, NO_GEOMETRY, LatticeOverlay, LatticeSetup,
                                            cut_marks, cut_spans, lattice_overlay, setup_from_cut, setup_from_maximum,
                                            setup_from_rings)
from ...application.lattice_refine import LatticeFit, refine_lattice
from ...domain.crystal import REFLECTED, TRANSMITTED
from ...domain.mesophase_lattice import BY_KEY, RING, ROD
from ..reflection_layer import SOLID, ReflectionLayer, Spots
from ..views.lattice_view import make_lattice_button

LATTICE_COLOR = "#ff5fd2"


def _with_lattice_marks(marks, layer):
    """The plot's marks for a saved figure (``marks``: those it had, or None) and the Lattice window's on the cut."""
    def both():
        lines, names = marks() if marks is not None else ((), ())
        extra = layer.figure_lines()
        return [*lines, *extra], [*names, *([(tr("Lattice"), LATTICE_COLOR)] if extra else [])]
    return both
FOUND_COLOR = "#38e8ff"
"""The maxima Refine from the Frame used."""
FOUND_SIZE = 5.0
FOUND_TIP = "{label} {channel}: maximum used by Refine from the Frame"
SAME = (0.0005, 0.00005, 0.0005)
"""d₁ (nm), s and αc (°) closer than these are the refined values: the record then carries the refinement."""
SPOT_SIZE = 9.0
LEGEND = "{structure}, d₁ = {d} nm"
LEGEND_CRITICAL = "{structure}, d₁ = {d} nm, αc = {critical}°"
SPOT_TIP = "{label}  q∥ = {q_parallel} Å⁻¹, qz = {qz} Å⁻¹ ({channel})"
CHANNELS = {"T": "T: scattered from the incident wave", "R": "R: scattered from the wave the substrate reflected"}
WEDGE = "{tip}; {gap} Å⁻¹ inside the missing wedge, seen through the width of the spot"
BORDER_POINTS = 64
LABEL_NEAR = 0.03
"""Labels closer than this part of the view (in x and in y) are joined: two reflections that coincide."""
CHAR_PX = 7.5
"""About the width of a label's character on screen (pixels), to keep labels on one row apart."""
LINE_PX = 16.0
"""About the height of a label's line on screen (pixels): labels closer than this in y are on one row."""
DETECTOR, Q_MAP = "detector", "qmap"
"""The pictures the lattice is drawn on (``DetectorView.image_context``)."""


def _map_range(analysis) -> Optional[tuple]:
    """The q_y and q_z the frame spans: those of its q map, else of its border."""
    rsm = analysis.reduction.reciprocal_space_map
    if rsm is not None:
        return rsm.q_parallel_range, rsm.qz_range
    rows, columns = analysis.data.shape[:2]
    edge_x, edge_y = np.linspace(0, columns, BORDER_POINTS), np.linspace(0, rows, BORDER_POINTS)
    x = np.concatenate([edge_x, edge_x, np.zeros(BORDER_POINTS), np.full(BORDER_POINTS, columns)])
    y = np.concatenate([np.zeros(BORDER_POINTS), np.full(BORDER_POINTS, rows), edge_y, edge_y])
    qy, qz = q_of_positions(analysis.geometry, x, y)
    if not (np.isfinite(qy).any() and np.isfinite(qz).any()):
        return None
    return (float(np.nanmin(qy)), float(np.nanmax(qy))), (float(np.nanmin(qz)), float(np.nanmax(qz)))


def _place(placed: list, x: float, y: float, text: str, near: tuple[float, float], char: float = 0.0,
           line: float = 0.0) -> None:
    """Add a label at (x, y), join it to one at practically the same place, or leave it out where it would overlap
    one on the same row (``char``: a character's width in x, labels starting at their spot; ``line``: a line's
    height in y, so that labels stacked closer than a line, as the tops of rings are, do not overlap)."""
    for index, (x0, y0, text0) in enumerate(placed):
        if abs(y - y0) <= near[1] and abs(x - x0) <= near[0]:
            placed[index] = (x0, y0, f"{text0}, {text}")
            return
    row = max(near[1], abs(line))
    for x0, y0, text0 in placed:
        if abs(y - y0) < row and char > 0 and min(x, x0) + char * (len(text0) if x0 <= x else len(text)) > max(x, x0):
            return  # (its spot keeps its tooltip and its row of the table)
    placed.append((x, y, text))


class LatticeMixin:
    """Needs ``detector_view``, ``phases_button``, ``top_plot``, ``bottom_plot`` and ``view_model``."""

    _lattice_dialog = None

    def _setup_lattice(self) -> None:
        self.lattice_setup = LatticeSetup()
        self.lattice_button = make_lattice_button(self.detector_view)
        toolbar = self.detector_view.toolbar_layout
        toolbar.insertWidget(toolbar.indexOf(self.phases_button) + 1, self.lattice_button)
        self.lattice_button.setVisible(False)
        self.lattice_button.toggled.connect(self._lattice_toggled)
        self._lattice_image = ReflectionLayer(self.detector_view.plot)
        self._lattice_cuts = (ReflectionLayer(self.top_plot.plot), ReflectionLayer(self.bottom_plot.plot))
        for plot, layer in zip((self.top_plot, self.bottom_plot), self._lattice_cuts):
            plot.figure_marks = _with_lattice_marks(plot.figure_marks, layer)  # (a saved plot keeps its marks)
        self.analysisShown.connect(self._lattice_analysis_shown)

    def _lattice_analysis_shown(self, analysis) -> None:
        gisaxs = analysis is not None and analysis.kind == GISAXS
        self.lattice_button.setVisible(gisaxs or self.lattice_button.isChecked())
        fit = self._lattice_dialog.fit if self._lattice_dialog is not None else None
        frame = getattr(self, "_lattice_fit_frame", None)
        if fit is not None and (analysis is None or frame is None or frame[0] is not analysis.data
                                or frame[1] != analysis.geometry):
            self.tasks.cancel("lattice-refine")
            self._lattice_dialog.clear_fit()  # (the maxima found are those of another frame)

    def _lattice_refine(self, fit_critical: bool) -> None:
        """Refine from the Frame, in the background: the spots of the window's structure on the frame shown."""
        dialog, analysis = self._lattice_dialog, self.view_model.state.analysis
        if dialog is None:
            return
        if analysis is None or analysis.reduction is None or analysis.kind != GISAXS or analysis.geometry is None:
            dialog.show_fit(LatticeFit(dialog.setup(), dialog.setup(), reason=NO_GEOMETRY, values={}))
            return
        setup, geometry, map_range = dialog.setup(), analysis.geometry, _map_range(analysis)
        data, valid = analysis.data, analysis.valid

        def work():
            return refine_lattice(setup, geometry, map_range, data, valid, fit_critical=fit_critical)

        def done(fit):
            if self._lattice_dialog is dialog and self.view_model.state.analysis is analysis:
                self._lattice_fit_frame = (analysis.data, analysis.geometry)
                dialog.show_fit(fit)
                self._sync_lattice()

        def failed(message, _trace):
            if self._lattice_dialog is dialog:
                dialog.show_fit(LatticeFit(setup, setup, reason=message, values={}))

        self.tasks.submit("lattice-refine", work, on_done=done, on_error=failed)

    # -- the window ------------------------------------------------------------------------

    def open_lattice(self):
        """Show the Lattice window (made at the first call) and return it."""
        if self._lattice_dialog is None:
            from ..lattice_dialog import LatticeDialog

            self._lattice_dialog = LatticeDialog(self, self.lattice_setup)
            self._lattice_start_from_cut(self._lattice_dialog)
            if hasattr(self, "model_free_panel"):
                self.model_free_panel.reportShown.connect(self._lattice_follow_rings)
            self._lattice_dialog.changed.connect(self._lattice_changed)
            self._lattice_dialog.refineRequested.connect(self._lattice_refine)
            self._lattice_dialog.finished.connect(self._lattice_closed)
        dialog = self._lattice_dialog
        dialog.show()
        dialog.raise_()
        if not self.lattice_button.isChecked():
            self.lattice_button.blockSignals(True)
            self.lattice_button.setChecked(True)
            self.lattice_button.blockSignals(False)
        self._sync_lattice()
        return dialog

    def _lattice_start_from_cut(self, dialog) -> None:
        """At the first opening, with nothing chosen yet: the rings Results indexed on the frame, else the structure
        and d₁ the frame's horizontal cut names. A cut that names no structure gives d₁ from its maximum, and nothing
        is drawn until the person chooses the structure (``LatticeDialog.await_choice``): the marks of a structure
        the frame does not name would look like a finding."""
        analysis = self.view_model.state.analysis
        if self.lattice_setup != LatticeSetup() or analysis is None or analysis.kind != GISAXS:
            return
        report = self.model_free_panel.report_of(analysis) if hasattr(self, "model_free_panel") else None
        started = setup_from_rings((getattr(report, "rod_ring", None) or {}).get("rings"), self.lattice_setup)
        reduction = getattr(analysis, "reduction", None)
        horizontal = reduction.curve("horizontal") if reduction is not None else None
        if started is None:
            started = setup_from_cut(horizontal, self.lattice_setup)
        if started is not None:
            self.lattice_setup = started[0]
            dialog.start_from_cut(*started)
            return
        maximum = setup_from_maximum(horizontal, self.lattice_setup)
        if maximum is not None:
            self.lattice_setup = maximum[0]
            dialog.start_from_cut(*maximum, FROM_CUT_MAXIMUM)
        dialog.await_choice()

    def _lattice_follow_rings(self, analysis) -> None:
        """New numbers of the frame shown (the film's αc set, say): a window still on the rings it started from, or on
        nothing chosen, takes the rings Results now gives."""
        dialog = self._lattice_dialog
        if dialog is None or analysis is None or analysis is not self.view_model.state.analysis:
            return
        if (dialog.origin_banner() not in (FROM_RINGS, FROM_RINGS_TENTATIVE, FROM_RINGS_TENTATIVE_SET,
                                           FROM_RINGS_FITTED, FROM_RINGS_FITTED_BAND, FROM_CUT_MAXIMUM)
                and dialog.setup() != LatticeSetup()):
            return
        report = self.model_free_panel.report_of(analysis)
        started = setup_from_rings((getattr(report, "rod_ring", None) or {}).get("rings"), dialog.setup())
        if started is None or (started[0] == dialog.setup() and dialog.origin_banner() == started[2]):
            return
        self.lattice_setup = started[0]
        dialog.start_from_cut(*started)
        self._sync_lattice()

    def _lattice_toggled(self, checked: bool) -> None:
        if checked:
            self.open_lattice()
        elif self._lattice_dialog is not None and self._lattice_dialog.isVisible():
            self._lattice_dialog.hide()

    def _lattice_closed(self, *_args) -> None:
        if self.lattice_button.isChecked():
            self.lattice_button.blockSignals(True)
            self.lattice_button.setChecked(False)
            self.lattice_button.blockSignals(False)

    def _lattice_changed(self) -> None:
        self.lattice_setup = self._lattice_dialog.setup()
        self._sync_lattice()

    def _dispose_lattice(self) -> None:
        if self._lattice_dialog is not None:
            try:
                self.model_free_panel.reportShown.disconnect(self._lattice_follow_rings)
            except (AttributeError, TypeError, RuntimeError):
                pass
            self._lattice_dialog.dispose()
            self._lattice_dialog.close()
            self._lattice_dialog.deleteLater()
            self._lattice_dialog = None

    # -- the positions ---------------------------------------------------------------------

    def lattice_overlay_now(self) -> Optional[LatticeOverlay]:
        """The reflections on the frame shown, or ``None`` without a GISAXS frame."""
        analysis = self.view_model.state.analysis
        if analysis is None or analysis.reduction is None or analysis.kind != GISAXS:
            return None
        map_range = _map_range(analysis) if analysis.geometry is not None else None
        try:
            return lattice_overlay(self.lattice_setup, analysis.geometry, map_range)
        except ValueError as error:
            return LatticeOverlay(self.lattice_setup, reason=str(error))

    def _clear_lattice(self) -> None:
        self._lattice_image.clear()
        for layer in self._lattice_cuts:
            layer.clear()

    def _sync_lattice(self) -> None:
        if not hasattr(self, "_lattice_image"):
            return
        dialog = self._lattice_dialog
        if dialog is None or not (dialog.isVisible() or dialog.shown):  # (nothing to show: no work at each redraw)
            self.view_model.lattice_notes = {}
            self._clear_lattice()
            return
        overlay = self.lattice_overlay_now()
        dialog.show_overlay(overlay)
        drawn = overlay is not None and not overlay.reason and dialog.shown
        self.view_model.lattice_notes = {"lattice_overlay": self._lattice_record(overlay)} if drawn else {}
        if not drawn:
            self._clear_lattice()
            return
        shown = self.detector_view.image_context  # (the view chosen may still be computing)
        analysis = self.view_model.state.analysis
        if shown in (DETECTOR, Q_MAP):
            if shown == DETECTOR:
                rows, columns = analysis.data.shape[:2]
                extent = ((0.0, float(columns)), (0.0, float(rows)))
            else:
                extent = _map_range(analysis)
            self._draw_lattice_image(overlay, detector=shown == DETECTOR, extent=extent)
        else:
            self._lattice_image.clear()
        top, bottom = cut_marks(overlay, *cut_spans(analysis))
        for layer, marks in zip(self._lattice_cuts, (top, bottom)):
            layer.draw([], lines=[(LATTICE_COLOR, x, text) for x, text in marks])

    def _lattice_record(self, overlay: LatticeOverlay) -> dict:
        """The overlay's record, with the refinement when the fields hold its values."""
        record = overlay.record()
        fit = self._lattice_dialog.fit if self._lattice_dialog is not None else None
        if fit is not None and fit.fitted:
            setup, refined = overlay.setup, fit.setup
            if all(abs(a - b) <= tolerance for a, b, tolerance in zip(
                    (setup.d1_nm, setup.vertical_scale, setup.critical_angle_deg),
                    (refined.d1_nm, refined.vertical_scale, refined.critical_angle_deg), SAME)):
                record["refined_from_frame"] = fit.record()
        return record

    def _found_spots(self, detector: bool, inside) -> Optional[Spots]:
        """The maxima the last refinement used, on this frame."""
        fit = self._lattice_dialog.fit if self._lattice_dialog is not None else None
        if fit is None or not fit.spots:
            return None
        analysis = self.view_model.state.analysis
        found = Spots(FOUND_COLOR)
        x = np.array([spot.x_px for spot in fit.spots])
        y = np.array([spot.y_px for spot in fit.spots])
        if not detector:
            x, y = q_of_positions(analysis.geometry, x, y)
        for spot, xi, yi in zip(fit.spots, x, y):
            if math.isfinite(xi) and math.isfinite(yi) and inside(xi, yi):
                found.x.append(float(xi))
                found.y.append(float(yi))
                found.sizes.append(FOUND_SIZE)
                found.hollow.append(True)
                found.tips.append(trf(FOUND_TIP, label=spot.label, channel=spot.channel))
        return found

    def _draw_lattice_image(self, overlay: LatticeOverlay, *, detector: bool, extent) -> None:
        """Spots, rods and sheets inside ``extent`` (``((x0, x1), (y0, y1))`` of the view). A reflection is labelled
        once: its T spot when T is drawn, else its R spot, on the +q_∥ side or else the −q_∥ side."""
        (x0, x1), (y0, y1) = (sorted(pair) for pair in extent)

        def inside(x, y):
            with np.errstate(invalid="ignore"):
                return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)

        spots, placed, chosen = Spots(LATTICE_COLOR), [], {}
        near = (LABEL_NEAR * (x1 - x0), LABEL_NEAR * (y1 - y0))
        char, line = self._lattice_char_width(x1 - x0), self._lattice_line_height(y1 - y0)
        for spot in overlay.spots:
            x, y = (spot.x_px, spot.y_px) if detector else (spot.qy, spot.qz)
            if not (math.isfinite(x) and math.isfinite(y) and inside(x, y)):
                continue
            label = overlay.features[spot.feature].label
            tip = trf(SPOT_TIP, label=label, q_parallel=f"{abs(spot.q_parallel):.4f}", qz=f"{spot.qz:.4f}",
                      channel=tr(CHANNELS[spot.channel]))
            spots.x.append(float(x))
            spots.y.append(float(y))
            spots.sizes.append(SPOT_SIZE)
            spots.hollow.append(spot.channel != TRANSMITTED)
            spots.tips.append(trf(WEDGE, tip=tip, gap=f"{spot.wedge:.1e}") if spot.wedge > 0 else tip)
            rank = (spot.channel == TRANSMITTED, spot.q_parallel >= 0)
            if spot.feature not in chosen or rank > chosen[spot.feature][0]:
                text = label if spot.channel == TRANSMITTED else f"{label} R"
                chosen[spot.feature] = (rank, float(x), float(y), text)
        for _rank, x, y, text in sorted(chosen.values(), key=lambda item: not item[0][0]):  # T's first, low |q| first
            _place(placed, x, y, text, near, char, line)
        spots.labels.extend((x, y, text, 1.0) for x, y, text in placed)
        arcs, ends, rods, height = [], [], {}, line
        for line in overlay.lines:
            xs, ys = (line.x_px, line.y_px) if detector else (line.qy, line.qz)
            kept = inside(xs, ys)
            xs, ys = np.where(kept, xs, np.nan), np.where(kept, ys, np.nan)
            finite = np.flatnonzero(np.isfinite(xs) & np.isfinite(ys))
            if finite.size < 2:
                continue
            feature = overlay.features[line.feature]
            solid = feature.kind == RING and line.channel == TRANSMITTED  # (rings: T solid, R dashed)
            arcs.append((LATTICE_COLOR, xs, ys, SOLID) if solid else (LATTICE_COLOR, xs, ys))
            if feature.kind == RING:  # labelled at its top
                top = finite[int(np.argmax(np.asarray(line.qz)[finite]))]
                _place(ends, float(xs[top]), float(ys[top]), f"{feature.label} {line.channel}", near, char, height)
            elif feature.kind == ROD:  # labelled at its top, on the +q_∥ side if that one is drawn
                positive = bool(line.qy[finite[-1]] >= 0)
                if line.feature not in rods or positive:
                    rods[line.feature] = (abs(float(line.qy[finite[-1]])), float(xs[finite[-1]]),
                                          float(ys[finite[-1]]), feature.label)
            else:
                end = finite[0] if detector else finite[-1]
                _place(ends, float(xs[end]), float(ys[end]), f"{feature.label} {line.channel}", near, char, height)
        rod_labels: list = []
        for _q, x, y, text in sorted(rods.values()):  # the lowest q first; one that would overlap is left out
            _place(rod_labels, x, y, text, near, char, height)
        texts = [(x, y, text, LATTICE_COLOR) for x, y, text in [*rod_labels, *ends]]
        setup = overlay.setup
        named = {"structure": tr(BY_KEY[setup.structure].short), "d": f"{setup.d1_nm:g}"}
        legend = [(trf(LEGEND_CRITICAL, critical=f"{overlay.critical_deg:.3g}", **named) if overlay.critical_deg > 0
                   else trf(LEGEND, **named), LATTICE_COLOR)]  # (a saved figure says the αc the lines were drawn at)
        found = self._found_spots(detector, inside)
        self._lattice_image.draw([spots, found] if found is not None else [spots], arcs=arcs, legend=legend,
                                 texts=texts)

    def _lattice_char_width(self, extent_width: float) -> float:
        """A label character's width in the view's x units, from the view's current scale (else from the extent)."""
        box = self.detector_view.view_box
        (left, right), _ = box.viewRange()
        if box.width() > 1 and right > left:
            return CHAR_PX * (right - left) / box.width()
        return CHAR_PX * extent_width / 500.0

    def _lattice_line_height(self, extent_height: float) -> float:
        """A label line's height in the view's y units, from the view's current scale (else from the extent)."""
        box = self.detector_view.view_box
        _, (bottom, top) = box.viewRange()
        if box.height() > 1 and top > bottom:
            return LINE_PX * (top - bottom) / box.height()
        return LINE_PX * extent_height / 500.0

    def lattice_count(self) -> int:
        """Items of the lattice drawn on the image (tests)."""
        return self._lattice_image.shown if hasattr(self, "_lattice_image") else 0


__all__ = ["LATTICE_COLOR", "LatticeMixin"]
