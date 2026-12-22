"""What Analyze draws: the detector or q map with overlays, and the curve plots."""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import QSignalBlocker

from src.gimap.app.presentation.components.image_extent import filled_extent
from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.figures import gap_ranges
from src.gimap.shared.geometry.q_inverse import horizon_qz

from .detector_range import DetectorRangeMixin
from .detector_sum import DetectorSumMixin
from .position_centre import PositionCentreMixin
from ...application import (
    GISAXS,
    GIWAXS,
    lab_two_theta_deg,
    X_AXIS_TWO_THETA,
    FrameAnalysis,
    gisaxs_cut_tools,
    q_at_position,
    cake_point,
    detector_point,
    map_point,
    TRANSMISSION,
    q_from_two_theta,
    two_theta_deg,
)
from ...domain.specular_cut import specular_point
from ..texts import curve_title, message_text
from .regions import STANDARD_COLORS

SPECULAR_FOUND = ("Circle: the specular-like spot found on this frame at ({x}, {y}) px, which gives αi = {angle}°: "
                  "check that it is a reflected beam, not a hot pixel or the edge of the beam stop.")
SPECULAR_EXPECTED = "Cross: where the specular beam falls for the αi in use, {angle}°."


def show_specular_marks(view, analysis) -> None:
    """Once αi was measured on this frame: the specular-like spot found and where the αi in use puts it. The record is
    the one the analysis applies (``FrameAnalysis.incidence_measurement``: the same frame, sum and calibration);
    without it, or for a missing αi shown at 0°, nothing is drawn."""
    record = getattr(analysis, "incidence_measurement", None) or {}
    if not record or getattr(analysis, "incidence_preview", False):
        view.show_specular(None, None)
        return
    found = (record.get("specular") or {}).get("position_px")
    expected = specular_point(analysis.geometry)
    parts = []
    if found is not None:
        parts.append(trf(SPECULAR_FOUND, x=f"{found[0]:.1f}", y=f"{found[1]:.1f}",
                         angle=f"{record['specular']['deg']:.3g}"))
    if expected is not None:
        parts.append(trf(SPECULAR_EXPECTED, angle=f"{analysis.geometry.incidence_deg:.3g}"))
    view.show_specular(found, expected, "\n".join(parts))

LOWER_PROFILES = (
    ("chi", "I(χ) of the regions"),
    ("box_qz", "q box: I(qz)"),
    ("box_qpar", "q box: I(q∥)"),
)
"""GIWAXS profiles the lower plot can show, in menu order."""
CHI_PROFILES = ("azimuthal", "sector_chi")
"""Curves shown with ``chi`` (and every region's I(χ))."""
COMBINED_GAPS = "No points in {curve} at {axis} {ranges}: the mask, or pixels no frame of the combination covers."
"""A cut of a combined frame with a gap: the frames were combined to fill the gaps, so where one is left is said."""
BOX_COLOR = "#facc15"
MASK_OUTLINE = "#f43f5e"
VIEW_DETECTOR, VIEW_Q_MAP, VIEW_CAKE = range(3)
NO_GEOMETRY_TEXT = "\u00a0"
"""Both curve plots of a frame without geometry: bare, with nothing to say (no ticks either). The banner over the
image and the Geometry step say what the frame lacks and what to do (as ``NO_FRAME_TEXT`` of the view before the
first file)."""
NOT_ANALYSED_TEXT = "No curves: this frame could not be analysed"
"""What both curve plots say for a frame that could not be read or reduced (``CurvePlot.set_empty_text``: shown in
the interface language): a failure is said where the curves would be."""
TOP_TITLE_GIWAXS = "I(q): full ring and sectors"
TOP_TIP_GIWAXS = "I(q): full ring and sectors — drag the purple band to move the ring of I(χ)"
"""The upper plot of a GIWAXS frame: a short title, how to move the ring of I(χ) in its tooltip."""
PLOT_SIDES ={"both_abs": "folded", "mean": "folded", "positive": "positive", "negative": "negative"}
"""The halves chosen for Fitting (Cuts step) → what the upper plot of a GISAXS frame shows first."""


def pixel_range(start, stop) -> str:
    """A region's half-open pixel range ``(start, stop)`` as people count pixels: ``592–602`` (both included)."""
    start, stop = int(start), int(stop)
    return f"{start}–{max(start, stop - 1)}"


def cake_title(analysis: FrameAnalysis) -> str:
    """The title of the Cake view (the frame unwrapped onto χ–q)."""
    return trf("{name} — unwrapped", name=analysis.path.name)


def _horizontal_where(reduction, *, short: bool, incidence=None) -> str:
    """Where the horizontal cut lies. Without αi (``incidence`` not above 0) the exit angle of the Yoneda band is
    measured from the direct beam, not from the sample horizon: the band is named without it."""
    markers = reduction.markers
    yoneda, source = markers.get("yoneda"), markers.get("horizontal_source")
    if source == "yoneda" and yoneda is not None and incidence is not None and not incidence > 0:
        return tr("Yoneda band" if short else "at the Yoneda band (αf needs αi)")
    if source == "yoneda" and yoneda is not None and getattr(yoneda, "too_high", False):  # above any critical angle
        template = ("brightest row αf {alpha}° (no Yoneda band)" if short else
                    "at the brightest diffuse row (αf = {alpha}°, above any critical angle: not a Yoneda band)")
        return tr(template).format(alpha=f"{yoneda.alpha_f_deg:.3f}")
    if source == "yoneda" and yoneda is not None:
        template = "Yoneda αf {alpha}°" if short else "at the Yoneda band (αf = {alpha}°)"
        return tr(template).format(alpha=f"{yoneda.alpha_f_deg:.3f}")
    if source == "manual":
        return tr("set by hand")
    if source == "series":  # the cut of one frame, held for every frame of a series (``use_cases.held_cut``)
        return tr("cut of the series" if short else "the cut of the series")
    return tr("above the horizon" if short else "just above the horizon (no Yoneda band found)")


def incidence_of(analysis: FrameAnalysis):
    """The αi the frame's curves use (``None``: no geometry)."""
    return None if analysis.geometry is None else analysis.geometry.incidence_deg


def cut_lines(analysis: FrameAnalysis) -> list[str]:
    """Where the two GISAXS cuts are, in detector pixels taken from the curves themselves (both ends included). A
    vertical band can be automatic, set by hand or held for a series."""
    reduction = analysis.reduction
    if reduction is None or reduction.kind != GISAXS:
        return []
    incidence = incidence_of(analysis)
    lines = []
    horizontal, vertical = reduction.curve("horizontal"), reduction.curve("vertical")
    if horizontal is not None and "gisaxs_cut" in horizontal.region:
        low, high = horizontal.region["qz_edges"]
        lines.append(f"I(qy) · qz {low:.5g}–{high:.5g} Å⁻¹ · {_horizontal_where(reduction, short=True, incidence=incidence)}")
    elif horizontal is not None:
        lines.append(tr("Horizontal cut I(qy) over rows {rows}, {where}.").format(
            rows=pixel_range(*horizontal.region["rows"]), where=_horizontal_where(reduction, short=False, incidence=incidence)))
    if vertical is not None and "gisaxs_cut" in vertical.region:
        low, high = vertical.region["qy_edges"]
        lines.append(f"I(qz) · qy {low:.5g}–{high:.5g} Å⁻¹")
    elif vertical is not None:
        geometry = analysis.geometry
        centre = vertical.region.get("center_column")
        on_beam = geometry is not None and centre is not None and abs(float(centre) - geometry.beam_center_x_px) < 0.01
        held = (reduction.markers.get("series_cut") or {}).get("vertical_columns") is not None
        template = (
            "Vertical cut I(qz) over columns {columns} (the cut of the series)." if held
            else "Vertical cut I(qz) over columns {columns} (automatic)." if reduction.markers.get("vertical_source") == "automatic"
            else "Vertical cut I(qz) over columns {columns} (the beam centre)." if on_beam
            else "Vertical cut I(qz) over columns {columns} (set by hand)."
        )
        lines.append(tr(template).format(columns=pixel_range(*vertical.region["columns"])))
    if (getattr(analysis, "metadata", None) or {}).get("combined_positions"):
        for name, curve in (("I(qy)", horizontal), ("I(qz)", vertical)):
            ranges = gap_ranges(curve.x) if curve is not None else []
            if ranges:
                said = ", ".join(f"{low:.3g}–{high:.3g}" for low, high in ranges[:3])
                said += " …" if len(ranges) > 3 else ""
                lines.append(trf(COMBINED_GAPS, curve=name, axis=curve.x_label, ranges=said))
    return lines


class DisplayMixin(DetectorRangeMixin, DetectorSumMixin, PositionCentreMixin):
    """Own the image view, its overlays and both curve plots."""

    def _view_chosen(self, _index: int) -> None:
        self.detector_view.set_pick_mode(False)
        self._show_image(keep_view=False)
        self._update_center_control()
        self._refresh_overlay()

    def _horizontal_band_moved(self, low: float, high: float) -> None:
        self.view_model.set_horizontal_band(low, high)
        self.run_analysis()

    def _vertical_band_moved(self, low: float, high: float) -> None:
        self.view_model.set_vertical_band(low, high)
        self.run_analysis()

    def _position_clicked(self, x: float, y: float) -> None:
        analysis = self.view_model.state.analysis
        if analysis is None or analysis.kind != GISAXS or self.view_combo.currentIndex() != 0:
            return
        geometry = analysis.geometry
        if geometry is not None and geometry.sample_roll_deg:
            qy, _ = gisaxs_cut_tools.q_at(geometry, x, y)
            x = gisaxs_cut_tools.axis_to_unit(geometry, gisaxs_cut_tools.UNIT_PIXEL, "qy", qy)[0]
            if not np.isfinite(x):
                return
        half = self.view_model.state.gisaxs.vertical_half_width_px
        self.view_model.set_vertical_band(x - half, x + half)
        self.run_analysis()

    def _auto_cuts(self) -> None:
        self.view_model.reset_cuts()
        self.run_analysis()

    def _empty_views(self, sentence: str) -> None:
        """No frame is shown: no image, no mask or region outlines, no curves (forgotten too: a theme or Log
        change does not draw them again), no axis names of the frame before, no ring band, no banner. Both
        plots say ``sentence`` (English, a key of the table; a blank: nothing) instead of an empty grid with
        ticks that mean nothing."""
        self._mask_inputs_changed()
        self.detector_view.clear()
        self.shape_layer.clear()
        self._clear_reflections()
        for plot in (self.top_plot, self.bottom_plot):
            plot.set_curves([])
            plot.set_title("")
            plot.set_labels("", "")
            plot.set_empty_text(sentence)
        self.top_plot.hide_window()  # the I(χ) ring band of the last GIWAXS frame
        self.lower_choice.hide()
        self._plot_keys = {"top": [], "bottom": []}
        self.banner.hide()

    def show_pixel_maxima(self):
        if self.view_combo.currentIndex() != VIEW_DETECTOR:
            self.set_view(VIEW_DETECTOR)
        self._start_detector_range()

    def set_view(self, index: int) -> None:
        """Show the detector (0), the q map (1) or the cake (2), when the frame has it."""
        if index != VIEW_DETECTOR and not self.view_combo.isEnabled():
            return
        with QSignalBlocker(self.view_combo):
            self.view_combo.setCurrentIndex(int(index))
        self._view_chosen(int(index))

    def _show_image(self, *, keep_view: bool) -> None:
        analysis = self.view_model.state.analysis
        view = self.detector_view
        if analysis is None:
            view.clear()
            self.shape_layer.clear()
            self._sync_reflections()
            return
        reduction = analysis.reduction
        rsm = reduction.reciprocal_space_map if reduction is not None else None
        index = self.view_combo.currentIndex()
        view.set_aspect_locked(index != VIEW_CAKE)
        if index == VIEW_CAKE and reduction is not None and reduction.kind != GISAXS:
            self._show_cake(analysis, keep_view=keep_view)
            return
        if index == VIEW_Q_MAP and rsm is not None:
            (q0, q1), (z0, z1) = rsm.q_parallel_range, rsm.qz_range
            view.set_image(
                np.flipud(rsm.image), rect=(q0, z0, q1 - q0, z1 - z0), y_down=False,
                title=analysis.path.name, x_label=rsm.x_label, y_label="qz (Å⁻¹)", keep_view=keep_view,
                context="qmap", fit_rect=filled_extent(np.flipud(rsm.image), (q0, z0, q1 - q0, z1 - z0)),
            )
            view.clear_overlays()
            self._show_q_map_marks(analysis, rsm, keep_view=keep_view)
            box = self.view_model.state.giwaxs.box
            if box is not None and analysis.kind != TRANSMISSION:
                view.show_box(box.q_parallel[0], box.qz[0], box.q_parallel[1], box.qz[1])
            self._refresh_shapes()
            self._sync_reflections()  # the phases' reflections in this view (``bindings/indexing.py``)
            return
        view.set_image(
            analysis.data, valid=analysis.valid, title=analysis.path.name,
            x_label="x (pixel)", y_label="y (pixel)", keep_view=keep_view, context="detector",
        )
        self._show_overlays(analysis)
        self._refresh_shapes()
        self._sync_reflections()

    def _show_q_map_marks(self, analysis: FrameAnalysis, rsm, *, keep_view: bool) -> None:
        """The beam centre (the direct beam: q∥ = qz = 0) and the sample horizon (qz = k sin αi) on the q map."""
        geometry = analysis.geometry
        if geometry is None:
            return
        view = self.detector_view
        axis = "qy" if str(rsm.x_label).startswith("qy") else "q_parallel"
        beam = q_at_position(geometry, geometry.beam_center_x_px, geometry.beam_center_y_px)
        view.show_beam_center(beam[axis], beam["qz"], movable=False, keep_in_view=True)
        if analysis.kind == TRANSMISSION:  # no sample surface: no horizon
            view.show_horizon(None)
        else:
            view.show_horizon(horizon_qz(geometry))
        if not keep_view:
            view.fit_view()

    # -- the cake (χ against q) -------------------------------------------------------------

    def _show_cake(self, analysis: FrameAnalysis, *, keep_view: bool) -> None:
        cached = getattr(self, "_cake", None)
        if cached is not None and cached[0] is analysis:
            cake = cached[1]
            (q0, q1), (c0, c1) = cake.q_range, cake.chi_range
            self.detector_view.set_image(
                cake.image, valid=np.isfinite(cake.image), rect=(q0, c0, q1 - q0, c1 - c0), y_down=False,
                title=cake_title(analysis), x_label="q (Å⁻¹)", y_label="χ (°)", keep_view=keep_view,
                context="cake",
            )
            self.detector_view.clear_overlays()
            self._refresh_shapes()
            self._sync_reflections()
            return
        self.detector_view.title_label.setText(tr("Unwrapping onto χ–q …"))
        self.tasks.submit(
            "cake",
            lambda: self.view_model.cake(analysis),
            on_done=lambda cake: self._cake_ready(analysis, cake, keep_view),
            on_error=lambda message, _details: self._status(trf("Could not unwrap the frame: {error}", error=message_text(message)), "error"),
        )

    def _cake_ready(self, analysis: FrameAnalysis, cake, keep_view: bool) -> None:
        self._cake = (analysis, cake)
        if analysis is self.view_model.state.analysis and self.view_combo.currentIndex() == VIEW_CAKE:
            self._show_cake(analysis, keep_view=keep_view)

    def _refresh_shapes(self) -> None:
        """Masks drawn on the detector; region outlines on the q map; region rectangles on the cake."""
        index = self.view_combo.currentIndex()
        edits = self.view_model.state.corrections.mask_shapes
        simple = all(edit.kind in ("rectangle", "polygon") and edit.mode == "exclude" for edit in edits)
        analysis = self.view_model.state.analysis
        preview = getattr(self, "_mask_candidate_image", None)  # an edit previewed, not yet applied: it stays shown
        candidate = getattr(self, "_mask_candidate", None)
        if preview is not None and (candidate is None or candidate[0] is not analysis):  # (on its own frame only)
            preview = None
        self.shape_layer.set_mask_image(
            preview if index == VIEW_DETECTOR and preview is not None else
            analysis.drawn_mask if index == VIEW_DETECTOR and analysis is not None and not simple else None)
        if index == VIEW_DETECTOR:
            outlines = []
            for shape in (edits if simple else ()):
                points = list(shape.points)
                if shape.kind == "rectangle":
                    (x0, y0), (x1, y1) = points
                    points = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
                points.append(points[0])
                outlines.append(([x for x, _y in points], [y for _x, y in points], MASK_OUTLINE))
            outlines += self.gisaxs_cut_shapes(VIEW_DETECTOR)[0]  # the person's GISAXS cuts, where they lie
            self.shape_layer.set_outlines(outlines)
            self.shape_layer.set_rects([])
            return
        outlines, rects = self.region_shapes(index)
        self.shape_layer.set_outlines(outlines)
        self.shape_layer.set_rects(rects)

    def _show_overlays(self, analysis: FrameAnalysis) -> None:
        view = self.detector_view
        view.clear_overlays()
        reduction = analysis.reduction
        if reduction is None:
            return
        markers = reduction.markers
        geometry = analysis.geometry
        centre = markers.get("beam_center")
        if centre is None and geometry is not None:
            centre = geometry.beam_center_x_px, geometry.beam_center_y_px
        if centre is not None:
            view.show_beam_center(*centre)
        if reduction.kind != TRANSMISSION and geometry is not None:
            line = geometry.horizon_line()
            if line is not None:
                (x, y), angle = line
                view.show_horizon(y, x=x, angle=angle)
            show_specular_marks(view, analysis)
        if reduction.kind == GISAXS and geometry is not None and not geometry.sample_roll_deg:
            if "gisaxs_cut" not in reduction.curve("horizontal").region:
                view.show_horizontal_band(*markers["horizontal_band"])
            view.show_vertical_band(*markers["vertical_band"])
            self._hide_unticked_bands()

    def _show_curves(self, analysis: FrameAnalysis) -> None:
        top, bottom = self.top_plot, self.bottom_plot
        top.hide_window()
        bottom.show()
        reduction = analysis.reduction
        self.lower_choice.setVisible(reduction is not None and reduction.kind != GISAXS)
        self._plot_keys = {"top": [], "bottom": []}
        if reduction is None:  # ``set_curves([])``: a Log or theme change then draws no curves of the frame before
            for plot in (top, bottom):  # the sentence over each empty plot (no axes of the frame before) says it
                plot.set_curves([])
                plot.set_title("")
                plot.set_labels("", "")
                plot.set_empty_text(NO_GEOMETRY_TEXT)
            return
        for plot in (top, bottom):  # a plot left without curves says so in its title
            plot.set_empty_text("")
        if reduction.kind == GISAXS:  # the automatic cuts and the person's (``bindings/gisaxs_cut_display.py``)
            self._show_gisaxs_curves(analysis)
            return
        self._show_giwaxs_curves(analysis)

    def _redraw_curves(self, analysis: FrameAnalysis) -> None:
        """The curves of ``analysis`` drawn again as they are (their titles and legends in the interface language,
        after a switch); a plot zoomed or panned by the person keeps its view."""
        kept = []
        for plot in (self.top_plot, self.bottom_plot):
            box = plot.plot.getViewBox()
            kept.append((box, box.viewRange(), box.autoRangeEnabled()))
        self._show_curves(analysis)
        for box, (x_range, y_range), auto in kept:  # only the axes the person set: the others follow the data
            if not auto[0]:
                box.setXRange(*x_range, padding=0)
            if not auto[1]:
                box.setYRange(*y_range, padding=0)

    def _region_curves(self, reduction, keys) -> list:
        """``(name, curve, colour)`` of the visible regions' curves among ``keys``, in list order."""
        colors = self.region_colors()
        names = {
            key: row.name for row in self._region_rows for key in (row.q_curve, row.chi_curve) if key
        }
        shown = []
        for key in keys:
            curve = reduction.curve(key)
            if curve is not None and not curve.is_empty and self.visible_region(key):
                shown.append((names.get(key) or curve_title(curve.title), curve, colors.get(key)))
        return shown

    def _show_giwaxs_curves(self, analysis: FrameAnalysis) -> None:
        top = self.top_plot
        reduction = analysis.reduction
        self._refresh_regions(analysis)
        q_keys = [row.q_curve for row in self._region_rows if row.q_curve]
        if reduction.curve("box_q") is not None:
            q_keys.append("box_q")
        family = self._region_curves(reduction, q_keys)
        top.set_title(TOP_TITLE_GIWAXS)
        top.title_label.setToolTip(tr(TOP_TIP_GIWAXS))
        x_label = family[0][1].x_label if family else "q (Å⁻¹)"
        mixed = len({curve.y_label for _name, curve, _color in family}) > 1
        label = tr("Intensity (see legend)") if mixed else family[0][1].y_label if family else ""
        top.set_labels(x_label, label)
        def legend(name, curve):
            name = "q box" if curve.key == "box_q" else name
            if mixed:
                return trf("{name} (sum)", name=name) if curve.region.get("aggregation") else trf("{name} (mean)", name=name)
            return name
        top.set_curves(
            [(legend(name, curve), curve.x, curve.intensity) for name, curve, _color in family],
            [color or BOX_COLOR for _name, _curve, color in family],
            bin_pixels=(family[0][1].pixels if reduction.kind == TRANSMISSION and len(family) == 1
                        and family[0][1].key == "radial" else None),
            errors=[curve.sigma for _name, curve, _color in family],
        )
        self._plot_keys["top"] = [curve.key for _name, curve, _color in family]
        window = reduction.markers.get("chi_q_window")
        if window is not None:
            top.show_window(*self._window_for_display(window, analysis), color=STANDARD_COLORS["ring"])
        self._fill_lower_choice(reduction)
        self._show_lower_profile()
        self._sync_reflections()

    def _fill_lower_choice(self, reduction) -> None:
        wanted = self.lower_choice.currentData() or self._lower_profile
        if wanted in CHI_PROFILES:
            wanted = "chi"
        with QSignalBlocker(self.lower_choice):
            self.lower_choice.clear()
            for key, title in LOWER_PROFILES:
                if key == "chi" or reduction.curve(key) is not None:
                    self.lower_choice.addItem(tr(title), key)  # made again with every frame: in the language now
            index = self.lower_choice.findData(wanted)
            self.lower_choice.setCurrentIndex(max(0, index))

    def _lower_profile_chosen(self, _index: int) -> None:
        self._lower_profile = self.lower_choice.currentData()
        self._show_lower_profile()

    def _show_lower_profile(self) -> None:
        if self._gisaxs_lower():  # a GISAXS frame: the cuts along qz, the sectors or the lines
            return
        bottom = self.bottom_plot
        analysis = self.view_model.state.analysis
        reduction = analysis.reduction if analysis is not None else None
        key = self.lower_choice.currentData()
        if reduction is not None and key == "chi":
            chi_keys = [row.chi_curve for row in self._region_rows if row.chi_curve]
            shown = self._region_curves(reduction, chi_keys)
            if not shown:
                bottom.set_curves([])  # forgotten too: Log I does not draw them again
                bottom.set_title("I(χ): no ring or region selected")
                self._plot_keys["bottom"] = []
                return
            bottom.set_title("I(χ) of the regions")
            labels = {curve.x_label for _name, curve, _color in shown}
            bottom.set_labels(labels.pop() if len(labels) == 1 else "χ or |χ| (°)", shown[0][1].y_label)
            bottom.set_curves([(name, curve.x, curve.intensity) for name, curve, _color in shown],
                              [color for _name, _curve, color in shown],
                              errors=[curve.sigma for _name, curve, _color in shown])
            self._plot_keys["bottom"] = [curve.key for _name, curve, _color in shown]
            return
        curve = reduction.curve(key) if reduction is not None and key else None
        if curve is None:
            bottom.set_curves([])
            bottom.set_title("I(χ): no ring selected")
            self._plot_keys["bottom"] = []
            return
        bottom.set_title(curve_title(curve.title))
        bottom.set_labels(curve.x_label, curve.y_label)
        bottom.set_curves([(curve.title.split(",")[0], curve.x, curve.intensity)], [BOX_COLOR],  # a key: translated
                          legend=[False], errors=[curve.sigma])  # one curve, named by the title
        self._plot_keys["bottom"] = [curve.key]

    # -- q ↔ 2θ for the I(χ) window ------------------------------------------------------

    def _uses_two_theta(self) -> bool:
        return self.view_model.state.giwaxs.x_axis == X_AXIS_TWO_THETA

    def _window_for_display(self, window, analysis: FrameAnalysis):
        if not self._uses_two_theta() or analysis.geometry is None:
            return window
        return tuple(two_theta_deg(np.asarray(window), analysis.geometry.wavelength_angstrom))

    def _chi_window_moved(self, low: float, high: float) -> None:
        analysis = self.view_model.state.analysis
        if self._uses_two_theta() and analysis is not None and analysis.geometry is not None:
            low, high = q_from_two_theta(np.array([low, high]), analysis.geometry.wavelength_angstrom)
        self.view_model.set_chi_window(float(low), float(high))
        self.run_analysis()

    # -- cursor readout ------------------------------------------------------------------

    def _readout(self, x: float, y: float) -> str:
        """Every coordinate of the point under the cursor (``application/readout.py``): q and its components,
        2θ, χ, αf (grazing incidence) and d; the detector view adds the pixel and its value in front."""
        analysis = self.view_model.state.analysis
        if analysis is None or analysis.geometry is None:
            return ""
        geometry, kind, view = analysis.geometry, analysis.kind, self.view_combo.currentIndex()
        if view == VIEW_Q_MAP:
            reduction = analysis.reduction
            rsm = reduction.reciprocal_space_map if reduction is not None else None
            name = "qy" if rsm is not None and str(rsm.x_label).startswith("qy") else "q∥"
            point = map_point(geometry, x, y, kind)
            parts = [f"q = {point['q']:.4f} Å⁻¹ ({name} = {x:.4f}, qz = {y:.4f})"]
        elif view == VIEW_CAKE:
            point = cake_point(geometry, x, y)
            parts = [f"q = {point['q']:.4f} Å⁻¹"]
        else:
            point = detector_point(geometry, x, y, kind)
            inner = f"q∥ = {point['q_parallel']:.4f}" if kind not in (GISAXS, TRANSMISSION) else f"qy = {point['qy']:.4f}"
            parts = [f"q = {point['q']:.4f} Å⁻¹ ({inner}, qz = {point['qz']:.4f})"]
        angles = [f"2θ = {point['two_theta_deg']:.3f}°" if point.get("two_theta_deg") is not None else "",
                  f"χ = {point['chi_deg']:.1f}°",
                  f"αf = {point['alpha_f_deg']:.3f}°" if point.get("alpha_f_deg") is not None else "",
                  f"d = {point['d_angstrom']:.4g} Å" if point.get("d_angstrom") is not None else ""]
        lab = lab_two_theta_deg(point.get("d_angstrom")) if kind == GIWAXS else None
        if lab is not None:  # the 2θ of a powder pattern of the same spacing
            angles.append(trf("lab XRD (Cu Kα): 2θ = {angle}°", angle=f"{lab:.2f}"))
        return "   ".join(parts) + "\n" + "   ".join(part for part in angles if part)


__all__ = [
    "DisplayMixin", "LOWER_PROFILES", "NOT_ANALYSED_TEXT", "NO_GEOMETRY_TEXT", "PLOT_SIDES", "TOP_TIP_GIWAXS",
    "TOP_TITLE_GIWAXS", "VIEW_CAKE", "VIEW_DETECTOR", "VIEW_Q_MAP", "cake_title", "cut_lines", "pixel_range",
]
