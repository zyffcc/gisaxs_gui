"""Result Preview behavior for Calibration."""

from __future__ import annotations

import logging
import math
import re

from typing import Optional

import numpy as np


from matplotlib.patches import Ellipse

from PyQt5.QtCore import QSignalBlocker, Qt, QTimer

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.app.presentation.theme import set_role
from src.gimap.app.presentation.theme.figures import restyle_figure
from src.gimap.shared.numbers import format_number

from ...application import (
    CalibrationCandidate,
)
from ...domain.candidate_ranker import short_of_high


from ..pixel_coordinates import image_extent, image_limits, shown_center
from ..residual_text import lines_text, lines_tip, rms_text, rms_tip, rms_title
from ..result_numbers import geometry_text, uncertainty_text
from ..preview_style import (
    CENTER_COLOR,
    DETECTED_RING_COLOR,
    MATCHED_RING_COLOR,
    UNMATCHED_RING_COLOR,
)

LOGGER = logging.getLogger(__name__)
# Two-column selected solution only while the candidate table keeps at least this width.
CANDIDATES_MIN_WIDTH = 260
UNCERTAINTY_LINE = "± 1σ ({method}): beam centre {x}, {y} px · distance {distance} mm"
"""The line under the solution: the uncertainties of the three numbers Apply carries over, in view."""
UNCERTAINTY_TIP = ("Statistical: how closely the ring points fix these numbers. Not included are errors all rings "
                   "share: an error of the wavelength or of the calibrant's lattice constant changes the distance in about "
                   "the same proportion (0.1 % of either: about 0.1 % of the distance), and a wrong ring assignment moves every "
                   "number (Physics and Methods 3.3).")
WARNING_TIPS = {
    "Matched rings have very limited azimuthal coverage; verify the overlay before applying.":
        "Few azimuths carry matched ring points, so the centre and the distance are poorly constrained. Check "
        "that the matched (yellow) rings lie on the rings of the image before Apply.",
}
"""Why an engine warning matters (the tooltip of the Warning row); the warning itself is the engine's English."""
SUPPORTED_LESS = "Low: the rings on the image support the best solution much more than this one."
CENTRE_CONVENTION = ("Pixels from the left edge (X) and the top edge (Y) of the image as shown. Pixel corners lie on "
                     "whole numbers: the centre of the first pixel is at 0.5, 0.5. Analyze and the saved profile use "
                     "the same pixels.")

TILT_ROW = "{angles} · Δq/q ≤ {effect} %"
SIGMA_FROM_ZERO = "rot1 lies {rot1}σ from zero, rot2 {rot2}σ; an angle within 2σ of zero is consistent with no tilt."
"""How far each fitted angle is from an untilted detector, in units of its 1σ (Physics and Methods 3.4)."""
TILT_EFFECT = ("With these angles q differs by up to {effect} % from an untilted detector at the same beam centre and "
               "distance, beyond the lowest matched ring of this image.")


def _short_standard(text: str) -> str:
    """The formula a standard's name ends with, in parentheses (“Silver behenate (AgBH)” → “AgBH”, also with
    full-width parentheses and a leading “⚠ ”); other names unchanged."""
    match = re.search(r"[(（]([^()（）]+)[)）]\s*$", text)
    if match is None:
        return text
    return ("⚠ " if text.startswith("⚠ ") else "") + match.group(1)

class ResultPreviewMixin:
    """Own result preview presentation behavior."""

    def _two_column_solution_width(self) -> int:
        """Width the selected-solution group needs for two title/value pairs per row."""
        metrics = self.result_form_widget.fontMetrics()
        titles = [title.sizeHint().width() for title, _value in self.result_rows[:6]]
        form = self.resultForm.contentsMargins()
        group = self.resultGroupLayout.contentsMargins()
        return (
            max(titles[0::2])
            + metrics.horizontalAdvance("10000.000 mm")  # distance, the widest left value
            + max(titles[1::2])
            + max(metrics.horizontalAdvance("10000.000 px"), self.result_confidence.sizeHint().width())
            + 3 * self.resultForm.horizontalSpacing()
            + form.left() + form.right() + group.left() + group.right()
            + 12  # the group box frame
        )

    def _arrange_result_form(self, initial: bool = False) -> None:
        """Two title/value pairs per row when the Results section is wide enough, else one.

        Sizes of the results splitter are set initially, when the arrangement changes and when
        two columns no longer fit their pane (other label texts after a language switch); in
        between the user's own split stays.
        """
        try:
            # The panes share the splitter's width less its handle (sizes that ignore it are scaled down).
            total = self.results_splitter.width() - self.results_splitter.handleWidth()
            current = self.results_splitter.sizes()[0]
        except RuntimeError:  # the dialog is being destroyed
            return
        if total <= 0:
            return
        needed = self._two_column_solution_width()
        two_columns = total - needed >= CANDIDATES_MIN_WIDTH
        changed = two_columns != self._result_two_columns
        if changed:
            self._result_two_columns = two_columns
            self.place_result_rows(two_columns)
        if two_columns and (initial or changed or current < needed):
            solution = needed
        elif not two_columns and (initial or changed):
            solution = min(max(int(total * 0.40), 190), 360)
        else:
            return
        self.results_splitter.setSizes([solution, max(1, total - solution)])

    def _result_language_changed(self, _language: str = "") -> None:
        """Other title widths and line heights: refit once the texts are swapped.

        The legend is rich text, which the language walker does not know: it is written again, and so is the
        Warning row (its “⚠ ” is not in the table). The rest of the result is not composed again (that would
        reset the manual fields); it follows the next candidate shown.
        """
        try:
            self._show_overlay_legend()
            self._show_pixel_source()
            if self.image is not None and self.result is None and not self._running and (
                    self.job_status.state_label.property("gimapJobState") == "idle"):
                self._show_loaded_status()
            if self.result is not None:
                candidate = self._display_candidate()
                if self.stage_label.text() == getattr(self, "_fit_status", None):
                    self._show_fit_status(candidate)
                self._show_solution_values(candidate)
                with QSignalBlocker(self.candidate_table):
                    self._populate_candidates(candidate)
            if getattr(self, "_shown_warnings", None):
                self._show_warnings(self._shown_warnings)
        except RuntimeError:  # the dialog is being destroyed
            return
        QTimer.singleShot(0, self._refit_results)
        QTimer.singleShot(0, self._fit_candidate_columns)

    def _refit_results(self) -> None:
        self._arrange_result_form()
        self._fit_results_height()

    def _fit_results_height(self) -> None:
        """Give Results the few pixels a longer solution (a wrapped warning) needs, taken from
        the preview only down to its minimum, and never after the user moved the split."""
        try:
            if self._results_user_sized or self.calibration_results_section.isHidden() or self.result_scroll.isHidden():
                return
            viewport = self.result_scroll.viewport()
            form = self.result_form_widget
            needed = (
                form.heightForWidth(viewport.width())
                if form.hasHeightForWidth()
                else form.sizeHint().height()
            )
            overflow = needed - viewport.height()
            preview, results = self.right_splitter.sizes()
        except RuntimeError:  # the dialog is being destroyed
            return
        spare = preview - self.calibration_preview_panel.minimumSizeHint().height()
        grow = min(overflow, spare)
        if grow > 0:
            self.right_splitter.setSizes([preview - grow, results + grow])

    def _show_solution_values(self, candidate: CalibrationCandidate) -> None:
        # An unverified estimate stays in view, titled so and with the warning note below it until another
        # candidate or calibration replaces it; Apply and Export ask once (``_confirm_unverified``).
        # The centre in the pixels of Analyze and of the saved profile (see ``pixel_coordinates``).
        x_text, y_text, distance = geometry_text(candidate)
        if candidate.insufficient_support:
            title = tr("Unverified estimate")
        elif candidate.manually_adjusted:
            title = trf("Manual · {distance} mm", distance=distance)
        else:
            title = tr("Selected solution")
        self.result_group.setTitle(title)
        prior = candidate.replaced_distance_mm
        self.prior_distance.setVisible(prior is not None)
        if prior is not None:
            self.prior_distance.setText(trf("Original fit · {old} mm (superseded). Manual geometry unverified.",
                                            old=f"{prior:.9g}"))
        self.verification_note.setText(tr("Verify independently before use"))
        self.verification_note.setVisible(candidate.insufficient_support)
        self.result_labels["Beam center X"].setText(f"{x_text} px")
        self.result_labels["Beam center Y"].setText(f"{y_text} px")
        for title in (self.resultCenterXTitle, self.resultCenterYTitle):
            title.setToolTip(tr(CENTRE_CONVENTION))
        self.result_labels["Distance"].setText(f"{distance} mm")
        self._show_uncertainty(candidate)
        self._show_tilt(candidate)
        self.result_labels["Matched rings"].setText(lines_text(candidate))
        lines = self.view_model.standard_q_values(candidate.standard_key)
        self.result_labels["Matched rings"].setToolTip(lines_tip(candidate, lines))
        self._show_rms(candidate)
        # Confidence and warnings are the engine's English (also in the exported record), shown translated.
        self.result_labels["Confidence"].setText(tr(candidate.confidence))
        self.result_labels["Confidence"].setToolTip(self._confidence_tip(candidate))
        self._show_warnings(candidate.warnings)
        if candidate.insufficient_support:
            self.overlay_legend.setText(tr("Unverified · Center and rings hidden"))
        else:
            self._show_overlay_legend(manual=candidate.manually_adjusted)

    def _show_candidate(self, candidate: CalibrationCandidate) -> None:
        self._show_solution_values(candidate)
        center_x, center_y = shown_center(candidate)
        blockers = [
            QSignalBlocker(widget)
            for widget in (
                self.manual_x,
                self.manual_y,
                self.manual_distance,
            )
        ]
        self.manual_x.setValue(center_x)
        self.manual_y.setValue(center_y)
        self.manual_distance.setValue(candidate.distance_mm)
        del blockers
        # The line above the preview names the image only: the result is in the Selected solution box.
        self._show_image_caption()
        self._populate_manual_rings(candidate)
        self.redraw_preview()
        self._refit_results()

    def _confidence_tip(self, candidate: CalibrationCandidate) -> str:
        """Why the solution is not High: what it lacks, by the rule of Physics and Methods 3.3."""
        if candidate.confidence not in ("Medium", "Low") or candidate.manually_adjusted:
            return ""
        short = [str(trf(template, **values)) for template, values in short_of_high(candidate)]
        if not short:
            # Low by the comparison with the best solution, or (AgBH) Medium because too few rings are confirmed
            # along their arcs: the Warning row then says so.
            return tr(SUPPORTED_LESS) if candidate.confidence == "Low" else ""
        return trf("{confidence}: {reasons}. Check that the matched (yellow) rings lie on the rings of the image.",
                   confidence=tr(candidate.confidence), reasons="; ".join(short))

    def _show_uncertainty(self, candidate: CalibrationCandidate) -> None:
        line = uncertainty_text(candidate)
        self.result_uncertainty.setText(
            trf(UNCERTAINTY_LINE, method=tr(candidate.uncertainty_method or "fit"), **line) if line else "")
        self.result_uncertainty.setToolTip(tr(UNCERTAINTY_TIP) if line else "")
        self.result_uncertainty.setVisible(bool(line))
        self._sync_close_label()
        for key, value, unit in (("Beam center X", candidate.center_x_sigma_px, "px"),
                                 ("Beam center Y", candidate.center_y_sigma_px, "px"),
                                 ("Distance", candidate.distance_sigma_mm, "mm")):
            self.result_labels[key].setToolTip("" if value is None else trf("1σ: {value} {unit} ({method})",
                value=format_number(value, value, value_only=True), unit=unit, method=tr(candidate.uncertainty_method)))

    def _show_rms(self, candidate: CalibrationCandidate) -> None:
        label = self.result_labels["RMS residual"]
        tip = rms_tip(candidate)
        label.setText(rms_text(candidate))
        label.setToolTip(tip)
        self.resultRmsTitle.setText(rms_title(candidate))
        self.resultRmsTitle.setToolTip(tip)

    def _show_tilt(self, candidate: CalibrationCandidate) -> None:
        """The Detector tilt row: rot1, rot2 (± 1σ) when they were fitted, else why not."""
        label = self.result_labels["Detector rotation"]
        if not candidate.tilt_refined:
            label.setText(trf("rot3 fixed at {rot3}°", rot3=f"{candidate.rot3_deg:g}")
                          if candidate.rot3_deg else tr("not refined"))
            label.setToolTip(tr("Tick Refine rot1, rot2 and calibrate again; the tilt needs three or more matched rings."))
            return
        rot1 = format_number(candidate.rot1_deg, candidate.rot1_sigma_deg)  # “−0.21 ± 0.15”: the 1σ in sight
        rot2 = format_number(candidate.rot2_deg, candidate.rot2_sigma_deg)
        angles = f"{rot1}°, {rot2}°"  # the row spans the pane: one line, also on Windows' taller fonts
        effect = None if candidate.manually_adjusted else candidate.tilt_effect
        label.setText(angles if effect is None else trf(TILT_ROW, angles=angles, effect=f"{100 * effect:.2g}"))
        tip = trf("The fit refined rot1 and rot2 with the centre and distance. It held rot3 fixed at {rot3}°.",
                  rot3=f"{candidate.rot3_deg:g}")
        if candidate.rot1_sigma_deg is not None and candidate.rot2_sigma_deg is not None:
            tip += " " + trf("1σ: {rot1}°, {rot2}° ({method}).",
                             rot1=format_number(candidate.rot1_sigma_deg, candidate.rot1_sigma_deg, value_only=True),
                             rot2=format_number(candidate.rot2_sigma_deg, candidate.rot2_sigma_deg, value_only=True),
                             method=tr(candidate.tilt_uncertainty_method))
            ratios = [abs(value) / sigma if sigma > 0 else math.inf for value, sigma in (
                (candidate.rot1_deg, candidate.rot1_sigma_deg), (candidate.rot2_deg, candidate.rot2_sigma_deg))]
            if all(math.isfinite(ratio) for ratio in ratios):  # (each said, also at 2σ, where a rule alone is mute)
                tip += " " + trf(SIGMA_FROM_ZERO, rot1=f"{ratios[0]:.1f}", rot2=f"{ratios[1]:.1f}")
        if effect is not None:
            tip += "\n" + trf(TILT_EFFECT, effect=f"{100 * effect:.2g}")
        label.setToolTip(trf("rot1, rot2 = {angles}\n{tip}", angles=angles, tip=tip))

    def _show_warnings(self, warnings) -> None:
        """The Warning row: the engine's warnings (translated) in the warning style, why they matter as its
        tooltip; “None” plain."""
        label = self.result_labels["Warning"]
        warnings = [str(warning) for warning in warnings or ()]
        self._shown_warnings = warnings
        label.setText("⚠ " + " ".join(tr(warning) for warning in warnings) if warnings else tr("None"))
        set_role(label, "warning" if warnings else None)
        label.setToolTip(" ".join(tr(WARNING_TIPS[warning]) for warning in warnings if warning in WARNING_TIPS))

    def _clear_result_labels(self) -> None:
        self.result_group.setTitle(tr("Selected solution"))
        self.verification_note.hide()
        self.prior_distance.hide()
        self._show_overlay_legend()
        for label in self.result_labels.values():
            label.setText("—")
        set_role(self.result_labels["Warning"], None)
        self.result_labels["Warning"].setToolTip("")
        self._shown_warnings = []

    def _display_candidate(self) -> Optional[CalibrationCandidate]:
        """The selected candidate, with the manual values while manual mode is on (as the fit holds a
        centre: pixel-centre indices)."""
        if self.result is None:
            return None
        return self.view_model.display_candidate(**self._manual_parameters())

    def _prepared_preview(self) -> tuple:
        """Return a cached, resolution-adaptive detector preview."""
        if self.image is None:
            raise ValueError("No calibration image is loaded.")
        log_scale = self.log_check.isChecked()
        key = (id(self.image.data), log_scale)
        cached = self._preview_cache.get(key)
        if cached is not None:
            return cached
        data = np.asarray(self.image.data, dtype=np.float32)
        height, width = data.shape
        max_preview_pixels = 1_400_000
        stride = max(1, int(np.ceil(np.sqrt(data.size / max_preview_pixels))))
        sampled = data[::stride, ::stride]
        invalid = ~np.isfinite(sampled)
        if self.image.mask is not None:
            invalid |= np.asarray(self.image.mask, dtype=bool)[::stride, ::stride]
        valid = ~invalid
        display = np.zeros(sampled.shape, dtype=np.float32)
        if log_scale:
            display[valid] = np.log1p(np.maximum(sampled[valid], 0.0))
        else:
            display[valid] = sampled[valid]
        values = display[valid]
        if values.size:
            percentile_sample = values[:: max(1, values.size // 250_000)]
            vmin, vmax = np.percentile(percentile_sample, (1.0, 99.7))
        else:
            vmin, vmax = 0.0, 1.0
        result = (
            display,
            invalid,
            image_extent(sampled.shape, stride),
            float(vmin),
            float(max(vmax, vmin + 1e-6)),
            height,
            width,
        )
        self._preview_cache[key] = result
        return result

    @staticmethod
    def _ellipse_intersects_image(
        center_x: float,
        center_y: float,
        radius_x: float,
        radius_y: float,
        width: int,
        height: int,
    ) -> bool:
        """Whether a ring around a centre in canonical pixels crosses the frame (x 0…width, y 0…height)."""
        if radius_x <= 0 or radius_y <= 0:
            return False
        nearest_x = float(np.clip(center_x, 0.0, float(width)))
        nearest_y = float(np.clip(center_y, 0.0, float(height)))
        minimum = np.hypot(
            (nearest_x - center_x) / radius_x,
            (nearest_y - center_y) / radius_y,
        )
        maximum = max(
            np.hypot((x - center_x) / radius_x, (y - center_y) / radius_y)
            for x, y in (
                (0.0, 0.0),
                (float(width), 0.0),
                (0.0, float(height)),
                (float(width), float(height)),
            )
        )
        return minimum <= 1.02 and maximum >= 0.98

    def redraw_preview(self) -> None:
        old_xlim, old_ylim = self.axes.get_xlim(), self.axes.get_ylim()
        had_image = bool(self.axes.images)
        self.axes.clear()
        # The empty-state text is a Qt label over the canvas: matplotlib's font has no CJK glyphs.
        self.preview_empty_label.setVisible(self.image is None)
        # One empty-state message: the info line above the canvas returns with an image or result.
        self.preview_info_label.setVisible(self.image is not None or self.result is not None)
        if self.image is None:
            # An empty state, not a bare 0–1 axis.
            self.axes.set_axis_off()
            self.overlay_legend.setVisible(False)
            restyle_figure(self.figure)
            self.canvas.draw_idle()
            return
        display, invalid, extent, vmin, vmax, height, width = self._prepared_preview()
        self.axes.imshow(
            display,
            cmap="viridis",
            origin="upper",
            extent=extent,
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
        )
        clean_preview = self.clean_preview_button.isChecked()
        if not clean_preview and self.mask_check.isChecked() and invalid.any():
            overlay = np.ma.masked_where(~invalid, invalid.astype(float))
            self.axes.imshow(
                overlay,
                cmap="Reds",
                alpha=0.30,
                origin="upper",
                extent=extent,
                vmin=0,
                vmax=1,
                interpolation="nearest",
            )
        candidate = self._display_candidate()
        if candidate is not None and not clean_preview and not candidate.insufficient_support:
            # The axes are in canonical pixels (pixel j spans j…j+1): so are the centre lines and the rings.
            cx, cy = shown_center(candidate)
            if self.center_check.isChecked():
                self.axes.axvline(cx, color=CENTER_COLOR, linestyle="-.", linewidth=1.2, alpha=0.95)
                self.axes.axhline(cy, color=CENTER_COLOR, linestyle="-.", linewidth=1.2, alpha=0.95)
            if self.rings_check.isChecked() and self.result is not None:
                # Older files recorded circular radii in raw array coordinates.
                sx = sy = 1.
                if self.result.metadata.get("radial_profile_unit") == "mean_pixel_pitch":
                    px, py = self.result.pixel_size_x_m, self.result.pixel_size_y_m
                    mean_pitch = 0.5 * (px + py)
                    sx, sy = mean_pitch / px, mean_pitch / py
                for radius in (() if candidate.manually_adjusted else candidate.detected_peak_radii_px):
                    rx, ry = radius * sx, radius * sy
                    if not self._ellipse_intersects_image(cx, cy, rx, ry, width, height):
                        continue
                    self.axes.add_patch(
                        Ellipse(
                            (cx, cy),
                            2 * rx,
                            2 * ry,
                            fill=False,
                            edgecolor=DETECTED_RING_COLOR,
                            linestyle=":",
                            linewidth=0.8,
                            alpha=0.62,
                        )
                    )
                tilted = self.view_model.tilted_ring_grid(candidate, self.image.data.shape)
                if tilted is not None and tilted.levels:  # conic sections: drawn as contours of tan 2θ
                    self.axes.contour(
                        tilted.xs, tilted.ys, tilted.values, levels=list(tilted.levels),
                        colors=[MATCHED_RING_COLOR if flag else UNMATCHED_RING_COLOR for flag in tilted.matched],
                        linestyles=["-" if flag else "--" for flag in tilted.matched],
                        linewidths=[1.5 if flag else 0.8 for flag in tilted.matched],
                    )
                for ring in (() if tilted is not None else self.view_model.theoretical_ring_overlays(candidate)):
                    ellipse_width = ring.width_px
                    ellipse_height = ring.height_px
                    if not self._ellipse_intersects_image(
                        cx,
                        cy,
                        0.5 * ellipse_width,
                        0.5 * ellipse_height,
                        self.image.data.shape[1],
                        self.image.data.shape[0],
                    ):
                        continue
                    self.axes.add_patch(
                        Ellipse(
                            (cx, cy),
                            ellipse_width,
                            ellipse_height,
                            fill=False,
                            edgecolor=MATCHED_RING_COLOR if ring.matched else UNMATCHED_RING_COLOR,
                            linestyle="-" if ring.matched else "--",
                            linewidth=1.5 if ring.matched else 0.8,
                            alpha=0.95 if ring.matched else 0.65,
                        )
                    )
        self.overlay_legend.setVisible(candidate is not None and not clean_preview)
        self.axes.set_xlabel("Detector X (pixel)")
        self.axes.set_ylabel("Detector Y (pixel)")
        self.axes.set_aspect("equal", adjustable="box")
        if had_image and not self._reset_preview_view:
            self.axes.set_xlim(old_xlim)
            self.axes.set_ylim(old_ylim)
        else:
            x_limits, y_limits = image_limits(width, height)
            self.axes.set_xlim(*x_limits)
            self.axes.set_ylim(*y_limits)
            self._reset_preview_view = False
        # Axes.clear() restores matplotlib's label colours: re-apply the theme's.
        restyle_figure(self.figure)
        self.canvas.draw_idle()

    def _populate_manual_rings(self, candidate: CalibrationCandidate) -> None:
        self.experimental_ring_combo.clear()
        for radius in candidate.detected_peak_radii_px:
            self.experimental_ring_combo.addItem(f"{radius:.2f} px", radius)
        self._populate_theory_rings()

    def _populate_theory_rings(self) -> None:
        self.theory_ring_combo.clear()
        key = (
            self.result.selected_candidate.standard_key
            if self.result
            else self.standard_combo.currentData()
        )
        for index, q in enumerate(self.view_model.standard_q_values(key)):
            self.theory_ring_combo.addItem(f"{index + 1}: q={q:.5f} Å⁻¹", q)

    def _fit_candidate_columns(self):
        """At narrow widths the selected solution alongside the table supplies its detailed values."""
        table = self.candidate_table
        metrics = table.fontMetrics()
        available = table.viewport().width()
        rows = [table.item(r, 0) for r in range(table.rowCount()) if table.item(r, 0) is not None]
        full = [str(item.data(Qt.UserRole) or item.text()) for item in rows]  # measured from the full name always
        widths = []
        for col in range(table.columnCount()):
            texts = [table.horizontalHeaderItem(col).text()]
            texts.extend(full if col == 0 else
                         (table.item(r, col).text() for r in range(table.rowCount()) if table.item(r, col)))
            widths.append(max(metrics.horizontalAdvance(t) for t in texts) + 16)
        needed = sum(widths)
        short = [_short_standard(text) for text in full]
        narrower = max(metrics.horizontalAdvance(t) for t in (table.horizontalHeaderItem(0).text(), *short)) + 16
        shorten = needed > available and narrower < widths[0]  # every row names the standard: its formula alone
        for item, name, formula in zip(rows, full, short):  # keeps the ring count and confidence shown
            item.setText(formula if shorten else name)
        if shorten:
            needed -= widths[0] - narrower
        for column in (2, 4, 3, 5):
            compact = needed > available
            table.setColumnHidden(column, compact)
            if compact:
                needed -= widths[column]
