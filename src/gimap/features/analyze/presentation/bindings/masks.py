"""Detector drawing, mask rule previews and ordered edits in Analyze."""

from dataclasses import replace
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QSignalBlocker
from PyQt5.QtWidgets import QLineEdit

from src.gimap.app.presentation.components import MASK_PURPOSE
from src.gimap.app.presentation.i18n import tr, trf

from ...application import MaskRule, MaskShape
from ...domain.mask_edits import BEAM_STOP_TRACED
from ..texts import mask_text, message_text
from ..views.mask_tools_view import SHAPES
from .display import VIEW_DETECTOR
from .mask_files import MaskFilesMixin
from .shadow_check import ShadowCheckMixin
from .stop_check import StopCheckMixin


HINTS = {
    "rectangle": "Click two opposite corners on the image (Esc cancels).",
    "polygon": "Click the corners on the image; double-click or Enter closes the polygon, Esc cancels.",
    "ellipse": "Click opposite corners of the box enclosing the ellipse.",
    "circle": "Click the centre and then a point on the rim.",
    "annulus": "Click the centre, then the inner rim, then the outer rim.",
    "brush": "Drag across the pixels to paint. Release to preview.",
    "eraser": "Drag across the pixels to restore. Release to preview.",
}

PREVIEW_CANCELLED = "Mask edit cancelled: nothing was masked."


class MaskToolsMixin(MaskFilesMixin, StopCheckMixin, ShadowCheckMixin):
    def _connect_masks(self) -> None:
        self._mask_candidate = None
        self._mask_candidate_image = None  # the pixels the edit would mask, drawn again after a view switch
        self._mask_count = None
        self.mirror_fill_check.setChecked(self.view_model.state.corrections.mirror_fill)
        self.mirror_fill_check.toggled.connect(self._mirror_fill_changed)
        self.mask_tool.currentIndexChanged.connect(self._mask_tool_changed)
        self.mask_draw.toggled.connect(self._draw_toggled)
        self.shape_layer.shapeDrawn.connect(self._shape_drawn)
        self.shape_layer.drawingChanged.connect(self._drawing_changed)
        self.mask_preview.clicked.connect(self._preview_rule)
        self.mask_apply.clicked.connect(self._apply_mask_edit)
        self.mask_cancel.clicked.connect(self._mask_preview_cancelled)
        self.view_combo.activated.connect(self._mask_inputs_changed)
        for _name, field, _kinds in self.mask_fields:
            changed = field.textEdited if isinstance(field, QLineEdit) else field.valueChanged
            changed.connect(self._mask_inputs_changed)
        self.mask_relative.toggled.connect(self._mask_inputs_changed)
        self.mask_mode.currentIndexChanged.connect(self._mask_inputs_changed)
        self.mask_remove_button.clicked.connect(self._remove_mask)
        self.mask_clear_button.clicked.connect(self._clear_masks)
        self.mask_save_button.clicked.connect(lambda: self.save_masks())
        self.mask_load_button.clicked.connect(lambda: self.load_masks())
        self.mask_beside_label.linkActivated.connect(self._load_mask_beside)
        self.mask_stop_label.linkActivated.connect(self._preview_stop)
        self.mask_shadow_label.linkActivated.connect(self._preview_shadow)
        self._mask_tool_changed()
        self._refresh_mask_list()

    def _mirror_fill_changed(self, enabled: bool) -> None:
        self.view_model.set_mirror_fill(enabled)
        self._options_changed()

    def _mask_inputs_changed(self) -> None:
        if self.shape_layer.purpose == MASK_PURPOSE:
            self.shape_layer.cancel_drawing()
        self._cancel_mask_preview()

    def _mask_tool_changed(self) -> None:
        self._mask_inputs_changed()
        kind = self.mask_tool.currentData()
        self.mask_draw.setVisible(kind in HINTS)
        self.mask_draw.setToolTip(tr(HINTS.get(kind, "")))
        self.mask_mode.setVisible(kind in SHAPES and kind != "eraser")
        self.mask_relative.setVisible(kind in ("above", "below"))
        self.mask_preview.setVisible(kind not in HINTS)
        self.mask_parameters.setVisible(any(kind in kinds for _, _, kinds in self.mask_fields))
        for _name, spin, kinds in self.mask_fields:
            spin.setVisible(kind in kinds)
            self.mask_parameters.layout().labelForField(spin).setVisible(kind in kinds)

    def _draw_toggled(self, on: bool) -> None:
        if not on:
            if self.shape_layer.purpose == MASK_PURPOSE:
                self.shape_layer.cancel_drawing()
            return
        if self.view_model.state.analysis is None:
            self._drawing_changed("")
            self._status(tr("Open a frame first."), "warning")
            return
        self._cancel_mask_preview()
        if self.view_combo.currentIndex() != VIEW_DETECTOR:
            self.set_view(VIEW_DETECTOR)
        kind = self.mask_tool.currentData()
        self.shape_layer.start_drawing(kind, radius=self.mask_radius.value())
        self._status(tr(HINTS[kind]))

    def _drawing_changed(self, kind: str) -> None:
        with QSignalBlocker(self.mask_draw):
            self.mask_draw.setChecked(bool(kind) and self.shape_layer.purpose == MASK_PURPOSE)

    def _shape_drawn(self, kind: str, points: list) -> None:
        try:
            mode = self.mask_mode.currentData()
            shape = MaskShape(kind, tuple(points), mode=mode, radius=self.mask_radius.value())
        except ValueError as exc:
            self._status(message_text(exc), "warning")
            return
        if kind in ("rectangle", "polygon") and mode == "exclude":
            self._append_edit(shape)
        else:
            self._preview_edit(shape)

    def _preview_rule(self) -> None:
        kind = self.mask_tool.currentData()
        if kind == "beam_stop":
            self._find_beam_stop()
            return
        try:
            if kind == "q_annulus":
                limits = (self.mask_q_min.value(), self.mask_q_max.value())
                edit = MaskShape(kind, (limits,), mode=self.mask_mode.currentData())
            else:
                value, relative = None, False
                if kind in ("grow", "shrink"):
                    value = self.mask_amount.value()
                elif kind in ("above", "below", "saturated"):
                    value = self.mask_threshold.value()
                    relative = kind != "saturated" and self.mask_relative.isChecked()
                edit = MaskRule(kind, value, relative)
            self._preview_edit(edit)
        except ValueError as exc:
            self._status(message_text(exc), "warning")

    def _find_beam_stop(self) -> None:
        """Trace the beam stop's shadow in a background task and preview it as a polygon edit."""
        self._cancel_mask_preview()
        state = self.view_model.state
        analysis, corrections = state.analysis, state.corrections
        if analysis is None:
            self._status(tr("Open a frame first."), "warning")
            return
        if self._center_analysis_pending:
            self._status(tr("Wait for the current frame analysis."), "warning")
            return
        text = self.mask_stop_level.text().strip()
        try:
            entered = float(text) if text else None  # empty reads "Suggested"
            if entered is not None and not np.isfinite(entered):
                raise ValueError(text)
        except ValueError:
            self._status(tr("Enter a number for Darker than, or leave it empty for the suggested threshold."),
                         "warning")
            return
        self.mask_preview_label.setText(tr("Looking for the beam stop…"))
        self.mask_preview_label.show()
        self.mask_cancel.show()

        def found(result):
            level, stop = result
            if state.analysis is not analysis or state.corrections != corrections:
                self._cancel_mask_preview()
                return
            if stop.reason:
                self._cancel_mask_preview()
                self._status(tr(stop.reason), "warning")
                return
            if entered is None:
                self.mask_stop_level.setText(format(level, ".6g"))
            self._preview_edit(MaskShape("polygon", stop.polygon, mode="exclude", origin=BEAM_STOP_TRACED))
            if stop.large:
                self._status(trf("The dark area found covers {share} % of the detector: more than a beam stop. "
                                 "Lower the threshold, or draw the beam stop with Polygon.",
                                 share=f"{100 * stop.share:.0f}"), "warning")
            elif stop.holder_lines == 1:
                self._status(trf("Beam stop: the dark area at the beam below {level} (the frame's units) and a thin "
                                 "dark line running from it (its holder), with a 2-pixel margin. Check the red area, "
                                 "then press Apply mask edit.", level=f"{level:.4g}"))
            elif stop.holder_lines:
                self._status(trf("Beam stop: the dark area at the beam below {level} (the frame's units) and {lines} "
                                 "thin dark lines running from it (its holder), with a 2-pixel margin. Check the red "
                                 "area, then press Apply mask edit.", level=f"{level:.4g}", lines=stop.holder_lines))
            else:
                self._status(trf("Beam stop: the dark area at the beam below {level} (the frame's units), with a "
                                 "2-pixel margin. Check the red area, then press Apply mask edit.", level=f"{level:.4g}"))

        def failed(error, _details):
            self._cancel_mask_preview()
            self._status(message_text(error), "warning")

        self.tasks.submit("mask_preview", lambda: self.view_model.find_beam_stop(analysis, corrections, entered),
                          on_done=found, on_error=failed)

    def _preview_edit(self, edit) -> None:
        self._cancel_mask_preview()
        state = self.view_model.state
        analysis = state.analysis
        if analysis is None:
            self._status(tr("Open a frame first."), "warning")
            return
        if self._center_analysis_pending:
            self._status(tr("Wait for the current frame analysis."), "warning")
            return
        if self.view_combo.currentIndex() != VIEW_DETECTOR:
            self.set_view(VIEW_DETECTOR)
        current = state.corrections
        candidate = replace(current, mask_shapes=(*current.mask_shapes, edit))
        self.mask_preview_label.setText(tr("Calculating mask preview…"))
        self.mask_preview_label.show()
        self.mask_cancel.show()

        def ready(mask):
            if state.analysis is not analysis or state.corrections != current:
                self._cancel_mask_preview()
                return
            self._mask_candidate, self._mask_candidate_image = (analysis, current, edit), mask
            self._mask_count = int(np.count_nonzero(mask))
            self._show_mask_count()
            self.mask_apply.show()
            self.mask_preview.hide()
            self.step_pages["mask"].ensureWidgetVisible(self.mask_cancel)
            if self.view_combo.currentIndex() == VIEW_DETECTOR:
                self.shape_layer.set_mask_image(mask)

        def failed(error, _details):
            self._cancel_mask_preview()
            self._status(message_text(error), "warning")

        self.tasks.submit("mask_preview", lambda: self.view_model.preview_user_mask(analysis, candidate),
                          on_done=ready, on_error=failed)

    def _show_mask_count(self) -> None:
        if self._mask_count is not None:
            self.mask_preview_label.setText(trf("After this edit: {count} pixels masked", count=self._mask_count))
            self.mask_preview_label.show()

    def _cancel_mask_preview(self) -> None:
        self.tasks.cancel("mask_preview")
        redraw = self._mask_candidate is not None
        self._mask_candidate = self._mask_count = self._mask_candidate_image = None
        self.mask_apply.hide()
        self.mask_cancel.hide()
        self.mask_preview.setVisible(self.mask_tool.currentData() not in HINTS)
        self.mask_preview_label.hide()
        if redraw:
            self._refresh_shapes()

    def _mask_preview_cancelled(self) -> None:
        """Cancel pressed: the preview goes, and the status line, which asked to apply it, says nothing was masked."""
        self._cancel_mask_preview()
        self._status(tr(PREVIEW_CANCELLED))

    def _apply_mask_edit(self) -> None:
        if self._mask_candidate is not None:
            analysis, corrections, edit = self._mask_candidate
            state = self.view_model.state
            self._cancel_mask_preview()
            if analysis is state.analysis and corrections == state.corrections:
                if self.mask_tool.currentData() == "beam_stop":
                    self.reset_beam_stop_level()
                self._append_edit(edit)

    def reset_beam_stop_level(self) -> None:
        """Back to "Suggested": the next frame or data set gets its own threshold."""
        self.mask_stop_level.clear()

    def _append_edit(self, edit) -> None:
        self.view_model.add_mask_shape(edit)
        self._refresh_mask_list()
        self.run_analysis()

    def _refresh_mask_list(self) -> None:
        corrections = self.view_model.state.corrections
        self.mask_list.clear()
        if corrections.mask_path:
            self.mask_list.addItem(trf("Mask file: {name}", name=Path(corrections.mask_path).name))
            self.mask_list.item(0).setToolTip(corrections.mask_path)
        for edit in corrections.mask_shapes:
            self.mask_list.addItem(mask_text(edit))
            details = [mask_text(edit), *edit.sources]
            if edit.kind == "image":
                details.append(edit.path)
            if edit.kind in ("circle", "annulus"):
                x, y = edit.points[0]
                details.insert(1, f"x = {x:g} px, y = {y:g} px")
            self.mask_list.item(self.mask_list.count() - 1).setToolTip("\n".join(details))
        if self.mask_list.count():
            self.mask_list.setCurrentRow(self.mask_list.count() - 1)
        for widget in (self.mask_list, self.mask_remove_button, self.mask_clear_button, self.mask_save_button):
            widget.setVisible(bool(self.mask_list.count()))
        self._show_mask_count()
        self._show_flat_field()
        self._offer_mask_beside()  # gone once that file is loaded

    def _remove_mask(self) -> None:
        corrections = self.view_model.state.corrections
        row = self.mask_list.currentRow()
        if row < 0:
            row = self.mask_list.count() - 1
        if corrections.mask_path and row == 0:
            self.view_model.set_mask_path(None)
        else:
            index = row - int(bool(corrections.mask_path))
            edits = list(corrections.mask_shapes)
            if not 0 <= index < len(edits):
                return
            del edits[index]
            self.view_model.set_mask_shapes(edits)
        self._refresh_mask_list()
        self.run_analysis()

    def _clear_masks(self) -> None:
        self.view_model.set_mask_shapes(())
        self.view_model.set_mask_path(None)
        self._refresh_mask_list()
        self.run_analysis()


__all__ = ["MaskToolsMixin"]
