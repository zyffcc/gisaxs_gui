"""Sum one contiguous selection and offer its detector pixels separately from the rendered view."""
from __future__ import annotations

import math
from pathlib import Path
from threading import Event

from PyQt5.QtCore import QTimer

from PyQt5.QtWidgets import QFileDialog, QInputDialog

from src.gimap.app.presentation.components import show_toast
from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.geometry.instrument_profile import folder_key

from ...application.detector_sum import confirmed_exposure, missing_durations, save_detector_sum
from ...domain.models import GIWAXS
from ..texts import message_text


def _inside(folder, parent) -> bool:
    """Whether ``folder`` lies inside ``parent`` (a subfolder of the data, such as ``gimap_analysis``)."""
    try:
        Path(folder).resolve().relative_to(Path(parent).resolve())
    except (OSError, ValueError):
        return False
    return True


COMBINED_LINE = "Combined frame · {n} detector positions · record {record}"
COMBINED_AT = "Combined frame · {frames} frames at {n} detector positions · record {record}"
COMBINED_LEFT = "Gap guard {guard} px on each frame · no frame covers {pixels} px ({share} %)"
UNCOVERED = "No frame covers {pixels} px of it ({share} % of the detector)."
CARRIED_PROFILE = "Calibration “{name}” is used for it too."
CARRIED_PONI = "The calibration of the frame shown is copied beside it: {name}."
CARRIED_ANGLE = "αi {value}° is kept for it."
COMBINED_SIGMA = "Error bars from its σ frame {name}"
SIGMA_NOT_USED = {
    "model": "Its σ frame {name} is not used: Error model is not Automatic (Detector and curve errors)",
    "subtracted": "Its σ frame {name} is not used: a dark or background frame is subtracted",
    "mirror": "Its σ frame {name} is not used: the frame is mirror-filled",
    "missing": "Its σ frame {name} is not beside the frame or is another frame's: error bars from the pixel scatter",
}


def _combined_summary(analysis, combined) -> str:
    """A frame of Combine Detector Positions…: how many positions, its record, and whether its σ frame is used."""
    frames, positions, record = combined["frames"], combined.get("positions"), combined.get("record") or "—"
    lines = [trf(COMBINED_AT, frames=frames, n=positions, record=record) if positions and positions < frames
             else trf(COMBINED_LINE, n=frames, record=record)]
    if combined.get("gap_guard_px") is not None and combined.get("uncovered") is not None:
        total = max(1, int(analysis.shape[0]) * int(analysis.shape[1]))
        lines.append(trf(COMBINED_LEFT, guard=combined["gap_guard_px"], pixels=combined["uncovered"],
                         share=f"{100.0 * combined['uncovered'] / total:.2g}"))
    corrections, name = analysis.corrections, combined.get("sigma")
    if getattr(analysis, "error_model_used", None) == "sigma" and corrections.sigma_path:
        lines.append(trf(COMBINED_SIGMA, name=Path(corrections.sigma_path).name))
    elif name:
        why = ("model" if corrections.error_model != "auto" else
               "subtracted" if corrections.dark_path or corrections.background_path else
               "mirror" if corrections.mirror_fill and analysis.kind == GIWAXS else "missing")
        lines.append(trf(SIGMA_NOT_USED[why], name=name))
    return "\n".join(lines)


def _uncovered(path, total: int) -> list:
    """The sentence of the pixels no frame covers in the combined frame ``path`` (from its record), if any."""
    import json

    try:
        record = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
        pixels = int((record.get("pixels_by_frames") or {}).get("0") or 0)
    except (OSError, ValueError, TypeError, AttributeError):
        return []
    return [trf(UNCOVERED, pixels=pixels, share=f"{100.0 * pixels / max(total, 1):.2g}")] if pixels else []


MOVED_FRAME = ("Detector moved by {rows} rows, {cols} columns from {reference}, whose beam centre is in use: "
               "this frame's is at x {x}, y {y} px")


def _moved_inputs(path, geometry) -> dict:
    """The frames of the combined frame ``path`` taken with the detector moved (from its record), each with the
    reference's name, the whole shift and the beam centre of the reference's calibration (``geometry``)."""
    import json

    if geometry is None:
        return {}
    try:
        record = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
        inputs = record["inputs"]
        reference = Path(inputs[0]["file"]).name
        moved = {}
        for item in inputs[1:]:
            rows, cols = int(item["applied_px"]["rows"]), int(item["applied_px"]["cols"])
            if rows or cols:
                moved[str(Path(item["file"]).resolve())] = (
                    reference, rows, cols, geometry.beam_center_x_px, geometry.beam_center_y_px)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        return {}
    return moved


def _summary(analysis):
    meta = analysis.metadata
    combined = meta.get("combined_positions")
    if combined and not analysis.summed_frames:
        return _combined_summary(analysis, combined)
    if not analysis.summed_frames and not meta.get("saved_detector_sum"):
        return ""
    nested = meta.get("sum_contains_sums")
    if nested:
        n = len(analysis.summed_frames) + 1 if analysis.summed_frames else meta["saved_detector_sum"]
        lines = [trf("Raw sum · {n} images", n=n) if analysis.summed_frames else trf("Saved sum · {n} images", n=n),
                 tr("Some inputs are already summed. Check for overlapping exposures.")]
    elif analysis.summed_frames:
        lines = [trf("Raw sum · {n} frames", n=len(analysis.summed_frames) + 1)]
    else:
        lines = [trf("Saved sum · 1 image from {n} frames", n=meta["saved_detector_sum"])]
    peak = meta.get("raw_sum_maximum")
    if peak is not None:
        lines.append(trf("Raw maximum: {value}", value=str(peak) if isinstance(peak, int) else f"{peak:.9g}"))
    t = confirmed_exposure(analysis)
    if t:
        lines.append(trf("Total exposure: {t} s", t=f"{t:.9g}"))
        if peak is not None and math.isfinite(peak / t):
            lines.append(trf("Mean at maximum: {rate} /s", rate=f"{peak / t:.9g}"))
    else:
        lines.append(tr("Total exposure unknown. Rate unavailable."))
        missing = meta.get("sum_unconfirmed_exposures")
        first = meta.get("sum_first_unconfirmed")
        if analysis.summed_frames:
            missing, first = missing_durations(analysis)
        if missing:
            template = "Images with unknown exposure: {n}" if nested else "Missing or invalid durations: {n}"
            lines.append(trf(template, n=missing))
            if first and analysis.summed_frames:
                path, index = ((analysis.path, analysis.frame_index) if first == 1
                               else analysis.summed_frames[first - 2])
                lines.append(trf("Check {name}, frame {n}", name=Path(path).name, n=index + 1))
            elif first:
                lines.append(trf("Check input {n} in the sum", n=first))
        else:
            lines.append(tr("Check exposure times and units."))
    return "\n".join(lines)


class DetectorSumMixin:
    _saving_sum = False
    _one_click_sum = False
    _sum_job = None
    _moved_frames: dict = {}
    """Frames combined this session with the detector moved: path → (reference, rows, cols, its beam centre x, y)."""

    def moved_frame_note(self, analysis) -> str:
        """A frame taken with the detector moved, analysed with the beam centre of the frame it was combined onto:
        where its own beam centre is (x − Δcol, y − Δrow)."""
        geometry = analysis.geometry
        entry = self._moved_frames.get(str(Path(analysis.path).resolve())) if geometry is not None else None
        if entry is None:
            return ""
        reference, rows, cols, x, y = entry
        if abs(geometry.beam_center_x_px - x) > 0.5 or abs(geometry.beam_center_y_px - y) > 0.5:
            return ""  # (its own beam centre is set)
        return trf(MOVED_FRAME, rows=rows, cols=cols, reference=reference, x=f"{x - cols:.1f}", y=f"{y - rows:.1f}")

    def _connect_sum_tools(self):
        self.sum_progress.cancelRequested.connect(self._cancel_full_sum)
        self._sum_timer = QTimer(self)
        self._sum_timer.setInterval(140)
        self._sum_timer.timeout.connect(self._update_sum_job)
        self.sum_group_button.clicked.connect(self._toggle_full_sum)
        self.sum_last_button.clicked.connect(self._sum_last_files)
        self.save_sum_button.clicked.connect(self._save_raw_sum)
        self.save_sum_action.triggered.connect(self._save_raw_sum)
        self.canvas_save_button.menu().aboutToShow.connect(self._offer_save_sum)

    def _group(self, analysis):
        model = self.view_model
        if analysis is None or len(model.state.files) != 1 or analysis.frame_count < 2:
            return None
        indices = model.selected_frame_indices(analysis.path, usable=True)
        n = len(indices)
        if 1 < n <= self.sum_spin.maximum() and indices[n-1] - indices[0] + 1 == n:
            return indices[0], n
        return None

    def _show_sum_tools(self, analysis):
        group = self._group(analysis)
        reset = analysis is not None and self.view_model.sum_count > 1
        self.sum_group_button.setVisible(reset or group is not None)
        if reset:
            self.sum_group_button.setText(tr("Show individual frames"))
        elif group:
            self.sum_group_button.setText(trf("Sum {n} frames into one", n=group[1]))
        text = _summary(analysis) if analysis is not None else ""
        short = self._partial_sum_text(analysis)
        if short:
            text = "\n".join(filter(None, (short, text, tr("The sum starts at the selected frame."))))
        self.sum_last_button.setVisible(analysis is not None and len(self._last_files(2)) == 2)
        self.sum_saved_label.hide()
        self.sum_summary.setText(text)
        self.sum_summary.setVisible(bool(text))
        self.save_sum_button.setVisible(bool(analysis and analysis.summed_frames))
        self.save_sum_button.setEnabled(not self._saving_sum)

    def _partial_sum_text(self, analysis):
        count = self.view_model.sum_count
        if analysis is not None and analysis.frame_total < count:
            nested = analysis.metadata.get("sum_contains_sums") or analysis.metadata.get("saved_detector_sum")
            template = "Showing {actual} of {asked} images" if nested else "Showing {actual} of {asked} frames"
            return trf(template, actual=analysis.frame_total, asked=count)
        return ""

    def _last_files(self, limit):
        model = self.view_model
        files = model.state.files
        if not files:
            return ()
        end = files[-1]
        selected = []
        for path in reversed(files):
            if (path.parent != end.parent or path.suffix.lower() != end.suffix.lower()
                    or model.known_frame_count(path) != 1 or not model.frame_is_imported(path, 0)):
                break
            selected.append(path)
            if len(selected) == limit:
                break
        return tuple(reversed(selected))

    def _sum_last_files(self):
        files = self._last_files(self.sum_spin.maximum())
        if self._frame_kept():
            return
        if self.batch_running():
            show_toast(self.window(), self.summed_locked(), level="warning")
            return
        if len(files) < 2:
            show_toast(self.window(), tr("The list or analysis changed. Choose the files again."), level="warning")
            return
        count, ok = QInputDialog.getInt(
            self, tr("Sum last files"), tr("Number of files, ending with the last one listed. Repeat for new arrivals.") + "\n"
            + tr("Also sets the group size for Series, Batch Export and watching."),
            min(len(files), max(2, self.view_model.sum_count)), 2, len(files))
        if not ok:
            return
        if (self._last_files(count) != files[-count:] or self._frame_kept() or self.batch_running()):
            show_toast(self.window(), tr("The list or analysis changed. Choose the files again."), level="warning")
            return
        self._show_one_sum(len(self.view_model.state.files) - count, 0, count)

    def _toggle_full_sum(self):
        analysis = self.view_model.state.analysis
        if analysis is None or self._frame_kept():
            return
        model = self.view_model
        if model.sum_count > 1 and not self.batch_running():
            self._show_one_sum(model.state.current_index, analysis.frame_index, 1)
            return
        group = self._group(analysis)
        reason = self.summed_locked()
        if reason:
            show_toast(self.window(), reason, level="warning")
            return
        if group:
            self._show_one_sum(0, *group)

    def _show_one_sum(self, row, start, n):
        self.set_view(0)
        self._series_set_sum(n)
        self._options_timer.stop()
        self._one_click_sum = n > 1
        try:
            self.show_frame(row, start)
        finally:
            self._one_click_sum = False

    def _submit_screen_analysis(self, request, shown):
        self._end_sum_job()
        if not self._one_click_sum or not request.summed_frames:
            self._analysis_ticket = self.tasks.submit(
                "analyze", lambda: self.view_model.analyze(request),
                on_done=shown, on_error=self._analysis_error)
            return
        stop = Event()
        position = [0]
        self._sum_job = (stop, position, 1 + len(request.summed_frames))

        def report(done):
            if stop.is_set():
                raise InterruptedError("Cancelled")
            position[0] = done

        def finished(analysis):
            self._end_sum_job()
            shown(analysis)

        def failed(message, details):
            self._end_sum_job()
            self._analysis_error(message, details)

        self._analysis_ticket = self.tasks.submit(
            "analyze", lambda: self.view_model.analyze(request, on_frame=report),
            on_done=finished, on_error=failed)
        self._sum_timer.start()
        self._update_sum_job()
        self.sum_progress.show()

    def _update_sum_job(self):
        if self._sum_job is None:
            return
        if not self.tasks.is_current("analyze", self._analysis_ticket):
            self._end_sum_job()
            return
        _, position, total = self._sum_job
        done = position[0]
        self.sum_progress.set_state("running", trf("Summing {done}/{n}", done=done, n=total),
                                    progress=done / total)

    def _end_sum_job(self):
        if self._sum_job is not None:
            self._sum_job[0].set()
            self._sum_job = None
            self._sum_timer.stop()
            self.sum_progress.hide()

    def _cancel_full_sum(self):
        if self._sum_job is None or not self.tasks.is_current("analyze", self._analysis_ticket):
            return
        self._end_sum_job()
        self.tasks.cancel("analyze")
        self._series_set_sum(1)
        self._options_timer.stop()
        self.run_analysis()
        show_toast(self.window(), tr("Sum cancelled. Showing one frame."), level="info")

    def _sum_current(self, frame):
        model = self.view_model
        ticket = getattr(self, "_analysis_ticket", None)
        return bool(frame and frame.summed_frames and model.state.analysis is frame
                    and frame.path == model.current_path and frame.frame_index == model.state.frame_index
                    and not (ticket and self.tasks.is_pending(ticket)) and not self._options_timer.isActive()
                    and frame.summed_frames == model.summed_frames_for(frame.path, frame.frame_index)
                    and not model.shown_changed())

    def _offer_save_sum(self):
        frame = self.view_model.state.analysis
        shown = self.view_combo.currentIndex() == 0 and frame and frame.summed_frames
        self.save_sum_action.setVisible(bool(shown))
        if shown:
            self.save_sum_action.setEnabled(not self._saving_sum and self._sum_current(frame))

    def _save_raw_sum(self):
        frame = self.view_model.state.analysis
        if self._saving_sum:
            return
        if not self._sum_current(frame):
            self._stale_sum()
            return
        folder = self.view_model.last_export_folder() or frame.path.parent
        target = QFileDialog.getExistingDirectory(self, tr("Save raw sum as TIFF…"), str(folder))
        if not target:
            return
        if not self._sum_current(frame):
            self._stale_sum()
            return
        self._saving_sum = True
        self.save_sum_button.setEnabled(False)
        self._status(tr("Saving and checking the raw sum…"))
        self.tasks.submit("save-raw-sum", lambda: save_detector_sum(frame, Path(target)),
                          on_done=lambda path: self._sum_saved(path, frame),
                          on_error=lambda message, _: self._sum_saved(None, frame, message))

    def detector_positions_dialog(self):
        """Analyze ▸ Combine Detector Positions…: frames with the detector moved fill the gaps of the frame shown."""
        from ...application.detector_positions import q_per_pixel, reference_position
        from ..detector_positions_dialog import DetectorPositionsDialog

        frame = self.view_model.state.analysis
        if frame is None:
            self._status(tr("Open the frame whose gaps are to be filled first."), "warning")
            return
        try:
            reference = reference_position(frame)
        except ValueError as exc:
            show_toast(self.window(), message_text(exc), level="warning")
            return
        normalisation = getattr(frame.corrections, "normalisation", None)
        monitor = (normalisation.monitor_key or "") if normalisation is not None and \
            normalisation.monitor == "header" else ""
        folder = self.view_model.last_export_folder() or frame.path.parent

        def opened(path):
            self._moved_frames = {**self._moved_frames, **_moved_inputs(path, frame.geometry)}
            carried = self._carry_to_combined(frame, path)
            self.view_model.remember_export_folder(path.parent)
            self.add_paths([path])
            # (sentences joined, not concatenated: each is translated on its own)
            uncovered = _uncovered(path, reference.data.size)
            said = [trf("Combined frame saved and opened: {name}", name=str(path)), *uncovered, *carried]
            self.notify_written("  ".join(said), path.parent, keep=bool(carried or uncovered))  # (stays until read)

        dq = q_per_pixel(frame.geometry, reference.metadata)
        dialog = DetectorPositionsDialog(reference, monitor=monitor, dq_per_px=dq, folder=folder, opened=opened,
                                         parent=self.window())
        try:
            dialog.exec_()
        finally:
            dialog.deleteLater()  # (its frames are large: not kept with the window)

    def _carry_to_combined(self, frame, path) -> list:
        """A combined frame written into another folder than its reference frame keeps the reference's calibration
        and the αi typed for it. A calibration file is confirmed for a folder inside the reference's (its
        ``gimap_analysis``); for any other folder, which may hold other experiments' frames, the calibration is placed
        beside the combined frame alone. The sentences that say so."""
        from ...application.detector_positions import carry_calibration

        folder, notes = path.parent, []
        resolution = frame.resolution
        profile = resolution.profile if resolution is not None else None
        if folder_key(folder) == folder_key(frame.path.parent):  # the same folder: the same profile and αi …
            if profile is not None and resolution.how == "file":  # … and its calibration under the frame's name
                placed = carry_calibration(profile, path)  # (another .poni of the folder may begin like it)
                if placed is not None:
                    notes.append(trf(CARRIED_PONI, name=placed.name))
            return notes
        held = profile is not None and resolution.how in ("chosen", "matched") and not profile.confirmed_for(folder)
        if held and _inside(folder, frame.path.parent) and self.view_model.confirm_profile_folder(profile.name, folder):
            notes.append(trf(CARRIED_PROFILE, name=profile.name))
        elif held or (profile is not None and resolution.how == "file"):
            placed = carry_calibration(profile, path)
            if placed is not None:
                notes.append(trf(CARRIED_PONI, name=placed.name))
        angle = self.carry_incidence_to(folder)
        if angle is not None:
            notes.append(trf(CARRIED_ANGLE, value=f"{angle:g}"))
        return notes

    def _stale_sum(self):
        show_toast(self.window(), tr("The frame or selection changed. Recompute the sum before saving."),
                   level="warning")

    def _sum_saved(self, path, frame, error=""):
        self._saving_sum = False
        self.save_sum_button.setEnabled(True)
        if not path:
            text = trf("Export failed: {error}", error=tr(error))
            self._status(text, "warning")
            show_toast(self.window(), text, level="warning")
            return
        self.view_model.remember_export_folder(path.parent)
        text = trf("Verified TIFF and source record saved: {name}", name=str(path))
        if self._sum_current(frame):
            self.sum_saved_label.setText(trf("Verified: {image}\nSource record: {record}",
                                             image=path.name, record=path.with_suffix(".json").name))
            self.sum_saved_label.setToolTip(str(path.parent))
            self.sum_saved_label.show()
        self.notify_written(text, path.parent)
