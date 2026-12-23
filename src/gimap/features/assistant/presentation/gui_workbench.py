"""The ``AnalysisWorkbench`` of a run: the Analyze page's automation, reached through the GUI bridge.

It also asks the person at the screen before write actions (``GuiConfirmer``).
"""

from __future__ import annotations

from typing import Callable, Optional

from PyQt5.QtWidgets import QMessageBox

from src.gimap.app.presentation.i18n import tr

from ..application import CurveData, frame_changed, same_file
from .gui_bridge import GuiBridge


class GuiWorkbench:
    def __init__(
        self, automation, bridge: GuiBridge, *, cancelled: Callable[[], bool] = lambda: False, pin_frame: bool = False,
    ):
        """``pin_frame``: the run belongs to the file Analyze shows at its first ``status()``. While Analyze
        shows another file (cleared, a project opened), every call raises ``FrameChanged`` on the GUI thread
        before it acts, so a step still in progress never changes or reads the next frame."""
        self._automation = automation
        self._bridge = bridge
        self._cancelled = cancelled
        self._pin = pin_frame
        self.requesting_analysis = False
        self.start_path: Optional[str] = None
        """The file the run started on (``pin_frame``)."""

    def _check_frame(self, path: Optional[str] = None) -> None:
        """Raise ``FrameChanged`` when Analyze shows another file than the run's (on the GUI thread)."""
        if not self._pin or self.start_path is None:
            return
        now = path if path is not None else (self._automation.status() or {}).get("path")
        if not same_file(now, self.start_path):
            raise frame_changed(self.start_path, now)

    def _on_frame(self, fn, *args):
        self._check_frame()
        return fn(*args)

    def _call(self, fn, *args):
        return self._bridge.call(self._on_frame, fn, *args, cancelled=self._cancelled)

    def _apply(self, start) -> dict:
        def begin(done) -> None:
            self._check_frame()
            # Only the synchronous request belongs to this tool. Another user
            # selection while the worker is reducing this frame is independent.
            self.requesting_analysis = True
            try:
                start(lambda ok, text: done((ok, text)))
            finally:
                self.requesting_analysis = False

        ok, message = self._bridge.call_async(begin, cancelled=self._cancelled)
        if not ok:
            if self._pin:
                self._call(lambda: None)  # a frame that changed meanwhile is the reason: FrameChanged
            raise RuntimeError(message or "The analysis failed.")
        return self.status()

    def status(self) -> dict:
        status = self._bridge.call(self._automation.status, cancelled=self._cancelled)
        path = status.get("path") if isinstance(status, dict) else None
        if self._pin and self.start_path is None:
            self.start_path = path
        else:
            self._check_frame(path or "")  # "": no frame open any more
        return status

    def automatic_state(self, initial):
        snapshot = getattr(self._automation, "automatic_state", None)
        return self._call(snapshot, initial) if snapshot else None

    def set_mode(self, mode: str) -> dict:
        # A switch the procedure makes for the person is not saved as their mode in Analyze.
        return self._apply(lambda done: self._automation.set_mode(mode, done, remember=False))

    def set_incidence(self, degrees: Optional[float]) -> dict:
        return self._apply(lambda done: self._automation.set_incidence(degrees, done))

    def apply_sample_roll(self, degrees: Optional[float]) -> dict:
        """An explicit value wins. Otherwise measure the displayed frame on the pipeline worker."""
        frame, record = None, None
        if degrees is None:
            frame, measure = self._call(self._automation.prepare_sample_roll)
            result = measure()
            record = result.as_dict()
            degrees = result.deg if result.significant else None
        return self._apply(lambda done: self._automation.set_sample_roll(degrees, record, frame, done))

    def set_orientation_min_exit(self, degrees: float) -> dict:
        return self._apply(lambda done: self._automation.set_orientation_min_exit(degrees, done))

    def apply_frame_angles(self, roll_policy, roll_deg, reference_deg, reference_source, keep_incidence,
                           yoneda_critical_deg=None, yoneda_material=None, assume_fibre_normal=False) -> dict:
        frame, measure, critical_source = self._call(self._automation.prepare_frame_angles, roll_policy, roll_deg,
                                                     yoneda_critical_deg, yoneda_material, assume_fibre_normal)
        roll, incidence = measure()
        return self._apply(lambda done: self._automation.set_frame_angles(
            frame, roll_policy, roll_deg, roll, incidence, reference_deg, reference_source, critical_source,
            keep_incidence, done))

    def set_critical_angle(self, degrees: Optional[float]) -> dict:
        return self._apply(lambda done: self._automation.set_critical_angle(degrees, done))

    def set_sector_widths(self, in_plane_deg: float, out_of_plane_deg: float) -> dict:
        return self._apply(lambda done: self._automation.set_sector_widths(in_plane_deg, out_of_plane_deg, done))

    def set_radial_bins(self, bins: Optional[int]) -> dict:
        return self._apply(lambda done: self._automation.set_radial_bins(bins, done))

    def set_cut_regions(self, regions) -> dict:
        return self._apply(lambda done: self._automation.set_cut_regions(regions, done))

    def set_custom_sector(self, chi, q_range) -> dict:
        return self._apply(lambda done: self._automation.set_custom_sector(chi, q_range, done))

    def set_q_box(self, q_parallel, qz) -> dict:
        return self._apply(lambda done: self._automation.set_q_box(q_parallel, qz, done))

    def set_chi_window(self, q_low: float, q_high: float) -> dict:
        return self._apply(lambda done: self._automation.set_chi_window(q_low, q_high, done))

    def set_valid_range(self, minimum: Optional[float], maximum: Optional[float]) -> dict:
        return self._apply(lambda done: self._automation.set_valid_range(minimum, maximum, done))

    def set_frame(self, frame_number: int, sum_count: int) -> dict:
        return self._apply(lambda done: self._automation.set_frame(frame_number, sum_count, done))

    def curve(self, key: str) -> Optional[CurveData]:
        data = self._call(self._automation.curve, key)
        return None if data is None else CurveData(**data)

    def peak_pixel_checks(self, peaks) -> list[dict]:
        return self._call(self._automation.peak_pixel_checks, [tuple(peak) for peak in peaks]) or []

    def show(self, view: Optional[str] = None, lower_profile: Optional[str] = None) -> None:
        self._call(self._automation.show, view, lower_profile)

    def export_curves(self, extra_metadata: Optional[dict] = None) -> list[str]:
        return list(self._call(self._automation.export_current, extra_metadata))

    def preview_png(self, max_size: int = 900) -> Optional[bytes]:
        return self._call(self._automation.preview_png, max_size)

    def use_geometry(self, values: dict, name: Optional[str], source: str) -> dict:
        return self._apply(lambda done: self._automation.use_geometry(values, name, source, done))

    def known_peak_distance(self, d_known: float) -> dict:
        return self._call(self._automation.known_peak_distance, float(d_known)) or {}

    def set_distance(self, distance_mm: float, record: str) -> dict:
        return self._apply(lambda done: self._automation.set_distance(distance_mm, record, done))

    def symmetry_center(self) -> dict:
        return self._call(self._automation.symmetry_center)

    def ring_frame(self) -> dict:
        return self._call(self._automation.ring_frame)

    def model_free(self) -> dict:
        return self._call(self._automation.model_free)

    def edge_shadow(self) -> dict:
        return self._call(self._automation.edge_shadow)

    def rod_or_ring(self, q1: float, width: float, found=None) -> dict:
        return self._call(self._automation.rod_or_ring, float(q1), float(width), found)

    def mask_beam_stop(self) -> dict:
        status = self._apply(lambda done: self._automation.mask_beam_stop(done))
        return {**self._call(lambda: dict(self._automation.beam_stop_found)), "status": status}

    def set_phases(self, phases) -> dict:
        return self._call(self._automation.set_phases, list(phases))

    def assign_peaks(self, peaks) -> dict:
        return self._call(self._automation.assign_peaks, list(peaks))

    def phase_scales(self, peaks, q_range) -> list[dict]:
        return self._call(self._automation.phase_scales, list(peaks), tuple(q_range))

    def pole_figure(self, background=None, model: str = "gaussian", chi0_deg=None) -> dict:
        fit = self._call(self._automation.prepare_pole, background, model, chi0_deg)
        return self._call(self._automation.store_pole, fit())

    def crystal_orientation(self, assignment, check_cancel) -> list[dict]:
        fit = self._call(self._automation.prepare_crystal_orientation, assignment, check_cancel)
        result = fit()
        self._call(lambda: None)  # a pinned run still belongs to the frame shown
        return result

    def refine_cells(self, assignment, orientations, max_peaks, check_cancel):
        fit = self._call(self._automation.prepare_cell_refinement, assignment, orientations, max_peaks, check_cancel)
        result = fit()
        self._call(lambda: None)
        return result

    def set_beam_center(self, x_px: float, y_px: float) -> dict:
        return self._apply(lambda done: self._automation.set_beam_center(x_px, y_px, done))

    def set_halves(self, side: str) -> dict:
        return self._apply(lambda done: self._automation.set_halves(side, done))

    def set_gisaxs_cuts(self, horizontal_row, horizontal_half_height, vertical_column, vertical_half_width) -> dict:
        return self._apply(lambda done: self._automation.set_gisaxs_cuts(
            horizontal_row, horizontal_half_height, vertical_column, vertical_half_width, done,
        ))


class GuiConfirmer:
    def __init__(self, bridge: GuiBridge, parent, *, cancelled: Callable[[], bool] = lambda: False):
        self._bridge = bridge
        self._parent = parent
        self._cancelled = cancelled

    def confirm(self, title: str, text: str) -> bool:
        def ask() -> bool:
            answer = QMessageBox.question(
                self._parent, tr(title), f"{text}\n\n{tr('Allow the AI to do this?')}",  # any provider, not only Claude
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            return answer == QMessageBox.Yes

        return bool(self._bridge.call(ask, cancelled=self._cancelled))


__all__ = ["GuiConfirmer", "GuiWorkbench"]
