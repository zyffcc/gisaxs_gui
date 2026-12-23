"""Operate the Analyze page as a user would, for another component (the assistant).

Every setter changes the same controls the page shows (the Options panel,
the mode switch, the lower-plot choice) and the same view-model state, then
re-analyses once.  ``done(ok, message)`` is called on the GUI thread when the
new analysis is on screen or has failed.  Curves come back with q in Å⁻¹ even
when the page shows 2θ.  All methods must be called on the GUI thread.
"""

from __future__ import annotations

import io
import math
from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
from PyQt5.QtCore import QSignalBlocker

from src.gimap.shared.geometry import DetectorGeometry
from src.gimap.shared.geometry.detector_tilt import DetectorTilt
from src.gimap.shared.geometry.incidence_support import FRAME_SOURCE

from ..application import model_free_summary, q_from_two_theta, refine_center_by_symmetry, regions_from_dicts, ring_frame
from ..application.export_record import analysis_metadata, binning, error_model
from ..application.gisaxs_model_free import numbers_without_model, reflected_beam_row, rod_ring_on_frame
from ..application.known_peak import known_peak_summary, reference_q, with_record
from ..application.peak_pixels import peak_pixel_checks
from ..domain.corrections import CRITICAL_RUN
from ..domain.mask_edits import BEAM_STOP_TRACED, MaskShape
from .bindings.batch_watch import exported_text
from .automation_indexing import IndexingAutomationMixin
from .automation_origin import GeometryOriginAutomationMixin
from .automation_gisaxs import gisaxs_cut_status
from .automation_sample_roll import SampleRollAutomationMixin
from .automation_rings import RING_STATES, _draw_rings  # noqa: F401 - imported from here too
from .geometry_dialog import geometry_defaults
from .views.analyze_page_view import INCIDENCE_FROM_PROFILE

USER_MASK = "the user mask is not empty: a mask file or drawn edits are kept as they are"

THICK_FILM_CURVE = "azimuthal_thick_film"
"""Curve key of the ring's I(χ) in the thick-film limit (``Reduction.thick_film_profile``); the assistant asks for it
by this name."""

Done = Callable[[bool, str], None]


def _number(metadata: dict, key: str, scale: float = 1.0) -> Optional[float]:
    value = metadata.get(key)
    return float(value) * scale if isinstance(value, (int, float)) and np.isfinite(value) else None


def header_values(metadata: dict) -> dict:
    """What the file header says about the measurement (``header_*`` values can be stale)."""
    center = None
    if metadata.get("beam_center_x_px") is not None and metadata.get("beam_center_y_px") is not None:
        center = [float(metadata["beam_center_x_px"]), float(metadata["beam_center_y_px"])]
    else:
        pair = metadata.get("header_beam_xy_px") or metadata.get("header_beam_center_px")
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            center = [float(pair[0]), float(pair[1])]
    values = {
        "detector": metadata.get("detector_name"),
        "pixel_size_um": [_number(metadata, "pixel_size_x_m", 1e6), _number(metadata, "pixel_size_y_m", 1e6)],
        "energy_kev": _number(metadata, "energy_kev"),
        "incidence_deg": _number(metadata, "incidence_deg"),
        "incidence_source": metadata.get("incidence_source") if metadata.get("incidence_deg") is not None else None,
        "wavelength_angstrom": _number(metadata, "wavelength_angstrom") or _number(metadata, "header_wavelength_angstrom"),
        "distance_mm": _number(metadata, "distance_m", 1e3) or _number(metadata, "header_distance_m", 1e3),
        "beam_center_px_as_written": center,
        "exposure_s": _number(metadata, "exposure_time_s"),
        "timestamp": metadata.get("timestamp"),
        "substrate": metadata.get("substrate"),
    }
    return {key: value for key, value in values.items() if value not in (None, [None, None])}



def _calibrated_in_gimap(profile) -> dict:
    """``{"calibrated_in_gimap": {standard, rings, date}}`` for a profile whose geometry Geometry Calibration fitted;
    ``{}`` otherwise."""
    found = getattr(profile, "geometry_calibration", None) or {}
    standard = found.get("standard_name") or found.get("standard")
    if found.get("status") != "fitted" or not standard:
        return {}
    return {"calibrated_in_gimap": {"standard": str(standard), "rings": int(found.get("rings") or 0),
                                    "date": str(found.get("date") or "")[:10]}}



def _override_source(entered, frame_entered, analysis) -> str:
    """``"frame estimate"`` while the entered αi is the one Use frame αi entered on the frame open, else
    ``"entered"`` (another frame open, or the field changed since)."""
    if entered is None or not frame_entered or analysis is None:
        return "entered"
    value, path, index = frame_entered[:3]
    same_frame = (getattr(analysis, "path", None), getattr(analysis, "frame_index", None)) == (path, index)
    return FRAME_SOURCE if same_frame and abs(float(entered) - float(value)) < 5e-4 else "entered"


def _replaced(entered, frame_entered, analysis) -> Optional[dict]:
    """``{"deg", "source"}``: the nominal angle the frame estimate in the field replaced (``None``: none, or the field
    no longer holds the frame estimate)."""
    if _override_source(entered, frame_entered, analysis) != FRAME_SOURCE or len(frame_entered) < 4:
        return None
    degrees, source = frame_entered[3]
    return None if degrees is None else {"deg": float(degrees), "source": source or ""}

class AnalyzeAutomation(IndexingAutomationMixin, SampleRollAutomationMixin, GeometryOriginAutomationMixin):
    def __init__(self, page):
        self._page = page
        self.analysis_requested = getattr(page, "analysisRequested", None)
        self.files_cleared = getattr(page, "filesCleared", None)
        self._waiting: list[Done] = []
        page.analysisShown.connect(self._shown)
        page.analysisFailed.connect(self._failed)
        cleared = getattr(page, "filesCleared", None)  # a step waiting on a re-analysis ends at once
        if cleared is not None:
            cleared.connect(lambda: self._failed("Analyze was cleared."))
        self._symmetry: Optional[dict] = None

    # -- re-analysis -------------------------------------------------------------------

    def selected_frame(self) -> dict:
        req = self._page.view_model.request()
        return dict(file=req.path.name, frame=req.frame_index + 1, summed_frames=1 + len(req.summed_frames)) if req else {}

    def analysis_pending(self) -> bool:
        ticket = getattr(self._page, "_analysis_ticket", None)
        return bool(ticket is not None and self._page.tasks.is_pending(ticket)
                    or getattr(self._page, "_analysis_wanted", False) or self._page._failed)

    def reanalyse(self, done: Done) -> None:
        if self._page.view_model.request() is None:
            done(False, "No frame is open in Analyze.")
            return
        self._waiting.append(done)
        self._page.run_analysis()

    def _shown(self, _analysis) -> None:
        waiting, self._waiting = self._waiting, []
        for done in waiting:
            done(True, "")

    def _failed(self, message: str) -> None:
        waiting, self._waiting = self._waiting, []
        for done in waiting:
            done(False, message)

    # -- state -------------------------------------------------------------------------

    def _to_q(self, x: np.ndarray, x_label: str) -> tuple[np.ndarray, str]:
        analysis = self._page.view_model.state.analysis
        if x_label.startswith("2θ") and analysis is not None and analysis.geometry is not None:
            return q_from_two_theta(x, analysis.geometry.wavelength_angstrom), "q (Å⁻¹)"
        return np.asarray(x, dtype=float), x_label

    def status(self) -> dict:
        view_model = self._page.view_model
        state = view_model.state
        path = view_model.current_path
        info: dict = {
            "file": path.name if path else None,
            "path": str(path) if path else None,
            "files_listed": len(state.files),
            "mode": state.mode,
            "incidence_override": state.incidence_deg,
            "incidence_override_source": _override_source(
                state.incidence_deg, getattr(self._page, "_frame_entered", None), state.analysis),
            "incidence_replaced": _replaced(state.incidence_deg, getattr(self._page, "_frame_entered", None),
                                            state.analysis),
            "incidence_suggestion": getattr(self._page, "_incidence_suggestion", None),  # last session's, not used
        }
        analysis = state.analysis
        if analysis is None or (path is not None and Path(analysis.path) != path):
            info["measurement"] = None
            info["message"] = "No frame has been analysed yet." if path else "No frame is open."
            return info
        info.update(
            frame=analysis.frame_index + 1,
            frames=analysis.frame_count,
            summed_frames=analysis.frame_total,
            detector=analysis.detector_name,
            shape=list(analysis.shape),
            measurement=analysis.kind,
            incidence_preview=analysis.incidence_preview,
        )
        info["header"] = header_values(analysis.metadata or {})
        info["error_model"] = error_model(analysis)  # what the curves' σ are, as the record says
        info["binning"] = {key: value for key, value in (binning(analysis) or {}).items()  # as the record says
                           if key in ("radial_bins", "radial_points", "bin_width")} or None
        geometry = analysis.geometry
        profile = analysis.resolution.profile
        info.update(self.sample_roll_status(analysis))
        info["profile_source"] = profile.source if profile else ""
        info["calibration_reference_q"] = reference_q(info["profile_source"])  # a peak the distance was set from
        info["geometry"] = None if geometry is None else {
            "distance_mm": geometry.distance_m * 1e3,
            "wavelength_A": geometry.wavelength_angstrom,
            "incidence_deg": geometry.incidence_deg,
            "sample_roll_deg": geometry.sample_roll_deg,
            "beam_center_px": [geometry.beam_center_x_px, geometry.beam_center_y_px],
            "pixel_size_um": [geometry.pixel_size_x_m * 1e6, geometry.pixel_size_y_m * 1e6],
            "instrument_profile": profile.name if profile else None,
            **({"poni_reference": dict(profile.poni_reference)} if profile and profile.poni_reference else {}),
            **_calibrated_in_gimap(profile),  # a profile Geometry Calibration saved: on which standard, when
            "resolved_by": analysis.resolution.how, **self.geometry_origin(analysis),  # who picked it; distance kept
            "flat_detector": analysis.flat_detector.to_dict() if analysis.flat_detector is not None else None,
            "tilt_deg": geometry.tilt_deg,
            "orientation": geometry.orientation,
            "rotations_deg": [math.degrees(geometry.rot1_rad), math.degrees(geometry.rot2_rad),
                              math.degrees(geometry.rot3_rad)],
            "critical_angle_deg": geometry.critical_angle_deg or None,  # None: none given, q is kinematic
            "critical_angle_source": (state.corrections.critical_angle_source or None)
            if geometry.critical_angle_deg else None,  # where αc came from (a CIF's crystal: a dense film's)
        }
        corrections = state.corrections
        info["corrections"] = {
            "background": Path(corrections.background_path).name if corrections.background_path else None,
            "flat_field": None if analysis.flat_field is None else {  # what the frame was divided by
                "file": analysis.flat_field.name, "masked_pixels": analysis.flat_field.masked_pixels,
                "normalisation_mean": analysis.flat_field.mean, "floor": analysis.flat_field.floor},
            "pooled_scatter": analysis.corrections.pooled_scatter,
            "poisson_variance": analysis.corrections.poisson_variance,
            "valid_range": [corrections.minimum, corrections.maximum],
            "gap_guard_px": corrections.gap_guard_px,
            "dark": Path(corrections.dark_path).name if corrections.dark_path else None,
            "lorentz": bool(corrections.lorentz),
            "lorentz_band_px": corrections.lorentz_band_px,
            "orientation_min_exit_deg": corrections.orientation_min_exit_deg,
            "orientation_polarization": corrections.orientation_polarization,
            "orientation_radial_sampling": corrections.orientation_radial_sampling,
            "normalisation": None if analysis.normalisation is None else analysis.normalisation.to_record(),
            "solid_angle": bool(analysis.corrections.solid_angle),
            "polarization": analysis.corrections.polarization,
        }
        spread = analysis.correction_spread  # how much the corrections left off would change the curves
        info["correction_spread"] = None if spread is None else spread.record()
        reduction = analysis.reduction
        if reduction is not None and analysis.kind == "giwaxs":
            giwaxs = state.giwaxs
            window = reduction.markers.get("chi_q_window")
            info["giwaxs"] = {
                "in_plane_half_width_deg": giwaxs.in_plane_half_width_deg,
                "out_of_plane_half_width_deg": giwaxs.out_of_plane_half_width_deg,
                "radial_bins": giwaxs.bins or "auto",
                "chi_q_window": list(window) if window else None,
                "custom_sector": None if giwaxs.sector is None else {
                    "chi_deg": [giwaxs.sector.chi_min_deg, giwaxs.sector.chi_max_deg],
                    "q": [giwaxs.sector.q_min, giwaxs.sector.q_max],
                },
                "q_box": None if giwaxs.box is None else {
                    "q_parallel": list(giwaxs.box.q_parallel), "qz": list(giwaxs.box.qz),
                },
                "regions": [
                    {
                        "name": region.name, "q_min": None if region.q_range is None else region.q_range[0],
                        "q_max": None if region.q_range is None else region.q_range[1],
                        "chi_min_deg": region.chi_range[0], "chi_max_deg": region.chi_range[1],
                        "both_sides": region.both_sides,
                    }
                    for region in giwaxs.regions
                ],
            }
        if reduction is not None and analysis.kind == "gisaxs":
            info["gisaxs"] = gisaxs_cut_status(reduction, view_model.fit_side, self._symmetry,
                                               getattr(analysis.geometry, "wavelength_angstrom", None),
                                               reflected_beam_row(analysis, reduction.markers.get("yoneda")))
        curves = []
        for curve in (reduction.curves if reduction is not None else ()):
            measured = np.asarray(curve.pixels) > 0
            if curve.is_empty or not measured.any():
                continue
            x, x_label = self._to_q(np.asarray(curve.x)[measured], curve.x_label)
            curves.append({
                "key": curve.key, "title": curve.title, "points": int(measured.sum()),
                "x_range": [float(x.min()), float(x.max())], "x_label": x_label,
            })
        info["curves"] = curves
        info["messages"] = list(analysis.messages)
        return info

    def curve(self, key: str) -> Optional[dict]:
        analysis = self._page.view_model.state.analysis
        reduction = analysis.reduction if analysis is not None else None
        if key == THICK_FILM_CURVE:  # not drawn or exported: the other end of the range of f (no film absorption)
            curve = getattr(reduction, "thick_film_profile", None)
        else:
            curve = reduction.curve(key) if reduction is not None else None
        if curve is None or curve.is_empty:
            return None
        x, x_label = self._to_q(curve.x, curve.x_label)
        return {
            "key": curve.key, "title": curve.title, "x": x, "y": np.asarray(curve.intensity, dtype=float),
            "sigma": np.asarray(curve.sigma, dtype=float), "pixels": np.asarray(curve.pixels, dtype=float),
            "x_label": x_label, "region": dict(curve.region), "y_label": curve.y_label,
        }

    def peak_pixel_checks(self, peaks) -> list[dict]:
        """Ring coverage, gap edge and saturated pixels of each ``(q, fwhm)`` peak of the frame shown (Å⁻¹)."""
        return peak_pixel_checks(self._page.view_model.state.analysis, peaks)

    # -- settings ----------------------------------------------------------------------

    def _open_options(self, step: str = "cuts") -> None:
        """Show the step whose control is about to change, so a watching user sees it move."""
        self._page.show_step(step)

    @staticmethod
    def _set(widget, value) -> None:
        with QSignalBlocker(widget):
            if hasattr(widget, "setChecked") and isinstance(value, bool):
                widget.setChecked(value)
            else:
                widget.setValue(value)

    def set_mode(self, mode: str, done: Done, *, remember: bool = True) -> None:
        """``remember=False``: a switch the procedure makes for its own run; the person's mode stays the one
        saved for the next session until they choose one."""
        page = self._page
        index = page.mode_combo.findData(mode)
        if index >= 0:
            with QSignalBlocker(page.mode_combo):
                page.mode_combo.setCurrentIndex(index)
        if not remember and page._kept_mode is None:
            page._kept_mode = page.view_model.state.mode
        elif remember:
            page._kept_mode = None
        page.view_model.set_mode(mode)
        page._remember()
        self.reanalyse(done)

    def set_incidence(self, degrees: Optional[float], done: Done) -> None:
        page = self._page
        self._set(page.incidence_spin, INCIDENCE_FROM_PROFILE if degrees is None else float(degrees))
        page._adopt_incidence(degrees)
        page._remember()
        self.reanalyse(done)

    def set_critical_angle(self, degrees: Optional[float], done: Done) -> None:
        """Refraction of q_z in a film of critical angle ``degrees`` (``None`` or 0: off), as the Corrections
        section sets it."""
        page = self._page
        on = bool(degrees)
        if on:
            self._set(page.critical_angle_spin, float(degrees))
            page._critical_angle_untouched = False
        page.refraction_check.blockSignals(True)
        page.refraction_check.setChecked(on)
        page.refraction_check.blockSignals(False)
        page.critical_angle_spin.setEnabled(on)
        page.view_model.set_critical_angle(float(degrees) if on else None, CRITICAL_RUN)
        page._remember()
        self.reanalyse(done)

    def set_sector_widths(self, in_plane: float, out_of_plane: float, done: Done) -> None:
        page = self._page
        self._open_options()
        self._set(page.in_plane_spin, float(in_plane))
        self._set(page.out_of_plane_spin, float(out_of_plane))
        page.view_model.set_sector_widths(in_plane, out_of_plane)
        self.reanalyse(done)

    def set_radial_bins(self, bins: Optional[int], done: Done) -> None:
        page = self._page
        self._open_options()
        self._set(page.bins_spin, int(bins or 0))
        page.view_model.set_radial_bins(bins)
        self.reanalyse(done)

    def set_custom_sector(self, chi, q_range, done: Done) -> None:
        page = self._page
        self._open_options()
        if chi is None:
            self._set(page.sector_check, False)
            page.sector_grid.setEnabled(False)
            page.view_model.set_sector(None)
        else:
            q_min, q_max = q_range
            self._set(page.sector_chi_min, float(chi[0]))
            self._set(page.sector_chi_max, float(chi[1]))
            self._set(page.sector_q_min, float(q_min or 0.0))
            self._set(page.sector_q_max, float(q_max or 0.0))
            self._set(page.sector_check, True)
            page.sector_grid.setEnabled(True)
            page.view_model.set_sector(tuple(chi), (q_min, q_max))
        self.reanalyse(done)

    def set_cut_regions(self, regions, done: Done) -> None:
        """Replace the cut regions (dicts: name, q_min, q_max, chi_min_deg, chi_max_deg, both_sides)."""
        page = self._page
        self._open_options()
        try:
            cut = regions_from_dicts(regions)
        except (TypeError, ValueError) as exc:
            done(False, f"Invalid region: {exc}")
            return
        page.view_model.set_regions(cut)
        self.reanalyse(done)

    def set_q_box(self, q_parallel, qz, done: Done) -> None:
        page = self._page
        self._open_options()
        if q_parallel is None or qz is None:
            self._set(page.box_check, False)
            page.box_grid.setEnabled(False)
            page.view_model.set_box(None)
        else:
            for spin, value in zip(
                (page.box_par_min, page.box_par_max, page.box_qz_min, page.box_qz_max),
                (q_parallel[0], q_parallel[1], qz[0], qz[1]),
            ):
                self._set(spin, float(value))
            self._set(page.box_check, True)
            page.box_grid.setEnabled(True)
            page.view_model.set_box(tuple(q_parallel), tuple(qz))
        self.reanalyse(done)

    def set_chi_window(self, low: float, high: float, done: Done) -> None:
        self._page.view_model.set_chi_window(float(low), float(high))
        self.reanalyse(done)

    def set_frame(self, frame_number: int, sum_count: int, done: Done) -> None:
        """Show frame ``frame_number`` (1-based) of a series, summing ``sum_count`` frames from it."""
        page = self._page
        path = page.view_model.current_path
        if path is None:
            done(False, "No frame is open in Analyze.")
            return
        count = max(1, int(page.view_model.frame_count(path)))
        number = min(max(1, int(frame_number)), count)
        self._open_options("data")
        with QSignalBlocker(page.frame_spin):
            page.frame_spin.setMaximum(max(count, page.frame_spin.maximum()))
            page.frame_spin.setValue(number)
        self._set(page.sum_spin, max(1, int(sum_count)))
        page.view_model.set_sum_count(int(sum_count), by="automatic")  # not the person's Sum N: series runs say so
        page.view_model.set_frame(number - 1)
        self.reanalyse(done)

    def set_valid_range(self, minimum: Optional[float], maximum: Optional[float], done: Done) -> None:
        page = self._page
        self._open_options("mask")
        self._set(page.minimum_check, minimum is not None)
        self._set(page.maximum_check, maximum is not None)
        if minimum is not None:
            self._set(page.minimum_spin, float(minimum))
        if maximum is not None:
            self._set(page.maximum_spin, float(maximum))
        page.view_model.set_valid_range(minimum, maximum)
        self.reanalyse(done)

    # -- GISAXS ------------------------------------------------------------------------

    def symmetry_center(self) -> dict:
        """The left–right symmetry axis of the horizontal cut, without changing anything."""
        analysis = self._page.view_model.state.analysis
        if analysis is None or analysis.geometry is None:
            raise ValueError("Open a frame with a geometry first.")
        result = refine_center_by_symmetry(analysis)
        return result.to_dict()

    def ring_frame(self) -> dict:
        """Complete sharp rings about the beam centre (a calibrant in transmission), without changing anything."""
        return ring_frame(self._page.view_model.state.analysis)

    def export_folder(self) -> Optional[str]:
        """The folder Analyze's Export writes to for the frame shown (``None``: no frame)."""
        target = self._page.export_target()
        return str(target) if target is not None else None

    beam_stop_found: dict = {}
    """What the last ``mask_beam_stop`` found: ``applied``, ``reason``, ``threshold``, ``pixels``, ``share``, ``large``."""

    def mask_beam_stop(self, done: Done) -> None:
        """Find beam stop at its suggested threshold, and exclude the shadow as one polygon edit (the frame is then
        analysed again) when the user mask is empty and the shadow is not flagged as too large; otherwise nothing
        changes. ``beam_stop_found`` says what was found."""
        page = self._page
        state = page.view_model.state
        analysis, corrections = state.analysis, state.corrections
        self.beam_stop_found = {}
        if analysis is None:
            done(False, "No frame is open in Analyze.")
            return
        if corrections.mask_path or corrections.mask_shapes:
            self.beam_stop_found = {"applied": False, "reason": USER_MASK}
            done(True, "")
            return
        level, stop = page.view_model.find_beam_stop(analysis, corrections, None)
        self.beam_stop_found = {"applied": False, "reason": stop.reason, "threshold": level, "pixels": stop.pixels,
                                "share": stop.share, "large": stop.large, "holder_lines": stop.holder_lines}
        if stop.reason or stop.large or not stop.polygon:
            done(True, "")
            return
        page.view_model.add_mask_shape(MaskShape("polygon", stop.polygon, mode="exclude", origin=BEAM_STOP_TRACED))
        page._refresh_mask_list()
        self.beam_stop_found["applied"] = True
        self.reanalyse(done)

    def edge_shadow(self) -> dict:
        """A large dark region at the detector's edge away from the beam that no mask leaves out, in a transmission
        frame (``find_edge_shadow``); nothing changes."""
        state = self._page.view_model.state
        if state.analysis is None:
            return {"found": False}
        shadow = self._page.view_model.find_edge_shadow(state.analysis, state.corrections)
        return {"found": bool(shadow.polygons), "share": shadow.share, "pixels": shadow.pixels,
                "inner_q": shadow.inner_q, "inner_px": shadow.inner_px}

    def rod_or_ring(self, q1: float, width: float, found=None) -> dict:
        """Whether the reflection at |q_y| = ``q1`` of the GISAXS frame's horizontal cut continues as a Bragg rod,
        and the rings the maxima of ``found`` index when not (``rod_ring_on_frame``); nothing changes."""
        return rod_ring_on_frame(self._page.view_model.state.analysis, float(q1), float(width), found)

    def model_free(self) -> dict:
        """The model-free numbers of a frame reduced in transmission (``model_free_summary``), as Results shows them;
        nothing changes."""
        return model_free_summary(self._page.view_model.state.analysis)

    def set_beam_center(self, x_px: float, y_px: float, done: Done) -> None:
        """The beam centre for this session (canonical pixels); every frame is reduced with it."""
        page = self._page
        page.show_step("geometry")
        page.view_model.set_beam_center(float(x_px), float(y_px), by_run=True)
        self.reanalyse(done)

    def refine_center_symmetry(self, done: Done) -> None:
        """Move the beam-centre column to the left–right symmetry axis of the horizontal cut (session)."""
        page = self._page
        page.show_step("cuts")
        try:
            result = page.view_model.refine_center_x(by_run=True)
        except ValueError as exc:
            done(False, str(exc))
            return
        self._symmetry = result.to_dict()
        text = f"centre x {result.coarse_x_px:.4f} → {result.x_px:.4f} px"
        self.reanalyse(lambda ok, message: done(ok, text if ok else message))

    def set_halves(self, side: str, done: Done) -> None:
        """Which halves of I(qy) the curve for fitting uses: both_abs, mean, negative, positive."""
        page = self._page
        if side not in page.fit_side_actions:
            done(False, f"Unknown halves {side!r}.")
            return
        page.show_step("cuts")
        page.view_model.set_fit_side(side, remember=False)  # for this file: not the stored choice of the next sample
        page._sync_fit_side()
        page._sync_halves()
        done(True, f"halves: {side}")

    def set_gisaxs_cuts(
        self,
        horizontal_row: Optional[float],
        horizontal_half_height: Optional[float],
        vertical_column: Optional[float],
        vertical_half_width: Optional[float],
        done: Done,
    ) -> None:
        """Move the horizontal / vertical cut (``None`` keeps a value; all ``None`` = automatic cuts)."""
        page = self._page
        page.show_step("cuts")
        if all(value is None for value in (horizontal_row, horizontal_half_height, vertical_column, vertical_half_width)):
            page.view_model.reset_cuts()
        else:
            cuts = page.view_model.state.gisaxs
            analysis = page.view_model.state.analysis
            markers = analysis.reduction.markers if analysis is not None and analysis.reduction is not None else {}
            if horizontal_row is not None or horizontal_half_height is not None:
                row = horizontal_row if horizontal_row is not None else 0.5 * sum(markers.get("horizontal_band", (0, 0)))
                half = horizontal_half_height if horizontal_half_height is not None else cuts.horizontal_half_height_px
                page.view_model.set_horizontal_band(row - half, row + half)
            if vertical_column is not None or vertical_half_width is not None:
                column = vertical_column if vertical_column is not None else 0.5 * sum(markers.get("vertical_band", (0, 0)))
                half = vertical_half_width if vertical_half_width is not None else cuts.vertical_half_width_px
                page.view_model.set_vertical_band(column - half, column + half)
        self.reanalyse(done)

    def use_geometry(self, values: dict, name: Optional[str], source: str, done: Done) -> None:
        """Save ``values`` as the instrument profile of this frame's detector, then re-analyse."""
        page = self._page
        analysis = page.view_model.state.analysis
        if analysis is None:
            done(False, "No frame is open in Analyze.")
            return
        defaults = geometry_defaults(analysis.metadata or {}, analysis.shape)
        pixel_x = values.get("pixel_size_x_m") or defaults["pixel_x_um"] * 1e-6
        try:
            geometry = DetectorGeometry(
                pixel_size_x_m=float(pixel_x),
                pixel_size_y_m=float(values.get("pixel_size_y_m") or pixel_x),
                distance_m=float(values["distance_mm"]) * 1e-3,
                beam_center_x_px=float(values["beam_center_x_px"]),
                beam_center_y_px=float(values["beam_center_y_px"]),
                wavelength_angstrom=float(values["wavelength_angstrom"]),
                incidence_deg=float(values.get("incidence_deg") or 0.0),
                sample_roll_deg=float(values.get("sample_roll_deg") or 0.0),
            )
        except (KeyError, TypeError, ValueError) as exc:
            done(False, f"The geometry is not valid: {exc}")
            return
        profile_name = (name or "").strip() or page.view_model.suggested_profile_name(
            values.get("detector_name"), file=values.get("calibration_file"))
        tilt = DetectorTilt.from_dict(values.get("detector_tilt"))  # a .poni's tilt the flat geometry leaves out
        page.view_model.save_profile(profile_name, geometry, source=source, dropped_tilt=tilt,
                                     sample_roll_measurement=values.get("sample_roll_measurement"),
                                     poni_reference=values.get("poni_reference"))
        if values.get("poni_reference"):
            page.view_model.state.frame_profile = (analysis.path, profile_name)
        self._waiting.append(done)
        page._profile_saved(profile_name)

    def known_peak_distance(self, d_known: float) -> dict:
        """The peaks of the frame's I(q) near the known spacing ``d_known`` (Å) and, for exactly one, the distance
        that puts it there (``known_peak_summary``); nothing is applied."""
        return known_peak_summary(self._page.view_model.state.analysis, d_known)

    def set_distance(self, distance_mm: float, record: str, done: Done) -> None:
        """Save the geometry in use with only the distance changed (the beam centre in use, tilt, wavelength and the
        profile's incidence kept) as this detector's profile, its source naming the known peak (``record``), then
        re-analyse."""
        page = self._page
        analysis = page.view_model.state.analysis
        if analysis is None or analysis.geometry is None:
            done(False, "Open a frame with a geometry first.")
            return
        current, profile = analysis.geometry, analysis.resolution.profile
        saved = profile is not None and analysis.resolution.how != "file"
        base = profile.geometry if saved else replace(current, critical_angle_deg=0.0)  # αc is the sample's
        try:
            geometry = replace(base, distance_m=float(distance_mm) * 1e-3).with_beam_center(
                current.beam_center_x_px, current.beam_center_y_px)
        except (TypeError, ValueError) as exc:
            done(False, f"The distance is not valid: {exc}")
            return
        name = profile.name if saved else page.view_model.suggested_profile_name()
        page.view_model.save_profile(name, geometry, source=with_record(profile.source if saved else "", record),
                                     dropped_tilt=profile.dropped_tilt if saved else None)
        self._waiting.append(done)
        page._profile_saved(name)

    # -- view and output ---------------------------------------------------------------

    def show(self, view: Optional[str] = None, lower_profile: Optional[str] = None) -> None:
        page = self._page
        if view in ("detector", "q_map"):
            index = 1 if view == "q_map" else 0
            if index == 0 or page.view_combo.isEnabled():
                with QSignalBlocker(page.view_combo):
                    page.view_combo.setCurrentIndex(index)
                page._view_chosen(index)
        if lower_profile:
            index = page.lower_choice.findData(lower_profile)
            if index >= 0:
                page._lower_profile = lower_profile
                with QSignalBlocker(page.lower_choice):
                    page.lower_choice.setCurrentIndex(index)
                page._show_lower_profile()

    def analysis_record(self) -> Optional[dict]:
        """The record Analyze writes beside its exports, for the frame as analysed now (a report's Record section and
        its Methods), with the numbers Results read without a model, as Export writes them."""
        analysis = self._page.view_model.state.analysis
        return None if analysis is None else {**analysis_metadata(analysis), **numbers_without_model(analysis)}

    def automatic_state(self, initial):
        from .automation_state import automatic_state

        return automatic_state(self._page, initial=initial)

    def export_current(self, extra_metadata: Optional[dict] = None) -> list[str]:
        written = self._page.view_model.export(extra_metadata=extra_metadata)
        self._page._status(exported_text(written), "ok")
        return [str(path) for path in written]

    def preview_png(self, max_size: int = 900, rings: Sequence[dict] = ()) -> Optional[bytes]:
        """The q∥–qz map (log intensity) as a PNG, or ``None`` without a GIWAXS reduction.

        ``rings``: ``{"q": Å⁻¹, "shadowed": [(|χ| from, to), …], "label": str}`` drawn on the map —
        where the ring was measured, where it lies in a shadow and where it was not measured.
        """
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        analysis = self._page.view_model.state.analysis
        rsm = analysis.reduction.reciprocal_space_map if analysis is not None and analysis.reduction else None
        if rsm is None:
            return None
        image = np.asarray(rsm.image, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            shown = np.where(image > 0, np.log10(image), np.nan)
        finite = shown[np.isfinite(shown)]
        levels = np.percentile(finite, (1.0, 99.7)) if finite.size else (None, None)
        inches = max_size / 100.0
        # q∥ and qz in the same unit on the same scale (a ring stays round); "compressed" places the colour bar and
        # labels for the box drawn (shared.figures.publication_figure).
        figure = Figure(figsize=(inches, inches * 0.8), dpi=100, layout="compressed")
        FigureCanvasAgg(figure)
        axes = figure.add_subplot()
        (q0, q1), (z0, z1) = rsm.q_parallel_range, rsm.qz_range
        artist = axes.imshow(
            shown, extent=(q0, q1, z0, z1), origin="upper", aspect="equal",
            vmin=levels[0], vmax=levels[1], cmap="viridis",
        )
        figure.colorbar(artist, ax=axes, label="log₁₀ I")
        if rings:
            _draw_rings(axes, image, (q0, q1, z0, z1), rings)
        axes.set_xlabel("q∥ (Å⁻¹)")
        axes.set_ylabel("qz (Å⁻¹)")
        axes.set_title(analysis.path.name, fontsize=9)
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png")
        return buffer.getvalue()

    def curve_png(self, key: str = "radial", markers: Sequence[dict] = (), max_size: int = 900) -> Optional[bytes]:
        """One reduced curve (log intensity, q in Å⁻¹) as a PNG, or ``None`` without it.

        ``markers``: ``{"q": Å⁻¹, "label": str, "reliable": bool}`` drawn as vertical lines.
        """
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        curve = self.curve(key)
        if curve is None:
            return None
        x, y = np.asarray(curve["x"], dtype=float), np.asarray(curve["y"], dtype=float)
        shown = np.isfinite(x) & np.isfinite(y) & (y > 0)
        if not shown.any():
            return None
        inches = max_size / 100.0
        figure = Figure(figsize=(inches, inches * 0.42), dpi=100, constrained_layout=True)
        FigureCanvasAgg(figure)
        axes = figure.add_subplot()
        axes.semilogy(x[shown], y[shown], color="#1f4e79", linewidth=1.1)
        for marker in markers:
            color, style = ("#c62828", "--") if marker.get("reliable", True) else ("#9e9e9e", ":")
            axes.axvline(float(marker["q"]), color=color, linestyle=style, linewidth=0.9)
            if marker.get("label"):
                axes.annotate(
                    str(marker["label"]), (float(marker["q"]), 0.98), xycoords=("data", "axes fraction"),
                    rotation=90, fontsize=7, va="top", ha="right", color=color,
                )
        axes.set_xlabel(curve["x_label"])
        axes.set_ylabel("I (counts / pixel)")
        axes.set_title(f"{curve['title']} — {self._page.view_model.state.analysis.path.name}", fontsize=9)
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png")
        return buffer.getvalue()


__all__ = ["AnalyzeAutomation"]
