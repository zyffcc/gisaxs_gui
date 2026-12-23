"""Geometry part of the Analyze view model: profiles, beam centre, fit side.

The beam centre of a frame is the instrument profile's (the calibrated one)
unless the user moves it for this session, or opts in to file-header
centres (Settings ▸ Analyze).  A session centre stays for every following
frame of the same detector shape until it is reset, saved into the profile,
or a geometry is saved or calibrated for that detector (the geometry saved
last is the one used); a frame of another shape (another detector) keeps
its own centre.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Optional

from src.gimap.shared.geometry.instrument_profile import OTHER_SCALE_SETUP
from src.gimap.shared.geometry.detector_response import DetectorResponse

from ..application import (
    DetectorGeometry,
    InstrumentProfile,
    SymmetryCenter,
    geometry_from_fitting_settings,
    refine_center_by_symmetry,
)
from ..application.absolute_scale import CalibrateStandard
from ..application.detector_response import effective_response
from src.gimap.shared.geometry.conventions import size_text
from src.gimap.shared.detector_io.module_gaps import SHAPES as LAYOUT_NAMES

SECTION = "analyze"
HEADER_CENTER_KEY = "use_header_beam_center"
FIT_SIDE_KEY = "fit_side"
BOTH = "both_abs"
FIT_SIDES = (BOTH, "mean", "negative", "positive")
"""How Fitting shows the horizontal cut: both halves on |qy| (two colours),
their average, or one half.  Fitting's own q view applies it."""
FRAME_SHOWN = object()
"""``set_beam_center(shape=…)`` default: the shape of the frame shown."""


def _spelt(name: str) -> str:
    """A detector name without case, spaces, hyphens or underscores (*Pilatus1M* and *PILATUS 1M* are one)."""
    return "".join(character for character in name.lower() if character.isalnum())


class GeometryModelMixin:
    """Needs ``state``, ``settings``, ``_read_setting``, ``_save_profile`` and ``_profiles``."""

    def set_sample_roll(self, value: Optional[float], measurement: Optional[dict] = None) -> None:
        self.state.sample_roll_deg = None if value is None else float(value)
        self.state.sample_roll_measurement = dict(measurement) if measurement else None

    def standard_calibrator(self) -> CalibrateStandard:
        """Freeze the detector set-up before the standard is read in a worker."""
        profile = self.absolute_scale_profile()
        state = self.state
        analysis = state.analysis
        if analysis is not None and analysis.geometry is not None:
            geometry, shape, mode = analysis.geometry, analysis.shape, analysis.kind
        else:
            geometry, shape, mode = profile.geometry, profile.detector_shape, state.mode
            if state.incidence_deg is not None:
                geometry = geometry.with_incidence(state.incidence_deg)
            if state.beam_center is not None and (state.beam_center_shape is None or state.beam_center_shape == shape):
                geometry = geometry.with_beam_center(*state.beam_center)
        return CalibrateStandard(self._frames, profile, geometry, shape, state.corrections, mode, state.giwaxs.bins)

    # -- beam centre -------------------------------------------------------------------

    @property
    def use_header_center(self) -> bool:
        """Settings ▸ Analyze: trust the beam centre in file headers (off by default)."""
        return bool(self._read_setting(SECTION, HEADER_CENTER_KEY, False))

    def set_beam_center(self, x: float, y: float, *, shape: Any = FRAME_SHOWN, by_run: bool = False) -> None:
        """Use this centre for this and every following frame of ``shape`` until reset or saved.

        ``shape``: ``(rows, columns)`` of the frames it holds for — by default the frame shown; ``None``:
        every frame (a centre from a settings file or project that does not say which detector it is for).
        """
        center = (float(x), float(y))
        if shape is FRAME_SHOWN:
            analysis = self.state.analysis
            shape = analysis.shape if analysis is not None else None
        self.state.center_shapes[center] = tuple(int(value) for value in shape) if shape is not None else None
        self.state.beam_center = center
        self.state.center_by_run = bool(by_run)

    def clear_beam_center(self) -> None:
        self.state.beam_center = None
        self.state.center_by_run = False

    def session_center_shape(self) -> Optional[tuple[int, int]]:
        """The frame shape the session centre applies to; ``None``: every frame (no centre, or one loaded
        without a shape). The same as ``state.beam_center_shape`` — for a settings record or a project."""
        return self.state.beam_center_shape

    def find_center_x(self, analysis=None, *, cancelled=None) -> SymmetryCenter:
        """Compute a snapshot's horizontal symmetry axis without changing the session."""
        analysis = self.state.analysis if analysis is None else analysis
        if analysis is None or analysis.geometry is None:
            raise ValueError("Open a frame with a geometry first.")
        return refine_center_by_symmetry(analysis, cancelled=cancelled)

    def refine_center_x(self, *, by_run: bool = False) -> SymmetryCenter:
        """GISAXS: move the centre column to the symmetry axis of the horizontal cut (session)."""
        analysis = self.state.analysis
        result = self.find_center_x(analysis)
        self.set_beam_center(result.x_px, analysis.geometry.beam_center_y_px, by_run=by_run)
        return result

    def center_state(self) -> dict[str, Any]:
        """What the beam-centre control shows: position, origin and the available actions."""
        analysis = self.state.analysis
        geometry = analysis.geometry if analysis is not None else None
        resolution = analysis.resolution if analysis is not None else None
        profile = resolution.profile if resolution is not None else None
        return {
            "center": (
                (geometry.beam_center_x_px, geometry.beam_center_y_px) if geometry else None
            ),
            "source": resolution.center_source if resolution is not None else None,
            "profile_name": profile.name if profile is not None else None,
            "profile_center": (
                (profile.geometry.beam_center_x_px, profile.geometry.beam_center_y_px)
                if profile is not None
                else None
            ),
            "header_center": resolution.header_center if resolution is not None else None,
            "overridden": self.state.beam_center is not None,
        }

    def save_center_to_profile(self) -> InstrumentProfile:
        """Store the centre in use in the instrument profile and end the session override."""
        analysis = self.state.analysis
        if analysis is None or analysis.geometry is None or analysis.resolution.profile is None:
            raise ValueError("Open a frame with an instrument profile first.")
        profile = analysis.resolution.profile
        geometry = analysis.geometry
        saved = self._save_profile(
            profile.name,
            profile.geometry.with_beam_center(geometry.beam_center_x_px, geometry.beam_center_y_px),
            detector_name=profile.detector_name,
            shape=profile.detector_shape,
            source=self._linked_source("beam centre set in Analyze"),
            dropped_tilt=profile.dropped_tilt,  # the detector is as tilted as before
        )
        self.clear_beam_center()
        return saved

    # -- fitting hand-over ------------------------------------------------------------

    _frame_halves: Optional[str] = None
    """The halves chosen for the file shown only (``set_fit_side(remember=False)``)."""

    @property
    def fit_side(self) -> str:
        side = self._frame_halves or self._read_setting(SECTION, FIT_SIDE_KEY, BOTH)
        return side if side in FIT_SIDES else BOTH

    def set_fit_side(self, side: str, *, remember: bool = True) -> None:
        """The halves of I(qy) shown and handed to Fitting. ``remember=False``: for the file shown only — what
        the automatic analysis chooses for one sample (a half in the shadow) is not the stored choice of the
        next sample and the next session; it ends with another file or Clear (``forget_frame_halves``)."""
        if side not in FIT_SIDES:
            return
        if not remember:
            self._frame_halves = side
            return
        self._frame_halves = None
        if self.settings is None:
            return
        self.settings.set(SECTION, FIT_SIDE_KEY, side)
        self.settings.save()

    def forget_frame_halves(self) -> None:
        self._frame_halves = None

    # -- profiles ----------------------------------------------------------------------

    def poni_profile(self, name):
        """The chosen file-backed profile, including ones from older settings."""
        profile = self._profiles.find(name) if name and self._profiles else None
        return profile if profile and profile.from_poni_file else None

    def set_profile(self, name: Optional[str]) -> None:
        if (name or None) != self.state.profile_name:
            self.state.forced_shapes = ()  # “Use Anyway” applied to the previous profile
            norm = self.state.corrections.normalisation
            if name and norm.standard_calibration and name != norm.standard_calibration["instrument_profile"]:
                self.set_normalisation(replace(norm, absolute_factor=None, standard_calibration=None))
        self.state.frame_profile = None
        self.state.profile_name = name or None

    def absolute_scale_profile(self) -> InstrumentProfile:
        """The selected or resolved set-up, including a geometry read beside the frame."""
        analysis = self.state.analysis
        resolved = analysis.resolution.profile if analysis is not None else None
        missing = "Choose an instrument profile or open a frame with geometry first."
        if self._profiles is None:
            raise ValueError(missing)
        if self.state.profile_name:
            chosen = self._profiles.find(self.state.profile_name)
            if chosen is None or (analysis and (not resolved or resolved.name != chosen.name
                                                or resolved.geometry != chosen.geometry)):
                raise ValueError(missing)
            return chosen
        if resolved is None:
            raise ValueError(missing)
        stored = self._profiles.find(resolved.name)
        if stored is None:
            return resolved
        if stored.geometry == resolved.geometry and stored.source == resolved.source:
            return stored
        if analysis.resolution.how != "file":
            raise ValueError(missing)
        # Distinct sibling .poni files may have the same basename. Save the new geometry under a free name.
        base = f"{resolved.name} ({analysis.path.parent})"
        name = base
        number = 2
        while self._profiles.find(name) is not None:
            name = f"{base} {number}"
            number += 1
        return replace(resolved, name=name)

    def apply_standard_calibration(self, profile, record, thickness_mm, *, save):
        """Save the fitted record before changing the session. Sample exposure, monitor and T stay sample-specific."""
        current = self.absolute_scale_profile()
        if current != profile:
            raise ValueError(OTHER_SCALE_SETUP)
        analysis = self.state.analysis
        geometry = analysis.geometry if analysis is not None else profile.geometry
        shape = analysis.shape if analysis is not None else profile.detector_shape
        profile.check_scale_setup(record, geometry, shape)
        norm = replace(self.state.corrections.normalisation, thickness_mm=thickness_mm,
                       absolute_factor=record["factor"], standard_calibration=record)
        if save:
            self._profiles.save(replace(profile, standard_calibration=record))
            if analysis is not None and analysis.resolution.how == "file":
                self.set_profile(profile.name)  # the sibling geometry is now a named, saved instrument
        self.set_normalisation(norm)

    def profile_names(self, *, automatic_only: bool = False) -> list[str]:
        if self._profiles is None:
            return []
        return [profile.name for profile in self._profiles.load_all() if not automatic_only or not profile.manual_only]

    def detector_response(self) -> DetectorResponse:
        profile = None
        if self.state.profile_name and self._profiles is not None:
            profile = self._profiles.find(self.state.profile_name)
            if self.state.analysis and self.state.analysis.resolution.refused_profile == self.state.profile_name:
                profile = None
        elif self.state.analysis is not None:
            profile = self.state.analysis.resolution.profile
            if profile and self._profiles and self.state.analysis.resolution.how != "file":
                profile = self._profiles.find(profile.name)
        return effective_response(self.state.corrections, profile)

    def save_detector_response(self):
        profile = self.absolute_scale_profile()
        if self._profiles.find(profile.name) != profile:
            raise ValueError("Save the instrument profile before saving detector settings.")
        response = self.detector_response()
        if response.error_model == "sigma" and not response.sigma_path:
            raise ValueError("Choose a sigma frame for the supplied error model.")
        self._profiles.save(replace(profile, detector_response=response))
        self.state.corrections = replace(self.state.corrections, use_profile_response=True, **asdict(DetectorResponse()))

    def profile_change(self, name: str, geometry: DetectorGeometry) -> str:
        """What saving ``geometry`` as the saved profile ``name`` would change of it (distance, beam centre,
        wavelength: “distance 811.8 → 810.4 mm”), or ``""`` (no such profile, or nothing beyond rounding)."""
        existing = self._profiles.find(name) if name and self._profiles is not None else None
        if existing is None:
            return ""
        old, parts = existing.geometry, []
        if abs(old.distance_m - geometry.distance_m) > 1e-4 * old.distance_m:
            parts.append(f"distance {old.distance_m * 1e3:.1f} → {geometry.distance_m * 1e3:.1f} mm")
        if max(abs(old.beam_center_x_px - geometry.beam_center_x_px),
               abs(old.beam_center_y_px - geometry.beam_center_y_px)) > 0.5:
            parts.append(f"beam centre ({old.beam_center_x_px:.1f}, {old.beam_center_y_px:.1f}) → "
                         f"({geometry.beam_center_x_px:.1f}, {geometry.beam_center_y_px:.1f}) px")
        if abs(old.wavelength_angstrom - geometry.wavelength_angstrom) > 1e-5 * old.wavelength_angstrom:
            parts.append(f"λ {old.wavelength_angstrom:.5g} → {geometry.wavelength_angstrom:.5g} Å")
        return ", ".join(parts)

    def suggested_profile_name(self, detector: Optional[str] = None, file=None) -> str:
        """``<detector> <width×height>``, and `` · <file name>`` for a geometry read from a file (a .poni, a calibration
        or an image of a standard), so profiles from different files are told apart and none replaces another. The
        detector: the frame's own name as its header gives it, else ``detector`` (a .poni's ``Detector:``, unless
        pyFAI's generic one), else ``Detector``; without a header name a Pilatus frame of a known module layout takes
        the data-sheet name (*Pilatus 1M*, as Geometry Calibration names it) when the .poni spells that detector
        otherwise (*Pilatus1M*) or names none."""
        analysis = self.state.analysis
        if analysis is None:
            return "Detector"
        given = " ".join(str(detector or "").split())
        header = " ".join(str(analysis.detector_name or "").split())
        name = header or (given if given != "Detector" else "")
        shape = tuple(int(value) for value in analysis.shape[:2])
        layout = LAYOUT_NAMES.get(shape) or LAYOUT_NAMES.get(shape[::-1])
        if not header and layout and (not name or _spelt(name) == _spelt(layout)):
            name = layout
        base = f"{name or 'Detector'} {size_text(analysis.shape)}"
        return f"{base} · {Path(str(file)).name}" if file else base

    def fitting_geometry(self) -> Optional[DetectorGeometry]:
        """The former Cut & Fitting geometry in the canonical frame of this frame, if stored."""
        analysis = self.state.analysis
        if analysis is None:
            return None
        return geometry_from_fitting_settings(self._read_setting, analysis.shape[0])

    def remember_saved_profile(self, name: str) -> None:
        """``name`` was saved in this session (Save Profile, or Apply in the Calibration window): when it is matched
        to a frame, it is not "picked from the saved profiles by detector" to check."""
        self.state.profiles_saved = tuple(dict.fromkeys((*self.state.profiles_saved, str(name))))

    def save_profile(self, name: str, geometry: DetectorGeometry, *, source: str, dropped_tilt=None,
                     sample_roll_measurement=None, poni_reference=None) -> InstrumentProfile:
        """Save ``geometry`` as the profile of the frame shown. The geometry just saved is then the one used:
        a beam centre set earlier in this session for frames of this shape (dragged, typed, or refined by an
        automatic analysis) is forgotten, or it would silently replace the centre saved here. A session
        centre set on another detector (another frame shape) stays: it is not used for this frame. ``dropped_tilt``:
        the tilt of the ``.poni`` the geometry was read from (``shared/geometry/detector_tilt.DetectorTilt``)."""
        analysis = self.state.analysis
        preserve_response = (self.state.corrections.use_profile_response and self._profiles is not None
                             and self._profiles.find(name) is not None)
        profile = self._save_profile(
            name,
            geometry,
            detector_name=analysis.detector_name if analysis else None,
            shape=analysis.shape if analysis else None,
            source=self._linked_source(source),
            dropped_tilt=dropped_tilt,
            detector_response=None if preserve_response else self.detector_response(),
            sample_roll_measurement=sample_roll_measurement, poni_reference=poni_reference,
            confirmed_folder=Path(analysis.path).parent if analysis is not None and poni_reference else None,
        )
        self.state.frame_profile = None
        self.state.profile_name = None  # let the new profile match automatically
        self.remember_saved_profile(profile.name)
        held = self.state.beam_center_shape
        if held is None or analysis is None or tuple(held) == tuple(int(value) for value in analysis.shape):
            self.clear_beam_center()
        return profile

    def _linked_source(self, source: str) -> str:
        """``source`` of a profile saved now; when the frame shown takes its geometry from the ``.poni`` beside it,
        that file is named too, so the profile saved here wins over the file next time (``ResolveGeometry``)."""
        analysis = self.state.analysis
        resolution = analysis.resolution if analysis is not None else None
        if resolution is not None and resolution.how == "file" and resolution.profile is not None:
            named = resolution.profile.source.split(": ", 1)[-1]
            return source if named in source else f"{source} · from {resolution.profile.source}"
        return source

    def confirm_profile_folder(self, name: str, folder) -> Optional[InstrumentProfile]:
        """The calibration ``name`` is confirmed for the frames of ``folder`` too (saved with the profile, so it is
        matched there without asking from now on). ``None``: there is no such profile."""
        profile = self._profiles.find(name) if name and self._profiles is not None else None
        if profile is None:
            return None
        profile = profile.with_folder(folder)
        self._profiles.save(profile)
        return profile

    def delete_profile(self, name: str) -> bool:
        if self._profiles is None or not self._profiles.delete(name):
            return False
        if self.state.profile_name == name:
            self.state.profile_name = None
        return True


__all__ = ["BOTH", "FIT_SIDES", "FIT_SIDE_KEY", "GeometryModelMixin", "HEADER_CENTER_KEY", "SECTION"]
