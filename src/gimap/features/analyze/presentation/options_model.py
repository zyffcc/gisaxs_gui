"""Reduction options of the Analyze view model: corrections and GIWAXS cuts.

These live for the session (they are not written to the settings): a
background frame or a custom sector belongs to one set of measurements.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Optional

from ..application import (
    MAX_GAP_GUARD_PX,
    X_AXIS_Q,
    X_AXIS_TWO_THETA,
    Corrections,
    CutRegion,
    MaskEdit,
    Normalisation,
    PlaceRegions,
    QBox,
    Sector,
    SeriesCorrection,
)
from ..domain.corrections import CRITICAL_ENTERED
from .geometry_model import SECTION

GAP_GUARD_KEY = "gap_guard_px"
BAD_PIXELS_KEY = "bad_pixels"
DEFAULT_GAP_GUARD_PX = 3
"""Pixels next to gaps and bad pixels ignored by default (as the former Cut & Fitting page did)."""


class OptionsModelMixin:
    """Needs ``state`` (``corrections``, ``giwaxs``), ``settings`` and ``_read_setting``."""

    # -- corrections -------------------------------------------------------------------

    def set_background(self, path: Optional[str | Path], *, frame: int = 0, scale: float = 1.0,
                       auto: bool = False, transmission: Optional[float] = None) -> None:
        """Subtract ``scale ×`` this frame from every analysed frame (``None`` stops); with ``auto`` the scale is
        each frame's dose ratio to the background where the headers give it. ``transmission``: the background
        measurement's T_B (a frame in transmission), ``None`` when not known."""
        self.state.corrections = replace(
            self.state.corrections,
            background_path=str(path) if path else None,
            background_frame=max(0, int(frame)),
            background_scale=float(scale),
            background_scale_auto=bool(auto) and bool(path),
            background_transmission=float(transmission) if transmission is not None and path else None,
        )

    def set_dark(self, path: Optional[str | Path], *, frame: int = 0, scale: float = 1.0) -> None:
        """Subtract ``scale ×`` this dark frame from every analysed frame, before the background (``None`` stops)."""
        self.state.corrections = replace(
            self.state.corrections, dark_path=str(path) if path else None, dark_frame=max(0, int(frame)),
            dark_scale=float(scale),
        )

    def set_normalisation(self, normalisation: Normalisation) -> None:
        """Multiply every analysed frame by A_abs / (t_exp · M · T · d)."""
        self.state.corrections = replace(self.state.corrections, normalisation=normalisation)

    @property
    def log_monitor(self):
        """The monitor of the run's log matched to the frames (``series_monitor.MonitorTable``; ``None``: none). It
        divides the frames while the normalisation's monitor is ``log``."""
        return getattr(self, "_log_monitor", None)

    def set_log_monitor(self, table) -> None:
        """Divide every frame by its value of ``table`` over the median (``None``: the monitor of the log off)."""
        norm = self.state.corrections.normalisation
        self._log_monitor = table
        if table is not None:
            norm = replace(norm, monitor="log", monitor_key=None, monitor_value=None, monitor_log=table.name,
                           monitor_median=table.median, monitor_log_record=dict(table.record))
        elif norm.monitor == "log":
            norm = replace(norm, monitor="off", monitor_log=None, monitor_median=None, monitor_log_record=None)
        self.set_normalisation(norm)

    def set_lorentz(self, on: bool) -> None:
        """GIWAXS: divide by the Lorentz factor of a fibre texture."""
        self.state.corrections = replace(self.state.corrections, lorentz=bool(on))

    def set_orientation_options(self, band_px: float, minimum_exit: Optional[float], polarize: bool,
                                radial_sampling: Optional[bool] = None) -> None:
        """``radial_sampling``: ``None`` keeps it."""
        sampling = self.state.corrections.orientation_radial_sampling if radial_sampling is None else radial_sampling
        self.state.corrections = replace(self.state.corrections, lorentz_band_px=float(band_px),
                                         orientation_min_exit_deg=minimum_exit, orientation_polarization=polarize,
                                         orientation_radial_sampling=bool(sampling))

    def set_flat_field(self, path: Optional[str | Path]) -> None:
        """Divide every analysed frame by this flat field (``None`` stops)."""
        self.state.corrections = replace(self.state.corrections, flat_field_path=str(path) if path else None)

    def check_flat_field(self, path: str | Path):
        """What the flat field of ``path`` is (``FlatFieldUse``: mean, pixels it leaves out); ``ValueError`` (the
        application's sentence) or ``OSError`` when it cannot be read or is not of the size of the frame shown."""
        analysis = self.state.analysis
        settings = self.state.corrections
        response = self.detector_response()
        settings = replace(settings, counts_per_adu=response.counts_per_adu, offset_adu=response.offset_adu)
        return self._analyze_frame.check_flat_field_file(
            path, analysis.shape if analysis is not None else None, corrections=settings)

    def set_reference_options(self, *, background_dark_scale, background_already_dark_subtracted,
                              flat_already_dark_subtracted, flat_field_floor):
        self.state.corrections = replace(
            self.state.corrections, background_dark_scale=background_dark_scale,
            background_already_dark_subtracted=background_already_dark_subtracted,
            flat_already_dark_subtracted=flat_already_dark_subtracted, flat_field_floor=flat_field_floor,
        )

    def set_detector_response(self, *, use_profile, gain=1.0, offset=0.0, model="auto", sigma_path=None):
        self.state.corrections = replace(
            self.state.corrections, use_profile_response=use_profile, counts_per_adu=gain,
            offset_adu=offset, error_model=model, sigma_path=sigma_path if model == "sigma" else None,
        )

    def set_curve_errors(self, pooled_scatter, poisson_variance):
        self.state.corrections = replace(
            self.state.corrections, pooled_scatter=pooled_scatter, poisson_variance=poisson_variance)

    def set_valid_range(self, minimum: Optional[float], maximum: Optional[float]) -> None:
        if minimum is not None and maximum is not None and minimum > maximum:
            minimum, maximum = maximum, minimum
        self.state.corrections = replace(
            self.state.corrections,
            minimum=None if minimum is None else float(minimum),
            maximum=None if maximum is None else float(maximum),
        )

    def reset_corrections(self) -> None:
        """No background, range or normalisation; the gap guard, bad pixels, masks, dark frame, flat field and mirror
        filling stay (the set-up's: they belong to the detector)."""
        current = self.state.corrections
        self.state.corrections = Corrections(
            gap_guard_px=current.gap_guard_px, bad_pixels=current.bad_pixels, mask_shapes=current.mask_shapes,
            mask_path=current.mask_path, mirror_fill=current.mirror_fill, flat_field_path=current.flat_field_path,
            dark_path=current.dark_path, dark_frame=current.dark_frame, dark_scale=current.dark_scale,
            flat_field_floor=current.flat_field_floor, flat_already_dark_subtracted=current.flat_already_dark_subtracted,
            counts_per_adu=current.counts_per_adu, offset_adu=current.offset_adu, error_model=current.error_model,
            sigma_path=current.sigma_path, use_profile_response=current.use_profile_response,
            pooled_scatter=current.pooled_scatter, poisson_variance=current.poisson_variance,
        )

    # -- masks and mirror filling ---------------------------------------------------------

    def set_mask_shapes(self, shapes) -> None:
        self.state.corrections = replace(self.state.corrections, mask_shapes=tuple(shapes))

    def add_mask_shape(self, shape: MaskEdit) -> None:
        self.set_mask_shapes((*self.state.corrections.mask_shapes, shape))

    def preview_user_mask(self, analysis, corrections):
        return self._analyze_frame.preview_mask(analysis, corrections)

    def find_beam_stop(self, analysis, corrections, threshold=None):
        """``(threshold used, BeamStop)``: the beam stop's shadow in the displayed frame (``threshold`` ``None``: the
        suggested one)."""
        return self._analyze_frame.find_beam_stop(analysis, corrections, threshold)

    def find_edge_shadow(self, analysis, corrections):
        """``EdgeShadow``: a large dark region at the detector's edge away from the beam, not masked (transmission)."""
        return self._analyze_frame.find_edge_shadow(analysis, corrections)

    def set_mask_path(self, path: Optional[str | Path]) -> None:
        self.state.corrections = replace(self.state.corrections, mask_path=str(path) if path else None)

    def check_mask_image(self, path: str | Path) -> None:
        """Raise ``ValueError`` (the application's sentence) when the mask image cannot be read or is not of the
        size of the frame shown. Without a frame nothing is checked: the first analysis says it."""
        analysis = self.state.analysis
        if analysis is not None:
            self._analyze_frame.check_mask_file(path, analysis.shape)

    def set_mirror_fill(self, enabled: bool) -> None:
        self.state.corrections = replace(self.state.corrections, mirror_fill=bool(enabled))

    # -- cut regions ------------------------------------------------------------------------

    def set_regions(self, regions) -> None:
        self.state.giwaxs = replace(self.state.giwaxs, regions=tuple(regions))

    def add_region(self, region: CutRegion) -> int:
        """Append a region; returns its index."""
        self.set_regions((*self.state.giwaxs.regions, region))
        return len(self.state.giwaxs.regions) - 1

    def update_region(self, index: int, region: CutRegion) -> None:
        regions = list(self.state.giwaxs.regions)
        regions[int(index)] = region
        self.set_regions(regions)

    def remove_region(self, index: int) -> None:
        regions = list(self.state.giwaxs.regions)
        del regions[int(index)]
        self.set_regions(regions)

    # Placing regions by hand (thread-safe: they read the frame and the cached q maps only).

    def region_at_pixel(self, analysis, x: float, y: float) -> tuple[float, float]:
        return PlaceRegions(self._analyze_frame).at_pixel(analysis, x, y)

    def pick_region(self, analysis, kind: str, q: float, chi: float, *, name: str, chi_band=None):
        return PlaceRegions(self._analyze_frame).pick(analysis, kind, q, chi, name=name, chi_band=chi_band)

    def snap_region(self, analysis, region: CutRegion):
        return PlaceRegions(self._analyze_frame).snap(analysis, region)

    def stored_bad_pixels(self) -> bool:
        """Settings ▸ ``analyze.bad_pixels`` (on unless turned off)."""
        value = self._read_setting(SECTION, BAD_PIXELS_KEY, True)
        return str(value).strip().lower() not in ("false", "0", "no", "off")

    def set_critical_angle(self, critical_angle_deg: Optional[float], source: str = CRITICAL_ENTERED) -> None:
        """The film's critical angle for the refraction of q_z (``None``: kinematic q_z), and where it came from."""
        self.state.corrections = replace(
            self.state.corrections,
            critical_angle_deg=None if not critical_angle_deg else float(critical_angle_deg),
            critical_angle_source=source if critical_angle_deg else None,
        )

    def set_intensity_corrections(
        self, *, solid_angle: bool, polarization: Optional[float], film_thickness_nm: Optional[float],
        attenuation_length_um: Optional[float], film_delta=None, film_beta=None, film_cif_path=None,
    ) -> None:
        """GIWAXS intensity corrections (``None``: that one off)."""
        self.state.corrections = replace(
            self.state.corrections, solid_angle=bool(solid_angle),
            polarization=None if polarization is None else float(polarization),
            film_thickness_nm=None if film_thickness_nm is None else float(film_thickness_nm),
            attenuation_length_um=None if attenuation_length_um is None else float(attenuation_length_um),
            film_delta=film_delta, film_beta=film_beta, film_cif_path=film_cif_path,
        )

    def set_bad_pixels(self, enabled: bool) -> None:
        """Leave out isolated hot and dead pixels found in each frame (remembered)."""
        self.state.corrections = replace(self.state.corrections, bad_pixels=bool(enabled))
        if self.settings is not None:
            self.settings.set(SECTION, BAD_PIXELS_KEY, bool(enabled))
            self.settings.save()

    def stored_gap_guard(self) -> int:
        """Settings ▸ ``analyze.gap_guard_px`` (remembered, unlike the other corrections)."""
        try:
            value = int(self._read_setting(SECTION, GAP_GUARD_KEY, DEFAULT_GAP_GUARD_PX))
        except (TypeError, ValueError):
            value = DEFAULT_GAP_GUARD_PX
        return max(0, min(MAX_GAP_GUARD_PX, value))

    def set_gap_guard(self, pixels: int) -> None:
        """Ignore pixels within ``pixels`` of a detector gap or bad pixel (0: off)."""
        pixels = max(0, min(MAX_GAP_GUARD_PX, int(pixels)))
        self.state.corrections = replace(self.state.corrections, gap_guard_px=pixels)
        if self.settings is not None:
            self.settings.set(SECTION, GAP_GUARD_KEY, pixels)
            self.settings.save()

    # -- GIWAXS cuts -------------------------------------------------------------------

    def set_sector_widths(self, in_plane_deg: float, out_of_plane_deg: float) -> None:
        self.state.giwaxs = replace(
            self.state.giwaxs,
            in_plane_half_width_deg=max(0.5, min(45.0, float(in_plane_deg))),
            out_of_plane_half_width_deg=max(0.5, min(45.0, float(out_of_plane_deg))),
        )

    def set_radial_bins(self, bins: Optional[int]) -> None:
        self.state.giwaxs = replace(self.state.giwaxs, bins=int(bins) if bins else None)

    def set_x_axis(self, axis: str) -> None:
        axis = axis if axis in (X_AXIS_Q, X_AXIS_TWO_THETA) else X_AXIS_Q
        self.state.giwaxs = replace(self.state.giwaxs, x_axis=axis)

    def set_sector(
        self,
        chi: Optional[tuple[float, float]],
        q_range: Optional[tuple[Optional[float], Optional[float]]] = None,
    ) -> None:
        """A custom χ sector (degrees) with an optional q range; ``None`` removes it."""
        if chi is None:
            self.state.giwaxs = replace(self.state.giwaxs, sector=None)
            return
        low, high = sorted(float(value) for value in chi)
        q_min, q_max = q_range if q_range is not None else (None, None)
        self.state.giwaxs = replace(
            self.state.giwaxs, sector=Sector(low, high, q_min, q_max)
        )

    def set_box(
        self, q_parallel: Optional[tuple[float, float]], qz: Optional[tuple[float, float]] = None
    ) -> None:
        """A q∥–qz rectangle for I(qz) and I(q∥) box profiles; ``None`` removes it."""
        if q_parallel is None or qz is None:
            self.state.giwaxs = replace(self.state.giwaxs, box=None)
            return
        self.state.giwaxs = replace(
            self.state.giwaxs,
            box=QBox(tuple(sorted(map(float, q_parallel))), tuple(sorted(map(float, qz)))),
        )

    # -- in-situ series ---------------------------------------------------------------

    @property
    def series_options(self) -> SeriesCorrection:
        """The series corrections chosen last time (settings ``analyze.series``)."""
        stored = self._read_setting(SECTION, "series", None)
        if not isinstance(stored, dict):
            return SeriesCorrection()
        fields = SeriesCorrection.__dataclass_fields__
        try:
            return SeriesCorrection(**{key: value for key, value in stored.items() if key in fields})
        except (TypeError, ValueError):
            return SeriesCorrection()

    def remember_series_options(self, series: SeriesCorrection) -> None:
        if self.settings is None:
            return
        self.settings.set(SECTION, "series", dict(series.__dict__))
        self.settings.save()


__all__ = ["DEFAULT_GAP_GUARD_PX", "GAP_GUARD_KEY", "OptionsModelMixin"]
