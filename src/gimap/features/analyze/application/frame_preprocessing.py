"""What happens to a loaded frame before any cut: validity, masks, corrections, mirror filling.

Order: the detector's own invalid pixels → hot and dead pixels found in the frame → masks drawn
by the person → dark frame → background → flat field (its pixels that do not respond left out before the gap guard, the
division after the range, so the range applies to the values as measured) → gap guard → valid intensity range →
(GIWAXS, when asked) pixels without data filled from the mirror side (from values already divided by the flat
field) → (GIWAXS, when asked, once the geometry is known) the intensity corrections: solid angle, polarisation,
film absorption, Lorentz factor (``_correct_intensity``) → the normalisation, one constant (``_normalise``). Hot,
dead and drawn-mask pixels are part of the frame's validity; the rest are corrections, so the raw frame is kept for
re-analysis with other settings.
For a rotated detector the two mirrored rays can subtend different solid angles. When angle corrections are
enabled, interpolate the corrected donor intensities and keep targets with an undefined correction masked.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from src.gimap.shared.detector_io.mask_files import read_mask_image
from src.gimap.shared.detector_io.output_values import floating as _floating_dtype
from src.gimap.shared.geometry import DetectorGeometry, lab_rays
from src.gimap.shared.geometry.q_mapping import transmission_q
from src.gimap.shared.reproduction import file_reference

from ..domain import (
    GISAXS,
    GIWAXS,
    TRANSMISSION,
    Corrections,
    apply_flat_field,
    intensity_factor,
    apply_valid_range,
    find_bad_pixels,
    guard_invalid,
    has_intensity_corrections,
    mirror_fill,
    normalisation_use,
    rasterize,
    subtract_background,
)
from ..domain.background_scale import background_ratio, background_scale
from ..domain.crystal.film_optics import film_optics
from ..domain.normalisation import BAD_VALUE, NORMALISATION_TEMPLATES  # noqa: F401 - the page translates them
from ..domain.normalisation import header_values
from ..domain.beam_stop import OFF_DETECTOR, BeamStop, beam_stop, seeds_and_region, suggested_threshold
from ..domain.edge_shadow import EdgeShadow, edge_shadow, shadow_seeds_valid
from ..domain.mask_edits import MaskShape
from ..domain.mask_bitmap import read_bitmap
from ..domain.mask_raster import evaluate_mask
from ..domain.reference_variance import reference_variance
from .flat_field import FlatFieldMixin
from .indexing import phase_from_cif
from .reduction_inputs import image_stamp
from .reference_frames import dark_scale, detector_counts


def floating(metadata: Optional[Mapping[str, Any]]) -> bool:
    """A floating-point frame (dark- or background-subtracted): negative values are data, not gap codes.
    The one rule of ``shared/detector_io/output_values.floating`` (a big-endian ``>f4`` is float too)."""
    return _floating_dtype((metadata or {}).get("stored_dtype", ""))


def photon_counts(metadata: Optional[Mapping[str, Any]], corrections: Corrections, *, mirror_filled: bool) -> bool:
    """Whether to propagate counting variance, including all selected corrections."""
    return effective_error_model(metadata, corrections, mirror_filled=mirror_filled) == "poisson"


def effective_error_model(metadata, corrections, *, mirror_filled: bool) -> str:
    """Mirrored pixels repeat measured photons. Otherwise the user can override the storage heuristic."""
    if mirror_filled:
        return "scatter"
    if corrections.error_model != "auto":
        return corrections.error_model
    if floating(metadata) or corrections.background_path or corrections.dark_path:
        return "scatter"
    return "poisson"


SIGMA_OF_OTHER = ("The σ frame {sigma} was written for {other}, not for {frame}. Choose the σ frame of this frame, "
                  "or another Error model (Detector and curve errors).")
SIGMA_OF_CHANGED = ("The σ frame {sigma} was written for other pixels of {frame}: the frame was changed or replaced. "
                    "Choose another Error model (Detector and curve errors).")


def frame_owner(common: Mapping[str, Any]) -> Optional[dict]:
    """The frame analysed, as a σ frame GIMaP wrote names its frame: its file name and, of a combined frame, the
    SHA-256 of its pixels (``None``: no file)."""
    if not common.get("path"):
        return None
    combined = (common.get("metadata") or {}).get("combined_positions") or {}
    return {"name": Path(common["path"]).name, "sha256": combined.get("pixels_sha256")}


def own_sigma(corrections: Corrections, common: Mapping[str, Any], *, mirrored: bool = False) -> Corrections:
    """A frame combined from detector positions (Combine Detector Positions…) has the σ of its counts beside it: in
    Automatic mode it is used, unless a dark or background frame is subtracted (their noise is not in it), or the frame
    is summed with others or ``mirrored`` (filled from the mirror side, which repeats measured pixels)."""
    combined = (common.get("metadata") or {}).get("combined_positions") or {}
    name, path = combined.get("sigma"), common.get("path")
    if (corrections.error_model != "auto" or not name or not path or common.get("summed_frames")
            or corrections.dark_path or corrections.background_path or mirrored):
        return corrections
    sigma = Path(path).parent / name
    return replace(corrections, error_model="sigma", sigma_path=str(sigma)) if sigma.is_file() else corrections


NO_GEOMETRY = "Set the beam centre first (Geometry step), or draw the beam stop with Polygon."
NO_CONTRAST = ("Near the beam centre no area is much darker than the rest: enter a threshold, or draw the beam stop "
               "with Polygon.")

class FrameSum:
    """Frames summed one after the other, as ``domain.sum_frames`` sums a list of them: a pixel is valid only
    where every frame is, an invalid pixel adds nothing, and the sum is NaN where it is not valid. Only the
    running total is kept, so a sum of many frames needs the memory of one."""

    def __init__(self) -> None:
        self._total: Optional[np.ndarray] = None
        self._valid: Optional[np.ndarray] = None

    def add(self, data: np.ndarray, valid: np.ndarray, *, counts=False) -> None:
        data, valid = np.asarray(data), np.asarray(valid, dtype=bool)
        if self._total is None:
            self._total, self._valid = np.where(valid, data, 0.0).astype(np.float64), valid.copy()
            return
        if data.shape != self._total.shape:
            raise ValueError(
                f"Cannot sum a {data.shape[0]}×{data.shape[1]} frame with "
                f"{self._total.shape[0]}×{self._total.shape[1]} frames."
            )
        self._valid &= valid
        # Test before adding. 2**53 + 1 already rounds back to 2**53 in float64.
        if counts and data.size and (np.max(self._total) >= 2**52 or np.max(data, where=valid, initial=0) >= 2**52):
            room = 2**53 - self._total
            if np.any(self._valid & (data > room)):
                raise ValueError("The sum exceeds the exact integer range (2^53). Sum fewer frames.")
        self._total += np.where(valid, data, 0.0)

    def result(self) -> tuple[np.ndarray, np.ndarray]:
        if self._total is None:
            raise ValueError("No frames to sum.")
        # Do not lose an odd count when a sum crosses the consecutive-integer range of float32.
        large = np.any(self._total > 2**24) or np.any(self._total < -(2**24))
        summed = self._total.copy() if large else self._total.astype(np.float32)
        summed[~self._valid] = np.nan
        return summed, self._valid


class FramePreprocessingMixin(FlatFieldMixin):
    """Needs ``frames`` (a ``FrameSource``); call ``_init_preprocessing()`` in ``__init__``."""

    def _init_preprocessing(self) -> None:
        self._init_flat_field()
        self._bad_cache: Optional[tuple] = None
        self._mask_cache: Optional[tuple] = None
        self._file_mask_cache: Optional[tuple] = None
        self._intensity_key: Optional[tuple] = None
        self._intensity: Optional[np.ndarray] = None

    def _bad_pixels(self, data: np.ndarray, valid: np.ndarray, metadata: Mapping[str, Any]):
        """Hot and dead pixels of the raw frame (kept while the same frame is re-analysed)."""
        cache = self._bad_cache  # one tuple: analyses run on several threads
        if cache is None or cache[0] is not data or cache[1] is not valid:
            cache = (data, valid, find_bad_pixels(data, valid, counts=not floating(metadata)))
            self._bad_cache = cache
        return cache[2]

    def _drawn_mask(self, shapes: tuple, frame_shape: tuple[int, int], geometry=None) -> np.ndarray:
        cache = self._mask_cache
        key = (tuple(shapes), tuple(frame_shape), geometry)
        if cache is None or cache[0] != key:
            cache = (key, rasterize(shapes, frame_shape, geometry))
            self._mask_cache = cache
        return cache[1]

    def _user_mask(self, raw_data, detector_valid, corrections, geometry):
        edits = corrections.mask_shapes
        shape = raw_data.shape
        base = self._file_mask(corrections.mask_path, shape) if corrections.mask_path else None
        if not edits:
            return base
        if base is None and all(isinstance(edit, MaskShape) for edit in edits):
            used_geometry = geometry if any(edit.kind == "q_annulus" for edit in edits) else None
            return self._drawn_mask(edits, shape, used_geometry)
        return evaluate_mask(edits, raw_data, detector_valid, geometry=geometry, initial=base,
                             read_image=self._file_mask)

    def _mask_frame(self, analysis, corrections: Corrections) -> tuple[np.ndarray, np.ndarray]:
        """The displayed raw frame and its valid pixels as the mask rules see them (bad pixels left out)."""
        raw = analysis.raw_data if analysis.raw_data is not None else analysis.data
        valid = analysis.raw_valid if analysis.raw_valid is not None else analysis.valid
        if corrections.bad_pixels:
            valid = valid & ~self._bad_pixels(raw, valid, analysis.metadata).mask
        return raw, valid

    def preview_mask(self, analysis, corrections: Corrections) -> np.ndarray:
        """User mask for the displayed raw frame and candidate edits, using the reduction's evaluator."""
        raw, valid = self._mask_frame(analysis, corrections)
        drawn = self._user_mask(raw, valid, corrections, analysis.geometry)
        return np.zeros(raw.shape, dtype=bool) if drawn is None else drawn

    def find_beam_stop(self, analysis, corrections: Corrections,
                       threshold: Optional[float] = None) -> tuple[Optional[float], BeamStop]:
        """The beam stop's shadow in the displayed raw frame at ``threshold`` (the frame's units; ``None``: the
        suggested one), and the threshold used. At grazing incidence only above the sample horizon."""
        if analysis.geometry is None:
            return None, BeamStop(reason=NO_GEOMETRY)
        raw, valid = self._mask_frame(analysis, corrections)
        grazing = analysis.kind in (GISAXS, GIWAXS)
        seeds, region = seeds_and_region(analysis.geometry, grazing, raw.shape)
        if not seeds:
            return None, BeamStop(reason=OFF_DETECTOR)
        if threshold is None:
            threshold = suggested_threshold(raw, valid, seeds, allowed=region)
            if threshold is None:
                return None, BeamStop(reason=NO_CONTRAST)
        return float(threshold), beam_stop(raw, valid, seeds, threshold, allowed=region)

    def find_edge_shadow(self, analysis, corrections: Corrections) -> EdgeShadow:
        """A large dark region away from the beam at the detector's edge (a flight tube's or window's shadow) among
        the pixels of the displayed raw frame that no mask leaves out; transmission frames only."""
        if analysis.geometry is None or analysis.kind != TRANSMISSION:
            return EdgeShadow()
        raw, valid = self._mask_frame(analysis, corrections)
        masked = self._user_mask(raw, valid, corrections, analysis.geometry)
        geometry = analysis.geometry
        shadow = edge_shadow(raw, shadow_seeds_valid(valid, masked), float(geometry.beam_center_x_px),
                             float(geometry.beam_center_y_px))
        if not shadow.polygons:
            return shadow
        x, y = shadow.inner_point
        along, right, up = lab_rays(geometry, (x - geometry.beam_center_x_px) * geometry.pixel_size_x_m,
                                    (geometry.beam_center_y_px - y) * geometry.pixel_size_y_m)
        q = float(transmission_q(along, right, up, geometry.wavevector_inv_angstrom)[0])
        return replace(shadow, inner_q=q if np.isfinite(q) else None)

    def _file_mask(self, path: str, frame_shape: tuple[int, int], *, kept: bool = True) -> np.ndarray:
        """Non-zero pixels of a mask image, read once per file version. ``kept``: the mask is in use (the error
        says how to take it out); ``False``: it is being loaded, and is refused."""
        key = image_stamp(path, self.frames)
        cache = self._file_mask_cache
        if cache is None or cache[0] != key:
            cache = (key, read_mask_image(Path(path), self.frames))
            self._file_mask_cache = cache
        mask = cache[1]
        if mask.shape != tuple(frame_shape):
            raise ValueError(
                f"The mask {Path(path).name} is {mask.shape[0]}×{mask.shape[1]}; the frame is "
                f"{frame_shape[0]}×{frame_shape[1]}." + (" Clear it (Mask & corrections ▸ Clear Masks) or load the "
                                                         "mask of this detector." if kept else "")
            )
        return mask

    def check_mask_file(self, path: str | Path, frame_shape: tuple[int, int]) -> None:
        """Raise ``ValueError`` when the mask image cannot be read or is not of ``frame_shape`` — asked before
        the mask is kept, so a mask of another detector is refused instead of failing every later analysis."""
        self._file_mask(str(path), (int(frame_shape[0]), int(frame_shape[1])), kept=False)

    def _sigma_fits(self, path, shape, owner) -> bool:
        """Whether the σ frame at ``path`` can be read, is of ``shape`` and belongs to the frame ``owner``."""
        try:
            sigma = self._reference("sigma", str(path))
        except (OSError, ValueError):
            return False
        return sigma.data.shape == tuple(shape) and sigma.belongs_to(owner)

    def _corrected(self, raw, valid, corrections, record, exposures, header=None, kind=None, frame=None,
                   guard_px=None):
        """Convert ADU, subtract references, apply validity limits and divide by the flat response. ``header``: the
        frame's ``header_values`` (of a sum, the sums), for the background's dose ratio; ``kind``: the measurement
        (in transmission the background's scale includes the sample's transmission); ``guard_px``: the gap guard
        instead of the corrections' (0 for a frame whose frames were guarded before they were combined)."""
        data = detector_counts(raw, corrections, exposures=exposures)
        model = record["error_model_used"]
        if model == "poisson" and (corrections.dark_path or corrections.background_path or corrections.offset_adu
                                   or corrections.error_model == "poisson"):
            record["pixel_variance"] = np.maximum(data, 0)  # measured before subtracting other frames
        if model == "sigma":
            if not corrections.sigma_path:
                raise ValueError("Choose a sigma frame for the supplied error model.")
            sigma = self._reference("sigma", corrections.sigma_path)
            if not sigma.belongs_to(frame):  # (a σ frame kept from another frame, or from this one before it changed)
                said = dict(sigma=Path(corrections.sigma_path).name, other=sigma.sigma_of, frame=frame["name"])
                changed = sigma.sigma_of == frame["name"]
                raise ValueError((SIGMA_OF_CHANGED if changed else SIGMA_OF_OTHER).format(**said))
            if sigma.data.shape != raw.shape:
                raise ValueError("The sigma frame must have the same shape as the sample.")
            valid = valid & sigma.valid & (sigma.data >= 0)
            record["pixel_variance"] = (corrections.counts_per_adu * sigma.data)**2

        dark = dark_counts = background_counts = None
        dark_coefficient, background_factor = 0.0, 0.0
        if corrections.dark_path:
            dark = self._reference("dark", corrections.dark_path, corrections.dark_frame)
            dark_counts = detector_counts(dark.data, corrections)
            data, valid = subtract_background(data, valid, dark_counts, dark.valid, corrections.dark_scale, what="dark")
            dark_coefficient = -corrections.dark_scale
        if corrections.background_path:
            background = self._reference("background", corrections.background_path, corrections.background_frame)
            prepared = corrections.background_already_dark_subtracted
            background_counts = detector_counts(background.data, corrections, exposures=int(not prepared))
            scale, source = dark_scale(background, dark, corrections.dark_scale, prepared, corrections.background_dark_scale)
            net, usable = background_counts, background.valid
            if scale:
                net, usable = subtract_background(net, usable, dark_counts, dark.valid, scale, what="dark")
            ratio = background_ratio(header or {}, background.header, corrections.normalisation, exposures)
            used = background_scale(corrections, ratio, exposures, in_transmission=kind == TRANSMISSION)
            record["background_scale_used"] = used
            background_factor = used.value
            data, valid = subtract_background(data, valid, net, usable, background_factor)
            dark_coefficient += background_factor * scale
            record["reference_dark"] = dict(background_dark_scale=scale, source=source,
                                            background_already_dark_subtracted=prepared,
                                            background_exposure_time_s=background.exposure_s,
                                            dark_exposure_time_s=dark.exposure_s if dark is not None else None)
        flat = None
        flat_dark_scale = 0.0
        if corrections.flat_field_path:
            flat, use = self._flat_field(corrections.flat_field_path, data.shape, corrections=corrections, dark=dark)
            record["flat_field"] = use
            flat_dark_scale = use.dark_scale
            valid = valid & flat.kept
        valid = guard_invalid(valid, corrections.gap_guard_px if guard_px is None else guard_px)
        valid = apply_valid_range(data, valid, corrections.minimum, corrections.maximum)
        if model != "scatter":
            record["extra_variance"] = reference_variance(
                data, background=background_counts, background_scale=background_factor,
                dark=dark_counts, dark_coefficient=dark_coefficient, flat=flat, flat_dark_scale=flat_dark_scale)
        if flat is not None:
            data, valid = apply_flat_field(data, valid, flat)
            if model == "poisson":
                record["intensity_scale"] = 1.0 / flat.factor
            if "pixel_variance" in record:
                record["pixel_variance"] = record["pixel_variance"] / flat.factor**2
        return data, valid

    def _preprocess(
        self, raw_data: np.ndarray, raw_valid: np.ndarray, corrections: Corrections,
        metadata: Mapping[str, Any], mirror_geometry: Optional[DetectorGeometry], geometry=None, exposures=1,
        *, mask_bitmap=None, header=None, kind=None, frame=None, guard_px=None,
    ) -> dict:
        """The frame to reduce and what was done to it (fields of ``FrameAnalysis``).

        ``mirror_geometry``: the detector geometry when the frame is GIWAXS
        (mirror filling needs it); ``None`` never fills.
        """
        bad = self._bad_pixels(raw_data, raw_valid, metadata) if corrections.bad_pixels else None
        usable = raw_valid
        if bad is not None and bad.mask.any():
            usable = usable & ~bad.mask
        drawn = (self._user_mask(raw_data, usable, corrections, geometry) if mask_bitmap is None
                 else read_bitmap(mask_bitmap, raw_data.shape))
        if drawn is not None and drawn.any():
            usable = usable & ~drawn
        record: dict = {"corrections": corrections, "bad_pixels": bad, "drawn_mask": drawn}
        record["error_model_used"] = effective_error_model(
            metadata, corrections, mirror_filled=corrections.mirror_fill and mirror_geometry is not None)
        if corrections.is_identity:
            record.update(data=raw_data, valid=usable)
            if corrections.error_model == "poisson" and floating(metadata):
                record["pixel_variance"] = np.maximum(raw_data, 0)
            if usable is not raw_valid:
                record["raw_valid"] = raw_valid  # re-analysing without them starts from the detector's mask
            return record
        data, valid = self._corrected(raw_data, usable, corrections, record, exposures,
                                      header if header is not None else header_values(metadata), kind, frame,
                                      guard_px)
        filled = None
        if corrections.mirror_fill and mirror_geometry is not None:
            if not ((mirror_geometry.tilted or mirror_geometry.sample_roll_deg) and has_intensity_corrections(corrections)):
                data, valid, filled = mirror_fill(data, valid, mirror_geometry.beam_center_x_px, geometry=mirror_geometry)
        record.update(data=data, valid=valid, raw_data=raw_data, raw_valid=raw_valid, filled_pixels=filled)
        return record

    def _intensity_factor(self, shape: tuple[int, int], geometry: DetectorGeometry, corrections) -> np.ndarray:
        """Solid angle × polarisation × film absorption × Lorentz factor of every pixel (kept for the same geometry)."""
        options = dict(
            solid_angle=bool(corrections.solid_angle), polarization=corrections.polarization,
            film_thickness_nm=corrections.film_thickness_nm, attenuation_length_um=corrections.attenuation_length_um,
            film_delta=corrections.film_delta, film_beta=corrections.film_beta,
            lorentz=bool(getattr(corrections, "lorentz", False)),
            lorentz_band_px=corrections.lorentz_band_px,
        )
        key = (shape, geometry, tuple(sorted(options.items())))
        cached, cached_key = self._intensity, self._intensity_key
        if cached is None or cached_key != key:
            cached = intensity_factor(shape, geometry, **options)
            self._intensity, self._intensity_key = cached, key
        return cached

    def correct_pixels(self, common: dict, raw_data, raw_valid, corrections, geometry, kind, *, mask_bitmap=None) -> bool:
        """Apply the pixel-dependent corrections shared by sample and standard. Return the counting model."""
        mirror_geometry = geometry if kind == GIWAXS else None
        owner = frame_owner(common)
        own = own_sigma(corrections, common, mirrored=corrections.mirror_fill and mirror_geometry is not None)
        if own is not corrections and self._sigma_fits(own.sigma_path, raw_data.shape, owner):
            corrections = own  # (a σ frame that is not its own, or of another size, leaves the pixel scatter)
        if mirror_geometry is not None and corrections.film_cif_path:
            spec = phase_from_cif(corrections.film_cif_path)
            optics = film_optics(spec.phase(), geometry.wavelength_angstrom)
            if not optics["available"]:
                raise ValueError("The film CIF does not provide optical constants at this wavelength.")
            corrections = replace(corrections, film_delta=optics["delta"], film_beta=optics["beta"])
            if "correction_files" in common:
                common["correction_files"][corrections.film_cif_path] = file_reference(corrections.film_cif_path)
        combined = (common.get("metadata") or {}).get("combined_positions")  # (its frames were guarded one by one)
        common.update(self._preprocess(raw_data, raw_valid, corrections, common["metadata"], mirror_geometry, geometry,
                                       exposures=1 + len(common.get("summed_frames", ())), mask_bitmap=mask_bitmap,
                                       header=common.get("header_values"), kind=kind, frame=owner,
                                       guard_px=0 if combined else None))
        counting = common["error_model_used"] == "poisson"
        if kind == GIWAXS and geometry is not None and has_intensity_corrections(corrections):
            self._correct_intensity(common, raw_data, raw_valid, geometry, corrections, counting)
        return counting

    def _correct_intensity(self, common: dict, raw_data, raw_valid, geometry, corrections, counting: bool) -> None:
        """GIWAXS intensity corrections: ``I / factor``; the raw frame is kept for re-analysis. The scale of the
        counts is that of the flat field, when there is one, times ``1 / factor``: ``F = F_Ω F_P F_A F_ff``."""
        data, valid = common["data"], common["valid"]
        factor = self._intensity_factor((int(data.shape[0]), int(data.shape[1])), geometry, corrections)
        with np.errstate(invalid="ignore", divide="ignore"):
            corrected = (data / factor).astype(np.float32, copy=False)
        if common.get("raw_data") is None:
            common["raw_data"], common["raw_valid"] = raw_data, raw_valid
        defined = np.isfinite(factor) & (factor > 0)
        valid = valid & defined
        if corrections.mirror_fill and (geometry.tilted or geometry.sample_roll_deg):
            corrected, valid, filled = mirror_fill(corrected, valid, geometry.beam_center_x_px, geometry=geometry)
            common["filled_pixels"] = filled & defined
            valid &= defined
        common["data"], common["valid"] = corrected, valid
        for field in ("pixel_variance", "extra_variance"):
            if common.get(field) is not None:
                with np.errstate(invalid="ignore", divide="ignore"):
                    common[field] = common[field] / factor**2
        if counting:
            with np.errstate(invalid="ignore", divide="ignore"):
                scale = (1.0 / factor).astype(np.float32)
            previous = common.get("intensity_scale")  # the flat field's
            common["intensity_scale"] = scale if previous is None else (previous * scale).astype(np.float32)

    def _normalise(self, common: dict, raw_data, raw_valid, corrections, counting: bool, name: str, *,
                   log_value=None) -> None:
        """Exposure time, monitor, transmission, thickness, absolute scale: ``c · I`` with one constant ``c`` of the
        frame (``normalisation.py``; the header values of a sum of frames are their sums, its dose N times a frame's). The raw frame is kept;
        photon counts get ``c`` into their scale (Poisson variance ``c × value``)."""
        if log_value is None:  # (the frame again, for its measured pixels: the value of the log it had)
            log_value = getattr(common.get("normalisation"), "log_value", None)
        use = normalisation_use(corrections.normalisation, common.get("header_values") or {}, name,
                                log_value=log_value, frames=1 + len(common.get("summed_frames", ())))
        factor = np.float32(use.factor)
        if common.get("raw_data") is None:
            common["raw_data"], common["raw_valid"] = raw_data, raw_valid
        common["data"] = (np.asarray(common["data"], dtype=np.float32) * factor).astype(np.float32, copy=False)
        for field in ("pixel_variance", "extra_variance"):
            if common.get(field) is not None:
                common[field] = common[field] * factor**2
        if counting:
            previous = common.get("intensity_scale")
            common["intensity_scale"] = (np.full(common["data"].shape, factor, dtype=np.float32) if previous is None
                                         else (previous * factor).astype(np.float32))
        common["normalisation"] = use


__all__ = ["FramePreprocessingMixin", "FrameSum", "effective_error_model", "floating", "photon_counts"]
