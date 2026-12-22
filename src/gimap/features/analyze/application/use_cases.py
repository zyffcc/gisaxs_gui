"""Analyze use cases: resolve geometry, reduce a frame, export, keep profiles."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from src.gimap.shared.detector_io.models import detector_values
from src.gimap.shared.geometry import DetectorGeometry
from src.gimap.shared.geometry.instrument_profile import OTHER_SCALE_SETUP
from src.gimap.shared.geometry.conventions import canonical_from_fitting_center, canonical_from_index_center
from src.gimap.shared.methods_text import methods_text

from ..domain import (
    GISAXS,
    GIWAXS,
    TRANSMISSION,
    CakeMap,
    Corrections,
    GiwaxsMaps,
    Reduction,
    cake_map,
    curve_source_mask,
    giwaxs_maps,
    gisaxs_maps,
    gisaxs_q_map,
    header_values,
    reduce_gisaxs,
    reduce_giwaxs,
    summed_header_values,
    reduce_transmission,
    transmission_maps,
    valid_pixels,
)
from ..domain.correction_spread import CorrectionSpread, correction_spread
from ..domain.giwaxs import q_curves as giwaxs_q_curves
from ..domain.transmission import CAKE_SHAPE as TRANSMISSION_CAKE, CHI_RANGE as TRANSMISSION_CHI
from .models import AUTO, AnalysisRequest, FrameAnalysis
from .name_values import with_name_incidence
from .export_record import (  # noqa: F401 - the record of an export; these names are imported from here
    SOFTWARE,
    _plain,
    analysis_metadata,
    export_stem,
    fit_input_curve,
    fit_input_metadata as _fit_input_metadata,
    fit_input_observation,
    write_fit_input,
)
from .flat_detector import detector_rotation_message, flat_detector_error, flat_detector_message
from .frame_preprocessing import FramePreprocessingMixin, FrameSum, floating
from .geometry_checks import geometry_header
from .geometry_files import SiblingPoni, geometry_references
from .incidence_record import selected_incidence_record
from .detector_response import with_profile_response
from .detector_positions import counted_twice
from .reduction_errors import reduction_errors
from .geometry_resolution import (ResolveGeometry, SaveInstrumentProfile, center_not_used_message, header_beam_center,
                                  held_profile_message, refused_profile_message)
from .nxcansas_export import nxcansas_name, sas_curves
from .technique import BY_NAME, GRAZING_INSTEAD, TechniqueGuess
from .symmetry_center import refine_center_by_symmetry
from .ports import CurveWriter, FrameSource, InstrumentProfileStore
from .reduction_inputs import correction_references, frame_references
from src.gimap.shared.geometry.conventions import size_text


def log_monitor_value(request: AnalysisRequest):
    """``(value, frames)`` of the monitor of the run's log a request carries, for ``normalisation_use`` (``None``:
    it carries none)."""
    table = request.log_monitor
    if table is None:
        return None
    return (table.frames_value(request.path, request.frame_index, request.summed_frames),
            1 + len(request.summed_frames))


class AnalyzeFrame(FramePreprocessingMixin):
    """Load one frame and reduce it with no user input beyond the request.

    The GIWAXS q maps depend only on frame shape and geometry, so the last
    ones are kept: a folder of frames from one set-up computes them once.
    """

    def __init__(self, frames: FrameSource, profiles: Optional[InstrumentProfileStore]):
        self.frames = frames
        self.resolve = ResolveGeometry(profiles, SiblingPoni())
        self._maps_key: Optional[tuple] = None
        self._maps: Optional[GiwaxsMaps] = None
        self._gisaxs_maps_key: Optional[tuple] = None
        self._gisaxs_maps = None
        self._q_map_key: Optional[tuple] = None
        self._q_map_source: Optional[tuple] = None
        self._q_map = None
        self._technique = TechniqueGuess()
        self._init_preprocessing()

    def _load_frames(self, request: AnalysisRequest, on_frame=None) -> tuple[np.ndarray, np.ndarray, dict]:
        """Raw data and validity of the request's frame, or of the sum of its frames."""
        image = self.frames.load(request.path, request.frame_index)
        data = detector_values(image.data)
        valid = valid_pixels(data, image.mask, negatives_valid=floating(image.metadata))
        common = dict(
            path=Path(request.path),
            frame_index=int(request.frame_index),
            frame_count=max(1, int(self.frames.frame_count(request.path))),
            detector_name=image.detector_name,
            metadata=with_name_incidence(dict(image.metadata or {}), request.path, request.incidence_from_names),
            summed_frames=request.summed_frames,
            frame_files=frame_references(Path(request.path), image.metadata) if request.needs_input_identities else {},
        )
        if not request.summed_frames and common["metadata"].get("saved_detector_sum") and valid.any():
            peak = np.max(data, where=valid, initial=-np.inf)
            common["metadata"]["raw_sum_maximum"] = float(peak) if floating(image.metadata) else int(peak)
        headers = [header_values(image.metadata)]  # exposure and monitors: a sum is divided by their sums
        if request.summed_frames:
            added_headers = []
            contains_sums = bool(common["metadata"].get("saved_detector_sum"))
            total = FrameSum()  # one frame in memory at a time: Sum 40 of a 15 Mpx detector held 3 GB as a list
            counts = not floating(image.metadata)
            total.add(data, valid, counts=counts)
            seen = [(Path(request.path).name, image.metadata)]  # (a combined frame and a frame it holds)
            for path, index in request.summed_frames:
                if on_frame is not None:
                    on_frame(len(headers))
                extra = self.frames.load(path, index)
                seen.append((Path(path).name, extra.metadata))
                twice = counted_twice(seen)
                if twice is not None:
                    raise ValueError(twice)
                contains_sums |= bool((extra.metadata or {}).get("saved_detector_sum"))
                extra_data = detector_values(extra.data)
                counts = counts and not floating(extra.metadata)
                total.add(extra_data, valid_pixels(extra_data, extra.mask, negatives_valid=floating(extra.metadata)),
                          counts=counts)
                headers.append(header_values(extra.metadata))
                added_headers.append(geometry_header(extra.metadata))
                # A scan can vary incidence from frame to frame. Only a common header angle
                # belongs to the summed pixels. Keep the primary image's metadata untouched.
                metadata = common["metadata"]
                extra_meta = extra.metadata or {}
                metadata.setdefault("additional_exposure_headers", []).append(
                    (extra_meta.get("exposure_source"), extra_meta.get("exposure_input_unit")))
                if (extra.metadata or {}).get("exposure_count_mismatch"):
                    metadata.setdefault("exposure_count_mismatch", extra.metadata["exposure_count_mismatch"])
                if (extra.metadata or {}).get("exposure_unit_assumed"):
                    metadata["exposure_unit_assumed"] = True
                first = metadata.get("incidence_deg")
                angle = with_name_incidence(dict(extra.metadata or {}), path,
                                            request.incidence_from_names).get("incidence_deg")
                if first is not None and (angle is None or not np.isclose(first, angle, rtol=1e-9, atol=1e-9)):
                    metadata.pop("incidence_deg", None)
                    metadata.pop("incidence_source", None)
                    metadata.pop("incidence_name_token", None)
                if request.needs_input_identities:
                    common["frame_files"].update(frame_references(path, extra.metadata, common["frame_files"]))
                del extra, extra_data
            if on_frame is not None:
                on_frame(len(headers))
            common["added_geometry_headers"] = tuple(added_headers)
            data, valid = total.result()
            meta = common["metadata"]
            meta.pop("saved_detector_sum", None)
            meta.pop("combined_positions", None)  # (a sum is no longer the combined frame: its σ is not the sum's)
            meta.pop("sum_unconfirmed_exposures", None)
            meta.pop("sum_first_unconfirmed", None)
            if contains_sums:
                meta["sum_contains_sums"] = True
            meta["sum_exposures_s"] = [h.get("exposure_time_s") for h in headers]
            if valid.any():
                maximum = np.max(data, where=valid, initial=-np.inf)
                meta["raw_sum_maximum"] = int(maximum) if counts else float(maximum)
            meta["raw_sum_counts"] = counts
            if common["metadata"].get("incidence_deg") is not None:
                common["metadata"]["incidence_source"] = ("all summed file names"
                                                          if common["metadata"].get("incidence_name_token")
                                                          else "all summed frame headers")
        common["header_values"] = headers[0] if len(headers) == 1 else summed_header_values(headers)
        return data, valid, common

    def _giwaxs_maps(self, shape: tuple[int, int], geometry: DetectorGeometry, kind: str = GIWAXS) -> GiwaxsMaps:
        """The q maps of a GIWAXS frame, or of a frame in transmission (``kind``: their χ and horizon differ)."""
        key = (shape, geometry, kind)
        maps, cached_key = self._maps, self._maps_key
        if maps is None or cached_key != key:
            maps = transmission_maps(shape, geometry) if kind == TRANSMISSION else giwaxs_maps(shape, geometry)
            self._maps, self._maps_key = maps, key
        return maps

    def _correction_spread(self, kind: Optional[str], geometry: DetectorGeometry, valid: np.ndarray, settings,
                           corrections: Corrections) -> Optional[CorrectionSpread]:
        """How much solid angle and polarisation, where they are off, would change the curves against q of a GIWAXS
        frame (``correction_spread``); ``None`` for other kinds, which do not apply these corrections, or with both
        on."""
        if kind != GIWAXS:
            return None
        maps = self._giwaxs_maps((int(valid.shape[0]), int(valid.shape[1])), geometry, kind)
        return correction_spread(geometry, corrections, valid, maps,
                                 lambda image, mask, coarse: giwaxs_q_curves(image, mask, coarse, settings))

    def _gisaxs_q_map(self, data: np.ndarray, valid: np.ndarray, geometry: DetectorGeometry):
        """The qy–qz map of a GISAXS frame; kept while only the cuts change (same arrays, same geometry)."""
        shape = (int(data.shape[0]), int(data.shape[1]))
        key = (shape, geometry)
        source = self._q_map_source
        if source is not None and source[0] is data and source[1] is valid and self._q_map_key == key:
            return self._q_map  # the arrays are held here, so identity cannot be reused by another frame
        self._q_map = gisaxs_q_map(data, valid, self._gisaxs_maps_for(shape, geometry))
        self._q_map_key, self._q_map_source = key, (data, valid)
        return self._q_map

    def _gisaxs_maps_for(self, shape: tuple[int, int], geometry: DetectorGeometry):
        """qy, qz of every pixel of a GISAXS frame (cached for its shape and geometry): the q map and the cuts."""
        if self._gisaxs_maps is None or self._gisaxs_maps_key != (shape, geometry):
            self._gisaxs_maps = gisaxs_maps(shape, geometry)
            self._gisaxs_maps_key = (shape, geometry)
        return self._gisaxs_maps

    def maps_of(self, analysis: FrameAnalysis) -> GiwaxsMaps:
        """The q maps of a GIWAXS frame (cached for its shape and geometry)."""
        if analysis.geometry is None or analysis.kind == GISAXS:
            raise ValueError("This needs a GIWAXS frame with a geometry.")
        shape = (int(analysis.data.shape[0]), int(analysis.data.shape[1]))
        return self._giwaxs_maps(shape, analysis.geometry, analysis.kind)

    def measured_orientation_pixels(self, common, corrections, geometry, raw_data, raw_valid, name, mask_bitmap=None):
        """Repeat pixel preparation before the Lorentz factor, its mask and mirror filling."""
        # The measured frame already carries the CIF constants evaluated at its wavelength.
        settings = replace(corrections, lorentz=False, mirror_fill=False,
                           film_cif_path=corrections.film_cif_path if corrections.film_delta is None else None)
        measured = {key: common[key] for key in ("metadata", "header_values", "summed_frames", "normalisation")
                    if key in common}  # (the normalisation done: the value of a log monitor)
        poisson = self.correct_pixels(measured, raw_data, raw_valid, settings, geometry, GIWAXS, mask_bitmap=mask_bitmap)
        if not settings.normalisation.is_identity:
            self._normalise(measured, raw_data, raw_valid, settings, poisson, name)
        return measured["data"], measured["valid"], reduction_errors(settings, measured)

    def cake(self, analysis: FrameAnalysis) -> CakeMap:
        """The GIWAXS frame unwrapped onto χ–q (``cake_map``), from the q maps already computed."""
        if analysis.geometry is None or analysis.kind == GISAXS:
            raise ValueError("The unwrapped view needs a GIWAXS frame with a geometry.")
        maps = self.maps_of(analysis)
        usable = np.asarray(analysis.valid, dtype=bool) & maps.above_horizon
        if analysis.kind == TRANSMISSION:  # χ round the whole ring
            return cake_map(analysis.data, usable, maps, shape=TRANSMISSION_CAKE, chi_range=TRANSMISSION_CHI)
        return cake_map(analysis.data, usable, maps)

    def source_masks(self, analysis: FrameAnalysis, keys: Sequence[str]) -> dict[str, np.ndarray]:
        """The pixels each named curve of ``analysis`` averages (curves it does not have are skipped)."""
        reduction = analysis.reduction
        if reduction is None or analysis.geometry is None:
            return {}
        shape = (int(analysis.data.shape[0]), int(analysis.data.shape[1]))
        if reduction.kind != GISAXS:
            maps = self._giwaxs_maps(shape, analysis.geometry, reduction.kind)
        else:  # Rolled automatic bands and user-defined cuts both record their q regions.
            cuts_in_q = any("gisaxs_cut" in curve.region for curve in reduction.curves)
            needs_maps = cuts_in_q or (analysis.geometry.tilted and "vertical" in keys)
            maps = self._gisaxs_maps_for(shape, analysis.geometry) if needs_maps else None
        masks = {}
        for key in keys:
            curve = reduction.curve(key)
            if curve is not None and not curve.is_empty:
                if key == "azimuthal" and reduction.orientation_indices is not None:
                    mask = np.zeros(shape, dtype=bool)
                    mask.flat[reduction.orientation_indices] = True
                    masks[key] = mask
                else:
                    masks[key] = curve_source_mask(curve, analysis.valid, maps)
        return masks

    def __call__(
        self, request: AnalysisRequest, *, loaded: Optional[FrameAnalysis] = None, resolution=None, mask_bitmap=None,
        detector_only: bool = False, on_frame=None,
    ) -> FrameAnalysis:
        """Reduce the requested frame(s); ``loaded`` is reused when it holds the same frames."""
        request = request.with_scoped_roll()
        if (
            loaded is not None
            and Path(loaded.path) == Path(request.path)
            and loaded.frame_index == int(request.frame_index)
            and tuple(loaded.summed_frames) == request.summed_frames
            and (not request.needs_input_identities or loaded.frame_files)
            and bool((loaded.metadata or {}).get("incidence_names_applied")) == bool(request.incidence_from_names)
        ):
            raw_data = loaded.raw_data if loaded.raw_data is not None else loaded.data
            raw_valid = loaded.raw_valid if loaded.raw_valid is not None else loaded.valid
            common = dict(
                path=loaded.path,
                frame_index=loaded.frame_index,
                frame_count=loaded.frame_count,
                detector_name=loaded.detector_name,
                metadata=loaded.metadata,
                summed_frames=loaded.summed_frames,
                header_values=loaded.header_values,
                added_geometry_headers=loaded.added_geometry_headers,
                frame_files=loaded.frame_files,
            )
        else:
            raw_data, raw_valid, common = self._load_frames(request, on_frame)
        shape = (int(raw_data.shape[0]), int(raw_data.shape[1]))
        incidence = request.incidence_deg
        if incidence is None:
            incidence = common["metadata"].get("incidence_deg")
        resolver = ResolveGeometry(None, SiblingPoni(request.batch_poni)) if request.batch_poni else self.resolve
        resolution = resolution or resolver(
            detector_name=common["detector_name"],
            shape=shape,
            profile_name=request.profile_name,
            incidence_deg=incidence, sample_roll_deg=request.sample_roll_deg,
            beam_center=request.beam_center,
            use_header_center=request.use_header_center,
            header_center=header_beam_center(common["metadata"], shape),
            distance_m=request.distance_m,
            beam_center_shape=request.beam_center_shape,
            path=common["path"],
            pixel_size_m=(common["metadata"].get("pixel_size_x_m"), common["metadata"].get("pixel_size_y_m")),
            force_profile=shape in {tuple(int(v) for v in item) for item in request.forced_shapes},
        )
        geometry = resolution.geometry
        corrections = with_profile_response(request.corrections, resolution.profile)
        if request.needs_input_identities:
            common["correction_files"] = correction_references(corrections, self.frames)
        measured = selected_incidence_record(request, resolution, common["metadata"], common["frame_files"],
                                             common.get("correction_files"))
        if measured and not request.incidence_locked and measured.get("applied_deg") is not None:
            incidence = measured["applied_deg"]
            geometry = geometry.with_incidence(incidence)
            resolution = replace(resolution, geometry=geometry)
        calibration = request.corrections.normalisation.standard_calibration
        if calibration is not None:
            if resolution.profile is None:
                raise ValueError(OTHER_SCALE_SETUP)
            resolution.profile.check_scale_setup(calibration, geometry, shape)
        refraction = getattr(request.corrections, "critical_angle_deg", None)
        if geometry is not None and refraction:
            geometry = geometry.with_critical_angle(float(refraction))
            resolution = replace(resolution, geometry=geometry)
        # What Auto would choose, in every mode: a pinned mode that disagrees is pointed out.
        detected, technique_note, evidence = None, None, False
        if geometry is not None:
            detected, technique_note, evidence = self._technique.detect(
                common["path"], (int(common["frame_index"]), tuple(common["summed_frames"])), raw_data, raw_valid,
                geometry, incidence)
        kind = None if geometry is None else (request.mode if request.mode != AUTO else detected)
        if request.mode == TRANSMISSION and detected != TRANSMISSION and not evidence:
            detected = None  # nothing in the frame says grazing incidence: choosing SAXS is not a mismatch
        counting = self.correct_pixels(common, raw_data, raw_valid, corrections, geometry, kind,
                                       mask_bitmap=mask_bitmap)
        if request.with_record:
            common["request"] = request
            common["geometry_files"] = geometry_references(resolution)
        if not corrections.normalisation.is_identity:  # one constant of the frame, last
            self._normalise(common, raw_data, raw_valid, corrections, counting, Path(request.path).name,
                            log_value=log_monitor_value(request))
        data, valid = common["data"], common["valid"]
        if detector_only:
            return FrameAnalysis(**common, resolution=resolution, reduction=None, kind=kind)
        errors = reduction_errors(corrections, common)
        messages: list[str] = []
        refused = refused_profile_message(resolution, shape) or held_profile_message(resolution)
        if refused:
            messages.append(refused)
        if geometry is None:
            detector = common["detector_name"] or "this detector"
            messages.extend(() if resolution.held_profile else (  # (the held calibration's line says what to do)
                f"No instrument profile for {detector} ({size_text(shape)}). "
                "Calibrate once or enter the geometry to get q curves.",
            ))
            return FrameAnalysis(
                **common, resolution=resolution, reduction=None, kind=None, messages=tuple(messages)
            )
        unused_center = center_not_used_message(resolution, shape)
        if unused_center:
            messages.append(unused_center)
        flat = flat_detector_error(resolution.profile, geometry, shape, valid)  # a .poni tilt left out
        messages.extend(message for message in (flat_detector_message(flat), detector_rotation_message(flat)) if message)
        profile_shape = resolution.profile.detector_shape if resolution.profile else None
        if profile_shape is not None and tuple(profile_shape) != shape:
            messages.append(
                f"Profile “{resolution.profile.name}” is for {size_text(profile_shape)} "
                f"frames; this frame is {size_text(shape)}."
            )
        if technique_note and kind == TRANSMISSION and request.mode == AUTO:
            messages += [technique_note] + ([] if technique_note == BY_NAME else [GRAZING_INSTEAD])  # a calibrant: no
        if kind == TRANSMISSION:
            reduction = reduce_transmission(
                data, valid, geometry, request.giwaxs, maps=self._giwaxs_maps(shape, geometry, TRANSMISSION),
                with_map=request.with_map, counts=errors,
            )
        elif kind == GISAXS:
            reduction = reduce_gisaxs(
                data, valid, geometry, request.gisaxs, counts=errors,
                q_map=self._gisaxs_q_map(data, valid, geometry) if request.with_map else None,
                maps=self._gisaxs_maps_for(shape, geometry) if request.gisaxs.needs_maps(geometry) else None,
            )
        else:
            orientation = None
            if corrections.lorentz or corrections.mirror_fill:
                # Start before both operations: neither masked centre-plane pixels nor measured donors can
                # be reconstructed from an already corrected and mirror-filled map.
                orientation = self.measured_orientation_pixels(common, common["corrections"], geometry, raw_data, raw_valid,
                                                               Path(request.path).name, mask_bitmap)
            reduction = reduce_giwaxs(
                data, valid, geometry, request.giwaxs, maps=self._giwaxs_maps(shape, geometry),
                with_map=request.with_map, counts=errors,
                corrections=corrections, orientation_pixels=orientation,
            )
        messages.extend(reduction.warnings)
        # (shown with the frame on screen; a batch export or a replay draws no map and does not need it)
        spread = self._correction_spread(kind, geometry, valid, request.giwaxs, corrections) if request.with_map else None
        reduction = held_cut(reduction, request.series_cut)
        if common.get("normalisation") is not None:  # the curves say the unit of the normalised intensity
            unit = common["normalisation"].unit
            # A normalised pixel value has the stated unit. A detector sum adds one such value per pixel.
            summed = unit.replace("/pixel", "").replace("pixel·", "")
            curves = tuple(replace(curve, y_label=f"I (summed {summed})" if curve.region.get("aggregation")
                                   else f"I ({unit})") for curve in reduction.curves)
            reduction = replace(reduction, curves=curves)
        return FrameAnalysis(
            **common,
            resolution=resolution,
            reduction=reduction,
            kind=kind,
            messages=tuple(messages),
            detected_kind=detected,
            flat_detector=flat,
            correction_spread=spread,
        )


def _band(values) -> Optional[tuple[float, float]]:
    try:
        low, high = (float(value) for value in values)
    except (TypeError, ValueError):
        return None
    return low, high


def held_cut(reduction: Reduction, series_cut: Optional[Mapping[str, Any]]) -> Reduction:
    """``reduction`` of a frame cut at the cut of a series (``AnalysisRequest.series_cut``), with markers that say
    so: ``series_cut`` — ``{"frame": (path, index), …}`` and those of ``horizontal_rows``, ``vertical_columns`` or
    ``chi_q_window`` the frame was cut at — and ``horizontal_source`` ``series`` where the reduction alone says
    ``manual`` (it calls any row it is given “manual”). A cut the person set is not the series' (``with_cut``
    leaves it) and stays as it is; so does a reduction that took nothing from the series."""
    if not series_cut or reduction is None:
        return reduction
    markers, held = dict(reduction.markers or {}), {}
    technique = series_cut.get("technique")
    if reduction.kind == GISAXS and technique == GISAXS:
        for name, band in (("horizontal_rows", "horizontal_band"), ("vertical_columns", "vertical_band")):
            pinned, used = _band(series_cut.get(name)), _band(markers.get(band))
            # (the same centre: the width of a band stays that of the frame's request)
            if pinned is not None and used is not None and abs(sum(pinned) - sum(used)) < 1e-6:
                held[name] = pinned
        if "horizontal_rows" in held and markers.get("horizontal_source") == "manual":
            markers["horizontal_source"] = "series"
        if "vertical_columns" in held:
            markers["vertical_source"] = "series"
    elif reduction.kind == GIWAXS and technique == GIWAXS:
        pinned, used = _band(series_cut.get("chi_q_window")), _band(markers.get("chi_q_window"))
        if pinned is not None and used is not None and np.allclose(sorted(pinned), sorted(used)):
            held["chi_q_window"] = pinned
    if not held:
        return reduction
    frame = series_cut.get("frame")
    markers["series_cut"] = {"frame": (str(frame[0]), int(frame[1])) if frame else None, **held}
    return replace(reduction, markers=markers)


class ExportAnalysis:
    def __init__(self, writer: CurveWriter):
        self.writer = writer

    def q_map(self, analysis: FrameAnalysis, path: Path) -> Path:
        """The frame's q map (qy–qz for GISAXS, q∥–qz for GIWAXS) as a CSV table with its axes."""
        rsm = analysis.reduction.reciprocal_space_map if analysis.reduction is not None else None
        if rsm is None:
            raise ValueError("This frame has no q map yet (it needs a geometry).")
        x_axis, z_axis = rsm.axes()
        return self.writer.write_map(
            rsm.image, x_axis, z_axis, Path(path), (rsm.x_label, "qz (Å⁻¹)"),
            analysis_metadata(analysis, with_reproduction=False)
        )

    def curves(
        self, analysis: FrameAnalysis, keys: Sequence[str], destination: Path,
        extra_metadata: Optional[Mapping[str, Any]] = None, *, text_format: str = "csv", nxcansas: bool = False,
    ) -> list[Path]:
        """Only the named curves (for example those of one plot), one CSV each, plus the JSON record; ``nxcansas``:
        also those against q in one NXcanSAS file (``nxcansas_export``), listed in the record's ``files``."""
        chosen = [curve for key in keys if (curve := analysis.reduction.curve(key)) is not None and not curve.is_empty]
        if not chosen:
            raise ValueError("None of these curves has data.")
        metadata = analysis_metadata(analysis, curve_keys=[curve.key for curve in chosen])
        if extra_metadata:
            metadata.update(_plain(dict(extra_metadata)))
        stem = export_stem(analysis)
        sas = sas_curves(chosen, metadata, run=stem) if nxcansas else []
        written = self.writer.write(chosen, Path(destination), stem, metadata, text_format=text_format,
                                    also=(nxcansas_name(stem),) if sas else ())
        if sas:
            written.append(self.writer.write_nxcansas(Path(destination) / nxcansas_name(stem), sas))
        return written

    def nxcansas(
        self, analysis: FrameAnalysis, keys: Sequence[str], destination: Path,
        extra_metadata: Optional[Mapping[str, Any]] = None,
    ) -> Optional[Path]:
        """The named curves (all when ``keys`` is empty) that are against q, as ``<stem>_nxcansas.h5`` with the
        frame's record in each entry; ``None`` when none of them is against q (I(χ), 2θ: NXcanSAS has no angle)."""
        reduction = analysis.reduction
        if reduction is None:
            return None
        chosen = [curve for curve in reduction.curves if not keys or curve.key in keys]
        metadata = analysis_metadata(analysis, curve_keys=[curve.key for curve in chosen if not curve.is_empty])
        if extra_metadata:
            metadata.update(_plain(dict(extra_metadata)))
        sas = sas_curves(chosen, metadata, run=export_stem(analysis))
        if not sas:
            return None
        return self.writer.write_nxcansas(Path(destination) / nxcansas_name(export_stem(analysis)), sas)

    def cake(self, analysis: FrameAnalysis, cake: CakeMap, path: Path) -> Path:
        """The unwrapped view as a CSV table: q in the first row, χ in the first column."""
        q_axis, chi_axis = cake.axes()
        # The cake is calculated from detector pixels, before a series scales its curves and q map to a peak.
        metadata = {**analysis_metadata(replace(analysis, reference_peak_scale=None), with_reproduction=False),
                    "title": "GIMaP Analyze cake: mean intensity on a chi-q grid, blank = no pixel"}
        return self.writer.write_map(cake.image, q_axis, chi_axis, Path(path), ("q (Å⁻¹)", "χ (°)"), metadata)

    def fit_input(self, analysis: FrameAnalysis, destination: Path, halves: Optional[str] = None, *,
                  horizontal_exit_deg: Optional[float] = None, frame_time: Optional[Mapping[str, Any]] = None) -> Path:
        """Write the Fitting input as ``<stem>_fit_input.dat`` (q in Å⁻¹; ``halves``: ``fit_input_observation``;
        ``frame_time``: the frame's time from a constant time step, kept only when the frame carries no clock)."""
        return write_fit_input(self.writer, analysis, destination, halves, horizontal_exit_deg, frame_time)

    def __call__(
        self,
        analysis: FrameAnalysis,
        destination: Path,
        extra_metadata: Optional[Mapping[str, Any]] = None,
        *,
        halves: Optional[str] = None,
        nxcansas: bool = False,
        methods_translate: Optional[Callable[[str], str]] = None,
    ) -> list[Path]:
        """Every curve as CSV plus the JSON record, and the Fitting input when there is one (``halves``: what a
        fit is to take of a GISAXS cut, written with it — ``fit_input_observation``); ``nxcansas``: also the
        curves against q in one NXcanSAS file (``nxcansas_export``). ``<stem>_methods.txt``: the Methods paragraph
        of the record (``shared/methods_text``), in English, then through ``methods_translate`` when given."""
        if analysis.reduction is None:
            raise ValueError("Nothing to export: this frame has no geometry yet.")
        curves = [curve for curve in analysis.reduction.curves if not curve.is_empty]
        if not curves:
            raise ValueError("Nothing to export: every curve of this frame is empty.")
        fit_curve = fit_input_curve(analysis)
        keys = [curve.key for curve in curves] + ([] if fit_curve is None else ["fit_input"])
        metadata = analysis_metadata(analysis, curve_keys=keys)
        if extra_metadata:
            metadata.update(_plain(dict(extra_metadata)))
        stem = export_stem(analysis)
        path = Path(destination) / f"{stem}_fit_input.dat"
        sas = sas_curves(curves, metadata, run=stem) if nxcansas else []
        methods = methods_text(metadata)
        if methods and methods_translate is not None:
            methods += "\n\n" + methods_text(metadata, methods_translate)
        methods_path = Path(destination) / f"{stem}_methods.txt"
        # The record's "files" lists every file of the export: the curves and the files written after it.
        also = ((() if fit_curve is None else (path.name,)) + ((nxcansas_name(stem),) if sas else ())
                + ((methods_path.name,) if methods else ()))
        written = self.writer.write(curves, Path(destination), stem, metadata, also=also, region_names=True)
        if fit_curve is not None:
            written.append(
                self.writer.write_xy(fit_curve, path, _fit_input_metadata(analysis, metadata, halves))
            )
        if sas:
            written.append(self.writer.write_nxcansas(Path(destination) / nxcansas_name(stem), sas))
        if methods:
            written.append(self.writer.write_text(methods_path, methods + "\n"))
        return written


def geometry_from_fitting_settings(
    settings: Callable[[str, str, Any], Any], rows: int
) -> Optional[DetectorGeometry]:
    """Canonical geometry stored by the former Cut & Fitting page, or ``None``.

    The page is gone; its stored geometry is only offered once as an
    instrument profile (Analyze's “Use Previous Geometry”).

    ``settings(section, key, default)`` reads the application settings.  The
    Fitting beam-centre row counts from the bottom of its analysis image,
    which is the file flipped vertically when its “flip up/down” input option
    is on; both cases are converted here.
    """
    distance = settings("fitting", "detector.distance", None)
    center_x = settings("fitting", "detector.beam_center_x", None)
    center_y = settings("fitting", "detector.beam_center_y", None)
    pixel_x = settings("fitting", "detector.pixel_size_x", None)
    pixel_y = settings("fitting", "detector.pixel_size_y", None)
    wavelength_nm = settings("beam", "wavelength", None)
    incidence = settings("beam", "grazing_angle", 0.0)
    if None in (distance, center_x, center_y, pixel_x, pixel_y, wavelength_nm):
        return None
    if bool(settings("fitting", "gisaxs_input.flip_ud", False)):
        canonical_x, canonical_y = canonical_from_index_center(float(center_x), float(center_y))
    else:
        canonical_x, canonical_y = canonical_from_fitting_center(
            float(center_x), float(center_y), int(rows)
        )
    try:
        return DetectorGeometry(
            pixel_size_x_m=float(pixel_x) * 1e-6,
            pixel_size_y_m=float(pixel_y) * 1e-6,
            distance_m=float(distance) * 1e-3,
            beam_center_x_px=canonical_x,
            beam_center_y_px=canonical_y,
            wavelength_angstrom=float(wavelength_nm) * 10.0,
            incidence_deg=float(incidence or 0.0),
        )
    except ValueError:
        return None


def expand_sources(frames: FrameSource, paths: Sequence[str | Path]) -> list[Path]:
    return frames.expand(paths)


__all__ = [
    "AnalyzeFrame",
    "ExportAnalysis",
    "ResolveGeometry",
    "SaveInstrumentProfile",
    "analysis_metadata",
    "expand_sources",
    "export_stem",
    "fit_input_curve",
    "fit_input_observation",
    "geometry_from_fitting_settings",
    "header_beam_center",
    "held_cut",
    "refine_center_by_symmetry",
]
