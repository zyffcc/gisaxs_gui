"""Calibration scientific workflow engine."""

from __future__ import annotations

import hashlib
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from src.gimap.shared.geometry.conventions import canonical_from_index_center

from .candidate_ranker import (
    TILT_RMS_LIMIT_PX, check_arc_support, distinct, rank_candidates, score_candidate, score_ring_evidence,
)
from .center_estimator import estimate_center_candidates
from .center_polish import polished_centers
from .ellipse_seed import agbh_proposals, supported_sequence
from .geometry_model import energy_to_wavelength, q_to_ring_radius_m
from .gisaxs_features import LitHalf, follows_horizontal_line, specular_rod_columns, without_columns
from .guided_rings import search_rings
from .line_check import check_lines, tilt_effect
from .models import CalibrationCandidate, CalibrationResult, DetectorImage
from .optimizer import estimate_uncertainty, refine_candidate
from .peak_detector import detect_radial_peaks
from .peak_matcher import STRONG_PEAK_SHARE, generate_distance_candidates, rematch_candidate
from .preprocessing import preprocess_detector_image
from .radial_profile import calculate_azimuthal_profile
from .standards import AUTO_STANDARDS, STANDARDS
from .tilt_fit import NOT_REFINED_FEW_RINGS, TILT_LIMIT_DEG, point_rms_px, refine_ring_geometry


class CalibrationError(RuntimeError):
    pass


class CalibrationCancelled(CalibrationError):
    pass


ProgressCallback = Callable[[int, str], None]
GRAZING_NOTE = "Grazing-incidence image: the specular rod is left out of the ring fit."
BAND_NOTE = "A horizontal band above the beam (the Yoneda band) is not taken for a ring."
OUT_OF_RANGE = ("No solution lies within the distance range. Widen the range, or check the energy and the "
                "pixel size.")
TILT_MODES = ("auto", "on", "off")
"""Refine rot1/rot2: ``auto`` with three or more matched rings, ``on`` with two or more, ``off`` never."""
MIN_RING_RADIUS_PX = 40.0
WINDOW_COVERAGE = 0.02
"""Least share of the azimuth with usable pixels for a radius to count as observable (AgBH order completeness)."""


ALTERNATIVE_MARGIN = 2.0
"""An alternative solution whose image score lies this far below the best one's (about two rings' worth of evidence
on the image) is graded Low."""

def _rings(analysis, center_x: float, center_y: float, lit: Optional[LitHalf] = None, scale=(1., 1.)):
    """(radial peaks that may be powder rings, observable radius window, number of horizontal bands left out). With
    ``lit`` (a grazing-incidence image) only the half of the image the sample does not shadow is profiled."""
    valid = analysis.valid if lit is None else lit.valid(center_y)
    profile = calculate_azimuthal_profile(
        analysis.signal, valid, center_x, center_y,
        angle_bins=360, percentile=60.0, scale=scale,
    )
    peaks = detect_radial_peaks(profile, min_radius_px=10.0)
    # Central beamstop edges and support hardware are not powder rings.
    peaks = [peak for peak in peaks if peak.radius_px >= MIN_RING_RADIUS_PX]
    # The Yoneda band of a grazing-incidence image is a strong radial peak above the beam, not a ring.
    rings = [peak for peak in peaks if not follows_horizontal_line(
        analysis, center_x, center_y, peak.radius_px, scale)]
    observed = profile.radius_px[(profile.counts >= WINDOW_COVERAGE * 360) & (profile.radius_px >= MIN_RING_RADIUS_PX)]
    window = (float(observed.min()), float(observed.max())) if observed.size else None
    return rings, window, len(peaks) - len(rings)


def _coarse_peaks(analysis, center_x: float, center_y: float):
    """Detect powder rings using robust azimuthal consensus."""
    return _rings(analysis, center_x, center_y)[0]


def _in_range(candidate: CalibrationCandidate, distance_range_mm: tuple[float, float]) -> bool:
    return distance_range_mm[0] <= candidate.distance_mm <= distance_range_mm[1]


def _refinement_seeds(
    candidates: list[CalibrationCandidate],
    *,
    group_limit: int = 6,
    per_group: int = 3,
    scale_limit: int = 8,
    estimated_distance_mm: float | None = None,
) -> list[CalibrationCandidate]:
    """Keep distinct center and distance hypotheses for nonlinear refinement.

    Partial WAXS arcs can create several short-distance coincidences at one
    center. Taking only the globally highest raw scores lets those aliases
    crowd out the physically correct distance before geometry is optimized.
    """
    groups: dict[tuple, list[CalibrationCandidate]] = {}
    for candidate in candidates:
        key = (
            candidate.standard_key,
            round(candidate.center_x_px, 1),
            round(candidate.center_y_px, 1),
            candidate.center_method,
        )
        groups.setdefault(key, []).append(candidate)
    globally_ordered = sorted(
        groups.values(),
        key=lambda items: max(item.score + 40.0 * item.center_support for item in items),
        reverse=True,
    )
    # Auto-standard mode must not let one standard consume every refinement
    # slot before competing standards have been geometrically tested.
    ordered_groups: list[list[CalibrationCandidate]] = []
    for standard_key in dict.fromkeys(
        item.standard_key for item in candidates
    ):
        best = next(
            (items for items in globally_ordered if items[0].standard_key == standard_key),
            None,
        )
        if best is not None:
            ordered_groups.append(best)
    for items in globally_ordered:
        if items not in ordered_groups:
            ordered_groups.append(items)
        if len(ordered_groups) >= group_limit:
            break
    ordered_groups = ordered_groups[:group_limit]
    selected: list[CalibrationCandidate] = []
    for items in ordered_groups:
        distances: list[float] = []
        for candidate in sorted(items, key=lambda item: item.score, reverse=True):
            # Neighbouring high-order assignments can differ by much less than 25%.
            # Give each distinct scale near the stated estimate a chance on the image.
            near_estimate = estimated_distance_mm and abs(candidate.distance_mm / estimated_distance_mm - 1) <= 0.25
            separation = 0.015 if near_estimate else 0.25
            if any(abs(candidate.distance_mm - old) / max(candidate.distance_mm, old, 1.0) < separation for old in distances):
                continue
            selected.append(candidate)
            distances.append(candidate.distance_mm)
            if len(distances) >= per_group:
                break
    # A long-distance solution with few rings on the detector scores below short-distance aliases before the
    # rings are checked on the image; the best hypothesis of every other distance scale is refined as well.
    extra = []
    for candidate in sorted(candidates, key=lambda item: item.score + 40.0 * item.center_support, reverse=True):
        if len(extra) >= scale_limit:
            break
        if any(old.standard_key == candidate.standard_key
               and abs(candidate.distance_mm - old.distance_mm) / max(candidate.distance_mm, old.distance_mm) < 0.25
               for old in selected + extra):
            continue
        extra.append(candidate)
    selected += extra
    selected.sort(key=lambda item: item.score + 40.0 * item.center_support, reverse=True)
    if estimated_distance_mm and not any(
        abs(item.distance_mm - estimated_distance_mm) <= 0.25 * estimated_distance_mm for item in selected
    ):
        # A stated distance is the user's knowledge: its best match is always refined, not crowded out.
        near = [item for item in candidates if abs(item.distance_mm - estimated_distance_mm) <= 0.25 * estimated_distance_mm]
        if near:
            selected.append(max(near, key=lambda item: item.score + 40.0 * item.center_support))
    return selected


def _line_check(image, candidate, wavelength: float, px: float, py: float) -> Optional[dict]:
    """``check_lines`` of the standard on the image with the candidate's geometry (``None``: an unverified solution,
    or no line measured)."""
    standard = STANDARDS.get(candidate.standard_key)
    if standard is None or candidate.insufficient_support:
        return None
    data = np.asarray(image.data, dtype=np.float64)
    valid = np.isfinite(data) & (data >= 0)
    if image.mask is not None:
        valid &= ~np.asarray(image.mask, dtype=bool)
    x, y = canonical_from_index_center(candidate.center_x_px, candidate.center_y_px)
    check = check_lines(data, valid, center_x_px=x, center_y_px=y, distance_mm=candidate.distance_mm,
                        pixel_size_x_m=px, pixel_size_y_m=py, wavelength_angstrom=wavelength,
                        q_lines=standard.q_values_inv_angstrom,
                        rotations_deg=(candidate.rot1_deg, candidate.rot2_deg, candidate.rot3_deg))
    return check if check.get("lines_checked") else None


def _tilt_effect(image, candidate, wavelength: float, px: float, py: float) -> Optional[float]:
    """How much the fitted tilt changes q on the image, beyond the lowest matched ring (``None``: not refined)."""
    if not candidate.tilt_refined or candidate.insufficient_support:
        return None
    x, y = canonical_from_index_center(candidate.center_x_px, candidate.center_y_px)
    lowest = min((ring.q_inv_angstrom for ring in candidate.matched_rings), default=0.0)
    valid = None if image.mask is None else ~np.asarray(image.mask, dtype=bool)
    return tilt_effect(np.shape(image.data), center_x_px=x, center_y_px=y, distance_mm=candidate.distance_mm,
                       pixel_size_x_m=px, pixel_size_y_m=py, wavelength_angstrom=wavelength,
                       rotations_deg=(candidate.rot1_deg, candidate.rot2_deg, candidate.rot3_deg), q_from=lowest,
                       valid=valid)

def _guided_matches(candidate, evidence):
    """Once two guided rings verify the scale, retain measured lines with independent arc support."""
    confirmed = {item.theoretical_index: item.match for item in evidence if item.match is not None}
    if len(confirmed) < 2:
        return False
    # Closely spaced, separately resolved radial peaks can lack room for a guided background.
    confirmed.update({item.theoretical_index: item.resolved_radial_match for item in evidence
                      if item.resolved_radial_match is not None})
    # A radial maximum from just a detector corner has too little independent arc
    # support. Including it as another ring would also change the uncertainty.
    previous = [ring.theoretical_index for ring in candidate.matched_rings]
    indices = sorted(confirmed)
    candidate.matched_rings = [confirmed[i] for i in indices]
    candidate.matched_ring_count = len(indices)
    candidate.warnings[:] = [w for w in candidate.warnings if w !=
                             "Only one ring is matched; center and distance remain ambiguous."]
    if len(indices) >= 3 and NOT_REFINED_FEW_RINGS in candidate.warnings:
        candidate.warnings.remove(NOT_REFINED_FEW_RINGS)
    return indices != previous


def _final_ring_measurements(candidate, evidence, wavelength, px, py):
    """Record the measured offsets at the final geometry for exactly the orders used in the fit."""
    measured = {item.theoretical_index: item.match for item in evidence if item.match is not None}
    scales = []
    for index, ring in enumerate(candidate.matched_rings):
        if ring.theoretical_index in measured:
            ring = candidate.matched_rings[index] = measured[ring.theoretical_index]
        else:
            ring.predicted_radius_px = float(q_to_ring_radius_m(ring.q_inv_angstrom, wavelength, candidate.distance_mm)
                                             / (0.5 * (px + py)))
            ring.residual_px = ring.observed_radius_px - ring.predicted_radius_px
        scales.append(ring.observed_radius_px / ring.predicted_radius_px)
    candidate.rms_residual_px = float(np.sqrt(np.mean([m.residual_px**2 for m in candidate.matched_rings])))
    candidate.azimuthal_coverage = float(np.mean([m.coverage for m in candidate.matched_rings]))
    candidate.distance_consistency = float(np.std(scales) / np.mean(scales)) if len(scales) > 1 else 1.0


def _ring_support(evidence, orders):
    confirmed = {r.theoretical_index: r.supporting_sectors for r in evidence
                 if r.match is not None and r.theoretical_index in orders}
    return confirmed.keys(), sum(confirmed.values())


def _tilt_seeds(candidate):
    """The mirrored solution and a steeper tilt can move the outer arcs back into the search window."""
    if candidate.tilt_refined and candidate.matched_ring_count >= 3 and (candidate.point_rms_px or 0.) >= TILT_RMS_LIMIT_PX:
        start = np.array([candidate.rot1_deg, candidate.rot2_deg])
        for scale in (-1., 2., -2.):
            trial = deepcopy(candidate)
            trial.rot1_deg, trial.rot2_deg = np.clip(start * scale, -TILT_LIMIT_DEG, TILT_LIMIT_DEG)
            yield trial


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class CalibrationEngine:
    def __init__(self, progress: Optional[ProgressCallback] = None, cancelled: Optional[Callable[[], bool]] = None):
        self.progress = progress or (lambda _value, _stage: None)
        self.cancelled = cancelled or (lambda: False)

    def _stage(self, value: int, text: str) -> None:
        if self.cancelled():
            raise CalibrationCancelled("Calibration cancelled by user.")
        self.progress(value, text)

    def calibrate(
        self,
        image: DetectorImage,
        *,
        energy_kev: float,
        standard_key: str = "auto",
        estimated_distance_mm: float | None = None,
        distance_range_mm: tuple[float, float] = (30.0, 10_000.0),
        pixel_size_x_m: float | None = None,
        pixel_size_y_m: float | None = None,
        subtract_background: bool = True,
        tilt: str = "auto",
        rot3_deg: float = 0.0,
        energy_source: str = "",
        pixel_size_source: str = "",
        detector_name: str = "",
    ) -> CalibrationResult:
        """``tilt``: refine pyFAI's rot1 and rot2 with the centre and the distance (``TILT_MODES``); ``rot3_deg`` is
        kept as given (a turn about the beam does not change the rings). ``energy_source`` (where the energy came
        from) is written into the result's metadata. ``detector_name``: the detector model chosen for the pixel size, the
        result's detector when the file names none."""
        if tilt not in TILT_MODES:
            raise CalibrationError(f"Unknown tilt mode {tilt!r}.")
        self._stage(5, "Preparing mask")
        px = float(pixel_size_x_m or image.pixel_size_x_m or 0.0)
        py = float(pixel_size_y_m or image.pixel_size_y_m or px)
        if px <= 0 or py <= 0:
            raise CalibrationError(
                "Pixel size could not be determined. Select the detector model or enter Pixel X and Y in µm under Experiment."
            )
        wavelength = energy_to_wavelength(energy_kev)
        analysis = preprocess_detector_image(image, subtract_background=subtract_background)
        # Grazing incidence: the specular rod crosses every ring and pulls a ring fit; it is left out of both.
        rod = specular_rod_columns(analysis)
        ring_image = without_columns(analysis, rod)
        # Log contrast locates weak rings. Their subpixel centroids measure the
        # recorded intensity, with the same valid pixels and rod exclusion.
        fit_image = replace(ring_image, signal=np.asarray(image.data))
        lit = LitHalf(ring_image) if rod is not None else None
        bands = 0

        self._stage(20, "Estimating center")
        metadata_center = None
        if image.beam_center_x_px is not None and image.beam_center_y_px is not None:
            metadata_center = (image.beam_center_x_px, image.beam_center_y_px)
        # Ring radii use the mean pitch, but centres always stay in the original array.
        mean_pitch = 0.5 * (px + py)
        scale = (px / mean_pitch, py / mean_pitch)
        centers = estimate_center_candidates(analysis, metadata_center, source_data=image.data, scale=scale)
        if not centers:
            raise CalibrationError("A stable beam-center proposal could not be found.")
        # A coarse voting cell can spread a narrow ring over several radii, even in transmission.
        centers += polished_centers(ring_image, centers, scale)

        standard_keys = list(AUTO_STANDARDS) if standard_key == "auto" else [standard_key]
        raw_candidates: list[CalibrationCandidate] = []
        total_profiles = max(1, len(centers))
        for index, center in enumerate(centers):
            self._stage(35 + int(15 * index / total_profiles), "Detecting rings")
            peaks, window, dropped = _rings(ring_image, center.x_px, center.y_px, lit, scale)
            bands = max(bands, dropped)
            for key in standard_keys:
                generated = generate_distance_candidates(
                    peaks, STANDARDS[key], energy_kev, mean_pitch,
                    center.x_px, center.y_px, analysis.valid_fraction, distance_range_mm, window,
                )
                for candidate in generated:
                    candidate.center_method = center.method
                    candidate.center_support = center.support
                raw_candidates.extend(generated)
        if not raw_candidates:
            raise CalibrationError(
                "No calibration-standard match was found. Check the energy, pixel size, distance range, and visible rings."
            )

        self._stage(55, "Matching standards")
        preliminary = rank_candidates(raw_candidates, estimated_distance_mm, limit=120, grazing=rod is not None)
        refinement_seeds = _refinement_seeds(preliminary, estimated_distance_mm=estimated_distance_mm)
        refined: list[CalibrationCandidate] = []
        for index, candidate in enumerate(refinement_seeds):
            self._stage(62 + int(23 * index / max(1, len(refinement_seeds))), "Optimizing geometry")
            candidate = refine_candidate(analysis, candidate, wavelength, px, py, distance_range_mm)
            peaks, window, _ = _rings(ring_image, candidate.center_x_px, candidate.center_y_px, lit, scale)
            candidate = rematch_candidate(candidate, peaks, STANDARDS[candidate.standard_key], energy_kev, mean_pitch,
                                          window)
            if _in_range(candidate, distance_range_mm):  # the range is a limit for every step, not only the first
                refined.append(candidate)
        if not refined:
            raise CalibrationError(OUT_OF_RANGE)

        def check_orders(candidate):
            # The shadow of a grazing-incidence sample hides arcs below the horizon.
            # The independent scan and guided absence test need the same illuminated half.
            searchable = ring_image if lit is None else replace(ring_image, valid=lit.valid(candidate.center_y_px))
            return search_rings(searchable, candidate, STANDARDS[candidate.standard_key], wavelength, px, py,
                                profile_scale=scale)

        self._stage(90, "Ranking candidates")
        ranked_candidates = rank_candidates(refined, estimated_distance_mm, limit=20, grazing=rod is not None)
        # Keep the leading radial solution even when a tilted detector displaces the
        # outer arcs beyond the first (untilted) sector search.
        radial_best = ranked_candidates[0]
        for candidate in ranked_candidates:
            candidate.rot3_deg = rot3_deg
            standard = STANDARDS[candidate.standard_key]
            evidence = check_orders(candidate)
            _guided_matches(candidate, evidence)
            score_ring_evidence(candidate, evidence, standard, estimated_distance_mm, profile_scale=scale)
        ranked_candidates.sort(key=lambda item: item.score, reverse=True)
        candidates = ranked_candidates[:2]
        if radial_best not in candidates:
            candidates.append(radial_best)
        for key in standard_keys:
            if any(item.standard_key == key for item in candidates):
                continue
            alternative = next(
                (item for item in ranked_candidates if item.standard_key == key),
                None,
            )
            if alternative is not None:
                candidates.append(alternative)
        for item in ranked_candidates:
            if item not in candidates:
                candidates.append(item)
            if len(candidates) >= 5:
                break
        candidates.sort(key=lambda item: item.score, reverse=True)
        candidates = candidates[:5]
        if not candidates:
            raise CalibrationError("Calibration candidates were rejected as physically implausible.")
        tilt_restarts = []

        def grade(item, arcs):
            _final_ring_measurements(item, arcs, wavelength, px, py)
            score_candidate(item, estimated_distance_mm, grazing=rod is not None)
            score_ring_evidence(item, arcs, STANDARDS[item.standard_key], estimated_distance_mm, profile_scale=scale)
            if rod is None:
                check_arc_support(item, arcs)

        for index, candidate in enumerate(candidates):
            self._stage(92 + index, "Optimizing geometry")
            initial = (candidate.center_x_px, candidate.center_y_px, candidate.distance_mm)
            points = refine_ring_geometry(fit_image, candidate, wavelength, px, py, tilt=tilt,
                                          distance_range_mm=distance_range_mm)
            evidence = check_orders(candidate)
            if _guided_matches(candidate, evidence):
                points = refine_ring_geometry(fit_image, candidate, wavelength, px, py, tilt=tilt,
                                              distance_range_mm=distance_range_mm)
                if points is not None:
                    candidate.initial_point_rms_px = point_rms_px(*points, initial, wavelength, px, py,
                                                                 np.radians(rot3_deg))
                evidence = check_orders(candidate)
            grade(candidate, evidence)
            orders = {r.theoretical_index for r in candidate.matched_rings}
            confirmed, sectors = _ring_support(evidence, orders)
            for trial in _tilt_seeds(candidate):
                self._stage(92 + index, "Optimizing geometry")
                other = refine_ring_geometry(fit_image, trial, wavelength, px, py, tilt=tilt,
                                             distance_range_mm=distance_range_mm)
                if (other is None or not trial.tilt_refined or trial.point_rms_px >= candidate.point_rms_px
                        or not set(points[2]).issubset(other[2])):
                    continue
                arcs = check_orders(trial)
                supported, count = _ring_support(arcs, orders)
                if not confirmed <= supported or count < sectors:
                    continue
                grade(trial, arcs)
                if trial.score <= candidate.score:
                    continue
                trial.initial_point_rms_px = point_rms_px(*other, initial, wavelength, px, py, np.radians(rot3_deg))
                tilt_restarts.append(dict(standard=trial.standard_key, orders=sorted(orders),
                                          before=[candidate.rot1_deg, candidate.rot2_deg, candidate.point_rms_px],
                                          after=[trial.rot1_deg, trial.rot2_deg, trial.point_rms_px]))
                candidates[index] = candidate = trial
                points, confirmed, sectors = other, supported, count
                if trial.point_rms_px < TILT_RMS_LIMIT_PX:
                    break
            estimate_uncertainty(points, candidate, wavelength, px, py)
        candidates.sort(key=lambda item: item.score, reverse=True)
        candidates = distinct(candidates)  # starts the point fit took to one geometry: one row, not three
        best = candidates[0]
        # At steep tilt even the distance can be absent from the radial shortlist.
        if (tilt != "off" and rod is None and "agbh" in standard_keys and best.confidence != "High"):
            self._stage(96, "Optimizing geometry")
            for item in agbh_proposals(fit_image, wavelength, px, py, rot3_deg, distance_range_mm):
                self._stage(96, "Optimizing geometry")
                arcs = check_orders(item)
                if not supported_sequence(arcs):
                    continue
                _guided_matches(item, arcs)
                points = refine_ring_geometry(fit_image, item, wavelength, px, py, tilt=tilt,
                                              distance_range_mm=distance_range_mm)
                if (points is None or not item.tilt_refined or not _in_range(item, distance_range_mm)
                        or item.point_rms_px >= TILT_RMS_LIMIT_PX or np.unique(points[2]).size < 4
                        or best.point_rms_px is not None and item.point_rms_px >= best.point_rms_px):
                    continue
                arcs = check_orders(item)
                if not supported_sequence(arcs):
                    continue
                peaks, _, _ = _rings(ring_image, item.center_x_px, item.center_y_px, scale=scale)
                item.detected_peak_radii_px = [peak.radius_px for peak in peaks]
                strongest = max((peak.prominence for peak in peaks), default=0.)
                item.strong_peak_radii = tuple(peak.radius_px for peak in peaks
                                              if peak.prominence >= STRONG_PEAK_SHARE * strongest)
                grade(item, arcs)
                if item.confidence == "High" and item.score > best.score:
                    estimate_uncertainty(points, item, wavelength, px, py)
                    candidates.append(item)
            candidates.sort(key=lambda c: c.score, reverse=True)
            candidates = distinct(candidates)  # starts the point fit took to one geometry: one row, not three
            best = candidates[0]
        for candidate in candidates[1:]:
            # The rings on the image favour the best solution clearly: an alternative far below it is no solution to
            # trust, however many reflections it pairs with radial peaks.
            if candidate.score < best.score - ALTERNATIVE_MARGIN and candidate.confidence in ("High", "Medium"):
                candidate.confidence = "Low"
        for candidate in candidates:
            if rod is not None and GRAZING_NOTE not in candidate.warnings:
                candidate.warnings.append(GRAZING_NOTE)
            if (bands and BAND_NOTE not in candidate.warnings
                    and _rings(ring_image, candidate.center_x_px, candidate.center_y_px, lit, scale)[2]):
                candidate.warnings.append(BAND_NOTE)
        if best.matched_ring_count < 2:
            best.warnings.append(
                "Only one calibration ring was detected. The distance is ambiguous, so candidate solutions are shown."
            )
        path = Path(image.source_path)
        stat = path.stat()
        self._stage(96, "Recording calibration")
        for candidate in candidates:
            candidate.line_check = _line_check(image, candidate, wavelength, px, py)
            candidate.tilt_effect = _tilt_effect(image, candidate, wavelength, px, py)
        result = CalibrationResult(
            source_image=str(path),
            source_image_size=int(stat.st_size),
            source_image_mtime_ns=int(stat.st_mtime_ns),
            image_sha256=_file_sha256(path),
            energy_kev=float(energy_kev),
            wavelength_angstrom=float(wavelength),
            detector_name=image.detector_name or detector_name or None,
            pixel_size_x_m=px,
            pixel_size_y_m=py,
            selected_candidate=best,
            candidates=candidates,
            calibration_timestamp=datetime.now(timezone.utc).isoformat(),
            metadata={
                "loader": image.metadata,
                # Needed to express the beam centre in other pages' conventions.
                "image_shape": [int(value) for value in np.shape(image.data)[:2]],
                "estimated_distance_mm": estimated_distance_mm,
                "distance_range_mm": list(distance_range_mm),
                "tilt_mode": tilt,
                "tilt_restarts": tilt_restarts,
                "guided_ring_ranking": True,
                **({"line_check": best.line_check} if best.line_check else {}),
                "radial_profile_unit": "mean_pixel_pitch",
                **({"energy_source": energy_source} if energy_source else {}),
                **({"pixel_size_source": pixel_size_source} if pixel_size_source else {}),
            },
        )
        self._stage(100, "Calibration complete")
        return result
