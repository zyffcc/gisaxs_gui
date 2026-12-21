"""Rank Phases: the CIFs of a folder (and GIMaP's common phases) ranked by how well their powder rings explain the
peaks of the frame's I(q) (``domain/crystal/phase_ranking``, Physics and Methods 7.10)."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from src.gimap.shared.profiles import Profile
from src.gimap.shared.radial_peaks import find_peaks
from src.gimap.shared.version import SOFTWARE

from ..domain.crystal import powder_rings, reflections
from ..domain.crystal.common_scale import G_MIN, common_scale
from ..domain.crystal.phase_library import LIBRARY
from ..domain.crystal.phase_ranking import CHANCE_LEVEL, MeasuredPeak, PhaseScore, Ring, ranked, score_phase
from ..domain.giwaxs import q_from_two_theta
from .export_record import analysis_metadata
from .indexing import PhaseSpec, assign_peaks, phase_from_cif

MAX_FILES = 2000
"""CIFs read from one folder and its subfolders (the first by path)."""
MAX_REFLECTIONS = 200_000
"""A cell with more reflections than this up to the largest measured q is not ranked (a protein or a supercell)."""
RANK_PEAKS = 20
"""The most prominent peaks of I(q) the phases are ranked against."""

NO_PEAKS = "No peak was found in I(q) of this frame: there is nothing to rank the phases against."
ALL_EXPLAINED = "The listed phases explain every peak found in I(q)."
NOT_READ = "not read: {error}"
TOO_LARGE = "not ranked: about {n} reflections up to {q} Å⁻¹ (a very large cell)"
BAD_CELL = "not ranked: the cell has no finite volume"
POSITIONS_ONLY = "positions only (no space group): every hkl counts, without intensities"
TRUNCATED = ("Only the first {kept} of {total} CIF files (by path) were read: choose a smaller folder to rank the "
             "rest.")
COLUMNS = ("rank", "phase", "explained_peaks", "peaks", "explained_area_share", "seen_share", "seen_share_of",
           "merit", "chance_expected_peaks", "chance_probability", "chance_probability_among_ranked",
           "possible_coincidence", "strong_rings_not_seen",
           "median_delta_d_over_d", "rings_in_range", "given_first", "given_first_explained_peaks",
           "given_first_peaks_left", "given_first_chance_probability", "note", "source")


@dataclass(frozen=True)
class FramePeaks:
    peaks: tuple[MeasuredPeak, ...]
    q_range: tuple[float, float]
    found: int
    """Peaks found in I(q) before those the listed phases explain were taken out."""
    listed: tuple[str, ...] = ()
    """The phases whose peaks were taken out."""
    all_peaks: tuple[MeasuredPeak, ...] = ()
    """Every peak found (``peaks`` before those were taken out): a ring at one of them is seen."""


@dataclass(frozen=True)
class Candidates:
    sources: tuple[str, ...]
    """CIF paths (the first ``MAX_FILES`` by path), then ``library:<key>`` of the common phases."""
    cif_total: int = 0
    """The CIFs found in the folder and its subfolders."""
    cif_read: int = 0
    """The CIFs among ``sources`` (at most ``MAX_FILES``)."""

    @property
    def truncated(self) -> bool:
        return self.cif_total > self.cif_read


@dataclass(frozen=True)
class RankedPhase:
    name: str
    source: str
    """A CIF path or ``library:<key>`` (what Add from CIF reads)."""
    score: Optional[PhaseScore]
    note: str = ""
    """A template (``NOT_READ``, ``TOO_LARGE``, ``POSITIONS_ONLY``) filled with ``note_values``."""
    positions_only: bool = False
    note_values: tuple[tuple[str, str], ...] = ()
    given: str = ""
    """The phase ranked first, when this one is scored again against the peaks it leaves (``given_score``)."""
    given_score: Optional[PhaseScore] = None
    """This phase against the peaks the first one does not explain: a minor phase's peaks are few among many, and
    rings as dense as its own match many peaks by chance, most of them the first phase's."""
    given_peaks: int = 0
    """The peaks the first phase leaves."""

    @property
    def note_text(self) -> str:
        """The note in English (records)."""
        return self.note.format(**dict(self.note_values))


def frame_peaks(analysis, specs: Sequence[PhaseSpec] = (), cap: int = RANK_PEAKS) -> FramePeaks:
    """The peaks of the frame's radial I(q), less those the visible phases of ``specs`` explain (eq. 7.42)."""
    curve = analysis.reduction.curve("radial") if analysis is not None and analysis.reduction is not None else None
    if curve is None or curve.is_empty:
        return FramePeaks((), (0.0, 0.0), 0)
    q = np.asarray(curve.x, dtype=float)
    if str(curve.x_label).startswith("2θ"):
        if analysis.geometry is None:
            return FramePeaks((), (0.0, 0.0), 0)
        q = q_from_two_theta(q, analysis.geometry.wavelength_angstrom)
    search = find_peaks(Profile.of(q, curve.intensity, curve.sigma, curve.pixels), max_peaks=cap)
    peaks = tuple(MeasuredPeak(peak.q, peak.q_err if math.isfinite(peak.q_err) else None, peak.fwhm, peak.area)
                  for peak in search.peaks)
    return unexplained(FramePeaks(peaks, tuple(float(value) for value in search.x_range), len(peaks)), specs,
                       analysis.geometry)


def unexplained(frame: FramePeaks, specs: Sequence[PhaseSpec], geometry=None) -> FramePeaks:
    """``frame`` without the peaks a reflection of the visible phases of ``specs`` explains (eq. 7.42)."""
    visible = [spec for spec in specs if spec.visible]
    listed = tuple(spec.name for spec in visible)
    if not frame.peaks or not listed:
        return frame
    rows = [{"q": peak.q, "q_err": peak.q_err, "fwhm": peak.fwhm} for peak in frame.peaks]
    assigned = assign_peaks(rows, visible, geometry=geometry)["assignments"]
    peaks = tuple(peak for peak, row in zip(frame.peaks, assigned) if not row["assigned"])
    return FramePeaks(peaks, frame.q_range, frame.found, listed, frame.all_peaks or frame.peaks)


def candidate_sources(folder: Optional[Path], library: bool,
                      check_cancel: Callable[[], None] = lambda: None) -> Candidates:
    """The CIFs of ``folder`` and its subfolders (by path, at most ``MAX_FILES``), then the common phases;
    ``check_cancel`` is called for every entry of the folder (a large or network folder takes time)."""
    files = []
    if folder is not None:
        for path in Path(folder).rglob("*"):
            check_cancel()
            if path.suffix.lower() == ".cif" and path.is_file():
                files.append(path)
    kept = sorted(files, key=lambda path: str(path).lower())[:MAX_FILES]
    return Candidates(tuple(str(path) for path in kept) + (tuple(entry.source for entry in LIBRARY) if library else ()),
                      len(files), len(kept))


def _reflection_count(spec: PhaseSpec, q_max: float) -> float:
    """Reciprocal lattice points up to ``q_max``: (4/3) π q³ V / (2π)³."""
    return 4.0 / 3.0 * math.pi * q_max ** 3 * spec.reference_cell.volume / (2.0 * math.pi) ** 3


def rank_phases(sources: Sequence[str], frame: FramePeaks,
                check_cancel: Callable[[], None] = lambda: None) -> list[RankedPhase]:
    """Every source scored against ``frame``, best first; those not read or not ranked last, with the reason."""
    scored, rest, ring_sets = [], [], []
    q_max = max(frame.q_range)
    for source in sources:
        check_cancel()
        label = Path(source).name
        try:
            spec = phase_from_cif(source)
        except (OSError, ValueError, KeyError, IndexError) as error:
            rest.append(RankedPhase(label, source, None, NOT_READ, note_values=(("error", str(error)),)))
            continue
        count = _reflection_count(spec, q_max)
        if not math.isfinite(count) or count <= 0:
            rest.append(RankedPhase(spec.name, source, None, BAD_CELL))
            continue
        if count > MAX_REFLECTIONS:
            rest.append(RankedPhase(spec.name, source, None, TOO_LARGE,
                                    note_values=(("n", f"{count:.0f}"), ("q", f"{q_max:.2f}"))))
            continue
        phase = spec.phase()
        rings = [Ring(ring.q, ring.intensity, ring.labels[0] if ring.labels else "")
                 for ring in powder_rings(reflections(phase, max(q_max, 0.05)), phase.operations)]
        score = score_phase(frame.peaks, rings, frame.q_range, intensities=not spec.positions_only,
                            seen_peaks=frame.all_peaks or frame.peaks)
        scored.append(RankedPhase(spec.name, source, score, POSITIONS_ONLY if spec.positions_only else "",
                                  spec.positions_only))
        ring_sets.append(rings)
    scored = [replace(entry, score=replace(entry.score, trials=len(scored))) for entry in scored]  # (Šidák: p_N)
    order = ranked([entry.score for entry in scored])
    return _given_first([scored[index] for index in order], [ring_sets[index] for index in order], frame,
                        check_cancel) + rest


def _given_first(results: list[RankedPhase], ring_sets: list, frame: FramePeaks,
                 check_cancel=lambda: None) -> list[RankedPhase]:
    """Every phase after the first that is no coincidence scored again against the peaks that one leaves
    (Physics and Methods 7.10): as if the first were added and the phases ranked again."""
    first = next((index for index, entry in enumerate(results)
                  if entry.score.explained and not entry.score.coincidence), None)
    if first is None:
        return results
    explained = set(results[first].score.explained)
    left = [peak for index, peak in enumerate(frame.peaks) if index not in explained]
    if not left:
        return results
    seen = frame.all_peaks or frame.peaks
    given = []
    for index, (entry, rings) in enumerate(zip(results, ring_sets)):
        check_cancel()
        given.append(entry if index == first else replace(
            entry, given=results[first].name, given_peaks=len(left),
            given_score=replace(score_phase(left, rings, frame.q_range, intensities=not entry.positions_only,
                                            seen_peaks=seen), trials=max(1, len(results) - 1))))
    return given


def scale_matches(rows: Sequence[dict], specs: Sequence[PhaseSpec], q_range: tuple[float, float]) -> list[dict]:
    """The visible phases of ``specs`` whose rings explain the peaks ``rows`` (``{"q", "q_err", "fwhm"[, "area"]}``)
    once every d is scaled by one common factor (``common_scale``, Physics and Methods 7.10, eq. 7.42g–h): the
    phases a wrong distance or wavelength, or a lattice changed by that factor, keeps from matching."""
    peaks = [MeasuredPeak(float(row["q"]), row.get("q_err"), row.get("fwhm"), row.get("area"))
             for row in rows if row.get("q")]
    low, high = sorted(float(value) for value in q_range)
    found = []
    for spec in specs:
        if not spec.visible or not peaks or not high > low:
            continue
        count = _reflection_count(spec, high / G_MIN)
        if not math.isfinite(count) or count <= 0 or count > MAX_REFLECTIONS:  # (as Rank Phases: not in reach)
            continue
        phase = spec.phase()
        rings = [Ring(ring.q, ring.intensity, ring.labels[0] if ring.labels else "")
                 for ring in powder_rings(reflections(phase, high / G_MIN), phase.operations)]
        match = common_scale(peaks, rings, (low, high), intensities=not spec.positions_only)
        if match is not None and match.found:
            found.append({"phase": spec.name, "factor": match.factor, "relative_d": match.relative_d,
                          "explained_q": [peaks[index].q for index in match.explained], "hkl": list(match.labels),
                          "chance_probability": match.chance_p, "factors_searched": match.trials,
                          "corrected_probability": match.corrected_p})
    return found


def ranking_record(frame: FramePeaks, results: Sequence[RankedPhase], *, analysis=None,
                   folder: Optional[str] = None, library: bool = False, cif_total: int = 0,
                   cif_read: Optional[int] = None) -> dict:
    """The ranking as a record (English, full precision): the frame, what was ranked, the peaks and every phase."""
    return {
        "kind": "GIMaP phase ranking", "software_version": SOFTWARE,
        "analysis": analysis_metadata(analysis) if analysis is not None else None,
        "cif_folder": folder or None, "common_phases": bool(library), "cif_files_found": cif_total,
        "cif_files_read": min(cif_total, MAX_FILES) if cif_read is None else cif_read,
        "q_range_inv_A": list(frame.q_range), "peaks_found": frame.found, "listed_phases": list(frame.listed),
        "peaks": [{"q": peak.q, "q_err": peak.q_err, "fwhm": peak.fwhm, "area": peak.area} for peak in frame.peaks],
        "all_peaks": [{"q": peak.q, "q_err": peak.q_err, "fwhm": peak.fwhm, "area": peak.area}
                      for peak in frame.all_peaks] if frame.listed else None,
        "rule": ("merit = explained share of the peak area x seen share of the powder intensity; possible "
                 "coincidence when, among the phases ranked, one explains as many peaks at random with probability "
                 f"p_N = 1 - (1 - p)^N > {CHANCE_LEVEL:g} (Physics and Methods 7.10, eq. 7.42a-f)"),
        "phases": [{
            "name": entry.name, "source": entry.source, "note": entry.note_text,
            **({} if entry.score is None else {
                "explained_peaks": len(entry.score.explained), "explained_share": entry.score.explained_share,
                "explained_q": [frame.peaks[i].q for i in entry.score.explained if i < len(frame.peaks)],
                "seen_share": entry.score.seen_share, "seen_share_of": _seen_of(entry.score),
                "merit": entry.score.merit, "chance": entry.score.chance, "chance_probability": entry.score.chance_p,
                "chance_probability_among_ranked": entry.score.family_p, "phases_ranked": entry.score.trials,
                "coincidence": entry.score.coincidence, "strong_missing": list(entry.score.strong_missing),
                "relative_d": entry.score.relative_d, "rings_in_range": entry.score.rings_in_range}),
            **({} if entry.given_score is None else {
                "given_first": entry.given, "given_first_explained_peaks": len(entry.given_score.explained),
                "given_first_peaks_left": entry.given_peaks,
                "given_first_chance_probability": entry.given_score.chance_p}),
        } for entry in results],
    }


def _seen_of(score: PhaseScore) -> str:
    return "powder intensity" if score.intensities else "rings (no intensities)"


def _frame_name(analysis: dict) -> str:
    """The frame's file (and its frame of several), as the record's ``analysis`` gives it."""
    if not analysis.get("source_file"):
        return "not recorded"
    several = (analysis.get("frame_count") or 1) > 1
    return Path(analysis["source_file"]).name + (f" ({analysis.get('frame')})" if several else "")


def write_phase_ranking(writer, path: Path, record: dict) -> Path:
    """The ranking as a table at ``path`` and its record (the peaks, what was ranked) as ``<name>.json`` beside it."""
    path = Path(path)
    if path.suffix.lower() not in (".csv", ".txt", ".dat"):
        path = path.with_suffix(".csv")
    companion = path.with_suffix(".json")
    analysis = record.get("analysis") or {}
    low, high = record["q_range_inv_A"]
    comments = ["GIMaP phase ranking (Physics and Methods 7.10): a pointer to the phases to check, not an "
                "identification; shares 0-1, blank = undetermined",
                f"frame: {_frame_name(analysis)}",
                f"peaks ranked against: {len(record['peaks'])} of {record['peaks_found']} found in I(q), "
                f"{low:.4g}-{high:.4g} A^-1" + (f", less those of {', '.join(record['listed_phases'])}"
                                                if record["listed_phases"] else ""),
                f"peaks, settings and record: {companion.name}"]
    if record["cif_files_found"] > record["cif_files_read"]:
        comments.append(f"only the first {record['cif_files_read']} of {record['cif_files_found']} CIF files of the "
                        "folder (by path) were ranked")
    rows = []
    for rank, phase in enumerate(record["phases"], 1):
        scored = "merit" in phase
        rows.append([
            rank if scored else "", phase["name"], phase.get("explained_peaks"),
            len(record["peaks"]) if scored else None,
            phase.get("explained_share"), phase.get("seen_share"), phase.get("seen_share_of"), phase.get("merit"),
            phase.get("chance"), phase.get("chance_probability"), phase.get("chance_probability_among_ranked"),
            phase.get("coincidence"),
            " ".join(phase.get("strong_missing", ())), phase.get("relative_d"), phase.get("rings_in_range"),
            phase.get("given_first", ""), phase.get("given_first_explained_peaks"),
            phase.get("given_first_peaks_left"), phase.get("given_first_chance_probability"),
            phase["note"], phase["source"],
        ])
    writer.write_record(companion, record)
    return writer.write_table(path, comments, list(COLUMNS), [[math.nan if value is None else value for value in row]
                                                              for row in rows])


__all__ = ["ALL_EXPLAINED", "BAD_CELL", "COLUMNS", "Candidates", "FramePeaks", "MAX_FILES", "MAX_REFLECTIONS",
           "NOT_READ", "NO_PEAKS", "POSITIONS_ONLY", "RANK_PEAKS", "RankedPhase", "TOO_LARGE", "TRUNCATED",
           "candidate_sources", "frame_peaks", "rank_phases", "ranking_record", "scale_matches", "unexplained",
           "write_phase_ranking"]
