"""How the standard procedure finds the frame's geometry: the person's calibrations first, then the search.

The order, first that fits wins: the calibration of an earlier frame of the batch; the calibration given
(``calibration``) and the calibration files the notes name; the detector's instrument profile; the
automatic search around the frame (ready calibration files, then images of a standard GIMaP can fit).
A ready file (.poni, GIMaP calibration) is used as saved when its pixel size and shape fit; an image is
fitted and accepted when the standard's lines land within 0.5 % of their q (``good`` or ``usable``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator, Optional

from ..domain import READABLE_IMAGE_SUFFIXES, STANDARD_NAMES, assessment, energy_kev, standard_from_name, suffix
from src.gimap.shared.geometry.calibration_origin import AUTOMATIC_SEARCH, OPENED_WITH_FRAMES
from src.gimap.shared.geometry.header_check import (
    HEADER_DISTANCE_HINT,
    HEADER_DISTANCE_ITEM,
    HEADER_DISTANCE_WHY,
    HEADER_WAVELENGTH_HINT,
    HEADER_WAVELENGTH_WHY,
    header_distance_disagreement,
    header_wavelength_disagreement,
)

from .calibration_match import (CalibrationChoices, ENERGY_TOLERANCE, OTHER_ENERGY_DECISION, SEARCHED_HINT, SEARCHED_ITEM, SEARCHED_WHY, beside_frame,
                                UnverifiedCalibration, searched_mismatch, searched_other_energy, shape_mismatch)
from .calibration_tools import file_geometry, file_key
from .pipeline_rows import header_values
from .tools import clean

HEADER_WAVELENGTH_UNCONFIRMED = (
    "The header of {name} gives λ = {wavelength} Å ({energy} keV), but beamline headers often keep a default that "
    "was never updated, and calibration needs the energy: give it (the notes or the logbook) to confirm.")
"""A calibrant's header wavelength is not taken on its own: a stale one would scale every q of the calibration."""

MAX_FILES = 2
MAX_IMAGES = 3
"""Calibration files and standard images the automatic search tries before giving up."""
ACCEPTED = ("good", "usable")
NAMED = "named by the user (--calibration, then the notes): tried before the instrument profile and the search"
SEARCHED = "calibration found by the search"
UNTRIED = "{names}; {n} further candidate(s) not needed"
"""The calibration candidates of a run that adopted one: those tried up to it, and how many were not needed (the full
list named folders three levels up beside the file used, which read as if those had been used)."""
OPENED_DECISION = "used the calibration opened with the frames (instrument profile '{name}')"
OPENED_WHY = "a .poni opened together with the frames is the person's choice: no search"
KEPT_CHOSEN = "a saved profile is the person's own calibration (recalibrate to replace it)"
KEPT_FOUND = ("a profile saved from a calibration found without being named (a .poni beside a frame, or an earlier "
              "search): Geometry names its file; choose another calibration if it is not of these frames")
DISTANCE_KEPT = "calibration kept by the person (Keep Calibration); the header's distance taken as nominal"
"""The decision that names a calibration nobody gave and the automatic search adopted: its full path, and where it
lies seen from the frame. Its quality says that it agrees with its own standard, not that it belongs to this
measurement; the line is information, no question is raised for it."""
SEEN_FROM_FRAME = "{place}, seen from the frame's folder"
SEEN_FROM_OTHER = "{place}, seen from the folder of {frame}, the frame it was searched for"
INCIDENCE_ITEM = "incidence angle αi"
INCIDENCE_SUGGESTED = (
    "Your last session used αi = {value}° with another instrument profile; it is not used here, give it again if "
    "it holds for this sample."
)
"""Added to the αi question when Analyze dropped the last session's value for this frame (``incidence_suggestion``)."""
INCIDENCE_MISSING = {
    "giwaxs": (
        "Neither the options, the notes, Analyze's command bar nor an instrument profile give αi, so 0° is used. Ring "
        "positions |q| barely change, but qz shifts by about k·sin αi (≈0.02 Å⁻¹ at 0.2° and 12 keV) "
        "and the missing wedge moves."
    ),
    "gisaxs": (
        "Neither the options, the notes, Analyze's command bar nor an instrument profile give αi, so 0° is used. qy and the "
        "in-plane spacing barely change, but the sample horizon is then put at the direct beam: the exit "
        "angle αf of every row, the one quoted for the Yoneda band too, is too large by αi, and the rows "
        "between the direct beam and the real horizon count as above the sample."
    ),
}
"""What a missing αi changes, said for the technique that ran (the GIWAXS words while none is known)."""
TILT_ITEM = "detector tilt"
TILT_WHY = (
    "The calibration describes a detector tilted by {tilt}°; GIMaP's geometry is a flat detector perpendicular to "
    "the beam, so the tilt is left out and |q| is off by up to {error} % over the valid detector area."
)
TILT_HINT = (
    "Peak positions carry this error, which grows away from the beam. GIMaP does not model a detector tilt: for "
    "exact q, reduce the frame with the full .poni geometry (e.g. pyFAI) or calibrate with an untilted detector."
)
TILT_SMALL = (
    "GIMaP's geometry is a flat detector perpendicular to the beam; leaving the tilt out changes |q| by at most "
    "{error} % over the valid detector area (an open point above {limit_deg}° or {limit_error} %)"
)
"""A tilt the geometry leaves out (a ``.poni``'s rotations; Analyze's estimate, ``shared/geometry/detector_tilt``)."""
TILT_USED = (
    "The calibration's rotations (rot1, rot2, rot3 = {rotations}°) are part of the geometry: q, χ and the solid "
    "angle are those of the tilted detector, as pyFAI computes them."
)
"""The decision when the geometry carries the tilt of a ``.poni`` (every geometry read from one since 0.2)."""
ROTATION_ITEM = "detector rotation about the beam"
ROTATION_WHY = (
    "The calibration's rotation about the beam (Rot3 = {rotation}°) is left out. Rot3 alone does not change |q|, "
    "but it rotates χ and changes the directional assignment of qy/qz and in-plane/out-of-plane cuts."
)
ROTATION_HINT = (
    "Do not use the |q| error as an orientation error bound. Check direction-dependent results with the full "
    ".poni geometry (e.g. pyFAI); GIMaP has not applied this rotation."
)


def tilt_entry(status: Optional[dict]) -> Optional[tuple[str, dict]]:
    """``("attention" | "decision", entry)`` for the tilt in ``status`` (``geometry.flat_detector``), ``None``
    without one. The numbers are read as the report keeps them (``clean``), so the line says the percentage the
    report's Geometry section and ``report.json`` give, and the verdict is Analyze's scalar/normal-tilt review
    (``q_needs_attention``; older status dictionaries only have ``needs_attention``). Rot3 has its own entry."""
    flat = clean(((status or {}).get("geometry") or {}).get("flat_detector"))
    if not flat:
        return None
    tilt, error, limits = float(flat.get("dropped_tilt_deg") or 0.0), flat.get("q_error_max"), flat.get("limits") or {}
    percent = "?" if error is None else f"{100 * float(error):.2g}"
    if flat.get("q_needs_attention", flat.get("needs_attention")):
        return "attention", {"item": TILT_ITEM, "why": TILT_WHY.format(tilt=f"{tilt:.2f}", error=percent), "option": None,
                             "hint": TILT_HINT}
    return "decision", {"what": TILT_ITEM, "decision": f"{tilt:.2f}° left out" if tilt else "no detector-normal tilt",
                        "why": TILT_SMALL.format(
        error=percent, limit_deg=f"{limits.get('tilt_deg', 1.0):g}", limit_error=f"{100 * limits.get('q_error', 0.005):g}")}


def rotation_entry(status: Optional[dict]) -> Optional[tuple[str, dict]]:
    """The omitted beam-axis rotation, independent of the scalar |q| estimate; smaller rotations stay visible."""
    flat = clean(((status or {}).get("geometry") or {}).get("flat_detector")) or {}
    rotation = flat.get("dropped_beam_axis_rotation_deg")
    if not rotation:
        return None
    angle = f"{float(rotation):.4g}"
    why = ROTATION_WHY.format(rotation=angle)
    if flat.get("direction_needs_attention"):
        return "attention", {"item": ROTATION_ITEM, "why": why, "option": None, "hint": ROTATION_HINT}
    return "decision", {"what": ROTATION_ITEM, "decision": f"Rot3 = {angle}° left out", "why": why}


def tilt_used_entry(status: Optional[dict]) -> Optional[tuple[str, dict]]:
    """A decision for a tilt the geometry carries; ``None`` for a detector perpendicular to the beam."""
    geometry = clean((status or {}).get("geometry")) or {}
    rotations = geometry.get("rotations_deg") or ()
    if geometry.get("flat_detector") or not any(rotations):
        return None
    return "decision", {"what": TILT_ITEM, "decision": f"{float(geometry.get('tilt_deg') or 0.0):.2f}° in the geometry",
                        "why": TILT_USED.format(rotations=", ".join(f"{float(value):.4g}" for value in rotations))}


def detector_tilt_entry(status: Optional[dict]) -> Optional[tuple[str, dict]]:
    """The tilt line: what a tilt left out costs (older profiles kept flat), else the tilt the geometry carries."""
    return tilt_entry(status) or tilt_used_entry(status)


def _refresh_geometry_entry(run, name: str, said: Optional[tuple[str, dict]]) -> None:
    """Replace a geometry note in its existing position, moving it between Decisions and Needs attention."""
    places = {"decision": next((i for i, item in enumerate(run.decisions) if item.get("what") == name), None),
              "attention": next((i for i, item in enumerate(run.attention) if item.get("item") == name), None)}
    if places["decision"] is None and places["attention"] is None:
        return  # no geometry note was said: nothing to bring in line
    if places["decision"] is not None:
        del run.decisions[places["decision"]]
    if places["attention"] is not None:
        del run.attention[places["attention"]]
    if said is not None:
        items = run.attention if said[0] == "attention" else run.decisions
        place = places[said[0]]
        items.insert(len(items) if place is None else place, said[1])


class GeometryStepsMixin(CalibrationChoices):
    """Needs ``catalog``, ``options``, ``_run``, ``_call``, ``_decide``, ``_attention``, ``_start_path`` and the
    values ``_energy``, ``_incidence``, ``_pixel``, ``_pixel_given``, ``_noted_standard``, ``_given_rejected``,
    ``_declined`` (``StandardPipeline``)."""

    def _saxs_expected(self) -> bool:
        """The run will be SAXS in transmission (given, chosen in Analyze, or Auto's reading followed): no αi."""
        status, technique = self.catalog.results.status or {}, self.options.technique
        if technique is not None:
            return technique == "transmission"
        return status.get("mode") == "transmission" or (
            status.get("mode") == "auto" and status.get("measurement") == "transmission"
            and (self.options.follow_detection or self.options.stop_after_geometry))

    def _incidence_missing(self) -> None:
        if self._saxs_expected():  # asked with the geometry, before the technique: never for a SAXS frame
            return
        hint = "Beamtime notes, the logbook or the slides usually state it (typically 0.1–0.5°); otherwise ask."
        if self._incidence_suggestion is not None:  # never used silently, never saved in this detector's profile
            hint += " " + INCIDENCE_SUGGESTED.format(value=f"{float(self._incidence_suggestion):g}")
        self._attention(INCIDENCE_ITEM, INCIDENCE_MISSING["giwaxs"], "incidence_deg", hint)

    def _incidence_worded_for(self, technique) -> None:
        """The open αi question in the words of ``technique``: it is asked with the geometry, before the
        technique is known (a missing wedge and ring positions mean nothing to a GISAXS frame)."""
        why = INCIDENCE_MISSING.get(str(technique or "").lower())
        for item in self._run.attention:
            if why and item["item"] == INCIDENCE_ITEM:
                item["why"] = why

    def _incidence_in_use(self) -> None:
        """The αi decided is the αi Analyze uses once the geometry is applied. A value set in Analyze's command bar
        beats the profile's there, so a value given or noted that differs from it is set there too (as for a kept
        profile). The value set there is one of the run's sources (``_values``): it is never asked for again."""
        used = ((self.catalog.results.status or {}).get("geometry") or {}).get("incidence_deg")
        if self._incidence is not None and used is not None and abs(float(used) - self._incidence) > 1e-9:
            self._call("set_incidence_angle", {"degrees": self._incidence})

    def _flat_detector(self) -> None:
        """Magnitude/normal tilt and beam-axis direction are separate review points. Analyze compares the .poni
        with its own flat geometry: a centre moved later does not change either estimate."""
        for entry in (detector_tilt_entry, rotation_entry):
            said = entry(self.catalog.results.status)
            if said is not None:
                (self._run.attention if said[0] == "attention" else self._run.decisions).append(said[1])
        status = self.catalog.results.status or {}
        header, used = header_values(status.get("header")), status.get("geometry") or {}  # placeholders: no values
        apart = header_distance_disagreement(header["header_distance_mm"], used.get("distance_mm"))
        if apart and used.get("header_distance_kept"):  # the person kept the calibration in Analyze: settled
            self._decide(HEADER_DISTANCE_ITEM, DISTANCE_KEPT, HEADER_DISTANCE_WHY.format(**apart))
        elif apart:  # the frame's own header and the calibration disagree: only the person can tell which holds
            self._attention(HEADER_DISTANCE_ITEM, HEADER_DISTANCE_WHY.format(**apart), None, HEADER_DISTANCE_HINT)
        wave = header_wavelength_disagreement(header["header_wavelength_A"], used.get("wavelength_A"))
        if wave:  # said in the report and beside the geometry, no question (exit 0): q uses the calibration's λ
            self._decide("energy", HEADER_WAVELENGTH_WHY.format(**wave), HEADER_WAVELENGTH_HINT)

    def _flat_detector_as_reported(self) -> None:
        """The tilt said again from the status the report describes, in the place where it was said: the frames
        summed since, or a reduction that fills a half from its mirror, change the valid pixels the estimate is taken
        over, so the Decisions or Needs attention give the number and the verdict of ``geometry.flat_detector``."""
        for name, entry in ((TILT_ITEM, detector_tilt_entry), (ROTATION_ITEM, rotation_entry)):
            _refresh_geometry_entry(self._run, name, entry(self.catalog.results.status))

    def _geometry(self, status: dict) -> bool:
        """The calibration of an earlier frame of the batch; else the calibrations the person named (option,
        notes), the detector's instrument profile, then the automatic search — the first that fits."""
        options = self.options
        existing = status.get("geometry")
        if options.geometry is not None:
            if options.geometry.get("insufficient_support"):
                raise UnverifiedCalibration
            self.catalog.results.calibrations.append(options.geometry)
            origin = Path(str(options.geometry.get("source_image") or "")).name
            searched = options.geometry.get("found_by_search")
            self.catalog.named_geometry = not searched  # the first frame's origin: named, or found by the search
            try:
                used = self._use_calibration(len(self.catalog.results.calibrations) - 1, f"{origin} (reused from the first frame of this batch)")
            finally:
                self.catalog.named_geometry = False
            if used and searched:  # this frame's report says it too: nobody named that calibration
                self._decide(SEARCHED, str(searched["path"]), SEEN_FROM_OTHER.format(place=searched["place"], frame=searched["frame"]))
                if searched.get("file"):
                    self._searched_question(str(searched["path"]), str(searched["place"]))
            return used
        named = self._named()
        if options.confirm_external_calibration and len(named) > 1:
            if self._confirm_candidates(named, from_notes=True):
                return False
            named = [item for item in named if not self._repeats_json(item["path"])]
        found = self._first_fit(named)
        if options.confirm_external_calibration:
            # An invalid explicit selection must never silently turn into another calibration.
            if named and not found and not self._declined:
                self._attention("calibration", "The selected calibration could not be applied.", "calibration",
                                "Check the detector, energy and file, then choose the calibration again.")
                return False
            source = status.get("profile_source") or ""
            if existing and existing.get("resolved_by") == "matched" and source.startswith("automatic analysis:"):
                path = source.partition(" [")[2].removesuffix("]")
                if not path or not beside_frame(str(status.get("path") or ""), path):
                    existing = None  # a previous run can match by detector size alone
                elif self._recheck_energy(existing, source):
                    existing = None  # re-read the calibration, including its original wavelength
                elif not found and not self._declined and not options.recalibrate:
                    listing = self._call("find_calibration_files", {"max_results": 12})
                    if listing is None:
                        existing = None
                    elif self._confirm_candidates(listing.get("calibration_results", [])):
                        return False
        # A geometry Analyze took from the .poni beside the frame is no saved profile: the search finds that file.
        if not found and not self._declined and existing and existing.get("resolved_by") != "file" and not options.recalibrate:
            found = self._keep_profile(existing)
        if not found and not self._declined and not self.recorded_calibration:
            found = self._first_fit(self._candidates({file_key(item["path"]) for item in named}))
        if self._declined:
            self._attention(
                "geometry", "The person declined saving the geometry, so nothing is in q.", None,
                "Approve the geometry, or calibrate in Tools ▸ Geometry Calibration.",
            )
            return False
        if found:
            if self._given_rejected:
                self._attention(
                    "calibration", f"The calibration given was not used ({self._given_rejected}); the geometry comes "
                    f"from {self._run.geometry_source} instead.", "calibration",
                    "Check that file (detector, energy, standard), or give the one used at the beamtime.",
                )
            return True
        if self._given_rejected:  # say why the person's own calibration was not used, not only that nothing fit
            self._attention(
                "calibration", f"The calibration given was not used ({self._given_rejected}), and no other "
                "calibration gave a good geometry.", "calibration",
                "Check that file (detector, energy, standard, pixel size), or give the one used at the beamtime.",
            )
        if not any(item["item"].startswith(("calibration", "X-ray energy", "pixel size")) for item in self._run.attention):
            self._attention(
                "calibration",
                "No calibration candidate gave a good geometry (see decisions for each one).",
                "calibration",
                "Name the calibration image or file used at the beamtime; the notes usually say which.",
            )
        return False

    def _first_fit(self, candidates: Iterable[dict]) -> bool:
        """Try ``candidates`` in order until one gives the geometry; stop when the person declines."""
        for candidate in candidates:
            decided = len(self._run.decisions)
            self.catalog.named_geometry = not candidate.get("searched")  # given, or named in the notes
            try:
                tried = self._try(candidate)
            finally:
                self.catalog.named_geometry = False
            if tried:
                if candidate.get("searched"):
                    self._found_by_search(candidate)
                return True
            if self._declined:
                return False
            if candidate.get("given"):
                last = self._run.decisions[-1] if len(self._run.decisions) > decided else None
                self._given_rejected = f"{last['decision']}: {last['why']}" if last else "see the other open items"
        return False

    def _name_tried(self, candidate: dict) -> None:
        """The "calibration candidates" decision shortened to the candidates tried up to the adopted one."""
        ranked, tried = getattr(self, "_ranked", None) or [], getattr(self, "_yielded", None) or []
        shown = _tried_only(ranked, tried, candidate) if ranked else None
        for decision in reversed(self._run.decisions):
            if decision["what"] == "calibration candidates":
                if shown is not None:
                    decision["decision"] = shown
                break

    def _found_by_search(self, candidate: dict) -> None:
        """One more decision for a calibration the search found and the run adopted: its full path and where it
        lies seen from the frame (the search's own words: "sibling folder calib", "folder data three levels up").
        Later frames of a batch that reuse the calibration say it again (``found_by_search`` of the record)."""
        path, place = str(candidate["path"]), str(candidate.get("folder") or "near the frame")
        self._name_tried(candidate)
        self._decide(SEARCHED, path, SEEN_FROM_FRAME.format(place=place))
        is_file = bool(candidate.get("file"))  # a ready .poni / .json, adopted as it is; an image was fitted here
        if is_file:
            self._searched_question(path, place)
        frame = Path(str(self._start_path or (self.catalog.results.status or {}).get("path") or "")).name
        self._run.calibration = {**(self._run.calibration or {}), "found_by_search": {"path": path, "place": place, "frame": frame, "file": is_file}}

    def _searched_question(self, path: str, place: str) -> None:
        """A calibration file nobody named (a ``.poni`` or GIMaP ``.json``, adopted without a check against a
        standard image), taken from another folder than the frame's (or one below it), is an open item with its
        path: only the person knows whether it belongs to this measurement."""
        frame = str(self._start_path or (self.catalog.results.status or {}).get("path") or "")
        if not beside_frame(frame, path):
            self._attention(SEARCHED_ITEM, SEARCHED_WHY.format(path=path, place=place), "calibration", SEARCHED_HINT)

    def _named(self) -> list[dict]:
        """The calibration given (``calibration``), then the calibration files the notes name: tried first."""
        given = [self.options.calibration] if self.options.calibration else []
        read_notes = not (given and self.options.confirm_external_calibration)
        noted = (self.catalog.named_calibration_files(self.options.notes)
                 if read_notes and self.options.notes and not self.recorded_calibration else [])
        paths = given + [path for path in noted if file_key(path) not in {file_key(item) for item in given}]
        if paths:
            self._decide("calibration candidates", ", ".join(Path(path).name for path in paths), NAMED)
        return [
            {"path": path, "standard_key": standard_from_name(Path(path).name), "given": index < len(given)}
            for index, path in enumerate(paths)
        ]

    def _recheck_energy(self, geometry: dict, source: str) -> bool:
        """A previous frame's wavelength override does not establish this frame's energy."""
        previous = energy_kev(geometry.get("wavelength_A"))
        if self._energy:
            return not previous or abs(previous - self._energy) > ENERGY_TOLERANCE * self._energy
        return source.partition(" [")[0].endswith(" keV used)")

    def _keep_profile(self, existing: dict) -> bool:
        name = existing.get("instrument_profile") or "saved"
        profile_pixel = (existing.get("pixel_size_um") or [None])[0]
        if self._pixel_given and profile_pixel and abs(profile_pixel - self._pixel) > 0.01 * profile_pixel:
            self._decide(
                "geometry", f"did not keep the instrument profile '{name}'",
                f"made for {profile_pixel:g} µm pixels, the given pixel size is {self._pixel:g} µm",
            )
            return False
        self._run.geometry_source = f"instrument profile '{name}'"
        if existing.get("calibration_origin") == OPENED_WITH_FRAMES:  # no search: the person opened it with the frames
            self._decide("geometry", OPENED_DECISION.format(name=name), OPENED_WHY)
        else:
            self._decide(
                "geometry", f"kept the instrument profile '{name}' this detector already has",
                KEPT_FOUND if existing.get("calibration_origin") == AUTOMATIC_SEARCH else KEPT_CHOSEN,
            )
        if self._incidence is not None:
            self._call("set_incidence_angle", {"degrees": self._incidence})
        elif not existing.get("incidence_deg"):
            self._incidence_missing()
        return True

    def _fittable(self, image: dict) -> bool:
        """A standard image GIMaP can fit: named like a supported standard, or named like no standard while the
        notes name the calibrant."""
        return bool(image.get("gimap_can_fit") or (
            self._noted_standard and not image.get("standard_key") and suffix(image["path"]) in READABLE_IMAGE_SUFFIXES
        ))

    def _candidates(self, tried: set) -> Iterator[dict]:
        """The automatic search: ready calibration files, then images of a standard (none tried already)."""
        self._ranked, self._yielded = [], []  # (this search's: ``_name_tried``)
        listing = self._call("find_calibration_files", {"max_results": 12})
        if listing is None:
            self._attention("calibration", "The folders around the frame could not be searched.", "calibration", "Name the calibration file.")
            return
        files = [dict(item, file=True) for item in listing.get("calibration_results", []) if file_key(item["path"]) not in tried]
        images = [item for item in listing.get("standard_images", []) if self._fittable(item) and file_key(item["path"]) not in tried]
        if self.options.confirm_external_calibration:
            if self._confirm_candidates(files):
                return
            files = [item for item in files if not self._repeats_json(item["path"])]
        files, images = files[:MAX_FILES], images[:MAX_IMAGES]
        if not files and not images:
            searched = len(listing.get("folders_searched", []))
            self._attention(
                "calibration",
                f"No calibration file and no image of a standard GIMaP can fit was found ({searched} folders searched).",
                "calibration",
                "An image of a standard taken with this detector (AgBH, LaB6, CeO2, a LaB6+CeO2 mixture, or Si, Au, "
                "Al2O3 or Cr2O3 named in its file name), or a .poni / GIMaP calibration file; a log or the beamtime "
                "notes usually name it.",
            )
        ranked = ", ".join(_placed(item) for item in files + images)  # the folder of each one not beside the frame
        if ranked:
            self._decide("calibration candidates", ranked, str(listing.get("ranking", "ranked by the search")))
            self._ranked = files + images  # (shortened to those tried once one is adopted: ``_found_by_search``)
        frame = str(self._start_path or (self.catalog.results.status or {}).get("path") or "")
        external = []
        for item in files + images:
            if self.options.confirm_external_calibration and not beside_frame(frame, item["path"]):
                external.append(str(Path(item["path"]).resolve()))
            else:
                self._yielded.append(item)  # tried, in this order (one outside the frame's folder may wait instead)
                yield dict(item, searched=True)
        if external:  # no local candidate worked; never call _try on an unconfirmed file or standard
            self._attention(SEARCHED_ITEM, "Calibration candidates outside the frame folder need confirmation.",
                            "calibration", "Choose the calibration for this measurement, then run again.")
            self._run.attention[-1]["candidates"] = list(dict.fromkeys(external))

    def _standard_for(self, candidate: dict, info: dict, name: str) -> str:
        """The standard to fit: the option, else the one calibrant the notes name, else the image's name, else
        compared (also when the notes and the name disagree)."""
        if self.options.standard:
            return self.options.standard
        from_name, noted = candidate.get("standard_key") or info.get("standard"), self._noted_standard
        if noted and from_name and from_name != noted:
            self._decide("calibration standard", f"compared ({name})", f"the notes name {noted}, the file name {from_name}")
            return "compare"
        if noted:
            self._decide("calibration standard", STANDARD_NAMES.get(noted, noted), "from the notes (the only calibrant they name)")
            return noted
        return from_name or "compare"

    def _try(self, candidate: dict) -> bool:
        path, name = candidate["path"], Path(candidate["path"]).name
        info = self._call("inspect_file", {"path": path})
        if info is None:
            self._decide("calibration", f"skipped {name}", "it could not be read")
            return False
        if info.get("insufficient_support"):
            self._decide("calibration", f"skipped {name}", "unverified ring assignments")
            raise UnverifiedCalibration
        frame = self.catalog.results.status or {}
        if candidate.get("file") or info.get("kind") in ("pyFAI calibration (.poni)", "GIMaP calibration"):
            searched = bool(candidate.get("searched"))
            # Test the detector shape in the bytes that supplied the geometry and SHA-256.
            check = dict(info, shape=info["poni_shape"]) if info.get("poni_shape") else info
            foreign = (searched_mismatch(path, check, frame) if searched else None) or shape_mismatch(path, check, frame)
            if foreign:  # made for another detector shape (stated, or that of the detector it names)
                self._decide("calibration", f"skipped {name}", foreign)
                return False
            used = self._use_file(path, name, info, frame)
            other = searched_other_energy(path, info, frame, self._energy) if used and searched else None
            if other:  # adopted (distance and centre hold), but never silently: a decision of its own
                self._decide("calibration", OTHER_ENERGY_DECISION.format(name=name), other)
            return used
        if info.get("kind") != "detector image":
            self._decide("calibration", f"skipped {name}", f"it is a {info.get('kind')} file, not a calibration")
            return False
        if info.get("same_detector_size_as_frame") is False:
            self._decide("calibration", f"skipped {name}", f"{info.get('shape')} pixels, the frame has {frame.get('shape')}: another detector")
            return False
        energy = info.get("energy_kev") or self._energy
        if not energy:
            stated = info.get("wavelength_angstrom")
            self._attention(
                "X-ray energy",
                HEADER_WAVELENGTH_UNCONFIRMED.format(name=name, wavelength=f"{float(stated):.6g}",
                                                     energy=f"{energy_kev(stated):.4g}") if stated else
                "Neither the images' headers, the options nor the notes give the energy; calibration needs it.",
                "energy_kev",
                "Beamtime notes or the logbook; never guess it: every q scales with the energy.",
            )
            return False
        standard = self._standard_for(candidate, info, name)
        arguments = {"path": path, "standard": standard, "energy_kev": float(energy)}
        if self._pixel and (self._pixel_given or not (info.get("pixel_size_um") or [None])[0]):
            arguments["pixel_size_um"] = self._pixel  # a pixel size given beats the image header
        fitted = self._call("calibrate_geometry", arguments)
        if fitted is None:
            failure = self._run.steps[-1]["summary"]
            self._decide("calibration", f"{name} ({standard}) failed", failure)
            if "pixel size" in failure.lower():
                self._attention(
                    "pixel size",
                    f"{name} has no pixel size in its header, so it cannot be calibrated.",
                    "pixel_size_um",
                    "The detector's pixel size: Pilatus 172 µm, Eiger 75 µm, Lambda 55 µm; the notes or the "
                    "detector name usually say which.",
                )
            return False
        if standard == "compare":
            verdict = str(fitted.get("verdict", ""))
            best = next((row for row in fitted.get("comparison", []) if row["calibration_index"] == fitted.get("best_calibration_index")), None)
            if best is None or not verdict.startswith(("clear", "probably")) or not str(best.get("assessment", "")).startswith(ACCEPTED):
                self._decide("calibration", f"rejected {name}", verdict or "no standard fitted")
                if verdict.startswith("ambiguous"):
                    self._attention("calibration standard", verdict, "standard", "The notes or the file name usually say which standard it is.")
                return False
            self._decide("calibration standard", str(best.get("standard")), verdict)
            index = int(fitted["best_calibration_index"])
        else:
            quality = str(fitted.get("assessment", ""))
            if not quality.startswith(ACCEPTED):
                self._decide("calibration", f"rejected {name} ({standard})", quality)
                return False
            index = int(fitted["calibration_index"])
        return self._use_calibration(index, f"{name}")

    def _use_calibration(self, index: int, origin: str) -> bool:
        result = self.catalog.results.calibrations[index]
        arguments: dict = {"source": "calibration", "calibration_index": index}
        fit_energy = result.get("energy_kev")
        if self._energy and fit_energy and abs(fit_energy - self._energy) > ENERGY_TOLERANCE * self._energy:
            # The calibrant was measured at another energy: its distance and centre hold, the frame's energy is used.
            arguments.update(frame_energy_kev=self._energy,
                             note=f"{origin} (calibrated at {fit_energy:g} keV; the frame's {self._energy:g} keV used)")
        if self._incidence is not None and not self._incidence_kept:
            arguments["incidence_deg"] = self._incidence
        if self._call("use_geometry", arguments) is None:
            self._decide("geometry", f"could not use {origin}", self._run.steps[-1]["summary"])
            return False
        self._run.calibration = result
        self._run.geometry_source = origin
        if result.get("from_file"):
            self._decide("geometry", f"from {origin}", "a saved calibration (not re-checked against a standard image)")
        else:
            self._decide("geometry", f"calibrated from {origin}", assessment(result))
        if self._incidence is None:
            self._incidence_missing()
        return True

    def _use_file(self, path: str, name: str, info: dict, frame: dict) -> bool:
        # inspect_file is rounded for conversation. Fetch the geometry from the same read for analysis.
        raw = self.catalog.inspected_geometry(path)
        if not raw:
            self._decide("calibration", f"skipped {name}", "not a readable calibration file")
            return False
        info = {**info, **raw, "energy_kev": energy_kev(raw.get("wavelength_angstrom")) or info.get("energy_kev")}
        header = frame.get("header") or {}
        frame_pixel = self._pixel if self._pixel_given else (header.get("pixel_size_um") or [None])[0]
        file_pixel = info.get("pixel_size_x_m")
        file_pixel = file_pixel * 1e6 if file_pixel else (info.get("pixel_size_um") or [None])[0]
        if frame_pixel and file_pixel and abs(file_pixel - frame_pixel) > 0.01 * frame_pixel:
            why = (
                f"made for {file_pixel:g} µm pixels, the given pixel size is {frame_pixel:g} µm" if self._pixel_given
                else f"made for {file_pixel:g} µm pixels, the frame has {frame_pixel:g} µm: another detector"
            )
            self._decide("calibration", f"skipped {name}", why)
            return False
        if info.get("shape") and frame.get("shape") and list(info["shape"]) != list(frame["shape"]):
            self._decide("calibration", f"skipped {name}", f"made for {info['shape']} pixels, the frame has {frame['shape']}")
            return False
        energy = self._energy or info.get("energy_kev")
        if not energy:
            self._attention("X-ray energy", f"{name} and the frame give no energy.", "energy_kev", "Beamtime notes or the logbook.")
            return False
        if not file_pixel and self._pixel_given:
            file_pixel = self._pixel
        values = file_geometry(path, info, file_pixel)
        arguments = {"source": "file", "path": path, "energy_kev": float(energy)}
        file_energy = info.get("energy_kev")
        if self._energy and file_energy and abs(file_energy - self._energy) > ENERGY_TOLERANCE * self._energy:
            # Measured at another energy: the distance and centre hold, the frame's energy is used.
            arguments.update(frame_energy_kev=self._energy,
                             note=f"{name} (made at {file_energy:g} keV; the frame's {self._energy:g} keV used)")
        if file_pixel and self._pixel_given and not raw.get("pixel_size_x_m"):
            arguments["pixel_size_um"] = float(file_pixel)
        if self._incidence is not None and not self._incidence_kept:
            arguments["incidence_deg"] = self._incidence
        if self._call("use_geometry", arguments) is None:
            self._decide("geometry", f"could not use {name}", self._run.steps[-1]["summary"])
            return False
        self._run.geometry_source = name
        self._run.calibration = {**values, "calibration_file": path}
        why = str(info.get("assessment") or info.get("kind"))
        if info.get("comments"):
            why = FILE_COMMENTS.format(why=why, comments=" · ".join(info["comments"]))
        self._decide("geometry", f"from {name}", why)
        if self._incidence is None:
            self._incidence_missing()
        return True


FILE_COMMENTS = "{why}; the file's own comments: {comments}"


def _tried_only(ranked: list, tried: list, used: dict) -> Optional[str]:
    """The candidates tried up to the one adopted, and how many of the others listed were not needed (``None``: the
    adopted one is not among those tried)."""
    keys = [file_key(item["path"]) for item in tried]
    if file_key(used["path"]) not in keys:
        return None
    upto = tried[:keys.index(file_key(used["path"])) + 1]
    names, rest = ", ".join(_placed(item) for item in upto), len(ranked) - len(upto)
    return names if rest <= 0 else UNTRIED.format(names=names, n=rest)


def _placed(item: dict) -> str:
    """A searched candidate's name, with where it lies when that is not the frame's folder or one below it."""
    name, place = Path(item["path"]).name, str(item.get("folder") or "")
    return name if not place or place.startswith("same folder") else f"{name} ({place})"


__all__ = ["ACCEPTED", "FILE_COMMENTS", "GeometryStepsMixin", "MAX_FILES", "MAX_IMAGES", "DISTANCE_KEPT",
           "OPENED_DECISION", "OPENED_WHY", "SEARCHED", "UNTRIED", "TILT_HINT", "TILT_ITEM", "TILT_SMALL",
           "TILT_WHY", "ROTATION_HINT", "ROTATION_ITEM", "ROTATION_WHY", "rotation_entry", "tilt_entry"]
