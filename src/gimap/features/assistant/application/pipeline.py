"""The standard procedure in code, GIWAXS or GISAXS: a baseline any agent (or script) can start from.

``StandardPipeline`` drives the assistant's own tools, so the numbers are the
ones Process with AI and Run Automatic Analysis report, in a fixed order:
status → geometry → frames → the technique → for GIWAXS peaks, in-/out-of-plane,
ring orientation and crystallite size; for GISAXS the cut, symmetry, halves,
spacing and fit (``GisaxsProcedureMixin``). Every routine decision is taken the
same way each time and recorded with its reason (``decisions``).  What code
cannot decide — a value only the notes or the person know, a calibration that is
not good enough, a judgement such as the GISAXS model — goes into
``needs_attention`` with the option that supplies it (if any).

The decisions are defaults, not limits: an agent that can do more revisits
them with the other tools (another frame, another ring, custom sectors).
Nothing is written next to the data.
"""

from __future__ import annotations

import time
from pathlib import Path
from dataclasses import dataclass, field, replace
from typing import Callable, Optional

from src.gimap.shared.geometry.header_check import incidence_evidence
from src.gimap.shared.numbers import format_number
from src.gimap.shared.radial_peaks import rings_not_spikes

from ..domain import AT_EDGE, MAX_PEAKS, caveat, conflicting_energies, energy_from_notes, incidence_from_notes, pixel_size_from_notes
from ..domain import reliable as is_reliable
from ..domain.notes import calibrants_in_notes
from .gisaxs_procedure import GisaxsProcedureMixin
from .automatic_recipe import automatic_recipe
from .giwaxs_decisions import (
    RING_PRESENT,
    RINGS_ITEM,
    RINGS_KEPT,
    RINGS_KEPT_ONE,
    RINGS_KEPT_WHY,
    correction_spread_decision,
    flat_field_decision,
    horizon_decision,
    peak_cap_decision,
    refraction_decision,
    texture_rule_decision,
    uncertainty_decision,
)
from .models import ToolCall
from .peak_status import FAILED as SEARCH_FAILED, RETRY, problem_text, search_record
from .calibration_match import UnverifiedCalibration
from .known_peak_step import known_peak_distance
from .pipeline_geometry import GeometryStepsMixin
from .pipeline_layers import LayerStepsMixin
from .pipeline_sectors import SectorPeakStepsMixin
from .pipeline_phases import PhaseStepsMixin
from .pipeline_progress import FrameChanged, PipelineStopped, frame_changed, same_file
from .pipeline_report import calibration_quality, compact_report
from .pipeline_roll import FRAME_SOURCE, choose_frame_angles, frame_entered_why
from .powder_procedure import PowderProcedureMixin
from .pipeline_rows import peak_rows as _peak_rows
from .pipeline_rows import header_values, peak_search as _peak_search
from .pipeline_rows import ring_row as _ring_row
from .giwaxs_checks import (ABSORPTION_HINT, ABSORPTION_ITEM, BELOW_CRITICAL_HINT, BELOW_CRITICAL_ITEM,
                            PEAK_EDGE_HINT, PEAK_EDGE_ITEM, REFRACTION_ITEM, REFRACTION_OPTION, SATURATION_HINT,
                            SATURATION_ITEM, absorption_check, below_critical_check, peak_edge_checks,
                            refraction_check, refraction_hint, saturation_check, saturation_decision,
                            default_critical_check)
from .ring_frames import transmission_rings
from .transmission_procedure import TRANSMISSION, TransmissionProcedureMixin
from .run_record import exact_calibration
from .tools import ToolCatalog, clean, results_payload

SERIES_SUM = 10
"""Frames summed for the state of a series at most: the last ten show the final state of an in-situ run."""
SERIES_FRACTION = 5
"""A default sum never covers more than the last fifth of a series: a short series is not summed whole and
called its final state (of ten frames the last two are summed, of fewer than ten the last one alone)."""
TECHNIQUES = ("gisaxs", "giwaxs")
DETECTABLE = (*TECHNIQUES, TRANSMISSION)
"""What Analyze's Auto can take a frame as, and the mode a person can choose there (SAXS: ``transmission``)."""
TECHNIQUE_WORDS = {"gisaxs": "GISAXS", "giwaxs": "GIWAXS", TRANSMISSION: "SAXS (transmission)"}
FORCED = "forced: the technique was given (--technique, technique=)"
DETECTED = "detected: GIMaP's Auto detection classified the frame once the geometry was applied"
CHOSEN = "the mode chosen in Analyze"
DEFAULT = "the default while Analyze is on Auto"
FALLBACK = "Auto could not classify the frame, so GIWAXS was assumed"
FULL_PRECISION = 15
"""Significant digits of the geometry and the calibration in a report's record (the values as applied)."""
AUTOMATIC = "automatic analysis"
"""Who chose the geometry of a run of the standard procedure (the instrument profile's source): code, not the AI."""
NO_GEOMETRY = "no geometry: Auto tells GISAXS from GIWAXS only once a geometry is applied"
"""Why the ``technique`` decision is what it is (the report's Decisions)."""
SWITCHED = (
    "the automatic detection chose otherwise; this is the GIWAXS procedure (choose GISAXS in Analyze, "
    "or --technique gisaxs, for the GISAXS one)"
)
FROM_COMMAND_BAR = "from Analyze's command bar (the αi set there holds for every frame until it is changed)"
REPLACES_COMMAND_BAR = {
    "given": "from given; it replaces the {value}° set in Analyze's command bar",
    "the notes": "from the notes; it replaces the {value}° set in Analyze's command bar",
}
"""Why αi is what it is when Analyze already has one set by hand (or by ``set_incidence_angle``): Analyze uses a
value set there instead of the instrument profile's, so the run takes it, or sets the value it was given there."""


ONE_FRAME_FILES = ("{n} files of one frame each are listed, and the run analyses the frame shown; for the final state "
                   "of a series, sum its last files first (Data ▸ Sum last files…) and run again")
"""Why a run over a list of one-frame files answers for one of them (a file with many frames: ``default_sum``)."""


def default_sum(total: int) -> int:
    """Frames summed by default for the final state of a series of ``total`` frames."""
    return max(1, min(SERIES_SUM, int(total) // SERIES_FRACTION))


def frames_reason(total: int, count: int, *, asked_frame: bool, asked_sum: bool) -> str:
    """Why ``count`` frames of a series of ``total`` are analysed: what was asked for, else what the last
    frames of a series of this length are (the ``frames`` decision of a report)."""
    if asked_frame:
        if asked_sum and count >= total > 1:  # a block is moved to end at the last frame: it is all frames
            return f"as asked: all {total} frames are summed, so this is the whole series, not one state of it"
        return "as asked" if asked_sum or count == 1 else (
            f"the frame as asked; {count} frames are summed from it by default (sum_frames=1 or --sum 1: "
            "that frame alone)"
        )
    if asked_sum:
        return (
            f"as asked: all {total} frames are summed, so this is the whole series, not its final state"
            if count >= total else f"as asked: the last {count} of {total} frames are summed"
        )
    series = f"a series of {total} frames (an in-situ run or a scan): "
    if count == 1:
        return series + (
            "the last frame shows the final state; it is not summed with earlier frames, which may show "
            "earlier states (sum_frames=N or --sum N sums the last N); frame 1 shows the start"
        )
    short = "" if count == SERIES_SUM else " (the last fifth of the series, so that earlier states are not mixed in)"
    return series + f"the last frames show the final state, summed for statistics{short}; frame 1 shows the start"


@dataclass(frozen=True)
class PipelineOptions:
    calibration: Optional[str] = None
    """A calibration file (.poni, GIMaP calibration) or an image of a standard, tried first; then the
    calibration files the notes name, the instrument profile and the automatic search."""
    standard: Optional[str] = None
    """The standard an image shows (``SUPPORTED_STANDARDS``); None: the one calibrant the notes name,
    else from the image's name, else compared (also when the notes and the name disagree)."""
    energy_kev: Optional[float] = None
    incidence_deg: Optional[float] = None
    critical_angle_deg: Optional[float] = None
    """The film's critical angle (°): q_z is then corrected for refraction (``None``: kinematic q_z)."""
    known_peak_d: Optional[float] = None
    """d-spacing (Å) of one GIWAXS reflection whose value is known: the distance is set from it (``known_peak_step``)."""
    known_peak_max_change: Optional[float] = None
    """Largest change of the distance (%) the known peak may make (default: 3 % of a calibrated distance, else 10 %)."""
    pixel_size_um: Optional[float] = None
    """Detector pixel size (µm): the person's statement, used even when the image header gives another
    (the decision names both)."""
    frame: Optional[int] = None
    """1-based frame of a series, negative from the end; None: the last frames (the final state)."""
    sum_frames: Optional[int] = None
    """Frames summed from ``frame`` on; None: ``default_sum`` (the last fifth of the series, at most ten)."""
    rings: int = 3
    """How many of the strongest reliable peaks get an orientation distribution and a size."""
    max_peaks: int = MAX_PEAKS
    """Candidate peaks fitted at most, the most prominent first (a Decisions line says when more qualified)."""
    ring_q: Optional[float] = None
    """A ring the person asked about (Å⁻¹): analysed as well, whatever its strength."""
    recalibrate: bool = False
    """Calibrate even when the detector already has an instrument profile."""
    notes: str = ""
    """Free text from the person (beamtime notes): αi, the energy and the pixel size (each when the notes give
    exactly one), the calibrant (when they name exactly one) and calibration files named in it are used."""
    geometry: Optional[dict] = None
    """A calibration result from an earlier frame of the same detector (a batch of samples)."""
    stop_after_geometry: bool = False
    """Only find and check the geometry (``Find Calibration Automatically``)."""
    technique: Optional[str] = None
    """``gisaxs`` or ``giwaxs`` forces that procedure; ``None``: the mode chosen in Analyze, else (Auto) see
    ``follow_detection``."""
    follow_detection: bool = False
    """With Analyze on Auto and no technique: the technique Auto detects once the geometry is applied (Run
    Automatic Analysis, the command line, MCP); GIWAXS, flagged in needs_attention, when Auto cannot classify
    the frame. Off: GIWAXS (Process with AI names its technique)."""
    fit: bool = True
    """GISAXS: fit the horizontal cut when a fitter is available."""
    phases: tuple = ()
    """GIWAXS: phases to assign the rings to, CIF files or ``{"cell", "orientation", "indices"}`` (``--phase``); they
    replace those of Analyze's Phases window, whose phases are used otherwise."""
    orientation_min_exit_deg: Optional[float] = None
    """Override the minimum pixel exit angle for GIWAXS orientation. None keeps the Analyze setting."""
    sample_roll_deg: Optional[float] = None
    """An explicit rotation about the incident beam. None allows measurement on this frame."""
    keep_incidence: bool = False
    """Keep the nominal αi even when the frame measurement differs by more than 3σ."""
    yoneda_critical_deg: Optional[float] = None
    """Known film or substrate critical angle for identifying a GISAXS band, independent of q refraction."""
    yoneda_material: Optional[str] = None
    """Material assigned to the GISAXS band when no explicit numeric αc is given."""
    substrate: Optional[dict | str] = None
    """Substrate of this GISAXS sample, as a material key or an optical-constants record at the cut's wavelength."""
    particle_shape: Optional[str] = None
    """GISAXS: the particles' shape as the person knows it (``sphere``, ``vertical_cylinder``): the cut is fitted with
    one population of that shape, with or without a paracrystal. None: the network chooses the composition."""
    notes_source: Optional[dict] = None
    """Identity of the original bytes when the notes were read from a file."""
    assume_fibre_normal: bool = False
    """Allow ring symmetry to supply roll when the user identifies the fibre axis as the surface normal."""
    confirm_external_calibration: bool = False
    """Interactive analysis requires a choice for multiple calibrations or a search outside the frame directory."""


@dataclass
class _Run:
    ok: bool = False
    steps: list = field(default_factory=list)
    decisions: list = field(default_factory=list)
    attention: list = field(default_factory=list)
    calibration: Optional[dict] = None
    geometry_source: str = ""
    strongest_ring_index: Optional[int] = None
    stopped: Optional[str] = None
    """The step that was not started because a stop was requested, or that Stop cut short (``stopped_during``);
    ``None``: ran to the end."""
    stopped_during: bool = False
    failed: Optional[str] = None
    """Why the run failed (the frame changed, the peak search broke); ``None`` otherwise."""


class StandardPipeline(GeometryStepsMixin, GisaxsProcedureMixin, LayerStepsMixin, PhaseStepsMixin, SectorPeakStepsMixin,
                       TransmissionProcedureMixin, PowderProcedureMixin):
    def __init__(
        self,
        catalog: ToolCatalog,
        options: PipelineOptions = PipelineOptions(),
        progress: Callable[[str], None] = lambda _text: None,
        *,
        stop=None,
        events: Optional[Callable[[dict], None]] = None,
        recorded_calibration: bool = False,
    ):
        """``stop``: a ``threading.Event``; set, the run ends before the next tool call, or within a step that asks
        for it (``ToolCatalog.cancelled``: calibration, the fit), and reports what it found so far. ``events``: called with ``{"state": "start" | "done", "tool", …}`` around each call."""
        self.catalog = catalog
        self.options = options
        self.progress = progress
        self.stop = stop
        self.events = events
        self.recorded_calibration = recorded_calibration
        self._run = _Run()
        self._energy: Optional[float] = None
        self._incidence: Optional[float] = None
        self._incidence_source = None
        self._incidence_kept = False  # αi is Analyze's command-bar value: never written into a profile
        self._incidence_suggestion: Optional[float] = None  # the last session's αi, set with another profile
        self._pixel: Optional[float] = None
        self._pixel_given = False
        """The pixel size is the person's (``pixel_size_um``): it beats image headers, files and profiles."""
        self._noted_standard: Optional[str] = None
        """The one calibrant the notes name."""
        self._given_rejected: Optional[str] = None
        """Why the calibration given (``calibration``) was not used, when another geometry was."""
        self._declined = False
        self._procedure = "giwaxs"
        self._start_path: Optional[str] = None
        """The file the run started on (its first ``get_status``): the report's ``frame``."""
        self._frame_status: Optional[dict] = None
        """The last status of that file: the report describes it even when the frame changed."""

    @property
    def calibration(self) -> Optional[dict]:
        """The calibration the run used (full precision), for later frames of the same detector."""
        return self._run.calibration

    # -- bookkeeping -----------------------------------------------------------------

    def _call(self, name: str, arguments: Optional[dict] = None) -> Optional[dict]:
        arguments = arguments or {}
        if self.stop is not None and self.stop.is_set():
            raise PipelineStopped(name)
        index = len(self._run.steps) + 1
        if self.events is not None:
            self.events({"state": "start", "tool": name, "arguments": dict(arguments), "index": index})
        started = time.monotonic()
        outcome = self.catalog.execute(ToolCall(f"p{index}", name, arguments))
        if outcome.is_error and self.stop is not None and self.stop.is_set():
            raise PipelineStopped(name, during=True)  # Stop cut the step short (a fit asks between its rounds)
        self._run.steps.append({"tool": name, "arguments": arguments, "summary": outcome.summary, "error": outcome.is_error})
        if self.events is not None:
            self.events({
                "state": "done", "tool": name, "arguments": dict(arguments), "index": index,
                "summary": outcome.summary, "error": outcome.is_error, "seconds": time.monotonic() - started,
            })
        self.progress(f"{name}: {outcome.summary}")
        data = outcome.data if isinstance(outcome.data, dict) else {}
        self._same_frame(data)
        if outcome.is_error:
            return None
        if data.get("declined"):  # the person said no: not done, and not asked again in this run
            self._declined = True
            self._decide("declined", name, str(data.get("message", "the person declined")))
            return None
        return data

    def _same_frame(self, data: dict) -> None:
        """End the run when Analyze no longer shows the file it started on (Analyze cleared, a project opened):
        a workbench that refused to act on another file says so (``frame_changed``), a new status names
        another file or none (Analyze cleared)."""
        if self._start_path is None:
            return
        if data.get("frame_changed"):
            raise FrameChanged(str(data.get("error") or frame_changed(self._start_path, None)))
        status = self.catalog.results.status
        if status is None or status is self._frame_status:  # no new status since the last check
            return
        if not same_file(status.get("path"), self._start_path):
            raise frame_changed(self._start_path, status.get("path"))
        self._frame_status = status

    def _refraction(self) -> None:
        """The film's critical angle given to the run: Analyze corrects q_z for refraction from here on (the
        report's *q* decision says so, ``refraction_decision``)."""
        value = self.options.critical_angle_deg
        if value is None:
            return
        if not 0.0 < float(value) < 2.0:
            self._attention("refraction", f"The critical angle {float(value):g}° is not between 0 and 2°.", None,
                            "Give the film's critical angle in degrees, e.g. 0.15.")
            return
        workbench = getattr(self.catalog, "workbench", None)
        if workbench is None or not hasattr(workbench, "set_critical_angle"):
            return
        status = workbench.set_critical_angle(float(value))
        if isinstance(status, dict):
            self.catalog.results.status = status

    def _decide(self, what: str, decision: str, why: str) -> None:
        self._run.decisions.append({"what": what, "decision": decision, "why": why})

    def _attention(self, item: str, why: str, option: Optional[str], hint: str) -> None:
        entry = {"item": item, "why": why, "option": option, "hint": hint}
        if entry not in self._run.attention:  # e.g. the same missing energy for every image tried
            self._run.attention.append(entry)

    # -- the procedure ---------------------------------------------------------------

    def run(self) -> dict:
        """The whole procedure; a stop request ends it between two steps with what was found so far, and a
        frame that changed (Analyze shows another file than the run's) ends it as a failure (``failed``). A geometry
        it applies is saved as made by the "automatic analysis", not by the AI (``CalibrationToolsMixin.actor``)."""
        actor = getattr(self.catalog, "actor", None)
        self.catalog.actor = AUTOMATIC
        try:
            return self._procedure_run()
        except PipelineStopped as stopped:
            self._run.stopped = str(stopped) or "the next step"
            self._run.stopped_during = bool(getattr(stopped, "during", False))
            self._decide("stopped", f"{'during' if self._run.stopped_during else 'before'} {self._run.stopped}",
                         "the person pressed Stop; the results so far are kept")
            return self._report()
        except FrameChanged as changed:
            self._run.ok, self._run.failed = False, str(changed)
            self.catalog.results.status = self._frame_status  # the report describes the file the run started on
            self._decide("frame", "the run ended", f"{changed}; nothing more was done")
            self._attention("frame", f"{changed}.", None, "Show that file in Analyze again and run the analysis again.")
            return self._report()
        finally:
            self.catalog.actor = actor or "assistant"

    def _procedure_run(self) -> dict:
        # A reused headless session may still have the previous run's peak and ring measurements.
        results = self.catalog.results
        results.peak_searches.pop("radial", None)
        results.sector_rows = ()
        results.rings.clear()
        results.sizes.clear()
        status = self._call("get_status") or {}
        self._start_path, self._frame_status = status.get("path"), self.catalog.results.status
        if not status.get("path"):
            self._attention("frame", "No detector image is open.", None, "Give the path of a detector image.")
            return self._report()
        if status.get("measurement") is None and status.get("message") and not status.get("frames"):
            self._attention("frame", str(status["message"]), None, "Check that GIMaP can read this file.")
            return self._report()
        snapshot = getattr(getattr(self.catalog, "workbench", None), "automatic_state", None)
        initial = snapshot(True) if snapshot else None
        self._values(status)
        if self.options.confirm_external_calibration and not self._energy and conflicting_energies(self.options.notes):
            self._attention("X-ray energy", "The notes give different energies.", "energy_kev",
                            "Enter the acquisition energy in keV, then run again.")
            return self._report()
        try:
            resolved = self._geometry(status)
        except UnverifiedCalibration:
            if self._given_rejected:  # (the search stopped after it: why the person's own file was not used)
                self._attention(
                    "calibration", f"The calibration given was not used ({self._given_rejected}), and no other "
                    "calibration gave a good geometry.", "calibration",
                    "Check that file (detector, energy, standard, pixel size), or give the one used at the beamtime.",
                )
            self._attention("calibration", "Unverified calibration. Fewer than two rings were confirmed.",
                            "calibration", "Choose a verified calibration or repeat the standard measurement.")
            return self._report()
        if not resolved:
            options = self.options
            if options.technique is None and options.follow_detection and not options.stop_after_geometry:
                self._decide("technique", "none", NO_GEOMETRY)
            return self._report()
        self._incidence_in_use()
        self._refraction()
        self._flat_detector()
        if self.options.stop_after_geometry:
            self._incidence_worded_for((self.catalog.results.status or {}).get("measurement"))  # what Auto reads it as
            self._run.ok = True
            return self._report()
        self._frames()
        status = self.catalog.results.status or {}
        kind = status.get("measurement")
        technique, why = self._technique(status)
        self._incidence_worded_for(technique)
        named = TECHNIQUE_WORDS[technique]
        self._decide("technique", named, why)
        if kind != technique:
            if self._call("set_measurement_mode", {"mode": technique}) is None:
                self._attention(
                    "measurement", f"GIMaP reduces this frame as {kind} and could not switch to {named}.",
                    None, "Check the frame in the GUI.",
                )
                return self._report()
            self._decide("measurement", f"switched from {kind or 'no reduction'} to {named}",
                         SWITCHED if why == DEFAULT else why)
        self._procedure = technique
        known_peak_distance(self, technique)
        if technique == TRANSMISSION:
            known_incidence = self._incidence is not None or (status.get("header") or {}).get("incidence_deg") is not None
            rings = transmission_rings(self.catalog.workbench, status, known_incidence)
            if rings:  # sharp complete rings are a powder or calibrant: their peaks are what it gives
                self._analyse_powder(rings)
            else:
                self._analyse_transmission()
        elif technique == "gisaxs":
            self._analyse_gisaxs()
        else:
            choose_frame_angles(self)
            self._analyse()
        self._run.ok = True
        report = self._report()
        if initial is not None:
            report["reproduction"] = automatic_recipe(report, self.options, initial, snapshot(False))
            if prediction := self.catalog.results.gisaxs.get("prediction"):
                report["reproduction"]["predict"] = prediction
        return report

    def _technique(self, status: dict) -> tuple[str, str]:
        """The procedure to run and why: the technique given, the mode chosen in Analyze, what Auto detected
        (``follow_detection``) or GIWAXS — flagged when Auto was to be followed but could not classify the frame."""
        options, mode, kind = self.options, status.get("mode"), status.get("measurement")
        detected = kind if kind in DETECTABLE and mode not in DETECTABLE else None
        if options.technique:
            return options.technique, DETECTED if options.follow_detection and detected == options.technique else FORCED
        if mode in DETECTABLE:  # SAXS chosen in Analyze is "transmission"
            return mode, CHOSEN
        if not options.follow_detection:
            return "giwaxs", DEFAULT
        if detected:
            return detected, DETECTED
        self._attention(
            "technique", f"GIMaP's Auto detection could not classify this frame ({kind or 'no reduction'}), so the "
            "GIWAXS procedure ran.", "technique",
            "Give the technique (GIWAXS or GISAXS); the notes or the set-up (detector distance) say which.",
        )
        return "giwaxs", FALLBACK

    def _values(self, status: dict) -> None:
        options, header = self.options, status.get("header") or {}
        for value, source in (
            (options.energy_kev, "given"),
            (header.get("energy_kev"), "the image header"),
            (energy_from_notes(options.notes), "the notes"),
        ):
            if value:
                self._energy = float(value)
                self._decide("energy", f"{self._energy:g} keV", f"from {source}")
                break
        # αi set in Analyze's command bar (by hand, or set_incidence_angle) is what Analyze uses instead of the
        # profile's: the run takes it when neither the options nor the notes give one, and never asks for αi then.
        override = status.get("incidence_override")
        self._incidence_suggestion = status.get("incidence_suggestion")
        noted = incidence_from_notes(options.notes)
        # The frame estimate entered in Analyze (Use frame αi) answers the run's own question on αi: it beats the
        # notes, whose angle it was entered against, but not an angle given for this run.
        from_frame = override is not None and status.get("incidence_override_source") == FRAME_SOURCE
        order = ((options.incidence_deg, "given"), (override, None), (noted, "the notes")) if from_frame else (
            (options.incidence_deg, "given"), (noted, "the notes"), (override, None))
        for value, source in order:
            if value is not None:
                self._incidence, self._incidence_kept = float(value), source is None
                self._incidence_source = source or (FRAME_SOURCE if from_frame else "Analyze command bar")
                why = (frame_entered_why(status.get("incidence_replaced")) if from_frame else FROM_COMMAND_BAR) \
                    if source is None else f"from {source}"
                if source is not None and override is not None and abs(float(override) - self._incidence) > 1e-9:
                    why = REPLACES_COMMAND_BAR[source].format(value=f"{float(override):g}")
                self._decide("incidence angle", f"αi = {self._incidence:g}°", why)
                break
        header_pixel = (header.get("pixel_size_um") or [None])[0]
        noted = pixel_size_from_notes(options.notes)
        if options.pixel_size_um:  # the person's statement: it beats the header
            self._pixel, self._pixel_given = float(options.pixel_size_um), True
            why = "from given (the image header has none)" if not header_pixel else (
                f"given; the image header says {header_pixel:g} µm, the given value is used"
                if abs(header_pixel - self._pixel) > 0.01 * header_pixel else "from given (the image header agrees)"
            )
            self._decide("pixel size", f"{self._pixel:g} µm", why)
        elif noted and not header_pixel:
            self._pixel = float(noted)
            self._decide("pixel size", f"{self._pixel:g} µm", "from the notes (the image header has none)")
        calibrants = calibrants_in_notes(options.notes)
        if len(calibrants) == 1:
            self._noted_standard = calibrants[0]
        elif calibrants and not options.standard:
            self._decide("calibration standard", "none from the notes", f"the notes name {len(calibrants)}: {', '.join(calibrants)}")

    def _frames(self) -> None:
        status = self.catalog.results.status or {}
        total = int(status.get("frames") or 1)
        if total <= 1:
            listed = int(status.get("files_listed") or 1)
            if listed > 1:  # one-frame files: a series to the eye, analysed one at a time
                self._decide("frames", f"the frame shown, {Path(str(status.get('path') or '')).name}",
                             ONE_FRAME_FILES.format(n=listed))
            return
        frame = -1 if self.options.frame is None else int(self.options.frame)
        count = self.options.sum_frames or default_sum(total)
        if self._call("set_frame", {"frame": frame, "sum": count}) is None:
            return
        why = frames_reason(
            total, min(int(count), total),
            asked_frame=self.options.frame is not None, asked_sum=bool(self.options.sum_frames),
        )
        self._decide("frames", self._run.steps[-1]["summary"], why)

    def _analyse(self) -> None:
        status = self.catalog.results.status or {}
        self._run.decisions.append(refraction_decision(status.get("geometry"), given=self._incidence is not None,
                                                      incidence_measurement=status.get("incidence_measurement")))
        self._phases_given()
        if self.options.orientation_min_exit_deg is not None:
            self.catalog.results.status = self.catalog.workbench.set_orientation_min_exit(self.options.orientation_min_exit_deg)
        flat = flat_field_decision(status)
        if flat is not None:
            self._run.decisions.append(flat)
        self._layers = []
        search = self._radial_peaks()
        if search is None:
            return
        if not search.peaks:
            self._decide("peaks", "none", search.reason)
            self._assign(search)
            self._fit_crystal_orientation()
            self._refine_cells()
            return
        self._run.decisions.append(uncertainty_decision(status.get("error_model"), corrections=status.get("corrections")))
        uncorrected = correction_spread_decision(status)
        if uncorrected is not None:
            self._run.decisions.append(uncorrected)
        search = self._rings_not_spikes(search)
        added = self._sector_peaks(search)
        self._assign(replace(search, peaks=tuple(sorted([*search.peaks, *(item.peak for item in added)],
                                                        key=lambda peak: peak.q))) if added else search)
        self._call("compare_sectors")
        self._layer_periods(search)
        reliable = [peak for peak in search.peaks if is_reliable(peak)]  # no caveat, not cut off at the end of the data
        chosen = sorted(reliable, key=lambda peak: -peak.area)[: max(0, int(self.options.rings))]
        skipped = [f"{format_number(p.q, p.q_err, value_only=True)} ({(caveat(p) or AT_EDGE).split(':')[0]})"
                   for p in search.peaks if not is_reliable(p)]
        centres_shown = [format_number(p.q, p.q_err, value_only=True) for p in sorted(chosen, key=lambda p: p.q)]
        self._decide(
            "rings analysed", ", ".join(centres_shown) or "none",
            "eligible peaks ranked by fitted area (check fit warnings separately)" + (f"; not analysed: {', '.join(skipped)}" if skipped else ""),
        )
        centres = [float(peak.q) for peak in chosen]
        asked = self.options.ring_q
        if asked and not any(abs(peak.q - asked) <= 0.5 * peak.fwhm for peak in chosen):
            centres.append(float(asked))
            self._decide("requested ring", f"q ≈ {asked:g} Å⁻¹", "the person asked for it")
        for q in sorted(centres):
            if self._call("ring_orientation", {"q_center": q}) is not None:
                if chosen and q == chosen[0].q:
                    self._run.strongest_ring_index = len(self.catalog.results.rings) - 1
                self._pole()
                absorption = absorption_check(self.catalog.results.rings[-1])
                if absorption:
                    self._attention(ABSORPTION_ITEM, absorption, None, ABSORPTION_HINT)
            if any(abs(peak.q - q) <= 0.5 * peak.fwhm for peak in reliable):
                self._call("crystallite_size", {"q_center": q})
        for item in added:  # (rings too, on the background of the halo under them; their size from the sector curve)
            if self._call("ring_orientation", {"q_center": float(item.peak.q)}) is not None:
                self._pole()
                absorption = absorption_check(self.catalog.results.rings[-1])
                if absorption:
                    self._attention(ABSORPTION_ITEM, absorption, None, ABSORPTION_HINT)
            self._call("crystallite_size", {"q_center": float(item.peak.q), "curve": item.curve})
        self._ring_on_screen(asked)
        measurement = status.get("incidence_measurement")
        below = below_critical_check(status.get("geometry"), measurement)
        if below:  # (αc given above αi: the incident term is gone, which an αi that is off explains better)
            self._attention(BELOW_CRITICAL_ITEM, below, None, BELOW_CRITICAL_HINT)
        refraction = (default_critical_check(status.get("geometry"))
                      or refraction_check(status.get("geometry"), min((peak.q for peak in reliable), default=None),
                                          measurement))
        if refraction:
            self._attention(REFRACTION_ITEM, refraction, REFRACTION_OPTION, refraction_hint(status.get("geometry")))
        rings = self.catalog.results.rings
        for decision in (texture_rule_decision(rings), horizon_decision(rings)):
            if decision is not None:
                self._run.decisions.append(decision)
        self._fit_crystal_orientation()
        self._refine_cells()

    def _radial_peaks(self):
        """The peaks of the radial I(q) (``find_peaks``), at most ``max_peaks``; ``None``, said in the decisions, when
        the search failed or had too few points."""
        cap = max(1, int(self.options.max_peaks))
        args = {"curve": "radial"} if cap == MAX_PEAKS else {"curve": "radial", "max_peaks": cap}
        if self._call("find_peaks", args) is None:
            self.catalog.results.peak_searches.pop("radial", None)
        search = self.catalog.results.peak_searches.get("radial")
        if problem := problem_text(search_record(search)):
            self._decide("peaks", "failed" if search is None else "skipped", problem)
            if search is None:  # a broken calculation fails the frame (exit 1); too few points is a result (exit 0)
                self._run.failed = problem
                self._attention("peak search", problem, None, RETRY)
            return None
        capped = peak_cap_decision(search, cap)
        if capped is not None:
            self._run.decisions.append(capped)
        return search

    def _ring_on_screen(self, asked) -> None:
        """Leave I(χ) on the ring the person asked for, else on the strongest ring analysed (the one the report leads
        with), not on the last one fitted: Results ▸ Orientation and Batch Export start from the ring on screen."""
        rings = self.catalog.results.rings
        index = next((number for number, ring in enumerate(rings)
                      if asked and min(ring.q_window) <= asked <= max(ring.q_window)), self._run.strongest_ring_index)
        if index is None or not 0 <= index < len(rings) - 1:
            return  # (the last ring fitted is already on screen)
        low, high = sorted(float(value) for value in rings[index].q_window)
        self.catalog.results.status = self.catalog.workbench.set_chi_window(low, high)

    def _rings_not_spikes(self, search):
        """The pixel checks of the search's peaks (``_peak_pixels``), then the search with the spikes that run round
        their ring taken as rings (``rings_not_spikes``), said in the decisions."""
        self._peak_pixels(search.peaks)
        rows = self.catalog.results.peak_pixels

        def runs_round(peak) -> bool:
            row = min(rows, key=lambda item: abs(item["q"] - peak.q), default=None)
            return (row is not None and abs(row["q"] - peak.q) <= 0.5 * peak.fwhm
                    and float(row.get("ring_presence") or 0.0) >= RING_PRESENT)

        cleared = rings_not_spikes(search, runs_round)
        if cleared is not search:
            self.catalog.results.peak_searches["radial"] = cleared
            kept = sum("spike" in before.flags and "spike" not in after.flags
                       for before, after in zip(search.peaks, cleared.peaks))
            self._decide(RINGS_ITEM, (RINGS_KEPT if kept > 1 else RINGS_KEPT_ONE).format(count=kept), RINGS_KEPT_WHY)
        return cleared

    def _peak_pixels(self, peaks) -> None:
        """Ring coverage, gap edges and saturated pixels of every peak; saturation and edges are points to check."""
        checks = getattr(getattr(self.catalog, "workbench", None), "peak_pixel_checks", None)
        if checks is None:
            return
        rows = checks([(float(peak.q), float(peak.fwhm)) for peak in peaks]) or []
        self.catalog.results.peak_pixels[:] = rows
        for row in rows:
            saturated = saturation_check(row)
            if saturated:
                self._attention(SATURATION_ITEM, saturated, None, SATURATION_HINT)
        for edge in peak_edge_checks(rows):
            self._attention(PEAK_EDGE_ITEM, edge, None, PEAK_EDGE_HINT)
        unchecked = saturation_decision(rows)
        if unchecked:
            self._run.decisions.append(unchecked)

    # -- report ----------------------------------------------------------------------

    def _report(self) -> dict:
        self._flat_detector_as_reported()  # the tilt's line says the estimate of the status reported below
        results, run = self.catalog.results, self._run
        status = results.status or {}
        # The record keeps the geometry as applied (the CSV headers do too): four significant digits can erase a
        # resolved subpixel shift, and 147.6 mm is not the distance q was computed with. report.md rounds for reading.
        geometry = clean(status.get("geometry") or {}, digits=FULL_PRECISION)
        if self.options.confirm_external_calibration and not run.geometry_source:
            geometry = {}  # never present a rejected profile as the calibration applied by this run
        if self.options.confirm_external_calibration and geometry and status.get("profile_source"):
            geometry["profile_source"] = status["profile_source"]
        rings = [_ring_row(ring) for ring in results.rings]
        if run.strongest_ring_index is not None:
            rings[run.strongest_ring_index]["strongest_by_area"] = True
        return self._phase_rows({
            "ok": run.ok,
            "stopped": run.stopped,
            **({"stopped_during": True} if run.stopped and run.stopped_during else {}),
            "failed": run.failed,
            "procedure": "geometry" if self.options.stop_after_geometry else self._procedure,
            "gisaxs": self._gisaxs_report(),
            "transmission": self._transmission_report(),
            "powder": self._powder_report(),
            "frame": self._start_path or status.get("path"),
            "measurement": status.get("measurement"),
            "frames": {"total": status.get("frames"), "first": status.get("frame"), "summed": status.get("summed_frames")},
            "geometry": {"source": run.geometry_source, **geometry},
            **incidence_evidence(status.get("header"), geometry.get("incidence_deg")),
            **header_values(status.get("header")),  # an unset detector server's 1.0 m and 1.0 Å state none
            "sample_roll_measurement": status.get("sample_roll_measurement"),
            "incidence_measurement": status.get("incidence_measurement"),
            "calibration_quality": calibration_quality(run.calibration),
            "peaks": _peak_rows(results),
            "peak_search": search_record(None) if run.failed == SEARCH_FAILED else _peak_search(results),
            "rings": rings,
            "series_hints": list(getattr(results.peak_searches.get("radial"), "series", ()) or ()),
            "layer_periods": list(self._layers or ()),
            "error_model": status.get("error_model"),
            "decisions": run.decisions,
            "needs_attention": run.attention,
            "steps": run.steps,
            "calibration": clean(exact_calibration(run.calibration, results.geometry_used), digits=FULL_PRECISION),
            "tables": results_payload(results),
        })


__all__ = ["PipelineOptions", "SERIES_FRACTION", "SERIES_SUM", "StandardPipeline", "compact_report", "default_sum",
           "frames_reason"]
