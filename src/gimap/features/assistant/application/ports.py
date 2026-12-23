"""What the assistant needs from the outside: a model, a workbench, a person, storage."""

from __future__ import annotations

from typing import Callable, Optional, Protocol, Sequence

from .models import AgentResult, CurveData, LlmTurn, StepRecord, ToolOutcome


class AssistantLlm(Protocol):
    """One model turn: the conversation so far in, the assistant's next message out.

    ``progress(kind, text)`` receives the turn while it is generated: ``thinking``
    and ``text`` deltas, and ``tool`` with the name of a tool call being written.
    When ``cancelled()`` turns true the turn is abandoned with ``LlmError``.
    """

    model: str
    provider: str

    def respond(
        self,
        *,
        system: str,
        tools: Sequence[dict],
        messages: Sequence[dict],
        cancelled: Optional[Callable[[], bool]] = None,
        progress: Optional[Callable[[str, str], None]] = None,
    ) -> LlmTurn: ...


class AnalysisWorkbench(Protocol):
    """The Analyze workspace, operated as a user would (every call updates the GUI).

    Setters re-analyse the frame and return the new ``status()``.  Curves come
    back with q in Å⁻¹ (never 2θ) and χ in degrees.
    """

    def status(self) -> dict: ...

    def set_mode(self, mode: str) -> dict: ...

    def set_incidence(self, degrees: Optional[float]) -> dict: ...

    def apply_sample_roll(self, degrees: Optional[float]) -> dict:
        """Set ψ explicitly, or measure the selected frame and apply a significant estimate."""
        ...

    def apply_frame_angles(self, roll_policy, roll_deg, reference_deg, reference_source, keep_incidence,
                           yoneda_critical_deg=None, yoneda_material=None, assume_fibre_normal=False) -> dict:
        """Measure both angles on the same selected frame or sum, then reduce it with the chosen geometry."""
        ...

    def set_orientation_min_exit(self, degrees: float) -> dict: ...

    def set_critical_angle(self, degrees: Optional[float]) -> dict:
        """The film's critical angle for the refraction of q_z (``None``: kinematic q_z); returns the status."""
        ...

    def set_sector_widths(self, in_plane_deg: float, out_of_plane_deg: float) -> dict: ...

    def set_radial_bins(self, bins: Optional[int]) -> dict: ...

    def set_cut_regions(self, regions: list[dict]) -> dict:
        """Replace the GIWAXS cut regions (``giwaxs_tools.region_arguments`` format); returns the status."""
        ...

    def set_custom_sector(
        self, chi: Optional[tuple[float, float]], q_range: tuple[Optional[float], Optional[float]]
    ) -> dict: ...

    def set_q_box(
        self, q_parallel: Optional[tuple[float, float]], qz: Optional[tuple[float, float]]
    ) -> dict: ...

    def set_chi_window(self, q_low: float, q_high: float) -> dict: ...

    def set_valid_range(self, minimum: Optional[float], maximum: Optional[float]) -> dict: ...

    def set_frame(self, frame_number: int, sum_count: int) -> dict:
        """Frame ``frame_number`` (1-based) of a series, ``sum_count`` frames summed from it."""
        ...

    def curve(self, key: str) -> Optional[CurveData]: ...

    def peak_pixel_checks(self, peaks) -> list[dict]:
        """Per ``(q, fwhm)`` peak (Å⁻¹): ``ring_coverage``, ``gap_edge``, ``saturated_pixels``, ``saturation_level``.
        Optional: a workbench without it gives no pixel checks."""
        ...

    def show(self, view: Optional[str] = None, lower_profile: Optional[str] = None) -> None: ...

    def export_curves(self, extra_metadata: Optional[dict] = None) -> list[str]: ...

    def preview_png(self, max_size: int = 900) -> Optional[bytes]: ...

    def symmetry_center(self) -> dict:
        """GISAXS: the symmetry axis of the horizontal cut (``x_px``, ``initial_x_px``, losses); nothing changes."""
        ...

    def ring_frame(self) -> dict:
        """``complete_rings``, ``is_ring_frame``: sharp rings about the beam centre through every direction the
        detector covers (a calibrant in transmission); nothing changes. Optional: without it the run does not look."""
        ...

    def mask_beam_stop(self) -> dict:
        """Find beam stop at its suggested threshold and exclude the shadow when the user mask is empty and the
        shadow is not too large: ``applied``, ``reason`` (why not), ``threshold``, ``pixels``, ``share``, ``large``
        and the ``status`` after it. Optional: without it a transmission run masks nothing."""
        ...

    def edge_shadow(self) -> dict:
        """A large dark region at the detector's edge away from the beam that no mask leaves out (transmission):
        ``found``, ``share``, ``inner_q`` (Å⁻¹, where it begins), ``inner_px``; nothing changes. Optional: without it
        the run does not look."""
        ...

    def model_free(self) -> dict:
        """Transmission (SAXS): ``rows`` of the numbers of the full-ring I(q) that need no particle model (``key``,
        ``name``, ``mark`` ok/check/none/partial, ``text``, ``tip``, ``next``) and their ``record``; no rows and
        ``why`` when there are none. Nothing changes. Optional: without it a transmission run gives no numbers."""
        ...

    def rod_or_ring(self, q1: float, width: float, found=None) -> dict:
        """GISAXS: whether the reflection at |q_y| = ``q1`` (FWHM ``width``, Å⁻¹) of the horizontal cut continues as a
        Bragg rod above the top of a ring through it (``verdict`` rods / not_rod / undetermined, ``rod_z``,
        ``qz_range_inv_A``, ``ring_radius_inv_A``, ``ring_spacing_nm``, ``vacuum_qz``, ``reason``), and when not, the
        rings the maxima of ``found`` (the cut's ``shared.cut_spacing``) index in |q| (``rings``: the structure's
        record with ``critical_deg``, ``tentative``, ``qz_cut_inv_A``); ``{}`` when it cannot be looked at.
        Nothing changes. Optional: without it a run does not look."""
        ...

    def set_phases(self, phases: list) -> dict:
        """Optional: the phases of Analyze's Phases window (CIF paths or ``{"cell", "orientation", "indices"}``)."""
        ...

    def assign_peaks(self, peaks: list[dict]) -> dict:
        """Optional: ``{"phases", "rule", "assignments"}``, each peak ``{"q", "q_err", "fwhm"}`` with its nearest
        reflection of the phases given (empty lists without phases); nothing changes."""
        ...

    def phase_scales(self, peaks: list[dict], q_range) -> list[dict]:
        """Optional: the phases given that explain ``peaks`` only at one common scale of every d (``phase``,
        ``relative_d``, ``hkl``, ``explained_q``, ``corrected_probability``…); nothing changes."""
        ...

    def pole_figure(self, background: Optional[float] = None, model: str = "gaussian",
                    chi0_deg: Optional[float] = None) -> dict:
        """Optional: the pole figure of the ring in the I(χ) window and the fit of its orientation distribution."""
        ...

    def set_beam_center(self, x_px: float, y_px: float) -> dict: ...

    def crystal_orientation(self, assignment: dict, check_cancel) -> list[dict]:
        """Joint fit to the phase-resolved rings of the displayed frame."""
        ...

    def refine_cells(self, assignment: dict, orientations: list, max_peaks: int, check_cancel) -> list[dict]:
        """Fit the indexed cell of each phase and the strain along a resolved fibre axis."""
        ...

    def set_halves(self, side: str) -> dict: ...

    def set_gisaxs_cuts(
        self,
        horizontal_row: Optional[float],
        horizontal_half_height: Optional[float],
        vertical_column: Optional[float],
        vertical_half_width: Optional[float],
    ) -> dict:
        """All ``None``: back to the automatic cuts."""
        ...

    def use_geometry(self, values: dict, name: Optional[str], source: str) -> dict:
        """Save ``values`` as the instrument profile of this frame's detector and re-analyse.

        ``values``: distance_mm, wavelength_angstrom, beam_center_x_px and
        beam_center_y_px (canonical pixels), optional pixel_size_x_m,
        pixel_size_y_m, incidence_deg and calibration_file (the file the values were read from: the profile is
        named after it).  Returns the new ``status()``.
        """
        ...

    def known_peak_distance(self, d_known: float) -> dict:
        """The radial peaks within ±15 % of q = 2π/``d_known`` (Å), nearest first (``candidates``), and for exactly
        one the distance that puts it there (``distance_mm``, ``sigma_mm``, ``previous_mm``, ``q_measured``,
        ``change``, ``large_change``, ``mostly_out_of_plane``, ``refraction_set``, ``record``); ``error`` when
        there is none. Nothing is applied."""
        ...

    def set_distance(self, distance_mm: float, record: str) -> dict:
        """Keep the geometry in use but its distance, save it as this detector's profile with ``record`` in its
        source, and re-analyse. Returns the new ``status()``."""
        ...


class FileExplorer(Protocol):
    """Read-only look at the files around the frame (for calibration material)."""

    def related_files(self, frame_path: str) -> dict:
        """``{"entries": [{path, relative, size, mtime, relation}], "folders": [...], "truncated": bool}``.

        ``relation`` says in words where a file lies, seen from the frame's folder: ``same folder``,
        ``parent folder``, ``sibling folder <name>``, ``two levels up``, ``folder <name> two levels up``,
        ``three levels up`` or ``folder <name> three levels up``, each followed by ``, subfolder <path>`` for a
        file deeper inside. A report repeats these words for a calibration the search found.
        """
        ...

    def search(self, folder: str, name_contains: Optional[str] = None, max_depth: int = 4) -> dict:
        """Like ``related_files`` for one folder and its subfolders (optionally by name)."""
        ...

    def kind(self, path: str) -> Optional[str]:
        """``file``, ``folder`` or ``None``."""
        ...

    def read_text(self, path: str, max_bytes: int = 65536) -> str: ...

    def image_header(self, path: str) -> dict:
        """Shape, detector name and header values (pixel size, energy, distance, beam centre)."""
        ...


class GeometryCalibrator(Protocol):
    """GIMaP's geometry calibration on an image of a standard (provided by the Calibration feature).

    Results are dicts: standard, standard_name, energy_kev, wavelength_angstrom,
    distance_mm, beam_center_px ([x, y], canonical pixels), pixel_size_um,
    detector, shape, matched_rings, rms_residual_px, confidence, score,
    warnings, rotation_deg, source_image, alternatives.
    """

    def standards(self) -> dict[str, str]: ...

    def standard_lines(self, key: str) -> tuple[float, ...]:
        """The q of a standard's lines (Å⁻¹). Optional: without it a frame of a standard is not checked against them."""
        ...

    def calibrate(
        self,
        path: str,
        *,
        standard: str,
        energy_kev: float,
        distance_mm: Optional[float] = None,
        pixel_size_m: Optional[float] = None,
        cancelled: Optional[Callable[[], bool]] = None,
    ) -> dict: ...

    def read_payload(self, payload: dict) -> dict:
        """Check the selected JSON record without opening the path again."""
        ...

    def read_result(self, path: str) -> dict:
        """A calibration saved by GIMaP's Geometry Calibration (.json)."""
        ...


class CurveFitter(Protocol):
    """Predict parameters on one curve (|q| > 0, q in Å⁻¹), yielding solutions in descending comparison weight.
    Fitting's ``create_curve_fit`` supplies probability or BIC weight, parameter summaries, diagnostics and curves."""

    def __call__(self, q_inv_angstrom, intensity, sigma, *, components=(), report=None, cancelled=None,
                 cut_qz=None, substrate=None, grazing=None, shape=None) -> list[dict]:
        """``components``: the composition to fit (1 sphere, 2 random cylinder, 3 vertical cylinder; empty: the
        network chooses). ``shape`` (``sphere`` or ``vertical_cylinder``, without ``components``): one population of
        that shape, with or without a paracrystal. With ``cut_qz`` (the vacuum q_z in nm⁻¹), fit the Born term at that q_z; with λ (nm), αi
        and αf (degrees) in ``grazing`` too, spheres also get the exit-reflected path with a free reflection
        coefficient. With ``None``, fit the effective interface at q_z = 0. A substrate record together with
        ``grazing`` selects the four-term DWBA. ``report``, if given, hears how far the fit is: dicts
        ``{"stage", "done", "total"}`` and ``{"best": model name, "chi2": χ²ᵣ}``."""
        ...


class Chooser(Protocol):
    """Asks the person at the screen to pick an option or type a value."""

    def choose(self, question: str, options: Sequence[dict], allow_text: bool) -> Optional[dict]:
        """``{"index": int | None, "text": str}``, or ``None`` when the person declines."""
        ...


class Confirmer(Protocol):
    """Asks the person at the screen before an action that writes or changes settings."""

    def confirm(self, title: str, text: str) -> bool: ...


class ResultStore(Protocol):
    """Writes the computed tables next to the data and keeps tool requests for later."""

    def write_tables(self, folder: str, stem: str, payload: dict) -> str: ...

    def append_feature_request(self, entry: dict) -> None: ...


class RunEvents(Protocol):
    """Progress of a run (called from the thread that runs it)."""

    def step_started(self, step: StepRecord) -> None: ...

    def step_finished(self, step: StepRecord) -> None: ...

    def model_text(self, text: str) -> None: ...

    def model_progress(self, kind: str, text: str) -> None: ...

    def notice(self, text: str) -> None: ...

    def usage(self, turn_usage, total_usage) -> None: ...


class AgentRuntime(Protocol):
    """A brain that runs its own tool loop (Claude Code); GIMaP only answers its tool calls.

    ``call_tool(name, arguments)`` runs one of ``tools`` and returns its
    ``ToolOutcome``.  After each finished turn ``follow_up()`` gives the next
    user message, or ``None`` to end the session.
    """

    model: str
    resolved_model: str

    def run(
        self,
        *,
        system: str,
        tools: Sequence[dict],
        prompt: str,
        call_tool: Callable[[str, dict], ToolOutcome],
        follow_up: Callable[[], Optional[str]],
        cancelled: Callable[[], bool],
        events: "RunEvents",
        max_turns: int,
    ) -> AgentResult: ...


__all__ = [
    "CurveFitter",
    "AgentRuntime",
    "AnalysisWorkbench",
    "AssistantLlm",
    "Chooser",
    "Confirmer",
    "FileExplorer",
    "GeometryCalibrator",
    "ResultStore",
    "RunEvents",
]
