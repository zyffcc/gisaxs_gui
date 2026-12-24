"""Use case: the numbers of a GISAXS frame's cuts that need no particle model (Physics and Methods 8.8).

Three rows, each a name, a mark, the value, and for a value that is missing or needs a look the reason and what to do
next (the ``Row`` of ``model_free``):

- **Thickness or height d⊥** from evenly spaced fringes along the vertical cut (``domain/film_fringes``): one value
  with the film's critical angle (Corrections ▸ Refraction in the film, αc), a range without it;
- **In-plane length 2π/q*** of the horizontal cut, read as Run Automatic Analysis reads it (``shared/cut_spacing``);
- **Yoneda band**: its exit angle, read as the critical angle αc and the electron density only when αi was measured on
  the frame from the specular reflection or the sample horizon (an αi taken from the band itself would make αc
  circular).

Every text is an English template; the interface translates it and fills its values (``trf``).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import numpy as np

from ....shared.cut_spacing import CutSpacing, cut_spacing, first_reflection, first_reflection_error, reflections
from ....shared.geometry.incidence_support import adopted_from_frame
from ....shared.material_optics import optical_constants
from ....shared.mesophase import RATIO_TOLERANCE
from ....shared.mesophase_text import NEXT_STRUCTURE, structure_values, unseen_text
from ....shared.numbers import format_number, significant
from ....shared.refraction_notes import assumed_critical, highest_critical
from ....shared.rod_ring_text import ROW_NAME as ORIENTATION_NAME
from ....shared.rod_ring_text import ROW_TIP as ORIENTATION_TIP
from ....shared.rod_ring_text import RINGS_STRUCTURE as RINGS_IN_PLANE
from ....shared.rod_ring_text import RINGS_STRUCTURE_FITTED as RINGS_IN_PLANE_FITTED
from ....shared.rod_ring_text import rod_ring_row, rod_ring_text
from ..domain import GISAXS
from ..domain.film_fringes import FEW_FRINGES, IRREGULAR, NO_FRINGES, TOO_FEW_POINTS, Fringes, film_fringes
from ..domain.gisaxs import exit_angle_deg_at_row
from .incidence_record import nominal_incidence
from .model_free import CHECK, NONE, OK, PARTIAL, Row, row_text
from .rod_ring_check import RingLattice, ring_lattice, rod_ring_of, seen_rings

ELECTRON_RADIUS_A = 2.8179403262e-5
"""Classical electron radius r_e in Å."""
INDEPENDENT = ("specular", "horizon")
"""Features of the frame that give αi without the critical angle."""

THICKNESS = "Thickness or height d⊥"
IN_PLANE = "In-plane length 2π/q*"
YONEDA = "Yoneda band"

THICKNESS_VALUE = ("{d} nm from {fringes} fringes along the vertical cut (αf = {low}–{high}°) at αc = {critical}°; "
                   "{shift} nm less for an αc 0.01° higher")
THICKNESS_PLAIN = "{d} nm from {fringes} fringes along the vertical cut (αf = {low}–{high}°) at αc = {critical}°"
THICKNESS_RANGE = ("{lower} to {upper} nm from {fringes} fringes along the vertical cut (αf = {low}–{high}°), for "
                   "the film's αc from {critical}° to 0")
THICKNESS_ANY = ("{d} nm from {fringes} fringes along the vertical cut (αf = {low}–{high}°), for any film αc up to "
                 "{critical}°")
"""A range whose two ends agree within their errors: the fringes lie far enough above αc that it does not matter."""
THICKNESS_TIP = ("Maxima and minima evenly spaced in k′z = k√(sin²αf − sin²αc): Δk′z = 2π/d⊥ (αi fixed, so the period "
                 "holds d⊥ once). A film whose interfaces are correlated and a layer of objects of one height both give "
                 "such fringes. αc = {critical}°; the Fourier transform of the fringes gives {fourier} nm. The ± comes "
                 "from the fringe positions only, not from αc.")
RANGE_TIP = ("Maxima and minima evenly spaced in k′z = k√(sin²αf − sin²αc): Δk′z = 2π/d⊥. Without the film's αc, d⊥ "
             "is fitted at αc = 0 (the upper end) and at {critical}° (the lower end: {why}).")
ANY_TIP = ("Maxima and minima evenly spaced in k′z = k√(sin²αf − sin²αc): Δk′z = 2π/d⊥. Without the film's αc, d⊥ "
           "was fitted at αc = 0 and at {critical}° ({why}): the two agree within their errors, so the film's αc "
           "does not change it here. The ± comes from the fringe positions and half the difference of the two.")
WHY_YONEDA = "the exit angle of the Yoneda band"
WHY_COMMON = "the largest critical angle of common films at this wavelength"
NOT_DETERMINED = "not determined: {reason}"
NO_FRINGES_VALUE = "none: {reason}"
NEEDS_INCIDENCE = "the exit angles need αi"
NO_VERTICAL = "the vertical cut has no points"

IN_PLANE_VALUE = "{d} nm at the maximum of the horizontal cut (|qy| = {q} Å⁻¹)"
BROAD_VALUE = "{d} nm at a broad peak of the horizontal cut (|qy| = {q} Å⁻¹)"
SHOULDER_VALUE = "{d} nm at a shoulder of the horizontal cut (|qy| = {q} Å⁻¹), no resolved peak"
IN_PLANE_TIP = ("2π/q* of the strongest side maximum of the horizontal cut, read as Run Automatic Analysis reads it: a "
                "length scale, not necessarily the distance between particles. A form factor or the tail of the beam "
                "makes maxima and shoulders too, and a form factor that falls under the peak pulls it inward, so for "
                "particles the length is often larger than their centre distance; a model fit gives the distance. "
                "The ± comes from the position of the fitted peak.")
BROAD_TIP = ("2π/q* of the innermost broad maximum of the horizontal cut: the correlation peak of particles or "
             "domains, near their mean centre distance but typically larger, since the form factor falls under a "
             "broad peak and pulls its maximum inward (for particles that do not overlap it lies inside the first "
             "side maximum of their form factor), or a maximum of their form factor. "
             "The form factor and the background under a broad peak move its maximum by more than its statistical "
             "error, so it has no ±; a model fit gives the distance with its interval.")
OUTER_NOTE = ("a more significant maximum lies farther out, at |qy| = {q} Å⁻¹ (2π/q {d} nm): another length of the "
              "sample, a maximum of the form factor or a second order; a model fit tells which")
"""Said after a 2π/q* that the cut's innermost maximum gives, when one farther out is more significant
(``Spacing.outer``)."""
LONE_NOTE = ("no other maximum of the cut stands where hexagonal order (√3, 2, √7 × q*) or lamellae (2, 3 × q*) have "
             "their next reflections, so the cut does not tell the arrangement: a minimum of the particles' form "
             "factor can hide those reflections, and particles without long-range order give the first maximum "
             "alone")
LONE_GAP_NOTE = "a gap of the cut, from {low} to {high} Å⁻¹, hides {ratios} × q* ({where} Å⁻¹)"
LONE_END_NOTE = "the cut ends at {end} Å⁻¹, below {ratios} × q*"
"""Said after a 2π/q* when no maximum stands at the next reflections of a lattice: what the lattices would add, and
where the cut cannot show it."""
LONE_TEMPLATES = (LONE_NOTE, LONE_GAP_NOTE, LONE_END_NOTE)
LONE_RATIOS = (("√3", math.sqrt(3.0)), ("2", 2.0), ("√7", math.sqrt(7.0)), ("3", 3.0))
"""The next reflections of hexagonal order (√3, 2, √7) and of lamellae (2, 3), relative to the first."""
OFF_BAND_NOTE = ("this frame's Yoneda band lies at row {row} (αf {angle}°), outside the horizontal cut (rows "
                 "{low}–{high}): 2π/q* is read at another exit angle and can differ from the band's; Auto Cuts (Cuts) "
                 "puts the cut on the band")
"""Said after the in-plane length when the cut was held or set elsewhere than the frame's band (``_off_band``)."""
RING_SPACING_IS = ("2π/|q| of the cut's strongest maximum alone, read as a ring; rings ▸ d1_A is the spacing of the "
                   "lattice that all the maxima index")
"""What ``ring_spacing_nm`` of the rod-or-ring record is beside indexed rings (the JSON of a run reads both)."""
RINGS_IN_PLANE_FITTED_TIP = ("No rod continues above the rings through the cut's maximum, and its maxima q_y,j fit "
                             "q_y,j² = Q₁² m_j/m₁ − q′_z² of one lattice's reflections m_j, with one q′_z for all "
                             "({qz} ± {qz_err} Å⁻¹): domains of every orientation, whose spacings are 2π/|q|. Neither "
                             "αi nor the film's αc enters d; the ± comes from the maxima's positions, not from the "
                             "calibration (distance, pixel size, wavelength) (Physics and Methods 8.4).")
RINGS_IN_PLANE_TIP = ("No rod continues above the rings through the cut's maximum, and its maxima stand at the ratios "
                      "of one lattice's reflections in |q| = (q_y² + q′_z²)^½, with q′_z of the cut in the film: "
                      "domains of every orientation, whose spacings are 2π/|q| (Physics and Methods 8.4). The ± joins "
                      "the maxima's positions and the spread of q′_z over the cut's rows; an αc 0.01° higher changes "
                      "d by {shift} nm.")
CUT_MAXIMUM_NOTE = "2π/q_y of the cut's maximum, {d} nm, is not the ring spacing"
FOR_RINGS_NOTE = "a spacing of the plane of the film; for rings it is 2π/|q| (row Rod or ring)"
RINGS_PENDING = ("not determined until the film's αc is set: rings with d{index} = {ring_d} nm if it is about "
                 "{critical}° (row Rod or ring)")
RINGS_PENDING_SET = ("not determined at the film's αc of {set}°: rings with d{index} = {ring_d} nm if it is about "
                     "{critical}° (row Rod or ring)")
RINGS_PENDING_SET_TIP = ("The maxima stand at the ratios of one lattice's reflections in |q| = (q_y² + q′_z²)^½ only "
                         "at another film's αc, and no rod continues above the rings: domains of every orientation, "
                         "whose spacings are 2π/|q|. q′_z of the cut depends on the film's critical angle: check it in "
                         "Mask & corrections ▸ Corrections ▸ Refraction in the film, αc (Physics and Methods 8.4).")
RINGS_PENDING_TIP = ("The maxima stand at the ratios of one lattice's reflections in |q| = (q_y² + q′_z²)^½, and "
                     "no rod continues above the rings: domains of every orientation, whose spacings are 2π/|q|. "
                     "q′_z of the cut depends on the film's critical angle: give it in Mask & corrections ▸ "
                     "Corrections ▸ Refraction in the film, αc, for d and the lattice length here (Physics and "
                     "Methods 8.4).")
"""Said after the in-plane length when no rod continues above the rings through the maximum."""
CROSSINGS = ("the maxima of the vertical cut lie where it crosses the rings of the in-plane structure (row Rod or "
             "ring), not fringes of one thickness")
RINGS_CROSS_NOTE = ("the vertical cut also crosses the rings of the in-plane structure (row Rod or ring), whose "
                    "crossings can pass for fringes: compare the maxima with the rings drawn by Lattice")
CROSSING_PERIODS = 0.15
"""A maximum of the vertical cut lies on a ring when within this fraction of a fringe period of where it crosses one
(and within ``CROSSING_Q1`` of the first ring's |q|): the scatter allowed about the fringes' straight line."""
CROSSING_Q1 = 0.10
CROSSING_CHANCE = 0.05
"""The maxima are the crossings when maxima placed at random along the cut would hit as many with at most this
chance, given the share of the cut the crossings take up."""
OFF_BAND_ROWS = 1.0
"""The band lies outside the cut when its row is beyond an edge by more than this many rows and twice its error."""
NO_SPACING = "none: no side maximum or change of slope of the horizontal cut away from qy = 0"
RISE_VALUE = ("none inside the measured range: the horizontal cut is lowest at |qy| = {dip} Å⁻¹ and highest from "
              "{start} Å⁻¹ to its end at {end} Å⁻¹, so 2π/q* is at most {d} nm")
RISE_TIP = ("The cut falls from qy = 0 to a lowest point and rises from it to the end of the measured range ({z} "
            "standard errors), highest in its last stretch: a side maximum (the correlation peak of particles, or a "
            "maximum of their form factor) that the end of the detector cuts off. It lies beyond the start of that "
            "stretch, so its length is at most 2π over that |qy|. Scattering near the edge of the detector (a window "
            "or the flight tube) rises too: the image shows whether the rise is the sample's.")
NEXT_RISE = ("A shorter sample–detector distance reaches the maximum; in a series, the frames in which it has moved "
             "inside the range give it.")

CRITICAL_VALUE = ("αc = {critical}° (apparent), electron density {rho} e⁻/Å³: the brightest Yoneda band, of the film "
                  "or the substrate")
SUBSTRATE_DENSITIES = "Si {si}, SiO₂ {sio2}, glass {glass} e⁻/Å³ at this energy"
"""Said after the electron density of one band: the substrates of the material table at the frame's λ, and then
which of them it matches (``BAND_READINGS``)."""
BAND_READINGS = {
    "substrate": "the band matches Si, SiO₂ or glass (2σ): the substrate makes it",
    "layer": ("below Si, SiO₂ and glass (2σ): a less dense layer on the substrate makes it (a film, or particles with "
              "voids between them), or a polymer substrate such as Kapton; δ = {delta} at this energy"),
    "open": ("the density is too uncertain (2σ more than 10 % of it) to tell a layer on the substrate from the "
             "substrate"),
    "denser": ("above Si, SiO₂ and glass (2σ): a denser substrate (sapphire, a metal) makes it, or αi or the beam "
               "centre is off"),
}
"""Which layer makes the band, from its electron density against Si, SiO₂ and glass within twice its error;
``layer`` gives δ = αc²/2 of that layer (a porous film's own δ, which the table's bulk densities do not give); ``open``:
between them, but too uncertain to say the substrate (``OPEN_SHARE``)."""
OPEN_SHARE = 0.10
"""A band whose 2σ is more than this share of its density, and that lies neither below nor above the three
substrates, is not called the substrate's: a polymer or porous layer is only some tens of percent less dense."""
NEXT_LAYER = ("For a film, enter this δ in Fitting: Cut geometry and substrate… ▸ Top layer ▸ Layer material ▸ Typed "
              "δ, β.")
NEXT_DENSER = "If the substrate is Si or glass, check αi and the beam centre (Geometry)."
CRITICAL_ABOVE_FLOOR_DEG = 0.03
"""How far above the Yoneda band the film's critical angle set may lie at least before it is questioned: absorption
puts the band a little below α_c, and αi is seldom known better than 0.01°."""
CRITICAL_ABOVE_SIGMAS = 3.0
CRITICAL_ABOVE_NOTE = ("the film's critical angle in Refraction in the film, αc = {critical}°, lies well above this "
                       "band: check the film's material and density, or the X-ray energy (expected only when the band "
                       "comes from a substrate less dense than the film)")
CRITICAL_ABOVE_INCIDENCE_NOTE = ("at αc ≥ αi = {incidence}° the incident beam would not enter the film (only an "
                                 "evanescent wave), yet this frame shows the film's scattering")
NEXT_FILM_CRITICAL = "Check the film's critical angle: Mask & corrections ▸ Corrections ▸ Refraction in the film, αc."
CRITICAL_TIP = ("The Yoneda band lies where the exit angle equals the critical angle of the layer that makes it: "
                "αc = √(2δ), ρe = π sin²αc / (r_e λ²). Absorption moves the maximum slightly below αc, the angular "
                "resolution slightly above. "
                "αi = {incidence}° was measured on the frame from the specular reflection or the sample horizon. "
                "The ± of αc adds the error of the measured αi to that of the band's position.")
CRITICAL_TIP_SET = ("The Yoneda band lies where the exit angle equals the critical angle of the layer that makes it: "
                    "αc = √(2δ), ρe = π sin²αc / (r_e λ²). Absorption moves the maximum slightly below αc, the angular "
                    "resolution slightly above. αi = {incidence}° as set; the specular reflection or the sample "
                    "horizon on the frame gives {measured}°, which agrees. The ± of αc adds the error of the measured "
                    "αi to that of the band's position.")
"""CRITICAL_TIP when the αi in use was set (typed, or the profile's) and the frame's measurement agrees with it within
3σ: the reader sees both numbers, not a typed value said as measured."""
EXIT_VALUE = "at αf = {angle}° (exit angle)"
BELOW_VALUE = "at αf = {angle}°, at or below the sample horizon: αi or the beam centre is likely off"
EXIT_TWO = "at αf = {angle}° (exit angle), the brighter of two bands; the other at αf = {other}°"
CRITICAL_TWO = ("αc = {critical}° (apparent), electron density {rho} e⁻/Å³ at the brighter of two Yoneda bands; "
                "αc = {other}°, {rho_other} e⁻/Å³ at the other: a film and its substrate")
EXIT_TIP = ("The exit angle of the brightest diffuse row between the horizon and αf = 1.5°, at the critical angle of the "
            "film or the substrate. αi = {incidence}° as set, not measured on the frame; the ± is that of the band's "
            "position alone, at this αi.")
EXIT_TIP_BAND = ("The exit angle of the brightest diffuse row between the horizon and αf = 1.5°, at the critical angle "
                 "of the film or the substrate. αi = {incidence}° was measured from this band, with a critical angle "
                 "assumed, so the band cannot give the critical angle back.")
NO_BAND = "none: no Yoneda band between the horizon and αf = 1.5°"
AT_END_VALUE = "none inside the range searched: the brightest row is at its end (αf = {angle}°)"
AT_END_TIP = ("The intensity beside the specular rod still rises at the end of the range searched (from the horizon to "
              "αf = 1.5° or the top of the frame), so no band lies inside it, and no critical angle or electron "
              "density is read from it.")
BELOW_HORIZON_TIP = ("The brightest diffuse row lies at or below the sample horizon, where no Yoneda band can be: "
                     "αi = {incidence}° or the beam centre is likely off.")

NEXT_CRITICAL = ("For one value, give the film's critical angle: Mask & corrections ▸ Corrections ▸ Refraction in the "
                 "film, αc.")
NEXT_WINDOW = "Move or widen the vertical cut (Cuts) so that it reaches higher exit angles."
NEXT_FIT_VERTICAL = "Fit the vertical cut in Fitting: Analyze ▸ Send Both Cuts to Fitting."
NEXT_INCIDENCE = "Enter αi in the command bar."
NEXT_SHOULDER = "Send to Fitting fits particles and the distance between them."
NEXT_MEASURE = ("To read it as the critical angle and the electron density, measure αi on the frame: Geometry ▸ Measure "
                "from frame.")
NEXT_BAND = "Check αi and the beam centre (Geometry)."
ABOVE_VALUE = ("not a Yoneda band: the brightest row is at αf = {angle}°, above the critical angle of any material "
               "({limit}° at most at this wavelength); αi or the beam centre is likely off")
ABOVE_TIP = ("A Yoneda band lies at the critical angle of the film or the substrate, never above that of osmium, the "
             "densest solid (0.40° per Å of wavelength; the limit adds a tenth). A brightest row higher up comes from "
             "a beam centre or αi that "
             "is off (in Geometry, y counts from the top edge of the image as shown), or from a Bragg or form-factor "
             "maximum brighter than the band. No critical angle or electron density is read from it.")
NEXT_CENTRE = "Check the beam centre (y counts from the top edge of the image) and αi in Geometry."
SPOT_VALUE = ("not a Yoneda band: the brightest row (αf = {angle}°) is the row of the specular spot found on the "
              "frame, which gives αi = {measured}° against the {incidence}° in use; αi or the beam centre is likely "
              "off")
SPOT_TIP = ("The reflected beam spreads along its row on the detector; where that row is the brightest beside the "
            "specular rod, the automatic cut follows it. The spot lies 2αi above the beam centre: with αi as set, the "
            "beam centre's y is off (it counts from the top edge of the image as shown); with the centre right, αi is "
            "the frame's. No critical angle or electron density is read from it.")
"""A brightest row above any critical angle (``ABOVE_VALUE``) that is the row of the specular spot the frame's αi
measurement found: its usual cause, said with both angles."""
SPOT_AGREES_VALUE = ("not a Yoneda band: the brightest row (αf = {angle}°) is the row of the reflected beam (the "
                     "specular spot found on the frame gives αi = {measured}°, consistent with the {incidence}° in "
                     "use); at this αi it outshines the band, which lies below αf = {limit}°")
SPOT_AGREES_TIP = ("The reflected beam spreads along its row on the detector; at an αi above the critical angles of "
                   "the sample that row is brighter than the Yoneda band, and the automatic cut follows it. The spot "
                   "agrees with αi and the beam centre, so neither needs changing. No critical angle or electron "
                   "density is read from it.")
"""``SPOT_VALUE`` when the spot's αi agrees with the αi in use (within ``SPOT_AGREES`` standard errors)."""
NEXT_DRAG = "To cut at the band, drag the yellow band on the image down to a bright diffuse row below that angle."
SPOT_AGREES = 3.0
SPOT_ROWS = 2.0
"""The specular spot and the brightest row are the same row within this many rows (or the band's own error)."""


@dataclass(frozen=True)
class GisaxsModelFreeReport:
    rows: tuple[Row, ...]
    source: dict
    fringes: Optional[Fringes]
    spacing: Optional[CutSpacing]
    yoneda: dict
    vertical: tuple = ()
    """``(αf in degrees, I, σ)`` of the vertical cut, for the plots."""
    horizontal: tuple = ()
    """``(|qy| in Å⁻¹, I)`` of the curve the length was read from."""
    inputs: dict = field(default_factory=dict)
    rod_ring: dict = field(default_factory=dict)
    """Whether the first reflection continues as a Bragg rod (``rod_ring_of``); ``{}`` without a structure."""

    def record(self) -> dict:
        spacing = self.spacing.spacing if self.spacing is not None else None
        structure = self.spacing.structure if self.spacing is not None else None
        if structure is not None and not structure.ok:
            structure = None
        return {
            "kind": "model-free numbers of the GISAXS cuts (Physics and Methods 8.8)", "source": dict(self.source),
            "inputs": dict(self.inputs), "fringes": None if self.fringes is None else self.fringes.record(),
            "in_plane_length": None if spacing is None else {
                "q_inv_A": spacing.q, "length_nm": spacing.distance_nm, "kind": spacing.kind, "snr": spacing.snr,
                "side": self.spacing.side},
            **({"in_plane_rise_to_end": dict(zip(("lowest_q_inv_A", "highest_from_q_inv_A", "end_q_inv_A",
                                                   "significance"), rise))}
               if (rise := getattr(self.spacing, "rise", None)) is not None and spacing is None else {}),
            "in_plane_structure": None if structure is None else {**structure.record(),
                                                                  "not_seen_text": unseen_text(structure)},
            "rod_or_ring": dict(self.rod_ring) or None,
            "yoneda": dict(self.yoneda),
        }


def _n(value, error=None) -> str:
    return format_number(value, error)


def exit_angles(qz, wavelength: float, incidence_deg: float, critical_deg: float = 0.0) -> np.ndarray:
    """αf (degrees) of a vertical cut's q_z (Å⁻¹): in vacuum k(sin αi + sin αf), or inside a film of critical angle
    ``critical_deg`` (``q_mapping.refracted_qz``)."""
    k = 2.0 * math.pi / float(wavelength)
    incidence = math.sin(math.radians(float(incidence_deg)))
    qz = np.asarray(qz, dtype=float)
    if critical_deg and critical_deg > 0:
        critical = math.sin(math.radians(float(critical_deg)))
        exit_term = qz / k - math.sqrt(max(incidence * incidence - critical * critical, 0.0))
        sine = np.sqrt(np.clip(exit_term, 0.0, None) ** 2 + critical * critical)
    else:
        sine = qz / k - incidence
    return np.degrees(np.arcsin(np.clip(sine, -1.0, 1.0)))


def _thickness_row(fringes: Optional[Fringes], why: str, from_band: bool = False) -> Row:
    if fringes is None:
        return Row("thickness", THICKNESS, NONE, NOT_DETERMINED, {"reason": why},
                   next=NEXT_INCIDENCE if why == NEEDS_INCIDENCE else "")
    if not fringes.ok:
        if fringes.reason == NO_FRINGES:
            return Row("thickness", THICKNESS, NONE, NO_FRINGES_VALUE, {"reason": fringes.reason},
                       reason_values=fringes.reason_values)
        step = {TOO_FEW_POINTS: NEXT_WINDOW, FEW_FRINGES: NEXT_FIT_VERTICAL, IRREGULAR: NEXT_FIT_VERTICAL}.get(
            fringes.reason, "")
        return Row("thickness", THICKNESS, NONE, NOT_DETERMINED, {"reason": fringes.reason}, next=step,
                   reason_values=fringes.reason_values)
    low, high = fringes.window_deg
    maxima = sum(1 for extremum in fringes.extrema if extremum.kind == "max")
    common = {"fringes": maxima, "low": f"{low:.2f}", "high": f"{high:.2f}"}
    if fringes.is_range:
        lower, lower_err = fringes.lower
        upper, upper_err = fringes.thickness
        reason = WHY_YONEDA if from_band else WHY_COMMON
        if abs(upper - lower) <= 0.5 * min(lower_err, upper_err):  # αc does not matter: one value, nothing to ask
            middle, error = 0.5 * (upper + lower), math.hypot(max(lower_err, upper_err), 0.5 * (upper - lower))
            return Row("thickness", THICKNESS, OK, THICKNESS_ANY, {
                **common, "d": _n(middle, error), "critical": f"{fringes.critical_high_deg:.3g}"}, ANY_TIP,
                {"critical": f"{fringes.critical_high_deg:.3g}", "why": reason})
        return Row("thickness", THICKNESS, PARTIAL, THICKNESS_RANGE, {
            **common, "lower": _n(lower, lower_err), "upper": _n(upper, upper_err),
            "critical": f"{fringes.critical_high_deg:.3g}"}, RANGE_TIP,
            {"critical": f"{fringes.critical_high_deg:.3g}", "why": reason}, NEXT_CRITICAL, action="critical_angle")
    d, error = fringes.thickness
    shift = fringes.critical_shift_nm
    text, values = ((THICKNESS_VALUE, {"shift": f"{shift:.2g}"}) if math.isfinite(shift) and shift > 0
                    else (THICKNESS_PLAIN, {}))
    values["critical"] = f"{fringes.critical_deg:.3g}"
    return Row("thickness", THICKNESS, OK, text, {**common, "d": _n(d, error), **values}, THICKNESS_TIP,
               {"critical": f"{fringes.critical_deg:.3g}", "fourier": _n(fringes.fft_thickness_nm)})


def _in_plane_row(found: Optional[CutSpacing]) -> Row:
    if found is not None and found.spacing is None and found.structure is None and found.rise is not None:
        dip, start, end, significance = found.rise  # (a maximum the end of the detector cuts off: a bound)
        return Row("in_plane", IN_PLANE, PARTIAL, RISE_VALUE,
                   {"dip": f"{dip:.3g}", "start": f"{start:.3g}", "end": f"{end:.3g}",
                    "d": _n(2.0 * math.pi / start / 10.0)}, RISE_TIP, {"z": f"{significance:.0f}"}, NEXT_RISE)
    if found is None or (found.spacing is None and found.structure is None):  # weak reflections can name one
        return Row("in_plane", IN_PLANE, NONE, NO_SPACING, next=NEXT_SHOULDER)
    spacing = found.spacing
    tip_values: dict = {}
    if found.structure is not None:
        template, values, notes = structure_values(found.structure)
        mark, step = (CHECK, NEXT_STRUCTURE) if found.structure.also else (OK, "")
        return Row("in_plane", IN_PLANE, mark, template, values, IN_PLANE_TIP, tip_values, step, notes=notes)
    values = {"d": significant(spacing.distance_nm), "q": f"{spacing.q:.4g}"}  # (13.0 nm, as precisely as 13.2)
    outer = getattr(spacing, "outer", None)
    notes = () if outer is None else ((OUTER_NOTE, {"q": f"{outer[0]:.4g}", "d": _n(2.0 * math.pi / outer[0] / 10.0)}),)
    if spacing.kind == "shoulder":
        return Row("in_plane", IN_PLANE, PARTIAL, SHOULDER_VALUE, values, IN_PLANE_TIP, tip_values, NEXT_SHOULDER)
    if spacing.kind == "broad_maximum":
        return Row("in_plane", IN_PLANE, PARTIAL, BROAD_VALUE, values, BROAD_TIP, tip_values, NEXT_SHOULDER,
                   notes=notes)
    values["d"] = _n(spacing.distance_nm, spacing.distance_err_nm)
    return Row("in_plane", IN_PLANE, OK, IN_PLANE_VALUE, values, IN_PLANE_TIP, tip_values,
               notes=notes + _lone_notes(found))


def _lone_notes(found: CutSpacing) -> tuple:
    """``LONE_NOTE`` when no maximum of the cut stands at √3, 2, √7 or 3 × q* (within the tolerance of
    ``shared.mesophase``), with those positions that fall in a gap of the cut or beyond its end (``LONE_GAP_NOTE``,
    ``LONE_END_NOTE``)."""
    q1 = found.spacing.q
    delta = 0.5 * float(getattr(found, "step", 0.0) or 0.0)
    seen = [abs(float(peak.q)) / q1 for peak in reflections(found.peaks, found.q_min)]
    if any(abs(ratio - wanted) <= max(RATIO_TOLERANCE * wanted, (1.0 + wanted) * delta / q1)
           for _label, wanted in LONE_RATIOS for ratio in seen):
        return ()
    notes = [(LONE_NOTE, {})]
    for low, high in getattr(found, "gaps", ()):
        inside = [(label, ratio * q1) for label, ratio in LONE_RATIOS if low < ratio * q1 < high]
        if inside:
            notes.append((LONE_GAP_NOTE, {"ratios": ", ".join(label for label, _q in inside), "low": f"{low:.4g}",
                                          "where": ", ".join(f"{q:.4g}" for _label, q in inside),
                                          "high": f"{high:.4g}"}))
    end = getattr(found, "q_end", math.nan)
    beyond = [label for label, ratio in LONE_RATIOS if math.isfinite(end) and ratio * q1 > end]
    if beyond:
        notes.append((LONE_END_NOTE, {"ratios": ", ".join(beyond), "end": f"{end:.4g}"}))
    return tuple(notes)


def _rings_row(rings: RingLattice, found: CutSpacing) -> Row:
    """The in-plane row of maxima indexed as rings: the lattice in |q|, then what 2π/q_y of the maximum is not."""
    _template, values, notes = structure_values(rings.structure)
    values = {key: values[key] for key in ("structure", "ratios", "index", "d") if key in values}
    values.update(critical=f"{rings.critical_deg:.3g}", length=rings.structure.lattice.length,
                  a=_n(rings.structure.a / 10.0, rings.structure.a_err / 10.0))
    spacing = found.spacing
    if spacing is not None:
        notes = (*notes, (CUT_MAXIMUM_NOTE, {"d": _n(spacing.distance_nm)}))
    mark, step = (CHECK, NEXT_STRUCTURE) if rings.structure.also else (OK, "")
    if rings.fitted:  # (q′_z fitted with the maxima: no αc in d)
        return Row("in_plane", IN_PLANE, mark, RINGS_IN_PLANE_FITTED, values, RINGS_IN_PLANE_FITTED_TIP,
                   {"qz": f"{rings.qz:.4g}", "qz_err": f"{rings.qz_half_span:.2g}"}, step, notes=notes)
    return Row("in_plane", IN_PLANE, mark, RINGS_IN_PLANE, values, RINGS_IN_PLANE_TIP,
               {"shift": f"{rings.shift_nm:+.2g}"}, step, notes=notes)


def _on_rings(analysis, fringes: Fringes, radii, critical_deg: float, incident: Optional[float] = None) -> bool:
    """Most maxima of the vertical cut lie where it crosses the rings seen (``radii``: their |q|, taken at the film's
    α_c ``critical_deg``, indexed or not; ``incident``: K_i when fitted with them): q′_z = (Q² − q_y²)^½ = K_f ± K_i
    (the beam scattered from the incident wave, and from the wave reflected at the substrate), within
    ``CROSSING_PERIODS`` of a fringe period, on two crossings or more, and more of them than maxima at random would
    hit (``CROSSING_CHANCE``): a film's own fringes that happen to meet some crossings stay."""
    vertical = analysis.reduction.curve("vertical")
    edges = [abs(float(value)) for value in dict(getattr(vertical, "region", None) or {}).get("qy_edges") or ()]
    d = fringes.thickness[0] if fringes.ok else float(fringes.fft_thickness_nm or math.nan)  # (the period's)
    maxima = [extremum.alpha_f_deg for extremum in fringes.extrema if extremum.kind == "max"]
    if not edges or not maxima or not (math.isfinite(d) and d > 0):
        return False
    geometry, q1 = analysis.geometry, min(radii)
    qy = 0.5 * (min(edges) + max(edges))
    k = geometry.wavevector_inv_angstrom
    floor = math.sin(math.radians(critical_deg)) ** 2
    if incident is None:
        incident = k * math.sqrt(max(math.sin(geometry.incidence_rad) ** 2 - floor, 0.0))
    crossings = []
    for radius in radii:  # (the rings seen, not every reflection a lattice allows)
        if radius > qy:
            base = math.sqrt(radius * radius - qy * qy)
            crossings += [value for value in (base - incident, base + incident) if value > 0]
    exits = [k * math.sqrt(max(math.sin(math.radians(angle)) ** 2 - floor, 0.0)) for angle in maxima]
    if not crossings:
        return False
    reach = min(CROSSING_PERIODS * 2.0 * math.pi / (10.0 * d), CROSSING_Q1 * q1)
    nearest = [min(range(len(crossings)), key=lambda index: abs(value - crossings[index])) for value in exits]
    hit = [index for value, index in zip(exits, nearest) if abs(value - crossings[index]) < reach]
    if 2 * len(hit) < len(exits) or len(set(hit)) < 2:
        return False
    low, high = min(exits) - reach, max(exits) + reach
    spans = sorted((max(c - reach, low), min(c + reach, high)) for c in crossings
                   if low < c + reach and c - reach < high)
    covered, end = 0.0, low
    for start, stop in spans:
        covered += max(0.0, stop - max(start, end))
        end = max(end, stop)
    share = min(covered / (high - low), 1.0)
    count = len(exits)
    chance = sum(math.comb(count, j) * share ** j * (1.0 - share) ** (count - j) for j in range(len(hit), count + 1))
    return chance <= CROSSING_CHANCE


def _orientation_row(record: dict) -> Optional[Row]:
    """Whether the first reflection continues as a Bragg rod above the top of a ring through it."""
    shown = rod_ring_row(record)
    if shown is None:
        return None
    template, values, mark = shown
    said = rod_ring_text(record)
    tip, tip_values = said if said is not None and record.get("verdict") != "undetermined" else (ORIENTATION_TIP, {})
    if record.get("verdict") == "undetermined" and said is not None:
        template, values = said
    rings = record.get("rings") or {}
    tentative = bool(rings.get("tentative"))
    step = (NEXT_FILM_CRITICAL if rings.get("critical_set_deg") is not None else NEXT_CRITICAL) if tentative else ""
    return Row("orientation", ORIENTATION_NAME, {"ok": OK, "check": CHECK}.get(mark, NONE), template, values, tip,
               tip_values, step, action="critical_angle" if tentative else "")


def measured_incidence(analysis) -> Optional[dict]:
    """The measurement of αi on the frame when it holds without the critical angle (specular reflection, sample
    horizon) and the reduction uses it: ``deg``, ``error_deg``, ``features``; else ``None``. A measurement that also
    took the Yoneda band (a material chosen) gives its spot and horizon alone when the angle set was kept: the band
    then still gives the critical angle; applied, its αi rests on an assumed critical angle and is ``None`` here."""
    record = getattr(analysis, "incidence_measurement", None) or {}
    used = tuple(record.get("used_estimators") or ())
    if not used or not set(used) <= {*INDEPENDENT, "yoneda"}:
        return None
    if record.get("decision") not in ("measured", "disagreement", "agreement"):
        return None
    geometry = analysis.geometry
    measured, error = record.get("deg"), record.get("error_deg")
    applied = record.get("applied_deg")
    if "yoneda" in used:  # (the spot and the horizon alone, weighted by their errors)
        parts = [record.get(name) or {} for name in used if name in INDEPENDENT]
        pairs = [(part.get("deg"), part.get("error_deg")) for part in parts]
        if applied is not None or not pairs or not all(
                isinstance(deg, (int, float)) and isinstance(error, (int, float)) and math.isfinite(deg)
                and math.isfinite(error) and error > 0 for deg, error in pairs):
            return None
        weights = [float(error) ** -2 for _deg, error in pairs]
        measured = sum(weight * float(deg) for weight, (deg, _error) in zip(weights, pairs)) / sum(weights)
        error, used = sum(weights) ** -0.5, tuple(name for name in used if name in INDEPENDENT)
    if measured is None or error is None:
        return None
    incidence = float(geometry.incidence_deg)
    if applied is not None and abs(float(applied) - incidence) > 1e-6:
        return None
    if applied is None and abs(float(measured) - incidence) > 3.0 * float(error):
        return None
    return {"deg": incidence, "error_deg": float(error), "features": list(used), "measured_deg": float(measured),
            "set": applied is None}


def incidence_source(analysis) -> str:
    """Where the αi in use came from, in a few words (English: the record and the table are data)."""
    if analysis.incidence_preview:
        return "not known (0° previewed)"
    measured = measured_incidence(analysis)
    if measured is not None:
        return "set; the frame's measurement agrees" if measured["set"] else "measured on the frame"
    if getattr(analysis, "resolution", None) is None:
        return ""
    nominal, source = nominal_incidence(analysis)
    if nominal is not None and abs(float(nominal) - float(analysis.geometry.incidence_deg)) > 1e-6:
        return "from the frame"  # (Run Analysis applied what it measured, e.g. from the Yoneda band)
    return {"entered": "entered by hand", "profile": "instrument profile", "missing": "not known"}.get(source, source)


def _specular_spot(analysis, estimate) -> Optional[dict]:
    """The specular spot the frame's αi measurement found (``incidence_measurement["specular"]``) when it lies on the
    brightest row (within ``SPOT_ROWS`` or the band's error): ``row``, ``deg``, ``error_deg``; else ``None``."""
    specular = ((getattr(analysis, "incidence_measurement", None) or {}).get("specular")) or {}
    position, measured, error = specular.get("position_px"), specular.get("deg"), specular.get("error_deg")
    try:
        row, measured, error = float(position[1]), float(measured), float(error)
    except (TypeError, ValueError, IndexError):
        return None
    if not all(math.isfinite(value) for value in (row, measured, error)) or error <= 0:
        return None
    if abs(row - float(estimate.row)) > max(SPOT_ROWS, float(estimate.error_rows or 0.0)):
        return None
    return {"row": row, "deg": measured, "error_deg": error}


def reflected_beam_row(analysis, estimate) -> bool:
    """The brightest row is the row of the specular spot found on the frame, and the spot's αi agrees with the αi in
    use (within ``SPOT_AGREES`` standard errors): the reflected beam outshines the band; αi and the centre are not
    off."""
    spot = None if estimate is None else _specular_spot(analysis, estimate)
    incidence = getattr(getattr(analysis, "geometry", None), "incidence_deg", None)
    if spot is None or incidence is None or not math.isfinite(float(incidence)):
        return False
    return abs(spot["deg"] - float(incidence)) <= SPOT_AGREES * spot["error_deg"]


def _yoneda(analysis, estimate) -> tuple[Row, dict]:
    geometry = analysis.geometry
    if analysis.incidence_preview:
        return Row("yoneda", YONEDA, NONE, NOT_DETERMINED, {"reason": NEEDS_INCIDENCE}, next=NEXT_INCIDENCE), {}
    if estimate is None:
        return Row("yoneda", YONEDA, NONE, NO_BAND, next=NEXT_BAND), {"found": False}
    rows = max(0.5, float(estimate.error_rows or 0.0))
    angle = float(estimate.alpha_f_deg)
    pixel = 0.5 * abs(exit_angle_deg_at_row(geometry, estimate.row + rows)
                      - exit_angle_deg_at_row(geometry, estimate.row - rows))
    record = {"found": True, "row": float(estimate.row), "alpha_f_deg": angle, "alpha_f_error_deg": pixel}
    other = getattr(estimate, "other_alpha_f_deg", None)
    if other is not None:  # a film and its substrate (domain/yoneda_bands.second_band)
        record.update(second_band_row=float(estimate.other_row), second_band_alpha_f_deg=float(other))
    incidence = f"{geometry.incidence_deg:.4g}"
    if angle <= 0:  # no band below the horizon: the geometry is off, and the row is no critical angle
        return Row("yoneda", YONEDA, CHECK, BELOW_VALUE, {"angle": _n(angle, pixel)}, BELOW_HORIZON_TIP,
                   {"incidence": incidence}, NEXT_BAND), record
    if getattr(estimate, "too_high", False):  # (domain YonedaEstimate.too_high: above any critical angle)
        record.update(found=False, too_high=True)
        limit = f"{highest_critical(float(geometry.wavelength_angstrom)):.2g}"
        spot = _specular_spot(analysis, estimate)
        if spot is not None:  # the row of the reflected beam: the usual cause, with both angles
            record.update(specular_row=spot["row"])
            values = {"angle": _n(angle, pixel), "incidence": incidence, "measured": _n(spot["deg"], spot["error_deg"])}
            if reflected_beam_row(analysis, estimate):  # αi is right: the reflected beam outshines the band
                return Row("yoneda", YONEDA, CHECK, SPOT_AGREES_VALUE, {**values, "limit": limit}, SPOT_AGREES_TIP,
                           next=NEXT_DRAG), record
            return Row("yoneda", YONEDA, CHECK, SPOT_VALUE, values, SPOT_TIP, next=NEXT_CENTRE), record
        return Row("yoneda", YONEDA, CHECK, ABOVE_VALUE, {"angle": _n(angle, pixel), "limit": limit}, ABOVE_TIP,
                   next=NEXT_CENTRE), record
    if getattr(estimate, "at_end", False):  # (domain YonedaEstimate.at_end: the intensity still rises there)
        record.update(found=False, at_end=True)
        return Row("yoneda", YONEDA, CHECK, AT_END_VALUE, {"angle": _n(angle, pixel)}, AT_END_TIP,
                   next=NEXT_BAND), record
    measured = measured_incidence(analysis)
    if measured is None:
        used = tuple(((analysis.incidence_measurement or {}).get("used_estimators")) or ())
        value, values = (EXIT_VALUE, {"angle": _n(angle, pixel)}) if other is None else (
            EXIT_TWO, {"angle": _n(angle, pixel), "other": _n(float(other), pixel)})
        taken = analysis.incidence_measurement or {}
        applied = taken.get("applied_deg") is not None or adopted_from_frame(taken)  # (Review αi ▸ Use frame αi)
        # measured from the reflected beam or the horizon and off αi: check the geometry; from the band alone (the
        # frame shows neither), nothing on this frame gives the critical angle, which the tip says
        step = (NEXT_MEASURE if not taken else NEXT_BAND if set(used) & set(INDEPENDENT) else "")
        return Row("yoneda", YONEDA, OK, value, values, EXIT_TIP_BAND if "yoneda" in used and applied else EXIT_TIP,
                   {"incidence": incidence}, step), record
    error = math.hypot(pixel, measured["error_deg"])
    sine = math.sin(math.radians(angle))
    wavelength = float(geometry.wavelength_angstrom)
    density = math.pi * sine * sine / (ELECTRON_RADIUS_A * wavelength * wavelength)
    density_error = density * 2.0 * error / angle
    record.update(critical_angle_deg=angle, critical_angle_error_deg=error, electron_density_e_per_A3=density,
                  electron_density_error=density_error, incidence=measured)
    values = {"critical": _n(angle, error), "rho": _n(density, density_error)}
    tip, tip_values = (CRITICAL_TIP_SET, {"incidence": incidence,
                                          "measured": _n(measured["measured_deg"], measured["error_deg"])}
                       ) if measured["set"] else (CRITICAL_TIP, {"incidence": incidence})
    if other is None or other <= 0:
        compared = _substrate_densities(wavelength)
        if not compared:
            return Row("yoneda", YONEDA, OK, CRITICAL_VALUE, values, tip, tip_values), record
        if not (math.isfinite(density_error) and density_error > 0):  # (no error: no reading within 2σ)
            return Row("yoneda", YONEDA, OK, CRITICAL_VALUE, values, tip, tip_values,
                       notes=((SUBSTRATE_DENSITIES, compared),)), record
        reading = _band_reading(density, density_error, compared)
        record["band_reading"] = reading
        delta = math.sin(math.radians(angle)) ** 2 / 2  # δ = αc²/2, its error twice αc's relative one
        said = {"delta": _n(delta, delta * 2.0 * error / angle)} if reading == "layer" else {}
        if reading == "layer":
            record.update(layer_delta=delta, layer_delta_error=delta * 2.0 * error / angle)
        return Row("yoneda", YONEDA, OK, CRITICAL_VALUE, values, tip, tip_values,
                   next={"layer": NEXT_LAYER, "denser": NEXT_DENSER}.get(reading, ""),
                   notes=((SUBSTRATE_DENSITIES, compared), (BAND_READINGS[reading], said))), record
    other = float(other)
    other_density = math.pi * math.sin(math.radians(other)) ** 2 / (ELECTRON_RADIUS_A * wavelength * wavelength)
    other_error = other_density * 2.0 * error / other
    record.update(second_band_electron_density_e_per_A3=other_density, second_band_electron_density_error=other_error)
    values.update(other=_n(other, error), rho_other=_n(other_density, other_error))
    return Row("yoneda", YONEDA, OK, CRITICAL_TWO, values, tip, tip_values), record


def _band_reading(density: float, error: float, compared: dict) -> str:
    """``BAND_READINGS`` key of a band of electron density ``density`` ± ``error`` against the substrates of
    ``compared`` (``_substrate_densities``): below every one, above every one, or neither, within 2σ."""
    known = [float(value) for value in compared.values()]
    margin = 2.0 * error
    if density + margin < min(known):
        return "layer"
    if density - margin > max(known):
        return "denser"
    return "open" if margin > OPEN_SHARE * density else "substrate"


def _substrate_densities(wavelength_angstrom: float) -> dict:
    """ρe = 2πδ / (r_e λ²) of Si, SiO₂ and plate glass at ``wavelength_angstrom`` (the relation the band's ρe is read
    with), to two decimals; ``{}`` beyond the material table."""
    found = {}
    for key, name in (("Si", "si"), ("SiO2", "sio2"), ("glass", "glass")):
        try:
            delta, _beta = optical_constants(key, wavelength_angstrom / 10.0)
        except ValueError:
            return {}
        found[name] = f"{2.0 * math.pi * delta / (ELECTRON_RADIUS_A * wavelength_angstrom ** 2):.2f}"
    return found


def _off_band(band, estimate, yoneda: dict) -> Optional[dict]:
    """The values of ``OFF_BAND_NOTE`` when the frame's Yoneda band (``estimate``, found and below any critical angle
    limit: ``yoneda``) lies outside the horizontal cut's rows ``band`` (its edges); ``None`` otherwise."""
    if not band or estimate is None or not yoneda.get("found"):
        return None
    low, high = sorted(float(edge) for edge in band)
    row = float(estimate.row)
    margin = max(OFF_BAND_ROWS, 2.0 * float(estimate.error_rows or 0.0))
    if low - margin <= row <= high + margin:
        return None
    first = int(math.ceil(low - 0.5))  # (the pixel rows whose centre lies in the cut, as the Cuts step names them)
    return {"row": int(math.floor(row)), "angle": f"{float(estimate.alpha_f_deg):.3g}", "low": first,
            "high": max(first, int(math.floor(high - 0.5)))}


def _vertical_fringes(analysis) -> tuple[Optional[Fringes], str, tuple, bool]:
    """The fringes of the frame's vertical cut, why there are none, the cut for the plots (αf, I, σ) and whether the
    Yoneda band bounds the critical angle."""
    reduction, geometry = analysis.reduction, analysis.geometry
    vertical = reduction.curve("vertical")
    estimate = (reduction.markers or {}).get("yoneda")
    if analysis.incidence_preview:
        return None, NEEDS_INCIDENCE, (), False
    if vertical is None or vertical.is_empty:
        return None, NO_VERTICAL, (), False
    wavelength = float(geometry.wavelength_angstrom)
    critical = float(geometry.critical_angle_deg or 0.0)
    angles = exit_angles(vertical.x, wavelength, geometry.incidence_deg, critical)
    band = (float(estimate.alpha_f_deg) if estimate is not None and not getattr(estimate, "too_high", False)
            else None)  # (a row above any critical angle is no band: the window starts at the usual angle)
    common = assumed_critical(wavelength)
    high = band if band is not None and 0.0 < band < common else common
    fringes = film_fringes(angles, vertical.intensity, vertical.sigma, wavelength,
                           critical_deg=critical or None, critical_high_deg=high, yoneda_deg=band)
    plot = (angles, np.asarray(vertical.intensity, dtype=float), np.asarray(vertical.sigma, dtype=float))
    return fringes, "", plot, band is not None and high == band


def _thickness_nm(fringes: Optional[Fringes]) -> Optional[float]:
    """The film's thickness in nm from its fringes (the upper end of a range); None without one."""
    if fringes is None or not fringes.ok:
        return None
    value = float(fringes.thickness[0])
    return value if math.isfinite(value) and value > 0 else None


def rod_ring_on_frame(analysis, q1: float, width: float, found: Optional[CutSpacing] = None) -> dict:
    """``rod_ring_of`` for the GISAXS frame shown, with the film's thickness from the fringes of its vertical cut when
    they give one (the rows then span a period of them), and the rings the maxima of ``found`` (the cut's
    ``cut_spacing``) index in |q| under ``rings`` when no rod continues (``ring_lattice``); ``{}`` without a GISAXS
    frame."""
    reduction = getattr(analysis, "reduction", None)
    if reduction is None or reduction.kind != GISAXS or getattr(analysis, "geometry", None) is None:
        return {}
    if _geometry_in_doubt(analysis, _yoneda(analysis, (reduction.markers or {}).get("yoneda"))[0]):
        return {}
    try:
        fringes = _vertical_fringes(analysis)[0]
    except ValueError:  # (a cut too short to read)
        fringes = None
    record = rod_ring_of(analysis, q1, width, _thickness_nm(fringes),
                         first_reflection_error(found) if found is not None else 0.0)
    measured = measured_incidence(analysis) if found is not None else None
    rings = (ring_lattice(analysis, found, record, measured["error_deg"] if measured else 0.0)
             if found is not None else None)
    return {**record, "rings": rings.record(), "ring_spacing_is": RING_SPACING_IS} if rings is not None else record


def _critical_above_band(analysis, row: Row, record: dict) -> tuple[Row, dict]:
    """The film's critical angle set lies more than max(``CRITICAL_ABOVE_FLOOR_DEG``, ``CRITICAL_ABOVE_SIGMAS``
    standard errors of the band and of a measured αi) above every Yoneda band of the frame: the row asks to check it.
    Not when αi was taken from the band itself (then the band agrees with the critical angle assumed). At or above
    αi it says, band or not, that no incident beam would enter such a film."""
    geometry = analysis.geometry
    critical = float(geometry.critical_angle_deg or 0.0) if geometry.refraction else 0.0
    if critical <= 0:
        return row, record
    incidence = float(geometry.incidence_deg or 0.0)
    notes, flags = (), {}
    if _above_band(analysis, row, record, critical):
        notes += ((CRITICAL_ABOVE_NOTE, {"critical": f"{critical:.3g}"}),)
        flags["film_critical_above_band"] = True
    if 0 < incidence <= critical:
        notes += ((CRITICAL_ABOVE_INCIDENCE_NOTE, {"incidence": f"{incidence:.3g}"}),)
        flags["film_critical_above_incidence"] = True
    if not notes:
        return row, record
    mark = CHECK if row.mark == OK else row.mark
    return (replace(row, mark=mark, notes=(*row.notes, *notes), next=NEXT_FILM_CRITICAL, action="critical_angle"),
            {**record, **flags})


def _above_band(analysis, row: Row, record: dict, critical: float) -> bool:
    if row.mark != OK or not record.get("found"):
        return False
    taken = getattr(analysis, "incidence_measurement", None) or {}
    if "yoneda" in tuple(taken.get("used_estimators") or ()) and (
            taken.get("applied_deg") is not None or adopted_from_frame(taken)):
        return False
    bands = [float(value) for value in (record.get("alpha_f_deg"), record.get("second_band_alpha_f_deg"))
             if value is not None and math.isfinite(float(value))]
    if not bands:
        return False
    measured = measured_incidence(analysis)
    error = math.hypot(float(record.get("alpha_f_error_deg") or 0.0), measured["error_deg"] if measured else 0.0)
    return critical > max(bands) + max(CRITICAL_ABOVE_FLOOR_DEG, CRITICAL_ABOVE_SIGMAS * error)


def _geometry_in_doubt(analysis, yoneda_row) -> bool:
    """No αi, or a brightest diffuse row below the horizon or above any critical angle: the q_z of the rows, and so
    the rings' tops, are not to be trusted, and the Yoneda row already asks for the geometry to be checked."""
    return bool(getattr(analysis, "incidence_preview", False)) or yoneda_row.value in (BELOW_VALUE, ABOVE_VALUE)


def gisaxs_model_free_report(analysis) -> Optional[GisaxsModelFreeReport]:
    """The numbers of the frame's GISAXS cuts without a model (GISAXS only; ``None`` otherwise)."""
    reduction = getattr(analysis, "reduction", None)
    geometry = getattr(analysis, "geometry", None)
    if reduction is None or reduction.kind != GISAXS or geometry is None:
        return None
    vertical, horizontal = reduction.curve("vertical"), reduction.curve("horizontal")
    estimate = (reduction.markers or {}).get("yoneda")
    wavelength = float(geometry.wavelength_angstrom)
    critical = float(geometry.critical_angle_deg or 0.0)
    yoneda_row, yoneda = _critical_above_band(analysis, *_yoneda(analysis, estimate))
    fringes, why, plot_vertical, from_band = _vertical_fringes(analysis)
    found, plot_horizontal = None, ()
    if horizontal is not None and not horizontal.is_empty:
        try:
            found = cut_spacing(horizontal.x, horizontal.intensity, horizontal.sigma, horizontal.pixels)
        except ValueError:  # a half without measured points
            found = None
        x = np.abs(np.asarray(horizontal.x, dtype=float))
        plot_horizontal = (x, np.asarray(horizontal.intensity, dtype=float))
    bands = dict(reduction.markers or {})
    source = {"file": str(getattr(analysis, "path", "")), "frame_index": int(getattr(analysis, "frame_index", 0)),
              "vertical_columns": list(bands.get("vertical_band") or ()),
              "horizontal_rows": list(bands.get("horizontal_band") or ()), "y_label": getattr(vertical, "y_label", "")}
    inputs = {"wavelength_A": wavelength, "incidence_deg": float(geometry.incidence_deg),
              "incidence_missing": bool(analysis.incidence_preview),
              "film_critical_angle_deg": critical or None,
              "incidence_measured_on_frame": measured_incidence(analysis) is not None,
              "incidence_source": incidence_source(analysis)}
    in_plane = _in_plane_row(found)
    off = _off_band(bands.get("horizontal_band"), estimate, yoneda)
    if off is not None:
        yoneda = {**yoneda, "outside_horizontal_cut": True}
        if in_plane.mark != NONE:  # (a length read off the band: said beside it)
            in_plane = replace(in_plane, notes=((OFF_BAND_NOTE, off), *in_plane.notes))
    first = first_reflection(found) if found is not None and not _geometry_in_doubt(analysis, yoneda_row) else None
    rod_ring = (rod_ring_of(analysis, *first, _thickness_nm(fringes), first_reflection_error(found))
                if first is not None else {})
    measured = measured_incidence(analysis)
    rings = ring_lattice(analysis, found, rod_ring, measured["error_deg"] if measured else 0.0)
    seen = ((tuple(rings.structure.positions), rings.critical_deg, rings.qz if rings.fitted else None)
            if rings is not None else seen_rings(analysis, found, rod_ring))  # (unindexed rings cross it too)
    if rings is not None:
        rod_ring = {**rod_ring, "rings": rings.record(), "ring_spacing_is": RING_SPACING_IS}
    if (seen is not None and fringes is not None and (fringes.ok or fringes.reason == IRREGULAR)
            and _on_rings(analysis, fringes, *seen)):
        fringes = replace(fringes, ok=False, reason=CROSSINGS, reason_values={}, fits=())
    if rings is not None and not rings.tentative:
        in_plane = _rings_row(rings, found)
    elif rings is not None and found.spacing is not None:  # (the lattice and its step are in the row Rod or ring)
        _template, said, _notes = structure_values(rings.structure)
        values = {"index": said.get("index", ""), "ring_d": said.get("d", ""),  # (not "d": no value in a table)
                  "critical": f"{rings.critical_deg:.3g}"}
        notes = ((CUT_MAXIMUM_NOTE, {"d": _n(found.spacing.distance_nm)}),)
        if math.isfinite(rings.critical_set_deg):  # (the rings index only at another αc than the film's set)
            in_plane = Row("in_plane", IN_PLANE, NONE, RINGS_PENDING_SET,
                           {**values, "set": f"{rings.critical_set_deg:.3g}"}, RINGS_PENDING_SET_TIP, notes=notes)
        else:
            in_plane = Row("in_plane", IN_PLANE, NONE, RINGS_PENDING, values, RINGS_PENDING_TIP, notes=notes)
    elif rod_ring.get("verdict") == "not_rod" and in_plane.mark != NONE:  # (no rod: likely no spacing of the plane)
        kept = tuple(note for note in in_plane.notes if note[0] not in LONE_TEMPLATES)  # (in-plane ratios: no rings')
        in_plane = replace(in_plane, mark=CHECK if in_plane.mark == OK else in_plane.mark,
                           notes=(*kept, (FOR_RINGS_NOTE, {})))
    orientation = _orientation_row(rod_ring)
    thickness = _thickness_row(fringes, why, from_band)
    if seen is not None and fringes is not None and fringes.ok:  # (crossings not shown, but the rings are there)
        thickness = replace(thickness, mark=CHECK if thickness.mark == OK else thickness.mark,
                            notes=(*thickness.notes, (RINGS_CROSS_NOTE, {})))
    rows = (thickness, in_plane, *([orientation] if orientation else []), yoneda_row)
    return GisaxsModelFreeReport(rows, source, fringes, found, yoneda, plot_vertical, plot_horizontal, inputs,
                                 rod_ring)


def numbers_without_model(analysis) -> dict:
    """``{"numbers_without_model": record}`` of a GISAXS frame (the thickness from fringes, the in-plane length and
    structure, the Yoneda band: what Results shows), for the frame's export record; ``{}`` otherwise."""
    try:
        report = gisaxs_model_free_report(analysis)
    except ValueError:  # (a cut too short to read: the export goes on without it)
        return {}
    return {} if report is None else {"numbers_without_model": report.record()}


def write_gisaxs_model_free(report: GisaxsModelFreeReport, path: Path, header: Optional[dict] = None) -> Path:
    """The rows as CSV (``#`` lines: the source, the settings, the full record) at ``path`` (``.csv``)."""
    path = Path(path)
    lines = ["# GIMaP numbers without a model of the GISAXS cuts (Physics and Methods 8.8)"]
    lines += [f"# {key}: {value}" for key, value in (header or {}).items()]
    lines.append("# record: " + json.dumps(report.record(), ensure_ascii=False, sort_keys=True, default=str))
    lines.append("quantity,value,status")
    for row in report.rows:
        lines.append(",".join((row.name, '"' + row_text(row).replace('"', "'") + '"', row.mark)))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


__all__ = ["GisaxsModelFreeReport", "exit_angles", "gisaxs_model_free_report", "incidence_source", "measured_incidence",
           "numbers_without_model", "write_gisaxs_model_free"]
