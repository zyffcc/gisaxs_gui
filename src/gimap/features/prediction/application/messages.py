"""The sentences of the analysis for the user, as English templates: records keep the English, the page finds the
template again and shows it in the interface language (``presentation/texts.py``)."""

from __future__ import annotations

from ..domain.spray import fit, network

UNUSABLE = "{file} cannot be used: {reason}"
"""A .poni file or a network."""
# a run before its analysis
NO_GEOMETRY = ("No geometry for this detector ({detector}, {columns} × {rows} pixels): calibrate it, or put one .poni "
               "file into the run's folder.")
NO_FRAME_READ = "{file} cannot be read: {reason}"
OTHER_SHAPE = "it is for {columns} × {rows} pixels"
ENERGY = "The photon energy of {profile} ({energy} keV) is outside {low}–{high} keV."
NO_ANGLE = "Neither {file} nor {profile} states the incidence angle."
NO_FOLDER = "The folder cannot be read: {reason}"
# its substrate
NEEDS_BARE = "A cellulose film needs frames of the bare substrate: its own scattering is not modelled."
AMBIGUOUS_PULSE = ("A frame and the first pulse share the same second. Restore the original file times or enter "
                   "a verified bare frame count in Options.")
NO_BARE_YET = "No frame of the bare substrate was found before the first pulse. Check the detector and spray log clocks."
NO_FRAME = "None of the first frames could be read: {reason}"
# single frames
FRAME_FAILED = "{file} was left out: {reason}"
NOT_A_FRAME = "{file} is not a two-dimensional frame"
MASK_SHAPE = "The mask has {columns} × {rows} pixels, the frame {frame_columns} × {frame_rows}"
FRAME_WITHOUT_ANGLE = "{file} states no incidence angle"
FRAME_SHAPE = "{file} has another size than the frames before it"
# the network
NETWORK_ENERGY = "The network {name} is for {network} keV; the frames were taken at {frames} keV."
NETWORK_ANGLES = "The network was not asked: it needs a frame at {angles} with frames of the bare substrate at that angle."
ESTIMATE_FAILED = "The network could not be asked: {reason}"
NETWORK_MISSING = "{file} was not found"
NETWORK_RECORD = "{file} has no readable record {record} beside it"
NETWORK_OTHER = "{file} is not the file its record {record} describes"
NETWORK_NO_FOLDER = "There is no user data folder to copy the network into."
# fits and rankings
FIT_FAILED = "The fit of state {number} failed: {reason}"
RANK_FAILED = "The incidence angles could not be ranked: {reason}"
FAILED = "The computation failed"
STOPPED = "Stopped"

MESSAGES = (
    AMBIGUOUS_PULSE, NO_GEOMETRY, NO_FRAME_READ, OTHER_SHAPE, ENERGY, NO_ANGLE, NO_FOLDER, NEEDS_BARE, NO_BARE_YET, NO_FRAME,
    FRAME_FAILED, NOT_A_FRAME, MASK_SHAPE, FRAME_WITHOUT_ANGLE, FRAME_SHAPE, NETWORK_ENERGY, NETWORK_ANGLES,
    ESTIMATE_FAILED, NETWORK_MISSING, NETWORK_RECORD, NETWORK_OTHER, UNUSABLE, NETWORK_NO_FOLDER, FIT_FAILED,
    RANK_FAILED, FAILED, STOPPED, *network.MESSAGES, *fit.MESSAGES,
)

__all__ = [
    "AMBIGUOUS_PULSE", "ENERGY", "ESTIMATE_FAILED", "FAILED", "FIT_FAILED", "FRAME_FAILED", "FRAME_SHAPE", "FRAME_WITHOUT_ANGLE",
    "MASK_SHAPE", "MESSAGES", "NEEDS_BARE", "NETWORK_ANGLES", "NETWORK_ENERGY", "NETWORK_MISSING", "NETWORK_NO_FOLDER",
    "NETWORK_OTHER", "NETWORK_RECORD", "NOT_A_FRAME", "NO_ANGLE", "NO_BARE_YET", "NO_FOLDER", "NO_FRAME",
    "NO_FRAME_READ", "NO_GEOMETRY", "OTHER_SHAPE", "RANK_FAILED", "STOPPED", "UNUSABLE",
]
