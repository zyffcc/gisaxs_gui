"""The names of the quantities, and the analysis' English sentences in the interface language."""

from __future__ import annotations

import math
import re
from functools import lru_cache

from src.gimap.app.presentation.i18n import current_language, tr, trf

from ..application.messages import MESSAGES

EXCESS = "excess"
"""The key of the one quantity that needs neither a network nor a fit."""
GROUPS = (
    ("Scattering", (EXCESS,)),
    ("Spheres", ("R_small", "s_small", "h_small", "R_large", "s_large", "h_large")),
    ("Arrangement", ("spacing", "omega", "cluster_share", "fractal_df", "fractal_xi")),
    ("Water and film", ("water_film", "surface", "depth", "cnf_thickness", "cnf_solid", "pore_water")),
    ("Substrate and beam", ("bare_factor", "beam_share", "smear_deg")),
)
NAMES: dict[str, tuple[str, str, str]] = {
    EXCESS: ("Above the substrate", "%",
             "How much more the frame scatters than the bare substrate at q_y 0.1–1 nm⁻¹ (100 %: twice as much), "
             "straight from the counts"),
    "R_small": ("Radius, small spheres", "nm", "The median radius of the small spheres (3–8 nm)"),
    "s_small": ("Width of their sizes", "", "Log-normal width: 0.1 is a spread of about 10 %"),
    "h_small": ("Gold in small spheres", "nm", "As a compact layer. Only its ratio to the gold in large spheres is "
                                               "reliable while the intensity scale is not calibrated."),
    "R_large": ("Radius, large spheres", "nm", "The median radius of the large spheres (8–32 nm)"),
    "s_large": ("Width of their sizes", "", "Log-normal width: 0.1 is a spread of about 10 %"),
    "h_large": ("Gold in large spheres", "nm", "As a compact layer. Only its ratio to the gold in small spheres is "
                                               "reliable while the intensity scale is not calibrated."),
    "spacing": ("Distance / diameter", "", "The distance between neighbouring spheres over their mean diameter"),
    "omega": ("Spread of the distances", "", "Relative spread of the distances between neighbours"),
    "cluster_share": ("Share in clusters", "", "The share of the spheres on the surface that lie in fractal clusters"),
    "fractal_df": ("Fractal dimension", "", "Of the clusters: 1.5 is open, 2.9 nearly compact"),
    "fractal_xi": ("Size of the clusters", "nm", "The correlation length of the clusters"),
    "water_film": ("Water film", "nm", "0.1 nm is the lowest value of the model: dry"),
    "surface": ("Share on the film", "", "The share of the gold on the surface of the cellulose film; the rest is in it"),
    "depth": ("Depth of the gold", "nm", "The gold in the film thins out with this length below its surface"),
    "cnf_thickness": ("Film thickness", "nm", "Of the cellulose film"),
    "cnf_solid": ("Cellulose in the film", "", "The share of the film's volume that is cellulose"),
    "pore_water": ("Water in the pores", "", "The share of the film's pores that is filled with water"),
    "bare_factor": ("Change of the substrate", "", "The substrate's own scattering against its bare frames"),
    "beam_share": ("Scattering on the way", "", "The share of the bare frames' scattering that the sample does not "
                                                "change: windows, slits and air"),
    "smear_deg": ("Blur of the exit angle", "°", "The blur of the pattern along the exit angle"),
}
"""(name, unit, explanation) of every quantity; the names of two populations' widths are told apart by their row."""
TRANSLATED_FIELDS = ("reason", "start")
_FIELD = re.compile(r"\{(\w+)\}")


def name_of(key: str, *, unit: bool = False) -> str:
    """A quantity's name in the interface language, unambiguous by itself."""
    name, symbol, _tip = NAMES[key]
    text = tr(name)
    if key in ("s_small", "s_large"):
        text = trf("{name} ({which})", name=text, which=tr("small" if key == "s_small" else "large"))
    return f"{text} ({symbol})" if unit and symbol else text


def joined(names) -> str:
    """Names as one list (``、`` between Chinese ones)."""
    return ("、" if current_language() == "zh" else ", ").join(names)


def number(value: float) -> str:
    """Three significant digits."""
    return f"{value:.3g}"


def interval(value: float, low: float, high: float) -> tuple[str, str]:
    """(the value, its interval), both with as many decimals as the interval is wide (at least one digit)."""
    decimals = 0
    for size in (0.5 * (high - low), abs(value)):
        if size > 0 and math.isfinite(size):
            decimals = max(decimals, min(6, math.ceil(-math.log10(size))))
    return f"{value:.{decimals}f}", f"{low:.{decimals}f} – {high:.{decimals}f}"


@lru_cache(maxsize=None)
def _pattern(template: str) -> re.Pattern:
    parts, last = [], 0
    for field in _FIELD.finditer(template):
        parts += [re.escape(template[last:field.start()]), f"(?P<{field.group(1)}>.+?)"]
        last = field.end()
    return re.compile("".join([*parts, re.escape(template[last:])]), re.DOTALL)


def message_text(message: str) -> str:
    """A sentence of the analysis (``application/messages.py``) in the interface language; any other text (of the
    operating system, of a reader) as it is."""
    for template in MESSAGES:
        found = _pattern(template).fullmatch(message) if "{" in template else None
        if found is not None:
            values = {name: message_text(value) if name in TRANSLATED_FIELDS else value
                      for name, value in found.groupdict().items()}
            return trf(template, **values)
    return tr(message)


__all__ = ["EXCESS", "GROUPS", "NAMES", "interval", "joined", "message_text", "name_of", "number"]
