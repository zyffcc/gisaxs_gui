"""Calibration standard lookup and source-name detection rules."""

from __future__ import annotations

import re
from pathlib import Path

from .models import CalibrationStandard
from .scientific_kernel import STANDARDS, available_standards


STANDARD_SOURCE_ALIASES = {
    "agbh": ("agbh", "agbeh", "behenate"),
    "lab6": ("lab6", "lanthanum_hexaboride"),
    "ceo2": ("ceo2", "cerium_dioxide"),
}
NAMED_WITH_A_CALIBRATION_WORD = {
    "si": ("si", "silicon"),
    "au": ("au", "gold"),
    "al2o3": ("al2o3", "alumina", "corundum"),
    "cr2o3": ("cr2o3", "eskolaite"),
}
"""Names that are also samples or substrates (a film on Si, Au particles, an Al2O3 layer): a standard only beside
a word of CALIBRATION_WORDS in the path, or by its certificate (CERTIFICATES)."""
STANDARD_WORDS = {"agbh": ("agbe",)}
"""Names that count only as a whole word of the path (``AgBe_20s.edf``), not inside a longer word."""
CALIBRATION_WORDS = ("powder", "std", "standard", "calibrant", "cal", "nist")
CERTIFICATES = {"si": re.compile(r"srm[\s_-]*640"), "al2o3": re.compile(r"srm[\s_-]*676")}
"""NIST SRM 640 is a silicon powder, SRM 676 a corundum powder."""


def standard_options() -> tuple[CalibrationStandard, ...]:
    return available_standards()


def detect_standard_keys(source_path: str | Path) -> tuple[str, ...]:
    source_name = str(source_path).lower()
    words = [word for word in re.split(r"[^a-z0-9]+", source_name) if word]
    keys = tuple(
        key
        for key, aliases in STANDARD_SOURCE_ALIASES.items()
        if any(alias in source_name for alias in aliases)
        or any(word in STANDARD_WORDS.get(key, ()) for word in words)
    )
    if "lab6" in keys and "ceo2" in keys:  # a mixed calibrant: fit both line sets at once
        return ("lab6_ceo2", *keys)
    context = any(word in CALIBRATION_WORDS or word.startswith("calib") for word in words)
    joined = {alias + word for alias in sum(NAMED_WITH_A_CALIBRATION_WORD.values(), ()) for word in CALIBRATION_WORDS}
    named = tuple(key for key, aliases in NAMED_WITH_A_CALIBRATION_WORD.items()
                  if (context and any(word in aliases for word in words))
                  or any(word in joined and word.startswith(aliases) for word in words)  # SiPowder_001.tif
                  or (key in CERTIFICATES and CERTIFICATES[key].search(source_name)))
    return keys + named


def standard_display_name(key: str) -> str:
    standard = STANDARDS.get(key)
    return standard.display_name if standard else key


def standard_q_values(key: str) -> tuple[float, ...]:
    resolved_key = "agbh" if key == "auto" else key
    standard = STANDARDS.get(resolved_key)
    return standard.q_values_inv_angstrom if standard else ()
