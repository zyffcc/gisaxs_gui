"""Common phases of thin-film GIWAXS shipped with GIMaP: substrates and electrodes, perovskites and their precursors.

Each is an entry of the Crystallography Open Database (public domain), kept in ``library/<key>.cif`` unchanged below a
header that names the entry and its publication: a room-temperature bulk structure to compare a film with. A phase
from the library is recorded as ``library:<key>`` (``LIBRARY_PREFIX``), so a record or a saved set-up finds it in any
installation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.gimap.shared.reproduction import LIBRARY_PREFIX, is_library_source

LIBRARY_FOLDER = Path(__file__).with_name("library")
SUBSTRATES = "Substrates and electrodes"
PEROVSKITES = "Perovskites and precursors"
GROUPS = (SUBSTRATES, PEROVSKITES)
UNKNOWN_PHASE = "GIMaP's library has no phase {key}."


@dataclass(frozen=True)
class LibraryPhase:
    key: str
    name: str
    group: str
    cod: int
    """The entry of the Crystallography Open Database."""
    reference: str
    """The publication of the structure."""
    temperature: str = ""
    """As the entry gives it ("" when it gives none)."""

    @property
    def source(self) -> str:
        return LIBRARY_PREFIX + self.key

    @property
    def path(self) -> Path:
        return LIBRARY_FOLDER / f"{self.key}.cif"

    def citation(self) -> str:
        """The reference, the entry and the temperature, for tooltips, records and reports."""
        measured = f"; {self.temperature}" if self.temperature else ""
        return f"{self.reference}; COD {self.cod}{measured}"


_STOUMPOS_2013 = "Stoumpos, Malliakas & Kanatzidis, Inorg. Chem. 52 (2013) 9019–9038, doi:10.1021/ic401215x"
_WYCKOFF_1963 = "Wyckoff, Crystal Structures, vol. 1 (Interscience, 1963)"

LIBRARY: tuple[LibraryPhase, ...] = (
    LibraryPhase("si", "Si", SUBSTRATES, 9011998,
                 "Hom, Kiszenick & Post, J. Appl. Cryst. 8 (1975) 457–458, doi:10.1107/S0021889875010965", "298 K"),
    LibraryPhase("au", "Au", SUBSTRATES, 9008463, _WYCKOFF_1963 + " 7–83"),
    LibraryPhase("ag", "Ag", SUBSTRATES, 9008459, _WYCKOFF_1963 + " 7–83"),
    LibraryPhase("in2o3", "In₂O₃ (ITO)", SUBSTRATES, 2310009,
                 "Marezio, Acta Cryst. 20 (1966) 723–728, doi:10.1107/S0365110X66001749"),
    LibraryPhase("sno2", "SnO₂ (FTO)", SUBSTRATES, 2101853,
                 "Bolzan, Fong, Kennedy & Howard, Acta Cryst. B 53 (1997) 373–380, doi:10.1107/S0108768197001468"),
    LibraryPhase("tio2_anatase", "TiO₂ (anatase)", SUBSTRATES, 9008213,
                 "Horn, Schwerdtfeger & Meagher, Z. Kristallogr. 136 (1972) 273–281, "
                 "doi:10.1524/zkri.1972.136.3-4.273", "298 K"),
    LibraryPhase("zno", "ZnO (wurtzite)", SUBSTRATES, 2300450,
                 "Schreyer, Guo, Thirunahari, Gao & Garland, J. Appl. Cryst. 47 (2014) 659–667, "
                 "doi:10.1107/S1600576714003379", "298 K"),
    LibraryPhase("pbi2", "PbI₂", PEROVSKITES, 9009114, _WYCKOFF_1963 + " 239–444"),
    LibraryPhase("mapbi3", "MAPbI₃ (tetragonal)", PEROVSKITES, 4335638, _STOUMPOS_2013, "293 K"),
    LibraryPhase("fapbi3_alpha", "α-FAPbI₃ (cubic)", PEROVSKITES, 7236563,
                 "Huang et al., J. Mater. Chem. A 5 (2017) 8537, doi:10.1039/C7TA01441D", "300 K"),
    LibraryPhase("fapbi3_delta", "δ-FAPbI₃ (hexagonal)", PEROVSKITES, 4335640, _STOUMPOS_2013, "293 K"),
    LibraryPhase("cspbbr3", "CsPbBr₃ (orthorhombic)", PEROVSKITES, 4510745,
                 "Stoumpos et al., Cryst. Growth Des. 13 (2013) 2722, doi:10.1021/cg400645t", "293 K"),
)


def library_phase(key_or_source: str) -> LibraryPhase:
    """The entry of ``si`` or ``library:si`` (ValueError for one the library does not have)."""
    key = str(key_or_source)
    key = key[len(LIBRARY_PREFIX):] if key.startswith(LIBRARY_PREFIX) else key
    for entry in LIBRARY:
        if entry.key == key:
            return entry
    raise ValueError(UNKNOWN_PHASE.format(key=key))


__all__ = ["GROUPS", "LIBRARY", "LIBRARY_FOLDER", "LIBRARY_PREFIX", "LibraryPhase", "PEROVSKITES", "SUBSTRATES",
           "UNKNOWN_PHASE", "is_library_source", "library_phase"]
