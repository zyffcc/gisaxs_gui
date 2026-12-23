"""The structure a set of Bragg peaks is consistent with, from the ratios of their positions (Physics and Methods 6.12).

Ordered mesophases — block copolymers, surfactant and lipid phases, mesoporous silica — give Bragg peaks at fixed
ratios q_n / q₁ of the lowest one: lamellae 1:2:3:4, hexagonally packed cylinders 1:√3:2:√7:3, body-centred cubic
spheres 1:√2:√3:2, face-centred cubic √3:√4:√8:√11 and the double gyroid (Ia3̄d) √6:√8:√14:√16:√20. Only these five
are checked: their ratios have no free parameter (a hexagonal close packing or Fddd has axial ratios that let them
match nearly any set of peaks).

``structure(positions, delta)`` takes the q of the maxima (Å⁻¹, the lowest one taken as the first reflection) and the
uncertainty of one position. A maximum matches an allowed ratio r within max(``RATIO_TOLERANCE`` · r,
(1 + r) δ / q₁). A structure is named when it explains every maximum up to ``JUDGED`` × q₁ (lamellae: their tenth
order), with at least ``MIN_PEAKS`` maxima (``MIN_CUBIC`` for a cubic one) and no more of its reflections up to the highest maximum unseen than seen
(a dense lattice explains nearly any few maxima far out by chance); of several that do, the one with the fewest reflections up to the highest maximum is named
(the reflections of lamellae and of cylinders are among those of BCC, and those of FCC among the gyroid's: the
sparser lattice is named unless a reflection only the denser one has is seen). Another that explains them with at most
half as many reflections unseen as seen is said to fit too, with the reflections it would add. Maxima further out
are not judged (a particle's form factor), and a first maximum at q₁ ≥ ``MESOSCALE_Q`` is an atomic reflection, not
judged at all. q₁ is fitted to all matched maxima (q_n = r_n q₁, least squares through the origin). Reflections allowed but not
seen are listed: a form factor can extinguish orders (symmetric lamellae lose the even ones), so they are a note,
not a reason against the structure.

The result is "consistent with": the ratios of a one-dimensional curve cannot prove a structure, and in a GISAXS
film a horizontal cut holds only the in-plane spacings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Optional, Sequence

RATIO_TOLERANCE = 0.015
"""A maximum matches a reflection within this share of its ratio (or the position's own uncertainty, if larger)."""
MIN_PEAKS = 3
"""Fewest maxima to name a structure: the first and two more …"""
MIN_CUBIC = 4
"""… and for a cubic one, whose reflections lie so close that three maxima fall on them by chance about one time in
twelve (four: one in a hundred)."""
MESOSCALE_Q = 0.3
"""Å⁻¹: a first maximum below it (d₁ above 2.1 nm) can be the first reflection of a mesophase."""
PROMINENT_SHARE = 0.05
"""With strengths given, maxima weaker than this share of the strongest are not judged (a stray bump on a curve)."""
FIRST_CANDIDATES = 2
"""… and the lowest this many prominent maxima are each tried as the first reflection."""
JUDGED = 5.0
"""Maxima above this × q₁ are not judged (a particle's form factor, or reflections too dense to tell apart); lamellae
are judged up to their tenth order."""


@dataclass(frozen=True)
class Lattice:
    key: str
    name: str
    """The structure in words, as the interface shows it."""
    squares: tuple[int, ...]
    """The allowed h² + k² + l² (h² + hk + k² for cylinders, n² for lamellae) of the first reflections, ascending."""
    first: str
    """The first reflection's index, for its spacing d (d₁₀ of cylinders, d₁₁₀ of BCC …)."""
    length: str
    """What ``a`` is, in words."""
    factor: float
    """a = factor · d₁."""
    relative: bool = True
    """Ratios written relative to the first (1:√3:2), or as the square roots of h² + k² + l² (√6:√8:√14)."""
    cubic: bool = False

    def ratios(self) -> tuple[float, ...]:
        return tuple(math.sqrt(m / self.squares[0]) for m in self.squares)

    def label(self, m: int) -> str:
        """The ratio of reflection m as written: 2 and √3 relative to the first, √8 of h² + k² + l²."""
        if not self.relative:
            return f"√{m}"
        n = m // self.squares[0]
        root = math.isqrt(n)
        return str(root) if root * root == n else f"√{n}"


# The allowed reflections up to JUDGED × the first (lamellae: up to ten orders).
LAMELLAE = Lattice("lamellae", "lamellae", tuple(n * n for n in range(1, 11)), "001", "period", 1.0)
HEXAGONAL = Lattice("hexagonal", "hexagonally packed cylinders", (1, 3, 4, 7, 9, 12, 13, 16, 19, 21, 25), "10",
                    "centre-to-centre distance", 2.0 / math.sqrt(3.0))
BCC = Lattice("bcc", "body-centred cubic spheres (BCC)", (
    2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50), "110",
    "cubic lattice parameter", math.sqrt(2.0), cubic=True)
FCC = Lattice("fcc", "face-centred cubic spheres (FCC)", (
    3, 4, 8, 11, 12, 16, 19, 20, 24, 27, 32, 35, 36, 40, 43, 44, 48, 51, 52, 56, 59, 64, 67, 68, 72, 75), "111",
    "cubic lattice parameter", math.sqrt(3.0), relative=False, cubic=True)
GYROID = Lattice("gyroid", "double gyroid (Ia3̄d)", (
    6, 8, 14, 16, 20, 22, 24, 26, 30, 32, 38, 40, 42, 46, 48, 50, 52, 54, 56, 62, 64, 66, 68, 70, 72, 74, 78, 80, 84,
    86, 88, 90, 94, 96, 98, 100, 102, 104, 106, 110, 114, 116, 118, 120, 122, 126, 128, 134, 136, 138, 140, 142, 144,
    146, 148, 150), "211", "cubic lattice parameter", math.sqrt(6.0), relative=False, cubic=True)
LATTICES = (LAMELLAE, HEXAGONAL, BCC, FCC, GYROID)

FEW_MAXIMA = "{count} maxima only: a structure needs at least three"
CUBIC_NEEDS_FOUR = ("3 maxima at {ratios} fit {structure}, but three maxima fall on the close reflections of a cubic "
                    "structure by chance: a fourth decides")
ATOMIC = "the first maximum at q = {q} Å⁻¹ is an atomic reflection, not a mesophase's"
UNEXPLAINED = "the maxima at {ratios} × q₁ are no reflections of one structure (mixed phases, or a form factor)"


@dataclass(frozen=True)
class Structure:
    """What the maxima are consistent with; ``lattice`` is None when no structure explains them (``reason``)."""

    lattice: Optional[Lattice] = None
    q1: float = math.nan
    """The first reflection's q (Å⁻¹), fitted to all matched maxima."""
    q1_err: float = math.nan
    matched: tuple[int, ...] = ()
    """The reflections (as h² + k² + l²) the maxima matched, ascending."""
    missing: tuple[int, ...] = ()
    """Reflections allowed between the first and the highest maximum but not seen."""
    also: tuple[tuple[str, str], ...] = ()
    """The other structures that explain every maximum too with at most half as many reflections unseen as seen
    (denser lattices), each as (name, the ratios of its reflections not seen)."""
    reason: str = ""
    reason_values: dict = field(default_factory=dict)
    below: tuple[float, ...] = ()
    """Prominent maxima below the first reflection (Å⁻¹), not part of the structure (``structure``'s ``strengths``)."""
    positions: tuple[float, ...] = ()
    """The q (Å⁻¹) of the maxima matched, in the order of ``matched``."""

    @property
    def ok(self) -> bool:
        return self.lattice is not None

    @property
    def d1(self) -> float:
        """The first reflection's spacing 2π/q₁ (Å)."""
        return 2.0 * math.pi / self.q1 if self.ok else math.nan

    @property
    def d1_err(self) -> float:
        return self.d1 * self.q1_err / self.q1 if self.ok else math.nan

    @property
    def a(self) -> float:
        """The lattice length (Å): the period of lamellae, the centre distance of cylinders, the cubic parameter."""
        return self.lattice.factor * self.d1 if self.ok else math.nan

    @property
    def a_err(self) -> float:
        return self.lattice.factor * self.d1_err if self.ok else math.nan

    def ratios(self, reflections: Sequence[int] = ()) -> str:
        """The matched (or given) reflections as ratios, 1:√3:2."""
        return ":".join(self.lattice.label(m) for m in (reflections or self.matched)) if self.ok else ""

    def record(self) -> dict:
        if not self.ok:
            return {"structure": None, "reason": self.reason.format(**self.reason_values) if self.reason else ""}
        return {"structure": self.lattice.key, "name": self.lattice.name, "ratios": self.ratios(), "q1_inv_A": self.q1,
                "q1_err_inv_A": self.q1_err, "d1_A": self.d1, "d1_err_A": self.d1_err,
                "first_reflection": self.lattice.first, "a_A": self.a, "a_err_A": self.a_err,
                "a_is": self.lattice.length, "not_seen": self.ratios(self.missing) if self.missing else "",
                "also_consistent_with": [name for name, _unseen in self.also],
                "maxima_below_inv_A": list(self.below), "positions_inv_A": list(self.positions)}


def _match(lattice: Lattice, positions: Sequence[float], delta: float) -> Optional[tuple[dict, float, float]]:
    """``(reflection → position, q₁, σ(q₁))`` when every position up to the lattice's last tabulated reflection is
    one of its reflections, else None."""
    ratios = lattice.ratios()
    first = positions[0]
    matched: dict[int, float] = {}
    for position in positions:
        ratio = position / first
        if ratio > max(JUDGED, ratios[-1]) * (1.0 + RATIO_TOLERANCE):
            break  # beyond the judged range
        tolerance = max(RATIO_TOLERANCE * ratio, (1.0 + ratio) * delta / first)
        distance, m = min((abs(ratio - r), m) for r, m in zip(ratios, lattice.squares))
        if distance > tolerance or m in matched:
            return None
        matched[m] = position
    if len(matched) < MIN_PEAKS:
        return None
    r = [math.sqrt(m / lattice.squares[0]) for m in matched]
    q = list(matched.values())
    norm = sum(x * x for x in r)
    q1 = sum(x * y for x, y in zip(r, q)) / norm
    scatter = math.sqrt(sum((y - x * q1) ** 2 for x, y in zip(r, q)) / max(1, len(r) - 1) / norm)
    return matched, q1, max(scatter, delta / math.sqrt(norm))


def structure(positions: Sequence[float], delta: float, strengths: Optional[Sequence[float]] = None, *,
              share: float = PROMINENT_SHARE) -> Structure:
    """The structure the maxima at ``positions`` (Å⁻¹) are consistent with (module docstring); ``delta`` is the
    uncertainty of one position (Å⁻¹): half a bin of a maximum found on the curve, or its fitted error.
    ``strengths`` (a significance or height per maximum): maxima below ``share`` (``PROMINENT_SHARE``) of the
    strongest are left out, and the second prominent maximum is tried as the first reflection too (the first can be
    the edge of the beam stop's shadow): the maxima below a structure's first reflection are then given in
    ``below``."""
    pairs = [(float(p), 1.0 if strengths is None else float(w)) for p, w in
             zip(positions, strengths if strengths is not None else positions) if math.isfinite(p) and p > 0]
    strongest = max((w for _p, w in pairs), default=0.0)
    positions = sorted(p for p, w in pairs if w >= share * strongest)
    first = _named(positions, delta)
    if first.ok or strengths is None:
        return first
    for start in range(1, min(FIRST_CANDIDATES, len(positions))):
        later = _named(positions[start:], delta)
        if later.ok:
            return replace(later, below=tuple(positions[:start]))
    return first


def _named(positions: list[float], delta: float) -> Structure:
    """The structure whose first reflection is the lowest of ``positions`` (ascending)."""
    if positions and positions[0] >= MESOSCALE_Q:
        return Structure(reason=ATOMIC, reason_values={"q": f"{positions[0]:.4g}"})
    if len(positions) < MIN_PEAKS:
        return Structure(reason=FEW_MAXIMA, reason_values={"count": len(positions)})
    fits, weak = [], []  # weak: cubic structures on three maxima, named only as another that fits
    for lattice in LATTICES:
        found = _match(lattice, positions, delta)
        if found is None or len(_missing(lattice, found[0])) > len(found[0]):  # mostly unseen: chance
            continue
        matched, q1, q1_err = found
        entry = (sum(1 for m in lattice.squares if m <= max(matched)), lattice, matched, q1, q1_err)
        (weak if lattice.cubic and len(matched) < MIN_CUBIC else fits).append(entry)
    if not fits and weak:
        _count, lattice, matched, *_rest = weak[0]
        return Structure(reason=CUBIC_NEEDS_FOUR, reason_values={
            "ratios": ":".join(lattice.label(m) for m in sorted(matched)), "structure": lattice.name})
    if not fits:
        first = positions[0]
        ratios = ", ".join(f"{p / first:.3f}" for p in positions[1:])
        return Structure(reason=UNEXPLAINED, reason_values={"ratios": ratios})
    fits.sort(key=lambda item: item[0])
    _count, lattice, matched, q1, q1_err = fits[0]
    also = []
    for _count, other, seen, *_rest in sorted(fits[1:] + weak, key=lambda item: item[0]):
        unseen = _missing(other, seen)
        if 2 * len(unseen) <= len(seen):
            also.append((other.name, ":".join(other.label(m) for m in unseen)))
    return Structure(lattice, q1, q1_err, tuple(sorted(matched)), _missing(lattice, matched), tuple(also),
                     positions=tuple(matched[m] for m in sorted(matched)))


def _missing(lattice: Lattice, matched) -> tuple[int, ...]:
    highest = max(matched)
    return tuple(m for m in lattice.squares if m <= highest and m not in matched)


TEMPLATES = (FEW_MAXIMA, ATOMIC, UNEXPLAINED, CUBIC_NEEDS_FOUR)

__all__ = ["ATOMIC", "BCC", "CUBIC_NEEDS_FOUR", "FCC", "FEW_MAXIMA", "GYROID", "HEXAGONAL", "JUDGED", "LAMELLAE",
           "LATTICES", "MESOSCALE_Q", "MIN_CUBIC", "MIN_PEAKS", "RATIO_TOLERANCE", "Structure", "TEMPLATES",
           "UNEXPLAINED", "structure"]
