"""Where the reflections of an ordered mesophase in a film lie (Physics and Methods 8.9): positions only.

Six structures with one lattice plane parallel to the substrate and every azimuth about the substrate normal (a
fibre texture, the usual state of a film), and five lattices of domains in every orientation:

* lamellae parallel to the substrate: Bragg sheets at q_z = 2πn/d, extended along q_∥;
* lamellae standing on the substrate: Bragg rods at q_∥ = 2πn/d, extended along q_z;
* cylinders lying in the plane, hexagonally packed, their (10) planes parallel to the substrate: spots of the
  two-dimensional lattice in the plane normal to the cylinders, at q_∥ = |k| (√3/2) q₁₀ and q_z = (h + k/2) q₁₀;
* cylinders standing on the substrate, hexagonally packed: rods at q_∥ = q₁₀ √(h² + hk + k²);
* spheres on a body-centred cubic lattice, (110) parallel to the substrate, and
* spheres on a face-centred cubic lattice, (111) parallel to the substrate: spots of the reciprocal lattice
  (h + k + l even; h, k, l all even or all odd) at q_z = G · n̂ and q_∥ = √(|G|² − q_z²);
* lamellae, hexagonally packed cylinders, BCC and FCC spheres and the double gyroid in domains of every orientation:
  each reflection a ring of radius |q| = q₁ (m / m₁)^½ in the film (m = h² + k² + l², h² + hk + k² or n²).

The spacing given is d₁ of the first reflection (the lamellar period, d₁₀, d₁₁₀, d₁₁₁); the lattice length is
``Lattice.factor`` · d₁ (``shared.mesophase``). ``vertical_scale`` is the spacing normal to the substrate divided by
the spacing in the plane: a film that shrank on drying has it below 1, and its spots move to q_z / scale. It does not
apply to lamellae or standing cylinders, whose one spacing is given directly.

The q_z here are those of the lattice inside the film; where a spot or sheet appears on the detector follows from
refraction and the two DWBA channels (``crystal.fibre``)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.gimap.shared.mesophase import BCC, FCC, GYROID, HEXAGONAL, LAMELLAE, Lattice

from .crystal import hkl_text

SPOT, ROD, SHEET, RING = "spot", "rod", "sheet", "ring"
LAMELLAE_PARALLEL = "lamellae_parallel"
LAMELLAE_STANDING = "lamellae_standing"
CYLINDERS_LYING = "cylinders_lying"
CYLINDERS_STANDING = "cylinders_standing"
BCC_110 = "bcc_110"
FCC_111 = "fcc_111"
LAMELLAE_RINGS, CYLINDERS_RINGS, BCC_RINGS, FCC_RINGS, GYROID_RINGS = (
    "lamellae_rings", "cylinders_rings", "bcc_rings", "fcc_rings", "gyroid_rings")


@dataclass(frozen=True)
class Orientation:
    key: str
    name: str
    """The structure and how it lies, in words."""
    lattice: Lattice
    scaled: bool
    """Whether ``vertical_scale`` applies (spots of a two- or three-dimensional lattice)."""
    short: str
    """A few words, for a legend."""


STRUCTURES = (
    Orientation(LAMELLAE_PARALLEL, "Lamellae parallel to the substrate", LAMELLAE, False, "Lamellae, parallel"),
    Orientation(LAMELLAE_STANDING, "Lamellae standing on the substrate", LAMELLAE, False, "Lamellae, standing"),
    Orientation(CYLINDERS_LYING, "Cylinders lying in the plane, (10) parallel to the substrate", HEXAGONAL, True,
                "Cylinders, lying"),
    Orientation(CYLINDERS_STANDING, "Cylinders standing on the substrate", HEXAGONAL, False, "Cylinders, standing"),
    Orientation(BCC_110, "Spheres, BCC, (110) parallel to the substrate", BCC, True, "BCC (110)"),
    Orientation(FCC_111, "Spheres, FCC, (111) parallel to the substrate", FCC, True, "FCC (111)"),
    Orientation(LAMELLAE_RINGS, "Lamellae, every orientation (rings)", LAMELLAE, False, "Lamellae, rings"),
    Orientation(CYLINDERS_RINGS, "Cylinders, hexagonally packed, every orientation (rings)", HEXAGONAL, False,
                "Cylinders, rings"),
    Orientation(BCC_RINGS, "Spheres, BCC, every orientation (rings)", BCC, False, "BCC, rings"),
    Orientation(FCC_RINGS, "Spheres, FCC, every orientation (rings)", FCC, False, "FCC, rings"),
    Orientation(GYROID_RINGS, "Double gyroid, every orientation (rings)", GYROID, False, "Gyroid, rings"),
)
BY_KEY = {structure.key: structure for structure in STRUCTURES}
RINGS = {LAMELLAE.key: LAMELLAE_RINGS, HEXAGONAL.key: CYLINDERS_RINGS, BCC.key: BCC_RINGS, FCC.key: FCC_RINGS,
         GYROID.key: GYROID_RINGS}
"""The structure of rings of each lattice (``shared.mesophase``)."""
MAX_FEATURES = 80
"""Reflections kept at most (the lowest |q| first): more cannot be told apart on a detector image."""
CUBIC_INDEX_LIMIT, HEXAGONAL_INDEX_LIMIT = 16, 40
"""Largest |h|, |k|, |l| searched: they hold the ``MAX_FEATURES`` lowest reflections (tested against the full search
for contractions s from 0.3 to 2) and keep a large spacing quick."""
HEX_INDICES = {1: "10", 3: "11", 4: "20", 7: "21", 9: "30", 12: "22", 13: "31", 16: "40", 19: "32", 21: "41",
               25: "50", 27: "33", 28: "42", 31: "51", 36: "60"}
"""h² + hk + k² of the hexagonal rods and their (hk)."""


@dataclass(frozen=True)
class Feature:
    """One reflection (or a set that coincide under the fibre texture): a spot at (q_∥, q_z), a rod at q_∥ along q_z,
    a sheet at q_z along q_∥, or a ring of radius |q| = q_∥ (q_z NaN) (Å⁻¹; q_z inside the film; NaN where it does
    not apply)."""

    kind: str
    label: str
    q_parallel: float
    qz: float

    @property
    def q(self) -> float:
        return math.hypot(self.q_parallel if math.isfinite(self.q_parallel) else 0.0,
                          self.qz if math.isfinite(self.qz) else 0.0)


def lattice_length(key: str, d1_A: float) -> float:
    """The lattice length (Å) of ``key`` with first spacing ``d1_A``: the period, the centre-to-centre distance or the
    cubic lattice parameter."""
    return BY_KEY[key].lattice.factor * float(d1_A)


def lattice_features(key: str, d1_A: float, *, q_max: float, vertical_scale: float = 1.0,
                     qz_min: float = 0.0) -> tuple[Feature, ...]:
    """The reflections of structure ``key`` with first spacing ``d1_A`` (Å) up to |q| = ``q_max`` (Å⁻¹), the lowest
    first. ``vertical_scale`` stretches the lattice normal to the substrate (spots only). Spots and sheets with q_z
    below ``qz_min`` are left out: those below −k_z,i leave the film in neither channel."""
    structure = BY_KEY[key]
    if not (d1_A > 0 and q_max > 0 and math.isfinite(d1_A) and math.isfinite(q_max)):
        raise ValueError("The spacing and the q range must be positive.")
    if not (vertical_scale > 0 and math.isfinite(vertical_scale)):
        raise ValueError("The vertical scale must be positive.")
    scale = float(vertical_scale) if structure.scaled else 1.0
    q1 = 2.0 * math.pi / float(d1_A)
    last = int(q_max / q1)
    if key in RINGS.values():
        lattice = structure.lattice
        features = [Feature(RING, _ring_index(lattice.key, m), q1 * math.sqrt(m / lattice.squares[0]), math.nan)
                    for m in lattice.squares if q1 * math.sqrt(m / lattice.squares[0]) <= q_max]
    elif key == LAMELLAE_PARALLEL:
        features = [Feature(SHEET, str(n), math.nan, n * q1) for n in range(-last, last + 1) if n != 0]
    elif key == LAMELLAE_STANDING:
        features = [Feature(ROD, str(n), n * q1, math.nan) for n in range(1, last + 1)]
    elif key == CYLINDERS_STANDING:
        features = [Feature(ROD, HEX_INDICES.get(m, f"√{m}"), q1 * math.sqrt(m), math.nan)
                    for m in HEXAGONAL.squares if q1 * math.sqrt(m) <= q_max]
    elif key == CYLINDERS_LYING:
        features = _hexagonal_spots(q1, q_max, scale)
    else:
        features = _cubic_spots(key, lattice_length(key, d1_A), q_max, scale)
    features = [feature for feature in features if not feature.qz < qz_min - 1e-12]  # (NaN: a rod stays)
    features.sort(key=lambda feature: (feature.q, feature.label))
    return tuple(features[:MAX_FEATURES])


def _cubic_allowed(lattice: str, hkl: tuple[int, int, int]) -> bool:
    """Whether reflection ``hkl`` (h ≥ k ≥ l ≥ 0) of a cubic lattice is allowed: BCC h + k + l even; FCC all even or all
    odd; the gyroid (Ia3̄d) h + k + l even, 0kl with k and l even, hhl with 2h + l a multiple of 4, 00l with l = 4n."""
    h, k, l = hkl
    if lattice == "fcc":
        return len({h % 2, k % 2, l % 2}) == 1
    if (h + k + l) % 2:
        return False
    if lattice != "gyroid":
        return True
    if k == l == 0:
        return h % 4 == 0
    if l == 0 and (h % 2 or k % 2):
        return False
    pairs = [(a, c) for a, b, c in ((h, k, l), (k, l, h), (h, l, k)) if a == b]  # hhl: (the repeated, the other)
    return all((2 * a + c) % 4 == 0 for a, c in pairs)


def _ring_index(lattice: str, m: int) -> str:
    """The index of a ring of ``m``: n of lamellae, hk of cylinders, the allowed hkl with the smallest largest index
    of a cubic lattice (431, not 510)."""
    if lattice == "lamellae":
        return str(math.isqrt(m))
    if lattice == "hexagonal":
        return HEX_INDICES.get(m, f"√{m}")
    limit = math.isqrt(m)
    found = [(h, k, l) for h in range(limit + 1) for k in range(h + 1) for l in range(k + 1)
             if h * h + k * k + l * l == m and _cubic_allowed(lattice, (h, k, l))]
    return hkl_text(min(found)) if found else f"√{m}"


def _merged(points: dict, q_max: float) -> list[Feature]:
    """One spot per (q_∥, q_z) — the fibre texture makes their reflections coincide — labelled by its plainest
    index (most non-negative indices, then the largest)."""
    spots = []
    for (q_parallel, qz), indices in points.items():
        if math.hypot(q_parallel, qz) > q_max * (1 + 1e-9):
            continue
        best = max(indices, key=lambda hkl: (sum(value >= 0 for value in hkl), hkl))
        spots.append(Feature(SPOT, hkl_text(best), q_parallel + 0.0, qz + 0.0))  # (no −0.0)
    return spots


def _hexagonal_spots(q10: float, q_max: float, scale: float) -> list[Feature]:
    # |k| √3/2 q10 ≤ q_max and |h + k/2| q10 / s ≤ q_max
    k_limit = min(int(math.ceil(2.0 / math.sqrt(3.0) * q_max / q10)) + 1, HEXAGONAL_INDEX_LIMIT)
    h_limit = min(int(math.ceil((scale + 1.0 / math.sqrt(3.0)) * q_max / q10)) + 1, HEXAGONAL_INDEX_LIMIT)
    points: dict = {}
    for h in range(-h_limit, h_limit + 1):
        for k in range(-k_limit, k_limit + 1):
            if h == 0 and k == 0:
                continue
            q_parallel = abs(k) * math.sqrt(3.0) / 2.0 * q10
            qz = (h + k / 2.0) * q10 / scale
            points.setdefault((round(q_parallel, 9), round(qz, 9)), []).append((h, k))
    return _merged(points, q_max)


def _cubic_spots(key: str, a_A: float, q_max: float, scale: float) -> list[Feature]:
    normal = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0) if key == BCC_110 else np.ones(3) / math.sqrt(3.0)
    # q_∥² + (G·n / s)² ≤ q_max² needs |G| ≤ max(1, s) q_max
    limit = min(int(math.ceil(q_max * a_A / (2.0 * math.pi) * max(1.0, scale))) + 1, CUBIC_INDEX_LIMIT)
    values = np.arange(-limit, limit + 1)
    h, k, l = (grid.ravel() for grid in np.meshgrid(values, values, values, indexing="ij"))
    if key == BCC_110:
        allowed = (h + k + l) % 2 == 0
    else:
        allowed = ((h % 2 == 0) & (k % 2 == 0) & (l % 2 == 0)) | ((h % 2 == 1) & (k % 2 == 1) & (l % 2 == 1))
    allowed &= (h != 0) | (k != 0) | (l != 0)
    hkl = np.stack([h[allowed], k[allowed], l[allowed]], axis=1)
    g = 2.0 * math.pi / a_A * hkl
    along = g @ normal
    q_parallel = np.linalg.norm(g - along[:, None] * normal, axis=1)  # (0 on the specular rod, to rounding)
    qz = along / scale
    inside = q_parallel ** 2 + qz ** 2 <= (q_max * (1 + 1e-9)) ** 2
    hkl, q_parallel, qz = hkl[inside], q_parallel[inside], qz[inside]
    points: dict = {}
    for index in range(len(hkl)):
        points.setdefault((round(float(q_parallel[index]), 9), round(float(qz[index]), 9)), []).append(
            tuple(int(value) for value in hkl[index]))
    return _merged(points, q_max)


__all__ = [
    "BCC_110", "BCC_RINGS", "BY_KEY", "CYLINDERS_LYING", "CYLINDERS_RINGS", "CYLINDERS_STANDING", "FCC_111",
    "FCC_RINGS", "Feature", "GYROID_RINGS", "LAMELLAE_PARALLEL", "LAMELLAE_RINGS", "LAMELLAE_STANDING", "MAX_FEATURES",
    "Orientation", "RING", "RINGS", "ROD", "SHEET", "SPOT", "STRUCTURES", "lattice_features", "lattice_length",
]
