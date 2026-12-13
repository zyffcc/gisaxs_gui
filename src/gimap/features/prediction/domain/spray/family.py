"""The parameters of a spray deposit of gold spheres, with their boxes (Physics and Methods 13.4).

Two populations of spheres, each log-normal in radius: on the surface (or in the water film on it), in a radial
paracrystal or — a share of them — in mass-fractal clusters; on a cellulose film the rest has gone into the film with
a density ∝ exp(z/ℓ). A network and a fit work with each parameter's position u ∈ [0, 1] in its box, through
z = logit u; ``log`` boxes are even in the logarithm. The boxes are those of the training tools' family "spheres",
version 4 (``tools/ml2d/families.py``; version 4 has the boxes of version 3 and the sizes of ``pattern.py``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

FAMILY, VERSION = "spheres", 4


@dataclass(frozen=True)
class Parameter:
    name: str
    low: float
    high: float
    log: bool = False

    def value(self, u):
        """Physical value at the box position ``u`` (a number or an array)."""
        if self.log:
            return np.exp(math.log(self.low) + np.asarray(u) * math.log(self.high / self.low))
        return self.low + np.asarray(u) * (self.high - self.low)

    def position(self, value: float) -> float:
        if self.log:
            u = math.log(max(value, 1e-300) / self.low) / math.log(self.high / self.low)
        else:
            u = (value - self.low) / (self.high - self.low)
        return min(max(u, 0.0), 1.0)


SPHERES = (
    Parameter("h_small", 1e-3, 5.0, True),        # gold of the small population as a compact layer, nm
    Parameter("R_small", 3.0, 8.0),               # median radius, nm
    Parameter("s_small", 0.03, 0.5),              # log-normal width
    Parameter("h_large", 1e-3, 5.0, True),
    Parameter("R_large", 8.0, 32.0),
    Parameter("s_large", 0.03, 0.5),
    Parameter("spacing", 1.0, 4.0),               # neighbour distance / 2R̄
    Parameter("omega", 0.05, 0.5),                # its relative spread
    Parameter("cluster_share", 0.0, 1.0),         # share of the surface particles in mass-fractal clusters
    Parameter("fractal_df", 1.5, 2.9),
    Parameter("fractal_xi", 20.0, 3000.0, True),  # nm
    Parameter("surface", 0.0, 1.0),               # share on the surface (CNF)
    Parameter("depth", 2.0, 200.0, True),         # penetration length ℓ, nm (CNF)
    Parameter("cnf_solid", 0.45, 1.0),            # cellulose volume share of the film
    Parameter("cnf_thickness", 150.0, 260.0),     # nm
    Parameter("pore_water", 0.0, 1.0),            # share of the pores filled with water
    Parameter("water_film", 0.1, 1500.0, True),   # nm (0.1: dry)
    Parameter("bare_factor", 0.05, 1.5, True),    # change of the substrate's own scattering
    Parameter("beam_share", 0.0, 0.5),            # share of the bare frame that does not change (beam path)
    Parameter("smear_deg", 0.002, 0.05, True),    # exit-angle smear
)
SI_FIXED = {"surface": 1.0, "depth": 10.0, "cnf_solid": 0.7, "cnf_thickness": 200.0, "pore_water": 0.0}
"""On silicon there is no cellulose film: these are fixed and not part of the fit or the network."""
SUBSTRATES = ("si", "cnf")


def parameters(substrate: str) -> tuple[Parameter, ...]:
    if substrate not in SUBSTRATES:
        raise ValueError(f"Unknown substrate {substrate!r} (one of {', '.join(SUBSTRATES)})")
    return SPHERES if substrate == "cnf" else tuple(p for p in SPHERES if p.name not in SI_FIXED)


def logit(u):
    u = np.clip(np.asarray(u, float), 1e-4, 1.0 - 1e-4)
    return np.log(u) - np.log1p(-u)


def position(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, float)))


def values(substrate: str, z) -> dict[str, float]:
    """Every parameter of the model (the fixed ones too) at the logit positions ``z``."""
    out = dict(SI_FIXED) if substrate == "si" else {}
    out.update({p.name: float(p.value(position(zi))) for p, zi in zip(parameters(substrate), z)})
    return out


__all__ = ["FAMILY", "Parameter", "SI_FIXED", "SPHERES", "SUBSTRATES", "VERSION", "logit", "parameters", "position",
           "values"]
