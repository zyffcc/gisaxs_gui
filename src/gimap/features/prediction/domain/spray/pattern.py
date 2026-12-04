"""The scattering pattern of a sprayed sample on the cells, fast enough to fit while a run goes on (numpy).

The same physics as the training tools' ``tools/ml2d/render.py`` (Physics and Methods 13.4; the two agree to rounding,
``tests/test_spray_model.py``): the distorted-wave Born approximation with its four channels, log-normal radii (7
nodes), the decoupling approximation within a population and the local monodisperse one between them, a radial
paracrystal or mass-fractal clusters, spheres inside the cellulose film with a density ∝ exp(z/ℓ).

What makes it fast: the four channels need the form factor at two |q| only; the fields are one value per row; and a
``Pattern`` keeps what it computed last by the parameters it depends on, so a change of an amount, a distance or the
clusters — most of the parameters of a fit — costs no form factor. The form factors in vacuum, where every wave has
an amplitude of about 1, are in single precision (within 5 × 10⁻⁶; up to ten times faster). Inside water and the film
the waves can die out or grow by many orders of magnitude and cancel: everything there is in double precision (in
single precision a thick water film at 0.1° gave negative intensities).
"""

from __future__ import annotations

import math
from collections import OrderedDict

import numpy as np

from .fields import DEPTH_W, DEPTH_X, DRY_FILM, bare_stack, film, parratt, stack, substrate_fields
from .grid import points
from .optics import Optics

_SIZE_X, _weights = np.polynomial.hermite_e.hermegauss(7)
_SIZE_W = _weights / _weights.sum()
KEPT = {"form": 8, "particle": 24, "field": 16, "smear": 4, "deposit": 4, "structure": 6}
"""How many results of each kind a ``Pattern`` keeps: a fit changes one parameter at a time."""
_FIELD = ("R_small", "h_small", "h_large", "surface", "cnf_solid", "cnf_thickness", "pore_water", "water_film")
_STRUCTURE = ("spacing", "omega", "cluster_share", "fractal_df", "fractal_xi")
_DEPOSIT = (*_FIELD, "s_small", "R_large", "s_large", *_STRUCTURE, "depth")
"""The parameters the field ratio, the structure factors and the deposit's scattering depend on."""
NEGLIGIBLE = 1e-10
"""A share below this is left out (the wet or the dry position of a particle)."""


def sigmoid(x: float) -> float:
    """1/(1 + exp(−x)): a particle is in the water film with the weight σ((h_w − 2R̄)/1 nm), on top of it otherwise."""
    return 1.0 / (1.0 + math.exp(-min(max(x, -700.0), 700.0)))


def sphere_shape(x: np.ndarray) -> np.ndarray:
    """Φ(x) = 3 (sin x − x cos x)/x³ for real or complex x, in the precision of ``x``."""
    if not np.iscomplexobj(x):
        x2 = x * x
        out = np.sin(x)
        out -= x * np.cos(x)
        with np.errstate(divide="ignore", invalid="ignore"):
            out *= 3.0 / (x2 * x)
        small = np.abs(x) < 0.05
    else:  # in real numbers: complex products and quotients cost several times as much
        re, im = x.real, x.imag
        grow = np.exp(im)
        cosh, sinh = 0.5 * (grow + 1.0 / grow), 0.5 * (grow - 1.0 / grow)
        sine, cosine = np.sin(re), np.cos(re)
        cos_re, cos_im = cosine * cosh, -sine * sinh
        top_re = sine * cosh - (re * cos_re - im * cos_im)
        top_im = cosine * sinh - (re * cos_im + im * cos_re)
        sq_re, sq_im = re * re - im * im, 2.0 * re * im
        cube_re, cube_im = sq_re * re - sq_im * im, sq_re * im + sq_im * re
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = 3.0 / (cube_re * cube_re + cube_im * cube_im)
        out = np.empty_like(x)
        with np.errstate(invalid="ignore", over="ignore"):
            out.real = scale * (top_re * cube_re + top_im * cube_im)
            out.imag = scale * (top_im * cube_re - top_re * cube_im)
        small = re * re + im * im < 0.0025
    if small.any():
        y = x[small] ** 2
        out[small] = 1.0 - y / 10.0 + y * y / 280.0
    return out


class Pattern:
    """The pattern of one incidence angle at one photon energy on one kind of substrate, at the given k_z,f (rows)
    and |q_y| (side). ``precision``: of the form factors in vacuum (``numpy.float32`` or ``numpy.float64``).
    ``dry_film``: the cellulose film's (cellulose share, thickness in nm) before the first pulse."""

    def __init__(self, optics: Optics, substrate: str, alpha_deg: float, rows: np.ndarray, side: np.ndarray,
                 precision=np.float32, dry_film=DRY_FILM):
        self.optics, self.substrate, self.alpha_deg = optics, substrate, float(alpha_deg)
        self.dry_film = (float(dry_film[0]), float(dry_film[1]))
        self.points = points(optics.k0, alpha_deg, rows, side)
        self._vacuum = precision
        self._q2 = self.points.q_par[:, None, :] ** 2  # (rows, 1, side): the radii lie between
        self._memory: dict[str, OrderedDict] = {kind: OrderedDict() for kind in KEPT}
        bare = bare_stack(substrate, optics, self.dry_film)
        self._bare_in = parratt(optics.k0, self.points.alpha_i, bare)
        self._bare_out = parratt(optics.k0, self.points.alpha_f, bare)

    def _kept(self, kind: str, key, compute):
        memory = self._memory[kind]
        if key in memory:
            memory.move_to_end(key)
            return memory[key]
        result = memory[key] = compute()
        while len(memory) > KEPT[kind]:
            memory.popitem(last=False)
        return result

    # -- the deposit -------------------------------------------------------------------------------------------

    def deposit(self, values: dict) -> np.ndarray:
        """The deposit's scattering (rows, side) per unit amount (nm⁻² of cross section per area)."""
        return self._kept("deposit", tuple(values[name] for name in _DEPOSIT), lambda: self._deposit(values))

    def _deposit(self, values: dict) -> np.ndarray:
        cnf = self.substrate == "cnf"
        total = np.zeros(self.points.q_par.shape)
        for tag in ("small", "large"):
            median = values[f"R_{tag}"]
            radii = median * np.exp(values[f"s_{tag}"] * _SIZE_X)
            number = values[f"h_{tag}"] / float((_SIZE_W * 4.0 / 3.0 * math.pi * radii**3).sum())
            square, mean, inside = self._particle(values, tag, radii, median)
            share = values["surface"] if cnf else 1.0
            total += number * share * (square + mean * (self._structure(values, median) - 1.0))
            if cnf:
                total += number * (1.0 - share) * inside
        return total

    def _particle(self, values: dict, tag: str, radii: np.ndarray, median: float):
        """One population's scattering per particle: ⟨|F|²⟩ and |⟨F⟩|² on the surface and ⟨|F|²⟩ inside the film,
        kept by the parameters it depends on (amounts on silicon, distances and clusters are not among them)."""
        key = [tag] + [values[name] for name in ("R_" + tag, "s_" + tag, "water_film")]
        if self.substrate == "cnf":
            gold = (1.0 - values["surface"]) * (values["h_small"] + values["h_large"])
            key += [gold] + [values[name] for name in ("cnf_solid", "pore_water", "cnf_thickness", "depth")]
        return self._kept("particle", tuple(key), lambda: self._scatter(values, radii, median))

    def _scatter(self, values: dict, radii: np.ndarray, median: float):
        optics = self.optics
        layers = stack(values, self.substrate, optics)
        incident = parratt(optics.k0, self.points.alpha_i, layers)
        out = parratt(optics.k0, self.points.alpha_f, layers)
        gold, wet, water = optics["Au"], optics["water"], -incident.top[2]
        in_water = sigmoid(water - 2.0 * median)
        amplitude = 0.0
        if 1.0 - in_water > NEGLIGIBLE:
            contrast = (1.0 - in_water) * complex(gold.delta, -gold.beta)
            amplitude = contrast * self._amplitude(incident, out, 0, radii, radii)
        if in_water > NEGLIGIBLE:
            contrast = in_water * complex(gold.delta - wet.delta, -(gold.beta - wet.beta))
            amplitude = amplitude + contrast * self._amplitude(incident, out, 1, radii - water, radii)
        square = self._over_sizes(amplitude.real**2 + amplitude.imag**2)
        mean = self._over_sizes(amplitude)
        inside = self._in_film(values, incident, out, radii, median) if self.substrate == "cnf" else None
        return square, mean.real**2 + mean.imag**2, inside

    def _form_factors(self, layer: int, incident, out, radii: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Form factors (rows, radii, side) at the two |q| of the four channels: q_z = k_f + k_i and k_f − k_i."""

        def compute():
            k_in, k_out, kind = incident.k[layer], out.k[:, layer, None, None], np.float64
            if layer == 0:
                k_in, k_out, kind = k_in.real, k_out.real, self._vacuum
            volume = (4.0 / 3.0 * math.pi * radii**3)[None, :, None].astype(kind)
            q = [np.sqrt(self._q2 + (k_out + sign * k_in) ** 2) for sign in (1.0, -1.0)]
            size = radii[None, :, None]
            return tuple(volume * sphere_shape((one * size).astype(kind) if layer == 0 else one * size)
                         for one in q)

        key = (layer, complex(incident.k[layer]), float(radii[0]), float(radii[-1]))
        return self._kept("form", key, compute)

    def _channels(self, incident, out, layer: int, heights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The coefficients (rows, heights) of the two |q|: channels ↓↓ and ↑↑ share one, ↑↓ and ↓↑ the other."""
        down_in, up_in = incident.waves(layer, heights)
        down_out, up_out = out.waves(layer, heights)
        return down_in * down_out + up_in * up_out, up_in * down_out + down_in * up_out

    def _amplitude(self, incident, out, layer: int, heights: np.ndarray, radii: np.ndarray) -> np.ndarray:
        plus, minus = self._form_factors(layer, incident, out, radii)
        kind = np.result_type(plus.dtype, np.complex64)
        c_plus, c_minus = (c[:, :, None].astype(kind) for c in self._channels(incident, out, layer, heights))
        return plus * c_plus + minus * c_minus

    @staticmethod
    def _over_sizes(values: np.ndarray) -> np.ndarray:
        """The mean over the radii (rows, radii, side), in double precision."""
        weights = _SIZE_W.astype(values.real.dtype)
        mean = (weights @ values.reshape(values.shape[0], values.shape[1], -1)).reshape(values.shape[0], -1)
        return mean.astype(np.result_type(mean.dtype, np.float64))

    def _in_film(self, values, incident, out, radii, median) -> np.ndarray:
        """Mean |amplitude|² of spheres in the film (they do not interfere), their depth averaged in the fields alone:
        the form factors do not depend on it."""
        low, high = -values["cnf_thickness"] + median, -median
        z = 0.5 * (high - low) * DEPTH_X + 0.5 * (high + low)
        depth = DEPTH_W * np.exp(z / max(values["depth"], 1e-3))
        depth = depth / depth.sum()
        plus, minus = self._form_factors(2, incident, out, radii)
        c_plus, c_minus = self._channels(incident, out, 2, incident.top[2] + z)
        own_plus = ((np.abs(c_plus) ** 2) @ depth)[:, None, None]
        own_minus = ((np.abs(c_minus) ** 2) @ depth)[:, None, None]
        cross = 2.0 * ((c_plus * c_minus.conj()) @ depth)[:, None, None]
        delta, beta = film(values, self.optics)
        gold = self.optics["Au"]
        contrast = abs(complex(gold.delta - delta, -(gold.beta - beta))) ** 2
        square = ((plus.real**2 + plus.imag**2) * own_plus + (minus.real**2 + minus.imag**2) * own_minus
                  + cross.real * (plus.real * minus.real + plus.imag * minus.imag)
                  - cross.imag * (plus.imag * minus.real - plus.real * minus.imag))
        return contrast * self._over_sizes(square)

    def _structure(self, values: dict, median: float) -> np.ndarray:
        """S(q_∥) of one population: a radial paracrystal, and mass-fractal clusters for a share of the particles."""
        key = (median, *(values[name] for name in _STRUCTURE))
        return self._kept("structure", key, lambda: self._structure_factor(values, median))

    def _structure_factor(self, values: dict, median: float) -> np.ndarray:
        q = self.points.q_par
        distance = values["spacing"] * 2.0 * median
        f = np.exp(-0.5 * (q * values["omega"] * distance) ** 2)
        s = (1.0 - f * f) / np.maximum(1.0 - 2.0 * f * np.cos(q * distance) + f * f, 1e-12)
        share = values["cluster_share"]
        if share <= 0.0:
            return s
        q = np.maximum(q, 1e-9)
        df, xi = values["fractal_df"], values["fractal_xi"]
        clusters = 1.0 + (df * math.gamma(df - 1.0) / (q * median) ** df * np.sin((df - 1.0) * np.arctan(q * xi))
                          / (1.0 + 1.0 / (q * xi) ** 2) ** (0.5 * (df - 1.0)))
        return (1.0 - share) * s + share * clusters

    # -- the substrate and the instrument ----------------------------------------------------------------------

    def substrate_fields(self, values: dict) -> tuple[np.ndarray, np.ndarray]:
        """The field at the substrate's scatterers in the bare frame and now (rows,) each."""
        return self._kept("field", tuple(values[name] for name in _FIELD), lambda: substrate_fields(
            values, self.substrate, self.optics, self.points.alpha_i, self.points.alpha_f, sigmoid, self.dry_film))

    def field_ratio(self, values: dict) -> np.ndarray:
        """The factor (rows,) by which the field at the substrate's scatterers has changed since the bare frame."""
        before, now = self.substrate_fields(values)
        return now / before

    def smear(self, sigma_deg: float) -> np.ndarray:
        """The exit-angle smear as a matrix over the rows (each row of it sums to 1)."""

        def compute():
            alpha = self.points.alpha_f
            kernel = np.exp(-0.5 * ((alpha[:, None] - alpha[None, :]) / math.radians(sigma_deg)) ** 2)
            return kernel / kernel.sum(1, keepdims=True)

        return self._kept("smear", sigma_deg, compute)

    def roughness(self, correlation: float, hurst: float) -> np.ndarray:
        """Diffuse scattering (rows, side) of a bare substrate's rough surface, per unit amplitude."""
        field = np.abs(1.0 + self._bare_in.ratio[..., 0]) ** 2 * np.abs(1.0 + self._bare_out.ratio[:, 0]) ** 2
        return field[:, None] * correlation**2 / (1.0 + (self.points.q_par * correlation) ** 2) ** (1.0 + hurst)

    def beam_path(self, power: float) -> np.ndarray:
        """Scattering along the beam path (rows, side): a power of the distance from the direct beam in q."""
        k0 = self.optics.k0
        q_z = k0 * (np.sin(self.points.alpha_f) + math.sin(self.points.alpha_i))
        return np.hypot(self.points.side[None, :], q_z[:, None]) ** (-power)


__all__ = ["Pattern", "sigmoid", "sphere_shape"]
