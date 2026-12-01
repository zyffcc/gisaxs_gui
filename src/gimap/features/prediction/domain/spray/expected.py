"""The expected counts of the frames of one state, and their derivatives (Physics and Methods 13.4).

With a bare frame (the substrate at the same spot and angle before the first pulse), a frame's expected rate is

    μ = [c g (1 − b) + b] · bare + κ · deposit,

g = F₁/F₀ the change of the field at the substrate's scatterers (F₀ in the bare frame, F₁ now), c the substrate's own
change, b the beam path's share (which the deposit does not change) and κ the deposit's scale. κ is one number per
incidence angle: the beam's footprint, and with it the scattering from the sample, changes with the angle.

The deposit is smeared along α_f. So is the bare frame, as it was measured: what it was before the smear S is taken as
F₀ w with the smooth w = bare / S[F₀], and the factor is S[(c (1 − b) F₁ + b F₀) w] / S[F₀ w]. Smearing the ratio g
itself is wrong where the fields have the narrow resonances of a cellulose film.

Without bare frames, on silicon only, the substrate is modelled: rough-surface scattering and the beam path, an
amplitude each per frame.

The model is the same on both sides of the pattern, so the two are added up before the fit.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from . import family
from .fields import DRY_FILM
from .grid import HORIZON, Grid, both_sides, fold
from .optics import optics
from .pattern import Pattern

STEP, SIZE_STEP = 3e-4, 1e-3
"""Steps of the finite differences, in logit positions: wide enough for form factors in single precision, whose
rounding shows most when the radii themselves change (``SIZES``), narrow enough for the film's resonances."""
SIZES = ("R_small", "s_small", "R_large", "s_large")
FAR_ERROR = 0.3
"""Relative error of a cell while a fit is still looking for the neighbourhood of the solution."""
MODELLED = {"bare_factor": 1.0, "beam_share": 0.0}
"""Without bare frames these belong to nothing that is fitted."""
LOG_CORRELATION, HURST, POWER = 3.4, 0.0, 0.0
"""A modelled substrate starts at a correlation length of 30 nm, Hurst exponent 0.5 and beam power 2."""


@dataclass(frozen=True, eq=False)
class Frame:
    """One frame (or the sum of several at one angle) on the cells of the grid."""

    alpha_deg: float
    counts: np.ndarray
    exposure: np.ndarray
    """Valid pixels × seconds of every cell (0: not measured)."""
    bare_counts: np.ndarray | None = None
    bare_exposure: np.ndarray | None = None

    @property
    def has_bare(self) -> bool:
        return self.bare_counts is not None and self.bare_exposure is not None


@dataclass(frozen=True)
class Nuisance:
    """What a fit has to find besides the deposit: one frame's scale and, without bare frames, its substrate."""

    log_kappa: float
    log_rough: float = 0.0
    log_beam: float = 0.0
    log_correlation: float = LOG_CORRELATION
    hurst: float = HURST
    power: float = POWER


class _FrameModel:
    """One frame with everything about it that does not change during a fit."""

    def __init__(self, frame: Frame, grid: Grid, substrate: str, energy_kev: float, columns: np.ndarray, dry_film):
        self.has_bare = frame.has_bare
        self.pattern = Pattern(optics(energy_kev), substrate, frame.alpha_deg, grid.rows, grid.side[columns],
                               dry_film=dry_film)
        self._unsmeared: tuple = (None, None, None)
        counts, exposure = fold(frame.counts)[:, columns], fold(frame.exposure)[:, columns]
        valid = (exposure > 0) & (grid.rows[:, None] >= HORIZON)
        if frame.has_bare:
            bare, seconds = fold(frame.bare_counts)[:, columns], fold(frame.bare_exposure)[:, columns]
            measured = seconds > 0
            valid &= measured
            seconds = np.where(measured, seconds, 1.0)
            self.bare = np.where(measured, bare / seconds, 0.0)
            self.bare_variance = np.where(measured, np.maximum(bare, 1.0) / seconds**2, 0.0)[valid]
        self.valid, self.counts, self.exposure = valid, counts[valid], exposure[valid]
        self.far_variance = 1.0 / (1.0 + self.counts) + FAR_ERROR**2

    def substrate(self, values: dict) -> tuple[np.ndarray, np.ndarray]:
        """(the substrate's rate, its factor against the bare frame) with a measured bare frame."""
        smear, (before, now) = self.pattern.smear(values["smear_deg"]), self.pattern.substrate_fields(values)
        if self._unsmeared[0] != values["smear_deg"]:  # neither the bare frame nor its field changes in a fit
            shape = self.bare / (smear @ before)[:, None]
            self._unsmeared = (values["smear_deg"], shape, smear @ (before[:, None] * shape))
        _smear, shape, below = self._unsmeared
        changed = values["bare_factor"] * (1.0 - values["beam_share"]) * now + values["beam_share"] * before
        without = np.array(np.broadcast_to(((smear @ changed) / (smear @ before))[:, None], below.shape))
        factor = np.divide(smear @ (changed[:, None] * shape), below, out=without, where=below > 0)
        return self.bare * factor, factor

    def modelled(self, values: dict, log_correlation: float, hurst: float, power: float) -> tuple[np.ndarray, np.ndarray]:
        """(rough surface, beam path) of a modelled substrate, each with median 1 before the field ratio."""
        smear = self.pattern.smear(values["smear_deg"])
        ratio = self.pattern.field_ratio(values)[:, None]
        rough = self.pattern.roughness(np.exp(log_correlation), family.position(hurst))
        beam = self.pattern.beam_path(1.0 + 2.0 * family.position(power))
        return smear @ (ratio * rough / np.median(rough)), smear @ (ratio * beam / np.median(beam))

    def deposit(self, values: dict) -> np.ndarray:
        return self.pattern.smear(values["smear_deg"]) @ self.pattern.deposit(values)


class Expected:
    """Expected counts of all frames as a function of one vector: the parameters' logits, ln κ of every frame and,
    without bare frames, the modelled substrate (two ln amplitudes per frame; correlation, Hurst exponent and beam
    power shared). ``columns``: the |q_y| columns to use (all by default). ``dry_film``: see ``Pattern``."""

    def __init__(self, frames: list[Frame], grid: Grid, substrate: str, energy_kev: float, columns=None,
                 dry_film=DRY_FILM):
        if not frames:
            raise ValueError("A fit needs at least one frame")
        bare = {frame.has_bare for frame in frames}
        if len(bare) > 1:
            raise ValueError("Either every frame of a fit has a bare frame or none has")
        self.is_modelled = not bare.pop()
        if self.is_modelled and substrate != "si":
            raise ValueError("A cellulose film needs bare frames: its own scattering is not modelled")
        self.substrate, self.energy_kev = substrate, energy_kev
        self.parameters = tuple(p for p in family.parameters(substrate)
                                if not (self.is_modelled and p.name in MODELLED))
        columns = np.arange(len(grid.side)) if columns is None else np.asarray(columns)
        self.frames = [_FrameModel(frame, grid, substrate, energy_kev, columns, dry_film) for frame in frames]
        self._pool = ThreadPoolExecutor(min(4, len(frames))) if len(frames) > 1 and len(columns) > 40 else None

    @property
    def size(self) -> int:
        return len(self.parameters) + (3 * len(self.frames) + 3 if self.is_modelled else len(self.frames))

    @property
    def cells(self) -> int:
        return sum(len(frame.counts) for frame in self.frames)

    def values(self, x: np.ndarray) -> dict[str, float]:
        out = dict(family.SI_FIXED) if self.substrate == "si" else {}
        if self.is_modelled:
            out.update(MODELLED)
        out.update({p.name: float(p.value(family.position(z))) for p, z in zip(self.parameters, x)})
        return out

    def nuisance(self, x: np.ndarray, index: int) -> Nuisance:
        n, count = len(self.parameters), len(self.frames)
        if not self.is_modelled:
            return Nuisance(float(x[n + index]))
        shared = (float(v) for v in x[n + 3 * count :])
        return Nuisance(float(x[n + index]), float(x[n + count + index]), float(x[n + 2 * count + index]), *shared)

    # -- starting points ---------------------------------------------------------------------------------------

    def start(self, z: np.ndarray) -> tuple[np.ndarray, float]:
        """(vector with the parameters at ``z`` and the scales that fit best, its distance from the counts): every
        frame's amounts of substrate and deposit are solved for, so only the shapes have to be found."""
        n, count = len(self.parameters), len(self.frames)
        x = np.zeros(self.size)
        x[:n] = z
        values = self.values(x)
        if self.is_modelled:
            x[n + 3 * count :] = [LOG_CORRELATION, HURST, POWER]
        distance, changes = 0.0, []
        for i, model in enumerate(self.frames):
            if self.is_modelled:
                parts = [*model.modelled(values, LOG_CORRELATION, HURST, POWER), model.deposit(values)]
            else:
                parts = [model.substrate(values)[0], model.deposit(values)]
            columns = np.stack([part[model.valid] * model.exposure for part in parts], axis=1)
            if not np.isfinite(columns).all():
                return x, float("inf")
            norm = np.maximum(columns.max(axis=0), 1e-300)
            weight = 1.0 / np.sqrt(model.counts + 1.0 + (FAR_ERROR * model.counts) ** 2)
            scale, _rest = nnls(columns / norm * weight[:, None], model.counts * weight)
            scale = np.maximum(scale, 1e-4 * max(float(scale.max()), 1e-30)) / norm
            expected = columns @ scale
            if not np.isfinite(expected).all():
                return x, float("inf")
            distance += float(((np.log1p(expected) - np.log1p(model.counts)) ** 2 / model.far_variance).sum())
            x[n + i] = np.log(scale[-1])
            if self.is_modelled:
                x[n + count + i], x[n + 2 * count + i] = np.log(scale[0]), np.log(scale[1])
            else:
                changes.append(np.log(scale[0]))
        if changes:  # how much more or less substrate the frames hold goes to the substrate's own change
            index = next(i for i, p in enumerate(self.parameters) if p.name == "bare_factor")
            parameter = self.parameters[index]
            moved = parameter.value(family.position(x[index])) * np.exp(np.mean(changes))
            x[index] = float(family.logit(parameter.position(float(moved))))
        return x, distance / max(self.cells, 1)

    # -- the model and its derivatives -------------------------------------------------------------------------

    def counts(self, x: np.ndarray) -> list[np.ndarray]:
        """Expected counts of every frame's valid cells."""
        values = self.values(x)
        return self._each(lambda i: self._one(values, x, i)[0])

    def _one(self, values: dict, x: np.ndarray, index: int):
        """(expected counts, the deposit's part of them, the factor on the bare frame)."""
        model, nuisance = self.frames[index], self.nuisance(x, index)
        signal = np.exp(nuisance.log_kappa) * model.deposit(values)[model.valid] * model.exposure
        if self.is_modelled:
            rough, beam = model.modelled(values, nuisance.log_correlation, nuisance.hurst, nuisance.power)
            substrate, factor = np.exp(nuisance.log_rough) * rough + np.exp(nuisance.log_beam) * beam, None
        else:
            substrate, factor = model.substrate(values)
        return np.maximum(substrate[model.valid] * model.exposure + signal, 1e-12), signal, factor

    def linearised(self, x: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Per frame: expected counts, their derivatives (cells, size) and the variance the bare frame's noise adds."""
        values, n, count = self.values(x), len(self.parameters), len(self.frames)

        def one(index: int):
            model = self.frames[index]
            base, signal, factor = self._one(values, x, index)
            jacobian = np.zeros((len(base), self.size))
            moving = list(range(n))
            if self.is_modelled:
                moving += [n + count + index, n + 2 * count + index, *range(n + 3 * count, self.size)]
            for j in moving:
                step = SIZE_STEP if j < n and self.parameters[j].name in SIZES else STEP
                moved = x.copy()
                moved[j] += step
                jacobian[:, j] = (self._one(self.values(moved), moved, index)[0] - base) / step
            jacobian[:, n + index] = signal
            if self.is_modelled:
                noise = np.zeros(len(base))
            else:
                noise = (factor[model.valid] * model.exposure) ** 2 * model.bare_variance
            return base, jacobian, noise

        return self._each(one)

    def _each(self, work):
        indices = range(len(self.frames))
        return list(self._pool.map(work, indices)) if self._pool is not None else [work(i) for i in indices]

    def rates(self, x: np.ndarray, index: int) -> np.ndarray:
        """The model's rate per pixel and second of a frame, on both sides of its columns (for pictures)."""
        model, values, nuisance = self.frames[index], self.values(x), self.nuisance(x, index)
        rate = np.exp(nuisance.log_kappa) * model.deposit(values)
        if self.is_modelled:
            rough, beam = model.modelled(values, nuisance.log_correlation, nuisance.hurst, nuisance.power)
            rate = rate + np.exp(nuisance.log_rough) * rough + np.exp(nuisance.log_beam) * beam
        else:
            rate = rate + model.substrate(values)[0]
        return both_sides(rate)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False)


__all__ = ["Expected", "FAR_ERROR", "Frame", "MODELLED", "Nuisance"]
