"""A simulated spray run to try the page with: gold spheres of 10 and 50 nm diameter sprayed onto silicon.

The frames are computed from the model of the analysis (Physics and Methods 13.4) with counting noise, on a small
detector (Pilatus 300K), and written as ALS 7.3.3 writes them: EDF frames with a ``.txt`` file each, and
``spray_log.csv``; the geometry is in ``geometry.poni``. Nothing in it comes from measured data.

Two frames of the bare substrate at each of four incidence angles, then ``PULSES`` pulses, each followed by four
frames at 0.4° while the film dries and one at each other angle. With every pulse there is more gold, its spacing
shrinks and more of it lies in clusters.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.ndimage import map_coordinates

from src.gimap.shared.detector_io.module_gaps import GAP, LAYOUTS, MODULE, layout_gaps
from src.gimap.shared.geometry import DetectorGeometry
from src.gimap.shared.geometry.poni import format_poni
from src.gimap.shared.geometry.q_mapping import grazing_q_map

from ..domain.spray import family
from ..domain.spray.optics import optics
from ..domain.spray.pattern import Pattern
from ..domain.spray.pixels import specular_spot

VERSION = 1
NAME, DONE = "spray_on_silicon", "example.json"
ENERGY_KEV, DISTANCE_M, PIXEL_M = 10.0, 1.8, 172e-6
DETECTOR = "Pilatus 300K"
BEAM_PX = (243.0, 590.0)
ANGLES, MAIN = (0.1, 0.25, 0.4, 0.6), 0.4
BARE_EACH, PULSES, PERIOD_S = 2, 4, 15.0
AFTER_PULSE = ((1.0, 0.4), (3.0, 0.4), (5.0, 0.4), (7.5, 0.4), (9.0, 0.25), (10.5, 0.1), (12.0, 0.6))
"""After every pulse: when an exposure of 1 s ends (s), and its incidence angle (°)."""
SUBSTRATE_COUNTS, DEPOSIT_COUNTS = 1.5e6, 2.5e6
"""Counts per second and frame at 0.4° of the substrate alone, and of the deposit after the last pulse."""
BEGAN = datetime(2026, 1, 1, 12, 0, 0)

Report = Callable[[float, float, str], None]


def sample(pulse: int, seconds: float) -> dict[str, float]:
    """The model's parameters ``seconds`` after pulse number ``pulse`` (from 1)."""
    values = dict(family.SI_FIXED)
    values.update(
        h_small=0.05 * pulse, R_small=5.0, s_small=0.1, h_large=0.12 * pulse, R_large=25.0, s_large=0.08,
        spacing=2.6 - 0.25 * pulse, omega=0.25, cluster_share=0.1 + 0.1 * pulse, fractal_df=1.8,
        fractal_xi=120.0 + 60.0 * pulse, water_film=max(0.1, 500.0 * math.exp(-seconds / 1.0)), bare_factor=0.95,
        beam_share=0.3, smear_deg=0.008)
    return values


class _View:
    """The detector at one incidence angle: the model's pattern on a fine grid, and every pixel's place on it."""

    def __init__(self, shape: tuple[int, int], geometry: DetectorGeometry):
        constants = optics(ENERGY_KEV)
        q = grazing_q_map(shape, geometry)
        k_z, q_y = constants.k0 * q.sin_exit, np.abs(10.0 * q.qy)
        self.rows = np.concatenate([np.arange(0.001, 0.6, 0.002), np.arange(0.6, float(k_z.max()) + 0.02, 0.01)])
        self.side = np.geomspace(0.004, float(q_y.max()) * 1.01, 160)
        self.pattern = Pattern(constants, "si", geometry.incidence_deg, self.rows, self.side)
        self._places = np.stack([np.interp(k_z, self.rows, np.arange(len(self.rows))),
                                 np.interp(np.log(np.maximum(q_y, self.side[0])), np.log(self.side),
                                           np.arange(len(self.side)))])
        self.above = k_z > 0.0
        self.spot = specular_spot(shape, q.sin_exit, 10.0 * q.qy, geometry.incidence_deg)
        rough, beam = self.pattern.roughness(30.0, 0.5), self.pattern.beam_path(2.0)
        self.bare = 0.6 * rough / np.median(rough) + 0.4 * beam / np.median(beam)

    def image(self, pattern: np.ndarray) -> np.ndarray:
        """A pattern (rows, side) at the detector's pixels; nothing below the horizon."""
        logarithm = map_coordinates(np.log(np.maximum(pattern, 1e-30)), self._places, order=1, mode="nearest")
        return np.where(self.above, np.exp(logarithm), 0.0)

    def substrate(self, values: dict | None) -> np.ndarray:
        if values is None:
            return self.image(self.pattern.smear(0.008) @ self.bare)
        ratio = self.pattern.field_ratio(values)[:, None]
        change = values["bare_factor"] * ratio * (1.0 - values["beam_share"]) + values["beam_share"]
        return self.image(self.pattern.smear(values["smear_deg"]) @ (change * self.bare))

    def deposit(self, values: dict) -> np.ndarray:
        return self.image(self.pattern.smear(values["smear_deg"]) @ self.pattern.deposit(values))


def schedule() -> list[tuple[float, float, int, float]]:
    """(end of the 1 s exposure, incidence angle, pulse, seconds since it) of every frame, in their order."""
    frames = [(1.0 + 1.5 * i, ANGLES[i // BARE_EACH], 0, 0.0) for i in range(BARE_EACH * len(ANGLES))]
    for number, pulse in enumerate(pulse_times(), start=1):
        frames += [(pulse + after, angle, number, after) for after, angle in AFTER_PULSE]
    return frames


def pulse_times() -> list[float]:
    first = 1.5 * BARE_EACH * len(ANGLES) + 2.0
    return [first + PERIOD_S * i for i in range(PULSES)]


def detector() -> tuple[tuple[int, int], DetectorGeometry]:
    rows, columns = (n * size + (n - 1) * gap for n, size, gap in zip(LAYOUTS[DETECTOR], MODULE, GAP))
    return (rows, columns), DetectorGeometry(
        pixel_size_x_m=PIXEL_M, pixel_size_y_m=PIXEL_M, distance_m=DISTANCE_M, beam_center_x_px=BEAM_PX[0],
        beam_center_y_px=BEAM_PX[1], wavelength_angstrom=12.398419843320026 / ENERGY_KEV, incidence_deg=0.0)


def write_example(parent: Path, report: Report = lambda done, total, text: None) -> str:
    """Write the example run into ``parent`` (unless it is there) and return its folder."""
    folder = Path(parent) / NAME
    try:
        if json.loads((folder / DONE).read_text(encoding="utf-8")).get("version") == VERSION:
            return str(folder)
    except (OSError, ValueError, AttributeError):
        pass
    folder.mkdir(parents=True, exist_ok=True)
    shape, geometry = detector()
    (folder / "geometry.poni").write_text(
        format_poni(geometry, shape=shape, comments=("GIMaP example run (simulated)",)), encoding="utf-8")
    generator = np.random.default_rng(733)
    _name, gaps = layout_gaps(shape)
    broken = np.zeros(shape, bool)
    broken.ravel()[generator.choice(broken.size, 60, replace=False)] = True
    views = {angle: _View(shape, _at(geometry, angle)) for angle in ANGLES}
    scale = _scales(views)
    began, pulses, frames = BEGAN.timestamp(), pulse_times(), schedule()
    lines = ["pulse,time"] + [f"{i},{_moment(began + at).isoformat(timespec='milliseconds')}"
                              for i, at in enumerate(pulses, start=1)]
    for number, (end, angle, pulse, after) in enumerate(frames, start=1):
        report(number - 1, len(frames), f"example_{number:04d}.edf")
        view, (substrate, deposit) = views[angle], scale[angle]
        values = sample(pulse, after) if pulse else None
        rate = substrate * view.substrate(values) + (0.0 if values is None else deposit * view.deposit(values)) + 0.02
        counts = generator.poisson(rate).astype(np.int32)
        counts[view.spot & (generator.random(shape) < 0.4)] += 20000  # the specular spot
        counts[gaps] = 0  # as these Pilatus write their gaps, and −2 for pixels they know to be broken
        counts[broken & ~gaps] = -2
        stem = folder / f"example_{number:04d}"
        stem.with_suffix(".txt").write_text(_side_text(angle), encoding="ascii", newline="\n")
        frame = stem.with_suffix(".edf")
        frame.write_bytes(_edf(counts, _moment(began + end)))
        os.utime(frame, (began + end, began + end))
    (folder / "spray_log.csv").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (folder / DONE).write_text(json.dumps({"version": VERSION, "simulated": True}), encoding="utf-8")
    report(len(frames), len(frames), "")
    return str(folder)


def _at(geometry: DetectorGeometry, angle: float) -> DetectorGeometry:
    from dataclasses import replace

    return replace(geometry, incidence_deg=angle)


def _moment(seconds: float) -> datetime:
    return datetime.fromtimestamp(seconds)


def _scales(views: dict[float, _View]) -> dict[float, tuple[float, float]]:
    """The substrate's and the deposit's scale at every angle: the beam's footprint changes with it."""
    main = views[MAIN]
    substrate = SUBSTRATE_COUNTS / float(main.substrate(None).sum())
    deposit = DEPOSIT_COUNTS / float(main.deposit(sample(PULSES, PERIOD_S)).sum())
    footprint = {angle: math.sin(math.radians(MAIN)) / math.sin(math.radians(angle)) for angle in views}
    return {angle: (substrate * share**0.5, deposit * share**0.5) for angle, share in footprint.items()}


def _edf(counts: np.ndarray, date: datetime) -> bytes:
    lines = ["HeaderID = EH:000001:000000:000000 ;", "Image = 1 ;", "ByteOrder = LowByteFirst ;",
             "DataType = SignedInteger ;", f"Dim_1 = {counts.shape[1]} ;", f"Dim_2 = {counts.shape[0]} ;",
             f"Size = {counts.size * 4} ;", f"Date = {date:%a %b} {date.day:2d} {date:%H:%M:%S %Y} ;",
             "count_time = 1.000000 ;", "title = # Pixel_size 172e-6 m x 172e-6 m ;"]
    body = "{\n" + "\n".join(lines) + "\n"
    return (body + " " * (1024 - len(body) - 2) + "}\n").encode("ascii") + counts.astype("<i4").tobytes()


def _side_text(angle: float) -> str:
    return "\n".join(["100000.000", "50000.000", "10.000", "Motors: 1", f"Sample Alpha Stage: {angle:.6f}", "DIOs: 0",
                      "AIs: 3", "Beam Current: 500.000000", "Izero: 100000.000000", "I1: 50000.000000", ""])


__all__ = ["ANGLES", "NAME", "PULSES", "detector", "pulse_times", "sample", "schedule", "write_example"]
