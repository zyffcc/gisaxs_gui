"""The computing of a spray run, in worker processes (no Qt is imported here).

Three kept processes work side by side (``processes``): one reads frames and asks the network (``warm_up``,
``prepare_run``, ``read_frame``, ``estimate_state``), one fits (``fit_state``, at low priority) and one ranks the incidence angles
(``rank_state``). What a process keeps (the cells of the geometries, the network) only saves time: every request holds
all that its result depends on.
"""

from __future__ import annotations

import multiprocessing
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.gimap.integrations.jobs.priority import lower_priority
from src.gimap.shared.detector_io.mask_files import read_mask_image

from ..application.messages import FRAME_SHAPE
from ..domain.run import Cells, add, same_angle
from ..domain.spray import family
from ..domain.spray.expected import Expected, Frame
from ..domain.spray.fit import Fit, estimates, fit
from ..domain.spray.grid import HORIZON, default_grid
from ..domain.spray.information import Candidate, rank_angles
from ..domain.spray.network import NetworkFrame, estimate
from ..domain.spray.pixels import shadow
from .frames import FrameReader, pixels_by_area
from .networks import kept_network
from .payloads import (cells_to_dict, estimate_to_dict, fit_to_dict, gain_to_dict, maybe_cells, pack, pack_mask,
                       unpack, unpack_mask)

_READER = FrameReader()
_MASKS: dict[tuple[str, int], np.ndarray] = {}
_SHADOWS: dict[str, np.ndarray] = {}


class _Frames:
    """What ``read_mask_image`` needs to read a mask from a detector image."""

    @staticmethod
    def load(path, _index):
        from src.gimap.shared.detector_io import load_detector_image

        return load_detector_image(path)


def _mask(path: str) -> np.ndarray | None:
    if not path:
        return None
    key = (path, Path(path).stat().st_mtime_ns)
    if key not in _MASKS:
        _MASKS.clear()
        _MASKS[key] = read_mask_image(Path(path), _Frames)
    return _MASKS[key]


def _shadow(packed: list[dict], alpha_deg: float) -> np.ndarray | None:
    """The shadow mask of the angle nearest to a frame's."""
    if not packed:
        return None
    nearest = min(packed, key=lambda one: abs(one["alpha_deg"] - alpha_deg))["mask"]
    key = nearest["bits"]
    if key not in _SHADOWS:
        if len(_SHADOWS) >= 8:
            _SHADOWS.clear()
        _SHADOWS[key] = unpack_mask(nearest)
    return _SHADOWS[key]


def warm_up(payload, report, is_cancelled):
    """Build the pixel maps of these frames (they are kept) and load the network."""
    geometry, mask = payload["geometry"], _mask(payload["mask"])
    for path in payload["frames"]:
        try:
            found, data, valid, _left_out = _READER.read(path, geometry, mask)
        except (OSError, ValueError):
            continue
        _READER.cells(found, data, valid, geometry, None)
    if payload["network"]:
        kept_network(payload["network"])
        pixels_by_area(geometry)
    return {}


def prepare_run(payload, report, is_cancelled):
    """Read the frames that show the substrate (or, without any, the first frames): the shadows on the detector at
    every angle, from their sums, and the frames on the cells without these."""
    geometry, mask = payload["geometry"], _mask(payload["mask"])
    groups: list[list] = []  # per angle: [its frames' facts, values and usable pixels], summed values, usable in all
    failed = []
    for number, path in enumerate(payload["frames"]):
        if is_cancelled():
            raise RuntimeError("Cancelled")
        report(number, len(payload["frames"]), Path(path).name)
        try:
            found, data, valid, left_out = _READER.read(path, geometry, mask)
        except (OSError, ValueError) as error:
            failed.append({"file": Path(path).name, "reason": str(error)})
            continue
        data = data.astype(np.float32)
        group = next((g for g in groups if same_angle(g[0][0][0].alpha_deg, found.alpha_deg)
                      and g[1].shape == data.shape), None)
        if group is None:
            groups.append([[(found, data, valid)], np.where(valid, data, 0.0), valid.copy(), left_out])
        else:
            group[0].append((found, data, valid))
            group[1] += np.where(valid, data, 0.0)
            group[2] &= valid
    angles = []
    for frames, total, usable, left_out in groups:
        alpha = frames[0][0].alpha_deg
        dark = shadow(total, usable)
        cells = add([_READER.cells(found, data, valid, geometry, dark) for found, data, valid in frames])
        angles.append({"alpha_deg": alpha, "cells": cells_to_dict(cells), "mask": pack_mask(dark),
                       "left_out": dict(left_out, shadow=int((dark & usable).sum()))})
    return {"angles": sorted(angles, key=lambda one: one["alpha_deg"]), "failed": failed}


def read_frame(payload, report, is_cancelled):
    """Put one frame on the cells, without the shadows of its angle."""
    geometry = payload["geometry"]
    found, data, valid, left_out = _READER.read(payload["path"], geometry, _mask(payload["mask"]))
    dark = _shadow(payload["shadows"], found.alpha_deg)
    if dark is not None and dark.shape != data.shape:
        raise ValueError(FRAME_SHAPE.format(file=Path(payload["path"]).name))
    if dark is not None:
        left_out["shadow"] = int((dark & valid).sum())
    return {"cells": cells_to_dict(_READER.cells(found, data, valid, geometry, dark)), "left_out": left_out}


def _pairs(payload) -> list[tuple[Cells, Cells | None]]:
    return [(maybe_cells(cells), maybe_cells(bare)) for cells, bare in zip(payload["cells"], payload["bare"])]


def estimate_state(payload, report, is_cancelled):
    """Ask the network about one state: every parameter's value and 68 % interval."""
    began = time.perf_counter()
    network = kept_network(payload["network"])
    ideal, above = pixels_by_area(payload["geometry"]), default_grid().rows[:, None] >= HORIZON
    frames: dict[int, NetworkFrame] = {}
    for cells, bare in _pairs(payload):
        slot = network.slot(cells.alpha_deg)
        if slot is None or bare is None or slot in frames:
            continue
        pixels = cells.pixels * above  # it is trained without the rows next to the horizon
        frames[slot] = NetworkFrame(slot, cells.counts, pixels, bare.counts, bare.pixels, pixels / ideal)
    if not frames:
        return {"estimates": [], "mean": None, "sigma": None, "seconds": time.perf_counter() - began}
    mean, sigma = estimate(network, list(frames.values()))
    return {"estimates": [estimate_to_dict(one) for one in estimates(network.substrate, mean, sigma)],
            "mean": pack(mean, "<f8"), "sigma": pack(sigma, "<f8"), "angles": [network.angles[s] for s in frames],
            "seconds": time.perf_counter() - began}


def _fit_frames(pairs: list[tuple[Cells, Cells | None]]) -> list[Frame]:
    """The frames of a fit: those with a bare frame, or all of them when none has one."""
    with_bare = [(cells, bare) for cells, bare in pairs if bare is not None]
    return [Frame(cells.alpha_deg, cells.counts, cells.exposure, *((bare.counts, bare.exposure) if bare else ()))
            for cells, bare in (with_bare or pairs)]


@lru_cache(maxsize=1)
def _give_way() -> None:
    """Fits leave the computer to new frames, the window and other programs (in a process of their own only)."""
    if multiprocessing.parent_process() is not None:
        lower_priority()


def fit_state(payload, report, is_cancelled):
    """Fit the model to one state."""
    _give_way()
    frames = _fit_frames(_pairs(payload))
    starts = [(label, unpack(z)) for label, z in payload["starts"]]
    result = fit(frames, default_grid(), payload["substrate"], payload["energy_kev"], starts,
                 search=bool(payload["search"]) or not starts, dry_film=tuple(payload["dry_film"]), report=report,
                 is_cancelled=is_cancelled)
    return {"fit": fit_to_dict(result)}


def rank_state(payload, report, is_cancelled):
    """Rank the incidence angles by what a frame there would add, from a fit or from the network's estimate."""
    began = time.perf_counter()
    frames = _fit_frames(_pairs(payload))
    grid, substrate, energy = default_grid(), payload["substrate"], payload["energy_kev"]
    dry_film = tuple(payload["dry_film"])
    if payload["x"] is not None:
        state = Fit(substrate, energy, tuple(f.alpha_deg for f in frames), (), unpack(payload["x"]),
                    unpack(payload["covariance"]), (), 0.0, float(payload["model_error"]), "", 0.0,
                    not frames[0].has_bare, (), tuple(unpack(one) for one in payload["alternatives"]), dry_film)
    else:
        mean, sigma = unpack(payload["mean"]), unpack(payload["sigma"])
        model = Expected(frames, grid, substrate, energy, np.arange(1, len(grid.side), 4), dry_film)
        try:
            x, _distance = model.start(mean)
            places = [[p.name for p in family.parameters(substrate)].index(p.name) for p in model.parameters]
        finally:
            model.close()
        state = Fit(substrate, energy, tuple(f.alpha_deg for f in frames), (), x, np.diag(sigma[places] ** 2), (), 0.0,
                    float(payload["model_error"]), "", 0.0, not frames[0].has_bare, (), (), dry_film)
    candidates = []
    for value in payload["candidates"]:
        bare = maybe_cells(value)
        seconds = float(payload["seconds"])
        measured = (bare.counts, bare.exposure) if frames[0].has_bare else (None, None)
        candidates.append(Candidate(bare.alpha_deg, bare.pixels * seconds, *measured))
    gains = rank_angles(state, frames, candidates, grid, is_cancelled=is_cancelled)
    return {"gains": [gain_to_dict(gain) for gain in gains], "seconds": time.perf_counter() - began}


__all__ = ["estimate_state", "fit_state", "prepare_run", "rank_state", "read_frame", "warm_up"]
