"""The analysis' values as JSON, for the worker processes: arrays as base64 text (a list of numbers would take longer
to write and read than a frame takes to analyse)."""

from __future__ import annotations

import base64
import zlib
from typing import Any

import numpy as np

from ..domain.run import Cells, FrameFacts
from ..domain.spray.fit import Estimate, Fit
from ..domain.spray.information import Gain


def pack(array: np.ndarray, kind: str = "<f4") -> dict[str, Any]:
    values = np.ascontiguousarray(array, dtype=kind)
    return {"kind": kind, "shape": list(values.shape), "data": base64.b64encode(values.tobytes()).decode("ascii")}


def unpack(value: dict[str, Any], kind=np.float64) -> np.ndarray:
    data = np.frombuffer(base64.b64decode(value["data"]), dtype=value["kind"]).reshape(value["shape"])
    return data.astype(kind)


def pack_mask(mask: np.ndarray) -> dict[str, Any]:
    bits = zlib.compress(np.packbits(np.asarray(mask, bool)).tobytes(), 1)
    return {"shape": list(mask.shape), "bits": base64.b64encode(bits).decode("ascii")}


def unpack_mask(value: dict[str, Any]) -> np.ndarray:
    bits = np.frombuffer(zlib.decompress(base64.b64decode(value["bits"])), dtype=np.uint8)
    rows, columns = value["shape"]
    return np.unpackbits(bits, count=rows * columns).astype(bool).reshape(rows, columns)


def facts_to_dict(facts: FrameFacts) -> dict[str, Any]:
    return dict(facts.__dict__, monitors=dict(facts.monitors))


def cells_to_dict(cells: Cells) -> dict[str, Any]:
    return {"alpha_deg": cells.alpha_deg, "counts": pack(cells.counts), "pixels": pack(cells.pixels),
            "exposure": pack(cells.exposure), "frames": [facts_to_dict(frame) for frame in cells.frames]}


def cells_from_dict(value: dict[str, Any], kind=np.float64) -> Cells:
    """``kind``: single precision to keep many of them (it holds counts up to 16 million exactly)."""
    return Cells(float(value["alpha_deg"]), unpack(value["counts"], kind), unpack(value["pixels"], kind),
                 unpack(value["exposure"], kind), tuple(FrameFacts(**frame) for frame in value["frames"]))


def maybe_cells(value: dict[str, Any] | None) -> Cells | None:
    return None if value is None else cells_from_dict(value)


def estimate_to_dict(estimate: Estimate) -> dict[str, Any]:
    return dict(estimate.__dict__)


def fit_to_dict(fit: Fit) -> dict[str, Any]:
    return {
        "substrate": fit.substrate, "energy_kev": fit.energy_kev, "angles": list(fit.angles),
        "estimates": [estimate_to_dict(one) for one in fit.estimates], "x": pack(fit.x, "<f8"),
        "covariance": pack(fit.covariance, "<f8"), "log_kappa": list(fit.log_kappa), "misfit": fit.misfit,
        "model_error": fit.model_error, "start": fit.start, "seconds": fit.seconds,
        "modelled_substrate": fit.modelled_substrate, "pictures": [pack(one) for one in fit.pictures],
        "alternatives": [pack(one, "<f8") for one in fit.alternatives], "dry_film": list(fit.dry_film),
    }


def fit_from_dict(value: dict[str, Any]) -> Fit:
    return Fit(
        substrate=value["substrate"], energy_kev=value["energy_kev"], angles=tuple(value["angles"]),
        estimates=tuple(Estimate(**one) for one in value["estimates"]), x=unpack(value["x"]),
        covariance=unpack(value["covariance"]), log_kappa=tuple(value["log_kappa"]), misfit=value["misfit"],
        model_error=value["model_error"], start=value["start"], seconds=value["seconds"],
        modelled_substrate=value["modelled_substrate"],
        pictures=tuple(unpack(one, np.float32) for one in value["pictures"]),
        alternatives=tuple(unpack(one) for one in value["alternatives"]), dry_film=tuple(value["dry_film"]),
    )


def gain_to_dict(gain: Gain) -> dict[str, Any]:
    return dict(gain.__dict__, sharpened=list(gain.sharpened))


def gain_from_dict(value: dict[str, Any]) -> Gain:
    return Gain(**dict(value, sharpened=tuple(value["sharpened"])))


__all__ = [
    "cells_from_dict", "cells_to_dict", "estimate_to_dict", "facts_to_dict", "fit_from_dict", "fit_to_dict",
    "gain_from_dict", "gain_to_dict", "maybe_cells", "pack", "pack_mask", "unpack", "unpack_mask",
]
