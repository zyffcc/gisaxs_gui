"""A network of 2D Prediction with random weights, in the released format: for timing and for tests, never for use (its
estimates mean nothing)."""

from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

from src.gimap.features.prediction.domain.spray import family
from src.gimap.features.prediction.domain.spray.grid import default_grid

RELEASED = {"widths": [32, 64, 128, 192], "depth": 2, "heads": 4, "attention_layers": 2, "n_meta": 3}
"""The architecture of the released networks (``tools/ml2d/release.py``)."""
SMALL = {"widths": [8, 8, 16, 16], "depth": 1, "heads": 2, "attention_layers": 1, "n_meta": 3}


def _shapes(architecture: dict, outputs: int) -> dict[str, tuple[int, ...]]:
    widths, meta = architecture["widths"], architecture["n_meta"]
    first, width = widths[0], widths[-1]
    shapes = {"meta.0.weight": (64, meta), "meta.0.bias": (64,), "meta.2.weight": (64, 64), "meta.2.bias": (64,),
              "stem.0.weight": (first, 3, 3, 3), "stem.1.weight": (first,), "stem.1.bias": (first,)}
    block, before = 0, first
    for stage, channels in enumerate(widths):
        for repeat in range(architecture["depth"]):
            p = f"blocks.{block}."
            shapes |= {p + "c1.weight": (channels, before, 3, 3), p + "n1.weight": (channels,),
                       p + "n1.bias": (channels,), p + "c2.weight": (channels, channels, 3, 3),
                       p + "n2.weight": (channels,), p + "n2.bias": (channels,),
                       f"films.{block}.weight": (2 * channels, 64), f"films.{block}.bias": (2 * channels,)}
            if before != channels or (stage > 0 and repeat == 0):
                shapes |= {p + "skip.0.weight": (channels, before, 1, 1), p + "skip.1.weight": (channels,),
                           p + "skip.1.bias": (channels,)}
            block, before = block + 1, channels
    shapes |= {"token.weight": (width, width), "token.bias": (width,), "position": (1, 1, 1024, width),
               "frame_meta.weight": (width, 64), "frame_meta.bias": (width,), "query": (1, 1, width),
               "pool.in_proj_weight": (3 * width, width), "pool.in_proj_bias": (3 * width,),
               "pool.out_proj.weight": (width, width), "pool.out_proj.bias": (width,), "head.0.weight": (width,),
               "head.0.bias": (width,), "head.1.weight": (256, width), "head.1.bias": (256,),
               "head.3.weight": (2 * outputs, 256), "head.3.bias": (2 * outputs,)}
    for layer in range(architecture["attention_layers"]):
        p = f"attention.layers.{layer}."
        shapes |= {p + "self_attn.in_proj_weight": (3 * width, width), p + "self_attn.in_proj_bias": (3 * width,),
                   p + "self_attn.out_proj.weight": (width, width), p + "self_attn.out_proj.bias": (width,),
                   p + "linear1.weight": (2 * width, width), p + "linear1.bias": (2 * width,),
                   p + "linear2.weight": (width, 2 * width), p + "linear2.bias": (width,),
                   p + "norm1.weight": (width,), p + "norm1.bias": (width,), p + "norm2.weight": (width,),
                   p + "norm2.bias": (width,)}
    return shapes


def write_network(folder: Path, *, name: str = "spray_si.npz", substrate: str = "si", architecture: dict = SMALL,
                  **changes) -> Path:
    """Write the network and its record; ``changes`` replace parts of its configuration."""
    generator, grid = np.random.default_rng(3), default_grid()
    boxes = family.parameters(substrate)
    arrays = {}
    for key, shape in _shapes(architecture, len(boxes)).items():
        scale = 1.0 / math.sqrt(max(1, int(np.prod(shape[1:])))) if len(shape) > 1 else 0.1
        arrays[f"w/{key}"] = (scale * generator.standard_normal(shape)).astype(np.float32)
    config = {"family": family.FAMILY, "version": family.VERSION, "substrate": substrate, "energy_kev": 10.0,
              "k0": 50.677, "angles": [0.1, 0.25, 0.4, 0.6], "architecture": architecture,
              "parameters": [{"name": one.name, "low": one.low, "high": one.high, "log": one.log} for one in boxes],
              "grid": {"kz_edges": list(grid.kz_edges), "qy_edges": list(grid.qy_edges)}} | changes
    for key in ("mean_model", "mean_bare"):
        arrays[key] = np.zeros((4, *grid.shape), np.float32)
    arrays["config"] = np.array(json.dumps(config))
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(buffer.getvalue())
    path.with_suffix(".json").write_text(json.dumps({
        "file": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "note": "random weights: for timing and tests only"}), encoding="utf-8")
    return path


__all__ = ["RELEASED", "SMALL", "write_network"]
