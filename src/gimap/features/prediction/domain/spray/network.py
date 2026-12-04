"""A trained network for spray patterns, in numpy (Physics and Methods 13.4): no PyTorch or TensorFlow.

A convolutional residual stem per frame with feature-wise modulation by the frame's metadata, attention across the
frames of one state at several incidence angles, attention pooling, and a diagonal Gaussian over z = logit u of every
parameter. It is trained by ``tools/ml2d/train.py`` and written as one ``.npz`` by ``tools/ml2d/release.py``; it equals
the PyTorch network to float32 rounding (``tests/test_ml2d_physics.py``).

A frame's input has three channels on the cells: ln(1 + counts) and that of its bare frame, each less the logarithm of
the mean counts, of the cell's share of pixels and of the mean pattern of its angle; and that share — the pixels a
cell holds over the number its area in q would hold (a cell narrower than a pixel holds one pixel or none).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import erf

from .family import FAMILY, VERSION, parameters
from .grid import Grid

OTHER_MODEL = "The network is for the model {found}; this GIMaP uses {wanted}"
OTHER_PARAMETERS = "The network's parameters or their ranges differ from this GIMaP's model"
OTHER_CELLS = "The network's cells differ from this GIMaP's"
NO_ANGLE = "The network needs a frame at one of its angles"
MESSAGES = (OTHER_MODEL, OTHER_PARAMETERS, OTHER_CELLS, NO_ANGLE)
_EPS = 1e-5
ANGLE_TOLERANCE_DEG = 0.03
"""A frame this close to one of the network's incidence angles belongs to it."""
ENERGY_TOLERANCE = 0.01
"""Relative difference of the photon energy up to which a network is used."""


@dataclass(frozen=True, eq=False)
class Network:
    weights: dict
    mean_model: np.ndarray
    """Mean pattern per angle (angles, rows, columns), taken off the input."""
    mean_bare: np.ndarray
    config: dict
    name: str = ""
    sha256: str = ""

    @property
    def substrate(self) -> str:
        return str(self.config["substrate"])

    @property
    def energy_kev(self) -> float:
        return float(self.config["energy_kev"])

    @property
    def angles(self) -> tuple[float, ...]:
        return tuple(float(angle) for angle in self.config["angles"])

    def slot(self, alpha_deg: float) -> int | None:
        """The place of a frame at ``alpha_deg`` among the network's angles (``None``: not one of them)."""
        distance = [abs(angle - alpha_deg) for angle in self.angles]
        best = int(np.argmin(distance))
        return best if distance[best] <= ANGLE_TOLERANCE_DEG else None

    def fits_energy(self, energy_kev: float) -> bool:
        return abs(energy_kev / self.energy_kev - 1.0) <= ENERGY_TOLERANCE


def check(config: dict, mean_shape: tuple[int, ...], grid: Grid) -> None:
    """``ValueError`` when a network does not belong to this version of the model and its cells."""
    if (config.get("family"), config.get("version")) != (FAMILY, VERSION):
        raise ValueError(OTHER_MODEL.format(found=f"{config.get('family')} {config.get('version')}",
                                            wanted=f"{FAMILY} {VERSION}"))
    expected = [(p.name, p.low, p.high, p.log) for p in parameters(str(config.get("substrate")))]
    found = [(p["name"], float(p["low"]), float(p["high"]), bool(p.get("log"))) for p in config["parameters"]]
    if found != expected:
        raise ValueError(OTHER_PARAMETERS)
    edges = [(np.asarray(config["grid"][name], float), ours) for name, ours in
             (("kz_edges", grid.kz_edges), ("qy_edges", grid.qy_edges))]
    if (tuple(mean_shape) != (len(config["angles"]), *grid.shape)
            or any(theirs.shape != ours.shape or not np.allclose(theirs, ours) for theirs, ours in edges)):
        raise ValueError(OTHER_CELLS)


@dataclass(frozen=True, eq=False)
class NetworkFrame:
    """One frame and its bare frame on the cells (counts and valid pixels)."""

    slot: int
    counts: np.ndarray
    pixels: np.ndarray
    bare_counts: np.ndarray
    bare_pixels: np.ndarray
    share: np.ndarray
    """The pixels of each cell over the number its area in q would hold (``ideal_pixels``)."""


def prepare(net: Network, frames: list[NetworkFrame]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(inputs (slots, 3, rows, columns), metadata (slots, 3), present (slots,)) as in training."""
    slots, rows, columns = net.mean_model.shape
    inputs = np.zeros((slots, 3, rows, columns), np.float32)
    meta = np.zeros((slots, 3), np.float32)
    present = np.zeros(slots, bool)
    for frame in frames:
        valid = (frame.pixels > 0) & (frame.bare_pixels > 0)
        number = max(int(valid.sum()), 1)
        share = np.where(valid, frame.share, 0.0)
        log_share = np.where(valid, np.log(np.maximum(share, 1e-3)), 0.0)
        mean = max(float(frame.counts[valid].sum()) / number, 1e-3)
        bare_mean = max(float(frame.bare_counts[valid].sum()) / number, 1e-3)
        own = np.log1p(np.where(valid, frame.counts, 0.0)) - log_share - math.log(mean) - net.mean_model[frame.slot]
        bare = np.log1p(np.where(valid, frame.bare_counts, 0.0)) - log_share - math.log(bare_mean)
        inputs[frame.slot] = np.stack([own * valid, (bare - net.mean_bare[frame.slot]) * valid, share])
        meta[frame.slot] = [float(net.config["k0"]) * math.sin(math.radians(net.angles[frame.slot])),
                            math.log(mean) / 10.0, math.log(bare_mean) / 10.0]
        present[frame.slot] = True
    return inputs, meta, present


def estimate(net: Network, frames: list[NetworkFrame]) -> tuple[np.ndarray, np.ndarray]:
    """(mean, spread) of every parameter's z = logit u, from one to all of the network's angles."""
    if not frames:
        raise ValueError(NO_ANGLE)
    inputs, meta, present = prepare(net, frames)
    mean, log_sigma = predict(net, inputs[None], meta[None], present[None])
    return mean[0].astype(float), np.exp(log_sigma[0]).astype(float)


def predict(net: Network, inputs, meta, present) -> tuple[np.ndarray, np.ndarray]:
    """(mean, ln σ) of z for samples (batch, slots, 3, rows, columns), their metadata and which slots hold a frame."""
    batch, slots = present.shape
    keep = np.asarray(present, bool).reshape(-1)
    frames = np.asarray(inputs, np.float32).reshape(batch * slots, *inputs.shape[2:])[keep]
    encoded = _encode(net, frames, np.asarray(meta, np.float32).reshape(batch * slots, -1)[keep])
    tokens = np.zeros((batch * slots, *encoded.shape[1:]), np.float32)  # the absent frames are masked below
    tokens[keep] = encoded
    return _attend(net, tokens, batch, slots, present)


# -- layers --------------------------------------------------------------------------------------------------


def _gelu(x):
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def _conv(x, w, stride):
    """(N, C, H, W) with the kernel (O, C, k, k), zero padding (k − 1)/2 and no bias."""
    k = w.shape[-1]
    pad = (k - 1) // 2
    if pad:
        x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    windows = sliding_window_view(x, (k, k), axis=(2, 3))[:, :, ::stride, ::stride]
    return np.tensordot(windows, w, axes=([1, 4, 5], [1, 2, 3])).transpose(0, 3, 1, 2)


def _group_norm(x, groups, gamma, beta):
    n, c, h, w = x.shape
    grouped = x.reshape(n, groups, c // groups * h * w)
    grouped = (grouped - grouped.mean(-1, keepdims=True)) / np.sqrt(grouped.var(-1, keepdims=True) + _EPS)
    return grouped.reshape(n, c, h, w) * gamma[None, :, None, None] + beta[None, :, None, None]


def _layer_norm(x, gamma, beta):
    return (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + _EPS) * gamma + beta


def _linear(x, w, b):
    return x @ w.T + b


def _attention(query, keys, w, prefix, heads, left_out):
    d = query.shape[-1]
    width = d // heads
    weights, bias = w[prefix + "in_proj_weight"], w[prefix + "in_proj_bias"]

    def split(x, part):
        x = _linear(x, weights[part * d : (part + 1) * d], bias[part * d : (part + 1) * d])
        return x.reshape(x.shape[0], x.shape[1], heads, width).transpose(0, 2, 1, 3)

    scores = split(query, 0) @ split(keys, 1).transpose(0, 1, 3, 2) / math.sqrt(width)
    scores = np.where(left_out[:, None, None, :], -np.inf, scores)
    share = np.exp(scores - scores.max(-1, keepdims=True))
    share /= share.sum(-1, keepdims=True)
    out = (share @ split(keys, 2)).transpose(0, 2, 1, 3).reshape(query.shape)
    return _linear(out, w[prefix + "out_proj.weight"], w[prefix + "out_proj.bias"])


def _encode(net: Network, x, meta):
    """Frames and their metadata → tokens (frames, tokens, width)."""
    w, shape = net.weights, net.config["architecture"]
    meta = _gelu(_linear(_gelu(_linear(meta, w["meta.0.weight"], w["meta.0.bias"])), w["meta.2.weight"], w["meta.2.bias"]))
    y = _gelu(_group_norm(_conv(x, w["stem.0.weight"], 2), 8, w["stem.1.weight"], w["stem.1.bias"]))
    block, before = 0, shape["widths"][0]
    for stage, width in enumerate(shape["widths"]):
        for repeat in range(shape["depth"]):
            stride = 2 if repeat == 0 and stage > 0 else 1
            name = f"blocks.{block}."
            film = _linear(meta, w[f"films.{block}.weight"], w[f"films.{block}.bias"])
            z = _gelu(_group_norm(_conv(y, w[name + "c1.weight"], stride), 8, w[name + "n1.weight"], w[name + "n1.bias"]))
            z = _group_norm(_conv(z, w[name + "c2.weight"], 1), 8, w[name + "n2.weight"], w[name + "n2.bias"])
            z = z * (1.0 + film[:, :width, None, None]) + film[:, width:, None, None]
            if before != width or stride != 1:
                y = _group_norm(_conv(y, w[name + "skip.0.weight"], stride), 8, w[name + "skip.1.weight"],
                                w[name + "skip.1.bias"])
            y = _gelu(z + y)
            block, before = block + 1, width
    frames, width = y.shape[:2]
    tokens = _linear(y.reshape(frames, width, -1).transpose(0, 2, 1), w["token.weight"], w["token.bias"])
    place = _linear(meta, w["frame_meta.weight"], w["frame_meta.bias"])[:, None, :]
    return tokens + w["position"][0, :, : tokens.shape[1]] + place


def _attend(net: Network, tokens, batch: int, slots: int, present):
    w, shape = net.weights, net.config["architecture"]
    count, width = tokens.shape[1:]
    tokens = tokens.reshape(batch, slots * count, width)
    left_out = ~np.repeat(np.asarray(present, bool), count, axis=1)
    for layer in range(shape["attention_layers"]):
        name = f"attention.layers.{layer}."
        h = _layer_norm(tokens, w[name + "norm1.weight"], w[name + "norm1.bias"])
        tokens = tokens + _attention(h, h, w, name + "self_attn.", shape["heads"], left_out)
        h = _layer_norm(tokens, w[name + "norm2.weight"], w[name + "norm2.bias"])
        h = _gelu(_linear(h, w[name + "linear1.weight"], w[name + "linear1.bias"]))
        tokens = tokens + _linear(h, w[name + "linear2.weight"], w[name + "linear2.bias"])
    query = np.broadcast_to(w["query"], (batch, 1, width))
    pooled = _attention(query, tokens, w, "pool.", shape["heads"], left_out)[:, 0]
    out = _linear(_layer_norm(pooled, w["head.0.weight"], w["head.0.bias"]), w["head.1.weight"], w["head.1.bias"])
    out = _linear(_gelu(out), w["head.3.weight"], w["head.3.bias"])
    half = out.shape[-1] // 2
    return out[:, :half], np.clip(out[:, half:], -9.0, 4.0)


__all__ = ["ANGLE_TOLERANCE_DEG", "ENERGY_TOLERANCE", "MESSAGES", "Network", "NetworkFrame", "check", "estimate", "predict", "prepare"]
