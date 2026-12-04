"""The 2D network (DERIVATION.md §7): a convolutional residual stem per frame (conclusion 11), FiLM by the frame's
metadata, attention across the frames of one deposit state at several incidence angles (the proposal's
cross-attention; one frame alone is the ablation), attention pooling and a diagonal Gaussian over the logit of every
parameter's position in its box (conclusion 8).

Input per frame: three channels on the cell grid — logref of the frame, logref of its bare frame, and the mask — and
metadata (sin α_i · k₀ in nm⁻¹, ln of the frame's and the bare frame's mean counts per valid cell).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.n1 = nn.GroupNorm(8, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.n2 = nn.GroupNorm(8, cout)
        self.skip = None if (cin == cout and stride == 1) else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.GroupNorm(8, cout))

    def forward(self, x, film):
        y = F.gelu(self.n1(self.c1(x)))
        y = self.n2(self.c2(y))
        scale, shift = film
        y = y * (1 + scale[..., None, None]) + shift[..., None, None]
        return F.gelu(y + (x if self.skip is None else self.skip(x)))


class Network(nn.Module):
    def __init__(self, n_params: int, n_meta: int = 3, widths=(32, 64, 128, 192), depth: int = 2, heads: int = 4,
                 attention_layers: int = 2):
        super().__init__()
        self.n_params = n_params
        # stride-2 stem: 97 × 256 cells → 49 × 128, then stages to 7 × 16 = 112 tokens per frame
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 3, 2, 1, bias=False), nn.GroupNorm(8, widths[0]), nn.GELU())
        blocks, films = [], []
        cin = widths[0]
        for i, w in enumerate(widths):
            for j in range(depth):
                blocks.append(Block(cin, w, 2 if (j == 0 and i > 0) else 1))
                films.append(nn.Linear(64, 2 * w))
                cin = w
        self.blocks = nn.ModuleList(blocks)
        self.films = nn.ModuleList(films)
        self.meta = nn.Sequential(nn.Linear(n_meta, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        d = widths[-1]
        self.token = nn.Linear(d, d)
        self.position = nn.Parameter(torch.zeros(1, 1, 1024, d))
        self.frame_meta = nn.Linear(64, d)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.attention = nn.TransformerEncoder(layer, attention_layers)
        self.query = nn.Parameter(torch.zeros(1, 1, d))
        self.pool = nn.MultiheadAttention(d, heads, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.GELU(), nn.Linear(256, 2 * n_params))
        nn.init.normal_(self.position, std=0.02)
        nn.init.normal_(self.query, std=0.02)

    def encode(self, x, meta):
        """One frame per row: x (N, 3, H, W), meta (N, n_meta) → tokens (N, T, d)."""
        m = self.meta(meta)
        y = self.stem(x)
        for block, film in zip(self.blocks, self.films):
            scale, shift = film(m).chunk(2, dim=-1)
            y = block(y, (scale, shift))
        tokens = self.token(y.flatten(2).transpose(1, 2))
        tokens = tokens + self.position[0, :, : tokens.shape[1]] + self.frame_meta(m)[:, None, :]
        return tokens

    def forward(self, x, meta, present):
        """x (B, A, 3, H, W) frames at A angles, meta (B, A, n_meta), present (B, A) bool → (mean, log σ) (B, P)."""
        b, a = present.shape
        tokens = self.encode(x.flatten(0, 1), meta.flatten(0, 1))             # (B·A, T, d)
        t, d = tokens.shape[1], tokens.shape[2]
        tokens = tokens.reshape(b, a * t, d)
        pad = ~present[:, :, None].expand(b, a, t).reshape(b, a * t)
        tokens = self.attention(tokens, src_key_padding_mask=pad)
        pooled, _ = self.pool(self.query.expand(b, 1, d), tokens, tokens, key_padding_mask=pad)
        out = self.head(pooled[:, 0])
        mean, log_sigma = out.chunk(2, dim=-1)
        return mean, torch.clamp(log_sigma, -9.0, 4.0)


def gaussian_nll(mean, log_sigma, target):
    """Diagonal Gaussian −log likelihood per sample (nat), summed over parameters (conclusion 8)."""
    return (0.5 * ((target - mean) * torch.exp(-log_sigma)) ** 2 + log_sigma + 0.5 * math.log(2 * math.pi)).sum(-1)


def unit_to_logit(u, eps=1e-4):
    u = torch.clamp(u, eps, 1 - eps)
    return torch.log(u) - torch.log1p(-u)


def logit_to_unit(z):
    return torch.sigmoid(z)


__all__ = ["Network", "gaussian_nll", "logit_to_unit", "unit_to_logit"]
