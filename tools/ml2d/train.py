"""Train the 2D network of a family on shards of ``simulate.py`` (DERIVATION.md §7; Paper C's recipe, conclusions
7–12): every batch draws the counts (Poisson, frame totals log-uniform over four decades, the bare frame longer), the
detector's coverage (distance 1.5–4.5 m, beam position, beamstop, module gaps, random cut-aways) and which of the four
angles are present, on the GPU; input logref (ln(1 + y) − ln of the frame's mean counts − the mean pattern of its
angle); diagonal Gaussian likelihood over the logit of each parameter's box position; AdamW, peak learning rate
3 × 10⁻⁴ with warm-up and cosine decay, gradient clipping, non-finite steps skipped, the best validation state kept.

    python tools/ml2d/train.py --data DATA/spheres_cnf --out NET/spheres_cnf_v1 --steps 120000 --device cuda

Resumes from ``<out>/last.pt``; writes ``best.pt`` (state, normalisation, parameters, history) and ``history.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.ml2d.network import Network, gaussian_nll, unit_to_logit  # noqa: E402
from tools.ml2d.physics.optics import k0 as k0_of  # noqa: E402

LN10 = math.log(10.0)
PIXEL_MM = 0.172
DETECTOR_PX = (1475, 1679)  # Pilatus 2M, width × height


def load(folder: Path):
    shards = sorted(folder.glob("shard_*.npz"))
    if not shards:
        raise SystemExit(f"no shards in {folder}")
    parts = [np.load(s) for s in shards]
    first = parts[0]
    data = {key: np.concatenate([p[key] for p in parts]) for key in ("model", "bare", "model_top", "bare_top", "unit")}
    data["parameters"] = json.loads(str(first["parameters"]))
    data["angles"] = np.asarray(first["angles"], float)
    data["kz_edges"] = np.asarray(first["kz_edges"], float)
    data["qy_edges"] = np.asarray(first["qy_edges"], float)
    data["shards"] = [s.name for s in shards]
    return data


class Batches:
    """Draws noisy batches on the device from noise-free log images held in (pinned) host memory."""

    def __init__(self, data, indices, device, energy=10.0, seed=0):
        self.device = device
        self.rows_gen = torch.Generator().manual_seed(seed)
        self.indices = np.asarray(indices)
        self.model = torch.from_numpy(data["model"][self.indices])  # (N, A, H, W) float16, log10 relative
        self.bare = torch.from_numpy(data["bare"][self.indices])
        self.unit = torch.from_numpy(data["unit"][self.indices]).float()
        if device != "cpu":  # pinned memory speeds the copies up; 20+ GB may not be pinnable on a shared node
            try:
                self.model, self.bare = self.model.pin_memory(), self.bare.pin_memory()
            except RuntimeError:
                pass
        self.angles = torch.tensor(data["angles"], dtype=torch.float32, device=device)
        k = k0_of(energy)
        self.k0 = k
        kz = data["kz_edges"]
        qy = data["qy_edges"]
        dkz = np.diff(kz)
        dqy_half = np.diff(qy)
        dqy = np.concatenate([dqy_half[::-1], dqy_half])
        self.cell_q = torch.tensor(np.outer(dkz, dqy), dtype=torch.float32, device=device)          # nm⁻²
        self.kz_c = torch.tensor(0.5 * (kz[:-1] + kz[1:]), dtype=torch.float32, device=device)
        half = np.sqrt(qy[:-1] * qy[1:])
        self.qy_c = torch.tensor(np.concatenate([-half[::-1], half]), dtype=torch.float32, device=device)
        self.mean_model = self.mean_bare = None

    def set_means(self, mean_model, mean_bare):
        self.mean_model, self.mean_bare = mean_model.to(self.device), mean_bare.to(self.device)

    def coverage(self, b, gen):
        """(B, H, W) pixels per cell of a random Pilatus 2M geometry (0: the cell is not seen) and the same relative to
        a cell's ideal share (its solid angle over a pixel's). A cell collects whole pixels, those whose centre falls in
        it: a cell of a·(pixel solid angle) gets ⌊a⌋ or ⌈a⌉ pixels (the fractional part as the chance), so a cell
        narrower than a pixel holds one pixel or none — as a measured frame binned onto the grid
        (``features/prediction/domain/spray/grid.py``)."""
        dev = self.device
        u = lambda *shape: torch.rand(*shape, generator=gen, device=dev)  # noqa: E731
        dist = 1500.0 + 3000.0 * u(b)                                   # mm
        x_beam = (0.25 + 0.5 * u(b)) * DETECTOR_PX[0] * PIXEL_MM        # direct beam from the left edge, mm
        y_top = (0.6 + 0.35 * u(b)) * DETECTOR_PX[1] * PIXEL_MM         # detector above the beam, mm
        qy_left = self.k0 * x_beam / dist
        qy_right = self.k0 * (DETECTOR_PX[0] * PIXEL_MM - x_beam) / dist
        kz_top = self.k0 * y_top / dist
        qy, kz = self.qy_c[None, None, :], self.kz_c[None, :, None]
        mask = (qy >= -qy_left[:, None, None]) & (qy <= qy_right[:, None, None]) & (kz <= kz_top[:, None, None])
        horizon = 0.025 + 0.03 * u(b)                                  # α_f below ≈ 0.03°: the sample's edge and shadow
        mask &= kz >= horizon[:, None, None]
        stop = 0.02 + 0.06 * u(b)                                       # beamstop half-width in q_y
        stop_kz = 0.05 + 0.4 * u(b)
        mask &= ~((qy.abs() < stop[:, None, None]) & (kz < stop_kz[:, None, None]))
        for _ in range(2):                                              # vertical module gaps (17 px)
            centre = (u(b) * 2 - 1) * 2.0
            width = self.k0 * 17 * PIXEL_MM / dist
            mask &= ~((qy - centre[:, None, None]).abs() < width[:, None, None] / 2)
        for _ in range(3):                                              # horizontal module gaps (7 px)
            centre = u(b) * 1.2
            width = self.k0 * 7 * PIXEL_MM / dist
            mask &= ~((kz - centre[:, None, None]).abs() < width[:, None, None] / 2)
        cut = u(b) < 0.3                                                # random rectangular cut-away
        r0, r1 = u(b) * 1.2, u(b) * 1.2
        c0 = (u(b) * 2 - 1) * 2.5
        c1 = c0 + u(b) * 1.0
        box = (kz >= torch.minimum(r0, r1)[:, None, None]) & (kz <= torch.maximum(r0, r1)[:, None, None]) & \
              (qy >= c0[:, None, None]) & (qy <= c1[:, None, None])
        mask &= ~(box & cut[:, None, None])
        pixel_q = self.k0 * PIXEL_MM / dist                             # a pixel's width in q, nm⁻¹
        ideal = self.cell_q[None] / (pixel_q[:, None, None] ** 2)       # (B, H, W) pixels a cell would hold on average
        pixels = torch.floor(ideal) + (u(*ideal.shape) < (ideal - torch.floor(ideal))).float()
        pixels = pixels * mask
        return pixels, pixels / ideal

    def counts(self, log_rel, pixels, total_log10, gen):
        """Poisson counts of frames (B, A, H, W) with the given log10 totals (B, A); a cell's expected counts are its
        rate times the pixels it holds (``log_rel`` is the rate per solid angle, nearly constant within a cell)."""
        rate = torch.pow(10.0, log_rel.float()) * pixels[:, None]
        expected = rate / rate.sum(dim=(-1, -2), keepdim=True).clamp_min(1e-30) * torch.pow(10.0, total_log10)[..., None, None]
        return torch.poisson(expected, generator=gen)

    def batch(self, size, gen, rows=None, total_log10=None, present=None):
        """A noisy batch; ``total_log10`` fixes the deposit frames' counts (else 10⁴–10⁸), ``present`` (A,) bool
        fixes which angles are there (else random)."""
        dev = self.device
        if rows is None:
            rows = torch.randint(0, len(self.unit), (size,), generator=self.rows_gen)
        rows = torch.as_tensor(rows)
        model = self.model[rows].to(dev, non_blocking=True)
        bare = self.bare[rows].to(dev, non_blocking=True)
        b, a = model.shape[:2]
        pixels, share = self.coverage(b, gen)
        if present is None:
            present = torch.rand(b, a, generator=gen, device=dev) < 0.6
            present[torch.arange(b, device=dev), torch.randint(0, a, (b,), generator=gen, device=dev)] = True
            all_four = torch.rand(b, generator=gen, device=dev) < 0.4
            present[all_four] = True
        else:
            present = torch.as_tensor(present, device=dev).bool()[None].expand(b, a).clone()
        total = 4.0 + 4.0 * torch.rand(b, a, generator=gen, device=dev)
        if total_log10 is not None:
            total = torch.full_like(total, float(total_log10))        # 10⁴–10⁸ counts per frame
        total_bare = 5.0 + 4.0 * torch.rand(b, a, generator=gen, device=dev)   # 10⁵–10⁹ in the bare frame
        y = self.counts(model, pixels, total, gen)
        yb = self.counts(bare, pixels, total_bare, gen)
        inputs, meta = inputs_of(y, yb, pixels, share, self.mean_model, self.mean_bare, self.k0, self.angles)
        target = unit_to_logit(self.unit[rows].to(dev))
        return inputs, meta, present, target


def inputs_of(y, yb, pixels, share, mean_model, mean_bare, k0, angles):
    """The network's input from counts per cell of frames (B, A, H, W) and of their bare frames, the pixels per cell
    (B, H, W) and their share of the ideal (``Batches.coverage``): the logref of frame and bare frame less the log of
    the share, the share as the third channel, and the metadata (k₀ sin α_i, ln of the mean counts per valid cell / 10).
    GIMaP computes the same (``features/prediction/domain/spray/network.py``, ``prepare``)."""
    b = y.shape[0]
    valid = (pixels > 0)[:, None].float()
    relative = share[:, None].expand_as(y)
    log_share = torch.log(relative.clamp_min(1e-3)) * valid
    n_valid = valid.sum(dim=(-1, -2)).clamp_min(1.0)
    mean_y = (y * valid).sum(dim=(-1, -2)) / n_valid
    mean_b = (yb * valid).sum(dim=(-1, -2)) / n_valid
    x = (torch.log1p(y) - log_share - torch.log(mean_y.clamp_min(1e-3))[..., None, None] - mean_model[None]) * valid
    xb = (torch.log1p(yb) - log_share - torch.log(mean_b.clamp_min(1e-3))[..., None, None] - mean_bare[None]) * valid
    inputs = torch.stack([x, xb, relative * valid], dim=2)              # third channel: the cell's pixels / its ideal share
    meta = torch.stack([k0 * torch.sin(torch.deg2rad(angles))[None].expand(b, -1),
                        torch.log(mean_y.clamp_min(1e-3)) / 10.0, torch.log(mean_b.clamp_min(1e-3)) / 10.0], dim=-1)
    return inputs, meta


def mean_patterns(data, rows):
    """Mean over training states of ln(rate) − ln(mean rate) per angle and cell (the logref reference)."""
    out = []
    for key in ("model", "bare"):
        acc = 0
        for start in range(0, len(rows), 256):
            r = rows[start:start + 256]
            ln = torch.from_numpy(data[key][r]).float() * LN10
            ln = ln - torch.logsumexp(ln, dim=(-1, -2), keepdim=True) + math.log(ln.shape[-1] * ln.shape[-2])
            acc = acc + ln.sum(0)
        out.append(acc / len(rows))
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=120000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=2000)
    parser.add_argument("--validation", type=int, default=2048)
    parser.add_argument("--every", type=int, default=2000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    data = load(args.data)
    n = len(data["unit"])
    n_val = min(args.validation, max(1, n // 10))
    train_rows, val_rows = np.arange(n - n_val), np.arange(n - n_val, n)
    train = Batches(data, train_rows, args.device, seed=args.seed)
    val = Batches(data, val_rows, args.device)
    means = mean_patterns(data, train_rows)
    train.set_means(*means)
    val.set_means(*means)
    net = Network(len(data["parameters"])).to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))  # noqa: E731
    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
    step, best, skipped = 0, float("inf"), 0
    last = args.out / "last.pt"
    if last.exists():
        state = torch.load(last, map_location=args.device, weights_only=False)
        net.load_state_dict(state["net"]); opt.load_state_dict(state["opt"]); sched.load_state_dict(state["sched"])
        step, best, skipped = state["step"], state["best"], state["skipped"]
    gen = torch.Generator(device=args.device).manual_seed(args.seed + step)
    val_gen = torch.Generator(device=args.device)
    history = args.out / "history.jsonl"
    meta = {"parameters": data["parameters"], "angles": data["angles"].tolist(), "shards": data["shards"],
            "train_states": len(train_rows), "validation_states": len(val_rows), "args": {k: str(v) for k, v in vars(args).items()}}
    (args.out / "run.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    began, losses = time.perf_counter(), []
    while step < args.steps:
        net.train()
        inputs, m, present, target = train.batch(args.batch, gen)
        mean, log_sigma = net(inputs, m, present)
        loss = gaussian_nll(mean, log_sigma, target).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if torch.isfinite(loss) and torch.isfinite(norm):
            opt.step()
            losses.append(float(loss))
        else:
            skipped += 1
        sched.step()
        step += 1
        if step % args.every == 0 or step == args.steps:
            net.eval()
            val_gen.manual_seed(12345)
            total = 0.0
            with torch.no_grad():
                for start in range(0, len(val_rows), args.batch):
                    rows = np.arange(start, min(start + args.batch, len(val_rows)))
                    vi, vm, vp, vt = val.batch(len(rows), val_gen, rows=rows)
                    vmean, vls = net(vi, vm, vp)
                    total += float(gaussian_nll(vmean, vls, vt).sum())
            val_loss = total / len(val_rows)
            record = {"step": step, "train": float(np.mean(losses[-args.every:])) if losses else None,
                      "validation": val_loss, "lr": sched.get_last_lr()[0], "skipped": skipped,
                      "seconds": round(time.perf_counter() - began, 1)}
            with history.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
            if val_loss < best:
                best = val_loss
                torch.save({"net": net.state_dict(), "means": [x.cpu() for x in means], "meta": meta,
                            "step": step, "validation": val_loss}, args.out / "best.pt")
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                        "best": best, "skipped": skipped}, last)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
