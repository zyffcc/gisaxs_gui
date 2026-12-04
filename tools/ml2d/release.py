"""Release a trained network for GIMaP: ``best.pt`` → one ``.npz`` that GIMaP runs in numpy
(``src/gimap/features/prediction/domain/spray/network.py``), and a JSON record beside it (SHA-256 of the ``.npz``, the
training run, the shards' manifest, the test-set evaluation if given).

    python tools/ml2d/release.py --network NET/spheres_si_v3/best.pt --substrate si --out spheres_si_v3.npz \
        [--manifest DATA/spheres_si_v3/manifest.json] [--evaluation report.json] [--check]

``--check`` reads the files as GIMaP does (record, model version, parameter ranges, cells), runs the PyTorch network
and the numpy one on random inputs (all angles, and some left out) and fails when they differ by more than float32
rounding allows.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.gimap.features.prediction.domain.spray.family import FAMILY, VERSION  # noqa: E402
from src.gimap.features.prediction.domain.spray.network import predict  # noqa: E402
from src.gimap.features.prediction.infrastructure.networks import load_network  # noqa: E402
from tools.ml2d.families import ENERGY_KEV, SPHERES  # noqa: E402
from tools.ml2d.network import Network  # noqa: E402
from tools.ml2d.physics.grid import default_grid  # noqa: E402
from tools.ml2d.physics.optics import k0 as k0_of  # noqa: E402

ARCHITECTURE = {"widths": [32, 64, 128, 192], "depth": 2, "heads": 4, "attention_layers": 2, "n_meta": 3}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def network_of(state) -> Network:
    names = state["meta"]["parameters"]
    net = Network(len(names), n_meta=ARCHITECTURE["n_meta"], widths=tuple(ARCHITECTURE["widths"]),
                  depth=ARCHITECTURE["depth"], heads=ARCHITECTURE["heads"], attention_layers=ARCHITECTURE["attention_layers"])
    net.load_state_dict(state["net"])
    return net.eval()


def export(network: Path, substrate: str, out: Path, manifest: Path | None = None, evaluation: Path | None = None) -> dict:
    state = torch.load(network, map_location="cpu", weights_only=False)
    names = state["meta"]["parameters"]
    by_name = {p.name: p for p in SPHERES}
    grid = default_grid()
    config = {
        "family": FAMILY, "version": VERSION, "substrate": substrate, "energy_kev": ENERGY_KEV, "k0": k0_of(ENERGY_KEV),
        "angles": [float(a) for a in state["meta"]["angles"]],
        "parameters": [{"name": n, "low": by_name[n].low, "high": by_name[n].high, "log": bool(by_name[n].log)} for n in names],
        "architecture": ARCHITECTURE,
        "grid": {"kz_edges": [float(x) for x in grid.kz_edges], "qy_edges": [float(x) for x in grid.qy_edges]},
        "training": {"step": int(state["step"]), "validation_nll": float(state["validation"]),
                     "train_states": state["meta"].get("train_states"), "validation_states": state["meta"].get("validation_states")},
    }
    arrays = {f"w/{k}": v.detach().cpu().numpy().astype(np.float32) for k, v in state["net"].items()}
    arrays["mean_model"] = state["means"][0].numpy().astype(np.float32)
    arrays["mean_bare"] = state["means"][1].numpy().astype(np.float32)
    arrays["config"] = np.array(json.dumps(config))
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(buffer.getvalue())
    record = {"file": out.name, "sha256": _sha256(out), "source_checkpoint": str(network), "source_sha256": _sha256(network),
              "config": {k: v for k, v in config.items() if k != "grid"}}
    if manifest is not None:
        record["training_data_manifest"] = {"path": str(manifest), "sha256": _sha256(manifest)}
    if evaluation is not None:
        record["evaluation"] = json.loads(evaluation.read_text(encoding="utf-8"))
    out.with_suffix(".json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return record


def check(network: Path, released: Path, seed: int = 0) -> float:
    """Largest |numpy − PyTorch| over random inputs (mean and log σ), relative to their spread."""
    state = torch.load(network, map_location="cpu", weights_only=False)
    net = network_of(state)
    rel = load_network(released)
    gen = torch.Generator().manual_seed(seed)
    a = len(rel.config["angles"])
    h, w = rel.mean_model.shape[-2:]
    x = torch.randn(2, a, 3, h, w, generator=gen)
    x[:, :, 2] = (torch.rand(2, a, h, w, generator=gen) < 0.8).float()
    meta = torch.randn(2, a, 3, generator=gen)
    present = torch.tensor([[True] * a, [True, False] + [True] * (a - 2)])
    with torch.no_grad():
        mt, lt = net(x, meta, present)
    mn, ln = predict(rel, x.numpy(), meta.numpy(), present.numpy())
    worst = max(float(np.abs(mn - mt.numpy()).max()), float(np.abs(ln - lt.numpy()).max()))
    return worst / max(float(mt.abs().max()), 1.0)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--network", type=Path, required=True)
    parser.add_argument("--substrate", choices=("si", "cnf"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    record = export(args.network, args.substrate, args.out, args.manifest, args.evaluation)
    print(json.dumps({"file": str(args.out), "sha256": record["sha256"]}))
    if args.check:
        worst = check(args.network, args.out)
        print(json.dumps({"numpy vs torch (relative)": worst}))
        if worst > 1e-4:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
