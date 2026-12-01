"""Reference values of the model for ``tests/test_spray_model.py``, which needs no PyTorch.

GIMaP fits with a numpy version of the training tools' model (``src/gimap/features/prediction/domain/spray``). This
script renders made-up states with ``render.py`` (PyTorch) and writes some rows and columns of their deposit and
field ratio, with the optical constants used, to ``tests/data/spray_model_reference.json``. Run it again only when
the physics of ``render.py`` changes.

    python tools/ml2d/checks/model_reference.py --out tests/data/spray_model_reference.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.ml2d.families import SPHERES  # noqa: E402
from tools.ml2d.physics.grid import default_grid  # noqa: E402
from tools.ml2d.physics.optics import decrement, k0  # noqa: E402
from tools.ml2d.render import render  # noqa: E402
from tools.ml2d.simulate import SI_FIXED, family_parameters  # noqa: E402

ENERGY_KEV = 10.0
ANGLES = (0.1, 0.25, 0.4, 0.6)
ROWS = (12, 25, 31, 38, 45, 60, 75, 90)
COLUMNS = (2, 20, 50, 80, 110, 125)
MATERIALS = ("Au", "Si", "SiO2", "cellulose", "water")


def states() -> list[tuple[str, dict]]:
    generator = np.random.default_rng(20261130)
    out = []
    for substrate in ("si", "cnf"):
        for water in (0.1, None, None):  # a dry one, one with the particles at the water's surface, a wet one
            values = {p.name: p.from_unit(float(u)) for p, u in zip(SPHERES, generator.uniform(0.1, 0.9, len(SPHERES)))}
            if water is not None:
                values["water_film"] = water
            elif len(out) % 3 == 1:
                values["water_film"] = 2.0 * values["R_small"] + 0.4
            if substrate == "si":
                values.update(SI_FIXED)
            out.append((substrate, values))
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    grid = default_grid()
    half = grid.shape[1] // 2
    columns = [half + c for c in COLUMNS]  # the positive side
    cases = []
    for number, (substrate, values) in enumerate(states()):
        for alpha in ANGLES:
            af, qx, qy = grid.points(k0(ENERGY_KEV), alpha, 1)
            with torch.no_grad():
                _model, deposit, ratio = render(values, af, qx, qy, alpha, substrate, torch.ones_like(af),
                                                energy=ENERGY_KEV)
            deposit, ratio = deposit[..., 0, 0].numpy(), ratio[..., 0, 0].numpy()
            cases.append({"state": number, "substrate": substrate, "alpha_deg": alpha, "values": values,
                          "deposit": deposit[np.ix_(ROWS, columns)].tolist(), "field_ratio": ratio[list(ROWS), 0].tolist()})
    constants = {name: [decrement(name, ENERGY_KEV).delta, decrement(name, ENERGY_KEV).beta] for name in MATERIALS}
    boxes = {s: [[p.name, p.low, p.high, p.log] for p in family_parameters(s)] for s in ("si", "cnf")}
    record = {"note": "Made-up states rendered by tools/ml2d/render.py (tools/ml2d/checks/model_reference.py).",
              "energy_kev": ENERGY_KEV, "k0": k0(ENERGY_KEV), "constants": constants, "boxes": boxes,
              "kz_edges": grid.kz_edges.tolist(), "qy_edges": grid.qy_edges.tolist(),
              "rows": list(ROWS), "columns": list(COLUMNS), "cases": cases}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(record) + "\n").encode("utf-8"))
    print(args.out, args.out.stat().st_size, "bytes,", len(cases), "cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
