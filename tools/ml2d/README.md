# The 2D network for in situ spray GISAXS at ALS 7.3.3

A network that reads whole GISAXS frames of a spray deposition (Au spheres on Si or on a cellulose nanofibril film,
10 keV, incidence 0.1°, 0.25°, 0.4°, 0.6°) together with the bare frame taken before the first pulse, and proposes the
state of the deposit with an uncertainty; the forward model then refines it. Everything is derived in
[DERIVATION.md](DERIVATION.md), which also lists what is implemented and how each part was checked. It replaces the
earlier 2D network (Photon Science 2026), whose geometry, energy, substrate and objects were those of one P03 setup.
Only training and simulation need PyTorch; GIMaP imports nothing from here (the released network runs in
`src/gimap/features/prediction`, 2D Prediction).

## Files

| File | What it does |
|---|---|
| `physics/optics.py` | δ, β of Au, Ag, Si, SiO₂, cellulose and water at any energy 4–30 keV |
| `physics/stack.py` | Parratt fields of a layer stack, batched, differentiable |
| `physics/shapes.py` | sphere and lying-cylinder form factors for complex q (J₁ of complex argument) |
| `physics/dwba.py`, `physics/ensembles.py` | four-channel DWBA of a particle at any height; size and orientation averages, the long-wire limit, paracrystal, hard discs, fractal clusters, depth nodes |
| `physics/bare.py` | a simulated bare frame (CNF film, roughness, beam path) until measured 7.3.3 bare frames exist |
| `physics/grid.py` | the energy- and distance-free cell grid (k_{z,f} × q_y, both halves) |
| `families.py` | parameters and bounds of family "spheres"; the model image loop by loop (the reference) |
| `render.py` | the same image vectorised and differentiable (shards, refinement, Fisher) |
| `fisher.py` | Cramér–Rao bounds per parameter and incidence angle |
| `simulate.py` | shards of noise-free images at the four angles (`maxwell/simulate.sbatch` on GPUs) |
| `network.py` | convolutional stem per frame, attention across the angles, diagonal Gaussian |
| `train.py` | noise, detector coverage (whole pixels per cell at the drawn distance) and angles drawn per batch; Gaussian likelihood; best checkpoint (`maxwell/train.sbatch`) |
| `evaluate.py` | interval coverage and errors on an independent test set |
| `refine.py` | the forward-model fit of a network proposal (Poisson deviance with a 5 % model-error floor) and its errors |
| `release.py` | a trained network for GIMaP: `best.pt` → one `.npz` (weights, mean patterns, configuration) and a JSON record with its SHA-256; `--check` reads it as GIMaP does and compares it with PyTorch. Install it in GIMaP with 2D Prediction ▸ Options ▸ Install a Network… |
| `checks/` | the comparison with BornAgain 24 |

## Commands

```bash
python tools/ml2d/checks/bornagain_cases.py --out refs          # environment with BornAgain
python tools/ml2d/checks/compare.py --refs refs --figure cmp.png  # environment with PyTorch
python tools/ml2d/fisher.py --out fisher.json
python tools/ml2d/simulate.py --substrate cnf --count 60000 --seed 101 --out DATA/spheres_cnf --device cuda
python tools/ml2d/simulate.py --substrate cnf --count 2000 --seed 909 --out DATA/test_spheres_cnf --device cuda
python tools/ml2d/train.py --data DATA/spheres_cnf --out NET/spheres_cnf_v1 --steps 120000 --device cuda
python tools/ml2d/evaluate.py --network NET/spheres_cnf_v1/best.pt --data DATA/test_spheres_cnf --out report.json
python tools/ml2d/release.py --network NET/spheres_cnf_v1/best.pt --substrate cnf --out spheres_cnf_v1.npz --manifest DATA/spheres_cnf/manifest.json --evaluation report.json --check
```

On Maxwell the same with `maxwell/simulate.sbatch` (array of GPU tasks) and `maxwell/train.sbatch`. The seeds fix
every shard.
