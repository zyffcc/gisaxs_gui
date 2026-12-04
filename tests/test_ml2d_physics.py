"""The forward model of tools/ml2d (the 2D network for spray GISAXS at 7.3.3; tools/ml2d/DERIVATION.md): layer fields
against Fresnel and Airy, the complex Bessel and sphere functions against SciPy, the vectorised renderer against its
loop-by-loop reference, its gradients against finite differences. Needs PyTorch (not part of GIMaP's runtime: skipped
without it, like the other training tools). The comparison with BornAgain is ``tools/ml2d/checks``."""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tools.ml2d.families import SPHERES, render_spheres  # noqa: E402
from tools.ml2d.physics.grid import default_grid  # noqa: E402
from tools.ml2d.physics.optics import decrement, k0, mix  # noqa: E402
from tools.ml2d.physics.shapes import j1_ratio, sphere_shape  # noqa: E402
from tools.ml2d.physics.stack import kz, parratt  # noqa: E402
from tools.ml2d.render import bare_points, image  # noqa: E402
from tools.ml2d.simulate import SI_FIXED, draw_bare  # noqa: E402


def test_the_fields_of_one_interface_and_of_a_film_are_fresnels_and_airys() -> None:
    k = k0(10.0)
    si, film = decrement("Si", 10.0), mix({"cellulose": 0.7}, 10.0)
    a = torch.linspace(0.01, 1.0, 200, dtype=torch.float64) * math.pi / 180
    d = torch.tensor([0.0, si.delta], dtype=torch.float64)
    b = torch.tensor([0.0, si.beta], dtype=torch.float64)
    one = parratt(k, a, d, b, torch.tensor([0.0, 0.0]))
    kk = kz(k, a, d, b)
    assert torch.allclose(one.r, (kk[:, 0] - kk[:, 1]) / (kk[:, 0] + kk[:, 1]), atol=1e-13)
    d3 = torch.tensor([0.0, film.delta, si.delta], dtype=torch.float64)
    b3 = torch.tensor([0.0, film.beta, si.beta], dtype=torch.float64)
    two = parratt(k, a, d3, b3, torch.tensor([0.0, 200.0, 0.0]))
    kk = two.k
    r01 = (kk[:, 0] - kk[:, 1]) / (kk[:, 0] + kk[:, 1])
    r12 = (kk[:, 1] - kk[:, 2]) / (kk[:, 1] + kk[:, 2])
    phase = torch.exp(2j * kk[:, 1] * 200.0)
    assert torch.allclose(two.r, (r01 + r12 * phase) / (1 + r01 * r12 * phase), atol=1e-13)


def test_the_bessel_and_sphere_functions_of_complex_arguments_are_scipys() -> None:
    special = pytest.importorskip("scipy.special")
    rng = np.random.default_rng(1)
    x = rng.uniform(0.01, 200, 3000) + 1j * rng.uniform(-0.5, 0.5, 3000)
    ref = 2 * special.jv(1, x) / x
    assert np.max(np.abs(j1_ratio(torch.tensor(x)).numpy() - ref) / np.maximum(np.abs(ref), 1e-3)) < 2e-5
    ref = 3 * (np.sin(x) - x * np.cos(x)) / x ** 3
    assert np.max(np.abs(sphere_shape(torch.tensor(x)).numpy() - ref) / np.maximum(np.abs(ref), 1e-6)) < 1e-10


@pytest.mark.parametrize("substrate", ["cnf", "si"])
def test_the_vectorised_image_is_the_loop_references(substrate) -> None:
    grid = default_grid()
    rng = np.random.default_rng(5)
    for water in (0.1, 3.0, 40.0):  # dry, a few nm, the small particles inside the film
        p = {par.name: par.from_unit(float(rng.uniform())) for par in SPHERES}
        p["water_film"] = water
        if substrate == "si":
            p.update(SI_FIXED)
        amp = draw_bare(rng, substrate, 1e-9)
        alpha = float(rng.choice([0.1, 0.25, 0.4, 0.6]))
        ref = render_spheres(p, grid, alpha, substrate, amp)
        model, deposit, g, bare = image(p, grid, alpha, substrate, bare_points(amp, grid, alpha, substrate),
                                        (amp["cnf_solid0"], amp["cnf_thickness0"]))
        for ours, theirs in ((model, ref["model"]), (deposit, ref["deposit"]), (g, ref["g"]), (bare, ref["bare"])):
            assert torch.max((ours - theirs).abs() / theirs.abs()) < 1e-12


def test_the_images_gradients_are_its_finite_differences() -> None:
    grid = default_grid()
    rng = np.random.default_rng(9)
    p0 = {par.name: par.from_unit(float(rng.uniform(0.2, 0.8))) for par in SPHERES}
    p0["water_film"] = 5.0
    amp = draw_bare(rng, "cnf", 1e-9)
    bp = bare_points(amp, grid, 0.25, "cnf")
    state = (amp["cnf_solid0"], amp["cnf_thickness0"])
    pt = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True) for k, v in p0.items()}
    weights = torch.tensor(rng.uniform(size=grid.shape))
    (image(pt, grid, 0.25, "cnf", bp, state)[0] * weights).sum().backward()
    for name in ("R_small", "surface", "depth", "cnf_thickness", "water_film"):
        h = 1e-5 * abs(p0[name])
        values = []
        for v in (p0[name] + h, p0[name] - h):
            q = dict(p0, **{name: v})
            values.append(float((image(q, grid, 0.25, "cnf", bp, state)[0] * weights).sum()))
        fd = (values[0] - values[1]) / (2 * h)
        assert abs(float(pt[name].grad) - fd) < 1e-5 * abs(fd), name


def test_the_numpy_network_gimap_runs_is_the_trained_pytorch_network() -> None:
    """The numpy network GIMaP runs (no PyTorch) against ``network.Network`` with random weights: a small
    architecture, frames left out in one sample, the mean and log σ to float32 rounding."""
    from src.gimap.features.prediction.domain.spray import network as released_network
    from tools.ml2d.network import Network

    torch.manual_seed(0)
    arch = {"widths": [16, 16, 32, 32], "depth": 1, "heads": 4, "attention_layers": 1, "n_meta": 3}
    net = Network(5, widths=tuple(arch["widths"]), depth=1, heads=4, attention_layers=1).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.normal_(0.0, 0.1)
    released = released_network.Network({k: v.numpy().astype(np.float32) for k, v in net.state_dict().items()},
                                        np.zeros((3, 21, 40), np.float32), np.zeros((3, 21, 40), np.float32),
                                        {"architecture": arch})
    x = torch.randn(2, 3, 3, 21, 40)
    x[:, :, 2] = (torch.rand(2, 3, 21, 40) < 0.8).float()
    meta = torch.randn(2, 3, 3)
    present = torch.tensor([[True, True, True], [True, False, True]])
    with torch.no_grad():
        mean, log_sigma = net(x, meta, present)
    m, ls = released_network.predict(released, x.numpy(), meta.numpy(), present.numpy())
    assert np.allclose(m, mean.numpy(), atol=2e-5) and np.allclose(ls, log_sigma.numpy(), atol=2e-5)


def test_gimap_prepares_a_measured_frame_as_training_prepares_a_simulated_one() -> None:
    """The same counts, bare counts and pixels per cell give the same network input in training
    (``train.inputs_of``) and in GIMaP (``prepare``): the cells narrower than a pixel, which hold one pixel or none,
    included."""
    from src.gimap.features.prediction.domain.spray import network as released_network
    from src.gimap.features.prediction.domain.spray.grid import default_grid as gimap_grid, ideal_pixels
    from tools.ml2d.train import inputs_of

    grid = default_grid()
    rng = np.random.default_rng(5)
    k = k0(10.0)
    angles = [0.1, 0.25, 0.4, 0.6]
    shape = grid.shape
    mean_model = rng.normal(0, 0.3, (4, *shape)).astype(np.float32)
    mean_bare = rng.normal(0, 0.3, (4, *shape)).astype(np.float32)
    released = released_network.Network({}, mean_model, mean_bare, {"k0": k, "angles": angles})
    ideal = ideal_pixels(gimap_grid(), k, 172e-6 / 3.5)
    pixels = np.floor(ideal) + (rng.random(shape) < ideal - np.floor(ideal))
    pixels[:, :40] = 0                                                       # a part of the grid not seen
    share = pixels / ideal
    y = rng.poisson(5.0 * pixels[None], (4, *shape)).astype(float)
    yb = rng.poisson(50.0 * pixels[None], (4, *shape)).astype(float)
    t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)  # noqa: E731
    expected, meta = inputs_of(t(y)[None], t(yb)[None], t(pixels)[None], t(share)[None], t(mean_model), t(mean_bare), k, t(angles))
    frames = [released_network.NetworkFrame(i, y[i], pixels, yb[i], pixels, share) for i in range(4)]
    got, got_meta, present = released_network.prepare(released, frames)
    assert present.all()
    expected, meta = expected[0], meta[0]
    assert np.allclose(got, expected.numpy(), atol=2e-5) and np.allclose(got_meta, meta.numpy(), atol=2e-6)
    assert (pixels[:, 40:] > 0).mean() < 0.999 and share[pixels > 0].max() > 2.0     # some cells hold no pixel, some a whole one


def test_the_3d_aggregate_candidate_is_the_family_without_vertical_correlation() -> None:
    """Candidate "s3dc" (render.py; not in the family or its shards): at w = 0 the image is family "spheres" to
    rounding; at w = 1 it stays positive."""
    from tools.ml2d.render import render
    from tools.ml2d.simulate import REFERENCE

    grid = default_grid()
    k = k0(10.0)
    af, qx, qy = grid.points(k, 0.4, 1)
    p = dict(REFERENCE, **SI_FIXED, bare_factor=1.0, beam_share=0.0, cluster_share=0.5, fractal_df=2.0, fractal_xi=200.0,
             water_film=0.1, smear_deg=0.01)
    bare = torch.ones_like(af)
    family = render(p, af, qx, qy, 0.4, "si", bare)[1]
    flat = render(dict(p, s3dc=0.0), af, qx, qy, 0.4, "si", bare)[1]
    full = render(dict(p, s3dc=1.0), af, qx, qy, 0.4, "si", bare)[1]
    assert float((flat / family - 1).abs().max()) < 1e-10
    assert float(full.min()) > 0
