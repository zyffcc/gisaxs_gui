"""Lying cylinders: radius R and length L, the axis in the plane of the substrate at a random azimuth, resting on it.

The amplitude of one cylinder, normalised to 1 at q = 0, its axis at height R and the phase convention of the paths
(``cut_model.geometry.Geometry.sphere_terms``, ``vertical_cut.VerticalCut.paths``):

    A(q, Q; θ) = sinc(a L) · Λ(R √(q² cos² θ + Q²)) · e^{−iQR},   a = q sin θ / 2,   Λ(t) = 2 J₁(t)/t

q the in-plane momentum transfer, θ the angle between q and the normal to the axis in the plane (θ = 0: the axis
across q). The paths of one cylinder interfere; then the cylinders are averaged over θ, uniform on [0, π/2] (the other
quadrants repeat it), over the radii by ``law`` and over the lengths, independently (V ∝ R² L). The lengths follow a
Gaussian by number of mean L and standard deviation s = (σL/L)·L, folded at 0 (a share below 0.3 % for σL/L ≤ 0.36,
2.3 % at 0.5). With V² ∝ L² the averages over the lengths are closed:

    ⟨L² sinc²(aL)⟩ / ⟨L²⟩ = [2 sin²(aL) − cos(2aL) (e^{−2a²s²} − 1)] / (2a² (L² + s²))         =: S₂(a)
    ⟨L sinc(aL)⟩ / √⟨L²⟩  = e^{−a²s²/2} sin(aL) / (a √(L² + s²))                                =: S₁(a)

(for s = 0, sinc² and sinc). S₂ holds for the folded Gaussian (L² sinc²(aL) is even in L); S₁ is that of the Gaussian
before folding and differs from the folded one's by less than twice the share below 0. S₁ enters only the coherent
term of the decoupling approximation. With a_j(q, θ) = Σ_m c_m Λ(R_j √(q² cos² θ + Q_m²)) e^{−iQ_m R_j}:

    P̂ = Σ_j n_j R_j⁴ ⟨S₂ |a_j|²⟩_θ / Σ_j n_j R_j⁴
    C = |Σ_j n_j R_j² ⟨S₁ a_j⟩_θ|² / Σ_j n_j R_j⁴

The rule in θ (``theta_rule``): composite Gauss–Legendre panels of ``PANEL`` nodes, one on [0, θ_c], θ_c = 6/(qL),
where the main lobe of the sinc lies, then one per two side lobes of the sinc or four oscillations of the
cross-section, up to where a s reaches ``DAMPED`` (beyond it the average over the lengths no longer oscillates, and
the panels double in width).
In a horizontal cut the paths' Q are the same at every point, so the size averages of a_j depend on q and θ only
through u = q cos θ: they are taken once on a grid in u and interpolated (``_cross_sections``).

* At Q = 0 (the effective interface) both R and L shape the curve: the rods scatter as q⁻¹ between q ≈ 2π/L and
  q ≈ 1/R; a curve whose lowest q is above about 2π/L does not show L.
* With every rod of one length (σL/L = 0) the curve near the minima of Λ is set by the side lobes of the sinc and
  changes strongly with L; a spread of lengths smooths it as in real samples.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional

import numpy as np
from scipy.special import j1

from . import smooth_tail
from .cut_model import sizes

POWER = 4
"""V² ∝ R⁴ at a fixed length: the weight that turns number weights into intensity weights."""
PANEL = 16
"""Gauss–Legendre nodes of each panel of the rule in θ."""
LOBE_WIDTH = 6.0
"""θ_c = LOBE_WIDTH / (qL): the main lobe of the sinc lies on [0, θ_c] (its first zero at qL sin θ / 2 = π)."""
PER_PANEL = 2.0
"""Side lobes of the sinc per panel (8 nodes each)."""
WAVES_PER_PANEL = 4.0
"""Oscillations of the cross-section in u = q cos θ per panel (``waves_of``)."""
WAVE_SHARE = 1e-2
"""``waves_of``: the rule in θ follows the cross-section of the radius above which this share of Σ n R⁴ lies."""
DAMPED = 8.0
"""Beyond a s = DAMPED the average over the lengths has no oscillation left: e^{−2a²s²} < 10⁻⁵⁵ in S₂ (which is
then 1/(2a²(L² + s²))) and e^{−a²s²/2} < 10⁻¹³ in S₁."""
SMALL = 1e-3
BLOCK = 48
"""Points that share one rule in R and θ (sorted by q, so that the rules follow the local q)."""
CHUNK = 4_000_000
"""Elements of the largest temporary (radii × points × nodes in θ, or radii × grid in u) evaluated at once."""
GRID = 0.04
"""Grid in u per oscillation of the cross-section: spacing GRID/(2 R_max) (``grid_step``)."""
TAIL = 1e-7
"""The radii left out of the table at large u (``_table``) change P̂ and C by less than this fraction of P̂."""
FIRST_BLOCK = 4.0
"""The first block of the table ends at u = FIRST_BLOCK / R_max; each further block is twice as wide."""
FALL = 16.0
"""How far H is assumed to fall across the next block when choosing the radii to try first (checked after)."""


def _check(radius: float, length: float, length_spread: float) -> None:
    if not (radius > 0 and length > 0 and length_spread >= 0):
        raise ValueError("A lying cylinder needs a radius R > 0, a length L > 0 and σL/L ≥ 0")


def disc_ratio(t) -> np.ndarray:
    """Λ(t) = 2 J₁(t)/t (1 at 0); the series below 10⁻³ avoids 0/0."""
    t = np.abs(np.asarray(t, float))
    out = np.empty_like(t)
    small = t < SMALL
    out[~small] = 2.0 * j1(t[~small]) / t[~small]
    t2 = t[small] ** 2
    out[small] = 1.0 - t2 / 8.0 + t2 * t2 / 192.0
    return out


def disc_bound(t) -> np.ndarray:
    """A bound of |Λ(t)| without Bessel functions: min(1, 1.66 t^−3/2) (√t |J₁(t)| ≤ 0.825)."""
    t = np.asarray(t, float)
    with np.errstate(divide="ignore"):
        return np.minimum(1.0, 1.66 * np.where(t > 0, t, 0.0) ** -1.5)


def sinc(t) -> np.ndarray:
    """sin t / t (1 at 0)."""
    return np.sinc(np.asarray(t, float) / math.pi)


def axial_factors(a, length: float, length_spread: float) -> tuple[np.ndarray, np.ndarray]:
    """(S₂, S₁) at a = q sin θ / 2: the averages over the lengths of the axial factor squared and of the axial factor
    (S₂ = 1 and S₁ = L/√(L² + s²) at a = 0); below a √(L² + s²) = 10⁻³ S₂ is its series."""
    a = np.abs(np.asarray(a, float))
    s = length_spread * length
    if s == 0.0:
        one = sinc(a * length)
        return one * one, one
    width = length * length + s * s
    x = a * length
    with np.errstate(divide="ignore", invalid="ignore"):
        numerator = 2.0 * np.sin(x) ** 2 - np.cos(2.0 * x) * np.expm1(-2.0 * (a * s) ** 2)
        second = numerator / (2.0 * a * a * width)
    series = 1.0 - (a * a) * (length ** 4 / 3.0 + 2.0 * length ** 2 * s * s + s ** 4) / width
    second = np.where(a * math.sqrt(width) < SMALL, series, second)
    first = np.exp(-0.5 * (a * s) ** 2) * sinc(x) * (length / math.sqrt(width))
    return second, first


@lru_cache(maxsize=1)
def _panel() -> tuple[np.ndarray, np.ndarray]:
    return np.polynomial.legendre.leggauss(PANEL)


def _panels(segments) -> tuple[np.ndarray, np.ndarray]:
    """(θ, w) of ``count`` equal Gauss–Legendre panels on each (start, end, count), the weights summing to 1 over
    [0, π/2]."""
    x, w = _panel()
    thetas, weights = [], []
    for start, end, count in segments:
        if end > start:
            edges = np.linspace(start, end, count + 1)
            half = 0.5 * np.diff(edges)[:, None]
            thetas.append((edges[:-1, None] + half + half * x[None, :]).ravel())
            weights.append((half * w[None, :]).ravel())
    return np.concatenate(thetas), np.concatenate(weights) / (0.5 * math.pi)


def theta_rule(q_low: float, q_top: float, length: float, length_spread: float = 0.0,
               waves=lambda u: 0.0) -> tuple[np.ndarray, np.ndarray]:
    """The rule in θ for points from ``q_low`` to ``q_top``: one panel on [0, θ_c], θ_c = ``LOBE_WIDTH``/(q_top L);
    up to θ_d, where a s reaches ``DAMPED`` at ``q_low`` (π/2 for rods of one length), one panel per ``PER_PANEL``
    side lobes of the sinc ((q_top L / 2π) per unit of sin θ) or ``WAVES_PER_PANEL`` oscillations of the
    cross-section, whichever needs more; beyond θ_d only the latter, on panels that double in width. ``waves(u)``:
    the oscillations of the cross-section from 0 to u = q cos θ (``waves_of``). Panels of a fixed rule: long rods
    (q L in the thousands) need many panels, never a large eigenproblem."""
    half = 0.5 * math.pi
    lobes = q_top * length / (2.0 * math.pi)

    def panels(start: float, end: float, side_lobes: float, least: int = 1) -> tuple:
        wiggles = waves(q_top * math.cos(start)) - waves(q_top * math.cos(end))
        return start, end, max(least, math.ceil(max(side_lobes / PER_PANEL, wiggles / WAVES_PER_PANEL)))

    cut = LOBE_WIDTH / (q_top * length) if q_top * length > 0 else half
    if cut >= half:
        return _panels([panels(0.0, half, 0.0, 2)])
    spread = length_spread * length
    damp = half
    if spread > 0 and q_low > 0 and 2.0 * DAMPED < q_low * spread:
        damp = max(cut, math.asin(2.0 * DAMPED / (q_low * spread)))
    segments = [panels(0.0, cut, 0.0), panels(cut, damp, lobes * (math.sin(damp) - math.sin(cut)), 2)]
    while damp < half:  # 1/a² falls steeply after θ_d: panels that double in width
        end = min(2.0 * damp, half)
        segments.append(panels(damp, end, 0.0))
        damp = end
    return _panels(segments)


def amplitude(q, wave, radius: float, length: float, theta) -> tuple[np.ndarray, np.ndarray]:
    """(Re A, Im A) of one cylinder at in-plane q, Q = ``wave`` and the angle ``theta`` (broadcast together)."""
    q, wave, theta = np.broadcast_arrays(np.asarray(q, float), np.asarray(wave, float), np.asarray(theta, float))
    base = sinc(0.5 * q * length * np.sin(theta)) * disc_ratio(radius * np.hypot(q * np.cos(theta), wave))
    return base * np.cos(wave * radius), -base * np.sin(wave * radius)


def _radii(law: str, radius: float, spread: float, q_top: float) -> tuple[np.ndarray, np.ndarray]:
    """The rule in R up to ``q_top`` (one panel per period π/q_top over the span, as ``hemispheroid._radii``)."""
    periods = q_top * float(sizes.extent(law, radius, spread, POWER)[0]) / math.pi
    panels = int(np.clip(math.ceil(sizes.PANELS_PER_PERIOD * periods), sizes.MIN_PANELS, sizes.MAX_PANELS))
    radii, weights = sizes.nodes(law, radius, spread, power=POWER, panels=panels)
    return radii[0], weights[0]


def _path(r, wave_size, base, c, z):
    """(Re, Im) of c Λ e^{−iQR} for radii ``r``, broadcast with ``base`` = Λ at |Q| = ``wave_size``, ``c`` and the
    signed Q ``z``; in real arithmetic (``cut_model.exact_complex``: repeatable to the last digit)."""
    phase = wave_size * r
    cos, sin = np.cos(phase), np.sin(phase) * np.sign(z)
    return base * (np.real(c) * cos + np.imag(c) * sin), base * (np.imag(c) * cos - np.real(c) * sin)


def _cross_sections(u, terms, radii, weights, coherent: bool):
    """(H, (Re M, Im M) or None) on the grid ``u`` of q cos θ: H(u) = Σ_j n_j R_j⁴ |a_j(u)|²,
    M(u) = Σ_j n_j R_j² a_j(u), a_j(u) = Σ_m c_m Λ(R_j √(u² + Q_m²)) e^{−iQ_m R_j}: the size averages of the
    cross-section on the paths."""
    v2 = weights * radii ** POWER
    v = weights * radii ** (POWER // 2)
    form = np.zeros(u.size)
    mean_re, mean_im = np.zeros(u.size), np.zeros(u.size)
    rows = max(1, CHUNK // max(1, u.size))
    for first in range(0, radii.size, rows):
        r = radii[first:first + rows]
        total_re = np.zeros((r.size, u.size))
        total_im = np.zeros_like(total_re)
        done = {}  # Λ depends on |Q|: the four DWBA paths are two pairs
        for c, z in terms:
            if abs(z) not in done:
                done[abs(z)] = disc_ratio(r[:, None] * np.hypot(u[None, :], z))
            re, im = _path(r[:, None], abs(z), done[abs(z)], c, z)
            total_re += re
            total_im += im
        form += v2[first:first + rows] @ (total_re * total_re + total_im * total_im)
        if coherent:
            mean_re += v[first:first + rows] @ total_re
            mean_im += v[first:first + rows] @ total_im
    return form, ((mean_re, mean_im) if coherent else None)


def grid_step(radii) -> float:
    """Spacing of the grid in u: ``GRID`` / (2 R_max), R_max the largest radius of the rule (|a|² oscillates with a
    period of about π/R in u)."""
    return GRID / (2.0 * float(np.max(radii)))


def _table(top: float, terms, radii, weights, coherent: bool):
    """(u, H, (Re M, Im M) or None) of ``_cross_sections`` on [0, top], in blocks of u: [0, ``FIRST_BLOCK``/R_max],
    then each twice as wide. In a block from u_a on, |a_j(u)| ≤ Σ_m |c_m| ``disc_bound``(R_j u_a), so the largest
    radii, which add almost nothing at large u yet need the finest grid, are left out while what they could add stays
    below ``TAIL``/2 of H at every point of the block and, for M, below ``TAIL``/3 of √(H / Σ n). As |M|² ≤ H Σ n and
    S₁² ≤ S₂, P̂ and C then change by less than ``TAIL`` × P̂. The spacing of each block is that of its largest radius
    kept (``grid_step``). The radii tried first in a block are those the bound allows if H falls by at most ``FALL``
    from the end of the block before; more are added when the check asks for them."""
    order = np.argsort(radii, kind="stable")
    radii, weights = radii[order], weights[order]
    largest = float(radii[-1])
    reach = sum(abs(c) for c, _z in terms)
    total = float(np.sum(weights))
    edges = [0.0]
    edge = FIRST_BLOCK / largest
    while edge < 0.99 * top:  # no sliver of a block at the end
        edges.append(edge)
        edge *= 2.0
    edges.append(top)
    grids, forms, means_re, means_im = [], [], [], []
    expected = math.inf  # H at the end of the block before
    for k in range(len(edges) - 1):
        start, end, last = edges[k], edges[k + 1], k == len(edges) - 2
        bound = reach * disc_bound(radii * start)
        tail_p = np.append(np.cumsum((weights * radii ** POWER * bound * bound)[::-1])[::-1], 0.0)
        tail_c = np.append(np.cumsum((weights * radii ** (POWER // 2) * bound)[::-1])[::-1], 0.0)
        guess = tail_p <= 0.5 * TAIL * expected / FALL
        if coherent:
            guess &= tail_c <= (TAIL / 3.0) * math.sqrt(expected / FALL / total)
        count = max(1, int(np.argmax(guess))) if guess.any() else radii.size
        while True:
            count_points = max(4, math.ceil((end - start) / grid_step(radii[:count])))
            u = np.linspace(start, end, count_points + 1)
            u = u if last else u[:-1]
            form, mean = _cross_sections(u, terms, radii[:count], weights[:count], coherent)
            lowest = float(form.min())
            fine = tail_p[count:] <= 0.5 * TAIL * lowest
            if coherent:
                fine &= tail_c[count:] <= (TAIL / 3.0) * math.sqrt(max(lowest, 0.0) / total)
            if fine[0] or count == radii.size:
                break
            count = count + int(np.argmax(fine)) if fine.any() else radii.size
        expected = float(form[-1])
        grids.append(u)
        forms.append(form)
        if coherent:
            means_re.append(mean[0])
            means_im.append(mean[1])
    u = np.concatenate(grids)
    mean = (np.concatenate(means_re), np.concatenate(means_im)) if coherent else None
    return u, np.concatenate(forms), mean


def waves_of(radii, weights):
    """W(u) = u R_w / π: the oscillations of the cross-section from 0 to u (period π/R in u) for ``theta_rule``, R_w
    the radius above which only ``WAVE_SHARE`` of Σ n R⁴ lies (larger radii oscillate faster, with less weight)."""
    v2 = np.asarray(weights, float) * np.asarray(radii, float) ** POWER
    order = np.argsort(radii, kind="stable")
    above = np.cumsum(v2[order][::-1])[::-1]  # the weight at and above each radius
    if not (above.size and above[0] > 0):
        return lambda u: 0.0
    largest = float(np.asarray(radii)[order][above > WAVE_SHARE * above[0]][-1])
    return lambda u: u * largest / math.pi


def horizontal_averages(q, terms, law: str, radius: float, spread: float, length: float, length_spread: float,
                        coherent: bool) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """(P̂, C or None) of a horizontal cut, each (1, len(q)); ``terms``: the (coefficient, Q) of each path
    (``Geometry.sphere_terms``), the same at every point; ``length_spread``: σL/L. Beyond
    ``smooth_tail.smooth_from`` the curve is interpolated between exact points."""
    _check(radius, length, length_spread)
    q = np.abs(np.asarray(q, float))
    terms = tuple((complex(c), float(z)) for c, z in terms)
    start = smooth_tail.smooth_from(law, radius, spread, POWER)
    return smooth_tail.averages(q, start, lambda points: _horizontal_exact(
        points, terms, law, radius, spread, length, length_spread, coherent))


def _horizontal_exact(q, terms, law: str, radius: float, spread: float, length: float, length_spread: float,
                      coherent: bool):
    """``horizontal_averages`` at every point: H and M on a grid in u (``_cross_sections``, cubic splines), then the
    average over θ of S₂ H(q cos θ) (and of S₁ M) at each point, in blocks of increasing q with the rule in θ of the
    block's largest q L."""
    from scipy.interpolate import CubicSpline

    q_z = max((abs(z) for _c, z in terms), default=0.0)
    top = float(q.max()) if q.size else 0.0
    radii, weights = _radii(law, radius, spread, math.hypot(top, q_z))
    norm = float(np.sum(weights * radii ** POWER))
    if top > 0:
        u, table, mean = _table(top, terms, radii, weights, coherent)
    else:
        u = np.zeros(1)
        table, mean = _cross_sections(u, terms, radii, weights, coherent)
    waves = waves_of(radii, weights)
    if u.size < 4:  # every point at q = 0
        second, first = axial_factors(0.0, length, length_spread)
        form = np.full(q.size, float(second) * table[0] / norm)
        coh = None
        if mean is not None:
            coh = np.full(q.size, float(first) ** 2 * (mean[0][0] ** 2 + mean[1][0] ** 2) / norm)
        return form[None, :], (None if coh is None else coh[None, :])
    spline = CubicSpline(u, table)
    splines = (CubicSpline(u, mean[0]), CubicSpline(u, mean[1])) if coherent else None
    order = np.argsort(q, kind="stable")
    form = np.empty(q.size)
    coh = np.empty(q.size) if coherent else None
    for start in range(0, q.size, BLOCK):
        index = order[start:start + BLOCK]
        part = q[index]
        theta, w = theta_rule(float(part.min()), float(part.max()), length, length_spread, waves)
        second, first = axial_factors(0.5 * part[:, None] * np.sin(theta)[None, :], length, length_spread)
        across = part[:, None] * np.cos(theta)[None, :]
        form[index] = (second * spline(across)) @ w / norm
        if coherent:
            re = (first * splines[0](across)) @ w
            im = (first * splines[1](across)) @ w
            coh[index] = (re * re + im * im) / norm
    return form[None, :], (None if coh is None else coh[None, :])


def vertical_averages(q_parallel: float, coefficients, wave, law: str, radius: float, spread: float, length: float,
                      length_spread: float, coherent: bool) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """(P̂, C or None) at every point of a vertical cut: the paths' coefficients (4, N) and Q (4, N) at the cut's
    single in-plane q (``vertical_cut.VerticalCut.paths``), in blocks of points of increasing |Q|; the rule in θ and
    the axial factors are those of q_∥ L, the same at every point."""
    _check(radius, length, length_spread)
    coefficients = np.asarray(coefficients, complex)
    wave = np.asarray(wave, float)
    q_parallel = abs(float(q_parallel))
    points = wave.shape[1] if wave.ndim == 2 else 0
    reach = np.max(np.abs(wave), axis=0) if points else np.zeros(0)
    order = np.argsort(reach, kind="stable")
    form = np.empty(points)
    coh = np.empty(points) if coherent else None
    waves = waves_of(*_radii(law, radius, spread, math.hypot(q_parallel, float(reach.max()) if points else 0.0)))
    theta, w = theta_rule(q_parallel, q_parallel, length, length_spread, waves)
    second, first = axial_factors(0.5 * q_parallel * np.sin(theta), length, length_spread)
    across = q_parallel * np.cos(theta)  # one value per node in θ
    for start in range(0, points, BLOCK):
        index = order[start:start + BLOCK]
        radii, weights = _radii(law, radius, spread, math.hypot(q_parallel, float(reach[index].max())))
        v2 = weights * radii ** POWER
        c_block, z_block = coefficients[:, index], wave[:, index]
        block = np.zeros(index.size)
        mean_re, mean_im = np.zeros(index.size), np.zeros(index.size)
        rows = max(1, CHUNK // max(1, index.size * theta.size))
        for top in range(0, radii.size, rows):
            r = radii[top:top + rows, None, None]
            total_re = np.zeros((r.shape[0], index.size, theta.size))
            total_im = np.zeros_like(total_re)
            done = {}
            for c, z in zip(c_block, z_block):
                size = np.abs(z)
                key = size.tobytes()
                if key not in done:
                    done[key] = disc_ratio(r * np.hypot(across[None, None, :], size[None, :, None]))
                re, im = _path(r, size[None, :, None], done[key], c[None, :, None], z[None, :, None])
                total_re += re
                total_im += im
            block += v2[top:top + rows] @ ((total_re * total_re + total_im * total_im) @ (second * w))
            if coherent:
                v = (weights * radii ** (POWER // 2))[top:top + rows]
                mean_re += v @ (total_re @ (first * w))
                mean_im += v @ (total_im @ (first * w))
        form[index] = block / float(v2.sum())
        if coherent:
            coh[index] = (mean_re * mean_re + mean_im * mean_im) / float(v2.sum())
    return form, coh


__all__ = ["amplitude", "axial_factors", "disc_bound", "disc_ratio", "horizontal_averages", "sinc", "theta_rule",
           "vertical_averages"]
