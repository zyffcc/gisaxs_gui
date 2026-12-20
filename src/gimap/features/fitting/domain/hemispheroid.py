"""Hemispheroids standing on the substrate: islands of base radius R and height H = a R (a = 1: a hemisphere).

The amplitude of one island, normalised to 1 at q = 0, with its base on the substrate at z = 0 and the phase
convention of the paths (``cut_model.geometry.Geometry.sphere_terms``, ``vertical_cut.VerticalCut.paths``):

    A(q, Q) = (1/V) ∫₀ᴴ e^{−iQz} π ρ(z)² · 2 J₁(q ρ(z)) / (q ρ(z)) dz,   ρ(z) = R √(1 − (z/H)²),   V = 2π a R³ / 3
            = 3 ∫₀¹ e^{−i y u} (1 − u²) J₁(x s) / (x s) du,                x = q R, y = Q H, s = √(1 − u²)

* Re A = f(√(x² + y²)) exactly, f(w) = 3 (sin w − w cos w)/w³: the island and its mirror image below z = 0 make a
  spheroid, whose amplitude is real. Im A is taken by Gauss–Legendre in u; J₁(t)/t is a function of t² = x²(1 − u²),
  so the integrand is entire in u and the rule converges exponentially (``node_count``).
* At Q = 0, A = f(qR) for every a: in the effective interface a hemispheroid scatters like a sphere of the same
  radius, and its height cannot be told.
* A(q, −Q) = conj A(q, Q).

The aspect a is the same for every size (H ∝ R, V ∝ R³), so sizes are averaged as a sphere's (V² ∝ R⁶):

    P̂ = Σ_j n_j R_j⁶ |Σ_m c_m A(q R_j, Q_m a R_j)|² / Σ_j n_j R_j⁶
    C = |Σ_j n_j R_j³ Σ_m c_m A(q R_j, Q_m a R_j)|² / Σ_j n_j R_j⁶

over the paths (c_m, Q_m) of the geometry. Complex products are written out in real arithmetic.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional

import numpy as np
from scipy.special import j1

from .cut_model import sizes
from .cut_model.shapes import sphere_amplitude

POWER = 6
"""V² ∝ R⁶ at a fixed aspect: the weight that turns number weights into intensity weights."""
NODES_BASE, NODES_PER_UNIT = 24, 0.6
"""Gauss–Legendre nodes in u: NODES_BASE + ceil(NODES_PER_UNIT (x + |y|)) for the largest x and |y| of an
evaluation; the imaginary part is then within 10⁻⁹ of the envelope 3/(1 + x² + y²) of |A|."""
MAX_NODES = 2048
CHUNK = 2_000_000
"""Elements of the largest temporary (radii × points × nodes in u) evaluated at once."""
SMALL = 1e-3
BESSEL_BOUND = 0.83
"""≥ sup √t |J₁(t)| = 0.8250 (at t ≈ 2.17): |J₁(t)/t| ≤ min(1/2, 0.83 t^(−3/2))."""
SECOND_BOUND, SECOND_PEAK = 0.87, 0.487
"""≥ sup √t |J₂(t)| = 0.8684 (at t ≈ 3.31) and ≥ sup |J₂| = 0.4865: |J₂(t)| ≤ min(0.487, 0.87 t^(−1/2)), a bound
that does not rise with t."""
BOUND_NODES = 48
TAIL = 1e-7
"""The radii left out at large q (``_kept``) change P̂ and C by less than this fraction of P̂ at every point."""


def node_count(x_max: float, y_max: float) -> int:
    """Nodes of the rule in u for arguments up to ``x_max`` (q R) and ``y_max`` (|Q| H)."""
    need = NODES_BASE + math.ceil(NODES_PER_UNIT * (abs(float(x_max)) + abs(float(y_max))))
    return int(min(need, MAX_NODES))


@lru_cache(maxsize=32)
def _rule(nodes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(u, 3 w (1 − u²), s = √(1 − u²)) of the Gauss–Legendre rule on [0, 1]."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    u = 0.5 * (x + 1.0)
    weight = 1.5 * w * (1.0 - u * u)
    for array in (u, weight):
        array.setflags(write=False)
    s = np.sqrt(1.0 - u * u)
    s.setflags(write=False)
    return u, weight, s


def bessel_ratio(t) -> np.ndarray:
    """J₁(t)/t (1/2 at 0); the series below 10⁻³ avoids 0/0."""
    t = np.asarray(t, float)
    out = np.empty_like(t)
    small = t < SMALL
    big = ~small
    out[big] = j1(t[big]) / t[big]
    t2 = t[small] ** 2
    out[small] = 0.5 - t2 / 16.0 + t2 * t2 / 384.0
    return out


def amplitude(x, y, nodes: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
    """(Re A, Im A) at x = q R and y = Q H (broadcast together); ``nodes`` overrides ``node_count``."""
    x, y = np.broadcast_arrays(np.abs(np.asarray(x, float)), np.asarray(y, float))
    flat_x, flat_y = x.reshape(-1), y.reshape(-1)
    real = sphere_amplitude(np.hypot(flat_x, flat_y)).reshape(x.shape)
    if not x.size:
        return real, np.zeros_like(real)
    u, weight, s = _rule(nodes or node_count(np.max(x), np.max(np.abs(y))))
    imag = np.empty(flat_x.size)
    step = max(1, CHUNK // u.size)
    for start in range(0, flat_x.size, step):
        part = slice(start, start + step)
        ratio = bessel_ratio(flat_x[part, None] * s[None, :])
        imag[part] = -(np.sin(flat_y[part, None] * u[None, :]) * ratio) @ weight
    return real, imag.reshape(x.shape)


def amplitude_bound(x, y) -> np.ndarray:
    """An upper bound of |A(x, y)| that costs no Bessel function. |Re A| = |f(w)| ≤ min(1, 3/w² + 3/w³). For Im A,
    with g(u) = (1 − u²) J₁(x s)/(x s), Im A = −3 ∫₀¹ sin(y u) g du and, by parts (g(1) = 0,
    g′ = −2u J₁(xs)/(xs) + u J₂(xs)), Im A = −(3/y) [g(0) + ∫₀¹ cos(y u) g′ du]; so
    |Im A| ≤ min(3 ∫ min(1, |y| u) |g| du, (3/|y|) (|g(0)| + ∫ |g′| du)), with |J₁(t)/t| and |J₂(t)| replaced by
    their bounds and the integrals taken on a fixed rule and doubled (the bounds have kinks the rule does not follow).
    It does not rise with x at a fixed y. The powers are taken on x as given (in a vertical cut, one x per radius)
    before x and y are broadcast together."""
    x, y = np.abs(np.asarray(x, float)), np.abs(np.asarray(y, float))
    u, weight, s = _rule(BOUND_NODES)
    plain = weight / (3.0 * (1.0 - u * u))  # the Gauss–Legendre weights on [0, 1]
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        w = np.hypot(x, y)
        real = np.minimum(1.0, 3.0 / w**2 + 3.0 / w**3)
        t = x[..., None] * s
        first = np.minimum(0.5, BESSEL_BOUND * t ** -1.5)
        second = np.minimum(SECOND_PEAK, SECOND_BOUND * t ** -0.5)
        near = 2.0 * np.sum(np.minimum(1.0, y[..., None] * u) * (first * weight), axis=-1)
        edge = np.minimum(0.5, BESSEL_BOUND * x ** -1.5)
        slope = 2.0 * np.sum(u * (2.0 * first + second) * plain, axis=-1)
        parts = np.where(y > 0, 3.0 * (edge + slope) / y, np.inf)
    return real + np.minimum(near, parts)


def _paths_bound(x, heights, coefficients, waves) -> np.ndarray:
    """Σ_m |c_m| · ``amplitude_bound``(x, Q_m H), the bound taken once for each pair of paths ±Q (``x`` and
    ``heights`` (radii,) or (radii, 1); each c, Q a number or one value per point)."""
    weights = {}
    for c, z in zip(coefficients, waves):
        size = np.abs(np.asarray(z, float))
        key = size.tobytes()
        total, _size = weights.get(key, (0.0, size))
        weights[key] = (total + np.abs(c), size)
    return sum(np.asarray(total)[None, ...] * amplitude_bound(x, heights * size[None, ...])
               for total, size in weights.values())


def _kept(radii, weights, bound, amplitude_of, coherent: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rows, Re, Im) of the radii a block of points needs; ``bound`` (radii × points, or radii × 1 for every point)
    bounds |Σ_m c_m A| of each radius; ``amplitude_of(rows)`` gives (Re, Im) of the summed paths on ``rows``. At large
    q R the largest radii add almost nothing to P̂ (|A|² falls off), yet they need the longest rules in u. They are
    left out while the bound of what they add to P̂ (and, with ``coherent``, to C) stays below ``TAIL`` times P̂ of
    the rows kept, at every point. Each round takes all the radii that bound says are needed, so it ends in a few."""
    order = np.argsort(radii, kind="stable")
    bound = np.asarray(bound, float)[order]
    v = weights[order] * radii[order] ** (POWER // 2)
    v2 = weights[order] * radii[order] ** POWER
    norm = float(np.sum(v2))
    zero = np.zeros((1, bound.shape[1]))
    tail_p = np.vstack([np.cumsum((v2[:, None] * bound * bound)[::-1], axis=0)[::-1], zero]) / norm
    tail_c = np.vstack([np.cumsum((v[:, None] * bound)[::-1], axis=0)[::-1], zero])
    if not coherent:
        tail_c[:] = 0.0
    count = max(1, int(np.argmax(np.all(tail_p <= TAIL * tail_p[0], axis=1))))
    re, im = amplitude_of(order[:count])
    while count < order.size:
        form, _c = _sums(radii[order[:count]], weights[order[:count]], re, im, False, norm)
        # |Σ v A| over the first k radii is at most the part computed plus the bound of radii count … k − 1.
        reach = np.hypot(v[:count] @ re, v[:count] @ im) + tail_c[count] - tail_c[count:]
        error = tail_p[count:] + (2.0 * reach * tail_c[count:] + tail_c[count:] ** 2) / norm
        fine = np.all(error <= TAIL * form, axis=1)  # row i: keeping count + i radii
        if fine[0]:
            break
        more = count + int(np.argmax(fine)) if fine.any() else order.size
        extra_re, extra_im = amplitude_of(order[count:more])
        re, im = np.vstack([re, extra_re]), np.vstack([im, extra_im])
        count = more
    return order[:count], re, im


def _radii(law: str, radius: float, spread: float, q_top: float) -> tuple[np.ndarray, np.ndarray]:
    """The rule in R up to ``q_top``: one panel per period π/q_top over the span (``sizes``, without rounding the
    count up to a power of 2, which only groups the rows of a batch)."""
    periods = q_top * float(sizes.extent(law, radius, spread, POWER)[0]) / math.pi
    panels = int(np.clip(math.ceil(sizes.PANELS_PER_PERIOD * periods), sizes.MIN_PANELS, sizes.MAX_PANELS))
    radii, weights = sizes.nodes(law, radius, spread, power=POWER, panels=panels)
    return radii[0], weights[0]


def _check(radius: float, aspect: float) -> None:
    if not (radius > 0 and aspect > 0):
        raise ValueError("A hemispheroid needs a radius R > 0 and a height/radius a > 0")


def _sums(radii, weights, re, im, coherent: bool, norm: Optional[float] = None):
    """(P̂ block, C block or None) from the summed amplitude (radii × points, real and imaginary parts); ``norm``:
    Σ n R⁶ of the whole rule when only some of its radii are given."""
    v2 = weights * radii ** POWER
    norm = float(v2.sum()) if norm is None else norm
    form = (v2 @ (re * re + im * im)) / norm
    if not coherent:
        return form, None
    v = weights * radii ** (POWER // 2)
    a, b = v @ re, v @ im
    return form, (a * a + b * b) / norm


def _path_amplitudes(x, heights, terms, nodes: int):
    """(Re, Im) of Σ_m c_m A(x, Q_m H) for radius rows: ``x`` (rows, points), ``heights`` (rows,), on ``nodes`` in u."""
    re = np.zeros(x.shape)
    im = np.zeros(x.shape)
    ratio = None
    if any(z != 0.0 for _c, z in terms):
        u, weight, s = _rule(nodes)
        ratio = bessel_ratio(x[:, :, None] * s[None, None, :])
    done = {}  # A(q, −Q) = A(q, Q)*: the four DWBA paths are two pairs
    for c, z in terms:
        if abs(z) not in done:
            y = abs(z) * heights
            path_re = sphere_amplitude(np.hypot(x, y[:, None]).reshape(-1)).reshape(x.shape)
            if z == 0.0:
                path_im = np.zeros(x.shape)
            else:
                path_im = -np.einsum("jik,jk->ji", ratio, np.sin(y[:, None] * u[None, :]) * weight[None, :])
            done[abs(z)] = (path_re, path_im)
        path_re, path_im = done[abs(z)]
        if z < 0.0:
            path_im = -path_im
        re += c.real * path_re - c.imag * path_im
        im += c.real * path_im + c.imag * path_re
    return re, im


GROUP = 1.5
"""Radius rows whose rules in u differ by less than this factor are evaluated together."""
BLOCK = 48
"""Points that share one rule in R (sorted by q or |Q|, so that the rule follows the local q)."""


SMOOTH = 6.0
"""q σ from which a size average has no oscillation left (damped by e^(−2(qσ)²)), σ = R_I rel/(1 + rel) the
absolute width of the radii weighted by intensity, taken towards their lower end."""
ANCHORS_PER_DECADE = 32
CHECK_EVERY = 4
SMOOTH_TOLERANCE = 1e-5
SMOOTH_LAWS = ("lognormal_median", "schulz", "lognormal")
"""Laws whose tails are smooth; a Gaussian cut at R ± 4σ rings at large q, and is cheap anyway."""


def smooth_from(law: str, radius: float, spread: float) -> float:
    """The q from which P̂ and C are interpolated between exact points (``horizontal_averages``); inf: nowhere."""
    if law not in SMOOTH_LAWS or not spread > 0:
        return math.inf
    mean, rel = sizes.size_report(law, radius, spread, POWER)["intensity"]
    sigma = mean * rel / (1.0 + rel)
    return SMOOTH / sigma if sigma > 0 else math.inf


def horizontal_averages(q, terms, law: str, radius: float, spread: float, aspect: float,
                        coherent: bool) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """(P̂, C or None) of a horizontal cut, each (1, len(q)); ``terms``: the (coefficient, Q) of each path
    (``Geometry.sphere_terms``), the same at every point.

    Beyond ``smooth_from`` the curve has no oscillation left: there P̂ is taken at ``ANCHORS_PER_DECADE`` points
    per decade and interpolated (cubic splines against ln q, of ln P̂ and of C), checked at the middle of the first
    two intervals, where the curve still changes most, and of every ``CHECK_EVERY``-th; if any check misses by more
    than ``SMOOTH_TOLERANCE`` of P̂, every point is computed."""
    _check(radius, aspect)
    q = np.abs(np.asarray(q, float))
    terms = tuple((complex(c), float(z)) for c, z in terms)
    start = smooth_from(law, radius, spread)
    far = q >= start
    top = float(q.max()) if q.size else 0.0
    if not far.any() or not top > 1.05 * start:
        return _horizontal_exact(q, terms, law, radius, spread, aspect, coherent)
    count = max(8, math.ceil(ANCHORS_PER_DECADE * math.log10(top / start)) + 1)
    if far.sum() < 2 * count:
        return _horizontal_exact(q, terms, law, radius, spread, aspect, coherent)
    anchors = np.geomspace(start, top, count)
    middles = np.sqrt(anchors[:-1] * anchors[1:])
    checks = middles[sorted({0, 1, *range(CHECK_EVERY // 2, middles.size, CHECK_EVERY)})]
    near = ~far
    points = np.concatenate([q[near], anchors, checks])
    form, coh = _horizontal_exact(points, terms, law, radius, spread, aspect, coherent)
    form, coh = form[0], (None if coh is None else coh[0])
    n_near, n_anchor = int(near.sum()), anchors.size
    at_anchor = slice(n_near, n_near + n_anchor)
    at_check = slice(n_near + n_anchor, None)
    if np.all(form[at_anchor] > 0) and np.all(form[at_check] > 0):
        from scipy.interpolate import CubicSpline

        spline = CubicSpline(np.log(anchors), np.log(form[at_anchor]))
        guess = np.exp(spline(np.log(checks)))
        miss = np.abs(guess - form[at_check]) / form[at_check]
        coherent_spline = CubicSpline(np.log(anchors), coh[at_anchor]) if coherent else None
        if coherent:
            miss = np.maximum(miss, np.abs(coherent_spline(np.log(checks)) - coh[at_check]) / form[at_check])
        if np.all(miss <= SMOOTH_TOLERANCE):
            out = np.empty(q.size)
            out[near] = form[:n_near]
            out[far] = np.exp(spline(np.log(q[far])))
            out_c = None
            if coherent:
                out_c = np.empty(q.size)
                out_c[near] = coh[:n_near]
                out_c[far] = coherent_spline(np.log(q[far]))
            return out[None, :], (None if out_c is None else out_c[None, :])
    return _horizontal_exact(q, terms, law, radius, spread, aspect, coherent)


def _horizontal_exact(q, terms, law: str, radius: float, spread: float, aspect: float,
                      coherent: bool) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """``horizontal_averages`` at every point. The points are taken in blocks of increasing q, each with the rule in
    R its largest q needs (``_radii``); within a block the radii are grouped by the rule in u they need
    (``node_count``), so that small radii and small q are not evaluated on the rule of the largest, and the largest
    radii are left out where they add nothing (``_kept``)."""
    q_z = max((abs(z) for _c, z in terms), default=0.0)
    order = np.argsort(q, kind="stable")
    form = np.empty(q.size)
    coh = np.empty(q.size) if coherent else None
    for start in range(0, q.size, BLOCK):
        index = order[start:start + BLOCK]
        part = q[index]
        q_top = float(part.max())
        radii, weights = _radii(law, radius, spread, math.hypot(q_top, aspect * q_z))
        heights = aspect * radii

        def amplitude_of(subset, part=part, radii=radii, heights=heights, q_top=q_top):
            need = np.array([node_count(q_top * radii[j], q_z * heights[j]) for j in subset], dtype=int)
            re = np.empty((subset.size, part.size))
            im = np.empty_like(re)
            left = np.ones(subset.size, bool)
            while left.any():
                group = np.flatnonzero(left & (need <= GROUP * need[left].min()))
                left[group] = False
                nodes = int(need[group].max())
                step = max(1, CHUNK // (part.size * nodes))
                for first in range(0, group.size, step):
                    rows = group[first:first + step]
                    x = part[None, :] * radii[subset[rows], None]
                    re[rows], im[rows] = _path_amplitudes(x, heights[subset[rows]], terms, nodes)
            return re, im

        bound = _paths_bound(float(part.min()) * radii, heights, [c for c, _z in terms], [z for _c, z in terms])
        rows, re, im = _kept(radii, weights, bound.reshape(-1, 1), amplitude_of, coherent)
        norm = float(np.sum(weights * radii ** POWER))
        form[index], block = _sums(radii[rows], weights[rows], re, im, coherent, norm)
        if coherent:
            coh[index] = block
    return form[None, :], (None if coh is None else coh[None, :])


def vertical_averages(q_parallel: float, coefficients, wave, law: str, radius: float, spread: float, aspect: float,
                      coherent: bool) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """(P̂, C or None) at every point of a vertical cut: the paths' coefficients (4, N) and Q (4, N) at the cut's
    single in-plane q (``vertical_cut.VerticalCut.paths``). As ``_horizontal_exact``, in blocks of points of
    increasing |Q| with their own rules; J₁(t)/t at t = q R s does not change along the cut, one row per radius."""
    _check(radius, aspect)
    coefficients = np.asarray(coefficients, complex)
    wave = np.asarray(wave, float)
    q_parallel = abs(float(q_parallel))
    points = wave.shape[1] if wave.ndim == 2 else 0
    reach = np.max(np.abs(wave), axis=0) if points else np.zeros(0)
    order = np.argsort(reach, kind="stable")
    form = np.empty(points)
    coh = np.empty(points) if coherent else None
    for start in range(0, points, BLOCK):
        index = order[start:start + BLOCK]
        c_block, z_block = coefficients[:, index], wave[:, index]
        q_z = float(reach[index].max())
        radii, weights = _radii(law, radius, spread, math.hypot(q_parallel, aspect * q_z))
        heights = aspect * radii
        x = q_parallel * radii

        def amplitude_of(subset, x=x, heights=heights, q_z=q_z, c_block=c_block, z_block=z_block):
            need = np.array([node_count(x[j], q_z * heights[j]) for j in subset], dtype=int)
            re = np.empty((subset.size, z_block.shape[1]))
            im = np.empty_like(re)
            left = np.ones(subset.size, bool)
            while left.any():
                group = np.flatnonzero(left & (need <= GROUP * need[left].min()))
                left[group] = False
                nodes = int(need[group].max())
                u, weight, s = _rule(nodes)
                step = max(1, CHUNK // (z_block.shape[1] * nodes))
                for first in range(0, group.size, step):
                    rows = subset[group[first:first + step]]
                    kernel = bessel_ratio(x[rows, None] * s[None, :]) * weight[None, :]
                    block_re = np.zeros((rows.size, z_block.shape[1]))
                    block_im = np.zeros_like(block_re)
                    done = {}  # A(q, −Q) = A(q, Q)*: the paths come in pairs ±Q
                    for c, z in zip(c_block, z_block):
                        size = np.abs(z)
                        key = size.tobytes()
                        if key not in done:
                            y = heights[rows, None] * size[None, :]
                            path_re = sphere_amplitude(np.hypot(x[rows, None], y).reshape(-1)).reshape(y.shape)
                            path_im = -np.einsum("jik,jk->ji", np.sin(y[:, :, None] * u[None, None, :]), kernel)
                            done[key] = (path_re, path_im)
                        path_re, path_im = done[key]
                        path_im = path_im * np.sign(z)[None, :]
                        block_re += c.real[None, :] * path_re - c.imag[None, :] * path_im
                        block_im += c.real[None, :] * path_im + c.imag[None, :] * path_re
                    re[group[first:first + step]], im[group[first:first + step]] = block_re, block_im
            return re, im

        bound = _paths_bound(x[:, None], heights[:, None], c_block, z_block)
        rows, re, im = _kept(radii, weights, bound, amplitude_of, coherent)
        norm = float(np.sum(weights * radii ** POWER))
        form[index], block = _sums(radii[rows], weights[rows], re, im, coherent, norm)
        if coherent:
            coh[index] = block
    return form, coh


__all__ = ["amplitude", "amplitude_bound", "bessel_ratio", "horizontal_averages", "node_count", "smooth_from",
           "vertical_averages"]
