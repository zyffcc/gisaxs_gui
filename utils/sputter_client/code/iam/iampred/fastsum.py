'The same forward model with faster sums (2026-11-30, results/iam/fast_cpu_20261130): numpy and scipy only.'

from __future__ import annotations

import contextlib
import functools
import importlib
import sys

import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.linalg import qr
from scipy.sparse import csc_matrix

DEGREE = 7
"""Degree of the spline in r."""
STEP = 0.35
"""Knot spacing times the largest q."""
PAD = 40
"""Knots beyond both ends (the end conditions fade by a factor 0.54 per knot)."""
TOL = 1e-9
"""Largest part of a normalised row of P outside the basis."""
DIRECT = 400_000
"""Bessel functions up to which a sum is done directly."""
PAIRS = 250_000
"""(size, depth) pairs per block; the weights of larger sums are computed again when the basis grows."""
CELLS = 4_000_000
"""Numbers in one block of spline-weighted sums (memory)."""
KEPT = 150_000_000
"""Bytes of results kept within one scope."""
SKETCH = 64
"""Random combinations used to find the missing directions."""
LARGEST = 110
"""Basis functions above which a basis is started again (only within a scope)."""
_OMEGA = np.random.default_rng(0).standard_normal((SKETCH, 4096)) / np.sqrt(SKETCH)
"""Fixed random combinations."""

MODULES = ("iam", "iam2", "iam4", "iam_fit2", "iam_fit4", "iam_fit_t", "underlayer", "tio2_dwba", "tio2_explore")
"""Modules whose own name `stack` is replaced."""

stats = dict(sums=0, reused=0, grown=0, coherent=0, coherent_reused=0, stacks=0, stacks_reused=0)
_state = dict(M=None, originals={}, runs=[], scope=None)
_tables: dict = {}
_stacks: dict = {}


def _weights(u):
    'The DEGREE + 1 cardinal B-splines at offset u (n,) in [0, 1) that are not zero there: (n, DEGREE + 1).'
    b = [np.ones_like(u)]
    for d in range(1, DEGREE + 1):
        new = [(1 - u) * b[0] / d]
        new += [((u + d - i) * b[i - 1] + (i + 1 - u) * b[i]) / d for i in range(1, d)]
        new.append(u * b[d - 1] / d)
        b = new
    return np.stack(b, axis=1)


class _Table:
    'Spline coefficients of s(r, q_k) in r on [0, r_max] (s is even in r).'

    def __init__(self, q, r_max):
        self.h = STEP / float(q.max())
        n = int(np.ceil(r_max / self.h)) + 2 * PAD + DEGREE + 2
        x = (np.arange(n) - PAD) * self.h
        self.x0 = x[0]
        self.c = make_interp_spline(x, _state["M"].sig_disk(np.abs(x), q), k=DEGREE).c
        self.ct = np.ascontiguousarray(self.c.T)

    def locate(self, r):
        'Index of the first coefficient and the weights of the radii r (n,).'
        s = (r - self.x0) / self.h
        i = np.floor(s)
        return i.astype(np.int64) - (DEGREE - 1) // 2, _weights(s - i)


def _table(q, r_max):
    'The table for radii up to r_max: r_max is rounded up to a power of 2 ** (1 / 4), so it follows from this input'
    top = 2.0 ** (np.ceil(4 * np.log2(max(float(r_max), 1.0))) / 4)
    key = (q.tobytes(), top)
    tb = _tables.pop(key, None)
    if tb is None:
        tb = _Table(q, top)
        while len(_tables) >= 8:
            _tables.pop(next(iter(_tables)))
    _tables[key] = tb
    return tb


def _factor(c, c0):
    'k with c = k c0 to rounding (both positive at the largest c0), or None.'
    if c.shape != c0.shape:
        return None
    i = int(np.argmax(c0))
    if not (c0[i] > 0 and c[i] > 0):
        return None
    k = c[i] / c0[i]
    return k if np.all(np.abs(c - k * c0) <= 1e-15 * np.abs(c)) else None


class Basis:
    'The sums over sizes and depths of one geometry (r, q, c, S) on an orthonormal real basis V of the depth'

    def __init__(self, r, q, c, S):
        self.r, self.q, self.c, self.S = r.copy(), q.copy(), c.copy(), None if S is None else S.copy()
        self.w = np.broadcast_to(c, (len(q), len(c))) if S is None else (c[:, None] * S).T
        self.direct = np.count_nonzero(r) * len(q) <= DIRECT
        self.pairs = self.weights = None
        self.clear()

    def clear(self):
        self.V = np.zeros((0, self.r.shape[1]))
        self.T = np.zeros((len(self.q), self.r.shape[0], 0))
        self.G = np.zeros((len(self.q), 0, 0))

    def nbytes(self):
        size = self.r.nbytes + self.V.nbytes + self.T.nbytes + self.G.nbytes + (0 if self.S is None else 2 * self.S.nbytes)
        if self.pairs is not None:
            size += sum(v.nbytes for v in self.pairs)
        if self.weights is not None:
            size += sum(v.nbytes for v in self.weights)
        return size

    def factor(self, r, q, c, S):
        'k with (r, q, c, S) = this geometry with c times k, or None.'
        if self.r.shape != r.shape or (self.S is None) != (S is None) or not np.array_equal(self.q, q):
            return None
        k = _factor(c, self.c)
        if k is None or (S is not None and not np.array_equal(self.S, S)) or not np.array_equal(self.r, r):
            return None
        return k

    def project(self, V):
        'sum_n V_mn s(r_jn, q): (Q, J, m).'
        r, q = self.r, self.q
        m, (nj, _), nq = V.shape[0], r.shape, len(q)
        out = np.zeros((nq, nj, m))
        if self.direct:
            act = np.any(r > 0, axis=0)
            sig, Va = _state["M"].sig_disk(r[:, act], q), V[:, act].T
            for k in range(nq):
                out[k] = sig[:, :, k] @ Va
            return out
        tb = _table(q, r.max())
        if self.pairs is None:
            self.pairs = np.nonzero(r > 0)
            if len(self.pairs[0]) <= PAIRS:
                self.weights = tb.locate(r[self.pairs])
        J, N = self.pairs
        Vt = np.ascontiguousarray(V.T)
        ng = int(np.ceil(r.max() / tb.h)) + 2 * DEGREE
        nb = int(np.clip(min(CELLS // (ng * m), PAIRS // max(r.shape[1], 1)), 1, 64))
        edge = np.searchsorted(J, np.arange(0, nj + nb, nb))
        for b, j0 in enumerate(range(0, nj, nb)):
            s = slice(edge[b], edge[b + 1])
            n, size = s.stop - s.start, min(nb, nj - j0)
            if n == 0:
                continue
            i0, w = tb.locate(r[J[s], N[s]]) if self.weights is None else (self.weights[0][s], self.weights[1][s])
            lo, hi = int(i0.min()), int(i0.max()) + DEGREE + 1
            row = ((i0 - lo) * size + (J[s] - j0))[:, None] + size * np.arange(DEGREE + 1)
            A = csc_matrix((w.ravel(), row.ravel(), np.arange(n + 1) * (DEGREE + 1)), shape=((hi - lo) * size, n))
            B = (A @ Vt[N[s]]).reshape(hi - lo, size * m)
            out[:, j0:j0 + size] = (tb.ct[:, lo:hi] @ B).reshape(nq, size, m)
        return out

    def grow(self, R):
        'Append orthonormal directions that hold the missing rows R (2 n_af, n).'
        Y = _OMEGA[:, :len(R)] @ R if len(R) > SKETCH else R
        for _ in range(2):
            Y = Y - (Y @ self.V.T) @ self.V
        Q, rr, _ = qr(Y.T, mode="economic", pivoting=True, check_finite=False)
        n = max(int(np.count_nonzero(np.abs(np.diag(rr)) > 0.1 * TOL)), 1)
        new = Q[:, :n].T
        new = new - (new @ self.V.T) @ self.V
        new = np.ascontiguousarray(np.linalg.qr(new.T)[0].T)
        T = self.project(new)
        wT = T * self.w[:, :, None]
        a, e = len(self.V), len(self.V) + len(new)
        G = np.empty((len(self.q), e, e))
        G[:, :a, :a] = self.G
        G[:, a:, a:] = np.matmul(T.transpose(0, 2, 1), wT)
        if a:
            G[:, :a, a:] = np.matmul(self.T.transpose(0, 2, 1), wT)
            G[:, a:, :a] = G[:, :a, a:].transpose(0, 2, 1)
        self.G, self.T, self.V = G, np.concatenate([self.T, T], axis=2), np.concatenate([self.V, new])

    def intensity(self, P):
        'sum_j c_j S_jq |sum_n P_an s(r_jn, q)|^2, or None when the basis cannot hold the rows of P.'
        size = np.sqrt(np.sum(P.real ** 2 + P.imag ** 2, axis=1))
        if not (np.isfinite(size).all() and np.all(size > 1e-150)):
            return None
        Ur, Ui = P.real / size[:, None], P.imag / size[:, None]
        if len(self.V) > LARGEST:
            self.clear()
        for _ in range(8):
            Cr, Ci = Ur @ self.V.T, Ui @ self.V.T
            Rr, Ri = Ur - Cr @ self.V, Ui - Ci @ self.V
            if np.max(np.sum(Rr ** 2 + Ri ** 2, axis=1)) <= TOL ** 2:
                m = len(self.V)
                W = (Cr[:, :, None] * Cr[:, None, :] + Ci[:, :, None] * Ci[:, None, :]).reshape(len(size), m * m)
                return (W @ self.G.reshape(len(self.q), m * m).T) * (size ** 2)[:, None]
            stats["grown"] += 1
            self.grow(np.concatenate([Rr, Ri]))
        return None


def _keep(items, item, size):
    'Put item first and drop the oldest ones beyond KEPT bytes.'
    items.insert(0, item)
    total = 0
    for i, it in enumerate(items):
        total += size(it)
        if i and total > KEPT:
            del items[i:]
            break


def incoherent_sum(P, r, q, c, S=None, chunk=48):
    'iam.incoherent_sum (see the module text).'
    old = _state["originals"]["incoherent_sum"]
    q, c, r, P = np.asarray(q, float), np.asarray(c, float), np.asarray(r, float), np.asarray(P)
    if P.shape[1] < 2 or not np.isfinite(r).all() or not (r > 0).any() or not np.isfinite(c).all() or (
            S is not None and not np.isfinite(S).all()):
        return old(P, r, q, c, S, chunk)
    if S is not None:
        S = np.broadcast_to(np.asarray(S, float), (len(c), len(q)))
    stats["sums"] += 1
    kept = None if _state["scope"] is None else _state["scope"]["sums"]
    basis, k = None, None
    for i, b in enumerate(kept or ()):
        k = b.factor(r, q, c, S)
        if k is not None:
            basis = kept.pop(i)
            stats["reused"] += 1
            break
    if basis is None:
        basis, k = Basis(r, q, c, S), 1.0
    out = basis.intensity(P)
    if kept is not None:
        _keep(kept, basis, Basis.nbytes)
    return old(P, r, q, c, S, chunk) if out is None else k * out


def coherent_sig(r, q, c):
    'iam.coherent_sig (see the module text).'
    old = _state["originals"]["coherent_sig"]
    q, c, r = np.asarray(q, float), np.asarray(c, float), np.asarray(r, float)
    if np.count_nonzero(r) * len(q) <= DIRECT or not np.isfinite(r).all() or not np.isfinite(c).all():
        return old(r, q, c)
    stats["coherent"] += 1
    kept = None if _state["scope"] is None else _state["scope"]["coherent"]
    for i, (r0, q0, c0, out) in enumerate(kept or ()):
        if r0.shape == r.shape and np.array_equal(q0, q):
            k = _factor(c, c0)
            if k is not None and np.array_equal(r0, r):
                stats["coherent_reused"] += 1
                kept.insert(0, kept.pop(i))
                return k * out
    tb = _table(q, r.max())
    J, Z = np.nonzero(r > 0)
    nz, ng = r.shape[1], len(tb.c)
    B = np.zeros(nz * ng)
    for a in range(0, len(J), PAIRS):
        j, z = J[a:a + PAIRS], Z[a:a + PAIRS]
        i0, w = tb.locate(r[j, z])
        B += np.bincount(((z * ng + i0)[:, None] + np.arange(DEGREE + 1)).ravel(), (w * c[j][:, None]).ravel(), nz * ng)
    out = B.reshape(nz, ng) @ tb.c
    if kept is not None:
        _keep(kept, (r.copy(), q.copy(), c.copy(), out), lambda it: it[0].nbytes + it[3].nbytes)
    return out.copy()


def stack(alpha_deg, layers, d_sub, k=None):
    'iam.stack (see the module text); kzs, A and B are read-only arrays (layer, angle).'
    k = _state["M"].K0 if k is None else k
    a = np.atleast_1d(np.asarray(alpha_deg, float))
    ts = [0.0] + [float(t) for _, t in layers] + [0.0]
    d = np.array([0j] + [d for d, _ in layers] + [d_sub], complex)
    t = np.array(ts)
    key = (a.tobytes(), d.tobytes(), t.tobytes(), float(k))
    stats["stacks"] += 1
    got = _stacks.pop(key, None)
    if got is None:
        s = np.sin(np.radians(a))
        v = np.sqrt((s * s)[None] - 2 * d[:, None] + 0j)
        kzs = k * np.where(v.imag < 0, -v, v)
        half = np.exp(1j * kzs * t[:, None])
        back = half * half
        r = (kzs[:-1] - kzs[1:]) / (kzs[:-1] + kzs[1:])
        X, xb = np.zeros_like(kzs), np.empty_like(r)
        for j in range(len(d) - 2, -1, -1):
            xb[j] = (r[j] + X[j + 1]) / (1 + r[j] * X[j + 1])
            X[j] = xb[j] * back[j]
        A = np.ones_like(kzs)
        A[1:] = np.cumprod(half[:-1] * (1 + xb) / (1 + X[1:]), axis=0)
        got = (kzs, A, A * X)
        for v in got:
            v.flags.writeable = False
        while len(_stacks) >= 16:
            _stacks.pop(next(iter(_stacks)))
    else:
        stats["stacks_reused"] += 1
    _stacks[key] = got
    return (*got, ts)


@contextlib.contextmanager
def scope():
    'Reuse geometries from here on, starting with nothing kept (see the module text). No effect when not installed.'
    before = _state["scope"]
    _state["scope"] = dict(sums=[], coherent=[])
    try:
        yield
    finally:
        _state["scope"] = before


def _scoped(run):
    @functools.wraps(run)
    def wrapped(*args, **kwargs):
        with scope():
            return run(*args, **kwargs)
    return wrapped


def installed():
    return bool(_state["originals"])


def install(fitter="iam_fit4"):
    'Use the fast sums in this process (after adapter.activate: the model modules read their settings on import).'
    fit = importlib.import_module(fitter)
    if not installed():
        M = _state["M"] = importlib.import_module("iam")
        _state["originals"].update(incoherent_sum=M.incoherent_sum, coherent_sig=M.coherent_sig, stack=M.stack)
        M.incoherent_sum, M.coherent_sig = incoherent_sum, coherent_sig
    for name in MODULES:
        m = sys.modules.get(name)
        if m is not None and getattr(m, "stack", None) is _state["originals"]["stack"]:
            m.stack = stack
    if "run" in vars(fit.Fit) and all(cls is not fit.Fit for cls, _ in _state["runs"]):
        _state["runs"].append((fit.Fit, fit.Fit.run))
        fit.Fit.run = _scoped(fit.Fit.run)


def uninstall():
    'The original functions again.'
    if not installed():
        return
    M, old = _state["M"], _state["originals"]
    M.incoherent_sum, M.coherent_sig = old["incoherent_sum"], old["coherent_sig"]
    for name in MODULES:
        m = sys.modules.get(name)
        if m is not None and getattr(m, "stack", None) is stack:
            m.stack = old["stack"]
    for cls, run in _state["runs"]:
        cls.run = run
    _state.update(originals={}, runs=[], scope=None)
    _tables.clear()
    _stacks.clear()


__all__ = ["install", "installed", "uninstall", "scope", "stats", "TOL"]
