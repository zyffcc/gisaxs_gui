'Process pools per environment group: the IAM modules freeze IAM_* at import, so every group of scans with the same'

from __future__ import annotations

import multiprocessing as mp
import os
from pathlib import Path

from . import registry as REG

HERE = Path(__file__).resolve().parent


def site_env(cfg, data=None, shadow=None, work=None):
    "Machine paths: explicit arguments, else the current environment, else the family's 'data_local' (relative to"
    env = {}
    if data:
        env["IAM_DATA"] = str(Path(data).resolve())
    else:
        d = os.environ.get("IAM_DATA") or cfg.get("data_local")
        if d:
            p = Path(d)
            env["IAM_DATA"] = str(p if p.is_absolute() else (HERE.parent / p).resolve())
    s = shadow or os.environ.get("IAM_SHADOW_DIR")
    if s:
        env["IAM_SHADOW_DIR"] = str(Path(s).resolve())
    w = work or os.environ.get("IAM_WORK")
    if w:
        env["IAM_WORK"] = str(Path(w).resolve())
    for k in ("IAM_GIMAP", "IAM_RAW", "IAM_DIST", "TZ"):
        if os.environ.get(k):
            env[k] = os.environ[k]
    return env


_INIT_ERROR = None
"""Why this worker could not be set up (None: it was): said by the first task it gets."""


def _init(env):
    'Pool initializer. A failure is kept for the tasks (2026-11-19): an initializer that raises makes the pool start'
    global _INIT_ERROR
    try:
        from . import adapter
        adapter.activate(env)
        _speed_switches()
    except BaseException as e:
        _INIT_ERROR = f"{type(e).__name__}: {e}"


def _speed_switches():
    'Switches of a worker, off unless set (results/iam/fastsum_refine_20261203). Not IAM_* names: activate()'
    import sys
    fit, eps = os.environ.get("IAMPRED_FASTSUM"), os.environ.get("IAMPRED_PERTURB")
    seed = os.environ.get("IAMPRED_PERTURB_SEED")
    sim = os.environ.get("IAMPRED_SIMSEQ")
    if sim:
        from . import simseq
        simseq.install(sim)
        print(f"[speed] simulated scan {sim}, pid {os.getpid()}", file=sys.stderr, flush=True)
    if fit:
        from . import fastsum
        fastsum.install(fit)
        print(f"[speed] fastsum on ({fit}), pid {os.getpid()}", file=sys.stderr, flush=True)
    if eps:
        import iam as M
        e = float(eps)
        M.incoherent_sum = perturbed(M.incoherent_sum, e, seed)
        print(f"[speed] incoherent_sum x (1 + {e:g} v), seed {seed}, pid {os.getpid()}", file=sys.stderr, flush=True)


def perturbed(base, eps, seed=None):
    "base (iam.incoherent_sum) times (1 + eps v), v in [-1, 1) from a hash of the call's inputs (and of seed first,"
    import hashlib

    import numpy as np

    def incoherent_sum(*args, **kwargs):
        out = base(*args, **kwargs)
        h = hashlib.blake2b(digest_size=8)
        if seed is not None:
            h.update(int(seed).to_bytes(8, "little", signed=True))
        for a in list(args) + [kwargs[k] for k in sorted(kwargs)]:
            if a is not None:
                h.update(np.ascontiguousarray(a).tobytes())
        v = 2.0 * int.from_bytes(h.digest(), "little") / 2.0 ** 64 - 1.0
        return out * (1.0 + eps * v)

    return incoherent_sum


def model_scope():
    "fastsum's reuse scope when it is installed in this process; otherwise a context that does nothing."
    import contextlib
    import sys
    fs = sys.modules.get(f"{__package__}.fastsum")
    return fs.scope() if fs is not None and fs.installed() else contextlib.nullcontext()


class Guard:
    'A task function for a multiprocessing pool that cannot hang it (2026-11-19). SystemExit in a worker (the IAM'

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, *args):
        if _INIT_ERROR is not None:
            raise RuntimeError(f"worker set-up failed: {_INIT_ERROR}")
        try:
            return self.fn(*args)
        except SystemExit as e:
            raise RuntimeError(str(e.code if e.code is not None else "SystemExit")) from None


def run(cfg, tasks, fn, workers, data=None, shadow=None, work=None):
    'Run fn(task) for tasks whose second element is the scan label; results in task order.'
    base = site_env(cfg, data, shadow, work)
    groups = REG.env_groups(cfg)
    res = [None] * len(tasks)
    ctx = mp.get_context("spawn")
    for env, scans in groups:
        idx = [i for i, t in enumerate(tasks) if t[1] in scans]
        if not idx:
            continue
        e = dict(env); e.update(base)
        if workers <= 0:
            _init(e)
            for i in idx:
                res[i] = fn(tasks[i])
            continue
        n = max(1, min(workers, len(idx)))
        with ctx.Pool(n, initializer=_init, initargs=(e,), maxtasksperchild=None) as pool:
            for i, r in zip(idx, pool.map(Guard(fn), [tasks[i] for i in idx], chunksize=1)):
                res[i] = r
    return res
