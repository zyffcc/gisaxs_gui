"One window's refinement with a partial finite-difference Jacobian (results/iam/seq_track_20261205)."

from __future__ import annotations

import numpy as np

REL_STEP = 1e-3


def run(f, x0, nfev, refresh, active):
    '(x, record) after the refinement of the fit object f (iam_fit*.Fit: resid, lb, ub) from x0 with at most nfev'
    from scipy.optimize import least_squares
    from scipy.optimize._numdiff import _adjust_scheme_to_bounds, _compute_absolute_step, approx_derivative
    lb, ub = np.asarray(f.lb, float), np.asarray(f.ub, float)
    span = ub - lb
    last, count = {}, [0]

    def fun(x):
        count[0] += 1
        r = np.atleast_1d(f.resid(x))
        last["x"], last["r"] = np.array(x, float), r
        return r

    st = dict(n=0, J=None, act=None, full=0, cols=0)

    def jac(x):
        x = np.asarray(x, float)
        f0 = last["r"] if ("x" in last and np.array_equal(last["x"], x)) else fun(x)
        full = refresh <= 1 or st["J"] is None or st["n"] % refresh == 0
        if full:
            J = approx_derivative(fun, x, rel_step=REL_STEP, method="2-point", f0=f0, bounds=(lb, ub))
            eff = np.sqrt((J ** 2).sum(0)) * span
            st["act"] = eff >= active * max(float(eff.max()), 1e-300)
            st["full"] += 1
            st["cols"] += x.size
        else:
            h = _compute_absolute_step(REL_STEP, x, f0, "2-point")
            h, _ = _adjust_scheme_to_bounds(x, h, 1, "1-sided", lb, ub)
            J = st["J"].copy()
            for j in np.flatnonzero(st["act"]):
                xh = x.copy()
                xh[j] = x[j] + h[j]
                J[:, j] = (fun(xh) - f0) / (xh[j] - x[j])
                st["cols"] += 1
        st["J"] = J
        st["n"] += 1
        return J

    r = least_squares(fun, x0, jac=jac, bounds=(lb, ub), x_scale="jac", max_nfev=nfev)
    f.last = dict(status=int(r.status), nfev=int(r.nfev),
                  dx=float(np.max(np.abs(r.x - x0) / np.maximum(ub - lb, 1e-12))), F=float(2 * r.cost))
    return r.x, dict(images=count[0], jacobians=st["n"], full=st["full"], columns=st["cols"], nfev=int(r.nfev),
                     status=int(r.status))
