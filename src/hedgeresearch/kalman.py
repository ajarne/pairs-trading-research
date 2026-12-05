r"""Kalman-filter hedge ratios: a practitioner model and a structural model.

Both models live in one *unobserved-components* state space with state
:math:`\xi_t = (\beta_t, \mu_t, s_t)'`::

    y_t     = beta_t * xc_t + mu_t + s_t + v_t,      v_t   ~ N(0, R)        (observation)
    beta_t  = beta_{t-1} + w_t,                      w_t   ~ N(0, q_beta)   (hedge ratio drifts)
    mu_t    = mu_{t-1}   + m_t,                      m_t   ~ N(0, q_mu)     (level drifts)
    s_t     = phi s_{t-1} + eta_t,                   eta_t ~ N(0, q_s)      (transitory spread)

where ``y`` and ``x`` are log prices and ``xc = x - c`` is ``x`` centred on its
mean over the initialisation window (so that a change in ``beta`` rotates the
fit around a typical price level instead of around a price of $1).

* **M1 -- "practitioner" filter** (``phi = q_s = 0``): random-walk hedge ratio
  *and* random-walk intercept, the model popularised by Chan (2013). It is
  traded on the standardised one-step-ahead forecast error
  ``z_t = e_t / sqrt(S_t)``. Because a random-walk intercept can follow any
  slowly moving deviation, the forecast errors of M1 are close to white
  noise *whether or not the pair is cointegrated*: the filter manufactures
  mean reversion (see the Monte Carlo study).
* **M2 -- structural filter** (``q_mu = 0``, ``0 <= phi < 1``): a slowly
  drifting hedge ratio plus an explicitly mean-reverting AR(1)/OU spread and
  measurement noise. It is traded on the filtered transitory component
  ``z_t = s_{t|t} / sd(s)``. M2 separates "the relationship moved" (permanent,
  goes into ``beta``) from "the spread is stretched" (transitory, goes into
  ``s``) -- which is exactly the decision a pairs trader has to make, and
  which the data can only make well when the spread is fast relative to the
  drift of the hedge ratio.
* **M0 -- static** (all state noises zero): recursive least squares, i.e.
  the Engle-Granger hedge ratio updated as data arrive.

Parameters are estimated by exact Gaussian maximum likelihood (prediction-error
decomposition) on the formation window only and then frozen for the trading
window, so there is no look-ahead. The inner filter is a hand-written scalar
recursion, compiled with numba when it is installed and run as plain Python
otherwise (identical results, ~50x slower).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.optimize import minimize

try:  # optional acceleration
    from numba import njit as _njit
    HAVE_NUMBA = True
except Exception:  # pragma: no cover - exercised on machines without numba
    HAVE_NUMBA = False

import os

if os.environ.get("HEDGERESEARCH_NO_NUMBA"):
    HAVE_NUMBA = False


def _maybe_jit(fn):
    return _njit(cache=True)(fn) if HAVE_NUMBA else fn


__all__ = ["uc_filter", "KalmanFit", "fit_kalman", "run_kalman", "CHAN_PRESET", "HAVE_NUMBA"]

_LOG2PI = math.log(2.0 * math.pi)


def _uc_filter_impl(y, x, phi, qb, qm, qs, r, b0, m0, pbb0, pbm0, pmm0, n_skip,
                    e_out, S_out, bpred_out, mpred_out, spred_out, bfilt_out, mfilt_out, sfilt_out):
    """Scalar Kalman recursion for the 3-state unobserved-components model. Returns the log-likelihood."""
    T = y.shape[0]
    b = b0
    m = m0
    s = 0.0
    pbb = pbb0
    pbm = pbm0
    pmm = pmm0
    pbs = 0.0
    pms = 0.0
    if qs > 0.0 and phi < 1.0:
        pss = qs / (1.0 - phi * phi)
    else:
        pss = 0.0
    ll = 0.0
    for t in range(T):
        # ---- predict
        bp = b
        mp = m
        sp = phi * s
        pbb_p = pbb + qb
        pbm_p = pbm
        pmm_p = pmm + qm
        pbs_p = phi * pbs
        pms_p = phi * pms
        pss_p = phi * phi * pss + qs
        # ---- innovation
        xt = x[t]
        e = y[t] - (bp * xt + mp + sp)
        gb = pbb_p * xt + pbm_p + pbs_p
        gm = pbm_p * xt + pmm_p + pms_p
        gs = pbs_p * xt + pms_p + pss_p
        S = gb * xt + gm + gs + r
        if S <= 1e-300:
            S = 1e-300
        kb = gb / S
        km = gm / S
        ks = gs / S
        # ---- update
        b = bp + kb * e
        m = mp + km * e
        s = sp + ks * e
        pbb = pbb_p - gb * kb
        pbm = pbm_p - gb * km
        pbs = pbs_p - gb * ks
        pmm = pmm_p - gm * km
        pms = pms_p - gm * ks
        pss = pss_p - gs * ks
        # ---- store
        e_out[t] = e
        S_out[t] = S
        bpred_out[t] = bp
        mpred_out[t] = mp
        spred_out[t] = sp
        bfilt_out[t] = b
        mfilt_out[t] = m
        sfilt_out[t] = s
        if t >= n_skip:
            ll += -0.5 * (_LOG2PI + math.log(S) + e * e / S)
    return ll


_uc_filter = _maybe_jit(_uc_filter_impl)


def uc_filter(y, x, phi=0.0, qb=0.0, qm=0.0, qs=0.0, r=1e-4, b0=1.0, m0=0.0,
              pbb0=1.0, pbm0=0.0, pmm0=1.0, n_skip=0):
    """Run the filter; returns a dict of arrays and the log-likelihood."""
    y = np.ascontiguousarray(y, dtype=np.float64)
    x = np.ascontiguousarray(x, dtype=np.float64)
    T = y.shape[0]
    outs = [np.empty(T) for _ in range(8)]
    ll = _uc_filter(y, x, float(phi), float(qb), float(qm), float(qs), float(r), float(b0), float(m0),
                    float(pbb0), float(pbm0), float(pmm0), int(n_skip), *outs)
    keys = ["e", "S", "beta_pred", "mu_pred", "s_pred", "beta", "mu", "s"]
    res = dict(zip(keys, outs))
    res["loglik"] = ll
    return res


# Chan (2013, ch. 3) style preset: Q = delta/(1-delta) I, R = Ve
_DELTA = 1e-4
CHAN_PRESET = {"phi": 0.0, "qb": _DELTA / (1 - _DELTA), "qm": _DELTA / (1 - _DELTA), "qs": 0.0, "r": 1e-3}


@dataclass
class KalmanFit:
    model: str
    params: dict
    loglik: float
    center: float
    b0: float
    m0: float
    P0: tuple
    n_init: int
    converged: bool = True
    extra: dict = field(default_factory=dict)

    @property
    def half_life(self) -> float:
        phi = self.params.get("phi", 0.0)
        return float(np.log(0.5) / np.log(phi)) if 0 < phi < 1 else np.nan

    @property
    def spread_sd(self) -> float:
        p = self.params
        if p.get("phi", 0.0) > 0 and p.get("qs", 0.0) > 0:
            return float(np.sqrt(p["qs"] / (1 - p["phi"] ** 2)))
        return np.nan


def _init_ols(y, xc, n_init):
    X = np.column_stack([xc[:n_init], np.ones(n_init)])
    coef, *_ = np.linalg.lstsq(X, y[:n_init], rcond=None)
    resid = y[:n_init] - X @ coef
    s2 = resid @ resid / max(n_init - 2, 1)
    cov = s2 * np.linalg.inv(X.T @ X)
    return float(coef[0]), float(coef[1]), cov, s2


def _ar1(u):
    u0, u1 = u[:-1], u[1:]
    u0c = u0 - u0.mean()
    phi = float(np.dot(u0c, u1 - u1.mean()) / max(np.dot(u0c, u0c), 1e-300))
    phi = min(max(phi, 0.0), 0.995)
    eps = (u1 - u1.mean()) - phi * u0c
    return phi, float(eps.var())


def fit_kalman(y, x, model: str = "M2", n_init: int = 40, inflate: float = 10.0,
               fixed: Optional[dict] = None, n_starts: int = 3) -> KalmanFit:
    """Estimate a Kalman hedge model by maximum likelihood on ``(y, x)`` (formation window).

    ``model`` is "M0" (static / recursive least squares), "M1" (practitioner,
    random-walk beta and intercept, MLE), "M1-chan" (practitioner with Chan's
    fixed preset) or "M2" (structural: random-walk beta + AR(1) spread +
    measurement noise, MLE). The first ``n_init`` observations initialise the
    state by OLS and are excluded from the likelihood.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    center = float(x[:n_init].mean())
    xc = x - center
    b0, m0, cov, s2 = _init_ols(y, xc, n_init)
    P0 = (inflate * cov[0, 0], inflate * cov[0, 1], inflate * cov[1, 1])
    # full-window OLS residuals give scale information for starting values
    Xf = np.column_stack([xc, np.ones_like(xc)])
    cf, *_ = np.linalg.lstsq(Xf, y, rcond=None)
    u = y - Xf @ cf
    su2 = float(u.var())
    vx = float(max(xc.var(), 1e-8))
    phi0, se2 = _ar1(u)

    # The first n_init observations only provide the OLS prior; the filter (and the
    # likelihood) start right after them, so no observation is used twice.
    y_f, x_f = y[n_init:], xc[n_init:]

    def nll(params):
        res = uc_filter(y_f, x_f, b0=b0, m0=m0, pbb0=P0[0], pbm0=P0[1], pmm0=P0[2], n_skip=0, **params)
        ll = res["loglik"]
        return -ll if np.isfinite(ll) else 1e300

    if model == "M0":
        params = {"phi": 0.0, "qb": 0.0, "qm": 0.0, "qs": 0.0, "r": su2}
        return KalmanFit(model, params, -nll(params), center, b0, m0, P0, n_init)
    if model == "M1-chan":
        params = dict(CHAN_PRESET if fixed is None else fixed)
        return KalmanFit(model, params, -nll(params), center, b0, m0, P0, n_init)

    if model == "M1":
        lo = np.log([1e-10 * su2 / vx, 1e-10 * su2, 1e-6 * su2])
        hi = np.log([10 * su2 / vx, 10 * su2, 10 * su2])

        def unpack(th):
            return {"phi": 0.0, "qb": float(np.exp(th[0])), "qm": float(np.exp(th[1])), "qs": 0.0,
                    "r": float(np.exp(th[2]))}
        starts = [np.log([1e-4 * su2 / vx, 1e-2 * se2, 0.5 * su2]),
                  np.log([1e-6 * su2 / vx, 1e-1 * se2, 0.2 * su2]),
                  np.log([1e-3 * su2 / vx, 1e-3 * se2, 0.9 * su2])]
    elif model == "M2":
        lo = np.concatenate([[-6.0], np.log([1e-10 * su2 / vx, 1e-4 * se2, 1e-8 * su2])])
        hi = np.concatenate([[6.0], np.log([10 * su2 / vx, 10 * su2, 10 * su2])])

        def unpack(th):
            phi = 1.0 / (1.0 + np.exp(-th[0]))          # logistic -> (0, 1)
            return {"phi": float(min(phi, 0.9995)), "qb": float(np.exp(th[1])), "qm": 0.0,
                    "qs": float(np.exp(th[2])), "r": float(np.exp(th[3]))}
        lg = np.log(max(phi0, 0.05) / (1 - min(phi0, 0.995)))
        starts = [np.array([lg, np.log(1e-5 * su2 / vx), np.log(0.8 * se2), np.log(0.1 * se2)]),
                  np.array([np.log(0.98 / 0.02), np.log(1e-7 * su2 / vx), np.log(0.5 * se2), np.log(0.5 * se2)]),
                  np.array([np.log(0.8 / 0.2), np.log(1e-3 * su2 / vx), np.log(0.9 * se2), np.log(0.05 * se2)])]
    else:
        raise ValueError(f"unknown model {model!r}")

    best = None
    for th0 in starts[:max(1, n_starts)]:
        th0 = np.clip(th0, lo + 1e-6, hi - 1e-6)
        res = minimize(lambda th: nll(unpack(th)), th0, method="L-BFGS-B",
                       bounds=list(zip(lo, hi)), options={"maxiter": 200})
        if best is None or res.fun < best.fun:
            best = res
    params = unpack(best.x)
    return KalmanFit(model, params, -float(best.fun), center, b0, m0, P0, n_init,
                     converged=bool(best.success), extra={"nit": int(best.nit)})


def run_kalman(fit: KalmanFit, y, x) -> dict:
    """Run a fitted model over a (longer) sample that starts at the same date as the fit.

    Returns arrays aligned with ``y``: the hedge ratio known at the close of
    each day (``beta``), the trading signal ``z`` (M1: standardised forecast
    error; M2: filtered transitory spread over its stationary sd; M0: OLS-style
    residual over its sd), and the filter internals.
    """
    y = np.asarray(y, dtype=float)
    xc = np.asarray(x, dtype=float) - fit.center
    p = fit.params
    k = fit.n_init
    core = uc_filter(y[k:], xc[k:], b0=fit.b0, m0=fit.m0, pbb0=fit.P0[0], pbm0=fit.P0[1], pmm0=fit.P0[2],
                     n_skip=0, **p)
    out = {}
    for key, arr in core.items():
        if key == "loglik":
            out[key] = arr
            continue
        full = np.full(len(y), np.nan)
        full[k:] = arr
        out[key] = full
    if fit.model == "M2":
        sd = fit.spread_sd
        z = out["s"] / sd if np.isfinite(sd) and sd > 0 else np.full_like(y, np.nan)
    elif fit.model == "M0":
        resid = y - out["beta"] * xc - out["mu"]
        sd = np.sqrt(p["r"])
        z = resid / sd
    else:
        z = out["e"] / np.sqrt(out["S"])
    out["z"] = z
    out["xc"] = xc
    return out
