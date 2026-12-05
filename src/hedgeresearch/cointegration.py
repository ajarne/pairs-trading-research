"""Cointegration tests: Engle-Granger (batched) and Johansen (own implementation).

Engle-Granger (1987)
--------------------
Step 1 regresses one log price on the other, ``y_t = a + b x_t + u_t``; step 2
runs an ADF test without deterministic terms on the residuals. Because ``b``
is estimated to make the residuals as small as possible, the residuals look
*more* stationary than the true spread and the ordinary Dickey-Fuller
critical values are wrong; the correct ones are MacKinnon's (1991, 2010)
response surfaces for ``N = 2`` variables. The test is not symmetric in
``(x, y)``: testing both orderings and keeping the smaller p-value inflates
the size of the test (quantified in the Monte Carlo study), so
:func:`engle_granger_pairs` reports both directions and a Bonferroni-corrected
minimum.

Johansen (1988, 1991)
---------------------
Reduced-rank regression in the VECM

    dY_t = mu + Pi Y_{t-1} + sum_{i=1..k} Gamma_i dY_{t-i} + e_t ,

with an unrestricted constant ("case 3", the specification of
``statsmodels.coint_johansen(det_order=0)``). The eigenvalues
``lambda_1 > lambda_2`` of ``S11^{-1} S10 S00^{-1} S01`` give the trace
statistic ``-n sum log(1 - lambda_i)`` for H0: rank 0, and the eigenvector of
``lambda_1`` is the cointegrating vector, normalised to ``(1, -b)``.

The asymptotic Johansen critical values are poor at the sample sizes used for
pair formation (one or two years of daily data), so p-values are computed
from a *finite-sample* null distribution simulated for the exact window length
(:func:`johansen_null_distribution`). The trace statistic is a likelihood
ratio and therefore invariant to the innovation covariance matrix and to the
starting values, so a single simulation under independent Gaussian random
walks serves every pair.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .unitroot import adf_batch, mackinnon_pvalue

__all__ = [
    "ols_hedge", "engle_granger_batch", "engle_granger_pairs", "johansen", "johansen_trace_batch",
    "johansen_null_distribution", "johansen_pvalue",
]

_SQRTEPS = np.sqrt(np.finfo(float).eps)


def ols_hedge(Y: np.ndarray, X: np.ndarray):
    """Row-wise OLS of ``Y`` on ``[1, X]``. Shapes ``(n, T)``. Returns (alpha, beta, resid, r2)."""
    Y = np.atleast_2d(Y)
    X = np.atleast_2d(X)
    xm = X.mean(axis=1, keepdims=True)
    ym = Y.mean(axis=1, keepdims=True)
    xc, yc = X - xm, Y - ym
    sxx = np.einsum("nt,nt->n", xc, xc)
    sxy = np.einsum("nt,nt->n", xc, yc)
    syy = np.einsum("nt,nt->n", yc, yc)
    beta = sxy / np.where(sxx > 0, sxx, np.nan)
    alpha = ym[:, 0] - beta * xm[:, 0]
    resid = Y - alpha[:, None] - beta[:, None] * X
    ssr = np.einsum("nt,nt->n", resid, resid)
    r2 = 1.0 - ssr / np.where(syy > 0, syy, np.nan)
    return alpha, beta, resid, r2


def engle_granger_batch(Y: np.ndarray, X: np.ndarray, maxlag: Optional[int] = None,
                        autolag: Optional[str] = "aic") -> pd.DataFrame:
    """Engle-Granger test of ``Y[i]`` on ``X[i]`` for every row ``i``.

    Matches ``statsmodels.tsa.stattools.coint(y, x, trend="c")``: OLS with a
    constant, ADF without deterministic terms on the residuals, MacKinnon
    p-value for two variables (asymptotic).
    """
    alpha, beta, resid, r2 = ols_hedge(Y, X)
    res = adf_batch(resid, regression="n", maxlag=maxlag, autolag=autolag)
    stat = res.stat.copy()
    # statsmodels convention for (almost) perfectly collinear series
    stat[r2 >= 1 - 100 * _SQRTEPS] = -np.inf
    pval = mackinnon_pvalue(stat, regression="c", n_vars=2)
    return pd.DataFrame({
        "alpha": alpha, "beta": beta, "adf_stat": stat, "pvalue": pval,
        "usedlag": res.usedlag, "resid_std": resid.std(axis=1, ddof=1), "r2": r2,
    })


def engle_granger_pairs(logp: np.ndarray, ia: np.ndarray, ib: np.ndarray,
                        maxlag: Optional[int] = None, autolag: Optional[str] = "aic") -> pd.DataFrame:
    """Both-direction Engle-Granger tests for pairs ``(ia[k], ib[k])`` of columns of ``logp`` (T x N).

    Returns, per pair: the a-on-b and b-on-a results, the naive minimum
    p-value and the Bonferroni-corrected minimum ``min(1, 2 * min(p_ab, p_ba))``,
    which is a valid level-alpha test whatever the dependence between the two
    statistics. The hedge ratio reported is the one of the selected direction,
    always expressed as "units of b per unit of a" so that the spread is
    ``a - beta * b - alpha``.
    """
    A = logp[:, ia].T
    B = logp[:, ib].T
    ab = engle_granger_batch(A, B, maxlag, autolag)
    ba = engle_granger_batch(B, A, maxlag, autolag)
    use_ab = (ab["pvalue"].values <= ba["pvalue"].values)
    # convert the b-on-a regression  b = a' + b' a  into  a = -a'/b' + (1/b') b
    beta_ba_as_ab = 1.0 / ba["beta"].values
    alpha_ba_as_ab = -ba["alpha"].values / ba["beta"].values
    out = pd.DataFrame({
        "p_ab": ab["pvalue"].values, "p_ba": ba["pvalue"].values,
        "stat_ab": ab["adf_stat"].values, "stat_ba": ba["adf_stat"].values,
        "beta_ab": ab["beta"].values, "alpha_ab": ab["alpha"].values,
        "beta_ba_inv": beta_ba_as_ab, "alpha_ba_inv": alpha_ba_as_ab,
        "r2": ab["r2"].values,
    })
    out["p_min"] = np.minimum(out["p_ab"], out["p_ba"])
    out["p_eg"] = np.minimum(1.0, 2.0 * out["p_min"])
    out["eg_dir"] = np.where(use_ab, "ab", "ba")
    out["beta"] = np.where(use_ab, out["beta_ab"], out["beta_ba_inv"])
    out["alpha"] = np.where(use_ab, out["alpha_ab"], out["alpha_ba_inv"])
    return out


# ---------------------------------------------------------------- Johansen

def _lagmat(dx: np.ndarray, k: int) -> np.ndarray:
    """Rows t = k..n-1 of [dx_{t-1}, ..., dx_{t-k}] (shape (n-k, k*p))."""
    n = dx.shape[0]
    return np.hstack([dx[k - i:n - i] for i in range(1, k + 1)]) if k > 0 else np.empty((n, 0))


def _resid(y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Residuals of y on [1, z] (constant always included: case 3)."""
    Z = np.column_stack([np.ones(len(y)), z]) if z.size else np.ones((len(y), 1))
    coef, *_ = np.linalg.lstsq(Z, y, rcond=None)
    return y - Z @ coef


def johansen(levels: np.ndarray, k_ar_diff: int = 1) -> dict:
    """Johansen test for a ``(T, p)`` array of levels (p usually 2).

    Returns eigenvalues (descending), trace and max-eigenvalue statistics for
    r = 0..p-1, the leading cointegrating vector normalised on the first
    variable, and the effective sample size.
    """
    x = np.asarray(levels, dtype=float)
    dx = np.diff(x, axis=0)
    z = _lagmat(dx, k_ar_diff)
    dx_t = dx[k_ar_diff:]
    lvl = x[k_ar_diff:-1]                      # Y_{t-1}, aligned with dx_t
    r0 = _resid(dx_t, z)
    r1 = _resid(lvl, z)
    n = r0.shape[0]
    s00 = r0.T @ r0 / n
    s11 = r1.T @ r1 / n
    s01 = r0.T @ r1 / n
    # generalised symmetric eigenproblem  S10 S00^-1 S01 v = lambda S11 v
    L = np.linalg.cholesky(s11)
    Linv = np.linalg.inv(L)
    M = Linv @ (s01.T @ np.linalg.solve(s00, s01)) @ Linv.T
    lam, w = np.linalg.eigh((M + M.T) / 2)
    order = np.argsort(lam)[::-1]
    lam = np.clip(lam[order], 0.0, 1 - 1e-12)
    v = Linv.T @ w[:, order]
    trace = np.array([-n * np.sum(np.log(1 - lam[r:])) for r in range(len(lam))])
    maxeig = -n * np.log(1 - lam)
    vec = v[:, 0] / v[0, 0]
    return {"eig": lam, "trace": trace, "maxeig": maxeig, "vector": vec, "nobs": n}


def johansen_trace_batch(logp: np.ndarray, ia: np.ndarray, ib: np.ndarray, k_ar_diff: int = 1) -> pd.DataFrame:
    """Johansen trace statistic (r=0) and normalised hedge ratio for many pairs."""
    rows = []
    for a, b in zip(ia, ib):
        r = johansen(np.column_stack([logp[:, a], logp[:, b]]), k_ar_diff)
        rows.append((r["trace"][0], r["trace"][1], r["maxeig"][0], -r["vector"][1], r["eig"][0]))
    return pd.DataFrame(rows, columns=["joh_trace", "joh_trace_r1", "joh_maxeig", "joh_beta", "joh_eig1"])


def _simulate_trace_null(T: int, k_ar_diff: int, reps: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    stats = np.empty(reps)
    for i in range(reps):
        lv = np.cumsum(rng.standard_normal((T, 2)), axis=0)
        stats[i] = johansen(lv, k_ar_diff)["trace"][0]
    return np.sort(stats)


_CACHE_DIR = Path(__file__).resolve().parents[2] / "results" / "cache"


@lru_cache(maxsize=16)
def johansen_null_distribution(T: int, k_ar_diff: int = 1, reps: int = 20000, seed: int = 12345) -> np.ndarray:
    """Sorted finite-sample null draws of the r=0 trace statistic for window length ``T``.

    Cached on disk (``results/cache``) because it takes ~10 s to simulate.
    """
    path = _CACHE_DIR / f"johansen_null_T{T}_k{k_ar_diff}_n{reps}_s{seed}.npy"
    if path.exists():
        return np.load(path)
    draws = _simulate_trace_null(T, k_ar_diff, reps, seed)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, draws)
    except OSError:  # read-only checkout: fine, keep it in memory
        pass
    return draws


def johansen_pvalue(trace_stat, T: int, k_ar_diff: int = 1, reps: int = 20000) -> np.ndarray:
    """P(trace >= observed | no cointegration), from the simulated null (with +1 smoothing)."""
    null = johansen_null_distribution(int(T), int(k_ar_diff), reps)
    s = np.atleast_1d(np.asarray(trace_stat, dtype=float))
    exceed = len(null) - np.searchsorted(null, s, side="left")
    return (exceed + 1.0) / (len(null) + 1.0)
