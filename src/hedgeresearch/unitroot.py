"""Augmented Dickey-Fuller tests, vectorised over many series at once.

The pair scan tests a few thousand spreads per formation window, so the ADF
regression is solved for *all* series simultaneously with batched normal
equations instead of calling ``statsmodels.adfuller`` in a Python loop. The
implementation reproduces ``statsmodels`` exactly (same sample conventions,
same Schwert maximum lag, same AIC/BIC lag search on a common sample, same
MacKinnon (2010) response-surface p-values); ``tests/test_unitroot.py``
checks this to machine precision.

Model (``regression="n"``, the one used on Engle-Granger residuals)::

    du_t = gamma * u_{t-1} + sum_{i=1..p} phi_i du_{t-i} + e_t ,   H0: gamma = 0

``regression="c"`` adds an intercept, ``"ct"`` an intercept and a linear trend.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

try:  # statsmodels >= 0.12
    from statsmodels.tsa.adfvalues import mackinnonp as _mackinnonp
except Exception:  # pragma: no cover
    from statsmodels.tsa.stattools import mackinnonp as _mackinnonp

__all__ = ["schwert_maxlag", "adf_batch", "ADFBatchResult", "mackinnon_pvalue"]


def schwert_maxlag(nobs: int, ntrend: int = 0) -> int:
    """Schwert (1989) rule used by statsmodels: ceil(12 (T/100)^(1/4))."""
    maxlag = int(np.ceil(12.0 * np.power(nobs / 100.0, 1 / 4.0)))
    return max(0, min(nobs // 2 - ntrend - 1, maxlag))


def mackinnon_pvalue(stat, regression: str = "c", n_vars: int = 1) -> np.ndarray:
    """Vectorised MacKinnon (1994, 2010) asymptotic p-value.

    ``n_vars`` is the number of I(1) variables in the (cointegrating)
    regression: 1 for a plain unit-root test, 2 for an Engle-Granger test on a
    pair. ``-inf`` statistics (perfect fit) map to a p-value of 0.
    """
    stat = np.asarray(stat, dtype=float)
    out = np.full(stat.shape, np.nan)
    flat_in, flat_out = stat.ravel(), out.ravel()
    for i, s in enumerate(flat_in):
        if np.isnan(s):
            continue
        flat_out[i] = 0.0 if np.isneginf(s) else float(_mackinnonp(s, regression=regression, N=n_vars))
    return flat_out.reshape(stat.shape)


@dataclass
class ADFBatchResult:
    stat: np.ndarray       # ADF t-statistic on gamma, shape (n,)
    usedlag: np.ndarray    # lag order used, shape (n,)
    nobs: np.ndarray       # observations in the final regression, shape (n,)
    gamma: np.ndarray      # estimated gamma (= rho - 1), shape (n,)


def _design(U: np.ndarray, D: np.ndarray, lag: int, start: int, regression: str) -> tuple:
    """Design matrices for observations j = start..T-2 of the differenced series.

    U: (n, T) levels, D: (n, T-1) first differences. Returns y (n, m), X (n, m, k)
    with columns ordered [lagged level, deterministic terms, du_{j-1}, ..., du_{j-lag}],
    so that the design for a smaller lag is a leading block of the design for a larger one.
    """
    n, T = U.shape
    m = (T - 1) - start
    cols = [U[:, start:T - 1]]                         # u_{j}, the lagged level
    if regression in ("c", "ct"):
        cols.append(np.ones((n, m)))
    if regression == "ct":
        # statsmodels' add_trend uses a trend 1..nobs over the rows of the regression
        cols.append(np.broadcast_to(np.arange(1, m + 1, dtype=float), (n, m)))
    for i in range(1, lag + 1):
        cols.append(D[:, start - i:T - 1 - i])          # du_{j-i}
    X = np.stack(cols, axis=2)
    y = D[:, start:]
    return y, X


def _batched_ols(y: np.ndarray, X: np.ndarray):
    """OLS for a batch: y (n, m), X (n, m, k). Returns beta (n,k), ssr (n,), XtX_inv (n,k,k)."""
    XtX = np.einsum("nmi,nmj->nij", X, X)
    Xty = np.einsum("nmi,nm->ni", X, y)
    # tiny ridge only guards against exactly singular designs (constant series)
    k = XtX.shape[-1]
    scale = np.maximum(np.trace(XtX, axis1=1, axis2=2) / k, 1e-300)
    XtX_reg = XtX + (1e-14 * scale)[:, None, None] * np.eye(k)
    XtX_inv = np.linalg.inv(XtX_reg)
    beta = np.einsum("nij,nj->ni", XtX_inv, Xty)
    resid = y - np.einsum("nmk,nk->nm", X, beta)
    ssr = np.einsum("nm,nm->n", resid, resid)
    return beta, ssr, XtX_inv


def adf_batch(U: np.ndarray, regression: str = "n", maxlag: Optional[int] = None,
              autolag: Optional[str] = "aic", chunk: Optional[int] = None) -> ADFBatchResult:
    """ADF test on every row of ``U`` (shape ``(n, T)``).

    Parameters mirror ``statsmodels.tsa.stattools.adfuller``: with
    ``autolag in {"aic", "bic"}`` the lag order is chosen on the common sample
    implied by ``maxlag`` and the regression is then re-run on the largest
    sample available for the chosen lag; with ``autolag=None`` ``maxlag`` lags
    are used.
    """
    U = np.atleast_2d(np.asarray(U, dtype=float))
    n, T = U.shape
    ntrend = {"n": 0, "c": 1, "ct": 2}[regression]
    if maxlag is None:
        maxlag = schwert_maxlag(T, ntrend)
    maxlag = int(maxlag)
    if chunk is None:  # keep each design tensor below ~160 MB
        chunk = max(64, int(2e7 // max(T * (maxlag + 3), 1)))
    if n > chunk:  # keep memory bounded: process in chunks
        parts = [adf_batch(U[i:i + chunk], regression, maxlag, autolag, chunk) for i in range(0, n, chunk)]
        return ADFBatchResult(*(np.concatenate([getattr(p, f) for p in parts])
                                for f in ("stat", "usedlag", "nobs", "gamma")))
    D = np.diff(U, axis=1)

    if autolag:
        method = autolag.lower()
        # one cross-product for the largest model; every smaller lag uses a leading block of it
        y, X = _design(U, D, maxlag, maxlag, regression)
        m = X.shape[1]
        XtX_full = np.einsum("nmi,nmj->nij", X, X)
        Xty_full = np.einsum("nmi,nm->ni", X, y)
        yty = np.einsum("nm,nm->n", y, y)
        best_ic = np.full(n, np.inf)
        best_lag = np.zeros(n, dtype=int)
        for lag in range(0, maxlag + 1):
            k = 1 + ntrend + lag
            A = XtX_full[:, :k, :k]
            bvec = Xty_full[:, :k]
            scale = np.maximum(np.trace(A, axis1=1, axis2=2) / k, 1e-300)
            coef = np.linalg.solve(A + (1e-14 * scale)[:, None, None] * np.eye(k), bvec[..., None])[..., 0]
            ssr = np.maximum(yty - np.einsum("nk,nk->n", coef, bvec), 1e-300)
            llf = -0.5 * m * (np.log(2 * np.pi) + np.log(ssr / m) + 1.0)
            ic = -2.0 * llf + (2.0 * k if method == "aic" else np.log(m) * k)
            better = ic < best_ic - 1e-12
            best_ic = np.where(better, ic, best_ic)
            best_lag = np.where(better, lag, best_lag)
    else:
        best_lag = np.full(n, maxlag, dtype=int)

    stat = np.empty(n)
    gamma = np.empty(n)
    nobs = np.empty(n, dtype=int)
    for lag in np.unique(best_lag):
        idx = np.flatnonzero(best_lag == lag)
        y, X = _design(U[idx], D[idx], int(lag), int(lag), regression)
        beta, ssr, XtX_inv = _batched_ols(y, X)
        m, k = X.shape[1], X.shape[2]
        sigma2 = ssr / (m - k)
        se = np.sqrt(np.maximum(sigma2 * XtX_inv[:, 0, 0], 1e-300))
        stat[idx] = beta[:, 0] / se
        gamma[idx] = beta[:, 0]
        nobs[idx] = m
    return ADFBatchResult(stat=stat, usedlag=best_lag, nobs=nobs, gamma=gamma)
