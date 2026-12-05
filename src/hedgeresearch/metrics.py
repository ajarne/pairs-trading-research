r"""Performance measurement and *honest* statistical inference on backtests.

Point estimates of a backtest's Sharpe ratio are almost meaningless without
(i) a standard error that respects fat tails and serial dependence and (ii) a
correction for how many strategies were tried before this one was reported.
This module implements:

* descriptive statistics (annualised return/volatility/Sharpe/Sortino,
  drawdowns, hit rates);
* the Mertens (2002) / Opdyke (2007) standard error of the Sharpe ratio for
  non-normal i.i.d. returns and a Newey-West t-statistic for the mean;
* the stationary bootstrap of Politis & Romano (1994) for confidence intervals
  that preserve serial dependence;
* the Probabilistic Sharpe Ratio (Bailey & Lopez de Prado 2012) and the
  Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014), which raises the bar
  by the expected maximum Sharpe ratio of ``N`` unskilled trials;
* the Probability of Backtest Overfitting via combinatorially symmetric
  cross-validation, CSCV (Bailey, Borwein, Lopez de Prado & Zhu 2017).

Sharpe ratios inside the inference functions are *per period* (daily), as in
the original papers; :func:`summary` reports annualised figures.
"""

from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["summary", "max_drawdown", "sharpe", "sharpe_se", "newey_west_tstat",
           "stationary_bootstrap", "bootstrap_ci", "psr", "expected_max_sharpe", "dsr", "pbo_cscv"]

EULER_GAMMA = 0.5772156649015329


def sharpe(r, periods: int = 252) -> float:
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    sd = r.std(ddof=1)
    return float(np.sqrt(periods) * r.mean() / sd) if sd > 0 else np.nan


def max_drawdown(r) -> float:
    """Maximum drawdown of the cumulative *sum* of returns (no compounding; long-short book)."""
    c = np.cumsum(np.nan_to_num(np.asarray(r, dtype=float)))
    peak = np.maximum.accumulate(np.concatenate([[0.0], c]))[1:]
    return float(np.min(c - peak)) if len(c) else np.nan


def summary(r, periods: int = 252) -> dict:
    r = pd.Series(r).dropna()
    if len(r) < 2:
        return {}
    mu, sd = r.mean(), r.std(ddof=1)
    down = r[r < 0]
    dd = np.sqrt((down ** 2).sum() / len(r))
    sr_d = mu / sd if sd > 0 else np.nan
    out = {
        "ann_return": mu * periods,
        "ann_vol": sd * np.sqrt(periods),
        "sharpe": sr_d * np.sqrt(periods),
        "sortino": mu / dd * np.sqrt(periods) if dd > 0 else np.nan,
        "max_dd": max_drawdown(r.values),
        "skew": float(stats.skew(r)),
        "kurt": float(stats.kurtosis(r, fisher=False)),
        "hit_rate_days": float((r[r != 0] > 0).mean()) if (r != 0).any() else np.nan,
        "n_days": int(len(r)),
        "t_nw": newey_west_tstat(r.values),
        "sharpe_se": sharpe_se(r.values) * np.sqrt(periods),
    }
    out["calmar"] = out["ann_return"] / abs(out["max_dd"]) if out["max_dd"] < 0 else np.nan
    return out


def sharpe_se(r) -> float:
    """Mertens (2002) standard error of the *per-period* Sharpe ratio (i.i.d., non-normal)."""
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    T = len(r)
    sr = r.mean() / r.std(ddof=1)
    g3 = stats.skew(r)
    g4 = stats.kurtosis(r, fisher=False)
    return float(np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2, 1e-12) / (T - 1)))


def newey_west_tstat(r, lags: int | None = None) -> float:
    """t-statistic of the mean with a Bartlett-kernel HAC variance."""
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    T = len(r)
    if T < 3:
        return np.nan
    lags = int(np.floor(4 * (T / 100) ** (2 / 9))) if lags is None else lags
    u = r - r.mean()
    s = u @ u / T
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        s += 2 * w * (u[k:] @ u[:-k]) / T
    return float(r.mean() / np.sqrt(s / T)) if s > 0 else np.nan


def stationary_bootstrap(T: int, mean_block: float, rng) -> np.ndarray:
    """One stationary-bootstrap resample of indices 0..T-1 (Politis & Romano 1994)."""
    p = 1.0 / mean_block
    idx = np.empty(T, dtype=int)
    idx[0] = rng.integers(T)
    starts = rng.random(T) < p
    rand = rng.integers(T, size=T)
    for t in range(1, T):
        idx[t] = rand[t] if starts[t] else (idx[t - 1] + 1) % T
    return idx


def bootstrap_ci(r, stat=sharpe, B: int = 2000, mean_block: float = 20.0, level: float = 0.95,
                 seed: int = 0) -> tuple:
    """Percentile CI of ``stat(r)`` under the stationary bootstrap. Returns (lo, hi, draws)."""
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    rng = np.random.default_rng(seed)
    draws = np.array([stat(r[stationary_bootstrap(len(r), mean_block, rng)]) for _ in range(B)])
    lo, hi = np.nanquantile(draws, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi), draws


def psr(sr_hat: float, sr_star: float, T: int, skew: float, kurt: float) -> float:
    """Probabilistic Sharpe Ratio: P(true SR > sr_star) with per-period SRs and non-excess kurtosis."""
    den = np.sqrt(max(1 - skew * sr_hat + (kurt - 1) / 4 * sr_hat ** 2, 1e-12))
    return float(stats.norm.cdf((sr_hat - sr_star) * np.sqrt(T - 1) / den))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """E[max of N unskilled per-period Sharpe ratios] (false-strategy theorem, Bailey et al. 2014)."""
    n = max(int(n_trials), 1)
    if n == 1:
        return 0.0
    a = stats.norm.ppf(1 - 1.0 / n)
    b = stats.norm.ppf(1 - 1.0 / (n * np.e))
    return float(np.sqrt(var_sr) * ((1 - EULER_GAMMA) * a + EULER_GAMMA * b))


def dsr(r, n_trials: int, var_sr_trials: float) -> dict:
    """Deflated Sharpe Ratio of return series ``r`` given the trial count and the
    cross-sectional variance of the (per-period) Sharpe ratios of all trials."""
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    sr_hat = r.mean() / r.std(ddof=1)
    sr0 = expected_max_sharpe(n_trials, var_sr_trials)
    val = psr(sr_hat, sr0, len(r), stats.skew(r), stats.kurtosis(r, fisher=False))
    return {"sr_daily": float(sr_hat), "sr0_daily": sr0, "sr_ann": float(sr_hat * np.sqrt(252)),
            "sr0_ann": sr0 * np.sqrt(252), "dsr": val, "n_trials": int(n_trials)}


def pbo_cscv(M: np.ndarray, S: int = 16, metric=None, max_combos: int | None = None, seed: int = 0) -> dict:
    """Probability of Backtest Overfitting by CSCV.

    ``M`` is a ``(T, N)`` matrix of returns of ``N`` strategy configurations.
    Rows are cut into ``S`` contiguous blocks; for every way of choosing ``S/2``
    blocks as in-sample, the configuration with the best in-sample metric is
    located in the out-of-sample ranking. PBO is the share of splits in which
    it lands below the out-of-sample median.
    """
    M = np.asarray(M, dtype=float)
    T, N = M.shape
    metric = (lambda X: X.mean(0) / np.where(X.std(0, ddof=1) > 0, X.std(0, ddof=1), np.nan)) if metric is None else metric
    blocks = np.array_split(np.arange(T), S)
    combos = list(combinations(range(S), S // 2))
    if max_combos is not None and len(combos) > max_combos:
        rng = np.random.default_rng(seed)
        combos = [combos[i] for i in rng.choice(len(combos), max_combos, replace=False)]
    logits, is_best, oos_of_best = [], [], []
    for c in combos:
        is_idx = np.concatenate([blocks[i] for i in c])
        oos_idx = np.concatenate([blocks[i] for i in range(S) if i not in c])
        m_is, m_oos = metric(M[is_idx]), metric(M[oos_idx])
        n_star = int(np.nanargmax(m_is))
        rank = stats.rankdata(np.nan_to_num(m_oos, nan=-np.inf))[n_star]   # 1..N
        w = rank / (N + 1.0)
        logits.append(np.log(w / (1 - w)))
        is_best.append(m_is[n_star])
        oos_of_best.append(m_oos[n_star])
    logits = np.array(logits)
    is_best, oos_of_best = np.array(is_best), np.array(oos_of_best)
    slope = np.polyfit(is_best, oos_of_best, 1)[0] if len(is_best) > 2 else np.nan
    return {"pbo": float(np.mean(logits <= 0)), "logits": logits, "n_splits": len(combos),
            "is_best": is_best, "oos_of_best": oos_of_best, "degradation_slope": float(slope),
            "prob_oos_loss": float(np.mean(oos_of_best < 0)), "n_configs": N, "S": S,
            "total_splits": comb(S, S // 2)}
