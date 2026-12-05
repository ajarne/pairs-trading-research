"""Survival analysis of pair relationships ("how long does a pair live?").

A pair selected at the end of a formation window is followed forward with its
formation hedge ratio frozen. It *dies* the first day its spread reaches a
break level (``|z| >= 4`` formation standard deviations by default -- the
level at which a trader would stop out) and is *censored* if it reaches the end
of the follow-up horizon alive. Lifetimes are summarised with the
Kaplan-Meier estimator (Greenwood standard errors), compared across groups
with the log-rank test, and related to in-sample characteristics with a Cox
proportional-hazards model (``statsmodels`` ``PHReg``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["kaplan_meier", "logrank_test", "cox_ph", "first_passage"]


def first_passage(z: np.ndarray, level: float) -> tuple:
    """(duration, event) for the first index with ``|z| >= level`` (event=0 if never)."""
    hit = np.flatnonzero(np.abs(np.nan_to_num(z, nan=0.0)) >= level)
    if hit.size:
        return int(hit[0]) + 1, 1
    return int(np.sum(np.isfinite(z))), 0


def kaplan_meier(durations, events, times=None) -> pd.DataFrame:
    """Kaplan-Meier survival curve with Greenwood variance and log-log 95% band."""
    d = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=int)
    ut = np.unique(d[e == 1])
    S, var_acc, rows = 1.0, 0.0, []
    for t in ut:
        n_risk = np.sum(d >= t)
        n_ev = np.sum((d == t) & (e == 1))
        if n_risk == 0:
            continue
        S *= 1 - n_ev / n_risk
        if n_risk > n_ev:
            var_acc += n_ev / (n_risk * (n_risk - n_ev))
        rows.append((t, n_risk, n_ev, S, var_acc))
    km = pd.DataFrame(rows, columns=["time", "at_risk", "events", "survival", "greenwood"])
    if km.empty:
        return km
    with np.errstate(divide="ignore", invalid="ignore"):
        logS = np.log(km["survival"].values)
        se_loglog = np.sqrt(km["greenwood"].values) / np.abs(logS)
        km["lo95"] = km["survival"] ** np.exp(1.96 * se_loglog)
        km["hi95"] = km["survival"] ** np.exp(-1.96 * se_loglog)
    if times is not None:
        tt = np.asarray(times, dtype=float)
        idx = np.searchsorted(km["time"].values, tt, side="right") - 1
        surv = np.where(idx >= 0, km["survival"].values[np.clip(idx, 0, None)], 1.0)
        return pd.DataFrame({"time": tt, "survival": surv})
    return km


def median_survival(km: pd.DataFrame) -> float:
    below = km.loc[km["survival"] <= 0.5, "time"]
    return float(below.iloc[0]) if len(below) else np.inf


def logrank_test(durations, events, groups) -> dict:
    """K-sample log-rank test (chi-square with K-1 df)."""
    d = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=int)
    g = np.asarray(groups)
    labels = np.unique(g)
    K = len(labels)
    times = np.unique(d[e == 1])
    O = np.zeros(K)
    E = np.zeros(K)
    V = np.zeros((K, K))
    for t in times:
        at_risk = np.array([np.sum((d >= t) & (g == lab)) for lab in labels], dtype=float)
        deaths = np.array([np.sum((d == t) & (e == 1) & (g == lab)) for lab in labels], dtype=float)
        n, dd = at_risk.sum(), deaths.sum()
        if n <= 1:
            continue
        O += deaths
        E += dd * at_risk / n
        frac = at_risk / n
        V += dd * (n - dd) / (n - 1) * (np.diag(frac) - np.outer(frac, frac))
    diff = (O - E)[:-1]
    Vr = V[:-1, :-1]
    chi2 = float(diff @ np.linalg.pinv(Vr) @ diff)
    return {"chi2": chi2, "df": K - 1, "pvalue": float(stats.chi2.sf(chi2, K - 1)),
            "observed": dict(zip(labels, O)), "expected": dict(zip(labels, E))}


def cox_ph(df: pd.DataFrame, duration: str, event: str, covariates: list, strata: str | None = None,
           standardize: bool = True) -> pd.DataFrame:
    """Cox proportional hazards via statsmodels PHReg; returns hazard ratios and p-values.

    Continuous covariates are standardised (hazard ratio per one standard
    deviation) unless ``standardize=False``.
    """
    from statsmodels.duration.hazard_regression import PHReg

    d = df[[duration, event] + covariates + ([strata] if strata else [])].dropna().copy()
    X = d[covariates].astype(float)
    if standardize:
        for c in covariates:
            vals = X[c].unique()
            if len(vals) > 2:  # leave dummies alone
                X[c] = (X[c] - X[c].mean()) / X[c].std(ddof=0)
    mod = PHReg(d[duration].values, X.values, status=d[event].values,
                strata=d[strata].values if strata else None, ties="efron")
    res = mod.fit()
    # Conventional (model-based) standard errors: they treat pair-periods as independent,
    # which they are not (pairs share legs and windows overlap). The empirical study
    # therefore reports moving-block bootstrap intervals over formation periods
    # (experiments.empirical.cox_bootstrap) next to these.
    out = pd.DataFrame({
        "coef": res.params, "se": res.bse, "hazard_ratio": np.exp(res.params),
        "hr_lo95": np.exp(res.params - 1.96 * res.bse), "hr_hi95": np.exp(res.params + 1.96 * res.bse),
        "pvalue": res.pvalues,
    }, index=covariates)
    out.attrs["n"] = len(d)
    out.attrs["events"] = int(d[event].sum())
    return out
