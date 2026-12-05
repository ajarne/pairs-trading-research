"""Walk-forward schedule and the per-period pair scan.

For every formation window the scan computes, for *all* candidate pairs, the
statistics that the different selection rules need (Engle-Granger both ways,
Johansen, distance, correlation), the OU description of the spread, and a few
in-sample *stability* diagnostics that are later used to explain breakdowns.
For research purposes it also records what happened to each pair's spread in
the following year (with the formation hedge ratio frozen) -- those columns are
prefixed ``oos_`` and are never used by any trading rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from .cointegration import engle_granger_pairs, johansen_pvalue, johansen_trace_batch, ols_hedge
from .ou import fit_ou_batch
from .survival import first_passage
from .unitroot import adf_batch, mackinnon_pvalue
from .universe import candidate_pairs, pair_category

__all__ = ["Period", "make_schedule", "eligible", "scan_period", "sup_f_break"]


@dataclass(frozen=True)
class Period:
    k: int
    f0: int   # formation start (row index, inclusive)
    f1: int   # formation end (exclusive) == trading start
    t1: int   # trading end (exclusive)

    @property
    def t0(self):
        return self.f1


def make_schedule(n_rows: int, formation: int = 252, trading: int = 126, step: int = 126,
                  first_start: int = 0) -> List[Period]:
    out, k = [], 0
    f0 = first_start
    while f0 + formation + 1 <= n_rows:
        f1 = f0 + formation
        t1 = min(f1 + trading, n_rows)
        if t1 - f1 < 5:
            break
        out.append(Period(k, f0, f1, t1))
        k += 1
        f0 += step
    return out


def eligible(adj: pd.DataFrame, close: Optional[pd.DataFrame], dvol: Optional[pd.DataFrame], p: Period,
             min_price: float = 5.0, min_dollar_volume: float = 5e6) -> List[str]:
    """Tickers with complete formation data, a price above ``min_price`` and enough liquidity.

    Only information available at the end of the formation window is used.
    """
    win = adj.iloc[p.f0:p.f1]
    ok = win.notna().all(axis=0)
    if close is not None:
        last_px = close.iloc[p.f1 - 1]
        ok &= last_px.fillna(0) >= min_price
    if dvol is not None:
        med = dvol.iloc[p.f0:p.f1].median(axis=0)
        ok &= med.fillna(0) >= min_dollar_volume
    return [t for t in adj.columns if ok.get(t, False)]


def sup_f_break(Y: np.ndarray, X: np.ndarray, trim: float = 0.15) -> np.ndarray:
    """Sup-F (Quandt-Andrews) statistic for a one-time break in ``y = a + b x`` (row-wise).

    Computed in O(T) per pair from cumulative sums. With I(1) regressors the
    null distribution is non-standard, so the statistic is used only as a
    descriptive measure of in-sample instability.
    """
    n, T = Y.shape
    c1 = np.cumsum(np.ones_like(Y), axis=1)
    cx, cy = np.cumsum(X, axis=1), np.cumsum(Y, axis=1)
    cxx, cxy, cyy = np.cumsum(X * X, axis=1), np.cumsum(X * Y, axis=1), np.cumsum(Y * Y, axis=1)

    def ssr(n_, sx, sy, sxx, sxy, syy):
        vx = sxx - sx * sx / n_
        vy = syy - sy * sy / n_
        cv = sxy - sx * sy / n_
        with np.errstate(divide="ignore", invalid="ignore"):
            return vy - cv * cv / vx

    tot = ssr(T, cx[:, -1:], cy[:, -1:], cxx[:, -1:], cxy[:, -1:], cyy[:, -1:])
    ks = np.arange(int(trim * T), int((1 - trim) * T))
    k_idx = ks - 1
    s1 = ssr(c1[:, k_idx], cx[:, k_idx], cy[:, k_idx], cxx[:, k_idx], cxy[:, k_idx], cyy[:, k_idx])
    s2 = ssr(T - c1[:, k_idx], cx[:, -1:] - cx[:, k_idx], cy[:, -1:] - cy[:, k_idx],
             cxx[:, -1:] - cxx[:, k_idx], cxy[:, -1:] - cxy[:, k_idx], cyy[:, -1:] - cyy[:, k_idx])
    unres = s1 + s2
    with np.errstate(divide="ignore", invalid="ignore"):
        F = ((tot - unres) / 2.0) / (unres / (T - 4))
    return np.nanmax(F, axis=1)


def _zero_crossings(U: np.ndarray) -> np.ndarray:
    s = np.sign(U)
    return np.sum(s[:, 1:] * s[:, :-1] < 0, axis=1)


def scan_period(logp: pd.DataFrame, p: Period, tickers: List[str], costs: Optional[pd.Series] = None,
                johansen: bool = True, oos_horizon: int = 252, surv_horizon: int = 504,
                break_levels=(3.0, 4.0)) -> pd.DataFrame:
    """All statistics for all within-group candidate pairs among ``tickers`` in period ``p``."""
    pairs = candidate_pairs(tickers)
    if not pairs:
        return pd.DataFrame()
    col = {t: i for i, t in enumerate(tickers)}
    ia = np.array([col[a] for a, _, _ in pairs])
    ib = np.array([col[b] for _, b, _ in pairs])
    F = logp[tickers].iloc[p.f0:p.f1].to_numpy()
    T = F.shape[0]

    eg = engle_granger_pairs(F, ia, ib)
    df = pd.DataFrame({"period": p.k, "a": [a for a, _, _ in pairs], "b": [b for _, b, _ in pairs],
                       "group": [g for _, _, g in pairs]})
    df["category"] = [pair_category(a, b) for a, b in zip(df["a"], df["b"])]
    df = pd.concat([df, eg.reset_index(drop=True)], axis=1)

    if johansen:
        jo = johansen_trace_batch(F, ia, ib, k_ar_diff=1)
        jo["p_joh"] = johansen_pvalue(jo["joh_trace"].values, T, 1)
        df = pd.concat([df, jo], axis=1)

    A, B = F[:, ia].T, F[:, ib].T
    alpha, beta = df["alpha"].to_numpy(), df["beta"].to_numpy()
    U = A - alpha[:, None] - beta[:, None] * B
    ou = fit_ou_batch(U)
    df["ar_b"] = ou["b"]
    df["half_life"] = ou["half_life"]
    df["half_life_bc"] = ou["half_life_bc"]
    df["kappa"] = ou["kappa"]
    df["sigma_eq"] = ou["sigma_eq"]
    df["spread_sd"] = U.std(axis=1, ddof=1)
    df["zero_cross"] = _zero_crossings(U)

    ra, rb = np.diff(A, axis=1), np.diff(B, axis=1)
    ra_c, rb_c = ra - ra.mean(1, keepdims=True), rb - rb.mean(1, keepdims=True)
    df["corr_ret"] = np.einsum("nt,nt->n", ra_c, rb_c) / np.sqrt(
        np.einsum("nt,nt->n", ra_c, ra_c) * np.einsum("nt,nt->n", rb_c, rb_c))
    df["vol_ratio"] = ra.std(1) / rb.std(1)
    df["vol_a"] = ra.std(1) * np.sqrt(252)
    df["vol_b"] = rb.std(1) * np.sqrt(252)
    Pa, Pb = np.exp(A - A[:, :1]), np.exp(B - B[:, :1])
    d = Pa - Pb
    df["ssd"] = np.einsum("nt,nt->n", d, d)
    df["dist_sd"] = d.std(axis=1, ddof=1)
    h = T // 2
    _, b1, _, _ = ols_hedge(A[:, :h], B[:, :h])
    _, b2, _, _ = ols_hedge(A[:, h:], B[:, h:])
    df["beta_drift"] = np.abs(b1 - b2)
    df["sup_f"] = sup_f_break(A, B)
    if costs is not None:
        ca = costs.reindex(df["a"]).to_numpy()
        cb = costs.reindex(df["b"]).to_numpy()
        df["cost_rt"] = 2.0 * (ca + np.abs(beta) * cb)
        df["cost_over_sigma"] = df["cost_rt"] / df["sigma_eq"]

    # ------------------------------------------------ out-of-sample outcomes (research only)
    n_rows = len(logp)
    o1 = min(p.f1 + oos_horizon, n_rows)
    df["oos_days"] = o1 - p.f1
    if o1 - p.f1 >= 60:
        O = logp[tickers].iloc[p.f1:o1].to_numpy()
        valid_cols = ~np.isnan(O).any(axis=0)
        Oa, Ob = O[:, ia].T, O[:, ib].T
        ok = valid_cols[ia] & valid_cols[ib]
        S = Oa - alpha[:, None] - beta[:, None] * Ob
        sd_is = df["spread_sd"].to_numpy()
        df["oos_mean_shift"] = np.where(ok, np.nanmean(S, axis=1) / sd_is, np.nan)
        df["oos_sd_ratio"] = np.where(ok, np.nanstd(S, axis=1, ddof=1) / sd_is, np.nan)
        df["oos_max_absz"] = np.where(ok, np.nanmax(np.abs(S), axis=1) / sd_is, np.nan)
        Sf = np.where(ok[:, None], S, 0.0)
        adf_fixed = adf_batch(Sf, regression="c")
        df["oos_adf_p_fixed"] = np.where(ok, mackinnon_pvalue(adf_fixed.stat, "c", 1), np.nan)
        ou_o = fit_ou_batch(Sf)
        df["oos_half_life"] = np.where(ok, ou_o["half_life"], np.nan)
        df["oos_zero_cross"] = np.where(ok, _zero_crossings(Sf - Sf.mean(1, keepdims=True)), np.nan)
        Of = np.where(np.isnan(O), 0.0, O)
        eg_o = engle_granger_pairs(Of, ia, ib)
        df["oos_p_eg"] = np.where(ok, eg_o["p_eg"].to_numpy(), np.nan)
        df["oos_beta"] = np.where(ok, eg_o["beta"].to_numpy(), np.nan)
        if johansen:
            jo_o = johansen_trace_batch(Of, ia, ib, k_ar_diff=1)
            df["oos_p_joh"] = np.where(ok, johansen_pvalue(jo_o["joh_trace"].values, O.shape[0], 1), np.nan)
    # survival follow-up with the formation hedge frozen
    s1 = min(p.f1 + surv_horizon, n_rows)
    if s1 - p.f1 >= 20:
        Sv = logp[tickers].iloc[p.f1:s1].to_numpy()
        Sa, Sb = Sv[:, ia].T, Sv[:, ib].T
        Z = (Sa - alpha[:, None] - beta[:, None] * Sb) / df["spread_sd"].to_numpy()[:, None]
        for L in break_levels:
            res = np.array([first_passage(z, L) for z in Z])
            df[f"surv_T_{L:g}"] = res[:, 0]
            df[f"surv_E_{L:g}"] = res[:, 1]
    return df
