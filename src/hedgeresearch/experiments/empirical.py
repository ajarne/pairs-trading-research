"""Empirical study on the yfinance panel.

The functions here are orchestrated by ``scripts/02_empirical.py``. Heavy
intermediate results (the per-period scans) are cached in ``results/cache``.
"""

from __future__ import annotations

import hashlib
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from ..backtest import TradeRules
from ..cointegration import engle_granger_pairs, johansen_pvalue, johansen_trace_batch
from ..data import Panel, abdi_ranaldo_halfspread
from ..metrics import bootstrap_ci, dsr, newey_west_tstat, pbo_cscv, summary
from ..multitest import benjamini_hochberg, storey_pi0
from ..scan import Period, eligible, make_schedule, scan_period
from ..survival import cox_ph, kaplan_meier, logrank_test, median_survival
from ..universe import CATEGORIES, UNIVERSE, group_of, pair_category
from ..walkforward import StrategyConfig, StrategyResult, run_strategy

CACHE = Path(__file__).resolve().parents[3] / "results" / "cache"


# ------------------------------------------------------------------ costs

def build_cost_table(panel: Panel, floor_bp: float = 1.0, cap_bp: float = 50.0, extra_bp: float = 1.0):
    """One-way proportional cost per ticker and date: Abdi-Ranaldo half-spread + ``extra_bp``.

    Clipped to [floor, cap]. Falls back to a flat 5 bp if high/low prices are missing.
    """
    hs = abdi_ranaldo_halfspread(panel)
    if hs is None:
        return pd.DataFrame(5e-4, index=panel.adj.index, columns=panel.adj.columns)
    hs = hs.reindex_like(panel.adj)
    med = hs.median(axis=1)
    hs = hs.apply(lambda col: col.fillna(med))          # missing estimate -> cross-sectional median
    hs = hs.fillna(5e-4)
    return (hs.clip(lower=floor_bp / 1e4, upper=cap_bp / 1e4) + extra_bp / 1e4)


# ------------------------------------------------------------------ scans

def _scan_worker(args):
    logp, adj, close, dvol, p, costs_row, kw = args
    tick = eligible(adj, close, dvol, p, **kw)
    if len(tick) < 2:
        return p.k, pd.DataFrame(), tick
    df = scan_period(logp, p, tick, costs=costs_row)
    return p.k, df, tick


def compute_scans(panel: Panel, periods: List[Period], cost_table: Optional[pd.DataFrame], n_jobs: int = 2,
                  cache_name: Optional[str] = None, min_price: float = 5.0, min_dollar_volume: float = 5e6,
                  log=print) -> Dict[int, pd.DataFrame]:
    if cache_name:
        path = CACHE / f"{cache_name}.pkl"
        if path.exists():
            log(f"  loading cached scans {path.name}")
            with open(path, "rb") as fh:
                return pickle.load(fh)
    logp = panel.logp
    dvol = panel.dollar_volume()
    kw = {"min_price": min_price, "min_dollar_volume": min_dollar_volume}
    jobs = []
    for p in periods:
        crow = cost_table.iloc[p.f1 - 1] if cost_table is not None else None
        jobs.append((logp, panel.adj, panel.close, dvol, p, crow, kw))
    out: Dict[int, pd.DataFrame] = {}
    t0 = time.time()
    if n_jobs > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            for k, df, tick in ex.map(_scan_worker, jobs, chunksize=1):
                out[k] = df
                log(f"  scan period {k:3d}: {len(tick):3d} tickers, {len(df):5d} pairs  ({time.time() - t0:5.0f}s)")
    else:
        for j in jobs:
            k, df, tick = _scan_worker(j)
            out[k] = df
            log(f"  scan period {k:3d}: {len(tick):3d} tickers, {len(df):5d} pairs  ({time.time() - t0:5.0f}s)")
    if cache_name:
        CACHE.mkdir(parents=True, exist_ok=True)
        with open(CACHE / f"{cache_name}.pkl", "wb") as fh:
            pickle.dump(out, fh)
    return out


def placebo_scan(panel: Panel, periods: List[Period], scans: Dict[int, pd.DataFrame], shift: int = 4,
                 log=print) -> pd.DataFrame:
    """Time-misaligned placebo pairs: leg ``a`` from period k, leg ``b`` from period k - shift.

    The two legs come from non-overlapping years, so they cannot be
    cointegrated, yet each keeps the fat tails, volatility clustering and drift
    of real prices. The rejection rate is the test's *empirical size*.
    """
    logp = panel.logp
    rows = []
    by_k = {p.k: p for p in periods}
    for p in periods:
        q = by_k.get(p.k - shift)
        sc = scans.get(p.k)
        if q is None or sc is None or sc.empty:
            continue
        Fa = logp.iloc[p.f0:p.f1]
        Fb = logp.iloc[q.f0:q.f1]
        ok_b = Fb.notna().all(axis=0)
        pairs = sc[["a", "b", "group", "category"]]
        pairs = pairs[pairs["b"].map(lambda t: bool(ok_b.get(t, False)))]
        if pairs.empty:
            continue
        A = Fa[pairs["a"]].to_numpy()
        B = Fb[pairs["b"]].to_numpy()
        T = min(len(A), len(B))
        M = np.hstack([A[:T], B[:T]])
        n = A.shape[1]
        eg = engle_granger_pairs(M, np.arange(n), np.arange(n, 2 * n))
        jo = johansen_trace_batch(M, np.arange(n), np.arange(n, 2 * n))
        d = pairs.reset_index(drop=True).copy()
        d["period"] = p.k
        d["p_eg"] = eg["p_eg"].to_numpy()
        d["p_joh"] = johansen_pvalue(jo["joh_trace"].to_numpy(), T, 1)
        rows.append(d)
    log(f"  placebo pairs: {sum(len(r) for r in rows)}")
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def cross_group_scan(panel: Panel, periods: List[Period], every: int = 4, max_pairs: int = 6000,
                     seed: int = 0, log=print, eligible_by_period: Optional[Dict[int, List[str]]] = None) -> pd.DataFrame:
    """EG tests on random *cross-industry* stock pairs (no economic link) for a subsample of periods.

    With ``eligible_by_period`` only tickers that pass the same eligibility screen as the
    within-group scan (price and liquidity) are used.
    """
    logp = panel.logp
    rng = np.random.default_rng(seed)
    stock_groups = {g: m for g, m in UNIVERSE.items() if g.startswith("stk:")}
    rows = []
    for p in periods[::every]:
        F = logp.iloc[p.f0:p.f1]
        ok = F.notna().all(axis=0)
        tick = [t for g, m in stock_groups.items() for t in m if ok.get(t, False)]
        if eligible_by_period is not None:
            el = set(eligible_by_period.get(p.k, []))
            tick = [t for t in tick if t in el]
        if len(tick) < 10:
            continue
        ia, ib = np.triu_indices(len(tick), 1)
        g = np.array([group_of(t) for t in tick])
        cross = g[ia] != g[ib]
        ia, ib = ia[cross], ib[cross]
        if len(ia) > max_pairs:
            sel = rng.choice(len(ia), max_pairs, replace=False)
            ia, ib = ia[sel], ib[sel]
        M = F[tick].to_numpy()
        eg = engle_granger_pairs(M, ia, ib)
        rows.append(pd.DataFrame({"period": p.k, "a": np.array(tick)[ia], "b": np.array(tick)[ib],
                                  "p_eg": eg["p_eg"].to_numpy()}))
        log(f"  cross-group period {p.k}: {len(ia)} pairs")
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# ------------------------------------------------------------------ strategies

BASE_RULES = TradeRules(entry=2.0, exit=0.0, stop=4.0, max_hold=None, lag=1)


def strategy_suite(cost_bps: Optional[float] = 5.0) -> List[StrategyConfig]:
    base = StrategyConfig("EG static", selection="eg", hedge="static", rules=BASE_RULES, cost_bps=cost_bps)
    return [
        StrategyConfig("Distance (GGR)", selection="distance", hedge="distance", hl_range=None, rules=BASE_RULES,
                       cost_bps=cost_bps),
        base.with_(name="Random within-industry", selection="random", hl_range=None),
        base,
        base.with_(name="EG static, FDR 10%", fdr_q=0.10),
        base.with_(name="Johansen", selection="johansen", hedge="johansen"),
        base.with_(name="EG + Kalman M1", hedge="M1"),
        base.with_(name="EG + Kalman M2", hedge="M2"),
        base.with_(name="EG + OU-optimal bands", thresholds="ou_optimal"),
    ]


def robustness_grid(cost_bps: float = 5.0) -> List[StrategyConfig]:
    out = []
    for entry in (1.5, 2.0, 2.5):
        for ex in (0.0, 0.5):
            for stop in (3.0, 4.0, np.inf):
                for n in (10, 20, 40):
                    for hl_hi in (21.0, 63.0):
                        r = TradeRules(entry=entry, exit=ex, stop=stop, lag=1)
                        out.append(StrategyConfig(f"g_e{entry}_x{ex}_s{stop}_n{n}_h{hl_hi:g}", selection="eg",
                                                  hedge="static", rules=r, n_pairs=n, hl_range=(1.0, hl_hi),
                                                  cost_bps=cost_bps))
    return out


def _run_worker(args):
    cfg, adj, scans, periods, cost_table = args
    return run_strategy(cfg, adj, scans, periods, cost_table)


def _cache_key(cfg: StrategyConfig, periods, tag: str) -> str:
    import hashlib
    sig = repr(cfg) + "|" + repr([(q.k, q.f0, q.f1, q.t1) for q in periods]) + "|" + tag
    return hashlib.sha1(sig.encode()).hexdigest()[:16]


def run_many(configs: List[StrategyConfig], adj: pd.DataFrame, scans, periods, cost_table=None,
             n_jobs: int = 2, log=print, cache_tag: Optional[str] = None) -> Dict[str, StrategyResult]:
    """Run several configurations (in parallel). With ``cache_tag`` results are cached on disk per
    configuration, so re-running the study after a change elsewhere only recomputes what changed."""
    t0 = time.time()
    out: Dict[str, StrategyResult] = {}
    todo = []
    for c in configs:
        if cache_tag is not None:
            path = CACHE / "runs" / f"{_cache_key(c, periods, cache_tag)}.pkl"
            if path.exists():
                with open(path, "rb") as fh:
                    out[c.name] = pickle.load(fh)
                continue
        todo.append(c)
    jobs = [(c, adj, scans, periods, cost_table) for c in todo]

    def store(cfg, res):
        out[cfg.name] = res
        if cache_tag is not None:
            path = CACHE / "runs" / f"{_cache_key(cfg, periods, cache_tag)}.pkl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "wb") as fh:
                pickle.dump(res, fh)
        log(f"  ran {cfg.name:40s} ({time.time() - t0:5.0f}s)")

    if n_jobs > 1 and len(todo) > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            for cfg, res in zip(todo, ex.map(_run_worker, jobs, chunksize=1)):
                store(cfg, res)
    else:
        for j in jobs:
            store(j[0], _run_worker(j))
    return {c.name: out[c.name] for c in configs}


# ------------------------------------------------------------------ evaluation

def evaluate(res: StrategyResult, boot: int = 1000) -> dict:
    d = res.daily
    net, gross = d["net"], d["gross"]
    sn, sg = summary(net), summary(gross)
    lo, hi, _ = bootstrap_ci(net.values, B=boot, mean_block=20) if boot else (np.nan, np.nan, None)
    tr = res.trades
    row = {"strategy": res.config.name, "gross_ret": sg.get("ann_return"), "gross_sr": sg.get("sharpe"),
           "net_ret": sn.get("ann_return"), "net_vol": sn.get("ann_vol"), "net_sr": sn.get("sharpe"),
           "sr_lo": lo, "sr_hi": hi, "t_nw": sn.get("t_nw"), "max_dd": sn.get("max_dd"),
           "skew": sn.get("skew"), "n_trades": len(tr)}
    if len(tr):
        row.update({
            "trades_per_year": len(tr) / (len(d) / 252),
            "win_rate": float((tr["net"] > 0).mean()),
            "avg_days": float(tr["days"].mean()),
            "share_stop": float((tr["reason"] == "stop_loss").mean()),
            "share_conv": float((tr["reason"] == "convergence").mean()),
            "share_end": float((tr["reason"] == "end_of_period").mean()),
            "pnl_conv": float(tr.loc[tr["reason"] == "convergence", "net"].sum()),
            "pnl_stop": float(tr.loc[tr["reason"] == "stop_loss", "net"].sum()),
            "pnl_end": float(tr.loc[tr["reason"] == "end_of_period", "net"].sum()),
            "cost_share_of_gross": float(tr["costs"].sum() / max(tr["gross"].clip(lower=0).sum(), 1e-12)),
        })
    row["avg_open"] = float(d["n_open"].mean())
    return row


def unique_trials(results: Dict[str, StrategyResult]) -> Dict[str, StrategyResult]:
    """Drop configurations whose daily net returns duplicate an earlier one (e.g. a grid point that
    coincides with a pre-specified strategy), so that no trial is counted twice."""
    seen, out = set(), {}
    for k, r in results.items():
        key = hashlib.sha1(np.round(r.daily["net"].to_numpy(), 12).tobytes()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        out[k] = r
    return out


def deflated_sharpe(results: Dict[str, StrategyResult], target: str) -> dict:
    """DSR of ``target`` given all distinct configurations in ``results`` as the trial set."""
    srs = []
    for r in unique_trials(results).values():
        x = r.daily["net"].to_numpy()
        if x.std() > 0:
            srs.append(x.mean() / x.std(ddof=1))
    return dsr(results[target].daily["net"].to_numpy(), n_trials=len(srs), var_sr_trials=float(np.var(srs)))


def pbo_of(results: Dict[str, StrategyResult], S: int = 16) -> dict:
    M = pd.concat({k: r.daily["net"] for k, r in results.items()}, axis=1).fillna(0.0).to_numpy()
    return pbo_cscv(M, S=S)


# ------------------------------------------------------------------ breakdown analysis

CATEGORY_ORDER = list(CATEGORIES)


def recategorize(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Recompute ``category`` from the two legs (cached scans and runs may carry older labels)."""
    if df is None or df.empty or "a" not in df or "b" not in df:
        return df
    df = df.copy()
    df["category"] = [pair_category(a, b) for a, b in zip(df["a"], df["b"])]
    return df


def block_bootstrap_periods(periods, block: int, B: int, seed: int = 0) -> np.ndarray:
    """Circular moving-block bootstrap of an ordered set of formation periods.

    Returns a ``(B, K)`` array of resampled period labels. Each resample
    concatenates runs of ``block`` consecutive periods with random starting
    points (wrapping around) and is truncated to the original length ``K``.
    Consecutive formation windows overlap, and the follow-up windows used for
    persistence and survival overlap even more, so periods are resampled in
    blocks rather than one by one.
    """
    per = np.asarray(sorted(set(periods)))
    K = len(per)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(K / block))
    starts = rng.integers(0, K, size=(B, n_blocks))
    idx = ((starts[:, :, None] + np.arange(block)[None, None, :]) % K).reshape(B, -1)[:, :K]
    return per[idx]


def _period_weights(resamples: np.ndarray, per: np.ndarray) -> np.ndarray:
    """(B, K) matrix: how often each period of ``per`` (sorted) appears in each resample."""
    B, K = resamples.shape
    pos = np.searchsorted(per, resamples)
    W = np.zeros((B, len(per)))
    np.add.at(W, (np.repeat(np.arange(B), K), pos.ravel()), 1.0)
    return W


def _counts(df: pd.DataFrame, per: np.ndarray, col: str, alpha: float, mask=None):
    """Per-period number of valid tests and of rejections, aligned to ``per``."""
    d = df[df[col].notna()] if mask is None else df[mask & df[col].notna()]
    g = d.groupby("period")[col]
    n = g.size().reindex(per, fill_value=0).to_numpy(float)
    k = g.apply(lambda s: float((s <= alpha).sum())).reindex(per, fill_value=0.0).to_numpy(float)
    return n, k


def _ci(draws: np.ndarray, level: float = 0.95):
    d = np.asarray(draws, dtype=float)
    d = d[np.isfinite(d)]
    if d.size < 10:
        return np.nan, np.nan
    return tuple(np.quantile(d, [(1 - level) / 2, (1 + level) / 2]))


def prevalence_by_period(scans: Dict[int, pd.DataFrame], placebo: pd.DataFrame, alpha: float = 0.05,
                         q: float = 0.10) -> pd.DataFrame:
    rows = []
    for k, sc in scans.items():
        if sc.empty:
            continue
        r = {"period": k, "n_pairs": len(sc), "sig_eg": float((sc["p_eg"] <= alpha).mean()),
             "sig_joh": float((sc["p_joh"] <= alpha).mean()),
             "bh_eg": int(benjamini_hochberg(sc["p_eg"].values, q).sum()),
             "bh_joh": int(benjamini_hochberg(sc["p_joh"].values, q).sum()),
             "pi0_eg": storey_pi0(sc["p_eg"].values), "pi0_joh": storey_pi0(sc["p_joh"].values)}
        for cat, g in sc.groupby("category"):
            r[f"sig_eg_{cat}"] = float((g["p_eg"] <= alpha).mean())
        if not placebo.empty:
            pl = placebo[placebo["period"] == k]
            if len(pl):
                r["placebo_sig_eg"] = float((pl["p_eg"] <= alpha).mean())
                r["placebo_sig_joh"] = float((pl["p_joh"] <= alpha).mean())
        rows.append(r)
    return pd.DataFrame(rows).sort_values("period")


def empirical_null_table(allscan: pd.DataFrame, placebo: pd.DataFrame, alpha: float = 0.05,
                         power_range: tuple = (0.41, 0.92), B: int = 2000, block: int = 4,
                         seed: int = 0, power_low: float = 0.14) -> pd.DataFrame:
    """Discoveries versus the placebo (empirical-null) rate, by pair category, with uncertainty.

    Rates are pooled over the formation periods for which both real and placebo
    pairs exist (placebo legs need a window two years earlier).
    ``fdr_eg = placebo rate / real rate`` estimates the share of significant pairs
    that would be significant without any genuine relationship (``fdr_joh`` the
    same for the Johansen test); ``true_per_period`` is the implied number of
    genuine rejections per window. ``persist_obs`` is the observed share of
    significant pairs that are significant again on the following 252 days
    (pairs with at least 200 follow-up days), and ``persist_lo``/``persist_hi``
    the Bayes benchmark ``(1 - FDR) * power + FDR * placebo rate`` for perfectly
    stable relationships with a power of ``power_range[0]`` / ``power_range[1]``.
    Every ``*_lo95``/``*_hi95`` is a percentile interval from a moving-block
    bootstrap over formation periods (``block`` periods per block).
    """
    rows = []
    cats = ["All"] + [c for c in CATEGORY_ORDER if c in set(allscan["category"])]
    for cat in cats:
        real = allscan if cat == "All" else allscan[allscan["category"] == cat]
        pl = placebo if cat == "All" else placebo[placebo["category"] == cat]
        if real.empty or pl.empty:
            continue
        per = np.array(sorted(set(real["period"]) | set(pl["period"])))
        matched = np.isin(per, sorted(set(real["period"]) & set(pl["period"])))
        rn, rk = _counts(real, per, "p_eg", alpha)
        pn, pk = _counts(pl, per, "p_eg", alpha)
        rjn, rjk = _counts(real, per, "p_joh", alpha)
        pjn, pjk = _counts(pl, per, "p_joh", alpha)
        rn, rk, rjn, rjk = (np.where(matched, v, 0.0) for v in (rn, rk, rjn, rjk))
        pn, pk, pjn, pjk = (np.where(matched, v, 0.0) for v in (pn, pk, pjn, pjk))
        fu = real[(real["oos_days"] >= 200) & real["oos_p_eg"].notna() & (real["p_eg"] <= alpha)]
        sn, sk = _counts(fu, per, "oos_p_eg", alpha)
        W = np.vstack([np.ones(len(per)), _period_weights(block_bootstrap_periods(per, block, B, seed), per)])

        def stats_(W):
            with np.errstate(divide="ignore", invalid="ignore"):
                r_eg, p_eg = (W @ rk) / (W @ rn), (W @ pk) / (W @ pn)
                r_jo, p_jo = (W @ rjk) / (W @ rjn), (W @ pjk) / (W @ pjn)
                fdr_eg = np.minimum(1.0, p_eg / r_eg)
                fdr_jo = np.minimum(1.0, p_jo / r_jo)
                n_per = (W @ rn) / (W @ matched.astype(float))
                obs = (W @ sk) / (W @ sn)
            ppv = 1.0 - fdr_eg
            return {"real_rate": r_eg, "placebo_rate": p_eg, "real_rate_joh": r_jo, "placebo_rate_joh": p_jo,
                    "fdr_eg": fdr_eg, "fdr_joh": fdr_jo, "true_per_period": (r_eg - p_eg) * n_per,
                    "true_per_period_joh": (r_jo - p_jo) * n_per,
                    "persist_obs": obs,
                    "persist_p20": ppv * power_low + fdr_eg * p_eg,
                    "persist_lo": ppv * power_range[0] + fdr_eg * p_eg,
                    "persist_hi": ppv * power_range[1] + fdr_eg * p_eg}

        st = stats_(W)
        row = {"category": cat, "n_periods": int(matched.sum()), "pair_periods": int(rn.sum()),
               "pairs_per_period": float(rn.sum() / max(matched.sum(), 1)),
               "n_sig_followed": int(sn.sum())}
        for key, v in st.items():
            row[key] = float(v[0])
            if key in ("fdr_eg", "fdr_joh", "true_per_period", "true_per_period_joh", "persist_obs", "persist_lo",
                       "persist_hi", "persist_p20", "real_rate", "placebo_rate"):
                row[f"{key}_lo95"], row[f"{key}_hi95"] = _ci(v[1:])
        # leave-one-window-out sensitivity of the false discovery rates
        Wl = np.ones((int(matched.sum()), len(per)))
        for j, idx in enumerate(np.flatnonzero(matched)):
            Wl[j, idx] = 0.0
        loo = stats_(Wl) if len(Wl) else {}
        for key in ("fdr_eg", "fdr_joh"):
            if loo:
                row[f"{key}_loo_min"], row[f"{key}_loo_max"] = float(np.min(loo[key])), float(np.max(loo[key]))
        row["n_per_matched"] = float(rn.sum() / max(matched.sum(), 1))
        row["pi0_joh"] = storey_pi0(real["p_joh"].dropna().values)
        row["pi0_joh_placebo"] = storey_pi0(pl["p_joh"].dropna().values)
        rows.append(row)
    out = pd.DataFrame(rows)
    out.attrs.update({"B": B, "block": block, "power_range": power_range})
    return out


def persistence_table(allscan: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """P(significant next year | significant this year) vs the unconditional rate, by category."""
    d = allscan.dropna(subset=["oos_p_eg"])
    d = d[d["oos_days"] >= 200]
    rows = []
    groups = [("All", d)] + [(c, d[d["category"] == c]) for c in CATEGORY_ORDER if (d["category"] == c).any()]
    for cat, g in groups:
        sig = g["p_eg"] <= alpha
        rows.append({"category": cat, "n": len(g), "is_rate": float(sig.mean()),
                     "oos_rate_given_sig": float((g.loc[sig, "oos_p_eg"] <= alpha).mean()) if sig.any() else np.nan,
                     "oos_rate_given_not": float((g.loc[~sig, "oos_p_eg"] <= alpha).mean()),
                     "oos_rate_uncond": float((g["oos_p_eg"] <= alpha).mean()),
                     "fixed_hedge_stationary_given_sig": float((g.loc[sig, "oos_adf_p_fixed"] <= alpha).mean())
                     if sig.any() else np.nan})
    return pd.DataFrame(rows)


def bh_composition(scans: Dict[int, pd.DataFrame], q: float = 0.10, alpha: float = 0.05) -> pd.DataFrame:
    """Benjamini-Hochberg discoveries per formation window, by category, and their re-detection."""
    rows = []
    for k, sc in sorted(scans.items()):
        if sc.empty:
            continue
        for test in ("p_eg", "p_joh"):
            rej = benjamini_hochberg(sc[test].fillna(1.0).values, q)
            d = sc.loc[rej]
            r = {"period": k, "test": test, "n_tests": len(sc), "n_disc": int(rej.sum())}
            fu = (d[(d["oos_days"] >= 200) & d["oos_p_eg"].notna()] if "oos_p_eg" in d else d.iloc[:0])
            for c in CATEGORY_ORDER:
                r[c] = int((d["category"] == c).sum())
                fc = fu[fu["category"] == c]
                r[f"{c}|followed"] = len(fc)
                r[f"{c}|redetected"] = int((fc["oos_p_eg"] <= alpha).sum()) if len(fc) else 0
            r["n_followed"] = len(fu)
            r["n_redetected"] = int((fu["oos_p_eg"] <= alpha).sum()) if len(fu) else 0
            rows.append(r)
    return pd.DataFrame(rows)


def bh_on_placebo(placebo: pd.DataFrame, q: float = 0.10) -> pd.DataFrame:
    """Benjamini-Hochberg applied to placebo pairs, which are false by construction."""
    rows = []
    for k, g in placebo.groupby("period"):
        r = {"period": k, "n_tests": len(g)}
        for test in ("p_eg", "p_joh"):
            r[f"bh_{test}"] = int(benjamini_hochberg(g[test].fillna(1.0).values, q).sum())
        rows.append(r)
    return pd.DataFrame(rows)


def same_period_comparison(allscan: pd.DataFrame, placebo: pd.DataFrame, cross: pd.DataFrame,
                           alpha: float = 0.05) -> pd.DataFrame:
    """Rejection rates of within-industry, cross-industry and placebo stock pairs on the same periods."""
    if cross is None or cross.empty:
        return pd.DataFrame()
    per = sorted(cross["period"].unique())
    pl_per = sorted(set(per) & set(placebo["period"]))
    sets = [("Stocks, same industry", allscan[(allscan["category"] == "Stock-industry") & allscan["period"].isin(per)]),
            ("Stocks, different industries", cross),
            ("Stocks, same industry (placebo periods)",
             allscan[(allscan["category"] == "Stock-industry") & allscan["period"].isin(pl_per)]),
            ("Placebo stock pairs", placebo[(placebo["category"] == "Stock-industry") & placebo["period"].isin(pl_per)])]
    rows = []
    for name, d in sets:
        rows.append({"set": name, "periods": int(d["period"].nunique()), "pair_periods": len(d),
                     "eg_rate": float((d["p_eg"] <= alpha).mean()) if len(d) else np.nan})
    return pd.DataFrame(rows)


def eligibility_table(panel: Panel, periods: List[Period], min_price: float = 5.0,
                      min_dollar_volume: float = 5e6) -> pd.DataFrame:
    """Eligible tickers and candidate pairs per formation window."""
    from ..universe import asset_class, candidate_pairs
    dvol = panel.dollar_volume()
    rows = []
    for p in periods:
        tick = eligible(panel.adj, panel.close, dvol, p, min_price=min_price, min_dollar_volume=min_dollar_volume)
        cls = [asset_class(group_of(t)) for t in tick]
        rows.append({"period": p.k, "formation_start": panel.adj.index[p.f0], "trading_start": panel.adj.index[p.f1],
                     "eligible": len(tick), "etfs": cls.count("etf"), "stocks": cls.count("stk"),
                     "pairs": len(candidate_pairs(tick)), "tickers": " ".join(tick)})
    return pd.DataFrame(rows)


def km_by(df: pd.DataFrame, by: str, level: float = 4.0):
    T, E = f"surv_T_{level:g}", f"surv_E_{level:g}"
    d = df.dropna(subset=[T, E])
    curves = {k: kaplan_meier(g[T], g[E]) for k, g in d.groupby(by)}
    med = {k: median_survival(c) for k, c in curves.items()}
    lr = logrank_test(d[T], d[E], d[by]) if d[by].nunique() > 1 else None
    return curves, med, lr


def _km_fast(dur: np.ndarray, ev: np.ndarray, w: np.ndarray, horizon: int = 504) -> np.ndarray:
    """Kaplan-Meier survival S(t), t = 0..horizon, for integer durations with case weights."""
    d = np.clip(dur.astype(int), 0, horizon + 1)
    deaths = np.bincount(d, weights=w * (ev == 1), minlength=horizon + 2)
    cnt = np.bincount(d, weights=w, minlength=horizon + 2)
    at_risk = cnt[::-1].cumsum()[::-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        haz = np.where(at_risk > 0, deaths / at_risk, 0.0)
    return np.cumprod(1.0 - haz)[: horizon + 1]


def survival_contrast(df: pd.DataFrame, flag: str, level: float = 4.0, t_eval: int = 252, B: int = 1000,
                      block: int = 6, seed: int = 0) -> dict:
    """Survival to a ``level``-sigma divergence of pairs with ``flag`` True versus False.

    Returns S(t_eval) and the median lifetime of both groups and a moving-block
    bootstrap interval (over formation periods) for the difference in S(t_eval).
    """
    T, E = f"surv_T_{level:g}", f"surv_E_{level:g}"
    d = df.dropna(subset=[T, E])
    per = np.array(sorted(d["period"].unique()))
    pos = np.searchsorted(per, d["period"].to_numpy())
    dur, ev, f = d[T].to_numpy(), d[E].to_numpy(), d[flag].to_numpy(bool)
    W = np.vstack([np.ones(len(per)), _period_weights(block_bootstrap_periods(per, block, B, seed), per)])
    diffs, s1s, s0s = [], [], []
    for w in W:
        cw = w[pos]
        s1 = _km_fast(dur[f], ev[f], cw[f])
        s0 = _km_fast(dur[~f], ev[~f], cw[~f])
        s1s.append(s1[t_eval])
        s0s.append(s0[t_eval])
        diffs.append(s1[t_eval] - s0[t_eval])
    s1 = _km_fast(dur[f], ev[f], np.ones(f.sum()))
    s0 = _km_fast(dur[~f], ev[~f], np.ones((~f).sum()))

    def med(s):
        below = np.flatnonzero(s <= 0.5)
        return float(below[0]) if below.size else np.inf

    lo, hi = _ci(np.array(diffs[1:]))
    return {"n_true": int(f.sum()), "n_false": int((~f).sum()), "S_true": float(s1[t_eval]),
            "S_false": float(s0[t_eval]), "median_true": med(s1), "median_false": med(s0),
            "diff": float(diffs[0]), "diff_lo95": lo, "diff_hi95": hi}


COX_COVARIATES = ["neg_log_p", "log_hl", "log_spread_sd", "corr_ret", "beta_drift", "log_sup_f", "abs_log_beta",
                  "zero_cross", "same_index", "same_sector", "etf_related"]


def cox_design(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["log_hl"] = np.log(d["half_life_bc"].clip(0.5, 500))
    d["neg_log_p"] = -np.log10(d["p_eg"].clip(1e-12, 1))
    d["log_spread_sd"] = np.log(d["spread_sd"])
    d["abs_log_beta"] = np.abs(np.log(np.abs(d["beta"]).clip(1e-3)))
    d["log_sup_f"] = np.log1p(d["sup_f"].clip(lower=0))
    d["same_index"] = (d["category"] == "ETF-same-index").astype(float)
    d["same_sector"] = (d["category"] == "ETF-same-sector").astype(float)
    d["etf_related"] = (d["category"] == "ETF-related").astype(float)
    return d.replace([np.inf, -np.inf], np.nan)


def cox_table(df: pd.DataFrame, level: float = 4.0, B: int = 0, block: int = 6, seed: int = 0) -> pd.DataFrame:  # noqa: C901
    """Cox model of the time to a ``level``-sigma divergence (stock pairs are the baseline category).

    Continuous covariates are standardised once on the full sample (hazard
    ratios per standard deviation). With ``B > 0`` the table adds percentile
    intervals and two-sided bootstrap p-values from a moving-block bootstrap
    over formation periods, which -- unlike the conventional standard errors --
    respect the dependence created by overlapping windows and shared legs.
    """
    T, E = f"surv_T_{level:g}", f"surv_E_{level:g}"
    d = cox_design(df)
    cov = [c for c in COX_COVARIATES if d[c].nunique(dropna=True) > 1]   # constant columns make the model singular
    d = d.dropna(subset=[T, E] + cov).copy()
    for c in cov:
        if d[c].nunique() > 2:
            d[c] = (d[c] - d[c].mean()) / d[c].std(ddof=0)
    out = cox_ph(d, T, E, cov, standardize=False)
    if B:
        groups = {k: g for k, g in d.groupby("period")}
        res = block_bootstrap_periods(list(groups), block, B, seed)
        C = np.full((B, len(cov)), np.nan)
        for b, row in enumerate(res):
            db = pd.concat([groups[k] for k in row], ignore_index=True)
            ok = [c for c in cov if db[c].nunique() > 1 and (c not in ("same_index", "same_sector", "etf_related")
                                                             or db.loc[db[c] == 1, E].sum() > 0)]
            try:
                fit = cox_ph(db, T, E, ok, standardize=False)
            except Exception:  # pragma: no cover - singular resample
                continue
            for j, c in enumerate(cov):
                if c in fit.index:
                    C[b, j] = fit.loc[c, "coef"]
        lo = np.nanquantile(C, 0.025, axis=0)
        hi = np.nanquantile(C, 0.975, axis=0)
        out["hr_lo95_boot"] = np.exp(lo)
        out["hr_hi95_boot"] = np.exp(hi)
        out["p_boot"] = [min(1.0, 2 * min(np.nanmean(C[:, j] > 0), np.nanmean(C[:, j] < 0))) for j in range(len(cov))]
        out.attrs["boot_reps"] = int(np.isfinite(C).all(axis=1).sum())
        out.attrs["block"] = block
    return out


def auc(y, s) -> float:
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=float)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = stats.rankdata(s)
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def predictability_table(allscan: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """How well does each in-sample statistic rank pairs by out-of-sample behaviour? (AUC)

    Outcome A: the spread with the formation hedge frozen is still stationary
    next year (ADF p <= alpha). Outcome B: no 4-sigma break within a year.
    Computed on the pairs that the trading rules select (EG p <= alpha and a
    bias-corrected half-life of 1-63 days) with at least 200 days of follow-up.
    """
    d = allscan[(allscan["p_eg"] <= alpha) & allscan["half_life_bc"].between(1, 63)
                & (allscan["oos_days"] >= 200)].copy()
    d["stationary_next"] = d["oos_adf_p_fixed"] <= alpha
    d["survives_year"] = ~((d["surv_E_4"] == 1) & (d["surv_T_4"] <= 252))
    feats = {"-log10 EG p-value": -np.log10(d["p_eg"].clip(1e-12)),
             "-log10 Johansen p": -np.log10(d["p_joh"].clip(1e-12)),
             "short half-life": -d["half_life_bc"], "return correlation": d["corr_ret"],
             "small spread sd": -d["spread_sd"], "many zero crossings": d["zero_cross"],
             "stable beta (split-half)": -d["beta_drift"], "small sup-F": -d["sup_f"],
             "low cost/sigma": -d.get("cost_over_sigma", pd.Series(np.nan, index=d.index))}
    rows = []
    for name, s in feats.items():
        rows.append({"feature": name, "AUC stationary next year": auc(d["stationary_next"], s),
                     "AUC no 4-sigma break": auc(d["survives_year"], s)})
    out = pd.DataFrame(rows)
    out.attrs["n"] = len(d)
    out.attrs["base_stationary"] = float(d["stationary_next"].mean())
    out.attrs["base_survive"] = float(d["survives_year"].mean())
    return out
