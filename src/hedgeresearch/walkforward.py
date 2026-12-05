"""Walk-forward (rolling formation / trading) evaluation of pair strategies.

Every period: (1) the pair scan is computed on the formation window only;
(2) a selection rule picks at most ``n_pairs`` pairs; (3) hedge ratios,
signal standardisation and (for Kalman models) the filter parameters are
estimated on the formation window only; (4) the pairs are traded in the next
``trading`` days with lagged execution, fixed-share positions, costs and
borrow fees; open positions are closed on the last day of the period.
Daily portfolio returns are P&L per dollar of *committed* capital (each of the
``n_pairs`` slots holds $1 whether it trades or not -- Gatev et al. 2006).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .backtest import TradeRules, simulate_pair
from .kalman import fit_kalman, run_kalman
from .multitest import benjamini_hochberg
from .scan import Period
from .thresholds import optimal_entry

__all__ = ["StrategyConfig", "select_pairs", "run_strategy", "StrategyResult"]


@dataclass(frozen=True)
class StrategyConfig:
    name: str
    selection: str = "eg"                  # eg | johansen | distance | corr | random
    p_max: float = 0.05                    # p-value cap for eg/johansen (1.0 = rank only)
    fdr_q: Optional[float] = None          # Benjamini-Hochberg level within the period
    hl_range: Optional[tuple] = (1.0, 63.0)  # bias-corrected half-life window, days
    n_pairs: int = 20
    hedge: str = "static"                  # static | johansen | distance | M1 | M1-chan | M2
    thresholds: str = "fixed"              # fixed | ou_optimal
    rules: TradeRules = field(default_factory=TradeRules)
    cost_bps: Optional[float] = 5.0        # one-way cost per leg; None -> ticker-specific estimates
    borrow_bps: float = 25.0               # annual borrow fee on the short leg
    max_per_ticker: Optional[int] = 3      # concentration limit across selected pairs
    categories: Optional[tuple] = None     # restrict to pair categories
    min_entry: float = 0.75                # floor for OU-optimal bands
    seed: int = 0

    def with_(self, **kw) -> "StrategyConfig":
        return replace(self, **kw)


@dataclass
class StrategyResult:
    config: StrategyConfig
    daily: pd.DataFrame          # columns: net, gross, n_open
    trades: pd.DataFrame
    selections: pd.DataFrame


def select_pairs(scan: pd.DataFrame, cfg: StrategyConfig) -> pd.DataFrame:
    """Apply a selection rule to one period's scan; returns the chosen rows (ranked)."""
    df = scan
    if cfg.categories is not None:
        df = df[df["category"].isin(cfg.categories)]
    if df.empty:
        return df
    rng = np.random.default_rng(cfg.seed + 1000 * int(df["period"].iloc[0]))
    if cfg.selection in ("eg", "johansen"):
        pcol = "p_eg" if cfg.selection == "eg" else "p_joh"
        keep = df[pcol] <= cfg.p_max
        if cfg.fdr_q is not None:
            keep &= benjamini_hochberg(df[pcol].values, cfg.fdr_q)
        if cfg.hl_range is not None:
            lo, hi = cfg.hl_range
            keep &= df["half_life_bc"].between(lo, hi)
        df = df[keep].sort_values([pcol, "half_life_bc"])
    elif cfg.selection == "distance":
        df = df.sort_values("ssd")
    elif cfg.selection == "corr":
        df = df.sort_values("corr_ret", ascending=False)
    elif cfg.selection == "random":
        df = df.iloc[rng.permutation(len(df))]
    else:
        raise ValueError(cfg.selection)
    if cfg.max_per_ticker is None:
        return df.head(cfg.n_pairs)
    chosen, count = [], {}
    for idx, row in zip(df.index, df[["a", "b"]].itertuples(index=False)):
        a, b = row
        if count.get(a, 0) >= cfg.max_per_ticker or count.get(b, 0) >= cfg.max_per_ticker:
            continue
        chosen.append(idx)
        count[a] = count.get(a, 0) + 1
        count[b] = count.get(b, 0) + 1
        if len(chosen) >= cfg.n_pairs:
            break
    return df.loc[chosen]


def _signal(cfg: StrategyConfig, row, la: np.ndarray, lb: np.ndarray, nf: int):
    """Return (z, beta, extra) over formation+trading for one pair; only formation data are used to fit."""
    if cfg.hedge in ("static", "johansen"):
        if cfg.hedge == "static":
            alpha, beta, sd = row.alpha, row.beta, row.spread_sd
        else:
            beta = row.joh_beta
            u = la[:nf] - beta * lb[:nf]
            alpha, sd = u.mean(), u.std(ddof=1)
        z = (la - alpha - beta * lb) / sd
        return z, np.full(len(la), beta), {"kappa": row.kappa, "sigma_eq": row.sigma_eq}
    if cfg.hedge == "distance":
        pa, pb = np.exp(la - la[0]), np.exp(lb - lb[0])
        z = (pa - pb) / row.dist_sd
        return z, np.ones(len(la)), {}
    return _kalman_signal(cfg.hedge, row, la, lb, nf)


KF_CACHE = Path(__file__).resolve().parents[2] / "results" / "cache" / "kf"


def _kalman_signal(model: str, row, la: np.ndarray, lb: np.ndarray, nf: int):
    """Fit the Kalman model on the formation window and filter through the trading window.

    The result depends only on the data and the model -- not on costs or trading
    rules -- so it is memoised on disk; cost and rule variants reuse the fits.
    """
    fingerprint = repr((model, row.a, row.b, int(row.period), len(la), nf, round(float(la[0]), 10),
                        round(float(la[-1]), 10), round(float(lb[0]), 10), round(float(lb[-1]), 10)))
    path = KF_CACHE / (hashlib.sha1(fingerprint.encode()).hexdigest()[:20] + ".npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as d:
            return d["z"], d["beta"], json.loads(str(d["extra"]))
    fit = fit_kalman(la[:nf], lb[:nf], model=model, n_init=40)
    out = run_kalman(fit, la, lb)
    extra = {"kf_loglik": float(fit.loglik), **{f"kf_{k}": float(v) for k, v in fit.params.items()}}
    if model == "M2":
        extra.update({"kappa": float(-np.log(fit.params["phi"])) if fit.params["phi"] > 0 else float("nan"),
                      "sigma_eq": float(fit.spread_sd), "kf_half_life": float(fit.half_life)})
    try:
        KF_CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(path, z=out["z"], beta=out["beta"], extra=json.dumps(extra))
    except OSError:
        pass
    return out["z"], out["beta"], extra


def run_strategy(cfg: StrategyConfig, adj: pd.DataFrame, scans: Dict[int, pd.DataFrame],
                 periods: List[Period], cost_table: Optional[pd.DataFrame] = None) -> StrategyResult:
    """Run one configuration over all periods.

    ``adj`` are adjusted closes (Date x ticker); ``scans`` maps period index to
    the scan table; ``cost_table`` (Date x ticker, one-way proportional costs)
    is used when ``cfg.cost_bps is None``.
    """
    logp = np.log(adj)
    dates = adj.index
    daily_net = pd.Series(0.0, index=dates)
    daily_gross = pd.Series(0.0, index=dates)
    n_open = pd.Series(0.0, index=dates)
    in_sample = pd.Series(False, index=dates)
    all_trades, sel_rows = [], []
    rules = cfg.rules
    for p in periods:
        scan = scans.get(p.k)
        if scan is None or scan.empty:
            continue
        in_sample.iloc[p.f1:p.t1] = True
        sel = select_pairs(scan, cfg)
        nf = p.f1 - p.f0
        for row in sel.itertuples(index=False):
            la = logp[row.a].iloc[p.f0:p.t1].to_numpy()
            lb = logp[row.b].iloc[p.f0:p.t1].to_numpy()
            pa = adj[row.a].iloc[p.f1:p.t1].ffill().to_numpy()
            pb = adj[row.b].iloc[p.f1:p.t1].ffill().to_numpy()
            if np.isnan(pa).any() or np.isnan(pb).any():
                continue
            try:
                z, beta, extra = _signal(cfg, row, la, lb, nf)
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                continue
            zt, bt = z[nf:], beta[nf:]
            if cfg.cost_bps is not None:
                ca = cb = cfg.cost_bps / 1e4
            else:
                ca = float(cost_table[row.a].iloc[p.f1 - 1])
                cb = float(cost_table[row.b].iloc[p.f1 - 1])
            entry = None
            z_star = rules.entry
            if cfg.thresholds == "ou_optimal":
                sig = extra.get("sigma_eq", np.nan)
                b0 = float(bt[0]) if np.isfinite(bt[0]) else row.beta
                if np.isfinite(sig) and sig > 0:
                    c_rt = 2.0 * (ca + abs(b0) * cb)
                    z_star = max(optimal_entry(c_rt / sig, "mean")[0], cfg.min_entry)
                entry = np.full(len(zt), z_star)
            net, gross, trades = simulate_pair(zt, bt, pa, pb, rules, ca, cb, cfg.borrow_bps / 1e4, entry=entry,
                                               pair_id=f"{row.a}-{row.b}")
            idx = dates[p.f1:p.t1]
            daily_net.loc[idx] += net / cfg.n_pairs
            daily_gross.loc[idx] += gross / cfg.n_pairs
            pos_open = np.zeros(len(zt))
            for tr in trades:
                pos_open[tr["entry_t"]:tr["exit_t"]] = 1
                tr.update({"period": p.k, "a": row.a, "b": row.b, "category": row.category, "group": row.group,
                           "entry_date": idx[tr["entry_t"]], "exit_date": idx[tr["exit_t"]],
                           "z_entry_band": z_star})
                all_trades.append(tr)
            n_open.loc[idx] += pos_open
            sel_rows.append({"period": p.k, "a": row.a, "b": row.b, "category": row.category,
                             "group": row.group, "z_star": z_star, "n_trades": len(trades),
                             "pnl_net": float(net.sum()), "pnl_gross": float(gross.sum()),
                             **{k: getattr(row, k) for k in ("p_eg", "half_life_bc", "beta", "spread_sd")
                                if hasattr(row, k)}, **extra})
    daily = pd.DataFrame({"net": daily_net, "gross": daily_gross, "n_open": n_open})[in_sample]
    trades = pd.DataFrame(all_trades)
    return StrategyResult(cfg, daily, trades, pd.DataFrame(sel_rows))
