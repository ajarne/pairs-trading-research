#!/usr/bin/env python3
"""Walk through the whole pipeline for ONE pair, printing every intermediate number.

    python scripts/03_explain_pair.py KO PEP
    python scripts/03_explain_pair.py EWA EWC --formation-end 2015-06-30
    python scripts/03_explain_pair.py XOM CVX --hedge M2

A learning tool: it shows the Engle-Granger and Johansen tests, the OU fit,
the half-life with its confidence interval, the OU-optimal band, the Kalman
fit and the trades in the following six months, and saves a figure to
results/figures/explain_<A>_<B>.png.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hedgeresearch import plotting as P  # noqa: E402
from hedgeresearch.backtest import TradeRules, simulate_pair  # noqa: E402
from hedgeresearch.cointegration import engle_granger_pairs, johansen, johansen_pvalue  # noqa: E402
from hedgeresearch.data import load_panel  # noqa: E402
from hedgeresearch.kalman import fit_kalman, run_kalman  # noqa: E402
from hedgeresearch.ou import fit_ou, half_life_ci  # noqa: E402
from hedgeresearch.thresholds import optimal_entry  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--formation-end", default=None, help="last formation date (default: 126 days before the end)")
    ap.add_argument("--formation", type=int, default=252)
    ap.add_argument("--trading", type=int, default=126)
    ap.add_argument("--hedge", default="static", choices=["static", "M1", "M2"])
    ap.add_argument("--cost-bp", type=float, default=5.0)
    ap.add_argument("--data", default=str(ROOT / "data" / "raw"))
    args = ap.parse_args(argv)

    panel = load_panel(args.data)
    px = panel.adj[[args.a, args.b]].dropna()
    if args.formation_end:
        f1 = int(px.index.searchsorted(pd.Timestamp(args.formation_end), side="right"))
    else:
        f1 = len(px) - args.trading
    f0 = f1 - args.formation
    t1 = min(f1 + args.trading, len(px))
    if f0 < 0:
        sys.exit("not enough history before the formation end date")
    lp = np.log(px)
    F = lp.iloc[f0:f1].to_numpy()
    print(f"\n=== {args.a} / {args.b}: formation {px.index[f0].date()} -> {px.index[f1 - 1].date()}, "
          f"trading -> {px.index[t1 - 1].date()}")

    r = np.diff(F, axis=0)
    print(f"daily-return correlation           : {np.corrcoef(r[:, 0], r[:, 1])[0, 1]:.3f}")
    eg = engle_granger_pairs(F, np.array([0]), np.array([1])).iloc[0]
    print(f"Engle-Granger p ({args.a} on {args.b})     : {eg.p_ab:.4f}")
    print(f"Engle-Granger p ({args.b} on {args.a})     : {eg.p_ba:.4f}")
    print(f"Bonferroni p (2 x min)              : {eg.p_eg:.4f}   -> {'cointegrated' if eg.p_eg <= 0.05 else 'not significant'} at 5%")
    jo = johansen(F, 1)
    print(f"Johansen trace / finite-sample p    : {jo['trace'][0]:.2f} / {johansen_pvalue(jo['trace'][0], len(F))[0]:.4f}")
    print(f"hedge ratio (EG, units of {args.b} per {args.a}): {eg.beta:.3f}   (Johansen: {-jo['vector'][1]:.3f})")

    u = F[:, 0] - eg.alpha - eg.beta * F[:, 1]
    ou = fit_ou(u)
    lo, hi = half_life_ci(u)
    print(f"spread sd (formation)               : {u.std(ddof=1):.4f}  ({100 * u.std(ddof=1):.2f}% of price)")
    print(f"OU half-life: OLS {ou.half_life:.1f} d, Kendall-corrected {ou.half_life_bc:.1f} d, 95% CI [{lo:.1f}, {hi:.1f}]")
    cost_rt = 2 * (args.cost_bp / 1e4) * (1 + abs(eg.beta))
    if np.isfinite(ou.sigma_eq) and ou.sigma_eq > 0:
        zs, fs = optimal_entry(cost_rt / ou.sigma_eq, "mean")
        print(f"cost / sigma_eq = {cost_rt / ou.sigma_eq:.3f}  -> OU-optimal entry band {zs:.2f} sd "
              f"(expected profit {fs * ou.kappa * ou.sigma_eq * 252 * 100:.1f}% of $1 spread notional per year, "
              "if the OU model were exactly right)")

    full = lp.iloc[f0:t1]
    la, lb = full[args.a].to_numpy(), full[args.b].to_numpy()
    nf = f1 - f0
    if args.hedge == "static":
        z = (la - eg.alpha - eg.beta * lb) / u.std(ddof=1)
        beta = np.full(len(z), eg.beta)
    else:
        fit = fit_kalman(la[:nf], lb[:nf], model=args.hedge)
        print(f"Kalman {args.hedge} parameters: " + ", ".join(f"{k}={v:.3g}" for k, v in fit.params.items()))
        out = run_kalman(fit, la, lb)
        z, beta = out["z"], out["beta"]
    pa = px[args.a].iloc[f1:t1].to_numpy()
    pb = px[args.b].iloc[f1:t1].to_numpy()
    rules = TradeRules(entry=2.0, exit=0.0, stop=4.0, lag=1)
    net, gross, trades = simulate_pair(z[nf:], beta[nf:], pa, pb, rules, args.cost_bp / 1e4, args.cost_bp / 1e4)
    print(f"\ntrades in the trading window ({len(trades)}):")
    dates = px.index[f1:t1]
    for tr in trades:
        print(f"  {dates[tr['entry_t']].date()} -> {dates[tr['exit_t']].date()}  "
              f"{'long ' if tr['side'] > 0 else 'short'} spread  z_in={tr['entry_z']:+.2f}  "
              f"net={100 * tr['net']:+.2f}%  ({tr['reason']})")
    print(f"total net P&L on $1 committed: {100 * net.sum():+.2f}%  (gross {100 * gross.sum():+.2f}%)")

    P.setup()
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.2), sharex=True)
    idx = px.index[f0:t1]
    axes[0].plot(idx, np.exp(la - la[0]), color=P.BLUE, label=args.a)
    axes[0].plot(idx, np.exp(lb - lb[0]), color=P.ORANGE, label=args.b)
    axes[0].axvline(px.index[f1], color=P.INK2, lw=0.8)
    axes[0].set_ylabel("growth of $1")
    axes[0].legend(fontsize=7)
    axes[0].set_title(f"{args.a}/{args.b}: formation (left of the line) and trading (right)", fontsize=9)
    axes[1].plot(idx, z, color=P.INK2, lw=1.0)
    for lv, c in [(2, P.RED), (-2, P.RED), (4, P.MUTED), (-4, P.MUTED)]:
        axes[1].axhline(lv, color=c, lw=0.8)
    axes[1].axvline(px.index[f1], color=P.INK2, lw=0.8)
    for tr in trades:
        axes[1].axvspan(dates[tr["entry_t"]], dates[tr["exit_t"]], color=P.GREEN if tr["net"] > 0 else P.RED,
                        alpha=0.12, lw=0)
    axes[1].set_ylabel("z-score")
    fig.tight_layout()
    out = ROOT / "results" / "figures" / f"explain_{args.a}_{args.b}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"\nfigure saved to {out}")


if __name__ == "__main__":
    main()
