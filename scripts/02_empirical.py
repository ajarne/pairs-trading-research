#!/usr/bin/env python3
"""Empirical study on the downloaded yfinance panel.

    python scripts/02_empirical.py                 # full study (~20-40 min on 2 cores, minutes with caches)
    python scripts/02_empirical.py --jobs 6        # use more cores
    python scripts/02_empirical.py --data path/to/raw --quick

Writes results/tables/emp_*, results/figures/emp_*, results/numbers.tex and
caches the expensive per-period pair scans and strategy runs in results/cache/.
Run scripts/01_monte_carlo.py first: the Bayes benchmark for persistence uses
the Monte Carlo power estimates in results/tables/mc_power.csv.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hedgeresearch import plotting as P  # noqa: E402
from hedgeresearch.backtest import TradeRules  # noqa: E402
from hedgeresearch.cointegration import engle_granger_pairs  # noqa: E402
from hedgeresearch.data import load_panel, quality_report  # noqa: E402
from hedgeresearch.experiments import empirical as E  # noqa: E402
from hedgeresearch.metrics import summary  # noqa: E402
from hedgeresearch.report import FIGURES, TABLES, df_to_latex, num, pct, set_numbers  # noqa: E402
from hedgeresearch.scan import make_schedule  # noqa: E402
from hedgeresearch.universe import UNIVERSE, all_tickers, asset_class, candidate_pairs, group_of  # noqa: E402

MAIN = ["Distance (GGR)", "Random within-industry", "EG static", "EG static, FDR 10%", "Johansen",
        "EG + Kalman M1", "EG + Kalman M2", "EG + OU-optimal bands"]
CATS = list(E.CATEGORY_ORDER)          # ETF-same-index, ETF-same-sector, ETF-related, Stock-industry
SHORT = {"ETF-same-index": "index", "ETF-same-sector": "sector", "ETF-related": "related", "Stock-industry": "stock"}
CAT_TEX = {"All": "All pairs", "ETF-same-index": "ETFs, same index", "ETF-same-sector": "ETFs, same sector",
           "ETF-related": "ETFs, related", "Stock-industry": "Stocks, same industry", "Mixed": "Mixed"}
NAME_TEX = {"Distance (GGR)": "Distance (GGR)", "Random within-industry": "Random within-group pairs",
            "EG static": "Engle--Granger, static hedge", "EG static, FDR 10%": "Engle--Granger + BH (10\\%)",
            "Johansen": "Johansen", "EG + Kalman M1": "Engle--Granger + Kalman M1",
            "EG + Kalman M2": "Engle--Granger + Kalman M2", "EG + OU-optimal bands": "Engle--Granger + OU bands"}
NAME_FIG = {k: v.replace("--", "–").replace("\\%", "%") for k, v in NAME_TEX.items()}
GROUP_TEX = {"etf:broad_us": "ETF: broad US equity", "etf:sectors": "ETF: US sectors (3 providers)",
             "etf:countries": "ETF: countries / regions", "etf:fixed_income": "ETF: fixed income",
             "etf:commodities": "ETF: commodities", "etf:industries": "ETF: industries",
             "stk:software_hw": "Stocks: software \\& hardware", "stk:telecom_media": "Stocks: telecom \\& media",
             "stk:managed_care": "Stocks: managed care", "stk:reits": "Stocks: REITs",
             "stk:semis": "Stocks: semiconductors", "stk:medtech": "Stocks: medical technology"}


def log(msg):
    print(msg, flush=True)


def pick(df, key_col, key, col, scale=1.0, fmt="{:.1f}"):
    """Formatted single value from a small results table, '--' if absent."""
    try:
        v = float(df.loc[df[key_col] == key, col].iloc[0])
    except (IndexError, KeyError, ValueError, TypeError):
        return "--"
    return fmt.format(scale * v) if np.isfinite(v) else "--"


def ci_cell(v, lo, hi, scale=100.0, fmt="{:.0f}"):
    def f(x):
        if not np.isfinite(x):
            return "--"
        out = fmt.format(scale * x)
        return out[1:] if out.startswith("-") and float(out) == 0 else out
    return f"{f(v)} [{f(lo)}, {f(hi)}]"


def fmt_date(ts) -> str:
    ts = pd.Timestamp(ts)
    return f"{ts.day} {ts.strftime('%B')} {ts.year}"


def mc_power_at(half_life: float, default: float) -> float:
    """Monte Carlo power of the EG-Bonferroni test at a given half-life with one year of data."""
    path = TABLES / "mc_power.csv"
    if not path.exists():
        return default
    pw = pd.read_csv(path)
    g = pw[pw["T"] == 252].set_index("half_life")["power_eg_bonf"]
    return float(g.get(float(half_life), default))


def mc_power_range(default=(0.41, 0.92)):
    """Monte Carlo power of the EG-Bonferroni test at half-lives of 10 and 5 days with one year of data."""
    return mc_power_at(10.0, default[0]), mc_power_at(5.0, default[1])


# ============================================================== figures

def fig_prevalence(prev: pd.DataFrame, dates_of_period: dict):
    fig, ax = plt.subplots(figsize=(7.0, 2.7))
    x = [dates_of_period[k] for k in prev["period"]]
    ax.plot(x, 100 * prev["sig_eg"], color=P.BLUE, label="within-group pairs (real)")
    if "placebo_sig_eg" in prev:
        ax.plot(x, 100 * prev["placebo_sig_eg"], color=P.ORANGE, label="placebo pairs (legs two years apart)")
    ax.axhline(5, color=P.MUTED, lw=0.8, label="nominal 5%")
    ax.set_ylabel("significant at 5%, EG (%)")
    ax.set_title("How many pairs look cointegrated? One-year formation windows (x: start of formation)", fontsize=9)
    ax.legend(fontsize=7, loc="upper right")
    ax.set_ylim(0, 100 * max(0.3, float(np.nanmax(prev[["sig_eg", "placebo_sig_eg"]].to_numpy())) * 1.08))
    fig.tight_layout()
    P.save(fig, FIGURES / "emp_prevalence")


def fig_equity(results, names, highlight):
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    for nm in names:
        if nm not in results or nm in highlight:
            continue
        d = results[nm].daily["net"]
        ax.plot(d.index, d.cumsum(), color=P.GRAY, lw=0.9)
    for nm, c in zip(highlight, P.SERIES):
        d = results[nm].daily["net"]
        ax.plot(d.index, d.cumsum(), color=c, lw=1.4, label=NAME_FIG[nm])
    ax.axhline(0, color=P.INK2, lw=0.8)
    first = results[highlight[0]].daily.index
    ax.set_xlim(first[0], first[-1])
    ax.set_ylabel("cumulative net return\n(per $1 committed, not compounded)")
    ax.set_title("Walk-forward, out-of-sample, after 5 bp costs and borrow fees (grey: other strategies)",
                 fontsize=8.5)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    fig.tight_layout()
    P.save(fig, FIGURES / "emp_equity")


def fig_halflife(sel: pd.DataFrame):
    d = sel.dropna(subset=["half_life", "oos_half_life"])
    d = d[np.isfinite(d["oos_half_life"]) & np.isfinite(d["half_life"])]
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for cat in CATS:
        g = d[d["category"] == cat]
        if len(g):
            ax.scatter(g["half_life"].clip(0.5, 2000), g["oos_half_life"].clip(0.5, 2000), s=6, alpha=0.45,
                       color=P.CATEGORY_COLORS[cat], label=f"{P.CATEGORY_LABELS[cat]} (n={len(g):,})",
                       linewidths=0)
    lims = [0.5, 2000]
    ax.plot(lims, lims, color=P.INK2, lw=0.8)
    ax.text(900, 1300, "45°", color=P.INK2, fontsize=7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("in-sample half-life (days)")
    ax.set_ylabel("next-year half-life, frozen hedge (days)")
    ax.set_title("Selected pairs: mean reversion slows down", fontsize=9)
    ax.legend(fontsize=6.5, loc="upper left", markerscale=2)
    fig.tight_layout()
    P.save(fig, FIGURES / "emp_halflife")
    return len(d)


def fig_survival(curves_sel, curves_all):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, curves, title in [(axes[0], curves_sel, "Pairs passing EG (5%) + half-life filter"),
                              (axes[1], curves_all, "All within-group candidate pairs")]:
        for cat in CATS:
            km = curves.get(cat)
            if km is None or km.empty:
                continue
            ax.step(np.r_[0, km["time"]], 100 * np.r_[1, km["survival"]], where="post",
                    color=P.CATEGORY_COLORS[cat], label=P.CATEGORY_LABELS[cat])
        ax.axhline(50, color=P.MUTED, lw=0.8)
        ax.set_xlabel("trading days after formation")
        ax.set_title(title, fontsize=8.5)
        ax.set_xlim(0, 504)
    axes[0].set_ylabel("no 4\u03c3 divergence yet (%)")
    axes[1].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    P.save(fig, FIGURES / "emp_survival")


def fig_costs(cost_tab: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    show = ["Distance (GGR)", "EG static", "Johansen", "EG + Kalman M1", "EG + Kalman M2", "EG + OU-optimal bands"]
    for ax, col, ylab in [(axes[0], "net_sr", "net Sharpe ratio (annualised)"),
                          (axes[1], "net_ret", "net return (% a year of committed capital)")]:
        piv = cost_tab.pivot(index="cost_bp", columns="strategy", values=col)
        scale = 100.0 if col == "net_ret" else 1.0
        for nm, c in zip(show, P.SERIES):
            if nm in piv:
                ax.plot(piv.index, scale * piv[nm], marker="o", ms=3.0, color=c, label=NAME_FIG[nm])
        ax.axhline(0, color=P.INK2, lw=0.8)
        ax.set_xlabel("one-way cost per leg (bp)")
        ax.set_ylabel(ylab)
    axes[0].set_title("Sharpe ratio", fontsize=9)
    axes[1].set_title("Return", fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=7, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    P.save(fig, FIGURES / "emp_costs")


def fig_pbo(pbo: dict):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ax = axes[0]
    ax.hist(pbo["logits"], bins=40, color=P.BLUE)
    ax.axvline(0, color=P.INK2, lw=0.8)
    ax.set_xlabel("logit of OOS rank of the IS-best configuration")
    ax.set_ylabel("splits")
    ax.set_title(f"CSCV: PBO = {100 * pbo['pbo']:.0f}%", fontsize=9)
    ax = axes[1]
    oos = pbo["oos_of_best"] * np.sqrt(252)
    ax.hist(oos, bins=40, color=P.BLUE)
    ax.axvline(0, color=P.INK2, lw=0.8)
    ax.set_xlabel("out-of-sample Sharpe ratio of the IS-best configuration")
    ax.set_ylabel("splits")
    ax.set_title(f"Below zero in {100 * np.mean(oos < 0):.0f}% of splits", fontsize=9)
    fig.tight_layout()
    P.save(fig, FIGURES / "emp_pbo")


def fig_cases(panel, cases, window=252, step=21):
    logp = panel.logp
    fig, axes = plt.subplots(len(cases), 1, figsize=(7.0, 1.05 * len(cases)), sharex=True)
    for ax, (a, b) in zip(np.atleast_1d(axes), cases):
        if a not in logp or b not in logp:
            ax.set_visible(False)
            continue
        d = logp[[a, b]].dropna()
        dates, ps = [], []
        for end in range(window, len(d), step):
            w = d.iloc[end - window:end].to_numpy()
            r = engle_granger_pairs(w, np.array([0]), np.array([1]))
            dates.append(d.index[end - 1])
            ps.append(r["p_eg"].iloc[0])
        ps = np.clip(ps, 1e-6, 1)
        ax.plot(dates, ps, color=P.BLUE, lw=1.1)
        ax.axhline(0.05, color=P.RED, lw=0.8)
        ax.set_yscale("log")
        ax.set_ylim(1e-5, 2.0)
        ax.set_yticks([1e-4, 1e-2, 1])
        ax.text(0.005, 0.06, f"{a} / {b}", transform=ax.transAxes, fontsize=8, fontweight="bold",
                color=P.INK, va="bottom")
        ax.set_ylabel("EG p-value", fontsize=7)
        ax.set_xlim(logp.index[0], logp.index[-1])
    np.atleast_1d(axes)[0].set_title("Rolling one-year Engle\u2013Granger p-value (red: 5%): cointegration comes and goes",
                                     fontsize=9)
    fig.tight_layout()
    P.save(fig, FIGURES / "emp_cases")


def fig_exit(results, names):
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    reasons = [("convergence", P.BLUE), ("stop_loss", P.ORANGE), ("end_of_period", P.AQUA)]
    x = np.arange(len(names))
    w = 0.26
    for j, (rsn, c) in enumerate(reasons):
        vals = []
        for nm in names:
            tr = results[nm].trades
            yrs = len(results[nm].daily) / 252
            vals.append(tr.loc[tr["reason"] == rsn, "net"].sum() / results[nm].config.n_pairs / yrs * 100
                        if len(tr) else 0)
        ax.bar(x + (j - 1) * w, vals, width=w * 0.92, color=c, label=rsn.replace("_", " "))
    ax.axhline(0, color=P.INK2, lw=0.8)
    ax.set_xticks(x)
    short = {"Distance (GGR)": "Distance\n(GGR)", "Random within-industry": "Random\npairs",
             "EG static": "EG\nstatic", "EG static, FDR 10%": "EG + BH\n(10%)", "Johansen": "Johansen",
             "EG + Kalman M1": "EG +\nKalman M1", "EG + Kalman M2": "EG +\nKalman M2",
             "EG + OU-optimal bands": "EG + OU\nbands"}
    ax.set_xticklabels([short.get(n, n) for n in names], fontsize=7)
    ax.set_ylabel("net P&L contribution\n(% per year of committed capital)")
    ax.set_title("Where the money is made and lost: P&L by exit reason", fontsize=9)
    ax.legend(fontsize=7, ncol=3, loc="lower left")
    fig.tight_layout()
    P.save(fig, FIGURES / "emp_exit")


def fig_pvalues(allscan: pd.DataFrame, placebo: pd.DataFrame):
    """Distribution of p-values: real within-group pairs versus the placebo (empirical null)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    bins = np.linspace(0, 1, 41)
    for ax, col, title in [(axes[0], "p_eg", "Engle\u2013Granger (Bonferroni)"), (axes[1], "p_joh", "Johansen (finite-sample)")]:
        ax.hist(allscan[col].dropna(), bins=bins, density=True, histtype="step", lw=1.6, color=P.BLUE,
                label="real within-group pairs")
        ax.hist(placebo[col].dropna(), bins=bins, density=True, histtype="step", lw=1.6, color=P.ORANGE,
                label="placebo pairs (legs 2 years apart)")
        ax.axvline(0.05, color=P.MUTED, lw=0.8)
        ax.set_xlabel("p-value")
        ax.set_title(title, fontsize=8.5)
    axes[0].set_ylabel("density")
    axes[0].set_ylim(0, 2.6)
    axes[0].annotate("point mass at 1 from\nthe min(1, 2p) correction", xy=(0.97, 2.55), xytext=(0.45, 2.15),
                     fontsize=7, color=P.INK2, arrowprops=dict(arrowstyle="->", color=P.INK2, lw=0.7))
    axes[1].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    P.save(fig, FIGURES / "emp_pvalues")


# ============================================================== tables

def universe_table(adj: pd.DataFrame, never: list) -> dict:
    """Appendix table of the universe; tickers that never enter a formation window are marked."""
    lines = [r"\begingroup\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{0.95}",
             r"\begin{tabular}{p{3.7cm}rrp{8.7cm}}", r"\toprule", r"group & tickers & pairs & members \\",
             r"\midrule"]
    n_t = n_p = 0
    for g, members in UNIVERSE.items():
        m = len(members)
        n_t += m
        n_p += m * (m - 1) // 2
        name = GROUP_TEX.get(g, "Stocks: " + g.split(":", 1)[1].replace("_", " "))
        mem = ", ".join(t + (r"$^\dagger$" if t in never else "") for t in members)
        lines.append(rf"{name} & {m} & {m * (m - 1) // 2} & \raggedright\arraybackslash {{\scriptsize {mem}}} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\endgroup"]
    (TABLES / "universe.tex").write_text("\n".join(lines) + "\n")
    stocks = sum(len(m) for g, m in UNIVERSE.items() if g.startswith("stk:"))
    return {"emp_universe_groups": str(len(UNIVERSE)), "emp_universe_tickers": str(n_t),
            "emp_universe_pairs": f"{n_p:,}", "emp_universe_stocks": str(stocks),
            "emp_universe_etfs": str(n_t - stocks),
            "emp_universe_stock_groups": str(sum(g.startswith("stk:") for g in UNIVERSE)),
            "emp_universe_etf_groups": str(sum(g.startswith("etf:") for g in UNIVERSE))}


# ============================================================== main

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--quick", action="store_true", help="skip the robustness grid and the 2-year formation run")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap replications for rates and survival")
    ap.add_argument("--cox-boot", type=int, default=1000, help="bootstrap replications for the Cox model")
    ap.add_argument("--tag", default="", help="suffix for cache names (use when switching datasets)")
    args = ap.parse_args(argv)
    P.setup()
    TABLES.mkdir(parents=True, exist_ok=True)
    T0 = time.time()
    numbers = {}

    # ---------------------------------------------------------------- data
    log("loading panel")
    panel = load_panel(args.data, start=args.start)
    adj = panel.adj
    log(f"  {adj.shape[1]} tickers, {adj.shape[0]} days, {adj.index[0].date()} -> {adj.index[-1].date()}")
    qr = quality_report(panel)
    qr.to_csv(TABLES / "emp_quality.csv")
    costs = E.build_cost_table(panel)
    cost_by_class = {}
    for t in adj.columns:
        try:
            cls = asset_class(group_of(t))
        except KeyError:
            cls = "other"
        cost_by_class.setdefault(cls, []).append(float(costs[t].median()))

    # ---------------------------------------------------------------- eligibility
    periods = make_schedule(len(adj), formation=252, trading=126, step=126)
    dates_of_period = {p.k: adj.index[p.f0] for p in periods}
    elig = E.eligibility_table(panel, periods)
    elig.to_csv(TABLES / "emp_eligibility.csv", index=False)
    ever = set(" ".join(elig["tickers"]).split())
    never = sorted(set(all_tickers()) - ever)
    et = elig.iloc[::4].copy()
    et["formation"] = [f"{a:%b %Y}" for a in et["formation_start"]]
    df_to_latex(et[["formation", "eligible", "etfs", "stocks", "pairs"]].rename(columns={
        "formation": "formation window starts", "eligible": "eligible tickers", "etfs": "ETFs", "stocks": "stocks",
        "pairs": "candidate pairs"}), TABLES / "emp_eligibility.tex",
        formats={"eligible tickers": num(0), "ETFs": num(0), "stocks": num(0), "candidate pairs": num(0)})
    numbers.update(universe_table(adj, never))
    numbers.update(emp_never_eligible=", ".join(never), emp_n_never_eligible=str(len(never)),
                   emp_n_ever_eligible=str(len(ever)),
                   emp_elig_first=str(int(elig["eligible"].iloc[0])),
                   emp_elig_first_year=f"{elig['formation_start'].iloc[0]:%Y}",
                   emp_elig_last=str(int(elig["eligible"].iloc[-1])),
                   emp_elig_max=str(int(elig["eligible"].max())),
                   emp_pairs_min=f"{int(elig['pairs'].min()):,}", emp_pairs_max=f"{int(elig['pairs'].max()):,}")
    for yr in (2005, 2008, 2013, 2018):
        row = elig[elig["formation_start"].dt.year == yr]
        if len(row):
            numbers[f"emp_elig_y{yr}"] = str(int(row["eligible"].iloc[0]))
    first300 = elig[elig["eligible"] >= 300]
    numbers["emp_elig_three_hundred_year"] = f"{first300['formation_start'].iloc[0]:%Y}" if len(first300) else "--"

    # ---------------------------------------------------------------- scans
    log(f"{len(periods)} periods; scanning")
    scans = E.compute_scans(panel, periods, costs, n_jobs=args.jobs, cache_name=f"scans_F252{args.tag}", log=log)
    scans = {k: E.recategorize(v) for k, v in scans.items()}       # cached scans may carry older labels
    allscan = pd.concat([s for s in scans.values() if not s.empty], ignore_index=True)
    allscan["start"] = allscan["period"].map(dates_of_period)
    log(f"  {len(allscan)} pair-period rows")

    log("placebo and cross-industry scans")
    pl_path = E.CACHE / f"placebo_F252{args.tag}.pkl"
    if pl_path.exists():
        placebo, cross = pd.read_pickle(pl_path)
    else:
        placebo = E.placebo_scan(panel, periods, scans, shift=4, log=log)
        cross = E.cross_group_scan(panel, periods, every=4, log=log)
        pd.to_pickle((placebo, cross), pl_path)
    placebo = E.recategorize(placebo)
    cross_path = E.CACHE / f"cross_F252_screened{args.tag}.pkl"       # cross-industry pairs, same eligibility screen
    if cross_path.exists():
        cross = pd.read_pickle(cross_path)
    else:
        el_by = {int(r.period): r.tickers.split() for r in elig.itertuples()}
        cross = E.cross_group_scan(panel, periods, every=4, log=log, eligible_by_period=el_by)
        pd.to_pickle(cross, cross_path)

    # ---------------------------------------------------------------- prevalence
    power_range = mc_power_range()
    log(f"empirical null (power range {power_range[0]:.2f}-{power_range[1]:.2f})")
    power_low = mc_power_at(20.0, 0.14)
    enull = E.empirical_null_table(allscan, placebo, power_range=power_range, B=args.boot, block=4, power_low=power_low)
    enull.to_csv(TABLES / "emp_empirical_null.csv", index=False)
    en = pd.DataFrame({
        "pairs": [CAT_TEX[c] for c in enull["category"]],
        "real": 100 * enull["real_rate"], "placebo": 100 * enull["placebo_rate"],
        "FDR": [ci_cell(r.fdr_eg, r.fdr_eg_lo95, r.fdr_eg_hi95) for r in enull.itertuples()],
        "genuine/window": [ci_cell(r.true_per_period, r.true_per_period_lo95, r.true_per_period_hi95, 1.0, "{:.1f}")
                           for r in enull.itertuples()],
        "real ": 100 * enull["real_rate_joh"], "placebo ": 100 * enull["placebo_rate_joh"],
        "FDR ": [ci_cell(r.fdr_joh, r.fdr_joh_lo95, r.fdr_joh_hi95) for r in enull.itertuples()],
        "genuine/window ": [ci_cell(r.true_per_period_joh, r.true_per_period_joh_lo95, r.true_per_period_joh_hi95,
                                    1.0, "{:.1f}") for r in enull.itertuples()]})
    tex = df_to_latex(en, TABLES / "emp_empirical_null.tex", formats={"real": num(1), "placebo": num(1),
                                                                       "real ": num(1), "placebo ": num(1)},
                      col_align="lrrrrrrrr")
    tex = tex.replace(r"\toprule", r"\toprule" + "\n" + r" & \multicolumn{4}{c}{Engle--Granger} & "
                      r"\multicolumn{4}{c}{Johansen} \\ \cmidrule(lr){2-5}\cmidrule(lr){6-9}")
    (TABLES / "emp_empirical_null.tex").write_text(tex)
    bay = pd.DataFrame({
        "pairs": [CAT_TEX[c] for c in enull["category"]], "sig. pairs followed": enull["n_sig_followed"],
        "observed": [ci_cell(r.persist_obs, r.persist_obs_lo95, r.persist_obs_hi95, 100, "{:.1f}")
                     for r in enull.itertuples()],
        "size": 100 * enull["placebo_rate"],
        f"power {100 * power_low:.0f}%": 100 * enull["persist_p20"],
        f"power {100 * power_range[0]:.0f}%": 100 * enull["persist_lo"],
        f"power {100 * power_range[1]:.0f}%": 100 * enull["persist_hi"],
        "95% CI": [f"[{100 * r.persist_p20_lo95:.1f}, {100 * r.persist_hi_hi95:.1f}]" for r in enull.itertuples()]})
    btex = df_to_latex(bay, TABLES / "emp_bayes.tex", col_align="lrrrrrrr",
                       formats={"sig. pairs followed": num(0), "size": num(1),
                                **{c: num(1) for c in bay.columns if c.startswith("power")}})
    btex = btex.replace(r"\toprule", r"\toprule" + "\n" + r" & & & \multicolumn{5}{c}{benchmark for perfectly stable "
                        r"relationships} \\ \cmidrule(lr){4-8}")
    (TABLES / "emp_bayes.tex").write_text(btex)

    prev = E.prevalence_by_period(scans, placebo)
    prev.to_csv(TABLES / "emp_prevalence_by_period.csv", index=False)
    rows = []
    for cat in CATS:
        g = allscan[allscan["category"] == cat]
        rows.append({"set": CAT_TEX[cat], "pair-periods": len(g), "EG 5%": (g["p_eg"] <= 0.05).mean(),
                     "Johansen 5%": (g["p_joh"] <= 0.05).mean(), "EG 1%": (g["p_eg"] <= 0.01).mean(),
                     "pi0": E.storey_pi0(g["p_joh"].dropna().values)})
    rows.append({"set": "All within-group pairs", "pair-periods": len(allscan),
                 "EG 5%": (allscan["p_eg"] <= 0.05).mean(), "Johansen 5%": (allscan["p_joh"] <= 0.05).mean(),
                 "EG 1%": (allscan["p_eg"] <= 0.01).mean(), "pi0": E.storey_pi0(allscan["p_joh"].dropna().values)})
    rows.append({"set": "Placebo pairs (legs two years apart)", "pair-periods": len(placebo),
                 "EG 5%": (placebo["p_eg"] <= 0.05).mean(), "Johansen 5%": (placebo["p_joh"] <= 0.05).mean(),
                 "EG 1%": (placebo["p_eg"] <= 0.01).mean(), "pi0": E.storey_pi0(placebo["p_joh"].dropna().values)})
    if not cross.empty:
        rows.append({"set": "Stocks, different industries", "pair-periods": len(cross),
                     "EG 5%": (cross["p_eg"] <= 0.05).mean(), "Johansen 5%": np.nan,
                     "EG 1%": (cross["p_eg"] <= 0.01).mean(), "pi0": np.nan})
    prev_tab = pd.DataFrame(rows)
    prev_tab.to_csv(TABLES / "emp_prevalence.csv", index=False)
    pt = prev_tab.rename(columns={"set": "pairs", "pair-periods": "pair-periods", "EG 5%": r"EG 5\%",
                                  "Johansen 5%": r"Johansen 5\%", "EG 1%": r"EG 1\%", "pi0": r"$\hat\pi_0$ (Johansen)"})
    df_to_latex(pt, TABLES / "emp_prevalence.tex", header_escape=False,
                formats={"pair-periods": num(0), r"EG 5\%": pct(1), r"Johansen 5\%": pct(1), r"EG 1\%": pct(1),
                         r"$\hat\pi_0$ (Johansen)": num(2)})
    cmp_ = E.same_period_comparison(allscan, placebo, cross)
    cmp_.to_csv(TABLES / "emp_cross_compare.csv", index=False)
    bhc = E.bh_composition(scans)
    bhc.to_csv(TABLES / "emp_bh_composition.csv", index=False)
    bhp = E.bh_on_placebo(placebo)
    bhp.to_csv(TABLES / "emp_bh_placebo.csv", index=False)
    fig_prevalence(prev, dates_of_period)
    fig_pvalues(allscan, placebo)

    # ---------------------------------------------------------------- persistence & half-lives
    pers = E.persistence_table(allscan)
    pers.to_csv(TABLES / "emp_persistence.csv", index=False)
    ptab = pers.copy()
    ptab["category"] = ptab["category"].map(CAT_TEX)
    df_to_latex(ptab.rename(columns={"category": "pairs", "n": "pair-periods", "is_rate": "sig.",
                                     "oos_rate_given_sig": "sig. next $|$ sig.",
                                     "oos_rate_given_not": "sig. next $|$ not sig.",
                                     "oos_rate_uncond": "sig. next (all)",
                                     "fixed_hedge_stationary_given_sig": "frozen spread stationary $|$ sig."}),
                TABLES / "emp_persistence.tex", header_escape=False,
                formats={"pair-periods": num(0), "sig.": pct(1), "sig. next $|$ sig.": pct(1),
                         "sig. next $|$ not sig.": pct(1), "sig. next (all)": pct(1),
                         "frozen spread stationary $|$ sig.": pct(1)})
    allscan["selected"] = (allscan["p_eg"] <= 0.05) & allscan["half_life_bc"].between(1, 63)
    sel = allscan[allscan["selected"]]
    n_hl_finite = fig_halflife(sel)
    # like-for-like with the simulation: full-year follow-up, infinite next-year half-lives kept (b >= 1)
    full = sel[sel["oos_days"] >= 252]
    hl_ratio = (full["oos_half_life"] / full["half_life_bc"]).dropna()
    hl_ratio_raw = (full["oos_half_life"] / full["half_life"]).dropna()
    sd_ratio = full["oos_sd_ratio"].dropna()
    n_inf_hl = int(np.isinf(full["oos_half_life"]).sum())

    # ---------------------------------------------------------------- survival
    log("survival")
    curves_sel, med_sel, lr_sel = E.km_by(sel, "category")
    curves_all, med_all, lr_all = E.km_by(allscan, "category")
    fig_survival(curves_sel, curves_all)
    km_rows = []
    for nm, frame, med in [("selected", sel, med_sel), ("all", allscan, med_all)]:
        for cat in CATS:
            g = frame[frame["category"] == cat].dropna(subset=["surv_T_4", "surv_E_4"])
            if g.empty:
                continue
            s_at = E.kaplan_meier(g["surv_T_4"], g["surv_E_4"], times=[126, 252, 504])["survival"].to_numpy()
            km_rows.append({"set": nm, "category": cat, "n": len(g), "S(126)": s_at[0], "S(252)": s_at[1],
                            "S(504)": s_at[2], "median (days)": med.get(cat, np.nan)})
    km_tab = pd.DataFrame(km_rows)
    km_tab.to_csv(TABLES / "emp_survival.csv", index=False)
    kt = km_tab.copy()
    kt["set"] = kt["set"].map({"selected": "selected", "all": "all candidates"})
    kt["category"] = kt["category"].map(CAT_TEX)
    df_to_latex(kt.rename(columns={"set": "pairs", "category": "category", "n": "pair-periods",
                                   "S(126)": "$S(126)$", "S(252)": "$S(252)$", "S(504)": "$S(504)$",
                                   "median (days)": "median (days)"}),
                TABLES / "emp_survival.tex", header_escape=False, col_align="llrrrrr",
                formats={"pair-periods": num(0), "$S(126)$": pct(0), "$S(252)$": pct(0), "$S(504)$": pct(0),
                         "median (days)": lambda v: "$>$504" if not np.isfinite(v) else f"{v:.0f}"})
    contrast = {}
    for nm, frame in [("stock", allscan[allscan["category"] == "Stock-industry"]), ("all", allscan)]:
        contrast[nm] = E.survival_contrast(frame, "selected", B=args.boot, block=6)
    pd.DataFrame([{"set": k, **v} for k, v in contrast.items()]).to_csv(TABLES / "emp_survival_contrast.csv",
                                                                        index=False)
    # what share of false discoveries would reproduce the observed survival of selected stock pairs, given the
    # Monte Carlo survival of selected unrelated pairs and of selected, perfectly stable pairs?
    mcs_path = TABLES / "mc_survival.csv"
    row = km_tab[(km_tab["set"] == "selected") & (km_tab["category"] == "Stock-industry")]
    if mcs_path.exists() and len(row):
        mcs = pd.read_csv(mcs_path).set_index("design")["S252"]
        s_emp = float(row["S(252)"].iloc[0])
        fs = [(mcs[g] - s_emp) / (mcs[g] - mcs[n]) for n in ("null, Gaussian", "null, GARCH-t")
              for g in ("cointegrated, HL=5", "cointegrated, HL=10") if n in mcs and g in mcs]
        if fs:
            numbers.update(emp_impl_fdr_lo=f"{100 * min(fs):.0f}", emp_impl_fdr_hi=f"{100 * max(fs):.0f}")
    lr_rows = [{"set": nm, "chi2": lr["chi2"], "df": lr["df"], "pvalue": lr["pvalue"]}
               for nm, lr in (("selected", lr_sel), ("all", lr_all)) if lr is not None]
    pd.DataFrame(lr_rows).to_csv(TABLES / "emp_logrank.csv", index=False)
    log("cox model (block bootstrap)")
    cox = None
    try:
        cox = E.cox_table(sel, B=args.cox_boot, block=6)
        cox.to_csv(TABLES / "emp_cox.csv")
        nice = {"neg_log_p": "$-\\log_{10}$ EG $p$-value", "log_hl": "log half-life", "log_spread_sd": "log spread sd",
                "corr_ret": "return correlation", "beta_drift": "split-half hedge-ratio change",
                "log_sup_f": "log(1 + sup-$F$)", "abs_log_beta": "$|\\log$ hedge ratio$|$",
                "zero_cross": "zero crossings", "same_index": "ETFs, same index",
                "same_sector": "ETFs, same sector", "etf_related": "ETFs, related"}
        ct = cox.reset_index().rename(columns={"index": "covariate"})
        ct["covariate"] = ct["covariate"].map(nice)
        ct["model 95% CI"] = [f"[{lo:.2f}, {hi:.2f}]" for lo, hi in zip(ct["hr_lo95"], ct["hr_hi95"])]
        ct["bootstrap 95% CI"] = [f"[{lo:.2f}, {hi:.2f}]" for lo, hi in zip(ct["hr_lo95_boot"], ct["hr_hi95_boot"])]
        df_to_latex(ct[["covariate", "hazard_ratio", "model 95% CI", "bootstrap 95% CI", "p_boot"]].rename(
            columns={"hazard_ratio": "hazard ratio", "model 95% CI": r"model 95\% CI",
                     "bootstrap 95% CI": r"block-bootstrap 95\% CI", "p_boot": "bootstrap $p$"}),
            TABLES / "emp_cox.tex", header_escape=False,
            formats={"hazard ratio": num(2), "bootstrap $p$": lambda v: f"{v:.2f}" if v >= 0.01 else "$<$0.01",
                     "covariate": str})
    except Exception as exc:  # pragma: no cover
        log(f"  cox failed: {exc}")
    pred = E.predictability_table(allscan)
    pred.to_csv(TABLES / "emp_auc.csv", index=False)
    auc_names = {"-log10 EG p-value": "small EG $p$-value", "-log10 Johansen p": "small Johansen $p$-value",
                 "short half-life": "short half-life", "return correlation": "high return correlation",
                 "small spread sd": "small spread sd", "many zero crossings": "many zero crossings",
                 "stable beta (split-half)": "stable hedge ratio (split halves)", "small sup-F": "small sup-$F$",
                 "low cost/sigma": "low cost / $\\sigma_{eq}$"}
    pred_t = pred.copy()
    pred_t["feature"] = pred_t["feature"].map(auc_names)
    df_to_latex(pred_t.rename(columns={"feature": "in-sample statistic",
                                     "AUC stationary next year": "stationary next year",
                                     "AUC no 4-sigma break": r"no 4$\sigma$ break within a year"}),
                TABLES / "emp_auc.tex", header_escape=False,
                formats={"stationary next year": num(3), r"no 4$\sigma$ break within a year": num(3),
                         "in-sample statistic": str})

    # ---------------------------------------------------------------- strategies
    log("strategies")
    suite = E.strategy_suite(5.0)
    results = E.run_many(suite, adj, scans, periods, costs, n_jobs=args.jobs, log=log, cache_tag=f'F252{args.tag}')
    for r in results.values():
        r.trades = E.recategorize(r.trades)
    ev = pd.DataFrame([E.evaluate(results[c.name]) for c in suite])
    ev.to_csv(TABLES / "emp_strategies.csv", index=False)
    tab = ev[["strategy", "gross_sr", "net_ret", "net_sr", "sr_lo", "sr_hi", "t_nw", "max_dd", "trades_per_year",
              "win_rate", "share_stop", "avg_days"]].copy()
    tab["strategy"] = tab["strategy"].map(NAME_TEX)
    tab["ci"] = [f"[{lo:.2f}, {hi:.2f}]" for lo, hi in zip(tab["sr_lo"], tab["sr_hi"])]
    df_to_latex(tab[["strategy", "gross_sr", "net_ret", "net_sr", "ci", "t_nw", "max_dd", "trades_per_year",
                     "win_rate", "share_stop", "avg_days"]].rename(columns={
                    "gross_sr": "SR gross", "net_ret": r"net ret. (\%)", "net_sr": "SR net", "ci": r"95\% CI",
                    "t_nw": "$t$ (NW)", "max_dd": r"max DD (\%)", "trades_per_year": "trades/yr",
                    "win_rate": r"win (\%)", "share_stop": r"stops (\%)", "avg_days": "days"}),
                TABLES / "emp_strategies.tex", header_escape=False,
                formats={"strategy": str, "SR gross": num(2), r"net ret. (\%)": pct(2), "SR net": num(2),
                         r"95\% CI": str, "$t$ (NW)": num(2), r"max DD (\%)": pct(1), "trades/yr": num(0),
                         r"win (\%)": pct(0), r"stops (\%)": pct(0), "days": num(0)})
    fig_equity(results, MAIN, ["Distance (GGR)", "EG static", "EG + Kalman M2", "Random within-industry"])
    fig_exit(results, MAIN)
    for nm in MAIN:
        results[nm].trades.to_csv(TABLES / f"trades_{nm.replace(' ', '_').replace(',', '').replace('+', 'plus')}.csv.gz",
                                  index=False)

    # by category: category-level P&L from trades
    cat_rows = []
    for nm in ["EG static", "Distance (GGR)", "EG + Kalman M2"]:
        tr = results[nm].trades
        yrs = len(results[nm].daily) / 252
        for cat in CATS:
            g = tr[tr["category"] == cat]
            cat_rows.append({"strategy": nm, "category": cat, "trades": len(g),
                             "gross %/yr": g["gross"].sum() / results[nm].config.n_pairs / yrs,
                             "net %/yr": g["net"].sum() / results[nm].config.n_pairs / yrs,
                             "win": (g["net"] > 0).mean() if len(g) else np.nan,
                             "stops": (g["reason"] == "stop_loss").mean() if len(g) else np.nan,
                             "avg net/trade (bp)": g["net"].mean() * 1e4 if len(g) else np.nan})
    cat_tab = pd.DataFrame(cat_rows)
    cat_tab.to_csv(TABLES / "emp_by_category.csv", index=False)
    cbt = cat_tab.copy()
    cbt["strategy"] = cbt["strategy"].map(NAME_TEX)
    cbt["category"] = cbt["category"].map(CAT_TEX)
    df_to_latex(cbt.rename(columns={"gross %/yr": r"gross (\%/yr)", "net %/yr": r"net (\%/yr)",
                                    "win": r"win (\%)", "stops": r"stops (\%)",
                                    "avg net/trade (bp)": "net/trade (bp)"}),
                TABLES / "emp_by_category.tex", header_escape=False,
                formats={"strategy": str, "category": str, "trades": num(0), r"gross (\%/yr)": pct(2),
                         r"net (\%/yr)": pct(2), r"win (\%)": pct(0), r"stops (\%)": pct(0),
                         "net/trade (bp)": num(1)}, col_align="llrrrrrr")

    # sub-periods
    sub_rows = []
    cuts = [("2001-2007", "2001-01-01", "2007-12-31"), ("2008-2012", "2008-01-01", "2012-12-31"),
            ("2013-2019", "2013-01-01", "2019-12-31"), ("2020-2026", "2020-01-01", "2026-12-31")]
    for nm in MAIN:
        r = {"strategy": nm}
        for lab, a, b in cuts:
            x = results[nm].daily["net"].loc[a:b]
            r[lab] = summary(x).get("sharpe", np.nan) if len(x) > 60 else np.nan
        sub_rows.append(r)
    sub_tab = pd.DataFrame(sub_rows)
    sub_tab.to_csv(TABLES / "emp_subperiods.csv", index=False)
    st_ = sub_tab.copy()
    st_["strategy"] = st_["strategy"].map(NAME_TEX)
    df_to_latex(st_.rename(columns={lab: lab.replace("-", "--") for lab, _, _ in cuts}), TABLES / "emp_subperiods.tex",
                header_escape=False, formats={"strategy": str, **{lab.replace("-", "--"): num(2) for lab, _, _ in cuts}})

    # ---------------------------------------------------------------- cost sensitivity & execution lag
    log("cost sensitivity")
    cost_rows = []
    for cbp in [0.0, 2.0, 10.0, 20.0]:
        res_c = E.run_many(E.strategy_suite(cbp), adj, scans, periods, costs, n_jobs=args.jobs, log=log,
                           cache_tag=f'F252{args.tag}')
        for nm, r in res_c.items():
            s_ = summary(r.daily["net"])
            cost_rows.append({"cost_bp": cbp, "strategy": nm, "net_sr": s_.get("sharpe"), "net_ret": s_.get("ann_return"),
                              "net_vol": s_.get("ann_vol")})
    for nm, r in results.items():
        s_ = summary(r.daily["net"])
        cost_rows.append({"cost_bp": 5.0, "strategy": nm, "net_sr": s_.get("sharpe"), "net_ret": s_.get("ann_return"),
                          "net_vol": s_.get("ann_vol")})
    res_est = E.run_many([c.with_(cost_bps=None, name=c.name) for c in E.strategy_suite(5.0)], adj, scans, periods,
                         costs, n_jobs=args.jobs, log=log, cache_tag=f'F252{args.tag}')
    cost_tab = pd.DataFrame(cost_rows).sort_values(["strategy", "cost_bp"])
    est_rows = [{"strategy": nm, "net_sr_est_costs": summary(r.daily["net"]).get("sharpe"),
                 "net_ret_est_costs": summary(r.daily["net"]).get("ann_return")} for nm, r in res_est.items()]
    est_tab = pd.DataFrame(est_rows)
    cost_tab.to_csv(TABLES / "emp_costs.csv", index=False)
    est_tab.to_csv(TABLES / "emp_costs_estimated.csv", index=False)
    slopes = {nm: np.polyfit(g["cost_bp"], g["net_ret"], 1)[0] for nm, g in cost_tab.groupby("strategy")}
    sr_slopes = {nm: np.polyfit(g["cost_bp"], g["net_sr"], 1)[0] for nm, g in cost_tab.groupby("strategy")}
    piv = cost_tab.pivot(index="strategy", columns="cost_bp", values="net_sr").reindex(MAIN)
    piv.columns = [f"{c:g} bp" for c in piv.columns]
    piv = piv.join(est_tab.set_index("strategy")["net_sr_est_costs"].rename("est. spread"))
    piv["ret/bp"] = [100 * slopes[nm] for nm in piv.index]
    pc = piv.reset_index()
    pc["strategy"] = pc["strategy"].map(NAME_TEX)
    df_to_latex(pc.rename(columns={"ret/bp": r"$\Delta$ret./bp (\%)"}), TABLES / "emp_costs.tex", header_escape=False,
                formats={"strategy": str, **{c: num(2) for c in piv.columns if c != "ret/bp"},
                         r"$\Delta$ret./bp (\%)": num(3)})
    fig_costs(cost_tab)

    lag0 = E.run_many([E.strategy_suite(5.0)[2].with_(name="EG static, lag 0",
                                                      rules=TradeRules(entry=2.0, exit=0.0, stop=4.0, lag=0)),
                       E.strategy_suite(5.0)[0].with_(name="Distance, lag 0",
                                                      rules=TradeRules(entry=2.0, exit=0.0, stop=4.0, lag=0))],
                      adj, scans, periods, costs, n_jobs=args.jobs, log=log, cache_tag=f'F252{args.tag}')

    # ---------------------------------------------------------------- overfitting: DSR and PBO
    dsr_eg = pbo = dsr_best = grid_best_sr = None
    dsr_rows = []
    if not args.quick:
        log("robustness grid (for DSR / PBO)")
        grid = E.robustness_grid(5.0)
        res_grid = E.run_many(grid, adj, scans, periods, costs, n_jobs=args.jobs, log=lambda m: None,
                              cache_tag=f'F252{args.tag}')
        grid_ev = pd.DataFrame([{"config": k, **{kk: vv for kk, vv in summary(r.daily["net"]).items()
                                                 if kk in ("sharpe", "ann_return", "max_dd")}}
                                for k, r in res_grid.items()])
        grid_ev.to_csv(TABLES / "emp_grid.csv", index=False)
        parts = grid_ev["config"].str.extract(r"g_e(?P<entry>[\d.]+)_x(?P<exit>[\d.]+)_s(?P<stop>[\w.]+)_n(?P<n>\d+)_h(?P<hl>[\d.]+)")
        ge = pd.concat([grid_ev, parts], axis=1)
        frows = []
        for fac, label in [("entry", "entry band (sd)"), ("exit", "exit band (sd)"), ("stop", "stop-loss (sd)"),
                           ("n", "number of pairs"), ("hl", "max half-life (days)")]:
            for lev, g in ge.groupby(fac):
                frows.append({"factor": label, "level": "none" if lev == "inf" else lev,
                              "mean net Sharpe": g["sharpe"].mean(), "positive": f"{int((g['sharpe'] > 0).sum())} of {len(g)}"})
        gf = pd.DataFrame(frows)
        gf.to_csv(TABLES / "emp_grid_factors.csv", index=False)
        df_to_latex(gf, TABLES / "emp_grid_factors.tex", formats={"mean net Sharpe": num(2)}, col_align="llrr")
        trials = {**results, **res_grid}
        uniq = E.unique_trials(trials)
        best_name = grid_ev.sort_values("sharpe", ascending=False)["config"].iloc[0]
        grid_best_sr = float(grid_ev["sharpe"].max())
        dsr_best = E.deflated_sharpe(trials, best_name)
        dsr_eg = E.deflated_sharpe(trials, "EG static")
        for nm in MAIN:
            d_ = E.deflated_sharpe(trials, nm)
            dsr_rows.append({"which": nm, "sr_ann": d_["sr_ann"], "dsr": d_["dsr"]})
        dsr_rows.append({"which": "best grid configuration", "sr_ann": dsr_best["sr_ann"], "dsr": dsr_best["dsr"]})
        dt_ = pd.DataFrame(dsr_rows)
        dt_.to_csv(TABLES / "emp_dsr.csv", index=False)
        dt2 = dt_.copy()
        dt2["which"] = dt2["which"].map(lambda k: NAME_TEX.get(k, k))
        df_to_latex(dt2.rename(columns={"which": "strategy", "sr_ann": "net Sharpe ratio", "dsr": "DSR"}),
                    TABLES / "emp_dsr.tex", formats={"strategy": str, "net Sharpe ratio": num(2), "DSR": num(3)})
        pbo = E.pbo_of(res_grid, S=16)
        fig_pbo(pbo)
        numbers.update(emp_grid_n=str(len(grid_ev)), emp_grid_n_positive=str(int((grid_ev["sharpe"] > 0).sum())),
                       emp_trials_unique=str(len(uniq)), emp_trials_total=str(len(trials)),
                       emp_dsr_main_max=f"{max(r['dsr'] for r in dsr_rows[:-1]):.3f}",
                       emp_pbo_oos_median=f"{np.median(pbo['oos_of_best']) * np.sqrt(252):.2f}")

    # ---------------------------------------------------------------- 2-year formation
    f504 = {}
    if not args.quick:
        log("2-year formation windows")
        periods504 = make_schedule(len(adj), formation=504, trading=126, step=126)
        scans504 = E.compute_scans(panel, periods504, costs, n_jobs=args.jobs,
                                   cache_name=f"scans_F504{args.tag}", log=log)
        scans504 = {k: E.recategorize(v) for k, v in scans504.items()}
        res504 = E.run_many([c for c in E.strategy_suite(5.0) if c.name in ("Distance (GGR)", "EG static", "Johansen",
                                                                             "EG + Kalman M2")],
                            adj, scans504, periods504, costs, n_jobs=args.jobs, log=log, cache_tag=f'F504{args.tag}')
        all504 = pd.concat([s for s in scans504.values() if not s.empty], ignore_index=True)
        pers504 = E.persistence_table(all504)
        pers504.to_csv(TABLES / "emp_persistence_F504.csv", index=False)
        f504 = {nm: summary(r.daily["net"]) for nm, r in res504.items()}
        pd.DataFrame([{"strategy": k, **v} for k, v in f504.items()]).to_csv(TABLES / "emp_strategies_F504.csv",
                                                                            index=False)
        numbers.update(emp_persist_fivezerofour=pick(pers504, "category", "All", "oos_rate_given_sig", 100),
                       emp_sig_fivezerofour=pick(pers504, "category", "All", "is_rate", 100))

    # ---------------------------------------------------------------- case studies
    cases = [("XOM", "CVX"), ("KO", "PEP"), ("EWA", "EWC"), ("GLD", "GDX"), ("XLE", "VDE")]
    fig_cases(panel, cases)

    # ---------------------------------------------------------------- numbers for the paper
    def evrow(nm, col):
        try:
            return float(ev.loc[ev["strategy"] == nm, col].iloc[0])
        except (IndexError, KeyError):
            return np.nan

    def rate(df, col="p_eg", a=0.05):
        return f"{100 * (df[col] <= a).mean():.1f}"

    bh = prev[["bh_eg", "bh_joh"]]
    bh_eg = bhc[bhc["test"] == "p_eg"]
    bh_jo = bhc[bhc["test"] == "p_joh"]

    def redetect(frame, cat):
        f, r = frame[f"{cat}|followed"].sum(), frame[f"{cat}|redetected"].sum()
        return f"{100 * r / f:.0f}" if f else "--"

    stock_sel = sel[sel["category"] == "Stock-industry"]
    man = panel.manifest or {}
    retrieved = man.get("created_utc") or man.get("fetched_utc")
    numbers.update(
        emp_retrieved=fmt_date(pd.Timestamp(str(retrieved)[:10])) if retrieved else "--",
        emp_n_tickers=str(adj.shape[1]), emp_first=fmt_date(adj.index[0]), emp_last=fmt_date(adj.index[-1]),
        emp_n_days=f"{adj.shape[0]:,}", emp_first_trade=fmt_date(adj.index[periods[0].f1]),
        emp_n_periods=str(len(periods)), emp_pairs_per_period=f"{len(allscan) / allscan['period'].nunique():,.0f}",
        emp_n_pair_periods=f"{len(allscan):,}",
        emp_sig_eg=rate(allscan), emp_sig_joh=rate(allscan, "p_joh"),
        emp_placebo_eg=rate(placebo), emp_placebo_joh=rate(placebo, "p_joh"),
        emp_cross_eg=rate(cross) if not cross.empty else "--",
        emp_placebo_periods=str(placebo["period"].nunique()), emp_cross_periods=str(cross["period"].nunique()),
        emp_cross_pairs=f"{len(cross) // max(cross['period'].nunique(), 1):,}",
        emp_prev_corr=f"{prev[['sig_eg', 'placebo_sig_eg']].dropna().corr().iloc[0, 1]:.2f}",
        emp_prev_placebo_max=f"{100 * prev['placebo_sig_eg'].max():.1f}",
        emp_prev_real_max=f"{100 * prev['sig_eg'].max():.1f}",
        emp_bh_mean=f"{bh['bh_eg'].mean():.1f}", emp_bh_zero=f"{100 * (bh['bh_eg'] == 0).mean():.0f}",
        emp_bh_joh_mean=f"{bh['bh_joh'].mean():.1f}",
        emp_bh_placebo_mean=f"{bhp['bh_p_eg'].mean():.1f}",
        emp_bh_placebo_any=f"{100 * (bhp['bh_p_eg'] > 0).mean():.0f}",
        emp_bh_placebo_joh_mean=f"{bhp['bh_p_joh'].mean():.1f}",
        emp_bh_redetect_all=f"{100 * bh_eg['n_redetected'].sum() / max(bh_eg['n_followed'].sum(), 1):.0f}",
        emp_bh_redetect_joh=f"{100 * bh_jo['n_redetected'].sum() / max(bh_jo['n_followed'].sum(), 1):.0f}",
        emp_persist_all=pick(pers, "category", "All", "oos_rate_given_sig", 100),
        emp_persist_not=pick(pers, "category", "All", "oos_rate_given_not", 100),
        emp_persist_uncond=pick(pers, "category", "All", "oos_rate_uncond", 100),
        emp_fixed_stat_all=pick(pers, "category", "All", "fixed_hedge_stationary_given_sig", 100),
        emp_hl_ratio_median=f"{hl_ratio.median():.1f}", emp_hl_ratio_median_raw=f"{hl_ratio_raw.median():.1f}",
        emp_sd_ratio_median=f"{sd_ratio.median():.2f}",
        emp_hl_is_median=f"{full['half_life_bc'].median():.1f}",
        emp_hl_is_median_raw=f"{full['half_life'].median():.1f}",
        emp_hl_oos_median=f"{full['oos_half_life'].dropna().median():.1f}",
        emp_n_full=f"{len(full):,}", emp_n_inf_hl=f"{n_inf_hl:,}",
        emp_n_selected=f"{len(sel):,}", emp_n_selected_stock=f"{len(stock_sel):,}",
        emp_n_hl_finite=f"{n_hl_finite:,}",
        emp_auc_p=pick(pred, "feature", "-log10 EG p-value", "AUC stationary next year", 1, "{:.2f}"),
        emp_auc_best=f"{pred['AUC stationary next year'].max():.2f}",
        emp_auc_best_feature=pred.sort_values('AUC stationary next year', ascending=False)['feature'].iloc[0],
        emp_pizero_joh=pick(enull, "category", "All", "pi0_joh", 1, "{:.2f}"),
        emp_pizero_joh_placebo=pick(enull, "category", "All", "pi0_joh_placebo", 1, "{:.2f}"),
        emp_power_lo=f"{100 * power_range[0]:.0f}", emp_power_hi=f"{100 * power_range[1]:.0f}",
        emp_boot=f"{args.boot:,}", emp_cox_boot=str(args.cox_boot),
        emp_grid_best_sr=f"{grid_best_sr:.2f}" if grid_best_sr is not None else "--",
        emp_dsr_best=f"{dsr_best['dsr']:.3f}" if dsr_best is not None else "--",
    )
    # empirical null and Bayes benchmark, by category
    for key, cat in [("all", "All")] + [(SHORT[c], c) for c in CATS]:
        for col, nm, sc_, fm in [("fdr_eg", "fdr", 100, "{:.0f}"), ("fdr_joh", "fdrjoh", 100, "{:.0f}"),
                                 ("real_rate", "realrate", 100, "{:.1f}"), ("placebo_rate", "plrate", 100, "{:.1f}"),
                                 ("real_rate_joh", "realjoh", 100, "{:.1f}"), ("placebo_rate_joh", "pljoh", 100, "{:.1f}"),
                                 ("true_per_period", "truedisc", 1, "{:.0f}"),
                                 ("true_per_period_joh", "truediscjoh", 1, "{:.0f}"),
                                 ("persist_p20", "bayesp", 100, "{:.1f}"),
                                 ("persist_obs", "persist", 100, "{:.1f}"), ("persist_lo", "bayeslo", 100, "{:.1f}"),
                                 ("persist_hi", "bayeshi", 100, "{:.1f}")]:
            numbers[f"emp_{nm}_{key}"] = pick(enull, "category", cat, col, sc_, fm)
            if f"{col}_lo95" in enull:
                numbers[f"emp_{nm}lo_{key}"] = pick(enull, "category", cat, f"{col}_lo95", sc_, fm)
                numbers[f"emp_{nm}hi_{key}"] = pick(enull, "category", cat, f"{col}_hi95", sc_, fm)
        numbers[f"emp_followed_{key}"] = pick(enull, "category", cat, "n_sig_followed", 1, "{:,.0f}")
        numbers[f"emp_bayesci_lo_{key}"] = pick(enull, "category", cat, "persist_lo_lo95", 100)
        numbers[f"emp_bayesci_hi_{key}"] = pick(enull, "category", cat, "persist_hi_hi95", 100)
    numbers["emp_truedisc_index"] = pick(enull, "category", "ETF-same-index", "true_per_period", 1, "{:.1f}")
    r_ = enull[enull["category"] == "ETF-same-index"]
    if len(r_):
        f_, pw_, sz_ = (float(r_[c].iloc[0]) for c in ("fdr_eg", "real_rate", "placebo_rate"))
        numbers["emp_bayesown_index"] = f"{100 * ((1 - f_) * pw_ + f_ * sz_):.1f}"
    numbers["emp_power_twenty"] = f"{100 * power_low:.0f}"
    # the false discovery rate before and after 2013 (trading windows starting up to / after 2012), with intervals
    tstart = {p.k: adj.index[p.f1] for p in periods}
    for lab, cond in (("early", lambda y: y <= 2012), ("late", lambda y: y >= 2013)):
        ks = [k for k, d0 in tstart.items() if cond(d0.year) and k in set(placebo["period"])]
        sub_en = E.empirical_null_table(allscan[allscan["period"].isin(ks)], placebo[placebo["period"].isin(ks)],
                                        power_range=power_range, B=max(args.boot // 2, 200), block=4,
                                        power_low=power_low)
        for col, nm in (("fdr_eg", "fdr"), ("fdr_joh", "fdrjoh")):
            numbers[f"emp_{nm}_{lab}"] = pick(sub_en, "category", "All", col, 100, "{:.0f}")
            numbers[f"emp_{nm}lo_{lab}"] = pick(sub_en, "category", "All", f"{col}_lo95", 100, "{:.0f}")
            numbers[f"emp_{nm}hi_{lab}"] = pick(sub_en, "category", "All", f"{col}_hi95", 100, "{:.0f}")
        numbers[f"emp_first_year_{lab}"] = f"{min(tstart[k] for k in ks):%Y}"
    # leave-one-window-out ranges of the false discovery rates, pairs per matched window
    for key, cat in (("all", "All"), ("stock", "Stock-industry")):
        for col, nm in (("fdr_eg", "fdrloo"), ("fdr_joh", "fdrjohloo")):
            numbers[f"emp_{nm}min_{key}"] = pick(enull, "category", cat, f"{col}_loo_min", 100, "{:.0f}")
            numbers[f"emp_{nm}max_{key}"] = pick(enull, "category", cat, f"{col}_loo_max", 100, "{:.0f}")
    numbers["emp_pairs_matched"] = pick(enull, "category", "All", "n_per_matched", 1, "{:,.0f}")
    try:
        pi0 = float(enull.loc[enull["category"] == "All", "pi0_joh"].iloc[0])
        numbers["emp_pione_pct"] = f"{100 * (1 - pi0):.0f}"
        numbers["emp_pione_per_window"] = f"{(1 - pi0) * len(allscan) / allscan['period'].nunique():,.0f}"
    except (IndexError, KeyError):
        pass
    # Engle-Granger size for correlated legs (Monte Carlo, GARCH-t): a correlation-adjusted placebo rate
    size_path = TABLES / "mc_size.csv"
    if size_path.exists():
        sz = pd.read_csv(size_path)
        try:
            def eg_size(dgp):
                return float(sz[(sz["dgp"] == dgp) & (sz["T"] == 252)]["EG Bonferroni"].iloc[0])
            s0 = eg_size("GARCH-t, rho=0")
            ratios = {"": eg_size("GARCH-t, rho=0.6") / s0, "c": eg_size("GARCH-t common vol, rho=0.6") / s0}
            numbers["emp_eg_size_ratio"] = f"{ratios['']:.2f}"
            numbers["emp_eg_size_ratio_common"] = f"{ratios['c']:.2f}"
            for key, cat in (("all", "All"), ("stock", "Stock-industry"), ("related", "ETF-related")):
                r_ = enull[enull["category"] == cat]
                if len(r_):
                    for sfx, ratio in ratios.items():
                        adjf = min(1.0, ratio * float(r_["placebo_rate"].iloc[0]) / float(r_["real_rate"].iloc[0]))
                        numbers[f"emp_fdradj{sfx}_{key}"] = f"{100 * adjf:.0f}"
        except (IndexError, KeyError):
            pass
    # return correlations of the legs, by category (the placebo legs are uncorrelated)
    for c in CATS:
        numbers[f"emp_corr_{SHORT[c]}"] = f"{allscan.loc[allscan['category'] == c, 'corr_ret'].median():.2f}"
    # concentration of Benjamini-Hochberg discoveries across windows
    top = bhp.sort_values("bh_p_eg", ascending=False).iloc[0]
    numbers.update(emp_bh_median=f"{bh['bh_eg'].median():.0f}", emp_bh_joh_median=f"{bh['bh_joh'].median():.0f}",
                   emp_bh_placebo_median=f"{bhp['bh_p_eg'].median():.0f}",
                   emp_bh_placebo_joh_median=f"{bhp['bh_p_joh'].median():.0f}",
                   emp_bh_placebo_top_share=f"{100 * top['bh_p_eg'] / max(bhp['bh_p_eg'].sum(), 1):.0f}",
                   emp_bh_placebo_mean_ex=f"{bhp.loc[bhp['period'] != top['period'], 'bh_p_eg'].mean():.1f}",
                   emp_bh_placebo_top_year=f"{dates_of_period[int(top['period'])]:%Y}")
    for c in CATS:
        g = allscan[allscan["category"] == c]
        numbers[f"emp_sig_eg_{SHORT[c]}"] = rate(g)
        numbers[f"emp_sig_joh_{SHORT[c]}"] = rate(g, "p_joh")
        numbers[f"emp_npp_{SHORT[c]}"] = f"{len(g):,}"
        numbers[f"emp_persistrate_{SHORT[c]}"] = pick(pers, "category", c, "oos_rate_given_sig", 100)
        numbers[f"emp_bh_{SHORT[c]}"] = f"{bh_eg[c].mean():.1f}"
        numbers[f"emp_bh_redetect_{SHORT[c]}"] = redetect(bh_eg, c)
    numbers["emp_first_period_index"] = fmt_date(dates_of_period[int(allscan.loc[allscan["category"] == "ETF-same-index",
                                                                                 "period"].min())])
    for _, r in cmp_.iterrows():
        key = {"Stocks, same industry": "within", "Stocks, different industries": "cross",
               "Stocks, same industry (placebo periods)": "withinpl", "Placebo stock pairs": "placebo"}[r["set"]]
        numbers[f"emp_cmp_{key}"] = f"{100 * r['eg_rate']:.1f}"
        numbers[f"emp_cmp_{key}_periods"] = str(r["periods"])
    for nm, c in contrast.items():
        numbers.update({f"emp_surv_{nm}_sel": f"{100 * c['S_true']:.0f}", f"emp_surv_{nm}_not": f"{100 * c['S_false']:.0f}",
                        f"emp_surv_{nm}_diff": f"{100 * c['diff']:.0f}",
                        f"emp_surv_{nm}_difflo": f"{100 * c['diff_lo95']:.0f}",
                        f"emp_surv_{nm}_diffhi": f"{100 * c['diff_hi95']:.0f}",
                        f"emp_surv_{nm}_medsel": f"{c['median_true']:.0f}" if np.isfinite(c['median_true']) else "$>$504",
                        f"emp_surv_{nm}_mednot": f"{c['median_false']:.0f}" if np.isfinite(c['median_false']) else "$>$504"})
    if lr_sel is not None:
        numbers.update(emp_logrank_chi=f"{lr_sel['chi2']:.1f}", emp_logrank_df=str(lr_sel["df"]),
                       emp_logrank_p=f"{lr_sel['pvalue']:.2g}" if lr_sel["pvalue"] >= 1e-4 else "$<10^{-4}$")
    for nm, key in [("EG static", "eg"), ("Distance (GGR)", "dist"), ("Johansen", "joh"),
                    ("EG + Kalman M1", "kfone"), ("EG + Kalman M2", "kftwo"), ("Random within-industry", "rand"),
                    ("EG static, FDR 10%", "fdr"), ("EG + OU-optimal bands", "ouopt")]:
        numbers[f"emp_sr_net_{key}"] = f"{evrow(nm, 'net_sr'):.2f}"
        numbers[f"emp_sr_gross_{key}"] = f"{evrow(nm, 'gross_sr'):.2f}"
        numbers[f"emp_ret_net_{key}"] = f"{100 * evrow(nm, 'net_ret'):.2f}"
        numbers[f"emp_ret_gross_{key}"] = f"{100 * evrow(nm, 'gross_ret'):.2f}"
        numbers[f"emp_retabs_net_{key}"] = f"{abs(100 * evrow(nm, 'net_ret')):.2f}"
        numbers[f"emp_vol_net_{key}"] = f"{100 * evrow(nm, 'net_vol'):.1f}"
        numbers[f"emp_stops_{key}"] = f"{100 * evrow(nm, 'share_stop'):.0f}"
        numbers[f"emp_trades_{key}"] = f"{evrow(nm, 'trades_per_year'):.0f}"
        numbers[f"emp_tradesslot_{key}"] = f"{evrow(nm, 'trades_per_year') / 20:.1f}"
        numbers[f"emp_srlo_{key}"] = f"{evrow(nm, 'sr_lo'):.2f}"
        numbers[f"emp_srhi_{key}"] = f"{evrow(nm, 'sr_hi'):.2f}"
        numbers[f"emp_costslope_{key}"] = f"{100 * slopes[nm]:.3f}"
        numbers[f"emp_srslope_{key}"] = f"{sr_slopes[nm]:.3f}"
        numbers[f"emp_costslopeabs_{key}"] = f"{abs(100 * slopes[nm]):.2f}"
        numbers[f"emp_srslopeabs_{key}"] = f"{abs(sr_slopes[nm]):.2f}"
        z0 = cost_tab[(cost_tab["strategy"] == nm) & (cost_tab["cost_bp"] == 0.0)]
        numbers[f"emp_sr_zero_{key}"] = f"{float(z0['net_sr'].iloc[0]):.2f}" if len(z0) else "--"
        for lab, _, _ in cuts:
            v = float(sub_tab.loc[sub_tab["strategy"] == nm, lab].iloc[0])
            numbers[f"emp_sub_{key}_{lab[:4]}"] = f"{v:.2f}"
    zero = cost_tab[cost_tab["cost_bp"] == 0.0].sort_values("net_sr", ascending=False)
    numbers["emp_sr_zero_best"] = f"{zero['net_sr'].iloc[0]:.2f}"
    numbers["emp_sr_zero_best_name"] = NAME_TEX[zero["strategy"].iloc[0]]
    for nm, r in lag0.items():
        key = "eg" if nm.startswith("EG") else "dist"
        numbers[f"emp_sr_lagzero_{key}"] = f"{summary(r.daily['net']).get('sharpe'):.2f}"
    for nm, key in [("EG static", "eg"), ("Distance (GGR)", "dist"), ("EG + Kalman M2", "kftwo")]:
        for c in CATS:
            row = cat_tab[(cat_tab["strategy"] == nm) & (cat_tab["category"] == c)]
            if len(row):
                numbers[f"emp_cat_{key}_{SHORT[c]}_trades"] = f"{int(row['trades'].iloc[0]):,}"
                numbers[f"emp_cat_{key}_{SHORT[c]}_gross"] = f"{100 * row['gross %/yr'].iloc[0]:.2f}"
                numbers[f"emp_cat_{key}_{SHORT[c]}_net"] = f"{100 * row['net %/yr'].iloc[0]:.2f}"
        tr = results[nm].trades
        numbers[f"emp_tradeshare_{key}_index"] = f"{100 * (tr['category'] == 'ETF-same-index').mean():.0f}"
        numbers[f"emp_tradeshare_{key}_etf"] = f"{100 * tr['category'].str.startswith('ETF').mean():.0f}"
    # exit-reason P&L of the EG strategy
    tr = results["EG static"].trades
    yrs = len(results["EG static"].daily) / 252
    for rsn, key in [("convergence", "conv"), ("stop_loss", "stop"), ("end_of_period", "end")]:
        numbers[f"emp_exit_eg_{key}"] = f"{abs(100 * tr.loc[tr['reason'] == rsn, 'net'].sum() / 20 / yrs):.1f}"
    if dsr_eg is not None:
        numbers.update(emp_dsr_eg=f"{dsr_eg['dsr']:.3f}", emp_dsr_trials=str(dsr_eg["n_trials"]),
                       emp_dsr_bar=f"{dsr_eg['sr0_ann']:.2f}", emp_pbo=f"{100 * pbo['pbo']:.0f}",
                       emp_pbo_oosloss=f"{100 * pbo['prob_oos_loss']:.0f}", emp_pbo_splits=f"{pbo['n_splits']:,}")
    if f504:
        numbers.update(emp_sr_fivezerofour_eg=f"{f504['EG static']['sharpe']:.2f}",
                       emp_sr_fivezerofour_dist=f"{f504['Distance (GGR)']['sharpe']:.2f}",
                       emp_sr_fivezerofour_joh=f"{f504['Johansen']['sharpe']:.2f}",
                       emp_sr_fivezerofour_kftwo=f"{f504['EG + Kalman M2']['sharpe']:.2f}")
    if cox is not None:
        numbers.update(emp_cox_n=f"{cox.attrs.get('n'):,}", emp_cox_events=f"{cox.attrs.get('events'):,}",
                       emp_cox_reps=str(cox.attrs.get("boot_reps", 0)))
        for cv, key in [("same_index", "index"), ("log_hl", "loghl"), ("log_spread_sd", "logsd"),
                        ("corr_ret", "corr"), ("neg_log_p", "logp"), ("abs_log_beta", "beta"), ("log_sup_f", "supf"),
                        ("beta_drift", "drift"), ("same_sector", "sector"), ("etf_related", "related"),
                        ("zero_cross", "zero")]:
            if cv in cox.index:
                numbers[f"emp_cox_hr_{key}"] = f"{cox.loc[cv, 'hazard_ratio']:.2f}"
                numbers[f"emp_cox_lo_{key}"] = f"{cox.loc[cv, 'hr_lo95_boot']:.2f}"
                numbers[f"emp_cox_hi_{key}"] = f"{cox.loc[cv, 'hr_hi95_boot']:.2f}"
    for c in CATS:
        for nm, med in (("sel", med_sel), ("all", med_all)):
            v = med.get(c, np.inf)
            numbers[f"emp_km_med_{nm}_{SHORT[c]}"] = f"{v:.0f}" if np.isfinite(v) else "$>$504"
        for nm in ("selected", "all"):
            row = km_tab[(km_tab["set"] == nm) & (km_tab["category"] == c)]
            if len(row):
                numbers[f"emp_km_s_year_{'sel' if nm == 'selected' else 'all'}_{SHORT[c]}"] = \
                    f"{100 * row['S(252)'].iloc[0]:.0f}"
    numbers.update({f"emp_cost_med_{k}": f"{1e4 * np.median(v):.1f}" for k, v in cost_by_class.items()})
    set_numbers(_reset_prefix="emp_", **numbers)
    log(f"done in {time.time() - T0:.0f}s")
    log(ev.round(3).to_string())


if __name__ == "__main__":
    main()
