#!/usr/bin/env python3
"""Run the Monte Carlo study (no market data needed) and write tables/figures.

    python scripts/01_monte_carlo.py            # full study (~6-10 minutes)
    python scripts/01_monte_carlo.py --quick    # small replication counts (~1 minute)

Outputs: results/tables/mc_*.csv|tex, results/figures/mc_*.pdf|png, results/numbers.tex
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from hedgeresearch import plotting as P  # noqa: E402
from hedgeresearch.experiments import monte_carlo as mc  # noqa: E402
from hedgeresearch.report import FIGURES, TABLES, df_to_latex, num, pct, set_numbers  # noqa: E402


def fig_power(power: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    shades = {126: "#86b6ef", 252: "#3987e5", 504: "#1c5cab", 1008: "#0d366b"}
    for ax, col, title in zip(axes, ["power_eg_bonf", "power_johansen"],
                              ["Engle\u2013Granger (both directions, Bonferroni)", "Johansen trace (finite-sample p)"]):
        for T, g in power.groupby("T"):
            ax.plot(g["half_life"], 100 * g[col], color=shades.get(T, P.BLUE), marker="o", ms=3.5,
                    label=f"T = {T} days" if ax is axes[0] else None)
        ax.axhline(5, color=P.MUTED, lw=0.8)
        ax.text(2.6, 7.5, "nominal size 5%", color=P.INK2, fontsize=7, ha="left")
        ax.set_xscale("log")
        ax.set_xticks([2.5, 5, 10, 20, 40, 80, 160])
        ax.set_xticklabels(["2.5", "5", "10", "20", "40", "80", "160"])
        ax.set_xlabel("true half-life of the spread (trading days)")
        ax.set_title(title, fontsize=8.5)
        ax.set_ylim(0, 102)
    axes[0].set_ylabel("rejection rate at 5% (%)")
    axes[0].legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    P.save(fig, FIGURES / "mc_power")


def fig_halflife(power: pd.DataFrame, T: int = 252):
    g = power[power["T"] == T].sort_values("half_life")
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    series = [("med_hl_oracle", "true spread, OLS"), ("med_hl_resid", "EG residual, OLS"),
              ("med_hl_resid_bc", "EG residual, Kendall-corrected"),
              ("med_hl_selected", "EG residual | pair selected"),
              ("med_hl_oos_selected", "next year, frozen hedge | selected")]
    for (col, lab), c in zip(series, P.SERIES):
        ax.plot(g["half_life"], g[col] / g["half_life"], color=c, marker="o", ms=3.5, label=lab)
    ax.axhline(1.0, color=P.MUTED, lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks([2.5, 5, 10, 20, 40, 80, 160])
    ax.set_xticklabels(["2.5", "5", "10", "20", "40", "80", "160"])
    ax.set_xlabel("true half-life (trading days)")
    ax.set_ylabel("median estimate / truth")
    ax.set_title(f"Half-life estimates from one year of data (T = {T})", fontsize=9)
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    P.save(fig, FIGURES / "mc_halflife")


def fig_kalman(kal: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    models = ["static", "M1", "M2"]
    names = {"static": "Static OLS", "M1": "Kalman M1", "M2": "Kalman M2"}
    for ax, dgp in zip(axes, ["null rho=0.8", "cointegrated HL=20"]):
        d = kal[kal["dgp"] == dgp]
        x = np.arange(len(models))
        for j, (col, lab, c) in enumerate([("pnl_true_lag0", "fixed-share portfolio P&L", P.BLUE),
                                           ("pnl_naive_lag0", "naive spread-difference P&L", P.ORANGE)]):
            m = [d.loc[d["model"] == mo, col].mean() * 1e4 for mo in models]
            se = [d.loc[d["model"] == mo, col].std(ddof=1) / np.sqrt((d["model"] == mo).sum()) * 1e4 for mo in models]
            ax.bar(x + (j - 0.5) * 0.36, m, width=0.34, color=c, label=lab, yerr=1.96 * np.array(se),
                   error_kw={"elinewidth": 0.8, "ecolor": P.INK2, "capsize": 0})
        ax.axhline(0, color=P.INK2, lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([names[mo] for mo in models], fontsize=7.5)
        ax.set_title("No cointegration (correlated random walks)" if dgp.startswith("null")
                     else "Cointegrated, half-life 20 days", fontsize=8.5)
        ax.set_ylabel("mean P&L per pair-period (bp)")
    axes[1].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    P.save(fig, FIGURES / "mc_kalman")


def fig_thresholds(th: pd.DataFrame):
    from hedgeresearch.thresholds import optimal_entry, profit_rate
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax = axes[0]
    ax.plot(th["cost_over_sigma"], th["z_star_mean"], color=P.BLUE, label=r"enter at $\pm z$, exit at the mean")
    ax.plot(th["cost_over_sigma"], th["z_star_bertram"], color=P.ORANGE, label=r"Bertram: buy at $-z$, sell at $+z$")
    ax.axhline(2.0, color=P.MUTED, lw=0.8)
    ax.text(0.05, 2.06, r"the usual $2\sigma$ rule", color=P.INK2, fontsize=7)
    ax.set_xlabel(r"round-trip cost / spread sd  ($c/\sigma_{eq}$)")
    ax.set_ylabel(r"optimal entry band $z^\star$ (sd units)")
    ax.set_title(r"Optimal band depends only on $c/\sigma_{eq}$", fontsize=8.5)
    ax.legend(fontsize=7, loc="lower right")
    ax = axes[1]
    zs = np.linspace(0.05, 3.5, 140)
    for c, col in zip([0.1, 0.5, 1.0], ["#86b6ef", "#2a78d6", "#104281"]):
        rates = [profit_rate(z, c, "mean") for z in zs]
        ax.plot(zs, rates, color=col, label=rf"$c/\sigma_{{eq}}$ = {c}")
        zst, fst = optimal_entry(c, "mean")
        ax.plot([zst], [fst], "o", color=col, ms=5, mec=P.SURFACE, mew=1.2)
    ax.axhline(0, color=P.INK2, lw=0.8)
    ax.set_ylim(-0.1, 0.75)
    ax.set_xlabel(r"entry band $z$ (sd units), exit at the mean")
    ax.set_ylabel(r"profit rate / $(\kappa\sigma_{eq})$")
    ax.set_title("Expected profit per unit time", fontsize=8.5)
    ax.legend(fontsize=7)
    fig.tight_layout()
    P.save(fig, FIGURES / "mc_thresholds")


def fig_ppv(ppv: pd.DataFrame):
    piv = ppv.pivot(index="prior_true", columns="half_life", values="ppv").sort_index(ascending=False)
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    im = ax.imshow(piv.values, cmap=P.SEQ_CMAP, vmin=0, vmax=1, aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, f"{100 * v:.0f}%", ha="center", va="center", fontsize=7,
                    color="white" if v > 0.6 else P.INK)
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels([f"{c:g}" for c in piv.columns])
    ax.set_yticks(range(piv.shape[0]))
    ax.set_yticklabels([f"{100 * r:g}%" for r in piv.index])
    ax.set_xlabel("half-life of the true pairs (days)")
    ax.set_ylabel("share of tested pairs\nthat are truly cointegrated")
    ax.set_title("P(truly cointegrated | significant at 5%), one year of data, size 5%", fontsize=8.5)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7)
    fig.tight_layout()
    P.save(fig, FIGURES / "mc_ppv")


def _se_cell(v, se, digits=3):
    return f"{v:.{digits}f} ({se:.{digits + 1}f})"


PARTS = ("size", "power", "kalman", "thresholds", "survival")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="", help=f"comma-separated subset of {','.join(PARTS)} (or 'tables'); "
                                                "the other parts are re-read from results/tables")
    args = ap.parse_args(argv)
    q = args.quick
    todo = set(PARTS) if not args.only else {x.strip() for x in args.only.split(",") if x.strip()}
    todo.discard("tables")     # --only tables: recompute nothing, rebuild tables, figures and numbers
    unknown = todo - set(PARTS)
    if unknown:
        sys.exit(f"unknown parts: {sorted(unknown)}")
    P.setup()
    TABLES.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if "size" in todo:
        print("MC1: size")
        size = mc.mc_size(reps=300 if q else 10000)
        size.to_csv(TABLES / "mc_size.csv", index=False)
    else:
        size = pd.read_csv(TABLES / "mc_size.csv")
    st = size.drop(columns="reps").rename(columns={"dgp": "null design", "EG y|x": "EG $y|x$",
                                                   "EG min(both)": "EG min(both)", "EG Bonferroni": "EG Bonferroni",
                                                   "Johansen asym.": "Johansen asym.", "Johansen sim.": "Johansen sim."})
    st["null design"] = st["null design"].str.replace("rho=", "$\\rho$ = ", regex=False).str.replace(
        "Drift 10%/yr", "Drift 10\\%/yr", regex=False).str.replace("common vol", "common vol.", regex=False)
    df_to_latex(st, TABLES / "mc_size.tex", header_escape=False,
                formats={c: pct(1) for c in ["EG $y|x$", "EG min(both)", "EG Bonferroni", "Johansen asym.",
                                             "Johansen sim."]} | {"T": lambda v: f"{int(v)}", "null design": str},
                col_align="lrrrrrr")

    if "power" in todo:
        print("MC2: power, half-lives, persistence")
        power = mc.mc_power(reps=200 if q else 1000)
        power.to_csv(TABLES / "mc_power.csv", index=False)
    else:
        power = pd.read_csv(TABLES / "mc_power.csv")
    pw = power.pivot(index="half_life", columns="T", values="power_eg_bonf")
    pj = power.pivot(index="half_life", columns="T", values="power_johansen")
    pwt = pd.DataFrame({"half-life": pw.index})
    for T in pw.columns:
        pwt[f"$T$={T}"] = [f"{100 * a:.0f} / {100 * b:.0f}" for a, b in zip(pw[T], pj[T])]
    df_to_latex(pwt, TABLES / "mc_power.tex", header_escape=False,
                formats={"half-life": lambda v: f"{v:g}", **{c: str for c in pwt.columns[1:]}})
    hl = power[power["T"] == 252][["half_life", "power_eg_bonf", "med_hl_oracle", "med_hl_resid", "med_hl_resid_bc",
                                  "med_hl_selected", "med_hl_oos_selected", "med_sd_ratio_selected",
                                  "p_oos_reject_given_is"]]
    df_to_latex(hl.rename(columns={"half_life": "true HL", "power_eg_bonf": "power", "med_hl_oracle": "oracle",
                                   "med_hl_resid": "EG resid.", "med_hl_resid_bc": "EG bias-corr.",
                                   "med_hl_selected": "selected", "med_hl_oos_selected": "next yr $|$ sel.",
                                   "med_sd_ratio_selected": "sd ratio $|$ sel.", "p_oos_reject_given_is": "re-detect"}),
                TABLES / "mc_halflife.tex", header_escape=False,
                formats={"true HL": lambda v: f"{v:g}", "power": pct(0), "oracle": num(1), "EG resid.": num(1),
                         "EG bias-corr.": num(1), "selected": num(1), "next yr $|$ sel.": num(1),
                         "sd ratio $|$ sel.": num(2), "re-detect": pct(0)})

    if "kalman" in todo:
        print("MC3: Kalman filters")
        kal = mc.mc_kalman(reps=60 if q else 400)
        kal.to_csv(TABLES / "mc_kalman_raw.csv", index=False)
    else:
        kal = pd.read_csv(TABLES / "mc_kalman_raw.csv")
    ks = mc.summarize_kalman(kal)
    ks.to_csv(TABLES / "mc_kalman.csv", index=False)
    kt = ks.copy()
    kt["_o1"] = kt["dgp"].map({"null rho=0.8": 0, "cointegrated HL=20": 1})
    kt["_o2"] = kt["model"].map({"static": 0, "M1": 1, "M2": 2})
    kt = kt.sort_values(["_o1", "_o2"]).drop(columns=["_o1", "_o2"])
    kt["dgp"] = kt["dgp"].map({"null rho=0.8": "not cointegrated", "cointegrated HL=20": "cointegrated, HL 20"})
    kt["model"] = kt["model"].map({"static": "static OLS", "M1": "Kalman M1", "M2": "Kalman M2"})
    df_to_latex(kt.rename(columns={"dgp": "pairs", "ADF reject 5%": r"ADF rej. (\%)", "trades/period": "trades",
                                   "true lag0 (bp)": "true, lag 0", "naive lag0 (bp)": "naive, lag 0",
                                   "naive lag0 t": "$t$ (naive, lag 0)", "true lag1 (bp)": "true, lag 1",
                                   "true lag1 t": "$t$ (true, lag 1)",
                                   "naive lag1 (bp)": "naive, lag 1"}),
                TABLES / "mc_kalman.tex", header_escape=False,
                formats={"pairs": str, "model": str, r"ADF rej. (\%)": pct(0), "trades": num(2),
                         "true, lag 0": num(0), "naive, lag 0": num(0), "$t$ (naive, lag 0)": num(1),
                         "true, lag 1": num(0), "$t$ (true, lag 1)": num(1), "naive, lag 1": num(0)},
                col_align="llrrrrrrrr")

    print("MC4: thresholds")
    th = mc.mc_thresholds()
    th.to_csv(TABLES / "mc_thresholds.csv", index=False)
    if "thresholds" in todo:
        chk = mc.mc_threshold_checks(n_paths=300 if q else 2000)
        chk.to_csv(TABLES / "mc_threshold_checks.csv", index=False)
    else:
        chk = pd.read_csv(TABLES / "mc_threshold_checks.csv")
    ct = pd.DataFrame({"$z$": chk["z"], r"$c/\sigma_{eq}$": chk["cost_over_sigma"], "formula": chk["analytic"],
                       "fine grid": [_se_cell(v, s_) for v, s_ in zip(chk["sim_fine"], chk["se_fine"])],
                       "daily, HL 5": [_se_cell(v, s_) for v, s_ in zip(chk["sim_daily_hl5"], chk["se_daily_hl5"])],
                       "daily, HL 20": [_se_cell(v, s_) for v, s_ in zip(chk["sim_daily_hl20"], chk["se_daily_hl20"])]})
    df_to_latex(ct, TABLES / "mc_threshold_checks.tex", header_escape=False,
                formats={"$z$": num(1), r"$c/\sigma_{eq}$": num(1), "formula": num(3), "fine grid": str,
                         "daily, HL 5": str, "daily, HL 20": str})

    print("MC5: Bayes / PPV")
    ppv = mc.ppv_table(power)
    ppv.to_csv(TABLES / "mc_ppv.csv", index=False)

    if "survival" in todo:
        print("MC6: survival benchmark")
        surv = mc.mc_survival(reps=800 if q else 4000, null_reps=2000 if q else 20000)
        surv.to_csv(TABLES / "mc_survival.csv", index=False)
    else:
        surv = pd.read_csv(TABLES / "mc_survival.csv")
    sv = surv[["design", "share_selected", "selected", "S126", "S252", "S504", "median", "med_hl_ratio_raw",
               "med_sd_ratio"]].copy()
    if "se_hl_ratio" in surv:
        sv["med_hl_ratio_raw"] = [f"{v:.1f} ({s_:.1f})" for v, s_ in zip(surv["med_hl_ratio_raw"], surv["se_hl_ratio"])]
        sv["med_sd_ratio"] = [f"{v:.2f} ({s_:.2f})" for v, s_ in zip(surv["med_sd_ratio"], surv["se_sd_ratio"])]
    sv["design"] = sv["design"].str.replace("null, ", "not cointegrated, ", regex=False).str.replace(
        "HL=", "HL ", regex=False)
    df_to_latex(sv.rename(columns={"design": "pairs", "share_selected": r"selected (\%)", "selected": "$n$",
                                   "S126": "$S(126)$", "S252": "$S(252)$", "S504": "$S(504)$", "median": "median",
                                   "med_hl_ratio_raw": "HL ratio", "med_sd_ratio": "sd ratio"}),
                TABLES / "mc_survival.tex", header_escape=False,
                formats={"pairs": str, r"selected (\%)": pct(1), "$n$": num(0), "$S(126)$": pct(0), "$S(252)$": pct(0),
                         "$S(504)$": pct(0), "median": lambda v: "$>$504" if not np.isfinite(v) else f"{v:.0f}",
                         "HL ratio": str, "sd ratio": str})

    print("figures")
    fig_power(power)
    fig_halflife(power)
    fig_kalman(kal)
    fig_thresholds(th)
    fig_ppv(ppv)

    # ---- numbers quoted in the paper
    def s(dgp, T, col):
        return size[(size["dgp"] == dgp) & (size["T"] == T)][col].iloc[0]

    def pw_(T, h, col="power_eg_bonf"):
        return power[(power["T"] == T) & (power["half_life"] == h)][col].iloc[0]

    def ks_(dgp, model, col):
        return ks[(ks["dgp"] == dgp) & (ks["model"] == model)][col].iloc[0]

    def sv_(design, col):
        return surv[surv["design"] == design][col].iloc[0]

    def z_star_two():
        """Cost-to-volatility ratio at which the optimal band of the mean rule is two sd."""
        from scipy.optimize import brentq
        from hedgeresearch.thresholds import optimal_entry
        return brentq(lambda c: optimal_entry(c, "mean")[0] - 2.0, 0.5, 3.0, xtol=1e-6)

    dev = (chk["sim_fine"] - chk["analytic"]).abs()
    nulln = "Gaussian, rho=0.8"
    numbers = dict(
        mc_size_eg_min=f"{100 * s(nulln, 252, 'EG min(both)'):.1f}",
        mc_size_eg_bonf=f"{100 * s(nulln, 252, 'EG Bonferroni'):.1f}",
        mc_size_eg_yx=f"{100 * s(nulln, 252, 'EG y|x'):.1f}",
        mc_size_joh_asym=f"{100 * s(nulln, 252, 'Johansen asym.'):.1f}",
        mc_size_joh_sim=f"{100 * s(nulln, 252, 'Johansen sim.'):.1f}",
        mc_size_joh_asym_garch=f"{100 * s('GARCH-t, rho=0.8', 252, 'Johansen asym.'):.1f}",
        mc_size_joh_sim_garch=f"{100 * s('GARCH-t, rho=0.8', 252, 'Johansen sim.'):.1f}",
        mc_size_eg_bonf_garch=f"{100 * s('GARCH-t, rho=0.8', 252, 'EG Bonferroni'):.1f}",
        mc_size_eg_min_garch=f"{100 * s('GARCH-t, rho=0.8', 252, 'EG min(both)'):.1f}",
        mc_size_eg_bonf_garch_zero=f"{100 * s('GARCH-t, rho=0', 252, 'EG Bonferroni'):.1f}",
        mc_size_eg_bonf_garch_six=f"{100 * s('GARCH-t, rho=0.6', 252, 'EG Bonferroni'):.1f}",
        mc_size_eg_bonf_common=f"{100 * s('GARCH-t common vol, rho=0.6', 252, 'EG Bonferroni'):.1f}",
        mc_size_joh_sim_garch_zero=f"{100 * s('GARCH-t, rho=0', 252, 'Johansen sim.'):.1f}",
        mc_size_joh_sim_garch_six=f"{100 * s('GARCH-t, rho=0.6', 252, 'Johansen sim.'):.1f}",
        mc_size_joh_sim_common=f"{100 * s('GARCH-t common vol, rho=0.6', 252, 'Johansen sim.'):.1f}",
        mc_power_hl_ten=f"{100 * pw_(252, 10):.0f}", mc_power_hl_twenty=f"{100 * pw_(252, 20):.0f}",
        mc_power_hl_forty=f"{100 * pw_(252, 40):.0f}", mc_power_hl_eighty=f"{100 * pw_(252, 80):.0f}",
        mc_power_hl_forty_long=f"{100 * pw_(1008, 40):.0f}", mc_power_hl_five=f"{100 * pw_(252, 5):.0f}",
        mc_power_joh_hl_five=f"{100 * pw_(252, 5, 'power_johansen'):.0f}",
        mc_power_joh_hl_ten=f"{100 * pw_(252, 10, 'power_johansen'):.0f}",
        mc_power_joh_hl_twenty=f"{100 * pw_(252, 20, 'power_johansen'):.0f}",
        mc_power_joh_hl_forty_long=f"{100 * pw_(1008, 40, 'power_johansen'):.0f}",
        mc_power_hl_twenty_long=f"{100 * pw_(1008, 20):.0f}",
        mc_power_hl_ten_two=f"{100 * pw_(504, 10):.0f}", mc_power_hl_twenty_two=f"{100 * pw_(504, 20):.0f}",
        mc_hl_sel_forty=f"{pw_(252, 40, 'med_hl_selected'):.1f}",
        mc_hl_sel_twenty=f"{pw_(252, 20, 'med_hl_selected'):.1f}",
        mc_hl_oracle_forty=f"{pw_(252, 40, 'med_hl_oracle'):.1f}",
        mc_hl_bc_ten=f"{pw_(252, 10, 'med_hl_resid_bc'):.1f}", mc_hl_bc_five=f"{pw_(252, 5, 'med_hl_resid_bc'):.1f}",
        mc_redetect_twenty=f"{100 * pw_(252, 20, 'p_oos_reject_given_is'):.0f}",
        mc_redetect_ten=f"{100 * pw_(252, 10, 'p_oos_reject_given_is'):.0f}",
        mc_sdratio_twenty=f"{pw_(252, 20, 'med_sd_ratio_selected'):.2f}",
        mc_hlratio_five=f"{pw_(252, 5, 'med_hl_ratio_selected_f'):.1f}",
        mc_hlratio_ten=f"{pw_(252, 10, 'med_hl_ratio_selected_f'):.1f}",
        mc_hlratio_twenty=f"{pw_(252, 20, 'med_hl_ratio_selected_f'):.1f}",
        mc_hlratio_eighty=f"{pw_(252, 80, 'med_hl_ratio_selected_f'):.1f}",
        mc_hlratio_onesixty=f"{pw_(252, 160, 'med_hl_ratio_selected_f'):.1f}",
        mc_sdratio_five=f"{pw_(252, 5, 'med_sd_ratio_selected_f'):.2f}",
        mc_sdratio_ten=f"{pw_(252, 10, 'med_sd_ratio_selected_f'):.2f}",
        mc_sdratio_eighty=f"{pw_(252, 80, 'med_sd_ratio_selected_f'):.2f}",
        mc_sdratio_onesixty=f"{pw_(252, 160, 'med_sd_ratio_selected_f'):.2f}",
        mc_kf_mone_adf_null=f"{100 * ks_('null rho=0.8', 'M1', 'ADF reject 5%'):.0f}",
        mc_kf_mtwo_adf_null=f"{100 * ks_('null rho=0.8', 'M2', 'ADF reject 5%'):.0f}",
        mc_kf_static_adf_null=f"{100 * ks_('null rho=0.8', 'static', 'ADF reject 5%'):.0f}",
        mc_kf_mone_naive_null=f"{ks_('null rho=0.8', 'M1', 'naive lag0 (bp)'):,.0f}",
        mc_kf_mone_naive_t_null=f"{ks_('null rho=0.8', 'M1', 'naive lag0 t'):.1f}",
        mc_kf_mone_true_null=f"{ks_('null rho=0.8', 'M1', 'true lag0 (bp)'):,.0f}",
        mc_kf_mone_true_lagone_null=f"{ks_('null rho=0.8', 'M1', 'true lag1 (bp)'):,.0f}",
        mc_kf_static_true_coint=f"{ks_('cointegrated HL=20', 'static', 'true lag1 (bp)'):,.0f}",
        mc_kf_mone_true_coint=f"{ks_('cointegrated HL=20', 'M1', 'true lag1 (bp)'):,.0f}",
        mc_kf_mtwo_true_coint=f"{ks_('cointegrated HL=20', 'M2', 'true lag1 (bp)'):,.0f}",
        mc_kf_mone_trades_null=f"{ks_('null rho=0.8', 'M1', 'trades/period'):.1f}",
        mc_ppv_five_twenty=f"{100 * ppv[(ppv.prior_true == 0.05) & (ppv.half_life == 20)]['ppv'].iloc[0]:.0f}",
        mc_ppv_ten_ten=f"{100 * ppv[(ppv.prior_true == 0.10) & (ppv.half_life == 10)]['ppv'].iloc[0]:.0f}",
        mc_reps_size=f"{int(size['reps'].iloc[0]):,}", mc_reps_power=f"{int(power['reps'].iloc[0]):,}",
        mc_reps_kalman=str(int(kal["rep"].max() + 1)),
        mc_zstar_two_cost=f"{z_star_two():.2f}",
        mc_thr_maxdev=f"{100 * (dev / chk['analytic']).max():.1f}",
        mc_thr_maxse=f"{(dev / chk['se_fine']).max():.1f}",
        mc_thr_paths=f"{int(chk['n_paths'].iloc[0]):,}", mc_thr_horizon=f"{chk['horizon'].iloc[0]:g}",
        mc_thr_dt=f"{chk['dt_fine'].iloc[0]:g}",
        mc_thr_daily_loss_min=f"{max(0.0, 100 * (1 - (chk['sim_daily_hl20'] / chk['analytic']).max())):.0f}",
        mc_thr_daily_loss_max=f"{100 * (1 - (chk['sim_daily_hl5'] / chk['analytic']).min()):.0f}",
        mc_surv_reps=f"{int(sv_('cointegrated, HL=5', 'reps')):,}", mc_surv_null_reps=f"{int(sv_('null, Gaussian', 'reps')):,}",
    )
    for design, key in [("null, Gaussian", "nullg"), ("null, GARCH-t", "nullt"), ("cointegrated, HL=5", "five"),
                        ("cointegrated, HL=10", "ten"), ("cointegrated, HL=20", "twenty"), ("cointegrated, HL=40", "forty")]:
        numbers[f"mc_surv_{key}"] = f"{100 * sv_(design, 'S252'):.0f}"
        numbers[f"mc_survhalf_{key}"] = f"{100 * sv_(design, 'S126'):.0f}"
        m_ = sv_(design, "median")
        numbers[f"mc_survmed_{key}"] = f"{m_:.0f}" if np.isfinite(m_) else "$>$504"
        numbers[f"mc_survhl_{key}"] = f"{sv_(design, 'med_hl_ratio_raw'):.1f}"
        numbers[f"mc_survsd_{key}"] = f"{sv_(design, 'med_sd_ratio'):.2f}"
        if "se_hl_ratio" in surv:
            numbers[f"mc_survhlse_{key}"] = f"{sv_(design, 'se_hl_ratio'):.1f}"
            numbers[f"mc_survsdse_{key}"] = f"{sv_(design, 'se_sd_ratio'):.2f}"
    set_numbers(_reset_prefix="mc_", **numbers)
    print(f"done in {time.time() - t0:.0f}s")
    print(size.round(3).to_string())
    print(power.round(3).to_string())
    print(ks.round(2).to_string())
    print(chk.round(4).to_string())
    print(surv.round(3).to_string())


if __name__ == "__main__":
    main()
