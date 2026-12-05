"""Monte Carlo study: what the statistics can and cannot see, under known truth.

MC1  size of the cointegration tests under realistic non-cointegrated pairs
MC2  power vs half-life and window length, half-life estimation error, winner's
     curse, and out-of-sample persistence of a *perfectly stable* pair
MC3  Kalman filters: manufactured stationarity and phantom ("naive") profits
MC4  OU-optimal bands: analytic vs simulated profit rates, daily sampling
MC5  Bayes: how prevalence and power turn significant pairs into false ones
MC6  survival benchmark: how fast do selected pairs reach a 4-sigma divergence
     when nothing ever breaks (stable cointegrated pairs) or nothing was ever
     there (non-cointegrated pairs)?
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ..backtest import TradeRules, naive_spread_pnl, simulate_pair
from ..cointegration import engle_granger_batch, engle_granger_pairs, johansen, johansen_pvalue, ols_hedge
from ..kalman import fit_kalman, run_kalman
from ..multitest import positive_predictive_value
from ..ou import fit_ou_batch
from ..simulate import cointegrated_pair, null_pair
from ..survival import first_passage
from ..thresholds import optimal_entry, profit_rate, simulate_rule
from ..unitroot import adf_batch, mackinnon_pvalue

JOH_CV5_CASE3 = 15.4943  # MacKinnon-Haug-Michelis (1999) 5% trace critical value, p-r = 2, case 3

DGPS_NULL = {
    "Gaussian, rho=0": dict(rho=0.0, dist="normal"),
    "Gaussian, rho=0.8": dict(rho=0.8, dist="normal"),
    "GARCH-t, rho=0.8": dict(rho=0.8, dist="garch-t"),
    "Drift 10%/yr, rho=0.8": dict(rho=0.8, dist="normal", drift_y=0.10 / 252, drift_x=0.10 / 252),
    # appended later (so that the draws of the designs above are unchanged): how the size depends on the
    # correlation of the legs under fat tails. The Johansen trace statistic is invariant to the
    # correlation (a linear transformation of the two random walks); the Engle-Granger statistic is not.
    "GARCH-t, rho=0": dict(rho=0.0, dist="garch-t"),
    "GARCH-t, rho=0.6": dict(rho=0.6, dist="garch-t"),
    "GARCH-t common vol, rho=0.6": dict(rho=0.6, dist="garch-t-common"),
}


def _johansen_traces(Y, X):
    return np.array([johansen(np.column_stack([y, x]), 1)["trace"][0] for y, x in zip(Y, X)])


def mc_size(Ts=(126, 252, 504, 1008), reps: int = 2000, seed: int = 1, alpha: float = 0.05,
            log=print) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for name, kw in DGPS_NULL.items():
        for T in Ts:
            t0 = time.time()
            Y, X = null_pair(reps, T, rng, **kw)
            p_ab = engle_granger_batch(Y, X)["pvalue"].to_numpy()
            p_ba = engle_granger_batch(X, Y)["pvalue"].to_numpy()
            p_min = np.minimum(p_ab, p_ba)
            tr = _johansen_traces(Y, X)
            pj = johansen_pvalue(tr, T, 1)
            rows.append({"dgp": name, "T": T, "EG y|x": np.mean(p_ab <= alpha),
                         "EG min(both)": np.mean(p_min <= alpha),
                         "EG Bonferroni": np.mean(np.minimum(1, 2 * p_min) <= alpha),
                         "Johansen asym.": np.mean(tr > JOH_CV5_CASE3),
                         "Johansen sim.": np.mean(pj <= alpha), "reps": reps})
            log(f"  size {name:24s} T={T:5d}  {time.time() - t0:5.1f}s")
    return pd.DataFrame(rows)


def mc_power(Ts=(126, 252, 504, 1008), half_lives=(2.5, 5, 10, 20, 40, 80, 160), reps: int = 1000,
             sigma_eq: float = 0.05, oos: int = 252, seed: int = 2, alpha: float = 0.05,
             log=print) -> pd.DataFrame:
    """Power, half-life estimation and OOS persistence for perfectly stable cointegrated pairs."""
    rng = np.random.default_rng(seed)
    rows = []
    for T in Ts:
        for hl in half_lives:
            t0 = time.time()
            Yf, Xf = cointegrated_pair(reps, T + oos, rng, half_life=hl, sigma_eq=sigma_eq, beta=1.0, vol_x=0.015)
            Y, X = Yf[:, :T], Xf[:, :T]
            eg_ab = engle_granger_batch(Y, X)
            eg_ba = engle_granger_batch(X, Y)
            p1 = eg_ab["pvalue"].to_numpy()
            p_bonf = np.minimum(1, 2 * np.minimum(p1, eg_ba["pvalue"].to_numpy()))
            pj = johansen_pvalue(_johansen_traces(Y, X), T, 1)
            # half-life: from the EG residual (estimated beta) and from the true spread (oracle)
            alpha_hat, beta_hat, U, _ = ols_hedge(Y, X)
            ou_res = fit_ou_batch(U)
            ou_true = fit_ou_batch(Y - X)
            sel = p_bonf <= alpha
            # out of sample: frozen hedge ratio, next `oos` days
            Yo, Xo = Yf[:, T:], Xf[:, T:]
            So = Yo - alpha_hat[:, None] - beta_hat[:, None] * Xo
            ou_oos = fit_ou_batch(So)
            # independent re-test on the OOS window (needs the OOS window to be long enough)
            p_oos = np.minimum(1, 2 * np.minimum(engle_granger_batch(Yo, Xo)["pvalue"].to_numpy(),
                                                 engle_granger_batch(Xo, Yo)["pvalue"].to_numpy()))
            hl_hat = ou_res["half_life"]
            # like-for-like with the empirical study: selection = EG + bias-corrected half-life in [1, 63]
            sel_f = sel & (ou_res["half_life_bc"] >= 1) & (ou_res["half_life_bc"] <= 63)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio_raw = ou_oos["half_life"] / hl_hat
                sd_ratio = So.std(1) / U.std(1)
            rows.append({
                "T": T, "half_life": hl, "power_eg_yx": np.mean(p1 <= alpha), "power_eg_bonf": np.mean(sel),
                "power_johansen": np.mean(pj <= alpha),
                "med_hl_oracle": np.median(ou_true["half_life"]), "med_hl_resid": np.median(hl_hat),
                "med_hl_resid_bc": np.median(ou_res["half_life_bc"]),
                "med_hl_selected": np.median(hl_hat[sel]) if sel.any() else np.nan,
                "med_hl_oos_selected": np.median(ou_oos["half_life"][sel]) if sel.any() else np.nan,
                "med_sd_ratio_selected": np.median(So[sel].std(1) / U[sel].std(1)) if sel.any() else np.nan,
                "p_oos_reject_given_is": np.mean(p_oos[sel] <= alpha) if sel.any() else np.nan,
                "p_oos_reject": np.mean(p_oos <= alpha),
                "beta_abs_err_selected": np.median(np.abs(beta_hat[sel] - 1)) if sel.any() else np.nan,
                "share_selected_filtered": np.mean(sel_f),
                "med_hl_selected_f": np.median(hl_hat[sel_f]) if sel_f.any() else np.nan,
                "med_hl_bc_selected_f": np.median(ou_res["half_life_bc"][sel_f]) if sel_f.any() else np.nan,
                "med_hl_ratio_selected_f": np.nanmedian(ratio_raw[sel_f]) if sel_f.any() else np.nan,
                "med_sd_ratio_selected_f": np.median(sd_ratio[sel_f]) if sel_f.any() else np.nan,
                "reps": reps,
            })
            log(f"  power T={T:5d} HL={hl:6.1f}  power(EG-B)={np.mean(sel):.2f}  {time.time() - t0:4.1f}s")
    return pd.DataFrame(rows)


def _adf_p(u, regression="c"):
    u = np.asarray(u)[np.isfinite(u)]
    r = adf_batch(u[None, :], regression=regression)
    return float(mackinnon_pvalue(r.stat, regression, 1)[0])


def mc_kalman(reps: int = 300, T_f: int = 252, T_t: int = 126, seed: int = 3, log=print) -> pd.DataFrame:
    """Kalman models on (a) non-cointegrated and (b) cointegrated pairs.

    Records the ADF rejection rate of each model's trading "spread" in the
    formation window, and the trading-window P&L (no costs, no stop-loss)
    under correct fixed-share accounting and under naive spread-difference
    accounting, for same-close execution (lag 0) and next-close execution
    (lag 1).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for dgp in ("null rho=0.8", "cointegrated HL=20"):
        t0 = time.time()
        for r in range(reps):
            if dgp.startswith("null"):
                y, x = null_pair(1, T_f + T_t, rng, rho=0.8)
            else:
                y, x = cointegrated_pair(1, T_f + T_t, rng, half_life=20.0, sigma_eq=0.05)
            y, x = y[0] + np.log(50), x[0] + np.log(40)
            py, px = np.exp(y[T_f:]), np.exp(x[T_f:])
            for model in ("static", "M1", "M2"):
                fit = None
                if model == "static":
                    a_, b_, u, _ = ols_hedge(y[None, :T_f], x[None, :T_f])
                    z = (y - a_[0] - b_[0] * x) / u.std()
                    beta = np.full(len(y), b_[0])
                    naive_spread = y - a_[0] - b_[0] * x
                    p_adf = float(engle_granger_batch(y[None, :T_f], x[None, :T_f])["pvalue"].iloc[0])
                else:
                    fit = fit_kalman(y[:T_f], x[:T_f], model=model, n_init=40)
                    out = run_kalman(fit, y, x)
                    z, beta = out["z"], out["beta"]
                    naive_spread = out["s"] if model == "M2" else out["e"]
                    p_adf = _adf_p(naive_spread[40:T_f])
                zt, bt = z[T_f:], beta[T_f:]
                row = {"dgp": dgp, "rep": r, "model": model, "adf_p": p_adf,
                       "kf_half_life": fit.half_life if model == "M2" else np.nan,
                       "kf_qb": fit.params["qb"] if fit is not None else 0.0}
                for lag in (0, 1):
                    rules = TradeRules(entry=2.0, exit=0.0, stop=np.inf, lag=lag)
                    _, gross, trades = simulate_pair(zt, bt, py, px, rules, 0.0, 0.0, 0.0)
                    naive = naive_spread_pnl(zt, naive_spread[T_f:], rules)
                    row[f"n_trades_lag{lag}"] = len(trades)
                    row[f"pnl_true_lag{lag}"] = float(gross.sum())
                    row[f"pnl_naive_lag{lag}"] = float(naive.sum())
                rows.append(row)
        log(f"  kalman {dgp:20s} {time.time() - t0:5.1f}s")
    return pd.DataFrame(rows)


def _tstat(s):
    sd = s.std(ddof=1)
    return s.mean() / sd * np.sqrt(len(s)) if sd > 0 else np.nan


def summarize_kalman(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["dgp", "model"])
    out = pd.DataFrame({
        "ADF reject 5%": g["adf_p"].apply(lambda s: np.mean(s <= 0.05)),
        "trades/period": g["n_trades_lag1"].mean(),
        "true lag0 (bp)": g["pnl_true_lag0"].mean() * 1e4,
        "naive lag0 (bp)": g["pnl_naive_lag0"].mean() * 1e4,
        "naive lag0 t": g["pnl_naive_lag0"].apply(_tstat),
        "true lag1 (bp)": g["pnl_true_lag1"].mean() * 1e4,
        "true lag1 t": g["pnl_true_lag1"].apply(_tstat),
        "naive lag1 (bp)": g["pnl_naive_lag1"].mean() * 1e4,
    })
    return out.reset_index()


def mc_thresholds(costs=np.round(np.arange(0.0, 3.01, 0.05), 2)) -> pd.DataFrame:
    rows = []
    for c in costs:
        zm, fm = optimal_entry(c, "mean")
        zb, fb = optimal_entry(c, "bertram")
        rows.append({"cost_over_sigma": c, "z_star_mean": zm, "rate_mean": fm, "z_star_bertram": zb,
                     "rate_bertram": fb, "rate_mean_at_2": profit_rate(2.0, c, "mean")})
    return pd.DataFrame(rows)


def mc_threshold_checks(seed: int = 4, n_paths: int = 2000, horizon: float = 400.0, dt_fine: float = 0.0005,
                        configs=((1.0, 0.1), (1.5, 0.5), (2.0, 0.5), (2.0, 1.0)), log=print) -> pd.DataFrame:
    """Analytic profit rates versus simulation, with simulation standard errors.

    ``sim_fine`` monitors the OU spread on a fine grid (``dt_fine`` in units of
    ``1/kappa``); ``sim_daily_hl*`` once a day for half-lives of 5 and 20 days.
    Each simulation runs ``n_paths`` independent paths of ``horizon / kappa``
    time units (renewal-reward ratio estimator, standard error across paths).
    """
    rows = []
    for z, c in configs:
        t0 = time.time()
        th = profit_rate(z, c, "mean")
        fine = simulate_rule(z, 1.0, 1.0, c, "mean", n_steps=int(round(horizon / dt_fine)), dt=dt_fine, seed=seed,
                             n_paths=n_paths)
        row = {"z": z, "cost_over_sigma": c, "analytic": th, "sim_fine": fine["rate_std_units"],
               "se_fine": fine["se_std_units"], "n_paths": n_paths, "horizon": horizon, "dt_fine": dt_fine}
        for hl in (5.0, 20.0):
            kappa = np.log(2) / hl
            daily = simulate_rule(z, kappa, 1.0, c, "mean", n_steps=int(round(horizon / kappa)), dt=1.0,
                                  seed=seed + 1, n_paths=n_paths)
            row[f"sim_daily_hl{hl:g}"] = daily["rate_std_units"]
            row[f"se_daily_hl{hl:g}"] = daily["se_std_units"]
        rows.append(row)
        log(f"  thresholds z={z} c={c}: {time.time() - t0:5.1f}s")
    out = pd.DataFrame(rows)
    out.attrs.update({"n_paths": n_paths, "horizon": horizon, "dt_fine": dt_fine})
    return out


def mc_survival(half_lives=(5.0, 10.0, 20.0, 40.0), reps: int = 4000, null_reps: int = 10000, T: int = 252,
                horizon: int = 504, level: float = 4.0, sigma_eq: float = 0.05, seed: int = 6,
                log=print) -> pd.DataFrame:
    """Time to a ``level``-sigma divergence of *selected* pairs when nothing ever breaks.

    Mirrors the empirical breakdown analysis: a pair is selected if its
    Bonferroni Engle-Granger p-value is at most 5% and the bias-corrected
    half-life of its residual lies in [1, 63] days; the formation hedge is then
    frozen and the spread is followed for ``horizon`` days in units of the
    formation residual's standard deviation. Designs: stable cointegrated pairs
    (several half-lives) and non-cointegrated pairs (Gaussian and GARCH-t
    shocks, increment correlation 0.8). Also reports the like-for-like
    winner's-curse ratios of the selected pairs (next-year half-life over
    in-sample half-life, next-year spread sd over formation sd).
    """
    rng = np.random.default_rng(seed)
    designs = [("null, Gaussian", None, dict(rho=0.8, dist="normal")),
               ("null, GARCH-t", None, dict(rho=0.8, dist="garch-t"))]
    designs += [(f"cointegrated, HL={hl:g}", hl, None) for hl in half_lives]
    rows = []
    for name, hl, kw in designs:
        t0 = time.time()
        n = null_reps if hl is None else reps
        if hl is None:
            Y, X = null_pair(n, T + horizon, rng, **kw)
        else:
            Y, X = cointegrated_pair(n, T + horizon, rng, half_life=hl, sigma_eq=sigma_eq, beta=1.0, vol_x=0.015)
        F = np.hstack([Y[:, :T].T, X[:, :T].T])
        eg = engle_granger_pairs(F, np.arange(n), np.arange(n, 2 * n))
        alpha, beta = eg["alpha"].to_numpy(), eg["beta"].to_numpy()
        U = Y[:, :T] - alpha[:, None] - beta[:, None] * X[:, :T]
        ou = fit_ou_batch(U)
        sel = (eg["p_eg"].to_numpy() <= 0.05) & (ou["half_life_bc"] >= 1) & (ou["half_life_bc"] <= 63)
        S = Y[sel, T:] - alpha[sel, None] - beta[sel, None] * X[sel, T:]
        sd = U[sel].std(axis=1, ddof=1)
        Z = S / sd[:, None]
        fp = np.array([first_passage(z, level) for z in Z]) if sel.any() else np.empty((0, 2))
        dur, ev = (fp[:, 0], fp[:, 1]) if len(fp) else (np.array([]), np.array([]))
        ou_o = fit_ou_batch(S[:, :252]) if sel.any() else {"half_life": np.array([])}

        def surv(t):
            return float(np.mean(~((ev == 1) & (dur <= t)))) if len(dur) else np.nan

        hit = dur[ev == 1]
        surv_curve = [surv(t) for t in range(horizon + 1)]
        med = next((t for t, v in enumerate(surv_curve) if v <= 0.5), np.inf)
        with np.errstate(divide="ignore", invalid="ignore"):
            hl_ratio = ou_o["half_life"] / ou["half_life"][sel]      # infinite next-year half-lives are kept
        sd_ratio = S[:, :252].std(axis=1, ddof=1) / sd

        def boot_se(x, B=300):
            x = np.asarray(x)
            x = x[~np.isnan(x)]
            if x.size < 5:
                return np.nan
            idx = rng.integers(0, x.size, size=(B, x.size))
            return float(np.std(np.median(x[idx], axis=1), ddof=1))

        rows.append({"design": name, "half_life": hl if hl is not None else np.nan, "reps": n,
                     "selected": int(sel.sum()), "share_selected": float(sel.mean()),
                     "S126": surv(126), "S252": surv(252), "S504": surv(504), "median": med,
                     "se_S252": float(np.sqrt(surv(252) * (1 - surv(252)) / max(sel.sum(), 1))),
                     "med_hl_is_raw": float(np.median(ou["half_life"][sel])) if sel.any() else np.nan,
                     "med_hl_ratio_raw": float(np.nanmedian(hl_ratio)) if sel.any() else np.nan,
                     "se_hl_ratio": boot_se(hl_ratio) if sel.any() else np.nan,
                     "med_sd_ratio": float(np.median(sd_ratio)) if sel.any() else np.nan,
                     "se_sd_ratio": boot_se(sd_ratio) if sel.any() else np.nan,
                     "share_hit_first_month": float(np.mean(hit <= 21)) if hit.size else np.nan})
        log(f"  survival {name:24s} selected {sel.sum():5d}  S(252)={rows[-1]['S252']:.2f}  {time.time() - t0:5.1f}s")
    return pd.DataFrame(rows)


def ppv_table(power: pd.DataFrame, T: int = 252, priors=(0.01, 0.02, 0.05, 0.10, 0.20, 0.50),
              alpha: float = 0.05) -> pd.DataFrame:
    sub = power[power["T"] == T]
    rows = []
    for _, r in sub.iterrows():
        for pi1 in priors:
            ppv = positive_predictive_value(pi1, r["power_eg_bonf"], alpha)
            rows.append({"T": T, "half_life": r["half_life"], "prior_true": pi1, "power": r["power_eg_bonf"],
                         "ppv": ppv, "false_discovery_share": 1 - ppv})
    return pd.DataFrame(rows)
