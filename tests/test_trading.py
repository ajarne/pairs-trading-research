"""Thresholds, backtest accounting, metrics, multiple testing and survival analysis."""

import numpy as np
import pytest
from scipy import special
from statsmodels.stats.multitest import multipletests

from hedgeresearch.backtest import TradeRules, desired_positions, naive_spread_pnl, simulate_pair
from hedgeresearch.metrics import dsr, expected_max_sharpe, newey_west_tstat, pbo_cscv, psr, sharpe
from hedgeresearch.multitest import (benjamini_hochberg, benjamini_yekutieli, holm, positive_predictive_value,
                                     storey_pi0)
from hedgeresearch.survival import kaplan_meier, logrank_test
from hedgeresearch.thresholds import _I_erfcx, expected_times, optimal_entry, profit_rate, simulate_rule


# ------------------------------------------------------------ thresholds

def test_bertram_cycle_equals_twice_one_sided_passage():
    # E[-u -> u] computed by quadrature must equal half of Bertram's closed form
    from scipy import integrate
    for z in (0.5, 1.0, 2.0):
        U = z / np.sqrt(2)
        one_sided = np.sqrt(np.pi) * integrate.quad(lambda w: np.exp(w * w) * special.erfc(-w), -U, U)[0]
        assert 2 * one_sided == pytest.approx(expected_times(z)["cycle_bertram"], rel=1e-8)


def test_profit_rate_matches_simulation():
    for rule, z, c in [("mean", 1.0, 0.1), ("mean", 2.0, 0.5), ("bertram", 1.0, 0.2)]:
        th = profit_rate(z, c, rule)
        r = simulate_rule(z, 1.0, 1.0, c, rule, n_steps=50_000, dt=0.004, seed=3, n_paths=400)
        assert r["rate_std_units"] == pytest.approx(th, rel=0.05)
        assert r["se_std_units"] < 0.02 * th


def test_passage_times_match_finite_difference_ode():
    """The closed forms solve (sigma^2/2) T'' - kappa x T' = -1 (kappa = 1, sigma_eq = 1, sigma^2 = 2)."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve

    def solve(a, b, right_dirichlet, n=40001):
        x = np.linspace(a, b, n)
        h = x[1] - x[0]
        A = diags([1 / h ** 2 + x[1:] / (2 * h), -2 / h ** 2 * np.ones(n), 1 / h ** 2 - x[:-1] / (2 * h)],
                  [-1, 0, 1]).tolil()
        rhs = -np.ones(n)
        A[0, :] = 0
        A[0, 0], rhs[0] = 1, 0
        A[-1, :] = 0
        if right_dirichlet:
            A[-1, -1], rhs[-1] = 1, 0
        else:                       # reflecting far boundary (natural boundary at +infinity)
            A[-1, -1], A[-1, -2] = -2 / h ** 2, 2 / h ** 2
        return x, spsolve(A.tocsr(), rhs)

    for z in (0.5, 1.0, 2.0):
        x, T = solve(-z, z, True)
        assert T[len(T) // 2] == pytest.approx(expected_times(z)["zero_to_band"], rel=1e-4)
        x, T = solve(0.0, 10.0, False)
        assert np.interp(z, x, T) == pytest.approx(expected_times(z)["band_to_zero"], rel=1e-4)


def test_optimal_band_widens_with_costs():
    zs = [optimal_entry(c, "mean")[0] for c in (0.05, 0.2, 0.5, 1.0, 2.0)]
    assert all(np.diff(zs) > 0)
    rates = [optimal_entry(c, "mean")[1] for c in (0.05, 0.2, 0.5, 1.0, 2.0)]
    assert all(np.diff(rates) < 0)


def test_band_to_zero_time_limit():
    # for very small bands the time to come back is ~ U * sqrt(pi) (erfcx(0) = 1)
    assert _I_erfcx(1e-4) == pytest.approx(1e-4, rel=1e-3)


# ------------------------------------------------------------ backtest

def test_state_machine_basic():
    z = np.array([0, 2.5, 1.0, -0.1, 0, -2.1, -3.0, -4.5, 0, -2.5])
    rules = TradeRules(entry=2.0, exit=0.0, stop=4.0, lag=0)
    pos, why = desired_positions(z, rules)
    assert list(pos) == [0, -1, -1, 0, 0, 1, 1, 0, 0, 0]   # disabled after the stop-loss
    assert why[3] == 1 and why[7] == 2


def test_pnl_accounting_identity_and_costs():
    rng = np.random.default_rng(0)
    n = 200
    px = 50 * np.exp(np.cumsum(0.01 * rng.standard_normal(n)))
    py = 30 * np.exp(np.cumsum(0.01 * rng.standard_normal(n)))
    z = np.sin(np.arange(n) / 6) * 3
    beta = np.full(n, 0.9)
    rules = TradeRules(entry=2.0, stop=np.inf, lag=1)
    net, gross, trades = simulate_pair(z, beta, py, px, rules, cost_y=0.001, cost_x=0.001, borrow_annual=0.0)
    assert len(trades) > 3
    assert sum(t["net"] for t in trades) == pytest.approx(net.sum(), rel=1e-10, abs=1e-12)
    assert sum(t["gross"] for t in trades) == pytest.approx(gross.sum(), rel=1e-10, abs=1e-12)
    # entry cost on $2 gross at 10 bp one-way is 0.002
    t0 = trades[0]
    assert t0["costs"] > 0.002 * 0.99


def test_lag_delays_execution():
    z = np.array([0, 0, 3, 3, 3, 0, 0, 0])
    p = np.linspace(10, 11, 8)
    _, _, tr0 = simulate_pair(z, np.ones(8), p, p[::-1], TradeRules(lag=0), 0, 0, 0)
    _, _, tr1 = simulate_pair(z, np.ones(8), p, p[::-1], TradeRules(lag=1), 0, 0, 0)
    assert tr0[0]["entry_t"] == 2 and tr1[0]["entry_t"] == 3
    assert tr0[0]["exit_t"] == 5 and tr1[0]["exit_t"] == 6


def test_dollar_neutral_pair_has_no_pnl_when_prices_move_together():
    n = 50
    p = 100 * np.exp(np.linspace(0, 0.3, n))
    z = np.r_[np.zeros(5), np.full(n - 5, -3.0)]
    net, gross, _ = simulate_pair(z, np.ones(n), p, p, TradeRules(stop=np.inf, lag=0), 0, 0, 0)
    assert np.allclose(gross, 0.0, atol=1e-12)


def test_naive_pnl_is_not_portfolio_pnl():
    # a "spread" that is pure white noise is not tradable, yet naive accounting books a profit
    rng = np.random.default_rng(1)
    e = rng.standard_normal(20000)
    pnl = naive_spread_pnl(e, e, TradeRules(entry=1.0, exit=0.0, stop=np.inf, lag=0))
    assert pnl.sum() > 0


# ------------------------------------------------------------ metrics

def test_psr_half_at_benchmark():
    assert psr(0.05, 0.05, 1000, 0.0, 3.0) == pytest.approx(0.5)


def test_expected_max_sharpe_increases_with_trials():
    vals = [expected_max_sharpe(n, 0.01) for n in (1, 10, 100, 1000)]
    assert vals[0] == 0 and all(np.diff(vals) > 0)


def test_dsr_noise_strategy_not_significant():
    rng = np.random.default_rng(4)
    trials = rng.standard_normal((2520, 50)) * 0.01
    srs = trials.mean(0) / trials.std(0)
    best = trials[:, np.argmax(srs)]
    out = dsr(best, n_trials=50, var_sr_trials=srs.var())
    assert out["dsr"] < 0.95


def test_pbo_noise_vs_signal():
    rng = np.random.default_rng(5)
    noise = rng.standard_normal((1600, 20)) * 0.01
    assert 0.3 < pbo_cscv(noise, S=10)["pbo"] < 0.7
    sig = noise.copy()
    sig[:, 0] += 0.004
    assert pbo_cscv(sig, S=10)["pbo"] < 0.1


def test_newey_west_iid():
    rng = np.random.default_rng(6)
    r = rng.standard_normal(5000) * 0.01 + 0.001
    t_naive = r.mean() / (r.std(ddof=1) / np.sqrt(len(r)))
    assert newey_west_tstat(r) == pytest.approx(t_naive, rel=0.1)
    assert sharpe(r) == pytest.approx(np.sqrt(252) * r.mean() / r.std(ddof=1))


# ------------------------------------------------------------ multiple testing

def test_fdr_procedures_match_statsmodels():
    rng = np.random.default_rng(7)
    p = np.concatenate([rng.uniform(size=900), rng.beta(0.2, 5, size=100)])
    for q in (0.05, 0.1):
        assert np.array_equal(benjamini_hochberg(p, q), multipletests(p, q, "fdr_bh")[0])
        assert np.array_equal(benjamini_yekutieli(p, q), multipletests(p, q, "fdr_by")[0])
        assert np.array_equal(holm(p, q), multipletests(p, q, "holm")[0])


def test_storey_pi0():
    rng = np.random.default_rng(8)
    assert storey_pi0(rng.uniform(size=5000)) == pytest.approx(1.0, abs=0.05)
    p = np.concatenate([rng.uniform(size=3000), rng.beta(0.1, 10, size=2000)])
    assert storey_pi0(p) == pytest.approx(0.6, abs=0.07)


def test_ppv():
    assert positive_predictive_value(0.05, 0.3, 0.05) == pytest.approx(0.015 / (0.015 + 0.0475))


# ------------------------------------------------------------ survival

def test_km_without_censoring_is_one_minus_ecdf():
    d = np.array([1, 2, 2, 3, 5, 8])
    km = kaplan_meier(d, np.ones(6))
    assert km["survival"].tolist() == pytest.approx([5 / 6, 3 / 6, 2 / 6, 1 / 6, 0.0])


def test_logrank_detects_difference():
    rng = np.random.default_rng(9)
    d1 = rng.exponential(10, 300)
    d2 = rng.exponential(20, 300)
    d = np.concatenate([d1, d2]).round(1)
    g = np.r_[np.zeros(300), np.ones(300)]
    assert logrank_test(d, np.ones(600), g)["pvalue"] < 1e-4
    d3 = rng.exponential(10, 300).round(1)
    assert logrank_test(np.concatenate([d1.round(1), d3]), np.ones(600), g)["pvalue"] > 0.001
