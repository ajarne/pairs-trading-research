"""End-to-end checks of the walk-forward pipeline on synthetic panels.

The synthetic panel uses real tickers from the universe so that the
within-group pairing logic is exercised: (XLE, VDE) are made cointegrated
with a fast spread, every other ticker is an independent random walk.
"""

import numpy as np
import pandas as pd
import pytest

from hedgeresearch.backtest import TradeRules
from hedgeresearch.scan import eligible, make_schedule, scan_period
from hedgeresearch.walkforward import StrategyConfig, run_strategy, select_pairs

TICKERS = ["XLE", "VDE", "IYE", "XLF", "VFH", "IYF"]   # all in group etf:sectors


def synthetic_panel(T=900, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-01", periods=T)
    logp = {}
    base = np.cumsum(rng.standard_normal(T) * 0.012) + np.log(60)
    s = np.zeros(T)
    for t in range(1, T):
        s[t] = 0.8 * s[t - 1] + rng.standard_normal() * 0.01      # half-life ~3 days
    logp["XLE"] = base
    logp["VDE"] = base + s + 0.2
    for tk in TICKERS[2:]:
        logp[tk] = np.cumsum(rng.standard_normal(T) * 0.012) + np.log(40)
    return pd.DataFrame(np.exp(pd.DataFrame(logp, index=dates)))


@pytest.fixture(scope="module")
def panel():
    return synthetic_panel()


@pytest.fixture(scope="module")
def scans(panel):
    periods = make_schedule(len(panel), 252, 126, 126)
    logp = np.log(panel)
    out = {p.k: scan_period(logp, p, eligible(panel, None, None, p)) for p in periods}
    return periods, out


def test_scan_finds_the_cointegrated_pair(scans):
    periods, out = scans
    for k, sc in out.items():
        row = sc[(sc.a == "VDE") & (sc.b == "XLE")]
        assert len(row) == 1
        assert row["p_eg"].iloc[0] < 0.05          # half-life ~3 days: detected in every window
        assert row["p_joh"].iloc[0] < 0.10
        assert row["half_life_bc"].iloc[0] < 10
        assert set(sc["category"]) <= {"ETF-same-sector", "ETF-related"}
        assert sc.loc[(sc.a == "VDE") & (sc.b == "XLE"), "category"].iloc[0] == "ETF-same-sector"


def test_selection_ranks_true_pair_first(scans):
    periods, out = scans
    cfg = StrategyConfig("t", selection="eg", n_pairs=1, max_per_ticker=None)
    for sc in out.values():
        sel = select_pairs(sc, cfg)
        assert (sel["a"].iloc[0], sel["b"].iloc[0]) == ("VDE", "XLE")


def test_walkforward_profits_on_true_pair_and_not_on_noise(panel, scans):
    periods, out = scans
    good = run_strategy(StrategyConfig("good", n_pairs=1, cost_bps=0.0, borrow_bps=0.0, max_per_ticker=None),
                        panel, out, periods)
    assert good.daily["gross"].sum() > 0.05
    assert len(good.trades) > 10
    noise_scans = {k: sc[~((sc.a == "VDE") & (sc.b == "XLE"))] for k, sc in out.items()}
    rand = run_strategy(StrategyConfig("noise", selection="random", hl_range=None, n_pairs=3, cost_bps=0.0,
                                       borrow_bps=0.0, max_per_ticker=None), panel, noise_scans, periods)
    # no edge on unrelated random walks: mean P&L per trade is statistically indistinguishable from 0
    g = rand.trades["gross"]
    assert abs(g.mean()) < 3 * g.std(ddof=1) / np.sqrt(len(g))


def test_no_look_ahead(panel):
    """Changing prices after a formation window must not change that period's scan or trades before it."""
    periods = make_schedule(len(panel), 252, 126, 126)
    p = periods[0]
    logp = np.log(panel)
    base = scan_period(logp, p, TICKERS, oos_horizon=0, surv_horizon=0)
    shocked = panel.copy()
    shocked.iloc[p.f1:] *= np.exp(np.random.default_rng(1).standard_normal(shocked.iloc[p.f1:].shape) * 0.05)
    alt = scan_period(np.log(shocked), p, TICKERS, oos_horizon=0, surv_horizon=0)
    cols = ["p_eg", "beta", "alpha", "half_life_bc", "p_joh", "ssd", "sup_f"]
    pd.testing.assert_frame_equal(base[cols], alt[cols])


def test_kalman_strategy_runs(panel, scans):
    periods, out = scans
    res = run_strategy(StrategyConfig("m2", n_pairs=1, hedge="M2", cost_bps=5.0, max_per_ticker=None),
                       panel, out, periods)
    assert len(res.daily) == sum(p.t1 - p.f1 for p in periods)
    assert np.isfinite(res.daily["net"]).all()


def test_execution_lag_never_trades_on_signal_day(panel, scans):
    periods, out = scans
    res = run_strategy(StrategyConfig("lag", n_pairs=1, max_per_ticker=None,
                                      rules=TradeRules(entry=2.0, lag=1)), panel, out, periods)
    assert (res.trades["entry_t"] >= 1).all()
