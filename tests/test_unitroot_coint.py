"""Our batched ADF / Engle-Granger / Johansen must agree with statsmodels."""

import numpy as np
import pytest
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from hedgeresearch.cointegration import (engle_granger_batch, engle_granger_pairs, johansen,
                                         johansen_pvalue, johansen_null_distribution)
from hedgeresearch.unitroot import adf_batch, mackinnon_pvalue


@pytest.fixture(scope="module")
def series():
    rng = np.random.default_rng(42)
    out = []
    for i in range(12):
        T = [120, 252, 400][i % 3]
        if i % 2:
            x = np.cumsum(rng.standard_normal(T))                      # unit root
        else:
            x = np.zeros(T)                                             # AR(2), stationary
            e = rng.standard_normal(T)
            for t in range(2, T):
                x[t] = 0.6 * x[t - 1] + 0.2 * x[t - 2] + e[t]
        out.append(x + 3.0)
    return out


@pytest.mark.parametrize("regression", ["n", "c", "ct"])
@pytest.mark.parametrize("autolag", ["aic", "bic", None])
def test_adf_matches_statsmodels(series, regression, autolag):
    for x in series:
        maxlag = None if autolag else 3
        ours = adf_batch(x[None, :], regression=regression, maxlag=maxlag, autolag=autolag)
        ref = adfuller(x, maxlag=maxlag, regression=regression, autolag=autolag)
        assert ours.stat[0] == pytest.approx(ref[0], rel=1e-8, abs=1e-8)
        assert ours.usedlag[0] == ref[2]
        assert ours.nobs[0] == ref[3]
        p = mackinnon_pvalue(ours.stat, regression=regression, n_vars=1)[0]
        assert p == pytest.approx(ref[1], rel=1e-8, abs=1e-12)


def test_adf_batch_is_rowwise(series):
    X = np.vstack([s[:120] for s in series])
    batch = adf_batch(X, regression="c")
    for i, s in enumerate(series):
        single = adf_batch(s[None, :120], regression="c")
        assert batch.stat[i] == pytest.approx(single.stat[0], rel=1e-10)


def test_engle_granger_matches_statsmodels_coint():
    rng = np.random.default_rng(7)
    for T in (126, 252, 504):
        for k in range(4):
            x = np.cumsum(0.01 * rng.standard_normal(T)) + 4
            s = np.zeros(T)
            for t in range(1, T):
                s[t] = (0.9 if k % 2 == 0 else 1.0) * s[t - 1] + 0.01 * rng.standard_normal()
            y = 0.3 + 0.8 * x + s
            ours = engle_granger_batch(y[None, :], x[None, :])
            ref = coint(y, x, trend="c")
            assert ours["adf_stat"].iloc[0] == pytest.approx(ref[0], rel=1e-8)
            assert ours["pvalue"].iloc[0] == pytest.approx(ref[1], rel=1e-7, abs=1e-12)


def test_eg_pairs_direction_and_bonferroni():
    rng = np.random.default_rng(3)
    T = 300
    x = np.cumsum(0.01 * rng.standard_normal(T))
    y = 1.5 * x + 0.01 * rng.standard_normal(T)
    z = np.cumsum(0.01 * rng.standard_normal(T))
    logp = np.column_stack([y, x, z])
    res = engle_granger_pairs(logp, np.array([0, 0]), np.array([1, 2]))
    assert res.loc[0, "p_eg"] < 0.01
    assert res.loc[0, "beta"] == pytest.approx(1.5, rel=0.05)
    assert np.all(res["p_eg"] >= res["p_min"])
    assert np.all(res["p_eg"] <= 1.0)


@pytest.mark.parametrize("k_ar_diff", [1, 2])
def test_johansen_matches_statsmodels(k_ar_diff):
    rng = np.random.default_rng(11)
    for rep in range(5):
        T = 250
        x = np.cumsum(rng.standard_normal(T))
        y = 0.7 * x + np.convolve(rng.standard_normal(T), [1, 0.5], mode="same") * (rep % 2 + 0.2)
        if rep == 4:
            y = np.cumsum(rng.standard_normal(T))
        lv = np.column_stack([y, x])
        ours = johansen(lv, k_ar_diff)
        ref = coint_johansen(lv, det_order=0, k_ar_diff=k_ar_diff)
        np.testing.assert_allclose(ours["eig"], ref.eig, rtol=1e-8, atol=1e-12)
        np.testing.assert_allclose(ours["trace"], ref.lr1, rtol=1e-8)
        np.testing.assert_allclose(ours["maxeig"], ref.lr2, rtol=1e-8)
        v_ref = ref.evec[:, 0] / ref.evec[0, 0]
        np.testing.assert_allclose(ours["vector"], v_ref, rtol=1e-6)


def test_johansen_null_pvalues_are_uniform():
    T = 200
    null = johansen_null_distribution(T, 1, reps=4000, seed=1)
    assert np.all(np.diff(null) >= 0)
    rng = np.random.default_rng(99)
    stats_ = [johansen(np.cumsum(rng.standard_normal((T, 2)), axis=0))["trace"][0] for _ in range(400)]
    p = johansen_pvalue(stats_, T, reps=4000)
    # under H0 the rejection rate at 5% must be close to 5% (binomial sd ~1.1%)
    assert 0.02 < np.mean(p < 0.05) < 0.09
    assert 0.4 < np.mean(p) < 0.6
