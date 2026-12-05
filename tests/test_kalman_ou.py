"""Kalman filter and OU estimation: compare with brute-force references and known truths."""

import numpy as np
import pytest

from hedgeresearch import kalman
from hedgeresearch.kalman import fit_kalman, run_kalman, uc_filter
from hedgeresearch.ou import fit_ou, fit_ou_batch, half_life_ci, simulate_ou
from hedgeresearch.simulate import cointegrated_pair


def _matrix_kf(y, x, phi, qb, qm, qs, r, b0, m0, P0):
    """Textbook matrix Kalman filter for the same model (reference implementation)."""
    F = np.diag([1.0, 1.0, phi])
    Q = np.diag([qb, qm, qs])
    a = np.array([b0, m0, 0.0])
    P = np.zeros((3, 3))
    P[:2, :2] = P0
    P[2, 2] = qs / (1 - phi ** 2) if (qs > 0 and phi < 1) else 0.0
    ll, es = 0.0, []
    for t in range(len(y)):
        a = F @ a
        P = F @ P @ F.T + Q
        H = np.array([x[t], 1.0, 1.0])
        e = y[t] - H @ a
        S = H @ P @ H + r
        K = P @ H / S
        a = a + K * e
        P = P - np.outer(K, H @ P)
        ll += -0.5 * (np.log(2 * np.pi * S) + e * e / S)
        es.append(e)
    return np.array(es), ll, a


def test_scalar_filter_equals_matrix_filter():
    rng = np.random.default_rng(0)
    T = 150
    x = np.cumsum(0.01 * rng.standard_normal(T))
    y = 0.9 * x + 0.02 * rng.standard_normal(T)
    for phi, qb, qm, qs, r in [(0.0, 1e-5, 1e-6, 0.0, 1e-4), (0.95, 1e-6, 0.0, 1e-4, 1e-5), (0.5, 0.0, 0.0, 1e-3, 1e-3)]:
        P0 = np.array([[0.5, 0.01], [0.01, 0.2]])
        res = uc_filter(y, x, phi, qb, qm, qs, r, 0.8, 0.01, P0[0, 0], P0[0, 1], P0[1, 1])
        e_ref, ll_ref, a_ref = _matrix_kf(y, x, phi, qb, qm, qs, r, 0.8, 0.01, P0)
        np.testing.assert_allclose(res["e"], e_ref, rtol=1e-9, atol=1e-12)
        assert res["loglik"] == pytest.approx(ll_ref, rel=1e-10)
        assert res["beta"][-1] == pytest.approx(a_ref[0], rel=1e-9)
        assert res["s"][-1] == pytest.approx(a_ref[2], rel=1e-8, abs=1e-12)


def test_static_filter_converges_to_ols():
    rng = np.random.default_rng(1)
    T = 2000
    x = np.cumsum(0.01 * rng.standard_normal(T))
    y = 0.2 + 1.3 * x + 0.01 * rng.standard_normal(T)
    res = uc_filter(y, x, r=1e-4, b0=0.0, m0=0.0, pbb0=1e6, pbm0=0.0, pmm0=1e6)
    X = np.column_stack([x, np.ones(T)])
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    assert res["beta"][-1] == pytest.approx(coef[0], rel=1e-4)
    assert res["mu"][-1] == pytest.approx(coef[1], rel=1e-3)


def test_python_and_numba_paths_agree():
    if not kalman.HAVE_NUMBA:
        pytest.skip("numba not installed")
    rng = np.random.default_rng(2)
    y = np.cumsum(rng.standard_normal(300)) * 0.01
    x = np.cumsum(rng.standard_normal(300)) * 0.01
    outs_py = [np.empty(300) for _ in range(8)]
    outs_nb = [np.empty(300) for _ in range(8)]
    args = (y, x, 0.9, 1e-6, 0.0, 1e-4, 1e-5, 1.0, 0.0, 1.0, 0.0, 1.0, 5)
    ll_py = kalman._uc_filter_impl(*args, *outs_py)
    ll_nb = kalman._uc_filter(*args, *outs_nb)
    assert ll_py == pytest.approx(ll_nb, rel=1e-12)
    np.testing.assert_allclose(outs_py[0], outs_nb[0], rtol=1e-12)


def test_m2_mle_recovers_spread_dynamics():
    rng = np.random.default_rng(5)
    hls = []
    for _ in range(6):
        y, x = cointegrated_pair(1, 1000, rng, half_life=10.0, sigma_eq=0.04, beta=0.8, vol_x=0.015)
        fit = fit_kalman(y[0], x[0], model="M2", n_init=40)
        hls.append(fit.half_life)
        out = run_kalman(fit, y[0], x[0])
        assert np.nanmedian(np.abs(out["beta"][200:] - 0.8)) < 0.15
    assert 5.0 < np.median(hls) < 20.0


def test_m1_innovations_are_standardised():
    rng = np.random.default_rng(6)
    y, x = cointegrated_pair(1, 600, rng, half_life=15.0)
    fit = fit_kalman(y[0], x[0], model="M1", n_init=40)
    z = run_kalman(fit, y[0], x[0])["z"]
    z = z[np.isfinite(z)]
    assert 0.8 < z.std() < 1.25
    assert abs(z.mean()) < 0.2


def test_ou_fit_recovers_parameters():
    rng = np.random.default_rng(8)
    paths = simulate_ou(200, 2000, kappa=np.log(2) / 20, sigma_eq=0.05, rng=rng)
    res = fit_ou_batch(paths)
    assert np.median(res["half_life"]) == pytest.approx(20.0, rel=0.1)
    assert np.median(res["sigma_eq"]) == pytest.approx(0.05, rel=0.05)


def test_kendall_correction_reduces_bias():
    rng = np.random.default_rng(9)
    b_true = 0.5 ** (1 / 20)
    paths = simulate_ou(3000, 252, kappa=np.log(2) / 20, sigma_eq=1.0, rng=rng)
    res = fit_ou_batch(paths)
    bias_ols = np.mean(res["b"]) - b_true
    bias_bc = np.mean(res["b_bc"]) - b_true
    assert bias_ols < -0.005               # OLS is biased towards faster mean reversion
    assert abs(bias_bc) < abs(bias_ols) / 3


def test_half_life_ci_coverage():
    rng = np.random.default_rng(10)
    hl_true, hits = 10.0, 0
    reps = 200
    paths = simulate_ou(reps, 1000, kappa=np.log(2) / hl_true, sigma_eq=1.0, rng=rng)
    for p in paths:
        lo, hi = half_life_ci(p, method="wald")
        hits += lo <= hl_true <= hi
    assert 0.88 < hits / reps < 0.99


def test_fit_ou_single_matches_batch():
    rng = np.random.default_rng(12)
    p = simulate_ou(1, 300, 0.05, 1.0, rng=rng)[0]
    f = fit_ou(p)
    b = fit_ou_batch(p[None, :])
    assert f.half_life == pytest.approx(float(b["half_life"][0]))
