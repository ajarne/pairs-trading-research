r"""Optimal entry/exit bands for an Ornstein-Uhlenbeck spread.

Let the de-meaned spread follow :math:`dX = -\kappa X\,dt + \sigma\,dW`, with
stationary standard deviation :math:`\sigma_{eq} = \sigma/\sqrt{2\kappa}`, and
let :math:`c` be the round-trip transaction cost in spread units. Write every
band in standard-deviation units, :math:`u = z\,\sigma_{eq}`, and put
:math:`U = z/\sqrt{2}`.

Mean first-passage times (scale-function calculus, derived in the paper's
appendix):

* from :math:`0` to either :math:`\pm u`:
  :math:`\;E\tau = \frac{\sqrt\pi}{\kappa}\int_0^U e^{v^2}\operatorname{erf}(v)\,dv`
* from :math:`u` back to :math:`0`:
  :math:`\;E\tau = \frac{\sqrt\pi}{\kappa}\int_0^U \operatorname{erfcx}(v)\,dv`
* from :math:`-u` to :math:`+u` and back (Bertram 2010):
  :math:`\;E\tau = \frac{2\pi}{\kappa}\operatorname{erfi}(U)`

Two rules are optimised for expected profit per unit time:

* ``"bertram"`` -- Bertram (2010): buy at :math:`-u`, sell at :math:`+u`;
  profit :math:`2u - c` per cycle.
* ``"mean"`` -- the practitioner rule: enter at :math:`\pm u`, exit when the
  spread returns to its mean; profit :math:`u - c` per cycle.

In standardised units the profit rate is :math:`\kappa\,\sigma_{eq}\,f(z; c/\sigma_{eq})`,
so **the optimal band depends only on the cost-to-volatility ratio**
:math:`c/\sigma_{eq}`, and the attainable profit rate scales with
:math:`\kappa\sigma_{eq}` -- speed *times* size of the spread. A spread that
mean-reverts very fast but is tiny relative to costs (two ETFs tracking the
same index) is worthless; so is a wide spread that takes years to revert.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import integrate, optimize, special

__all__ = ["expected_times", "profit_rate", "optimal_entry", "simulate_rule"]

SQRT_PI = np.sqrt(np.pi)


@lru_cache(maxsize=4096)
def _I_erf(U: float) -> float:
    return integrate.quad(lambda v: np.exp(v * v) * special.erf(v), 0.0, U, limit=200)[0]


@lru_cache(maxsize=4096)
def _I_erfcx(U: float) -> float:
    return integrate.quad(lambda v: special.erfcx(v), 0.0, U, limit=200)[0]


def expected_times(z: float, kappa: float = 1.0) -> dict:
    """Expected passage times for a band at ``z`` standard deviations (time unit: 1/kappa per unit)."""
    U = float(z) / np.sqrt(2.0)
    t_out = SQRT_PI / kappa * _I_erf(round(U, 10))
    t_back = SQRT_PI / kappa * _I_erfcx(round(U, 10))
    t_cycle_bertram = 2.0 * np.pi / kappa * special.erfi(U)
    return {"zero_to_band": t_out, "band_to_zero": t_back, "cycle_mean_rule": t_out + t_back,
            "cycle_bertram": t_cycle_bertram}


def profit_rate(z: float, cost_over_sigma: float, rule: str = "mean") -> float:
    """Expected profit per unit time in units of ``kappa * sigma_eq`` (``kappa = 1``)."""
    t = expected_times(z, 1.0)
    if rule == "mean":
        return (z - cost_over_sigma) / t["cycle_mean_rule"]
    if rule == "bertram":
        return (2.0 * z - cost_over_sigma) / t["cycle_bertram"]
    raise ValueError(rule)


def optimal_entry(cost_over_sigma: float, rule: str = "mean", z_max: float = 6.0) -> tuple:
    """Return ``(z_star, f_star)``: the profit-rate maximising band and the rate it attains."""
    c = max(float(cost_over_sigma), 0.0)
    lo = c / (2.0 if rule == "bertram" else 1.0) + 1e-6
    if lo >= z_max:
        return z_max, profit_rate(z_max, c, rule)
    res = optimize.minimize_scalar(lambda z: -profit_rate(z, c, rule), bounds=(lo, z_max),
                                   method="bounded", options={"xatol": 1e-6})
    return float(res.x), float(-res.fun)


def simulate_rule(z: float, kappa: float, sigma_eq: float, cost: float, rule: str = "mean",
                  n_steps: int = 400_000, dt: float = 0.01, seed: int = 0, n_paths: int = 1,
                  chunk: int = 2048) -> dict:
    """Monte Carlo check of :func:`profit_rate`: ``n_paths`` exact OU paths sampled every ``dt``.

    Every path starts flat at a renewal point of the rule (the mean for the
    "mean" rule, ``+u`` for Bertram's rule), so the profits and durations of
    completed cycles form a renewal-reward sequence. The profit rate is the
    ratio estimator (profit of completed cycles) / (time up to the end of the
    last completed cycle), with a delta-method standard error computed across
    the independent paths (``nan`` for a single path). Monitoring is discrete:
    a band is detected only at the sampling dates, so the rate converges to the
    continuous-monitoring value of :func:`profit_rate` as ``dt -> 0`` (with an
    error of order ``sqrt(dt)``).
    """
    rng = np.random.default_rng(seed)
    b = np.exp(-kappa * dt)
    sd = sigma_eq * np.sqrt(1 - b * b)
    u = z * sigma_eq
    n = int(n_paths)
    x = np.full(n, 0.0 if rule == "mean" else u)
    pos = np.zeros(n, dtype=np.int8)
    entry_px = np.zeros(n)
    profit = np.zeros(n)
    trades = np.zeros(n, dtype=np.int64)
    t_last = np.zeros(n)
    t = 0
    while t < n_steps:
        m = min(chunk, n_steps - t)
        eps = sd * rng.standard_normal((m, n))
        for j in range(m):
            x = b * x + eps[j]
            step = t + j + 1
            if rule == "mean":
                flat = pos == 0
                ex = ((pos == 1) & (x >= 0)) | ((pos == -1) & (x <= 0))
                if ex.any():
                    profit[ex] += pos[ex] * (x[ex] - entry_px[ex]) - cost
                    trades[ex] += 1
                    t_last[ex] = step
                    pos[ex] = 0
                go_s = flat & (x >= u)
                go_l = flat & (x <= -u)
                if go_s.any():
                    pos[go_s] = -1
                    entry_px[go_s] = x[go_s]
                if go_l.any():
                    pos[go_l] = 1
                    entry_px[go_l] = x[go_l]
            elif rule == "bertram":   # long at -u, exit at +u
                flat = pos == 0
                ex = (pos == 1) & (x >= u)
                if ex.any():
                    profit[ex] += x[ex] - entry_px[ex] - cost
                    trades[ex] += 1
                    t_last[ex] = step
                    pos[ex] = 0
                go_l = flat & (x <= -u)
                if go_l.any():
                    pos[go_l] = 1
                    entry_px[go_l] = x[go_l]
            else:
                raise ValueError(rule)
        t += m
    T_i = t_last * dt
    tot_T = T_i.sum()
    rate = profit.sum() / tot_T if tot_T > 0 else np.nan
    if n > 1 and tot_T > 0:
        resid = profit - rate * T_i
        se = np.sqrt(n / (n - 1) * np.sum(resid ** 2)) / tot_T
    else:
        se = np.nan
    scale = kappa * sigma_eq
    return {"profit_rate": rate, "se": se, "trades": int(trades.sum()), "rate_std_units": rate / scale,
            "se_std_units": se / scale, "time": float(tot_T)}

