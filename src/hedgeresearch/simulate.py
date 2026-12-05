"""Data-generating processes for the Monte Carlo study.

All functions return *log prices* with shape ``(n_paths, T)`` and take a numpy
``Generator`` so that every experiment is reproducible from one seed.

* :func:`garch_t` -- GARCH(1,1) shocks with Student-t innovations, scaled to a
  target unconditional daily volatility (fat tails + volatility clustering,
  the two stylised facts that break textbook i.i.d. assumptions).
* :func:`null_pair` -- two random walks with correlated increments and no
  cointegration (H0). This is what most "highly correlated" stock pairs are.
* :func:`cointegrated_pair` -- ``y = alpha + beta x + s`` with ``x`` a random
  walk and ``s`` an AR(1)/OU spread with a given half-life (H1).
* :func:`broken_pair` -- cointegrated until a random break date, after which
  the spread becomes a random walk (a "pair that breaks down").
"""

from __future__ import annotations

import numpy as np

__all__ = ["garch_t", "null_pair", "cointegrated_pair", "broken_pair"]


def garch_t(n: int, T: int, rng, vol: float = 0.015, a: float = 0.08, b: float = 0.90,
            nu: float = 5.0) -> np.ndarray:
    """GARCH(1,1)-t shocks with unconditional standard deviation ``vol``."""
    omega = vol ** 2 * (1 - a - b)
    z = rng.standard_t(nu, size=(n, T)) / np.sqrt(nu / (nu - 2))
    eps = np.empty((n, T))
    h = np.full(n, vol ** 2)
    for t in range(T):
        eps[:, t] = np.sqrt(h) * z[:, t]
        h = omega + a * eps[:, t] ** 2 + b * h
    return eps


def garch_t_common(n: int, T: int, rng, vol: float = 0.015, a: float = 0.08, b: float = 0.90,
                   nu: float = 5.0) -> tuple:
    """Two GARCH(1,1)-t shock series that share one conditional variance (common volatility regimes)."""
    omega = vol ** 2 * (1 - a - b)
    scale = np.sqrt(nu / (nu - 2))
    z1 = rng.standard_t(nu, size=(n, T)) / scale
    z2 = rng.standard_t(nu, size=(n, T)) / scale
    e1, e2 = np.empty((n, T)), np.empty((n, T))
    h = np.full(n, vol ** 2)
    for t in range(T):
        s = np.sqrt(h)
        e1[:, t], e2[:, t] = s * z1[:, t], s * z2[:, t]
        h = omega + a * 0.5 * (e1[:, t] ** 2 + e2[:, t] ** 2) + b * h
    return e1, e2


def _shocks(n, T, rng, vol, dist):
    if dist == "normal":
        return vol * rng.standard_normal((n, T))
    if dist == "garch-t":
        return garch_t(n, T, rng, vol=vol)
    raise ValueError(dist)


def null_pair(n: int, T: int, rng, rho: float = 0.0, vol_y: float = 0.015, vol_x: float = 0.015,
              drift_y: float = 0.0, drift_x: float = 0.0, dist: str = "normal") -> tuple:
    """Two non-cointegrated random walks whose increments have correlation ``rho``.

    ``dist="garch-t-common"`` gives both legs one shared GARCH variance (common volatility regimes).
    """
    if dist == "garch-t-common":
        e1, e2 = garch_t_common(n, T, rng, vol=1.0)
    else:
        e1 = _shocks(n, T, rng, 1.0, dist)
        e2 = _shocks(n, T, rng, 1.0, dist)
    ex = e1
    ey = rho * e1 + np.sqrt(1 - rho ** 2) * e2
    x = np.cumsum(drift_x + vol_x * ex, axis=1)
    y = np.cumsum(drift_y + vol_y * ey, axis=1)
    return y, x


def cointegrated_pair(n: int, T: int, rng, half_life: float, sigma_eq: float = 0.05, beta: float = 1.0,
                      alpha: float = 0.0, vol_x: float = 0.015, drift_x: float = 0.0,
                      dist: str = "normal") -> tuple:
    """``y = alpha + beta x + s`` with ``s`` an AR(1) with the given half-life (in days)."""
    b = 0.5 ** (1.0 / half_life)
    sd_eps = sigma_eq * np.sqrt(1 - b * b)
    x = np.cumsum(drift_x + _shocks(n, T, rng, vol_x, dist), axis=1)
    eta = _shocks(n, T, rng, sd_eps, dist)
    s = np.empty((n, T))
    s[:, 0] = sigma_eq * rng.standard_normal(n)
    for t in range(1, T):
        s[:, t] = b * s[:, t - 1] + eta[:, t]
    return alpha + beta * x + s, x


def broken_pair(n: int, T: int, rng, half_life: float, break_at, sigma_eq: float = 0.05,
                vol_x: float = 0.015) -> tuple:
    """Cointegrated until ``break_at`` (int or array of ints), then the spread follows a random walk."""
    y, x = cointegrated_pair(n, T, rng, half_life, sigma_eq=sigma_eq, vol_x=vol_x)
    s = y - x
    br = np.broadcast_to(np.asarray(break_at), (n,))
    b = 0.5 ** (1.0 / half_life)
    sd_eps = sigma_eq * np.sqrt(1 - b * b)
    for i in range(n):
        k = int(br[i])
        if k < T:
            steps = sd_eps * rng.standard_normal(T - k)
            s[i, k:] = s[i, k - 1] + np.cumsum(steps) if k > 0 else np.cumsum(steps)
    return x + s, x
