r"""Ornstein-Uhlenbeck spread model: estimation, bias correction, uncertainty.

The OU process :math:`dX_t = \kappa(\theta - X_t)\,dt + \sigma\,dW_t` sampled every
:math:`\Delta` (one trading day here) is *exactly* an AR(1)::

    X_{t+1} = theta (1 - b) + b X_t + eps_t,   b = exp(-kappa Delta),
    eps_t ~ N(0, sigma^2 (1 - b^2) / (2 kappa)),

so the conditional MLE of the OU parameters is OLS of ``X_{t+1}`` on
``[1, X_t]`` followed by the change of variables

    kappa = -log(b) / Delta,  theta = a / (1 - b),  sigma_eq = sd(eps) / sqrt(1 - b^2),
    half-life = log(2) / kappa.

Two finite-sample problems matter enormously for pairs trading and are both
handled here:

1. **Kendall (1954) bias.** OLS of an AR(1) with an estimated mean is biased
   towards zero: ``E[b_hat] ~ b - (1 + 3b) / n``. Because ``b`` is close to
   one for any spread worth trading, the bias makes mean reversion look
   *faster* than it is (half-lives too short). :func:`fit_ou` reports the
   first-order corrected ``b = (n b_hat + 1) / (n - 3)``.
2. **Half-life uncertainty.** The half-life is a convex function of ``b`` that
   explodes as ``b -> 1``; a symmetric confidence interval for ``b`` that
   reaches 1 maps to an *unbounded* interval for the half-life.
   :func:`half_life_ci` maps a Wald interval for ``b`` into a half-life interval
   and also offers a parametric-bootstrap interval.

On top of this, when the spread is the residual of an estimated cointegrating
regression (Engle-Granger), the hedge ratio was chosen to make it look as
stationary as possible, and when a pair is *selected because* its test
statistic is extreme, the estimates are additionally subject to a winner's
curse. Both effects are quantified in the Monte Carlo study.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

__all__ = ["OUFit", "fit_ou", "fit_ou_batch", "half_life_ci", "simulate_ou", "ou_from_ar1"]

LN2 = np.log(2.0)


@dataclass
class OUFit:
    a: float
    b: float              # AR(1) coefficient (OLS)
    b_bc: float           # Kendall bias-corrected AR(1) coefficient
    sd_eps: float
    n: int
    theta: float          # long-run mean
    kappa: float          # mean-reversion speed per period (OLS)
    sigma_eq: float       # stationary standard deviation
    half_life: float      # OLS half-life in periods (inf if b >= 1)
    half_life_bc: float   # bias-corrected half-life
    se_b: float           # OLS standard error of b

    def to_dict(self):
        return asdict(self)


def _hl(b):
    b = np.asarray(b, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        hl = np.where((b > 0) & (b < 1), -LN2 / np.log(b), np.inf)
        hl = np.where(b <= 0, 0.0, hl)
    return hl


def ou_from_ar1(a, b, sd_eps, dt: float = 1.0):
    """Map AR(1) parameters to (theta, kappa, sigma, sigma_eq)."""
    a, b, sd_eps = (np.asarray(v, dtype=float) for v in (a, b, sd_eps))
    with np.errstate(divide="ignore", invalid="ignore"):
        valid = (b > 0) & (b < 1)
        kappa = np.where(valid, -np.log(b) / dt, np.nan)
        theta = np.where(valid, a / (1 - b), np.nan)
        sigma_eq = np.where(valid, sd_eps / np.sqrt(1 - b ** 2), np.nan)
        sigma = np.where(valid, sigma_eq * np.sqrt(2 * kappa), np.nan)
    return theta, kappa, sigma, sigma_eq


def fit_ou_batch(S: np.ndarray, dt: float = 1.0) -> dict:
    """Vectorised OU/AR(1) fit for every row of ``S`` (shape (n, T)). Returns a dict of arrays."""
    S = np.atleast_2d(np.asarray(S, dtype=float))
    x0, x1 = S[:, :-1], S[:, 1:]
    n = x0.shape[1]
    m0 = x0.mean(axis=1, keepdims=True)
    m1 = x1.mean(axis=1, keepdims=True)
    c0, c1 = x0 - m0, x1 - m1
    sxx = np.einsum("nt,nt->n", c0, c0)
    b = np.einsum("nt,nt->n", c0, c1) / np.where(sxx > 0, sxx, np.nan)
    a = m1[:, 0] - b * m0[:, 0]
    eps = c1 - b[:, None] * c0
    sd_eps = np.sqrt(np.einsum("nt,nt->n", eps, eps) / (n - 2))
    se_b = sd_eps / np.sqrt(sxx)
    b_bc = (n * b + 1.0) / (n - 3.0)
    theta, kappa, sigma, sigma_eq = ou_from_ar1(a, b, sd_eps, dt)
    return {"a": a, "b": b, "b_bc": b_bc, "sd_eps": sd_eps, "se_b": se_b, "n": np.full(len(b), n),
            "theta": theta, "kappa": kappa, "sigma": sigma, "sigma_eq": sigma_eq,
            "half_life": _hl(b) * dt, "half_life_bc": _hl(np.minimum(b_bc, 1.0)) * dt}


def fit_ou(x, dt: float = 1.0) -> OUFit:
    r = fit_ou_batch(np.asarray(x, dtype=float)[None, :], dt)
    g = {k: float(np.asarray(v)[0]) for k, v in r.items()}
    return OUFit(a=g["a"], b=g["b"], b_bc=g["b_bc"], sd_eps=g["sd_eps"], n=int(g["n"]), theta=g["theta"],
                 kappa=g["kappa"], sigma_eq=g["sigma_eq"], half_life=g["half_life"],
                 half_life_bc=g["half_life_bc"], se_b=g["se_b"])


def half_life_ci(x, level: float = 0.95, method: str = "wald", n_boot: int = 999,
                 seed: int = 0, dt: float = 1.0) -> tuple:
    """Confidence interval for the half-life.

    ``method="wald"`` maps the Wald interval of ``b`` through the half-life
    function (monotone, so the coverage is that of the interval for ``b``;
    ``"delta"`` is accepted as an alias for backward compatibility);
    ``method="boot"`` is a parametric bootstrap of the fitted AR(1) using the
    bias-corrected coefficient (percentile interval). Upper limits are ``inf``
    whenever the data cannot exclude a unit root at the chosen level.
    """
    from scipy.stats import norm

    f = fit_ou(x, dt)
    if method in ("wald", "delta"):
        zc = norm.ppf(0.5 + level / 2)
        lo_b, hi_b = f.b - zc * f.se_b, f.b + zc * f.se_b
        return float(_hl(lo_b) * dt), float(_hl(hi_b) * dt)
    rng = np.random.default_rng(seed)
    b_true = min(f.b_bc, 0.9999)
    sims = simulate_ou_ar1(n_boot, f.n + 1, f.a, b_true, f.sd_eps, rng, x0=np.asarray(x)[0])
    hb = fit_ou_batch(sims, dt)["half_life"]
    q = np.quantile(hb, [0.5 - level / 2, 0.5 + level / 2])
    return float(q[0]), float(q[1])


def simulate_ou_ar1(n_paths: int, T: int, a: float, b: float, sd_eps: float, rng, x0=None) -> np.ndarray:
    """Simulate AR(1) paths ``x_{t+1} = a + b x_t + eps`` (stationary start unless ``x0`` given)."""
    out = np.empty((n_paths, T))
    if x0 is None:
        mu = a / (1 - b) if b < 1 else 0.0
        sd0 = sd_eps / np.sqrt(1 - b ** 2) if b < 1 else sd_eps
        out[:, 0] = mu + sd0 * rng.standard_normal(n_paths)
    else:
        out[:, 0] = x0
    eps = sd_eps * rng.standard_normal((n_paths, T - 1))
    for t in range(1, T):
        out[:, t] = a + b * out[:, t - 1] + eps[:, t - 1]
    return out


def simulate_ou(n_paths: int, T: int, kappa: float, sigma_eq: float, theta: float = 0.0,
                dt: float = 1.0, rng=None, stationary_start: bool = True) -> np.ndarray:
    """Exact simulation of OU paths on a grid of step ``dt`` (``T`` points)."""
    rng = np.random.default_rng() if rng is None else rng
    b = np.exp(-kappa * dt)
    sd_eps = sigma_eq * np.sqrt(1 - b ** 2)
    x0 = None if stationary_start else theta
    return simulate_ou_ar1(n_paths, T, theta * (1 - b), b, sd_eps, rng, x0=x0)
