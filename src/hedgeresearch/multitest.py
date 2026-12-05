"""Multiple-testing control for pair scans.

A formation window of this study tests roughly two thousand candidate pairs.
At a nominal 5 % level about one hundred pairs "pass" even if *no* pair is
cointegrated, so the raw count of significant pairs says almost nothing. This
module provides the standard corrections and an estimate of the share of true
null hypotheses:

* Bonferroni and Holm (1979): control the family-wise error rate.
* Benjamini-Hochberg (1995): controls the false discovery rate (FDR) under
  independence or positive regression dependence (PRDS).
* Benjamini-Yekutieli (2001): controls the FDR under arbitrary dependence
  (pairs sharing a leg have dependent statistics).
* Storey (2002) ``pi0``: the fraction of tested pairs that are *not*
  cointegrated, estimated from the flat right tail of the p-value histogram.

and the Bayesian bookkeeping that ties power, prevalence and the false
discovery proportion together (:func:`positive_predictive_value`).
"""

from __future__ import annotations

import numpy as np

__all__ = ["bonferroni", "holm", "benjamini_hochberg", "benjamini_yekutieli", "storey_pi0",
           "positive_predictive_value", "bh_threshold"]


def bonferroni(p, alpha: float = 0.05) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return p <= alpha / max(np.sum(np.isfinite(p)), 1)


def holm(p, alpha: float = 0.05) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    ok = np.isfinite(p)
    m = ok.sum()
    rej = np.zeros(p.shape, dtype=bool)
    idx = np.flatnonzero(ok)[np.argsort(p[ok])]
    for k, i in enumerate(idx):
        if p[i] <= alpha / (m - k):
            rej[i] = True
        else:
            break
    return rej


def _step_up(p, q, c_m=1.0):
    p = np.asarray(p, dtype=float)
    ok = np.isfinite(p)
    m = ok.sum()
    rej = np.zeros(p.shape, dtype=bool)
    if m == 0:
        return rej, 0.0
    idx = np.flatnonzero(ok)[np.argsort(p[ok])]
    ps = p[idx]
    crit = q * np.arange(1, m + 1) / (m * c_m)
    below = np.flatnonzero(ps <= crit)
    if below.size == 0:
        return rej, 0.0
    kmax = below.max()
    rej[idx[: kmax + 1]] = True
    return rej, float(crit[kmax])


def benjamini_hochberg(p, q: float = 0.10) -> np.ndarray:
    """Boolean rejections of the BH step-up procedure at FDR level ``q``."""
    return _step_up(p, q)[0]


def bh_threshold(p, q: float = 0.10) -> float:
    """The p-value cut-off implied by BH at level ``q`` (0 if nothing is rejected)."""
    return _step_up(p, q)[1]


def benjamini_yekutieli(p, q: float = 0.10) -> np.ndarray:
    m = np.sum(np.isfinite(np.asarray(p, dtype=float)))
    c_m = np.sum(1.0 / np.arange(1, m + 1)) if m else 1.0
    return _step_up(p, q, c_m)[0]


def storey_pi0(p, lam: float = 0.5, smoother: bool = False) -> float:
    """Storey (2002) estimate of the proportion of true nulls.

    ``pi0 = #{p > lam} / (m (1 - lam))``. With the default ``lam = 0.5`` the
    estimator is slightly conservative (biased towards 1 if some alternatives
    have large p-values) but has low variance. ``smoother=True`` uses the
    Storey-Tibshirani (2003) cubic smoother over ``lam`` in [0.05, 0.95]
    evaluated at 0.95 (less biased, noisier). The result is clipped to [0, 1].
    """
    p = np.asarray(p, dtype=float)
    p = p[np.isfinite(p)]
    if len(p) == 0:
        return np.nan
    if not smoother:
        return float(np.clip(np.mean(p > lam) / (1 - lam), 0.0, 1.0))
    lambdas = np.arange(0.05, 0.96, 0.05)
    pi0 = np.array([np.mean(p > l_) / (1 - l_) for l_ in lambdas])
    coef = np.polyfit(lambdas, pi0, 3)
    return float(np.clip(np.polyval(coef, lambdas[-1]), 0.0, 1.0))


def positive_predictive_value(prior_true: float, power: float, alpha: float) -> float:
    """P(pair truly cointegrated | test rejects) by Bayes' rule.

    ``prior_true`` is the share of tested pairs that are cointegrated (1 - pi0),
    ``power`` the probability that the test rejects for a cointegrated pair and
    ``alpha`` the probability that it rejects for a non-cointegrated one.
    """
    num = prior_true * power
    den = num + (1.0 - prior_true) * alpha
    return float(num / den) if den > 0 else np.nan
