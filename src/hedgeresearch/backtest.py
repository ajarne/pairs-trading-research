"""Pair-trading simulator with honest accounting.

Design choices (each one removes a common source of backtest inflation):

* **Signals use information up to the close of day t; orders execute at the
  close of day t + lag** (``lag=1`` by default). Trading at the same close
  that produced the signal exploits bid-ask bounce (Gatev et al. 2006 report
  that waiting one day removes a sizeable part of distance-method profits).
* **Positions are held in shares.** At entry the hedge ratio known at that
  time fixes the number of shares of each leg; the shares are not changed
  until exit. Daily P&L is ``shares x price change`` of the two legs -- the
  P&L of a portfolio one could actually hold. Computing P&L as the change of a
  "spread" whose hedge ratio is re-estimated every day (common in tutorials)
  books the filter's own revisions as trading profit; :func:`naive_spread_pnl`
  reproduces that mistake for the Monte Carlo demonstration.
* **Costs** are charged on every traded dollar of each leg (ticker-specific
  one-way cost: half bid-ask spread + commission/impact), plus a borrow fee
  on the short leg while the position is open.
* **Capital**: each pair slot commits $1; a trade opens $2 of gross exposure
  (``2/(1+|b|)`` dollars of ``y`` against ``2b/(1+|b|)`` dollars of ``x``),
  i.e. $1 long / $1 short when ``b = 1``, the convention of Gatev, Goetzmann
  & Rouwenhorst (2006). Returns are P&L per dollar of committed capital.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

__all__ = ["TradeRules", "desired_positions", "simulate_pair", "naive_spread_pnl"]

EXIT_CODES = {0: "open", 1: "convergence", 2: "stop_loss", 3: "time_stop", 4: "end_of_period"}


@dataclass(frozen=True)
class TradeRules:
    entry: float = 2.0            # open when |z| >= entry
    exit: float = 0.0             # close a long-spread position when z >= -exit (short: z <= exit)
    stop: float = 4.0             # stop out when |z| >= stop (np.inf disables)
    max_hold: Optional[int] = None  # time stop in trading days
    lag: int = 1                  # execution delay in days
    disable_after_stop: bool = True   # a stopped-out pair is not traded again this period


def desired_positions(z: np.ndarray, rules: TradeRules, entry: Optional[np.ndarray] = None):
    """State machine: target position (+1 long spread, -1 short spread, 0 flat) after each close.

    Returns (positions, reasons) where ``reasons[t]`` is the exit code of a
    position closed at ``t`` (0 if none). ``entry`` may be a per-day array of
    entry bands (OU-optimal thresholds).
    """
    n = len(z)
    pos = np.zeros(n, dtype=np.int8)
    why = np.zeros(n, dtype=np.int8)
    cur, hold, disabled = 0, 0, False
    for t in range(n):
        zt = z[t]
        ent = rules.entry if entry is None else entry[t]
        if not np.isfinite(zt):
            pos[t] = cur
            continue
        if cur == 0:
            if not disabled and abs(zt) < rules.stop:
                if zt >= ent:
                    cur, hold = -1, 0
                elif zt <= -ent:
                    cur, hold = 1, 0
        else:
            hold += 1
            if (cur == 1 and zt >= -rules.exit) or (cur == -1 and zt <= rules.exit):
                why[t], cur = 1, 0
            elif abs(zt) >= rules.stop:
                why[t], cur = 2, 0
                disabled = rules.disable_after_stop
            elif rules.max_hold is not None and hold >= rules.max_hold:
                why[t], cur = 3, 0
        pos[t] = cur
    return pos, why


def simulate_pair(z, beta, py, px, rules: TradeRules, cost_y: float = 0.0005, cost_x: float = 0.0005,
                  borrow_annual: float = 0.0025, entry=None, pair_id=None):
    """Simulate one pair over one trading window.

    Parameters
    ----------
    z, beta : arrays (n,)  signal and hedge ratio known at each close
    py, px  : arrays (n,)  adjusted prices of the two legs (for P&L)
    cost_y, cost_x : one-way proportional cost of each leg (e.g. 0.0005 = 5 bp)
    borrow_annual : annual fee on the short leg's market value

    Returns
    -------
    pnl_net, pnl_gross : arrays (n,) daily P&L per $1 committed
    trades : list of dicts
    """
    z = np.asarray(z, dtype=float)
    beta = np.asarray(beta, dtype=float)
    py = np.asarray(py, dtype=float)
    px = np.asarray(px, dtype=float)
    n = len(z)
    target, why = desired_positions(z, rules, entry)
    # executed position: target shifted by the execution lag; forced flat at the last day
    exe = np.zeros(n, dtype=np.int8)
    if rules.lag > 0:
        exe[rules.lag:] = target[:-rules.lag]
    else:
        exe[:] = target
    exe[-1] = 0
    reason_at_exec = np.zeros(n, dtype=np.int8)
    if rules.lag > 0:
        reason_at_exec[rules.lag:] = why[:-rules.lag]
    else:
        reason_at_exec[:] = why

    pnl_g = np.zeros(n)
    cost = np.zeros(n)
    trades = []
    ny = nx = 0.0
    cur = 0
    open_t = None
    entry_info = {}
    borrow_daily = borrow_annual / 252.0
    for t in range(n):
        if t > 0 and cur != 0:
            pnl_g[t] += ny * (py[t] - py[t - 1]) + nx * (px[t] - px[t - 1])
            short_mv = (-ny * py[t] if ny < 0 else 0.0) + (-nx * px[t] if nx < 0 else 0.0)
            cost[t] += borrow_daily * short_mv
        new = int(exe[t])
        if new != cur:
            # close existing position
            if cur != 0:
                c = cost_y * abs(ny * py[t]) + cost_x * abs(nx * px[t])
                cost[t] += c
                # a close without a recorded reason can only be the forced close on the last day
                code = int(reason_at_exec[t]) or 4
                gross = float(np.sum(pnl_g[open_t + 1:t + 1]))
                costs = float(np.sum(cost[open_t:t + 1]))
                trades.append({**entry_info, "exit_t": t, "exit_z": float(z[t]) if np.isfinite(z[t]) else np.nan,
                               "reason": EXIT_CODES.get(code, "end_of_period"), "days": t - open_t,
                               "gross": gross, "costs": costs, "net": gross - costs, "pair": pair_id})
                ny = nx = 0.0
                cur = 0
            # open new position
            if new != 0:
                tb = t - rules.lag if t - rules.lag >= 0 else t
                b = beta[tb]
                if not np.isfinite(b):
                    exe[t:] = 0
                    continue
                wy = 2.0 / (1.0 + abs(b))
                wx = -2.0 * b / (1.0 + abs(b))
                ny = new * wy / py[t]
                nx = new * wx / px[t]
                cost[t] += cost_y * abs(ny * py[t]) + cost_x * abs(nx * px[t])
                cur = new
                open_t = t
                entry_info = {"entry_t": t, "side": int(new), "entry_z": float(z[tb]), "beta": float(b)}
    return pnl_g - cost, pnl_g, trades


def naive_spread_pnl(z, spread, rules: TradeRules):
    """The *wrong* P&L: position x change of a spread whose hedge ratio moves every day.

    Used only to demonstrate how much fictitious profit this accounting
    creates when ``spread`` is built from a time-varying (Kalman) hedge ratio.
    """
    pos, _ = desired_positions(np.asarray(z, dtype=float), rules)
    s = np.asarray(spread, dtype=float)
    held = np.zeros(len(s))
    if rules.lag > 0:
        held[rules.lag:] = pos[:-rules.lag]
    else:
        held[:] = pos
    pnl = np.zeros(len(s))
    pnl[1:] = held[:-1] * np.diff(s)
    return np.nan_to_num(pnl)
