"""Loading, cleaning and describing the price panel; transaction-cost estimates.

The downloader (``scripts/00_download_data.py``) writes one wide CSV per field
(``adj_close``, ``close``, ``open``, ``high``, ``low``, ``volume``). Everything
downstream works on *log adjusted closes* for statistics and on adjusted closes
for P&L (adjusted prices make a held position's P&L include dividends, and
the short leg pay them).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

__all__ = ["Panel", "load_panel", "quality_report", "abdi_ranaldo_halfspread", "ROOT"]

ROOT = Path(__file__).resolve().parents[2]
FIELDS = ("adj_close", "close", "open", "high", "low", "volume")


@dataclass
class Panel:
    adj: pd.DataFrame                    # adjusted close (Date x ticker)
    close: Optional[pd.DataFrame] = None
    high: Optional[pd.DataFrame] = None
    low: Optional[pd.DataFrame] = None
    volume: Optional[pd.DataFrame] = None
    manifest: Optional[dict] = None

    @property
    def tickers(self):
        return list(self.adj.columns)

    @property
    def dates(self):
        return self.adj.index

    @property
    def logp(self) -> pd.DataFrame:
        return np.log(self.adj)

    def dollar_volume(self) -> Optional[pd.DataFrame]:
        if self.volume is None or self.close is None:
            return None
        return self.close * self.volume


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index).normalize()
    df.index.name = "Date"
    return df.sort_index()


def load_panel(raw_dir: Optional[str | Path] = None, start: Optional[str] = None,
               end: Optional[str] = None) -> Panel:
    """Load the panel written by the downloader (``data/raw`` by default)."""
    raw = Path(raw_dir) if raw_dir else ROOT / "data" / "raw"
    frames: Dict[str, pd.DataFrame] = {}
    for f in FIELDS:
        for ext in (".csv.gz", ".csv"):
            p = raw / f"{f}{ext}"
            if p.exists():
                frames[f] = _read(p)
                break
    if "adj_close" not in frames:
        raise FileNotFoundError(f"no adj_close.csv(.gz) in {raw}; run `bash get_data.sh` first")
    adj = frames["adj_close"]
    # keep rows where at least one security traded; drop columns that never traded
    adj = adj.dropna(how="all").dropna(axis=1, how="all")
    adj = adj.where(adj > 0)
    if start:
        adj = adj.loc[pd.Timestamp(start):]
    if end:
        adj = adj.loc[:pd.Timestamp(end)]
    idx, cols = adj.index, adj.columns

    def align(name):
        df = frames.get(name)
        return None if df is None else df.reindex(index=idx, columns=cols)

    man = None
    mp = raw / "manifest.json"
    if mp.exists():
        man = json.loads(mp.read_text())
    return Panel(adj=adj, close=align("close"), high=align("high"), low=align("low"),
                 volume=align("volume"), manifest=man)


def quality_report(panel: Panel, jump: float = 0.35) -> pd.DataFrame:
    """Per-ticker data-quality summary: coverage, gaps, stale prices, suspicious jumps.

    A "jump" is a daily |log return| above ``jump``; most are genuine (2008,
    2020), some are unadjusted corporate actions (spin-offs are not always
    adjusted in Yahoo data) -- exactly the kind of event that breaks a pair.
    """
    lp = panel.logp
    r = lp.diff()
    rows = []
    for t in lp.columns:
        s = lp[t]
        fv, lv = s.first_valid_index(), s.last_valid_index()
        live = s.loc[fv:lv]
        rr = r[t].loc[fv:lv].dropna()
        rows.append({
            "ticker": t, "first": fv.date() if fv is not None else None, "last": lv.date() if lv is not None else None,
            "n_obs": int(live.notna().sum()), "gaps": int(live.isna().sum()),
            "stale_days": int((rr == 0).sum()),
            "n_jumps": int((rr.abs() > jump).sum()),
            "max_abs_ret": float(rr.abs().max()) if len(rr) else np.nan,
            "ann_vol": float(rr.std() * np.sqrt(252)) if len(rr) > 2 else np.nan,
        })
    return pd.DataFrame(rows).set_index("ticker")


def abdi_ranaldo_halfspread(panel: Panel, window: int = 252, min_periods: int = 60) -> Optional[pd.DataFrame]:
    """Rolling Abdi-Ranaldo (2017) effective half-spread from close, high and low prices.

    ``S^2 = 4 E[(c_t - eta_t)(c_t - eta_{t+1})]`` with ``c`` the log close and
    ``eta`` the log mid-range ``(log H + log L)/2``. Negative moment estimates
    are set to zero, as in the original paper. The value on date ``t`` uses
    only data up to ``t`` (the last product needs ``eta_t``, so it is lagged
    by one day to avoid peeking at ``t+1``).
    """
    if panel.high is None or panel.low is None or panel.close is None:
        return None
    c = np.log(panel.close)
    eta = 0.5 * (np.log(panel.high) + np.log(panel.low))
    prod = (c - eta) * (c - eta.shift(-1))
    prod = prod.shift(1)  # the product for day t-1 becomes known at t
    m = prod.rolling(window, min_periods=min_periods).mean()
    s2 = 4.0 * m.clip(lower=0.0)
    return np.sqrt(s2) / 2.0
