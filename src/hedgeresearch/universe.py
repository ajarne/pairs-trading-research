"""Investment universe used by the study.

The universe is organised in *groups*. Candidate pairs are formed only inside a
group, which encodes an economic prior ("these two securities are exposed to the
same fundamental risks") and keeps the number of hypotheses tested per period in
the low thousands instead of the tens of thousands.

Three kinds of groups exist:

* ``etf:*``   exchange-traded funds. ``etf:broad_us`` contains three S&P 500
  funds (SPY, IVV, VOO) and ``etf:commodities`` two gold-bullion funds (GLD,
  IAU): pairs tracking the *same index*, cointegrated by construction -- the
  positive control of every test. ``etf:sectors`` contains three providers'
  versions of the nine sector funds (Select Sector SPDR, Vanguard, iShares),
  which cover the same sectors with *different* indices.
* ``stk:*``   single stocks of large US companies grouped by industry.

Every ticker below was still listed when the universe was written (2026).
Companies that were acquired or delisted earlier cannot be downloaded from
Yahoo Finance, so the stock universe is **survivorship biased**. The paper
discusses why this bias matters much less for a market-neutral pairs strategy
than for a long-only strategy, and where it still matters (break-ups caused by
takeovers are, by construction, under-represented).

This module has no third-party dependencies so that the data downloader can
import it on a machine that only has ``yfinance`` and ``pandas`` installed.
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Tuple

UNIVERSE: Dict[str, List[str]] = {
    # ------------------------------------------------------------------ ETFs
    "etf:broad_us": ["SPY", "IVV", "VOO", "VTI", "QQQ", "DIA", "IWM", "MDY", "RSP"],
    "etf:sectors": [
        # Select Sector SPDRs (Dec 1998)
        "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY",
        # Vanguard sector ETFs (Jan 2004)
        "VAW", "VDE", "VFH", "VIS", "VGT", "VDC", "VPU", "VHT", "VCR",
        # iShares US sector ETFs (2000)
        "IYM", "IYE", "IYF", "IYJ", "IYW", "IYK", "IDU", "IYH", "IYC",
    ],
    "etf:countries": [
        "EWA", "EWC", "EWG", "EWJ", "EWU", "EWH", "EWS", "EWT", "EWY", "EWZ",
        "EWW", "EWQ", "EWI", "EWP", "EWL", "EWN", "EWD", "EWK", "EWO", "EWM",
        "EZA", "EEM", "EFA", "FXI",
    ],
    "etf:fixed_income": ["TLT", "IEF", "SHY", "LQD", "AGG", "TIP", "HYG", "EMB", "MUB"],
    "etf:commodities": ["GLD", "IAU", "SLV", "GDX", "USO", "DBC", "DBA", "UNG"],
    "etf:industries": ["XOP", "OIH", "XME", "KRE", "KBE", "XHB", "ITB", "XRT", "SMH", "IBB", "IYT"],
    # ---------------------------------------------------------------- stocks
    "stk:energy": ["XOM", "CVX", "COP", "OXY", "EOG", "DVN", "APA", "SLB", "HAL",
                   "VLO", "MPC", "PSX", "EQT", "CTRA", "NOV"],
    "stk:banks": ["JPM", "BAC", "C", "WFC", "USB", "PNC", "TFC", "FITB", "KEY", "RF",
                  "HBAN", "MTB", "ZION", "BK", "STT", "GS", "MS", "SCHW"],
    "stk:insurance": ["TRV", "ALL", "PGR", "CB", "AIG", "MET", "PRU", "AFL", "HIG", "L", "CINF"],
    "stk:staples": ["KO", "PEP", "PG", "CL", "KMB", "CLX", "CHD", "GIS", "HSY", "MDLZ",
                    "CPB", "CAG", "SJM", "HRL", "MKC"],
    "stk:retail": ["WMT", "TGT", "COST", "HD", "LOW", "TJX", "ROST", "DG", "DLTR", "BBY", "KR"],
    "stk:pharma": ["JNJ", "PFE", "MRK", "LLY", "BMY", "ABT", "AMGN", "GILD"],
    "stk:managed_care": ["UNH", "CI", "ELV", "HUM", "CVS", "CNC", "MOH"],
    "stk:medtech": ["MDT", "BDX", "SYK", "BSX", "ZBH", "BAX", "EW"],
    "stk:semis": ["TXN", "ADI", "INTC", "AMD", "NVDA", "MU", "AMAT", "LRCX", "KLAC", "MCHP", "QCOM"],
    "stk:software_hw": ["AAPL", "MSFT", "ORCL", "IBM", "CSCO", "ADBE", "CRM", "INTU", "HPQ", "ACN"],
    "stk:utilities": ["DUK", "SO", "D", "AEP", "ED", "XEL", "PEG", "ES", "WEC", "ETR", "PPL",
                      "NEE", "DTE", "CMS", "AEE", "CNP", "EIX", "PCG", "LNT", "NI", "EXC"],
    "stk:transport": ["UNP", "CSX", "NSC", "CNI", "CP", "FDX", "UPS", "JBHT", "ODFL", "CHRW"],
    "stk:reits": ["SPG", "O", "PLD", "PSA", "EQR", "AVB", "VTR", "WELL", "BXP", "ESS",
                  "MAA", "UDR", "AMT", "CCI", "EXR", "KIM", "REG", "FRT"],
    "stk:industrials": ["HON", "MMM", "GE", "CAT", "DE", "EMR", "ETN", "ITW", "PH", "CMI", "DOV"],
    "stk:defense": ["LMT", "NOC", "GD", "RTX", "BA", "LHX", "TXT", "HII"],
    "stk:materials": ["NUE", "STLD", "FCX", "NEM", "APD", "ECL", "SHW", "PPG", "IP", "EMN",
                      "ALB", "VMC", "MLM", "BALL"],
    "stk:homebuilders": ["DHI", "LEN", "PHM", "TOL", "NVR", "KBH", "MTH"],
    "stk:telecom_media": ["T", "VZ", "CMCSA", "DIS"],
    "stk:payments": ["V", "MA", "AXP", "COF"],
    "stk:airlines": ["DAL", "UAL", "LUV", "AAL", "ALK", "JBLU"],
    "stk:restaurants": ["MCD", "YUM", "SBUX", "DRI", "CMG"],
    "stk:autos": ["F", "GM"],
}

# Funds that track the *same index* (S&P 500: SPY/IVV/VOO; gold bullion: GLD/IAU).
# Their spread is pure tracking error, so they are cointegrated in any reasonable
# sense: the positive control of the study.
SAME_INDEX_FAMILIES: List[Tuple[str, ...]] = [("SPY", "IVV", "VOO"), ("GLD", "IAU")]

# Funds from different providers covering the *same sector* but tracking
# different indices (S&P Select Sector capped indices for SPDR, MSCI IMI for
# Vanguard, Russell/Dow Jones for iShares; bank vs. regional-bank and
# homebuilder vs. home-construction funds). Economically closest of all
# non-identical pairs, but not cointegrated by construction: their index
# methodologies differ in caps, size coverage and constituents.
SAME_SECTOR_FAMILIES: List[Tuple[str, ...]] = [
    ("XLB", "VAW", "IYM"), ("XLE", "VDE", "IYE"), ("XLF", "VFH", "IYF"),
    ("XLI", "VIS", "IYJ"), ("XLK", "VGT", "IYW"), ("XLP", "VDC", "IYK"),
    ("XLU", "VPU", "IDU"), ("XLV", "VHT", "IYH"), ("XLY", "VCR", "IYC"),
    ("KBE", "KRE"), ("XHB", "ITB"),
]

# backwards-compatible name used by earlier versions of the scripts
EQUIVALENT_FAMILIES: List[Tuple[str, ...]] = SAME_INDEX_FAMILIES + SAME_SECTOR_FAMILIES

CATEGORIES = ["ETF-same-index", "ETF-same-sector", "ETF-related", "Stock-industry"]


def all_tickers() -> List[str]:
    """Every ticker in the universe, de-duplicated, in a stable order."""
    seen: Dict[str, None] = {}
    for members in UNIVERSE.values():
        for t in members:
            seen.setdefault(t, None)
    return list(seen)


def group_of(ticker: str) -> str:
    for g, members in UNIVERSE.items():
        if ticker in members:
            return g
    raise KeyError(ticker)


def asset_class(group: str) -> str:
    return group.split(":", 1)[0]


def _in_family(a: str, b: str, families) -> bool:
    return any(a in fam and b in fam for fam in families)


def is_same_index_pair(a: str, b: str) -> bool:
    return _in_family(a, b, SAME_INDEX_FAMILIES)


def is_same_sector_pair(a: str, b: str) -> bool:
    return _in_family(a, b, SAME_SECTOR_FAMILIES)


def is_equivalent_pair(a: str, b: str) -> bool:  # pragma: no cover - kept for compatibility
    return is_same_index_pair(a, b) or is_same_sector_pair(a, b)


def pair_category(a: str, b: str) -> str:
    """Coarse label used to stratify every result in the paper."""
    if is_same_index_pair(a, b):
        return "ETF-same-index"
    if is_same_sector_pair(a, b):
        return "ETF-same-sector"
    ga, gb = group_of(a), group_of(b)
    if asset_class(ga) == "etf" and asset_class(gb) == "etf":
        return "ETF-related"
    if asset_class(ga) == "stk" and asset_class(gb) == "stk":
        return "Stock-industry"
    return "Mixed"


def candidate_pairs(available: List[str] | None = None) -> List[Tuple[str, str, str]]:
    """All within-group pairs ``(a, b, group)`` with ``a < b`` alphabetically.

    ``available`` restricts the pairs to tickers that actually have data.
    """
    avail = None if available is None else set(available)
    out: List[Tuple[str, str, str]] = []
    for g, members in UNIVERSE.items():
        ms = [t for t in members if avail is None or t in avail]
        for a, b in combinations(sorted(set(ms)), 2):
            out.append((a, b, g))
    return out


if __name__ == "__main__":  # pragma: no cover - quick summary
    tick = all_tickers()
    pairs = candidate_pairs()
    print(f"{len(UNIVERSE)} groups, {len(tick)} tickers, {len(pairs)} within-group pairs")
    for g, m in UNIVERSE.items():
        print(f"  {g:22s} {len(m):3d} tickers  {len(m) * (len(m) - 1) // 2:4d} pairs")
