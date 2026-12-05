#!/usr/bin/env python3
"""Data checks quoted in the paper's Data section.

    python scripts/06_validate_data.py

1. Extreme daily moves: every |log return| above 35% (results/tables/data_jumps.csv).
2. Spin-off ex-dates of large constituents: the adjusted return on those days
   (results/tables/data_spinoffs.csv).
3. Independent cross-check: daily log returns of the tickers that also appear in
   the S&P 500 sample shipped with the ``skfolio`` package (a separate
   Yahoo-derived dataset, 1990-2022) are compared with ours
   (results/tables/data_crosscheck.csv). The dataset is read from an installed
   ``skfolio``, from data/external/sp500_dataset.csv.gz, or -- if neither exists
   -- extracted from the ``skfolio`` wheel fetched with ``pip download``.

Numbers are written to results/numbers.tex with the prefix ``data_``.
"""

from __future__ import annotations

import io
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hedgeresearch.data import load_panel  # noqa: E402
from hedgeresearch.report import TABLES, set_numbers  # noqa: E402

EXTERNAL = ROOT / "data" / "external" / "sp500_dataset.csv.gz"
SKFOLIO_VERSION = "1.7.0"
# (ticker, ex-date, event) -- large spin-offs among the universe's constituents
SPINOFFS = [("T", "2022-04-11", "AT&T: WarnerMedia"), ("EXC", "2022-02-02", "Exelon: Constellation Energy"),
            ("GE", "2023-01-04", "General Electric: GE HealthCare"), ("MMM", "2024-04-01", "3M: Solventum"),
            ("GE", "2024-04-02", "General Electric: GE Vernova")]


def load_skfolio_sp500() -> pd.DataFrame | None:
    try:
        from skfolio.datasets import load_sp500_dataset  # type: ignore
        return load_sp500_dataset()
    except Exception:
        pass
    if not EXTERNAL.exists():
        try:
            with tempfile.TemporaryDirectory() as tmp:
                subprocess.run([sys.executable, "-m", "pip", "download", f"skfolio=={SKFOLIO_VERSION}", "--no-deps",
                                "-d", tmp, "-q"], check=True, capture_output=True)
                whl = next(Path(tmp).glob("skfolio-*.whl"))
                with zipfile.ZipFile(whl) as z:
                    raw = z.read("skfolio/datasets/data/sp500_dataset.csv.gz")
            EXTERNAL.parent.mkdir(parents=True, exist_ok=True)
            EXTERNAL.write_bytes(raw)
        except Exception as exc:  # pragma: no cover - offline
            print(f"  skfolio dataset not available ({exc}); skipping the cross-check")
            return None
    return pd.read_csv(io.BytesIO(EXTERNAL.read_bytes()), compression="gzip", index_col=0, parse_dates=True)


def main():
    panel = load_panel(ROOT / "data" / "raw", start="2000-01-01")
    r = panel.logp.diff()
    numbers = {}

    # 1. extreme moves
    s = r.stack()
    big = s[s.abs() > 0.35].sort_index().reset_index()
    big.columns = ["date", "ticker", "log_return"]
    big.to_csv(TABLES / "data_jumps.csv", index=False)
    yr = big["date"].dt.year
    mar20 = big[(big["date"] >= "2020-03-01") & (big["date"] <= "2020-03-31")]
    numbers.update(data_n_jumps=str(len(big)), data_n_jumps_fin=str(int(((yr >= 2008) & (yr <= 2009)).sum())),
                   data_n_jumps_dotcom=str(int(((yr >= 2000) & (yr <= 2002)).sum())),
                   data_n_jumps_march=str(len(mar20)),
                   data_n_jumps_ninemarch=str(int((big["date"] == "2020-03-09").sum())),
                   data_jumps_ninemarch=", ".join(sorted(big.loc[big["date"] == "2020-03-09", "ticker"])),
                   data_n_jumps_tickers=str(big["ticker"].nunique()))
    print(f"{len(big)} daily moves above 35% in {big['ticker'].nunique()} tickers")

    # 2. spin-off ex-dates
    rows = []
    for t, d, ev in SPINOFFS:
        v = float(r.loc[d, t]) if (t in r and pd.Timestamp(d) in r.index) else np.nan
        rows.append({"ticker": t, "ex_date": d, "event": ev, "adj_log_return": v})
    sp = pd.DataFrame(rows)
    sp.to_csv(TABLES / "data_spinoffs.csv", index=False)
    a = sp["adj_log_return"].abs().dropna()
    numbers.update(data_spin_min=f"{100 * a.min():.1f}", data_spin_max=f"{100 * a.max():.1f}")
    print(sp.to_string(index=False))

    # 3. independent cross-check
    sk = load_skfolio_sp500()
    if sk is not None:
        common = [c for c in sk.columns if c in r.columns]
        a_ = np.log(sk[common]).diff()
        idx = a_.index.intersection(r.index)
        diff = (a_.loc[idx] - r.loc[idx, common]).abs().stack().dropna()
        per = diff.groupby(level=1).median()
        pd.DataFrame({"ticker": per.index, "median_abs_diff_bp": 1e4 * per.values}).to_csv(
            TABLES / "data_crosscheck.csv", index=False)
        numbers.update(data_xc_tickers=str(len(common)), data_xc_days=f"{len(idx):,}",
                       data_xc_obs=f"{len(diff):,}", data_xc_median_bp=f"{1e4 * diff.median():.2f}",
                       data_xc_share_five=f"{100 * (diff > 5e-4).mean():.2f}",
                       data_xc_first=f"{idx[0]:%Y}", data_xc_last=f"{idx[-1]:%Y}")
        print(f"cross-check: {len(common)} tickers, median |diff| {1e4 * diff.median():.2f} bp, "
              f"{100 * (diff > 5e-4).mean():.2f}% of days > 5 bp")
    set_numbers(_reset_prefix="data_", **numbers)


if __name__ == "__main__":
    main()
