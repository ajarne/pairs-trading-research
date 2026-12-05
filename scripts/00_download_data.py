#!/usr/bin/env python3
"""Download the daily price panel for the whole universe with ``yfinance``.

Usage (from the project root)::

    bash get_data.sh                      # creates .venv, installs yfinance, runs this script
    python scripts/00_download_data.py    # if yfinance + pandas are already installed
    python scripts/00_download_data.py --start 2000-01-01 --end 2026-10-01

Outputs (all in ``data/raw/``)::

    adj_close.csv.gz   split- and dividend-adjusted closes (Date x ticker)
    close.csv.gz       split-adjusted (not dividend-adjusted) closes
    open/high/low.csv.gz  split-adjusted daily open, high and low (used to estimate bid-ask spreads)
    volume.csv.gz      share volume
    manifest.json      what was requested / received, library versions, SHA-256 hashes

Only ``pandas`` and ``yfinance`` are required, and the script runs on Python 3.8+.
Yahoo throttles aggressive clients, so tickers are requested in small chunks with
a pause between chunks, failed chunks are retried with exponential back-off and
tickers still missing at the end are retried one by one.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from hedgeresearch.universe import all_tickers  # noqa: E402  (dependency-free module)

FIELDS = ("Adj Close", "Close", "Open", "High", "Low", "Volume")


def _extract(df: pd.DataFrame, field: str, tickers: list) -> pd.DataFrame:
    """Return a Date x ticker frame for one price field, whatever the yfinance layout."""
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        for level in range(df.columns.nlevels):
            if field in df.columns.get_level_values(level):
                out = df.xs(field, axis=1, level=level)
                break
        else:
            return pd.DataFrame()
        if isinstance(out, pd.Series):
            out = out.to_frame(tickers[0])
    else:  # single ticker, old yfinance layout
        if field not in df.columns:
            return pd.DataFrame()
        out = df[[field]].rename(columns={field: tickers[0]})
    out = out.copy()
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out.index.name = "Date"
    out.columns = [str(c) for c in out.columns]
    return out


def _download_chunk(yf, tickers: list, start: str, end: str | None, retries: int, pause: float) -> dict:
    last_err = None
    for attempt in range(retries):
        try:
            raw = yf.download(
                tickers, start=start, end=end, interval="1d", auto_adjust=False,
                actions=False, progress=False, threads=True, group_by="column",
            )
            frames = {f: _extract(raw, f, tickers) for f in FIELDS}
            got = frames["Adj Close"].dropna(axis=1, how="all").columns if not frames["Adj Close"].empty else []
            if len(got) == 0:
                raise RuntimeError("empty response")
            return frames
        except Exception as exc:  # noqa: BLE001 - yfinance raises many exception types
            last_err = exc
            wait = pause * (2 ** attempt) + 1.0
            print(f"   ! chunk failed ({exc!s:.80}); retry {attempt + 1}/{retries} in {wait:.0f}s")
            time.sleep(wait)
    print(f"   ! giving up on chunk: {last_err!s:.120}")
    return {f: pd.DataFrame() for f in FIELDS}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--end", default=None, help="exclusive end date (default: today)")
    ap.add_argument("--tickers", nargs="+", default=None, help="override the universe")
    ap.add_argument("--chunk-size", type=int, default=20)
    ap.add_argument("--pause", type=float, default=2.0, help="seconds between chunks")
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "data" / "raw"))
    args = ap.parse_args(argv)

    try:
        import yfinance as yf
    except ImportError:
        print("yfinance is not installed:  python -m pip install yfinance pandas")
        return 2

    tickers = args.tickers or all_tickers()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {len(tickers)} tickers from {args.start} to {args.end or 'today'} "
          f"with yfinance {getattr(yf, '__version__', '?')}")

    collected = {f: [] for f in FIELDS}
    chunks = [tickers[i:i + args.chunk_size] for i in range(0, len(tickers), args.chunk_size)]
    for k, chunk in enumerate(chunks, 1):
        print(f"[{k:2d}/{len(chunks)}] {' '.join(chunk)}")
        frames = _download_chunk(yf, chunk, args.start, args.end, args.retries, args.pause)
        for f in FIELDS:
            if not frames[f].empty:
                collected[f].append(frames[f])
        time.sleep(args.pause)

    def merged(field: str) -> pd.DataFrame:
        if not collected[field]:
            return pd.DataFrame()
        df = pd.concat(collected[field], axis=1)
        df = df.loc[:, ~df.columns.duplicated()]
        return df.sort_index()

    adj = merged("Adj Close")
    have = set(adj.dropna(axis=1, how="all").columns) if not adj.empty else set()
    missing = [t for t in tickers if t not in have]
    if missing:
        print(f"Retrying {len(missing)} missing tickers one at a time: {' '.join(missing)}")
        for t in missing:
            frames = _download_chunk(yf, [t], args.start, args.end, args.retries, args.pause)
            for f in FIELDS:
                if not frames[f].empty:
                    collected[f].append(frames[f])
            time.sleep(args.pause / 2)

    panels = {f: merged(f) for f in FIELDS}
    adj = panels["Adj Close"].dropna(axis=1, how="all")
    if adj.empty:
        print("No data received. Is Yahoo Finance reachable from this machine?")
        return 1
    order = [t for t in tickers if t in adj.columns]
    names = {"Adj Close": "adj_close.csv.gz", "Close": "close.csv.gz", "Open": "open.csv.gz",
             "High": "high.csv.gz", "Low": "low.csv.gz", "Volume": "volume.csv.gz"}
    hashes = {}
    for f, fname in names.items():
        panel = panels[f].reindex(columns=order)
        panel = panel.loc[panel.notna().any(axis=1)]
        path = out_dir / fname
        panel.to_csv(path, float_format="%.10g", compression="gzip")
        hashes[fname] = _sha256(path)
    failed = [t for t in tickers if t not in adj.columns]
    manifest = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "source": "Yahoo Finance via yfinance",
        "yfinance_version": getattr(yf, "__version__", "unknown"),
        "pandas_version": pd.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "start": args.start, "end": args.end,
        "first_date": str(adj.index.min().date()), "last_date": str(adj.index.max().date()),
        "n_rows": int(adj.shape[0]),
        "tickers_requested": tickers, "tickers_received": order, "tickers_failed": failed,
        "first_valid_date": {t: str(adj[t].first_valid_index().date()) for t in order},
        "sha256": hashes,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nSaved {adj.shape[0]} days x {len(order)} tickers "
          f"({manifest['first_date']} -> {manifest['last_date']}) to {out_dir}")
    if failed:
        print(f"Not available ({len(failed)}): {' '.join(failed)}")
    print("Done. You can close this window.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
