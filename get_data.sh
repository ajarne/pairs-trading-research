#!/usr/bin/env bash
# Download the price data with yfinance on YOUR machine (Yahoo Finance must be reachable).
#   bash get_data.sh                 # whole universe, 2000-01-01 -> today
#   bash get_data.sh --start 2005-01-01
# Creates a private virtual environment in .venv (only yfinance + pandas), so nothing
# is installed system-wide. Takes 2-5 minutes.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
PY="${PYTHON:-python3}"
if [ ! -x ".venv/bin/python" ]; then
  echo ">> creating virtual environment in $HERE/.venv"
  "$PY" -m venv .venv
fi
echo ">> installing yfinance + pandas into .venv"
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -r requirements-data.txt
echo ">> downloading"
.venv/bin/python scripts/00_download_data.py "$@"
