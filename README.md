# Why do promising pairs stop working?

Eight trading rules selected pairs using past prices, then traded them in the following six months. **None delivered a positive net return** in this study. For example, the static Engle-Granger rule had a gross Sharpe near 0.01 and a net Sharpe of -0.13; adding a more responsive hedge did not solve the cost problem.

The [Monte Carlo experiments](src/hedgeresearch/experiments/monte_carlo.py), [historical study](src/hedgeresearch/experiments/empirical.py), downloader and [aggregate results](results/strategy-summary.csv) for 52 walk-forward periods are included. Vendor prices are not redistributed. To run on your own history, use `bash get_data.sh`, then `python scripts/06_validate_data.py` and `python scripts/02_empirical.py`. A fresh download need not reproduce the original price snapshot.

## Where to start
1. [Form the pairs](src/hedgeresearch/scan.py): use the formation window to screen eligible pairs and estimate the relationships.
2. [Trade the next window](src/hedgeresearch/walkforward.py): lag execution, track share positions, and charge per-leg trading and borrow costs.
3. [Check the accounting](tests/test_trading.py): verify P&L identities, changes in costs and statistical corrections. [Pipeline tests](tests/test_pipeline.py) use a synthetic market with one deliberately related pair.

```sh
python -m pip install -e '.[dev]'
python example.py
python -m pytest
```

The sample includes 306 US equities and ETFs; it is not a point-in-time census of every security that could have been traded. The result is evidence about these rules in this sample, not proof that pairs trading never works.
