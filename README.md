# Mean Reversion in Indian Equities: NIFTY Midcap 150 vs NIFTY 100

> **This repository contains the codebase for an unpublished research paper currently under academic review. Numerical results, output files, and figures are intentionally withheld and will be made available upon publication.**

---

## Research Question

Does a Z-score-based mean-reversion strategy generate stronger risk-adjusted returns in NIFTY Midcap 150 stocks than in NIFTY 100 stocks over the period 2015–2024?

The hypothesis is that mid-cap stocks are less efficiently priced than large-caps, so oversold signals should be more reliable and produce higher risk-adjusted returns in the mid-cap universe.

---

## Methodology

### Signal

A 20-day rolling Z-score is computed on the raw daily close price of each stock. A long entry signal fires when the Z-score falls below a threshold. The position is closed when the Z-score recovers to zero, or after a maximum holding period, whichever comes first.

**No lookahead bias:** the Z-score is computed on data available at the close of day T; the trade executes at the open of day T+1.

### Universes

- **NIFTY 100** (large-cap): ~88 stocks with sufficient data history
- **NIFTY Midcap 150** (mid-cap): ~114 stocks with sufficient data history

Stocks are excluded if their price CSV contains fewer than 1,500 rows or has no data within the 2015–2024 study window. This rule is the single authority for universe construction and is enforced in `src/bt_config.py`.

### Costs and Execution

- 0.1% brokerage + 0.05% slippage per fill, applied on both entry and exit
- Equal position sizing: available capital divided equally across a fixed number of open slots
- Long-only; starting capital 10 lakhs INR per universe

### Benchmark

Equal-weight buy-and-hold of all included stocks in each universe, with a single entry cost at each stock's first available open and no rebalancing.

### Risk-free rate

6% annualised, 252 trading days.

### Primary metrics

Sharpe ratio, CAGR, maximum drawdown, win rate, average forward returns at +10/+20/+30 trading days, and Welch's t-test on per-trade net returns comparing the two universes.

---

## Statistical Robustness Tests

Beyond the backtest, a suite of corrected statistical tests was run to assess whether any observed performance gap is statistically meaningful. These include:

- **Autocorrelation analysis** — lag-1, lag-5, lag-20 daily-return autocorrelations for every stock in both universes, with three independent implementations cross-checked
- **Variance ratio test** — Lo-MacKinlay overlapping VR at q = 5, 10, 20, computed via four independent routes
- **Panel block bootstrap** — preserves both serial and cross-sectional dependence; avoids inflated test statistics from treating correlated stocks as independent observations
- **Multiple testing correction** — Bonferroni and Benjamini-Hochberg applied across the full family of tests
- **Sharpe difference significance** — block bootstrap and Jobson-Korkie-Memmel analytical test
- **Market-adjusted forward returns** — abnormal returns relative to a non-signal-day baseline
- **2020 robustness check** — all primary tests repeated excluding calendar year 2020

---

## The 4 Error Doctrine

Every computation in this codebase is implemented at least three times from completely independent angles before any result is trusted. Only when all three implementations agree to a specified numerical tolerance is the output accepted. This applies to the backtest engine, the autocorrelation analysis, and all robustness tests.

The backtest in particular has three parallel implementations (`backtest_v1.py`, `backtest_v2.py`, `backtest_v3.py`) using different algorithmic approaches — state machine, vectorized table, and heap-scheduled exits — which are cross-checked to the rupee by the runner (`backtest_v4.py`) before any metrics are computed.

---

## Repository Structure

```
.
├── data/
│   ├── NIFTY100.csv            # Official NIFTY 100 constituent list
│   ├── NIFTYMIDCAP150.csv      # Official NIFTY Midcap 150 constituent list
│   ├── LARGECAPS/              # Per-stock daily OHLCV CSVs — not tracked in git
│   └── MIDCAPS/                # Per-stock daily OHLCV CSVs — not tracked in git
├── src/
│   ├── bt_config.py            # All strategy constants and the data loader
│   ├── backtest_v1.py          # Backtest implementation 1: daily state-machine
│   ├── backtest_v2.py          # Backtest implementation 2: vectorized
│   ├── backtest_v3.py          # Backtest implementation 3: heap-scheduled exits
│   ├── backtest_v4.py          # Trusted runner — cross-checks V1=V2=V3, writes output
│   ├── autocorrelation.py      # Lag autocorrelation analysis with 3-route cross-check
│   ├── sanity_check.py         # Data integrity check vs official constituent lists
│   └── download_data.py        # Download price data from yfinance
└── analysis/
    ├── rerun_common.py          # Shared utilities for all analysis tasks
    ├── task1_sign_check.py      # Reproduce and verify autocorrelation signs
    ├── task2_variance_ratio.py  # Variance ratio test, 4 routes
    ├── task3_bootstrap.py       # Panel block bootstrap, 4 routes
    ├── task4_multiple_testing.py  # Multiple testing correction
    ├── task5_sharpe.py          # Sharpe difference test, 4 routes
    ├── task6_forward_adjusted.py  # Market-adjusted forward returns
    ├── task7_ex2020.py          # Robustness: exclude 2020
    └── task8_trade_diagnostics.py # Trade-level diagnostics
```

Output files (`results/`) are not tracked in this repository. They will be released alongside the paper.

---

## Setup

### Dependencies

```
numpy
pandas
scipy
yfinance
```

```bash
pip install numpy pandas scipy yfinance
```

### Getting the price data

The raw OHLCV CSVs are not included. To download them:

```bash
cd src
python3 download_data.py
```

This fetches daily OHLCV data for all NIFTY 100 and NIFTY Midcap 150 symbols from yfinance (`auto_adjust=True`) over 2015-01-01 to 2024-12-31 and saves them to `data/LARGECAPS/` and `data/MIDCAPS/`.

### Verifying data integrity

```bash
cd src
python3 sanity_check.py
```

Checks every official constituent symbol against the downloaded CSVs, reports row counts, date ranges, and flags any issues.

---

## Running the Pipeline

All scripts are run from their containing folder so that relative imports resolve correctly.

### Backtest

```bash
cd src
python3 backtest_v4.py
```

Runs all three implementations, cross-checks them, then computes metrics and writes output to `results/backtest/`.

### Autocorrelation analysis

```bash
cd src
python3 autocorrelation.py
```

### Statistical robustness tasks (run in order)

```bash
cd analysis
python3 task1_sign_check.py
python3 task2_variance_ratio.py
python3 task3_bootstrap.py
python3 task4_multiple_testing.py
python3 task5_sharpe.py
python3 task6_forward_adjusted.py
python3 task7_ex2020.py
python3 task8_trade_diagnostics.py
```

Output goes to `results/analysis/`. Task 7 re-runs tasks 1–3, 5–6 with 2020 excluded and writes to `results/analysis/07_ex2020/`.

---

## Data Source

Price data is sourced from [yfinance](https://github.com/ranaroussi/yfinance) using `auto_adjust=True`. Constituent lists are based on the NIFTY 100 and NIFTY Midcap 150 index compositions as of the end of the study period.

---

## Status

This is the code repository accompanying an unpublished academic paper. The paper is currently under review. Numerical results, figures, and conclusions are withheld intentionally and will be published alongside the paper once the review process is complete.
