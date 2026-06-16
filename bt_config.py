"""Shared constants + data loader for the mean-reversion backtest.

ONLY constants and pure data-loading live here. All strategy logic (Z-score,
signals, exits, portfolio, metrics) is re-implemented independently in each of
backtest_v1/v2/v3 so the 4 Error Doctrine cross-check is meaningful.
"""
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(__file__).parent.parent
UNIVERSES = {"LARGECAPS": BASE / "data" / "LARGECAPS", "MIDCAPS": BASE / "data" / "MIDCAPS"}

WIN_START = pd.Timestamp("2015-01-01")
WIN_END = pd.Timestamp("2024-12-31")

MIN_ROWS = 1500          # exclusion: skip CSVs with fewer raw rows (single authority)
Z_WINDOW = 20            # rolling lookback for the Z-score
Z_ENTRY = -1.5           # buy when Z < -1.5
Z_EXIT = 0.0             # exit when Z >= 0
MAX_HOLD = 40            # max trading days held, counted from entry day (T+1)

COST = 0.0015            # 0.1% brokerage + 0.05% slippage, per fill
CAPITAL = 1_000_000.0    # 10 lakh INR per universe
SLOTS = 6                # max simultaneous open positions
RF_ANNUAL = 0.06
TRADING_DAYS = 252
RF_DAILY = RF_ANNUAL / TRADING_DAYS

FWD_HORIZONS = (10, 20, 30)


def load_universe(name: str) -> dict[str, pd.DataFrame]:
    """Return {symbol: in-window DataFrame} for every INCLUDED stock.

    Exclusion rule (the single authority): drop a CSV if it has fewer than
    MIN_ROWS raw rows OR has no rows inside the 2015-2024 window.
    Each returned frame is clipped to the window, sorted by date, 0-indexed.
    """
    folder = UNIVERSES[name]
    out: dict[str, pd.DataFrame] = {}
    for path in sorted(folder.glob("*.csv")):
        sym = path.stem
        df = pd.read_csv(path, parse_dates=["date"])
        if len(df) < MIN_ROWS:
            continue
        df = df[(df["date"] >= WIN_START) & (df["date"] <= WIN_END)]
        if df.empty:
            continue
        df = df.sort_values("date").reset_index(drop=True)
        out[sym] = df
    return out


def master_calendar(data: dict[str, pd.DataFrame]) -> np.ndarray:
    """Sorted unique union of all trading dates across included stocks."""
    all_dates = pd.concat([df["date"] for df in data.values()])
    return np.sort(all_dates.unique())


def zscore(close: pd.Series) -> np.ndarray:
    """20-day rolling Z on raw close (ddof=1). NaN during warm-up or zero-std."""
    mean = close.rolling(Z_WINDOW).mean()
    std = close.rolling(Z_WINDOW).std()  # pandas default ddof=1
    z = (close - mean) / std
    z = z.where(std != 0.0)              # zero std -> NaN -> no signal
    return z.to_numpy()
