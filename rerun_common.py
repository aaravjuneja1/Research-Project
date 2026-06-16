"""Shared utilities for the statistical re-analysis (analysis/ tasks).

Reuses the existing pipeline (bt_config, backtest_v1) read-only by importing
from src/. Provides: data loaders, ragged/balanced return panels, the
autocorrelation and variance-ratio primitives, and a fixed seed.

All randomness in the rerun uses SEED = 42.
"""
import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
import bt_config as C          # noqa: E402
import backtest_v1 as V1       # noqa: E402

SEED = 42
RESULTS_ANALYSIS = os.path.join(ROOT, "results", "analysis")
os.makedirs(RESULTS_ANALYSIS, exist_ok=True)
Y2020 = (np.datetime64("2020-01-01"), np.datetime64("2020-12-31"))


def out(path: str) -> str:
    return os.path.join(RESULTS_ANALYSIS, path)


# ---------------------------------------------------------------- data loaders
def load_closes(name: str):
    """dict sym -> (dates: datetime64[ns] array, close: float array), in-window."""
    data = C.load_universe(name)
    return {s: (df["date"].to_numpy(), df["close"].to_numpy(float)) for s, df in data.items()}


def stock_returns(name: str, kind: str = "pct", drop_2020: bool = False):
    """dict sym -> (ret_dates, returns).  kind='pct' (close.pct_change) or
    'log' (diff of ln close).  ret_date[i] is the date the return is realised on.
    drop_2020 removes returns dated in calendar-2020 (computed BEFORE removal so
    no spurious cross-year jump is created)."""
    out_d = {}
    for s, (d, c) in load_closes(name).items():
        if kind == "pct":
            r = (c[1:] - c[:-1]) / c[:-1]
        elif kind == "log":
            r = np.diff(np.log(c))
        else:
            raise ValueError(kind)
        rd = d[1:]
        if drop_2020:
            keep = ~((rd >= Y2020[0]) & (rd <= Y2020[1]))
            r, rd = r[keep], rd[keep]
        out_d[s] = (rd, r)
    return out_d


def returns_panel(name: str, kind: str = "pct", drop_2020: bool = False,
                  balanced: bool = False) -> pd.DataFrame:
    """Wide panel: index = union of return dates, columns = stocks, values =
    daily returns (NaN where a stock has no data on that date).
    balanced=True keeps only dates where every stock is present (common overlap)."""
    sr = stock_returns(name, kind=kind, drop_2020=drop_2020)
    all_dates = np.unique(np.concatenate([rd for rd, _ in sr.values()]))
    panel = pd.DataFrame(index=pd.to_datetime(all_dates),
                         columns=list(sr.keys()), dtype=float)
    for s, (rd, r) in sr.items():
        panel.loc[pd.to_datetime(rd), s] = r
    if balanced:
        panel = panel.dropna(axis=0, how="any")
    return panel


# ----------------------------------------------------------- autocorrelation
def lagk_autocorr(r: np.ndarray, k: int) -> float:
    """Lag-k Pearson autocorrelation (matches original autocorrelation.py V1)."""
    if r.size <= k + 1:
        return np.nan
    return float(np.corrcoef(r[:-k], r[k:])[0, 1])


def colwise_autocorr(R: np.ndarray, k: int) -> np.ndarray:
    """NaN-aware lag-k autocorrelation per column of R (T x S). Vectorised.
    Uses only pairs where both r[t] and r[t-k] are present."""
    x, y = R[:-k], R[k:]
    m = ~(np.isnan(x) | np.isnan(y))
    xm = np.where(m, x, 0.0)
    ym = np.where(m, y, 0.0)
    n = m.sum(0).astype(float)
    sx, sy = xm.sum(0), ym.sum(0)
    sxy = (xm * ym).sum(0)
    sxx, syy = (xm * xm).sum(0), (ym * ym).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy / n - (sx / n) * (sy / n)
        vx = sxx / n - (sx / n) ** 2
        vy = syy / n - (sy / n) ** 2
        ac = cov / np.sqrt(vx * vy)
    ac[n < 3] = np.nan
    return ac


# ------------------------------------------------------------- variance ratio
def _rolling_sum(y: np.ndarray, q: int) -> np.ndarray:
    """Overlapping q-term sums of y, length len(y)-q+1."""
    cs = np.cumsum(np.insert(y, 0, 0.0))
    return cs[q:] - cs[:-q]


def vr_v1(y: np.ndarray, q: int):
    """V1 — Lo-MacKinlay overlapping, bias-corrected, + heteroskedasticity-robust
    statistic M2. y = 1-period (log) returns."""
    n = y.size
    if n <= q:
        return np.nan, np.nan
    mu = y.mean()
    d = y - mu                                    # demeaned 1-period returns
    var1 = (d ** 2).sum() / (n - 1)
    Dq = _rolling_sum(y, q) - q * mu              # demeaned overlapping q-returns
    m = q * (n - q + 1) * (1 - q / n)
    varq = (Dq ** 2).sum() / m
    vr = varq / var1
    denom = (d ** 2).sum() ** 2
    theta = 0.0
    for j in range(1, q):
        num = (d[j:] ** 2 * d[:-j] ** 2).sum()
        theta += (2 * (q - j) / q) ** 2 * (num / denom)
    m2 = (vr - 1) / np.sqrt(theta)
    return float(vr), float(m2)


def vr_v2_identity(y: np.ndarray, q: int) -> float:
    """V2 — autocorrelation identity VR(q) = 1 + 2*sum_{k=1..q-1}(1-k/q)*rho_k.
    rho_k uses 1/n-normalised gammas (the form that makes the identity exact)."""
    n = y.size
    mu = y.mean()
    d = y - mu
    g0 = (d ** 2).sum() / n
    vr = 1.0
    for k in range(1, q):
        gk = (d[k:] * d[:-k]).sum() / n
        vr += 2.0 * (1 - k / q) * (gk / g0)
    return float(vr)


def vr_v2_biased_direct(y: np.ndarray, q: int) -> float:
    """Direct biased VR with consistent 1/n normalisation on both var1 and varq.
    Used only to prove the V2 identity algebraically (should match vr_v2_identity
    to ~1e-12)."""
    n = y.size
    mu = y.mean()
    d = y - mu
    var1 = (d ** 2).sum() / n
    Dq = _rolling_sum(y, q) - q * mu
    varq = (Dq ** 2).sum() / (n * q)
    return float(varq / var1)


def vr_v3_nonoverlap(y: np.ndarray, q: int) -> float:
    """V3 — non-overlapping route: var of non-overlapping q-day returns divided by
    (q * var of 1-day returns). Less efficient; directional check only."""
    n = y.size
    k = n // q
    if k < 2:
        return np.nan
    blocks = y[:k * q].reshape(k, q).sum(axis=1)   # non-overlapping q-returns
    return float(blocks.var(ddof=1) / (q * y.var(ddof=1)))


# ------------------------------------------------------------- block bootstrap
def circular_block_indices(n: int, L: int, rng: np.random.Generator) -> np.ndarray:
    """Stationary/circular block bootstrap index array of length n (row indices
    into a date-aligned panel). Same indices applied to ALL stocks -> preserves
    cross-sectional dependence."""
    idx = np.empty(n, dtype=np.int64)
    filled = 0
    while filled < n:
        start = rng.integers(0, n)
        take = min(L, n - filled)
        block = (start + np.arange(take)) % n      # circular wrap
        idx[filled:filled + take] = block
        filled += take
    return idx


def nonoverlap_block_indices(n: int, L: int, rng: np.random.Generator) -> np.ndarray:
    """Non-overlapping fixed-block bootstrap: tile the series into floor(n/L)
    contiguous blocks, resample whole blocks with replacement."""
    nb = n // L
    if nb < 1:
        return rng.integers(0, n, size=n)
    starts = np.arange(nb) * L
    chosen = rng.integers(0, nb, size=nb)
    return np.concatenate([starts[c] + np.arange(L) for c in chosen])
