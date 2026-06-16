"""Autocorrelation analysis — Version 4 (trusted).

Per the 4 Error Doctrine: three independent implementations are run and
cross-checked before any output is produced or saved.

V1: np.corrcoef on numpy arrays
V2: pandas Series.autocorr (shifted series, NaN-dropped)
V3: manual cov/std from first principles (explicit dot products, no helpers)

Only if all three agree to 8 decimal places do we print and save.
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats
import bt_config as C

LAGS = (1, 5, 20)


# ---------- three independent implementations ----------

def _v1(df: pd.DataFrame) -> dict:
    """V1: np.corrcoef on numpy arrays."""
    r = np.diff(df["close"].to_numpy()) / df["close"].to_numpy()[:-1]
    result = {}
    for k in LAGS:
        result[f"lag{k}"] = float(np.corrcoef(r[:-k], r[k:])[0, 1])
    return result


def _v2(df: pd.DataFrame) -> dict:
    """V2: pandas Series.autocorr with NaN-dropping."""
    r = df["close"].pct_change().dropna()
    return {f"lag{k}": r.autocorr(lag=k) for k in LAGS}


def _v3(df: pd.DataFrame) -> dict:
    """V3: explicit cov / (std_x * std_y) from first principles."""
    close = df["close"].to_numpy(dtype=float)
    r = (close[1:] - close[:-1]) / close[:-1]
    result = {}
    for k in LAGS:
        x, y = r[:-k], r[k:]
        xm, ym = x.mean(), y.mean()
        cov = ((x - xm) * (y - ym)).mean()
        sx = np.sqrt(((x - xm) ** 2).mean())
        sy = np.sqrt(((y - ym) ** 2).mean())
        result[f"lag{k}"] = float(cov / (sx * sy)) if (sx > 0 and sy > 0) else float("nan")
    return result


# ---------- cross-check ----------

def cross_check(r1: pd.DataFrame, r2: pd.DataFrame, r3: pd.DataFrame) -> list[str]:
    issues = []
    for lag in LAGS:
        col = f"lag{lag}"
        a, b, c = r1[col].to_numpy(float), r2[col].to_numpy(float), r3[col].to_numpy(float)
        if not (np.allclose(a, b, rtol=1e-8, atol=1e-8, equal_nan=True) and
                np.allclose(a, c, rtol=1e-8, atol=1e-8, equal_nan=True)):
            diffs = np.abs(a - b).max(), np.abs(a - c).max()
            issues.append(f"lag{lag}: max diff V1-V2={diffs[0]:.2e}, V1-V3={diffs[1]:.2e}")
    return issues


# ---------- loader ----------

def analyse(name: str) -> pd.DataFrame:
    data = C.load_universe(name)
    rows1, rows2, rows3 = [], [], []
    for sym, df in data.items():
        base = {"stock": sym, "universe": name, "n_obs": len(df)}
        rows1.append({**base, **_v1(df)})
        rows2.append({**base, **_v2(df)})
        rows3.append({**base, **_v3(df)})
    return (pd.DataFrame(rows1).sort_values("stock").reset_index(drop=True),
            pd.DataFrame(rows2).sort_values("stock").reset_index(drop=True),
            pd.DataFrame(rows3).sort_values("stock").reset_index(drop=True))


# ---------- output helpers ----------

def desc(df: pd.DataFrame, col: str) -> dict:
    a = df[col].dropna()
    return dict(mean=a.mean(), median=a.median(), std=a.std(ddof=1), min=a.min(), max=a.max())


def print_lag_block(lag, ld, md, welch):
    label = {1: "daily", 5: "weekly", 20: "monthly"}[lag]
    print(f"\n  --- Lag-{lag} ({label}) ---")
    print(f"  {'Metric':<10}{'LARGECAPS':>12}{'MIDCAPS':>12}")
    print("  " + "-" * 34)
    for key in ("mean", "median", "std", "min", "max"):
        print(f"  {key:<10}{ld[key]:>12.4f}{md[key]:>12.4f}")
    verdict = "SIGNIFICANT" if welch.pvalue < 0.05 else "not significant"
    direction = "more negative" if md["mean"] < ld["mean"] else "less negative"
    print(f"  Welch t={welch.statistic:.4f}, p={welch.pvalue:.6f} "
          f"-> midcap {direction} ({verdict} at 5%)")


# ---------- main ----------

def main():
    print("=" * 60)
    print("  4 ERROR DOCTRINE — cross-checking V1 / V2 / V3")
    print("=" * 60)

    lc1, lc2, lc3 = analyse("LARGECAPS")
    mc1, mc2, mc3 = analyse("MIDCAPS")

    for uni, r1, r2, r3 in [("LARGECAPS", lc1, lc2, lc3), ("MIDCAPS", mc1, mc2, mc3)]:
        issues = cross_check(r1, r2, r3)
        if issues:
            print(f"  {uni}: VERSIONS DISAGREE — aborting.")
            for i in issues:
                print(f"    - {i}")
            sys.exit(1)
        print(f"  {uni:<10} PASS — V1=V2=V3 ({len(r1)} stocks, lags {LAGS})")

    # all three agree — use V1 as canonical
    lc, mc = lc1, mc1

    print("\n" + "=" * 60)
    print("  Autocorrelation of Daily Returns (2015–2024)")
    print("  (more negative = stronger mean reversion tendency)")
    print(f"  LARGECAPS: {len(lc)} stocks  |  MIDCAPS: {len(mc)} stocks")
    print("=" * 60)

    summary_rows = []
    for lag in LAGS:
        col = f"lag{lag}"
        ld = desc(lc, col)
        md = desc(mc, col)
        welch = stats.ttest_ind(mc[col].dropna(), lc[col].dropna(), equal_var=False)
        print_lag_block(lag, ld, md, welch)
        for uni, d in [("LARGECAPS", ld), ("MIDCAPS", md)]:
            summary_rows.append({"universe": uni, "lag": lag, **d})
        summary_rows.append({"universe": "welch_t", "lag": lag,
                              "mean": welch.statistic, "median": "",
                              "std": "", "min": welch.pvalue, "max": ""})
    print()

    # ---------- save ----------
    out = C.BASE / "results" / "backtest"
    out.mkdir(exist_ok=True)
    per_stock = pd.concat([lc, mc], ignore_index=True)[
        ["universe", "stock", "n_obs", "lag1", "lag5", "lag20"]
    ].sort_values(["universe", "lag1"]).reset_index(drop=True)
    per_stock.to_csv(out / "autocorrelation.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(out / "autocorrelation_summary.csv", index=False)
    print(f"  Saved: results/backtest/autocorrelation.csv, results/backtest/autocorrelation_summary.csv")


if __name__ == "__main__":
    main()
