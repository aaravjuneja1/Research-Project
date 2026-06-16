"""Version 4 — the trusted version.

Per the 4 Error Doctrine: run V1, V2, V3, cross-check that all three agree to
the rupee (trades, equity, forward returns). Only if they agree do we compute
the final metrics, the equal-weight buy-and-hold benchmark, and Welch's t-test,
then write the CSVs and print the summary. If they disagree, abort and report.
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats

import bt_config as C
import backtest_v1 as V1
import backtest_v2 as V2
import backtest_v3 as V3


# ---------- cross-check ----------
def _trade_key(t):
    return (pd.Timestamp(t["entry_date"]), t["stock"], pd.Timestamp(t["exit_date"]))


def cross_check(runs):
    """Return list of discrepancy strings; empty means all three agree."""
    issues = []
    r1, r2, r3 = runs
    # counts
    for label, getter in [("n_included", lambda r: r["n_included"]),
                          ("n_trades", lambda r: len(r["trades"])),
                          ("n_signals", lambda r: len(r["forward"]))]:
        a, b, c = getter(r1), getter(r2), getter(r3)
        if not (a == b == c):
            issues.append(f"{label}: V1={a} V2={b} V3={c}")
    if issues:
        return issues
    # trades, sorted to a canonical order
    ts = [sorted(r["trades"], key=_trade_key) for r in runs]
    fields = ["shares", "entry_price", "exit_price", "cost_basis", "proceeds", "net_pnl", "net_ret"]
    for f in fields:
        a = np.array([t[f] for t in ts[0]], float)
        b = np.array([t[f] for t in ts[1]], float)
        c = np.array([t[f] for t in ts[2]], float)
        if not (np.allclose(a, b, rtol=1e-9, atol=1e-6) and np.allclose(a, c, rtol=1e-9, atol=1e-6)):
            issues.append(f"trade field '{f}' differs across versions")
    # also confirm the taken set (stock, entry_date) is identical
    sets = [{(t["stock"], pd.Timestamp(t["entry_date"])) for t in r["trades"]} for r in runs]
    if not (sets[0] == sets[1] == sets[2]):
        issues.append("set of taken trades differs across versions")
    # equity curves
    e1, e2, e3 = (r["equity"] for r in runs)
    if not (e1.index.equals(e2.index) and e1.index.equals(e3.index)):
        issues.append("equity indices differ")
    else:
        if np.abs(e1.to_numpy() - e2.to_numpy()).max() > 1e-3 or \
           np.abs(e1.to_numpy() - e3.to_numpy()).max() > 1e-3:
            issues.append("equity curves differ by > 0.001 INR")
    # forward returns
    fs = [sorted(r["forward"], key=lambda x: (x["stock"], pd.Timestamp(x["signal_date"]))) for r in runs]
    for h in C.FWD_HORIZONS:
        a = np.array([x[f"f{h}"] for x in fs[0]], float)
        b = np.array([x[f"f{h}"] for x in fs[1]], float)
        c = np.array([x[f"f{h}"] for x in fs[2]], float)
        if not (np.allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True) and
                np.allclose(a, c, rtol=1e-9, atol=1e-9, equal_nan=True)):
            issues.append(f"forward return f{h} differs across versions")
    return issues


# ---------- metrics ----------
def metrics(equity, trades):
    vals = np.concatenate([[C.CAPITAL], equity.to_numpy()])
    rets = vals[1:] / vals[:-1] - 1.0
    sharpe = (rets.mean() - C.RF_DAILY) / rets.std(ddof=1) * np.sqrt(C.TRADING_DAYS)
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    cagr = (equity.iloc[-1] / C.CAPITAL) ** (1.0 / years) - 1.0
    cummax = np.maximum.accumulate(equity.to_numpy())
    maxdd = (equity.to_numpy() / cummax - 1.0).min()
    out = dict(final_equity=equity.iloc[-1], sharpe=sharpe, cagr=cagr, max_drawdown=maxdd,
               n_trades=len(trades))
    if trades:
        net_pnl = np.array([t["net_pnl"] for t in trades])
        net_ret = np.array([t["net_ret"] for t in trades])
        out.update(win_rate=float((net_pnl > 0).mean()),
                   avg_trade_ret=float(net_ret.mean()),
                   avg_hold_days=float(np.mean([t["hold_days"] for t in trades])))
    else:
        out.update(win_rate=float("nan"), avg_trade_ret=float("nan"), avg_hold_days=float("nan"))
    return out


def benchmark_equity(name):
    """Equal-weight buy-and-hold of all included stocks: CAPITAL/n into each at
    its first available open (one-time 0.15% buy cost), cash held until listed."""
    data = C.load_universe(name)
    cal = C.master_calendar(data)
    per = C.CAPITAL / len(data)
    eq = np.zeros(len(cal))
    for _, df in data.items():
        first_open = df["open"].iloc[0]
        shares = per * (1 - C.COST) / first_open
        ds, cl = df["date"].to_numpy(), df["close"].to_numpy()
        idx = np.searchsorted(ds, cal, side="right") - 1
        v = cl[idx.clip(min=0)]
        eq += np.where(idx < 0, per, shares * v)   # hold cash before listing
    return pd.Series(eq, index=pd.to_datetime(cal))


# ---------- forward returns ----------
def forward_table(runs_by_uni):
    rows = []
    for uni, r in runs_by_uni.items():
        for h in C.FWD_HORIZONS:
            vals = np.array([x[f"f{h}"] for x in r["forward"]], float)
            rows.append(dict(universe=uni, horizon_days=h,
                             mean_fwd_return=float(np.nanmean(vals)),
                             median_fwd_return=float(np.nanmedian(vals)),
                             n_signals=int(np.sum(~np.isnan(vals)))))
    return pd.DataFrame(rows)


def trades_df(trades):
    df = pd.DataFrame(trades)
    df["entry_date"] = pd.to_datetime(df["entry_date"])
    df["exit_date"] = pd.to_datetime(df["exit_date"])
    cols = ["stock", "entry_date", "entry_price", "shares", "exit_date", "exit_price",
            "exit_kind", "hold_days", "signal_z", "cost_basis", "proceeds",
            "gross_pnl", "net_pnl", "net_ret"]
    return df[cols].sort_values(["entry_date", "stock"]).reset_index(drop=True)


def main():
    runs_by_uni, strat_metrics, bench_metrics = {}, {}, {}

    print("=" * 72)
    print("  4 ERROR DOCTRINE — cross-checking V1 / V2 / V3")
    print("=" * 72)
    for uni in ("LARGECAPS", "MIDCAPS"):
        runs = [V1.run(uni), V2.run(uni), V3.run(uni)]
        issues = cross_check(runs)
        if issues:
            print(f"\n  {uni}: VERSIONS DISAGREE — aborting.")
            for i in issues:
                print(f"    - {i}")
            sys.exit(1)
        print(f"  {uni:<10} PASS — V1=V2=V3 to the rupee "
              f"({runs[0]['n_included']} stocks, {len(runs[0]['trades'])} trades, "
              f"{len(runs[0]['forward'])} signals)")
        runs_by_uni[uni] = runs[0]

    # trusted computations
    for uni, r in runs_by_uni.items():
        strat_metrics[uni] = metrics(r["equity"], r["trades"])
        bench_metrics[uni] = metrics(benchmark_equity(uni), [])

    # Welch's t-test on net per-trade returns: midcap vs largecap
    lc = np.array([t["net_ret"] for t in runs_by_uni["LARGECAPS"]["trades"]])
    mc = np.array([t["net_ret"] for t in runs_by_uni["MIDCAPS"]["trades"]])
    welch = stats.ttest_ind(mc, lc, equal_var=False)

    fwd = forward_table(runs_by_uni)

    # ---------- write CSVs ----------
    out = C.BASE / "results" / "backtest"
    out.mkdir(exist_ok=True)
    trades_df(runs_by_uni["LARGECAPS"]["trades"]).to_csv(out / "trades_largecap.csv", index=False)
    trades_df(runs_by_uni["MIDCAPS"]["trades"]).to_csv(out / "trades_midcap.csv", index=False)
    fwd.to_csv(out / "forward_returns.csv", index=False)

    summary_rows = []
    for uni in ("LARGECAPS", "MIDCAPS"):
        s, b = strat_metrics[uni], bench_metrics[uni]
        summary_rows.append(dict(universe=uni, leg="strategy", **s))
        summary_rows.append(dict(universe=uni, leg="benchmark_buy_hold", **b))
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "summary.csv", index=False)

    # ---------- print ----------
    def pct(x):
        return f"{x*100:6.2f}%"

    print("\n" + "=" * 72)
    print("  RESULTS — Mean Reversion (Z<-2, exit Z>=0 or 20d), costs 0.15%/fill")
    print("=" * 72)
    hdr = f"  {'Metric':<18}{'LARGECAP':>14}{'LC bench':>12}{'MIDCAP':>14}{'MC bench':>12}"
    print(hdr)
    print("  " + "-" * 68)
    def row(label, key, fmt):
        ls, lb = strat_metrics["LARGECAPS"], bench_metrics["LARGECAPS"]
        ms, mb = strat_metrics["MIDCAPS"], bench_metrics["MIDCAPS"]
        print(f"  {label:<18}{fmt(ls[key]):>14}{fmt(lb[key]):>12}{fmt(ms[key]):>14}{fmt(mb[key]):>12}")
    money = lambda x: f"{x:,.0f}"
    num2 = lambda x: f"{x:.2f}"
    row("Final equity", "final_equity", money)
    row("Sharpe", "sharpe", num2)
    row("CAGR", "cagr", pct)
    row("Max drawdown", "max_drawdown", pct)
    row("Win rate", "win_rate", lambda x: pct(x) if x == x else "  n/a")
    row("Avg trade ret", "avg_trade_ret", lambda x: pct(x) if x == x else "  n/a")
    row("Avg hold (days)", "avg_hold_days", lambda x: f"{x:.1f}" if x == x else "n/a")
    row("# trades", "n_trades", lambda x: f"{x:d}")

    print("\n  Forward returns after signal (mean, all fired signals):")
    print(f"  {'Universe':<12}{'+10d':>10}{'+20d':>10}{'+30d':>10}{'# signals':>12}")
    print("  " + "-" * 52)
    for uni in ("LARGECAPS", "MIDCAPS"):
        sub = fwd[fwd.universe == uni].set_index("horizon_days")
        print(f"  {uni:<12}{pct(sub.loc[10,'mean_fwd_return']):>10}"
              f"{pct(sub.loc[20,'mean_fwd_return']):>10}{pct(sub.loc[30,'mean_fwd_return']):>10}"
              f"{int(sub.loc[10,'n_signals']):>12}")

    print("\n  Welch's t-test on net per-trade returns (MIDCAP vs LARGECAP):")
    print(f"    t-statistic = {welch.statistic:.4f}")
    print(f"    p-value     = {welch.pvalue:.6f}")
    verdict = "SIGNIFICANT" if welch.pvalue < 0.05 else "not significant"
    direction = "higher" if mc.mean() > lc.mean() else "lower"
    print(f"    -> mid-cap per-trade returns are {direction} than large-cap; "
          f"difference is {verdict} at 5%.")

    print("\n  Saved to results/backtest/: trades_largecap.csv, trades_midcap.csv, forward_returns.csv, summary.csv")
    print()


if __name__ == "__main__":
    main()
