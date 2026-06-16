"""TASK 4 — Multiple-testing correction across the whole study.

Collects every test, pre-specifies the PRIMARY test as the VR(20) segment
difference, and applies Bonferroni and Benjamini-Hochberg (FDR) across the family.
Reports honestly which survive at 0.05.

Reads p-values from the saved task outputs where available; the autocorr/VR Welch
naive p-values are recomputed here for completeness, and the bootstrap / Sharpe
p-values are read from their CSVs/recomputed via the task modules.
"""
import numpy as np
import pandas as pd
from scipy import stats
import rerun_common as R

PRIMARY = "VR(20) segment diff (bootstrap, panel)"


def naive_welch_autocorr(lag):
    sm, sl = [], []
    for seg, store in (("LARGECAPS", sl), ("MIDCAPS", sm)):
        for _, (_, r) in R.stock_returns(seg, kind="pct").items():
            store.append(R.lagk_autocorr(r, lag))
    sm = np.array(sm); sl = np.array(sl)
    w = stats.ttest_ind(sm[~np.isnan(sm)], sl[~np.isnan(sl)], equal_var=False)
    return float(w.pvalue)


def collect_pvalues():
    tests = {}
    # naive autocorrelation Welch (lags 1/5/20)
    for k in (1, 5, 20):
        tests[f"autocorr lag-{k} diff (naive Welch)"] = naive_welch_autocorr(k)
    # VR naive Welch (q 5/10/20) from saved per-stock VR
    vr = pd.read_csv(R.out("02_variance_ratio.csv"))
    for q in (5, 10, 20):
        m = vr[vr.universe == "MIDCAPS"][f"VR{q}"].dropna()
        l = vr[vr.universe == "LARGECAPS"][f"VR{q}"].dropna()
        tests[f"VR({q}) diff (naive Welch)"] = float(stats.ttest_ind(m, l, equal_var=False).pvalue)
    # bootstrap panel p-values (primary family) from task3 CSV
    try:
        sig = pd.read_csv(R.out("03_bootstrap_significance.csv"))
        base = sig[sig.run == "ragged_L60_circular"]
        tests[PRIMARY] = float(base[base.statistic == "VR20_diff"]["p_null"].iloc[0])
        tests["lag-20 autocorr diff (bootstrap, panel)"] = \
            float(base[base.statistic == "autocorr_lag20_diff"]["p_null"].iloc[0])
    except Exception as e:
        tests[PRIMARY] = np.nan
        tests["lag-20 autocorr diff (bootstrap, panel)"] = np.nan
        print(f"(task3 CSV not available yet: {e})")
    # per-trade difference (naive Welch on net returns) + Sharpe difference (bootstrap)
    from rerun_common import V1 as BT
    mc = np.array([t["net_ret"] for t in BT.run("MIDCAPS")["trades"]])
    lc = np.array([t["net_ret"] for t in BT.run("LARGECAPS")["trades"]])
    tests["per-trade net-return diff (naive Welch)"] = float(stats.ttest_ind(mc, lc, equal_var=False).pvalue)
    try:
        import task5_sharpe as T5
        rm = T5.daily_port_returns("MIDCAPS"); rl = T5.daily_port_returns("LARGECAPS")
        tests["Sharpe diff (bootstrap L60)"] = T5.boot_sharpe_diff(rm, rl, 60, 2000)["p_null"]
    except Exception as e:
        tests["Sharpe diff (bootstrap L60)"] = np.nan
        print(f"(sharpe recompute failed: {e})")
    # forward-return abnormal diffs (naive: pooled signal vs nonsignal not a 2-sample
    # segment test; we use the mid-vs-large abnormal as descriptive, omit from family)
    return tests


def bh(pvals):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.array(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    prev = 1.0
    for rank, idx in enumerate(reversed(order)):
        i = m - rank
        val = min(prev, p[idx] * m / i)
        adj[idx] = val
        prev = val
    return adj


def main():
    tests = collect_pvalues()
    names = list(tests.keys())
    raw = np.array([tests[n] for n in names], float)
    m = np.sum(~np.isnan(raw))
    bonf = np.minimum(raw * m, 1.0)
    bh_adj = bh(np.where(np.isnan(raw), 1.0, raw))
    df = pd.DataFrame({
        "test": names, "is_primary": [n == PRIMARY for n in names],
        "raw_p": raw, "bonferroni_p": bonf, "bh_p": bh_adj,
        "survives@0.05_raw": raw < 0.05,
        "survives@0.05_bonferroni": bonf < 0.05,
        "survives@0.05_bh": bh_adj < 0.05,
    })
    df.to_csv(R.out("04_multiple_testing.csv"), index=False)

    L = ["# Task 4 — Multiple-Testing Correction", "",
         f"Family size m = {m} tests. **PRIMARY (pre-specified) = {PRIMARY}.**",
         "Bonferroni and Benjamini-Hochberg (FDR) applied across the full family.", "",
         "| test | primary | raw p | Bonferroni p | BH p | survives raw | survives Bonf | survives BH |",
         "|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        L.append(f"| {r['test']} | {'**Y**' if r['is_primary'] else ''} | "
                 f"{r['raw_p']:.4f} | {r['bonferroni_p']:.4f} | {r['bh_p']:.4f} | "
                 f"{'yes' if r['survives@0.05_raw'] else 'no'} | "
                 f"{'yes' if r['survives@0.05_bonferroni'] else 'no'} | "
                 f"{'yes' if r['survives@0.05_bh'] else 'no'} |")
    surv_raw = df[df["survives@0.05_raw"]]["test"].tolist()
    surv_bh = df[df["survives@0.05_bh"]]["test"].tolist()
    surv_bonf = df[df["survives@0.05_bonferroni"]]["test"].tolist()
    L += ["",
          f"- Survive at raw 0.05: {surv_raw if surv_raw else 'NONE'}",
          f"- Survive Benjamini-Hochberg: {surv_bh if surv_bh else 'NONE'}",
          f"- Survive Bonferroni: {surv_bonf if surv_bonf else 'NONE'}",
          f"- **PRIMARY test ({PRIMARY}) raw p = {tests[PRIMARY]:.4f}; "
          f"survives BH: {'yes' if (df[df.is_primary]['survives@0.05_bh'].iloc[0]) else 'no'}.**"]
    with open(R.out("04_multiple_testing.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
