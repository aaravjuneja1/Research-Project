"""TASK 7 — Robustness: exclude calendar 2020.

Re-runs Tasks 1, 2, 3, 5, 6 with 2020 returns/signals removed, plus a per-year
breakdown of the mid-vs-large per-trade advantage. Outputs to 07_ex2020/.
Reuses the task modules with drop_2020=True. Bootstrap uses B=2000 (robustness).
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import rerun_common as R
from rerun_common import V1 as BT, C
import task2_variance_ratio as T2
import task3_bootstrap as T3
import task5_sharpe as T5
import task6_forward_adjusted as T6

OUT = "07_ex2020"
B = 2000


def op(p):
    return R.out(os.path.join(OUT, p))


def task1_ex():
    rows = []
    for seg in ("LARGECAPS", "MIDCAPS"):
        sr = R.stock_returns(seg, kind="pct", drop_2020=True)
        for k in (1, 5, 20):
            vals = np.array([R.lagk_autocorr(r, k) for _, (_, r) in sr.items()], float)
            rows.append(dict(universe=seg, lag=k, mean=np.nanmean(vals),
                             sign="positive" if np.nanmean(vals) > 0 else "negative"))
    return pd.DataFrame(rows)


def task2_ex():
    df, _ = T2.compute(drop_2020=True)
    means = {}
    for q in (5, 10, 20):
        for seg in ("LARGECAPS", "MIDCAPS"):
            means[(seg, q)] = np.nanmean(df[df.universe == seg][f"VR{q}"])
    return means


def task3_ex():
    Rl_pct, Rm_pct = T3.combined_panels("pct", drop_2020=True)
    Rl_log, Rm_log = T3.combined_panels("log", drop_2020=True)
    res = T3.run_bootstrap(Rl_pct, Rm_pct, Rl_log, Rm_log, L=60, B=B, block="circular")
    ac = T3.summarize(res["ac_obs"], res["ac_bs"])
    vr = T3.summarize(res["vr_obs"], res["vr_bs"])
    return ac, vr


def task5_ex():
    return T5.run(drop_2020=True, B=B)


def task6_ex():
    return pd.concat([T6.analyse_segment("LARGECAPS", drop_2020=True),
                      T6.analyse_segment("MIDCAPS", drop_2020=True)], ignore_index=True)


def per_year_advantage():
    rows = []
    by = {}
    for seg in ("LARGECAPS", "MIDCAPS"):
        for t in BT.run(seg)["trades"]:
            by.setdefault((seg, pd.Timestamp(t["entry_date"]).year), []).append(t["net_ret"])
    years = sorted({y for (_, y) in by})
    for y in years:
        l = np.array(by.get(("LARGECAPS", y), []))
        m = np.array(by.get(("MIDCAPS", y), []))
        rows.append(dict(year=y, n_large=len(l), n_mid=len(m),
                         mean_large=l.mean() if len(l) else np.nan,
                         mean_mid=m.mean() if len(m) else np.nan,
                         mid_minus_large=(m.mean() - l.mean()) if (len(l) and len(m)) else np.nan))
    return pd.DataFrame(rows)


def verdict(p):
    return "survives@0.05" if p < 0.05 else "does NOT survive@0.05"


def main():
    os.makedirs(R.out(OUT), exist_ok=True)
    t1 = task1_ex()
    t2 = task2_ex()
    ac, vr = task3_ex()
    t5 = task5_ex()
    t6 = task6_ex()
    yr = per_year_advantage()

    t1.to_csv(op("07_task1_signs.csv"), index=False)
    t6.to_csv(op("07_task6_forward.csv"), index=False)
    yr.to_csv(op("07_per_year_advantage.csv"), index=False)

    # full-sample comparators (for survive/not survive comparison)
    full = pd.read_csv(R.out("03_bootstrap_significance.csv"))
    base = full[full.run == "ragged_L60_circular"]
    vr_full_p = float(base[base.statistic == "VR20_diff"]["p_null"].iloc[0])
    ac_full_p = float(base[base.statistic == "autocorr_lag20_diff"]["p_null"].iloc[0])

    L = ["# Task 7 — Robustness: Exclude 2020", "",
         f"2020 removed. Bootstrap B={B} (robustness). seed={R.SEED}.", "",
         "## Task 1 (signs) ex-2020",
         "| seg | lag1 | lag5 | lag20 |", "|---|---|---|---|"]
    for seg in ("LARGECAPS", "MIDCAPS"):
        s = t1[t1.universe == seg].set_index("lag")["mean"]
        L.append(f"| {seg} | {s[1]:+.4f} | {s[5]:+.4f} | {s[20]:+.4f} |")
    L += ["",
          "## Task 2 (variance ratio) ex-2020",
          f"- VR(20): large={t2[('LARGECAPS',20)]:.4f}, mid={t2[('MIDCAPS',20)]:.4f}, "
          f"diff={t2[('MIDCAPS',20)]-t2[('LARGECAPS',20)]:+.4f}",
          "",
          "## Task 3 (bootstrap) ex-2020 vs full-sample",
          f"- VR(20) diff (PRIMARY): obs={vr['observed']:+.5f}, p={vr['p_null']:.4f} "
          f"({verdict(vr['p_null'])}); full-sample p={vr_full_p:.4f} ({verdict(vr_full_p)}) "
          f"-> {'SAME verdict' if (vr['p_null']<0.05)==(vr_full_p<0.05) else 'DIFFERENT -> fragile'}",
          f"- lag-20 autocorr diff: obs={ac['observed']:+.5f}, p={ac['p_null']:.4f} "
          f"({verdict(ac['p_null'])}); full-sample p={ac_full_p:.4f} ({verdict(ac_full_p)}) "
          f"-> {'SAME verdict' if (ac['p_null']<0.05)==(ac_full_p<0.05) else 'DIFFERENT -> fragile'}",
          "",
          "## Task 5 (Sharpe) ex-2020",
          f"- SR mid={t5['sr_m']:.3f}, large={t5['sr_l']:.3f}, diff={t5['sr_m']-t5['sr_l']:+.3f}; "
          f"block-boot L60 p={t5['v1']['p_null']:.4f} ({verdict(t5['v1']['p_null'])}), "
          f"JKM p={t5['jk']['p']:.4f}",
          "",
          "## Task 6 (abnormal forward returns) ex-2020 (pooled)"]
    for h in (10, 20, 30):
        lg = t6[(t6.universe == "LARGECAPS") & (t6.horizon == h) & (t6.method == "pooled")].iloc[0]
        mg = t6[(t6.universe == "MIDCAPS") & (t6.horizon == h) & (t6.method == "pooled")].iloc[0]
        gap = mg["abnormal"] - lg["abnormal"]
        L.append(f"- +{h}d abnormal: large={lg['abnormal']*100:+.3f}%, mid={mg['abnormal']*100:+.3f}%, "
                 f"mid−large={gap*100:+.3f}%")
    L += ["", "## Per-year mid−large per-trade advantage",
          "| year | n_large | n_mid | mean_large | mean_mid | mid−large |",
          "|---|---|---|---|---|---|"]
    for _, r in yr.iterrows():
        L.append(f"| {int(r['year'])} | {int(r['n_large'])} | {int(r['n_mid'])} | "
                 f"{r['mean_large']*100:+.2f}% | {r['mean_mid']*100:+.2f}% | "
                 f"{r['mid_minus_large']*100:+.2f}% |")
    pos_years = int((yr["mid_minus_large"] > 0).sum())
    L += ["",
          f"- Mid beat large in {pos_years}/{len(yr)} years. "
          "If the advantage is concentrated in a few years (esp. 2020), it is not a "
          "stable structural effect.",
          "",
          "## Bottom line (ex-2020)",
          "- Compare each 'SAME/DIFFERENT verdict' line above: results that flip when 2020 "
          "is removed are COVID-driven and reported as fragile, not structural."]
    with open(op("07_ex2020_summary.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:40]))
    print("...\nTask 7 written to 07_ex2020/")


if __name__ == "__main__":
    main()
