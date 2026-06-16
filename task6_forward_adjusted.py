"""TASK 6 — Market-adjust the forward returns.

Raw forward returns after oversold (Z<-1.5) signals are inflated by the
2015-2024 bull market. Baseline = average forward return on NON-signal days
(valid Z but Z >= Z_ENTRY) for the same stocks/horizon, measured identically
(from the T+1 open over h days). abnormal = signal mean - baseline.

PRIMARY (a) = pooled across all stock-days (matches how signal forward returns
are pooled in the pipeline). ROBUSTNESS (b) = per-stock baseline then equal-weight
average across stocks. Horizons 10/20/30.
"""
import numpy as np
import pandas as pd
import rerun_common as R
from rerun_common import C

H = (10, 20, 30)


def per_stock_fwd(df, drop_2020=False):
    """Return dict horizon -> (signal_fwd list, nonsignal_fwd list) for one stock.
    drop_2020 excludes stock-days whose signal date falls in calendar 2020."""
    z = C.zscore(df["close"])
    openp = df["open"].to_numpy(float)
    years = df["date"].dt.year.to_numpy()
    N = len(df)
    sig = {h: [] for h in H}
    non = {h: [] for h in H}
    for t in range(N):
        if np.isnan(z[t]):
            continue
        if drop_2020 and years[t] == 2020:
            continue
        E = t + 1
        if E > N - 1:
            continue
        is_signal = z[t] < C.Z_ENTRY
        for h in H:
            if E + h <= N - 1:
                fr = openp[E + h] / openp[E] - 1.0
                (sig[h] if is_signal else non[h]).append(fr)
    return sig, non


def analyse_segment(name, drop_2020=False):
    data = C.load_universe(name)
    pooled_sig = {h: [] for h in H}
    pooled_non = {h: [] for h in H}
    per_stock_abn = {h: [] for h in H}      # per-stock (signal_mean - baseline_mean)
    per_stock_sigmean = {h: [] for h in H}
    for _, df in data.items():
        sig, non = per_stock_fwd(df, drop_2020=drop_2020)
        for h in H:
            pooled_sig[h] += sig[h]
            pooled_non[h] += non[h]
            if sig[h] and non[h]:
                sm, bm = np.mean(sig[h]), np.mean(non[h])
                per_stock_abn[h].append(sm - bm)
                per_stock_sigmean[h].append(sm)
    rows = []
    for h in H:
        s = np.array(pooled_sig[h]); b = np.array(pooled_non[h])
        # (a) pooled
        rows.append(dict(universe=name, horizon=h, method="pooled",
                         signal_mean=s.mean(), baseline_mean=b.mean(),
                         abnormal=s.mean() - b.mean(),
                         n_signal=len(s), n_nonsignal=len(b)))
        # (b) per-stock then equal-weight
        rows.append(dict(universe=name, horizon=h, method="per_stock_ew",
                         signal_mean=np.mean(per_stock_sigmean[h]),
                         baseline_mean=np.mean(per_stock_sigmean[h]) - np.mean(per_stock_abn[h]),
                         abnormal=np.mean(per_stock_abn[h]),
                         n_signal=len(s), n_nonsignal=len(b)))
    return pd.DataFrame(rows)


def main():
    df = pd.concat([analyse_segment("LARGECAPS"), analyse_segment("MIDCAPS")],
                   ignore_index=True)
    df.to_csv(R.out("06_forward_returns_adjusted.csv"), index=False)

    L = ["# Task 6 — Market-Adjusted Forward Returns", "",
         "Baseline = mean forward return on non-signal days (Z≥−1.5), same T+1-open "
         "measurement. abnormal = signal − baseline. Values in %.", ""]
    survive = {}
    for method in ("pooled", "per_stock_ew"):
        L.append(f"## Method: {method}{'  (PRIMARY)' if method=='pooled' else '  (robustness)'}")
        L.append("| horizon | seg | raw signal | baseline | abnormal |")
        L.append("|---|---|---|---|---|")
        ab = {}
        for h in H:
            for seg in ("LARGECAPS", "MIDCAPS"):
                r = df[(df.universe == seg) & (df.horizon == h) & (df.method == method)].iloc[0]
                ab[(seg, h)] = r["abnormal"]
                L.append(f"| +{h}d | {seg} | {r['signal_mean']*100:+.3f}% | "
                         f"{r['baseline_mean']*100:+.3f}% | {r['abnormal']*100:+.3f}% |")
        L.append("")
        L.append("Mid − large ABNORMAL gap (does the edge survive market adjustment?):")
        for h in H:
            gap = ab[("MIDCAPS", h)] - ab[("LARGECAPS", h)]
            survive[(method, h)] = gap
            L.append(f"- +{h}d: mid abn {ab[('MIDCAPS',h)]*100:+.3f}% − large abn "
                     f"{ab[('LARGECAPS',h)]*100:+.3f}% = **{gap*100:+.3f}%** "
                     f"({'mid still higher' if gap>0 else 'gap gone/negative'})")
        L.append("")
    # agreement between (a) and (b)
    L.append("## Primary vs robustness agreement")
    for h in H:
        ga, gb = survive[("pooled", h)], survive[("per_stock_ew", h)]
        same = (ga > 0) == (gb > 0)
        L.append(f"- +{h}d: pooled gap {ga*100:+.3f}% vs per-stock {gb*100:+.3f}% -> "
                 f"{'consistent sign' if same else 'SIGN FLIPS -> composition-driven, fragile'}")
    with open(R.out("06_forward_returns_adjusted.md"), "w") as f:
        f.write("\n".join(L) + "\n")

    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
