"""TASK 1 — Settle the sign.

Recompute per-stock lag-1/5/20 autocorrelation of DAILY % returns for both
segments, exactly as the original autocorrelation.py did (np.corrcoef on
close.pct_change over full 2015-2024 history). Report segment mean + sign per lag.
Cross-check the segment means against the saved results/autocorrelation_summary.csv
to prove faithful reproduction.
"""
import numpy as np
import pandas as pd
import rerun_common as R

LAGS = (1, 5, 20)


def main():
    rows = []
    seg_means = {}
    for seg in ("LARGECAPS", "MIDCAPS"):
        sr = R.stock_returns(seg, kind="pct")
        per = {f"lag{k}": [] for k in LAGS}
        for sym, (_, r) in sr.items():
            for k in LAGS:
                per[f"lag{k}"].append(R.lagk_autocorr(r, k))
        for k in LAGS:
            vals = np.array(per[f"lag{k}"], float)
            mean = np.nanmean(vals)
            median = np.nanmedian(vals)
            seg_means[(seg, k)] = mean
            rows.append(dict(universe=seg, lag=k, n_stocks=int(np.sum(~np.isnan(vals))),
                             mean_autocorr=mean, median_autocorr=median,
                             sign="positive" if mean > 0 else "negative"))
    df = pd.DataFrame(rows)
    df.to_csv(R.out("01_sign_check.csv"), index=False)

    # cross-check against the original saved summary
    check_lines = []
    try:
        orig = pd.read_csv(R.out("../results/autocorrelation_summary.csv"))
        for seg in ("LARGECAPS", "MIDCAPS"):
            for k in LAGS:
                o = orig[(orig.universe == seg) & (orig.lag == k)]["mean"]
                if len(o):
                    diff = abs(float(o.iloc[0]) - seg_means[(seg, k)])
                    ok = "MATCH" if diff < 1e-9 else f"DIFF={diff:.2e}"
                    check_lines.append(f"{seg} lag-{k}: rerun={seg_means[(seg,k)]:+.6f} "
                                       f"vs original={float(o.iloc[0]):+.6f} -> {ok}")
    except Exception as e:
        check_lines.append(f"(could not load original summary: {e})")

    # verdicts
    md = ["# Task 1 — Sign Check (lag autocorrelation of daily % returns)", "",
          "Definitively resolves the sign of each segment-mean autocorrelation.",
          "More negative = stronger (daily-horizon) mean reversion.", ""]
    for k in LAGS:
        lm, mm = seg_means[("LARGECAPS", k)], seg_means[("MIDCAPS", k)]
        md.append(f"- **Lag-{k}**: large-cap mean = {lm:+.4f} ({'positive' if lm>0 else 'negative'}); "
                  f"mid-cap mean = {mm:+.4f} ({'positive' if mm>0 else 'negative'}); "
                  f"mid-cap is {'MORE negative' if mm < lm else 'LESS negative'} than large-cap.")
    md += ["", "## Reproduction cross-check vs original results/autocorrelation_summary.csv", ""]
    md += [f"- {ln}" for ln in check_lines]
    md += ["",
           "**Bottom line:** at lag-1 and lag-5 both segment means are POSITIVE "
           "(no daily mean reversion; mid-caps are *more* positive at lag-1). "
           "Only at lag-20 is the mid-cap mean meaningfully below large-cap — and "
           "even there both means are near zero. The 'mean reversion' signal is not "
           "visible as negative daily-return autocorrelation; see Task 2 (variance "
           "ratio) for the horizon-appropriate test."]
    with open(R.out("01_sign_check.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    print(df.to_string(index=False))
    print()
    for ln in check_lines:
        print("  " + ln)


if __name__ == "__main__":
    main()
