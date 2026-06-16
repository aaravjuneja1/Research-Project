"""TASK 8 — Trade diagnostics.

Per segment: completed-trade count, holding-period distribution, and the fraction
of trades exiting via the Z-score target vs the 40-day cap vs end-of-data.
Checks whether the per-trade test's implied sample size is what it appears to be.

Exit classification (from the deterministic exit in backtest_v1):
  - 'data_end'  : exit_kind == EOD_CLOSE (ran out of price history)
  - 'cap_40d'   : hold_days >= MAX_HOLD (the 40-day cap bound)
  - 'z_target'  : otherwise (Z returned to >= 0 before the cap)
"""
import numpy as np
import pandas as pd
import rerun_common as R
from rerun_common import V1 as BT, C


def classify(t):
    if t["exit_kind"] == "EOD_CLOSE":
        return "data_end"
    if t["hold_days"] >= C.MAX_HOLD:
        return "cap_40d"
    return "z_target"


def main():
    hist_rows = []
    L = ["# Task 8 — Trade Diagnostics", "",
         f"MAX_HOLD = {C.MAX_HOLD} trading days, SLOTS = {C.SLOTS}, Z_ENTRY = {C.Z_ENTRY}.", ""]
    for seg in ("LARGECAPS", "MIDCAPS"):
        trades = BT.run(seg)["trades"]
        n = len(trades)
        holds = np.array([t["hold_days"] for t in trades])
        kinds = pd.Series([classify(t) for t in trades]).value_counts()
        L += [f"## {seg}",
              f"- completed trades: **{n}**",
              f"- holding period (trading days): mean={holds.mean():.1f}, median={np.median(holds):.0f}, "
              f"min={holds.min()}, max={holds.max()}",
              "- exit reason:"]
        for k in ("z_target", "cap_40d", "data_end"):
            c = int(kinds.get(k, 0))
            L.append(f"    - {k}: {c} ({c/n*100:.1f}%)")
        # holding-period histogram (5-day bins up to cap)
        bins = list(range(0, C.MAX_HOLD + 6, 5))
        counts, edges = np.histogram(holds, bins=bins)
        L.append("- holding-period histogram (5-day bins):")
        for i in range(len(counts)):
            bar = "#" * int(round(counts[i] / max(counts.max(), 1) * 40))
            L.append(f"    [{int(edges[i]):2d}-{int(edges[i+1]):2d}) {counts[i]:4d} {bar}")
            hist_rows.append(dict(universe=seg, bin_lo=int(edges[i]), bin_hi=int(edges[i+1]),
                                  count=int(counts[i])))
        # implied independence caveat
        avg_concurrent = holds.sum() / len(BT.run(seg)["equity"])
        L += [f"- note: {n} trades over ~{len(BT.run(seg)['equity'])} trading days with up to "
              f"{C.SLOTS} concurrent slots; trades overlap and share market moves, so the "
              f"effective independent sample is well below {n} (per-trade Welch over-counts).",
              ""]
    pd.DataFrame(hist_rows).to_csv(R.out("08_holding_period_hist.csv"), index=False)
    with open(R.out("08_trade_diagnostics.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
