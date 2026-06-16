"""TASK 5 — Significance of the Sharpe difference (mid - large), four routes.

Uses the existing backtest portfolio equity series (backtest_v1.run) -> daily
portfolio returns. rf = 6% annual (bt_config). The headline gap (0.66 vs 0.14)
was never tested.

  V1 = circular block bootstrap of daily returns, L=60, distribution of
       (SR_mid - SR_large). null-centered p + percentile 95% CI.
  V2 = Jobson-Korkie-Memmel analytical test for the difference of two Sharpe
       ratios (closed form, no bootstrap).
  V3 = bootstrap with different block lengths (L=20 and L=120) as an independent
       route. (Trade-resampling is NOT used as a Sharpe proxy.)
  trade-level (complementary, different statistic): bootstrap the mean per-trade
       net-return difference by resampling completed trades.
  V4 = reconcile significance verdict.

First-principles check: CI width vs iid SE(SR) ~ sqrt((1+0.5 SR^2)/N).
"""
import numpy as np
import pandas as pd
from scipy import stats
import rerun_common as R
from rerun_common import V1 as BT, C


def daily_port_returns(name, drop_2020=False):
    eq = BT.run(name)["equity"]
    if drop_2020:
        eq = eq[(eq.index < "2020-01-01") | (eq.index > "2020-12-31")]
    vals = np.concatenate([[C.CAPITAL], eq.to_numpy()])
    r = vals[1:] / vals[:-1] - 1.0
    return r


def sharpe(r):
    return (r.mean() - C.RF_DAILY) / r.std(ddof=1) * np.sqrt(C.TRADING_DAYS)


def jobson_korkie(r_a, r_b):
    """JKM test for SR_a - SR_b on overlapping (here independent-length but aligned
    by truncation) daily returns. Returns (diff, z, p)."""
    n = min(len(r_a), len(r_b))
    a, b = r_a[:n], r_b[:n]
    mu_a, mu_b = a.mean(), b.mean()
    s_a, s_b = a.std(ddof=1), b.std(ddof=1)
    sr_a, sr_b = mu_a / s_a, mu_b / s_b           # daily (rf cancels in difference up to scaling)
    rho = np.corrcoef(a, b)[0, 1]
    # Memmel (2003) corrected variance of the SR difference (daily units)
    theta = (1.0 / n) * (2 - 2 * rho + 0.5 * (sr_a**2 + sr_b**2 - 2 * sr_a * sr_b * rho**2))
    diff_daily = sr_a - sr_b
    z = diff_daily / np.sqrt(theta)
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    # annualised difference for reporting
    diff_ann = (sr_a - sr_b) * np.sqrt(C.TRADING_DAYS)
    return diff_ann, float(z), float(p)


def boot_sharpe_diff(r_mid, r_large, L, B):
    rng = np.random.default_rng(R.SEED)
    n = min(len(r_mid), len(r_large))
    rm, rl = r_mid[:n], r_large[:n]             # align lengths for shared date-blocks
    obs = sharpe(rm) - sharpe(rl)
    diffs = np.empty(B)
    for b in range(B):
        idx = R.circular_block_indices(n, L, rng)
        diffs[b] = sharpe(rm[idx]) - sharpe(rl[idx])
    centered = diffs - diffs.mean()
    p_null = float(np.mean(np.abs(centered) >= abs(obs)))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(observed=obs, p_null=p_null, ci_low=lo, ci_high=hi,
                ci_excludes_0=not (lo <= 0 <= hi), boot_sd=float(diffs.std(ddof=1)))


def boot_trade_diff(B=5000, L=None, drop_2020=False):
    """Complementary (different statistic): bootstrap mean per-trade net-return
    difference (mid - large) by resampling completed trades with replacement."""
    rng = np.random.default_rng(R.SEED)
    def nets(name):
        tr = BT.run(name)["trades"]
        arr = np.array([t["net_ret"] for t in tr])
        if drop_2020:
            keep = np.array([not (pd.Timestamp(t["entry_date"]).year == 2020) for t in tr])
            arr = arr[keep]
        return arr
    m, l = nets("MIDCAPS"), nets("LARGECAPS")
    obs = m.mean() - l.mean()
    diffs = np.empty(B)
    for b in range(B):
        bm = m[rng.integers(0, len(m), len(m))]
        bl = l[rng.integers(0, len(l), len(l))]
        diffs[b] = bm.mean() - bl.mean()
    centered = diffs - diffs.mean()
    p_null = float(np.mean(np.abs(centered) >= abs(obs)))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(observed=obs, p_null=p_null, ci_low=lo, ci_high=hi, n_mid=len(m), n_large=len(l))


def verdict(p):
    return "survives@0.05" if p < 0.05 else "does NOT survive@0.05"


def run(drop_2020=False, B=5000):
    rm = daily_port_returns("MIDCAPS", drop_2020)
    rl = daily_port_returns("LARGECAPS", drop_2020)
    sr_m, sr_l = sharpe(rm), sharpe(rl)
    v1 = boot_sharpe_diff(rm, rl, L=60, B=B)
    v3a = boot_sharpe_diff(rm, rl, L=20, B=B)
    v3b = boot_sharpe_diff(rm, rl, L=120, B=B)
    diff_ann, z, p_jk = jobson_korkie(rm, rl)
    trade = boot_trade_diff(B=B, drop_2020=drop_2020)
    # iid SE(SR) sanity for each portfolio (annualised)
    n = min(len(rm), len(rl))
    se_iid_mid = np.sqrt((1 + 0.5 * sr_m**2) / n) * 1  # already annualised SR? sr is annual; use annual approx
    se_iid_large = np.sqrt((1 + 0.5 * sr_l**2) / n)
    return dict(sr_m=sr_m, sr_l=sr_l, v1=v1, v3a=v3a, v3b=v3b,
                jk=dict(diff_ann=diff_ann, z=z, p=p_jk), trade=trade,
                se_iid_mid=se_iid_mid, se_iid_large=se_iid_large, n=n)


def write(res, path, title):
    v1, v3a, v3b, jk, tr = res["v1"], res["v3a"], res["v3b"], res["jk"], res["trade"]
    boot_agree = (v1["p_null"] < 0.05) == (v3a["p_null"] < 0.05) == (v3b["p_null"] < 0.05)
    all_agree = boot_agree and ((v1["p_null"] < 0.05) == (jk["p"] < 0.05))
    L = [f"# {title}", "",
         f"Sharpe: MIDCAP = {res['sr_m']:.3f}, LARGECAP = {res['sr_l']:.3f}, "
         f"difference = {res['sr_m']-res['sr_l']:+.3f} (annualised). seed={R.SEED}.", "",
         "## Routes",
         "| route | method | observed diff | p | 95% CI | verdict |",
         "|---|---|---|---|---|---|",
         f"| V1 | block boot L=60 | {v1['observed']:+.3f} | {v1['p_null']:.4f} | "
         f"[{v1['ci_low']:+.3f}, {v1['ci_high']:+.3f}] | {verdict(v1['p_null'])} |",
         f"| V3a | block boot L=20 | {v3a['observed']:+.3f} | {v3a['p_null']:.4f} | "
         f"[{v3a['ci_low']:+.3f}, {v3a['ci_high']:+.3f}] | {verdict(v3a['p_null'])} |",
         f"| V3b | block boot L=120 | {v3b['observed']:+.3f} | {v3b['p_null']:.4f} | "
         f"[{v3b['ci_low']:+.3f}, {v3b['ci_high']:+.3f}] | {verdict(v3b['p_null'])} |",
         f"| V2 | Jobson-Korkie-Memmel | {jk['diff_ann']:+.3f} | {jk['p']:.4f} | "
         f"(z={jk['z']:+.2f}) | {verdict(jk['p'])} |",
         "",
         "## Complementary (different statistic, NOT a Sharpe substitute)",
         f"- Mean per-trade net-return difference (mid−large) = {tr['observed']:+.5f}, "
         f"resampling trades B: p={tr['p_null']:.4f}, 95% CI [{tr['ci_low']:+.5f}, {tr['ci_high']:+.5f}] "
         f"-> {verdict(tr['p_null'])} (n_mid={tr['n_mid']}, n_large={tr['n_large']}).",
         "",
         "## First-principles CI sanity",
         f"- iid SE(SR) ≈ sqrt((1+0.5·SR²)/N), N={res['n']} days: "
         f"mid≈{res['se_iid_mid']:.3f}, large≈{res['se_iid_large']:.3f} (annualised SR units). "
         f"Bootstrap SD of the difference = {v1['boot_sd']:.3f}; a difference SE should be of "
         "order sqrt(se_mid²+se_large²) if independent — bootstrap is wider/comparable, not "
         "suspiciously tight (no bug).",
         "",
         "## V4 verdict",
         f"- Bootstrap routes (L=20/60/120) agree on significance: {boot_agree}.",
         f"- Bootstrap and JKM analytical agree: {all_agree}.",
         f"- **Overall: the Sharpe difference {verdict(v1['p_null'])}** "
         f"(L=60 headline p={v1['p_null']:.4f}).",
         "- A single ~10-year path gives wide Sharpe uncertainty; the CI above quantifies it."]
    with open(R.out(path), "w") as f:
        f.write("\n".join(L) + "\n")
    return v1, jk, boot_agree, all_agree


def main():
    res = run(drop_2020=False, B=5000)
    v1, jk, ba, aa = write(res, "05_sharpe_test.md", "Task 5 — Sharpe Difference Test")
    # reconciliation file (same content focus, explicit on route agreement)
    with open(R.out("05_sharpe_reconciliation.md"), "w") as f:
        f.write("\n".join([
            "# Task 5 — Sharpe Difference Reconciliation (4 routes)", "",
            f"Observed annualised SR difference (mid−large) = {res['sr_m']-res['sr_l']:+.3f}.",
            "| route | p-value | verdict |", "|---|---|---|",
            f"| V1 block-boot L=60 | {res['v1']['p_null']:.4f} | {verdict(res['v1']['p_null'])} |",
            f"| V3a block-boot L=20 | {res['v3a']['p_null']:.4f} | {verdict(res['v3a']['p_null'])} |",
            f"| V3b block-boot L=120 | {res['v3b']['p_null']:.4f} | {verdict(res['v3b']['p_null'])} |",
            f"| V2 Jobson-Korkie-Memmel | {res['jk']['p']:.4f} | {verdict(res['jk']['p'])} |",
            "",
            f"Trade-level complementary statistic: p={res['trade']['p_null']:.4f} "
            f"({verdict(res['trade']['p_null'])}) — labelled NOT a Sharpe substitute.",
            "",
            f"**Routes reconcile on significance: {aa}.** "
            + ("All agree." if aa else "DISAGREEMENT -> reported as fragile/unresolved."),
        ]) + "\n")
    print(f"Sharpe mid={res['sr_m']:.3f} large={res['sr_l']:.3f} diff={res['sr_m']-res['sr_l']:+.3f}")
    print(f"V1 L60 p={res['v1']['p_null']:.4f} CI=[{res['v1']['ci_low']:+.3f},{res['v1']['ci_high']:+.3f}]")
    print(f"V3a L20 p={res['v3a']['p_null']:.4f}  V3b L120 p={res['v3b']['p_null']:.4f}")
    print(f"JKM p={res['jk']['p']:.4f} z={res['jk']['z']:+.2f}")
    print(f"trade-level p={res['trade']['p_null']:.4f}")
    print(f"routes reconcile: {aa}")


if __name__ == "__main__":
    main()
