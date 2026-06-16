"""TASK 3 — Honest significance via panel block bootstrap, four routes.

Statistics (segment difference, mid - large):
  A = mean lag-20 autocorrelation difference (daily % returns)
  B = mean VR(20) difference (log returns, identity form, consistent w/ Task 2)

Routes:
  V1 = stationary/circular block bootstrap on DATES, panel-aligned (same date
       blocks applied to ALL stocks in both segments -> preserves serial AND
       cross-sectional dependence). L=60 primary; L=40/80 sensitivity.
  V2 = non-overlapping fixed-block bootstrap, same panel-alignment principle.
  V3 = different angle: effective N via average pairwise correlation, and the
       naive Welch t-test re-run on cross-sectionally de-meaned (market-residual)
       returns — does naive significance survive once the common factor is removed?
  V4 = reconcile the qualitative verdict (survives / does not survive at 0.05).

Headline p = null-centered: recenter resampled diffs to mean 0, p=frac(|b*|>=|obs|).
Also report percentile 95% CI. PRIMARY panel = ragged (full 2015-2024); ALSO the
balanced common-overlap window as robustness.
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats
import rerun_common as R

Q = 20
LAG = 20
B_PRIMARY = 2000
B_SENS = 2000


# --------------------------------------------------------------- panel builder
def combined_panels(kind, drop_2020=False, balanced=False):
    """Return (R_large, R_mid) as T x S arrays aligned on a COMMON date index
    (union of all return dates across both segments). NaN where a stock is absent."""
    sr_l = R.stock_returns("LARGECAPS", kind=kind, drop_2020=drop_2020)
    sr_m = R.stock_returns("MIDCAPS", kind=kind, drop_2020=drop_2020)
    all_dates = np.unique(np.concatenate(
        [rd for rd, _ in sr_l.values()] + [rd for rd, _ in sr_m.values()]))
    didx = {d: i for i, d in enumerate(all_dates)}

    def build(sr):
        M = np.full((len(all_dates), len(sr)), np.nan)
        for j, (_, (rd, r)) in enumerate(sr.items()):
            rows = np.fromiter((didx[d] for d in rd), dtype=np.int64, count=rd.size)
            M[rows, j] = r
        return M

    Rl, Rm = build(sr_l), build(sr_m)
    if balanced:
        keep = ~(np.isnan(Rl).any(axis=1) | np.isnan(Rm).any(axis=1))
        Rl, Rm = Rl[keep], Rm[keep]
    return Rl, Rm


# --------------------------------------------------------------- statistics
def vr20_cols(Rmat):
    """VR(20) per column via the autocorrelation identity (NaN-aware)."""
    vr = np.ones(Rmat.shape[1])
    for k in range(1, Q):
        vr += 2.0 * (1 - k / Q) * R.colwise_autocorr(Rmat, k)
    return vr


def stat_pair(Rl, Rm, Rl_log, Rm_log):
    ac_l = R.colwise_autocorr(Rl, LAG)
    ac_m = R.colwise_autocorr(Rm, LAG)
    ac_diff = np.nanmean(ac_m) - np.nanmean(ac_l)
    vr_l = vr20_cols(Rl_log)
    vr_m = vr20_cols(Rm_log)
    vr_diff = np.nanmean(vr_m) - np.nanmean(vr_l)
    return ac_diff, vr_diff


# --------------------------------------------------------------- bootstrap core
def run_bootstrap(Rl, Rm, Rl_log, Rm_log, L, B, block="circular"):
    T = Rl.shape[0]
    rng = np.random.default_rng(R.SEED)
    idx_fn = R.circular_block_indices if block == "circular" else R.nonoverlap_block_indices
    ac_obs, vr_obs = stat_pair(Rl, Rm, Rl_log, Rm_log)
    ac_bs = np.empty(B)
    vr_bs = np.empty(B)
    for b in range(B):
        idx = idx_fn(T, L, rng)
        ac_bs[b], vr_bs[b] = stat_pair(Rl[idx], Rm[idx], Rl_log[idx], Rm_log[idx])
    return dict(ac_obs=ac_obs, vr_obs=vr_obs, ac_bs=ac_bs, vr_bs=vr_bs)


def summarize(obs, bs):
    """null-centered p + percentile 95% CI for one statistic."""
    centered = bs - bs.mean()
    p_null = float(np.mean(np.abs(centered) >= abs(obs)))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p_ci_excludes_0 = not (lo <= 0 <= hi)
    return dict(observed=obs, p_null=p_null, ci_low=lo, ci_high=hi,
                ci_excludes_0=p_ci_excludes_0, boot_mean=float(bs.mean()))


# --------------------------------------------------------------- V3 (different angle)
def avg_pairwise_corr(Rmat):
    """Average pairwise correlation of returns across columns (balanced overlap)."""
    M = Rmat[~np.isnan(Rmat).any(axis=1)]      # rows present for all columns
    if M.shape[0] < 30:
        # fall back: pairwise on available overlaps via pandas
        df = pd.DataFrame(Rmat)
        cc = df.corr().to_numpy()
    else:
        cc = np.corrcoef(M, rowvar=False)
    iu = np.triu_indices_from(cc, k=1)
    return float(np.nanmean(cc[iu]))


def v3_analysis(kind_ac="pct", kind_vr="log", drop_2020=False):
    """N_eff via avg pairwise corr; naive Welch on raw vs market-residual stats."""
    # raw per-stock lag-20 autocorr (pct) for naive Welch (reproduces original)
    out = {}
    # build per-stock stats raw and residual
    for label, kind, statfn in [("autocorr_lag20", "pct", "ac"), ("VR20", "log", "vr")]:
        Rl, Rm = combined_panels(kind)
        # raw per-stock stats
        if statfn == "ac":
            sl, sm = R.colwise_autocorr(Rl, LAG), R.colwise_autocorr(Rm, LAG)
        else:
            sl, sm = vr20_cols(Rl), vr20_cols(Rm)
        w_raw = stats.ttest_ind(sm[~np.isnan(sm)], sl[~np.isnan(sl)], equal_var=False)
        # market factor = equal-weight cross-sectional mean across ALL stocks per date
        allM = np.hstack([Rl, Rm])
        mkt = np.nanmean(allM, axis=1, keepdims=True)
        Rl_res, Rm_res = Rl - mkt, Rm - mkt
        if statfn == "ac":
            rl, rm = R.colwise_autocorr(Rl_res, LAG), R.colwise_autocorr(Rm_res, LAG)
        else:
            rl, rm = vr20_cols(Rl_res), vr20_cols(Rm_res)
        w_res = stats.ttest_ind(rm[~np.isnan(rm)], sl[~np.isnan(sl)] * 0 + rl[~np.isnan(rl)],
                                equal_var=False)
        # N_eff using average pairwise correlation of the pooled panel
        rho_bar = avg_pairwise_corr(allM)
        N = allM.shape[1]
        n_eff = N / (1 + (N - 1) * rho_bar)
        out[label] = dict(p_raw=float(w_raw.pvalue), t_raw=float(w_raw.statistic),
                          p_resid=float(w_res.pvalue), t_resid=float(w_res.statistic),
                          rho_bar=rho_bar, N=N, n_eff=n_eff)
    return out


# --------------------------------------------------------------- driver
def verdict(p):
    return "survives@0.05" if p < 0.05 else "does NOT survive@0.05"


def main():
    print("Building panels...")
    # ragged (PRIMARY)
    Rl_pct, Rm_pct = combined_panels("pct")
    Rl_log, Rm_log = combined_panels("log")
    print(f"  ragged panel: T={Rl_pct.shape[0]}, large={Rl_pct.shape[1]}, mid={Rm_pct.shape[1]}")

    runs = {}   # (panel, L, block) -> result dict

    def do(tag, Rl_a, Rm_a, Rl_l, Rm_l, L, B, block):
        print(f"  bootstrap {tag} (L={L}, B={B}, {block}) ...", flush=True)
        runs[tag] = run_bootstrap(Rl_a, Rm_a, Rl_l, Rm_l, L, B, block)

    # PRIMARY: ragged, circular, L=60, B=5000
    do("ragged_L60_circular", Rl_pct, Rm_pct, Rl_log, Rm_log, 60, B_PRIMARY, "circular")
    # V2 route: non-overlapping fixed-block, ragged, L=60
    do("ragged_L60_nonoverlap", Rl_pct, Rm_pct, Rl_log, Rm_log, 60, B_SENS, "nonoverlap")
    # sensitivity L=40, 80 (circular)
    do("ragged_L40_circular", Rl_pct, Rm_pct, Rl_log, Rm_log, 40, B_SENS, "circular")
    do("ragged_L80_circular", Rl_pct, Rm_pct, Rl_log, Rm_log, 80, B_SENS, "circular")
    # balanced robustness, circular, L=60
    Bl_pct, Bm_pct = combined_panels("pct", balanced=True)
    Bl_log, Bm_log = combined_panels("log", balanced=True)
    print(f"  balanced panel: T={Bl_pct.shape[0]}")
    do("balanced_L60_circular", Bl_pct, Bm_pct, Bl_log, Bm_log, 60, B_SENS, "circular")

    print("  V3 analysis (N_eff + market-residual)...", flush=True)
    v3 = v3_analysis()

    # ---------- write significance file ----------
    rows = []
    for tag, r in runs.items():
        for stat, obs, bs in [("autocorr_lag20_diff", r["ac_obs"], r["ac_bs"]),
                              ("VR20_diff", r["vr_obs"], r["vr_bs"])]:
            s = summarize(obs, bs)
            rows.append(dict(run=tag, statistic=stat, B=len(bs), **s))
    sig = pd.DataFrame(rows)
    sig.to_csv(R.out("03_bootstrap_significance.csv"), index=False)

    L = []
    L += ["# Task 3 — Panel Block Bootstrap Significance", "",
          f"seed={R.SEED}. Headline p = null-centered (recenter resampled diffs to "
          "mean 0, p=frac(|b*|>=|obs|)). 95% CI = percentile of resampled diffs.",
          "Panel-aligned: same resampled date-blocks applied to ALL stocks (both "
          "segments) -> preserves serial + cross-sectional dependence.",
          f"Original naive Welch p (lag-20 autocorr diff) = 0.044 for comparison.", ""]
    for stat in ("autocorr_lag20_diff", "VR20_diff"):
        L.append(f"## {stat}")
        L.append("| run | observed | null-centered p | 95% CI | CI excl 0 | verdict |")
        L.append("|---|---|---|---|---|---|")
        for tag, r in runs.items():
            obs = r["ac_obs"] if stat.startswith("auto") else r["vr_obs"]
            bs = r["ac_bs"] if stat.startswith("auto") else r["vr_bs"]
            s = summarize(obs, bs)
            L.append(f"| {tag} | {s['observed']:+.5f} | {s['p_null']:.4f} | "
                     f"[{s['ci_low']:+.5f}, {s['ci_high']:+.5f}] | "
                     f"{'yes' if s['ci_excludes_0'] else 'no'} | {verdict(s['p_null'])} |")
        L.append("")
    with open(R.out("03_bootstrap_significance.md"), "w") as f:
        f.write("\n".join(L) + "\n")

    # ---------- write reconciliation ----------
    R1 = summarize(runs["ragged_L60_circular"]["ac_obs"], runs["ragged_L60_circular"]["ac_bs"])
    R1v = summarize(runs["ragged_L60_circular"]["vr_obs"], runs["ragged_L60_circular"]["vr_bs"])
    R2 = summarize(runs["ragged_L60_nonoverlap"]["ac_obs"], runs["ragged_L60_nonoverlap"]["ac_bs"])
    R2v = summarize(runs["ragged_L60_nonoverlap"]["vr_obs"], runs["ragged_L60_nonoverlap"]["vr_bs"])
    Rb = summarize(runs["balanced_L60_circular"]["ac_obs"], runs["balanced_L60_circular"]["ac_bs"])
    Rbv = summarize(runs["balanced_L60_circular"]["vr_obs"], runs["balanced_L60_circular"]["vr_bs"])

    M = ["# Task 3 — Bootstrap Reconciliation (4 routes)", "",
         "PRIMARY statistic (pre-specified) = VR(20) segment difference. "
         "Secondary = lag-20 autocorrelation difference.", "",
         "## Route p-values (null-centered)",
         "| statistic | V1 circular L60 | V2 non-overlap L60 | balanced L60 |",
         "|---|---|---|---|",
         f"| lag-20 autocorr diff | {R1['p_null']:.4f} | {R2['p_null']:.4f} | {Rb['p_null']:.4f} |",
         f"| VR(20) diff (PRIMARY) | {R1v['p_null']:.4f} | {R2v['p_null']:.4f} | {Rbv['p_null']:.4f} |",
         "",
         "## V3 — different angle: common-factor / effective sample",
         "| statistic | naive p (raw) | naive p (market-residual) | rho_bar | N | N_eff |",
         "|---|---|---|---|---|---|"]
    for lab in ("autocorr_lag20", "VR20"):
        d = v3[lab]
        M.append(f"| {lab} | {d['p_raw']:.4f} | {d['p_resid']:.4f} | {d['rho_bar']:.3f} | "
                 f"{d['N']} | {d['n_eff']:.1f} |")
    ac_agree = (R1['p_null'] < 0.05) == (R2['p_null'] < 0.05) == (Rb['p_null'] < 0.05)
    vr_agree = (R1v['p_null'] < 0.05) == (R2v['p_null'] < 0.05) == (Rbv['p_null'] < 0.05)
    M += ["",
          "## V4 verdict",
          f"- **lag-20 autocorr diff**: V1={verdict(R1['p_null'])}, V2={verdict(R2['p_null'])}, "
          f"balanced={verdict(Rb['p_null'])} -> routes {'AGREE' if ac_agree else 'DISAGREE (fragile)'}.",
          f"- **VR(20) diff (PRIMARY)**: V1={verdict(R1v['p_null'])}, V2={verdict(R2v['p_null'])}, "
          f"balanced={verdict(Rbv['p_null'])} -> routes {'AGREE' if vr_agree else 'DISAGREE (fragile)'}.",
          f"- V3 shows average pairwise return correlation rho_bar≈{v3['VR20']['rho_bar']:.2f}, "
          f"so the effective number of independent stocks is ~{v3['VR20']['n_eff']:.0f} "
          f"(not {v3['VR20']['N']}). The naive t-test's independence assumption is badly "
          "violated; once the common market factor is removed the naive p moves to "
          f"{v3['autocorr_lag20']['p_resid']:.3f} (autocorr) / {v3['VR20']['p_resid']:.3f} (VR).",
          "- First-principles flag: a bootstrap p near the naive 0.044 would signal broken "
          "cross-sectional dependence; the panel-aligned p-values are reported above for that check."]
    with open(R.out("03_bootstrap_reconciliation.md"), "w") as f:
        f.write("\n".join(M) + "\n")

    print("\nDONE. Key numbers:")
    print(f"  lag-20 autocorr diff: obs={R1['observed']:+.5f} p_null(L60)={R1['p_null']:.4f}")
    print(f"  VR(20) diff (PRIMARY): obs={R1v['observed']:+.5f} p_null(L60)={R1v['p_null']:.4f}")
    print(f"  V3 rho_bar={v3['VR20']['rho_bar']:.3f} N_eff={v3['VR20']['n_eff']:.1f}")
    print(f"  naive p raw vs residual (autocorr): {v3['autocorr_lag20']['p_raw']:.4f} -> {v3['autocorr_lag20']['p_resid']:.4f}")


if __name__ == "__main__":
    main()
