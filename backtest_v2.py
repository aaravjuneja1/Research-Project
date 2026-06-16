"""Version 2 — vectorized candidate table + ledger equity.

Different angle from V1: (a) per-stock signals/exits are derived with a
vectorized "next index where Z>=0" scan instead of a per-signal forward loop;
(b) the equity curve is rebuilt from the final trade list with a closed-form
cash ledger + active-holdings sum, not an incremental daily mutation.
Assume this also has a hidden error.
"""
from math import floor
import numpy as np
import pandas as pd
import bt_config as C


def _stock_table(df, sym):
    z = C.zscore(df["close"])
    openp, closep, dates = df["open"].to_numpy(), df["close"].to_numpy(), df["date"].to_numpy()
    N = len(df)
    # next_ge[i] = smallest index x >= i with z[x] >= 0, else -1
    next_ge = np.full(N, -1)
    nxt = -1
    for i in range(N - 1, -1, -1):
        if not np.isnan(z[i]) and z[i] >= C.Z_EXIT:
            nxt = i
        next_ge[i] = nxt

    sig_idx = np.where((~np.isnan(z)) & (z < C.Z_ENTRY))[0]
    cands, fwd = [], []
    for t in sig_idx:
        E = t + 1
        rec = {"stock": sym, "signal_date": dates[t], "z": z[t]}
        for h in C.FWD_HORIZONS:
            rec[f"f{h}"] = (openp[E + h] / openp[E] - 1.0) if (E <= N - 1 and E + h <= N - 1) else np.nan
        fwd.append(rec)
        if E > N - 1:
            continue
        cap = E + C.MAX_HOLD
        ge = next_ge[E]
        exit_open = min((ge + 1) if ge != -1 else cap, cap)
        if exit_open <= N - 1:
            xi, xk, xp = exit_open, "OPEN", openp[exit_open]
        else:
            xi, xk, xp = N - 1, "EOD_CLOSE", closep[N - 1]
        cands.append(dict(stock=sym, entry_date=dates[E], entry_price=openp[E], signal_z=z[t],
                          exit_date=dates[xi], exit_price=xp, exit_kind=xk, hold_days=xi - E))
    return cands, fwd


def run(name):
    data = C.load_universe(name)
    cal = C.master_calendar(data)
    sdates = {s: df["date"].to_numpy() for s, df in data.items()}
    sclose = {s: df["close"].to_numpy() for s, df in data.items()}

    def close_asof(sym, d):
        i = np.searchsorted(sdates[sym], d, side="right") - 1
        return sclose[sym][i] if i >= 0 else 0.0

    all_cands, fwd_all = [], []
    for s, df in data.items():
        c, f = _stock_table(df, s)
        all_cands += c
        fwd_all += f

    # candidates indexed by entry date, each date pre-sorted by Z ascending
    by_date = {}
    for c in all_cands:
        by_date.setdefault(c["entry_date"], []).append(c)
    for d in by_date:
        by_date[d].sort(key=lambda x: x["signal_z"])

    cash = C.CAPITAL
    holdings = {}            # sym -> dict
    taken = []               # finalized trades
    prev_date = None

    for d in cal:
        # open-exits first (free capital + slot before today's entries)
        for sym in [s for s, p in holdings.items() if p["exit_kind"] == "OPEN" and p["exit_date"] == d]:
            p = holdings.pop(sym)
            proceeds = p["shares"] * p["exit_price"] * (1 - C.COST)
            cash += proceeds
            taken.append({**p, "stock": sym, "proceeds": proceeds})
        # entries
        if d in by_date:
            base = cash + (sum(h["shares"] * close_asof(s, prev_date) for s, h in holdings.items())
                           if prev_date is not None else 0.0)
            target = base / C.SLOTS
            for c in by_date[d]:
                if len(holdings) >= C.SLOTS:
                    break
                if c["stock"] in holdings:
                    continue
                price = c["entry_price"]
                shares = floor(min(target, cash) / price)
                if shares <= 0:
                    continue
                cost = shares * price * (1 + C.COST)
                if cost > cash:
                    shares = floor(cash / (price * (1 + C.COST)))
                    if shares <= 0:
                        continue
                    cost = shares * price * (1 + C.COST)
                cash -= cost
                holdings[c["stock"]] = dict(shares=shares, entry_price=price, entry_date=d,
                                            exit_date=c["exit_date"], exit_price=c["exit_price"],
                                            exit_kind=c["exit_kind"], signal_z=c["signal_z"],
                                            cost_basis=cost, hold_days=c["hold_days"])
        # close-exits (at the close; do NOT free a slot for today's entries)
        for sym in [s for s, p in holdings.items() if p["exit_kind"] == "EOD_CLOSE" and p["exit_date"] == d]:
            p = holdings.pop(sym)
            proceeds = p["shares"] * p["exit_price"] * (1 - C.COST)
            cash += proceeds
            taken.append({**p, "stock": sym, "proceeds": proceeds})
        prev_date = d

    # finalize trade records
    trades = [dict(stock=t["stock"], entry_date=t["entry_date"], entry_price=t["entry_price"],
                   shares=t["shares"], exit_date=t["exit_date"], exit_price=t["exit_price"],
                   exit_kind=t["exit_kind"], hold_days=t["hold_days"], signal_z=t["signal_z"],
                   cost_basis=t["cost_basis"], proceeds=t["proceeds"],
                   gross_pnl=t["shares"] * (t["exit_price"] - t["entry_price"]),
                   net_pnl=t["proceeds"] - t["cost_basis"], net_ret=t["proceeds"] / t["cost_basis"] - 1.0)
              for t in taken]

    # equity curve from a closed-form ledger over the trade list
    cal_dt = pd.to_datetime(cal)
    entries = pd.DataFrame([(t["entry_date"], t["cost_basis"]) for t in trades], columns=["d", "cost"]) \
        if trades else pd.DataFrame(columns=["d", "cost"])
    exits = pd.DataFrame([(t["exit_date"], t["proceeds"]) for t in trades], columns=["d", "proc"]) \
        if trades else pd.DataFrame(columns=["d", "proc"])
    cost_cum = entries.groupby("d")["cost"].sum().reindex(cal, fill_value=0.0).cumsum().to_numpy() if trades else np.zeros(len(cal))
    proc_cum = exits.groupby("d")["proc"].sum().reindex(cal, fill_value=0.0).cumsum().to_numpy() if trades else np.zeros(len(cal))
    cash_curve = C.CAPITAL + proc_cum - cost_cum

    mtm = np.zeros(len(cal))
    for t in trades:                      # held-at-close iff entry_date <= d < exit_date
        lo = np.searchsorted(cal, np.datetime64(t["entry_date"]), side="left")
        hi = np.searchsorted(cal, np.datetime64(t["exit_date"]), side="left")
        for k in range(lo, hi):
            mtm[k] += t["shares"] * close_asof(t["stock"], cal[k])
    equity = pd.Series(cash_curve + mtm, index=cal_dt)

    return dict(name=name, trades=trades, equity=equity, forward=fwd_all, n_included=len(data))


if __name__ == "__main__":
    for nm in ("LARGECAPS", "MIDCAPS"):
        r = run(nm)
        print(f"{nm}: {r['n_included']} stocks | {len(r['trades'])} trades | "
              f"{len(r['forward'])} signals | final equity {r['equity'].iloc[-1]:,.0f}")
