"""Version 1 — daily state-machine.

Angle: walk the master trading calendar day by day, mutating portfolio state
(cash + open positions) in place. Exits-at-open, then entries-at-open, then
EOD-close exits, then mark-to-market. First attempt; assume a hidden error.
"""
from collections import defaultdict
from math import floor
import numpy as np
import pandas as pd
import bt_config as C


def _stock_candidates(df):
    """Portfolio-independent: every fired signal -> (forward returns) and, if
    tradeable, a candidate trade with its deterministic exit."""
    z = C.zscore(df["close"])
    openp = df["open"].to_numpy()
    closep = df["close"].to_numpy()
    dates = df["date"].to_numpy()
    N = len(df)
    cands, fwd = [], []
    for t in range(N):
        if np.isnan(z[t]) or z[t] >= C.Z_ENTRY:
            continue
        E = t + 1
        rec = {"signal_date": dates[t], "z": z[t]}
        for h in C.FWD_HORIZONS:
            rec[f"f{h}"] = (openp[E + h] / openp[E] - 1.0) if E <= N - 1 and E + h <= N - 1 else np.nan
        fwd.append(rec)
        if E > N - 1:
            continue
        cap = E + C.MAX_HOLD
        zexit = next((x for x in range(E, N) if not np.isnan(z[x]) and z[x] >= C.Z_EXIT), None)
        exit_open = min((zexit + 1) if zexit is not None else cap, cap)
        if exit_open <= N - 1:
            xi, xkind, xprice = exit_open, "OPEN", openp[exit_open]
        else:
            xi, xkind, xprice = N - 1, "EOD_CLOSE", closep[N - 1]
        cands.append(dict(entry_date=dates[E], entry_price=openp[E], signal_z=z[t],
                          exit_date=dates[xi], exit_price=xprice, exit_kind=xkind,
                          hold_days=xi - E))
    return cands, fwd


def run(name):
    data = C.load_universe(name)
    cal = C.master_calendar(data)

    sdates = {s: df["date"].to_numpy() for s, df in data.items()}
    sclose = {s: df["close"].to_numpy() for s, df in data.items()}

    def close_asof(sym, d):
        i = np.searchsorted(sdates[sym], d, side="right") - 1
        return sclose[sym][i] if i >= 0 else 0.0

    entries_by_date = defaultdict(list)
    fwd_all = []
    for sym, df in data.items():
        cands, fwd = _stock_candidates(df)
        for c in cands:
            c["stock"] = sym
            entries_by_date[c["entry_date"]].append(c)
        for r in fwd:
            r["stock"] = sym
            fwd_all.append(r)

    cash = C.CAPITAL
    holdings = {}
    trades = []
    eq_dates, eq_vals = [], []
    prev_date = None

    def close_out(sym, pos):
        proceeds = pos["shares"] * pos["exit_price"] * (1 - C.COST)
        nonlocal cash
        cash += proceeds
        trades.append(dict(stock=sym, entry_date=pos["entry_date"], entry_price=pos["entry_price"],
                           shares=pos["shares"], exit_date=pos["exit_date"], exit_price=pos["exit_price"],
                           exit_kind=pos["exit_kind"], hold_days=pos["hold_days"], signal_z=pos["signal_z"],
                           cost_basis=pos["cost_basis"], proceeds=proceeds,
                           gross_pnl=pos["shares"] * (pos["exit_price"] - pos["entry_price"]),
                           net_pnl=proceeds - pos["cost_basis"], net_ret=proceeds / pos["cost_basis"] - 1.0))

    for d in cal:
        # 1. exits at the open
        for sym in [s for s, p in holdings.items() if p["exit_kind"] == "OPEN" and p["exit_date"] == d]:
            close_out(sym, holdings.pop(sym))
        # 2. entries at the open
        cands = entries_by_date.get(d, [])
        if cands:
            mtm = sum(h["shares"] * close_asof(s, prev_date) for s, h in holdings.items()) if prev_date is not None else 0.0
            target = (cash + mtm) / C.SLOTS
            for c in sorted(cands, key=lambda x: x["signal_z"]):
                if len(holdings) >= C.SLOTS:
                    break
                if c["stock"] in holdings:
                    continue
                price = c["entry_price"]
                alloc = min(target, cash)
                shares = floor(alloc / price)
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
        # 3. EOD-close exits
        for sym in [s for s, p in holdings.items() if p["exit_kind"] == "EOD_CLOSE" and p["exit_date"] == d]:
            close_out(sym, holdings.pop(sym))
        # 4. mark to market
        eq_dates.append(d)
        eq_vals.append(cash + sum(h["shares"] * close_asof(s, d) for s, h in holdings.items()))
        prev_date = d

    return dict(name=name, trades=trades, equity=pd.Series(eq_vals, index=pd.to_datetime(eq_dates)),
                forward=fwd_all, n_included=len(data))


if __name__ == "__main__":
    for nm in ("LARGECAPS", "MIDCAPS"):
        r = run(nm)
        eq = r["equity"]
        print(f"{nm}: {r['n_included']} stocks | {len(r['trades'])} trades | "
              f"{len(r['forward'])} signals | final equity {eq.iloc[-1]:,.0f}")
