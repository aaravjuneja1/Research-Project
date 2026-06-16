"""Version 3 — heap-scheduled exits + matrix equity.

Third angle: (a) exits located via np.argmax over a boolean "Z>=0" window;
(b) open positions scheduled through two date-keyed heaps (open-fill vs
close-fill) instead of dict scans; (c) the equity curve's mark-to-market is a
shares-matrix * close-matrix product, with cash tracked incrementally.
Still assume something is wrong.
"""
import heapq
from math import floor
import numpy as np
import pandas as pd
import bt_config as C


def _stock_table(df, sym):
    z = C.zscore(df["close"])
    openp, closep, dates = df["open"].to_numpy(), df["close"].to_numpy(), df["date"].to_numpy()
    N = len(df)
    ok = (~np.isnan(z)) & (z >= C.Z_EXIT)          # boolean: Z>=0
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
        window = ok[E:]                            # first True at or after E
        if window.any():
            ge = E + int(np.argmax(window))
            exit_open = min(ge + 1, cap)
        else:
            exit_open = cap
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
    syms = list(data.keys())
    col = {s: j for j, s in enumerate(syms)}
    sdates = {s: df["date"].to_numpy() for s, df in data.items()}
    sclose = {s: df["close"].to_numpy() for s, df in data.items()}

    def close_asof(sym, d):
        i = np.searchsorted(sdates[sym], d, side="right") - 1
        return sclose[sym][i] if i >= 0 else 0.0

    by_date, fwd_all = {}, []
    for s, df in data.items():
        c, f = _stock_table(df, s)
        for cc in c:
            by_date.setdefault(cc["entry_date"], []).append(cc)
        fwd_all += f
    for d in by_date:
        by_date[d].sort(key=lambda x: x["signal_z"])

    cash = C.CAPITAL
    holdings = {}
    open_heap, close_heap, seq = [], [], 0
    taken = []
    cash_curve = np.empty(len(cal))
    prev = None

    def sell(sym):
        nonlocal cash
        p = holdings.pop(sym)
        proceeds = p["shares"] * p["exit_price"] * (1 - C.COST)
        cash += proceeds
        taken.append({**p, "stock": sym, "proceeds": proceeds})

    for k, d in enumerate(cal):
        while open_heap and open_heap[0][0] <= d:           # open-fill exits free slots first
            sell(heapq.heappop(open_heap)[2])
        if d in by_date:
            base = cash + (sum(h["shares"] * close_asof(s, prev) for s, h in holdings.items())
                           if prev is not None else 0.0)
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
                heap = open_heap if c["exit_kind"] == "OPEN" else close_heap
                heapq.heappush(heap, (c["exit_date"], seq, c["stock"]))
                seq += 1
        while close_heap and close_heap[0][0] <= d:          # close-fill exits after entries
            sell(heapq.heappop(close_heap)[2])
        cash_curve[k] = cash
        prev = d

    trades = [dict(stock=t["stock"], entry_date=t["entry_date"], entry_price=t["entry_price"],
                   shares=t["shares"], exit_date=t["exit_date"], exit_price=t["exit_price"],
                   exit_kind=t["exit_kind"], hold_days=t["hold_days"], signal_z=t["signal_z"],
                   cost_basis=t["cost_basis"], proceeds=t["proceeds"],
                   gross_pnl=t["shares"] * (t["exit_price"] - t["entry_price"]),
                   net_pnl=t["proceeds"] - t["cost_basis"], net_ret=t["proceeds"] / t["cost_basis"] - 1.0)
              for t in taken]

    # matrix mark-to-market
    shares_mat = np.zeros((len(cal), len(syms)))
    for t in trades:
        lo = np.searchsorted(cal, np.datetime64(t["entry_date"]), side="left")
        hi = np.searchsorted(cal, np.datetime64(t["exit_date"]), side="left")
        shares_mat[lo:hi, col[t["stock"]]] += t["shares"]
    close_mat = np.zeros((len(cal), len(syms)))
    for s in syms:
        idx = np.searchsorted(sdates[s], cal, side="right") - 1
        v = sclose[s][idx.clip(min=0)]
        v[idx < 0] = 0.0
        close_mat[:, col[s]] = v
    mtm = (shares_mat * close_mat).sum(axis=1)
    equity = pd.Series(cash_curve + mtm, index=pd.to_datetime(cal))

    return dict(name=name, trades=trades, equity=equity, forward=fwd_all, n_included=len(data))


if __name__ == "__main__":
    for nm in ("LARGECAPS", "MIDCAPS"):
        r = run(nm)
        print(f"{nm}: {r['n_included']} stocks | {len(r['trades'])} trades | "
              f"{len(r['forward'])} signals | final equity {r['equity'].iloc[-1]:,.0f}")
