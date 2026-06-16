import pandas as pd
import yfinance as yf
from pathlib import Path

BASE = Path(__file__).parent.parent

SKIP = {"DUMMYVEDL1", "DUMMYVEDL2", "DUMMYVEDL3", "DUMMYVEDL4"}

# NSE symbol → (yfinance ticker, save-as filename stem)
SPECIAL = {
    "LTM":       ("LTIM.NS",     "LTM"),
    "BAJAJ-AUTO":("BAJAJ-AUTO.NS","BAJAJ-AUTO"),
    "M&M":       ("M&M.NS",      "M&M"),
    "GVT&D":     ("GVT&D.NS",    "GVT&D"),
    "GROWW":     ("GROWW.NS",    "GROWW"),
    "LENSKART":  ("LENSKART.NS", "LENSKART"),
    "TMCV":      ("TMCV.NS",     "TMCV"),
    "TMPV":      ("TMPV.NS",     "TMPV"),
}

UNIVERSES = [
    {"name": "LARGECAPS", "list_csv": BASE / "data" / "NIFTY100.csv",        "folder": BASE / "data" / "LARGECAPS", "official_count": 104},
    {"name": "MIDCAPS",   "list_csv": BASE / "data" / "NIFTYMIDCAP150.csv",  "folder": BASE / "data" / "MIDCAPS",   "official_count": 150},
]

START, END = "2015-01-01", "2024-12-31"


def download(symbol: str, folder: Path) -> tuple[bool, str]:
    if symbol in SPECIAL:
        ticker_str, save_stem = SPECIAL[symbol]
    else:
        ticker_str = symbol + ".NS"
        save_stem = symbol

    try:
        raw = yf.download(ticker_str, start=START, end=END, auto_adjust=True, progress=False)
        if raw.empty:
            return False, f"no data returned"

        # flatten MultiIndex columns if present
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)

        df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.index.name = "date"
        df.columns = ["open", "high", "low", "close", "volume"]
        df = df.reset_index()
        df["date"] = pd.to_datetime(df["date"]).dt.date

        out = folder / f"{save_stem}.csv"
        df.to_csv(out, index=False)
        return True, f"{len(df)} rows  {df['date'].min()} – {df['date'].max()}"

    except Exception as e:
        return False, str(e)


results = []

for u in UNIVERSES:
    name = u["name"]
    official = set(pd.read_csv(u["list_csv"])["Symbol"].str.strip().str.upper())
    folder = u["folder"]
    on_disk_before = {p.stem.upper() for p in folder.glob("*.csv")}
    missing = official - on_disk_before - SKIP

    print(f"\n{'='*60}")
    print(f"  {name}  —  {len(missing)} symbol(s) to download")
    print(f"{'='*60}")

    failed = []
    for sym in sorted(missing):
        ok, msg = download(sym, folder)
        status = "OK " if ok else "FAIL"
        print(f"  [{status}]  {sym:<20}  {msg}")
        if not ok:
            failed.append((sym, msg))

    on_disk_after = {p.stem.upper() for p in folder.glob("*.csv")}
    still_missing = official - on_disk_after - SKIP
    skipped_dummy = len(official & SKIP)

    results.append({
        "Universe":         name,
        "Official Count":   u["official_count"],
        "Skipped (Dummy)":  skipped_dummy,
        "CSVs on Disk":     len(on_disk_after),
        "Missing":          len(still_missing),
    })

    if failed:
        print(f"\n  {len(failed)} download(s) failed:")
        for sym, err in failed:
            print(f"    {sym}: {err}")

# final table
print("\n")
print(f"{'Universe':<12} {'Official Count':>15} {'Skipped (Dummy)':>16} {'CSVs on Disk':>13} {'Missing':>8}")
print("-" * 68)
for r in results:
    print(f"{r['Universe']:<12} {r['Official Count']:>15} {r['Skipped (Dummy)']:>16} {r['CSVs on Disk']:>13} {r['Missing']:>8}")
print()
