import pandas as pd
from pathlib import Path

BASE = Path(__file__).parent.parent
OHLC_COLS = ["open", "high", "low", "close"]
MIN_ROWS = 1500

UNIVERSES = [
    {
        "name": "NIFTY 100 (LARGECAPS)",
        "list_csv": BASE / "data" / "NIFTY100.csv",
        "data_dir": BASE / "data" / "LARGECAPS",
    },
    {
        "name": "NIFTY MIDCAP 150 (MIDCAPS)",
        "list_csv": BASE / "data" / "NIFTYMIDCAP150.csv",
        "data_dir": BASE / "data" / "MIDCAPS",
    },
]


def load_official_symbols(csv_path: Path) -> set[str]:
    df = pd.read_csv(csv_path)
    return set(df["Symbol"].str.strip().str.upper())


def check_csv(path: Path) -> dict:
    df = pd.read_csv(path, parse_dates=["date"])
    rows = len(df)
    date_min = df["date"].min()
    date_max = df["date"].max()
    present_cols = [c for c in OHLC_COLS if c in df.columns]
    missing_cols = [c for c in OHLC_COLS if c not in df.columns]
    null_counts = {c: int(df[c].isnull().sum()) for c in present_cols}
    total_nulls = sum(null_counts.values())
    has_missing_cols = len(missing_cols) > 0
    return {
        "rows": rows,
        "date_min": date_min,
        "date_max": date_max,
        "null_counts": null_counts,
        "total_nulls": total_nulls,
        "missing_cols": missing_cols,
        "flag_rows": rows < MIN_ROWS,
        "flag_nulls": total_nulls > 0,
        "flag_cols": has_missing_cols,
    }


def run_universe(config: dict) -> bool:
    name = config["name"]
    list_csv = config["list_csv"]
    data_dir = config["data_dir"]

    print("=" * 70)
    print(f"  {name}")
    print("=" * 70)

    official = load_official_symbols(list_csv)
    data_files = {p.stem.upper(): p for p in data_dir.glob("*.csv")}

    matched = official & data_files.keys()
    missing_from_data = official - data_files.keys()
    extra_in_data = data_files.keys() - official

    print(f"\n[Coverage]")
    print(f"  Official symbols : {len(official)}")
    print(f"  CSVs on disk     : {len(data_files)}")
    print(f"  Matched          : {len(matched)}")
    print(f"  Missing from data: {len(missing_from_data)}")
    print(f"  Extra CSVs       : {len(extra_in_data)}")

    if missing_from_data:
        print(f"\n  Missing: {', '.join(sorted(missing_from_data))}")
    if extra_in_data:
        print(f"\n  Extra  : {', '.join(sorted(extra_in_data))}")

    print(f"\n[Per-file checks on {len(matched)} matched CSVs]")

    flagged = []
    for sym in sorted(matched):
        result = check_csv(data_files[sym.upper()])
        issues = []
        if result["flag_cols"]:
            issues.append(f"missing cols: {result['missing_cols']}")
        if result["flag_rows"]:
            issues.append(f"only {result['rows']} rows (< {MIN_ROWS})")
        if result["flag_nulls"]:
            issues.append(f"nulls: {result['null_counts']}")
        if issues:
            flagged.append((sym, result, issues))

    if flagged:
        print(f"\n  FLAGGED ({len(flagged)} files):")
        for sym, result, issues in flagged:
            print(f"    {sym:<20} {result['date_min'].date()} – {result['date_max'].date()}  rows={result['rows']}")
            for iss in issues:
                print(f"      !! {iss}")
    else:
        print("  All matched files passed row count and null checks.")

    all_ok = (
        len(missing_from_data) == 0
        and len(extra_in_data) == 0
        and len(flagged) == 0
    )

    print(f"\n[Verdict] ", end="")
    if all_ok:
        print("PASS — data looks complete and clean.")
    else:
        parts = []
        if missing_from_data:
            parts.append(f"{len(missing_from_data)} symbols missing")
        if extra_in_data:
            parts.append(f"{len(extra_in_data)} unexpected CSVs")
        if flagged:
            parts.append(f"{len(flagged)} files flagged")
        print("ISSUES — " + ", ".join(parts) + ".")

    print()
    return all_ok


if __name__ == "__main__":
    results = [run_universe(u) for u in UNIVERSES]

    print("=" * 70)
    print("  FINAL VERDICT")
    print("=" * 70)
    if all(results):
        print("  Both universes: PASS. Safe to proceed to backtest.\n")
    else:
        failed = [UNIVERSES[i]["name"] for i, ok in enumerate(results) if not ok]
        print(f"  Fix issues in: {', '.join(failed)}\n")
