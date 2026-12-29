"""Download daily Ken French portfolio returns (first table of each file: value-weighted).

Output: data/raw/french/<name>.parquet, returns in decimal. Files contain the full history;
loaders in src/rce/data.py enforce the exploration window and the confirmation-data lock.
Prints metadata only (shape, dates, missing counts, column names).

Usage: .venv/bin/python scripts/download_french.py            # the two exploration files
       .venv/bin/python scripts/download_french.py --confirm  # the five files added for CF-1
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "french"
BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {
    "ind10_daily": "10_Industry_Portfolios_daily_CSV.zip",
    "ind12_daily": "12_Industry_Portfolios_daily_CSV.zip",
}
CONFIRM_FILES = {
    "ind5_daily": "5_Industry_Portfolios_daily_CSV.zip",
    "ind17_daily": "17_Industry_Portfolios_daily_CSV.zip",
    "ind30_daily": "30_Industry_Portfolios_daily_CSV.zip",
    "ind49_daily": "49_Industry_Portfolios_daily_CSV.zip",
    "me_bm25_daily": "25_Portfolios_5x5_Daily_CSV.zip",
}


def parse_first_table(text: str) -> pd.DataFrame:
    """Parse the first (value-weighted) table of a French daily CSV."""
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.split(",")[0].strip() == "" and "," in l)
    header = [h.strip() for h in lines[start].split(",")]
    rows = []
    for l in lines[start + 1:]:
        parts = [p.strip() for p in l.split(",")]
        if len(parts) < 2 or not parts[0].isdigit() or len(parts[0]) != 8:
            if rows:
                break
            continue
        rows.append(parts)
    df = pd.DataFrame(rows, columns=["date"] + header[1:len(rows[0])])
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    df = df.set_index("date").astype(float)
    df = df.where(df > -99.0)  # -99.99 / -999 are missing codes
    return df / 100.0


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    import sys
    files = CONFIRM_FILES if "--confirm" in sys.argv else FILES
    for name, fn in files.items():
        r = requests.get(BASE + fn, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        z = zipfile.ZipFile(io.BytesIO(r.content))
        text = z.read(z.namelist()[0]).decode("latin-1")
        df = parse_first_table(text)
        df.to_parquet(OUT / f"{name}.parquet")
        miss = df.isna().sum()
        print(name, df.shape, df.index.min().date(), df.index.max().date(),
              "missing:", int(miss.sum()), "cols with missing:", miss[miss > 0].to_dict(), "cols:", list(df.columns))


if __name__ == "__main__":
    main()
