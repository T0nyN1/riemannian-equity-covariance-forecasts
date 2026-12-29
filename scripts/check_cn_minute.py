"""Compare the A-share 1-minute files with the daily files (data validation only, no forecasts).

The origin of the 1-minute files is not documented. The daily files were traced to Tushare Pro, so agreement with them is the only outside check available here.
Per stock-day: the 241 bars are aggregated (first open, last close, max high, min low, summed
volume and amount; minute volume is in lots of 100 shares) and compared with the daily row. Days without bars or without trading are
counted, not compared. All stocks are used, so there is no sampling choice.

Usage: .venv/bin/python scripts/check_cn_minute.py
Writes results/cn_minute_check/summary.json
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(os.environ.get("RCE_CN_SOURCE", Path(__file__).resolve().parents[1] / "data" / "raw" / "cn_a_share"))
OUT = Path(__file__).resolve().parents[1] / "results" / "cn_minute_check"
FIRST, LAST = "2025-01-02", "2026-07-22"


def one_stock(path: str) -> pd.DataFrame | None:
    p = Path(path)
    dfile = SRC / "daily" / p.name
    if not dfile.exists():
        return None
    m = pd.read_parquet(p, columns=["date", "time", "open", "high", "low", "close", "volume", "amount"])
    m = m.sort_values("time")
    g = m.groupby("date")
    a = pd.DataFrame({"open": g["open"].first(), "close": g["close"].last(), "high": g["high"].max(),
                      "low": g["low"].min(), "volume": 100 * g["volume"].sum(), "amount": g["amount"].sum(),
                      "bars": g.size(), "last_bar_volume": g["volume"].last()})
    a.index = pd.to_datetime(a.index.astype(str))
    d = pd.read_parquet(dfile, columns=["date", "open", "high", "low", "close", "volume", "amount", "tradestatus"])
    d.index = pd.to_datetime(d.pop("date").astype(str))
    d = d.loc[FIRST:LAST]
    j = a.join(d, how="outer", lsuffix="_m", rsuffix="_d")
    j["code"] = p.stem
    return j


def main() -> None:
    files = sorted(str(f) for f in (SRC / "1min").glob("*.parquet"))
    with ProcessPoolExecutor(8) as ex:
        parts = list(ex.map(one_stock, files, chunksize=40))
    j = pd.concat([x for x in parts if x is not None])
    traded_d = (j["tradestatus"] == 1) & (j["volume_d"] > 0)
    traded_m = j["volume_m"] > 0
    both = j[traded_d & traded_m]
    out = {
        "minute_files": len(files),
        "minute_files_without_daily_file": sum(x is None for x in parts),
        "stock_days_traded_in_both": int(len(both)),
        "stock_days_traded_daily_only": int((traded_d & ~traded_m).sum()),
        "stock_days_traded_minute_only": int((traded_m & ~traded_d).sum()),
        "share_with_241_bars": float((both["bars"] == 241).mean()),
    }
    for f in ("volume", "amount"):
        r = (both[f + "_m"] / both[f + "_d"] - 1).abs()
        out[f] = {"share_within_0.1pct": float((r <= 1e-3).mean()), "share_within_1pct": float((r <= 1e-2).mean()),
                  "median": float(r.median()), "p99": float(r.quantile(0.99))}
    for f in ("open", "close", "high", "low"):
        diff = (both[f + "_m"] - both[f + "_d"]).abs()
        r = diff / both[f + "_d"]
        out[f] = {"share_equal_to_the_cent": float((diff < 0.005).mean()), "share_within_0.1pct": float((r <= 1e-3).mean()),
                  "median": float(r.median()), "p99": float(r.quantile(0.99)), "max": float(r.max())}
    hl = ((both["high_m"] - both["high_d"]).abs() >= 0.005) | ((both["low_m"] - both["low_d"]).abs() >= 0.005)
    out["share_high_or_low_differs"] = float(hl.mean())
    differs = (both["close_m"] - both["close_d"]).abs() >= 0.005
    by_day = pd.DataFrame({"close": differs, "volume": (both["volume_m"] / both["volume_d"] - 1).abs() > 1e-3,
                           "amount": (both["amount_m"] / both["amount_d"] - 1).abs() > 1e-3}).groupby(level=0)
    days = by_day.sum()
    days["stocks"] = by_day.size()
    out["close_differs_stock_days"] = int(differs.sum())
    out["days_with_a_close_difference"] = {str(k.date()): int(v) for k, v in days["close"][days["close"] > 0].items()}
    out["days_with_over_5pct_of_stocks_off_in_amount"] = {
        str(k.date()): [int(r["amount"]), int(r["stocks"])] for k, r in days[days["amount"] > 0.05 * days["stocks"]].iterrows()}
    no_close_bar = both[both["last_bar_volume"] == 0]
    sh = no_close_bar["code"].str.startswith("sh.")
    out["traded_shanghai_stocks_without_volume_in_the_1500_bar"] = {
        "2026-01-05": int((sh & (no_close_bar.index == "2026-01-05")).sum()),
        "largest_count_on_any_other_day": int(no_close_bar[sh & (no_close_bar.index != "2026-01-05")].groupby(level=0).size().max())}
    out["traded_shanghai_stocks_on_2026-01-05"] = int((both.loc["2026-01-05", "code"].str.startswith("sh.")).sum())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
