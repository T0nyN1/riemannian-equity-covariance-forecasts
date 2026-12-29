"""Validate the price-limit ST proxy (earlier project, CN gate addendum 1) against
BaoStock isST labels, 2016-2019. Reads only label/limit columns; no returns are computed.
This is the one registered exception to the 2015+ holdout (labels only)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rce.cn_data import CN_BOARDS, CN_SRC, st_proxy  # noqa: E402

tp = fp = fn = tn = 0
for p in sorted(CN_SRC.glob("*.parquet")):
    if not p.stem.startswith(CN_BOARDS) or p.stem.startswith(("sz.300", "sz.301")):
        continue  # ChiNext ST limits differ after 2020; keep main board + SME
    t = pq.read_table(p, columns=["date", "pctChg", "close", "high", "low", "isST", "tradestatus"]).to_pandas()
    t = t[(t.date >= "2015-10-01") & (t.date <= "2019-12-31")].reset_index(drop=True)
    if t.empty:
        continue
    pr = st_proxy(t)
    m = (t.tradestatus.to_numpy() == 1) & (t.date.to_numpy() >= "2016-01-01")
    y = t.isST.to_numpy()[m] == 1
    yhat = pr[m]
    tp += int((y & yhat).sum()); fp += int((~y & yhat).sum())
    fn += int((y & ~yhat).sum()); tn += int((~y & ~yhat).sum())
print(f"stock-days {tp + fp + fn + tn}, ST share {(tp + fn) / (tp + fp + fn + tn):.3f}")
print(f"precision {tp / (tp + fp):.3f}, recall {tp / (tp + fn):.3f}")
