"""A-share 1-minute returns for the intraday-proxy experiment ID-1
(notes/preregistration_id1_intraday.md).

Source files (read-only): one parquet per stock, 241 bars per traded day (09:30, 09:31..11:30,
13:01..15:00), no rows on suspended days. A day gives 240 one-minute returns, from the close of
the 09:30 bar to the 15:00 close; the lunch break sits inside the 11:30 -> 13:01 interval.
Overnight returns are not used.

Asset sets, all formed on FORMATION from daily data only and kept fixed:
  P10  the ten CN-1 sectors, equal-weighted
  P30  each sector split into three groups by 63-day median turnover, equal-weighted
  K30  thirty individual stocks (price >= MIN_PRICE on FORMATION, complete 1-minute history,
       never fewer than MIN_NONZERO non-zero one-minute returns in a day), largest turnover first
Reading prices needs `intraday_ok=True` and an existing pre-registration.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .cn_data import CN_SRC, PROC, ROOT, load_cn_panel
from .cn_universe import SECTORS, build_universe, load_sectors

MIN_SRC = CN_SRC.parent / "1min"
PREREG = ROOT / "notes" / "preregistration_id1_intraday.md"
BARS, MINUTES = 241, 240
FIRST_DAY, LAST_DAY, FORMATION = "2025-01-02", "2026-07-22", "2024-12-31"
N_DAYS = 375
SETS = ("P10", "P30", "K30")
MIN_PRICE, MIN_NONZERO, N_STOCKS = 20.0, 60, 30


def _check(intraday_ok: bool) -> None:
    if not (intraday_ok and PREREG.exists()):
        raise ValueError(f"1-minute prices are locked: pass intraday_ok=True, and {PREREG.name} must exist")


# ---------------------------------------------------------------------------
# pure helpers (tested on fake arrays)
# ---------------------------------------------------------------------------
def closes_to_returns(close: np.ndarray, date: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """close, date: flat arrays of a stock's bars sorted by time, BARS per traded day.
    Returns (dates of the valid days, simple one-minute returns (days, MINUTES))."""
    if len(close) % BARS:
        raise ValueError("bar count is not a multiple of 241")
    c, d = close.reshape(-1, BARS), date.reshape(-1, BARS)
    if not (d == d[:, :1]).all():
        raise ValueError("a day does not have exactly 241 bars")
    ok = np.isfinite(c).all(axis=1) & (c > 0).all(axis=1)
    c = c[ok]
    return d[ok, 0], c[:, 1:] / c[:, :-1] - 1.0


def kmin_returns(r1: pd.DataFrame, k: int) -> pd.DataFrame:
    """k-minute log returns in percent from one-minute simple returns (rows = days x 240, in order).
    The index repeats each day's date, so data.block_panel(..., m=240 // k) makes one block per day."""
    if MINUTES % k or len(r1) % MINUTES:
        raise ValueError("k must divide 240 and rows must be whole days")
    x = np.log1p(r1.to_numpy()).reshape(-1, MINUTES // k, k, r1.shape[1]).sum(axis=2)
    days = r1.index[::MINUTES]
    return pd.DataFrame(100.0 * x.reshape(-1, r1.shape[1]), index=np.repeat(days, MINUTES // k), columns=r1.columns)


def day_proxy(R: np.ndarray) -> np.ndarray:
    """Sum of outer products of a day's returns (no demeaning)."""
    return R.T @ R


def thinned_proxies(R: np.ndarray, q: int) -> np.ndarray:
    """q proxies from every q-th return (offsets 0..q-1), each scaled by q. Their mean equals
    day_proxy(R) exactly; each has 1/q of the observations."""
    if R.shape[0] % q:
        raise ValueError("q must divide the number of returns")
    return np.stack([q * day_proxy(R[j::q]) for j in range(q)])


def split_groups(codes: np.ndarray, sectors: np.ndarray, liq: np.ndarray) -> dict[str, dict[str, list[str]]]:
    """P10 and P30 membership from candidate codes, their sector and their liquidity."""
    p10, p30 = {}, {}
    for s in SECTORS:
        idx = np.flatnonzero(sectors == s)
        idx = idx[np.argsort(liq[idx], kind="stable")]
        if len(idx) < 3:
            raise ValueError(f"sector {s} has fewer than 3 members")
        p10[s] = sorted(codes[idx].tolist())
        for j, part in enumerate(np.array_split(idx, 3)):
            p30[f"{s}_L{j + 1}"] = sorted(codes[part].tolist())
    return {"P10": p10, "P30": p30}


# ---------------------------------------------------------------------------
# reading the source files
# ---------------------------------------------------------------------------
def _read_stock(code: str, day_index: dict[str, int]) -> np.ndarray | None:
    """(N_DAYS, MINUTES) simple returns, NaN rows on days without data. None if the file is unusable."""
    path = MIN_SRC / f"{code}.parquet"
    if not path.exists():
        return None
    t = pq.read_table(path, columns=["date", "time", "close"]).to_pandas().sort_values("time", kind="stable")
    days, r = closes_to_returns(t["close"].to_numpy(dtype=float), t["date"].to_numpy(dtype=str))
    out = np.full((len(day_index), MINUTES), np.nan)
    rows = np.array([day_index.get(d, -1) for d in days])
    out[rows[rows >= 0]] = r[rows >= 0]
    return out


def _formation_close(code: str) -> float:
    t = pd.read_parquet(CN_SRC / f"{code}.parquet", columns=["date", "close"])
    d = pd.to_datetime(t["date"].astype(str))
    v = t.loc[d == pd.Timestamp(FORMATION), "close"]
    return float(v.iloc[0]) if len(v) else np.nan


def build_intraday(intraday_ok: bool = False, workers: int = 8) -> dict:
    """Builds and caches one-minute simple returns of the three asset sets. Returns the metadata."""
    _check(intraday_ok)
    U = build_universe(load_cn_panel("1996-01-01", "2026-12-31", holdout_ok=True))
    f = int(U.dates.searchsorted(pd.Timestamp("2025-01-01")) - 1)
    if str(U.dates[f].date()) != FORMATION:
        raise ValueError("unexpected formation day")
    days = U.dates[(U.dates >= FIRST_DAY) & (U.dates <= LAST_DAY)]
    if len(days) != N_DAYS:
        raise ValueError(f"expected {N_DAYS} trading days, found {len(days)}")
    day_index = {d.strftime("%Y%m%d"): i for i, d in enumerate(days)}
    have = {p.stem for p in MIN_SRC.glob("*.parquet")}
    cand = np.array([i for i in np.flatnonzero(U.elig[f]) if U.codes[i] in have])
    codes, liq = U.codes[cand], U.liq[f, cand]
    groups = split_groups(codes, load_sectors(U.codes)[cand], liq)
    where = {name: {c: j for j, mem in enumerate(g.values()) for c in mem} for name, g in groups.items()}
    acc = {name: [np.zeros((N_DAYS, MINUTES, len(g))), np.zeros((N_DAYS, len(g)))] for name, g in groups.items()}
    complete = np.zeros(len(codes), dtype=bool)
    min_nonzero = np.zeros(len(codes), dtype=int)
    with ThreadPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(lambda c: _read_stock(c, day_index), codes)):
            present = np.isfinite(r[:, 0])
            complete[i] = present.all()
            min_nonzero[i] = int((r[present] != 0).sum(axis=1).min()) if present.any() else 0
            for name in groups:
                j = where[name].get(codes[i])
                if j is None:          # no sector label (delisted since): in no portfolio, as in CN-1
                    continue
                acc[name][0][present, :, j] += r[present]
                acc[name][1][present, j] += 1
    index = np.repeat(days, MINUTES)
    meta = {"days": N_DAYS, "first": FIRST_DAY, "last": LAST_DAY, "formation": FORMATION, "candidates": int(len(codes)),
            "unlabeled": int(sum(c not in where["P10"] for c in codes))}
    for name, g in groups.items():
        s, n = acc[name]
        if (n == 0).any():
            raise ValueError(f"{name}: a portfolio has no member with data on some day")
        df = pd.DataFrame((s / n[:, None, :]).reshape(-1, len(g)), index=index, columns=list(g))
        df.to_parquet(PROC / f"cn_intraday_{name}_1min.parquet")
        meta[name] = {"members": {k: len(v) for k, v in g.items()}, "min_members_per_day": n.min(axis=0).astype(int).tolist(),
                      "missing": int(df.isna().sum().sum())}
    # K30
    order = np.argsort(-liq, kind="stable")
    chosen, skipped = [], {"price": 0, "incomplete": 0, "locked": 0}
    for i in order:
        if len(chosen) == N_STOCKS:
            break
        if not complete[i]:
            skipped["incomplete"] += 1
        elif min_nonzero[i] < MIN_NONZERO:
            skipped["locked"] += 1
        elif not _formation_close(codes[i]) >= MIN_PRICE:
            skipped["price"] += 1
        else:
            chosen.append(codes[i])
    if len(chosen) < N_STOCKS:
        raise ValueError("fewer than 30 stocks satisfy the K30 rule")
    R = np.stack([_read_stock(c, day_index) for c in chosen], axis=2)
    df = pd.DataFrame(R.reshape(-1, N_STOCKS), index=index, columns=chosen)
    df.to_parquet(PROC / "cn_intraday_K30_1min.parquet")
    meta["K30"] = {"codes": chosen, "skipped_before_30": skipped, "missing": int(df.isna().sum().sum())}
    (PROC / "cn_intraday_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return meta


def load_intraday(name: str, intraday_ok: bool = False, src: Path | None = None) -> pd.DataFrame:
    """One-minute simple returns of an asset set (rows = days x 240)."""
    if name not in SETS:
        raise ValueError(name)
    _check(intraday_ok)
    return pd.read_parquet((src or PROC) / f"cn_intraday_{name}_1min.parquet")
