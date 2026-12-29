"""China A-share daily panel (BaoStock-format files).

Moved from an earlier project
on 2026-11-18, unchanged except for the holdout guard. Exploration period ends 2014-12-31; 2015+ is the locked holdout.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
CN_EXPLORE_END = "2014-12-31"
HOLDOUT_PREREG = ROOT / "notes" / "preregistration_cn2_holdout.md"


def _check_window(end: str, holdout_ok: bool) -> None:
    """Rows after CN_EXPLORE_END are the holdout: readable only with an explicit flag and an
    existing holdout pre-registration."""
    if pd.Timestamp(end) <= pd.Timestamp(CN_EXPLORE_END):
        return
    if not (holdout_ok and HOLDOUT_PREREG.exists()):
        raise ValueError(f"A-share data after {CN_EXPLORE_END} is the locked holdout")

CN_SRC = Path(os.environ.get("RCE_CN_SOURCE", ROOT / "data" / "raw" / "cn_a_share")) / "daily"
CN_BOARDS = ("sh.600", "sh.601", "sh.603", "sh.605", "sz.000", "sz.001", "sz.002", "sz.003",
             "sz.300", "sz.301")
CN_COLS = ["date", "close", "high", "low", "factor", "amount", "pctChg", "isST", "tradestatus"]


@dataclass
class CNPanel:
    returns: pd.DataFrame   # dates x codes; back-adjusted simple return on traded days, NaN if suspended
    amount: pd.DataFrame    # dates x codes; turnover in CNY (0 when suspended)
    member: pd.DataFrame    # dates x codes; bool: tradable today = traded, not ST, not limit-locked
    st: pd.DataFrame        # dates x codes; bool ST flag
    limit: pd.DataFrame     # dates x codes; +1 limit-up close, -1 limit-down close, 0 otherwise
    calm: pd.DataFrame | None = None  # dates x codes; max |pctChg| over last 63 traded days <= 5.25
    listed: pd.DataFrame | None = None  # dates x codes; a row exists (traded or suspended)

    def returns_filled(self) -> pd.DataFrame:
        """Suspended days inside the listing period get return 0 (earlier project, CN gate addendum 3)."""
        return self.returns.where(~(self.listed & self.returns.isna()), 0.0)

    def tradable(self, min_frac: float = 0.90, window: int = 502, fallback_st: bool = False) -> pd.DataFrame:
        """Eligibility on day t using rows <= t only: traded on >= min_frac of the last `window`
        days, traded today, not ST (proxy) or calm (fallback), not limit-locked today."""
        traded = self.returns.notna()
        frac = traded.rolling(window, min_periods=window).mean().fillna(0.0) >= min_frac
        screen = self.calm if fallback_st else self.st
        return traded & ~screen & (self.limit == 0) & frac


def _limit_pct(code: str, date: pd.Series, st: pd.Series) -> np.ndarray:
    """Daily price-limit in percent (valid for 2002-2019 main board / ChiNext / SME)."""
    lim = np.full(len(date), 10.0)
    if code.startswith(("sz.300", "sz.301")):
        lim[(date >= "2020-08-24").to_numpy()] = 20.0
    lim[st.to_numpy() == 1] = 5.0
    if code.startswith(("sz.300", "sz.301")):
        lim[((date >= "2020-08-24") & (st == 1)).to_numpy()] = 20.0
    return lim


def st_proxy(t: pd.DataFrame, window: int = 63) -> np.ndarray:
    """Price-limit ST proxy (earlier project, CN gate addendum 1): over the last `window` traded days,
    max |pctChg| <= 5.25 and at least two closes locked near +-5%. Rows must be sorted by date."""
    traded = t["tradestatus"].to_numpy() == 1
    pc = t["pctChg"].to_numpy(dtype=float)
    at_hi = np.isclose(t["close"], t["high"]) & (pc >= 4.75)
    at_lo = np.isclose(t["close"], t["low"]) & (pc <= -4.75)
    s = pd.DataFrame({"abs": np.abs(pc), "hit": (at_hi | at_lo).astype(float)})[traded]
    mx = s["abs"].rolling(window, min_periods=window).max()
    nh = s["hit"].rolling(window, min_periods=window).sum()
    out = np.zeros(len(t), dtype=bool)
    out[np.flatnonzero(traded)] = ((mx <= 5.25) & (nh >= 2)).to_numpy()
    return out


def _calm(t: pd.DataFrame, window: int = 63) -> np.ndarray:
    """Fallback ST screen (earlier project, CN gate addendum 2, robustness only)."""
    traded = t["tradestatus"].to_numpy() == 1
    mx = pd.Series(np.abs(t["pctChg"].to_numpy(dtype=float)))[traded].rolling(window, min_periods=window).max()
    out = np.zeros(len(t), dtype=bool)
    out[np.flatnonzero(traded)] = (mx <= 5.25).to_numpy()
    return out


def _read_cn_stock(path: Path, start: str, end: str) -> pd.DataFrame | None:
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=CN_COLS).to_pandas()
    t = t[t["date"] <= end]  # rows after `end` are dropped before anything is computed
    if t.empty:
        return None
    t = t.sort_values("date").reset_index(drop=True)
    code = path.stem
    traded = t["tradestatus"].to_numpy() == 1
    adj = (t["close"] * t["factor"]).to_numpy()
    # return relative to the previous *traded* row (suspension days carry no return)
    prev = pd.Series(np.where(traded, adj, np.nan)).ffill().shift(1).to_numpy()
    ret = np.where(traded, adj / prev - 1.0, np.nan)
    st = (t["isST"].to_numpy() == 1) | st_proxy(t)
    keep = (t["date"] >= start).to_numpy()  # rows before `start` only warm up the ST proxy
    lim = _limit_pct(code, t["date"], pd.Series(st.astype(int)))
    pc = t["pctChg"].to_numpy()
    up = traded & (pc >= lim - 0.2) & np.isclose(t["close"], t["high"])
    dn = traded & (pc <= -(lim - 0.2)) & np.isclose(t["close"], t["low"])
    out = pd.DataFrame({
        "date": t["date"].to_numpy(), "code": code, "ret": ret,
        "amount": np.where(traded, t["amount"].to_numpy(), 0.0),
        "traded": traded, "st": st,
        "limit": up.astype(np.int8) - dn.astype(np.int8),
        "calm": _calm(t),
    })[keep]
    return out if len(out) else None


def build_cn_panel(start: str = "2002-01-01", end: str = "2014-12-31", save: bool = True,
                   src: Path = CN_SRC, holdout_ok: bool = False) -> CNPanel:
    """Exploration panel. Rows dated after `end` are never read into memory."""
    _check_window(end, holdout_ok)
    files = sorted(p for p in src.glob("*.parquet") if p.stem.startswith(CN_BOARDS))
    parts = [d for p in files if (d := _read_cn_stock(p, start, end)) is not None]
    long = pd.concat(parts, ignore_index=True)
    long["date"] = pd.to_datetime(long["date"])
    piv = lambda col: long.pivot(index="date", columns="code", values=col).sort_index()  # noqa: E731
    rets = piv("ret")
    amount = piv("amount").fillna(0.0)
    traded_raw = piv("traded")
    listed = traded_raw.notna()
    traded = traded_raw.fillna(False).astype(bool)
    st = piv("st").fillna(False).astype(bool)
    limit = piv("limit").fillna(0).astype(np.int8)
    calm = piv("calm").fillna(False).astype(bool)
    member = traded & ~st & (limit == 0)
    P = CNPanel(rets, amount, member, st, limit, calm, listed)
    if save:
        PROC.mkdir(parents=True, exist_ok=True)
        tag = f"{start[:4]}_{end[:4]}"
        rets.to_parquet(PROC / f"cn_returns_{tag}.parquet")
        amount.to_parquet(PROC / f"cn_amount_{tag}.parquet")
        member.to_parquet(PROC / f"cn_member_{tag}.parquet")
        st.to_parquet(PROC / f"cn_st_{tag}.parquet")
        limit.to_parquet(PROC / f"cn_limit_{tag}.parquet")
        calm.to_parquet(PROC / f"cn_calm_{tag}.parquet")
        listed.to_parquet(PROC / f"cn_listed_{tag}.parquet")
    return P


def load_cn_panel(start: str = "2002-01-01", end: str = "2014-12-31", holdout_ok: bool = False) -> CNPanel:
    _check_window(end, holdout_ok)
    tag = f"{start[:4]}_{end[:4]}"
    rd = lambda n: pd.read_parquet(PROC / f"cn_{n}_{tag}.parquet")  # noqa: E731
    return CNPanel(rd("returns"), rd("amount"), rd("member"), rd("st"), rd("limit"), rd("calm"), rd("listed"))
