"""Data loading and monthly realized-covariance proxies.

Exploration window for the 10- and 12-industry files is 1963-07-01 .. 2006-12-31. Anything outside
it, and every other Ken French file, is confirmation data: readable only with `confirm_ok=True`
and only once the pre-registration notes/preregistration_cf1.md exists.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
EXPLORE_START = "1963-07-01"
EXPLORE_END = "2006-12-31"
CONFIRM_PREREG = ROOT / "notes" / "preregistration_cf1.md"
FRENCH_FILES = ("ind5", "ind10", "ind12", "ind17", "ind30", "ind49", "me_bm25")


def _check_confirm(confirm_ok: bool) -> None:
    if not confirm_ok:
        raise ValueError("confirmation data are locked: pass confirm_ok=True (pre-registered runs only)")
    if not CONFIRM_PREREG.exists():
        raise ValueError(f"confirmation data are locked until {CONFIRM_PREREG.name} exists")


def load_industry(n: int, start: str = EXPLORE_START, end: str = EXPLORE_END) -> pd.DataFrame:
    """Daily value-weighted Ken French industry returns (decimal), truncated to [start, end].
    Exploration files (10 and 12 industries) inside the exploration window only."""
    if n not in (10, 12):
        raise ValueError("only the 10- and 12-industry files have an exploration window; use load_french")
    if pd.Timestamp(end) > pd.Timestamp(EXPLORE_END) or pd.Timestamp(start) < pd.Timestamp(EXPLORE_START):
        raise ValueError("outside the exploration window 1963-07 .. 2006-12: use load_french(confirm_ok=True)")
    df = pd.read_parquet(RAW / "french" / f"ind{n}_daily.parquet")
    df = df.loc[start:end]
    if df.isna().any().any():
        raise ValueError("missing returns in the requested window")
    return df


def load_french(name: str, confirm_ok: bool = False, raw: Path | None = None) -> pd.DataFrame:
    """Full history of a Ken French daily file (decimal returns, missing values kept as NaN).
    Confirmation data: see the module docstring."""
    if name not in FRENCH_FILES:
        raise ValueError(name)
    _check_confirm(confirm_ok)
    return pd.read_parquet((raw or RAW / "french") / f"{name}_daily.parquet")


@dataclass
class MonthlyPanel:
    months: pd.PeriodIndex          # (M,)
    P: np.ndarray                   # (M, N, N) per-day realized second moment of month s
    n_days: np.ndarray              # (M,) trading days in month s
    day_month: np.ndarray           # (D,) month index of each daily row
    R: np.ndarray                   # (D, N) daily returns
    dates: pd.DatetimeIndex         # (D,)
    columns: list

    def days_of(self, s: int) -> np.ndarray:
        return np.flatnonzero(self.day_month == s)

    def last_day(self, s: int) -> int:
        """Daily row index of the last trading day of month s."""
        return int(self.days_of(s)[-1])


def realized_proxy(R: np.ndarray) -> np.ndarray:
    """Per-day realized second moment (1/n) sum_d r_d r_d' (no demeaning)."""
    return R.T @ R / R.shape[0]


def monthly_panel(rets: pd.DataFrame) -> MonthlyPanel:
    per = rets.index.to_period("M")
    months = pd.PeriodIndex(per.unique())
    code = months.get_indexer(per)
    R = rets.to_numpy()
    P = np.stack([realized_proxy(R[code == s]) for s in range(len(months))])
    n_days = np.bincount(code, minlength=len(months))
    return MonthlyPanel(months, P, n_days, code, R, rets.index, list(rets.columns))


def block_panel(rets: pd.DataFrame, m: int = 21, anchor: str = "end") -> MonthlyPanel:
    """Non-overlapping blocks of exactly m trading days. anchor="end": the grid ends at the last
    row (leading remainder dropped); anchor="start": it starts at the first row (trailing
    remainder dropped), so appending data never moves a block. `months` = last date of each block."""
    D = len(rets) // m * m
    rets = rets.iloc[len(rets) - D:] if anchor == "end" else rets.iloc[:D]
    code = np.repeat(np.arange(D // m), m)
    R = rets.to_numpy()
    P = np.stack([realized_proxy(R[code == s]) for s in range(D // m)])
    ends = rets.index[m - 1:: m]
    return MonthlyPanel(ends, P, np.full(D // m, m), code, R, rets.index, list(rets.columns))
