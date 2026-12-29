"""Descriptive (not pre-specified): how far are returns from Gaussian *within* the period over which a proxy is built?

For each sample, returns are divided by the root mean square of their own period (block or day) and asset, and the
excess kurtosis of the standardised returns is pooled over periods. The statistic depends on the number m of returns
in the period even for i.i.d. returns: it is -6/(m+2) for Gaussian returns, and the value for i.i.d. t returns with
five degrees of freedom is simulated here (column t5_reference). Numbers for different m must be compared with these
references, not with each other (pointed out by the independent review of 2026-12-24).
Also: one-minute returns standardised within 16-minute windows, which removes most of the intraday volatility pattern.
Uses only data already used in CF-1 and ID-1. Writes results/decomposition/within_period_tails.csv.

Usage: .venv/bin/python scripts/describe_within_period_tails.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rce.cn_intraday import MINUTES, kmin_returns, load_intraday  # noqa: E402
from rce.data import load_french  # noqa: E402


def excess_kurtosis(R: np.ndarray, m: int) -> tuple[float, float, float]:
    """(median over assets, min, max) of the pooled excess kurtosis of returns standardised within periods of m rows."""
    D = len(R) // m * m
    X = R[:D].reshape(-1, m, R.shape[1])
    ms = (X ** 2).mean(axis=1, keepdims=True)
    Z = X / np.sqrt(np.where(ms > 0, ms, np.nan))          # a period in which an asset never moved is left out for that asset
    k = np.nanmean(Z ** 4, axis=(0, 1)) - 3
    return float(np.median(k)), float(k.min()), float(k.max())


def t5_reference(m: int, periods: int = 200_000, seed: int = 7) -> float:
    """The same statistic for i.i.d. t(5) returns in periods of m (simulated, fixed seed)."""
    rng = np.random.default_rng(seed + m)
    X = rng.standard_t(5, size=(periods, m, 1))
    Z = X / np.sqrt((X ** 2).mean(axis=1, keepdims=True))
    return float((Z ** 4).mean() - 3)


def main() -> None:
    rows = []
    for name, m in (("ind5", 21), ("ind10", 21), ("ind12", 21), ("ind17", 63), ("me_bm25", 63), ("ind30", 63), ("ind49", 63)):
        df = load_french(name, confirm_ok=True).loc["1926-07-01":]
        df = df.drop(columns=df.columns[df.isna().any()])
        med, lo, hi = excess_kurtosis(df.to_numpy(), m)
        rows.append({"sample": f"US {name}, daily returns in {m}-day blocks", "kind": "daily", "N": df.shape[1], "m": m, "median": med, "min": lo, "max": hi})
    for a in ("P10", "P30", "K30"):
        r1 = load_intraday(a, intraday_ok=True)
        for k in (1, 5, 15):
            m = MINUTES // k
            med, lo, hi = excess_kurtosis(kmin_returns(r1, k).to_numpy(), m)
            rows.append({"sample": f"A-share {a}, {k}-minute returns in days", "kind": "intraday", "N": r1.shape[1], "m": m, "median": med, "min": lo, "max": hi})
        med, lo, hi = excess_kurtosis(kmin_returns(r1, 1).to_numpy(), 16)     # 240 = 15 windows of 16 minutes per day
        rows.append({"sample": f"A-share {a}, 1-minute returns in 16-minute windows", "kind": "intraday_local", "N": r1.shape[1], "m": 16, "median": med, "min": lo, "max": hi})
    out = pd.DataFrame(rows)
    out["gaussian_reference"] = -6 / (out["m"] + 2)
    out["t5_reference"] = out["m"].map({m: t5_reference(int(m)) for m in sorted(out["m"].unique())})
    (ROOT / "results" / "decomposition").mkdir(parents=True, exist_ok=True)
    out.to_csv(ROOT / "results" / "decomposition" / "within_period_tails.csv", index=False)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
