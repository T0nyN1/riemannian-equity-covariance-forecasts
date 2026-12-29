"""Simple inference helpers."""
from __future__ import annotations

import numpy as np


def hac_tstat(d: np.ndarray, lags: int = 21) -> tuple[float, float, float]:
    """Mean of a loss-difference series and its Newey-West (Bartlett kernel) t-statistic.

    Diebold-Mariano style test of equal expected loss. Returns (mean, se, t)."""
    if hasattr(d, "hac21"):         # stored result of a series that is not published, see reduced.py
        assert lags == 21
        return d.hac21
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    T = len(d)
    mu = d.mean()
    e = d - mu
    lrv = e @ e / T
    for l in range(1, min(lags, T - 1) + 1):
        w = 1.0 - l / (lags + 1.0)
        lrv += 2.0 * w * (e[l:] @ e[:-l]) / T
    se = np.sqrt(max(lrv, 0.0) / T)
    return float(mu), float(se), float(mu / se) if se > 0 else float("nan")
