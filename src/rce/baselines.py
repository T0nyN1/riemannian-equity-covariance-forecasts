"""Strong baselines added for the confirmatory test CF-1 (notes/preregistration_cf1.md).

Same timing rule as models.py: a forecast made at origin t targets P[t+1] and may use P[0..t]
and daily returns up to the last trading day of block t only.

  harDRD_log   HAR-DRD in the Oh & Patton form, adapted to block frequency: log-variance HAR per
               asset (plus a lognormal correction, which is ours) and a scalar HAR with correlation
               targeting. Lags are 1, 3 and 12 blocks (overlapping), as elsewhere in this project;
               the original uses daily realised measures with lags 1, 2-5, 6-20.
  harLog_bv    matrix-log HAR + Bauer & Vorkink (working paper, App. B.2): each asset's standard
               deviation is multiplied by median(realised sd) / median(fitted sd); correlations
               untouched. The medians are taken over the fitting window (causal; our choice)
  harLog_c     matrix-log HAR divided by the closed-form coefficient c(N, m)
  dccnl        DCC-NL on the trailing DCC_WIN daily returns, averaged over the next block
What was checked against the original papers: see the implementation appendix of the paper.
"""
from __future__ import annotations

import numpy as np

from . import models, spd
from .data import MonthlyPanel
from .dcc import dcc_nl_forecast
from .models import scalar_har

DCC_WIN = 1260


def _log_regs(v: np.ndarray, s: int) -> np.ndarray:
    """[1, log v_s, log mean(v over the medium lag), log mean(v over the long lag)] for one asset's
    variance series; lags from models.LAGS (3 and 12 periods by default)."""
    a, b = models.LAGS
    return np.array([1.0, np.log(v[s]), np.log(v[s - a + 1: s + 1].mean()), np.log(v[s - b + 1: s + 1].mean())])


def har_drd_log(P: np.ndarray, t: int, win: int) -> tuple[np.ndarray, bool]:
    """Returns (forecast, repaired). Uses P[t-win-lag_hist() .. t] only."""
    N = P.shape[1]
    v = np.stack([np.diag(X) for X in P[: t + 1]])
    S = range(t - win, t)
    vhat = np.empty(N)
    for i in range(N):
        X = np.stack([_log_regs(v[:, i], s) for s in S])
        y = np.log(v[t - win + 1: t + 1, i])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        e = y - X @ b
        vhat[i] = np.exp(_log_regs(v[:, i], t) @ b + 0.5 * e.var(ddof=X.shape[1]))
    sd = np.sqrt(v)
    Rm = P[: t + 1] / (sd[:, :, None] * sd[:, None, :])
    Rf, _, _ = scalar_har(Rm, t, win)
    repaired = not spd.is_spd(Rf)
    if repaired:
        Rf = spd.nearest_pd(Rf)
    d = np.sqrt(np.diag(Rf))
    Rf = Rf / np.outer(d, d)
    return spd.sym(Rf * np.outer(np.sqrt(vhat), np.sqrt(vhat))), repaired


def har_log_corrected(logP: np.ndarray, P: np.ndarray, t: int, win: int, c: float) -> dict[str, np.ndarray]:
    """Bias-corrected versions of the matrix-log HAR forecast. Uses P[t-win-lag_hist() .. t] only."""
    fl, fitted, _ = scalar_har(logP, t, win)
    H = spd.expm(fl)
    sd_fit = np.stack([np.sqrt(np.diag(spd.expm(F))) for F in fitted])           # targets t-win+1 .. t
    sd_act = np.stack([np.sqrt(np.diag(P[s + 1])) for s in range(t - win, t)])
    ratio = np.median(sd_act, axis=0) / np.median(sd_fit, axis=0)
    return {"harLog_bv": spd.sym(H * np.outer(ratio, ratio)), "harLog_c": H / c}


class DccNl:
    """Rolling DCC-NL forecasts; keeps optimiser warm starts between consecutive origins."""

    def __init__(self, panel: MonthlyPanel, horizon: int, window: int = DCC_WIN):
        self.p, self.h, self.w, self.state = panel, horizon, window, None
        self.params: list[tuple[float, float]] = []

    def forecast(self, t: int) -> np.ndarray:
        end = self.p.last_day(t)
        if end + 1 < self.w:
            raise ValueError("not enough daily history")
        H, self.state = dcc_nl_forecast(self.p.R[end - self.w + 1: end + 1], self.h, self.state)
        self.params.append((self.state["a"], self.state["b"]))
        return H
