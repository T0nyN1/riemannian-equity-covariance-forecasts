"""Calibrated geometric smoothing (theory/method.md).

Scale-shape split: P = g(P) * U(P), g = det(P)^(1/N), det U = 1. Under the affine-invariant
metric, d_AI^2(A, B) = N (log g_A - log g_B)^2 + d_AI^2(U_A, U_B), so geodesic smoothing treats
the two parts separately: the shape is smoothed on {det = 1}, the level is a geometric mean of
g(P_s) -- which is biased low for noisy proxies. Here the shape is kept and the level is set by
a rule that is linear in the proxies:

    q_s = tr(V_{s-1}^{-1} P_s) / N          realized variance of month s in the metric V_{s-1}
    level_t = EWMA_beta(q)_t                 QLIKE-optimal scalar for the shape forecast
    H_t = level_t * V_t

V_t is the unit-determinant state after observing P_0..P_t. Everything is causal.
"""
from __future__ import annotations

import numpy as np

from . import spd
from .models import ALPHAS, INIT, _path_qlike, smooth_path


def unit_det(X: np.ndarray) -> np.ndarray:
    return X / np.exp(np.linalg.slogdet(X)[1] / X.shape[0])


def calibrate_path(F: np.ndarray, P: np.ndarray, beta: float) -> np.ndarray:
    """F[s]: PD state after observing P[0..s] (NaN before INIT-1). Returns level_s * F[s] with
    level_s = EWMA_beta of q_k = tr(F[k-1]^{-1} P[k]) / N over k <= s. Scale-equivariant in F,
    so F need not be normalised. out[s] uses P[0..s] only."""
    M, N = P.shape[0], P.shape[1]
    out = np.full_like(P, np.nan)
    level = np.nan
    for s in range(INIT, M):
        q = np.trace(np.linalg.solve(F[s - 1], P[s])) / N
        level = q if np.isnan(level) else (1 - beta) * level + beta * q
        out[s] = level * F[s]
    return out


def normalised_path(P: np.ndarray, alpha: float, norm: str) -> np.ndarray:
    """Arithmetic exponential smoothing of normalised proxies: norm="trace" (tr = N) or "det"
    (det = 1). Shape-only states for the ablation between level-weighted, unit-trace and
    unit-determinant shapes; pass the result to `calibrate_path`."""
    N = P.shape[1]
    Z = np.stack([X * (N / np.trace(X)) if norm == "trace" else unit_det(X) for X in P])
    return smooth_path(Z, alpha, "E")


class Calibrated:
    """Level-calibrated smoothing of kind E / LE / AI / BW; (alpha, beta) chosen by past one-step
    QLIKE over the trailing `win` periods."""

    def __init__(self, P: np.ndarray, kind: str, win: int, alphas=ALPHAS, betas=ALPHAS, base_paths=None):
        self.win = win
        base = base_paths if base_paths is not None else {a: smooth_path(P, a, kind) for a in alphas}
        self.paths = {(a, b): calibrate_path(base[a], P, b) for a in alphas for b in betas}
        self.q = {k: _path_qlike_from(v, P) for k, v in self.paths.items()}

    def select(self, t: int) -> tuple[float, float]:
        sc = {k: np.mean(v[t - self.win: t]) for k, v in self.q.items()}
        return min(sc, key=sc.get)

    def forecast(self, t: int) -> np.ndarray:
        return self.paths[self.select(t)][t]


def _path_qlike_from(F: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Like models._path_qlike but tolerant of the extra NaN at INIT-1."""
    from .evaluate import qlike
    q = np.full(P.shape[0], np.nan)
    for s in range(INIT, P.shape[0] - 1):
        q[s] = qlike(F[s], P[s + 1])
    return q
