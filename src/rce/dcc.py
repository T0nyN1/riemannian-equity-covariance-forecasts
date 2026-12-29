"""DCC-NL (Engle, Ledoit & Wolf 2019) on a window of daily returns, and its average covariance
forecast over the next h trading days (multi-step scheme of De Nard, Ledoit & Wolf 2021).

Steps on a (T, N) window X (oldest row first; nothing outside X is used):
  1. GARCH(1,1) by Gaussian QML for each asset -> conditional variances, devolatilised returns s.
  2. Correlation target C: analytical nonlinear shrinkage of the covariance of s, rescaled to
     unit diagonal.
  3. DCC(1,1) with correlation targeting, Q[t+1] = (1-a-b) C + a s[t] s[t]' + b Q[t]; (a, b) by
     composite likelihood over contiguous pairs.
  4. k-step forecasts: variances revert geometrically to omega / (1 - alpha - beta); correlations
     revert to C at rate (a + b); the h daily covariance forecasts are averaged.
Checked against the working papers: zero-mean returns, plain DCC
(not cDCC), contiguous pairs, target rescaled to unit diagonal, forecast equations (3.6)-(3.9) of
De Nard et al. Deviations: analytical nonlinear shrinkage (Ledoit & Wolf 2020) instead of the
numerical QuEST inversion; Q[0] = C (not stated in the paper).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter

from .estimators import lw_nonlinear

P_MAX = 0.9995            # upper bound on persistence (alpha + beta) in both steps


def garch_filter(r2: np.ndarray, omega: float, alpha: float, beta: float, s0: float) -> np.ndarray:
    """sig2[0] = s0, sig2[t] = omega + alpha r2[t-1] + beta sig2[t-1]; returns T + 1 values
    (the last one is the one-step-ahead forecast)."""
    y, _ = lfilter([1.0], [1.0, -beta], omega + alpha * r2, zi=[beta * s0])
    return np.concatenate([[s0], y])


def _garch_unpack(th: np.ndarray, s0: float) -> tuple[float, float, float]:
    u, kappa, p = th
    return s0 * u, kappa * p, (1.0 - kappa) * p


def fit_garch(r: np.ndarray, x0: np.ndarray | None = None) -> tuple[float, float, float, np.ndarray]:
    """Zero-mean GARCH(1,1) QML. Returns (omega, alpha, beta, theta) with theta the optimiser's
    parameter vector (reusable as a warm start)."""
    r2 = r * r
    s0 = float(r2.mean())

    def nll(th):
        om, a, b = _garch_unpack(th, s0)
        sig2 = garch_filter(r2, om, a, b, s0)[:-1]
        return 0.5 * float(np.sum(np.log(sig2) + r2 / sig2))

    bounds = [(1e-6, 1.0), (1e-4, 0.9999), (1e-4, P_MAX)]
    starts = [np.array([0.03, 0.08, 0.97]), np.array([0.10, 0.15, 0.90])]
    if x0 is not None:
        starts.insert(0, np.asarray(x0, float))
    best = None
    for st in starts:
        res = minimize(nll, st, method="L-BFGS-B", bounds=bounds)
        if np.isfinite(res.fun) and (best is None or res.fun < best.fun - 1e-9):
            best = res
        if x0 is not None and best is not None and st is starts[0] and res.success:
            break                       # warm start converged: skip the cold starts
    th = best.x if best is not None else starts[-1]
    om, a, b = _garch_unpack(th, s0)
    return om, a, b, th


def _dcc_tracks(S: np.ndarray, C: np.ndarray, a: float, b: float, I: np.ndarray, J: np.ndarray) -> np.ndarray:
    """Q[t][I, J] for t = 0..T-1 with Q[0] = C (only the listed elements are filtered)."""
    c = C[I, J]
    x = (1.0 - a - b) * c + a * S[:, I] * S[:, J]
    y, _ = lfilter([1.0], [1.0, -b], x, axis=0, zi=(b * c)[None, :])
    return np.vstack([c[None, :], y[:-1]])


def fit_dcc(S: np.ndarray, C: np.ndarray, x0: np.ndarray | None = None) -> tuple[float, float, np.ndarray]:
    """Composite likelihood over contiguous pairs (i, i+1). Returns (a, b, theta)."""
    N = S.shape[1]
    d = np.arange(N)
    i, j = d[:-1], d[1:]
    si, sj = S[:, i], S[:, j]

    def nll(th):
        kappa, p = th
        a, b = kappa * p, (1.0 - kappa) * p
        qd = _dcc_tracks(S, C, a, b, d, d)
        qo = _dcc_tracks(S, C, a, b, i, j)
        rho = np.clip(qo / np.sqrt(qd[:, i] * qd[:, j]), -0.9999, 0.9999)
        om = 1.0 - rho * rho
        return 0.5 * float(np.sum(np.log(om) + (si * si + sj * sj - 2.0 * rho * si * sj) / om))

    bounds = [(1e-4, 0.9999), (1e-4, P_MAX)]
    starts = [np.array([0.05, 0.97]), np.array([0.20, 0.80])]
    if x0 is not None:
        starts.insert(0, np.asarray(x0, float))
    best = None
    for st in starts:
        res = minimize(nll, st, method="L-BFGS-B", bounds=bounds)
        if np.isfinite(res.fun) and (best is None or res.fun < best.fun - 1e-9):
            best = res
        if x0 is not None and best is not None and st is starts[0] and res.success:
            break
    th = best.x if best is not None else starts[-1]
    return float(th[0] * th[1]), float((1.0 - th[0]) * th[1]), th


def to_corr(A: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.diag(A))
    R = A / np.outer(d, d)
    return (R + R.T) / 2.0


def dcc_nl_forecast(X: np.ndarray, h: int, warm: dict | None = None) -> tuple[np.ndarray, dict]:
    """Average of the 1..h step-ahead covariance forecasts made after the last row of X.
    `warm`: state returned by the previous call (optimiser warm starts only; it never carries data).
    Returns (forecast, state)."""
    T, N = X.shape
    warm = warm or {}
    g0 = warm.get("garch")
    sig2_next, sbar, pers, S, gth = np.empty(N), np.empty(N), np.empty(N), np.empty((T, N)), []
    for k in range(N):
        om, a, b, th = fit_garch(X[:, k], None if g0 is None else g0[k])
        sig2 = garch_filter(X[:, k] ** 2, om, a, b, float(np.mean(X[:, k] ** 2)))
        S[:, k] = X[:, k] / np.sqrt(sig2[:-1])
        sig2_next[k], pers[k], sbar[k] = sig2[-1], a + b, om / (1.0 - a - b)
        gth.append(th)
    C = to_corr(lw_nonlinear(S))
    a, b, dth = fit_dcc(S, C, warm.get("dcc"))
    # Q[T] (the forecast for day T + 1) from the full recursion started at Q[0] = C
    w = b ** np.arange(T - 1, -1, -1)
    Q = (1.0 - a - b) * C * w.sum() + a * (S * w[:, None]).T @ S + b ** T * C
    R1 = to_corr(Q)
    H = np.zeros((N, N))
    for k in range(h):
        v = sbar + pers ** k * (sig2_next - sbar)
        Rk = C + (a + b) ** k * (R1 - C)
        sd = np.sqrt(v)
        H += Rk * np.outer(sd, sd)
    H /= h
    return (H + H.T) / 2.0, {"garch": gth, "dcc": dth, "a": a, "b": b}
