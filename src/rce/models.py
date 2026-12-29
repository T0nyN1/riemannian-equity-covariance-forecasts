"""One-month-ahead covariance forecasts on a sequence of monthly realized proxies.

Notation: P[s] is the per-day realized second moment of month s (s = 0..M-1). A forecast
made at origin t (end of month t) targets P[t+1] and may use P[0..t] and daily returns up to
the last trading day of month t only. Every function below obeys that rule; tests check it.

Ladder (see notes/preregistration_gate1.md):
  L0  harE_ew      element-wise HAR, raw (may be non-PD)
  L1  harE_ew_pd   L0 + nearest-PD repair (eigenvalue floor; can be near-singular)
      harE_ew_sh   L0 + shrink-to-mean repair (well-conditioned)
  L2  harE, harE_sh, harLog, harLog_bc, harChol, harDRD, ewmaE   PD parameterisations / Euclidean
  L3  harAI, ewmaLE, gesAI, gesBW                        intrinsic aggregation
harLog is both L2 (log coordinates) and L3 (Log-Euclidean geometry): they coincide.
"""
from __future__ import annotations

import numpy as np

from . import spd
from .data import MonthlyPanel
from .estimators import ewma_cov, lw_linear, lw_nonlinear, sample_cov

WIN = 120                 # rolling fitting window (target-regressor pairs)
HIST = WIN + 12           # months of history needed at the first origin
FIRST = HIST - 1          # first origin index
INIT = 12                 # months used to initialise smoothing recursions
LAGS = (3, 12)            # medium and long HAR lags in periods (the short lag is 1)


def set_lags(lags: tuple[int, int] = (3, 12)) -> None:
    """Change the HAR lags for every HAR variant (default 1/3/12 periods; ID-1 uses 1/5/22 days)."""
    global LAGS
    LAGS = (int(lags[0]), int(lags[1]))


def lag_hist() -> int:
    """Extra periods of history the longest HAR lag needs before the fitting window."""
    return LAGS[1] - 1
ALPHAS = (0.05, 0.1, 0.2, 0.3, 0.5)
RISKMETRICS_HALFLIFE = np.log(0.5) / np.log(0.94)  # lambda = 0.94 -> ~11.2 days


# ---------------------------------------------------------------------------
# HAR machinery in arbitrary coordinates
# ---------------------------------------------------------------------------
def _regressors(Y: np.ndarray, s: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return Y[s], Y[s - LAGS[0] + 1: s + 1].mean(axis=0), Y[s - LAGS[1] + 1: s + 1].mean(axis=0)


def scalar_har(Y: np.ndarray, t: int, win: int = WIN) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Covariance-targeted scalar HAR in coordinates Y (array of N x N matrices).

    Y[s+1] - Ybar = b1 (Y[s] - Ybar) + b3 (Y3[s] - Ybar) + b12 (Y12[s] - Ybar) + e,
    pooled OLS over the lower-triangular elements and pairs s = t-win .. t-1, with
    Ybar = mean(Y[t-win+1 .. t]). Uses Y[t-win-lag_hist() .. t] only (lags 3 and 12 by default).
    Returns (forecast at t, in-sample fitted values (win, N, N), coefficients).
    """
    N = Y.shape[1]
    il = np.tril_indices(N)
    Ybar = Y[t - win + 1: t + 1].mean(axis=0)
    S = range(t - win, t)
    regs = [_regressors(Y, s) for s in S]
    X = np.stack([np.stack([(r - Ybar)[il] for r in reg], axis=1) for reg in regs])  # (win, E, 3)
    y = np.stack([(Y[s + 1] - Ybar)[il] for s in S])                                   # (win, E)
    b, *_ = np.linalg.lstsq(X.reshape(-1, 3), y.reshape(-1), rcond=None)
    fitted = np.stack([Ybar + sum(bk * (rk - Ybar) for bk, rk in zip(b, reg)) for reg in regs])
    fc = Ybar + sum(bk * (rk - Ybar) for bk, rk in zip(b, _regressors(Y, t)))
    return fc, fitted, b


def elementwise_har(Y: np.ndarray, t: int, win: int = WIN) -> np.ndarray:
    """Unrestricted HAR per lower-triangular element (own intercept and 3 slopes); symmetric output."""
    N = Y.shape[1]
    il = np.tril_indices(N)
    S = range(t - win, t)
    regs = np.stack([np.stack([r[il] for r in _regressors(Y, s)], axis=1) for s in S])  # (win, E, 3)
    y = np.stack([Y[s + 1][il] for s in S])                                              # (win, E)
    E = y.shape[1]
    out = np.empty(E)
    xt = np.stack([r[il] for r in _regressors(Y, t)], axis=1)                             # (E, 3)
    for e in range(E):
        Xe = np.column_stack([np.ones(win), regs[:, e, :]])
        be, *_ = np.linalg.lstsq(Xe, y[:, e], rcond=None)
        out[e] = be[0] + xt[e] @ be[1:]
    H = np.zeros((N, N))
    H[il] = out
    return H + np.tril(H, -1).T


def _lower(Y: np.ndarray) -> np.ndarray:
    return np.tril(Y)


SHRINK_GRID = tuple(np.round(np.arange(0.0, 1.0001, 0.05), 2))
SHRINK_FLOOR = 0.1


def shrink_repair(F: np.ndarray, Ybar: np.ndarray) -> tuple[np.ndarray, float]:
    """Smallest w on SHRINK_GRID with lambda_min((1-w) F + w Ybar) >= SHRINK_FLOOR * lambda_min(Ybar).
    Ybar must be PD (a window mean of proxies). Returns (repaired forecast, w)."""
    floor = SHRINK_FLOOR * np.linalg.eigvalsh(spd.sym(Ybar))[0]
    for w in SHRINK_GRID:
        H = spd.sym((1 - w) * F + w * Ybar)
        if np.linalg.eigvalsh(H)[0] >= floor:
            return H, float(w)
    return spd.sym(Ybar), 1.0


# ---------------------------------------------------------------------------
# individual monthly models
# ---------------------------------------------------------------------------
class MonthlyModels:
    """Precomputes causal transforms and smoothing paths for one panel; `forecast(t)` returns
    a dict of forecasts made at origin t."""

    def __init__(self, panel: MonthlyPanel, alphas=ALPHAS, win: int = WIN):
        self.p = panel
        self.win = win
        P = panel.P
        self.P = P
        self.M, self.N = P.shape[0], P.shape[1]
        self.logP = np.stack([spd.logm(X) for X in P])
        self.cholP = np.stack([np.linalg.cholesky(spd.sym(X)) for X in P])
        self.alphas = alphas
        self.paths = {k: {a: smooth_path(P, a, k) for a in alphas} for k in ("E", "LE", "AI", "BW")}
        # one-step QLIKE of every smoothing path, used for causal alpha selection
        self.path_qlike = {k: {a: _path_qlike(self.paths[k][a], P) for a in alphas} for k in self.paths}
        self.flags: dict[str, int] = {}

    def _flag(self, name: str) -> None:
        self.flags[name] = self.flags.get(name, 0) + 1

    def _pd_or_repair(self, H: np.ndarray, name: str) -> np.ndarray:
        if spd.is_spd(H, tol=0.0):
            return spd.sym(H)
        self._flag(name)
        return spd.nearest_pd(H)

    def select_alpha(self, kind: str, t: int, win: int | None = None) -> float:
        win = self.win if win is None else win
        scores = {a: np.mean(self.path_qlike[kind][a][t - win: t]) for a in self.alphas}
        return min(scores, key=scores.get)

    def forecast(self, t: int) -> dict[str, np.ndarray]:
        P, out, W = self.P, {}, self.win
        Pbar = P[t - W + 1: t + 1].mean(axis=0)
        # L0 / L1
        raw = elementwise_har(P, t, W)
        out["harE_ew"] = raw
        if not spd.is_spd(raw):
            self._flag("harE_ew_nonpd")
        out["harE_ew_pd"] = spd.nearest_pd(raw) if not spd.is_spd(raw) else raw
        out["harE_ew_sh"], w = shrink_repair(raw, Pbar)
        if w > 0:
            self._flag("harE_ew_shrunk")
        # L2 Euclidean scalar HAR
        fc, _, _ = scalar_har(P, t, W)
        out["harE"] = self._pd_or_repair(fc, "harE_repaired")
        out["harE_sh"], w = shrink_repair(fc, Pbar)
        if w > 0:
            self._flag("harE_shrunk")
        # L2 = L3(LE): matrix-log HAR, and its scale-corrected version
        fl, fitted, _ = scalar_har(self.logP, t, W)
        out["harLog"] = spd.expm(fl)
        tr_fit = np.mean([np.trace(spd.expm(F)) for F in fitted])
        tr_tgt = np.mean([np.trace(P[s + 1]) for s in range(t - W, t)])
        out["harLog_bc"] = out["harLog"] * (tr_tgt / tr_fit)
        # L2 Cholesky HAR
        fch, _, _ = scalar_har(self.cholP, t, W)
        L = _lower(fch)
        out["harChol"] = spd.sym(L @ L.T)
        # L2 HAR-DRD
        out["harDRD"] = self._har_drd(t)
        # L3 AIRM tangent-space HAR
        out["harAI"] = self._har_ai(t)
        # smoothing (alpha chosen by past one-step QLIKE)
        for kind, name in (("E", "ewmaE"), ("LE", "ewmaLE"), ("AI", "gesAI"), ("BW", "gesBW")):
            a = self.select_alpha(kind, t)
            out[name] = self.paths[kind][a][t]
        return out

    def _har_drd(self, t: int) -> np.ndarray:
        P, WIN = self.P, self.win
        v = np.stack([np.diag(X) for X in P])                   # (M, N)
        S = range(t - WIN, t)
        vhat = np.empty(self.N)
        for i in range(self.N):
            Xi = np.array([[1.0, *(r for r in _regressors(v[:, i], s))] for s in S])
            yi = np.array([v[s + 1, i] for s in S])
            bi, *_ = np.linalg.lstsq(Xi, yi, rcond=None)
            xt = np.array([1.0, *_regressors(v[:, i], t)])
            floor = 0.1 * v[t - WIN + 1: t + 1, i].min()
            vhat[i] = max(float(xt @ bi), floor)
        sd = np.sqrt(v)
        Rm = P / (sd[:, :, None] * sd[:, None, :])
        Rf, _, _ = scalar_har(Rm, t, WIN)
        if not spd.is_spd(Rf):
            self._flag("harDRD_repaired")
            Rf = spd.nearest_pd(Rf)
            d = np.sqrt(np.diag(Rf))
            Rf = Rf / np.outer(d, d)
        return spd.sym(Rf * np.outer(np.sqrt(vhat), np.sqrt(vhat)))

    def _har_ai(self, t: int) -> np.ndarray:
        WIN = self.win
        lo = t - WIN - lag_hist()
        window = self.P[lo: t + 1]
        Mref = spd.mean_airm(list(window))
        Ms, Mi = spd.sqrtm(Mref), spd.invsqrtm(Mref)
        Y = np.stack([spd.logm(Mi @ X @ Mi) for X in window])
        fc, _, _ = scalar_har(Y, WIN + lag_hist(), WIN)
        return spd.sym(Ms @ spd.expm(fc) @ Ms)


def smooth_path(P: np.ndarray, alpha: float, kind: str) -> np.ndarray:
    """Causal exponential smoothing of P under a geometry. out[s] = state after observing
    P[0..s] (defined for s >= INIT-1, NaN before); it is the forecast for P[s+1]."""
    M = P.shape[0]
    out = np.full_like(P, np.nan)
    init = list(P[:INIT])
    if kind == "E":
        S = spd.mean_euclid(init)
        step = lambda S, X: (1 - alpha) * S + alpha * X
    elif kind == "LE":
        S = np.mean([spd.logm(X) for X in init], axis=0)
        out[INIT - 1] = spd.expm(S)
        for s in range(INIT, M):
            S = (1 - alpha) * S + alpha * spd.logm(P[s])
            out[s] = spd.expm(S)
        return out
    elif kind == "AI":
        S = spd.mean_airm(init)
        step = lambda S, X: spd.airm_geodesic(S, X, alpha)
    elif kind == "BW":
        S = spd.mean_bw(init)
        step = lambda S, X: spd.bw_geodesic(S, X, alpha)
    else:
        raise ValueError(kind)
    out[INIT - 1] = S
    for s in range(INIT, M):
        S = step(S, P[s])
        out[s] = S
    return out


def _path_qlike(F: np.ndarray, P: np.ndarray) -> np.ndarray:
    """q[s] = QLIKE(F[s], P[s+1]) (NaN where undefined)."""
    from .evaluate import qlike
    q = np.full(P.shape[0], np.nan)
    for s in range(INIT - 1, P.shape[0] - 1):
        q[s] = qlike(F[s], P[s + 1])
    return q


# ---------------------------------------------------------------------------
# daily-return baselines
# ---------------------------------------------------------------------------
DAILY = {
    "roll1260": (1260, sample_cov),
    "roll250": (250, sample_cov),
    "ewma_d": (1260, lambda X: ewma_cov(X, RISKMETRICS_HALFLIFE)),
    "lw1260": (1260, lw_linear),
    "nl1260": (1260, lw_nonlinear),
    "nl250": (250, lw_nonlinear),
}


def daily_forecasts(panel: MonthlyPanel, t: int, names=None) -> dict[str, np.ndarray]:
    end = panel.last_day(t)
    out = {}
    for name, (W, est) in DAILY.items():
        if names is not None and name not in names:
            continue
        if end + 1 < W:
            raise ValueError("not enough daily history")
        out[name] = spd.sym(est(panel.R[end - W + 1: end + 1]))
    return out


GEOMETRIC = ("ewmaLE", "gesAI", "gesBW", "harLog", "harAI")
EUCLIDEAN = ("roll1260", "roll250", "ewma_d", "lw1260", "nl1260", "nl250",
             "harE_ew_pd", "harE_ew_sh", "harE", "harE_sh", "harLog_bc", "harChol", "harDRD", "ewmaE")
TWINS = (("ewmaLE", "ewmaE"), ("gesAI", "ewmaE"), ("harLog", "harE"), ("harAI", "harE"))


def forecast_all(panel: MonthlyPanel, origins=None, win: int = WIN,
                 daily=None) -> tuple[list[int], dict[str, np.ndarray], dict]:
    """`win`: HAR / alpha-selection window; first admissible origin is win + lag_hist().
    `daily`: subset of DAILY names (None = all)."""
    mm = MonthlyModels(panel, win=win)
    if origins is None:
        origins = list(range(win + lag_hist(), mm.M - 1))
    store: dict[str, list] = {}
    for t in origins:
        f = {**daily_forecasts(panel, t, daily), **mm.forecast(t)}
        for k, v in f.items():
            store.setdefault(k, []).append(v)
    return origins, {k: np.stack(v) for k, v in store.items()}, mm.flags
