"""Loss functions against a realized proxy, and GMV portfolio evaluation.

Robust (Patton 2011; Laurent, Rombouts & Violante 2013): QLIKE, Frobenius^2.
Not robust (intrinsic distances; reported as descriptive only): LE^2, AIRM^2, BW^2.
All losses return NaN when undefined (non-PD forecast, or singular proxy for LE/AIRM).
"""
from __future__ import annotations

import numpy as np

from . import spd


def qlike(H: np.ndarray, P: np.ndarray) -> float:
    """(log det H + tr(H^-1 P)) / N. Needs H PD only."""
    sign, logdet = np.linalg.slogdet(spd.sym(H))
    if sign <= 0 or not np.isfinite(logdet) or not spd.is_spd(H):
        return np.nan
    return float((logdet + np.trace(np.linalg.solve(H, P))) / H.shape[0])


def frob2(H: np.ndarray, P: np.ndarray) -> float:
    return float(np.sum((H - P) ** 2))


def _safe(d):
    def f(H, P):
        try:
            if not (spd.is_spd(H) and spd.is_spd(P)):
                return np.nan
            return d(H, P) ** 2
        except (ValueError, np.linalg.LinAlgError):
            return np.nan
    return f


LOSSES = {
    "qlike": qlike,
    "frob2": frob2,
    "le2": _safe(spd.dist_le),
    "airm2": _safe(spd.dist_airm),
    "bw2": _safe(spd.dist_bw),
}
ROBUST = ("qlike", "frob2")
INTRINSIC = ("le2", "airm2", "bw2")


def loss_table(F: dict[str, np.ndarray], targets: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """out[loss][model] = array over origins."""
    return {ln: {m: np.array([lf(H, P) for H, P in zip(Fs, targets)]) for m, Fs in F.items()}
            for ln, lf in LOSSES.items()}


def gmv_weights(H: np.ndarray) -> np.ndarray:
    x = np.linalg.solve(H, np.ones(H.shape[0]))
    return x / x.sum()


def gmv_backtest(R_hold: list[np.ndarray], Hs: np.ndarray, cost_bps: float = 10.0) -> dict:
    """Buy-and-hold within each holding month; turnover against drifted previous weights.

    R_hold[k]: daily returns (n_k, N) of the month after origin k. Returns daily gross/net
    returns (concatenated) and per-rebalance turnover."""
    c = cost_bps / 1e4
    prev = None
    gross, net, to = [], [], []
    for Rh, H in zip(R_hold, Hs):
        w = gmv_weights(H)
        turn = float(np.abs(w - (0.0 if prev is None else prev)).sum())
        growth = np.cumprod(1.0 + Rh, axis=0)
        val = growth @ w
        pr = val / np.concatenate([[1.0], val[:-1]]) - 1.0
        nr = pr.copy()
        nr[0] -= c * turn
        gross.append(pr)
        net.append(nr)
        to.append(turn)
        prev = w * growth[-1] / val[-1]
    return {"gross": np.concatenate(gross), "net": np.concatenate(net), "turnover": np.array(to)}
