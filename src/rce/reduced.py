"""Stored results without matrices.

The public copy of the stored results leaves out every covariance matrix and every raw return. The functions here give the
evaluation code what it needs from either version: from the matrices where they are present, otherwise from the per-period
losses, traces and log-determinants that replication/stored.py saved in their place.
"""
from __future__ import annotations

import numpy as np

from .evaluate import LOSSES


class SquareSummary:
    """Stands in for a (T, N, N) array of which only the traces and log-determinants are known."""

    def __init__(self, trace: np.ndarray, sign: np.ndarray, logdet: np.ndarray, n: int):
        self.tr, self.sign, self.ld, self.shape = np.asarray(trace), np.asarray(sign), np.asarray(logdet), (len(trace), n, n)

    def __len__(self) -> int:
        return self.shape[0]

    def __array_function__(self, func, types, args, kwargs):
        if func is np.trace and kwargs == {"axis1": 1, "axis2": 2}:
            return self.tr
        if func is np.linalg.slogdet:
            return self.sign, self.ld
        return NotImplemented


class NetSummary:
    """Stands in for a series of daily portfolio returns that is not published.

    It knows the standard deviation of the series and, for the squared returns of this portfolio minus those of another one, the
    result of hac_tstat with 21 lags. That is all the evaluation code asks for: `.std()` and `hac_tstat(a ** 2 - b ** 2, 21)`."""

    def __init__(self, name: str, sd: float, versus: dict[str, tuple[float, float, float]]):
        self.name, self.sd, self.versus = name, sd, versus

    def std(self) -> float:
        return self.sd

    def astype(self, dtype) -> "NetSummary":
        return self

    def __pow__(self, k: int) -> "_Square":
        assert k == 2
        return _Square(self)


class _Square:
    def __init__(self, net: NetSummary):
        self.net = net

    def __sub__(self, other: "_Square") -> "_Difference":
        return _Difference(self.net.versus[other.net.name])


class _Difference:
    def __init__(self, hac: tuple[float, float, float]):
        self.hac21 = hac


def summarize_portfolios(g: dict, lags: int = 21) -> dict:
    """Replace the daily gross and net returns of a set of portfolios by NetSummary; the turnover stays."""
    from .stats import hac_tstat
    return {m: {"net": NetSummary(m, v["net"].std(), {b: hac_tstat(v["net"] ** 2 - w["net"] ** 2, lags) for b, w in g.items() if b != m}),
                "turnover": v["turnover"]} for m, v in g.items()}


def g2_loss(res: dict, loss: str, model: str) -> np.ndarray:
    """Test G: loss of one model against the monthly proxies."""
    if "loss" in res:
        return res["loss"][loss][model]
    return np.array([LOSSES[loss](H, P) for H, P in zip(res["F"][model], res["targets"])])


def swap_loss(u: dict, other: dict, loss: str, model: str) -> np.ndarray:
    """ID-1: loss of a forecast of cell u against the next day's proxy of another cell with the same assets."""
    if "swap" in u:
        return u["swap"][other["name"]]["loss"][loss][model]
    return np.array([LOSSES[loss](H, X) for H, X in zip(u["F"][model], other["P"][u["origins"] + 1])])


def swap_level(u: dict, other: dict) -> tuple[np.ndarray, np.ndarray]:
    """ID-1: traces and log-determinants of another cell's proxies on the target days of cell u."""
    if "swap" in u:
        s = u["swap"][other["name"]]
        return s["trace"], s["logdet"]
    X = other["P"][u["origins"] + 1]
    return np.array([np.trace(x) for x in X]), np.array([np.linalg.slogdet(x)[1] for x in X])
