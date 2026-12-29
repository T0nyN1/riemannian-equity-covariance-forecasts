"""Covariance estimators used as baselines.

Every estimator has the signature ``f(X) -> Sigma`` where ``X`` is a (T, N) array of
past returns (rows = days, oldest first) and ``Sigma`` is an (N, N) covariance
forecast. Estimators never see anything except ``X``; the rolling engine is
responsible for handing them only information available at the forecast date.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

Estimator = Callable[[np.ndarray], np.ndarray]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _demean(X: np.ndarray) -> np.ndarray:
    return X - X.mean(axis=0, keepdims=True)


def _sym_eigh(S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigen-decomposition with ascending eigenvalues of a symmetrised matrix."""
    lam, U = np.linalg.eigh((S + S.T) / 2.0)
    return lam, U


def _pav(y: np.ndarray) -> np.ndarray:
    """Pool-adjacent-violators: isotonic (non-decreasing) least-squares fit."""
    y = np.asarray(y, dtype=float)
    vals: list[float] = []
    wts: list[int] = []
    for v in y:
        vals.append(v)
        wts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            v_new = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            vals[-2:] = [v_new]
            wts[-2:] = [w]
    return np.repeat(vals, wts)


# ---------------------------------------------------------------------------
# simple estimators
# ---------------------------------------------------------------------------
def sample_cov(X: np.ndarray) -> np.ndarray:
    """Unbiased sample covariance (demeaned, divisor T-1)."""
    Xc = _demean(X)
    return Xc.T @ Xc / (X.shape[0] - 1)


def ewma_cov(X: np.ndarray, halflife: float = 63.0) -> np.ndarray:
    """Exponentially weighted covariance (RiskMetrics-style, demeaned)."""
    T = X.shape[0]
    w = 0.5 ** (np.arange(T)[::-1] / halflife)
    w = w / w.sum()
    mu = w @ X
    Xc = X - mu
    return (Xc * w[:, None]).T @ Xc / (1.0 - np.sum(w**2))


def lw_linear(X: np.ndarray) -> np.ndarray:
    """Ledoit & Wolf (2004) linear shrinkage towards a scaled identity."""
    T, N = X.shape
    Xc = _demean(X)
    n = T - 1  # effective sample size after demeaning
    S = Xc.T @ Xc / n
    m = np.trace(S) / N
    d2 = np.sum((S - m * np.eye(N)) ** 2) / N
    # b2: average squared distance of rank-one terms to S
    Y2 = Xc**2
    b2_bar = (np.sum(Y2.T @ Y2) / n - np.sum(S**2)) / (N * n)
    b2 = min(b2_bar, d2)
    a2 = d2 - b2
    return (b2 / d2) * m * np.eye(N) + (a2 / d2) * S


def pca_factor(X: np.ndarray, k: int = 5) -> np.ndarray:
    """Statistical factor model: top-k eigenpairs of the sample covariance plus
    diagonal residual variance. Sigma = U_k L_k U_k' + diag(S - U_k L_k U_k')."""
    S = sample_cov(X)
    lam, U = _sym_eigh(S)
    Uk, Lk = U[:, -k:], lam[-k:]
    common = (Uk * Lk) @ Uk.T
    resid = np.clip(np.diag(S) - np.diag(common), 1e-12, None)
    return common + np.diag(resid)


# ---------------------------------------------------------------------------
# Ledoit & Wolf (2020) analytical nonlinear shrinkage
# ---------------------------------------------------------------------------
def lw_nonlinear(X: np.ndarray, isotonic: bool = True) -> np.ndarray:
    """Analytical nonlinear shrinkage (Ledoit & Wolf 2020, Annals of Statistics).

    Port of the authors' published MATLAB routine. Data are demeaned, so the
    effective sample size is T-1. Kernel: Epanechnikov with locally adaptive
    bandwidth h * lambda_j, h = n^(-1/3).
    """
    T, N = X.shape
    Xc = _demean(X)
    n = T - 1
    p = N
    S = Xc.T @ Xc / n
    lam, U = _sym_eigh(S)  # ascending
    m = min(p, n)
    lam = lam[p - m:]  # the m largest (non-null) eigenvalues
    lam = np.clip(lam, 1e-14 * lam.max(), None)
    L = np.repeat(lam[:, None], m, axis=1)  # L[i, j] = lam_i
    h = n ** (-1.0 / 3.0)
    H = h * L.T  # H[i, j] = h * lam_j
    x = (L - L.T) / H
    ftilde = (3.0 / 4.0 / np.sqrt(5.0)) * np.mean(np.maximum(1.0 - x**2 / 5.0, 0.0) / H, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        Hftemp = (-3.0 / 10.0 / np.pi) * x + (3.0 / 4.0 / np.sqrt(5.0) / np.pi) * (
            1.0 - x**2 / 5.0
        ) * np.log(np.abs((np.sqrt(5.0) - x) / (np.sqrt(5.0) + x)))
    edge = np.isclose(np.abs(x), np.sqrt(5.0))
    Hftemp[edge] = (-3.0 / 10.0 / np.pi) * x[edge]
    Hftilde = np.mean(Hftemp / H, axis=1)
    c = p / n
    if p <= n:
        dtilde = lam / ((np.pi * c * lam * ftilde) ** 2 + (1.0 - c - np.pi * c * lam * Hftilde) ** 2)
    else:
        Hftilde0 = (1.0 / np.pi) * (
            3.0 / 10.0 / h**2
            + 3.0 / 4.0 / np.sqrt(5.0) / h * (1.0 - 1.0 / 5.0 / h**2)
            * np.log((1.0 + np.sqrt(5.0) * h) / (1.0 - np.sqrt(5.0) * h))
        ) * np.mean(1.0 / lam)
        dtilde0 = 1.0 / (np.pi * (p - n) / n * Hftilde0)
        dtilde1 = lam / (np.pi**2 * lam**2 * (ftilde**2 + Hftilde**2))
        dtilde = np.concatenate([np.full(p - n, dtilde0), dtilde1])
    if isotonic:
        dtilde = _pav(dtilde)
    return (U * dtilde) @ U.T


def lw_qis(X: np.ndarray) -> np.ndarray:
    """Quadratic-inverse shrinkage (QIS), Ledoit & Wolf (2022, Bernoulli).

    Port of the authors' published MATLAB routine `QIS.m` (demeaned data, k = 1).
    Works on inverse eigenvalues; smoothing h = min(c^2, 1/c^2)^0.35 / p^0.35. Trace preserved.
    """
    T, p = X.shape
    Xc = _demean(X)
    n = T - 1
    c = p / n
    S = Xc.T @ Xc / n
    lam, U = _sym_eigh(S)
    m = min(p, n)
    lam_nz = np.clip(lam[p - m:], 1e-14 * lam.max(), None)
    h = min(c**2, 1.0 / c**2) ** 0.35 / p**0.35
    inv = 1.0 / lam_nz
    Lj = np.repeat(inv[None, :], m, axis=0)  # Lj[i, j] = 1/lam_j
    Lj_i = Lj - Lj.T                          # 1/lam_j - 1/lam_i
    denom = Lj_i**2 + h**2 * Lj**2
    theta = np.mean(Lj * Lj_i / denom, axis=1)
    Htheta = np.mean(Lj * (h * Lj) / denom, axis=1)
    Atheta2 = theta**2 + Htheta**2
    if p <= n:
        delta = 1.0 / ((1 - c) ** 2 * inv + 2 * c * (1 - c) * inv * theta + c**2 * inv * Atheta2)
    else:
        delta0 = 1.0 / ((c - 1.0) * np.mean(inv))
        delta = np.concatenate([np.full(p - n, delta0), 1.0 / (inv * Atheta2)])
    delta = delta * (lam.clip(0).sum() / delta.sum())
    return (U * delta) @ U.T


# ---------------------------------------------------------------------------
# Bun, Bouchaud & Potters (2017) rotationally invariant estimator (RIE)
# ---------------------------------------------------------------------------
def _mp_stieltjes(z: np.ndarray, q: float, sigma2: float) -> np.ndarray:
    lp = sigma2 * (1.0 + np.sqrt(q)) ** 2
    lm = sigma2 * (1.0 - np.sqrt(q)) ** 2
    root = np.sqrt(z - lp) * np.sqrt(z - lm)  # principal branches, z in lower half-plane
    return (z + sigma2 * (q - 1.0) - root) / (2.0 * q * z * sigma2)


def rie_correlation(X: np.ndarray, debias: bool = True, self_term: bool = False) -> np.ndarray:
    """RIE applied to the sample correlation matrix, then rescaled by sample
    volatilities. Requires N < T. eta = N^(-1/2) as recommended by BBP (2017).

    xi_k = lam_k / |1 - q + q z_k g_E(z_k)|^2,  z_k = lam_k - i eta,
    optional small-eigenvalue debiasing: xi_k *= max(1, Gamma_k) with
    Gamma_k = sigma2 |1 - q + q z_k g_MP(z_k)|^2 / lam_k, sigma2 = lam_min/(1-sqrt q)^2.
    Trace is preserved.

    self_term=False (default) computes g_E(z_k) = (1/N) sum_{j != k} 1/(z_k - lam_j).
    With the self term included, its contribution q*lam_k/(N*eta) = q*lam_k/sqrt(N) is not
    negligible for isolated spikes whose size grows with N (the market mode), and the market
    eigenvalue gets shrunk by an order of magnitude (found 2026-11-17: 133.6 -> 13.7 on
    US data, N=250, T=500).
    """
    T, N = X.shape
    n = T - 1
    q = N / n
    if q >= 1.0:
        raise ValueError("RIE implementation requires N < T-1")
    S = sample_cov(X)
    sd = np.sqrt(np.diag(S))
    C = S / np.outer(sd, sd)
    lam, U = _sym_eigh(C)
    eta = N ** -0.5
    z = lam - 1j * eta
    M = 1.0 / (z[:, None] - lam[None, :])
    if not self_term:
        np.fill_diagonal(M, 0.0)
    g = M.sum(axis=1) / N
    xi = lam / np.abs(1.0 - q + q * z * g) ** 2
    if debias:
        sigma2 = lam.min() / (1.0 - np.sqrt(q)) ** 2
        gmp = _mp_stieltjes(z, q, sigma2)
        gamma = sigma2 * np.abs(1.0 - q + q * z * gmp) ** 2 / lam
        xi = xi * np.maximum(1.0, gamma)
    xi = xi * (lam.sum() / xi.sum())
    Cc = (U * xi) @ U.T
    return Cc * np.outer(sd, sd)


REGISTRY: dict[str, Estimator] = {
    "sample": sample_cov,
    "lw_linear": lw_linear,
    "lw_nonlinear": lw_nonlinear,
    "lw_qis": lw_qis,
    "rie": rie_correlation,
    "pca5": lambda X: pca_factor(X, 5),
    "ewma63": lambda X: ewma_cov(X, 63.0),
}
