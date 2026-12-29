"""Geometry of symmetric positive-definite (SPD) matrices.

Metrics implemented (all distances are Frobenius norms of the relevant tangent vector):
  - Log-Euclidean (LE):      d(A,B) = ||log A - log B||_F                 (Arsigny et al. 2007)
  - Affine-invariant (AIRM): d(A,B) = ||log(A^{-1/2} B A^{-1/2})||_F      (Pennec et al. 2006)
  - Bures-Wasserstein (BW):  d(A,B)^2 = tr A + tr B - 2 tr (A^{1/2} B A^{1/2})^{1/2}
  - Log-Cholesky (LC):       Lin (2019, SIAM J. Matrix Anal. Appl.)
Means, geodesics and log/exp maps for LE and AIRM; BW mean by fixed-point iteration.
Everything works on dense numpy arrays and symmetrises its inputs.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# matrix functions
# ---------------------------------------------------------------------------
def sym(A: np.ndarray) -> np.ndarray:
    return (A + A.T) / 2.0


def sym_fn(A: np.ndarray, f: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Apply a scalar function to the eigenvalues of a symmetric matrix."""
    lam, U = np.linalg.eigh(sym(A))
    return sym((U * f(lam)) @ U.T)


def is_spd(A: np.ndarray, tol: float = 0.0) -> bool:
    return bool(np.all(np.linalg.eigvalsh(sym(A)) > tol))


def logm(A: np.ndarray) -> np.ndarray:
    lam = np.linalg.eigvalsh(sym(A))
    if lam.min() <= 0:
        raise ValueError(f"logm needs SPD input (min eigenvalue {lam.min():.3e})")
    return sym_fn(A, np.log)


def expm(A: np.ndarray) -> np.ndarray:
    return sym_fn(A, np.exp)


def sqrtm(A: np.ndarray) -> np.ndarray:
    return sym_fn(A, lambda x: np.sqrt(np.clip(x, 0.0, None)))


def invsqrtm(A: np.ndarray) -> np.ndarray:
    return sym_fn(A, lambda x: 1.0 / np.sqrt(x))


def powm(A: np.ndarray, t: float) -> np.ndarray:
    return sym_fn(A, lambda x: x**t)


def nearest_pd(A: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Frobenius-nearest PSD matrix with eigenvalues floored at eps * mean eigenvalue
    (Higham 1988 for symmetric input). Used as the 'PD repair' of Euclidean forecasts."""
    lam, U = np.linalg.eigh(sym(A))
    floor = eps * max(np.mean(np.abs(lam)), 1e-300)
    return sym((U * np.maximum(lam, floor)) @ U.T)


# ---------------------------------------------------------------------------
# distances
# ---------------------------------------------------------------------------
def dist_euclid(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.linalg.norm(A - B, "fro"))


def dist_le(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.linalg.norm(logm(A) - logm(B), "fro"))


def dist_airm(A: np.ndarray, B: np.ndarray) -> float:
    """sqrt(sum log^2 mu_i), mu_i = generalised eigenvalues of (B, A)."""
    Ai = invsqrtm(A)
    mu = np.linalg.eigvalsh(sym(Ai @ B @ Ai))
    if mu.min() <= 0:
        raise ValueError("dist_airm needs SPD inputs")
    return float(np.sqrt(np.sum(np.log(mu) ** 2)))


def dist_bw(A: np.ndarray, B: np.ndarray) -> float:
    As = sqrtm(A)
    cross = np.sum(np.sqrt(np.clip(np.linalg.eigvalsh(sym(As @ B @ As)), 0.0, None)))
    return float(np.sqrt(max(np.trace(A) + np.trace(B) - 2.0 * cross, 0.0)))


def _log_chol(A: np.ndarray) -> np.ndarray:
    L = np.linalg.cholesky(sym(A))
    D = np.diag(np.log(np.diag(L)))
    return np.tril(L, -1) + D


def dist_lc(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.linalg.norm(_log_chol(A) - _log_chol(B), "fro"))


DISTANCES: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "euclid": dist_euclid, "le": dist_le, "airm": dist_airm, "bw": dist_bw, "lc": dist_lc,
}


# ---------------------------------------------------------------------------
# AIRM log/exp maps and geodesics
# ---------------------------------------------------------------------------
def airm_log(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Riemannian log at P of Q (tangent vector, symmetric)."""
    Ps, Pi = sqrtm(P), invsqrtm(P)
    return sym(Ps @ logm(Pi @ Q @ Pi) @ Ps)


def airm_exp(P: np.ndarray, V: np.ndarray) -> np.ndarray:
    Ps, Pi = sqrtm(P), invsqrtm(P)
    return sym(Ps @ expm(Pi @ V @ Pi) @ Ps)


def airm_geodesic(A: np.ndarray, B: np.ndarray, t: float) -> np.ndarray:
    """Point at fraction t on the AIRM geodesic from A (t=0) to B (t=1); t>1 extrapolates."""
    As, Ai = sqrtm(A), invsqrtm(A)
    return sym(As @ powm(Ai @ B @ Ai, t) @ As)


def le_geodesic(A: np.ndarray, B: np.ndarray, t: float) -> np.ndarray:
    return expm((1.0 - t) * logm(A) + t * logm(B))


# ---------------------------------------------------------------------------
# means
# ---------------------------------------------------------------------------
def _weights(n: int, w: Sequence[float] | None) -> np.ndarray:
    w = np.full(n, 1.0 / n) if w is None else np.asarray(w, dtype=float)
    return w / w.sum()


def mean_euclid(mats: Sequence[np.ndarray], w: Sequence[float] | None = None) -> np.ndarray:
    w = _weights(len(mats), w)
    return sym(sum(wi * M for wi, M in zip(w, mats)))


def mean_le(mats: Sequence[np.ndarray], w: Sequence[float] | None = None) -> np.ndarray:
    w = _weights(len(mats), w)
    return expm(sum(wi * logm(M) for wi, M in zip(w, mats)))


def mean_airm(mats: Sequence[np.ndarray], w: Sequence[float] | None = None,
              tol: float = 1e-10, max_iter: int = 200) -> np.ndarray:
    """Karcher (Frechet) mean under AIRM by Riemannian gradient descent, started at LE mean."""
    w = _weights(len(mats), w)
    X = mean_le(mats, w)
    for _ in range(max_iter):
        Xs, Xi = sqrtm(X), invsqrtm(X)
        T = sum(wi * logm(Xi @ M @ Xi) for wi, M in zip(w, mats))
        X = sym(Xs @ expm(T) @ Xs)
        if np.linalg.norm(T, "fro") < tol:
            break
    return X


def mean_bw(mats: Sequence[np.ndarray], w: Sequence[float] | None = None,
            tol: float = 1e-10, max_iter: int = 500) -> np.ndarray:
    """Bures-Wasserstein barycentre by the fixed-point iteration of Alvarez-Esteban et al. (2016)."""
    w = _weights(len(mats), w)
    X = mean_euclid(mats, w)
    for _ in range(max_iter):
        Xs, Xi = sqrtm(X), invsqrtm(X)
        T = sum(wi * sqrtm(Xs @ M @ Xs) for wi, M in zip(w, mats))
        X_new = sym(Xi @ T @ T @ Xi)
        if np.linalg.norm(X_new - X, "fro") < tol * np.linalg.norm(X, "fro"):
            return X_new
        X = X_new
    return X


MEANS = {"euclid": mean_euclid, "le": mean_le, "airm": mean_airm, "bw": mean_bw}


# ---------------------------------------------------------------------------
# Bures-Wasserstein geodesic
# ---------------------------------------------------------------------------
def bw_geodesic(A: np.ndarray, B: np.ndarray, t: float) -> np.ndarray:
    """McCann interpolant between N(0,A) and N(0,B): ((1-t)I + tT) A ((1-t)I + tT),
    T = A^{-1/2} (A^{1/2} B A^{1/2})^{1/2} A^{-1/2} (optimal transport map)."""
    As, Ai = sqrtm(A), invsqrtm(A)
    T = sym(Ai @ sqrtm(As @ B @ As) @ Ai)
    G = (1.0 - t) * np.eye(A.shape[0]) + t * T
    return sym(G @ A @ G)
