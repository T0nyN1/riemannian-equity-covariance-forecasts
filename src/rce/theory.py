"""Closed-form results used in the tests."""
from __future__ import annotations

import numpy as np
from scipy.special import digamma


def airm_scale(N: int, m: int) -> float:
    """c(N, m): with a Wishart proxy (mean Sigma, m degrees of freedom) the forecast that
    minimises expected AIRM^2 loss is c * Sigma, log c = (1/N) sum_i [psi((m-i+1)/2) - log(m/2)]."""
    i = np.arange(1, N + 1)
    return float(np.exp(np.mean(digamma((m - i + 1) / 2) - np.log(m / 2))))


def airm_scale_first_order(N: int, m: int) -> float:
    """Leading term for m >> N: log c = -(N + 1) / (2 m)."""
    return float(np.exp(-(N + 1) / (2 * m)))


def airm_scale_mp(gamma: float) -> float:
    """High-dimensional limit N/m -> gamma in (0, 1): log c = ((gamma - 1)/gamma) log(1 - gamma) - 1
    (mean log-eigenvalue of the Marchenko-Pastur law)."""
    return float(np.exp((gamma - 1) / gamma * np.log(1 - gamma) - 1))


def effective_obs(w: np.ndarray) -> float:
    """(sum w)^2 / sum w^2: the number of equally weighted observations with the same first-order
    distortion as sum_i w_i z_i z_i' (theory/propositions.md, Proposition 6)."""
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / np.sum(w ** 2))


def le_mean_log_bias(s: np.ndarray, m: float) -> np.ndarray:
    """Bias of the Log-Euclidean mean of a Wishart proxy, in the eigenbasis of Sigma: second order in the
    perturbation P - Sigma, first order in 1/m. It understates the bias when N/m is not small (5-12% at N/m = 0.25).

    With Sigma = diag(s) and m P ~ Wishart(Sigma, m), E[log P] is diagonal and
        E[log P]_ii - log s_i  ~=  -(1/m) [1 + sum_{k != i} phi(s_k / s_i)],
        phi(r) = r (r - 1 - log r) / (r - 1)^2,  phi(1) = 1/2,  phi increasing from 0 to 1.
    For Sigma = I this is -(N + 1) / (2 m), the leading term of log c(N, m). Directions with small
    eigenvalues are biased down more, so the Log-Euclidean mean exaggerates the eigenvalue spread."""
    s = np.asarray(s, dtype=float)
    r = s[None, :] / s[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.where(np.isclose(r, 1.0), 0.5, r * (r - 1 - np.log(r)) / (r - 1) ** 2)
    np.fill_diagonal(phi, 0.0)
    return -(1.0 + phi.sum(axis=1)) / m
