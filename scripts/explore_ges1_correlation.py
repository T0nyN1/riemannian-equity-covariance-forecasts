"""After GES-1 (post hoc, not registered): how much of the gap between the two proxies comes from correlations?

explore_ges1.py splits the ratio of the QLIKE-optimal rescalings of the EWMA forecast (daily return against realised
covariance) into a part due to the average variances and a remainder. Here the remainder is compared with the effect of
moving only the correlations of the average matrix: after the variance step, every realised correlation matrix is shifted
by the same constant matrix, chosen so that the average covariance matrix equals the second moment of the daily returns.
The variances of every day stay as they are. tr(H^-1 P)/N is linear in P, so the shifted matrices need not be positive
definite.

Three average correlations are reported. The mean of the daily realised correlations is not comparable with the
correlation of the daily returns, because the latter gives volatile days more weight; the correlation of the average
realised covariance matrix is.

Writes results/ges1/explore_ges1_correlation.csv. Usage: .venv/bin/python scripts/explore_ges1_correlation.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import run_ges1 as g  # noqa: E402


def corr(A: np.ndarray) -> np.ndarray:
    return A / np.sqrt(np.outer(np.diag(A), np.diag(A)))


def mean_off(A: np.ndarray) -> float:
    return float((A.sum() - np.trace(A)) / (g.N * (g.N - 1)))


def main() -> None:
    D, W, rows = g.real_settings(), g.authors_namespace()["WINDOW"], []
    for k, d in D.items():
        z = np.load(g.OUT / k / "forecasts.npz")
        F, P = z["forecast"][:, [str(x) for x in z["methods"]].index("EWMA")], z["observed"]
        T = len(P)
        r = np.stack([d["r"][W + i] - d["r"][i:W + i].mean(axis=0) for i in range(T)])
        scale = lambda X: float(np.mean([np.trace(np.linalg.solve(H, Y)) for H, Y in zip(F, X)]) / g.N)  # noqa: E731
        vr = np.mean(r ** 2, 0) / np.mean(np.diagonal(P, axis1=1, axis2=2), 0)
        Pv = P * np.sqrt(np.outer(vr, vr))
        sd = np.sqrt(np.diagonal(Pv, axis1=1, axis2=2))
        S = sd[:, :, None] * sd[:, None, :]
        second = r.T @ r / T
        shifted = Pv + (second - Pv.mean(0)) / S.mean(0) * S
        q_rc, q_var, q_corr = scale(P), scale(Pv), scale(shifted)
        q_rr = float(np.mean([x @ np.linalg.solve(H, x) for H, x in zip(F, r)]) / g.N)
        rows.append({"setting": k, "ratio_total": q_rr / q_rc, "ratio_variances": q_var / q_rc, "ratio_rest": q_rr / q_var,
                     "ratio_correlations": q_corr / q_var, "share_of_rest": np.log(q_corr / q_var) / np.log(q_rr / q_var),
                     "mean_of_daily_corr": mean_off((Pv / S).mean(0)), "corr_of_average_rc": mean_off(corr(P.mean(0))),
                     "corr_daily_returns": mean_off(corr(second))})
    out = pd.DataFrame(rows)
    out.to_csv(g.OUT / "explore_ges1_correlation.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
