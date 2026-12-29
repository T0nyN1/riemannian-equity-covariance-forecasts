"""Pre-check before re-scoring Bucci, Palma & Zhang (JFEc 2026).

Criteria were fixed in notes/precheck_bucci_2026-12-22.md before any file was opened.
C1: every forecast matrix is positive definite. C2: forecasts and targets are aligned.
Deliberately computes no QLIKE, LE or AIRM loss: those wait for the registered re-scoring.

Run: .venv/bin/python scripts/precheck_bucci.py
"""
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/bucci_geohar"
OUT = ROOT / "results/precheck_bucci"
N = 50
P = N * (N + 1) // 2
REL_EIG_MIN = 1e-8
MAX_LAG = 10

# Loads the RData into a fresh environment and writes plain doubles; nothing in it is executed.
R_EXPORT = """
a <- commandArgs(trailingOnly = TRUE); e <- new.env()
n <- load(a[1], envir = e); for (k in n) cat(k, class(e[[k]])[1], dim(e[[k]]), "\\n")
f <- file(a[2], "wb")
for (k in c("ytest", "a20")) {
  m <- data.matrix(e[[k]]); storage.mode(m) <- "double"
  writeBin(as.double(dim(m)), f); writeBin(as.vector(m), f)
}
close(f)
"""


def load_rdata() -> tuple[np.ndarray, np.ndarray, str]:
    """Targets, the extra forecast `a20` stored next to them, and the object listing."""
    with tempfile.TemporaryDirectory() as d:
        script, out = Path(d) / "export.R", Path(d) / "y.bin"
        script.write_text(R_EXPORT)
        r = subprocess.run(["Rscript", "--vanilla", str(script), str(RAW / "ytest.RData"), str(out)],
                           capture_output=True, text=True, check=True, cwd=d)
        v = np.fromfile(out)
    mats = []
    while len(v):
        rows, cols = int(v[0]), int(v[1])
        mats.append(v[2:2 + rows * cols].reshape((rows, cols), order="F"))
        v = v[2 + rows * cols:]
    return mats[0], mats[1], r.stdout.strip()


def unvech(v: np.ndarray) -> np.ndarray:
    """Rows of column-stacked lower triangles -> symmetric matrices (as ks::invvech)."""
    c, r = np.triu_indices(N)
    m = np.empty((len(v), N, N))
    m[:, r, c] = v
    m[:, c, r] = v
    return m


def definiteness(m: np.ndarray) -> dict:
    w = np.linalg.eigvalsh(m)
    rel = w[:, 0] / w.mean(axis=1)
    bad = ~((w[:, 0] > 0) & (rel > REL_EIG_MIN))
    return {"days": len(m), "days_failing": int(bad.sum()), "days_min_eig_le_0": int((w[:, 0] <= 0).sum()),
            "min_eig_min": float(w[:, 0].min()), "rel_min_eig_min": float(rel.min()),
            "rel_min_eig_median": float(np.median(rel)), "first_failing_rows": np.flatnonzero(bad)[:10].tolist()}


def alignment(f: np.ndarray, y: np.ndarray) -> dict:
    df, dy = (np.einsum("tii->ti", x) for x in (f, y))
    asset_corr = float(np.corrcoef(np.log(df.mean(0)), np.log(dy.mean(0)))[0, 1])
    lf, ly, T = np.log(df.sum(1)), np.log(dy.sum(1)), len(f)
    # corr(forecast_t, target_{t+k}); k = -1 means the target one day earlier
    cc = {k: float(np.corrcoef(lf[max(0, -k):T - max(0, k)], ly[max(0, k):T - max(0, -k)])[0, 1])
          for k in range(-MAX_LAG, MAX_LAG + 1)}
    peak = max(cc, key=cc.get)
    return {"asset_log_variance_corr": asset_corr, "peak_shift": peak, "corr_at_peak": cc[peak],
            "corr_same_day": cc[0], "shift_corr": cc,
            "pass": bool(asset_corr > 0.8 and peak in (-1, 0) and cc[0] > 0.5)}


def main() -> None:
    y, a20, info = load_rdata()
    raw = {"SPDNet-LE5": pd.read_csv(RAW / "12.SPDNetLE50_5lag.csv"),
           "Cholesky": pd.read_csv(RAW / "2.Cholesky50_50PC.csv", sep=";", decimal=",")}
    res = {"r_object": info, "target_shape": list(y.shape), "shapes": {k: list(v.shape) for k, v in raw.items()},
           "nonfinite": {"target": int((~np.isfinite(y)).sum())}}
    same = all(v.shape == y.shape for v in raw.values()) and y.shape[1] == P
    res["same_shape"] = bool(same)
    if same:
        Y = unvech(y)
        res["target_definiteness"] = definiteness(Y)
        for k, v in raw.items():
            F = unvech(v.to_numpy(float))
            res["nonfinite"][k] = int((~np.isfinite(F)).sum())
            res[k] = {"definiteness": definiteness(F), "alignment": alignment(F, Y),
                      "mean_squared_frobenius_reference_only": float(((F - Y) ** 2).sum((1, 2)).mean())}
        # Reference only: is a20 the random walk, i.e. row t equal to the target of row t-1?
        res["a20_equals_previous_target_max_abs_diff"] = float(np.abs(a20[1:] - y[:-1]).max())
        res["C1_pass"] = all(res[k]["definiteness"]["days_failing"] == 0 for k in raw)
        res["C2_pass"] = all(res[k]["alignment"]["pass"] for k in raw)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "precheck.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
