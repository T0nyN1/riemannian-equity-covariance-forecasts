"""Simulation SIM-S: where can an advantage of geometric shapes come from? Design fixed in
notes/design_sim_shape.md before this file was written. Truth is known, no data are used.

Static part: shape loss of the Log-Euclidean, affine-invariant and Bures-Wasserstein means of
Wishart proxies. Dynamic part: six shape smoothers with the oracle level (shape loss only) and
with the feasible level calibration of rce.calibrated, scored against the true covariance.

Usage: .venv/bin/python scripts/run_sim_shape.py [--quick]
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rce import spd  # noqa: E402
from rce.calibrated import Calibrated, normalised_path, unit_det  # noqa: E402
from rce.models import ALPHAS, _path_qlike, smooth_path  # noqa: E402
from rce.theory import airm_scale  # noqa: E402

OUT = ROOT / "results" / "sim_shape"
QUICK = "--quick" in sys.argv
T, BURN, WIN, REPS = (500, 200, 100, 2) if QUICK else (1300, 300, 100, 8)
SHAPES = ("E", "Tr", "Det", "AI", "LE", "BW")
THETA = {"stock": 1.5, "portfolio": 0.1}          # idiosyncratic weight: mean correlation about 0.4 and 0.9
PHI = {"fixed": None, "slow": 0.995, "fast": 0.95}
M10 = (240, 120, 80, 40, 24, 16)
BASE = {"N": 10, "structure": "stock", "tails": "normal", "shape_dyn": "slow", "sig_e": 0.3, "sig_f": 0.0}
EXT = "--ext" in sys.argv     # robustness run added after the independent review: oracle level only, wider grid of smoothing parameters
ALPHAS_EXT = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
GRID = next((a.split("=")[1] for a in sys.argv if a.startswith("--grid=")), None)   # e.g. --grid=F runs only the added cells


def cells() -> list[dict]:
    out = []
    for m in M10:
        for se in (0.0, 0.3, 0.6):
            out.append({**BASE, "m": m, "sig_e": se, "grid": "A"})
        out.append({**BASE, "m": m, "structure": "portfolio", "grid": "B"})
        out.append({**BASE, "m": m, "tails": "t5", "grid": "C"})
        for sd in ("fixed", "fast"):
            out.append({**BASE, "m": m, "shape_dyn": sd, "grid": "D"})
    for N, ms in ((5, (78, 20, 8)), (30, (469, 120, 48))):
        for m in ms:
            out.append({**BASE, "N": N, "m": m, "grid": "E"})
    for m in M10:                      # added after seeing grids A-E (see the design note): transitory factor-variance shocks
        for tails in ("normal", "t5"):
            out.append({**BASE, "m": m, "tails": tails, "sig_f": 0.6, "grid": "F"})
    return out


# ---------------------------------------------------------------------------
# truth and proxies
# ---------------------------------------------------------------------------
def base_parts(N: int) -> tuple[np.ndarray, np.ndarray]:
    return np.linspace(0.6, 1.4, N), np.linspace(0.6, 1.4, N)


def shape_matrix(beta: np.ndarray, d: np.ndarray, theta: float) -> np.ndarray:
    return unit_det(np.outer(beta, beta) + theta * np.diag(d))


def ar1(rng, n: int, k: int, phi: float, sd: float) -> np.ndarray:
    x = np.empty((n, k))
    x[0] = sd * rng.standard_normal(k)
    s = sd * np.sqrt(1 - phi ** 2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + s * rng.standard_normal(k)
    return x


def draw_proxy(rng, S: np.ndarray, m: int, tails: str) -> np.ndarray:
    Z = rng.standard_normal((m, S.shape[0]))
    if tails == "t5":
        Z = Z / np.sqrt(rng.chisquare(5, size=(m, 1)) / 5) / np.sqrt(5 / 3)
    X = Z @ np.linalg.cholesky(S).T
    return X.T @ X / m


def simulate(c: dict, seed) -> tuple[np.ndarray, np.ndarray]:
    """Returns (truth Sigma_t, proxies P_t), each (T, N, N)."""
    rng = np.random.default_rng(seed)
    N, theta = c["N"], THETA[c["structure"]]
    b0, d0 = base_parts(N)
    logtau = ar1(rng, T, 1, 0.98, 0.5)[:, 0] + c["sig_e"] * rng.standard_normal(T)
    phi = PHI[c["shape_dyn"]]
    if phi is None:
        lb = ld = np.zeros((T, N))
    else:
        lb, ld = ar1(rng, T, N, phi, 0.2), ar1(rng, T, N, phi, 0.2)
    lf = 0.5 * c["sig_f"] * rng.standard_normal(T) if c["sig_f"] > 0 else np.zeros(T)     # log factor loading scale
    S = np.stack([np.exp(logtau[t]) * shape_matrix(b0 * np.exp(lb[t] + lf[t]), d0 * np.exp(ld[t]), theta) for t in range(T)])
    P = np.stack([draw_proxy(rng, S[t], c["m"], c["tails"]) for t in range(T)])
    return S, P


def split_loss(H: np.ndarray, S: np.ndarray) -> tuple[float, float]:
    """(level term a - 1 - log a, shape term log(a / g)) of the QLIKE excess of H over the truth S."""
    N = H.shape[0]
    a = np.trace(np.linalg.solve(H, S)) / N
    logg = (np.linalg.slogdet(S)[1] - np.linalg.slogdet(H)[1]) / N
    return float(a - 1 - np.log(a)), float(np.log(a) - logg)


# ---------------------------------------------------------------------------
# one path
# ---------------------------------------------------------------------------
def shape_paths(P: np.ndarray, alphas=ALPHAS) -> dict:
    out = {k: {a: smooth_path(P, a, k) for a in alphas} for k in ("E", "AI", "LE", "BW")}
    out["Tr"] = {a: normalised_path(P, a, "trace") for a in alphas}
    out["Det"] = {a: normalised_path(P, a, "det") for a in alphas}
    return out


def one_path(args: tuple) -> list[dict]:
    ci, c, rep, seed = args
    S, P = simulate(c, seed)
    alphas = ALPHAS_EXT if EXT else ALPHAS
    paths = shape_paths(P, alphas)
    ev = range(BURN, T - 1)
    rows = []
    for k in SHAPES:
        for a in alphas:
            sh = np.mean([split_loss(paths[k][a][t], S[t + 1])[1] for t in ev])
            rows.append({"cell": ci, "rep": rep, "kind": "oracle", "method": k, "alpha": a, "shape": sh})
        if EXT:
            continue
        cal = Calibrated(P, k, WIN, base_paths=paths[k])
        parts = np.array([split_loss(cal.forecast(t), S[t + 1]) for t in ev])
        rows.append({"cell": ci, "rep": rep, "kind": "calibrated", "method": "cal" + k, "alpha": np.nan,
                     "level": parts[:, 0].mean(), "shape": parts[:, 1].mean()})
    for k, name in (() if EXT else (("E", "ewmaE"), ("AI", "gesAI"), ("LE", "ewmaLE"))):
        q = {a: _path_qlike(paths[k][a], P) for a in ALPHAS}
        parts = []
        for t in ev:
            a = min(ALPHAS, key=lambda x: np.mean(q[x][t - WIN: t]))
            parts.append(split_loss(paths[k][a][t], S[t + 1]))
        parts = np.array(parts)
        rows.append({"cell": ci, "rep": rep, "kind": "raw", "method": name, "alpha": np.nan,
                     "level": parts[:, 0].mean(), "shape": parts[:, 1].mean()})
    return rows


# ---------------------------------------------------------------------------
# static part
# ---------------------------------------------------------------------------
def static_cell(args: tuple) -> list[dict]:
    structure, m, seed = args
    rng = np.random.default_rng(seed)
    N = 10
    b0, d0 = base_parts(N)
    S = shape_matrix(b0, d0, THETA[structure])
    n_le, n_it = (4000, 500) if QUICK else (20000, 2000)
    draws = [draw_proxy(rng, S, m, "normal") for _ in range(n_le)]
    means = {"LE": spd.mean_le(draws), "AI": spd.mean_airm(draws[:n_it]), "BW": spd.mean_bw(draws[:n_it]),
             "arithmetic (same draws as AI, BW)": spd.mean_euclid(draws[:n_it]), "arithmetic (same draws as LE)": spd.mean_euclid(draws)}
    rows = []
    for k, M in means.items():
        lev, sh = split_loss(M, S)
        rows.append({"structure": structure, "N": N, "m": m, "N/m": N / m, "mean": k, "shape_loss": sh,
                     "log_scale": float((np.linalg.slogdet(M)[1] - np.linalg.slogdet(S)[1]) / N),
                     "log_c": float(np.log(airm_scale(N, m))), "trace_ratio": float(np.trace(M) / np.trace(S))})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "_quick" if QUICK else ("_ext" if EXT else ("_" + GRID if GRID else ""))
    t0 = time.time()
    ss = np.random.SeedSequence(20261224)
    C = list(enumerate(cells()))
    if GRID:
        C = [(i, c) for i, c in C if c["grid"] == GRID]
    elif not QUICK and not EXT:
        C = [(i, c) for i, c in C if c["grid"] != "F"]
    if QUICK:
        C = [(i, c) for i, c in C if c["grid"] == "A" and c["m"] in (240, 16) and c["sig_e"] in (0.0, 0.6)]
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as ex:
        if not GRID and not EXT:
            st_jobs = [(s, m, child) for (s, m), child in zip([(s, m) for s in THETA for m in M10], ss.spawn(12))]
            static = [r for rows in ex.map(static_cell, st_jobs) for r in rows]
            pd.DataFrame(static).to_csv(OUT / f"sim_static{tag}.csv", index=False)
            print(f"static done {time.time() - t0:.0f}s", flush=True)
        jobs = [(ci, c, rep, child) for ci, c in C for rep, child in enumerate(np.random.SeedSequence([20261224, ci]).spawn(REPS))]
        rows = [r for part in ex.map(one_path, jobs, chunksize=1) for r in part]
    df = pd.DataFrame(rows)
    meta = pd.DataFrame([{**c, "cell": i} for i, c in C])
    meta["N/m"] = meta["N"] / meta["m"]
    df = df.merge(meta, on="cell")
    df.to_csv(OUT / f"sim_dynamic_paths{tag}.csv", index=False)
    print(f"dynamic done {time.time() - t0:.0f}s, {len(C)} cells x {REPS} paths", flush=True)


if __name__ == "__main__":
    main()
