"""Re-evaluation GES-1 of the geodesic exponential smoothing of Matsubara, Jiang, Chen & Tran (arXiv 2609.20274v2);
pre-registered in notes/preregistration_ges1.md.

The authors' rolling-forecast function `run` is executed unchanged: the functions and constants of their
covariance_experiment.py (all except load_data, which only reads licensed Refinitiv prices, and main) are taken from the
source file as they are and executed with their covariance_models.py. Inputs are public realised covariance matrices
(JAE data archive). We then add losses on the forecasts that `run` saves.

Usage: .venv/bin/python scripts/run_ges1.py --synthetic     # dry run on fake data (results/ges1_synthetic)
       .venv/bin/python scripts/run_ges1.py --real          # once, on the downloaded data (refuses if results exist)
       .venv/bin/python scripts/run_ges1.py --eval-only     # recompute the losses and the tables from the saved forecasts
       .venv/bin/python scripts/run_ges1.py --from-losses   # rewrite the tables from the stored losses (needs neither data nor the authors' code)
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import ast  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rce import spd  # noqa: E402
from rce.evaluate import qlike  # noqa: E402
from rce.models import ALPHAS, _path_qlike, smooth_path  # noqa: E402
from rce.stats import hac_tstat  # noqa: E402
from rce.theory import airm_scale  # noqa: E402

SYNTH = "--synthetic" in sys.argv
PREREG = ROOT / "notes" / "preregistration_ges1.md"
CODE = ROOT / "data" / "raw" / "ges_code"
NSS, CV = ROOT / "data" / "raw" / "jae_nss", ROOT / "data" / "raw" / "jae_cv"
OUT = ROOT / "results" / ("ges1_synthetic" if SYNTH else "ges1")
BLOBS = {"covariance_models.py": "cb84182187c8f25a83a4a1f63b359c0ad086a29f", "covariance_experiment.py": "b1fdd4932c98750858adb23770f3349b38efcaaf",
         "LICENSE": "a52681df4bcf6255a54611f7f6cc8249bc57df06"}
ZIPS = {NSS / "nss-data.zip": 1258981, CV / "cv-files.zip": 532716}
SETTINGS = {"A": "primary", "B": "confirmation", "C": "confirmation"}
GES, EWMA = "GES", "EWMA"
GEOM = ("GES", "Geodesic AR", "Frechet mean")
EUCL = ("EWMA", "Scalar vech-HAR", "HAR-DRD", "Random walk")
HAC, HAC_AUTHORS, KAPPA_WIN, OUR_WIN = 10, 5, 100, 100
N = 5


# ---------------------------------------------------------------------------
# integrity and the authors' code
# ---------------------------------------------------------------------------
def git_blob(path: Path) -> str:
    b = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def check_files() -> dict:
    """Refuses to go on unless the pre-registration exists and the code and data are the registered files."""
    if not PREREG.exists():
        raise SystemExit("pre-registration missing")
    for f, sha in BLOBS.items():
        if not (CODE / f).exists() or git_blob(CODE / f) != sha:
            raise SystemExit(f"{f}: missing or not the registered file")
    meta = {"prereg_sha256": hashlib.sha256(PREREG.read_bytes()).hexdigest(), "zips": {}}
    for z, size in ZIPS.items():
        if not z.exists() or z.stat().st_size != size:
            raise SystemExit(f"{z.name}: missing or not the registered size")
        meta["zips"][z.name] = {"bytes": size, "sha256": hashlib.sha256(z.read_bytes()).hexdigest()}
    return meta


def authors_namespace() -> dict:
    """The authors' functions and constants, unchanged. covariance_models.py is imported as it is; from
    covariance_experiment.py every top-level function except load_data and main, and the five constants, are compiled
    from the source file without any edit (its imports of exchange_calendars and threadpoolctl serve load_data and main only)."""
    sys.path.insert(0, str(CODE))
    import covariance_models as cm  # noqa: E402
    from scipy.stats import norm

    tree = ast.parse((CODE / "covariance_experiment.py").read_text(), filename=str(CODE / "covariance_experiment.py"))
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name not in ("load_data", "main"):
            keep.append(node)
        elif isinstance(node, ast.Assign):
            names = [n.id for t in node.targets for n in (t.elts if isinstance(t, ast.Tuple) else [t]) if isinstance(n, ast.Name)]
            if names and all(n in ("METHODS", "METRICS", "WINDOW", "REFIT", "GRID") for n in names):
                keep.append(node)
    ns = {"np": np, "pd": pd, "norm": norm, **{k: getattr(cm, k) for k in dir(cm) if not k.startswith("_")}}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(CODE / "covariance_experiment.py"), "exec"), ns)
    for name in ("run", "summarize", "METHODS", "WINDOW", "REFIT", "GRID"):
        if name not in ns:
            raise SystemExit(f"{name} not found in the authors' script")
    ns["_cm"] = cm
    return ns


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def unvech(v: np.ndarray, n: int, order: str) -> np.ndarray:
    """order "lower_by_column": (1,1),(2,1),..,(n,1),(2,2),..  (the usual vech);
    order "upper_by_column": (1,1),(1,2),(2,2),(1,3),(2,3),(3,3),.."""
    A = np.zeros((n, n))
    if order == "lower_by_column":
        i, j = np.triu_indices(n)          # pairs (j_col <= i_row) listed column by column
        A[j, i] = v
        A[i, j] = v
    elif order == "upper_by_column":
        j, i = np.tril_indices(n)          # for each column j': rows 0..j'
        A[i, j] = v
        A[j, i] = v
    else:
        raise ValueError(order)
    return A


def to_matrices(V: np.ndarray, n: int, stated: str) -> tuple[np.ndarray, str, int]:
    """Registered rule: restore with the stated ordering; if any matrix is not positive definite, try the other one.
    Returns (matrices, ordering used, number of non-PD matrices under the stated ordering)."""
    other = "upper_by_column" if stated == "lower_by_column" else "lower_by_column"
    S = np.stack([unvech(v, n, stated) for v in V])
    bad = int(sum(not spd.is_spd(X) for X in S))
    if bad == 0:
        return S, stated, 0
    S2 = np.stack([unvech(v, n, other) for v in V])
    if all(spd.is_spd(X) for X in S2):
        return S2, other, bad
    raise ValueError(f"{bad} matrices not positive definite under the stated ordering and the alternative fails too")


def to_percent(sigma: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Registered rule: if the median diagonal entry is below 0.01 the data are in decimals."""
    if np.median(np.diagonal(sigma, axis1=1, axis2=2)) < 0.01:
        return sigma * 1e4, r * 100, True
    return sigma, r, False


def load_nss() -> dict:
    r = pd.read_csv(NSS / "10_dim_daily_return.csv")
    c = pd.read_csv(NSS / "10_dim_realized_covar.csv")
    dates = pd.to_datetime(r["Date"], format="%Y-%m-%d")
    dates_c = pd.to_datetime(c["Date"], format="%d/%m/%Y")
    if len(r) != 2242 or len(c) != 2242 or not (dates.to_numpy() == dates_c.to_numpy()).all():
        raise ValueError("NSS: row count or dates differ from the readme")
    names = [x.split()[0] for x in r.columns[11:21]]
    if [x.split()[0] for x in r.columns[1:11]] != names or not all(x.endswith("O-to-C") for x in r.columns[11:21]):
        raise ValueError("NSS: unexpected columns")
    S, order, bad = to_matrices(c.iloc[:, 1:].to_numpy(float), 10, "lower_by_column")
    return {"dates": pd.DatetimeIndex(dates), "names": names, "sigma": S, "r": r.iloc[:, 11:21].to_numpy(float), "order": order, "bad_stated": bad}


def load_cv() -> dict:
    r = pd.read_csv(CV / "otoc_returns.txt")
    c = pd.read_csv(CV / "rc_matrices.txt")
    if len(r) != 2156 or len(c) != 2156 or r.shape[1] != 9 or c.shape[1] != 21:
        raise ValueError("CV: row or column count differs from the readme")
    dates = pd.to_datetime(dict(year=r.iloc[:, 2], month=r.iloc[:, 1], day=r.iloc[:, 0]))
    S, order, bad = to_matrices(c.to_numpy(float), 6, "upper_by_column")
    return {"dates": pd.DatetimeIndex(dates), "names": ["AXP", "C", "GE", "HD", "IBM", "JPM"], "sigma": S, "r": r.iloc[:, 3:].to_numpy(float), "order": order, "bad_stated": bad}


def subset(d: dict, idx: list[int]) -> dict:
    sigma, r, scaled = to_percent(d["sigma"][:, idx][:, :, idx], d["r"][:, idx])
    checks = {"all_pd": bool(all(spd.is_spd(X) for X in sigma)),
              "r2_over_rv": (np.mean(r ** 2, axis=0) / np.mean(np.diagonal(sigma, axis1=1, axis2=2), axis=0)).round(3).tolist(),
              "min_eigenvalue": float(min(np.linalg.eigvalsh(X)[0] for X in sigma)), "scaled_to_percent": scaled,
              "ordering": d["order"], "non_pd_under_stated_ordering": d["bad_stated"], "days": int(len(sigma)), "dates_increasing": bool(d["dates"].is_monotonic_increasing)}
    checks["ok"] = bool(checks["all_pd"] and all(0.3 <= x <= 3 for x in checks["r2_over_rv"]) and checks["dates_increasing"])
    return {"dates": d["dates"], "assets": [d["names"][i] for i in idx], "sigma": sigma, "r": r, "checks": checks}


def real_settings() -> dict:
    nss, cv = load_nss(), load_cv()
    return {"A": subset(nss, [0, 1, 2, 3, 4]), "B": subset(nss, [5, 6, 7, 8, 9]), "C": subset(cv, [0, 1, 2, 3, 4])}


def synthetic_settings() -> dict:
    """Fake realised covariances and daily returns with the layout of the real ones (1,200 days, so 200 targets)."""
    out = {}
    for k, seed in zip(SETTINGS, (1, 2, 3)):
        rng = np.random.default_rng(seed)
        T, m = 1200, 78
        lv, x = np.empty(T), 0.0
        for t in range(T):
            x = 0.97 * x + 0.15 * rng.normal()
            lv[t] = x
        beta = rng.uniform(0.7, 1.3, N)
        base = np.outer(beta, beta) + np.diag(rng.uniform(0.5, 1.5, N))
        sig, r = np.empty((T, N, N)), np.empty((T, N))
        for t in range(T):
            L = np.linalg.cholesky(np.exp(lv[t]) * base)
            X = rng.standard_t(6, (m, N)) / np.sqrt(1.5) @ L.T / np.sqrt(m)
            sig[t], r[t] = X.T @ X, X.sum(axis=0)
        d = {"dates": pd.bdate_range("2001-02-01", periods=T), "names": [f"{k}{i}" for i in range(N)], "sigma": sig, "r": r, "order": "synthetic", "bad_stated": 0}
        out[k] = subset(d, list(range(N)))
    return out


# ---------------------------------------------------------------------------
# forecasts: the authors' run(), and two additions of ours
# ---------------------------------------------------------------------------
def run_authors(args: tuple) -> str:
    name, d = args
    ns = authors_namespace()
    out = OUT / name
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    ns["run"](d["dates"], d["assets"], d["sigma"], d["r"], np.exp(d["r"] / 100) - 1, out)
    return f"{name}: authors' run finished in {time.time() - t0:.0f}s, {len(d['sigma']) - ns['WINDOW']} targets"


def our_ewma(sigma: np.ndarray, window: int) -> np.ndarray:
    """This project's arithmetic EWMA (parameter by trailing QLIKE over 100 days), for the authors' target days."""
    paths = {a: smooth_path(sigma, a, "E") for a in ALPHAS}
    q = {a: _path_qlike(paths[a], sigma) for a in ALPHAS}
    out = []
    for t in range(window - 1, len(sigma) - 1):
        a = min(ALPHAS, key=lambda x: np.mean(q[x][t - OUR_WIN: t]))
        out.append(paths[a][t])
    return np.stack(out)


def har_drd_lognormal(sigma: np.ndarray, hardrd: np.ndarray, ns: dict) -> np.ndarray:
    """The authors' HAR-DRD forecasts with a lognormal back-transform of the log variances (report only): each variance is
    multiplied by exp(s_i^2 / 2), s_i^2 the residual variance of asset i's log-variance regression in the fitting window."""
    W, R = ns["WINDOW"], ns["REFIT"]
    out, f = [], None
    for origin in range(W - 1, len(sigma) - 1):
        if (origin - W + 1) % R == 0:
            train = sigma[origin - W + 1: origin + 1]
            model = ns["fit_har_drd"](train)
            lv = np.log(np.diagonal(train, axis1=1, axis2=2))
            res = []
            for t in range(20, len(train)):
                d, w, m = ns["_cm"]._har_components(lv, t)
                res.append(lv[t] - (model["var_beta"][:, 0] + model["var_beta"][:, 1] * d + model["var_beta"][:, 2] * w + model["var_beta"][:, 3] * m))
            f = np.exp(0.25 * np.var(np.asarray(res), axis=0, ddof=4))
        H = hardrd[origin - W + 1]
        out.append(spd.sym(H * np.outer(f, f)))
    return np.stack(out)


# ---------------------------------------------------------------------------
# losses and tests
# ---------------------------------------------------------------------------
def losses(F: np.ndarray, P: np.ndarray) -> dict:
    """Per-day losses of forecasts F against observed P (both (T, N, N)); intrinsic distances divided by N."""
    n = P.shape[1]
    ld = np.array([np.linalg.slogdet(H)[1] / n for H in F])
    q = np.array([np.trace(np.linalg.solve(H, X)) / n for H, X in zip(F, P)])
    fro2 = np.array([np.sum((H - X) ** 2) for H, X in zip(F, P)])
    return {"qlike": np.array([qlike(H, X) for H, X in zip(F, P)]), "airm2": np.array([spd.dist_airm(H, X) ** 2 / n for H, X in zip(F, P)]),
            "le2": np.array([spd.dist_le(H, X) ** 2 / n for H, X in zip(F, P)]), "frob2": fro2, "frob": np.sqrt(fro2), "ld": ld, "q": q,
            "ltr": np.array([np.log(np.trace(H)) for H in F])}


def kappa(q: np.ndarray, win: int = KAPPA_WIN) -> np.ndarray:
    """kappa[i] = mean of q over the `win` targets before i (NaN for i < win). Same rule as US-1."""
    c = np.concatenate([[0.0], np.cumsum(q)])
    out = np.full(len(q), np.nan)
    out[win:] = (c[win:-1] - c[:-win - 1]) / win
    return out


def qlike_corrected(L: dict) -> np.ndarray:
    k = kappa(L["q"])
    return L["ld"] + np.log(k) + L["q"] / k


def tst(d: np.ndarray, lags: int = HAC) -> tuple[float, float]:
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    mean, _, t = hac_tstat(d, lags)
    return float(mean), float(t)


def evaluate(name: str, d: dict, ns: dict) -> dict:
    z = np.load(OUT / name / "forecasts.npz", allow_pickle=False)
    methods = [str(x) for x in z["methods"]]
    P, F = z["observed"], z["forecast"]                    # (T, N, N), (T, 7, N, N)
    W = ns["WINDOW"]
    if not np.allclose(P, d["sigma"][W:W + len(P)]) or methods != list(ns["METHODS"]):
        raise ValueError("saved forecasts do not match the input")
    L = {m: losses(F[:, i], P) for i, m in enumerate(methods)}
    L["ewmaE (ours)"] = losses(our_ewma(d["sigma"], W), P)
    L["HAR-DRD, lognormal"] = losses(har_drd_lognormal(d["sigma"], F[:, methods.index("HAR-DRD")], ns), P)
    return {"name": name, "dates": pd.DatetimeIndex(z["dates"]), "L": L, "trP": np.array([np.trace(X) for X in P]), "N": P.shape[1], "assets": d["assets"], "checks": d["checks"],
            "methods": methods}


def grade(ok: bool, weak: bool) -> str:
    return "成立" if ok else ("方向一致，未达门槛" if weak else "未确认")


def decide(R: dict) -> tuple[list[str], dict]:
    out, flags = [], {}
    names = list(R)
    thr = {k: (3.0 if SETTINGS[k] == "primary" else 2.0) for k in names}
    D = lambda u, ln, a=GES, b=EWMA: u["L"][a][ln] - u["L"][b][ln]  # noqa: E731

    def row(label: str, stat: dict, direction: int) -> dict:
        """stat[k] = (mean, t). A setting holds if t has the right sign and |t| >= its threshold."""
        ok = {k: bool(np.isfinite(stat[k][1]) and stat[k][1] * direction >= thr[k]) for k in names}
        weak = {k: bool(np.isfinite(stat[k][1]) and stat[k][1] * direction >= 2.0) for k in names}
        out.append(f"| {label} | " + " | ".join(f"{stat[k][0]:+.4f} ({stat[k][1]:+.2f}) {'✓' if ok[k] else '✗'}" for k in names) + " |")
        return {"ok": ok, "weak": weak, "stat": {k: list(stat[k]) for k in names}}

    head = "| 统计量 | " + " | ".join(f"{k}（{'主' if SETTINGS[k] == 'primary' else '确认'}，\\|t\\| ≥ {thr[k]:.0f}）" for k in names) + " |"
    sep = "|---|" + "---|" * len(names)
    out += ["## G1 度量反转（GES − EWMA；负数表示 GES 更好）", "", head, sep]
    a = row("AIRM²/N 差，要求 t ≤ −门槛", {k: tst(D(R[k], "airm2")) for k in names}, -1)
    q = row("QLIKE 差，要求 t ≥ +门槛", {k: tst(D(R[k], "qlike")) for k in names}, +1)
    flags["G1_airm"], flags["G1_qlike"] = a, q
    pa, pq = a["ok"]["A"], q["ok"]["A"]
    out += ["", f"**G1 的 AIRM² 一半：{grade(pa, a['weak']['A'])}**（主设定）；确认设定 " + "、".join(f"{k} {'✓' if a['ok'][k] else '✗'}" for k in names[1:]) + "。",
            f"**G1 的 QLIKE 一半：{grade(pq, q['weak']['A'])}**（主设定）；确认设定 " + "、".join(f"{k} {'✓' if q['ok'][k] else '✗'}" for k in names[1:]) + "。", ""]
    out += ["## G2 GES 的水平更低", "", head, sep]
    flags["G2"] = row("(log det H_GES − log det H_EWMA)/N，要求 t ≤ −门槛", {k: tst(D(R[k], "ld")) for k in names}, -1)
    flags["G2_tr"] = row("log tr 的差（补充，不判定）", {k: tst(D(R[k], "ltr")) for k in names}, -1)
    out += ["", f"**G2：{grade(flags['G2']['ok']['A'], flags['G2']['weak']['A'])}**（主设定）；确认设定 " + "、".join(f"{k} {'✓' if flags['G2']['ok'][k] else '✗'}" for k in names[1:]) + "。", ""]
    out += ["## G3 水平解释一半以上的 QLIKE 差距", ""]
    if pq:
        out += [head, sep]
        half, share = {}, {}
        for k in names:
            after = qlike_corrected(R[k]["L"][GES]) - qlike_corrected(R[k]["L"][EWMA])
            keep = np.isfinite(after)
            before = D(R[k], "qlike")[keep]
            half[k] = tst(after[keep] - 0.5 * before)
            share[k] = 1 - np.mean(after[keep]) / np.mean(before)
        flags["G3"] = row("(Q[κ·GES] − Q[κ·EWMA]) − 0.5·(Q[GES] − Q[EWMA])，要求 t ≤ −门槛", half, -1)
        flags["G3"]["share"] = {k: float(v) for k, v in share.items()}
        out += ["", "消掉的比例：" + "；".join(f"{k} {v:.0%}" for k, v in share.items()) + "。",
                f"**G3：{grade(flags['G3']['ok']['A'], flags['G3']['weak']['A'])}**（主设定）。", ""]
    else:
        flags["G3"] = {"tested": False}
        out += ["G1 的 QLIKE 一半在主设定上没有成立，按登记不检验 G3。", ""]
    out += ["## G4 没有未修正的几何方法胜过最好的欧氏方法（QLIKE）", "", "| 设定 | QLIKE 最好的欧氏方法 | " + " | ".join(f"{g} 的差 (t)" for g in GEOM) + " | 结果 |", "|---|---|" + "---|" * (len(GEOM) + 1)]
    g4 = {}
    for k in names:
        best = min(EUCL, key=lambda m: np.mean(R[k]["L"][m]["qlike"]))
        ts = {g: tst(R[k]["L"][g]["qlike"] - R[k]["L"][best]["qlike"]) for g in GEOM}
        over = [g for g in GEOM if ts[g][1] <= -3.0]
        g4[k] = {"best": best, "overturned_by": over, "t": {g: ts[g][1] for g in GEOM}}
        out.append(f"| {k} | {best} | " + " | ".join(f"{ts[g][0]:+.4f} ({ts[g][1]:+.2f})" for g in GEOM) + f" | {'维持' if not over else '被推翻：' + '、'.join(over)} |")
    flags["G4"] = g4
    out += ["", f"**G4：{'维持' if not any(v['overturned_by'] for v in g4.values()) else '被推翻，见上表'}**", ""]
    out += ["## G5 Frobenius 下的优势来自没有平方", "", head, sep]
    f1 = row("不平方的 Frobenius 差，要求 t ≤ −门槛", {k: tst(D(R[k], "frob")) for k in names}, -1)
    f2 = {k: tst(D(R[k], "frob2")) for k in names}
    out.append("| 平方 Frobenius 差，要求 t > −3 | " + " | ".join(f"{f2[k][0]:+.4f} ({f2[k][1]:+.2f}) {'✓' if f2[k][1] > -3 else '✗'}" for k in names) + " |")
    g5 = {k: bool(f1["ok"][k] and f2[k][1] > -3) for k in names}
    flags["G5"] = {"unsquared": f1, "squared": {k: list(f2[k]) for k in names}, "ok": g5}
    g5_label = grade(g5["A"], bool(f1["weak"]["A"] and f2["A"][1] > -3))      # registered wording: right sign with 2 <= |t| < 3 is "方向一致，未达门槛"
    flags["G5"]["label"] = g5_label
    out += ["", f"**G5：{g5_label}**（主设定）；确认设定 " + "、".join(f"{k} {'✓' if g5[k] else '✗'}" for k in names[1:]) + "。", ""]
    return out, flags


def report_only(R: dict) -> list[str]:
    out = ["# 只报告的部分", ""]
    for k, u in R.items():
        ms = list(u["L"])
        tab = pd.DataFrame({ln: {m: np.mean(u["L"][m][ln]) for m in ms} for ln in ("qlike", "airm2", "le2", "frob", "frob2")})
        tab["best_scale"] = pd.Series({m: np.mean(u["L"][m]["q"]) for m in ms})
        tab["qlike_at_best_scale"] = pd.Series({m: np.mean(u["L"][m]["ld"]) + 1 + np.log(np.mean(u["L"][m]["q"])) for m in ms})
        for ln in ("qlike", "airm2", "frob", "frob2"):
            tab["rank_" + ln] = tab.loc[u["methods"], ln].rank()
        par = pd.read_csv(OUT / k / "parameters.csv")
        d, h = u["L"][GES], len(u["dates"]) // 2
        keep = u["trP"] < np.sort(u["trP"])[-max(1, int(round(0.01 * len(u["trP"]))))]
        rows = []
        for ln in ("airm2", "qlike", "frob", "frob2", "ld"):
            x = d[ln] - u["L"][EWMA][ln]
            rows.append({"损失": ln, "全样本 t（10 阶）": tst(x)[1], "作者的 5 阶": tst(x, HAC_AUTHORS)[1], "前一半": tst(x[:h])[1], "后一半": tst(x[h:])[1], "去掉迹最大的 1%": tst(x[keep])[1]})
        extra = {"GES − ewmaE（本项目的算术 EWMA），QLIKE": tst(d["qlike"] - u["L"]["ewmaE (ours)"]["qlike"]),
                 "EWMA（作者）− ewmaE（本项目），QLIKE": tst(u["L"][EWMA]["qlike"] - u["L"]["ewmaE (ours)"]["qlike"]),
                 "HAR-DRD 加对数正态修正 − 不加，QLIKE": tst(u["L"]["HAR-DRD, lognormal"]["qlike"] - u["L"]["HAR-DRD"]["qlike"]),
                 "HAR-DRD 加对数正态修正 − 不加，AIRM²/N": tst(u["L"]["HAR-DRD, lognormal"]["airm2"] - u["L"]["HAR-DRD"]["airm2"]),
                 "GES − HAR-DRD，QLIKE": tst(d["qlike"] - u["L"]["HAR-DRD"]["qlike"]), "GES − HAR-DRD，AIRM²/N": tst(d["airm2"] - u["L"]["HAR-DRD"]["airm2"])}
        after = qlike_corrected(d) - qlike_corrected(u["L"][EWMA])
        kk = np.isfinite(after)
        out += [f"## 设定 {k}：{', '.join(u['assets'])}", "", f"目标日 {len(u['dates'])} 个，{u['dates'][0].date()} 至 {u['dates'][-1].date()}。数据检查：{u['checks']}。", "",
                "平均损失（内蕴距离已除以 N）、QLIKE 下的最优常数缩放、作者七种方法之间的名次：", "", "```\n" + tab.sort_values("qlike").to_string(float_format=lambda v: f"{v:.4f}") + "\n```", "",
                "GES − EWMA 的 t 值：", "", "```\n" + pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:+.2f}") + "\n```", "",
                f"水平修正 κ 之后的 QLIKE 差（GES − EWMA，同一批日子）：修正前 {np.mean((d['qlike'] - u['L'][EWMA]['qlike'])[kk]):+.4f}，修正后 {np.mean(after[kk]):+.4f}（t = {tst(after[kk])[1]:+.2f}）。", "",
                "其他比较（差，t）：", ""] + [f"- {a}：{m:+.4f}（{t:+.2f}）" for a, (m, t) in extra.items()] + ["",
                f"选出的平滑系数（中位数）：GES {par['alpha'].median():.2f}，EWMA {par['ewma_alpha'].median():.2f}，测地自回归 φ {par['phi'].median():.2f}。", "",
                "作者脚本自己的检验表（`dm_tests.csv`，GES 减基准，带宽 5）：", "", "```\n" + pd.read_csv(OUT / k / "dm_tests.csv").to_string(index=False, float_format=lambda v: f"{v:+.4f}") + "\n```", "",
                "作者脚本的模型置信集 p 值（`mcs_summary.csv`）和组合表（`portfolio_summary.csv`）：", "", "```\n" + pd.read_csv(OUT / k / "mcs_summary.csv").to_string(index=False, float_format=lambda v: f"{v:.3f}") + "\n\n"
                + pd.read_csv(OUT / k / "portfolio_summary.csv").to_string(index=False, float_format=lambda v: f"{v:.4f}") + "\n```", ""]
    return out


def write_tables(R: dict) -> None:
    dec, flags = decide(R)
    (OUT / "ges1_flags.json").write_text(json.dumps(flags, indent=1, ensure_ascii=False))
    stored = json.loads((OUT / "ges1_meta.json").read_text())
    head = ["# 复评 Matsubara 等 GES-1（自动生成）" + ("【合成数据演练，不是结果】" if SYNTH else ""), "",
            "预先登记：`notes/preregistration_ges1.md`，sha256 " + stored["prereg_sha256"] + "。运行时间：" + stored.get("run_at", "—") + "。",
            "作者的代码：提交号 d5439fe，三个文件的 git 校验值与登记一致；`run` 原样执行。括号内是 HAC t（10 阶）。", "",
            f"N = {N}，每天 78 个 5 分钟收益，N/m = {N / 78:.3f}，c(N, m) = {airm_scale(N, 78):.3f}。因检查不通过而没有运行的设定：" + ("无" if not stored.get("dropped") else "、".join(stored["dropped"])) + "。", ""]
    (OUT / "ges1_decision.md").write_text("\n".join(head + dec + report_only(R)))
    print("\n".join(head + dec))


def main() -> None:
    modes = [m for m in ("--synthetic", "--real", "--eval-only", "--from-losses") if m in sys.argv]
    if len(modes) != 1:
        raise SystemExit(__doc__)
    if modes[0] == "--from-losses":
        write_tables(pd.read_pickle(OUT / "ges1_losses.pkl"))
        return
    meta = check_files()
    D = synthetic_settings() if SYNTH else real_settings()
    for k, d in D.items():
        print(f"setting {k}: {d['assets']}, {d['checks']}", flush=True)
    bad = [k for k, d in D.items() if not d["checks"]["ok"]]
    D = {k: d for k, d in D.items() if k not in bad}
    if modes[0] != "--eval-only":
        if OUT.exists() and any(OUT.iterdir()):
            raise SystemExit(f"{OUT} is not empty: the run is done once; use --eval-only")
        OUT.mkdir(parents=True, exist_ok=True)
        meta["run_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        (OUT / "ges1_meta.json").write_text(json.dumps({**meta, "dropped": bad, "checks": {k: d["checks"] for k, d in D.items()}}, indent=1, ensure_ascii=False))
        with ProcessPoolExecutor(max_workers=3) as ex:
            for line in ex.map(run_authors, list(D.items())):
                print(line, flush=True)
    ns = authors_namespace()
    R = {k: evaluate(k, d, ns) for k, d in D.items()}
    pd.to_pickle(R, OUT / "ges1_losses.pkl")
    write_tables(R)


if __name__ == "__main__":
    main()
