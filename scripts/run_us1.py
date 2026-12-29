"""US intraday-proxy test US-1 (notes/preregistration_us1.md).

Input: the 1023 daily realized covariance matrices of 50 US stocks published with Bucci, Palma &
Zhang (data/raw/bucci_geohar/ytest.RData). None of their forecasts is used here. The sampling
frequency is unknown, so c(N, m) is not available; level corrections use a trailing past-only mean.

Run:  .venv/bin/python scripts/run_us1.py --synthetic     dry run on simulated data
      .venv/bin/python scripts/run_us1.py                 the single registered run
      .venv/bin/python scripts/run_us1.py --eval-only     rebuild the tables from stored losses
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import hashlib  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from rce import models, spd  # noqa: E402
from rce.baselines import har_drd_log, har_log_corrected  # noqa: E402
from rce.calibrated import Calibrated, normalised_path  # noqa: E402
from rce.evaluate import LOSSES  # noqa: E402
from rce.models import ALPHAS, GEOMETRIC, MonthlyModels, smooth_path  # noqa: E402
from rce.stats import hac_tstat  # noqa: E402

PREREG = ROOT / "notes" / "preregistration_us1.md"
WIN, HAC, HAR_LAGS, KAPPA_WIN, WORKERS = 100, 10, (5, 22), 100, 8
EUCL = ("harE_ew_pd", "harE_ew_sh", "harE", "harE_sh", "harLog_bc", "harChol", "harDRD", "harDRD_log", "ewmaE")
CAL = {"E": "calE", "LE": "calLE", "AI": "calAI", "BW": "calBW", "Tr": "calTr", "Det": "calDet"}
TWINS = (("ewmaLE", "ewmaE", "le2"), ("gesAI", "ewmaE", "airm2"))
COMPS = [("ewmaLE", "ewmaE"), ("gesAI", "ewmaE"), ("gesBW", "ewmaE"), ("harLog", "ewmaE"), ("harLog", "harE_sh"), ("harAI", "harE_sh"),
         ("harLog_bc", "harLog"), ("harLog_bv", "harLog"), ("harDRD_log", "ewmaE"), ("calDet", "ewmaE"), ("calE", "ewmaE"),
         ("calAI", "ewmaE"), ("calTr", "ewmaE"), ("calDet", "calE"), ("calDet", "calAI"), ("calAI", "calE"), ("calDet", "harDRD_log")]


# ---------------------------------------------------------------------------
# forecasts
# ---------------------------------------------------------------------------
def score(F: dict, P: np.ndarray, targets: np.ndarray) -> dict:
    """Per-target losses, tr(H^-1 P)/N, log det H/N and log tr H for each model."""
    out = {}
    N = P.shape[1]
    for name, Hs in F.items():
        r = {ln: np.array([lf(H, P[s]) for H, s in zip(Hs, targets)]) for ln, lf in LOSSES.items()}
        ok = [spd.is_spd(H) for H in Hs]
        r["q"] = np.array([np.trace(np.linalg.solve(H, P[s])) / N if g else np.nan for H, s, g in zip(Hs, targets, ok)])
        r["ld"] = np.array([np.linalg.slogdet(H)[1] / N if g else np.nan for H, g in zip(Hs, ok)])
        r["ltr"] = np.array([np.log(np.trace(H)) for H in Hs])
        out[name] = r
    return out


def ladder_chunk(args: tuple) -> tuple[list, dict, dict]:
    P, origins = args
    models.set_lags(HAR_LAGS)
    mm = MonthlyModels(SimpleNamespace(P=P), win=WIN)
    F: dict[str, list] = {}
    for t in origins:
        f = mm.forecast(t)
        f["harDRD_log"], rep = har_drd_log(P, t, WIN)
        if rep:
            mm._flag("harDRD_log_repaired")
        f["harLog_bv"] = har_log_corrected(mm.logP, P, t, WIN, 1.0)["harLog_bv"]
        for k, H in f.items():
            F.setdefault(k, []).append(H)
    return origins, score(F, P, np.array(origins) + 1), mm.flags


def calibrated_kind(args: tuple) -> dict:
    P, kind, origins = args
    norm = {"Tr": "trace", "Det": "det"}.get(kind)
    base = {a: normalised_path(P, a, norm) if norm else smooth_path(P, a, kind) for a in ALPHAS}
    cal = Calibrated(P, kind, WIN, base_paths=base)
    return score({CAL[kind]: [cal.forecast(t) for t in origins]}, P, np.array(origins) + 1)


def compute(P: np.ndarray) -> dict:
    models.set_lags(HAR_LAGS)
    origins = list(range(WIN + models.lag_hist(), len(P) - 1))
    chunks = [list(c) for c in np.array_split(origins, WORKERS)]
    with ProcessPoolExecutor(WORKERS) as ex:
        cal = [ex.submit(calibrated_kind, (P, k, origins)) for k in CAL]
        lad = [ex.submit(ladder_chunk, (P, c)) for c in chunks]
        parts = [x.result() for x in lad]
        S = {m: {k: np.concatenate([p[1][m][k] for p in parts]) for k in parts[0][1][m]} for m in parts[0][1]}
        for x in cal:
            S.update(x.result())
    flags: dict[str, int] = {}
    for _, _, fl in parts:
        for k, v in fl.items():
            flags[k] = flags.get(k, 0) + v
    targets = np.array(origins) + 1
    return {"S": S, "targets": targets, "flags": flags, "N": P.shape[1],
            "ldP": np.array([np.linalg.slogdet(P[s])[1] / P.shape[1] for s in targets]), "trP": np.trace(P[targets], axis1=1, axis2=2)}


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
def loss(u: dict, ln: str, m: str) -> np.ndarray:
    return u["S"][m][ln] / (u["N"] if ln in ("le2", "airm2", "bw2") else 1)


def tst(d: np.ndarray) -> tuple[float, float]:
    mean, _, t = hac_tstat(d, HAC)
    return mean, t


def kappa(q: np.ndarray, win: int = KAPPA_WIN) -> np.ndarray:
    """kappa[i] = mean of q over the `win` targets before i (NaN for i < win)."""
    c = np.concatenate([[0.0], np.cumsum(q)])
    out = np.full(len(q), np.nan)
    out[win:] = (c[win:-1] - c[:-win - 1]) / win
    return out


def qlike_corrected(u: dict, m: str) -> np.ndarray:
    k = kappa(u["S"][m]["q"])
    return u["S"][m]["ld"] + np.log(k) + u["S"][m]["q"] / k


def level_share(u: dict, g: str, e: str = "ewmaE") -> tuple[np.ndarray, np.ndarray]:
    """(gap before, gap after) on the days where the correction exists."""
    after = qlike_corrected(u, g) - qlike_corrected(u, e)
    keep = np.isfinite(after)
    return (loss(u, "qlike", g) - loss(u, "qlike", e))[keep], after[keep]


def grade(pairs: list[tuple[float, int]]) -> str:
    """pairs: (t, required sign). All must reach 3; all beyond 2 is 'direction only'."""
    if all(t * s >= 3 for t, s in pairs):
        return "确认"
    return "方向一致，未达门槛" if all(t * s >= 2 for t, s in pairs) else "未确认"


def decide(u: dict) -> dict:
    d = lambda ln, a, b: tst(loss(u, ln, a) - loss(u, ln, b))  # noqa: E731
    out = {}
    u1 = {f"{g}-{e}": {own: d(own, g, e), "qlike": d("qlike", g, e)} for g, e, own in TWINS}
    out["U1"] = {"detail": u1, "verdict": grade([p for (g, e, own) in TWINS for p in ((u1[f"{g}-{e}"][own][1], -1), (u1[f"{g}-{e}"]["qlike"][1], 1))])}
    u2 = {"qlike": d("qlike", "harLog_bc", "harLog"), "le2": d("le2", "harLog_bc", "harLog")}
    out["U2"] = {"detail": u2, "verdict": grade([(u2["qlike"][1], -1), (u2["le2"][1], 1)])}
    u3 = {}
    for g, e, _ in TWINS:
        b, a = level_share(u, g, e)
        u3[g] = {"before": tst(b), "after": tst(a), "after-half": tst(a - 0.5 * b), "share_removed": float(1 - a.mean() / b.mean()), "days": len(a)}
    applicable = all(u1[f"{g}-{e}"]["qlike"][1] >= 3 for g, e, _ in TWINS)
    out["U3"] = {"detail": u3, "verdict": grade([(x["after-half"][1], -1) for x in u3.values()]) if applicable else "不适用（U1 的 QLIKE 部分不成立）"}
    x = d("qlike", "calDet", "ewmaE")
    out["U4"] = {"detail": x, "verdict": grade([(x[1], -1)])}
    x = d("qlike", "calAI", "calE")
    out["U5"] = {"detail": x, "verdict": "几何形状更好" if x[1] <= -3 else "几何形状更差" if x[1] >= 3 else "没有发现差别（不等于等价）"}
    means = {m: float(np.mean(loss(u, "qlike", m))) for m in EUCL}
    best = min((m for m in means if np.isfinite(means[m])), key=means.get)
    ts = {g: d("qlike", g, best) for g in GEOMETRIC}
    out["HD-U"] = {"detail": {"best_euclidean": best, **ts}, "verdict": "维持" if not any(t[1] <= -3 for t in ts.values()) else "被推翻：" + "、".join(g for g, t in ts.items() if t[1] <= -3)}
    return out


def report(u: dict, dec: dict) -> str:
    f = lambda x: f"{x[0]:+.4g} ({x[1]:+.2f})"  # noqa: E731
    L = ["| 检验 | 结论 |", "|---|---|"] + [f"| {k} | {v['verdict']} |" for k, v in dec.items()] + [""]
    L += ["## U1 度量反转", "", "| 比较 | 自己的内蕴损失/N 差 (t) | QLIKE 差 (t) |", "|---|---|---|"]
    L += [f"| {g} − {e} | {own} {f(dec['U1']['detail'][f'{g}-{e}'][own])} | {f(dec['U1']['detail'][f'{g}-{e}']['qlike'])} |" for g, e, own in TWINS]
    L += ["", "## U2 harLog_bc − harLog", "", f"QLIKE {f(dec['U2']['detail']['qlike'])}；LE²/N {f(dec['U2']['detail']['le2'])}", ""]
    L += ["## U3 水平解释多少", "", "| 几何方法 | 修正前差距 (t) | 修正后差距 (t) | 修正后 − 一半 (t) | 消掉 | 天数 |", "|---|---|---|---|---|---|"]
    L += [f"| {g} | {f(x['before'])} | {f(x['after'])} | {f(x['after-half'])} | {x['share_removed']:.0%} | {x['days']} |" for g, x in dec["U3"]["detail"].items()]
    L += ["", f"## U4 calDet − ewmaE（QLIKE）：{f(dec['U4']['detail'])}", "", f"## U5 calAI − calE（QLIKE）：{f(dec['U5']['detail'])}", ""]
    b = dec["HD-U"]["detail"]
    L += [f"## HD-U 对最好的欧氏方法 {b['best_euclidean']}（QLIKE）", "", "；".join(f"{g} {f(b[g])}" for g in GEOMETRIC), ""]
    # report-only
    M = [m for m in u["S"] if m != "harE_ew"]
    tab = pd.DataFrame({ln: {m: float(np.mean(loss(u, ln, m))) for m in M} for ln in ("qlike", "frob2", "le2", "airm2", "bw2")})
    for ln in ("qlike", "frob2", "le2", "airm2"):
        tab["rank_" + ln] = tab[ln].rank()
    tab["s_star"] = [float(np.exp(np.mean(u["ldP"] - u["S"][m]["ld"]))) for m in M]
    tab["s_Q"] = [float(np.mean(u["S"][m]["q"])) for m in M]
    tab["rho"] = tab["s_star"] / tab["s_Q"]
    tab["trace_ratio"] = [float(np.mean(np.exp(u["S"][m]["ltr"])) / np.mean(u["trP"])) for m in M]
    L += ["## 只报告：各方法的平均损失", "", "`rho` ≤ 1 恒成立，不是证据。", "", "```", tab.sort_values("qlike").to_string(float_format=lambda v: f"{v:.4g}"), "```", ""]
    T, half = len(u["targets"]), len(u["targets"]) // 2
    calm = u["trP"] <= np.quantile(u["trP"], 0.99)
    rows = []
    for a, e in COMPS:
        r = {"比较": f"{a}-{e}"}
        for ln in ("qlike", "frob2", "le2", "airm2"):
            r["t_" + ln] = tst(loss(u, ln, a) - loss(u, ln, e))[1]
        x = loss(u, "qlike", a) - loss(u, "qlike", e)
        r |= {"QLIKE差": x.mean(), "t_前半": tst(x[:half])[1], "t_后半": tst(x[half:])[1], "t_去掉最大1%": tst(x[calm])[1]}
        rows.append(r)
    pairs = pd.DataFrame(rows)
    L += [f"## 只报告：成对比较（{T} 个目标日）", "", "```", pairs.to_string(index=False, float_format=lambda v: f"{v:+.3g}"), "```", "",
          "修补次数：" + str(u["flags"]), ""]
    return "\n".join(L)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def synthetic(N: int = 50, T: int = 330, m: int = 78, seed: int = 1) -> np.ndarray:
    """Wishart proxies around a covariance matrix with persistent volatilities and one slow factor."""
    g = np.random.default_rng(seed)
    beta, lv, out = 0.6 + 0.5 * g.random(N), np.zeros(N), []
    mkt = 0.0
    for _ in range(T):
        mkt = 0.97 * mkt + 0.15 * g.standard_normal()
        lv = 0.95 * lv + 0.12 * g.standard_normal(N)
        S = np.exp(mkt) * np.outer(beta, beta) + np.diag(np.exp(lv))
        Z = g.standard_normal((m, N)) @ np.linalg.cholesky(S).T
        out.append(Z.T @ Z / m)
    return np.stack(out)


def main() -> None:
    synth, ev = "--synthetic" in sys.argv, "--eval-only" in sys.argv
    out = ROOT / "results" / ("us1_synthetic" if synth else "us1")
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "us1_losses.pkl"
    if ev:
        u = pickle.loads(cache.read_bytes())
    else:
        if cache.exists() and not synth:
            raise SystemExit("US-1 has already been run once; use --eval-only")
        if synth:
            P = synthetic()
        else:
            if not PREREG.exists():
                raise SystemExit("pre-registration missing")
            from precheck_bucci import load_rdata, unvech
            P = unvech(load_rdata()[0])
        t0 = time.time()
        u = compute(P)
        u["prereg_sha256"] = hashlib.sha256(PREREG.read_bytes()).hexdigest()
        u["run_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        cache.write_bytes(pickle.dumps(u))
        print(f"{P.shape}, {len(u['targets'])} targets, {time.time() - t0:.0f}s", flush=True)
    text = "\n".join(["# 美股日内代理检验 US-1（自动生成）" + ("【合成数据演练，不是结果】" if synth else ""), "",
                      f"登记：`notes/preregistration_us1.md`（sha256 {u['prereg_sha256'][:16]}…），运行于 {u['run_at']}。括号内是 HAC t（10 阶）。", "", report(u, decide(u))])
    (out / "us1_decision.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
