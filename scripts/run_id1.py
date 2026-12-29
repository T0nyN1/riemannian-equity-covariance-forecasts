"""Intraday-proxy experiment ID-1 on A-share 1-minute data; pre-registered in
notes/preregistration_id1_intraday.md.

Usage: .venv/bin/python scripts/run_id1.py                # real data: build returns, compute, evaluate
       .venv/bin/python scripts/run_id1.py --eval-only
       .venv/bin/python scripts/run_id1.py --synthetic    # dry run on fake returns (results/id1_synthetic)
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rce import models, spd  # noqa: E402
from rce.baselines import har_drd_log, har_log_corrected  # noqa: E402
from rce.calibrated import Calibrated, normalised_path  # noqa: E402
from rce.cn_intraday import MINUTES, N_DAYS, PROC, SETS, build_intraday, kmin_returns, load_intraday, thinned_proxies  # noqa: E402
from rce.data import block_panel  # noqa: E402
from rce.evaluate import INTRINSIC, LOSSES  # noqa: E402
from rce.models import ALPHAS, GEOMETRIC, MonthlyModels  # noqa: E402
from rce.stats import hac_tstat  # noqa: E402
from rce.reduced import swap_level, swap_loss  # noqa: E402
from rce.theory import airm_scale  # noqa: E402

SYNTH = "--synthetic" in sys.argv
OUT = ROOT / "results" / ("id1_synthetic" if SYNTH else "id1_intraday")
CELLS = {"P10": (1, 2, 3, 5, 10, 15), "P30": (1, 2, 3, 5), "K30": (1, 2, 3, 5)}
COARSE = {"P10": 15, "P30": 5, "K30": 5}                 # coarsest frequency of each set (N/m = 0.625)
THIN = {("P10", 5): (3,), ("P10", 1): (5, 15), ("P30", 1): (5,), ("K30", 1): (5,)}
WIN, HAC, HAR_LAGS = 100, 10, (5, 22)
EUCL = ("harE_ew_pd", "harE_ew_sh", "harE", "harE_sh", "harLog_bc", "harChol", "harDRD", "ewmaE", "harDRD_log")
CAL = {"E": "calE", "LE": "calLE", "AI": "calAI", "BW": "calBW", "Tr": "calTr", "Det": "calDet"}
PAIRS = (("ewmaLE", "ewmaE", "le2"), ("gesAI", "ewmaE", "airm2"))
KEEP = ("ewmaE", "ewmaLE", "gesAI", "ewmaE_c")
LAB = {"le2": "LE²", "airm2": "AIRM²", "qlike": "QLIKE"}


def cell(a: str, k: int) -> str:
    return f"{a}@{k}"


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def synthetic_sets(raw: Path) -> None:
    """Fake one-minute returns: one factor, daily volatility clustering, U-shaped intraday volatility,
    fat tails. Only for the dry run."""
    raw.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    days = pd.bdate_range("2025-01-02", periods=N_DAYS)
    lv, x = np.empty(N_DAYS), 0.0
    for t in range(N_DAYS):
        x = 0.95 * x + 0.2 * rng.normal()
        lv[t] = x
    u = np.linspace(-1, 1, MINUTES)
    shape = 0.6 + 1.2 * u ** 2
    vol = (0.012 / np.sqrt(MINUTES)) * np.exp(lv)[:, None] * shape[None, :]            # (days, minutes)
    mkt = (vol * rng.standard_t(5, (N_DAYS, MINUTES)) / np.sqrt(5 / 3)).reshape(-1)
    for name, n in (("P10", 10), ("P30", 30), ("K30", 30)):
        beta = rng.uniform(0.7, 1.3, n)
        idio = vol.reshape(-1)[:, None] * rng.uniform(0.3, 0.9, n) * rng.standard_t(5, (N_DAYS * MINUTES, n)) / np.sqrt(5 / 3)
        df = pd.DataFrame(mkt[:, None] * beta + idio, index=np.repeat(days, MINUTES), columns=[f"{name}_{i}" for i in range(n)])
        df.to_parquet(raw / f"cn_intraday_{name}_1min.parquet")


# ---------------------------------------------------------------------------
# forecasts and losses for one cell
# ---------------------------------------------------------------------------
def compute(args: tuple) -> dict:
    a, k, r1 = args
    models.set_lags(HAR_LAGS)
    m = MINUTES // k
    panel = block_panel(kmin_returns(r1, k), m, anchor="start")
    panel.P = panel.P * m                                     # per-day sum of outer products
    P, M, N = panel.P, panel.P.shape[0], panel.P.shape[1]
    days = pd.DatetimeIndex(panel.months)
    base = {"name": cell(a, k), "set": a, "k": k, "m": m, "N": N, "c": airm_scale(N, m), "columns": panel.columns}
    bad = [s for s in range(M) if not spd.is_spd(P[s])]
    if bad:
        return {**base, "dropped": f"{len(bad)} 天的代理不是正定的，第一天是 {days[bad[0]].date()}"}
    t0 = time.time()
    c = base["c"]
    mm = MonthlyModels(panel, win=WIN)
    bases = {kk: mm.paths[kk] for kk in ("E", "LE", "AI", "BW")}
    bases["Tr"] = {al: normalised_path(P, al, "trace") for al in ALPHAS}
    bases["Det"] = {al: normalised_path(P, al, "det") for al in ALPHAS}
    cal = {kk: Calibrated(P, kk, WIN, base_paths=bases[kk]) for kk in CAL}
    origins = list(range(WIN + models.lag_hist(), M - 1))
    F: dict[str, list] = {}
    flags = mm.flags
    sel = {kk: [] for kk in ("E", "AI", "Det")}
    for t in origins:
        f = mm.forecast(t)
        f["ewmaE_c"], f["gesAI_c"], f["ewmaLE_c"] = c * f["ewmaE"], f["gesAI"] / c, f["ewmaLE"] / c
        for kk, lab in CAL.items():
            f[lab] = cal[kk].forecast(t)
        for kk in sel:
            sel[kk].append(cal[kk].select(t))
        f["harDRD_log"], rep = har_drd_log(P, t, WIN)
        if rep:
            flags["harDRD_log_repaired"] = flags.get("harDRD_log_repaired", 0) + 1
        f.update(har_log_corrected(mm.logP, P, t, WIN, c))
        for name, H in f.items():
            F.setdefault(name, []).append(H)
    names = [x for x in F if x != "harE_ew"]
    targets = [P[t + 1] for t in origins]
    L = {ln: {x: np.array([lf(H, X) for H, X in zip(F[x], targets)]) for x in names} for ln, lf in LOSSES.items()}
    T = {}
    for x in names:
        v = np.full(len(origins), np.nan)
        for i, (H, X) in enumerate(zip(F[x], targets)):
            if spd.is_spd(H):
                v[i] = np.trace(np.linalg.solve(H, X)) / N
        T[x] = v
    ldP = np.array([np.linalg.slogdet(X)[1] / N for X in targets])
    thin = {}
    for q in THIN.get((a, k), ()):
        ld = np.full(len(origins), np.nan)
        Lt = {ln: {x: np.full(len(origins), np.nan) for x in KEEP} for ln in ("le2", "airm2", "qlike")}
        nonpd = 0
        for i, t in enumerate(origins):
            TP = thinned_proxies(panel.R[panel.days_of(t + 1)], q)
            if not all(spd.is_spd(X) for X in TP):
                nonpd += 1
                continue
            ld[i] = np.mean([np.linalg.slogdet(X)[1] for X in TP]) / N
            for ln in Lt:
                for x in KEEP:
                    Lt[ln][x][i] = np.mean([LOSSES[ln](F[x][i], X) for X in TP])
        thin[q] = {"ld": ld, "L": Lt, "nonpd": nonpd}
    print(f"{base['name']}: N = {N}, m = {m}, {len(origins)} targets {days[origins[0] + 1].date()}..{days[origins[-1] + 1].date()}, "
          f"{time.time() - t0:.0f}s, flags {flags}", flush=True)
    return {**base, "origins": np.array(origins), "dates": days[np.array(origins) + 1], "L": L, "T": T, "ldP": ldP,
            "flags": flags, "sel": sel, "alpha_E": [mm.select_alpha("E", t) for t in origins], "thin": thin,
            "P": P, "F": {x: np.stack(F[x]) for x in KEEP}}


# ---------------------------------------------------------------------------
# evaluation helpers
# ---------------------------------------------------------------------------
def lv(u: dict, loss: str, model: str) -> np.ndarray:
    return u["L"][loss][model] / (u["N"] if loss in INTRINSIC else 1)


def tst(d) -> tuple[float, float, float, int]:
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 30:
        return (np.nan, np.nan, np.nan, len(d))
    mean, se, t = hac_tstat(d, lags=HAC)
    return float(mean), float(se), float(t), len(d)


def fmt(x: tuple) -> str:
    return "—" if not np.isfinite(x[2]) else f"{x[0]:+.4g} ({x[2]:+.2f})"


def d_loss(loss, a, b):
    return lambda u: lv(u, loss, a) - lv(u, loss, b)


def d_half(g):
    return lambda u: (u["L"]["qlike"][g + "_c"] - u["L"]["qlike"]["ewmaE"]) - 0.5 * (u["L"]["qlike"][g] - u["L"]["qlike"]["ewmaE"])


def d_pair(loss, a, b):
    """Coarse-minus-fine change of a loss difference; ctx = (coarse cell, fine cell)."""
    return lambda ctx: d_loss(loss, a, b)(ctx[0]) - d_loss(loss, a, b)(ctx[1])


def share(u: dict, g: str, corrected: str | None = None, q_corr: np.ndarray | None = None) -> float:
    """Share of the QLIKE gap Q[g] - Q[ewmaE] removed by a correction."""
    gap = np.nanmean(u["L"]["qlike"][g] - u["L"]["qlike"]["ewmaE"])
    qc = u["L"]["qlike"][corrected] if q_corr is None else q_corr
    return float(1 - np.nanmean(qc - u["L"]["qlike"]["ewmaE"]) / gap)


def rho(u: dict) -> tuple[float, float]:
    ldH = u["L"]["qlike"]["ewmaE"] - u["T"]["ewmaE"]
    return float(np.exp(np.mean(u["ldP"] - ldH))), float(np.mean(u["T"]["ewmaE"]))


def dof_ratio(N: int, m: int, q: int, d_obs: float) -> float:
    """phi such that a Wishart proxy with phi*m degrees of freedom shows the observed thinning drop."""
    if not np.isfinite(d_obs) or d_obs >= 0:
        return np.nan
    g = lambda phi: np.log(airm_scale(N, phi * m / q)) - np.log(airm_scale(N, phi * m)) - d_obs  # noqa: E731
    lo = q * (N - 1) / m * (1 + 1e-9) + 1e-9
    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(brentq(g, lo, 50.0))
    except ValueError:
        return np.nan


def decide(R: dict) -> tuple[list[str], dict]:
    out, flags = [], {}
    get = lambda a, k: R.get(cell(a, k))  # noqa: E731

    def test(key: str, title: str, rows: list, samples: list) -> None:
        cols = [c for c, _, _ in rows[0][1]]
        out.extend([f"## {title}", "", "| 比较 | 格子 | " + " | ".join(cols) + " | 结果 |", "|---|---|" + "---|" * (len(cols) + 1)])
        ok = {s: True for s, _, _ in samples}
        weak = True
        for label, specs in rows:
            for i, (s, ctx, thr) in enumerate(samples):
                cells, good = [], True
                for _, fn, direction in specs:
                    x = tst(fn(ctx)) if ctx is not None else (np.nan,) * 3 + (0,)
                    cells.append(fmt(x))
                    if direction:
                        good &= bool(np.isfinite(x[2]) and x[2] * direction >= thr)
                        if i == 0:
                            weak &= bool(np.isfinite(x[2]) and x[2] * direction >= 2.0)
                ok[s] &= good
                out.append(f"| {label} | {s} | " + " | ".join(cells) + f" | {'满足' if good else '不满足'} |")
        names = [s for s, _, _ in samples]
        primary, confirmed = ok[names[0]], all(ok[s] for s in names[1:])
        verdict = ("确认" if confirmed else "主格子成立，确认不完整") if primary else ("方向一致，未达门槛" if weak else "未确认")
        flags[key] = {"primary": primary, "confirmed": confirmed, "weak": weak, "verdict": verdict, "by_sample": ok}
        out.extend(["", f"**{key}：{verdict}**（" + "；".join(f"{s} {'✓' if ok[s] else '✗'}" for s in names) + "）", ""])

    hi = [("主：P30@5", get("P30", 5), 3.0), ("确认：P10@15", get("P10", 15), 2.0), ("确认：K30@5", get("K30", 5), 2.0)]
    test("I1", "I1 度量反转在 N/m = 0.63 的日内代理下出现（负值表示前一个方法损失更小）",
         [(f"{g} − {e}", [(f"{LAB[own]}/N 差 (t)", d_loss(own, g, e), -1), ("QLIKE 差 (t)", d_loss("qlike", g, e), +1)]) for g, e, own in PAIRS]
         + [("c·ewmaE − ewmaE", [("AIRM²/N 差 (t)", d_loss("airm2", "ewmaE_c", "ewmaE"), -1), ("QLIKE 差 (t)", d_loss("qlike", "ewmaE_c", "ewmaE"), +1)])],
         hi)
    test("I2", "I2 偏差机制（harLog_bc − harLog）",
         [("harLog_bc − harLog", [("QLIKE 差 (t)", d_loss("qlike", "harLog_bc", "harLog"), -1), ("LE²/N 差 (t)", d_loss("le2", "harLog_bc", "harLog"), +1)])], hi)
    test("I3", "I3 闭式系数解释一半以上的差距：(Q[g/c] − Q[ewmaE]) − 0.5·(Q[g] − Q[ewmaE])",
         [(g, [("差 (t)", d_half(g), -1), ("原差距 Q[g] − Q[ewmaE] (t)，只报告", d_loss("qlike", g, "ewmaE"), 0),
               ("修正后差距 Q[g/c] − Q[ewmaE] (t)，只报告", d_loss("qlike", g + "_c", "ewmaE"), 0)]) for g in ("gesAI", "ewmaLE")], hi)
    out += ["消掉的比例：" + "；".join(f"{s.split('：')[1]}，{g}：{share(u, g, g + '_c'):.0%}" for s, u, _ in hi if u is not None
                                 for g in ("gesAI", "ewmaLE")) + "。", ""]
    both = lambda a: None if get(a, COARSE[a]) is None or get(a, 1) is None else (get(a, COARSE[a]), get(a, 1))  # noqa: E731
    test("I4", "I4 代理越精确，扭曲越小（粗频率的孪生对损失差 − 1 分钟的孪生对损失差）",
         [(f"{g} − {e}", [(f"{LAB[own]}/N 的变化 (t)", d_pair(own, g, e), -1), ("QLIKE 的变化 (t)", d_pair("qlike", g, e), +1)]) for g, e, own in PAIRS],
         [("主：P10，15 分钟对 1 分钟", both("P10"), 3.0), ("确认：P30，5 分钟对 1 分钟", both("P30"), 2.0), ("确认：K30，5 分钟对 1 分钟", both("K30"), 2.0)])

    rows = []
    for u in R.values():
        s_star, s_q = rho(u)
        rows.append({"格子": u["name"], "N": u["N"], "m": u["m"], "N/m": u["N"] / u["m"], "c(N,m)": u["c"], "s*": s_star, "s_Q": s_q, "rho": s_star / s_q})
    a5 = pd.DataFrame(rows)
    port = a5[a5["格子"].str.startswith("P")]
    if len(port) > 2:
        x, y = np.log(port["c(N,m)"]), np.log(port["rho"])
        r = float(np.corrcoef(x, y)[0, 1])
        slope, icpt = (float(v) for v in np.polyfit(x, y, 1))
    else:
        r = slope = icpt = np.nan
    ok5 = bool(r >= 0.8 and (port["rho"] < 1).all())
    flags["I5"] = {"primary": ok5, "r": r, "slope": slope, "intercept": icpt}
    out += ["## I5 剂量–反应（次要）", "", "```\n" + a5.to_string(index=False, float_format=lambda v: f"{v:.4f}") + "\n```", "",
            f"P10 和 P30 的 {len(port)} 个格子上，log ρ 与 log c 的 Pearson 相关系数 {r:+.3f}；全部 ρ < 1：{'是' if (port['rho'] < 1).all() else '否'}。"
            f"log ρ 对 log c 回归：斜率 {slope:.2f}，截距 {icpt:+.3f}。", "", f"**I5：{'确认' if ok5 else '未确认'}**", ""]

    out += ["## HD-I 没有未修正的几何方法在 QLIKE 下胜过最好的欧氏方法", "",
            "| 格子 | QLIKE 最好的欧氏方法 | " + " | ".join(f"{g} 的 QLIKE 差 (t)" for g in GEOMETRIC) + " | 结果 |", "|---|---|" + "---|" * (len(GEOMETRIC) + 1)]
    hd = {}
    for u in R.values():
        q = {x: np.mean(u["L"]["qlike"][x]) for x in EUCL}
        q = {x: v for x, v in q.items() if np.isfinite(v)}
        best = min(q, key=q.get)
        ts = {g: tst(u["L"]["qlike"][g] - u["L"]["qlike"][best]) for g in GEOMETRIC}
        over = [g for g, x in ts.items() if np.isfinite(x[2]) and x[2] <= -3.0]
        hd[u["name"]] = {"best": best, "overturned_by": over}
        out.append(f"| {u['name']} | {best} | " + " | ".join(fmt(ts[g]) for g in GEOMETRIC) + f" | {'维持' if not over else '被推翻：' + '、'.join(over)} |")
    main_over = {k: v["overturned_by"] for k, v in hd.items() if k in ("P10@5", "P30@5") and v["overturned_by"]}
    any_over = {k: v["overturned_by"] for k, v in hd.items() if v["overturned_by"]}
    flags["HD"] = {"main_holds": not main_over, "all_hold": not any_over, "cells": hd}
    out += ["", f"**HD-I：5 分钟的两个格子{'维持' if not main_over else '被推翻（' + str(main_over) + '）'}；"
                f"全部格子{'维持' if not any_over else '中被推翻的有 ' + str(any_over)}**", ""]

    m_s = [("主：P10@5", get("P10", 5), 3.0), ("确认：P30@5", get("P30", 5), 2.0)]
    test("M1", "M1 calDet 胜过算术 EWMA（QLIKE）", [("calDet − ewmaE", [("QLIKE 差 (t)", d_loss("qlike", "calDet", "ewmaE"), -1)])], m_s)
    test("M2", "M2 calDet 胜过其他形状（QLIKE）",
         [(f"calDet − {x}", [("QLIKE 差 (t)", d_loss("qlike", "calDet", x), -1)]) for x in ("calE", "calAI")], m_s)
    return out, flags


def report_only(R: dict) -> list[str]:
    out = ["# 只报告的部分", ""]
    # every registered statistic in every cell
    rows = []
    half = lambda d, first: tst(d[: len(d) // 2] if first else d[len(d) // 2:])[2]  # noqa: E731
    comps = [("ewmaLE", "ewmaE", "le2"), ("ewmaLE", "ewmaE", "qlike"), ("gesAI", "ewmaE", "airm2"), ("gesAI", "ewmaE", "qlike"),
             ("ewmaE_c", "ewmaE", "airm2"), ("ewmaE_c", "ewmaE", "qlike"), ("harLog_bc", "harLog", "qlike"), ("harLog_bc", "harLog", "le2"),
             ("gesAI_c", "ewmaE", "qlike"), ("ewmaLE_c", "ewmaE", "qlike"), ("harLog", "ewmaE", "qlike"), ("harLog", "harE_sh", "qlike"),
             ("harAI", "harE_sh", "qlike"), ("gesBW", "ewmaE", "qlike"), ("calDet", "ewmaE", "qlike"), ("calE", "ewmaE", "qlike"),
             ("calAI", "ewmaE", "qlike"), ("calTr", "ewmaE", "qlike"), ("calDet", "calE", "qlike"), ("calDet", "calAI", "qlike"),
             ("calAI", "calE", "qlike"), ("harDRD_log", "ewmaE", "qlike"), ("harLog_bv", "harLog", "qlike"), ("harLog_c", "harLog", "qlike")]
    for u in R.values():
        for a, b, ln in comps:
            d = d_loss(ln, a, b)(u)
            x = tst(d)
            rows.append({"格子": u["name"], "比较": f"{a}-{b}", "损失": ln, "差": x[0], "t": x[2], "t_前半": half(d, True), "t_后半": half(d, False)})
    pr = pd.DataFrame(rows)
    pr.to_csv(OUT / "id1_pairs.csv", index=False)
    wide = pr.assign(key=pr["比较"] + " " + pr["损失"]).pivot(index="key", columns="格子", values="t").reindex(
        index=[f"{a}-{b} {ln}" for a, b, ln in comps], columns=list(R))
    out += ["## 各格子上成对比较的 t 值", "", "差的均值和前后两半的 t 在 `id1_pairs.csv`。", "",
            "```\n" + wide.to_string(float_format=lambda v: f"{v:+.2f}") + "\n```", ""]
    # shares removed
    sh = []
    for u in R.values():
        r = {"格子": u["name"], "c": u["c"], "gesAI 差距": np.nanmean(d_loss("qlike", "gesAI", "ewmaE")(u)), "gesAI/c 消掉": share(u, "gesAI", "gesAI_c"),
             "ewmaLE 差距": np.nanmean(d_loss("qlike", "ewmaLE", "ewmaE")(u)), "ewmaLE/c 消掉": share(u, "ewmaLE", "ewmaLE_c"),
             "harLog 差距": np.nanmean(d_loss("qlike", "harLog", "ewmaE")(u))}
        for lab, x in (("BV", "harLog_bv"), ("除以 c", "harLog_c"), ("迹之比", "harLog_bc")):
            r[f"harLog {lab} 消掉"] = share(u, "harLog", x)
        sh.append(r)
    out += ["## 修正消掉的 QLIKE 差距（相对 ewmaE；差距为负或接近零时比例没有意义）", "",
            "```\n" + pd.DataFrame(sh).to_string(index=False, float_format=lambda v: f"{v:+.3f}") + "\n```", ""]
    # thinning
    th, phi = [], {}
    for u in R.values():
        for q, t in u["thin"].items():
            d = float(np.nanmean(t["ld"] - u["ldP"]))
            pred = float(np.log(airm_scale(u["N"], u["m"] // q)) - np.log(airm_scale(u["N"], u["m"])))
            ph = dof_ratio(u["N"], u["m"], q, d)
            phi[(u["set"], u["k"], q)] = ph
            r = {"格子": u["name"], "q": q, "m → m/q": f"{u['m']} → {u['m'] // q}", "log det 下降/N": d, "闭式预测": pred, "有效自由度/名义": ph, "非正定天数": t["nonpd"]}
            for g, e, own in PAIRS:
                full = lv(u, own, g) - lv(u, own, e)
                thin = (t["L"][own][g] - t["L"][own][e]) / u["N"]
                r[f"{g}−{e} {LAB[own]}/N：完整"] = float(np.nanmean(full))
                r[f"{g}：抽稀"] = float(np.nanmean(thin))
                r[f"{g}：变化的 t"] = tst(thin - full)[2]
            r["QLIKE 孪生差的最大改变"] = float(np.nanmax(np.abs((t["L"]["qlike"]["gesAI"] - t["L"]["qlike"]["ewmaE"])
                                                        - (u["L"]["qlike"]["gesAI"] - u["L"]["qlike"]["ewmaE"]))))
            th.append(r)
    out += ["## 抽稀：频率不变，只改精度", "", "方向是数学上必然的，这里看的是幅度。", "",
            "```\n" + pd.DataFrame(th).to_string(index=False, float_format=lambda v: f"{v:+.4f}") + "\n```", ""]
    # effective degrees of freedom applied to I3 (post hoc, descriptive)
    eff = []
    for u in R.values():
        ph = phi.get((u["set"], 1, 5), np.nan)
        m_eff = ph * u["m"]
        if not np.isfinite(m_eff) or m_eff <= u["N"] - 1:
            eff.append({"格子": u["name"], "有效自由度": m_eff, "c_eff": np.nan})
            continue
        ce = airm_scale(u["N"], m_eff)
        r = {"格子": u["name"], "有效自由度": m_eff, "c": u["c"], "c_eff": ce}
        for g in ("gesAI", "ewmaLE"):
            qc = u["L"]["qlike"][g] - np.log(ce) + (ce - 1) * u["T"][g]
            r[f"{g}/c 消掉"], r[f"{g}/c_eff 消掉"] = share(u, g, g + "_c"), share(u, g, q_corr=qc)
        eff.append(r)
    out += ["## 用有效自由度重算闭式系数（事后量，只作描述）", "",
            "有效自由度取各资产组 1 分钟抽成 48 个时反推的比例，乘以各格子的 m。", "",
            "```\n" + pd.DataFrame(eff).to_string(index=False, float_format=lambda v: f"{v:.3f}") + "\n```", ""]
    # fixed forecasts from the 5-minute cell, proxies of every frequency
    fx = []
    for a in SETS:
        u5, u1 = R.get(cell(a, 5)), R.get(cell(a, 1))
        if u5 is None or u1 is None:
            continue
        tr1, ld1 = swap_level(u5, u1)
        tr1, ld1 = np.mean(tr1), ld1 / u5["N"]
        for k in CELLS[a]:
            uk = R.get(cell(a, k))
            if uk is None:
                continue
            trk, ldk = swap_level(u5, uk)
            r = {"资产组": a, "代理频率": k, "迹之比（对 1 分钟）": float(np.mean(trk) / tr1),
                 "log det 差/N（对 1 分钟）": float(np.mean(ldk / u5["N"] - ld1)),
                 "闭式预测": float(np.log(uk["c"]) - np.log(u1["c"]))}
            for g, e, own in PAIRS:
                for ln in (own, "qlike"):
                    d = swap_loss(u5, uk, ln, g) - swap_loss(u5, uk, ln, e)
                    x = tst(d / (u5["N"] if ln in INTRINSIC else 1))
                    r[f"{g}−{e} {LAB[ln]}"] = fmt(x)
            fx.append(r)
    out += ["## 固定预测、换代理（预测来自 5 分钟的格子）", "",
            "```\n" + pd.DataFrame(fx).to_string(index=False, float_format=lambda v: f"{v:+.4f}") + "\n```", ""]
    # per-cell loss tables
    summ = []
    for u in R.values():
        names = list(u["L"]["qlike"])
        tab = pd.DataFrame({ln: {x: np.nanmean(lv(u, ln, x)) for x in names} for ln in LOSSES})
        Tm = pd.Series({x: np.nanmean(u["T"][x]) for x in names})
        tab["best_scale"] = Tm
        tab["qlike_at_best_scale"] = pd.Series({x: np.nanmean(u["L"]["qlike"][x] - u["T"][x]) for x in names}) + 1 + np.log(Tm)
        tab["n_nan"] = pd.Series({x: int(np.isnan(u["L"]["qlike"][x]).sum()) for x in names})
        summ.append(tab.rename_axis("model").reset_index().assign(cell=u["name"]))
        selc = {kk: pd.Series(v).value_counts().head(2).to_dict() for kk, v in u["sel"].items()}
        out += [f"## {u['name']}（N = {u['N']}，m = {u['m']}，c = {u['c']:.4f}）", "",
                f"目标日 {len(u['origins'])} 个，{u['dates'][0].date()} 至 {u['dates'][-1].date()}。修复计数：{u['flags']}。", "",
                f"最常选的 (α, β)：{selc}；ewmaE 的 α：{pd.Series(u['alpha_E']).value_counts().head(3).to_dict()}。", "",
                "```\n" + tab.sort_values("qlike").to_string(float_format=lambda v: f"{v:.5g}") + "\n```", ""]
    pd.concat(summ, ignore_index=True).to_csv(OUT / "id1_summary.csv", index=False)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "id1_units.pkl"
    if "--eval-only" in sys.argv:
        R = pickle.loads(cache.read_bytes())
    else:
        src = None
        if SYNTH:
            src = OUT / "raw"
            synthetic_sets(src)
        elif not all((PROC / f"cn_intraday_{a}_1min.parquet").exists() for a in SETS):
            meta = build_intraday(intraday_ok=True)
            print("built:", {a: {"n": len(meta[a].get("members", meta[a].get("codes"))), "missing": meta[a]["missing"]} for a in SETS},
                  "K30 skipped before 30:", meta["K30"]["skipped_before_30"], "candidates:", meta["candidates"],
                  "without sector label:", meta["unlabeled"], flush=True)
        r1 = {a: load_intraday(a, intraday_ok=True, src=src) for a in SETS}
        for a, df in r1.items():
            print(f"{a}: {df.shape[0]} rows = {df.shape[0] // MINUTES} days x {MINUTES}, {df.shape[1]} assets, missing {int(df.isna().sum().sum())}", flush=True)
        jobs = [(a, k, r1[a]) for a, ks in CELLS.items() for k in ks]
        with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as ex:
            res = list(ex.map(compute, jobs))
        R = {r["name"]: r for r in res}
        cache.write_bytes(pickle.dumps(R))
    dropped = {k: u["dropped"] for k, u in R.items() if "dropped" in u}
    R = {k: u for k, u in R.items() if "dropped" not in u}
    dec, flags = decide(R)
    head = ["# 日内代理实验 ID-1（自动生成）" + ("【合成数据演练，不是结果】" if SYNTH else ""), "",
            "预先登记：`notes/preregistration_id1_intraday.md`。损失差后面括号内是 HAC t（10 阶）。", "",
            "格子：" + "；".join(f"{k}（N = {u['N']}，m = {u['m']}，c = {u['c']:.3f}）" for k, u in R.items()) + "。",
            "剔除的格子：" + ("无" if not dropped else "；".join(f"{k}：{v}" for k, v in dropped.items())) + "。", "",
            "| 检验 | 结论 |", "|---|---|"]
    for h in ("I1", "I2", "I3", "I4", "M1", "M2"):
        head.append(f"| {h} | {flags[h]['verdict']} |")
    head += [f"| I5（次要） | {'确认' if flags['I5']['primary'] else '未确认'}（r = {flags['I5']['r']:+.3f}） |",
             f"| HD-I | 5 分钟格子{'维持' if flags['HD']['main_holds'] else '被推翻'}；全部格子{'维持' if flags['HD']['all_hold'] else '有被推翻的'} |", ""]
    text = "\n".join(head + dec + report_only(R))
    (OUT / "id1_decision.md").write_text(text)
    print("\n".join(head + dec))


if __name__ == "__main__":
    main()
