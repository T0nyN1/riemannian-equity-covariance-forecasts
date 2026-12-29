"""Confirmatory test CF-1 on all unseen US portfolio data; pre-registered in
notes/preregistration_cf1.md.

Usage: .venv/bin/python scripts/run_cf1.py                # real data, compute + evaluate
       .venv/bin/python scripts/run_cf1.py --eval-only
       .venv/bin/python scripts/run_cf1.py --synthetic    # dry run on fake files (results/cf1_synthetic)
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rce import spd  # noqa: E402
from rce.baselines import DccNl, har_drd_log, har_log_corrected  # noqa: E402
from rce.calibrated import Calibrated, normalised_path  # noqa: E402
from rce.data import FRENCH_FILES, block_panel, load_french, realized_proxy  # noqa: E402
from rce.evaluate import INTRINSIC, LOSSES, gmv_backtest  # noqa: E402
from rce.models import ALPHAS, EUCLIDEAN, GEOMETRIC, MonthlyModels, daily_forecasts  # noqa: E402
from rce.stats import hac_tstat  # noqa: E402
from rce.theory import airm_scale  # noqa: E402

SYNTH = "--synthetic" in sys.argv
OUT = ROOT / "results" / ("cf1_synthetic" if SYNTH else "cf1")
DATA_START = "1926-07-01"
SEEN_START, POST_START = pd.Timestamp("1963-07-01"), pd.Timestamp("2007-01-01")
CONFIGS = {
    "U5": ("ind5", 21, 120, "F21"), "U10": ("ind10", 21, 120, "F21"), "U12": ("ind12", 21, 120, "F21"),
    "Q17": ("ind17", 63, 40, "F63"), "Q25": ("me_bm25", 63, 40, "F63"),
    "Q30": ("ind30", 63, 40, "F63"), "Q49": ("ind49", 63, 40, "F63"),
}
LAGS = {"F21": 6, "F63": 4}
SCALES = tuple(np.round(np.arange(0.30, 1.3001, 0.05), 2))
COSTS = (5.0, 10.0, 20.0)
COST = 10.0
PPY = 252
EUCL = EUCLIDEAN + ("dccnl", "harDRD_log")
CORRECTED = ("gesAI_c", "ewmaLE_c", "harLog_c", "harLog_bv", "calAI", "calLE", "calBW", "calDet")
CAL = {"E": "calE", "LE": "calLE", "AI": "calAI", "BW": "calBW", "Tr": "calTr", "Det": "calDet"}
PAIRS = (("ewmaLE", "ewmaE", "le2"), ("gesAI", "ewmaE", "airm2"))
LAB = {"le2": "LE²", "airm2": "AIRM²"}
DELTA = 0.010


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def synthetic_files(raw: Path) -> None:
    """Fake files with the shape of the real ones (factor structure, volatility clustering,
    leading missing values in two files). Only for the dry run."""
    raw.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    dates = pd.bdate_range(DATA_START, "2026-09-30")
    T = len(dates)
    lv = np.empty(T)
    x = 0.0
    for t in range(T):
        x = 0.985 * x + 0.12 * rng.normal()
        lv[t] = x
    vol = 0.008 * np.exp(lv)
    mkt = vol * rng.standard_t(6, T) / np.sqrt(1.5)
    for name, n in (("ind5", 5), ("ind10", 10), ("ind12", 12), ("ind17", 17), ("ind30", 30), ("ind49", 49), ("me_bm25", 25)):
        beta = rng.uniform(0.6, 1.4, n)
        idio = vol[:, None] * rng.uniform(0.4, 1.0, n) * rng.standard_t(6, (T, n)) / np.sqrt(1.5)
        df = pd.DataFrame(np.round(mkt[:, None] * beta + idio, 4), index=dates, columns=[f"a{i}" for i in range(n)])
        if name == "ind49":
            df.iloc[:9000, :6] = np.nan
        if name == "me_bm25":
            df.iloc[1000:1100, 3] = np.nan
        df.to_parquet(raw / f"{name}_daily.parquet")


def load_all(raw: Path | None) -> dict[str, pd.DataFrame]:
    dfs = {f: load_french(f, confirm_ok=True, raw=raw).loc[DATA_START:] for f in FRENCH_FILES}
    common = None
    for df in dfs.values():
        common = df.index if common is None else common.intersection(df.index)
    out = {}
    for f, df in dfs.items():
        df = df.loc[common]
        bad = df.columns[df.isna().any()]
        out[f] = df.drop(columns=bad)
        print(f"{f}: {len(df)} days {df.index[0].date()}..{df.index[-1].date()}, dropped {len(bad)} columns "
              f"with missing values {list(bad)}, N = {out[f].shape[1]}", flush=True)
    return out


# ---------------------------------------------------------------------------
# forecasts and losses for one setting
# ---------------------------------------------------------------------------
def compute(args: tuple) -> dict:
    name, rets, m, win, fam = args
    panel = block_panel(rets, m, anchor="start")
    P, M, N = panel.P, panel.P.shape[0], panel.P.shape[1]
    starts, ends = panel.dates[::m][:M], pd.DatetimeIndex(panel.months)
    base = {"name": name, "fam": fam, "m": m, "win": win, "N": N, "columns": panel.columns}
    bad = [s for s in range(M) if not spd.is_spd(P[s])]
    if bad:
        return {**base, "dropped": f"{len(bad)} 个区块的代理不是正定的，第一个结束于 {ends[bad[0]].date()}"}
    t0 = time.time()
    c = airm_scale(N, m)
    mm = MonthlyModels(panel, win=win)
    bases = {k: mm.paths[k] for k in ("E", "LE", "AI", "BW")}
    bases["Tr"] = {a: normalised_path(P, a, "trace") for a in ALPHAS}
    bases["Det"] = {a: normalised_path(P, a, "det") for a in ALPHAS}
    cal = {k: Calibrated(P, k, win, base_paths=bases[k]) for k in CAL}
    dcc = DccNl(panel, horizon=m)
    origins = list(range(win + 11, M - 1))
    F: dict[str, list] = {}
    flags = mm.flags
    sel = {k: [] for k in ("E", "AI")}
    for t in origins:
        f = {**daily_forecasts(panel, t), **mm.forecast(t)}
        f["ewmaE_c"], f["gesAI_c"], f["ewmaLE_c"] = c * f["ewmaE"], f["gesAI"] / c, f["ewmaLE"] / c
        for k, lab in CAL.items():
            f[lab] = cal[k].forecast(t)
        for k in sel:
            sel[k].append(cal[k].select(t))
        f["dccnl"] = dcc.forecast(t)
        f["harDRD_log"], rep = har_drd_log(P, t, win)
        if rep:
            flags["harDRD_log_repaired"] = flags.get("harDRD_log_repaired", 0) + 1
        f.update(har_log_corrected(mm.logP, P, t, win, c))
        for k, H in f.items():
            F.setdefault(k, []).append(H)
    t_fc = time.time() - t0
    models = [k for k in F if k != "harE_ew"]
    targets = [P[t + 1] for t in origins]
    nd = int(np.ceil(2 * m / 3))
    degraded = [realized_proxy(panel.R[panel.days_of(t + 1)[:nd]]) for t in origins]
    tab = lambda tg: {ln: {k: np.array([lf(H, X) for H, X in zip(F[k], tg)]) for k in models}  # noqa: E731
                      for ln, lf in LOSSES.items()}
    L, Ld = tab(targets), tab(degraded)
    Ls = {ln: {s: np.array([lf(s * H, X) for H, X in zip(F["ewmaE"], targets)]) for s in SCALES}
          for ln, lf in LOSSES.items() if ln != "frob2"}
    # trace term tr(H^-1 P)/N of QLIKE, for the best constant rescaling of each method
    T = {}
    for k in models:
        v = np.full(len(origins), np.nan)
        for i, (H, X) in enumerate(zip(F[k], targets)):
            if spd.is_spd(H):
                v[i] = np.trace(np.linalg.solve(H, X)) / N
        T[k] = v
    ldP = np.array([np.linalg.slogdet(X)[1] / N for X in targets])
    R_hold = [panel.R[panel.days_of(t + 1)] for t in origins]
    gmv = {}
    for k in models:
        Hs = np.stack(F[k])
        if not all(spd.is_spd(H) for H in Hs):
            continue
        g = gmv_backtest(R_hold, Hs, cost_bps=COST)
        gmv[k] = {"net": g["net"].astype(np.float32), "turnover": g["turnover"],
                  "sd_other": {cc: float(gmv_backtest(R_hold, Hs, cost_bps=cc)["net"].std()) for cc in COSTS if cc != COST}}
    blocks = np.array(origins) + 1
    print(f"{name}: N = {N}, {len(origins)} origins, targets {starts[blocks[0]].date()}..{ends[blocks[-1]].date()}, "
          f"forecasts {t_fc:.0f}s, total {time.time() - t0:.0f}s, flags {flags}", flush=True)
    return {**base, "c": c, "blocks": blocks, "start": starts[blocks], "end": ends[blocks], "L": L, "Ld": Ld, "Ls": Ls,
            "T": T, "ldP": ldP, "gmv": gmv, "flags": flags, "sel": sel, "dcc": np.array(dcc.params),
            "alpha_E": [mm.select_alpha("E", t) for t in origins]}


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
def mask(u: dict, which: str) -> np.ndarray:
    pre, post = u["end"] < SEEN_START, u["start"] >= POST_START
    seen = (u["start"] >= SEEN_START) & (u["end"] < POST_START)
    return {"fresh": pre | post, "pre": pre, "post": post, "old": seen}[which]


def lv(u: dict, tab: str, loss: str, model: str) -> np.ndarray:
    return u[tab][loss][model] / (u["N"] if loss in INTRINSIC else 1)


def pool(R: dict, cfgs, fn, which: str = "fresh") -> pd.Series:
    """Equal-weighted mean across settings, target block by target block."""
    parts = [pd.Series(fn(R[k]), index=R[k]["blocks"])[mask(R[k], which)] for k in cfgs]
    return pd.concat(parts).groupby(level=0).mean().sort_index().dropna()


def tstat(s: pd.Series, lags: int) -> tuple[float, float, float, int]:
    if len(s) < 10:
        return (np.nan, np.nan, np.nan, len(s))
    mean, se, t = hac_tstat(s.to_numpy(), lags=lags)
    return float(mean), float(se), float(t), len(s)


def fmt(x: tuple) -> str:
    return "—" if not np.isfinite(x[2]) else f"{x[0]:+.4g} ({x[2]:+.2f})"


def d_loss(loss, a, b, tab="L"):
    return lambda u: lv(u, tab, loss, a) - lv(u, tab, loss, b)


def d_did(loss, a, b):
    return lambda u: (lv(u, "Ld", loss, a) - lv(u, "Ld", loss, b)) - (lv(u, "L", loss, a) - lv(u, "L", loss, b))


def d_half(g):
    q = "qlike"
    return lambda u: (u["L"][q][g + "_c"] - u["L"][q]["ewmaE"]) - 0.5 * (u["L"][q][g] - u["L"][q]["ewmaE"])


def decide(R: dict) -> tuple[list[str], dict]:
    fam = {f: [k for k in R if R[k]["fam"] == f] for f in LAGS}
    holdout = [k for k in ("U10", "U12") if k in R]
    out, flags = [], {}
    samples = {"主：F21 新鲜": (fam["F21"], "fresh", 6, 3.0), "确认一：F63 新鲜": (fam["F63"], "fresh", 4, 2.0),
               "确认二：U10、U12 在 2007 年以后": (holdout, "post", 6, 2.0)}

    def test(key: str, title: str, rows: list, use=("主：F21 新鲜", "确认一：F63 新鲜", "确认二：U10、U12 在 2007 年以后"),
             drop: dict | None = None) -> None:
        cols = [c for c, _, _ in rows[0][1]]
        out.extend([f"## {title}", "", "| 比较 | 样本 | " + " | ".join(cols) + " | 结果 |", "|---|---|" + "---|" * (len(cols) + 1)])
        ok_all = {s: True for s in use}
        for label, specs in rows:
            for s in use:
                cfgs, which, lags, thr = samples[s]
                cfgs = [k for k in cfgs if k not in (drop or {}).get(s, ())]
                cells, ok = [], True
                for _, fn, direction in specs:
                    x = tstat(pool(R, cfgs, fn, which), lags)
                    cells.append(fmt(x))
                    if direction:
                        ok &= bool(np.isfinite(x[2]) and x[2] * direction >= thr)
                ok_all[s] &= ok
                out.append(f"| {label} | {s} | " + " | ".join(cells) + f" | {'满足' if ok else '不满足'} |")
        names = list(use)
        flags[key] = {"primary": ok_all[names[0]], "confirmed": all(ok_all[s] for s in names[1:]), "by_sample": ok_all}
        v = flags[key]
        verdict = "确认" if v["primary"] and v["confirmed"] else ("主检验成立，确认不完整" if v["primary"] else "未确认")
        out.extend(["", f"**{key}：{verdict}**（" + "；".join(f"{s} {'✓' if ok_all[s] else '✗'}" for s in names) + "）", ""])

    out += ["# A 部分：评价扭曲", ""]
    test("A1", "A1 度量反转（几何 − 欧氏孪生；负值表示几何方法损失更小）",
         [(f"{g} − {e}", [(f"{LAB[own]}/N 差 (t)", d_loss(own, g, e), -1), ("QLIKE 差 (t)", d_loss("qlike", g, e), +1),
                         ("Frobenius² 差 (t)，只报告", d_loss("frob2", g, e), 0)]) for g, e, own in PAIRS])
    test("A2", "A2 偏差机制（harLog_bc − harLog）",
         [("harLog_bc − harLog", [("QLIKE 差 (t)", d_loss("qlike", "harLog_bc", "harLog"), -1),
                                  ("LE²/N 差 (t)", d_loss("le2", "harLog_bc", "harLog"), +1)])])
    test("A3", "A3 闭式预测（c(N, m)·ewmaE − ewmaE）",
         [("c·ewmaE − ewmaE", [("AIRM²/N 差 (t)", d_loss("airm2", "ewmaE_c", "ewmaE"), -1),
                               ("QLIKE 差 (t)", d_loss("qlike", "ewmaE_c", "ewmaE"), +1)])])
    test("A4", "A4 噪声越大扭曲越大（退化代理下的孪生对差 − 完整代理下的孪生对差；Q49 不参加）",
         [(f"{g} − {e}", [(f"{LAB[own]}/N 的变化 (t)", d_did(own, g, e), -1), ("QLIKE 的变化 (t)，只报告", d_did("qlike", g, e), 0)])
          for g, e, own in PAIRS], drop={"确认一：F63 新鲜": ("Q49",)})

    # A5 dose-response
    rows = []
    for k, u in R.items():
        mk = mask(u, "fresh")
        ldH = u["L"]["qlike"]["ewmaE"] - u["T"]["ewmaE"]
        rows.append({"设定": k, "N": u["N"], "m": u["m"], "N/m": u["N"] / u["m"], "c(N,m)": u["c"],
                     "s*": float(np.exp(np.mean((u["ldP"] - ldH)[mk])))})
    a5 = pd.DataFrame(rows)
    r = float(np.corrcoef(np.log(a5["s*"]), np.log(a5["c(N,m)"]))[0, 1]) if len(a5) > 2 else np.nan
    ok5 = bool(r >= 0.8 and (a5["s*"] < 1).all())
    flags["A5"] = {"primary": ok5, "r": r}
    out += ["## A5 剂量–反应（次要）", "", "```\n" + a5.to_string(index=False, float_format=lambda x: f"{x:.4f}") + "\n```", "",
            f"log s\\* 与 log c 的 Pearson 相关系数 {r:+.3f}；全部 s\\* < 1：{'是' if (a5['s*'] < 1).all() else '否'}。", "",
            f"**A5：{'确认' if ok5 else '未确认'}**", ""]

    # HD
    out += ["## HD 没有未修正的几何方法真的更好", "", "| 几何方法 | 样本 | QLIKE 最好的欧氏方法 | QLIKE 差 (t) |", "|---|---|---|---|"]
    beats = {g: [] for g in GEOMETRIC}
    best = {}
    for s in ("主：F21 新鲜", "确认一：F63 新鲜"):
        cfgs, which, lags, thr = samples[s]
        q = {mname: pool(R, cfgs, lambda u, mname=mname: u["L"]["qlike"][mname], which) for mname in EUCL}
        q = {mname: v.mean() for mname, v in q.items() if len(v) == len(q["ewmaE"]) and np.isfinite(v.mean())}
        best[s] = min(q, key=q.get)
        for g in GEOMETRIC:
            x = tstat(pool(R, cfgs, d_loss("qlike", g, best[s]), which), lags)
            beats[g].append(bool(np.isfinite(x[2]) and x[2] <= -thr))
            out.append(f"| {g} | {s} | {best[s]} | {fmt(x)} |")
    overturned = [g for g, v in beats.items() if all(v)]
    flags["HD"] = {"holds": not overturned, "overturned_by": overturned, "best": best}
    out += ["", f"**HD：{'维持' if not overturned else '被推翻，' + '、'.join(overturned)}**", ""]

    out += ["# B 部分：分解和方法", ""]
    two = ("主：F21 新鲜", "确认一：F63 新鲜")
    test("B1", "B1 闭式系数解释一半以上的差距：(Q[g/c] − Q[ewmaE]) − 0.5·(Q[g] − Q[ewmaE])",
         [(g, [("差 (t)", d_half(g), -1), ("原差距 Q[g] − Q[ewmaE] (t)，只报告", d_loss("qlike", g, "ewmaE"), 0),
               ("修正后差距 Q[g/c] − Q[ewmaE] (t)，只报告", d_loss("qlike", g + "_c", "ewmaE"), 0)]) for g in ("gesAI", "ewmaLE")], use=two)
    sh = []
    for s in two:
        cfgs, which, lags, _ = samples[s]
        for g in ("gesAI", "ewmaLE"):
            gap = pool(R, cfgs, d_loss("qlike", g, "ewmaE"), which).mean()
            gc = pool(R, cfgs, d_loss("qlike", g + "_c", "ewmaE"), which).mean()
            sh.append(f"{s}，{g}：{1 - gc / gap:.0%}")
    out += ["消掉的比例：" + "；".join(sh) + "。", ""]
    test("B2", "B2 校准平滑胜过算术 EWMA（QLIKE）",
         [(f"{x} − ewmaE", [("QLIKE 差 (t)", d_loss("qlike", x, "ewmaE"), -1)]) for x in ("calAI", "calE")], use=two)
    out += ["## B3 校准之后几何形状没有额外贡献（calAI − calE，QLIKE）", "",
            "| 样本 | 差 (t) | 90% 置信区间 | (i) t > −3 | (ii) 区间在 ±0.010 内 |", "|---|---|---|---|---|"]
    b3 = {}
    for s in two:
        cfgs, which, lags, _ = samples[s]
        x = tstat(pool(R, cfgs, d_loss("qlike", "calAI", "calE"), which), lags)
        lo, hi = x[0] - 1.645 * x[1], x[0] + 1.645 * x[1]
        b3[s] = (bool(x[2] > -3), bool(lo >= -DELTA and hi <= DELTA))
        out.append(f"| {s} | {fmt(x)} | [{lo:+.4f}, {hi:+.4f}] | {'成立' if b3[s][0] else '不成立'} | {'成立' if b3[s][1] else '不成立'} |")
    flags["B3"] = {"i": b3[two[0]][0], "ii": b3[two[0]][1], "F63": b3[two[1]]}
    out += ["", f"**B3：(i) {'成立' if flags['B3']['i'] else '不成立'}；(ii) {'成立' if flags['B3']['ii'] else '不成立'}**（按 F21 族；F63 族只报告）", ""]
    return out, flags


def report_only(R: dict) -> list[str]:
    out = ["# 只报告的部分", ""]
    fam = {f: [k for k in R if R[k]["fam"] == f] for f in LAGS}
    groups = [("F21 合并", fam["F21"], 6), ("F63 合并", fam["F63"], 4)] + [(k, [k], LAGS[R[k]["fam"]]) for k in R]
    pairs = [("ewmaLE", "ewmaE"), ("gesAI", "ewmaE"), ("harLog_bc", "harLog"), ("ewmaE_c", "ewmaE"),
             ("gesAI_c", "ewmaE"), ("ewmaLE_c", "ewmaE"), ("calAI", "ewmaE"), ("calE", "ewmaE"), ("calAI", "calE"),
             ("calLE", "calE"), ("calBW", "calE"), ("calTr", "calE"), ("calDet", "calE"), ("calAI", "calDet"),
             ("calAI", "dccnl"), ("calE", "dccnl"), ("calAI", "nl250"), ("calE", "nl250"), ("calAI", "harDRD_log"),
             ("calE", "harDRD_log"), ("dccnl", "ewmaE"), ("harDRD_log", "ewmaE"), ("nl250", "ewmaE"),
             ("harLog_bv", "harLog"), ("harLog_c", "harLog"), ("harLog_bv", "ewmaE"), ("harLog_c", "ewmaE"),
             ("harLog", "harE_sh"), ("harAI", "harE_sh")]
    rows = []
    for label, cfgs, lags in groups:
        for a, b in pairs:
            for ln in ("qlike", "le2", "airm2"):
                r = {"样本": label, "比较": f"{a}-{b}", "损失": ln}
                for which in ("fresh", "pre", "post", "old"):
                    x = tstat(pool(R, cfgs, d_loss(ln, a, b), which), lags)
                    r[f"t_{which}"] = x[2]
                    if which == "fresh":
                        r["diff_fresh"], r["n_fresh"] = x[0], x[3]
                rows.append(r)
    pr = pd.DataFrame(rows)
    pr.to_csv(OUT / "cf1_pairs.csv", index=False)
    q = pr[pr["损失"] == "qlike"].drop(columns="损失")
    out += ["## 成对比较的 QLIKE 差（新鲜样本的差和 t；1963 年以前、2007 年以后、旧时期的 t）", "",
            "内蕴损失的同一张表在 `cf1_pairs.csv`。", "",
            "```\n" + q.to_string(index=False, float_format=lambda x: f"{x:+.4g}") + "\n```", ""]
    summ = []
    for k, u in R.items():
        mk = mask(u, "fresh")
        models = list(u["L"]["qlike"])
        tab = pd.DataFrame({ln: {mname: np.nanmean(lv(u, "L", ln, mname)[mk]) for mname in models} for ln in LOSSES})
        Tm = pd.Series({mname: np.nanmean(u["T"][mname][mk]) for mname in models})
        ld = pd.Series({mname: np.nanmean((u["L"]["qlike"][mname] - u["T"][mname])[mk]) for mname in models})
        tab["best_scale"] = Tm
        tab["qlike_at_best_scale"] = ld + 1 + np.log(Tm)
        days = np.repeat(mk, u["m"])
        tab["gmv_sd_net_%"] = pd.Series({mname: g["net"][days].std() * np.sqrt(PPY) * 100 for mname, g in u["gmv"].items()})
        tab["turnover"] = pd.Series({mname: g["turnover"][mk][1:].mean() for mname, g in u["gmv"].items()})
        tab.insert(0, "setting", k)
        summ.append(tab.rename_axis("model").reset_index())
        e = u["gmv"]["ewmaE"]["net"][days].astype(float) ** 2
        gm = {mname: hac_tstat(u["gmv"][mname]["net"][days].astype(float) ** 2 - e, lags=21)[2]
              for mname in ("gesAI", "ewmaLE", "calAI", "calE", "dccnl", "nl250", "harDRD_log") if mname in u["gmv"]}
        sc = {ln: float(pd.Series({s: np.nanmean(u["Ls"][ln][s][mk]) for s in SCALES}).idxmin()) for ln in ("qlike", "airm2", "le2", "bw2")}
        selc = {kk: pd.Series(v)[mk].value_counts().head(3).to_dict() for kk, v in u["sel"].items()}
        ab = u["dcc"][mk]
        out += [f"## {k}（N = {u['N']}，m = {u['m']}，c = {u['c']:.4f}）", "",
                f"新鲜目标区块 {int(mk.sum())} 个（1963 年以前 {int(mask(u, 'pre').sum())}，2007 年以后 {int(mask(u, 'post').sum())}），"
                f"旧时期 {int(mask(u, 'old').sum())} 个。修复计数（全部时点）：{u['flags']}。", "",
                f"ewmaE 乘以 s 后损失最小处：{sc}。", "",
                f"最常选的 (α, β)：{selc}；ewmaE 的 α：{pd.Series(u['alpha_E'])[mk].value_counts().head(3).to_dict()}。"
                f"DCC 参数中位数 a = {np.median(ab[:, 0]):.3f}，b = {np.median(ab[:, 1]):.3f}。", "",
                f"GMV 日净收益平方差对 ewmaE 的 t（HAC 21 阶，成本 10 bp）：{ {a: round(b, 2) for a, b in gm.items()} }。", "",
                "新鲜样本上的平均损失（内蕴损失已除以 N）、最优常数缩放、GMV：", "",
                "```\n" + tab.drop(columns="setting").sort_values("qlike").to_string(float_format=lambda x: f"{x:.5g}") + "\n```", ""]
    pd.concat(summ, ignore_index=True).to_csv(OUT / "cf1_summary.csv", index=False)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "cf1_units.pkl"
    if "--eval-only" in sys.argv:
        R = pickle.loads(cache.read_bytes())
    else:
        raw = None
        if SYNTH:
            raw = OUT / "raw"
            synthetic_files(raw)
        dfs = load_all(raw)
        jobs = [(k, dfs[f], m, win, fam) for k, (f, m, win, fam) in CONFIGS.items()]
        with ProcessPoolExecutor(max_workers=min(7, os.cpu_count() or 1)) as ex:
            res = list(ex.map(compute, jobs))
        R = {r["name"]: r for r in res}
        cache.write_bytes(pickle.dumps(R))
    dropped = {k: u["dropped"] for k, u in R.items() if "dropped" in u}
    R = {k: u for k, u in R.items() if "dropped" not in u}
    dec, flags = decide(R)
    head = ["# 确认性检验 CF-1（自动生成）" + ("【合成数据演练，不是结果】" if SYNTH else ""), "",
            "预先登记：`notes/preregistration_cf1.md`。只用新鲜的目标区块（整个在 1963-07 之前或 2007-01 之后）。", "",
            "设定：" + "；".join(f"{k}（N = {u['N']}，m = {u['m']}）" for k, u in R.items()) + "。",
            "剔除的设定：" + ("无" if not dropped else "；".join(f"{k}：{v}" for k, v in dropped.items())) + "。", "",
            "| 检验 | 主检验 | 确认 |", "|---|---|---|"]
    for h in ("A1", "A2", "A3", "A4", "B1", "B2"):
        head.append(f"| {h} | {'✓' if flags[h]['primary'] else '✗'} | {'✓' if flags[h]['confirmed'] else '✗'} |")
    head += [f"| A5（次要） | {'✓' if flags['A5']['primary'] else '✗'} | — |",
             f"| B3 (i) 几何没有胜出 | {'✓' if flags['B3']['i'] else '✗'} | — |",
             f"| B3 (ii) 等价 | {'✓' if flags['B3']['ii'] else '✗'} | — |",
             f"| HD | {'维持' if flags['HD']['holds'] else '被推翻'} | — |", ""]
    text = "\n".join(head + dec + report_only(R))
    (OUT / "cf1_decision.md").write_text(text)
    print("\n".join(head + dec))


if __name__ == "__main__":
    main()
