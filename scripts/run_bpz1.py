"""Re-scoring of the published forecasts of Bucci, Palma & Zhang.

Registered in notes/preregistration_bpz1.md, notes/preregistration_bpz1_addendum.md and
notes/preregistration_bpz1_addendum2.md. The later file wins where they differ: the addenda fix the
reading of the exclusion rule, the handling of unreadable files and the wording of every outcome.

Needs all 19 forecast files in data/raw/bucci_geohar/. 17 of them have not been downloaded: that
waits for the user's explicit yes. Until then only --synthetic works.

Run:  .venv/bin/python scripts/run_bpz1.py --synthetic            dry run, level bias built in
      .venv/bin/python scripts/run_bpz1.py --synthetic --null     dry run, no level bias
      .venv/bin/python scripts/run_bpz1.py --real                 the single registered run
      .venv/bin/python scripts/run_bpz1.py --eval-only            rebuild the tables from stored losses
"""
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from rce.stats import hac_tstat  # noqa: E402

RAW = ROOT / "data" / "raw" / "bucci_geohar"
PREREG = ROOT / "notes" / "preregistration_bpz1.md"
ADDENDA = tuple(ROOT / "notes" / f"preregistration_bpz1_{n}.md" for n in ("addendum", "addendum2"))
BLOBS = RAW / "blobs.json"   # {file name: git blob sha1}, taken from GitHub at the pinned commit
FLAGS = {"--real", "--synthetic", "--null", "--eval-only"}
HAC, KAPPA_WIN, MAX_LAG, N_PERM, REL_EIG_MIN, MAX_BAD_SHARE = 10, 250, 10, 200, 1e-8, 0.01
FILES = {1: "1.Approx50", 2: "2.Cholesky50_50PC", 3: "3.DCC50", 4: "4.SPDNetM50", 5: "5.SPDNetF50", 6: "6.SPDNetLE50",
         7: "7.SPDNetM50_3lag", 8: "8.SPDNetF50_3lag", 9: "9.SPDNetLE50_3lag", 10: "10.SPDNetM50_5lag", 11: "11.SPDNetF50_5lag",
         12: "12.SPDNetLE50_5lag", 13: "13.SPDNetM50_10lag", 14: "14.SPDNetF50_10lag", 15: "15.SPDNetLE50_10lag",
         16: "16.SPDNetMHAR", 17: "17.SPDNetLEHAR", 18: "18.SPDNetMHARProc", 19: "19.SPDNetLEHARProc"}
RW = 20
NAME = {**{k: v.split(".", 1)[1] for k, v in FILES.items()}, RW: "RandomWalk"}
MAIN = ((6, 4), (9, 7), (12, 10), (15, 13))        # LE loss vs MSE loss, ReSPDNet
SECOND = ((17, 16), (19, 18))                      # the same for GeoHAR
FROB = ((6, 5), (9, 8), (12, 11), (15, 14))        # LE loss vs unsquared Frobenius loss, report only
EUCL, NETS = (2, 3, RW), tuple(range(4, 20))
# preprint Table 2, mean squared Frobenius: a check of the file-to-model mapping only (3, 16, 17 are guesses)
PREPRINT = {12: 2813.32, 15: 3040.69, 17: 4246.43, 16: 8445.82, 2: 3570.12, 3: 10933.75, RW: 3358.24}
PAIR_KEYS = ("le2", "qlike", "ltr", "ld", "frob2")


# ---------------------------------------------------------------------------
# batched linear algebra
# ---------------------------------------------------------------------------
def fun(X: np.ndarray, f) -> np.ndarray:
    w, V = np.linalg.eigh(X)
    return (V * f(w)[:, None, :]) @ np.swapaxes(V, 1, 2)


def losses(H: np.ndarray, Y: np.ndarray, logY: np.ndarray) -> dict:
    """Per-day losses; QLIKE, LE^2 and AIRM^2 are divided by N. Days with a non-PD forecast are NaN."""
    N = H.shape[1]
    w = np.linalg.eigvalsh(H)
    ok = w[:, 0] > REL_EIG_MIN * w.mean(1)
    out = {k: np.full(len(H), np.nan) for k in ("qlike", "le2", "airm2", "q", "ld")}
    G = H[ok]
    out["ld"][ok] = np.linalg.slogdet(G)[1] / N
    S = fun(G, lambda e: 1 / np.sqrt(e))
    M = S @ Y[ok] @ S
    lam = np.linalg.eigvalsh((M + np.swapaxes(M, 1, 2)) / 2)
    out["q"][ok] = lam.sum(1) / N
    out["qlike"] = out["ld"] + out["q"]
    out["airm2"][ok] = (np.log(lam) ** 2).sum(1) / N
    out["le2"][ok] = ((fun(G, np.log) - logY[ok]) ** 2).sum((1, 2)) / N
    out["frob2"] = np.where(ok, ((H - Y) ** 2).sum((1, 2)), np.nan)
    out["ltr"] = np.full(len(H), np.nan)
    out["ltr"][ok] = np.log(np.trace(G, axis1=1, axis2=2))
    return out


# ---------------------------------------------------------------------------
# alignment, before any loss is computed
# ---------------------------------------------------------------------------
def mean_corr(X: np.ndarray) -> np.ndarray:
    A = X.mean(0)
    d = np.sqrt(np.diag(A))
    return A / np.outer(d, d)


def align(H: np.ndarray, Y: np.ndarray, seed: int = 0) -> dict:
    N = Y.shape[1]
    if H.shape != Y.shape or not np.isfinite(H).all():
        return {"bad_days": None, "pass": False, "why": f"shape {H.shape} or non-finite values"}
    w = np.linalg.eigvalsh(H)
    bad = ~(w[:, 0] > REL_EIG_MIN * w.mean(1))
    il = np.tril_indices(N, -1)
    A, B, g = mean_corr(H), mean_corr(Y)[il], np.random.default_rng(seed)
    c = float(np.corrcoef(A[il], B)[0, 1])
    perm = max(float(np.corrcoef(A[np.ix_(p, p)][il], B)[0, 1]) for p in (g.permutation(N) for _ in range(N_PERM)))
    lf, ly = (np.log(np.trace(X, axis1=1, axis2=2)) for X in (H, Y))
    T = len(Y)
    cc = {k: float(np.corrcoef(lf[max(0, -k):T - max(0, k)], ly[max(0, k):T - max(0, -k)])[0, 1]) for k in range(-MAX_LAG, MAX_LAG + 1)}
    peak = max(cc, key=cc.get)
    C, D = A - np.eye(N), mean_corr(Y) - np.eye(N)     # report only: does each asset's row match its own row best?
    rows = np.array([[np.corrcoef(np.delete(C[i], [i, j]), np.delete(D[j], [i, j]))[0, 1] for j in range(N)] for i in range(N)])
    r = {"bad_days": int(bad.sum()), "assets_matched_elsewhere": int((rows.argmax(1) != np.arange(N)).sum()), "order_corr": c, "order_corr_max_permuted": perm, "date_peak": peak, "corr_at_peak": cc[peak]}
    r["pass"] = bool(bad.mean() <= MAX_BAD_SHARE and c > perm and -MAX_LAG <= peak <= -1)
    return r


# ---------------------------------------------------------------------------
# registered statistics
# ---------------------------------------------------------------------------
def kappa(q: np.ndarray, win: int = KAPPA_WIN) -> np.ndarray:
    """Mean of q over the `win` days before each day (NaN days are skipped)."""
    s = pd.Series(q).rolling(win, min_periods=win // 2).mean().shift(1).to_numpy(copy=True)
    s[:win] = np.nan
    return s


def corrected(r: dict) -> np.ndarray:
    k = kappa(r["q"])
    return r["ld"] + np.log(k) + r["q"] / k


def tst(d: np.ndarray) -> tuple[float, float]:
    d = d[np.isfinite(d)]
    m, _, t = hac_tstat(d, HAC)
    return m, t


def pooled(L: dict, pairs, f) -> np.ndarray:
    return np.mean([f(L[a]) - f(L[b]) for a, b in pairs], axis=0)


def verdict(L: dict, pairs, f, sign: int, thr: float = 3.0) -> dict:
    """Pooled t against `thr`; at least 3/4 of the single pairs must agree with |t| >= 2."""
    m, t = tst(pooled(L, pairs, f))
    single = {f"{NAME[a]}-{NAME[b]}": tst(f(L[a]) - f(L[b])) for a, b in pairs}
    agree = sum(x[1] * sign >= 2 for x in single.values())
    against = sum(x[1] * sign <= -2 for x in single.values())
    ok = t * sign >= thr
    v = "未确认" if not ok else "确认" if agree >= min(3, len(pairs)) else "合并成立，单对不完整"
    return {"mean": m, "t": t, "pairs": single, "agree": int(agree), "against": int(against), "verdict": v, "ok": bool(ok)}


def get(k: str):
    return lambda r: r[k]


def late_qlike(r: dict) -> np.ndarray:
    return np.where(np.isfinite(corrected(r)), r["qlike"], np.nan)


def decide(L: dict, pairs, thr: float = 3.0) -> dict:
    out = {"B1_LE2": verdict(L, pairs, get("le2"), -1, thr), "B1_QLIKE": verdict(L, pairs, get("qlike"), 1, thr),
           "B2_log_trace": verdict(L, pairs, get("ltr"), -1, thr), "B2s_log_det": verdict(L, pairs, get("ld"), -1, thr)}
    out["B1"] = out["B1_LE2"]["ok"] and out["B1_QLIKE"]["ok"]
    out["frob2"] = tst(pooled(L, pairs, get("frob2")))
    out["gap_before"], out["gap_after"] = tst(pooled(L, pairs, late_qlike)), tst(pooled(L, pairs, corrected))
    if not out["B1_QLIKE"]["ok"]:
        out["B3"] = {"verdict": "不适用（B1 的 QLIKE 一半不成立）"}
    elif not (out["gap_before"][0] > 0 and out["gap_before"][1] >= 2):
        out["B3"] = {"verdict": "不适用（后段没有需要解释的差距）"}
    else:
        out["B3"] = verdict(L, pairs, lambda r: corrected(r) - 0.5 * late_qlike(r), -1, thr)
        out["B3"]["share_removed"] = 1 - out["gap_after"][0] / out["gap_before"][0]
    return out


def decide_b4(L: dict) -> dict:
    q = {m: float(np.nanmean(L[m]["qlike"])) for m in EUCL if m in L}
    best = min(q, key=q.get)
    ts = {NAME[m]: tst(L[m]["qlike"] - L[best]["qlike"]) for m in NETS if m in L}
    over = [m for m, x in ts.items() if x[1] <= -3]
    return {"best_euclidean": NAME[best], "missing": [NAME[m] for m in EUCL if m not in L], "t": ts, "over": over,
            "near": [m for m, x in ts.items() if -3 < x[1] <= -2], "verdict": "维持" if not over else "被推翻：" + "、".join(over)}


# keys: trace then determinant, lower / higher / not significant (second addendum, section 1)
B2_TEXT = {"低低": "内蕴训练损失压低水平，迹和行列式都是。",
           "平低": "未确认；行列式更低，方向和命题 1 一致，这一条是补充统计量。",
           "低平": "B2 成立，但行列式没有显著更低，不能说是命题 1 描述的那种偏低。",
           "平平": "没有证据显示训练损失压低了水平。",
           "低高": "迹更低、行列式更高，方向相反，分别报告；不能概括成“水平更低”。",
           "高低": "未确认；迹更高、行列式更低，方向相反，分别报告；行列式的方向和命题 1 一致。",
           "高高": "水平反而更高，和理论相反。", "高平": "水平反而更高，和理论相反。",
           "平高": "未确认；行列式反而更高，和命题 1 的方向相反。"}


def wording(d: dict, b4: dict) -> list[str]:
    """Sentences fixed in the addendum before any real forecast was scored (main contrast only)."""
    le, ql, tr, ld, fr = d["B1_LE2"]["t"], d["B1_QLIKE"]["t"], d["B2_log_trace"]["t"], d["B2s_log_det"]["t"], d["frob2"][1]
    b3, out = d["B3"], []
    if d["B1"] and d["B2_log_trace"]["ok"] and ld <= -3 and b3.get("ok"):
        out.append("在一篇已发表论文自己的数据和预测上，内蕴训练损失压低水平；这种预测在内蕴距离下胜出，在 QLIKE 下落后，差距大半是水平。")
    if le <= -3:
        out.append("B1：" + ("度量反转成立。" if ql >= 3 else "LE 网络在两种损失下都更好；“内蕴训练损失会在 QLIKE 下吃亏”的预期在这组网络上不成立。" if ql <= -3
                             else "LE 网络在 LE² 下更好，QLIKE 下没有发现显著差别；反转没有得到确认。"))
    else:
        out.append("B1：" + ("LE 网络在 QLIKE 下更差，在自己的训练度量下也没有显著更好；不是度量反转。" if ql >= 3
                             else "没有发现反转。" + ("LE 网络在 QLIKE 下反而更好。" if ql <= -3 else "")))
    if le >= 3:
        out.append("B1：LE 网络在自己的训练损失下反而显著更差。")
    for n, t, sign in (("LE²", le, -1), ("QLIKE", ql, 1), ("log tr H", tr, -1)):
        if 2 <= abs(t) < 3:
            out.append(f"{n} 差的方向与预期{'一致' if t * sign > 0 else '相反'}，没有达到事先定的门槛（t = {t:+.2f}）。")
    for n in ("B1_LE2", "B1_QLIKE", "B2_log_trace", "B3"):
        if d[n]["verdict"].startswith("合并成立"):
            out.append(f"{n} 平均而言成立，只有 {d[n]['agree']} 对单独显著，{d[n]['against']} 对方向相反且 |t| ≥ 2。")
    level = lambda t: "低" if t <= -3 else "高" if t >= 3 else "平"  # noqa: E731
    out.append("B2：" + B2_TEXT[level(tr) + level(ld)])
    if "t" not in b3:
        out.append("B3：" + b3["verdict"] + "。")
    else:
        sh = f"消掉的比例 {b3['share_removed']:.0%}。"
        out.append("B3：" + ("水平解释了一半以上的 QLIKE 差距，" if b3["t"] <= -3 else "水平解释的不到一半；论文“大部分是水平”的说法要限定在平滑类方法，" if b3["t"] >= 3
                             else "没有证据支持水平解释一半以上，") + sh)
    out.append("对照：" + ("LE 网络在 MSE 网络自己的训练目标上也更好，两组网络训练得好坏不同，不能把差别全归给损失的选择。" if fr <= -2 else "没有发现训练好坏不同的迹象。"))
    if b4["over"]:
        out.append("B4：被推翻，摘要和结论加上例外：" + "、".join(b4["over"]) + "。")
    else:
        out.append("B4：在这篇论文自己的基准（文件 2、3 和随机游走）下，没有未修正的网络显著胜过最好的一个；这些基准里没有 HAR 类，不能推到更强的欧氏方法。")
    if b4["near"]:
        out.append("B4：方向上更好、没有达到门槛的网络：" + "、".join(b4["near"]) + "。")
    if b4["missing"]:
        out.append("B4：少了基准 " + "、".join(b4["missing"]) + "。")
    return out


def main_pairs(checks: dict) -> tuple:
    return tuple((a, b) for a, b in MAIN if checks[NAME[a]]["pass"] and checks[NAME[b]]["pass"])


def report(L: dict, Y: np.ndarray, checks: dict, meta: dict, us1: dict | None = None) -> tuple[str, dict]:
    f = lambda x: f"{x[0]:+.4g} ({x[1]:+.2f})"  # noqa: E731
    alive = lambda ps: tuple(p for p in ps if p[0] in L and p[1] in L)  # noqa: E731
    lost = len(MAIN) - len(main_pairs(checks))
    out = ["# 复评 Bucci 等 BPZ-1（自动生成）" + meta["tag"], "",
           f"运行于 {meta['at']}。括号内是 HAC t（10 阶）。", "", "sha256：" + "；".join(f"{k} {v[:16]}…" for k, v in meta["sha"].items()), "",
           "## 对齐检查", "", "```", pd.DataFrame(checks).T.to_string(), "```", ""]
    if lost >= 2:
        return "\n".join(out + [f"主对照剔除了 {lost} 对，按登记停在这里：没有计算任何损失。"]), {"stopped": True}
    D = {"main": decide(L, alive(MAIN)), "second": decide(L, alive(SECOND), 2.0) if alive(SECOND) else None,
         "frobenius_loss_report_only": decide(L, alive(FROB)) if alive(FROB) else None, "B4": decide_b4(L)}
    D["wording"] = wording(D["main"], D["B4"])
    out += ["## 按登记写好的说法（主对照）", ""] + [f"- {w}" for w in D["wording"]] + [""]
    if lost:
        out += [f"主对照剔除了 {lost} 对，只剩 {4 - lost} 对；要全部单独显著才写“确认”。", ""]
    label = {"main": lambda v: v["verdict"], "second": lambda v: v["verdict"] if "ok" not in v else "达到门槛 2" if v["ok"] else "未达到门槛 2", "frobenius_loss_report_only": lambda v: "只列数字"}
    for key, title in (("main", "主对照（ReSPDNet，LE 对 MSE）"), ("second", "次对照（GeoHAR，LE 对 MSE）"), ("frobenius_loss_report_only", "只报告（ReSPDNet，LE 对不平方 Frobenius）")):
        d = D[key]
        if d is None:
            continue
        ks = ("B1_LE2", "B1_QLIKE", "B2_log_trace", "B2s_log_det")
        out += [f"## {title}", "", "| 统计量 | 合并差 (t) | 单对同向且显著 | 结论 |", "|---|---|---|---|"]
        for k in ks:
            out.append(f"| {k} | {f((d[k]['mean'], d[k]['t']))} | {d[k]['agree']}/{len(d[k]['pairs'])} | {'补充，不判定' if k == 'B2s_log_det' else label[key](d[k])} |")
        b3 = d["B3"]
        out.append(f"| B3 | {f((b3['mean'], b3['t'])) if 'mean' in b3 else '—'} | {b3.get('agree', '—')} | {label[key](b3)} |")
        out += ["", f"B1 两半都成立：{'是' if d['B1'] else '否'}（{label[key](d['B1_LE2'])}；{label[key](d['B1_QLIKE'])}）。" if key == "main" else "",
                f"平方 Frobenius 差（对照干不干净）：{f(d['frob2'])}。",
                f"同一批日子上的 QLIKE 差距：修正前 {f(d['gap_before'])}，修正后 {f(d['gap_after'])}" + (f"，消掉 {b3['share_removed']:.0%}。" if "share_removed" in b3 else "。"), ""]
        for k in ks:
            out.append(f"- {k}：" + "；".join(f"{p} {f(x)}" for p, x in d[k]["pairs"].items()))
        out.append("")
    b = D["B4"]
    out += [f"## B4 对最好的欧氏基准 {b['best_euclidean']}（QLIKE）：{b['verdict']}", "", "；".join(f"{m} {f(x)}" for m, x in b["t"].items()), ""]
    trY, T = np.trace(Y, axis1=1, axis2=2), len(Y)
    ldY = np.linalg.slogdet(Y)[1] / Y.shape[1]
    day = np.arange(T)
    calm, late = trY <= np.quantile(trY, 0.99), day >= KAPPA_WIN
    out += ["## 只报告：主对照的稳健性", "", "| 样本 | LE² | QLIKE | log tr H | log det H/N | 平方 Frobenius |", "|---|---|---|---|---|---|"]
    D["robustness"] = {}
    for name, mk in (("全部", day >= 0), ("前半", day < T // 2), ("后半", day >= T // 2), ("去掉目标迹最大 1%", calm)):
        r = D["robustness"][name] = {k: tst(pooled(L, alive(MAIN), get(k))[mk]) for k in PAIR_KEYS}
        out.append(f"| {name} | " + " | ".join(f(r[k]) for k in PAIR_KEYS) + " |")
    out.append("")
    tab = pd.DataFrame({NAME[m]: {**{k: np.nanmean(r[k]) for k in ("qlike", "frob2", "le2", "airm2")},
                                  "qlike_calm": np.nanmean(r["qlike"][calm]), "qlike_late": np.nanmean(r["qlike"][late]), "qlike_corrected_late": np.nanmean(corrected(r)),
                                  "s_star": np.exp(np.nanmean(ldY - r["ld"])), "s_Q": np.nanmean(r["q"])} for m, r in L.items()}).T
    tab["rho"] = tab["s_star"] / tab["s_Q"]
    for k in ("qlike", "frob2", "le2", "airm2", "qlike_corrected_late"):
        tab["rank_" + k] = tab[k].rank()
    out += ["## 只报告：平均损失和排名", "", "`rho` ≤ 1 恒成立，不是证据。", "", "```", tab.sort_values("qlike").to_string(float_format=lambda v: f"{v:.4g}"), "```", ""]
    if us1 is not None:
        same = {NAME[m]: float(np.nanmean(r["qlike"][us1["targets"]])) for m, r in L.items()} | {"US-1 " + k: float(np.mean(v)) for k, v in us1["qlike"].items()}
        D["same_days"] = same
        out += [f"## 只报告：US-1 的 {len(us1['targets'])} 个目标日上的平均 QLIKE", "", "；".join(f"{k} {v:.4f}" for k, v in sorted(same.items(), key=lambda x: x[1])), ""]
    if not meta["tag"]:
        out += ["预印本表 2 的平方 Frobenius 核对（文件 3、16、17 的对应是推测）：" + "；".join(f"{NAME[m]} {np.nanmean(L[m]['frob2']):.2f}（表 2：{v}）" for m, v in PREPRINT.items() if m in L), ""]
    return "\n".join(out), D


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def git_blob(p: Path) -> str:
    b = p.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def read_file(path: Path, k: int, shape: tuple[int, int]) -> np.ndarray:
    """One forecast file as T x N x N. A wrong shape or mostly non-numeric content is a reading error and
    stops the run before any loss; a few missing values are left for `align`, which excludes the model."""
    from precheck_bucci import unvech
    x = pd.read_csv(path, **({"sep": ";", "decimal": ","} if k <= 3 else {})).apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if x.shape != shape or np.isfinite(x).mean() <= 0.5:
        raise SystemExit(f"reading error in {path.name}: shape {x.shape}, expected {shape}, {np.isfinite(x).mean():.0%} finite; nothing was computed")
    return unvech(x)


def read_real() -> tuple[np.ndarray, dict]:
    from precheck_bucci import load_rdata, unvech
    missing = [v for v in FILES.values() if not (RAW / f"{v}.csv").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} forecast files missing; downloading them needs the user's yes: {missing[:3]} ...")
    names = ["ytest.RData"] + [f"{v}.csv" for v in FILES.values()]
    want = json.loads(BLOBS.read_text()) if BLOBS.exists() else {}
    wrong = [n for n in names if want.get(n) != git_blob(RAW / n)]
    if wrong:
        raise SystemExit(f"git blob check failed or {BLOBS.name} missing: {wrong[:3]}")
    y, a20, _ = load_rdata()
    return unvech(y), {**{k: read_file(RAW / f"{v}.csv", k, y.shape) for k, v in FILES.items()}, RW: unvech(a20)}


def us1_losses() -> dict:
    """QLIKE of our own US-1 forecasts on the same target matrix (report only)."""
    import run_us1
    u = pickle.loads((ROOT / "results/us1/us1_losses.pkl").read_bytes())
    return {"targets": np.asarray(u["targets"]), "qlike": {m: run_us1.loss(u, "qlike", m) for m in ("ewmaE", "harDRD_log", "calDet")}}


def read_synthetic(null: bool, N: int = 12, T: int = 700, m: int = 24, seed: int = 5) -> tuple[np.ndarray, dict]:
    """Log-Euclidean ('LE') and arithmetic ('M', 'F') averages of the last few proxies, with a little
    estimation noise. In the null case the LE files are arithmetic averages too."""
    g = np.random.default_rng(seed)
    b, lv, mk, P = 0.6 + 0.5 * g.random(N), np.zeros(N), 0.0, []
    for _ in range(T + 25):
        mk, lv = 0.97 * mk + 0.15 * g.standard_normal(), 0.95 * lv + 0.1 * g.standard_normal(N)
        S = np.exp(mk) * np.outer(b, b) + np.diag(np.exp(lv + 0.5 * np.arange(N) / N))
        Z = g.standard_normal((m, N)) @ np.linalg.cholesky(S).T
        P.append(Z.T @ Z / m)
    P = np.stack(P)
    logP = fun(P, np.log)
    days = np.arange(25, T + 25)
    noise = lambda: np.exp(0.02 * g.standard_normal((T, N)))  # noqa: E731

    def avg(lags: int, geo: bool) -> np.ndarray:
        A = np.mean([(logP if geo and not null else P)[days - j] for j in range(1, lags + 1)], axis=0)
        H = fun(A, np.exp) if geo and not null else A
        d = noise()
        return H * d[:, :, None] * d[:, None, :]

    F = {}
    for (le, mse), (_, fr), L in zip(MAIN, FROB, (3, 4, 6, 10)):
        F[le], F[mse], F[fr] = avg(L, True), avg(L, False), avg(L, False)
    for le, mse in SECOND:
        F[le], F[mse] = avg(15, True), avg(15, False)
    F[1], F[2], F[3], F[RW] = avg(20, False), avg(8, False), avg(12, False), P[days - 1]
    return P[days], dict(sorted(F.items()))


def run(Y: np.ndarray, F: dict, meta: dict) -> dict:
    """Alignment first; if two or more main pairs fail, no loss of any model is computed."""
    checks = {NAME[k]: align(H, Y) for k, H in F.items()}
    L = {}
    if len(MAIN) - len(main_pairs(checks)) < 2:
        logY = fun(Y, np.log)
        L = {k: losses(H, Y, logY) for k, H in F.items() if checks[NAME[k]]["pass"]}
    return {"L": L, "Y": Y, "checks": checks, "meta": meta}


def main(argv: list[str] | None = None) -> None:
    args = set(sys.argv[1:] if argv is None else argv)
    modes = args & {"--real", "--synthetic", "--eval-only"}
    if args - FLAGS or len(modes) != 1 or ("--null" in args and "--synthetic" not in args):
        raise SystemExit("use exactly one of --real, --synthetic [--null], --eval-only")
    synth = "--synthetic" in args
    out = ROOT / "results" / (("bpz1_synthetic_null" if "--null" in args else "bpz1_synthetic") if synth else "bpz1")
    cache = out / "bpz1_losses.pkl"
    if "--eval-only" in args:
        u = pickle.loads(cache.read_bytes())
    else:
        if cache.exists() and not synth:
            raise SystemExit("BPZ-1 has already been run once; use --eval-only")
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
        Y, F = read_synthetic("--null" in args) if synth else read_real()
        used = [PREREG, *ADDENDA, Path(__file__)] + ([] if synth else sorted(p for p in RAW.iterdir() if p.suffix in (".csv", ".RData")))
        meta = {"tag": "【合成数据演练，不是结果】" if synth else "", "at": time.strftime("%Y-%m-%d %H:%M:%S"), "sha": {p.name: sha(p) for p in used}}
        u = run(Y, F, meta)
        out.mkdir(parents=True, exist_ok=True)
        (out / "alignment.json").write_text(json.dumps(u["checks"], indent=1))
        cache.write_bytes(pickle.dumps(u))
    text, _ = report(u["L"], u["Y"], u["checks"], u["meta"], None if synth else us1_losses())
    (out / "bpz1_decision.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
