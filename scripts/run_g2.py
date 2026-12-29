"""Gate G2: Ken French 10 (main) and 12 (confirmation) industry portfolios, exploration window
(<= 2006-12). Pre-registered in notes/preregistration_gate1.md (section G2).

Usage: .venv/bin/python scripts/run_g2.py            # compute forecasts + evaluate
       .venv/bin/python scripts/run_g2.py --eval-only
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rce.data import load_industry, monthly_panel, realized_proxy  # noqa: E402
from rce.evaluate import INTRINSIC, LOSSES, gmv_backtest, loss_table  # noqa: E402
from rce.models import EUCLIDEAN, GEOMETRIC, TWINS, forecast_all  # noqa: E402
from rce.stats import hac_tstat  # noqa: E402

OUT = ROOT / "results" / "gate1"
NS = (10, 12)
COST = 10.0
PPY = 252


def compute(n: int) -> dict:
    rets = load_industry(n)
    panel = monthly_panel(rets)
    assert panel.dates.max() <= pd.Timestamp("2006-12-31")
    assert panel.n_days.min() > n, "a monthly proxy would be singular"
    t0 = time.time()
    origins, F, flags = forecast_all(panel)
    print(f"N={n}: {len(origins)} origins {panel.months[origins[0]]}..{panel.months[origins[-1]]}, "
          f"{time.time() - t0:.0f}s, flags {flags}", flush=True)
    targets = np.stack([panel.P[t + 1] for t in origins])
    degraded = []
    for t in origins:
        d = panel.days_of(t + 1)
        degraded.append(realized_proxy(panel.R[d[: int(np.ceil(2 * len(d) / 3))]]))
    R_hold = [panel.R[panel.days_of(t + 1)] for t in origins]
    months = [str(panel.months[t + 1]) for t in origins]
    hold_dates = np.concatenate([panel.dates[panel.days_of(t + 1)].values for t in origins])
    return {"n": n, "origins": origins, "months": months, "F": F, "flags": flags, "targets": targets,
            "degraded": np.stack(degraded), "R_hold": R_hold, "hold_dates": hold_dates}


def tstat(a: np.ndarray, b: np.ndarray, lags: int) -> tuple[float, float, int]:
    d = a - b
    d = d[~np.isnan(d)]
    mean, se, t = hac_tstat(d, lags=lags)
    return float(mean), float(t), len(d)


def evaluate(res: dict) -> dict:
    F = res["F"]
    L = loss_table(F, res["targets"])
    Ld = loss_table({k: v for k, v in F.items() if k != "harE_ew"}, res["degraded"])
    gmv = {}
    for c in (5.0, COST, 20.0):
        gmv[c] = {m: gmv_backtest(res["R_hold"], F[m], cost_bps=c) for m in F if m != "harE_ew"}
    return {"L": L, "Ld": Ld, "gmv": gmv}


def summary_table(res: dict, ev: dict) -> pd.DataFrame:
    rows = []
    g = ev["gmv"][COST]
    for m in res["F"]:
        r = {"model": m}
        for ln in LOSSES:
            v = ev["L"][ln][m]
            r[ln] = np.nanmean(v) if np.isfinite(v).any() else np.nan
        if m in g:
            r["gmv_sd_net_%"] = g[m]["net"].std() * np.sqrt(PPY) * 100
            r["turnover"] = g[m]["turnover"][1:].mean()
        rows.append(r)
    return pd.DataFrame(rows).set_index("model")


def decide(R: dict) -> tuple[list[str], dict]:
    """Apply the pre-registered criteria. R[n] = (res, ev)."""
    out = []
    flags = {}
    # P-a
    pa_any = False
    out += ["## P-a 度量反转（孪生对）", "", "差值 = 几何 − 欧氏孪生；负值表示几何方法更好。t 为月度损失差的 HAC t（6 阶）。", "",
            "| 孪生对 | N | LE² 差 (t) | AIRM² 差 (t) | QLIKE 差 (t) | 结果 |", "|---|---|---|---|---|---|"]
    for g, e in TWINS:
        cond = {}
        for n in NS:
            ev = R[n][1]
            tl = tstat(ev["L"]["le2"][g], ev["L"]["le2"][e], 6)
            ta = tstat(ev["L"]["airm2"][g], ev["L"]["airm2"][e], 6)
            tq = tstat(ev["L"]["qlike"][g], ev["L"]["qlike"][e], 6)
            if n == 10:
                cond[n] = (min(tl[1], ta[1]) <= -3) and (tq[1] >= 3)
                intr = "le2" if tl[1] <= ta[1] else "airm2"
                cond["intr"] = intr
            else:
                ti = tl if cond["intr"] == "le2" else ta
                cond[n] = (ti[1] <= -2) and (tq[1] >= 2)
            out.append(f"| {g}–{e} | {n} | {tl[0]:+.4g} ({tl[1]:+.2f}) | {ta[0]:+.4g} ({ta[1]:+.2f}) | "
                       f"{tq[0]:+.4g} ({tq[1]:+.2f}) | {'满足' if cond[n] else '不满足'} |")
        ok = cond[10] and cond[12]
        pa_any |= ok
        flags[f"P-a {g}-{e}"] = ok
    out += ["", f"**P-a：{'成立' if pa_any else '不成立'}**", ""]
    # P-b
    out += ["## P-b 偏差机制（harLog_bc 对 harLog）", "", "| N | QLIKE 差 (t) | LE² 差 (t) | AIRM² 差 (t) | 结果 |", "|---|---|---|---|---|"]
    pb = {}
    for n in NS:
        ev = R[n][1]
        tq = tstat(ev["L"]["qlike"]["harLog_bc"], ev["L"]["qlike"]["harLog"], 6)
        tl = tstat(ev["L"]["le2"]["harLog_bc"], ev["L"]["le2"]["harLog"], 6)
        ta = tstat(ev["L"]["airm2"]["harLog_bc"], ev["L"]["airm2"]["harLog"], 6)
        thr = 3 if n == 10 else 2
        pb[n] = tq[1] <= -thr and tl[1] >= thr
        out.append(f"| {n} | {tq[0]:+.4g} ({tq[1]:+.2f}) | {tl[0]:+.4g} ({tl[1]:+.2f}) | {ta[0]:+.4g} ({ta[1]:+.2f}) | {'满足' if pb[n] else '不满足'} |")
    pb_ok = pb[10] and pb[12]
    out += ["", f"**P-b：{'成立' if pb_ok else '不成立'}**", ""]
    # P-c
    out += ["## P-c 几何真有用（对最好的欧氏对照）", "",
            "| 几何方法 | N | 最好 QLIKE 对照 | QLIKE 差 (t) | 最好 GMV 对照 | 日净收益平方差 (t, 21 阶) | 结果 |", "|---|---|---|---|---|---|---|"]
    pc_any = False
    for g in GEOMETRIC:
        okn = {}
        for n in NS:
            res, ev = R[n]
            q = {m: np.nanmean(ev["L"]["qlike"][m]) for m in EUCLIDEAN}
            bq = min(q, key=q.get)
            gm = ev["gmv"][COST]
            sdn = {m: gm[m]["net"].std() for m in EUCLIDEAN}
            bg = min(sdn, key=sdn.get)
            tq = tstat(ev["L"]["qlike"][g], ev["L"]["qlike"][bq], 6)
            tg = tstat(gm[g]["net"] ** 2, gm[bg]["net"] ** 2, 21)
            okn[n] = tq[1] <= -3 and tg[1] <= -2
            out.append(f"| {g} | {n} | {bq} | {tq[0]:+.4g} ({tq[1]:+.2f}) | {bg} | {tg[0]:+.3g} ({tg[1]:+.2f}) | {'满足' if okn[n] else '不满足'} |")
        pc_any |= okn[10] and okn[12]
    out += ["", f"**P-c：{'成立' if pc_any else '不成立'}**", ""]
    flags.update({"P-a": pa_any, "P-b": pb_ok, "P-c": pc_any})
    return out, flags


def report_only(R: dict) -> list[str]:
    out = ["## 只报告的部分", ""]
    for n in NS:
        res, ev = R[n]
        tab = summary_table(res, ev)
        nonpd = res["flags"].get("harE_ew_nonpd", 0)
        out += [f"### N = {n}：全部方法的平均损失和 GMV（成本 {COST:.0f} bp）", "",
                f"时点 {len(res['origins'])} 个，目标月 {res['months'][0]} 至 {res['months'][-1]}。"
                f"修复计数：{res['flags']}（harE_ew_nonpd = L0 非正定的月数，占 {nonpd / len(res['origins']):.1%}）。", "",
                "```\n" + tab.to_string(float_format=lambda x: f"{x:.5g}") + "\n```", ""]
        # ranks under each loss
        rk = tab[list(LOSSES)].rank()
        out += ["各损失下的排名（1 = 最好）：", "", "```\n" + rk.to_string(float_format=lambda x: f"{x:.0f}") + "\n```", ""]
        # cost sensitivity
        cs = pd.DataFrame({f"{c:.0f}bp": {m: ev["gmv"][c][m]["net"].std() * np.sqrt(PPY) * 100 for m in ev["gmv"][c]}
                           for c in ev["gmv"]})
        out += ["GMV 净 SD（%）对成本的敏感性：", "", "```\n" + cs.round(3).to_string() + "\n```", ""]
        # degraded proxy and subperiods for twins
        rows = []
        months = pd.PeriodIndex(res["months"], freq="M")
        for g, e in TWINS + (("harLog_bc", "harLog"),):
            for ln in ("qlike", "le2", "airm2", "bw2"):
                full = tstat(ev["L"][ln][g], ev["L"][ln][e], 6)
                deg = tstat(ev["Ld"][ln][g], ev["Ld"][ln][e], 6)
                r = {"pair": f"{g}-{e}", "loss": ln, "full_diff": full[0], "full_t": full[1],
                     "degraded_diff": deg[0], "degraded_t": deg[1]}
                for lab, lo, hi in (("74-90", "1974-01", "1990-12"), ("91-06", "1991-01", "2006-12")):
                    msk = (months >= pd.Period(lo, "M")) & (months <= pd.Period(hi, "M"))
                    sub = tstat(ev["L"][ln][g][msk], ev["L"][ln][e][msk], 6)
                    r[f"{lab}_t"] = sub[1]
                rows.append(r)
        out += ["孪生对：完整代理、退化代理（每月前 2/3 交易日）、两个子时期（t 值）：", "",
                "```\n" + pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:+.4g}") + "\n```", ""]
        # relative intrinsic vs robust advantage: ratio of mean diffs scaled by base mean loss
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "g2_forecasts.pkl"
    if "--eval-only" in sys.argv:
        raw = pickle.loads(cache.read_bytes())
    else:
        raw = {n: compute(n) for n in NS}
        cache.write_bytes(pickle.dumps(raw))
    R = {n: (raw[n], evaluate(raw[n])) for n in NS}
    dec, flags = decide(R)
    g1 = (OUT / "g1_decision.md").read_text() if (OUT / "g1_decision.md").exists() else ""
    g1_pass = "**G1：通过**" in g1
    promising = g1_pass and (flags["P-a"] or flags["P-b"] or flags["P-c"])
    head = ["# 关口 G2：Ken French 行业组合，探索期（自动生成）", "",
            "预先登记：`notes/preregistration_gate1.md`。主样本 N=10，确认样本 N=12。目标为下月每日已实现二阶矩 P_{t+1}。", "",
            f"- G1（见 `g1_decision.md`）：{'通过' if g1_pass else '不通过或尚未运行'}",
            f"- P-a：{'成立' if flags['P-a'] else '不成立'}；P-b：{'成立' if flags['P-b'] else '不成立'}；P-c：{'成立' if flags['P-c'] else '不成立'}", "",
            f"**关口 G：{'promising，进入阶段 2' if promising else '不 promising'}**", ""]
    text = "\n".join(head + dec + report_only(R))
    (OUT / "g2_decision.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
