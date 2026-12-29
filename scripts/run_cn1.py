"""Gate CN-1: A-share replication (exploration window <= 2014-12-31), pre-registered in
notes/preregistration_cn1.md; and the one-shot holdout test CN-2 (2015+), pre-registered in
notes/preregistration_cn2_holdout.md. Same models, losses and tests in both modes.

Usage: .venv/bin/python scripts/run_cn1.py [--eval-only]              # CN-1, exploration
       .venv/bin/python scripts/run_cn1.py --holdout [--eval-only]    # CN-2, holdout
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

from rce.cn_data import load_cn_panel  # noqa: E402
from rce.cn_universe import (BLOCK, GRID_START, HIST_BLOCKS, MIN_TRADED, REFORM, build_universe,  # noqa: E402
                             formation_blocks, load_sectors, portfolio_returns, stock_groups)
from rce.data import block_panel, realized_proxy  # noqa: E402
from rce.evaluate import LOSSES, gmv_backtest  # noqa: E402
from rce.models import EUCLIDEAN, GEOMETRIC, forecast_all  # noqa: E402
from rce.stats import hac_tstat  # noqa: E402
from rce.theory import airm_scale  # noqa: E402

HOLDOUT = "--holdout" in sys.argv
OUT = ROOT / "results" / ("cn2_holdout" if HOLDOUT else "cn1")
TAG = "cn2" if HOLDOUT else "cn1"
N_EXPLORE = 207          # blocks 0..206 end on 2014-12-31; block 207 onwards is the holdout
HOLDOUT_END = "2026-12-31"
WIN = 48
FIRST = WIN + 11
N, M_DAYS, DEG_DAYS = 10, BLOCK, 14
C = airm_scale(N, M_DAYS)
SCALES = tuple(np.round(np.arange(0.5, 1.2001, 0.05), 2))
COSTS = (10.0, 20.0, 40.0)
COST = 20.0
PPY = 242
SETTINGS = ("S-ind", "S-liq", "S-stk")
NAMES = {"S-ind": "S-ind 行业组合（主）", "S-liq": "S-liq 流动性分组（确认）", "S-stk": "S-stk 个股分组（确认）"}
PAIRS = (("ewmaLE", "ewmaE", "le2"), ("gesAI", "ewmaE", "airm2"))
LAB = {"le2": "LE²", "airm2": "AIRM²"}
HAR_TWINS = (("harLog", "harE_sh"), ("harAI", "harE_sh"))


def unit_losses(F: dict, targets: np.ndarray, degraded: np.ndarray) -> dict:
    """Loss arrays for one unit (one set of 10 assets). L, Ld: [loss][model]; Ls: [loss][scale]."""
    F = dict(F)
    F["ewmaE_c"] = C * F["ewmaE"]
    models = [m for m in F if m != "harE_ew"]
    tab = lambda tg: {ln: {m: np.array([lf(H, P) for H, P in zip(F[m], tg)]) for m in models}  # noqa: E731
                      for ln, lf in LOSSES.items()}
    Ls = {ln: {s: np.array([lf(s * H, P) for H, P in zip(F["ewmaE"], targets)]) for s in SCALES}
          for ln, lf in LOSSES.items() if ln != "frob2"}
    return {"L": tab(targets), "Ld": tab(degraded), "Ls": Ls}


def restrict(unit: dict, keep: np.ndarray) -> dict:
    """Keep the target blocks flagged in `keep`."""
    cut = lambda d: {a: {b: v[keep] for b, v in x.items()} for a, x in d.items()}  # noqa: E731
    return {"blocks": unit["blocks"][keep], "deg_ok": unit["deg_ok"][keep],
            "L": cut(unit["L"]), "Ld": cut(unit["Ld"]), "Ls": cut(unit["Ls"])}


def compute_portfolio(U, kind: str, sectors, first_origin: int = FIRST) -> dict:
    rets = portfolio_returns(U, kind, sectors)
    panel = block_panel(rets, BLOCK)
    assert panel.P.shape[0] == U.n_blocks
    t0 = time.time()
    origins, F, flags = forecast_all(panel, list(range(first_origin, U.n_blocks - 1)), win=WIN)
    targets = np.stack([panel.P[t + 1] for t in origins])
    degraded = np.stack([realized_proxy(panel.R[panel.days_of(t + 1)[:DEG_DAYS]]) for t in origins])
    R_hold = [panel.R[panel.days_of(t + 1)] for t in origins]
    unit = {"blocks": np.array(origins) + 1, "deg_ok": np.ones(len(origins), bool), **unit_losses(F, targets, degraded)}
    gmv = {c: {m: gmv_backtest(R_hold, F[m], cost_bps=c) for m in F if m != "harE_ew"} for c in COSTS}
    print(f"{kind}: {len(origins)} origins, targets {panel.months[origins[0] + 1].date()}..{panel.months[-1].date()}, "
          f"{time.time() - t0:.0f}s, flags {flags}", flush=True)
    return {"units": [unit], "flags": flags, "n_forecasts": len(origins), "gmv": gmv,
            "block_end": [str(d.date()) for d in panel.months]}


def compute_stocks(U, first_formation: int = 0, min_target: int = 0) -> dict:
    bt = U.block_traded()
    units, flags, nf, info = [], {}, 0, []
    t0 = time.time()
    for b in formation_blocks(U):
        if b < first_formation:
            continue
        groups = stock_groups(U, b, bt)
        last = min(b + REFORM, U.n_blocks - 1)
        n_alive = 0
        for g in groups:
            alive = []
            for k in range(b + 1, last + 1):               # global target blocks, cumulative survival
                if bt[k, g].min() < MIN_TRADED:
                    break
                alive.append(k)
            if not alive:
                continue
            # the slice stops at the last surviving target block: later blocks may hold a
            # fully suspended member, whose proxy is singular and has no matrix logarithm
            lo = U.rows(b - HIST_BLOCKS + 1).start
            hi = U.rows(alive[-1]).stop
            rets = pd.DataFrame(U.R0[lo:hi][:, g], index=U.dates[lo:hi])
            panel = block_panel(rets, BLOCK)
            off = b - HIST_BLOCKS + 1                      # global block of local block 0
            origins = [k - 1 - off for k in alive]
            assert origins[0] == FIRST
            _, F, fl = forecast_all(panel, origins, win=WIN)
            for kf, v in fl.items():
                flags[kf] = flags.get(kf, 0) + v
            targets = np.stack([panel.P[t + 1] for t in origins])
            degraded = np.stack([realized_proxy(panel.R[panel.days_of(t + 1)[:DEG_DAYS]]) for t in origins])
            deg_ok = np.array([U.traded[U.rows(k).start: U.rows(k).start + DEG_DAYS][:, g].sum(axis=0).min() >= 10
                               for k in alive])
            unit = {"blocks": np.array(alive), "deg_ok": deg_ok, **unit_losses(F, targets, degraded)}
            keep = unit["blocks"] >= min_target
            if not keep.any():
                continue
            units.append(restrict(unit, keep))
            nf += int(keep.sum())
            n_alive += 1
        info.append((b, str(U.dates[U.rows(b).stop - 1].date()), len(groups), n_alive))
        print(f"stk formation block {b} ({info[-1][1]}): {len(groups)} groups, {n_alive} with forecasts, "
              f"{time.time() - t0:.0f}s", flush=True)
    return {"units": units, "flags": flags, "n_forecasts": nf, "formations": info}


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
def series(units: list, fn) -> pd.Series:
    """Per-unit quantity fn(unit) -> array over that unit's blocks; mean across units by block."""
    s = pd.concat([pd.Series(fn(u), index=u["blocks"]) for u in units])
    return s.groupby(level=0).mean().sort_index().dropna()


def tstat(s: pd.Series) -> tuple[float, float, int]:
    mean, se, t = hac_tstat(s.to_numpy(), lags=6)
    return float(mean), float(t), len(s)


def diff(units, tab: str, loss: str, a, b) -> pd.Series:
    return series(units, lambda u: u[tab][loss][a] - u[tab][loss][b])


def did(units, loss: str, a: str, b: str) -> pd.Series:
    return series(units, lambda u: np.where(u["deg_ok"], (u["Ld"][loss][a] - u["Ld"][loss][b])
                                            - (u["L"][loss][a] - u["L"][loss][b]), np.nan))


def fmt(x: tuple) -> str:
    return f"{x[0]:+.4g} ({x[1]:+.2f})"


def sign_ok(t: float, direction: int, thr: float) -> bool:
    return t * direction >= thr


def decide(R: dict) -> tuple[list[str], dict]:
    out, flags = [], {}
    thr = {"S-ind": 3.0, "S-liq": 2.0, "S-stk": 2.0}

    def test(title: str, rows: list, key: str) -> None:
        """rows: (label, [(column name, fn(units) -> Series, direction)])."""
        cols = [c for c, _, _ in rows[0][1]]
        out.extend([f"## {title}", "", "| 检验 | 设定 | " + " | ".join(cols) + " | 结果 |", "|---|---|" + "---|" * (len(cols) + 1)])
        ok_all = {s: True for s in SETTINGS}
        for label, specs in rows:
            for s in SETTINGS:
                cells, ok = [], True
                for _, fn, direction in specs:
                    x = tstat(fn(R[s]["units"]))
                    cells.append(fmt(x))
                    if direction:
                        ok &= sign_ok(x[1], direction, thr[s])
                ok_all[s] &= ok
                out.append(f"| {label} | {NAMES[s]} | " + " | ".join(cells) + f" | {'满足' if ok else '不满足'} |")
        flags[key] = {"primary": ok_all["S-ind"], "confirmed": ok_all["S-liq"] and ok_all["S-stk"], **ok_all}
        v = flags[key]
        verdict = "成立并得到确认" if v["primary"] and v["confirmed"] else (
            "主设定成立，确认不完整" if v["primary"] else "主设定不成立")
        out.extend(["", f"**{key}：{verdict}**（S-ind {'✓' if v['S-ind'] else '✗'}，S-liq {'✓' if v['S-liq'] else '✗'}，"
                    f"S-stk {'✓' if v['S-stk'] else '✗'}）", ""])

    L = lambda loss, a, b: (lambda units: diff(units, "L", loss, a, b))  # noqa: E731
    test("H1 度量反转（几何 − 欧氏孪生；负值表示几何方法损失更小）",
         [(f"{g} − {e}", [(f"{LAB[own]} 差 (t)", L(own, g, e), -1), ("QLIKE 差 (t)", L("qlike", g, e), +1),
                         ("Frobenius² 差 (t)，只报告", L("frob2", g, e), 0)]) for g, e, own in PAIRS], "H1")
    test("H2 偏差机制（harLog_bc − harLog）",
         [("harLog_bc − harLog", [("QLIKE 差 (t)", L("qlike", "harLog_bc", "harLog"), -1),
                                  ("LE² 差 (t)", L("le2", "harLog_bc", "harLog"), +1),
                                  ("AIRM² 差 (t)，只报告", L("airm2", "harLog_bc", "harLog"), 0)])], "H2")
    test(f"H3 闭式预测（{C:.4f}·ewmaE − ewmaE）",
         [(f"{C:.4f}·ewmaE − ewmaE", [("AIRM² 差 (t)", L("airm2", "ewmaE_c", "ewmaE"), -1),
                                      ("QLIKE 差 (t)", L("qlike", "ewmaE_c", "ewmaE"), +1),
                                      ("LE² 差 (t)，只报告", L("le2", "ewmaE_c", "ewmaE"), 0)])], "H3")
    test("H4 噪声越大扭曲越大（退化代理下的孪生对差 − 完整代理下的孪生对差）",
         [(f"{g} − {e}", [(f"{LAB[own]} 的变化 (t)", (lambda units, g=g, e=e, own=own: did(units, own, g, e)), -1),
                         ("QLIKE 的变化 (t)，只报告", (lambda units, g=g, e=e: did(units, "qlike", g, e)), 0)])
          for g, e, own in PAIRS], "H4")

    # HD
    out += ["## HD 没有几何方法真的更好", "", "| 几何方法 | 设定 | QLIKE 最好的欧氏方法 | QLIKE 差 (t) |", "|---|---|---|---|"]
    beats = {g: [] for g in GEOMETRIC}
    for s in SETTINGS:
        units = R[s]["units"]
        q = {m: series(units, lambda u, m=m: u["L"]["qlike"][m]).mean() for m in EUCLIDEAN}
        q = {m: v for m, v in q.items() if np.isfinite(v)}
        best = min(q, key=q.get)
        for g in GEOMETRIC:
            x = tstat(diff(units, "L", "qlike", g, best))
            beats[g].append(x[1] <= -thr[s])
            out.append(f"| {g} | {NAMES[s]} | {best} | {fmt(x)} |")
    overturned = [g for g, v in beats.items() if all(v)]
    flags["HD"] = {"holds": not overturned, "overturned_by": overturned}
    out += ["", f"**HD：{'维持' if not overturned else '被推翻，' + '、'.join(overturned)}**", ""]
    return out, flags


def summary(units: list) -> pd.DataFrame:
    models = list(units[0]["L"]["qlike"])
    return pd.DataFrame({ln: {m: series(units, lambda u, m=m, ln=ln: u["L"][ln][m]).mean() for m in models}
                         for ln in LOSSES})


def report_only(R: dict) -> list[str]:
    out = ["## 只报告的部分", ""]
    for s in SETTINGS:
        res = R[s]
        units = res["units"]
        tab = summary(units)
        nb = len(series(units, lambda u: u["L"]["qlike"]["ewmaE"]))
        nonpd = res["flags"].get("harE_ew_nonpd", 0)
        out += [f"### {NAMES[s]}", "",
                f"目标区块 {nb} 个，预测 {res['n_forecasts']} 次。修复计数：{res['flags']}。"
                f"L0 非正定占 {nonpd / res['n_forecasts']:.1%}。", ""]
        if s == "S-stk":
            out += ["换组情况（区块，日期，组数，有预测的组数）：" + "；".join(f"{b}，{d}，{g}，{a}" for b, d, g, a in res["formations"]), ""]
        if "gmv" in res:
            g = res["gmv"]
            tab["gmv_sd_net_%"] = pd.Series({m: g[COST][m]["net"].std() * np.sqrt(PPY) * 100 for m in g[COST]})
            tab["turnover"] = pd.Series({m: g[COST][m]["turnover"][1:].mean() for m in g[COST]})
        out += ["平均损失" + ("和 GMV（成本 20 bp）" if "gmv" in res else "") + "：", "",
                "```\n" + tab.to_string(float_format=lambda x: f"{x:.5g}") + "\n```", "",
                "各损失下的排名（1 = 最好；不含缩放后的 ewmaE_c）：", "",
                "```\n" + tab.drop(index="ewmaE_c")[list(LOSSES)].rank().to_string(float_format=lambda x: f"{x:.0f}") + "\n```", ""]
        if "gmv" in res:
            cs = pd.DataFrame({f"{c:.0f}bp": {m: res["gmv"][c][m]["net"].std() * np.sqrt(PPY) * 100 for m in res["gmv"][c]}
                               for c in COSTS})
            out += ["GMV 净 SD（%）对成本的敏感性：", "", "```\n" + cs.round(3).to_string() + "\n```", ""]
            e = res["gmv"][COST]["ewmaE"]["net"] ** 2
            rows = [{"model": m, "diff_vs_ewmaE": hac_tstat(res["gmv"][COST][m]["net"] ** 2 - e, lags=21)[0],
                     "t": hac_tstat(res["gmv"][COST][m]["net"] ** 2 - e, lags=21)[2]} for m in GEOMETRIC]
            out += ["GMV 日净收益平方差（几何方法 − ewmaE，HAC 21 阶）：", "",
                    "```\n" + pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:+.3g}") + "\n```", ""]
        # HAR twins against the shrink-repaired Euclidean HAR, and subperiods
        rows = []
        pairs = [(g, e) for g, e, _ in PAIRS] + list(HAR_TWINS) + [("harLog_bc", "harLog"), ("ewmaE_c", "ewmaE")]
        for g, e in pairs:
            for ln in ("qlike", "frob2", "le2", "airm2", "bw2"):
                d = diff(units, "L", ln, g, e)
                mid = d.index[len(d) // 2]
                full, h1, h2 = tstat(d), tstat(d[d.index < mid]), tstat(d[d.index >= mid])
                rows.append({"pair": f"{g}-{e}", "loss": ln, "diff": full[0], "t": full[1], "t_first_half": h1[1],
                             "t_second_half": h2[1], "degraded_t": tstat(diff(units, "Ld", ln, g, e))[1]})
        out += ["成对比较：全样本、前后两半、退化代理（t 值）：", "",
                "```\n" + pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:+.4g}") + "\n```", ""]
        # loss-minimising scale of ewmaE
        sc = pd.DataFrame({ln: {sv: series(units, lambda u, sv=sv, ln=ln: u["Ls"][ln][sv]).mean() for sv in SCALES}
                           for ln in ("qlike", "airm2", "le2", "bw2")})
        out += [f"ewmaE 乘以 s 后的平均损失，最小处：{ {ln: float(sc[ln].idxmin()) for ln in sc} }；理论值 c(10, 21) = {C:.4f}。", "",
                "```\n" + sc.to_string(float_format=lambda x: f"{x:.5g}") + "\n```", ""]
    return out


def pooled() -> list[str]:
    """Report-only: the registered statistics on exploration + holdout blocks together."""
    ex = pickle.loads((ROOT / "results" / "cn1" / "cn1_units.pkl").read_bytes())
    ho = pickle.loads((OUT / "cn2_units.pkl").read_bytes())
    rows = []
    for s in SETTINGS:
        units = ex[s]["units"] + ho[s]["units"]
        spec = [(f"H1 {g}-{e} {LAB[own]}", diff(units, "L", own, g, e)) for g, e, own in PAIRS]
        spec += [(f"H1 {g}-{e} QLIKE", diff(units, "L", "qlike", g, e)) for g, e, _ in PAIRS]
        spec += [("H2 harLog_bc-harLog QLIKE", diff(units, "L", "qlike", "harLog_bc", "harLog")),
                 ("H2 harLog_bc-harLog LE²", diff(units, "L", "le2", "harLog_bc", "harLog")),
                 ("H3 c·ewmaE-ewmaE AIRM²", diff(units, "L", "airm2", "ewmaE_c", "ewmaE")),
                 ("H3 c·ewmaE-ewmaE QLIKE", diff(units, "L", "qlike", "ewmaE_c", "ewmaE"))]
        spec += [(f"H4 {g}-{e} {LAB[own]} 的变化", did(units, own, g, e)) for g, e, own in PAIRS]
        for name, d in spec:
            x = tstat(d)
            rows.append({"setting": s, "test": name, "diff": x[0], "t": x[1], "blocks": x[2]})
    return ["## 合并样本（1997–2026，只报告）", "",
            "```\n" + pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:+.4g}") + "\n```", ""]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / f"{TAG}_units.pkl"
    if "--eval-only" in sys.argv:
        R = pickle.loads(cache.read_bytes())
    else:
        if HOLDOUT:
            P = load_cn_panel("1996-01-01", HOLDOUT_END, holdout_ok=True)
            U = build_universe(P, grid_start=GRID_START)
            assert U.dates[U.rows(N_EXPLORE - 1).stop - 1] == pd.Timestamp("2014-12-31")
            fo, ff, mt = N_EXPLORE - 1, N_EXPLORE - 4, N_EXPLORE   # formation 203 feeds targets 207..215
        else:
            P = load_cn_panel("1996-01-01", "2014-12-31")
            U = build_universe(P)
            assert U.dates.max() <= pd.Timestamp("2014-12-31") and U.n_blocks == N_EXPLORE
            fo, ff, mt = FIRST, 0, 0
        sectors = load_sectors(U.codes)
        R = {"S-ind": compute_portfolio(U, "ind", sectors, fo), "S-liq": compute_portfolio(U, "liq", None, fo)}
        cache.write_bytes(pickle.dumps(R))
        R["S-stk"] = compute_stocks(U, ff, mt)
        cache.write_bytes(pickle.dumps(R))
    dec, flags = decide(R)
    hs = ("H1", "H2", "H3", "H4")
    all_pass = all(flags[h]["primary"] and flags[h]["confirmed"] for h in hs) and flags["HD"]["holds"]
    core_fail = not flags["H1"]["primary"] and not flags["H2"]["primary"]
    verdict = ("全部通过" if all_pass else "H1 和 H2 在主设定上都不成立" if core_fail else "部分通过")
    title = "A 股留出期检验 CN-2（2015 年以后，自动生成）" if HOLDOUT else "A 股复现关口 CN-1（自动生成）"
    prereg = "preregistration_cn2_holdout.md" if HOLDOUT else "preregistration_cn1.md"
    head = [f"# {title}", "",
            f"预先登记：`notes/{prereg}`。N = 10，区块为 21 个交易日，拟合窗口 48 个区块。"
            "主设定门槛 |t| ≥ 3，确认设定方向相同且 |t| ≥ 2。", "",
            "| 检验 | S-ind（主） | S-liq | S-stk |", "|---|---|---|---|"]
    head += [f"| {h} | {'✓' if flags[h]['S-ind'] else '✗'} | {'✓' if flags[h]['S-liq'] else '✗'} | {'✓' if flags[h]['S-stk'] else '✗'} |" for h in hs]
    head += ["", f"HD：{'维持' if flags['HD']['holds'] else '被推翻'}", "", f"**{'留出期检验 CN-2' if HOLDOUT else '关口 CN-1'}：{verdict}**", ""]
    text = "\n".join(head + dec + report_only(R) + (pooled() if HOLDOUT else []))
    (OUT / f"{TAG}_decision.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
