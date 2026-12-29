"""A-share test CN-3 of the unit-determinant calibrated smoother (calDet); pre-registered in
notes/preregistration_cn3_caldet.md. Same data design as the A-share part of explore_cgs.py.

Usage: .venv/bin/python scripts/run_cn3.py
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rce.baselines import DccNl, har_drd_log  # noqa: E402
from rce.calibrated import Calibrated, normalised_path  # noqa: E402
from rce.cn_data import load_cn_panel  # noqa: E402
from rce.cn_universe import GRID_START, build_universe, load_sectors, portfolio_returns  # noqa: E402
from rce.data import block_panel  # noqa: E402
from rce.evaluate import gmv_backtest, qlike  # noqa: E402
from rce.models import ALPHAS, MonthlyModels, daily_forecasts  # noqa: E402
from rce.stats import hac_tstat  # noqa: E402

OUT = ROOT / "results" / "cn3_caldet"
WIN, COST, PPY = 48, 20.0, 242
SPLIT = pd.Timestamp("2015-01-01")
TESTS = (("D1", "calDet", "ewmaE"), ("D2", "calDet", "calE"), ("D3", "calDet", "calAI"))
EXTRA = (("calTr", "calE"), ("calTr", "ewmaE"), ("calDet", "calTr"), ("calDet", "dccnl"), ("calDet", "harDRD_log"),
         ("calDet", "nl250"), ("calE", "ewmaE"), ("calAI", "calE"), ("dccnl", "ewmaE"), ("harDRD_log", "ewmaE"))


def run(panel) -> dict:
    P = panel.P
    mm = MonthlyModels(panel, win=WIN)
    bases = {"E": mm.paths["E"], "AI": mm.paths["AI"],
             "Tr": {a: normalised_path(P, a, "trace") for a in ALPHAS},
             "Det": {a: normalised_path(P, a, "det") for a in ALPHAS}}
    cal = {k: Calibrated(P, k, WIN, base_paths=b) for k, b in bases.items()}
    dcc = DccNl(panel, horizon=panel.n_days[0])
    origins = list(range(WIN + 11, mm.M - 1))
    F: dict[str, list] = {}
    sel = []
    for t in origins:
        f = {"ewmaE": mm.paths["E"][mm.select_alpha("E", t)][t], **{f"cal{k}": c.forecast(t) for k, c in cal.items()},
             **daily_forecasts(panel, t, ("nl250",)), "dccnl": dcc.forecast(t), "harDRD_log": har_drd_log(P, t, WIN)[0]}
        sel.append(cal["Det"].select(t))
        for k, H in f.items():
            F.setdefault(k, []).append(H)
    tg = [P[t + 1] for t in origins]
    R_hold = [panel.R[panel.days_of(t + 1)] for t in origins]
    Q = {k: np.array([qlike(H, X) for H, X in zip(Hs, tg)]) for k, Hs in F.items()}
    G = {k: gmv_backtest(R_hold, np.stack(Hs), COST) for k, Hs in F.items()}
    return {"Q": Q, "G": G, "end": pd.DatetimeIndex([panel.months[t + 1] for t in origins]), "sel": sel, "m": int(panel.n_days[0])}


def tq(u: dict, a: str, b: str, keep=None) -> tuple[float, float]:
    d = u["Q"][a] - u["Q"][b]
    mean, _, t = hac_tstat(d if keep is None else d[keep], lags=6)
    return mean, t


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    U = build_universe(load_cn_panel("1996-01-01", "2026-12-31", holdout_ok=True), grid_start=GRID_START)
    sec = load_sectors(U.codes)
    R = {s: run(block_panel(portfolio_returns(U, kind, sec))) for s, kind in (("S-ind", "ind"), ("S-liq", "liq"))}
    (OUT / "cn3_units.pkl").write_bytes(pickle.dumps(R))
    out = ["# A 股检验 CN-3：calDet（自动生成）", "", "预先登记：`notes/preregistration_cn3_caldet.md`。QLIKE 差，括号内是 HAC t。", "",
           f"目标区块 {len(R['S-ind']['end'])} 个，{R['S-ind']['end'][0].date()} 至 {R['S-ind']['end'][-1].date()}。", "",
           "| 检验 | 比较 | S-ind（主，t ≤ −3） | S-liq（确认，t ≤ −2） | 结论 |", "|---|---|---|---|---|"]
    for key, a, b in TESTS:
        (m1, t1), (m2, t2) = tq(R["S-ind"], a, b), tq(R["S-liq"], a, b)
        verdict = ("确认" if t2 <= -2 else "主设定成立，确认设定不满足") if t1 <= -3 else ("方向一致，未达门槛" if t1 <= -2 else "不支持")
        out.append(f"| {key} | {a} − {b} | {m1:+.4f} ({t1:+.2f}) | {m2:+.4f} ({t2:+.2f}) | {verdict} |")
    out += ["", "## 只报告", "", "| 比较 | 设定 | 全样本 | 2015 年以前的 t | 2015 年以后的 t | GMV 日净收益平方差的 t |", "|---|---|---|---|---|---|"]
    for a, b in [(x, y) for _, x, y in TESTS] + list(EXTRA):
        for s, u in R.items():
            pre = u["end"] < SPLIT
            m, t = tq(u, a, b)
            g = hac_tstat(u["G"][a]["net"] ** 2 - u["G"][b]["net"] ** 2, lags=21)[2]
            out.append(f"| {a} − {b} | {s} | {m:+.4f} ({t:+.2f}) | {tq(u, a, b, pre)[1]:+.2f} | {tq(u, a, b, ~pre)[1]:+.2f} | {g:+.2f} |")
    for s, u in R.items():
        tab = pd.DataFrame({"qlike": {k: v.mean() for k, v in u["Q"].items()},
                            "gmv_sd_net_%": {k: g["net"].std() * np.sqrt(PPY) * 100 for k, g in u["G"].items()},
                            "turnover": {k: g["turnover"][1:].mean() for k, g in u["G"].items()}}).sort_values("qlike")
        out += ["", f"### {s}", "", "```\n" + tab.to_string(float_format=lambda x: f"{x:.4f}") + "\n```", "",
                f"calDet 最常选的 (α, β)：{pd.Series(u['sel']).value_counts().head(3).to_dict()}。"]
    text = "\n".join(out)
    (OUT / "cn3_decision.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
