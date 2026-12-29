"""Exploration (not a registered test): does a level-calibrated geometric forecast beat arithmetic
EWMA under QLIKE?  Data: US industries <= 2006 (exploration) and A-share portfolios 1997-2026
(the A-share holdout was consumed by CN-2, so all of it is exploratory now).

Usage: .venv/bin/python scripts/explore_cgs.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rce.calibrated import Calibrated  # noqa: E402
from rce.cn_data import load_cn_panel  # noqa: E402
from rce.cn_universe import GRID_START, build_universe, load_sectors, portfolio_returns  # noqa: E402
from rce.data import block_panel, load_industry, monthly_panel  # noqa: E402
from rce.evaluate import frob2, gmv_backtest, qlike  # noqa: E402
from rce.models import MonthlyModels, daily_forecasts  # noqa: E402
from rce.stats import hac_tstat  # noqa: E402
from rce.theory import airm_scale  # noqa: E402

OUT = ROOT / "results" / "explore_cgs"
KINDS = {"E": "ewmaE", "LE": "ewmaLE", "AI": "gesAI", "BW": "gesBW"}
PAIRS: list = []


def run(name: str, panel, win: int, cost: float) -> pd.DataFrame:
    mm = MonthlyModels(panel, win=win)
    cal = {k: Calibrated(panel.P, k, win, base_paths=mm.paths[k]) for k in KINDS}
    origins = list(range(win + 11, mm.M - 1))
    c = airm_scale(mm.N, int(round(panel.n_days.mean())))
    F: dict[str, list] = {}
    for t in origins:
        f = {v: mm.paths[k][mm.select_alpha(k, t)][t] for k, v in KINDS.items()}
        f["gesAI/c"] = f["gesAI"] / c
        f["ewmaLE/c"] = f["ewmaLE"] / c
        for k in KINDS:
            f[f"cal{k}"] = cal[k].forecast(t)
        d = daily_forecasts(panel, t, ("nl250", "roll250"))
        f.update(d)
        for m, H in f.items():
            F.setdefault(m, []).append(H)
    tg = [panel.P[t + 1] for t in origins]
    R_hold = [panel.R[panel.days_of(t + 1)] for t in origins]
    rows = []
    base_q = np.array([qlike(H, P) for H, P in zip(F["ewmaE"], tg)])
    base_g = gmv_backtest(R_hold, np.stack(F["ewmaE"]), cost)["net"] ** 2
    for m, Hs in F.items():
        q = np.array([qlike(H, P) for H, P in zip(Hs, tg)])
        fr = np.mean([frob2(H, P) for H, P in zip(Hs, tg)])
        T = np.mean([np.trace(np.linalg.solve(H, P)) / mm.N for H, P in zip(Hs, tg)])
        ld = np.mean([np.linalg.slogdet(H)[1] / mm.N for H in Hs])
        g = gmv_backtest(R_hold, np.stack(Hs), cost)
        dq = hac_tstat(q - base_q, lags=6) if m != "ewmaE" else (0.0, 0.0, 0.0)
        dg = hac_tstat(g["net"] ** 2 - base_g, lags=21) if m != "ewmaE" else (0.0, 0.0, 0.0)
        rows.append({"data": name, "model": m, "qlike": q.mean(), "d_qlike": dq[0], "t_qlike": dq[2],
                     "qlike_best_static_scale": ld + 1 + np.log(T), "mean_tr(H^-1 P)/N": T, "frob2": fr,
                     "gmv_sd_net_%": g["net"].std() * np.sqrt(250) * 100, "t_gmv": dg[2],
                     "turnover": g["turnover"][1:].mean()})
    # pairwise comparisons and the selected smoothing speeds
    Q = {m: np.array([qlike(H, P) for H, P in zip(Hs, tg)]) for m, Hs in F.items()}
    G = {m: gmv_backtest(R_hold, np.stack(Hs), cost)["net"] ** 2 for m, Hs in F.items()}
    pairs = []
    for x, y in (("calAI", "calE"), ("calLE", "calE"), ("calAI", "gesAI/c"), ("calAI", "nl250"), ("calE", "nl250"),
                 ("gesAI/c", "gesAI"), ("gesAI/c", "ewmaE")):
        dq, dg = hac_tstat(Q[x] - Q[y], lags=6), hac_tstat(G[x] - G[y], lags=21)
        pairs.append({"data": name, "pair": f"{x} - {y}", "d_qlike": dq[0], "t_qlike": dq[2], "t_gmv": dg[2]})
    sel = {k: pd.Series([cal[k].select(t) for t in origins]).value_counts().head(3).to_dict() for k in ("E", "AI")}
    sel["ewmaE alpha"] = pd.Series([mm.select_alpha("E", t) for t in origins]).value_counts().head(3).to_dict()
    gap = (Q["gesAI"] - Q["ewmaE"]).mean()
    print(f"{name}: {len(origins)} origins, c = {c:.4f}; share of gesAI QLIKE gap removed by 1/c: "
          f"{1 - (Q['gesAI/c'] - Q['ewmaE']).mean() / gap:.0%}; LE: "
          f"{1 - (Q['ewmaLE/c'] - Q['ewmaE']).mean() / (Q['ewmaLE'] - Q['ewmaE']).mean():.0%}", flush=True)
    print("  selected (alpha, beta):", sel, flush=True)
    PAIRS.append(pd.DataFrame(pairs))
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tabs = []
    for n in (10, 12):
        tabs.append(run(f"US{n} 1974-2006", monthly_panel(load_industry(n)), 120, 10.0))
    U = build_universe(load_cn_panel("1996-01-01", "2026-12-31", holdout_ok=True), grid_start=GRID_START)
    sec = load_sectors(U.codes)
    for kind, lab in (("ind", "CN S-ind 2002-2026"), ("liq", "CN S-liq 2002-2026")):
        tabs.append(run(lab, block_panel(portfolio_returns(U, kind, sec)), 48, 20.0))
    tab = pd.concat(tabs, ignore_index=True)
    tab.to_csv(OUT / "explore_cgs.csv", index=False)
    pr = pd.concat(PAIRS, ignore_index=True)
    pr.to_csv(OUT / "explore_cgs_pairs.csv", index=False)
    print("\n" + pr.to_string(index=False, float_format=lambda x: f"{x:+.4g}"))
    with pd.option_context("display.width", 250):
        for d, g in tab.groupby("data", sort=False):
            print("\n" + d)
            print(g.drop(columns="data").to_string(index=False, float_format=lambda x: f"{x:.5g}"))


if __name__ == "__main__":
    main()
