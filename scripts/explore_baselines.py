"""Development check of the strong baselines on exploration data only (US 10 / 12 industries,
1963-07 .. 2006-12). Not a registered test.

Usage: .venv/bin/python scripts/explore_baselines.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rce.baselines import DccNl, har_drd_log, har_log_corrected  # noqa: E402
from rce.calibrated import Calibrated  # noqa: E402
from rce.data import load_industry, monthly_panel  # noqa: E402
from rce.evaluate import gmv_backtest, qlike  # noqa: E402
from rce.models import MonthlyModels, daily_forecasts  # noqa: E402
from rce.stats import hac_tstat  # noqa: E402
from rce.theory import airm_scale  # noqa: E402

OUT = ROOT / "results" / "explore_baselines"
KEEP = ("ewmaE", "gesAI", "harLog", "harLog_bc", "harDRD", "harE_sh")


def run(n: int, win: int = 120) -> pd.DataFrame:
    panel = monthly_panel(load_industry(n))
    mm = MonthlyModels(panel, win=win)
    c = airm_scale(mm.N, 21)
    cal = {k: Calibrated(panel.P, k, win, base_paths=mm.paths[k]) for k in ("E", "AI")}
    dcc = DccNl(panel, horizon=21)
    origins = list(range(win + 11, mm.M - 1))
    F: dict[str, list] = {}
    tm = {"base": 0.0, "dcc": 0.0, "har": 0.0}
    for t in origins:
        t0 = time.time()
        f = {k: v for k, v in mm.forecast(t).items() if k in KEEP}
        f.update(daily_forecasts(panel, t, ("nl250", "nl1260")))
        f["calE"], f["calAI"] = cal["E"].forecast(t), cal["AI"].forecast(t)
        t1 = time.time()
        f["dccnl"] = dcc.forecast(t)
        t2 = time.time()
        f["harDRD_log"], _ = har_drd_log(panel.P, t, win)
        f.update(har_log_corrected(mm.logP, panel.P, t, win, c))
        t3 = time.time()
        tm["base"] += t1 - t0; tm["dcc"] += t2 - t1; tm["har"] += t3 - t2
        for m, H in f.items():
            F.setdefault(m, []).append(H)
    tg = [panel.P[t + 1] for t in origins]
    R_hold = [panel.R[panel.days_of(t + 1)] for t in origins]
    Q = {m: np.array([qlike(H, P) for H, P in zip(Hs, tg)]) for m, Hs in F.items()}
    rows = []
    for m, Hs in F.items():
        g = gmv_backtest(R_hold, np.stack(Hs), 10.0)
        d = hac_tstat(Q[m] - Q["ewmaE"], lags=6) if m != "ewmaE" else (0.0, 0.0, 0.0)
        rows.append({"data": f"US{n}", "model": m, "qlike": Q[m].mean(), "d_vs_ewmaE": d[0], "t": d[2],
                     "gmv_sd_net_%": g["net"].std() * np.sqrt(252) * 100, "turnover": g["turnover"][1:].mean()})
    ab = np.array(dcc.params)
    print(f"US{n}: {len(origins)} origins; seconds {tm}; DCC a median {np.median(ab[:, 0]):.3f}, "
          f"b median {np.median(ab[:, 1]):.3f}", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tab = pd.concat([run(10), run(12)], ignore_index=True)
    tab.to_csv(OUT / "explore_baselines.csv", index=False)
    for d, g in tab.groupby("data", sort=False):
        print("\n" + d)
        print(g.drop(columns="data").sort_values("qlike").to_string(index=False, float_format=lambda x: f"{x:.4f}"))
