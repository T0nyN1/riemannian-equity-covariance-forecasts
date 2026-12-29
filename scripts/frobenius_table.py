"""Squared Frobenius loss of the two geometric smoothers against arithmetic EWMA, in every sample of
the paper's reversal table. Reads stored forecasts or losses only; nothing is re-estimated.

The QLIKE column is recomputed with the same code and must reproduce the paper's table, which checks
that samples, pooling and HAC lags are the registered ones. The Frobenius comparison itself was not
part of any pre-specified test.

Usage: .venv/bin/python scripts/frobenius_table.py
Writes results/frobenius/frobenius.csv
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import run_cf1 as cf1  # noqa: E402
from rce.reduced import g2_loss  # noqa: E402
from rce.stats import hac_tstat  # noqa: E402

RES = ROOT / "results"
TWINS = (("ewmaLE", "ewmaE"), ("gesAI", "ewmaE"))
# QLIKE t-statistics printed in the paper's reversal table: (LE-EWMA, AIRM smoothing)
PAPER = {"G: US 10 industries": (7.4, 6.7), "G: US 12 industries": (7.9, 7.2),
         "CN-1: sectors": (5.2, 5.1), "CN-1: volume groups": (3.3, 3.5), "CN-1: stock groups": (2.7, 2.7),
         "CN-2: sectors": (5.7, 5.2), "CN-2: volume groups": (3.0, 3.4), "CN-2: stock groups": (4.6, 4.3),
         "CF-1: 21-day blocks": (6.7, 6.2), "CF-1: 63-day blocks": (5.5, 5.1), "CF-1: US 10, 12 after 2006": (4.4, 4.2),
         "ID-1: P30, 5 minutes": (18.7, 19.1), "ID-1: P10, 15 minutes": (17.0, 16.7), "ID-1: K30, 5 minutes": (10.8, 11.0)}


def load(rel: str):
    with open(RES / rel, "rb") as f:
        return pickle.load(f)


def samples() -> dict:
    """name -> (function(loss, model) -> per-period series, HAC lags)"""
    out = {}
    g = load("gate1/g2_forecasts.pkl")
    for n in (10, 12):
        out[f"G: US {n} industries"] = (lambda ln, m, r=g[n]: pd.Series(g2_loss(r, ln, m)), 6)
    for test, path in (("CN-1", "cn1/cn1_units.pkl"), ("CN-2", "cn2_holdout/cn2_units.pkl")):
        R = load(path)
        for key, lab in (("S-ind", "sectors"), ("S-liq", "volume groups"), ("S-stk", "stock groups")):
            def f(ln, m, units=R[key]["units"]):
                s = pd.concat([pd.Series(u["L"][ln][m], index=u["blocks"]) for u in units])
                return s.groupby(level=0).mean().sort_index()
            out[f"{test}: {lab}"] = (f, 6)
    C = load("cf1/cf1_units.pkl")
    fam = {k: [c for c in C if C[c]["fam"] == k] for k in ("F21", "F63")}
    for lab, cfgs, which, lags in (("21-day blocks", fam["F21"], "fresh", 6), ("63-day blocks", fam["F63"], "fresh", 4),
                                   ("US 10, 12 after 2006", ["U10", "U12"], "post", 6)):
        out[f"CF-1: {lab}"] = (lambda ln, m, c=cfgs, w=which: cf1.pool(C, c, lambda u: u["L"][ln][m], w), lags)
    D = load("id1_intraday/id1_units.pkl")
    for cell, lab in (("P30@5", "P30, 5 minutes"), ("P10@15", "P10, 15 minutes"), ("K30@5", "K30, 5 minutes")):
        out[f"ID-1: {lab}"] = (lambda ln, m, u=D[cell]: pd.Series(u["L"][ln][m]), 10)
    if (RES / "us1" / "us1_losses.pkl").exists():
        out["US-1: 50 US stocks"] = (lambda ln, m, u=load("us1/us1_losses.pkl"): pd.Series(u["S"][m][ln]), 10)
    return out


def main() -> None:
    rows = []
    for name, (f, lags) in samples().items():
        r = {"sample": name}
        for g, e in TWINS:
            for ln in ("qlike", "frob2"):
                a, b = f(ln, g).align(f(ln, e), join="inner")
                d = (a - b).dropna()
                r[f"{g}_t_{ln}"] = hac_tstat(d.to_numpy(), lags)[2]
                if ln == "frob2":
                    r[f"{g}_rel_frob2"] = d.mean() / b.mean()
        r["periods"] = len(d)
        rows.append(r)
    x = pd.DataFrame(rows).set_index("sample")
    for i, (g, _) in enumerate(TWINS):
        for s, v in PAPER.items():
            assert abs(x.loc[s, f"{g}_t_qlike"] - v[i]) <= 0.051, (s, g, x.loc[s, f"{g}_t_qlike"], v[i])
    (RES / "frobenius").mkdir(exist_ok=True)
    x.round(6).to_csv(RES / "frobenius" / "frobenius.csv")
    print(x.to_string(float_format=lambda v: f"{v:+.3f}"))
    print("QLIKE columns reproduce the paper's table")


if __name__ == "__main__":
    main()
