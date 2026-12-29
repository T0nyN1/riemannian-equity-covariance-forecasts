"""Level-shape decomposition of QLIKE gaps on the stored results (descriptive, not pre-specified).

For a forecast series, mean QLIKE = mean(log det H)/N + mean(q), q = tr(H^-1 P)/N, and
    mean QLIKE = [mean(ld) + 1 + log mean(q)]  +  [mean(q) - 1 - log mean(q)].
The second bracket is the cost of the average level (zero at the QLIKE-optimal constant rescaling);
the first is what remains at that rescaling ("rest": shape, plus level errors that vary over time).
Both use the proxy only through mean(q), which is linear in the proxy.
Also: the two steps E -> Det -> AI among the calibrated smoothers, and the volatility of the level.

Usage: .venv/bin/python scripts/decompose_level_shape.py
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from rce.stats import hac_tstat  # noqa: E402

OUT = ROOT / "results" / "decomposition"
PAIRS = (("gesAI", "ewmaE"), ("ewmaLE", "ewmaE"), ("gesBW", "ewmaE"), ("harLog", "harE_sh"), ("harAI", "harE_sh"))
STEPS = (("calDet", "calE"), ("calAI", "calDet"), ("calAI", "calE"), ("calLE", "calE"), ("calBW", "calE"))


def samples() -> dict:
    """name -> {"ld": {m: array}, "q": {m: array}, "Q": {m: array}, "ldP": array, "lag": int, "N", "m"}"""
    out = {}
    cf = pickle.loads((ROOT / "results/cf1/cf1_units.pkl").read_bytes())
    for k, u in cf.items():
        if "dropped" in u:
            continue
        keep = np.asarray((u["end"] < pd.Timestamp("1963-07-01")) | (u["start"] >= pd.Timestamp("2007-01-01")))
        Q = {m: v[keep] for m, v in u["L"]["qlike"].items()}
        q = {m: u["T"][m][keep] for m in Q}
        out[f"CF-1 {k}"] = {"Q": Q, "q": q, "ldP": u["ldP"][keep], "lag": 6 if u["fam"] == "F21" else 4, "N": u["N"], "m": u["m"], "kind": "daily returns, US"}
    idr = pickle.loads((ROOT / "results/id1_intraday/id1_units.pkl").read_bytes())
    for k, u in idr.items():
        out[f"ID-1 {k}"] = {"Q": dict(u["L"]["qlike"]), "q": dict(u["T"]), "ldP": u["ldP"], "lag": 10, "N": u["N"], "m": u["m"],
                            "kind": "intraday, A-share stocks" if u["set"] == "K30" else "intraday, A-share portfolios"}
    us = pickle.loads((ROOT / "results/us1/us1_losses.pkl").read_bytes())
    out["US-1"] = {"Q": {m: v["qlike"] for m, v in us["S"].items()}, "q": {m: v["q"] for m, v in us["S"].items()}, "ldP": us["ldP"] / us["N"]
                   if np.nanmean(np.abs(us["ldP"])) > 20 else us["ldP"], "lag": 10, "N": us["N"], "m": np.nan, "kind": "intraday, US stocks"}
    return out


def parts(Q: np.ndarray, q: np.ndarray) -> tuple[float, float]:
    """(cost of the average level, rest)."""
    ok = np.isfinite(Q) & np.isfinite(q)
    mq = np.mean(q[ok])
    level = mq - 1 - np.log(mq)
    return float(level), float(np.mean(Q[ok]) - level)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, steps, vol = [], [], []
    for name, s in samples().items():
        for g, e in PAIRS:
            if g not in s["Q"] or e not in s["Q"]:
                continue
            lg, rg = parts(s["Q"][g], s["q"][g])
            le, re = parts(s["Q"][e], s["q"][e])
            gap = lg + rg - le - re
            rows.append({"sample": name, "kind": s["kind"], "N": s["N"], "m": s["m"], "pair": f"{g}-{e}", "gap": gap, "level": lg - le, "rest": rg - re,
                         "level_share": (lg - le) / gap if abs(gap) > 1e-12 else np.nan,
                         "scale_g": float(np.nanmean(s["q"][g])), "scale_e": float(np.nanmean(s["q"][e]))})
        for a, b in STEPS:
            if a in s["Q"] and b in s["Q"]:
                d = s["Q"][a] - s["Q"][b]
                mean, _, t = hac_tstat(d, s["lag"])
                steps.append({"sample": name, "kind": s["kind"], "step": f"{a}-{b}", "diff": mean, "t": t})
        d = np.diff(s["ldP"])
        vol.append({"sample": name, "kind": s["kind"], "N": s["N"], "m": s["m"], "sd_change_log_scale": float(np.std(d)),
                    "sd_log_scale": float(np.std(s["ldP"])), "autocorr_log_scale": float(np.corrcoef(s["ldP"][1:], s["ldP"][:-1])[0, 1])})
    cn3 = pickle.loads((ROOT / "results/cn3_caldet/cn3_units.pkl").read_bytes())
    for k, u in cn3.items():
        for a, b in STEPS:
            if a in u["Q"] and b in u["Q"]:
                mean, _, t = hac_tstat(u["Q"][a] - u["Q"][b], 6)
                steps.append({"sample": f"CN-3 {k}", "kind": "daily returns, A-share", "step": f"{a}-{b}", "diff": mean, "t": t})
    pd.DataFrame(rows).to_csv(OUT / "level_shape.csv", index=False)
    st = pd.DataFrame(steps)
    st.to_csv(OUT / "shape_steps.csv", index=False)
    pd.DataFrame(vol).to_csv(OUT / "level_volatility.csv", index=False)
    f = lambda v: f"{v:+.4f}"  # noqa: E731
    r = pd.DataFrame(rows)
    for p in r["pair"].unique():
        print("==", p)
        print(r[r["pair"] == p].drop(columns=["pair", "kind"]).to_string(index=False, float_format=f))
    w = st.pivot(index="sample", columns="step", values="t").reindex(st["sample"].unique())
    print(w.to_string(float_format=lambda v: f"{v:+.2f}"))
    w = st.pivot(index="sample", columns="step", values="diff").reindex(st["sample"].unique())
    print(w.to_string(float_format=f))
    print(pd.DataFrame(vol).to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
