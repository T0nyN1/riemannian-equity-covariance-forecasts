"""Data files for the figures of paper/draft.tex (plotted by pgfplots). Reads stored results only;
nothing is re-estimated.

Usage: .venv/bin/python scripts/make_paper_assets.py
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rce.theory import airm_scale, airm_scale_mp  # noqa: E402

OUT = ROOT / "paper" / "data"
RES = ROOT / "results"

# t-statistics of the registered metric-reversal test, LE-EWMA minus arithmetic EWMA
# (own metric LE^2, then QLIKE). Sources: results/gate1/gate1_report.md (P-a), results/cn1/cn1_report.md (H1),
# results/cn2_holdout/cn2_report.md (H1), results/cf1/cf1_report.md (A1), results/id1_intraday/id1_report.md (I1),
# results/us1/us1_report.md (U1).
REVERSAL = [
    ("G: US 10 ind.", -6.1, 7.4), ("G: US 12 ind.", -6.9, 7.9),
    ("CN-1: sectors", -3.65, 5.23), ("CN-1: liquidity", -3.10, 3.34), ("CN-1: stocks", -3.73, 2.72),
    ("CN-2: sectors", -3.32, 5.69), ("CN-2: liquidity", -2.59, 3.02), ("CN-2: stocks", -4.68, 4.62),
    ("CF-1: 21-day", -8.10, 6.65), ("CF-1: 63-day", -3.95, 5.48), ("CF-1: post-2007", -3.90, 4.39),
    ("ID-1: P30 5 min", -19.86, 18.72), ("ID-1: P10 15 min", -15.24, 17.02), ("ID-1: K30 5 min", -10.56, 10.84),
    ("US-1: 50 stocks", -12.77, 11.64),
]


def rho(u: dict, keep=None) -> tuple[float, float]:
    """AIRM-optimal and QLIKE-optimal constant rescaling of the arithmetic EWMA forecast."""
    keep = slice(None) if keep is None else keep
    ldH = u["L"]["qlike"]["ewmaE"] - u["T"]["ewmaE"]
    return float(np.exp(np.mean((u["ldP"] - ldH)[keep]))), float(np.mean(u["T"]["ewmaE"][keep]))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    g = np.round(np.arange(0.02, 0.801, 0.01), 2)
    pd.DataFrame({"gamma": g, **{f"N{n}": [airm_scale(n, n / x) for x in g] for n in (5, 10, 30)},
                  "mp": [airm_scale_mp(x) for x in g]}).to_csv(OUT / "c_curves.csv", index=False)
    pd.DataFrame([{"y": len(REVERSAL) - i, "label": lab, "t_own": a, "t_qlike": b} for i, (lab, a, b) in enumerate(REVERSAL)]
                 ).to_csv(OUT / "reversal.csv", index=False)

    rows = []
    cf = pickle.loads((RES / "cf1" / "cf1_units.pkl").read_bytes())
    for k, u in cf.items():
        if "dropped" in u:
            continue
        fresh = np.asarray((u["end"] < pd.Timestamp("1963-07-01")) | (u["start"] >= pd.Timestamp("2007-01-01")))
        s, q = rho(u, fresh)
        rows.append({"cell": k, "kind": "daily", "N": u["N"], "m": u["m"], "c": u["c"], "s_star": s, "s_q": q, "rho": s / q})
    idr = pickle.loads((RES / "id1_intraday" / "id1_units.pkl").read_bytes())
    for k, u in idr.items():
        s, q = rho(u)
        rows.append({"cell": k, "kind": "stocks" if u["set"] == "K30" else "intraday", "N": u["N"], "m": u["m"], "c": u["c"],
                     "s_star": s, "s_q": q, "rho": s / q})
    dose = pd.DataFrame(rows)
    dose["gamma"] = dose["N"] / dose["m"]
    dose.to_csv(OUT / "dose.csv", index=False)
    for kind in ("daily", "intraday", "stocks"):
        dose[dose.kind == kind].to_csv(OUT / f"dose_{kind}.csv", index=False)
    print(dose.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    for kind in ("daily", "intraday"):
        d = dose[dose.kind == kind]
        b, a = np.polyfit(np.log(d.c), np.log(d.rho), 1)
        print(kind, "corr", round(float(np.corrcoef(np.log(d.c), np.log(d.rho))[0, 1]), 3), "slope", round(b, 2), "intercept", round(a, 3),
              "corr(log s*, log c)", round(float(np.corrcoef(np.log(d.c), np.log(d.s_star))[0, 1]), 3))

    pr = pd.read_csv(RES / "id1_intraday" / "id1_pairs.csv")
    out = []
    for k, u in idr.items():
        r = {"set": u["set"], "k": u["k"], "m": u["m"], "gamma": u["N"] / u["m"], "c": u["c"]}
        for col, comp, loss in (("d_airm", "gesAI-ewmaE", "airm2"), ("d_qlike", "gesAI-ewmaE", "qlike"),
                                ("d_le", "ewmaLE-ewmaE", "le2"), ("d_qlike_le", "ewmaLE-ewmaE", "qlike")):
            x = pr[(pr["格子"] == k) & (pr["比较"] == comp) & (pr["损失"] == loss)]
            r[col], r["t_" + col] = float(x["差"].iloc[0]), float(x["t"].iloc[0])
        out.append(r)
    prec = pd.DataFrame(out)
    for a in ("P10", "P30", "K30"):
        prec[prec["set"] == a].sort_values("m").to_csv(OUT / f"precision_{a}.csv", index=False)
    print(prec.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    Ns, ms = (5, 10, 30, 50), (21, 63, 78, 240, 390)
    lines = ["$N$ & " + " & ".join(f"$m={m}$" for m in ms) + r" \\", r"\midrule"]
    for n in Ns:
        lines.append(f"{n} & " + " & ".join("--" if m <= n else f"{airm_scale(n, m):.3f}" for m in ms) + r" \\")
    (OUT / "c_table.tex").write_text("\n".join(lines) + "\n")
    pts = [("daily", 5, 21), ("daily", 10, 21), ("daily", 12, 21), ("daily", 17, 63), ("daily", 24, 63), ("daily", 30, 63), ("daily", 36, 63)]
    pts += [("intraday", 10, m) for m in (240, 120, 80, 48, 24, 16)] + [("intraday", 30, m) for m in (240, 120, 80, 48)]
    s = pd.DataFrame([{"kind": kd, "N": n, "m": m, "gamma": n / m, "c": airm_scale(n, m)} for kd, n, m in pts])
    for kd in ("daily", "intraday"):
        s[s.kind == kd].to_csv(OUT / f"settings_{kd}.csv", index=False)


if __name__ == "__main__":
    main()
