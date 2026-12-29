"""ID-1 without 2026-01-05 as a target day (data check, not a pre-specified test).

On that day the 1-minute files lack the 15:00 closing-auction bar for 1,219 Shanghai stocks
(scripts/check_cn_minute.py). This reads the stored per-day losses of ID-1, drops the day as a
target, and applies the registered decision rules of run_id1.py again. Nothing is re-estimated;
forecasts for later days still use the affected proxy inside their smoothing window.

Usage: .venv/bin/python scripts/check_id1_drop_day.py
Writes results/cn_minute_check/id1_without_2026-01-05.{csv,json}
"""
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import run_id1 as id1  # noqa: E402

DAY = pd.Timestamp("2026-01-05")
OUT = ROOT / "results" / "cn_minute_check"
T_IN_CELL = re.compile(r"\(([+-]\d+\.\d+)\)")


def drop(x, keep: np.ndarray):
    """Remove the day from every per-target array, at any depth."""
    if isinstance(x, dict):
        return {k: drop(v, keep) for k, v in x.items()}
    if isinstance(x, (np.ndarray, pd.DatetimeIndex)) and len(x) == len(keep):
        return x[keep]
    if isinstance(x, list) and len(x) == len(keep):
        return [v for v, k in zip(x, keep) if k]
    return x


def verdicts(flags: dict) -> dict:
    d = {k: v["verdict"] for k, v in flags.items() if "verdict" in v}
    return {**d, "I5": flags["I5"]["primary"], "I5_r": round(flags["I5"]["r"], 3), "HD_all_hold": flags["HD"]["all_hold"]}


def main() -> None:
    R = pickle.load(open(ROOT / "results" / "id1_intraday" / "id1_units.pkl", "rb"))
    S = {name: drop(u, u["dates"] != DAY) for name, u in R.items()}
    assert all(len(S[k]["dates"]) == len(R[k]["dates"]) - 1 for k in R)

    (text0, f0), (text1, f1) = id1.decide(R), id1.decide(S)
    # t-statistics of the registered tables, in order of appearance (same layout in both runs)
    reg = [(a.split("|")[1].strip() + " | " + a.split("|")[2].strip(), float(x), float(y))
           for a, b in zip(text0, text1) if a.startswith("|")
           for x, y in zip(T_IN_CELL.findall(a), T_IN_CELL.findall(b))]
    reg = pd.DataFrame(reg, columns=["where", "t_all", "t_without"]).assign(source="registered tables")

    old = pd.read_csv(ROOT / "results" / "id1_intraday" / "id1_pairs.csv")
    rows = []
    for _, r in old.iterrows():
        a, b = r["比较"].split("-")
        rows.append((f"{a}-{b} {r['损失']} | {r['格子']}", r["t"], id1.tst(id1.d_loss(r["损失"], a, b)(S[r["格子"]]))[2]))
    pairs = pd.DataFrame(rows, columns=["where", "t_all", "t_without"]).assign(source="24 reported pairs x 14 cells")

    x = pd.concat([reg, pairs], ignore_index=True)
    x["change"] = x["t_without"] - x["t_all"]
    x["rel_change"] = x["change"].abs() / x["t_all"].abs()
    OUT.mkdir(parents=True, exist_ok=True)
    x.round(3).to_csv(OUT / "id1_without_2026-01-05.csv", index=False)
    summary = {"verdicts_all_days": verdicts(f0), "verdicts_without_day": verdicts(f1), "verdicts_equal": {k: v for k, v in verdicts(f0).items() if k != "I5_r"} == {k: v for k, v in verdicts(f1).items() if k != "I5_r"}}
    for s, g in x.groupby("source"):
        cross = lambda c: g.loc[(g["t_all"].abs() >= c) != (g["t_without"].abs() >= c), "where"].tolist()  # noqa: E731
        big = g[g["t_all"].abs() >= 2]
        summary[s] = {"n": len(g), "max_abs_change": round(float(g["change"].abs().max()), 3), "where": g.loc[g["change"].abs().idxmax(), "where"],
                      "max_rel_change_if_abs_t_ge_2": round(float(big["rel_change"].max()), 4),
                      "sign_flips": g.loc[np.sign(g["t_all"]) != np.sign(g["t_without"]), "where"].tolist(),
                      "crosses_2": cross(2), "crosses_3": cross(3)}
    (OUT / "id1_without_2026-01-05.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
