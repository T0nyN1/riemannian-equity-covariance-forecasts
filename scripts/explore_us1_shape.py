"""Post-hoc description of the shape comparison after US-1 (NOT pre-specified).

1. calLE, calAI, calBW minus calE under QLIKE in CF-1, ID-1 and US-1, from the stored losses.
   CF-1 is given twice: fresh blocks only (the registered sample) and all blocks, which include
   the exploratory period 1963-2006.
2. US-1 only: where the selected (alpha, beta) fall on the grid, and calAI - calE at the same
   fixed (alpha, beta) for all 25 pairs.
Writes results/us1/us1_shape_posthoc.json. Suggested by the independent review of US-1.
"""
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import numpy as np  # noqa: E402

import run_us1 as us1  # noqa: E402
from run_cf1 import mask  # noqa: E402
from precheck_bucci import load_rdata, unvech  # noqa: E402
from rce import models  # noqa: E402
from rce.calibrated import Calibrated  # noqa: E402
from rce.stats import hac_tstat  # noqa: E402

SHAPES = ("calLE", "calAI", "calBW")


def tst(d: np.ndarray, lag: int) -> list[float]:
    d = np.asarray(d, float)
    return [float(np.mean(d)), float(hac_tstat(d, lag)[2])]


def fit(args: tuple) -> dict:
    P, kind, origins = args
    c = Calibrated(P, kind, us1.WIN)
    picks = [c.select(t) for t in origins]
    return {"picks": picks, "q": {k: v[origins] for k, v in c.q.items()}}


def main() -> None:
    out: dict = {"note": "post hoc, not pre-specified"}
    cf1 = pickle.load(open(ROOT / "results/cf1/cf1_units.pkl", "rb"))
    id1 = pickle.load(open(ROOT / "results/id1_intraday/id1_units.pkl", "rb"))
    u = pickle.load(open(ROOT / "results/us1/us1_losses.pkl", "rb"))
    out["shapes_minus_calE"] = {
        "CF-1, fresh blocks": {k: {g: tst((v["L"]["qlike"][g] - v["L"]["qlike"]["calE"])[mask(v, "fresh")], 6 if v["fam"] == "F21" else 4) for g in SHAPES} for k, v in cf1.items()},
        "CF-1, all blocks": {k: {g: tst(v["L"]["qlike"][g] - v["L"]["qlike"]["calE"], 6 if v["fam"] == "F21" else 4) for g in SHAPES} for k, v in cf1.items()},
        "ID-1": {k: {g: tst(v["L"]["qlike"][g] - v["L"]["qlike"]["calE"], 10) for g in SHAPES} for k, v in id1.items()},
        "US-1": {"50 stocks": {g: tst(us1.loss(u, "qlike", g) - us1.loss(u, "qlike", "calE"), 10) for g in SHAPES}},
    }
    models.set_lags(us1.HAR_LAGS)
    P = unvech(load_rdata()[0])
    origins = list(range(us1.WIN + models.lag_hist(), len(P) - 1))
    with ProcessPoolExecutor(2) as ex:
        ai, e = ex.map(fit, [(P, "AI", origins), (P, "E", origins)])
    sel = lambda m: np.array([m["q"][k][i] for i, k in enumerate(m["picks"])])
    check = tst(sel(ai) - sel(e), 10)
    ref = out["shapes_minus_calE"]["US-1"]["50 stocks"]["calAI"]
    assert np.allclose(check, ref, rtol=1e-6), (check, ref)
    G = models.ALPHAS
    out["selection"] = {n: {"alpha_at_min": float(np.mean([a == min(G) for a, _ in m["picks"]])),
                            "beta_at_max": float(np.mean([b == max(G) for _, b in m["picks"]]))} for n, m in (("calAI", ai), ("calE", e))}
    out["fixed_pairs_calAI_minus_calE"] = {f"{a},{b}": tst(ai["q"][a, b] - e["q"][a, b], 10) for a in G for b in G}
    t = np.array([v[1] for v in out["fixed_pairs_calAI_minus_calE"].values()])
    out["fixed_pairs_summary"] = {"pairs": len(t), "negative": int((t < 0).sum()), "t<=-3": int((t <= -3).sum())}
    (ROOT / "results/us1/us1_shape_posthoc.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: out[k] for k in ("selection", "fixed_pairs_summary")}, indent=1))


if __name__ == "__main__":
    main()
