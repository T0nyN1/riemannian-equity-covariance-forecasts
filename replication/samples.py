"""Per-sample loss differences from the stored results, shared by the checking programs. Reads results/ only."""
from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.dont_write_bytecode = True
ROOT = Path(os.environ.get("RCE_ROOT", Path(__file__).resolve().parents[1]))
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
_argv, sys.argv = sys.argv, sys.argv[:1]
import numpy as np  # noqa: E402
import run_bpz1 as bz  # noqa: E402
import run_cf1 as cf  # noqa: E402
import run_cn1 as cn  # noqa: E402
import run_cn3 as c3  # noqa: E402
import run_id1 as d1  # noqa: E402
import run_us1 as us  # noqa: E402
from rce.reduced import g2_loss  # noqa: E402
from rce.stats import hac_tstat  # noqa: E402
from rce.theory import airm_scale  # noqa: E402
sys.argv = _argv


def load(f: str):
    return pickle.loads((ROOT / "results" / f).read_bytes())


G, ID, US = load("gate1/g2_forecasts.pkl"), load("id1_intraday/id1_units.pkl"), load("us1/us1_losses.pkl")
CF = {k: u for k, u in load("cf1/cf1_units.pkl").items() if "dropped" not in u}
CN = {"CN-1": load("cn1/cn1_units.pkl"), "CN-2": load("cn2_holdout/cn2_units.pkl")}
C3, BZ = load("cn3_caldet/cn3_units.pkl"), load("bpz1/bpz1_losses.pkl")
FAM = {f: [k for k in CF if CF[k]["fam"] == f] for f in ("F21", "F63")}
_g: dict = {}


def g_loss(n: int, ln: str, m: str) -> np.ndarray:
    if (n, ln, m) not in _g:
        x = g2_loss(G[n], ln, m)
        _g[n, ln, m] = x / (n if ln in ("le2", "airm2") else 1)
    return _g[n, ln, m]


def g_diff(n):
    return lambda ln, a, b: (g_loss(n, ln, a) - g_loss(n, ln, b), g_loss(n, ln, b), 6)


def cn_diff(test, s):
    def f(ln, a, b):
        u, k = CN[test][s]["units"], (10 if ln in ("le2", "airm2") else 1)
        return cn.diff(u, "L", ln, a, b).to_numpy() / k, cn.series(u, lambda x: x["L"][ln][b]).to_numpy() / k, 6
    return f


def cf_diff(cfgs, which, lags):
    return lambda ln, a, b: (cf.pool(CF, cfgs, cf.d_loss(ln, a, b), which).to_numpy(),
                             cf.pool(CF, cfgs, lambda u: cf.lv(u, "L", ln, b), which).to_numpy(), lags)


def id_diff(cell):
    return lambda ln, a, b: (d1.d_loss(ln, a, b)(ID[cell]), d1.lv(ID[cell], ln, b), 10)


def us_diff(ln, a, b):
    return us.loss(US, ln, a) - us.loss(US, ln, b), us.loss(US, ln, b), 10


def mt(sample, ln, a, b):
    """Mean difference and its HAC t-statistic."""
    d, _, lags = sample(ln, a, b)
    m, _, t = hac_tstat(d, lags)
    return m, t


CN_SETS = ("S-ind", "S-liq", "S-stk")
S = {"G10": g_diff(10), "G12": g_diff(12), **{f"{t}/{s}": cn_diff(t, s) for t in CN for s in CN_SETS},
     "F21": cf_diff(FAM["F21"], "fresh", 6), "F63": cf_diff(FAM["F63"], "fresh", 4), "post": cf_diff(["U10", "U12"], "post", 6),
     **{c: id_diff(c) for c in ID}, "US1": us_diff}
for k in CF:
    for w in ("fresh", "pre", "post", "old"):
        S[f"{k}/{w}"] = cf_diff([k], w, cf.LAGS[CF[k]["fam"]])
