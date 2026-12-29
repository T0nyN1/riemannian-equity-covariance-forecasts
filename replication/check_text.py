"""Recompute the numbers in the running text, captions and notes of paper/draft.tex from the stored results.

Every check is a sentence fragment of the paper with <> in place of each number. The program finds the fragment in the
paper (it must occur exactly once), reads the printed numbers and compares them with values computed from results/:
  num     each value, rounded once to the printed number of decimals, equals the printed number;
  rng     the same for a range: the printed ends are the smallest and largest of a list of values;
  cond    a statement such as "below" or "at most" holds for the stored values, with the printed number as the bound;
          a descriptive bound must also be the closest one with the printed number of decimals (function tight);
  exempt  the number is not a result (a definition, a design choice, a citation) or cannot be computed from results/;
          the reason is printed.
At the end the program lists every number of the text that no fragment covers. That list must be empty.
Tables and the hand-typed data of Figure 2 are covered by check_results.py. Nothing is re-estimated.

Usage: .venv/bin/python replication/check_text.py [--list]     (--list prints every check, not only the mismatches)
Exit code 0 if everything agrees and every number is covered, 1 otherwise.
"""
from __future__ import annotations

import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal

from samples import (BZ, C3, CF, CN, CN_SETS, FAM, G, ID, ROOT, S, US, airm_scale, bz, c3, cf, cn, d1, g_loss, hac_tstat, load, mt, np, us)
from rce.reduced import swap_level, swap_loss  # noqa: E402
import pandas as pd

VERBOSE = "--list" in sys.argv
NUMBER = r"[-+]?\d[\d,]*(?:\.\d+)?"
FAIL: list[str] = []
COUNT = {"num": 0, "cond": 0, "exempt": 0}
EXEMPT: dict[str, int] = {}


def read_text() -> str:
    t = (ROOT / "paper/draft.tex").read_text()
    t = t[t.index(r"\begin{abstract}"):t.index(r"\bibliographystyle")]
    t = re.sub(r"(?<!\\)%.*", "", t)
    for env in ("tabular", "tikzpicture"):
        t = re.sub(rf"\\begin\{{{env}\}}.*?\\end\{{{env}\}}", " ", t, flags=re.S)
    return re.sub(r"\s+", " ", t)


TEXT = read_text()
DONE = np.zeros(len(TEXT), bool)


def find(tpl: str) -> tuple[str, ...] | None:
    """Printed numbers at the <> places of the fragment; marks them as covered."""
    parts = [re.escape(p).replace(r"\ ", r"\s") for p in tpl.split("<>")]
    hits = list(re.finditer(f"({NUMBER})".join(parts), TEXT))
    if len(hits) != 1:
        FAIL.append(f"found {len(hits)} times: {tpl}")
        return None
    h = hits[0]
    for i in range(1, h.lastindex + 1 if h.lastindex else 1):
        DONE[h.start(i):h.end(i)] = True
    return h.groups()


def once(v: float, dec: int) -> Decimal:
    """v rounded once to `dec` decimals; exact ties such as 0.625 go away from zero."""
    return Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-dec), rounding=ROUND_HALF_UP)


def note(ok: bool, tpl: str, printed, got) -> None:
    line = f"{'ok      ' if ok else 'MISMATCH'}  {tpl}  | printed {', '.join(printed)} | {got}"
    if not ok:
        FAIL.append(line)
    if VERBOSE or not ok:
        print("  " + line)


def num(tpl: str, *values) -> None:
    p = find(tpl)
    if p is None:
        return
    if len(p) != len(values):
        FAIL.append(f"{len(p)} numbers printed, {len(values)} computed: {tpl}")
        return
    ok = True
    for s, v in zip(p, values):
        dec = len(s.split(".")[1]) if "." in s else 0
        ok &= Decimal(s.replace(",", "")) == once(v, dec)
        COUNT["num"] += 1
    note(ok, tpl, p, "recomputed " + ", ".join(f"{v:.6g}" for v in values))


def tight(extreme: float, bound: float, dec: int) -> bool:
    """The printed bound is less than one unit of its last decimal away from the extreme value it bounds."""
    return abs(extreme - bound) <= 10.0 ** -dec + 1e-9


def rng(tpl: str, values, order: int = 1) -> None:
    """Two printed ends; order -1 if the larger one is printed first."""
    v = [float(x) for x in values]
    num(tpl, *(min(v), max(v))[::order])


def cond(tpl: str, test, got="") -> None:
    p = find(tpl)
    if p is None:
        return
    COUNT["cond"] += max(len(p), 1)
    note(bool(test(*[float(s.replace(",", "")) for s in p])), tpl, p, got)


def exempt(reason: str, *tpls: str) -> None:
    for tpl in tpls:
        p = find(tpl)
        if p is not None:
            COUNT["exempt"] += len(p)
            EXEMPT[reason] = EXEMPT.get(reason, 0) + len(p)
            if VERBOSE:
                print(f"  exempt    {tpl}  | printed {', '.join(p)} | {reason}")


def region(reason: str, start: str, end: str, expected: int) -> None:
    """All numbers between two markers that no check has claimed (theory sections: exponents, 1/2, indices).
    Their count is fixed, so that a number added there is reported."""
    a = TEXT.index(start)
    b = TEXT.index(end, a)
    n = 0
    for m in re.finditer(r"\d[\d,]*(?:\.\d+)?", MASKED[a:b]):
        if not DONE[a + m.start()]:
            DONE[a + m.start():a + m.end()] = True
            n += 1
    if n != expected:
        FAIL.append(f"{n} numbers between '{start}' and '{end}' belong to no check, expected {expected}: check the new ones")
    COUNT["exempt"] += n
    EXEMPT[reason] = EXEMPT.get(reason, 0) + n


def mask(t: str) -> str:
    """Blank out, at equal length, digits that are not numbers of the text: references, names, exponents, markup."""
    blank = lambda m: "~" * len(m.group(0))  # noqa: E731
    for pat in (r"\\(?:cite[a-z]*|ref|eqref|label|url|texttt|input|includegraphics)(?:\[[^\]]*\])*\{[^}]*\}", r"\\todo\{[^}]*\}",
                r"\\begin\{\w+\}(?:\[[^\]]*\])?(?:\{[^}]*\})?", r"\b(?:CN|CF|ID|US|BPZ|GES)-\d\b", r"\bL[0-3]\b", r"\b[PK](?:10|30)\b",
                r"\^\{[^{}]*\}|\^\d", r"_\{[^{}]*\}|_\d", r"\\tnote\{\w\}", r"\\(?:vspace|hspace|setlength)\{[^}]*\}(?:\{[^}]*\})?"):
        t = re.sub(pat, blank, t)
    return t


MASKED = mask(TEXT)


# ---------------------------------------------------------------------------
# quantities used more than once
# ---------------------------------------------------------------------------
SMOOTH = (("ewmaLE", "le2"), ("gesAI", "airm2"))
GEO = ("harAI", "harLog", "ewmaLE", "gesAI", "gesBW")
FIFTEEN = ["G10", "G12", *[f"{t}/{s}" for t in CN for s in CN_SETS], "F21", "F63", "post", "P30@5", "P10@15", "K30@5", "US1"]
COARSE = ("P30@5", "P10@15", "K30@5")
DAILY = [s for s in FIFTEEN if "@" not in s and s != "US1"]
PORT = [c for c in ID if c.startswith("P")]
T = lambda s, ln, a, b="ewmaE": mt(S[s], ln, a, b)[1]  # noqa: E731
M = lambda s, ln, a, b="ewmaE": mt(S[s], ln, a, b)[0]  # noqa: E731


def share(s, g, corrected):
    return 1 - M(s, "qlike", corrected) / M(s, "qlike", g)


def hac(d, lags):
    if hasattr(d, "hac21"):
        m, se, t = hac_tstat(d, lags)
        return m, t
    m, se, t = hac_tstat(np.asarray(d)[np.isfinite(d)], lags)
    return m, t


def rho_cf(u, which="fresh"):
    mk = cf.mask(u, which)
    ld_h = u["L"]["qlike"]["ewmaE"] - u["T"]["ewmaE"]
    s_star, s_q = float(np.exp(np.mean((u["ldP"] - ld_h)[mk]))), float(np.mean(u["T"]["ewmaE"][mk]))
    return s_star, s_q, s_star / s_q


RHO_CF = {k: rho_cf(u) for k, u in CF.items()}
RHO_ID = {k: d1.rho(u) for k, u in ID.items()}
C_CF, C_ID = {k: u["c"] for k, u in CF.items()}, {k: u["c"] for k, u in ID.items()}
G1 = pd.read_csv(ROOT / "results/gate1/g1_static.csv")
DYN = pd.read_parquet(ROOT / "results/gate1/g1_dynamic.parquet")
MIN = json.loads((ROOT / "results/cn_minute_check/summary.json").read_text())
DROP = pd.read_csv(ROOT / "results/cn_minute_check/id1_without_2026-01-05.csv")
POST = json.loads((ROOT / "results/us1/us1_shape_posthoc.json").read_text())
USQ = {m: us.loss(US, "qlike", m) for m in US["S"]}


def abstract_and_introduction() -> None:
    gaps_daily = [share(s, g, g + "_c") * 100 for s in ("F21", "F63") for g, _ in SMOOTH]
    gaps_intra = [share(s, g, g + "_c") * 100 for s in COARSE for g, _ in SMOOTH]
    lo_hi = lambda v: (min(v), max(v))  # noqa: E731
    num(r"Dividing by $c(N,m)$ removes <>--<>\% of the QLIKE gap in the main samples and less with", *lo_hi(gaps_daily + gaps_intra))
    one = lo_hi([100 * d1.share(ID[f"{a}@1"], "gesAI", "gesAI_c") for a in ("P10", "P30", "K30")])
    num(r"with daily-return proxies, and <>--<>\% of the gap of affine-invariant smoothing with one-minute proxies", *one)
    num(r"Dividing by the closed-form constant removed <>--<>\% of the QLIKE gap in the main samples and <>--<>\% of the gap of affine-invariant",
        *lo_hi(gaps_daily + gaps_intra), *one)
    cond("a level estimated from past data removed all of it for fifty US stocks", lambda: all(us.level_share(US, g)[1].mean() <= 0 for g, _ in SMOOTH))
    exempt("sample period, set by the data files", "portfolios from <> to <> with $N$",
           "A-share portfolios and stocks from <> to <>, A-share one-minute data")
    num("daily returns $c=<>$: the AIRM distance prefers a forecast <>\\% too low", airm_scale(10, 21), 100 * (1 - airm_scale(10, 21)))
    rng("with $N$ from <> to <>, Chinese A-share", [u["N"] for u in CF.values()] + [10, 12])
    frob = [[abs(T(s, "frob2", g)) >= 3 or T(s, "frob2", g) >= 2 for g, _ in SMOOTH] for s in FIFTEEN]
    worse = [s for s, f in zip(FIFTEEN, frob) if any(f)]
    cond("do not differ significantly from arithmetic smoothing in twelve of fifteen samples and are worse in three", lambda: set(worse) == set(COARSE) and len(FIFTEEN) == 15, f"worse in {worse}")
    num("for thirty assets with five-minute returns is $<>$, more than for ten assets", ID["P30@5"]["N"] / ID["P30@5"]["m"])
    rng("a constant that requires no estimation, removes <>--<>\\% of its QLIKE gap", gaps_daily)
    num("of fifty US stocks it has one ($t=<>$), worth $<>$ in QLIKE per asset, whereas the uncorrected smoother loses $<>$ to arithmetic smoothing",
        T("US1", "qlike", "calAI", "calE"), -M("US1", "qlike", "calAI", "calE"), M("US1", "qlike", "gesAI"))
    r = us.level_share(US, "gesAI")
    cond("all of it through its level", lambda: r[1].mean() <= 0, f"gap {r[0].mean():.4f}, after the level correction {r[1].mean():.4f}")


def theory() -> None:
    num("$N=<>$ and $m=<>$, $c$ is $<>$ for Gaussian returns", 10, 21, airm_scale(10, 21))
    c_t = {nu: scale_t(nu) for nu in (8, 5, 4)}
    num("Gaussian returns and $<>$, $<>$ and $<>$ for multivariate $t$ returns with <>, <> and <> degrees", c_t[8], c_t[5], c_t[4], 8, 5, 4)
    z = G1[(G1.m == 21) & G1.loss.isin(["le2", "airm2"]) & (G1.cand != "oracle")].z
    cond(r"with $m=<>$ the candidates $<>\Sigma$ and $<>\Sigma$", lambda m, a, b: (m, a, b) == (21, 0.95, 0.9))
    cond("$z$-statistics below $<>$", lambda b: z.max() < b and tight(z.max(), b, 0), f"largest z {z.max():.4f}")
    g = G1[(G1.N == 10) & (G1.dist == "normal")]
    ex = {}
    for ln in ("le2", "airm2", "bw2"):
        for m in (21, 63, 252):
            x = g[(g.loss == ln) & (g.m == m)].set_index("cand").mean_loss
            ex[ln, m] = 100 * (1 - x.min() / x["oracle"])
    e = lambda ln: [ex[ln, m] for m in (21, 63, 252)]  # noqa: E731
    num(r"over the best candidate, for $N=<>$, is <>\%, <>\% and <>\% under LE for $m=<>$, $<>$ and $<>$; <>\%, <>\% and <>\% under AIRM; and <>\%, <>\% and <>\% under BW",
        10, *e("le2"), 21, 63, 252, *e("airm2"), *e("bw2"))
    w = DYN.pivot(index=["path", "t"], columns="model")
    dy = {}
    for ln in ("le2_proxy", "le2_truth", "qlike_proxy", "qlike_truth"):
        dy[ln] = hac((w[ln]["ewmaLE"] - w[ln]["ewmaE"]).to_numpy(), 6)      # paths one after the other, as in run_g1_sim.py
    num("arithmetic smoothing by $<>$ in squared LE distance when scored against the proxy ($t=<>$) and loses by $<>$ when scored against the true covariance matrix "
        "($t=<>$); the QLIKE difference is $<>$ against the proxy and $<>$ against the truth",
        -dy["le2_proxy"][0], dy["le2_proxy"][1], dy["le2_truth"][0], dy["le2_truth"][1], dy["qlike_proxy"][0], dy["qlike_truth"][0])


def scale_t(nu: float, n: int = 10, m: int = 21, k: int = 400_000, seed: int = 1) -> float:
    """c for multivariate t returns with unit covariance: exp(E log det Z / N), by simulation with a fixed seed.
    log det(sum w_i z_i z_i') needs the matrices, so they are drawn in batches."""
    r = np.random.default_rng(seed)
    s = 0.0
    for _ in range(k // 20_000):
        z = r.standard_normal((20_000, m, n)) * np.sqrt((nu - 2) / r.chisquare(nu, (20_000, m, 1)))
        s += np.linalg.slogdet(np.einsum("kia,kib->kab", z, z) / m)[1].sum()
    return float(np.exp(s / k / n))


def design_and_data() -> None:
    from rce import models
    cond(r"chosen from $\{<>,<>,<>,<>,<>\}$", lambda *a: a == models.ALPHAS)
    exempt("design choice", "blocks of <> or <> trading days", "covariance matrices (<> and <> days)")
    cond("with <> lags for monthly and <>-day periods, <> for <>-day periods and <> for", lambda a, m1, b, m2, c: (a, m1, b, m2, c) == (cf.LAGS["F21"], 21, cf.LAGS["F63"], 63, d1.HAC) and us.HAC == bz.HAC == d1.HAC)
    num(r"one-way cost of <> basis points (US) and <> basis points (A-shares)", cf.COST, c3.COST)
    cond(r"$\lvert t\rvert\ge<>$; a confirmation in a second sample requires the same sign and $\lvert t\rvert\ge<>$", lambda a, b: (a, b) == (3, 2))
    exempt("description of the data source", "returns of the <>, <>, <>, <>, <> and <> industry portfolios and the <> size", "<> July <> to <> September <>",
           "from <> to August <>, originating", "Periods are blocks of <> trading days", "One-minute bars from <> January <> to <> July <>",
           "<> one-minute open-to-close returns per day", "formed on <> December <>", "priced above <> yuan", r"$k\in\{<>,<>,<>,<>,<>,<>\}$",
           "$m=<>/k$ observations")
    num("which leaves <> of the <> industries and <> of the <> size", CF["Q49"]["N"], 49, CF["Q25"]["N"], 25)
    cond("We use three settings with $N=<>$", lambda n: n == cn.N)
    num("(<> trading days, ", ID["P10@1"].get("days") or len(ID["P10@1"]["P"]))
    num("for all <> stocks, on the <> million stock-days", MIN["minute_files"], MIN["stock_days_traded_in_both"] / 1e6)
    v, a, cl = (100 * MIN[x][y] for x, y in (("volume", "share_within_0.1pct"), ("amount", "share_within_0.1pct"), ("close", "share_equal_to_the_cent")))
    num(r"within <>\% of the daily values on <>\% and <>\% of stock-days, and the last one-minute close equals the daily close on <>\%", 0.1, v, a, cl)
    num(r"high or low differs on <>\% of stock-days", 100 * MIN["share_high_or_low_differs"])
    cond("fall on <> January <>, when the closing auction is missing for about half of the Shanghai", lambda d, y: (d, y) == (5, 2026)
         and list(MIN["days_with_a_close_difference"]) == ["2026-01-05"]
         and 0.45 < MIN["traded_shanghai_stocks_without_volume_in_the_1500_bar"]["2026-01-05"] / MIN["traded_shanghai_stocks_on_2026-01-05"] < 0.55)
    cond("We use the fourteen combinations with $m><>N$", lambda x: len(ID) == 14 and x < min(u["m"] / u["N"] for u in ID.values()) and tight(min(u["m"] / u["N"] for u in ID.values()), x, 1))
    num("fifty large US stocks on <> days, the out-of-sample", BZ["Y"].shape[0])
    num("for the same <> days", BZ["Y"].shape[0])


PRIMARY = ("G10", "G12", "CN-1/S-ind", "CN-2/S-ind", "F21", "P30@5", "US1")


def daily_evidence() -> None:
    own = {s: [T(s, ln, g) for g, ln in SMOOTH] for s in FIFTEEN}
    ql = {s: [T(s, "qlike", g) for g, _ in SMOOTH] for s in FIFTEEN}
    cond("In all fifteen samples the geometric smoother has the smaller loss", lambda: all(x < 0 for s in FIFTEEN for x in own[s]) and all(x > 0 for s in FIFTEEN for x in ql[s]))
    small = lambda t: min(abs(x) for s in ("S-liq", "S-stk") for x in own[f"{t}/{s}"] + ql[f"{t}/{s}"])  # noqa: E731
    allconf = [abs(x) for s in FIFTEEN if s not in PRIMARY for x in own[s] + ql[s]]
    num(r"statistics are $\lvert t\rvert=<>$ in CN-2 and $<>$ in CN-1", small("CN-2"), small("CN-1"))
    cond("The thresholds fixed in advance are met for both smoothing pairs in every sample; the smallest", lambda: abs(min(allconf) - small("CN-2")) < 1e-12, f"smallest {min(allconf):.3f}")
    rk = {ln: pd.Series({m: g_loss(10, ln, m).mean() for m in G[10]["F"]}).dropna().rank() for ln in ("qlike", "le2", "airm2")}
    cond("arithmetic EWMA is first of the seventeen methods that have a loss in every month under QLIKE and eighth under both intrinsic distances; LE-HAR is thirteenth under QLIKE and first under LE",
         lambda: len(rk["qlike"]) == 17 and [rk[x]["ewmaE"] for x in rk] == [1, 8, 8] and [rk["qlike"]["harLog"], rk["le2"]["harLog"]] == [13, 1])
    lev = {s: (T(s, "le2", "harLog_bc", "harLog"), T(s, "qlike", "harLog_bc", "harLog")) for s in FIFTEEN}
    cond("the test passed in the two confirmation settings of CN-1 and in all samples of the other tests",
         lambda: all(a > 0 > b and min(a, -b) >= (3 if s in PRIMARY else 2) for s, (a, b) in lev.items() if s != "CN-1/S-ind"), str({s: (round(a, 1), round(b, 1)) for s, (a, b) in lev.items()}))
    csc = {s: (T(s, "airm2", "ewmaE_c"), T(s, "qlike", "ewmaE_c")) for s in FIFTEEN if s not in ("G10", "G12", "US1")}
    cond("lowers its AIRM loss and raises its QLIKE loss in every sample where it was tested", lambda: all(a < 0 < b for a, b in csc.values()), str({s: (round(a, 1), round(b, 1)) for s, (a, b) in csc.items()}))
    num("the LE half has $t=<>$", T("CN-1/S-ind", "le2", "harLog_bc", "harLog"))
    dg, dq, mult = [], [], []
    for t in CN:
        for s in CN_SETS:
            for g, ln in SMOOTH:
                u = CN[t][s]["units"]
                dg.append(cn.tstat(cn.did(u, ln, g, "ewmaE"))[1])
                mult.append(1 + cn.did(u, ln, g, "ewmaE").mean() / cn.diff(u, "L", ln, g, "ewmaE").mean())
                x = cn.tstat(cn.did(u, "qlike", g, "ewmaE"))
                dq.append((f"{t}/{s}", x[0], x[1]))
    for cfgs, which, lags, nm in ((FAM["F21"], "fresh", 6, "F21"), ([k for k in FAM["F63"] if k != "Q49"], "fresh", 4, "F63"), (["U10", "U12"], "post", 6, "post")):
        for g, ln in SMOOTH:
            dg.append(hac(cf.pool(CF, cfgs, cf.d_did(ln, g, "ewmaE"), which), lags)[1])
            mult.append(1 + cf.pool(CF, cfgs, cf.d_did(ln, g, "ewmaE"), which).mean() / cf.pool(CF, cfgs, cf.d_loss(ln, g, "ewmaE"), which).mean())
            dq.append((nm, *hac(cf.pool(CF, cfgs, cf.d_did("qlike", g, "ewmaE"), which), lags)))
    rng("multiplies the intrinsic advantage of the geometric twin by $<>$ to $<>$", mult)
    rng("(the change has $t$-statistics between $<>$ and $<>$), while", dg, -1)
    f63 = [x[2] for x in dq if x[0] == "F63"]
    cond("changes the QLIKE difference by less than $<>$", lambda b: max(abs(x[1]) for x in dq) < b and tight(max(abs(x[1]) for x in dq), b, 2))
    cond("changes by less than $<>$ and is insignificant except", lambda b: max(abs(x[1]) for x in dq) < b and tight(max(abs(x[1]) for x in dq), b, 2) and all(abs(x[2]) < 2 for x in dq if x[0] != "F63"),
         f"{[(a, round(b, 4), round(c, 2)) for a, b, c in dq]}")
    num("<>-day confirmation sample of CF-1 ($t=<>$ and $<>$)", 63, *f63)


def size() -> None:
    gam, ss = [u["N"] / u["m"] for u in CF.values()], [r[0] for r in RHO_CF.values()]
    rng("seven settings of CF-1, with $N/m$ between $<>$ and $<>$", gam)
    num("it lies between $<>$ and $<>$ and its correlation with $c(N,m)$ in logs is $<>$ (the pre-specified criterion was $<>$)",
        min(ss), max(ss), np.corrcoef(np.log(ss), np.log(list(C_CF.values())))[0, 1], 0.8)
    below = [100 * (1 - RHO_CF[k][0] / C_CF[k]) for k in CF]
    rng(r"It is <>--<>\% below $c$", below)
    rng("rescaling that QLIKE prefers lies between $<>$ and $<>$", [r[1] for r in RHO_CF.values()])
    rng("by a factor of $<>$ to $<>$", [r[1] / r[0] for r in RHO_CF.values()])
    lc = np.log(airm_scale(10, 21))
    a_share = []
    for t in CN:
        for s in CN_SETS:
            gap = M(f"{t}/{s}", "airm2", "ewmaE_c", "ewmaE")       # per asset: (log c)^2 + 2 log c * mean(log det H - log det P)/N
            a_share.append(float(np.exp(-(gap - lc ** 2) / (2 * lc))))
    num("rescaling is $<>$--$<>$ against a theoretical $<>$", min(a_share), max(a_share), airm_scale(10, 21))


def no_geometric_win() -> None:
    import run_g2 as g2
    eu = [m for m in g2.EUCLIDEAN if m in G[10]["F"]]
    ts, best = [], []
    for n in (10, 12):
        q = {m: g_loss(n, "qlike", m).mean() for m in eu}
        best.append(min(q, key=q.get))
        ts.append([mt(S[f"G{n}"], "qlike", g, best[-1])[1] for g in GEO])
    rng("the best method is arithmetic EWMA and the five geometric methods are worse with $t$ between $<>$ and $<>$", ts[0] + ts[1])
    cond("In test G the best method is arithmetic EWMA", lambda: best == ["ewmaE"] * 2, f"{best}")
    cs = []
    for t in CN:
        for s in CN_SETS:
            u = CN[t][s]["units"]
            q = {m: cn.series(u, lambda x, m=m: x["L"]["qlike"][m]).mean() for m in cn.EUCLIDEAN}
            b = min((m for m in q if np.isfinite(q[m])), key=q.get)
            cs += [cn.tstat(cn.diff(u, "L", "qlike", g, b))[1] for g in cn.GEOMETRIC]
    cond("all thirty comparisons go against the geometric method", lambda: len(cs) == 30 and min(cs) > 0)
    rng("go against the geometric method, with $t$ between $<>$ and $<>$", cs)
    ct, bests = [], []
    for f, lags in (("F21", 6), ("F63", 4)):
        q = {m: cf.pool(CF, FAM[f], lambda u, m=m: u["L"]["qlike"][m]).mean() for m in cf.EUCL}
        bests.append(min((m for m in q if np.isfinite(q[m])), key=q.get))
        ct += [mt(S[f], "qlike", g, bests[-1])[1] for g in cf.GEOMETRIC]
    cond("the best Euclidean method is HAR-DRD for <>-day blocks and DCC-NL for <>-day blocks", lambda a, b: bests == ["harDRD_log", "dccnl"] and (a, b) == (21, 63), f"{bests}")
    rng("the geometric methods are worse with $t$ between $<>$ and $<>$; they rank", ct)
    sm = pd.read_csv(ROOT / "results/cf1/cf1_summary.csv")
    rk = sm.assign(r=sm.groupby("setting").qlike.rank())
    lowest = {k: int(v) for k, v in rk[rk.model.isin(cf.GEOMETRIC)].groupby("setting").r.min().items()}
    fresh_rank = {}
    for k, u in CF.items():
        q = pd.Series({m: np.nanmean(u["L"]["qlike"][m][cf.mask(u, "fresh")]) for m in u["L"]["qlike"]})
        fresh_rank[k] = int(q.rank()[list(cf.GEOMETRIC)].min())
    n_models = set(sm.groupby("setting").model.nunique())
    cond("rank sixteenth or lower among <> methods in every setting", lambda n: n_models == {n} and min(lowest.values()) == 16,
         f"best rank, all blocks {lowest}, hold-out blocks {fresh_rank}, methods {n_models}")
    pr = [mt(S[f], "qlike", a, b)[1] for f in ("F21", "F63") for a, b in (("harDRD_log", "ewmaE"), ("dccnl", "ewmaE"), ("harDRD_log", "dccnl"))]
    cond("Arithmetic EWMA, DCC-NL and HAR-DRD are statistically indistinguishable in CF-1", lambda: max(map(abs, pr)) < 2, f"{np.round(pr, 2)}")
    npd = [100 * G[n]["flags"]["harE_ew_nonpd"] / len(G[n]["months"]) for n in (10, 12)]
    acn = [100 * CN[t][s]["flags"]["harE_ew_nonpd"] / CN[t][s]["n_forecasts"] for t in CN for s in CN_SETS]
    num(r"indefinite forecasts in <>--<>\% of months in test G and in <>--<>\% of blocks", min(npd), max(npd), min(acn), max(acn))
    fr = {s: [T(s, "frob2", g) for g, _ in SMOOTH] for s in FIFTEEN}
    cond(r"the eleven daily-return samples or in US-1 ($\lvert t\rvert<<>$)", lambda b: b == 2 and len(DAILY) == 11 and max(abs(x) for s in DAILY + ["US1"] for x in fr[s]) < b)
    rng("A-share intraday samples the geometric smoothers are worse, with $t$ between $<>$ and $<>$", [x for s in COARSE for x in fr[s]])
    rng("over all fourteen cells $t$ lies between $<>$ and $<>$", [T(c, "frob2", g) for c in ID for g, _ in SMOOTH])
    cond("unfavourable in all fifteen samples, those for LE-EWMA have both signs", lambda: all(fr[s][1] > 0 for s in FIFTEEN) and min(fr[s][0] for s in FIFTEEN) < 0 < max(fr[s][0] for s in FIFTEEN))
    un, sq = [], []
    for k, u in CF.items():
        lags = cf.LAGS[u["fam"]]
        for g, _ in SMOOTH:
            a, b = u["L"]["frob2"][g], u["L"]["frob2"]["ewmaE"]
            sq.append(hac(a - b, lags)[1])
            un.append(hac(np.sqrt(a) - np.sqrt(b), lags)[1])
    num("favours the geometric smoothers with $t$ between $<>$ and $<>$, while the squared distance gives $t$ between $<>$ and $<>$", min(un), max(un), min(sq), max(sq))


def portfolios() -> None:
    """Minimum-variance portfolios: squared daily net returns against arithmetic EWMA, HAC with 21 lags, as in the test scripts."""
    from rce.evaluate import gmv_backtest
    net = {f"G{n}": {m: (G[n]["net"][m] if "net" in G[n] else gmv_backtest(G[n]["R_hold"], G[n]["F"][m], cost_bps=cf.COST)["net"]) for m in G[n]["F"] if m != "harE_ew"} for n in (10, 12)}
    net |= {f"{t}/{s}": {m: g["net"] for m, g in CN[t][s]["gmv"][cn.COST].items()} for t in CN for s in ("S-ind", "S-liq")}
    net |= {k: {m: g["net"][np.repeat(cf.mask(u, "fresh"), u["m"])] for m, g in u["gmv"].items()} for k, u in CF.items()}
    sq = lambda s, m: net[s][m].astype(float) ** 2  # noqa: E731
    vol = lambda s, m: 100 * np.sqrt(cf.PPY) * net[s][m].astype(float).std()  # noqa: E731
    t = {(s, g): hac(sq(s, g) - sq(s, "ewmaE"), 21)[1] for s in net for g in GEO}
    big = {k: round(v, 2) for k, v in t.items() if abs(v) >= 3}
    against = {k: v for k, v in big.items() if v > 0}
    sector = [(f"{x}/S-ind", g) for x in CN for g in ("ewmaLE", "gesBW", "harLog")]
    cond(r"In eight of these <> comparisons $\lvert t\rvert\ge<>$. Seven go against the geometric method, all in A-shares: LE-EWMA, Bures--Wasserstein smoothing and LE-HAR in the sector portfolios of both tests",
         lambda n, b: n == len(t) and b == 3 and len(big) == 8 and set(against) == {*sector, ("CN-1/S-liq", "ewmaLE")}, str(big))
    rng("sector portfolios of both tests ($t$ between $<>$ and $<>$)", [t[k] for k in sector])
    num("in the volume groups of CN-1 ($t=<>$)", t["CN-1/S-liq", "ewmaLE"])
    num(r"with <> US industries the affine-invariant HAR has a net volatility of <>\% against <>\% ($t=<>$)", CF["Q17"]["N"], vol("Q17", "harAI"), vol("Q17", "ewmaE"), t["Q17", "harAI"])
    usa = [s for s in net if "/" not in s]
    cond("This method has a lower volatility than EWMA in all nine US settings", lambda: len(usa) == 9 and all(vol(s, "harAI") < vol(s, "ewmaE") for s in usa))
    rng("in all nine US settings, with $t$ between $<>$ and $<>$", [t[s, "harAI"] for s in usa], -1)
    pool = lambda f, b: hac(np.mean([sq(s, "harAI") - sq(s, b) for s in FAM[f]], 0), 21)[1]  # noqa: E731
    num("and $t=<>$ and $<>$ when the <>-day and the <>-day settings of CF-1 are pooled", pool("F21", "ewmaE"), pool("F63", "ewmaE"), 21, 63)
    num("pooled statistics are $<>$ and $<>$ for nonlinear shrinkage over <> days, $<>$ and $<>$ for HAR-DRD, and $<>$ and $<>$ for DCC-NL",
        *(pool(f, "nl250") for f in ("F21", "F63")), 250, *(pool(f, b) for b in ("harDRD_log", "dccnl") for f in ("F21", "F63")))
    rng("four A-share settings its $t$ against EWMA lies between $<>$ and $<>$", [t[s, "harAI"] for s in net if "/" in s])
    import run_g2 as g2
    best = {s: min((m for m in g2.EUCLIDEAN if m in net[s]), key=lambda m: vol(s, m)) for s in ("G10", "G12")}
    crit = {(s, g): hac(sq(s, g) - sq(s, best[s]), 21)[1] for s in best for g in GEO}
    q_best = {n: min(g_loss(n, "qlike", m).mean() for m in g2.EUCLIDEAN if m in G[n]["F"]) for n in (10, 12)}
    better = [g for g in GEO if all(vol(s, g) < vol(s, best[s]) for s in best)]
    cond("one in QLIKE ($t\\le<>$) and in portfolio variance ($t\\le<>$). In QLIKE all five were worse",
         lambda a, b: (a, b) == (-3, -2) and all(g_loss(n, "qlike", g).mean() > q_best[n] for n in q_best for g in GEO))
    cond("affine-invariant HAR and affine-invariant smoothing were better with both files, but not significantly", lambda: set(better) == {"harAI", "gesAI"} and min(crit.values()) > -2,
         f"best Euclidean {best}, lower with both files {better}")
    rng("but not significantly ($t$ between $<>$ and $<>$)", [crit[s, g] for s in best for g in better], -1)
    rep = [g_loss(n, "qlike", "harE_ew_pd").mean() for n in (10, 12)]
    cond("the mean QLIKE is then above $<>^<>$", lambda ten, k: ten == 10 and all(int(np.log10(x)) == k for x in rep), f"{rep[0]:.2e}, {rep[1]:.2e}")
    num(r"minimum-variance portfolio is <>\% with ten industries and <>\% with twelve", vol("G10", "harE_ew_pd"), vol("G12", "harE_ew_pd"))
    cond("its minimum-variance portfolios also have the lower volatility there", lambda: all(vol(s, "harAI") < vol(s, "harE_sh") for s in CF),
         str({s: (round(vol(s, "harAI"), 2), round(vol(s, "harE_sh"), 2)) for s in CF}))
    exempt("name of a data file", "(excluding the <>-industry file")
    cond("because the shorter proxy has only <> days", lambda d: d == 2 * CF["Q49"]["m"] / 3)


def intraday() -> None:
    i1 = [T(s, ln, g) for s in COARSE for g, ln in SMOOTH] + [T(s, "airm2", "ewmaE_c") for s in COARSE]
    q1 = [T(s, "qlike", g) for s in COARSE for g, _ in SMOOTH] + [T(s, "qlike", "ewmaE_c") for s in COARSE]
    num("were the coarsest of each asset set, with $N/m=<>$.", 30 / 48)
    rng("$t$-statistics between $<>$ and $<>$ under the intrinsic distances", i1, -1)
    rng("and between $<>$ and $<>$ under QLIKE", q1)
    dec = []
    for c, f in (("P10@15", "P10@1"), ("P30@5", "P30@1"), ("K30@5", "K30@1")):
        for g, ln in SMOOTH:
            for x in (ln, "qlike"):
                dec.append(abs(d1.tst(d1.d_pair(x, g, "ewmaE")((ID[c], ID[f])))[2]))
    rng(r"tests of this decline have $\lvert t\rvert$ between <> and <>", dec)
    num("At one minute, with $N=<>$ and $c=<>$, the reversal is still significant ($t=<>$ under AIRM and $<>$ under QLIKE)",
        10, C_ID["P10@1"], T("P10@1", "airm2", "gesAI"), T("P10@1", "qlike", "gesAI"))
    drop = [M(a, x, g) / M(b, x, g) for a, b in (("P10@15", "P10@1"), ("P30@5", "P30@1"), ("K30@5", "K30@1")) for g, ln in SMOOTH for x in (ln, "qlike")]
    cond("Both the intrinsic advantage and the QLIKE penalty fall by an order of magnitude or more", lambda: min(drop) >= 10, f"factors {np.round(drop, 1)}")
    i14 = [T(c, ln, g) for c in ID for g, ln in SMOOTH] + [T(c, "airm2", "ewmaE_c") for c in ID]
    q14 = [T(c, "qlike", g) for c in ID for g in ("ewmaLE", "gesAI", "ewmaE_c")]
    cond("are below $<>$ and the QLIKE $t$-statistics above $<>$", lambda a, b: max(i14) < a and min(q14) > b and tight(max(i14), a, 1) and tight(min(q14), b, 1), f"largest {max(i14):.4f}, smallest {min(q14):.4f}")
    lr = lambda d: np.log([v[0] / v[1] for v in d])  # noqa: E731
    y1, x1 = lr(RHO_CF.values()), np.log([C_CF[k] for k in RHO_CF])
    y2, x2 = lr([RHO_ID[c] for c in PORT]), np.log([C_ID[c] for c in PORT])
    y3, x3 = lr(RHO_ID.values()), np.log([C_ID[c] for c in RHO_ID])
    r = lambda x, y: np.corrcoef(x, y)[0, 1]  # noqa: E731
    b = lambda x, y: np.polyfit(x, y, 1)[0]  # noqa: E731
    num("(correlation $<>$ and $<>$; the pre-specified criterion for the intraday portfolio cells was $<>$", r(x1, y1), r(x3, y3), 0.8)
    num(r"slope of $\log\rho$ on $\log c$ is $<>$ for daily-return proxies and $<>$ for intraday proxies", b(x1, y1), b(x3, y3))
    fall, phi = [], []
    for u in ID.values():
        for q, t in u["thin"].items():
            d = float(np.nanmean(t["ld"] - u["ldP"]))
            fall.append(d / (np.log(airm_scale(u["N"], u["m"] // q)) - np.log(airm_scale(u["N"], u["m"]))))
            phi.append(100 * d1.dof_ratio(u["N"], u["m"], q, d))
    rng(r"The average fall in $\log\det P/N$ is $<>$ to $<>$ times the fall", fall)
    rng(r"number of observations of <>--<>\% of the nominal one", phi)
    flip = {}
    for a in ("P30", "K30"):
        u5, u1 = ID[f"{a}@5"], ID[f"{a}@1"]
        for nm, other in (("5", u5), ("1", u1)):
            for ln in ("le2", "qlike"):
                flip[a, nm, ln] = d1.tst(swap_loss(u5, other, ln, "ewmaLE") - swap_loss(u5, other, ln, "ewmaE"))[2]
        flip[a, "trace"] = 100 * (swap_level(u5, u5)[0].mean() / swap_level(u5, u1)[0].mean() - 1)
    cond(r"worse against the one-minute proxy, each with $\lvert t\rvert><>$", lambda b: b == 10 and all(flip[a, "5", "le2"] < -b and flip[a, "1", "le2"] > b for a in ("P30", "K30"))
         and all(flip[a, k, "qlike"] > 0 for a in ("P30", "K30") for k in "51"), str({k: round(v, 2) for k, v in flip.items()}))
    u5, u1 = ID["P10@5"], ID["P10@1"]
    t_p10 = [d1.tst(swap_loss(u5, u, "le2", "ewmaLE") - swap_loss(u5, u, "le2", "ewmaE"))[2] for u in (u5, u1)]
    num("but does not turn into a loss ($t=<>$ against the five-minute and $<>$ against the one-minute proxy)", *t_p10)
    num(r"of the five-minute proxy is <>\% above that of the one-minute proxy", flip["P30", "trace"])
    num(r"positively autocorrelated, and <>\% below it", -flip["K30", "trace"])
    hd, best = [], {}
    for c, u in ID.items():
        q = {m: np.nanmean(u["L"]["qlike"][m]) for m in d1.EUCL}
        best[c] = min(q, key=q.get)
        hd += [T(c, "qlike", g, best[c]) for g in GEO]
    cond(r"the best method of the Euclidean group, with $t\ge<>$", lambda b: float(once(min(hd), 1)) == b, f"smallest {min(hd):.4f}")
    top = [c for c in best if best[c] == "harLog_bc"]
    cond("LE-HAR is the best of that group in the four most precise portfolio cells", lambda: len(top) == 4 and max(ID[c]["N"] / ID[c]["m"] for c in top) < min(ID[c]["N"] / ID[c]["m"] for c in PORT if c not in top), f"{top}")
    low = []
    for c, u in ID.items():
        q = {m: np.nanmean(u["L"]["qlike"][m]) for m in d1.EUCL if m != "harLog_bc"}
        low += [T(c, "qlike", g, min(q, key=q.get)) for g in GEO]
    num("the conclusion is the same: the smallest $t$-statistic is then $<>$", min(low))
    num("under their own distance with $t=<>$ and $<>$ and lose under QLIKE with $t=<>$ and $<>$", T("US1", "le2", "ewmaLE"), T("US1", "airm2", "gesAI"),
        T("US1", "qlike", "ewmaLE"), T("US1", "qlike", "gesAI"))
    q = {m: USQ[m].mean() for m in us.EUCL}
    b1 = min(q, key=q.get)
    rng("best method of the Euclidean group with $t$ between $<>$ and $<>$; as in the most precise", [T("US1", "qlike", g, b1) for g in GEO])
    cond("that method is the level-corrected LE-HAR", lambda: b1 == "harLog_bc", b1)
    b2 = min((m for m in q if m != "harLog_bc"), key=q.get)
    num("without it in the group the smallest $t$-statistic is $<>$", min(T("US1", "qlike", g, b2) for g in GEO))


def networks() -> None:
    L = BZ["L"]
    p = lambda ps, k: bz.tst(bz.pooled(L, ps, bz.get(k)))  # noqa: E731
    one = {k: [bz.tst(L[a][k] - L[b][k]) for a, b in bz.MAIN] for k in ("le2", "qlike", "ltr", "ld")}
    lev = p(bz.MAIN, "ltr")
    cond("networks have the lower loss under both in all four pairs", lambda: all(x[1] <= -3 for k in ("le2", "qlike") for x in one[k]))
    half = len(BZ["Y"]) // 2
    halves = [bz.tst(bz.pooled(L, ps, bz.get(k))[sl])[1] for ps in (bz.MAIN, bz.SECOND) for k in ("le2", "qlike") for sl in (slice(None, half), slice(half, None))]
    cond("The two pairs with a HAR structure agree, and so do both halves of the sample", lambda: max(halves) < 0 and p(bz.SECOND, "le2")[1] < 0 and p(bz.SECOND, "qlike")[1] < 0,
         f"t in the halves, main then HAR pairs: {np.round(halves, 1)}")
    num(r"difference in $\log\tr H$ is $<>$ ($t=<>$)", *lev)
    cond("those with five and ten lags, and significant in the opposite", lambda: [x[1] <= -2 for x in one["ltr"]] == [False, False, True, True], str([round(x[1], 2) for x in one["ltr"]]))
    num("in the pair with three lags ($<>$, $t=<>$)", *one["ltr"][1])
    cond("is smaller in the three pairs in which the level can differ", lambda: all(x[1] <= -3 for x in one["ld"][1:]), str([round(x[1], 2) for x in one["ld"]]))
    a, b = bz.tst(bz.pooled(L, bz.MAIN, bz.late_qlike)), bz.tst(bz.pooled(L, bz.MAIN, bz.corrected))
    num("over <> days reduces the difference from $<>$ to $<>$ ($t=<>$) on the same days", bz.KAPPA_WIN, a[0], *b)
    same = []
    for x, y in bz.MAIN:
        c = np.exp(L[y]["ld"] - L[x]["ld"])
        same.append(L[x]["ld"] + np.log(c) + L[x]["q"] / c - L[y]["qlike"])
    num("to the determinant of its twin gives $<>$ ($t=<>$)", *bz.tst(np.mean(same, 0)))
    fro = ((5, 4), (8, 7), (11, 10), (14, 13))
    le_f = tuple((x, f) for (x, _), (f, _) in zip(bz.MAIN, fro))
    num("the pooled differences are $<>$ under LE$^2$ and $<>$ under QLIKE", p(le_f, "le2")[0], p(le_f, "qlike")[0])
    d = bz.pooled(L, bz.MAIN, bz.get("frob2"))
    num("were trained less well ($t=<>$, threshold $<>$)", bz.tst(d)[1], -2)
    tr = np.trace(BZ["Y"], axis1=1, axis2=2)
    drop = tr < np.sort(tr)[-int(round(0.01 * len(tr)))]
    num("has $t=<>$ in the first half and $t=<>$ without the one per cent of days", bz.tst(d[:half])[1], bz.tst(d[drop])[1])
    e = lambda m, k: bz.tst(L[m][k] - L[2][k])  # noqa: E731
    near = min(bz.NETS, key=lambda m: L[m]["qlike"].mean())
    cond("no uncorrected network significantly beats the best of the authors' own Euclidean benchmarks", lambda: min(e(m, "qlike")[1] for m in bz.NETS) > -3
         and np.nanmean(L[2]["qlike"]) == min(np.nanmean(L[m]["qlike"]) for m in bz.EUCL if m in L))
    cond("The closest, the Log-Euclidean network with ten lags", lambda: near == 15, bz.NAME[near])
    num("does not differ significantly from it ($<>$, $t=<>$)", *e(near, "qlike"))
    days = np.asarray(US["targets"])
    ew = {k: us.loss(US, k, "ewmaE") for k in ("le2", "qlike", "frob2")}
    v = lambda m, k: bz.tst(L[m][k][days] - ew[k])  # noqa: E731
    qn = {m: L[m]["qlike"][days].mean() for m in bz.NETS}
    cond("On the <> days shared with US-1 all sixteen networks have a higher QLIKE", lambda n: n == len(days) and len(qn) == 16 and min(qn.values()) > ew["qlike"].mean())
    num("($<>$ for the best network against $<>$)", min(qn.values()), ew["qlike"].mean())
    fr = {m: v(m, "frob2")[1] for m in bz.NETS}
    cond("Under the squared Frobenius loss no network differs from EWMA at our threshold", lambda: max(map(abs, fr.values())) < 3)
    num("with five and ten lags have the lower loss ($t=<>$ and $<>$)", fr[12], fr[15])
    le = {m: v(m, "le2") for m in bz.NETS}
    cond("fourteen of the sixteen networks are significantly worse than EWMA as well", lambda: sum(x[1] >= 3 for x in le.values()) == 14,
         str({bz.NAME[m]: round(x[1], 2) for m, x in le.items() if x[1] < 5}))
    rev = [m for m in bz.NETS if le[m][1] <= -3 and v(m, "qlike")[1] >= 3]
    cond("One network shows the reversal against EWMA, the HAR network", lambda: rev == [17], str(rev))
    s = US["S"]["ewmaE"]
    ec = bz.corrected({"ld": s["qlike"] - s["q"], "q": s["q"]})
    late = {m: bz.corrected(L[m])[days] - ec for m in (2, 17)}
    n17 = int(np.isfinite(late[17]).sum())
    num("better under LE$^2$ ($<>$, $t=<>$) and worse under QLIKE ($<>$, $t=<>$)", *le[17], *v(17, "qlike"))
    num("when the level of both is corrected ($<>$, $t=<>$, on the <> days", *bz.tst(late[17]), n17)
    num("Cholesky benchmark ($<>$, $<>$ and, after correction on the same <> days, $<>$ with $t=<>$)", v(2, "le2")[0], v(2, "qlike")[0], int(np.isfinite(late[2]).sum()), *bz.tst(late[2]))
    # Appendix B
    num("failed, with the opposite sign ($t=<>$). Lower", p(bz.MAIN, "qlike")[1])
    num("the pair with three lags ($t=<>$), and the pair with one lag ($t=<>$), where", one["ltr"][1][1], one["ltr"][0][1])
    big = max(abs(one[k][0][0]) for k in ("ltr", "ld"))
    cond("and the difference of $<>^{-8}$ is rounding", lambda ten: ten == 10 and 1e-9 < big < 1e-7, f"{big:.1e}")
    sec = [bz.tst(L[a]["ltr"] - L[b]["ltr"])[1] for a, b in bz.SECOND]
    num("threshold <>: better under LE$^2$, reached ($t=<>$); worse under QLIKE, not reached, with the opposite sign ($t=<>$); lower $\\log\\tr H$, reached for the average ($t=<>$)",
        2, p(bz.SECOND, "le2")[1], p(bz.SECOND, "qlike")[1], p(bz.SECOND, "ltr")[1])
    cond("and individually in one pair; share", lambda: sum(x <= -2 for x in sec) == 1, str(np.round(sec, 2)))
    cond("significant in the predicted direction in only two pairs", lambda: sum(x[1] <= -2 for x in one["ltr"]) == 2)


def level_share() -> None:
    d = [100 * share(s, g, g + "_c") for s in ("F21", "F63") for g, _ in SMOOTH]
    i = [100 * share(s, g, g + "_c") for s in COARSE for g, _ in SMOOTH]
    rng(r"the division removes <>--<>\% of the gap to arithmetic EWMA", d)
    t = [hac(cf.pool(CF, FAM[f], cf.d_half(g), "fresh"), lags)[1] for f, lags in (("F21", 6), ("F63", 4)) for g, _ in SMOOTH]
    rng("pre-specified statistic between $<>$ and $<>$. With intraday", t, -1)
    num(r"proxies at $N/m=<>$ it removes <>--<>\%", 30 / 48, min(i), max(i))
    after = [T(s, "qlike", g + "_c") for s in ("F21", "F63", *COARSE) for g, _ in SMOOTH]
    cond("In both cases the remaining gap is still significantly positive", lambda: min(after) >= 2, f"smallest t {min(after):.2f}")
    one = {a: 100 * d1.share(ID[f"{a}@1"], "gesAI", "gesAI_c") for a in ("P10", "P30", "K30")}
    num(r"In the one-minute cells it removes <>\% (P10), <>\% (P30) and <>\% (K30)", one["P10"], one["P30"], one["K30"])
    eff = []
    for a in ("P10", "P30", "K30"):
        u = ID[f"{a}@1"]
        ph = d1.dof_ratio(u["N"], u["m"], 5, float(np.nanmean(u["thin"][5]["ld"] - u["ldP"])))
        ce = airm_scale(u["N"], ph * u["m"])
        eff.append(100 * d1.share(u, "gesAI", q_corr=u["L"]["qlike"]["gesAI"] - np.log(ce) + (ce - 1) * u["T"]["gesAI"]))
    num(r"raises these shares to <>\%, <>\% and <>\%", *eff)
    sq = lambda c, m: float(np.nanmean(ID[c]["T"][m]))  # noqa: E731
    cells = ("P10@1", "P10@5", "P30@5")
    num("level error is: $<>$ at one minute with ten portfolios, $<>$ at five minutes, and $<>$ at five minutes with thirty", *[sq(c, "gesAI") for c in cells])
    rng("against $<>$--$<>$ for arithmetic EWMA", [sq(c, "ewmaE") for c in cells])
    sh = lambda s, x: 100 * (1 - M(s, "qlike", x, "ewmaE") / M(s, "qlike", "harLog", "ewmaE"))  # noqa: E731
    bv = [sh(s, "harLog_bv") for s in ("F21", "F63")]
    cond(r"removes about <>\% of the gap of LE-HAR with daily-return proxies", lambda x: max(abs(y - x) for y in bv) < 1.5, f"{np.round(bv, 1)}")
    rng(r"and <>--<>\% with intraday proxies. Division by", [sh(c, "harLog_bv") for c in ID])
    num(r"Division by $c$ removes <>--<>\% and <>--<>\%.", *(f([sh(s, "harLog_c") for s in g]) for g in (("F21", "F63"), ID) for f in (min, max)))
    r = {g: us.level_share(US, g) for g in ("ewmaLE", "gesAI")}
    cond(r"$\tr(H_s^{-1}P_s)/N$ over the last <> days", lambda w: w == us.KAPPA_WIN)
    num("passed as well ($t=<>$ and $<>$ against half of the gap): the gap of LE-EWMA falls from $<>$ to $<>$ ($t=<>$) and that of affine-invariant smoothing from $<>$ to $<>$ ($t=<>$)",
        us.tst(r["ewmaLE"][1] - 0.5 * r["ewmaLE"][0])[1], us.tst(r["gesAI"][1] - 0.5 * r["gesAI"][0])[1], r["ewmaLE"][0].mean(), *us.tst(r["ewmaLE"][1]), r["gesAI"][0].mean(), *us.tst(r["gesAI"][1]))
    num(r"constant left <>--<>\% of it in the samples", 100 - max(d + i), 100 - min(d + i))


def shape() -> None:
    q = lambda s, a, b="calE": T(s, "qlike", a, b)  # noqa: E731
    old = [mt(cf_old("F21"), "qlike", x, "ewmaE")[1] for x in ("calAI", "calE")]
    num("contains the sample on which they were developed ($t=<>$ and $<>$ for calAI and calE in the <>-day settings)", *old, 21)
    pre = [mt(cf_old("F21", w), "qlike", x, "ewmaE")[1] for w in ("pre", "post") for x in ("calE", "calAI")]
    cond("is absent before <> and insignificant after <>", lambda a, b: (a, b) == (cf.SEEN_START.year, cf.POST_START.year - 1) and min(pre[:2]) > -2 and max(map(abs, pre[2:])) < 2, f"before, after: {np.round(pre, 2)}")
    six = ("calE", "calLE", "calAI", "calBW", "calTr", "calDet")
    win_f = [k for k, u in CF.items() if min(six, key=lambda m: np.nanmean(u["L"]["qlike"][m][cf.mask(u, "fresh")])) == "calDet"]
    top = [k for k, u in CF.items() if min(u["L"]["qlike"], key=lambda m: np.nanmean(u["L"]["qlike"][m][cf.mask(u, "fresh")])) == "calDet"]
    cond("the best of six shapes in all seven US settings and had the lowest QLIKE of all <> methods in six", lambda n: len(win_f) == 7 and len(top) == 6
         and all(len(u["L"]["qlike"]) == n for u in CF.values()), f"best shape in {win_f}; best of all in {top}")
    num("in US-1 it is worse than calAI ($t=<>$)", q("US1", "calDet", "calAI"))
    b = [T("US1", "qlike", x) for x in six]
    rng("all six calibrated smoothers beat EWMA with $t$ between $<>$ and $<>$", b, -1)
    num("do not differ significantly ($t=<>$). \\subsection", q("US1", "calDet", "calE"))
    at = {k: best_scale_gap(u, "gesAI", "ewmaE") for k, u in CF.items()}
    rng("is worse than arithmetic EWMA by $<>$ to $<>$ in all seven settings", at.values())
    num("calAI is better than calE by $<>$ ($t=<>$)", -M("US1", "qlike", "calAI", "calE"), q("US1", "calAI"))
    d = USQ["calAI"] - USQ["calE"]
    h, keep = len(d) // 2, US["trP"] < np.sort(US["trP"])[-int(round(0.01 * len(d)))]
    num("both halves of the sample ($t=<>$ and $<>$) and without the one per cent of days with the largest variance ($t=<>$)", us.tst(d[:h])[1], us.tst(d[h:])[1], us.tst(d[keep])[1])
    f = POST["fixed_pairs_calAI_minus_calE"].values()
    cond(r"the sign is the same for <> of the <> pairs, with $t\le<>$ for <>", lambda a, n, t, k: (a, n, k) == (sum(x[0] < 0 for x in f), len(f), sum(x[1] <= t for x in f)))
    names = [m for m in USQ if m != "harE_ew"]
    cond("calAI has the lowest QLIKE of the <> methods we ran on these data", lambda n: n == len(names) and min(names, key=lambda m: np.nanmean(USQ[m])) == "calAI", f"{len(names)} methods, best {min(names, key=lambda m: np.nanmean(USQ[m]))}")
    dd, _, lags = S["F21"]("qlike", "calAI", "calE")
    m, se, _ = hac_tstat(dd, lags)
    num(r"the <>\% interval of the first, $[<>,<>]$ for <>-day blocks", 95, m - 1.96 * se, m + 1.96 * se, 21)
    cond("includes the estimate of the second", lambda: m - 1.96 * se < M("US1", "qlike", "calAI", "calE") < m + 1.96 * se)
    num("from the Euclidean shape ($<>$, $t=<>$), and the Bures--Wasserstein shape is worse ($<>$, $t=<>$)", *mt(S["US1"], "qlike", "calLE", "calE"), *mt(S["US1"], "qlike", "calBW", "calE"))
    le = {k: q(f"{k}/fresh", "calLE") for k in CF}
    sig = [x for x in le.values() if x >= 2]
    num("shape is worse with $t$ between $<>$ and $<>$ in four of seven", min(sig), max(sig))
    cond("in four of seven settings and never significantly better", lambda: len(sig) == 4 and min(le.values()) > -2, str({k: round(v, 2) for k, v in le.items()}))
    li = {c: q(c, "calLE") for c in PORT}
    cond(r"portfolio cells, with $t\le<>$ in four of the ten", lambda b: sum(x <= b for x in li.values()) == 4 and len(li) == 10, str({k: round(v, 2) for k, v in li.items()}))
    num("and worse, with $t$ up to $<>$, in the coarsest", max(li.values()))
    num("with shrinkage repair ($<>$, $t=<>$)", *mt(S["US1"], "qlike", "harLog_bc", "harE_sh"))
    rng("better than the same benchmark by $<>$ to $<>$ when both are rescaled", [-best_scale_gap(u, "harAI", "harE_sh") for u in CF.values()])
    hl = {c: q(c, "harLog_bc", "harE_sh") for c in ID}
    fine = [hl[c] for c in ("P10@1", "P10@2", "P30@1", "P30@2")]
    pos = {c: v for c, v in hl.items() if v >= 3}
    rng("in the one- and two-minute portfolio cells, with $t$ between $<>$ and $<>$", fine, -1)
    num("and loses to it in five of the coarser cells, with $t$ between $<>$ and $<>$", min(pos.values()), max(pos.values()))
    cond("loses to it in five of the coarser cells", lambda: len(pos) == 5, str({k: round(v, 2) for k, v in hl.items()}))
    num("do not differ significantly in US-1 ($t=<>$)", q("US1", "harLog_bc", "harDRD_log"))
    rk = {c: pd.Series({m: np.nanmean(v) for m, v in ID[c]["L"]["qlike"].items()}).rank()["calAI"] for c in PORT}
    cond("calAI has the lowest QLIKE in nine and is second in the tenth", lambda: sorted(rk.values()) == [1] * 9 + [2], str(rk))
    ai = {c: q(c, "calAI") for c in ID}
    num("has $t$-statistics between $<>$ and $<>$, below", max(ai[c] for c in PORT), min(ai[c] for c in PORT))
    cond("below $<>$ in eight", lambda b: sum(ai[c] < b for c in PORT) == 8)
    n = len(ID["P10@1"]["origins"])
    hv = {c: [d1.tst(S[c]("qlike", "calAI", "calE")[0][sl]) for sl in (slice(None, n // 2), slice(n // 2, None))] for c in PORT}
    cond("In every cell the $t$-statistic is larger in absolute value in the first half", lambda: all(abs(a[2]) > abs(b[2]) for a, b in hv.values()), str({c: (round(a[2], 2), round(b[2], 2)) for c, (a, b) in hv.items()}))
    cond("larger in the first half in six cells and in the second half in four", lambda: sum(abs(a[0]) > abs(b[0]) for a, b in hv.values()) == 6)
    cond("individual stocks no difference reaches $\\lvert t\\rvert=<>$, but with <> days", lambda b, k: b == 3 and k == n and max(abs(ai[c]) for c in ID if c.startswith("K")) < b)
    e = lambda c: M(c, "qlike", "calAI", "calE")  # noqa: E731
    num("in the most precise cell the estimate is $<>$ ($t=<>$)", e("K30@1"), ai["K30@1"])
    num("In US-1 the difference in shape is worth $<>$, about one thirtieth of the gap of $<>$", -M("US1", "qlike", "calAI", "calE"), M("US1", "qlike", "gesAI"))
    cond("about one thirtieth of the gap", lambda: 28 <= -M("US1", "qlike", "gesAI") / M("US1", "qlike", "calAI", "calE") <= 33)
    num("goes from $<>$ at five minutes to $<>$ at one minute", e("K30@5"), e("K30@1"))
    num("from $<>$ at fifteen minutes to $<>$ at one minute for P10 and from $<>$ at three minutes to $<>$ at one minute for P30", e("P10@15"), e("P10@1"), e("P30@3"), e("P30@1"))
    x = US["S"]["ewmaE"]
    r_us = float(np.exp(np.mean(US["ldP"] - x["ld"])) / x["q"].mean())
    num("in US-1, $<>$, lies inside the range $<>$--$<>$", r_us, min(r[2] for r in RHO_CF.values()), max(r[2] for r in RHO_CF.values()))


def cf_old(fam: str, which: str = "old"):
    from samples import cf_diff
    return cf_diff(FAM[fam], which, cf.LAGS[fam])


def best_scale_gap(u: dict, a: str, b: str, which: str = "fresh") -> float:
    """QLIKE difference after each forecast sequence is rescaled by its own QLIKE-optimal constant."""
    mk = cf.mask(u, which)
    def f(m):
        ld, t = u["L"]["qlike"][m][mk] - u["T"][m][mk], np.nanmean(u["T"][m][mk])
        return np.nanmean(ld) + np.log(t) + 1
    return float(f(a) - f(b))


def tests_and_protocol() -> None:
    exempt("date of a registration or a run", r"\emph{G (<> Nov <>).}", r"\emph{CN-1 (<> Nov <>).}", r"\emph{CN-2 (<> Nov <>), hold-out.}", r"\emph{CF-1 (<> Nov <>), hold-out.}",
           r"\emph{CN-3 (<> Nov <>).}", r"\emph{ID-1 (<> Nov <>).}", r"\emph{US-1 (<> Dec <>).}", r"\emph{BPZ-1 (<> Dec <>), published forecasts.}")
    x = g_loss(10, "qlike", "harE")
    i = int(np.argmax(x))
    cond("(made at the end of November <> for December) whose nearest-positive-definite repair has, with ten industries, a QLIKE of order $<>^<>$",
         lambda y, ten, k: G[10]["months"][i] == f"{int(y)}-12" and ten == 10 and int(np.log10(x[i])) == k and np.sort(x)[-2] < 1, f"target {G[10]['months'][i]}, {x[i]:.2e}")
    keep = np.arange(len(x)) != i
    r = [hac((g_loss(10, "qlike", g) - x)[keep], 6) for g in ("harLog", "harAI")]
    num("without that month the QLIKE differences are $<>$ ($t=<>$) and $<>$ ($t=<>$)", *r[0], *r[1])
    num("failed in the primary setting ($t=<>$ for LE)", T("CN-1/S-ind", "le2", "harLog_bc", "harLog"))
    num(r"Equivalence within $\pm<>$; failed", cf.DELTA)
    num("Reversal at $N/m=<>$, level correction", 30 / 48)


def implementation() -> None:
    from rce import baselines, models
    import run_g2
    num("contiguous pairs, <> trailing days", baselines.DCC_WIN)
    cond("Lags are <>, <> and <> periods for monthly and <>- or <>-day periods and <>, <> and <> days for daily periods",
         lambda *x: x == (1, 3, 12, 21, 63, 1, *d1.HAR_LAGS) and d1.HAR_LAGS == us.HAR_LAGS and models.LAGS in ((3, 12), d1.HAR_LAGS))
    exempt("citation: what the original paper does", "uses day <> and the averages over days <>--<> and <>--<>")
    exempt("citation: another paper's table", "the preprint's Table~<> to two decimals")
    exempt("design choice (src/rce/models.py, forecast of HAR-DRD)", r"fall below <>\% of the smallest variance")
    win = {f: {c[2] for c in cf.CONFIGS.values() if c[3] == f} for f in ("F21", "F63")}
    cond("use the last <> months in test G, <> periods in CN-1, CN-2 and CN-3, <> (<>-day blocks) or <> (<>-day blocks) periods in CF-1, and <> days in ID-1 and US-1",
         lambda g, c, a, m1, b, m2, d: (g, c, a, m1, b, m2, d) == (models.WIN, cn.WIN, *win["F21"], 21, *win["F63"], 63, d1.WIN) and c3.WIN == cn.WIN and us.WIN == d1.WIN)


def remaining() -> None:
    exempt("needs the raw panels: printed by scripts/check_unlabeled_share.py", r"(<> to <>\% of the eligible stocks in CN-1, <>\% on average)")
    log = (ROOT / "results/id1_intraday/id1_run.log").read_text()
    n, k = re.search(r"candidates: (\d+) without sector label: (\d+)", log).groups()
    cond("because twelve of <> stocks have no sector label", lambda x: x == int(n) and int(k) == 12, f"{k} of {n}")
    j = json.loads((ROOT / "results/cn_minute_check/id1_without_2026-01-05.json").read_text())
    rel = [v["max_rel_change_if_abs_t_ge_2"] for v in j.values() if isinstance(v, dict) and "max_rel_change_if_abs_t_ge_2" in v]
    cond("$N$ does not exceed <>", lambda n: n == max(US["N"], *(u["N"] for u in CF.values()), *(u["N"] for u in ID.values())))
    exempt("description of the data source", "the sample ends on <> July <>", "by market value in November <>", "networks with <>, <>, <> or <> lags", "Sector labels for A-shares are as of <>")
    exempt("date that separates the samples; fixed in the registration notes", "A-share data after <> were not read", "For the US, the <>- and <>-industry files were read only between July <> and December <>",
           "entirely before July <> or after December <>", "in the period <>--<>, which contains", "covers part of the post-<> period of CF-1")
    exempt("explains the columns of a table", "$m=<>$ and $<>$: one and three months of daily returns; $m=<>$: five-minute returns over a <>-hour session; $m=<>$ and $<>$: one-minute returns over a four-hour and a <>-hour session")
    fr = {s: [T(s, "frob2", g) for g, _ in SMOOTH] for s in FIFTEEN}
    cond("while under the squared Frobenius distance they do not win significantly",
         lambda: min(map(min, fr.values())) > -2 and {s for s in FIFTEEN if max(fr[s]) >= 2} == set(COARSE))
    # table notes
    exempt("threshold or margin fixed in the registration notes", r"primary sample (threshold $\lvert t\rvert\ge<>$), the others are confirmations ($\lvert t\rvert\ge<>$)", r"Dashed lines mark $\pm<>$")
    n_t = lambda s: len(S[s]("qlike", "ewmaLE", "ewmaE")[0])  # noqa: E731
    cond("<> for the stock groups", lambda n: n == n_t("CN-1/S-stk"))
    size_of = lambda f: ({int(cf.mask(CF[k], "fresh").sum()) for k in FAM[f]}, {CF[k]["m"] for k in FAM[f]}, float("".join(str(CF[k]["N"]) for k in FAM[f])))  # noqa: E731
    cond("<> blocks of <> days ($N=<>$) and <> blocks of <> days ($N=<>$). CN-2", lambda *x: (({x[0]}, {x[1]}, x[2]), ({x[3]}, {x[4]}, x[5])) == (size_of("F21"), size_of("F63")), f"{size_of('F21')}, {size_of('F63')}")
    cond("<> days, $N=<>$. HAC", lambda d, n: (d, n) == BZ["Y"].shape[:2])
    level = max(abs(np.mean(BZ["L"][6][k] - BZ["L"][4][k])) for k in ("ld", "ltr"))
    cond("of the order of $<>^{-8}$. \\end", lambda ten: ten == 10 and 1e-9 < level < 1e-7, f"{level:.1e}")
    cond("from <> to <> (<> blocks), of a variant", lambda a, b, n: all((x["end"][0].year, x["end"][-1].year, len(x["end"])) == (a, b, n) for x in C3.values()))
    d, _, lags = S["F21"]("qlike", "calAI", "calE")
    m, se, _ = hac_tstat(d, lags)
    num(r"margin of $\pm<>$ was not met: the <>\% interval is $[<>,<>]$", cf.DELTA, 90, m - 1.645 * se, m + 1.645 * se)
    cond("the lowest QLIKE of the <> methods we ran on these data, which do not include", lambda n: n == len(USQ) - ("harE_ew" in USQ))
    for n, a, b in ((1, "optimum is the true matrix scaled by a known", "Geometric averages of past"), (1, "The intrinsic distances reduce to exactly", "divergences the only one"),
                    (1, "the AIRM-optimal forecast is the truth times a scalar", "Second, we test the implications"), (33, r"\subsection{Setting}", r"\subsection{Simulation check}"),
                    (37, r"\section{Proofs}", r"\section{Simulation of shape smoothers}"), (1, r"\emph{DCC-NL.} Zero-mean GARCH", "by quasi-maximum likelihood")):
        region("symbols and constants in definitions, formulas and proofs", a, b, n)


def mechanisms() -> None:
    """Section on where a difference in shape can come from: simulation SIM-S, the level-shape decomposition, within-period tails.
    "pre" = the 48 cells fixed in advance (grids A-E); grid F was added after the first results; "ext" = the wider grid of smoothing parameters."""
    sys.path.insert(0, str(ROOT / "src"))
    from rce.theory import le_mean_log_bias
    sim, dec = ROOT / "results/sim_shape", ROOT / "results/decomposition"
    o, oe = pd.read_csv(sim / "sim_oracle_summary.csv"), pd.read_csv(sim / "sim_oracle_summary_ext.csv")
    c, st = pd.read_csv(sim / "sim_calibrated_summary.csv"), pd.read_csv(sim / "sim_static.csv")
    ba = pd.read_csv(sim / "sim_oracle_best_alpha.csv")
    lev, steps, tails = pd.read_csv(dec / "level_shape.csv"), pd.read_csv(dec / "shape_steps.csv"), pd.read_csv(dec / "within_period_tails.csv")
    keys = ["grid", "N", "m", "structure", "tails", "shape_dyn", "sig_e", "sig_f"]
    pair = lambda d, a, b: d[(d.a == a) & (d.b == b)]  # noqa: E731
    pre = lambda d: d[d.grid != "F"]  # noqa: E731
    noisy = lambda d: d[np.isclose(d.N / d.m, 0.625)]  # noqa: E731
    gauss = lambda d: d[d.tails == "normal"]  # noqa: E731
    both = lambda f: f(o) and f(oe)  # noqa: E731

    def mc_bias(lo, hi, m, batches=40):
        """Monte Carlo bias of E[log P] (400,000 Wishart draws, fixed seed) and the second-order formula."""
        s = np.array([lo, 0.3, 1.0, 2.0, hi])
        rng_ = np.random.default_rng(5)
        acc = np.zeros(5)
        for _ in range(batches):
            X = rng_.standard_normal((10_000, int(m), 5)) * np.sqrt(s)
            w, V = np.linalg.eigh(np.einsum("kmi,kmj->kij", X, X) / int(m))
            acc += np.einsum("kij,kj,kij->i", V, np.log(w), V)
        return acc / (10_000 * batches) - np.log(s), le_mean_log_bias(s, m)

    def mc(lo, hi, m, tol, b0, b1, m2, u0, u1):
        s1, f1 = mc_bias(lo, hi, m)
        s2, f2 = mc_bias(lo, hi, m2)
        e = float(np.abs(s1 - f1).max())
        under = 100 * (1 - f2 / s2)
        return (e <= tol and tight(e, tol, 3) and (once(np.abs(s1).min(), 3), once(np.abs(s1).max(), 3)) == (Decimal(str(b0)), Decimal(str(b1)))
                and (once(under.min(), 0), once(under.max(), 0)) == (Decimal(int(u0)), Decimal(int(u1))) and (np.argsort(s2) == np.argsort(f2)).all())

    cond("with five eigenvalues between $<>$ and $<>$ and $m=<>$ it gives the bias of every direction to within $<>$, where the biases themselves lie between $<>$ and $<>$ "
         r"in absolute value; with $m=<>$ it understates them by <>--<>\% and still ranks the five directions correctly", mc)
    def mc_bias10(m, draws=200_000):
        """Ten eigenvalues log-spaced in [0.05, 8]; Monte Carlo bias of E[log P] and the formula."""
        s10 = np.exp(np.linspace(np.log(0.05), np.log(8.0), 10))
        rng_ = np.random.default_rng(7)
        acc = np.zeros(10)
        for _ in range(draws // 10_000):
            X = rng_.standard_normal((10_000, int(m), 10)) * np.sqrt(s10)
            w, V = np.linalg.eigh(np.einsum("kmi,kmj->kij", X, X) / int(m))
            acc += np.einsum("kij,kj,kij->i", V, np.log(w), V)
        return acc / draws - np.log(s10), le_mean_log_bias(s10, m)

    def mc10(nm, u0, u1, lo, hi):
        sim, f = mc_bias10(16)
        under = 100 * (1 - f / sim)
        return (nm == 0.625 and (lo, hi) == (0.05, 8) and (once(under.min(), 0), once(under.max(), 0)) == (Decimal(int(u0)), Decimal(int(u1)))
                and (np.argsort(sim) == np.argsort(f)).all())

    cond(r"At $N/m=<>$, the noisiest design of the simulation below, it understates the bias by <>--<>\% in an example with ten eigenvalues spaced evenly on the log scale between $<>$ and $<>$, although it still ranks the directions correctly", mc10)
    # --- simulation, cells fixed in advance
    n_pre = len(pre(pair(o, "Det", "E")))
    cond("The counts below refer to the <> cells fixed in advance", lambda n: n == n_pre)
    cond("worse than the arithmetic shape in all <> cells with $N/m=<>$", lambda n, g: g == 0.625 and both(lambda d: all(
        len(noisy(pre(pair(d, x, "E")))) == n and (noisy(pre(pair(d, x, "E")))["diff"] > 0).all() for x in ("LE", "BW"))))
    fade = {x: pair(o, x, "E").query("grid == 'A' and sig_e == 0.3").sort_values("m")["diff"].to_numpy() for x in ("LE", "BW")}   # m = 16 .. 240
    cond("the difference fades as the proxy becomes precise", lambda: all((np.diff(v[:4]) < 0).all() and abs(v[-1]) < 0.1 * v[0] for v in fade.values()), str({k: np.round(v, 4) for k, v in fade.items()}))
    ai_e = lambda d: gauss(noisy(pre(pair(d, "AI", "E")))).set_index(keys)["diff"]  # noqa: E731
    le_e = gauss(noisy(pre(pair(o, "LE", "E")))).set_index(keys)["diff"]
    ratio = (100 * ai_e(o) / le_e)[ai_e(o) > 0]
    cond(r"exceeds that of the arithmetic shape in <> of the <> noisy cells, by <>--<>\% of the excess of the Log-Euclidean shape", lambda k, n, lo, hi: (
        (k, n) == ((ai_e(o) > 0).sum(), len(ai_e(o))) and (once(ratio.min(), 0), once(ratio.max(), 0)) == (Decimal(int(lo)), Decimal(int(hi)))), f"ratios {np.round(ratio.to_numpy(), 1)}")
    cond("excess is left in <> of the <> cells and is small in most of them", lambda k, n: (k, n) == ((ai_e(oe) > 0).sum(), len(ai_e(oe))) and (ai_e(oe) < 0.001).sum() > n / 2,
         f"wider grid: {np.round(ai_e(oe).to_numpy(), 4)}")
    cond("arithmetic shape is better than the arithmetic shape in all <> cells", lambda n: n == n_pre and both(lambda d: (pre(pair(d, "Det", "E"))["diff"] < 0).all()))
    a16 = pair(o, "Det", "E").query("grid == 'A' and m == 16").set_index("sig_e")["diff"]
    num("at $N/m=<>$ its advantage rises from $<>$ without a transitory component to $<>$ with a large one", 10 / 16, -a16[0.0], -a16[0.6])
    ad = lambda d: pre(pair(d, "AI", "Det"))  # noqa: E731
    cond("the affine-invariant shape is not better in any of <> cells and is worse when the proxy is noisy", lambda n: n == len(gauss(ad(o))) and both(
        lambda d: (gauss(ad(d))["diff"] >= 0).all() and noisy(gauss(ad(d))).t.min() > 3))
    cond("five degrees of freedom it is better in all six cells", lambda: both(lambda d: len(ad(d).query("grid == 'C'")) == 6 and (ad(d).query("grid == 'C'")["diff"] < 0).all()
                                                                                 and ad(d).query("grid == 'C'").t.max() < -3))
    cond("remain worse than the arithmetic shape in the noisy cell with $t$ returns", lambda: both(lambda d: all(
        (noisy(pre(pair(d, x, "E"))).query("tails == 't5'")["diff"] > 0).all() for x in ("LE", "BW"))))
    # --- level rule
    tot = c[(c.a == "calDet") & (c.b == "calE")].pivot_table(index=keys, columns="term", values="diff").reset_index()
    sh_lv = lambda d: 100 * d["level"] / d["total"]  # noqa: E731
    rng(r"In the six baseline cells this accounts for <>--<>\% of the simulated advantage of calDet over calE", sh_lv(tot.query("grid == 'A' and sig_e == 0.3")))
    rng(r"and for <>--<>\% over all cells with a transitory component", sh_lv(tot.query("grid != 'F' and sig_e > 0")))
    # --- data
    g = lev[lev["pair"] == "gesAI-ewmaE"].set_index("sample")
    share_ = g["level_share"] * 100
    idx = lambda p: [k for k in g.index if k.startswith(p)]  # noqa: E731
    rng(r"accounts for <>--<>\% of the QLIKE gap between affine-invariant smoothing and EWMA in the seven", share_[idx("CF-1")])
    rng(r"for <>--<>\% in the ten portfolio cells of ID-1, for", share_[idx("ID-1 P")])
    rng(r"for <>--<>\% in its four stock cells", share_[idx("ID-1 K")])
    num(r"and for <>\% in US-1. With intraday proxies", share_["US-1"])
    cond("the remainder favours the geometric smoother in the portfolio cells and in US-1 and has either sign in the stock cells", lambda: (
        (g.loc[idx("ID-1 P") + ["US-1"], "rest"] < 0).all() and (g.loc[idx("ID-1 K"), "rest"] < 0).any() and (g.loc[idx("ID-1 K"), "rest"] > 0).any()))
    de = steps[steps.step == "calDet-calE"]
    cond("lower QLIKE than calE in all <> samples in which we computed both, with $t$ between $<>$ and $<>$ and below $<>$ in six", lambda n, hi, lo, thr: (
        n == len(de) and (de["diff"] < 0).all() and (once(de.t.max(), 1), once(de.t.min(), 1)) == (Decimal(str(hi)), Decimal(str(lo))) and (de.t < thr).sum() == 6))
    ai = steps[steps.step == "calAI-calDet"].set_index("sample")
    port, stock = ai.loc[[k for k in ai.index if k.startswith("ID-1 P")]], ai.loc[[k for k in ai.index if k.startswith("ID-1 K")]]
    cf_, c3_ = ai.loc[[k for k in ai.index if k.startswith("CF-1")]], ai.loc[[k for k in ai.index if k.startswith("CN-3")]]
    cond("calAI is worse than calDet in all seven settings of CF-1", lambda: len(cf_) == 7 and (cf_["diff"] > 0).all() and len(c3_) == 2 and (c3_["diff"] > 0).all()
         and len(port) == 10 and (port["diff"] < 0).all() and len(stock) == 4)
    rng("in all seven settings of CF-1 ($t$ between $<>$ and $<>$)", cf_.t)
    num("and in both settings of CN-3 ($<>$ and $<>$)", *sorted(c3_.t))
    rng("better in all ten portfolio cells of ID-1 ($t$ between $<>$ and $<>$)", port.t, -1)
    num("in US-1 ($t=<>$), and not different in the four stock cells", ai.loc["US-1", "t"])
    cond(r"not different in the four stock cells of ID-1 ($\lvert t\rvert<<>$)", lambda b: b == 1 and stock.t.abs().max() < b)
    lb = steps.pivot(index="sample", columns="step", values="diff")
    bw_le = lambda d: pre(pair(d, "BW", "LE"))  # noqa: E731
    cond("The Bures--Wasserstein shape is worse than the Log-Euclidean one in all ten portfolio cells of ID-1 and in US-1; the simulation gives this order in all six cells with $t$ returns "
         "and the opposite order in the noisy cells with Gaussian returns", lambda: (
             (lb.loc[list(port.index) + ["US-1"], "calBW-calE"] > lb.loc[list(port.index) + ["US-1"], "calLE-calE"]).all()
             and both(lambda d: (bw_le(d).query("tails == 't5'")["diff"] > 0).all() and len(bw_le(d).query("tails == 't5'")) == 6 and (gauss(noisy(bw_le(d)))["diff"] < 0).all())))
    med = lambda kind, m: tails[(tails.kind == kind) & (tails.m == m)]["median"]  # noqa: E731
    ref = lambda col, m: float(tails[tails.m == m][col].iloc[0])  # noqa: E731
    dd = lambda x: Decimal(str(x))  # noqa: E731
    ends = lambda v, dec=1: (once(v.min(), dec), once(v.max(), dec))  # noqa: E731
    exempt("symbol in a formula", "it is $-<>/(m+<>)$ for Gaussian returns")
    cond("by simulation, $<>$, $<>$, $<>$, $<>$ and $<>$ for $t$ returns with five degrees of freedom at $m=<>$, $<>$, $<>$, $<>$ and $<>$", lambda *x: (
        all(once(ref("t5_reference", int(m)), 1) == dd(v) for v, m in zip(x[:5], x[5:])) and all(abs(ref("gaussian_reference", int(m)) + 6 / (m + 2)) < 1e-12 for m in x[5:])))

    def daily(d21, b21, d63, b63):
        between = all(ref("gaussian_reference", m) < v < ref("t5_reference", m) for m in (21, 63) for v in med("daily", m))
        return (b21, b63) == (21, 63) and (med("daily", 21) - d21).abs().max() < 0.1 and (med("daily", 63) - d63).abs().max() < 0.1 and between

    cond("Daily returns give about $<>$ in <>-day blocks and about $<>$ in <>-day blocks, between the Gaussian and the $t$ values", daily, f"medians {med('daily', 21).round(2).tolist()} {med('daily', 63).round(2).tolist()}")
    cond("Intraday returns give $<>$--$<>$ at fifteen minutes, $<>$--$<>$ at five minutes and $<>$--$<>$ at one minute, above the $t$ value at every frequency", lambda a15, b15, a5, b5, a1, b1: (
        ends(med("intraday", 16)) == (dd(a15), dd(b15)) and ends(med("intraday", 48)) == (dd(a5), dd(b5)) and ends(med("intraday", 240)) == (dd(a1), dd(b1))
        and all(med("intraday", m).min() > ref("t5_reference", m) for m in (16, 48, 240))))
    loc = tails[tails.kind == "intraday_local"]["median"]
    cond("one-minute returns standardised within <>-minute windows give $<>$--$<>$, which is again between the Gaussian and the $t$ value", lambda w, a, b: (
        w == 16 and ends(loc) == (dd(a), dd(b)) and ref("gaussian_reference", 16) < loc.min() and loc.max() < ref("t5_reference", 16)), f"local medians {loc.round(3).tolist()}")
    ft = c[(c.term == "total") & (c.a == "calAI") & (c.b == "calDet") & (c.tails == "t5")]
    cond("significantly lower than that of calDet in one of the twelve simulated cells (six fixed in advance, six added later) and significantly higher in seven", lambda: (
        len(ft) == 12 and (ft.grid == "F").sum() == 6 and (ft.t < -3).sum() == 1 and (ft.t > 3).sum() == 7 and ft[ft.t > 3].m.min() > ft[ft.t < -3].m.max()), f"t: {ft.sort_values(['grid', 'm']).t.round(1).tolist()}")
    all_ad = pair(o, "AI", "Det")
    best = all_ad.loc[all_ad["diff"].idxmin()]
    num("calAI beats calDet by $<>$; the largest simulated advantage of the affine-invariant over the unit-determinant shape is $<>$", -ai.loc["ID-1 P10@15", "diff"], -best["diff"])
    cond("for a stock-like matrix with $t$ returns, and no simulated cell combines a portfolio-like matrix with $t$ returns", lambda: (
        best["structure"] == "stock" and best["tails"] == "t5" and len(o[(o.structure == "portfolio") & (o.tails == "t5")]) == 0))
    # --- appendix
    cond("refer to the <> cells fixed in advance unless the added cells are named", lambda n: n == n_pre and len(pair(o, "Det", "E")) - n_pre == 12)
    e_ = ba[ba.method == "E"]
    cond("the smallest value, $<>$, in <> of the <> cells, among them <> of the <> with $N/m=<>$", lambda a, k, n, k2, n2, gm: (
        a == ba.alpha.min() and (k, n) == ((e_.alpha == a).sum(), len(e_)) and (k2, n2) == ((noisy(e_).alpha == a).sum(), len(noisy(e_))) and gm == 0.625))
    exempt("design of the simulation (scripts/run_sim_shape.py, notes/design_sim_shape.md)", "repeated the comparison with $<>$ and $<>$ added")
    cond("not better in any of the <> Gaussian cells, better in all six cells with $t$ returns. Sizes change", lambda n: n == len(gauss(ad(oe))) and (gauss(ad(oe))["diff"] >= 0).all()
         and (ad(oe).query("grid == 'C'")["diff"] < 0).all() and all((noisy(pre(pair(oe, x, "E")))["diff"] > 0).all() for x in ("LE", "BW")) and (pre(pair(oe, "Det", "E"))["diff"] < 0).all())
    b16 = lambda d, a, b: float(pair(d, a, b).query("grid == 'A' and sig_e == 0.3 and m == 16")["diff"].iloc[0])  # noqa: E731
    num("In the baseline cell with $N/m=<>$ the excess of the Log-Euclidean over the arithmetic shape falls from $<>$ to $<>$, and the disadvantage of the affine-invariant against the "
        "unit-determinant shape from $<>$ to $<>$", 10 / 16, b16(o, "LE", "E"), b16(oe, "LE", "E"), b16(o, "AI", "Det"), b16(oe, "AI", "Det"))
    big = ai_e(oe)[ai_e(oe) > 0.001].reset_index()
    cond("in <> of the <> noisy Gaussian cells instead of <>, and by more than $<>$ only for the portfolio-like matrix and for the fast-moving shape", lambda k, n, k0, thr: (
        (k, n, k0, thr) == ((ai_e(oe) > 0).sum(), len(ai_e(oe)), (ai_e(o) > 0).sum(), 0.001) and len(big) == 2 and set(big.structure) | set(big.shape_dyn) == {"portfolio", "stock", "slow", "fast"}
        and ((big.structure == "portfolio") | (big.shape_dyn == "fast")).all()))
    a16e = pair(oe, "Det", "E").query("grid == 'A' and m == 16").set_index("sig_e")["diff"]
    num("shape at $N/m=<>$ then runs from $<>$ without a transitory component to $<>$ with a large one", 10 / 16, -a16e[0.0], -a16e[0.6])
    bae = pd.read_csv(sim / "sim_oracle_best_alpha_ext.csv")
    low = bae[(bae.method == "E") & (bae.alpha == bae.alpha.min())]
    cond("On the wider grid the smallest value is chosen only in the six cells with a fixed shape", lambda: len(low) == 6 and (low.shape_dyn == "fixed").all()
         and all((bae[(bae.method == x) & (bae.alpha == bae.alpha.min())].shape_dyn == "fixed").all() for x in bae.method.unique()))
    m16 = st[st.m == 16].set_index(["structure", "mean"])["shape_loss"]
    v = lambda k: [m16[("stock", k)], m16[("portfolio", k)]]  # noqa: E731
    num("Wishart proxies with $N/m=<>$ the shape loss of the Log-Euclidean mean is $<>$ for the stock-like and $<>$ for the portfolio-like matrix, that of the Bures--Wasserstein "
        "barycentre $<>$ and $<>$, and that of the affine-invariant mean $<>$ and $<>$", 10 / 16, *v("LE"), *v("BW"), *v("AI"))
    num("and so measures the simulation error, has $<>$ and $<>$", *v("arithmetic (same draws as AI, BW)"))
    dt = lambda d: pre(pair(d, "Det", "Tr"))  # noqa: E731
    cond("differs from the unit-determinant one by less than $<>$ for the stock-like matrix with Gaussian returns", lambda b: (
        dt(o).query("structure == 'stock' and tails == 'normal'")["diff"].abs().max() < b and tight(dt(o).query("structure == 'stock' and tails == 'normal'")["diff"].abs().max(), b, 4)))
    cond("On both grids it is worse for the portfolio-like matrix and better in all six cells with $t$ returns", lambda: both(
        lambda d: (dt(d).query("grid == 'B'")["diff"] < 0).all() and (dt(d).query("grid == 'C'")["diff"] > 0).all() and len(dt(d).query("grid == 'C'")) == 6))
    fa = pair(o, "AI", "Det").query("grid == 'F'")
    cond("better in five of the six cells with $t$ returns, in three of them with a $t$-ratio beyond $<>$", lambda thr: (
        (gauss(fa)["diff"] >= 0).all() and len(gauss(fa)) == 6 and (fa.query("tails == 't5'")["diff"] < 0).sum() == 5 and (fa.query("tails == 't5'").t < -thr).sum() == 3))
    same = []
    for x in ("Det", "Tr", "AI", "LE", "BW"):
        a_ = pair(o, x, "E").set_index(keys)["diff"]
        b_ = c[(c.term == "shape") & (c.a == "cal" + x) & (c.b == "calE")].set_index(keys)["diff"]
        same.append((np.sign(a_[a_.abs() > 5e-4]) == np.sign(b_[a_.abs() > 5e-4])).all())
    cond("the shape terms have the same signs as above", lambda: all(same))
    gt = c[(c.term == "total") & (c.a == "calAI") & (c.b == "calDet") & (c.tails == "normal") & (c.grid != "F")]
    cond("calAI has a higher total QLIKE excess than calDet in <> of the <> Gaussian cells fixed in advance", lambda k, n: (k, n) == ((gt["diff"] > 0).sum(), len(gt)))
    exempt("symbol in a formula", "for the smallest against $<>/m$ for", "it reduces to $-(N+<>)/(<>m)$", r"$\bar q-<>-\log\bar q$ with")
    region("symbols and constants in definitions, formulas and proofs", r"\label{prop:shape}", "By (a) and (b), a step of", 13)   # 0,1 | 1 | 0 | 1 | 1,1 | 1,1 | 0,1 | 1,1/2
    region("design of the simulation (scripts/run_sim_shape.py, notes/design_sim_shape.md)", r"\section{Simulation of shape smoothers}", r"\emph{The smoothing parameter.}", 22)
    region("numbering of the four conjectures", r"\emph{Outcome of the conjectures.}", r"\emph{Population means.}", 4)
    exempt("design of the simulation (scripts/run_sim_shape.py, notes/design_sim_shape.md)", r"\emph{Population means.} For $N=<>$ and Wishart")


def ges() -> None:
    """Section on the published geodesic smoother (GES-1) and the comparison of the two proxies."""
    import run_ges1 as ge
    GE = pd.read_pickle(ROOT / "results/ges1/ges1_losses.pkl")
    EX = pd.read_csv(ROOT / "results/ges1/explore_ges1.csv")
    FL = json.loads((ROOT / "results/ges1/ges1_flags.json").read_text())
    IDR = pd.read_csv(ROOT / "results/id1_intraday/id1_vs_daily_returns.csv").set_index("cell")
    K = "ABC"
    t10 = lambda d: hac_tstat(np.asarray(d)[np.isfinite(d)], 10)[2]  # noqa: E731
    gd = lambda k, ln, a="GES", b="EWMA": GE[k]["L"][a][ln] - GE[k]["L"][b][ln]  # noqa: E731
    dd = lambda x: Decimal(str(x))  # noqa: E731
    exempt("settings of the original code (data/raw/ges_code/covariance_experiment.py: WINDOW, REFIT, GRID)",
           "a window of <> days, re-estimation every <> days, smoothing parameters chosen on a grid of <> values")
    exempt("description of the data source", "ten Dow Jones stocks from <> to <>", "and six stocks from <> to <>")
    num("With a nominal $N/m=<>$ and $c(N,m)=<>$ the proxy is more precise", ge.N / 78, airm_scale(ge.N, 78))
    ratios = sorted([u["N"] / u["m"] for u in ID.values()] + [u["N"] / u["m"] for u in CF.values()] + [10 / 21, 12 / 21])
    cond("than in every other setting for which $m$ is known except the one-minute cell of the ten A-share portfolios ($N/m=<>$); for US-1 the sampling frequency is unknown", lambda r: (
        sum(x < ge.N / 78 for x in ratios) == 1 and ID["P10@1"]["N"] / ID["P10@1"]["m"] == ratios[0] and once(ratios[0], 3) == dd(r)), f"smallest N/m elsewhere: {ratios[:3]}")
    n_corr = [int(np.isfinite(ge.qlike_corrected(GE[k]["L"]["GES"])).sum()) for k in K]
    cond("<> target days in A and B, <> in C; HAC with <> lags. The level correction multiplies each forecast by the mean of $\\tr(H^{-1}P)/N$ over the previous <> target days; "
         "that row uses the <> and <> days for which the correction exists",
         lambda a, c_, lags, w, na, nc: (a, a, c_) == tuple(len(GE[k]["dates"]) for k in K) and lags == ge.HAC and w == ge.KAPPA_WIN and [na, na, nc] == n_corr)
    cond("The level correction multiplies each forecast", lambda: all(np.allclose(
        ge.qlike_corrected(GE[k]["L"]["GES"])[150], GE[k]["L"]["GES"]["ld"][150] + np.log(ge.kappa(GE[k]["L"]["GES"]["q"])[150]) + GE[k]["L"]["GES"]["q"][150] / ge.kappa(GE[k]["L"]["GES"]["q"])[150]) for k in K),
         "QLIKE of kappa*H = ld + log kappa + q/kappa")
    rng("Its level is lower by $<>$ to $<>$ in $\\log\\det H/N$", [-np.mean(gd(k, "ld")) for k in K])
    logc = -np.log(airm_scale(ge.N, 78))
    cond("about three times what $c(N,m)$ implies", lambda: all(2.5 <= -np.mean(gd(k, "ld")) / logc <= 3.5 for k in K), f"ratios {[round(-np.mean(gd(k, 'ld')) / logc, 2) for k in K]}")
    num(r"the correction removes <>\%, <>\% and <>\% of it", *[100 * FL["G3"]["share"][k] for k in K])
    cond("No geometric method of the authors' code beats the best Euclidean one under QLIKE, which is their EWMA in all three settings", lambda: all(
        FL["G4"][k]["best"] == "EWMA" and not FL["G4"][k]["overturned_by"] for k in K))
    num("has the predicted signs and misses the threshold in the primary setting ($t=<>$)", t10(gd("A", "frob")))
    cond("has the predicted signs and misses the threshold", lambda: all(np.mean(gd(k, "frob")) < 0 and t10(gd(k, "frob2")) > -3 for k in K) and -3 < t10(gd("A", "frob")) <= -2)
    pr = EX[(EX.row == "pair") & (EX.a == "GES") & (EX.b == "EWMA")].set_index("setting")
    me = EX[EX.row == "method"].set_index(["setting", "a"])
    info = EX[EX.row == "method"].groupby("setting").first()
    rng("in all three settings, with $t$-statistics between $<>$ and $<>$ (last row of the table", pr["t_rr"], -1)
    rng("without the one per cent of days with the largest squared returns ($t$ between $<>$ and $<>$)", info["t_rr_ges_ewma_trim1pct"], -1)
    cond("is the same in both halves of every sample, though weak in the second half of A and B ($t=<>$ in both)", lambda t: (
        (info[["t_rr_ges_ewma_first_half", "t_rr_ges_ewma_second_half"]] < 0).all().all() and all(once(info.loc[k, "t_rr_ges_ewma_second_half"], 1) == dd(t) for k in "AB")))
    rng("against the daily return is $<>$ to $<>$ times the one against the realized covariance matrix", info["scale_ratio_ewma"])
    sc = lambda m, col: [me.loc[(k, m), col] for k in K]  # noqa: E731
    cond("$<>$--$<>$ against $<>$--$<>$ for EWMA, and $<>$--$<>$ against $<>$--$<>$ for GES", lambda *x: all(
        (once(min(v), 2), once(max(v), 2)) == (dd(a), dd(b)) for (a, b), v in zip(zip(x[::2], x[1::2]), (sc("EWMA", "scale_rr"), sc("EWMA", "scale_rc"), sc("GES", "scale_rr"), sc("GES", "scale_rc")))))
    cond("differences no larger than $<>$", lambda b: pr["d_rr_at_best_scale"].abs().max() <= b and tight(pr["d_rr_at_best_scale"].abs().max(), b, 4))
    num("and leaving their correlations as they are, gives a ratio of the rescalings of the EWMA forecast of $<>$, $<>$ and $<>$; the remaining factor, $<>$, $<>$ and $<>$, comes mainly",
        *[info.loc[k, "scale_ratio_variances_only"] for k in K], *[info.loc[k, "scale_ratio_rest"] for k in K])
    cond("the remaining factor", lambda: all(abs(info.loc[k, "scale_ratio_variances_only"] * info.loc[k, "scale_ratio_rest"] - info.loc[k, "scale_ratio_ewma"]) < 1e-6 for k in K))
    XC = pd.read_csv(ROOT / "results/ges1/explore_ges1_correlation.csv").set_index("setting")
    cond("in the mean realized covariance matrix is $<>$--$<>$, against $<>$--$<>$ in the second moment of the daily returns", lambda a, b, c_, d: (
        (once(XC.corr_of_average_rc.min(), 2), once(XC.corr_of_average_rc.max(), 2)) == (dd(a), dd(b))
        and (once(XC.corr_daily_returns.min(), 2), once(XC.corr_daily_returns.max(), 2)) == (dd(c_), dd(d))))
    cond("accounts for at least four fifths of that factor on the log scale", lambda: XC.share_of_rest.min() >= 0.8 and np.allclose(XC.ratio_total, [info.loc[k, "scale_ratio_ewma"] for k in XC.index]))
    sig = IDR[IDR.t_rr_gesAI >= 3]
    cond("remains significantly worse than EWMA in <> of the <> cells, with $t$ between $<>$ and $<>$", lambda k, n, lo, hi: (
        (k, n) == (len(sig), len(IDR)) and (once(sig.t_rr_gesAI.min(), 1), once(sig.t_rr_gesAI.max(), 1)) == (dd(lo), dd(hi)) and (IDR.d_rr_gesAI > 0).all()))
    out = IDR[IDR.t_rr_gesAI < 3]
    cond("The exception is the one-minute cell of the thirty stocks ($t=<>$); Log-Euclidean smoothing is significantly worse in twelve cells. In the exceptional cell the ratio of the two rescalings is $<>$, as in the data of this section; in the other cells it lies between $<>$ and $<>$",
         lambda t, r, lo, hi: list(out.index) == ["K30@1"] and once(out.t_rr_gesAI.iloc[0], 1) == dd(t) and once(out.scale_ratio_ewma.iloc[0], 2) == dd(r)
         and (once(sig.scale_ratio_ewma.min(), 2), once(sig.scale_ratio_ewma.max(), 2)) == (dd(lo), dd(hi)) and info["scale_ratio_ewma"].min() <= r <= info["scale_ratio_ewma"].max() + 0.01)
    hq = [t10(gd(k, "qlike", "HAR-DRD, lognormal", "HAR-DRD")) for k in K]
    ha = [t10(gd(k, "airm2", "HAR-DRD, lognormal", "HAR-DRD")) for k in K]
    rng("lowers its QLIKE in all three settings ($t$ between $<>$ and $<>$)", hq, -1)
    rng("raises its AIRM loss ($t$ between $<>$ and $<>$)", ha)
    cond("Log-Euclidean smoothing is significantly worse in twelve cells",
         lambda: len(sig) == 13 and len(IDR) == 14 and int(((IDR.t_rr_ewmaLE >= 3) & (IDR.d_rr_ewmaLE > 0)).sum()) == 12)
    cond("The authors' own likelihood of daily returns, however, favours the geodesic smoother ($t$ between $<>$ and $<>$)", lambda a, b: (
        (once(pr["t_rr"].max(), 1), once(pr["t_rr"].min(), 1)) == (dd(a), dd(b)) and
        all(pr.loc[k, "d_rr"] < 0 < pr.loc[k, "d_rc"] for k in K) and pr["t_rr"].abs().max() < 3))
    num("right signs, threshold missed in the primary setting ($t=<>$)", t10(gd("A", "frob")))
    rng("the geodesic smoother has the lower loss, with $t$ between $<>$ and $<>$. The note was written", pr["t_rr"], -1)
    rng(r"the published smoother has the lower QLIKE ($\lvert t\rvert$ between <> and <>)", pr["t_rr"].abs())
    rng(r"it had the lower QLIKE in all three settings ($\lvert t\rvert$ between <> and <>)", pr["t_rr"].abs())
    exempt("date of a registration or a run", r"\emph{GES-1 (<> Dec <>), authors' code on public data.}")
    exempt("citation years and the derivative point of Proposition 8", "Part (a) is the finite-step counterpart of the intrinsic bias of \\citet{smith2005}, since the derivative of $\\kappa_\\alpha$ at $\\alpha=<>$ equals $\\log c$",
           "our expansion of it for small $N/m$ gives the sum in (c), up to a term $-<>/(<>m)$ that is specific to real-valued data")


SECTIONS = (abstract_and_introduction, theory, design_and_data, daily_evidence, size, no_geometric_win, portfolios, intraday, networks, level_share, ges, shape, mechanisms, tests_and_protocol, implementation, remaining)


def uncovered() -> list[str]:
    out = []
    for m in re.finditer(r"(?<![\d.])\d[\d,]*(?:\.\d+)?", MASKED):
        if not DONE[m.start()]:
            out.append(f"{TEXT[max(0, m.start() - 60):m.start()]}[[{m.group(0)}]]{TEXT[m.end():m.end() + 40]}")
    return out


def main() -> int:
    for f in SECTIONS:
        f()
    left = uncovered()
    print(f"{COUNT['num']} numbers recomputed, {COUNT['cond']} statements tested, {COUNT['exempt']} numbers exempt, {len(left)} not covered")
    print("Exempt numbers, by reason:")
    for k, v in sorted(EXEMPT.items(), key=lambda x: -x[1]):
        print(f"  {v:4d}  {k}")
    print("Counts written as words are tested only where a check above contains them; the outcomes in the appendix are in the decision files.")
    print(f"{len(FAIL)} mismatches")
    for x in FAIL:
        print("  - " + x)
    for x in left:
        print("  - not covered: " + x)
    return int(bool(FAIL or left))


if __name__ == "__main__":
    raise SystemExit(main())
