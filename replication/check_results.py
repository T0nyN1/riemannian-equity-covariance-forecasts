"""Check the stored results against the registered decision code and against the numbers in the paper.

Part A. Copies src/, scripts/, notes/, results/ and paper/ to a temporary directory (no data/), runs every
        evaluation step there from the stored losses, and compares the regenerated files byte by byte.
Part B. Recomputes the numbers in the tables of paper/draft.tex from the stored losses and compares them
        with the printed values at the printed precision (rounded once, from the exact value). Row labels, empty
        cells and the hand-typed t-statistics behind Figure 2 are checked too. NOT_CHECKED lists the rest.
Part C. Confirms that nothing under results/ changed, and that the hashed registration notes are intact.

No forecast is re-estimated and no raw data are read: the temporary copy has no data directory, so a step
that needed raw data would fail. Nothing is written inside the project.

Usage: .venv/bin/python replication/check_results.py             # about a minute
       .venv/bin/python replication/check_results.py --simulate  # also reruns the seeded simulation G1, about five minutes
Exit code 0 if everything agrees, 1 otherwise.
"""
from __future__ import annotations

import hashlib
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
FAIL: list[str] = []
COUNT = {"A": 0, "B": 0, "C": 0}

# The evaluation half of run_cn3.main, with the stored units in place of the data pipeline.
CN3 = """
import pickle, sys
sys.path[:0] = ["scripts", "src"]
import run_cn3 as m
stored = pickle.loads((m.OUT / "cn3_units.pkl").read_bytes())
class U: codes = None
m.load_cn_panel = lambda *a, **k: None
m.build_universe = lambda *a, **k: U
m.load_sectors = lambda *a, **k: None
m.portfolio_returns = lambda U, kind, sec: kind
m.block_panel = lambda kind: kind
m.run = lambda kind: stored[{"ind": "S-ind", "liq": "S-liq"}[kind]]
m.main()
"""
# Test G ran on 17 November. Two repaired HAR models (harE_ew_sh, harE_sh) joined the shared model lists the day
# after, with the CN-1 registration, so the stored G forecasts do not contain them and run_g2.py --eval-only now
# stops with a KeyError. The evaluation is run here with the lists cut to the models that G computed.
G2 = """
import pickle, sys
sys.path[:0] = ["scripts", "src"]
import run_g2 as m
have = set(pickle.loads((m.OUT / "g2_forecasts.pkl").read_bytes())[10]["F"])
gone = [x for x in m.EUCLIDEAN + m.GEOMETRIC if x not in have]
assert set(gone) == {"harE_ew_sh", "harE_sh"}, gone
m.EUCLIDEAN = tuple(x for x in m.EUCLIDEAN if x in have)
assert all(a in have and b in have for a, b in m.TWINS), m.TWINS
sys.argv = ["run_g2.py", "--eval-only"]
m.main()
"""
STEPS = [
    ("G (data)", ["-c", G2], ["gate1/g2_decision.md"]),
    ("CN-1", ["scripts/run_cn1.py", "--eval-only"], ["cn1/cn1_decision.md"]),
    ("CN-2", ["scripts/run_cn1.py", "--holdout", "--eval-only"], ["cn2_holdout/cn2_decision.md"]),
    ("CF-1", ["scripts/run_cf1.py", "--eval-only"], ["cf1/cf1_decision.md", "cf1/cf1_pairs.csv", "cf1/cf1_summary.csv"]),
    ("CN-3", ["-c", CN3], ["cn3_caldet/cn3_decision.md"]),
    ("ID-1", ["scripts/run_id1.py", "--eval-only"], ["id1_intraday/id1_decision.md", "id1_intraday/id1_pairs.csv", "id1_intraday/id1_summary.csv"]),
    ("US-1", ["scripts/run_us1.py", "--eval-only"], ["us1/us1_decision.md"]),
    ("BPZ-1", ["scripts/run_bpz1.py", "--eval-only"], ["bpz1/bpz1_decision.md"]),
    ("GES-1", ["scripts/run_ges1.py", "--from-losses"], ["ges1/ges1_decision.md", "ges1/ges1_flags.json"]),
    ("squared Frobenius", ["scripts/frobenius_table.py"], ["frobenius/frobenius.csv"]),
    ("ID-1 without 2026-01-05", ["scripts/check_id1_drop_day.py"],
     ["cn_minute_check/id1_without_2026-01-05.csv", "cn_minute_check/id1_without_2026-01-05.json"]),
    ("figure data", ["scripts/make_paper_assets.py"], ["../paper/data/" + f for f in (
        "c_curves.csv", "c_table.tex", "dose.csv", "dose_daily.csv", "dose_intraday.csv", "dose_stocks.csv", "precision_K30.csv",
        "precision_P10.csv", "precision_P30.csv", "reversal.csv", "settings_daily.csv", "settings_intraday.csv")]),
]
SIM = ("G (simulation)", ["scripts/run_g1_sim.py"], ["gate1/g1_decision.md", "gate1/g1_static.csv", "gate1/g1_dynamic.parquet"])
HASHED = {"results/us1_prerun_hashes.txt": 3, "results/bpz1_prereg_hashes.txt": 3}      # file: number of hashes it must hold
# Column headings: swapping two of them would reverse the meaning of a table. The analyses behind the columns are fixed in tables().
HEADERS = {
    "tab:c": "N & m=21 & m=63 & m=78 & m=240 & m=390",
    "tab:tests": "Test & Data & Target periods & N & Targets & Proxy",
    "tab:reversal": "& & LE-EWMA - EWMA & AIRM smoothing - EWMA // Test & Sample & LE^2/N & QLIKE & AIRM^2/N & QLIKE",
    "tab:mechanism": "& LE-HAR: corrected - raw & c(N,m)\\cdot EWMA - EWMA // Test, primary sample & QLIKE & LE^2/N & AIRM^2/N & QLIKE",
    "tab:frob": "Test & Sample & LE-EWMA - EWMA & AIRM smoothing - EWMA",
    "tab:flip": "Assets & Loss & against 5-minute proxy & against 1-minute proxy",
    "tab:bpz": "& LE^2/N & QLIKE & \\log\\tr H & \\log\\det H/N",
    "tab:ges": "& A (primary) & B & C",
    "tab:share": "Sample & Method & Gap & After division & Removed",
    "tab:cal": "Test & Comparison & Primary & Confirmation & Outcome",
}
FIGURE2 = ("G: US 10 ind.", "G: US 12 ind.", "CN-1: sectors", "CN-1: liquidity", "CN-1: stocks", "CN-2: sectors", "CN-2: liquidity", "CN-2: stocks",
           "CF-1: 21-day", "CF-1: 63-day", "CF-1: post-2007", "ID-1: P30 5 min", "ID-1: P10 15 min", "ID-1: K30 5 min", "US-1: 50 stocks")
NOT_CHECKED = (
    "tab:tests: target periods of CN-1, CN-2, CF-1 and US-1, the words in the Data and Proxy columns, the settings named in note b",
    "tab:cal: the Outcome column (the verdicts are in the decision files), the years in the note",
    "stored results that no step above writes: gate1/g1_decision.md, g1_static.csv and g1_dynamic.parquet without --simulate; always the "
    "explore_* files, us1/us1_shape_posthoc.json, cn_minute_check/summary.json, precheck_bucci/, bpz1/alignment.json, "
    "bpz1/bpz1_decision_original.md, bpz1/SHA256SUMS.txt, the *_synthetic directories of US-1 and BPZ-1, run logs and the written reports (*_report.md). Only MANIFEST.sha256 shows a change in them",
    "tab:ges: the last row is compared with results/ges1/explore_ges1.csv, which scripts/explore_ges1.py computes from the forecasts and the raw daily returns",
    "captions and table notes, except the items printed above: see check_text.py",
    "the numbers in the abstract, the running text and the appendices: see check_text.py",
)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tree(d: Path) -> dict[str, str]:
    return {str(p.relative_to(d)): sha(p) for p in sorted(d.rglob("*")) if p.is_file() and p.name != ".DS_Store"}


def say(part: str, ok: bool, text: str) -> None:
    COUNT[part] += 1
    if not ok:
        FAIL.append(text)
    print(f"  {'ok      ' if ok else 'MISMATCH'}  {text}", flush=True)


# ---------------------------------------------------------------------------
# A. regenerate
# ---------------------------------------------------------------------------
def regenerate(tmp: Path) -> None:
    print("A. Registered decision code, run again on the stored losses")
    reduced = "loss" in pickle.loads((ROOT / "results/gate1/g2_forecasts.pkl").read_bytes())[10]
    for name, cmd, files in STEPS + ([SIM] if "--simulate" in sys.argv else []):
        if reduced and name == "G (data)":
            print("  skipped   G (data): the public copy has the losses of test G, not its forecasts (see README.md)")
            continue
        missing = [f for f in files if not (ROOT / "results" / f).exists()]
        if missing:
            say("A", False, f"{name}: not in the project: {', '.join(missing)}")
            continue
        for f in files:
            (tmp / "results" / f).unlink()      # a step that silently writes nothing must not pass
        r = subprocess.run([sys.executable, *cmd], cwd=tmp, capture_output=True, text=True)
        if r.returncode:
            say("A", False, f"{name}: stopped with an error: {r.stderr.strip().splitlines()[-1]}")
            continue
        for f in files:
            new, old = tmp / "results" / f, ROOT / "results" / f
            if not new.exists():
                say("A", False, f"{name}: {f} was not written")
                continue
            same, note = new.read_bytes() == old.read_bytes(), ""
            if not same and f.endswith(".parquet"):
                note = " (binary files differ)"
            elif not same:
                a, b = old.read_text().splitlines(), new.read_text().splitlines()
                note = f" ({sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))} of {len(a)} lines differ)"
            say("A", same, f"{name}: {f.replace('../', '')}{note}")


# ---------------------------------------------------------------------------
# B. tables of the paper
# ---------------------------------------------------------------------------
NUM = re.compile(r"[-+]?\d[\d,]*\.?\d*")


def tex_rows(tex: str, label: str) -> list[list[str]]:
    """Cells of the body of the table with this label, one list per row."""
    pos = tex.index(rf"\label{{{label}}}")
    tab = tex[pos:tex.index(r"\end{tabular}", pos)]
    body = tab[tab.index(r"\midrule") + 8:tab.index(r"\bottomrule")]
    return [[c.strip() for c in r.split("&")] for r in body.split(r"\\") if r.strip()]


def printed(cell: str) -> list[str]:
    cell = re.sub(r"\\tnote\{.*?\}|\\multicolumn\{.*?\}\{.*?\}", "", cell).replace("$", "").replace("{,}", "")
    return NUM.findall(cell)


def compare(where: str, cell: str, values: tuple) -> None:
    """Each value, rounded once to the printed number of decimals, must equal the printed number."""
    p = printed(cell)
    if len(p) != len(values):
        say("B", False, f"{where}: cannot read '{cell}'")
        return
    for s, v in zip(p, values):
        dec = len(s.split(".")[1]) if "." in s else 0
        ok = float(s.replace(",", "")) == float(f"{v:.{dec}f}")
        COUNT["B"] += 1
        if not ok:
            FAIL.append(f"{where}: printed {s}, recomputed {v:.6g}")
            print(f"  MISMATCH  {where}: printed {s}, recomputed {v:.6g}")


def literal(where: str, cell: str, want: str) -> None:
    """Text cells: labels, dashes, "not part of the test". TeX markup and spacing are ignored."""
    clean = lambda x: re.sub(r"\\tnote\{.*?\}|\\multicolumn\{.*?\}\{.*?\}|\\cmidrule\(lr\)\{.*?\}|\\quad|[${}\\\s]", "", x)  # noqa: E731
    COUNT["B"] += 1
    if clean(cell) != clean(want):
        FAIL.append(f"{where}: printed '{cell}', expected '{want}'")
        print(f"  MISMATCH  {FAIL[-1]}")


def table(tex: str, label: str, names: list[str], want: list[list[tuple | str]]) -> None:
    """names: the text columns of each row, joined by '|'. want: per row and cell, a tuple of values or a literal string."""
    rows, before = tex_rows(tex, label), (COUNT["B"], len(FAIL))
    if not len(rows) == len(want) == len(names):
        say("B", False, f"{label}: {len(rows)} printed rows, {len(want)} recomputed, {len(names)} names")
        return
    for i, (cells, vals, name) in enumerate(zip(rows, want, names), 1):
        k = len(cells) - len(vals)
        literal(f"{label} row {i} label", "|".join(cells[:k]), name)
        for j, v in enumerate(vals):
            where = f"{label} row {i} column {k + j + 1}"
            if isinstance(v, str):
                literal(where, cells[k + j], v)
            elif v is not None:                       # None: text that is listed in NOT_CHECKED
                compare(where, cells[k + j], v)
    n, bad = COUNT["B"] - before[0], len(FAIL) - before[1]
    print(f"  {'ok      ' if not bad else 'MISMATCH'}  {label}: {n - bad} of {n} entries agree")


def headers(tex: str) -> None:
    before = COUNT["B"], len(FAIL)
    literal("labels of the tables in the paper", " ".join(sorted(re.findall(r"\\label\{(tab:[^}]+)\}", tex))), " ".join(sorted(HEADERS)))
    for label, want in HEADERS.items():
        if (pos := tex.find(rf"\label{{{label}}}")) < 0:
            say("B", False, f"{label}: not in the paper")
            continue
        head = tex[tex.index(r"\toprule", pos) + 8:tex.index(r"\midrule", pos)]
        literal(f"{label} column headings", head, want.replace("//", ""))
    n, bad = COUNT["B"] - before[0], len(FAIL) - before[1]
    print(f"  {'ok      ' if not bad else 'MISMATCH'}  column headings and list of tables: {n - bad} of {n} agree")


def tables(tmp: Path) -> None:
    print("B. Numbers in the tables of paper/draft.tex")
    sys.path[:0] = [str(tmp / "src"), str(tmp / "scripts")]
    argv, sys.argv = sys.argv, sys.argv[:1]
    import numpy as np
    import run_bpz1 as bz
    import run_cf1 as cf
    import run_cn1 as cn
    import run_cn3 as c3
    import run_id1 as d1
    import run_us1 as us
    from rce.reduced import g2_loss, swap_loss
    from rce.stats import hac_tstat
    from rce.theory import airm_scale
    sys.argv = argv

    tex = (ROOT / "paper/draft.tex").read_text()
    headers(tex)
    load = lambda f: pickle.loads((ROOT / "results" / f).read_bytes())  # noqa: E731
    G, CF, ID, US = load("gate1/g2_forecasts.pkl"), load("cf1/cf1_units.pkl"), load("id1_intraday/id1_units.pkl"), load("us1/us1_losses.pkl")
    CN = {"CN-1": load("cn1/cn1_units.pkl"), "CN-2": load("cn2_holdout/cn2_units.pkl")}
    C3, BZ = load("cn3_caldet/cn3_units.pkl"), load("bpz1/bpz1_losses.pkl")
    CF = {k: u for k, u in CF.items() if "dropped" not in u}
    fam = {f: [k for k in CF if CF[k]["fam"] == f] for f in ("F21", "F63")}

    # one function per sample: (loss, model a, model b) -> (mean, t) and the per-period differences
    cache: dict = {}

    def g_diff(n):
        def f(ln, a, b):
            for m in (a, b):
                if (n, ln, m) not in cache:
                    x = g2_loss(G[n], ln, m)
                    cache[n, ln, m] = x / (n if ln in ("le2", "airm2") else 1)
            return cache[n, ln, a] - cache[n, ln, b], cache[n, ln, b], 6
        return f

    def cn_diff(test, s):
        def f(ln, a, b):
            u, k = CN[test][s]["units"], (10 if ln in ("le2", "airm2") else 1)
            return cn.diff(u, "L", ln, a, b).to_numpy() / k, cn.series(u, lambda x: x["L"][ln][b]).to_numpy() / k, 6
        return f

    def cf_diff(cfgs, which, lags):
        def f(ln, a, b):
            return cf.pool(CF, cfgs, cf.d_loss(ln, a, b), which).to_numpy(), cf.pool(CF, cfgs, lambda u: cf.lv(u, "L", ln, b), which).to_numpy(), lags
        return f

    def id_diff(cell):
        return lambda ln, a, b: (d1.d_loss(ln, a, b)(ID[cell]), d1.lv(ID[cell], ln, b), 10)

    def us_diff(ln, a, b):
        return us.loss(US, ln, a) - us.loss(US, ln, b), us.loss(US, ln, b), 10

    def mt(sample, ln, a, b):
        d, _, lags = sample(ln, a, b)
        m, _, t = hac_tstat(d, lags)
        return m, t

    S = {"G10": g_diff(10), "G12": g_diff(12),
         **{f"{t}/{s}": cn_diff(t, s) for t in CN for s in ("S-ind", "S-liq", "S-stk")},
         "F21": cf_diff(fam["F21"], "fresh", 6), "F63": cf_diff(fam["F63"], "fresh", 4), "post": cf_diff(["U10", "U12"], "post", 6),
         "P30@5": id_diff("P30@5"), "P10@15": id_diff("P10@15"), "K30@5": id_diff("K30@5"), "US1": us_diff}

    table(tex, "tab:c", ["5", "10", "30", "50"],
          [[(airm_scale(n, m),) if m > n else "--" for m in (21, 63, 78, 240, 390)] for n in (5, 10, 30, 50)])

    # design table: names, N, numbers of targets, numbers of settings, returns per period, dates that are stored
    n_of = lambda s, k: len(S[s]("qlike", "ewmaE", k)[0])  # noqa: E731
    span = lambda x: (min(x), max(x))  # noqa: E731
    rows, start = tex_rows(tex, "tab:tests"), (COUNT["B"], len(FAIL))
    if [r[0] for r in rows] != ["G", "CN-1", "CN-2", "CF-1", "ID-1", "US-1"]:
        say("B", False, "tab:tests: unexpected rows")
        return
    for t in CN:
        for x in CN[t].values():
            assert all(len(u["blocks"]) for u in x["units"])
    num = lambda c: c.replace("--", " ")  # noqa: E731
    cf_n, id_n, id_m = [u["N"] for u in CF.values()], {u["N"] for u in ID.values()}, [u["m"] for u in ID.values()]
    N_col = [tuple(G), (cn.N,), (cn.N,), span(cf_n), tuple(sorted(id_n)), (US["N"],)]
    targets = [(n_of("G10", "ewmaLE"),), (n_of("CN-1/S-ind", "ewmaLE"),), (n_of("CN-2/S-ind", "ewmaLE"),),
               (n_of("F21", "ewmaLE"), n_of("F63", "ewmaLE")), (n_of("P30@5", "ewmaLE"),), (n_of("US1", "ewmaLE"),)]
    for r, nn, v in zip(rows, N_col, targets):
        compare(f"tab:tests {r[0]} N", num(r[3]), nn)
        compare(f"tab:tests {r[0]} targets", r[4], v)
    compare("tab:tests G data", rows[0][1], tuple(G))
    compare("tab:tests CN-1 settings", rows[1][1], (len(CN["CN-1"]),))
    compare("tab:tests CN-2 settings", rows[2][1], (len(CN["CN-2"]),))
    compare("tab:tests CF-1 files", rows[3][1], (len(CF),))
    compare("tab:tests ID-1 cells", rows[4][1], (len(ID),))
    compare("tab:tests US-1 stocks", rows[5][1], (US["N"],))
    compare("tab:tests US-1 days", rows[5][2].split("days")[0], (n_of("US1", "ewmaLE"),))
    literal("tab:tests G periods", rows[0][2], f"{G[10]['months'][0]} to {G[10]['months'][-1]}")
    literal("tab:tests ID-1 periods", rows[4][2], "{:%Y-%m} to {:%Y-%m}".format(ID["P30@5"]["dates"][0], ID["P30@5"]["dates"][-1]))
    compare("tab:tests CN-1 proxy", rows[1][5], (cn.M_DAYS,))
    compare("tab:tests CN-2 proxy", rows[2][5], (cn.M_DAYS,))
    compare("tab:tests CF-1 proxy", rows[3][5], tuple(sorted({u["m"] for u in CF.values()})))
    compare("tab:tests ID-1 proxy", num(rows[4][5]), span(id_m))
    compare("tab:tests note a, stock groups", re.search(r"\\item\[a\] (\d+) for the stock groups", tex).group(1), (n_of("CN-1/S-stk", "ewmaLE"),))
    for f, m in (("F21", 21), ("F63", 63)):
        x = re.search(rf"(\d+) blocks\s+of\s+{m} days \(\$N=([\d,]+)\$\)", tex)
        compare(f"tab:tests note b, {m}-day blocks", x.group(1), (n_of(f, "ewmaLE"),))
        literal(f"tab:tests note b, N for {m} days", x.group(2), ",".join(str(CF[k]["N"]) for k in fam[f]))
    n, bad = COUNT["B"] - start[0], len(FAIL) - start[1]
    print(f"  {'ok      ' if not bad else 'MISMATCH'}  tab:tests: {n - bad} of {n} entries agree (partial, see the list at the end)")

    order = ["G10", "G12", *[f"{t}/{s}" for t in ("CN-1", "CN-2") for s in ("S-ind", "S-liq", "S-stk")], "F21", "F63", "post", "P30@5", "P10@15", "K30@5", "US1"]
    names = ["G|US 10 industries", "|US 12 industries", "CN-1|sectors", "|volume groups", "|stock groups", "CN-2|sectors", "|volume groups",
             "|stock groups", "CF-1|21-day blocks", "|63-day blocks", "|US 10, 12 after 2006", "ID-1|P30, 5 minutes", "|P10, 15 minutes",
             "|K30, 5 minutes", "US-1|50 US stocks"]
    table(tex, "tab:reversal", names, [[mt(S[s], ln, g, "ewmaE") for g, own in (("ewmaLE", "le2"), ("gesAI", "airm2")) for ln in (own, "qlike")] for s in order])

    # Figure 2: its t-statistics are typed into make_paper_assets.py by hand
    start = COUNT["B"], len(FAIL)
    fig = [r.rsplit(",", 2) for r in (ROOT / "paper/data/reversal.csv").read_text().splitlines()[1:]]
    if len(fig) != len(order):
        say("B", False, f"reversal.csv: {len(fig)} rows, {len(order)} samples")
    for name, s, (lab, own, ql) in zip(FIGURE2, order, fig):
        literal(f"reversal.csv row {s}", lab.split(",", 1)[1], name)
        compare(f"reversal.csv {lab.split(',', 1)[1]} LE", own, (mt(S[s], "le2", "ewmaLE", "ewmaE")[1],))
        compare(f"reversal.csv {lab.split(',', 1)[1]} QLIKE", ql, (mt(S[s], "qlike", "ewmaLE", "ewmaE")[1],))
    n, bad = COUNT["B"] - start[0], len(FAIL) - start[1]
    print(f"  {'ok      ' if not bad else 'MISMATCH'}  paper/data/reversal.csv (Figure 2): {n - bad} of {n} labels and t-statistics agree")

    har = lambda s: [mt(S[s], "qlike", "harLog_bc", "harLog"), mt(S[s], "le2", "harLog_bc", "harLog")]  # noqa: E731
    sc = lambda s: [mt(S[s], "airm2", "ewmaE_c", "ewmaE"), mt(S[s], "qlike", "ewmaE_c", "ewmaE")]  # noqa: E731
    mech = [har("G10") + ["not part of the test"], har("CN-1/S-ind") + sc("CN-1/S-ind"), har("CN-2/S-ind") + sc("CN-2/S-ind"), har("F21") + sc("F21"),
            har("P30@5") + sc("P30@5"), har("US1") + ["c(N,m) unknown"]]
    table(tex, "tab:mechanism", ["G, US 10 industries", "CN-1, sectors", "CN-2, sectors", "CF-1, 21-day blocks", "ID-1, P30, 5 minutes",
                                 "US-1, 50 US stocks"], mech)

    def rel(s, g):
        d, base, lags = S[s]("frob2", g, "ewmaE")
        m, _, t = hac_tstat(d, lags)
        return 100 * m / base.mean(), t
    table(tex, "tab:frob", names, [[rel(s, "ewmaLE"), rel(s, "gesAI")] for s in order])

    flip = []
    for a in ("P30", "K30"):
        u5, u1 = ID[f"{a}@5"], ID[f"{a}@1"]
        for ln in ("le2", "qlike"):
            row = []
            for other in (u5, u1):
                d = swap_loss(u5, other, ln, "ewmaLE") - swap_loss(u5, other, ln, "ewmaE")
                m, _, t = hac_tstat(d / (u5["N"] if ln == "le2" else 1), 10)
                row.append((m, t))
            flip.append(row)
    table(tex, "tab:flip", ["P30|LE^2/N", "|QLIKE", "K30|LE^2/N", "|QLIKE"], flip)

    L = BZ["L"]
    keys = ("le2", "qlike", "ltr", "ld")
    row = lambda ps: [bz.tst(bz.pooled(L, ps, bz.get(k))) for k in keys]  # noqa: E731
    one = [row((p,)) for p in bz.MAIN]
    one[0][2:] = [(one[0][2][0],), (one[0][3][0],)]      # one lag: the table prints the difference without a t
    table(tex, "tab:bpz", ["Four pairs, average", "1 lag", "3 lags", "5 lags", "10 lags", "HAR structure, two pairs"],
          [row(bz.MAIN), *one, row(bz.SECOND)])
    pos = tex.index(r"\label{tab:bpz}")
    x = re.search(r"\\item ([\d,]+) days, \$N=(\d+)\$", tex[pos:])
    compare("tab:bpz note, days and N", f"{x.group(1)} {x.group(2)}", BZ["Y"].shape[:2])
    big = max(abs(v[0]) for v in one[0][2:])
    x = re.search(r"of the order of \$10\^\{(-?\d+)\}\$", tex[pos:])
    say("B", bool(x) and abs(np.log10(big) - int(x.group(1))) < 1, f"tab:bpz note a: one-lag level differences are at most {big:.1e}, printed: of the order of 1e{x.group(1) if x else '?'}")

    # GES-1: stored losses of the authors' forecasts; the last row comes from the stored diagnostics (it needs the daily returns)
    import pandas as pd
    import run_ges1 as ge
    GE, EX = pd.read_pickle(ROOT / "results/ges1/ges1_losses.pkl"), pd.read_csv(ROOT / "results/ges1/explore_ges1.csv")
    gd = lambda k, ln: GE[k]["L"]["GES"][ln] - GE[k]["L"]["EWMA"][ln]  # noqa: E731
    gt = lambda d: hac_tstat(np.asarray(d)[np.isfinite(d)], 10)[::2]  # noqa: E731
    corr = lambda k: ge.qlike_corrected(GE[k]["L"]["GES"]) - ge.qlike_corrected(GE[k]["L"]["EWMA"])  # noqa: E731
    pr = EX[(EX.row == "pair") & (EX.a == "GES") & (EX.b == "EWMA")].set_index("setting")
    table(tex, "tab:ges", ["AIRM^2/N", "QLIKE", "\\log\\det H/N", "QLIKE after level correction", "Frobenius, unsquared", "Frobenius, squared", "QLIKE against the daily return"],
          [[gt(gd(k, ln)) for k in "ABC"] for ln in ("airm2", "qlike", "ld")] + [[gt(corr(k)) for k in "ABC"]]
          + [[gt(gd(k, ln)) for k in "ABC"] for ln in ("frob", "frob2")] + [[(pr.loc[k, "d_rr"], pr.loc[k, "t_rr"]) for k in "ABC"]])
    pos = tex.index(r"\label{tab:ges}")
    x = re.search(r"(\d+) target days in A and B, (\d+) in C", tex[pos:])
    compare("tab:ges note, target days", f"{x.group(1)} {x.group(1)} {x.group(2)}", tuple(len(GE[k]["dates"]) for k in "ABC"))

    share = []
    for s in ("F21", "F63", "P30@5", "P10@15", "K30@5"):
        for g in ("gesAI", "ewmaLE"):
            before, after = mt(S[s], "qlike", g, "ewmaE")[0], mt(S[s], "qlike", g + "_c", "ewmaE")[0]
            share.append([(before,), (after,), (100 * (1 - after / before),)])
    table(tex, "tab:share", [x for a in ("CF-1, 21-day blocks", "CF-1, 63-day blocks", "ID-1, P30, 5 minutes", "ID-1, P10, 15 minutes",
                                         "ID-1, K30, 5 minutes") for x in (a + "|AIRM smoothing", "|LE-EWMA")], share)

    q = lambda s, a, b: mt(S[s], "qlike", a, b)  # noqa: E731
    S["P10@5"] = id_diff("P10@5")
    cal = [[q("F21", a, b), q("F63", a, b), None] for a, b in (("calAI", "ewmaE"), ("calE", "ewmaE"), ("calAI", "calE"))]
    cal += [[c3.tq(C3["S-ind"], "calDet", b), c3.tq(C3["S-liq"], "calDet", b), None] for b in ("ewmaE", "calE", "calAI")]
    cal += [[q("P10@5", "calDet", b), q("P30@5", "calDet", b), None] for b in ("ewmaE", "calE", "calAI")]
    cal += [[q("US1", "calDet", "ewmaE"), "---", None], [q("US1", "calAI", "calE"), "---", None]]
    det = ["calDet - EWMA", "calDet - calE", "calDet - calAI"]
    table(tex, "tab:cal", ["CF-1|calAI - EWMA", "|calE - EWMA", "|calAI - calE", *[t + d for t, d in zip(("CN-3|", "|", "|"), det)],
                           *[t + d for t, d in zip(("ID-1|", "|", "|"), det)], "US-1|calDet - EWMA", "|calAI - calE"], cal)
    d, _, lags = S["F21"]("qlike", "calAI", "calE")
    m, se, _ = hac_tstat(d, lags)
    before = len(FAIL)
    compare("tab:cal note a, 90% interval", re.search(r"interval is\s+\$\[(.*?)\]\$", tex).group(1).replace(",", " "), (m - 1.645 * se, m + 1.645 * se))
    compare("tab:cal note, CN-3 blocks", re.search(r"2002 to 2026 \((\d+) blocks\)", tex).group(1), (len(C3["S-ind"]["end"]),))
    compare("tab:cal note a, margin", re.search(r"equivalence margin of \$\\pm([\d.]+)\$", tex).group(1), (cf.DELTA,))
    print(f"  {'ok      ' if len(FAIL) == before else 'MISMATCH'}  tab:cal notes: interval, margin and number of blocks")


# ---------------------------------------------------------------------------
def main() -> int:
    before = tree(ROOT / "results")
    with tempfile.TemporaryDirectory(prefix="rce_check_") as t:
        tmp = Path(t).resolve()
        skip = shutil.ignore_patterns("__pycache__", ".DS_Store")
        for d in ("src", "scripts", "notes", "results", "paper"):
            shutil.copytree(ROOT / d, tmp / d, ignore=skip)
        regenerate(tmp)
        tables(tmp)
    print("C. Integrity")
    say("C", tree(ROOT / "results") == before, f"results/: {len(before)} files unchanged by this check")
    for f, n in HASHED.items():
        lines = [x.split(maxsplit=1) for x in (ROOT / f).read_text().splitlines() if x.strip()]
        say("C", len(lines) == n, f"{Path(f).name} holds {n} hashes")
        for h, name in lines:
            m = re.search(r"sha256 of the original: ([0-9a-f]{64})", (ROOT / name).read_text())
            if m:
                say("C", m.group(1) == h, f"{name} is a redacted copy; the original it names has the hash stored before the run ({Path(f).name})")
            else:
                say("C", sha(ROOT / name) == h, f"{name} matches the hash stored before the run ({Path(f).name})")
    print("Not checked by this program:")
    for x in NOT_CHECKED:
        print("  - " + x)
    print(f"\n{COUNT['A']} regenerated files, {COUNT['B']} table entries, {COUNT['C']} integrity checks; {len(FAIL)} mismatches")
    for f in FAIL:
        print("  - " + f)
    return int(bool(FAIL))


if __name__ == "__main__":
    raise SystemExit(main())
