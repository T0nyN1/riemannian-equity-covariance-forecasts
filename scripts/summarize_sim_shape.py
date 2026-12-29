"""Tables for simulation SIM-S from results/sim_shape/*.csv (written by run_sim_shape.py).

Usage: .venv/bin/python scripts/summarize_sim_shape.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "sim_shape"
KEYS = ["grid", "N", "m", "structure", "tails", "shape_dyn", "sig_e", "sig_f"]


def paired(df: pd.DataFrame, value: str, base: str) -> pd.DataFrame:
    """Per cell: mean over paths of value(method) - value(base), and its t-ratio across paths."""
    w = df.pivot_table(index=KEYS + ["rep"], columns="method", values=value)
    d = w.sub(w[base], axis=0).drop(columns=base)
    g = d.groupby(level=KEYS)
    mean, se = g.mean(), g.std(ddof=1) / np.sqrt(g.count())
    return mean, mean / se


def main() -> None:
    st = pd.read_csv(OUT / "sim_static.csv")
    out = ["# 模拟 SIM-S：自动生成的表", "", "设计：`notes/design_sim_shape.md`。", "", "## 静态：各均值相对真值的形状损失（N = 10，Wishart 代理）", ""]
    tab = st.pivot_table(index=["structure", "m", "N/m"], columns="mean", values="shape_loss")
    out += ["```\n" + tab.to_string(float_format=lambda v: f"{v:.5f}") + "\n```", "",
            "对数尺度（log det M − log det Σ）/N 与闭式 log c：", "",
            "```\n" + st.pivot_table(index=["structure", "m"], columns="mean", values="log_scale").join(
                st.groupby(["structure", "m"])["log_c"].first()).to_string(float_format=lambda v: f"{v:+.4f}") + "\n```", ""]
    df = pd.read_csv(OUT / "sim_dynamic_paths.csv").assign(sig_f=0.0)
    if (OUT / "sim_dynamic_paths_F.csv").exists():
        df = pd.concat([df, pd.read_csv(OUT / "sim_dynamic_paths_F.csv")], ignore_index=True)
    o = df[df.kind == "oracle"]
    best = o.groupby(KEYS + ["method", "alpha"])["shape"].mean().reset_index()
    best = best.loc[best.groupby(KEYS + ["method"])["shape"].idxmin(), KEYS + ["method", "alpha"]]
    ob = o.merge(best, on=KEYS + ["method", "alpha"])
    lvl = ob.pivot_table(index=KEYS, columns="method", values="shape")
    mean, t = paired(ob, "shape", "E")
    al = best.pivot_table(index=KEYS, columns="method", values="alpha")
    order = ["Det", "Tr", "AI", "LE", "BW"]
    f4 = lambda v: f"{v:+.4f}"  # noqa: E731
    out += ["## 动态，给定最优水平：形状损失（各方法取自己最好的平滑系数）", "", "算术形状 E 的形状损失，和其余形状减 E 的差（负数表示更好）；括号外是均值，下一张表是跨 8 条路径的 t 比值。", "",
            "```\n" + pd.concat([lvl[["E"]].rename(columns={"E": "E 的损失"}), mean[order]], axis=1).to_string(float_format=f4) + "\n```", "",
            "t 比值：", "", "```\n" + t[order].to_string(float_format=lambda v: f"{v:+.1f}") + "\n```", "",
            "最好的平滑系数：", "", "```\n" + al.to_string(float_format=lambda v: f"{v:.2f}") + "\n```", ""]
    c = df[df.kind == "calibrated"]
    for value, title in (("shape", "形状项"), ("level", "水平项")):
        mean, t = paired(c, value, "calE")
        cols = ["calDet", "calTr", "calAI", "calLE", "calBW"]
        base = c[c.method == "calE"].groupby(KEYS)[value].mean().rename("calE 的" + title)
        out += [f"## 动态，可行的校准平滑：{title}（减 calE）", "", "```\n" + pd.concat([base, mean[cols]], axis=1).to_string(float_format=f4) + "\n```", "",
                "t 比值：", "", "```\n" + t[cols].to_string(float_format=lambda v: f"{v:+.1f}") + "\n```", ""]
    tot = c.assign(total=c["level"] + c["shape"])
    mean, t = paired(tot, "total", "calE")
    out += ["## 动态，可行的校准平滑：对真值的 QLIKE 超额损失合计（减 calE）", "", "```\n" + mean[cols].to_string(float_format=f4) + "\n```", "",
            "t 比值：", "", "```\n" + t[cols].to_string(float_format=lambda v: f"{v:+.1f}") + "\n```", ""]
    r = df[df.kind == "raw"].groupby(KEYS + ["method"])[["level", "shape"]].mean().unstack("method")
    out += ["## 动态，未修正水平的平滑：对真值的 QLIKE 超额损失分成水平项和形状项", "", "```\n" + r.to_string(float_format=lambda v: f"{v:.4f}") + "\n```", ""]
    # machine-readable summaries (used by replication/check_text.py)
    w = ob.pivot_table(index=KEYS + ["rep"], columns="method", values="shape")
    rows = []
    for a_, b_ in [(x, "E") for x in order] + [("AI", "Det"), ("Det", "Tr"), ("BW", "LE"), ("Tr", "AI")]:
        d = (w[a_] - w[b_]).groupby(level=KEYS)
        for key, mu, sd, n in zip(d.mean().index, d.mean(), d.std(ddof=1), d.count()):
            rows.append({**dict(zip(KEYS, key)), "a": a_, "b": b_, "diff": mu, "t": mu / (sd / np.sqrt(n))})
    pd.DataFrame(rows).to_csv(OUT / "sim_oracle_summary.csv", index=False)
    lvl.reset_index().to_csv(OUT / "sim_oracle_levels.csv", index=False)
    rows = []
    for value in ("shape", "level", "total"):
        w2 = tot.pivot_table(index=KEYS + ["rep"], columns="method", values=value)
        for a_, b_ in [(x, "calE") for x in cols] + [("calAI", "calDet"), ("calDet", "calTr")]:
            d = (w2[a_] - w2[b_]).groupby(level=KEYS)
            for key, mu, sd, n in zip(d.mean().index, d.mean(), d.std(ddof=1), d.count()):
                rows.append({**dict(zip(KEYS, key)), "term": value, "a": a_, "b": b_, "diff": mu, "t": mu / (sd / np.sqrt(n))})
    pd.DataFrame(rows).to_csv(OUT / "sim_calibrated_summary.csv", index=False)
    df[df.kind == "raw"].groupby(KEYS + ["method"])[["level", "shape"]].mean().reset_index().to_csv(OUT / "sim_raw_summary.csv", index=False)
    best.to_csv(OUT / "sim_oracle_best_alpha.csv", index=False)
    if (OUT / "sim_dynamic_paths_ext.csv").exists():      # robustness run with 0.01 and 0.02 added to the grid (after the review)
        e = pd.read_csv(OUT / "sim_dynamic_paths_ext.csv")
        eb = e.groupby(KEYS + ["method", "alpha"])["shape"].mean().reset_index()
        eb = eb.loc[eb.groupby(KEYS + ["method"])["shape"].idxmin(), KEYS + ["method", "alpha"]]
        eb.to_csv(OUT / "sim_oracle_best_alpha_ext.csv", index=False)
        we = e.merge(eb, on=KEYS + ["method", "alpha"]).pivot_table(index=KEYS + ["rep"], columns="method", values="shape")
        rows = []
        for a_, b_ in [(x, "E") for x in order] + [("AI", "Det"), ("Det", "Tr"), ("BW", "LE"), ("Tr", "AI")]:
            d = (we[a_] - we[b_]).groupby(level=KEYS)
            for key, mu, sd, n in zip(d.mean().index, d.mean(), d.std(ddof=1), d.count()):
                rows.append({**dict(zip(KEYS, key)), "a": a_, "b": b_, "diff": mu, "t": mu / (sd / np.sqrt(n))})
        pd.DataFrame(rows).to_csv(OUT / "sim_oracle_summary_ext.csv", index=False)
    (OUT / "sim_tables.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
