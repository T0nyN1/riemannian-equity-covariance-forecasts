"""After GES-1: the same forecasts scored against the outer product of the daily open-to-close return (the proxy of the
authors' Gaussian NLL) instead of the realised covariance matrix. Part 1 (GES-1 data) elaborates the authors' own NLL
table, which the registration lists as report-only; the decomposition into level and rest is post hoc. Part 2 repeats
the comparison on the stored forecasts of ID-1 (post hoc, not pre-specified).

QLIKE against r r' is (log det H + r' H^-1 r) / N = 2 NLL / N - log(2 pi); differences equal 2/N times NLL differences.
Writes results/ges1/explore_ges1.csv, results/ges1/explore_ges1.md and results/id1_intraday/id1_vs_daily_returns.csv.

Usage: .venv/bin/python scripts/explore_ges1.py
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import run_ges1 as g  # noqa: E402
from rce.cn_intraday import MINUTES, load_intraday  # noqa: E402
from rce.stats import hac_tstat  # noqa: E402

PAIRS = (("GES", "EWMA"), ("GES", "HAR-DRD"), ("EWMA", "HAR-DRD"))


def parts(F: np.ndarray, P: np.ndarray, r: np.ndarray) -> dict:
    n = P.shape[1]
    ld = np.array([np.linalg.slogdet(H)[1] / n for H in F])
    return {"ld": ld, "q_rr": np.array([x @ np.linalg.solve(H, x) / n for H, x in zip(F, r)]),
            "q_rc": np.array([np.trace(np.linalg.solve(H, X)) / n for H, X in zip(F, P)])}


def t10(d: np.ndarray) -> tuple[float, float]:
    m, _, t = hac_tstat(d, 10)
    return float(m), float(t)


def ges1() -> tuple[pd.DataFrame, list[str]]:
    D, ns = g.real_settings(), g.authors_namespace()
    W = ns["WINDOW"]
    rows, text = [], []
    for k, d in D.items():
        z = np.load(g.OUT / k / "forecasts.npz")
        methods, F, P = [str(x) for x in z["methods"]], z["forecast"], z["observed"]
        T = len(P)
        dem = np.stack([d["r"][W + i] - d["r"][i:W + i].mean(axis=0) for i in range(T)])       # the authors' demeaning
        nll = pd.read_csv(g.OUT / k / "forecast_scores.csv").pivot(index="date", columns="method", values="NLL")
        v = {m: parts(F[:, i], P, dem) for i, m in enumerate(methods)}
        check = max(abs(np.mean(2 * nll[m].to_numpy() / g.N - np.log(2 * np.pi) - (v[m]["ld"] + v[m]["q_rr"]))) for m in methods)
        corr_rc = np.mean([X / np.sqrt(np.outer(np.diag(X), np.diag(X))) for X in P], axis=0)
        # how the two proxies differ, measured on the EWMA forecasts: ratio of the QLIKE-optimal scalars, and its split into
        # a part due to the variances (realised covariance rescaled to the variances of the daily returns) and the rest
        i_e = methods.index("EWMA")
        vr = np.mean(dem ** 2, 0) / np.mean(np.diagonal(P, axis1=1, axis2=2), 0)
        Dm = np.sqrt(np.outer(vr, vr))
        q_var = np.mean([np.trace(np.linalg.solve(F[t, i_e], P[t] * Dm)) / g.N for t in range(T)])
        big = np.sum(dem ** 2, axis=1) < np.sort(np.sum(dem ** 2, axis=1))[-max(1, int(round(0.01 * T)))]
        d_ge = (v["GES"]["ld"] + v["GES"]["q_rr"]) - (v["EWMA"]["ld"] + v["EWMA"]["q_rr"])
        h = T // 2
        ew = np.ones(g.N) / g.N
        extra = {"trace_ratio": float(np.mean(np.sum(dem ** 2, 1)) / np.mean([np.trace(X) for X in P])),
                 "scale_ratio_ewma": float(v["EWMA"]["q_rr"].mean() / v["EWMA"]["q_rc"].mean()), "scale_ratio_variances_only": float(q_var / v["EWMA"]["q_rc"].mean()),
                 "equal_weight_var_ratio": float(np.mean((dem @ ew) ** 2) / np.mean([ew @ X @ ew for X in P])),
                 "t_rr_ges_ewma_trim1pct": t10(d_ge[big])[1], "t_rr_ges_ewma_first_half": t10(d_ge[:h])[1], "t_rr_ges_ewma_second_half": t10(d_ge[h:])[1],
                 "z_nll_authors_5lags": float(hac_tstat((nll["GES"] - nll["EWMA"]).to_numpy(), 5)[2])}
        extra["scale_ratio_rest"] = extra["scale_ratio_ewma"] / extra["scale_ratio_variances_only"]
        info = {"setting": k, **extra, "var_ratio_min": float((np.mean(dem ** 2, 0) / np.mean(np.diagonal(P, axis1=1, axis2=2), 0)).min()),
                "var_ratio_max": float((np.mean(dem ** 2, 0) / np.mean(np.diagonal(P, axis1=1, axis2=2), 0)).max()),
                "mean_realised_corr": float((corr_rc.sum() - g.N) / (g.N * (g.N - 1))), "corr_daily_returns": float((np.corrcoef(dem.T).sum() - g.N) / (g.N * (g.N - 1))),
                "nll_identity_max_error": float(check)}
        for m in methods:
            rows.append({**info, "row": "method", "a": m, "b": "", "scale_rr": v[m]["q_rr"].mean(), "scale_rc": v[m]["q_rc"].mean(),
                         "qlike_rr": float(np.mean(v[m]["ld"] + v[m]["q_rr"])), "qlike_rr_at_best_scale": float(v[m]["ld"].mean() + 1 + np.log(v[m]["q_rr"].mean())),
                         "qlike_rc": float(np.mean(v[m]["ld"] + v[m]["q_rc"]))})
        for a, b in PAIRS:
            d_rr, d_rc = (v[a]["ld"] + v[a]["q_rr"]) - (v[b]["ld"] + v[b]["q_rr"]), (v[a]["ld"] + v[a]["q_rc"]) - (v[b]["ld"] + v[b]["q_rc"])
            rows.append({**info, "row": "pair", "a": a, "b": b, "d_rr": t10(d_rr)[0], "t_rr": t10(d_rr)[1], "d_rc": t10(d_rc)[0], "t_rc": t10(d_rc)[1],
                         "d_rr_at_best_scale": float((v[a]["ld"].mean() + np.log(v[a]["q_rr"].mean())) - (v[b]["ld"].mean() + np.log(v[b]["q_rr"].mean())))})
        text.append(f"{k}: " + ", ".join(d["assets"]))
    return pd.DataFrame(rows), text


def id1() -> pd.DataFrame:
    R = pickle.loads((ROOT / "results/id1_intraday/id1_units.pkl").read_bytes())
    daily = {}
    for a in ("P10", "P30", "K30"):
        r1 = load_intraday(a, intraday_ok=True)
        daily[a] = 100 * np.log1p(r1.to_numpy()).reshape(-1, MINUTES, r1.shape[1]).sum(axis=1)         # open-to-close log return, per cent
    rows = []
    for name, u in R.items():
        if "dropped" in u:
            continue
        idx = u["origins"] + 1
        r, P = daily[u["set"]][idx], u["P"][idx]
        v = {m: parts(u["F"][m], P, r) for m in ("ewmaE", "gesAI", "ewmaLE")}
        row = {"cell": name, "N": u["N"], "m": u["m"], "var_ratio": float(np.mean(r ** 2) / np.mean(np.diagonal(P, axis1=1, axis2=2))),
               "scale_ratio_ewma": float(v["ewmaE"]["q_rr"].mean() / v["ewmaE"]["q_rc"].mean())}
        for m in v:
            row[f"scale_rr_{m}"], row[f"scale_rc_{m}"] = v[m]["q_rr"].mean(), v[m]["q_rc"].mean()
        for m in ("gesAI", "ewmaLE"):
            d_rr, d_rc = (v[m]["ld"] + v[m]["q_rr"]) - (v["ewmaE"]["ld"] + v["ewmaE"]["q_rr"]), (v[m]["ld"] + v[m]["q_rc"]) - (v["ewmaE"]["ld"] + v["ewmaE"]["q_rc"])
            row[f"d_rr_{m}"], row[f"t_rr_{m}"] = t10(d_rr)
            row[f"d_rc_{m}"], row[f"t_rc_{m}"] = t10(d_rc)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    a, names = ges1()
    a.to_csv(g.OUT / "explore_ges1.csv", index=False)
    b = id1()
    b.to_csv(ROOT / "results/id1_intraday/id1_vs_daily_returns.csv", index=False)
    f = lambda v: f"{v:+.4f}"  # noqa: E731
    out = ["# GES-1 之后：换成日收益外积作代理（自动生成）", "",
           "第一部分是作者自己的 NLL 的展开（登记里列为只报告）；分成水平和其余是事后做的。第二部分在 ID-1 已存的预测上重复同一比较，事后分析，没有登记。", "",
           "QLIKE 对 r r′ = (log det H + r′H⁻¹r)/N，差等于 NLL 差的 2/N 倍。括号内是 HAC t（10 阶）。", "", "设定：" + "；".join(names) + "。", "",
           "## 一、GES-1：各方法", "", "```\n" + a[a.row == "method"][["setting", "a", "qlike_rc", "scale_rc", "qlike_rr", "scale_rr", "qlike_rr_at_best_scale"]].to_string(index=False, float_format=lambda v: f"{v:.4f}") + "\n```", "",
           "## 二、GES-1：成对比较（a − b）", "", "```\n" + a[a.row == "pair"][["setting", "a", "b", "d_rc", "t_rc", "d_rr", "t_rr", "d_rr_at_best_scale"]].to_string(index=False, float_format=f) + "\n```", "",
           "## 三、GES-1：两种代理的差别", "", "```\n" + a[a.row == "method"].groupby("setting")[["trace_ratio", "var_ratio_min", "var_ratio_max", "equal_weight_var_ratio", "mean_realised_corr", "corr_daily_returns", "scale_ratio_ewma", "scale_ratio_variances_only",
                                                                 "scale_ratio_rest", "t_rr_ges_ewma_trim1pct", "t_rr_ges_ewma_first_half", "t_rr_ges_ewma_second_half", "z_nll_authors_5lags", "nll_identity_max_error"]].first().T.to_string(float_format=lambda v: f"{v:.3g}") + "\n```", "",
           "## 四、ID-1：几何平滑减算术 EWMA，对日收益外积和对已实现协方差", "", "```\n" + b.to_string(index=False, float_format=lambda v: f"{v:+.3f}") + "\n```", ""]
    (g.OUT / "explore_ges1.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
