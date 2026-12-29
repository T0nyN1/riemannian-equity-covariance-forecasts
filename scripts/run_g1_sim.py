"""Gate G1: are intrinsic distances robust losses under a noisy realized-covariance proxy?
Pre-registered in notes/preregistration_gate1.md (section G1).

Static part (decides G1): Sigma = beta beta' + diag(delta); proxy = Wishart mean Sigma with m
dof; compare expected loss of candidate forecasts with the oracle Sigma.
Dynamic part (report only, G1-e): time-varying Sigma_t, EWMA / LE-EWMA / AIRM-GES forecasts
scored against the proxy and against the truth.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rce import spd  # noqa: E402
from rce.evaluate import LOSSES  # noqa: E402
from rce.stats import hac_tstat  # noqa: E402

OUT = ROOT / "results" / "gate1"
N_EVAL, N_LE, N_MEAN = 20000, 20000, 2000


def true_sigma(N: int) -> np.ndarray:
    beta = np.linspace(0.6, 1.4, N)
    delta = np.linspace(0.3, 1.2, N)
    return np.outer(beta, beta) + np.diag(delta)


def draw_proxies(S: np.ndarray, m: int, n: int, rng, dist: str = "normal") -> np.ndarray:
    N = S.shape[0]
    C = np.linalg.cholesky(S)
    Z = rng.standard_normal((n, m, N))
    if dist == "t5":
        g = rng.chisquare(5, size=(n, m, 1)) / 5
        Z = Z / np.sqrt(g) / np.sqrt(5 / 3)  # unit-variance t5
    X = Z @ C.T
    return np.einsum("kmi,kmj->kij", X, X) / m


def static(N: int, m: int, seed: int, dist: str = "normal") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    S = true_sigma(N)
    est = draw_proxies(S, m, N_LE, rng, dist)
    cands = {
        "oracle": S,
        "0.95S": 0.95 * S,
        "0.9S": 0.9 * S,
        "F_LE": spd.mean_le(list(est)),
        "F_AI": spd.mean_airm(list(est[:N_MEAN])),
        "F_BW": spd.mean_bw(list(est[:N_MEAN])),
    }
    ev = draw_proxies(S, m, N_EVAL, rng, dist)
    rows = []
    for ln, lf in LOSSES.items():
        L = {c: np.array([lf(H, P) for P in ev]) for c, H in cands.items()}
        for c, v in L.items():
            d = v - L["oracle"]
            z = 0.0 if c == "oracle" else d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
            rows.append({"N": N, "m": m, "dist": dist, "loss": ln, "cand": c, "mean_loss": v.mean(),
                         "diff_vs_oracle": d.mean(), "z": z,
                         "tr_ratio": np.trace(cands[c]) / np.trace(S),
                         "det_ratio": np.linalg.det(cands[c]) / np.linalg.det(S)})
    return pd.DataFrame(rows)


def dynamic(n_paths: int = 20, T: int = 600, m: int = 21, alpha: float = 0.2, seed: int = 7) -> pd.DataFrame:
    """G1-e: Sigma_t = D_t^1/2 R D_t^1/2, log d_t AR(1) (phi 0.95, sd 0.15)."""
    rng = np.random.default_rng(seed)
    S0 = true_sigma(10)
    d0 = np.diag(S0)
    Rc = S0 / np.sqrt(np.outer(d0, d0))
    rows = []
    for p in range(n_paths):
        x = np.zeros(10)
        Sig, Prox = [], []
        for t in range(T):
            x = 0.95 * x + rng.normal(0, 0.15, 10)
            d = d0 * np.exp(x)
            St = Rc * np.sqrt(np.outer(d, d))
            Sig.append(St)
            Prox.append(draw_proxies(St, m, 1, rng)[0])
        Sig, Prox = np.array(Sig), np.array(Prox)
        # causal smoothing of proxies
        SE = Prox[:12].mean(0)
        SL = np.mean([spd.logm(X) for X in Prox[:12]], axis=0)
        SA = spd.mean_airm(list(Prox[:12]))
        for t in range(12, T - 1):
            SE = (1 - alpha) * SE + alpha * Prox[t]
            SL = (1 - alpha) * SL + alpha * spd.logm(Prox[t])
            SA = spd.airm_geodesic(SA, Prox[t], alpha)
            if t < 60:  # burn-in
                continue
            F = {"ewmaE": SE, "ewmaLE": spd.expm(SL), "gesAI": SA}
            for name, H in F.items():
                r = {"path": p, "t": t, "model": name}
                for ln, lf in LOSSES.items():
                    r[f"{ln}_proxy"] = lf(H, Prox[t + 1])
                    r[f"{ln}_truth"] = lf(H, Sig[t + 1])
                rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tabs = [static(N, m, seed=100 * N + m) for N in (5, 10) for m in (21, 63, 252)]
    tabs += [static(N, 21, seed=999 + N, dist="t5") for N in (5, 10)]
    st = pd.concat(tabs, ignore_index=True)
    st.to_csv(OUT / "g1_static.csv", index=False)

    normal = st[st.dist == "normal"]
    # (a) sanity: oracle best under robust losses, z > 3 vs every other candidate
    rob = normal[normal.loss.isin(["qlike", "frob2"]) & (normal.cand != "oracle")]
    ok_a = bool((rob.z > 3).all())
    # (b) non-robust: at m=21, for LE2 and AIRM2, some candidate beats oracle with z < -3, both N
    m21 = normal[(normal.m == 21) & (normal.cand != "oracle")]
    ok_b, winners = True, []
    for ln in ("le2", "airm2"):
        for N in (5, 10):
            sub = m21[(m21.loss == ln) & (m21.N == N)]
            best = sub.loc[sub.z.idxmin()]
            winners.append(best)
            ok_b &= bool(best.z < -3)
    # (c) direction: winners have trace and det below Sigma
    ok_c = all(w.tr_ratio < 1 and w.det_ratio < 1 for w in winners)
    # (d) distortion shrinks with m
    dist_rows = []
    for ln in ("le2", "airm2", "bw2"):
        for N in (5, 10):
            for m in (21, 63, 252):
                sub = normal[(normal.loss == ln) & (normal.N == N) & (normal.m == m)]
                o = sub[sub.cand == "oracle"].mean_loss.iloc[0]
                dist_rows.append({"loss": ln, "N": N, "m": m,
                                  "rel_distortion": (o - sub.mean_loss.min()) / o,
                                  "best": sub.loc[sub.mean_loss.idxmin(), "cand"]})
    dd = pd.DataFrame(dist_rows)

    dyn = dynamic()
    dyn.to_parquet(OUT / "g1_dynamic.parquet")
    dyn_rows = []
    for g, e in (("ewmaLE", "ewmaE"), ("gesAI", "ewmaE")):
        a = dyn[dyn.model == g].reset_index(drop=True)
        b = dyn[dyn.model == e].reset_index(drop=True)
        for ln in ("qlike", "frob2", "le2", "airm2", "bw2"):
            r = {"pair": f"{g}-{e}", "loss": ln}
            for ref in ("proxy", "truth"):
                d = (a[f"{ln}_{ref}"] - b[f"{ln}_{ref}"]).to_numpy()
                # pool paths: HAC within the concatenated series (paths are independent)
                mean, se, t = hac_tstat(d[~np.isnan(d)], lags=6)
                r[f"diff_{ref}"], r[f"t_{ref}"] = mean, t
            dyn_rows.append(r)
    dy = pd.DataFrame(dyn_rows)

    passed = ok_a and ok_b and ok_c
    L = ["# 关口 G1：内蕴距离是否稳健（模拟，自动生成）", "",
         f"每格 {N_EVAL} 个评估代理；F_LE 用 {N_LE} 个代理估计，F_AI、F_BW 用 {N_MEAN} 个。z 为与 oracle 的配对差（候选 − oracle）的 z 值，负值表示候选优于 oracle。", "",
         "## 静态模拟（正态新息）", "",
         "```\n" + normal.pivot_table(index=["loss", "N", "m"], columns="cand", values="z").round(1).to_string() + "\n```", "",
         "候选的迹比和行列式比（相对 Σ，m=21）：", "",
         "```\n" + normal[(normal.loss == "qlike") & (normal.m == 21)][["N", "cand", "tr_ratio", "det_ratio"]].round(3).to_string(index=False) + "\n```", "",
         f"- (a) 稳健损失下 oracle 最优：{'满足' if ok_a else '不满足'}",
         f"- (b) m=21 时 LE²、AIRM² 下有候选以 z<−3 优于 oracle：{'满足' if ok_b else '不满足'}（"
         + "；".join(f"{w.loss} N={w.N}: {w.cand} z={w.z:.1f}" for w in winners) + "）",
         f"- (c) 胜出者迹和行列式都小于 Σ：{'满足' if ok_c else '不满足'}", "",
         f"**G1：{'通过' if passed else '不通过'}**", "",
         "## (d) 扭曲随 m 的变化（只报告）", "", "```\n" + dd.round(4).to_string(index=False) + "\n```", "",
         "## t₅ 新息（只报告，m=21）", "",
         "```\n" + st[st.dist == "t5"].pivot_table(index=["loss", "N"], columns="cand", values="z").round(1).to_string() + "\n```", "",
         "## (e) 动态模拟（只报告）", "",
         "20 条路径 × 539 个月（去掉 60 个月预热），α=0.2，m=21。差值 = 几何方法 − 算术 EWMA，负值表示几何方法更好。t 为 HAC t（6 阶）。", "",
         "```\n" + dy.round(4).to_string(index=False) + "\n```"]
    (OUT / "g1_decision.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
