"""Unregistered checks after the single registered BPZ-1 run. Nothing here changes a registered verdict.

1. Are the lag-1 networks orthogonal congruences of yesterday's target (same eigenvalues)?
2. What is in the two files that failed the alignment check (1 and 3)?
3. QLIKE gap of every main and second pair before and after the level correction.
4. Rank correlation of the four average losses over the 18 usable forecasts.
5. Published forecasts against our own US-1 EWMA on the same days: LE^2, QLIKE, squared Frobenius, and
   QLIKE after the same trailing level correction of both.
6. Main pairs with both networks rescaled to the same determinant or the same trace.
7. File 3: are its rows the lower triangles of orthogonal matrices?

Run:  .venv/bin/python scripts/explore_bpz1.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import run_bpz1 as R  # noqa: E402


def main() -> None:
    Y, F = R.read_real()
    u = pickle.loads((ROOT / "results/bpz1/bpz1_losses.pkl").read_bytes())
    L, out = u["L"], ["# BPZ-1 之后的检查（没有登记，不改变任何登记结论）", "", "由 `scripts/explore_bpz1.py` 生成。", ""]

    out += ["## 1. 网络输出的特征值和昨天的目标是否相同", "", "| 文件 | 特征值最大相对差 |", "|---|---|"]
    ev = lambda X: np.linalg.eigvalsh(X)  # noqa: E731
    prev = ev(F[R.RW])
    for k in (4, 5, 6, 7, 9):
        out.append(f"| {R.NAME[k]} | {np.max(np.abs(ev(F[k]) / prev - 1)):.2e} |")

    out += ["", "## 2. 没过对齐检查的两个文件", "", "| 文件 | 对角元 ≤ 0 的占比 | 对角元平均 | 不正定天数 | 平方 Frobenius |", "|---|---|---|---|---|"]
    fro = lambda H: ((H - Y) ** 2).sum((1, 2)).mean()  # noqa: E731
    for k in (1, 3):
        d = np.diagonal(F[k], axis1=1, axis2=2)
        out.append(f"| {R.NAME[k]} | {(d <= 0).mean():.1%} | {d.mean():.4f} | {u['checks'][R.NAME[k]]['bad_days']} | {fro(F[k]):.2f} |")
    out += ["", f"目标的对角元平均 {np.diagonal(Y, axis1=1, axis2=2).mean():.4f}；全部预测为零时平方 Frobenius 是 {fro(np.zeros_like(Y)):.2f}。", ""]

    out += ["## 3. 每一对的 QLIKE 差距，第 251 天以后", "", "| 对 | 修正前 (t) | 修正后 (t) |", "|---|---|---|"]
    for a, b in R.MAIN + R.SECOND:
        g = [R.tst(f(L[a]) - f(L[b])) for f in (R.late_qlike, R.corrected)]
        out.append(f"| {R.NAME[a]} − {R.NAME[b]} | " + " | ".join(f"{m:+.4f} ({t:+.2f})" for m, t in g) + " |")
    ks = ("qlike", "le2", "airm2", "frob2")
    rk = pd.DataFrame({m: {k: np.nanmean(r[k]) for k in ks} for m, r in L.items()}).T.corr(method="spearman")
    out += ["", f"## 4. {len(L)} 个可用预测的平均损失，Spearman 排名相关", "", "```", rk.round(2).to_string(), "```", ""]

    import run_us1
    v = pickle.loads((ROOT / "results/us1/us1_losses.pkl").read_bytes())
    days, ks = np.asarray(v["targets"]), ("le2", "qlike", "frob2")
    ew = {k: np.asarray(run_us1.loss(v, k, "ewmaE")) for k in ks}
    out += ["## 5. 减去 US-1 的算术 EWMA，901 个相同的目标日", "", "EWMA 的平滑系数按过去的 QLIKE 选，网络不是，所以 QLIKE 的比较偏向 EWMA。", "",
            "| 预测 | LE² 差 (t) | QLIKE 差 (t) | 平方 Frobenius 差 (t) |", "|---|---|---|---|"]
    for m, r in L.items():
        g = [R.tst(r[k][days] - ew[k]) for k in ks]
        out.append(f"| {R.NAME[m]} | " + " | ".join(f"{x:+.4g} ({t:+.2f})" for x, t in g) + " |")
    out.append(f"\nEWMA 自己的平均平方 Frobenius：{ew['frob2'].mean():.1f}。")
    e = v["S"]["ewmaE"]
    ec = R.corrected({"ld": np.asarray(e["qlike"]) - np.asarray(e["q"]), "q": np.asarray(e["q"])})
    out += ["", "两边都用过去 250 天修正水平以后的 QLIKE 差：", ""]
    for m in (2, 17):
        d = R.corrected(L[m])[days] - ec
        x, t = R.tst(d)
        out.append(f"- {R.NAME[m]}：{x:+.4f} ({t:+.2f})，{np.isfinite(d).sum()} 天。")
    d17 = L[17]["le2"][days] - ew["le2"]
    out.append(f"- {R.NAME[17]} 的 LE² 差，前后两半的 t：{R.tst(d17[:450])[1]:+.2f}、{R.tst(d17[450:])[1]:+.2f}。")

    out += ["", "## 6. 主对照调到同一水平以后的 QLIKE 差，1023 天", "", "| 对 | 同行列式 (t) | 同迹 (t) |", "|---|---|---|"]
    pool = {"ld": [], "ltr": []}
    for a, b in R.MAIN:
        cell = []
        for k in ("ld", "ltr"):
            c = np.exp(L[b][k] - L[a][k])     # rescale the LE network to the level of its twin, day by day
            d = L[a]["ld"] + np.log(c) + L[a]["q"] / c - L[b]["qlike"]
            pool[k].append(d)
            cell.append(R.tst(d))
        out.append(f"| {R.NAME[a]} − {R.NAME[b]} | " + " | ".join(f"{x:+.4f} ({t:+.2f})" for x, t in cell) + " |")
    out.append("| 四对合并 | " + " | ".join("{:+.4f} ({:+.2f})".format(*R.tst(np.mean(pool[k], 0))) for k in ("ld", "ltr")) + " |")

    out += ["", "## 7. 文件 3 的每一行像不像正交矩阵的下三角", ""]
    G = np.tril(F[3])                         # only the lower triangle is in the file
    c1, r50 = (G[:, :, 0] ** 2).sum(1), (G[:, -1, :] ** 2).sum(1)
    out.append(f"- 第 1 列平方和与 1 的最大偏差 {np.abs(c1 - 1).max():.1e}；第 50 行 {np.abs(r50 - 1).max():.1e}。")
    # rows 49 and 50 of an orthogonal Q: the one entry of row 49 that is not in the file, Q[49,50], follows from
    # the unit norm, and orthogonality then fixes the inner product of the other 49 entries up to sign
    inner = (G[:, -2, :49] * G[:, -1, :49]).sum(1)
    gone = np.sqrt(np.clip(1 - (G[:, -2, :49] ** 2).sum(1), 0, None))
    out.append(f"- 第 49 行和第 50 行正交：最大偏差 {np.abs(np.abs(inner) - gone * np.abs(G[:, -1, -1])).max():.1e}。")
    out.append(f"- 下三角元素的均方 {np.mean(F[3][:, *np.tril_indices(50)] ** 2):.4f}（1/50 = 0.02）。")
    text = "\n".join(out) + "\n"
    (ROOT / "results/bpz1/explore_bpz1.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
