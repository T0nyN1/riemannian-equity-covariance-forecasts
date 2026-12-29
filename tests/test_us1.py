"""US-1: causality and arithmetic of the level correction, and the decision rules."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_us1 as us1  # noqa: E402
from rce.evaluate import qlike  # noqa: E402


def wishart(g, S, m):
    Z = g.standard_normal((m, len(S))) @ np.linalg.cholesky(S).T
    return Z.T @ Z / m


def test_kappa_uses_past_targets_only():
    q = np.arange(1.0, 9.0)
    k = us1.kappa(q, 3)
    assert np.isnan(k[:3]).all() and np.allclose(k[3:], [2, 3, 4, 5, 6])
    q2 = q.copy()
    q2[5:] = 99.0
    assert np.allclose(us1.kappa(q2, 3)[3:6], k[3:6])


def test_corrected_qlike_equals_direct_evaluation():
    g = np.random.default_rng(0)
    S, n = np.diag([1.0, 2.0, 3.0]), 130
    P = np.stack([wishart(g, S, 12) for _ in range(n)])
    H = [S * (0.5 + 0.01 * i) for i in range(n)]
    u = {"S": us1.score({"h": H}, P, np.arange(n)), "N": 3}
    k = us1.kappa(u["S"]["h"]["q"])
    got = us1.qlike_corrected(u, "h")
    assert np.isnan(got[:100]).all()
    assert got[120] == pytest.approx(qlike(k[120] * H[120], P[120]))


def fake(gap_level: float, seed: int = 3, n: int = 700, N: int = 4) -> dict:
    """Losses of forecasts that are Sigma times a constant; geometric twins are too low by gap_level."""
    g = np.random.default_rng(seed)
    S = np.eye(N) + 0.3
    P = np.stack([wishart(g, S, 10) for _ in range(n)])
    jitter = lambda: np.exp(0.02 * g.standard_normal(n))  # noqa: E731
    low = ("ewmaLE", "gesAI", "gesBW", "harLog", "harAI")
    names = [m for m in us1.EUCL + us1.GEOMETRIC + tuple(us1.CAL.values()) + ("harLog_bv",)]
    F = {m: [S * (gap_level if m in low else 1.0) * j for j in jitter()] for m in dict.fromkeys(names)}
    s = np.arange(n)
    return {"S": us1.score(F, P, s), "targets": s, "flags": {}, "N": N,
            "ldP": np.linalg.slogdet(P)[1] / N, "trP": np.trace(P, axis1=1, axis2=2)}


def test_decisions_find_a_pure_level_bias():
    d = us1.decide(fake(0.65))
    assert d["U1"]["verdict"] == d["U2"]["verdict"] == d["U3"]["verdict"] == "确认"
    assert min(x["share_removed"] for x in d["U3"]["detail"].values()) > 0.9
    assert d["HD-U"]["verdict"] == "维持"


def test_decisions_find_nothing_without_a_level_bias():
    d = us1.decide(fake(1.0))
    assert d["U1"]["verdict"] != "确认" and d["U2"]["verdict"] != "确认"
    assert d["U3"]["verdict"].startswith("不适用") and d["U5"]["verdict"].startswith("没有发现")


def test_grade_thresholds():
    assert us1.grade([(-3.0, -1), (3.1, 1)]) == "确认"
    assert us1.grade([(-2.9, -1), (3.1, 1)]) == "方向一致，未达门槛"
    assert us1.grade([(-5.0, -1), (-3.1, 1)]) == "未确认"
