"""Tests for the re-evaluation GES-1: restoring matrices from vech files, units, level correction, and the use of the
authors' code (skipped when the downloaded files are absent)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_ges1 as g  # noqa: E402


def test_unvech_orderings_and_fallback():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(4, 4))
    A = A @ A.T + np.eye(4)
    lower = np.concatenate([A[j:, j] for j in range(4)])            # (1,1),(2,1),..,(4,1),(2,2),..
    upper = np.concatenate([A[: j + 1, j] for j in range(4)])       # (1,1),(1,2),(2,2),(1,3),..
    assert np.allclose(g.unvech(lower, 4, "lower_by_column"), A) and np.allclose(g.unvech(upper, 4, "upper_by_column"), A)
    S, order, bad = g.to_matrices(np.stack([upper, upper]), 4, "lower_by_column")
    assert order in ("lower_by_column", "upper_by_column") and np.allclose(S[0], S[0].T)
    V = np.stack([np.concatenate([M[: j + 1, j] for j in range(4)]) for M in (A, 2 * A)])
    S, order, bad = g.to_matrices(V, 4, "upper_by_column")
    assert order == "upper_by_column" and bad == 0 and np.allclose(S[1], 2 * A)


def test_units_rule():
    s = np.stack([np.eye(3) * 1e-4] * 5)
    r = np.full((5, 3), 0.01)
    s2, r2, scaled = g.to_percent(s, r)
    assert scaled and np.allclose(s2, np.eye(3)) and np.allclose(r2, 1.0)
    s3, r3, scaled = g.to_percent(s2, r2)
    assert not scaled and s3 is s2


def test_losses_and_level_correction():
    rng = np.random.default_rng(1)
    P = np.stack([(lambda X: X.T @ X / 40)(rng.normal(size=(40, 5))) for _ in range(260)])
    F = np.stack([np.eye(5)] * 260)
    L, L2 = g.losses(F, P), g.losses(0.5 * F, P)
    assert np.allclose(L["frob"] ** 2, L["frob2"]) and np.allclose(L["qlike"], L["ld"] + L["q"])
    assert np.allclose(L2["ld"], L["ld"] + np.log(0.5)) and np.allclose(L2["q"], 2 * L["q"])
    k = g.kappa(L["q"])
    assert np.isnan(k[:100]).all() and np.isclose(k[100], L["q"][:100].mean()) and np.isclose(k[150], L["q"][50:150].mean())
    # the correction removes a constant level error exactly
    assert np.allclose(g.qlike_corrected(L)[100:], g.qlike_corrected(L2)[100:])


@pytest.mark.skipif(not (g.CODE / "covariance_experiment.py").exists(), reason="authors' code not downloaded")
def test_authors_code_is_the_registered_file_and_runs_unchanged():
    for f, sha in g.BLOBS.items():
        assert g.git_blob(g.CODE / f) == sha
    ns = g.authors_namespace()
    assert ns["WINDOW"] == 1000 and ns["REFIT"] == 30 and len(ns["GRID"]) == 99 and ns["METHODS"][0] == "GES"
    assert "load_data" not in ns and "main" not in ns
    # the geodesic of their code agrees with ours, and GES is a geometric mean in the commuting case
    A, B = np.diag([1.0, 4.0]), np.diag([4.0, 1.0])
    assert np.allclose(ns["airm_geodesic"](A, B, 0.5), np.diag([2.0, 2.0]))
    from rce import spd
    rng = np.random.default_rng(2)
    X, Y = rng.normal(size=(6, 3)), rng.normal(size=(6, 3))
    assert np.allclose(ns["airm_geodesic"](X.T @ X, Y.T @ Y, 0.3), spd.airm_geodesic(X.T @ X, Y.T @ Y, 0.3))
    assert np.isclose(ns["airm_dist2"](X.T @ X, Y.T @ Y), spd.dist_airm(X.T @ X, Y.T @ Y) ** 2)
