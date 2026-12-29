"""Tests for the intraday experiment ID-1: return construction, thinning, lock, HAR lags."""
import numpy as np
import pandas as pd
import pytest

from rce import cn_intraday as ci
from rce import models
from rce.baselines import har_drd_log, har_log_corrected
from rce.data import block_panel
from rce.models import MonthlyModels


def _fake_minutes(days=3, n=4, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.repeat(pd.bdate_range("2025-01-02", periods=days), ci.MINUTES)
    return pd.DataFrame(rng.normal(0, 1e-3, (days * ci.MINUTES, n)), index=idx, columns=list("abcd")[:n])


def test_closes_to_returns_drops_bad_days():
    rng = np.random.default_rng(1)
    c = np.exp(np.cumsum(rng.normal(0, 1e-3, 3 * ci.BARS)))
    d = np.repeat(np.array(["20250102", "20250103", "20250106"]), ci.BARS)
    c[ci.BARS + 5] = np.nan
    days, r = ci.closes_to_returns(c, d)
    assert list(days) == ["20250102", "20250106"] and r.shape == (2, ci.MINUTES)
    assert np.allclose(r[0], c[1:ci.BARS] / c[:ci.BARS - 1] - 1)
    with pytest.raises(ValueError):
        ci.closes_to_returns(c[:-1], d[:-1])
    d[3] = "20250103"
    with pytest.raises(ValueError):
        ci.closes_to_returns(c, d)


def test_kmin_returns_sum_and_blocks():
    r1 = _fake_minutes()
    for k in (1, 5, 15):
        rk = ci.kmin_returns(r1, k)
        m = ci.MINUTES // k
        assert rk.shape == (3 * m, 4)
        day0 = 100 * np.log1p(r1.to_numpy()[:ci.MINUTES])
        assert np.allclose(rk.to_numpy()[:m].sum(axis=0), day0.sum(axis=0))
        assert np.allclose(rk.to_numpy()[0], day0[:k].sum(axis=0))
        panel = block_panel(rk, m, anchor="start")
        assert panel.P.shape[0] == 3 and list(panel.months) == list(r1.index[::ci.MINUTES])
        assert np.allclose(panel.P[1] * m, ci.day_proxy(rk.to_numpy()[m:2 * m]))
    with pytest.raises(ValueError):
        ci.kmin_returns(r1, 7)


def test_thinned_proxies_average_to_full():
    R = np.random.default_rng(2).normal(size=(48, 5))
    T = ci.thinned_proxies(R, 3)
    assert T.shape == (3, 5, 5) and np.allclose(T.mean(axis=0), ci.day_proxy(R))
    # log det is concave: thinning lowers it on average
    ld = lambda X: np.linalg.slogdet(X)[1]  # noqa: E731
    assert np.mean([ld(X) for X in T]) < ld(ci.day_proxy(R))


def test_split_groups():
    rng = np.random.default_rng(3)
    codes = np.array([f"c{i:03d}" for i in range(100)])
    sec = np.array([ci.SECTORS[i % 10] for i in range(100)], dtype=object)
    liq = rng.uniform(1, 2, 100)
    g = ci.split_groups(codes, sec, liq)
    assert len(g["P10"]) == 10 and len(g["P30"]) == 30
    assert sorted(sum(g["P30"].values(), [])) == sorted(codes.tolist())
    s = ci.SECTORS[0]
    lo, hi = g["P30"][f"{s}_L1"], g["P30"][f"{s}_L3"]
    lq = dict(zip(codes, liq))
    assert max(lq[c] for c in lo) <= min(lq[c] for c in hi)


def test_intraday_lock():
    with pytest.raises(ValueError):
        ci.load_intraday("P10")
    with pytest.raises(ValueError):
        ci.build_intraday()
    with pytest.raises(ValueError):
        ci.load_intraday("X1", intraday_ok=True)


def test_set_lags_no_lookahead_and_restore():
    rng = np.random.default_rng(4)
    rk = pd.DataFrame(rng.normal(size=(80 * 12, 4)), index=np.repeat(pd.bdate_range("2025-01-02", periods=80), 12))
    panel = block_panel(rk, 12, anchor="start")
    win = 30
    try:
        models.set_lags((5, 22))
        assert models.lag_hist() == 21
        t = win + models.lag_hist()
        f1 = MonthlyModels(panel, win=win).forecast(t)
        d1, _ = har_drd_log(panel.P, t, win)
        b1 = har_log_corrected(np.stack([np.linalg.eigh(X)[1] @ np.diag(np.log(np.linalg.eigh(X)[0])) @ np.linalg.eigh(X)[1].T
                                         for X in panel.P]), panel.P, t, win, 0.9)
        rk2 = rk.copy()
        rk2.iloc[(t + 1) * 12:] = rng.normal(size=(len(rk) - (t + 1) * 12, 4)) * 3
        panel2 = block_panel(rk2, 12, anchor="start")
        f2 = MonthlyModels(panel2, win=win).forecast(t)
        d2, _ = har_drd_log(panel2.P, t, win)
        for k in f1:
            assert np.allclose(f1[k], f2[k]), k
        assert np.allclose(d1, d2)
        # the long lag really is 22 periods: changing P[t-win-21] changes the HAR forecast, P[t-win-22] does not
        P3 = panel.P.copy()
        P3[t - win - 22] *= 2.0
        assert np.allclose(models.scalar_har(P3, t, win)[0], models.scalar_har(panel.P, t, win)[0])
        P3[t - win - 21] *= 2.0
        assert not np.allclose(models.scalar_har(P3, t, win)[0], models.scalar_har(panel.P, t, win)[0])
        assert set(b1) == {"harLog_bv", "harLog_c"}
    finally:
        models.set_lags()
    assert models.LAGS == (3, 12) and models.lag_hist() == 11


def test_le_mean_log_bias_formula():
    """Second-order shape bias of the Log-Euclidean mean: matches Monte Carlo, reduces to
    -(N + 1) / (2 m) for the identity, and is larger for the smaller eigenvalues."""
    from rce import spd
    from rce.theory import le_mean_log_bias

    assert np.allclose(le_mean_log_bias(np.ones(6), 50), -(6 + 1) / (2 * 50))
    s, m, n = np.array([0.2, 1.0, 5.0]), 200, 6000
    b = le_mean_log_bias(s, m)
    assert b[0] < b[1] < b[2] < 0
    rng = np.random.default_rng(0)
    acc = np.zeros((3, 3))
    for _ in range(n):
        X = rng.standard_normal((m, 3)) * np.sqrt(s)
        acc += spd.logm(X.T @ X / m)
    sim = np.diag(acc / n) - np.log(s)
    assert np.allclose(sim, b, atol=0.002)
