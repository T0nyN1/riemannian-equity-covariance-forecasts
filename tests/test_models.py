import numpy as np
import pandas as pd
import pytest

from rce import spd
from rce.data import monthly_panel
from rce.evaluate import gmv_backtest, qlike
from rce.models import FIRST, INIT, MonthlyModels, forecast_all, scalar_har, smooth_path


def synthetic_daily(n_months=146, N=4, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("1990-01-01", periods=n_months * 22)
    dates = dates[pd.Series(dates.to_period("M")).map(lambda p: True).values]
    beta = np.linspace(0.6, 1.4, N)
    vol = np.exp(np.cumsum(rng.normal(0, 0.02, len(dates))))  # slowly varying market vol
    f = rng.normal(0, 0.01, len(dates)) * vol
    e = rng.normal(0, 0.008, (len(dates), N))
    R = f[:, None] * beta + e
    return pd.DataFrame(R, index=dates, columns=[f"A{i}" for i in range(N)])


@pytest.fixture(scope="module")
def panel():
    return monthly_panel(synthetic_daily())


def test_no_lookahead():
    df = synthetic_daily()
    p0 = monthly_panel(df)
    t0 = FIRST + 3
    origins = [FIRST, FIRST + 2, t0]
    _, F0, _ = forecast_all(p0, origins)
    # perturb everything after the end of month t0
    cut = p0.last_day(t0)
    df2 = df.copy()
    rng = np.random.default_rng(9)
    df2.iloc[cut + 1:] = df2.iloc[cut + 1:] * rng.uniform(0.2, 3.0, df2.iloc[cut + 1:].shape)
    _, F1, _ = forecast_all(monthly_panel(df2), origins)
    for k in F0:
        assert np.allclose(F0[k], F1[k], rtol=1e-10, atol=1e-14), k


def test_alpha_one_is_random_walk(panel):
    for kind in ("E", "LE", "AI", "BW"):
        F = smooth_path(panel.P, 1.0, kind)
        for s in (INIT, INIT + 5, panel.P.shape[0] - 1):
            assert np.allclose(F[s], panel.P[s], rtol=1e-8, atol=1e-12), kind


def test_le_har_is_le_weighted_mean(panel):
    mm = MonthlyModels(panel, alphas=(0.2,))
    t = FIRST + 1
    fl, _, b = scalar_har(mm.logP, t)
    Ybar = mm.logP[t - 119: t + 1].mean(axis=0)
    X3 = mm.logP[t - 2: t + 1].mean(axis=0)
    X12 = mm.logP[t - 11: t + 1].mean(axis=0)
    mats = [spd.expm(Ybar), panel.P[t], spd.expm(X3), spd.expm(X12)]
    w = [1 - b.sum(), *b]
    assert np.allclose(spd.expm(fl), spd.mean_le(mats, w), rtol=1e-8)


def test_scalar_har_recovers_coefficients():
    rng = np.random.default_rng(1)
    N, M, b_true = 3, 400, np.array([0.3, 0.3, 0.2])
    Y = np.zeros((M, N, N))
    for s in range(12, M - 1):
        mean_part = b_true[0] * Y[s] + b_true[1] * Y[s - 2: s + 1].mean(0) + b_true[2] * Y[s - 11: s + 1].mean(0)
        E = rng.normal(0, 1, (N, N))
        Y[s + 1] = mean_part + (E + E.T) / 2
    _, _, b = scalar_har(Y, M - 1, win=M - 13)
    assert np.allclose(b, b_true, atol=0.06)


def test_qlike_minimised_at_truth():
    rng = np.random.default_rng(2)
    A = spd.sym(rng.normal(size=(4, 4)) @ rng.normal(size=(4, 4)).T + np.eye(4))
    assert qlike(A, A) < qlike(1.1 * A, A) and qlike(A, A) < qlike(0.9 * A, A)


def test_gmv_backtest_equal_weights():
    R = [np.full((3, 4), 0.01), np.full((2, 4), -0.02)]
    H = np.stack([np.eye(4), np.eye(4)])
    out = gmv_backtest(R, H, cost_bps=10.0)
    assert out["turnover"][0] == pytest.approx(1.0)
    assert out["turnover"][1] == pytest.approx(0.0, abs=1e-12)  # equal growth keeps equal weights
    assert out["gross"][0] == pytest.approx(0.01)
    assert out["net"][0] == pytest.approx(0.01 - 1e-3)
