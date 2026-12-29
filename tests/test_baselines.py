import numpy as np
import pandas as pd
import pytest

from rce import spd
from rce.baselines import DccNl, har_drd_log, har_log_corrected
from rce.calibrated import Calibrated, calibrate_path, normalised_path
from rce.data import block_panel, load_french, load_industry
from rce.dcc import dcc_nl_forecast, fit_garch, garch_filter, to_corr
from rce.models import ALPHAS, scalar_har

M_BLK, WIN = 21, 48


def daily(n_blocks=75, N=4, seed=0):
    rng = np.random.default_rng(seed)
    T = n_blocks * M_BLK
    vol = np.exp(np.cumsum(rng.normal(0, 0.02, T)))
    R = (rng.normal(0, 0.01, T) * vol)[:, None] * np.linspace(0.6, 1.4, N) + rng.normal(0, 0.008, (T, N))
    return pd.DataFrame(R, index=pd.bdate_range("1990-01-01", periods=T), columns=[f"A{i}" for i in range(N)])


def perturbed(df, cut, seed=9):
    out = df.copy()
    rng = np.random.default_rng(seed)
    out.iloc[cut + 1:] = out.iloc[cut + 1:] * rng.uniform(0.2, 3.0, out.iloc[cut + 1:].shape)
    return out


def test_confirmation_data_are_locked():
    with pytest.raises(ValueError):
        load_french("ind5")
    with pytest.raises(ValueError):
        load_industry(10, end="2010-12-31")
    with pytest.raises(ValueError):
        load_industry(10, start="1950-01-01")
    with pytest.raises(ValueError):
        load_industry(17)


def test_start_anchored_blocks_do_not_move():
    df = daily()
    a, b = block_panel(df, M_BLK, anchor="start"), block_panel(df.iloc[:-30], M_BLK, anchor="start")
    k = b.P.shape[0]
    assert k == a.P.shape[0] - 2
    assert np.array_equal(a.P[:k], b.P) and (a.months[:k] == b.months).all()
    assert a.dates[0] == df.index[0]


def test_garch_filter_matches_loop():
    rng = np.random.default_rng(0)
    r2 = rng.normal(0, 0.01, 300) ** 2
    om, al, be, s0 = 2e-6, 0.07, 0.9, float(r2.mean())
    ref = [s0]
    for x in r2:
        ref.append(om + al * x + be * ref[-1])
    assert np.allclose(garch_filter(r2, om, al, be, s0), ref, rtol=1e-12)


def test_garch_recovers_parameters():
    rng = np.random.default_rng(1)
    om, al, be = 2e-6, 0.08, 0.9
    s2, r = om / (1 - al - be), []
    for _ in range(8000):
        r.append(np.sqrt(s2) * rng.normal())
        s2 = om + al * r[-1] ** 2 + be * s2
    _, a, b, _ = fit_garch(np.array(r))
    assert abs(a - al) < 0.02 and abs(b - be) < 0.03


def test_dcc_forecast_is_pd_and_one_step_consistent():
    X = daily(60, 5).to_numpy()
    H1, st = dcc_nl_forecast(X, 1)
    H21, _ = dcc_nl_forecast(X, 21, st)
    assert spd.is_spd(H1) and spd.is_spd(H21)
    assert 0 <= st["a"] and 0 <= st["b"] and st["a"] + st["b"] < 1
    # with h = 1 the forecast is D R D with a unit-diagonal R
    assert np.allclose(np.diag(to_corr(H1)), 1.0)


def test_new_baselines_do_not_look_ahead():
    df = daily()
    p0 = block_panel(df, M_BLK, anchor="start")
    t = WIN + 13
    cut = p0.last_day(t)
    p1 = block_panel(perturbed(df, cut), M_BLK, anchor="start")
    assert not np.allclose(p0.P[t + 1], p1.P[t + 1])
    logs = [np.stack([spd.logm(X) for X in p.P]) for p in (p0, p1)]
    assert np.allclose(har_drd_log(p0.P, t, WIN)[0], har_drd_log(p1.P, t, WIN)[0])
    a, b = (har_log_corrected(L, p.P, t, WIN, 0.8) for L, p in zip(logs, (p0, p1)))
    assert all(np.allclose(a[k], b[k]) for k in a)
    d0, d1 = DccNl(p0, M_BLK, window=500), DccNl(p1, M_BLK, window=500)
    assert np.allclose(d0.forecast(t), d1.forecast(t))
    for norm in ("trace", "det"):
        c0, c1 = (Calibrated(p.P, "x", WIN, base_paths={al: normalised_path(p.P, al, norm) for al in ALPHAS}) for p in (p0, p1))
        assert np.allclose(c0.forecast(t), c1.forecast(t))


def test_bauer_vorkink_keeps_correlations():
    p = block_panel(daily(), M_BLK, anchor="start")
    logP = np.stack([spd.logm(X) for X in p.P])
    t = WIN + 13
    out = har_log_corrected(logP, p.P, t, WIN, 0.8)
    H = spd.expm(scalar_har(logP, t, WIN)[0])
    assert np.allclose(to_corr(out["harLog_bv"]), to_corr(H))
    assert np.allclose(out["harLog_c"], H / 0.8)


def test_normalised_shapes():
    P = block_panel(daily(), M_BLK, anchor="start").P
    tr, de = normalised_path(P, 0.2, "trace"), normalised_path(P, 0.2, "det")
    assert np.allclose(np.trace(tr[20]), P.shape[1])
    # calibration removes any rescaling of the shape state
    assert np.allclose(calibrate_path(tr, P, 0.3)[30], calibrate_path(7.0 * tr, P, 0.3)[30])
    assert spd.is_spd(de[30])
