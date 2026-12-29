import numpy as np
import pandas as pd

from rce import spd
from rce.cn_data import CNPanel
from rce.cn_universe import (BLOCK, HIST_BLOCKS, N_ASSETS, build_universe, formation_blocks,
                             portfolio_returns, sector_of, stock_groups)
from rce.data import block_panel, realized_proxy
from rce.models import forecast_all, shrink_repair


def fake_panel(n_days=2100, n_codes=260, seed=0, bump_after=None):
    """Synthetic CNPanel; `bump_after` perturbs every field after that daily row."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("1996-01-02", periods=n_days)
    codes = [f"sh.6{i:05d}" for i in range(n_codes)]
    ret = rng.normal(0, 0.02, (n_days, n_codes))
    susp = rng.random((n_days, n_codes)) < 0.02
    amount = rng.lognormal(16, 1, (n_days, n_codes))
    st = rng.random((n_days, n_codes)) < 0.01
    if bump_after is not None:
        r2 = np.random.default_rng(seed + 1)
        k = bump_after + 1
        ret[k:] = r2.normal(0, 0.05, ret[k:].shape)
        susp[k:] = r2.random(susp[k:].shape) < 0.05
        amount[k:] = r2.lognormal(15, 1.5, amount[k:].shape)
        st[k:] = r2.random(st[k:].shape) < 0.05
    ret[susp] = np.nan
    amount[susp] = 0.0
    df = lambda a: pd.DataFrame(a, index=dates, columns=codes)  # noqa: E731
    listed = df(np.ones((n_days, n_codes), dtype=bool))
    return CNPanel(df(ret), df(amount), df(~susp & ~st), df(st), df(np.zeros((n_days, n_codes), dtype=np.int8)),
                   df(np.zeros((n_days, n_codes), dtype=bool)), listed)


def test_sector_mapping():
    assert sector_of("C27医药制造业") == "pharma"
    assert sector_of("J66货币金融服务") == "fin_comm_serv"
    assert sector_of("K70房地产业") == "real_estate"
    assert sector_of("C39计算机、通信和其他电子设备制造业") == "elec_it"
    assert sector_of("DELISTED_bj832317") is None
    assert sector_of(float("nan")) is None


def test_block_panel_exact_blocks():
    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.normal(0, 0.01, (21 * 7 + 5, 3)), index=pd.bdate_range("2000-01-03", periods=21 * 7 + 5))
    p = block_panel(df, 21)
    assert p.P.shape == (7, 3, 3) and (p.n_days == 21).all()
    assert p.dates[-1] == df.index[-1] and len(p.dates) == 21 * 7
    assert np.allclose(p.P[2], realized_proxy(df.to_numpy()[5 + 42: 5 + 63]))
    assert p.last_day(2) == 62


def test_universe_and_portfolios_do_not_look_ahead():
    P0 = fake_panel()
    U0 = build_universe(P0)
    b = 30
    cut = U0.rows(b).stop - 1                      # last day of block b
    U1 = build_universe(fake_panel(bump_after=cut))
    assert U0.start == U1.start
    assert (U0.elig[: cut + 1] == U1.elig[: cut + 1]).all()
    sectors = np.array([("consumer", "pharma", "chemicals", "materials", "machinery", "auto_elec", "elec_it",
                         "util_trans", "real_estate", "fin_comm_serv")[i % 10] for i in range(len(U0.codes))], dtype=object)
    for kind in ("ind", "liq"):
        r0 = portfolio_returns(U0, kind, sectors).iloc[: (b + 1) * BLOCK]
        r1 = portfolio_returns(U1, kind, sectors).iloc[: (b + 1) * BLOCK]
        assert np.allclose(r0, r1)
    # membership of block b+1 is fixed at the last day of block b
    r0 = portfolio_returns(U0, "liq")
    assert r0.shape[1] == N_ASSETS and not r0.isna().any().any()


def test_stock_groups_causal_and_disjoint():
    P0 = fake_panel(n_days=250 + 21 * 80)
    U0 = build_universe(P0)
    b = formation_blocks(U0)[0]
    assert b == HIST_BLOCKS - 1
    g0 = stock_groups(U0, b)
    cut = U0.rows(b).stop - 1
    g1 = stock_groups(build_universe(fake_panel(n_days=250 + 21 * 80, bump_after=cut)), b)
    assert len(g0) == len(g1) and all((a == c).all() for a, c in zip(g0, g1))
    allm = np.concatenate(g0) if g0 else np.array([])
    assert len(set(allm.tolist())) == len(allm)
    bt = U0.block_traded()
    assert (bt[b - HIST_BLOCKS + 1: b + 1][:, allm.astype(int)] >= 14).all()


def test_shrink_repair():
    rng = np.random.default_rng(3)
    A = rng.normal(size=(6, 6))
    Ybar = A @ A.T + np.eye(6)
    H, w = shrink_repair(Ybar * 1.3, Ybar)
    assert w == 0.0 and np.allclose(H, Ybar * 1.3)
    bad = Ybar - 1.5 * np.linalg.eigvalsh(Ybar)[-1] * np.eye(6) * 0.2
    bad[0, 0] = -1.0
    H, w = shrink_repair(bad, Ybar)
    assert 0 < w <= 1 and spd.is_spd(H)
    assert np.linalg.eigvalsh(H)[0] >= 0.1 * np.linalg.eigvalsh(Ybar)[0] - 1e-12


def test_short_window_no_lookahead():
    rng = np.random.default_rng(5)
    D = 21 * 66
    vol = np.exp(np.cumsum(rng.normal(0, 0.02, D)))
    R = (rng.normal(0, 0.01, D) * vol)[:, None] * np.linspace(0.6, 1.4, 4) + rng.normal(0, 0.008, (D, 4))
    df = pd.DataFrame(R, index=pd.bdate_range("2000-01-03", periods=D))
    p0 = block_panel(df)
    origins = [59, 61, 63]
    _, F0, _ = forecast_all(p0, origins, win=48)
    df2 = df.copy()
    cut = p0.last_day(63)
    df2.iloc[cut + 1:] *= 3.0
    _, F1, _ = forecast_all(block_panel(df2), origins, win=48)
    for k in F0:
        assert np.allclose(F0[k], F1[k], rtol=1e-10, atol=1e-14), k
    assert spd.is_spd(F0["harE_sh"][0]) and spd.is_spd(F0["harE_ew_sh"][0])


def test_fixed_grid_matches_end_anchored_grid_and_extends():
    P1 = fake_panel(n_days=262 + 21 * 40 + 30)
    n0 = 262 + 21 * 40                                   # the short panel is the long one truncated
    P0 = CNPanel(*(getattr(P1, f).iloc[:n0] for f in ("returns", "amount", "member", "st", "limit", "calm", "listed")))
    U0 = build_universe(P0)
    g0 = str(U0.dates[U0.start].date())
    U1 = build_universe(P1, grid_start=g0)
    assert U1.start == U0.start and U1.n_blocks == U0.n_blocks + 1
    r0 = portfolio_returns(U0, "liq")
    r1 = portfolio_returns(U1, "liq")
    assert len(r1) == U1.n_blocks * BLOCK
    assert np.allclose(r0, r1.iloc[: len(r0)])
