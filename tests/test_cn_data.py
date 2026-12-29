import pytest

from rce.cn_data import CN_EXPLORE_END, PROC, build_cn_panel, load_cn_panel


def test_cn_holdout_locked():
    with pytest.raises(ValueError):
        load_cn_panel(end="2015-12-31")
    with pytest.raises(ValueError):
        build_cn_panel(end="2015-01-05", save=False)


@pytest.mark.skipif(not any(PROC.glob("cn_*_2002_2014.parquet")), reason="A-share panel not present")
def test_cn_panel_loads_exploration_only():
    P = load_cn_panel()
    assert P.returns.index.max() <= __import__("pandas").Timestamp(CN_EXPLORE_END)
    assert P.returns.shape == P.member.shape == P.listed.shape
    assert P.tradable().to_numpy().any()


def test_holdout_needs_explicit_flag():
    # the flag alone is the only way in; without it every post-2014 request is refused
    with pytest.raises(ValueError):
        load_cn_panel(end="2026-12-31")
    with pytest.raises(ValueError):
        build_cn_panel(end="2026-12-31", save=False, holdout_ok=False)
